"""Canlı MAVLink telemetri izleme: uçuş sırasında anlık uyarılar.

Telemetri akışı (UDP, TCP veya seri port) okunur ve log analizindeki kuralların canlı sürümleri kayan
pencerelerle uygulanır: titreşim, clipping, hücre voltajı, GPS, EKF, ESC sıcaklığı, motor doyumu, Vcc,
bağlantı kaybı, veri göndermeyen bağlantı ve imzasız paketler. Kural motoru (:class:`LiveMonitor`) bağlantıdan bağımsızdır; mesajlar
``feed`` ile verilir. Böylece kayıtlı bir ``.tlog`` dosyası da aynı kurallarla "yeniden oynatılabilir".

Örnek bağlantılar: ``udpin:0.0.0.0:14550`` (SITL / telsiz köprüsü), ``tcp:127.0.0.1:5760``,
``COM5`` veya ``/dev/ttyUSB0`` (``--baud 57600``), ``ucus.tlog`` (yeniden oynatma).
"""

from __future__ import annotations

import math
import statistics
import struct
import time
from collections import deque
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from fla.analyzers.battery import cells_from_params, cells_from_voltage
from fla.analyzers.power import VCC_NOT_MEASURED_V
from fla.analyzers.util import vibration_limits
from fla.models import Severity

AP_AUTOPILOT, PX4_AUTOPILOT = 3, 12
MAV_STATE_ARMED_FLAG = 128  # MAV_MODE_FLAG_SAFETY_ARMED
MAV_TYPE_GCS = 6
ALL_STREAMS = 0  # MAV_DATA_STREAM_ALL
# Araç tipi (MAV_TYPE) → motorların servo çıkışları. Sabit kanat, rover ve VTOL'de çıkışların görevi
# parametrelere bağlıdır; telemetriden bilinemediği için motor doyumu değerlendirilmez.
MOTOR_OUTPUTS: dict[int, tuple[int, ...]] = {
    2: (1, 2, 3, 4),  # quadrotor
    13: (1, 2, 3, 4, 5, 6),  # hexarotor
    14: (1, 2, 3, 4, 5, 6, 7, 8),  # octorotor
    15: (1, 2, 4),  # tricopter (3. motor 4. çıkışta, kuyruk servosu 7'de)
    29: tuple(range(1, 13)),  # dodecarotor
    35: tuple(range(1, 11)),  # decarotor
}
# Kuralların beslendiği mesajlar: hiçbiri gelmiyorsa izleme çalışmıyor demektir
DATA_GROUPS: dict[str, tuple[str, ...]] = {
    "batarya": ("SYS_STATUS",),
    "GPS": ("GPS_RAW_INT",),
    "titreşim": ("VIBRATION",),
    "EKF": ("EKF_STATUS_REPORT", "ESTIMATOR_STATUS"),
    "motor çıkışı": ("SERVO_OUTPUT_RAW",),
    "tutum": ("ATTITUDE",),
}
_GROUP_OF = {name: group for group, names in DATA_GROUPS.items() for name in names}
COMMON_CELLS = (1, 2, 3, 4, 6, 8, 10, 12, 14)  # yaygın paketler: tahmin belirsizse bir sonraki aday
CELL_PARAMS = ("BAT1_N_CELLS", "BAT_N_CELLS", "BATT_LOW_VOLT", "BATT_CRT_VOLT")
MAV_PARAM_INT32 = 6
GCS_IDS = (255, 190)  # veri isterken kullanılan kaynak kimliği (yer istasyonu)
REQUEST_RETRY_S = 10.0  # istenen veri gelmiyorsa bu aralıkla yeniden istenir
RECONNECT_S = 1.0  # kapanan TCP bağlantısı veya çıkarılan seri port bu aralıkla yeniden denenir

# PX4'ün ESC mesajları pymavlink sözlüklerinde yoktur ve "UNKNOWN_<no>" adıyla gelir. Alan sırası ve
# CRC ek baytı MAVLink common.xml'den: ad → (yeni ad, struct biçimi, CRC ek baytı).
PX4_ESC_MESSAGES = {
    "UNKNOWN_290": ("ESC_INFO", "<Q4IH4H4h4B", 251),
    "UNKNOWN_291": ("ESC_STATUS", "<Q4i4f4fB", 10),
}
INT16_MAX = 32767  # ESC_INFO: sıcaklık ölçülmüyor


@dataclass
class LiveAlert:
    t: float
    code: str
    severity: Severity
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": round(self.t, 2),
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
        }


class _Px4Esc:
    """Elle çözülmüş ``ESC_INFO`` / ``ESC_STATUS`` mesajı (pymavlink mesajı gibi davranır)."""

    def __init__(self, name: str, values: tuple[Any, ...], msg: Any) -> None:
        self._name, self._msg = name, msg
        self._timestamp = getattr(msg, "_timestamp", None)
        self.rpm: tuple[int, ...] = ()
        self.voltage: tuple[float, ...] = ()
        self.current: tuple[float, ...] = ()
        self.temperature: tuple[int, ...] = ()
        self.count = 0
        if name == "ESC_STATUS":
            self.rpm, self.voltage, self.current, self.index = (
                values[1:5],
                values[5:9],
                values[9:13],
                values[13],
            )
        else:
            self.temperature, self.index, self.count = values[10:14], values[14], values[15]

    @classmethod
    def decode(cls, msg: Any) -> _Px4Esc | None:
        """Paket MAVLink2 değilse veya CRC tutmuyorsa ``None``."""
        from pymavlink.generator.mavcrc import x25crc

        name, fmt, crc_extra = PX4_ESC_MESSAGES[msg.get_type()]
        buf = bytes(msg.get_msgbuf() or b"")
        if len(buf) < 12 or buf[0] != 0xFD:
            return None
        end = 10 + buf[1]
        if x25crc(buf[1:end] + bytes([crc_extra])).crc != int.from_bytes(buf[end : end + 2], "little"):
            return None
        size = struct.calcsize(fmt)  # sondaki sıfırlar gönderilmez, sonradan eklenen alanlar yok sayılır
        return cls(name, struct.unpack(fmt, buf[10:end].ljust(size, b"\0")[:size]), msg)

    def get_type(self) -> str:
        return self._name

    def get_msgbuf(self) -> Any:
        return self._msg.get_msgbuf()

    def get_srcSystem(self) -> int:  # noqa: N802 — pymavlink arayüzü
        return int(self._msg.get_msgbuf()[5])


class _Window:
    """Zaman pencereli değer kuyruğu.

    Pencere başlangıcından önceki son örnek de tutulur. Böylece mesaj aralığı pencereden uzun olsa da
    (PX4 telsizde ``VIBRATION`` mesajını 10 sn'de bir gönderir) ardışık iki örnek pencereyi doldurur.
    """

    def __init__(self, span_s: float) -> None:
        self.span = span_s
        self.q: deque[tuple[float, float]] = deque()

    def add(self, t: float, v: float) -> None:
        self.q.append((t, v))
        while len(self.q) > 1 and self.q[1][0] <= t - self.span:
            self.q.popleft()

    def values(self) -> list[float]:
        return [v for _, v in self.q]

    def covers(self, t: float, frac: float = 0.8) -> bool:
        """Pencere yeterince dolu mu (ilk örnek en az span·frac önce mi)?"""
        return bool(self.q) and t - self.q[0][0] >= self.span * frac

    def frac_above(self, thr: float) -> float:
        v = self.values()
        return sum(x > thr for x in v) / len(v) if v else 0.0


@dataclass
class LiveMonitor:
    """Telemetri mesajlarından anlık durum ve uyarı üretir."""

    cfg: dict[str, Any] = field(default_factory=dict)
    cooldown_s: float = 30.0
    state: dict[str, Any] = field(default_factory=dict)
    alerts: list[LiveAlert] = field(default_factory=list)
    _last_alert: dict[str, float] = field(default_factory=dict)
    _win: dict[str, _Window] = field(default_factory=dict)
    _last_hb: float | None = None
    _clip0: tuple[int, int, int] | None = None
    _link_lost: bool = False
    _unsigned_noted: bool = False
    _vehicle_sys: int | None = None
    _mav_type: int | None = None
    _gps_seen: bool = False
    _data_t: dict[str, float] = field(default_factory=dict)  # veri grubu → son mesaj zamanı
    _data_from: float | None = None  # verinin beklenmeye başladığı an (ilk heartbeat veya yeniden bağlanma)
    _partial_noted: set[str] = field(default_factory=set)  # eksik olduğu bildirilen gruplar
    _spun: set[int] = field(default_factory=set)  # arm'dan beri döndüğü görülen motorlar
    _params: dict[str, float] = field(default_factory=dict)  # hücre sayısını gösteren araç parametreleri
    _measured_cells: int | None = None  # tek tek ölçülen hücreler (BATTERY_STATUS)
    _other_cells: int | None = None  # hücre sayısı voltajdan kesin çıkarılamıyorsa ikinci olasılık

    # ------------------------------------------------------------------ yardımcılar
    def _w(self, name: str, span: float) -> _Window:
        if name not in self._win:
            self._win[name] = _Window(span)
        return self._win[name]

    def _sec(self, name: str) -> dict[str, Any]:
        v = self.cfg.get(name, {})
        return v if isinstance(v, dict) else {}

    def _alert(self, t: float, code: str, sev: Severity, msg: str, key: str = "") -> LiveAlert | None:
        """Aynı uyarı (``key`` verilirse aynı kod ve aynı ``key``) ``cooldown_s`` içinde tekrarlanmaz."""
        last = self._last_alert.get(code + key)
        if last is not None and t - last < self.cooldown_s:
            return None
        self._last_alert[code + key] = t
        a = LiveAlert(t, code, sev, msg)
        self.alerts.append(a)
        return a

    @property
    def armed(self) -> bool:
        return bool(self.state.get("armed"))

    # ------------------------------------------------------------------ giriş
    def feed(self, msg: Any, t: float | None = None) -> list[LiveAlert]:
        """Bir MAVLink mesajını işler; bu mesajla oluşan yeni uyarıları döndürür."""
        t = float(t if t is not None else getattr(msg, "_timestamp", None) or time.time())
        if msg.get_type() in PX4_ESC_MESSAGES:
            msg = _Px4Esc.decode(msg) or msg
        typ = msg.get_type()
        sysid = msg.get_srcSystem()
        out: list[LiveAlert] = []
        self.state["packets"] = self.state.get("packets", 0) + 1
        buf = msg.get_msgbuf() if hasattr(msg, "get_msgbuf") else None
        if buf and not (buf[0] == 0xFD and buf[2] & 0x01):  # MAVLink1 hiç imzalanamaz
            self.state["unsigned"] = self.state.get("unsigned", 0) + 1
        if typ == "HEARTBEAT":
            out += self._heartbeat(msg, t, sysid)
        if sysid != self._vehicle_sys:
            return out  # başka sistemlerin (GCS, diğer araçlar) telemetrisi bu aracın durumu değil
        if typ in _GROUP_OF:
            self._data_t[_GROUP_OF[typ]] = t
        name = "esc_telemetry" if typ.startswith("ESC_TELEMETRY_") else typ.lower()
        handler = getattr(self, f"_m_{name}", None)
        if handler is not None:
            out += [a for a in handler(msg, t) if a is not None]
        return out

    def tick(self, t: float | None = None) -> list[LiveAlert]:
        """Mesaj gelmese de çağrılır: bağlantı kaybını ve veri göndermeyen bağlantıyı tespit eder."""
        t = float(t if t is not None else time.time())
        hb_timeout = float(self._sec("live").get("heartbeat_timeout_s", 3.0))
        if self._last_hb is not None and t - self._last_hb > hb_timeout and not self._link_lost:
            self._link_lost = True
            a = self._alert(
                t,
                "LIVE_LINK_LOST",
                Severity.CRITICAL if self.armed else Severity.WARNING,
                f"{t - self._last_hb:.0f} sn'dir araçtan heartbeat gelmiyor (telemetri bağlantısı koptu).",
            )
            return [a] if a else []
        return [] if self._link_lost else self._missing_data(t)

    def _missing_data(self, t: float) -> list[LiveAlert]:
        """Heartbeat var ama kuralların beslendiği mesajlar yok: izleme sessizce kör kalmasın."""
        if self._data_from is None:
            return []
        wait = float(self._sec("live").get("no_data_timeout_s", 10.0))
        age = {g: t - max(self._data_t.get(g, self._data_from), self._data_from) for g in DATA_GROUPS}
        if min(age.values()) > wait:
            hint = (
                "PX4'te bu bağlantının MAVLink akış ayarını (MAV_n_MODE, MAV_n_RATE) denetleyin."
                if self.state.get("autopilot") == "px4"
                else "ArduPilot veriyi yalnızca istenince gönderir: yer istasyonunu açın veya --request-hz 4 ekleyin."
            )
            a = self._alert(t, "LIVE_NO_DATA", Severity.WARNING,
                            f"Araç bağlı ama telemetri verisi göndermiyor; hiçbir uyarı üretilemez. {hint}")  # fmt: skip
            return [a] if a else []
        # Seyrek gönderilen mesaj (PX4 telsizde 10 sn'de bir) birkaç kez kaybolabilir: daha uzun beklenir
        missing = {g for g, s in age.items() if s > 3 * wait}
        new, self._partial_noted = missing - self._partial_noted, missing
        if not new:
            return []
        self._last_alert.pop("LIVE_NO_DATA", None)
        a = self._alert(t, "LIVE_NO_DATA", Severity.INFO,
                        f"Araçtan gelmeyen veri: {', '.join(g for g in DATA_GROUPS if g in new)}. "
                        "Bunlara bağlı uyarılar üretilemez.")  # fmt: skip
        return [a] if a else []

    # ------------------------------------------------------------------ mesaj işleyiciler
    def _heartbeat(self, m: Any, t: float, sysid: int) -> list[LiveAlert]:
        if int(m.type) == MAV_TYPE_GCS or m.get_srcComponent() not in (1,):
            return []
        if self._vehicle_sys is None:
            self._vehicle_sys = sysid
            self.state["sysid"] = sysid
        if sysid != self._vehicle_sys:
            return []
        out: list[LiveAlert] = []
        if self._data_from is None or self._link_lost:
            self._data_from = t
        if self._link_lost:
            self._link_lost = False
            self._last_alert.pop("LIVE_LINK_LOST", None)
            a = self._alert(t, "LIVE_LINK_RESTORED", Severity.INFO, "Telemetri bağlantısı geri geldi.")
            if a:
                out.append(a)
        self._last_hb = t
        self._mav_type = int(m.type)
        ap = int(m.autopilot)
        self.state["autopilot"] = (
            "px4" if ap == PX4_AUTOPILOT else "ardupilot" if ap == AP_AUTOPILOT else str(ap)
        )
        was = self.armed
        self.state["armed"] = bool(int(m.base_mode) & MAV_STATE_ARMED_FLAG)
        self.state["custom_mode"] = int(m.custom_mode)
        if was != self.armed:
            self._spun.clear()
            a = self._alert(t, "LIVE_ARMED" if self.armed else "LIVE_DISARMED", Severity.INFO,
                            "Araç arm edildi." if self.armed else "Araç disarm edildi.")  # fmt: skip
            self._last_alert.pop("LIVE_DISARMED" if self.armed else "LIVE_ARMED", None)
            if a:
                out.append(a)
        if (
            not self._unsigned_noted
            and self.state.get("unsigned", 0) > 20
            and self.state.get("packets", 0) > 20
        ):
            self._unsigned_noted = True
            a = self._alert(
                t,
                "LIVE_UNSIGNED",
                Severity.INFO,
                "Telemetri paketleri imzasız (MAVLink2 imzalama kapalı veya MAVLink1 kullanılıyor). Telsiz "
                "frekansına erişen biri araca komut gönderebilir.",
            )
            if a:
                out.append(a)
        return out

    def _m_vibration(self, m: Any, t: float) -> list[LiveAlert | None]:
        warn, crit = vibration_limits(self.state.get("autopilot"), self.cfg)
        vmax = max(float(m.vibration_x), float(m.vibration_y), float(m.vibration_z))
        self.state["vibe"] = (
            round(float(m.vibration_x), 1),
            round(float(m.vibration_y), 1),
            round(float(m.vibration_z), 1),
        )
        w = self._w("vibe", float(self._sec("live").get("vibration_window_s", 3.0)))
        w.add(t, vmax)
        out: list[LiveAlert | None] = []
        if self.armed and w.covers(t):
            med = statistics.median_low(w.values())  # iki örnek varsa ikisi de yüksek olmalı
            if med > crit:
                out.append(self._alert(t, "LIVE_VIB_CRITICAL", Severity.CRITICAL,
                                       f"Titreşim çok yüksek: {med:.0f} m/s² (sınır {crit:.0f}). İnişi düşünün."))  # fmt: skip
            elif med > warn:
                out.append(self._alert(t, "LIVE_VIB_HIGH", Severity.WARNING,
                                       f"Titreşim yüksek: {med:.0f} m/s² (sınır {warn:.0f})."))  # fmt: skip
        clip = (int(m.clipping_0), int(m.clipping_1), int(m.clipping_2))
        if self._clip0 is None or not self.armed:
            self._clip0 = clip
        elif sum(clip) > sum(self._clip0):
            out.append(self._alert(t, "LIVE_VIB_CLIPPING", Severity.WARNING,
                                   f"İvmeölçer doyuma ulaşıyor (clipping {sum(clip) - sum(self._clip0)} kez artışla)."))  # fmt: skip
            self._clip0 = clip
        return out

    def _m_sys_status(self, m: Any, t: float) -> list[LiveAlert | None]:
        mv = int(m.voltage_battery)
        if mv <= 0 or mv == 65535:
            return []
        v = mv / 1000.0
        cur = float(m.current_battery) / 100.0 if int(m.current_battery) >= 0 else None
        rem = int(m.battery_remaining)
        self.state.update(voltage=round(v, 2), current=cur, remaining=rem if rem >= 0 else None)
        c = self._sec("battery")
        w = self._w("pack_v", float(c.get("low_cell_window_s", 2.0)))
        w.add(t, v)
        out: list[LiveAlert | None] = [self._update_cells(t, v, min(w.values()))]
        cells = self.state.get("cells")
        if cells:
            self.state["cell_v"] = round(v / cells, 2)
        if not (self.armed and w.covers(t, 0.5)):
            return out
        pack = statistics.median_high(w.values())  # iki örnek varsa ikisi de düşük olmalı
        med = pack / (cells or 1)
        if med < float(c.get("cell_impossible_v", 2.0)):
            out.append(self._alert(t, "LIVE_BAT_INVALID", Severity.INFO,
                                   f"Batarya voltajı ölçülmüyor ({pack:.1f} V okunuyor); batarya uyarıları üretilemez."))  # fmt: skip
            return out
        if not cells:
            return out
        warn, crit = float(c.get("cell_warn_v", 3.5)), float(c.get("cell_critical_v", 3.3))
        if self._other_cells and pack / self._other_cells < crit:
            out.append(self._cells_unsure(t, pack))
        if med < crit:
            out.append(self._alert(t, "LIVE_BAT_CRITICAL", Severity.CRITICAL,
                                   f"Hücre voltajı kritik: {med:.2f} V ({cells}S, paket {pack:.1f} V). Hemen inin."))  # fmt: skip
        elif med < warn:
            out.append(self._alert(t, "LIVE_BAT_LOW", Severity.WARNING,
                                   f"Hücre voltajı düşük: {med:.2f} V ({cells}S). Dönüşü planlayın."))  # fmt: skip
        return out

    def _update_cells(self, t: float, v: float, steady: float) -> LiveAlert | None:
        """Hücre sayısı: ayar > ölçülen hücreler > araç parametreleri > voltajdan tahmin.

        Tahmin, bağlanıldığında batarya dolu sayılarak yapılır ve yalnızca büyür: ``steady`` (son 2 sn'nin en
        düşük voltajı) hücre başına sınırı aşıyorsa paket daha büyüktür. Voltaj uçuşta düştüğü için küçülmez.
        """
        c = self._sec("battery")
        full = float(c.get("cell_full_v", 4.2))
        known = (
            int(c.get("cells") or 0) or self._measured_cells or cells_from_params(self._params, v, full) or 0
        )
        if known:
            self.state["cells"], self._other_cells = known, None
            return None
        n = cells_from_voltage(steady, full)
        if n is None or n <= int(self.state.get("cells") or 0):
            return None
        self.state["cells"], self._other_cells = n, None
        # Uçuş ortasında bağlanıldıysa 19.5 V, dolu 5S de boşalmış 6S de olabilir. Dururken belirsizlik yoktur:
        # yük altında olmayan 3.3 V'luk hücre tamamen boştur, araç zaten kalkamaz.
        other = next((k for k in COMMON_CELLS if k > n), None)
        if self.armed and other and v / other >= 3.0:
            self._other_cells = other
            return self._cells_unsure(t, v)
        return None

    def _cells_unsure(self, t: float, v: float) -> LiveAlert | None:
        n, other = int(self.state["cells"]), int(self._other_cells or 1)
        low = v / other < float(self._sec("battery").get("cell_critical_v", 3.3))
        if low:  # en kötü durum bir kez bildirilir ve bekleme süresine takılmaz
            self._other_cells = None
            self._last_alert.pop("LIVE_BAT_CELLS_UNSURE", None)
        return self._alert(
            t,
            "LIVE_BAT_CELLS_UNSURE",
            Severity.WARNING,
            f"Hücre sayısı kesin değil: {v:.1f} V paket {n}S ise {v / n:.2f} V/hücre, {other}S ise "
            f"{v / other:.2f} V/hücre{' (kritik)' if low else ''}. {n}S varsayılıyor; doğrusunu --cells ile verin.",
        )

    def _m_battery_status(self, m: Any, t: float) -> list[LiveAlert | None]:
        """Hücreleri tek tek ölçemeyen batarya monitörü paketin toplam voltajını ilk hücre alanına yazar."""
        if int(m.id) == 0:  # SYS_STATUS birinci bataryayı gösterir
            mv = [int(x) for x in (*m.voltages, *getattr(m, "voltages_ext", ())) if int(x) not in (0, 65535)]
            real = (
                mv and max(mv) <= 4500 and (len(mv) > 1 or mv[0] >= 2500)
            )  # tek ve çok düşük değer: boş giriş
            self._measured_cells = len(mv) if real else None
        return []

    def _m_param_value(self, m: Any, t: float) -> list[LiveAlert | None]:
        name = m.param_id if isinstance(m.param_id, str) else bytes(m.param_id).decode(errors="replace")
        name = name.rstrip("\0")
        if name in CELL_PARAMS:
            value = float(m.param_value)
            if self.state.get("autopilot") == "px4" and int(m.param_type) == MAV_PARAM_INT32:
                value = float(
                    struct.unpack("<i", struct.pack("<f", value))[0]
                )  # PX4 tamsayının bitlerini yollar
            self._params[name] = value
        return []

    def _m_gps_raw_int(self, m: Any, t: float) -> list[LiveAlert | None]:
        c = self._sec("gps")
        fix, sats = int(m.fix_type), int(m.satellites_visible)
        hdop = float(m.eph) / 100.0 if int(m.eph) not in (0, 65535) else None
        self.state.update(gps_fix=fix, sats=sats if sats != 255 else None, hdop=hdop)
        self._gps_seen = self._gps_seen or fix > 0
        if not self._gps_seen:  # 0 = GPS takılı değil; sonradan 0'a düşerse bağlantısı kopmuştur
            return []
        bad = fix < int(c.get("min_fix_type", 3)) or (sats != 255 and sats < int(c.get("min_sats_warn", 6)))
        w = self._w("gps_bad", float(c.get("min_bad_duration_s", 2.0)))
        w.add(t, 1.0 if bad else 0.0)
        if self.armed and w.covers(t) and min(w.values()) > 0:
            return [self._alert(t, "LIVE_GPS_BAD", Severity.CRITICAL if fix < 3 else Severity.WARNING,
                                f"GPS zayıf: fix {fix}, {sats} uydu" + (f", HDOP {hdop:.1f}" if hdop else "") + ".")]  # fmt: skip
        return []

    def _m_ekf_status_report(self, m: Any, t: float) -> list[LiveAlert | None]:
        """ArduPilot."""
        return self._ekf(
            t, m.velocity_variance, m.pos_horiz_variance, m.pos_vert_variance, m.compass_variance
        )

    def _m_estimator_status(self, m: Any, t: float) -> list[LiveAlert | None]:
        """PX4: yenilik testi oranları (1 = ölçüm reddedilir)."""
        return self._ekf(t, m.vel_ratio, m.pos_horiz_ratio, m.pos_vert_ratio, m.mag_ratio)

    def _ekf(self, t: float, *ratios: Any) -> list[LiveAlert | None]:
        c = self._sec("ekf")
        r = max((float(v) for v in ratios if math.isfinite(v)), default=0.0)
        self.state["ekf"] = round(r, 2)
        w = self._w("ekf", 1.0)
        w.add(t, r)
        if self.armed and w.covers(t) and min(w.values()) > float(c.get("ratio_warn", 1.0)):
            return [self._alert(t, "LIVE_EKF", Severity.CRITICAL,
                                f"EKF tutarsızlığı: varyans oranı {r:.2f} > 1. Konum tahmini güvenilmez; manuel moda hazır olun.")]  # fmt: skip
        if self.armed and w.covers(t) and min(w.values()) > 0.8:
            return [
                self._alert(t, "LIVE_EKF_ELEVATED", Severity.WARNING, f"EKF varyansı yükseliyor ({r:.2f}).")
            ]
        return []

    def _m_esc_telemetry(self, m: Any, t: float) -> list[LiveAlert | None]:
        """ArduPilot: ``ESC_TELEMETRY_1_TO_4``, ``_5_TO_8`` ... (32 ESC'ye kadar aynı biçim)."""
        first = int(m.get_type().split("_")[2])
        real = self._real_escs(first, m.temperature, m.rpm, m.voltage, m.count)
        return self._esc(
            t, {first + i: int(m.rpm[i]) for i in real}, {first + i: float(m.temperature[i]) for i in real}
        )

    def _m_esc_status(self, m: Any, t: float) -> list[LiveAlert | None]:
        """PX4: devir (ters dönen motorda eksi)."""
        first = int(m.index) + 1
        real = self._real_escs(first, m.rpm, m.voltage, m.current)
        return self._esc(t, {first + i: abs(int(m.rpm[i])) for i in real}, {})

    def _m_esc_info(self, m: Any, t: float) -> list[LiveAlert | None]:
        """PX4: sıcaklık (0.01 °C)."""
        first = int(m.index) + 1
        temp = {first + i: int(v) for i, v in enumerate(m.temperature) if first + i <= int(m.count)}
        return self._esc(t, {}, {k: v / 100.0 for k, v in temp.items() if v not in (0, INT16_MAX)})

    def _real_escs(self, first: int, *fields: Any) -> list[int]:
        """Mesajlar dörtlü gruptur; araçta olmayan ESC'lerin alanları hep sıfırdır."""
        known = self.state.get("esc_rpm", {})
        return [i for i in range(4) if first + i in known or any(f[i] for f in fields)]

    def _esc(self, t: float, rpm: dict[int, int], temp: dict[int, float]) -> list[LiveAlert | None]:
        c = self._sec("esc")
        rp = self.state["esc_rpm"] = {**self.state.get("esc_rpm", {}), **rpm}
        self.state["esc_temp"] = {**self.state.get("esc_temp", {}), **{k: round(v) for k, v in temp.items()}}
        warn, crit = float(c.get("temp_warn_c", 85.0)), float(c.get("temp_critical_c", 105.0))
        out: list[LiveAlert | None] = []
        for k, v in temp.items():
            w = self._w(f"esct{k}", float(c.get("temp_min_duration_s", 2.0)))
            w.add(t, v)
            if not w.covers(t, 0.5):
                continue
            if min(w.values()) > crit:
                out.append(self._alert(t, f"LIVE_ESC_TEMP_{k}", Severity.CRITICAL,
                                       f"ESC {k} sıcaklığı kritik: {v:.0f} °C."))  # fmt: skip
            elif min(w.values()) > warn:
                out.append(
                    self._alert(t, f"LIVE_ESC_TEMP_{k}", Severity.WARNING, f"ESC {k} sıcak: {v:.0f} °C.")
                )
        pmax = float(self._sec("motors").get("pwm_max", 2000.0))
        idle = 1000.0 + float(c.get("dropout_min_output", 0.2)) * (pmax - 1000.0)
        # en düşük devir istenen motor (hızlı alçalma) durmuş sayılmaz
        commands = zip(MOTOR_OUTPUTS.get(self._mav_type or 0, ()), self.state.get("motors", []), strict=False)
        low = {k for k, pwm in commands if 0 < pwm < idle}
        stopped = []
        if self.armed:
            self._spun |= {k for k, v in rpm.items() if v > 500}
        never = self._never_spun()
        for k, v in rpm.items():
            for name, group, span in (
                ("esc0", self._spun, float(c.get("dropout_min_s", 0.3))),
                ("esc_start", never, float(c.get("motor_start_s", 3.0))),
            ):
                w = self._w(f"{name}_{k}", span)
                w.add(t, 1.0 if v == 0 and k in group and k not in low else 0.0)
                if w.covers(t) and min(w.values()) > 0:  # telemetride tek bir eksik örnek motor durması değil
                    stopped.append(k)
        if self.armed and stopped and sum(v > 500 for v in rp.values()) >= 2:
            out.append(self._alert(t, "LIVE_ESC_DROPOUT", Severity.CRITICAL,
                                   f"Motor {', '.join(map(str, stopped))} durdu (RPM 0), diğerleri dönüyor."))  # fmt: skip
        return out

    def _never_spun(self) -> set[int]:
        """Arm'dan beri hiç dönmeyen motorlar: dönen ESC, araçtaki motor sayısından az olmalı.

        Hexada 7-8 gibi boş yuvalar da hep 0 devir gösterir; dönen motor sayısı tamsa bunlar motor değildir.
        Motorlar 5'ten başlayan ESC'lere bağlıysa (AUX çıkışları) dönmeyen de o grupta aranır.
        """
        motors = MOTOR_OUTPUTS.get(self._mav_type or 0, ())
        if not self._spun or len(self._spun) >= len(motors):
            return set()
        first = (min(self._spun) - 1) // 4 * 4
        expected = {first + k for k in motors}
        return expected - self._spun if self._spun <= expected else set()

    def _m_servo_output_raw(self, m: Any, t: float) -> list[LiveAlert | None]:
        channels = MOTOR_OUTPUTS.get(self._mav_type or 0, ())
        if not channels or int(m.port) != 0:  # port 1: 17. ve sonraki çıkışlar (PX4'te AUX)
            return []
        c = self._sec("motors")
        outs = [int(getattr(m, f"servo{i}_raw", 0)) for i in channels]
        self.state["motors"] = outs
        pmax = float(c.get("pwm_max", 2000.0))
        sat = any(o >= pmax - float(c.get("saturation_margin_pwm", 50)) for o in outs if o > 0)
        w = self._w("sat", 10.0)
        w.add(t, 1.0 if sat else 0.0)
        if (
            self.armed
            and w.covers(t)
            and w.frac_above(0.5) > max(0.2, float(c.get("saturation_fraction_warn", 0.02)))
        ):
            return [self._alert(t, "LIVE_MOT_SATURATION", Severity.WARNING,
                                f"Motorlar doyumda (son 10 sn'nin %{w.frac_above(0.5) * 100:.0f} kadarı). İtki payı kalmadı.")]  # fmt: skip
        return []

    def _m_power_status(self, m: Any, t: float) -> list[LiveAlert | None]:
        vcc = int(m.Vcc) / 1000.0
        if vcc < VCC_NOT_MEASURED_V:
            return []
        self.state["vcc"] = round(vcc, 2)
        c = self._sec("power")
        low, high = float(c.get("vcc_min", 4.8)), float(c.get("vcc_max", 5.5))
        if not low <= vcc <= high:
            return [
                self._alert(
                    t,
                    "LIVE_VCC",
                    Severity.WARNING,
                    f"Uçuş kontrolcüsü besleme voltajı {vcc:.2f} V (normal {low}–{high} V).",
                )
            ]
        return []

    def _m_attitude(self, m: Any, t: float) -> list[LiveAlert | None]:
        r, p = math.degrees(float(m.roll)), math.degrees(float(m.pitch))
        self.state["roll"], self.state["pitch"] = round(r, 1), round(p, 1)
        if self.armed and max(abs(r), abs(p)) > float(self._sec("live").get("tilt_critical_deg", 70.0)):
            return [
                self._alert(
                    t, "LIVE_ATT_TILT", Severity.CRITICAL, f"Aşırı eğim: roll {r:.0f}°, pitch {p:.0f}°."
                )
            ]
        return []

    def _m_global_position_int(self, m: Any, t: float) -> list[LiveAlert | None]:
        self.state["alt_rel"] = round(int(m.relative_alt) / 1000.0, 1)
        return []

    def _m_statustext(self, m: Any, t: float) -> list[LiveAlert | None]:
        sev = int(m.severity)
        text = m.text if isinstance(m.text, str) else bytes(m.text).decode(errors="replace")
        text = text.rstrip("\x00").strip()
        if sev <= 3 and text:  # EMERGENCY..ERROR
            # Arm denetimleri ("PreArm: ...") yerdeyken kritik önemle gelir; uçuşta bir acil durum değildir
            level = Severity.CRITICAL if sev <= 2 and self.armed else Severity.WARNING
            return [self._alert(t, "LIVE_STATUSTEXT", level, f"Araç mesajı: {text}", key=text)]
        return []


def run(
    connection: str,
    cfg: dict[str, Any] | None = None,
    baud: int = 57600,
    duration_s: float | None = None,
    record: str | None = None,
    on_update: Any = None,
    request_hz: int | None = None,
) -> LiveMonitor:
    """Bağlantıyı açar ve ``duration_s`` (None: Ctrl+C'ye kadar) boyunca mesajları izler.

    ``on_update(monitor, yeni_uyarılar)`` her mesaj grubundan sonra çağrılır (arayüz güncellemesi için).
    ``record`` verilirse ham akış .tlog olarak kaydedilir. ``request_hz`` verilirse araçtan veri akışları bu
    hızda istenir (ArduPilot); verilmezse yalnızca dinlenir, araca hiçbir paket gönderilmez.
    """
    mon = LiveMonitor(cfg=cfg or {})
    replay = Path(connection).is_file() or connection.lower().endswith(".tlog")
    if replay and request_hz:
        raise ValueError("kayıt yeniden oynatılırken araçtan veri istenemez (--request-hz)")
    messages = _replay(connection) if replay else _receive(connection, baud, request_hz)
    rec: BinaryIO | None = None
    t_start = time.time()
    try:
        for msg in messages:
            if record and rec is None:  # bağlantı açılamadıysa boş kayıt dosyası bırakma
                rec = open(record, "wb")  # noqa: SIM115 — döngü boyunca açık kalır
            if rec is not None and msg is not None:
                # .tlog biçimi: 8 bayt büyük endian µs zaman damgası + ham paket
                ts_us = int(float(getattr(msg, "_timestamp", 0.0) or time.time()) * 1e6)
                rec.write(struct.pack(">Q", ts_us) + bytes(msg.get_msgbuf()))
            if replay:  # yeniden oynatma: kayıttaki zaman damgaları kullanılır
                ts = float(getattr(msg, "_timestamp", 0.0))
                new = mon.tick(ts) + mon.feed(msg, ts)  # önce: önceki heartbeat'ten bu yana kopma var mı?
            else:
                new = (mon.feed(msg) if msg is not None else []) + mon.tick()
            if on_update is not None:
                on_update(mon, new)
            if duration_s is not None and time.time() - t_start >= duration_s:
                break
    except KeyboardInterrupt:
        pass
    finally:
        messages.close()
        if rec is not None:
            rec.close()
    return mon


def _replay(path: str) -> Generator[Any, None, None]:
    from fla.parsers.tlog import read_tlog

    yield from read_tlog(path)


def _open(connection: str, baud: int) -> Any:
    from pymavlink import mavutil

    sysid, compid = GCS_IDS
    conn = mavutil.mavlink_connection(connection, baud=baud, dialect="ardupilotmega", robust_parsing=True,
                                      source_system=sysid, source_component=compid, retries=1)  # fmt: skip

    def closed() -> None:
        raise ConnectionResetError("karşı uç bağlantıyı kapattı")

    # pymavlink kapanan TCP bağlantısında beklemeden boş döner ve her okumada stdout'a satır yazar
    conn.handle_eof = conn.handle_disconnect = closed
    return conn


def _receive(connection: str, baud: int, request_hz: int | None = None) -> Generator[Any, None, None]:
    """Canlı bağlantıdan mesaj üretir; 0,2 sn içinde mesaj gelmezse (veya bozuk bayt gelirse) ``None``.

    İlk bağlantı kurulamazsa ``OSError``. Sonradan kapanan bağlantı yeniden kurulana kadar denenir; bu sırada
    ``None`` üretilir ki bağlantı kaybı bildirilsin.

    ``request_hz`` verilirse aracın ilk heartbeat'inde ve veri kesildikçe ``REQUEST_DATA_STREAM`` gönderilir.
    Heartbeat gönderilmez: araç bu programı yer istasyonu sanıp GCS failsafe'ini ertelememeli.
    """
    conn = _open(connection, baud)
    vehicle: int | None = None
    waiting_since = -math.inf
    try:
        while True:
            try:
                if conn is None:
                    conn = _open(connection, baud)
                    waiting_since = -math.inf
                msg = conn.recv_match(blocking=True, timeout=0.2)
            except OSError:
                if conn is not None:
                    conn.close()
                conn = None
                yield None
                time.sleep(RECONNECT_S)
                continue
            if request_hz and msg is not None:
                typ, now = msg.get_type(), time.monotonic()
                if typ in _GROUP_OF and msg.get_srcSystem() == vehicle:
                    waiting_since = now
                elif typ == "HEARTBEAT" and msg.get_srcComponent() == 1 and int(msg.type) != MAV_TYPE_GCS:
                    vehicle = vehicle or msg.get_srcSystem()
                    if msg.get_srcSystem() == vehicle and now - waiting_since > REQUEST_RETRY_S:
                        conn.mav.request_data_stream_send(vehicle, 1, ALL_STREAMS, request_hz, 1)
                        waiting_since = now
            # None da iletilir: yalnızca gürültü gelen hatta da bağlantı kaybı denetlenmeli
            yield None if msg is not None and msg.get_type() == "BAD_DATA" else msg
    finally:
        if conn is not None:
            conn.close()
