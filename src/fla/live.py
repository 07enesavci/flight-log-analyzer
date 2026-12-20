"""Canlı MAVLink telemetri izleme: uçuş sırasında anlık uyarılar.

Telemetri akışı (UDP, TCP veya seri port) okunur ve log analizindeki kuralların canlı sürümleri kayan
pencerelerle uygulanır: titreşim, clipping, hücre voltajı, GPS, EKF, ESC sıcaklığı, motor doyumu, Vcc,
bağlantı kaybı ve imzasız paketler. Kural motoru (:class:`LiveMonitor`) bağlantıdan bağımsızdır; mesajlar
``feed`` ile verilir. Böylece kayıtlı bir ``.tlog`` dosyası da aynı kurallarla "yeniden oynatılabilir".

Örnek bağlantılar: ``udpin:0.0.0.0:14550`` (SITL / telsiz köprüsü), ``tcp:127.0.0.1:5760``,
``COM5`` veya ``/dev/ttyUSB0`` (``--baud 57600``), ``ucus.tlog`` (yeniden oynatma).
"""

from __future__ import annotations

import math
import struct
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from fla.models import Severity

AP_AUTOPILOT, PX4_AUTOPILOT = 3, 12
MAV_STATE_ARMED_FLAG = 128  # MAV_MODE_FLAG_SAFETY_ARMED
MAV_TYPE_GCS = 6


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


class _Window:
    """Zaman pencereli değer kuyruğu."""

    def __init__(self, span_s: float) -> None:
        self.span = span_s
        self.q: deque[tuple[float, float]] = deque()

    def add(self, t: float, v: float) -> None:
        self.q.append((t, v))
        while self.q and self.q[0][0] < t - self.span:
            self.q.popleft()

    def values(self) -> list[float]:
        return [v for _, v in self.q]

    def covers(self, t: float, frac: float = 0.8) -> bool:
        """Pencere yeterince dolu mu (ilk örnek en az span·frac önce mi)?"""
        return bool(self.q) and t - self.q[0][0] >= self.span * frac

    def median(self) -> float | None:
        v = sorted(self.values())
        return v[len(v) // 2] if v else None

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

    # ------------------------------------------------------------------ yardımcılar
    def _w(self, name: str, span: float) -> _Window:
        if name not in self._win:
            self._win[name] = _Window(span)
        return self._win[name]

    def _sec(self, name: str) -> dict[str, Any]:
        v = self.cfg.get(name, {})
        return v if isinstance(v, dict) else {}

    def _alert(self, t: float, code: str, sev: Severity, msg: str) -> LiveAlert | None:
        last = self._last_alert.get(code)
        if last is not None and t - last < self.cooldown_s:
            return None
        self._last_alert[code] = t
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
        typ = msg.get_type()
        sysid = msg.get_srcSystem()
        out: list[LiveAlert] = []
        self.state["packets"] = self.state.get("packets", 0) + 1
        buf = msg.get_msgbuf() if hasattr(msg, "get_msgbuf") else None
        if buf and buf[0] == 0xFD and not (buf[2] & 0x01):
            self.state["unsigned"] = self.state.get("unsigned", 0) + 1
        if typ == "HEARTBEAT":
            out += self._heartbeat(msg, t, sysid)
        if self._vehicle_sys is not None and sysid != self._vehicle_sys:
            return out  # başka sistemlerin (GCS, diğer araçlar) telemetrisi bu aracın durumu değil
        handler = getattr(self, f"_m_{typ.lower()}", None)
        if handler is not None:
            out += [a for a in handler(msg, t) if a is not None]
        return out

    def tick(self, t: float | None = None) -> list[LiveAlert]:
        """Mesaj gelmese de çağrılır: bağlantı kaybını tespit eder."""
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
        return []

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
        if self._link_lost:
            self._link_lost = False
            self._last_alert.pop("LIVE_LINK_LOST", None)
            a = self._alert(t, "LIVE_LINK_RESTORED", Severity.INFO, "Telemetri bağlantısı geri geldi.")
            if a:
                out.append(a)
        self._last_hb = t
        ap = int(m.autopilot)
        self.state["autopilot"] = (
            "px4" if ap == PX4_AUTOPILOT else "ardupilot" if ap == AP_AUTOPILOT else str(ap)
        )
        was = self.armed
        self.state["armed"] = bool(int(m.base_mode) & MAV_STATE_ARMED_FLAG)
        self.state["custom_mode"] = int(m.custom_mode)
        if was != self.armed:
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
                "Telemetri paketleri imzasız (MAVLink2 imzalama kapalı). Telsiz frekansına erişen biri araca komut "
                "gönderebilir.",
            )
            if a:
                out.append(a)
        return out

    def _m_vibration(self, m: Any, t: float) -> list[LiveAlert | None]:
        c = self._sec("vibration")
        px4 = self.state.get("autopilot") == "px4"
        warn = float(c.get("px4_warn", 10.0) if px4 else c.get("warn", 30.0))
        crit = float(c.get("px4_critical", 20.0) if px4 else c.get("critical", 60.0))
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
            med = w.median() or 0.0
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
        cells = int(c.get("cells") or 0) or self.state.get("cells")
        if not cells:
            cells = max(1, math.ceil(v / 4.25))
            if v / cells < 3.0:
                return []
            self.state["cells"] = cells
        w = self._w("cellv", float(c.get("low_cell_window_s", 2.0)))
        w.add(t, v / cells)
        self.state["cell_v"] = round(v / cells, 2)
        if not (self.armed and w.covers(t, 0.5)):
            return []
        med = w.median() or 99.0
        warn, crit = float(c.get("cell_warn_v", 3.5)), float(c.get("cell_critical_v", 3.3))
        if med < crit:
            return [self._alert(t, "LIVE_BAT_CRITICAL", Severity.CRITICAL,
                                f"Hücre voltajı kritik: {med:.2f} V ({cells}S, paket {med * cells:.1f} V). Hemen inin.")]  # fmt: skip
        if med < warn:
            return [self._alert(t, "LIVE_BAT_LOW", Severity.WARNING,
                                f"Hücre voltajı düşük: {med:.2f} V ({cells}S). Dönüşü planlayın.")]  # fmt: skip
        return []

    def _m_gps_raw_int(self, m: Any, t: float) -> list[LiveAlert | None]:
        c = self._sec("gps")
        fix, sats = int(m.fix_type), int(m.satellites_visible)
        hdop = float(m.eph) / 100.0 if int(m.eph) not in (0, 65535) else None
        self.state.update(gps_fix=fix, sats=sats if sats != 255 else None, hdop=hdop)
        bad = fix < int(c.get("min_fix_type", 3)) or (sats != 255 and sats < int(c.get("min_sats_warn", 6)))
        w = self._w("gps_bad", float(c.get("min_bad_duration_s", 2.0)))
        w.add(t, 1.0 if bad else 0.0)
        if self.armed and w.covers(t) and min(w.values()) > 0:
            return [self._alert(t, "LIVE_GPS_BAD", Severity.CRITICAL if fix < 3 else Severity.WARNING,
                                f"GPS zayıf: fix {fix}, {sats} uydu" + (f", HDOP {hdop:.1f}" if hdop else "") + ".")]  # fmt: skip
        return []

    def _m_ekf_status_report(self, m: Any, t: float) -> list[LiveAlert | None]:
        c = self._sec("ekf")
        r = max(float(m.velocity_variance), float(m.pos_horiz_variance), float(m.pos_vert_variance),
                float(m.compass_variance))  # fmt: skip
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

    def _esc_temps(self, m: Any, t: float) -> list[LiveAlert | None]:
        c = self._sec("esc")
        temps = [int(x) for x in m.temperature]
        rpm = [int(x) for x in m.rpm]
        base = 0 if m.get_type().endswith("1_TO_4") else 4 if m.get_type().endswith("5_TO_8") else 8
        esc = dict(self.state.get("esc_temp", {}))
        esc.update({base + i + 1: v for i, v in enumerate(temps)})
        self.state["esc_temp"] = esc
        rp = dict(self.state.get("esc_rpm", {}))
        rp.update({base + i + 1: v for i, v in enumerate(rpm)})
        self.state["esc_rpm"] = rp
        warn, crit = float(c.get("temp_warn_c", 85.0)), float(c.get("temp_critical_c", 105.0))
        out: list[LiveAlert | None] = []
        for k, v in esc.items():
            w = self._w(f"esct{k}", float(c.get("temp_min_duration_s", 2.0)))
            w.add(t, float(v))
            if w.covers(t, 0.5) and min(w.values()) > crit:
                out.append(
                    self._alert(
                        t, f"LIVE_ESC_TEMP_{k}", Severity.CRITICAL, f"ESC {k} sıcaklığı kritik: {v} °C."
                    )
                )
            elif w.covers(t, 0.5) and min(w.values()) > warn:
                out.append(self._alert(t, f"LIVE_ESC_TEMP_{k}", Severity.WARNING, f"ESC {k} sıcak: {v} °C."))
        if self.armed and rp:
            spinning = [v for v in rp.values() if v > 500]
            stopped = [k for k, v in rp.items() if v == 0]
            if spinning and stopped and len(spinning) >= 2:
                out.append(self._alert(t, "LIVE_ESC_DROPOUT", Severity.CRITICAL,
                                       f"Motor {', '.join(map(str, stopped))} durdu (RPM 0), diğerleri dönüyor."))  # fmt: skip
        return out

    _m_esc_telemetry_1_to_4 = _esc_temps
    _m_esc_telemetry_5_to_8 = _esc_temps

    def _m_servo_output_raw(self, m: Any, t: float) -> list[LiveAlert | None]:
        c = self._sec("motors")
        n = int(c.get("motor_count", 0) or 0) or int(self.state.get("motor_count", 0) or 0) or 4
        outs = [int(getattr(m, f"servo{i}_raw")) for i in range(1, n + 1)]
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
                                f"Motorlar doyumda (son 10 sn'nin %{w.frac_above(0.5) * 100:.0f}'i). İtki payı kalmadı.")]  # fmt: skip
        return []

    def _m_power_status(self, m: Any, t: float) -> list[LiveAlert | None]:
        vcc = int(m.Vcc) / 1000.0
        if vcc <= 0:
            return []
        self.state["vcc"] = round(vcc, 2)
        c = self._sec("power")
        if vcc < float(c.get("vcc_min", 4.8)) or vcc > float(c.get("vcc_max", 5.3)):
            return [
                self._alert(
                    t,
                    "LIVE_VCC",
                    Severity.WARNING,
                    f"Uçuş kontrolcüsü besleme voltajı {vcc:.2f} V (normal 4.8–5.3 V).",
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
            self._last_alert.pop("LIVE_STATUSTEXT", None)  # farklı mesajlar bastırılmasın
            return [self._alert(t, "LIVE_STATUSTEXT", Severity.CRITICAL if sev <= 2 else Severity.WARNING,
                                f"Araç mesajı: {text}")]  # fmt: skip
        return []


def run(
    connection: str,
    cfg: dict[str, Any] | None = None,
    baud: int = 57600,
    duration_s: float | None = None,
    record: str | None = None,
    on_update: Any = None,
) -> LiveMonitor:
    """Bağlantıyı açar ve ``duration_s`` (None: Ctrl+C'ye kadar) boyunca mesajları izler.

    ``on_update(monitor, yeni_uyarılar)`` her mesaj grubundan sonra çağrılır (arayüz güncellemesi için).
    ``record`` verilirse ham akış .tlog olarak kaydedilir.
    """
    from pymavlink import mavutil

    mon = LiveMonitor(cfg=cfg or {})
    is_file = connection.lower().endswith((".tlog", ".tlog.gz"))
    conn = mavutil.mavlink_connection(connection, baud=baud, dialect="ardupilotmega", robust_parsing=True)
    rec = open(record, "wb") if record else None  # noqa: SIM115 — döngü boyunca açık kalır
    t_start = time.time()
    try:
        while duration_s is None or time.time() - t_start < duration_s:
            msg = conn.recv_match(blocking=not is_file, timeout=0.2)
            if msg is not None and msg.get_type() == "BAD_DATA":
                continue
            if rec is not None and msg is not None:
                # .tlog biçimi: 8 bayt büyük endian µs zaman damgası + ham paket
                ts_us = int(float(getattr(msg, "_timestamp", 0.0) or time.time()) * 1e6)
                rec.write(struct.pack(">Q", ts_us) + bytes(msg.get_msgbuf()))
            if is_file:  # yeniden oynatma: kayıttaki zaman damgaları kullanılır
                if msg is None:
                    break
                ts = float(getattr(msg, "_timestamp", 0.0))
                new = mon.tick(ts) + mon.feed(msg, ts)  # önce: önceki heartbeat'ten bu yana kopma var mı?
            else:
                new = (mon.feed(msg) if msg is not None else []) + mon.tick()
            if on_update is not None:
                on_update(mon, new)
    except KeyboardInterrupt:
        pass
    finally:
        if rec is not None:
            rec.close()
        conn.close()
    return mon
