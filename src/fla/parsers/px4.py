"""PX4 ULog (.ulg) → FlightLog.

PX4 sürümleri arasında konu (topic) ve alan adları değiştiği için her tablo
için birden fazla aday denenir (ör. ``vehicle_gps_position`` / ``sensor_gps``,
``lat`` (int, 1e-7) / ``latitude_deg`` (double)).
"""

from __future__ import annotations

import itertools
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fla.models import FlightLog
from fla.parsers.attitude import align_tilt_target
from fla.parsers.health import SensorRecord, sensor_health
from fla.parsers.timestamps import MAX_EDGE_DEV_S, valid_times
from fla.parsers.unknown import known_dop, not_minus_one
from fla.tables import MODE_REASONS, MOTORS_BY_MAV_TYPE, PX4_NAV_STATES

log = logging.getLogger(__name__)

TOPICS = [
    "vehicle_attitude", "vehicle_attitude_setpoint", "vehicle_gps_position", "sensor_gps", "battery_status",
    "actuator_motors", "actuator_outputs", "sensor_combined", "vehicle_magnetometer", "sensor_mag", "estimator_status",
    "estimator_innovation_test_ratios", "system_power", "vehicle_status", "vehicle_command", "vehicle_air_data", "input_rc",
    "vehicle_imu_status", "vehicle_local_position", "failsafe_flags", "vehicle_land_detected", "mission",
    "esc_status", "sensor_accel_fifo", "airspeed_validated", "airspeed", "tecs_status",
    "sensors_status_imu", "sensors_status_baro", "sensors_status_mag",
]  # fmt: skip
# Sensör sağlığı: (tür, konu, alan adlarının öneki)
HEALTH_SOURCES = [
    ("accel", "sensors_status_imu", "accel_"),
    ("gyro", "sensors_status_imu", "gyro_"),
    ("baro", "sensors_status_baro", ""),
    ("mag", "sensors_status_mag", ""),
]
# "LOW BATTERY, RETURN TO LAND ADVISED", "DANGEROUS BATTERY LEVEL", "Critical battery level!, landing"
BATTERY_ALERT = re.compile(
    r"\b(low|critical|dangerous(ly)?|emergency)\b.*\bbattery\b|\bbattery\b.*\b(low|critical|dangerous)\b",
    re.I,
)
# Eylemsiz uyarı: "... ADVISED" veya yalnızca "Low battery level" (düşük seviye hiçbir ayarda eylem başlatmaz)
BATTERY_ADVICE = re.compile(r"\badvised\b|(?<!dangerously )\blow battery level\W*$", re.I)
# Mod değiştiren MAVLink komutları: eve dön, in, kalk, hassas iniş, yörünge, VTOL kalkış, mod seç, konuma git, görevi başlat
MODE_COMMANDS = {20, 21, 22, 23, 34, 35, 84, 176, 192, 252, 300}
MODE_COMMAND_DELAY_S = 1.5  # araç durumu seyrek kaydedilir: mod değişikliği komuttan biraz sonra görünür
MOTOR_MAX_HZ = 50.0  # bazı loglarda motor komutu 400 Hz kaydedilir; denge ve doyum için bu kadarı yeter


class PX4ParseError(ValueError):
    pass


def _px4_accel_fifo(tp: Any, t0: int, batch_len: int = 1024, max_batches: int = 600) -> pd.DataFrame | None:
    """``sensor_accel_fifo`` (yüksek hızlı ham ivme) → ArduPilot batch sampler ile aynı ``imu_batch`` tablosu.

    Her mesaj ``samples`` (≤32) örnek taşır; son örneğin zamanı ``timestamp_sample``, aralık ``dt`` µs.
    Kesintisiz örnek dizileri ``batch_len`` uzunluğunda parçalara bölünür; zaman boşluğu bir parçayı keser.
    """
    _, ff = tp.get("sensor_accel_fifo")
    if ff is None or not {"dt", "x[0]", "y[0]", "z[0]"} <= set(ff):
        return None
    n = len(ff["timestamp"])
    if n < 8:
        return None
    samples = np.asarray(ff.get("samples", np.full(n, 32)), dtype=np.int64)
    dt = np.asarray(ff["dt"], dtype=np.float64)  # µs
    scale = np.asarray(ff.get("scale", np.ones(n)), dtype=np.float64)
    ts = np.asarray(ff.get("timestamp_sample", ff["timestamp"]), dtype=np.float64)
    width = sum(1 for k in ff if k.startswith("x["))
    ok = (samples > 0) & (samples <= width) & (dt > 0) & np.isfinite(dt)
    if not ok.any():
        return None
    rate_all = 1e6 / dt
    rate = float(np.median(rate_all[ok]))
    ok &= np.abs(rate_all / rate - 1) < 0.05  # farklı örnekleme hızındaki mesajları at
    cols = {}
    for ax in "xyz":
        cols[ax] = np.column_stack([np.asarray(ff[f"{ax}[{i}]"], dtype=np.float64) for i in range(width)])
    xs, ys, zs, tt = [], [], [], []
    for i in np.flatnonzero(ok):
        m = int(samples[i])
        # örnek zamanları: son örnek timestamp_sample'da, öncekiler dt aralıkla geriye
        tt.append((ts[i] - t0) / 1e6 - (m - 1 - np.arange(m)) * dt[i] / 1e6)
        xs.append(cols["x"][i, :m] * scale[i])
        ys.append(cols["y"][i, :m] * scale[i])
        zs.append(cols["z"][i, :m] * scale[i])
    t = np.concatenate(tt)
    acc = np.column_stack([np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)])
    # kesintisiz parçalar (boşluk > 1.5 örnek aralığı) → batch_len'lik batch'ler
    gap = np.flatnonzero(np.diff(t) > 1.5 / rate) + 1
    bounds = np.concatenate([[0], gap, [len(t)]])
    starts = [s for a, b in itertools.pairwise(bounds) for s in range(a, b - batch_len + 1, batch_len)]
    if not starts:
        return None
    if len(starts) > max_batches:
        starts = [starts[j] for j in np.linspace(0, len(starts) - 1, max_batches).round().astype(int)]
    idx = (np.asarray(starts)[:, None] + np.arange(batch_len)[None, :]).reshape(-1)
    return pd.DataFrame(
        {"batch": np.repeat(np.arange(len(starts), dtype=np.int32), batch_len),
         "acc_x": acc[idx, 0].astype(np.float32), "acc_y": acc[idx, 1].astype(np.float32),
         "acc_z": acc[idx, 2].astype(np.float32), "rate": np.float32(rate)},
        index=pd.Index(t[idx], name="t"),
    )  # fmt: skip


_ESC_FIELD = re.compile(r"^esc\[(\d+)\]\.esc_(rpm|voltage|current|temperature)$")


def _px4_esc(tp: Any, t0: int) -> pd.DataFrame | None:
    """``esc_status`` (esc[k].esc_rpm, ...) → uzun biçim ESC tablosu (inst, rpm, volt, curr, temp)."""
    _, es = tp.get("esc_status")
    if es is None:
        return None
    per: dict[int, dict[str, np.ndarray]] = {}
    for key, arr in es.items():
        m = _ESC_FIELD.match(key)
        if m:
            name = {"rpm": "rpm", "voltage": "volt", "current": "curr", "temperature": "temp"}[m.group(2)]
            per.setdefault(int(m.group(1)), {})[name] = np.asarray(arr, dtype=np.float64)
    if not per:
        return None
    count = int(np.max(es["esc_count"])) if "esc_count" in es else len(per)
    t = (es["timestamp"].astype(np.float64) - t0) / 1e6
    parts = []
    for k in sorted(per):
        if k >= max(count, 1):
            continue  # kullanılmayan esc_report yuvaları
        d = per[k]
        parts.append(pd.DataFrame({"inst": k, **d}, index=pd.Index(t, name="t")))
    if not parts:
        return None
    return pd.concat(parts).sort_index(kind="stable")


def _q_to_euler(q0: np.ndarray, q1: np.ndarray, q2: np.ndarray, q3: np.ndarray) -> tuple[np.ndarray, ...]:
    roll = np.degrees(np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1**2 + q2**2)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1)))
    yaw = np.degrees(np.arctan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2**2 + q3**2))) % 360
    return roll, pitch, yaw


def _hp_rms(x: np.ndarray, fs: float, fc: float = 5.0, smooth_s: float = 0.5) -> np.ndarray:
    """ArduPilot VIBE benzeri metrik: yüksek geçiren (fc) filtre sonrası kayan RMS."""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, filtfilt

    if len(x) < 30 or fs <= 2 * fc:
        return np.full(len(x), np.nan)
    b, a = butter(2, fc / (fs / 2), btype="high")
    hp = filtfilt(b, a, x - np.mean(x))
    # kayan toplam, büyük değerlerden sonra yuvarlama hatasıyla sıfırın çok az altına inebilir
    return np.sqrt(np.maximum(uniform_filter1d(hp**2, max(3, int(smooth_s * fs))), 0.0))


class _Topics:
    """ULog konuları; zaman damgası bozulmuş kayıtlar ayıklanmıştır. ``span``: kayıtların ilk/son zamanı (µs)."""

    def __init__(self, ulog: Any) -> None:
        self.by_name: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        for d in ulog.data_list:
            self.by_name[(d.name, d.multi_id)] = _rows(d.data, valid_times(d.data["timestamp"] / 1e6))
        times = [d["timestamp"].astype(np.int64) for d in self.by_name.values() if len(d["timestamp"])]
        # Kısa konularda komşuluk denetimi yapılamaz; zaman aralığını uzun konular belirler
        ref = np.concatenate([t for t in times if len(t) > 11] or times or [np.zeros(1, dtype=np.int64)])
        self.span = (int(np.min(ref)), int(np.max(ref)))
        rows = {key: _rows(data, self.in_span(data["timestamp"])) for key, data in self.by_name.items()}
        self.by_name = {key: data for key, data in rows.items() if len(data["timestamp"])}

    def in_span(self, ts: Any) -> Any:
        """Zaman damgaları (µs) logun kapsadığı süreyle bağdaşıyor mu?"""
        t = np.asarray(ts, dtype=np.float64)
        return (t >= self.span[0] - MAX_EDGE_DEV_S * 1e6) & (t <= self.span[1] + MAX_EDGE_DEV_S * 1e6)

    def get(self, *names: str, multi_id: int = 0) -> tuple[str, dict[str, np.ndarray]] | tuple[None, None]:
        for n in names:
            if (n, multi_id) in self.by_name:
                return n, self.by_name[(n, multi_id)]
        return None, None

    def instances(self, name: str) -> list[int]:
        return sorted(m for (n, m) in self.by_name if n == name)


def _rows(d: dict[str, np.ndarray], ok: np.ndarray) -> dict[str, np.ndarray]:
    return d if ok.all() else {k: v[ok] for k, v in d.items()}


def _frame(d: dict[str, np.ndarray], t0: int, cols: dict[str, Any]) -> pd.DataFrame:
    t = (d["timestamp"].astype(np.float64) - t0) / 1e6
    out = {}
    for k, v in cols.items():
        if v is None:
            continue
        out[k] = np.asarray(v, dtype=np.float64)
    df = pd.DataFrame(out, index=pd.Index(t, name="t"))
    return df[~df.index.duplicated(keep="last")].sort_index()


def _numbers(values: Any) -> dict[str, float]:
    """Parametreler; türü bozulmuş olanların değeri pyulog'dan ham bayt olarak gelir, onlar atlanır."""
    return {k: float(v) for k, v in values if isinstance(v, (int, float))}


def _field(d: dict[str, np.ndarray], *names: str) -> np.ndarray | None:
    for n in names:
        if n in d:
            return d[n]
    return None


def _activity(d: dict[str, np.ndarray], k: int) -> tuple[float, float]:
    """``k`` numaralı çıkış ne kadar oynuyor? Motorlar sürekli değişir; yardımcı çıkışlar arm'da bir kez sıçrar."""
    v = d.get(f"output[{k}]")
    v = v[np.isfinite(v)] if v is not None else np.zeros(0)
    if len(v) < 2:
        return 0.0, 0.0
    return float(np.median(np.abs(np.diff(v)))), float(np.std(v))


def _motor_table(
    tp: _Topics, params: dict[str, float], t0: int
) -> tuple[pd.DataFrame | None, tuple[float, float]]:
    """Motor çıkışları ve "sıfır gaz / tam gaz" sınırları."""
    n_mot = int(params.get("CA_ROTOR_COUNT", 0) or 0) or MOTORS_BY_MAV_TYPE.get(
        int(params.get("MAV_TYPE", 0))
    )
    cols: dict[str, Any] = {}

    # PX4 ≥ 1.13: motor komutu 0-1 arasında ve motor sırasıyla. Çıkışın birimine (PWM, DShot, CAN) ve hangi
    # pine atandığına bağlı değildir. Raporda PWM ile aynı eksende görünsün diye 1000-2000 ölçeğine çevrilir.
    _, am = tp.get("actuator_motors")
    if am is not None:
        for k in range(n_mot or 12):
            v = am.get(f"control[{k}]")
            if v is None or not np.isfinite(v).any():
                break
            cols[f"m{k + 1}"] = 1000.0 + 1000.0 * np.nan_to_num(v)  # NaN: motor durdurulmuş
        if cols:
            df = _frame(am, t0, cols)
            dt = float(np.median(np.diff(df.index))) if len(df) > 1 else 1.0
            return df.iloc[:: max(1, int(1.0 / MOTOR_MAX_HZ / dt))], (1000.0, 2000.0)

    # Yeni PX4 (v1.14+) motor çıkışlarını çoğunlukla 1 numaralı actuator_outputs örneğine yazar; 0 numaralı
    # örnek boş (hep 0/1000) kalabilir. En çok oynayan (motorları gerçekten süren) örneği seç.
    found = [tp.get("actuator_outputs", multi_id=mid)[1] for mid in tp.instances("actuator_outputs")]
    ao = max(
        (d for d in found if d is not None),
        key=lambda d: max(_activity(d, k) for k in range(16)),
        default=None,
    )
    if ao is None:
        return None, (1000.0, 2000.0)
    dshot = params.get("DSHOT_CONFIG", 0.0) > 0 or any(
        k.startswith(("PWM_MAIN_TIM", "PWM_AUX_TIM")) and -5 <= v <= -2 for k, v in params.items()
    )
    moving = any(_activity(ao, k)[0] > 0 for k in range(16))
    for k in range(min(int(np.max(ao["noutputs"])) if "noutputs" in ao else 8, 16)):
        v = ao.get(f"output[{k}]")
        if v is None or (n_mot and len(cols) >= n_mot):
            break
        step, std = _activity(ao, k)
        if n_mot is None and ((np.nanmax(v) < 800 and not dshot) or std < 1 or (moving and step == 0)):
            if cols:
                break
            continue
        cols[f"m{len(cols) + 1}"] = v
    if not cols:
        return None, (1000.0, 2000.0)
    if dshot:
        return _frame(ao, t0, cols), (0.0, 2000.0)
    # Alt sınır ESC'nin sıfır gazıdır (1000 µs); PWM_MIN motorların rölanti değeridir. Üst sınırın eski adı
    # PWM_MAX'tır; kanal başına değer -1 ise ortak sınır geçerlidir.
    limits = (params.get(k, 0.0) for k in ("PWM_MAIN_MAX1", "PWM_MAIN_MAX", "PWM_MAX"))
    return _frame(ao, t0, cols), (1000.0, next((float(v) for v in limits if v > 1000), 2000.0))


def _vehicle_commands(tp: _Topics, t0: int) -> list[dict[str, Any]]:
    """Otopilota verilen komutlar. ``external``: komut MAVLink'ten geldi; değilse otopilotun kendi parçası verdi."""
    _, vc = tp.get("vehicle_command")
    if vc is None or not {"command", "from_external"} <= set(vc):
        return []
    n = len(vc["timestamp"])
    t = (vc["timestamp"].astype(np.float64) - t0) / 1e6
    sysid, comp = (vc.get(k, np.full(n, -1)) for k in ("source_system", "source_component"))
    nan = np.full(n, np.nan)
    return [
        {"t": float(t[i]), "id": int(vc["command"][i]), "external": bool(vc["from_external"][i]),
         "src_sys": int(sysid[i]), "src_comp": int(comp[i]),
         "params": [float(vc.get(f"param{k}", nan)[i]) for k in range(1, 5)]}
        for i in range(n)
    ]  # fmt: skip


def _mode_source(
    commands: list[dict[str, Any]] | None, t: float
) -> tuple[int | None, str | None, str | None]:
    """``t`` anındaki mod değişikliğinin nedeni: (ArduPilot neden numarası, ad, açıklama).

    ``commands`` None ise log komutları içermez ve neden bilinemez. Komutlar kaydediliyorsa ve o anda mod değiştiren
    bir komut yoksa değişiklik MAVLink'ten gelmemiştir: kumanda anahtarı veya otopilotun kendi kararıdır.
    """
    if commands is None:
        return None, None, None
    near = [c for c in commands if c["id"] in MODE_COMMANDS and -0.2 <= t - c["t"] <= MODE_COMMAND_DELAY_S]
    for c in reversed(near):
        if c["external"]:
            text = f"MAVLink komutu: sistem {c['src_sys']}, bileşen {c['src_comp']}"
            return 2, MODE_REASONS[2][0], text
    if near:
        return 41, *MODE_REASONS[41]
    return None, "NOT_COMMANDED", None


def _read_ulog(path: str, topics: list[str] | None) -> Any:
    """Dosyayı okur; tanımı bozulduğu için zaman alanı bulunmayan konuları dışarıda bırakır.

    pyulog böyle bir konunun ilk kaydını dosya sonu sanıp okumayı keser, bu yüzden dosya yeniden okunur.
    """
    from pyulog import ULog

    ulog = ULog(path, topics, True)
    while broken := {d.name for d in ulog.data_list if "timestamp" not in d.data}:
        log.warning("ULog konusu atlandı, tanımı bozuk: %s", ", ".join(sorted(broken)))
        topics = [n for n in topics or ulog.message_formats if n not in broken]
        ulog = ULog(path, topics, True)
    return ulog


def parse_px4(path: str | Path, keep_raw: bool = False) -> FlightLog:
    path = str(path)
    try:
        # Yalnızca gereken konuları oku (gerçek loglarda 100+ konu olur); ham veri istenirse hepsi
        ulog = _read_ulog(path, None if keep_raw else TOPICS)
    except ImportError as exc:  # pragma: no cover
        raise PX4ParseError("PX4 logları için pyulog gerekli: pip install pyulog") from exc
    except Exception as exc:
        raise PX4ParseError(f"ULog dosyası okunamadı: {exc}") from exc
    tp = _Topics(ulog)
    if not tp.by_name:
        raise PX4ParseError("ULog dosyasında hiç veri yok (dosya boş veya bozuk).")
    t0, t_end = int(ulog.start_timestamp), tp.span[1]
    if not tp.in_span(t0):  # başlıktaki başlangıç zamanı bozuk
        t0 = tp.span[0]
    info = {k: v for k, v in ulog.msg_info_dict.items() if not isinstance(v, bytes)}  # bayt: türü bozuk
    params = _numbers(ulog.initial_parameters.items())

    vehicle = "copter"
    _, vs = tp.get("vehicle_status")
    if vs is not None and "vehicle_type" in vs:
        vt = int(np.median(vs["vehicle_type"]))
        vehicle = {1: "copter", 2: "plane", 3: "rover"}.get(vt, "copter")
    elif any(k.startswith("FW_") for k in params) and not any(k.startswith("MC_") for k in params):
        vehicle = "plane"

    release = ulog.get_version_info_str() if "ver_sw_release" in info else None
    git = str(info.get("ver_sw", ""))
    git = git[:8] if re.fullmatch(r"[0-9a-f]{12,}", git) else git
    fw = f"{release} ({git})" if release and git else release or git
    flight = FlightLog(
        source_path=path,
        autopilot="px4",
        vehicle_type=vehicle,
        firmware_version=f"PX4 {fw}" if fw else None,
        duration_s=max(0.0, (t_end - t0) / 1e6),
        board=str(info.get("ver_hw")) if info.get("ver_hw") else None,
    )
    flight.params = params

    # ---------------------------------------------------------------- tutum
    _, att = tp.get("vehicle_attitude")
    if att is not None and "q[0]" in att:
        r, p, y = _q_to_euler(att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"])
        a = _frame(att, t0, {"roll": r, "pitch": p, "yaw": y})
        _, sp = tp.get("vehicle_attitude_setpoint")
        if sp is not None:
            if "q_d[0]" in sp:
                dr, dp, dy = _q_to_euler(sp["q_d[0]"], sp["q_d[1]"], sp["q_d[2]"], sp["q_d[3]"])
            else:
                dr = np.degrees(
                    _field(sp, "roll_body") if "roll_body" in sp else np.zeros(len(sp["timestamp"]))
                )
                dp = np.degrees(
                    _field(sp, "pitch_body") if "pitch_body" in sp else np.zeros(len(sp["timestamp"]))
                )
                dy = (
                    np.degrees(_field(sp, "yaw_body") if "yaw_body" in sp else np.zeros(len(sp["timestamp"])))
                    % 360
                )
            s = _frame(sp, t0, {"des_roll": dr, "des_pitch": dp, "des_yaw": dy})
            a = pd.merge_asof(a, s, left_index=True, right_index=True, direction="nearest", tolerance=0.2)
            if vehicle == "copter":
                a = align_tilt_target(a)
        flight.attitude = a

    # ---------------------------------------------------------------- GPS
    _, g = tp.get("vehicle_gps_position", "sensor_gps")
    if g is not None and ({"latitude_deg", "longitude_deg"} <= set(g) or {"lat", "lon"} <= set(g)):
        if {"latitude_deg", "longitude_deg"} <= set(g):
            lat, lon = g["latitude_deg"], g["longitude_deg"]
        else:
            lat, lon = g["lat"] / 1e7, g["lon"] / 1e7
        alt = g["altitude_msl_m"] if "altitude_msl_m" in g else (g["alt"] / 1000.0 if "alt" in g else None)
        # vel_m_s eski u-blox alıcılarında dikey hızı da içerir, cog_rad bazı benzetimlerde hatalıdır: yer hızı ve
        # yönü bileşenlerden hesaplanır
        north, east = _field(g, "vel_n_m_s"), _field(g, "vel_e_m_s")
        if north is not None and east is not None:
            vel, cog = np.hypot(north, east), np.arctan2(east, north)
        else:
            vel, cog = _field(g, "vel_m_s"), _field(g, "cog_rad")
        week = ms = None
        utc = _field(g, "time_utc_usec")
        # 2001–2099 dışındaki saat bozuktur (alıcı henüz saati bilmiyor ya da kayıt hasarlı)
        if utc is not None and (known := (utc > 1e15) & (utc < 4.1e15)).any():
            i = int(np.argmax(known))
            since_start = pd.Timedelta(microseconds=int(g["timestamp"][i]) - t0)
            flight.start_time_utc = pd.Timestamp(int(utc[i]), unit="us", tz="UTC") - since_start
            gps_s = utc.astype(np.float64) / 1e6 - 315964800 + 18  # GPS saniyesi
            week = np.where(known, np.floor(gps_s / 604800), np.nan)
            ms = np.where(known, (gps_s % 604800) * 1000, np.nan)
        gdf = _frame(g, t0, {
            "lat": lat, "lon": lon, "alt": alt, "nsats": _field(g, "satellites_used"),
            "hdop": known_dop(g["hdop"]) if "hdop" in g else None,
            "fix_type": _field(g, "fix_type"), "speed": vel, "course": np.degrees(cog) % 360 if cog is not None else None,
            "vz": _field(g, "vel_d_m_s"), "gps_week": week, "gps_ms": ms,
        })  # fmt: skip
        no_fix = (gdf["lat"].abs() < 1e-9) & (gdf["lon"].abs() < 1e-9)
        gdf.loc[no_fix, [c for c in ("lat", "lon", "alt") if c in gdf]] = np.nan
        flight.gps = gdf

    # ---------------------------------------------------------------- batarya
    _, b = tp.get("battery_status")
    if b is not None:
        bat = {k: not_minus_one(b[k]) for k in ("current_a", "discharged_mah", "remaining") if k in b}
        if "current_a" in bat and np.isnan(bat["current_a"]).all():
            bat.pop("discharged_mah", None)  # akım hiç ölçülmediyse sayaç 0'da kalır; bu bir ölçüm değildir
        flight.battery = _frame(b, t0, {
            "voltage": _field(b, "voltage_v", "voltage_filtered_v"), "current": bat.get("current_a"),
            "consumed_mah": bat.get("discharged_mah"), "remaining": bat.get("remaining"),
            "temp": _field(b, "temperature"),
        })  # fmt: skip
        flight.battery = (
            flight.battery[flight.battery["voltage"] > 0.5] if "voltage" in flight.battery else None
        )

    # ---------------------------------------------------------------- motorlar
    flight.motors, flight.motor_pwm_range = _motor_table(tp, params, t0)

    # ---------------------------------------------------------------- IMU + titreşim
    _, sc = tp.get("sensor_combined")
    if sc is not None and "accelerometer_m_s2[0]" in sc:
        imu = _frame(sc, t0, {
            "acc_x": sc["accelerometer_m_s2[0]"], "acc_y": sc["accelerometer_m_s2[1]"],
            "acc_z": sc["accelerometer_m_s2[2]"], "gyr_x": sc.get("gyro_rad[0]"), "gyr_y": sc.get("gyro_rad[1]"),
            "gyr_z": sc.get("gyro_rad[2]"),
        })  # fmt: skip
        flight.imu = imu
        tt = imu.index.to_numpy(dtype=float)
        fs = 1.0 / float(np.median(np.diff(tt))) if len(tt) > 3 else 0.0
        vib = pd.DataFrame(index=imu.index)
        for ax in "xyz":
            vib[f"vibe_{ax}"] = _hp_rms(imu[f"acc_{ax}"].to_numpy(), fs)
        if vib["vibe_z"].notna().any():
            step = max(1, int(fs / 10))  # ~10 Hz'e seyrelt
            vib = vib.iloc[::step]
            _, ist = tp.get("vehicle_imu_status")
            if ist is not None:
                clip = {
                    f"clip_{k}": ist[f"accel_clipping[{k}]"]
                    for k in range(3)
                    if f"accel_clipping[{k}]" in ist
                }
                if clip:
                    # PX4 sayaçları dönemsel olabilir: kümülatif hale getir
                    cdf = _frame(
                        ist,
                        t0,
                        {k: np.cumsum(np.maximum(np.diff(v, prepend=v[0]), 0)) for k, v in clip.items()},
                    )
                    vib = pd.merge_asof(vib, cdf, left_index=True, right_index=True, direction="backward")
            flight.vibration = vib

    flight.esc = _px4_esc(tp, t0)
    flight.imu_batch = _px4_accel_fifo(tp, t0)

    # ---------------------------------------------------------------- sabit kanat: hava hızı, TECS
    _, asv = tp.get("airspeed_validated", "airspeed")
    if asv is not None:
        aspd = _field(asv, "calibrated_airspeed_m_s", "indicated_airspeed_m_s", "true_airspeed_m_s")
        if aspd is not None:
            flight.airspeed = _frame(asv, t0, {"airspeed": aspd})
    _, tc = tp.get("tecs_status")
    if tc is not None:

        def pick(*names: str) -> Any:
            return next((tc[n] for n in names if n in tc), None)

        cols = {
            "alt": pick("altitude_filtered", "altitude_reference"),
            "alt_dem": pick("altitude_sp"),
            "spd": pick("true_airspeed_filtered", "airspeed_filtered"),
            "spd_dem": pick("true_airspeed_sp", "airspeed_sp"),
            "thr": pick("throttle_sp", "throttle_integ"),
        }
        if cols["alt"] is not None and cols["alt_dem"] is not None:
            flight.tecs = _frame(tc, t0, cols)

    # ---------------------------------------------------------------- pusula
    mags = []
    for mid in tp.instances("vehicle_magnetometer") or tp.instances("sensor_mag"):
        name, m = tp.get("vehicle_magnetometer", "sensor_mag", multi_id=mid)
        if m is None:
            continue
        if "magnetometer_ga[0]" in m:
            x, y, z = m["magnetometer_ga[0]"], m["magnetometer_ga[1]"], m["magnetometer_ga[2]"]
        elif {"x", "y", "z"} <= set(m):
            x, y, z = m["x"], m["y"], m["z"]
        else:
            continue
        mags.append(_frame(m, t0, {"mag_x": x * 1000.0, "mag_y": y * 1000.0, "mag_z": z * 1000.0}))
    if mags:
        flight.mag, flight.extra_mags = mags[0], mags[1:]

    # ---------------------------------------------------------------- EKF
    _, es = tp.get("estimator_status")
    if es is not None and "vel_test_ratio" in es:
        flight.ekf = _frame(es, t0, {
            "vel_ratio": es["vel_test_ratio"], "pos_ratio": _field(es, "pos_test_ratio"),
            "hgt_ratio": _field(es, "hgt_test_ratio"), "mag_ratio": _field(es, "mag_test_ratio"),
        })  # fmt: skip

    # ---------------------------------------------------------------- güç, baro, rc, ctun
    _, pw = tp.get("system_power")
    if pw is not None and "voltage5v_v" in pw:
        flight.power = _frame(pw, t0, {"vcc": pw["voltage5v_v"]})
    _, ad = tp.get("vehicle_air_data")
    if ad is not None and "baro_alt_meter" in ad:
        flight.baro = _frame(ad, t0, {"alt": ad["baro_alt_meter"]})
    _, rc = tp.get("input_rc")
    if rc is not None:
        flight.rcin = _frame(
            rc, t0, {f"c{k + 1}": rc[f"values[{k}]"] for k in range(18) if f"values[{k}]" in rc}
        )
    _, lp = tp.get("vehicle_local_position")
    if lp is not None and "z" in lp:
        z0 = float(lp["z"][0])
        cols_c: dict[str, Any] = {"alt": -(lp["z"] - z0), "climb_rate": -lp["vz"] if "vz" in lp else None}
        ctun = _frame(lp, t0, cols_c)
        _, sp = tp.get("vehicle_attitude_setpoint")
        if sp is not None and "thrust_body[2]" in sp:
            thr = _frame(sp, t0, {"thr_out": -sp["thrust_body[2]"]})
            ctun = pd.merge_asof(
                ctun, thr, left_index=True, right_index=True, direction="nearest", tolerance=0.3
            )
        flight.ctun = ctun

    # ---------------------------------------------------------------- olaylar
    events: list[dict[str, Any]] = []
    commands = _vehicle_commands(tp, t0)
    logged = "vehicle_command" in ulog.message_formats
    source = lambda tm: _mode_source(commands if logged else None, tm)  # noqa: E731
    if vs is not None:
        t = (vs["timestamp"].astype(np.float64) - t0) / 1e6
        arming = vs.get("arming_state")
        nav = vs.get("nav_state")
        fsf = vs.get("failsafe")
        prev_arm = prev_nav = prev_fs = None
        for i in range(len(t)):
            if arming is not None:
                armed = int(arming[i]) == 2
                if (prev_arm is not None and armed != prev_arm) or (prev_arm is None and armed):
                    events.append({"t": float(t[i]), "type": "arm" if armed else "disarm",
                                   "text": "Motorlar arm edildi" if armed else "Motorlar disarm edildi"})  # fmt: skip
                prev_arm = armed
            if fsf is not None:
                f_on = bool(fsf[i])
                if f_on and not prev_fs:
                    events.append({"t": float(t[i]), "type": "failsafe", "subsys_name": "PX4_FAILSAFE",
                                   "text": "PX4 failsafe durumu aktif"})  # fmt: skip
                prev_fs = f_on
            if nav is not None:
                n = int(nav[i])
                if n != prev_nav:
                    mode = PX4_NAV_STATES.get(n, f"NAV_{n}")
                    in_fs = fsf is not None and bool(fsf[(t >= t[i] - 0.5) & (t <= t[i] + 1.0)].any())
                    reason, name, why = (None, "FAILSAFE", "failsafe") if in_fs else source(float(t[i]))
                    events.append({
                        "t": float(t[i]), "type": "mode", "mode": mode, "mode_num": n, "reason": reason,
                        "reason_name": name, "reason_text": why, "failsafe": in_fs,
                        "text": f"Mod: {mode}" + (f" ({why})" if why else ""),
                    })  # fmt: skip
                    prev_nav = n
    _, ld = tp.get("vehicle_land_detected")
    if ld is not None and "landed" in ld:
        # PX4 iniş algılayıcısı: ArduPilot EV 28/18 ile aynı adlarla (havada kalma tespiti için)
        tl = (ld["timestamp"].astype(np.float64) - t0) / 1e6
        landed = np.asarray(ld["landed"]).astype(bool)
        for i in range(len(tl)):
            if i == 0 and landed[0]:
                continue
            if i == 0 or landed[i] != landed[i - 1]:
                events.append({"t": float(tl[i]), "type": "event", "id": 18 if landed[i] else 28,
                               "name": "LAND_COMPLETE" if landed[i] else "NOT_LANDED",
                               "text": "iniş tamamlandı" if landed[i] else "kalkış (yerde değil)"})  # fmt: skip
    messages = []
    for m in ulog.logged_messages:
        if not tp.in_span(m.timestamp):
            continue
        tm = (int(m.timestamp) - t0) / 1e6
        text = str(m.message)
        # ULog seviyeyi ASCII rakam olarak saklar ('0'..'7' = 48..55); bazı okuyucular sayıya çevirir
        raw_level = ord(m.log_level) if isinstance(m.log_level, str) else int(m.log_level)
        level = raw_level - 48 if raw_level >= 48 else raw_level
        messages.append({"t": tm, "text": text, "level": level})
        low = text.lower()
        if re.search(r"crash|free-?fall|flip detected", low):
            events.append({"t": tm, "type": "crash", "text": text})
        elif "preflight fail" in low:
            pass  # kalkış öncesi kontrol geçilemedi, araç arm edilmedi: ne arıza ne failsafe
        elif BATTERY_ALERT.search(text):
            events.append({"t": tm, "type": "failsafe", "subsys_name": "FAILSAFE_BATT", "text": text,
                           "advisory": bool(BATTERY_ADVICE.search(text))})  # fmt: skip
        elif "failsafe" in low and "activated" in low:
            events.append({"t": tm, "type": "failsafe", "subsys_name": "PX4_FAILSAFE", "text": text})
        elif level <= 3:
            events.append({"t": tm, "type": "error", "subsys_name": "PX4_LOG", "code": level, "resolved": False,
                           "text": text})  # fmt: skip
    events.sort(key=lambda e: e["t"])
    # aynı anda (±1 sn) iki failsafe kaydı → tekini tut
    dedup: list[dict[str, Any]] = []
    for e in events:
        if e["type"] == "failsafe" and any(
            d["type"] == "failsafe" and abs(d["t"] - e["t"]) < 1.0 for d in dedup
        ):
            if e.get("subsys_name") == "FAILSAFE_BATT":
                for d in dedup:
                    if d["type"] == "failsafe" and abs(d["t"] - e["t"]) < 1.0:
                        d["subsys_name"] = "FAILSAFE_BATT"
                        d["text"] = e["text"]
                        d["advisory"] = bool(d.get("advisory") and e.get("advisory"))
            continue
        dedup.append(e)
    flight.events = dedup
    flight.messages = messages

    changes = []
    last: dict[str, float] = dict(params)
    for ts, name, value in ulog.changed_parameters:
        if not tp.in_span(ts) or not isinstance(value, (int, float)):
            continue
        tm = (int(ts) - t0) / 1e6
        value = float(value)
        if tm > 1.0 and name in last and not np.isclose(last[name], value):
            changes.append({"t": tm, "name": name, "old": last[name], "new": value})
        last[name] = value
    flight.param_changes = changes
    flight.params = last

    # görev değişiklikleri: görevi tanımlayan alanlardan biri değiştiğinde kayıt (alan adları PX4 sürümüne göre değişir)
    id_fields = ("count", "dataman_id", "mission_dataman_id", "mission_update_counter", "mission_id")
    cmds: list[dict[str, Any]] = []
    _, mi = tp.get("mission")
    if mi is not None:
        t = (mi["timestamp"].astype(np.float64) - t0) / 1e6
        prev_key: tuple[int, ...] | None = None
        for i in range(len(t)):
            mkey = tuple(int(mi[k][i]) for k in id_fields if k in mi)
            if mkey != prev_key:
                cmds.append({"t": float(t[i]), "source": "CMD", "num": -1, "total": mkey[0] if mkey else -1,
                             "id": -1, "lat": float("nan"), "lon": float("nan"), "alt": float("nan"),
                             "params": [float(k) for k in mkey]})  # fmt: skip
                prev_key = mkey
    cmds += [{**c, "source": "MAVC", "result": -1} for c in commands if c["external"]]
    flight.commands = sorted(cmds, key=lambda c: c["t"])

    if keep_raw:
        flight.raw = {
            f"{n}" + (f"_{m}" if m else ""): pd.DataFrame(d).set_index(
                pd.Index((d["timestamp"].astype(np.float64) - t0) / 1e6, name="t")
            )
            for (n, m), d in tp.by_name.items()
        }
    flight.meta = {
        "engine": "pyulog",
        "bad_bytes": 0,
        "truncated": bool(getattr(ulog, "file_corruption", False)),
        "message_counts": {
            f"{d.name}" + (f"[{d.multi_id}]" if d.multi_id else ""): len(d.data["timestamp"])
            for d in ulog.data_list
        },
        **sensor_health(_sensor_records(tp, t0)),
    }
    return flight


def _sensor_records(tp: Any, t0: int) -> Iterator[SensorRecord]:
    """Kullanılan her sensörün sağlık bayrakları.

    Önceliği hep 0 olan sensör kapatılmıştır. Aygıt numarası olan yerde sensör takılıdır; açılıştan beri bozuk olan
    da böylece görülür. Bu iki alan eski sürümlerde yoktur.
    """
    for kind, topic, prefix in HEALTH_SOURCES:
        _, st = tp.get(topic)
        if st is None:
            continue
        t = (st["timestamp"].astype(np.float64) - t0) / 1e6
        for k in range(4):
            healthy, priority, device = (
                st.get(f"{prefix}{c}[{k}]") for c in ("healthy", "priority", "device_ids")
            )
            if healthy is not None and (priority is None or np.max(priority) > 0):
                installed = device is not None and np.max(device) > 0
                yield SensorRecord(kind, k, t, np.asarray(healthy) != 0, installed=bool(installed))
