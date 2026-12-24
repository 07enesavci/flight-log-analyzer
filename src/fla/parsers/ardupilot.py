"""ArduPilot DataFlash (.bin / .log) → FlightLog.

Mesaj ve alan adları firmware sürümleri arasında değişebildiği için her tablo
birden fazla aday mesaj/alan adıyla eşlenir; bulunamayan tablo ``None`` kalır
ve ilgili analiz modülü atlanır.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fla.models import FlightLog
from fla.parsers.attitude import align_tilt_target
from fla.parsers.dataflash import DataFlashError, read_dataflash, read_text_log
from fla.parsers.health import SensorRecord, sensor_health
from fla.parsers.unknown import known_dop
from fla.tables import (
    ERR_SUBSYSTEMS,
    EVENTS,
    FAILSAFE_REASONS,
    FRAME_CLASS_MOTORS,
    MODE_REASONS,
    MODES_BY_VEHICLE,
    err_code_text,
)

log = logging.getLogger(__name__)

GPS_EPOCH = pd.Timestamp("1980-01-06", tz="UTC")
GPS_LEAP_SECONDS = 18

NEEDED_TYPES = [
    "VIBE", "BAT", "CURR", "GPS", "ATT", "RCOU", "RCIN", "MAG", "MAG2", "MAG3", "XKF4", "NKF4", "POWR",
    "BARO", "BAR2", "BAR3", "CTUN", "IMU", "IMU2", "IMU3", "MODE", "ERR", "EV", "ARM", "MSG", "PARM", "CMD", "MAVC", "VER", "EKF4",
    "ISBH", "ISBD", "ESC", "ARSP", "TECS",
]  # fmt: skip

# Sensör sağlığı: (tür, mesajlar, sağlık alanının sürümlere göre adları, donma denetimi, kullanım parametresi)
HEALTH_SOURCES: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], str]] = [
    ("baro", ("BARO", "BAR2", "BAR3"), ("Health", "H"), (), ""),
    ("mag", ("MAG", "MAG2", "MAG3"), ("Health",), (), "COMPASS_USE"),
    ("accel", ("IMU", "IMU2", "IMU3"), ("AH", "AcHlt"), ("AccX", "AccY", "AccZ"), "INS_USE"),
    ("gyro", ("IMU", "IMU2", "IMU3"), ("GH", "GyHlt"), ("GyrX", "GyrY", "GyrZ"), "INS_USE"),
]

# Bu alanlar olmadan mesaj yorumlanamaz. Bozuk bir FMT kaydı alan adını değiştirebilir; o mesaj atlanır, log okunur.
ESSENTIAL = {
    "PARM": {"Name", "Value"},
    "MSG": {"Message"},
    "EV": {"Id"},
    "ERR": {"Subsys", "ECode"},
    "ATT": {"Roll", "Pitch", "Yaw"},
}

VEHICLE_PATTERNS = [
    (re.compile(r"\b(ArduCopter|APM:Copter|ArduHeli)\b", re.I), "copter"),
    (re.compile(r"\b(ArduPlane|APM:Plane)\b", re.I), "plane"),
    (re.compile(r"\b(ArduRover|APM:Rover|ArduBoat)\b", re.I), "rover"),
    (re.compile(r"\b(ArduSub)\b", re.I), "sub"),
    (re.compile(r"\b(Blimp)\b", re.I), "blimp"),
]
BOARD_RE = re.compile(r"^([A-Za-z][\w\-]+)\s+[0-9A-F]{8}\s+[0-9A-F]{8}\s+[0-9A-F]{8}")

Getter = Callable[[str], "pd.DataFrame | None"]


# ---------------------------------------------------------------------- ham kaynak
class _Source:
    """İkili (.bin) veya metin (.log) DataFlash logunun mesaj tablolarına erişim."""

    def __init__(self, path: str, all_types: bool = False) -> None:
        self.path = path
        self.engine = "fast"
        self._adapted: dict[str, pd.DataFrame] = {}
        try:
            self._df = read_dataflash(path)
        except DataFlashError:
            self.engine = "text"
            self._df = read_text_log(path, None if all_types else NEEDED_TYPES)
        self.bad_bytes = self._df.bad_bytes
        self.truncated = self._df.truncated
        self._fmt_chars = {n: dict(zip(m.columns, m.fmt, strict=False)) for n, m in self._df.formats.items()}

    def get(self, name: str) -> pd.DataFrame | None:
        if name in self._adapted:
            return self._adapted[name]
        df = self._df.get(name)
        if df is None or df.empty or not ESSENTIAL.get(name, set()) <= set(df.columns):
            return None
        df = self._adapt_legacy(name, df)
        self._adapted[name] = df
        return df

    def _adapt_legacy(self, name: str, df: pd.DataFrame) -> pd.DataFrame:
        """ArduPilot 3.3 öncesi (TimeMS çağı) logları yeni alan adlarına çevirir."""
        cols = set(df.columns)
        if name.startswith("GPS") and {"T", "Week", "TimeMS"} <= cols and "TimeUS" not in cols:
            # eski GPS: TimeMS = GPS hafta zamanı (ms), T = açılıştan beri ms
            df = df.assign(TimeUS=df["T"].to_numpy(dtype=np.float64) * 1000.0)
        elif "TimeUS" not in cols and "TimeMS" not in cols and name not in ("FMT", "FMTU", "UNIT", "MULT"):
            est = self._df.estimate_time_us(name)
            if est is not None and len(est) == len(df):
                df = df.assign(TimeUS=est)
        if name == "RCOU" and "Ch1" in cols and "C1" not in cols:
            df = df.rename(columns={f"Ch{k}": f"C{k}" for k in range(1, 15)})
        elif name == "CTUN" and "ThrOut" in cols and "ThO" not in cols:
            ren = {"ThrOut": "ThO", "ThrIn": "ThI", "BarAlt": "BAlt", "AngBst": "ABst"}
            df = df.rename(columns={k: v for k, v in ren.items() if k in cols})
            if self.fmt_char("CTUN", "ThrOut") in ("h", "H", "i") or float(df["ThO"].abs().max()) > 1.5:
                df["ThO"] = df["ThO"].astype(float) / 1000.0  # 0-1000 → 0-1
                if "ThI" in df:
                    df["ThI"] = df["ThI"].astype(float) / 1000.0
        elif name == "EKF4" and "SM" not in cols and {"SMX", "SMY", "SMZ"} <= cols:
            df = df.assign(SM=df[["SMX", "SMY", "SMZ"]].abs().max(axis=1))
        return df

    def fmt_char(self, msg: str, col: str) -> str | None:
        return self._fmt_chars.get(msg, {}).get(col)

    def message_counts(self) -> dict[str, int]:
        return self._df.counts()


# ---------------------------------------------------------------------- yardımcılar
def _time_s(df: pd.DataFrame) -> np.ndarray | None:
    if "TimeUS" in df.columns:
        return df["TimeUS"].to_numpy(dtype=np.float64) / 1e6
    if "TimeMS" in df.columns:
        return df["TimeMS"].to_numpy(dtype=np.float64) / 1e3
    return None


def _instance_col(df: pd.DataFrame) -> str | None:
    for c in ("I", "Instance", "Inst", "IMU", "C", "Core"):
        if c in df.columns:
            return c
    return None


def _select_instance(df: pd.DataFrame, instance: int = 0) -> pd.DataFrame:
    col = _instance_col(df)
    if col is None:
        return df
    sel = df[df[col] == instance]
    if sel.empty:  # birincil örnek yoksa en küçük örnek
        sel = df[df[col] == df[col].min()]
    return sel


def _build(df: pd.DataFrame | None, mapping: dict[str, list[str]], t0: float) -> pd.DataFrame | None:
    """Ham DataFrame'den ortak isimli tablo üretir (index: t)."""
    if df is None or df.empty:
        return None
    t = _time_s(df)
    if t is None:
        return None
    out: dict[str, np.ndarray] = {}
    for target, candidates in mapping.items():
        for c in candidates:
            if c in df.columns:
                out[target] = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
                break
    if not out:
        return None
    res = pd.DataFrame(out, index=pd.Index(t - t0, name="t"))
    res = res[~res.index.duplicated(keep="last")].sort_index()
    return res


def _imu_batch(src: _Source, t0: float, max_batches: int = 600) -> pd.DataFrame | None:
    """ArduPilot batch sampler (ISBH başlık + ISBD veri) ivme örneklerini tabloya çevirir.

    Yalnızca ivmeölçer (type 0) ve en düşük numaralı IMU kullanılır. Bir batch, ISBH'deki
    ``smp_cnt`` örnekten oluşur; ISBD satırları başlıktan sonra gelen aynı ``N`` değerli
    satırlardır (``N`` 16 bit olduğu için uzun loglarda tekrar edebilir). Örnek zamanı
    ``SampleUS + i / smp_rate``. Bellek için en fazla ``max_batches`` batch eşit aralıkla seçilir.
    """
    h, d = src.get("ISBH"), src.get("ISBD")
    if h is None or d is None or h.empty or d.empty:
        return None
    if not {"N", "type", "instance", "mul", "smp_cnt", "SampleUS", "smp_rate"} <= set(h.columns):
        return None
    if not {"TimeUS", "N", "seqno", "x", "y", "z"} <= set(d.columns):
        return None
    h = h[pd.to_numeric(h["type"], errors="coerce") == 0]
    if h.empty:
        return None
    h = h[h["instance"] == h["instance"].min()].sort_values("TimeUS")
    if len(h) > max_batches:
        h = h.iloc[np.linspace(0, len(h) - 1, max_batches).round().astype(int)]
    d_t = d["TimeUS"].to_numpy(dtype=np.float64)
    d_n = d["N"].to_numpy(dtype=np.int64)
    d_seq = d["seqno"].to_numpy()
    try:  # (satır, 32) int16 dizileri; satır satır pandas erişimi büyük loglarda çok yavaş
        arrs = {
            c: np.stack([np.asarray(v, dtype=np.float64) for v in d[c].to_numpy()]) for c in ("x", "y", "z")
        }
    except (TypeError, ValueError):
        return None
    if arrs["x"].ndim != 2:
        return None
    groups: dict[int, np.ndarray] = {}
    order = np.argsort(d_t, kind="stable")
    for n_val in np.unique(d_n):
        idx = order[d_n[order] == n_val]
        groups[int(n_val)] = idx
    xs, ys, zs, ts, bs, rs = [], [], [], [], [], []
    for b, row in enumerate(h.itertuples(index=False)):
        idx = groups.get(int(row.N))
        cnt, rate, mul = int(row.smp_cnt), float(row.smp_rate), float(row.mul)
        if idx is None or cnt < 64 or not np.isfinite(rate) or rate <= 0 or mul <= 0:
            continue
        # başlıktan (TimeUS) sonra gelen ilk ceil(cnt/32) satır, seqno sırasına göre
        k = -(-cnt // 32)
        start = np.searchsorted(d_t[idx], float(row.TimeUS) - 1.0)
        sel = idx[start : start + k]
        if len(sel) < k:
            continue
        sel = sel[np.argsort(d_seq[sel], kind="stable")]
        ax = arrs["x"][sel].reshape(-1)[:cnt] / mul
        ay = arrs["y"][sel].reshape(-1)[:cnt] / mul
        az = arrs["z"][sel].reshape(-1)[:cnt] / mul
        if len(ax) < cnt:
            continue
        xs.append(ax)
        ys.append(ay)
        zs.append(az)
        ts.append(float(row.SampleUS) / 1e6 - t0 + np.arange(cnt) / rate)
        bs.append(np.full(cnt, b, dtype=np.int32))
        rs.append(np.full(cnt, rate, dtype=np.float32))
    if not xs:
        return None
    return pd.DataFrame(
        {"batch": np.concatenate(bs), "acc_x": np.concatenate(xs).astype(np.float32),
         "acc_y": np.concatenate(ys).astype(np.float32), "acc_z": np.concatenate(zs).astype(np.float32),
         "rate": np.concatenate(rs)},
        index=pd.Index(np.concatenate(ts), name="t"),
    )  # fmt: skip


def _esc(src: _Source, t0: float) -> pd.DataFrame | None:
    """ESC telemetrisi (uzun biçim). Her motor aynı zaman damgasıyla yazılabildiği için
    ``_build`` (yinelenen zamanları siler) yerine doğrudan kurulur."""
    esc = src.get("ESC")
    if esc is None or esc.empty:
        return None
    inst_col = next((c for c in ("Instance", "I", "Inst") if c in esc.columns), None)
    t = _time_s(esc)
    if inst_col is None or t is None:
        return None
    cols = {
        k: pd.to_numeric(esc[v], errors="coerce").to_numpy(dtype=np.float64)
        for k, v in (("rpm", "RPM"), ("volt", "Volt"), ("curr", "Curr"), ("temp", "Temp"), ("err", "Err"))
        if v in esc.columns
    }
    if "rpm" not in cols and "temp" not in cols:
        return None
    df = pd.DataFrame({"inst": pd.to_numeric(esc[inst_col], errors="coerce").fillna(0).astype(int), **cols})
    df.index = pd.Index(t - t0, name="t")
    return df.sort_index(kind="stable")


def _gps_to_utc(week: float, ms: float) -> pd.Timestamp:
    return (
        GPS_EPOCH
        + pd.Timedelta(weeks=float(week), milliseconds=float(ms))
        - pd.Timedelta(seconds=GPS_LEAP_SECONDS)
    )


# ---------------------------------------------------------------------- ana fonksiyon
def parse_ardupilot(path: str | Path, keep_raw: bool = False) -> FlightLog:
    path = str(path)
    src = _Source(path, all_types=keep_raw)

    # Zaman sıfırı: önemli mesajların ilk zaman damgası
    t_candidates = []
    for name in ("PARM", "MSG", "ATT", "IMU", "GPS", "BAT", "VIBE", "RCOU", "MODE", "EV"):
        df = src.get(name)
        if df is not None:
            ts = _time_s(df)
            if ts is not None and len(ts):
                t_candidates.append((float(np.min(ts)), float(np.max(ts))))
    if not t_candidates:
        raise DataFlashError("Logda zaman damgalı mesaj bulunamadı (boş veya desteklenmeyen log)")
    t0 = min(c[0] for c in t_candidates)
    t_last = max(c[1] for c in t_candidates)

    # ---------------------------------------------------------------- metinler / sürüm
    messages: list[dict[str, Any]] = []
    firmware = None
    vehicle = "unknown"
    board = None
    msg = src.get("MSG")
    if msg is not None:
        tm = _time_s(msg)
        for ti, text in zip(tm if tm is not None else np.zeros(len(msg)), msg["Message"], strict=False):
            text = str(text)
            messages.append({"t": float(ti - t0), "text": text})
            if vehicle == "unknown":
                for pat, vt in VEHICLE_PATTERNS:
                    if pat.search(text):
                        vehicle = vt
                        firmware = text
                        break
            if board is None and (bm := BOARD_RE.match(text)):
                board = bm.group(1)
    ver = src.get("VER")
    if ver is not None and firmware is None and "FWS" in ver.columns:
        firmware = str(ver["FWS"].iloc[0]) or None
        for pat, vt in VEHICLE_PATTERNS:
            if firmware and pat.search(firmware):
                vehicle = vt

    # ---------------------------------------------------------------- parametreler
    params: dict[str, float] = {}
    param_changes: list[dict[str, Any]] = []
    parm = src.get("PARM")
    if parm is not None:
        tp = _time_s(parm)
        tp = tp - t0 if tp is not None else np.zeros(len(parm))
        dump_end = float(tp[0]) + 2.0 if len(tp) else 0.0
        for ti, name, value in zip(tp, parm["Name"], parm["Value"], strict=False):
            name = str(name)
            value = float(value)
            if name in params and ti > dump_end and not np.isclose(params[name], value):
                param_changes.append({"t": float(ti), "name": name, "old": params[name], "new": value})
            params[name] = value
    if vehicle == "unknown":
        if "FRAME_CLASS" in params or "MOT_PWM_MIN" in params or "ATC_RAT_RLL_P" in params:
            vehicle = "copter"
        elif "TECS_CLMB_MAX" in params or "ARSPD_TYPE" in params:
            vehicle = "plane"

    flight = FlightLog(source_path=path, autopilot="ardupilot", vehicle_type=vehicle)
    flight.firmware_version = firmware
    flight.board = board
    flight.params = params
    flight.param_changes = param_changes
    flight.messages = messages
    flight.duration_s = max(0.0, t_last - t0)

    # ---------------------------------------------------------------- titreşim
    vibe = src.get("VIBE")
    if vibe is not None:
        if "IMU" in vibe.columns:  # yeni format: örnek başına tek Clip
            prim = _select_instance(vibe, 0)
            v = _build(
                prim, {"vibe_x": ["VibeX"], "vibe_y": ["VibeY"], "vibe_z": ["VibeZ"], "clip_0": ["Clip"]}, t0
            )
            if v is not None:
                for inst in sorted(vibe["IMU"].unique()):
                    if int(inst) in (1, 2):
                        sub = _build(vibe[vibe["IMU"] == inst], {f"clip_{int(inst)}": ["Clip"]}, t0)
                        if sub is not None:
                            v = pd.merge_asof(v, sub, left_index=True, right_index=True, direction="nearest")
        else:
            v = _build(
                vibe,
                {"vibe_x": ["VibeX"], "vibe_y": ["VibeY"], "vibe_z": ["VibeZ"],
                 "clip_0": ["Clip0"], "clip_1": ["Clip1"], "clip_2": ["Clip2"]},
                t0,
            )  # fmt: skip
        flight.vibration = v

    # ---------------------------------------------------------------- batarya
    bat = src.get("BAT")
    if bat is not None:
        flight.battery = _build(
            _select_instance(bat, 0),
            {"voltage": ["Volt"], "voltage_rest": ["VoltR"], "current": ["Curr"], "consumed_mah": ["CurrTot"],
             "temp": ["Temp"], "res": ["Res"], "remaining": ["RemPct"]},
            t0,
        )  # fmt: skip
    elif (curr := src.get("CURR")) is not None:
        b = _build(curr, {"voltage": ["Volt", "Vcc"], "current": ["Curr"], "consumed_mah": ["CurrTot"]}, t0)
        if b is not None and b["voltage"].median() > 100:  # eski sürüm: santivolt
            b["voltage"] /= 100.0
            b["current"] /= 100.0
        flight.battery = b

    # ---------------------------------------------------------------- GPS
    gps = src.get("GPS")
    if gps is not None:
        prim = _select_instance(gps, 0)
        g = _build(
            prim,
            {"lat": ["Lat"], "lon": ["Lng", "Lon"], "alt": ["Alt"], "nsats": ["NSats"], "hdop": ["HDop"],
             "fix_type": ["Status"], "speed": ["Spd"], "course": ["GCrs"], "vz": ["VZ"],
             "gps_week": ["GWk", "Week"], "gps_ms": ["GMS", "TimeMS"]},
            t0,
        )  # fmt: skip
        if g is not None:
            if {"lat", "lon"} <= set(g.columns):
                if src.fmt_char("GPS", "Lat") == "i":  # çok eski: 1e7 ölçekli int
                    g[["lat", "lon"]] /= 1e7
                no_fix = (g["lat"].abs() < 1e-9) & (g["lon"].abs() < 1e-9)
                g.loc[no_fix, ["lat", "lon", "alt"]] = np.nan
            else:  # tek koordinat konum değildir
                g = g.drop(columns=["lat", "lon"], errors="ignore")
            if "hdop" in g:
                g["hdop"] = known_dop(g["hdop"])
            flight.gps = g
            if {"gps_week", "gps_ms"} <= set(g.columns):
                valid = g[(g["gps_week"] > 1000) & (g["fix_type"] >= 3)] if "fix_type" in g else g
                if not valid.empty:
                    row = valid.iloc[0]
                    try:
                        utc = _gps_to_utc(row["gps_week"], row["gps_ms"])
                        flight.start_time_utc = utc - pd.Timedelta(seconds=float(valid.index[0]))
                    except (OverflowError, ValueError):  # pragma: no cover
                        pass

    # ---------------------------------------------------------------- tutum
    flight.attitude = _build(
        src.get("ATT"),
        {"roll": ["Roll"], "pitch": ["Pitch"], "yaw": ["Yaw"], "des_roll": ["DesRoll"],
         "des_pitch": ["DesPitch"], "des_yaw": ["DesYaw"]},
        t0,
    )  # fmt: skip
    if flight.attitude is not None and not {"des_roll", "des_pitch"} <= set(flight.attitude.columns):
        flight.attitude = flight.attitude.drop(columns=["des_roll", "des_pitch"], errors="ignore")
    if flight.vehicle_type == "copter":
        flight.attitude = align_tilt_target(flight.attitude)
    elif vehicle == "plane" and flight.attitude is not None and "des_yaw" in flight.attitude:
        # İleri uçuşta istenen yaw yoktur, yerine 0 yazılır; dikey uçuşta (quadplane) gerçek hedeftir
        des_yaw = flight.attitude["des_yaw"].replace(0.0, np.nan)
        flight.attitude = flight.attitude.drop(columns="des_yaw")
        if des_yaw.notna().any():
            flight.attitude["des_yaw"] = des_yaw

    # ---------------------------------------------------------------- motorlar
    rcou = src.get("RCOU")
    if rcou is not None:
        motor_channels = _motor_channels(params, rcou)
        mapping = {f"m{k}": [f"C{ch}"] for k, ch in motor_channels}
        flight.motors = _build(rcou, mapping, t0)
        pmin = params.get("MOT_PWM_MIN", 0.0) or 0.0
        pmax = params.get("MOT_PWM_MAX", 0.0) or 0.0
        if pmin <= 0 or pmax <= pmin:
            pmin, pmax = 1000.0, 2000.0
        flight.motor_pwm_range = (float(pmin), float(pmax))

    flight.rcin = _build(src.get("RCIN"), {f"c{k}": [f"C{k}"] for k in range(1, 15)}, t0)

    # ---------------------------------------------------------------- pusula
    mags: list[pd.DataFrame] = []
    magdf = src.get("MAG")
    mag_map = {"mag_x": ["MagX"], "mag_y": ["MagY"], "mag_z": ["MagZ"]}
    if magdf is not None:
        col = _instance_col(magdf)
        if col is not None:
            for inst in sorted(magdf[col].unique()):
                m = _build(magdf[magdf[col] == inst], mag_map, t0)
                if m is not None:
                    mags.append(m)
        else:
            m = _build(magdf, mag_map, t0)
            if m is not None:
                mags.append(m)
    for extra in ("MAG2", "MAG3"):
        m = _build(src.get(extra), mag_map, t0)
        if m is not None:
            mags.append(m)
    if mags:
        flight.mag = mags[0]
        flight.extra_mags = mags[1:]

    # ---------------------------------------------------------------- EKF
    ekf_raw = src.get("XKF4")
    if ekf_raw is None:
        ekf_raw = src.get("NKF4")
    if ekf_raw is None:
        ekf_raw = src.get("EKF4")  # ArduPilot ≤3.4 (EKF1)
    if ekf_raw is not None:
        flight.ekf = _build(
            _select_instance(ekf_raw, 0),
            {"vel_ratio": ["SV"], "pos_ratio": ["SP"], "hgt_ratio": ["SH"], "mag_ratio": ["SM"],
             "tas_ratio": ["SVT"], "fault_status": ["FS"], "primary": ["PI"]},
            t0,
        )  # fmt: skip

    # ---------------------------------------------------------------- güç, baro, ctun, imu
    flight.power = _build(src.get("POWR"), {"vcc": ["Vcc"], "vservo": ["VServo"], "flags": ["Flags"]}, t0)
    baro = src.get("BARO")
    if baro is not None:
        flight.baro = _build(
            _select_instance(baro, 0), {"alt": ["Alt"], "press": ["Press"], "climb": ["CRt"]}, t0
        )
    ctun = src.get("CTUN")
    if ctun is not None:
        c = _build(
            ctun,
            {"thr_out": ["ThO"], "thr_hover": ["ThH"], "alt": ["Alt"], "des_alt": ["DAlt"],
             "baro_alt": ["BAlt"], "climb_rate": ["CRt"], "des_climb_rate": ["DCRt"]},
            t0,
        )  # fmt: skip
        if c is not None:
            for col_name, raw_name in (("climb_rate", "CRt"), ("des_climb_rate", "DCRt")):
                if col_name in c and src.fmt_char("CTUN", raw_name) in ("h", "i"):
                    c[col_name] = c[col_name] / 100.0  # cm/s → m/s
            if "thr_out" in c and (vehicle == "plane" or float(c["thr_out"].abs().max()) > 1.5):
                c["thr_out"] = c["thr_out"] / 100.0  # ArduPlane yüzde yazar
        flight.ctun = c
    imu = src.get("IMU")
    if imu is not None:
        flight.imu = _build(
            _select_instance(imu, 0),
            {"acc_x": ["AccX"], "acc_y": ["AccY"], "acc_z": ["AccZ"], "gyr_x": ["GyrX"], "gyr_y": ["GyrY"],
             "gyr_z": ["GyrZ"]},
            t0,
        )  # fmt: skip
    flight.imu_batch = _imu_batch(src, t0)
    flight.esc = _esc(src, t0)

    # ---------------------------------------------------------------- sabit kanat: hava hızı, TECS
    arsp = src.get("ARSP")
    if arsp is not None:
        flight.airspeed = _build(
            _select_instance(arsp, 0), {"airspeed": ["Airspeed"], "healthy": ["H", "Health"]}, t0
        )
    if flight.airspeed is None and ctun is not None and "As" in ctun.columns:
        flight.airspeed = _build(ctun, {"airspeed": ["As"]}, t0)  # ArduPlane CTUN.As
    tecs = src.get("TECS")
    if tecs is not None:
        tc = _build(
            tecs, {"alt": ["h"], "alt_dem": ["hdem"], "spd": ["sp"], "spd_dem": ["spdem"], "thr": ["th"]}, t0
        )
        if tc is not None and "thr" in tc and float(tc["thr"].abs().max()) > 1.5:
            tc["thr"] = tc["thr"] / 100.0  # eski sürümlerde yüzde
        flight.tecs = tc

    # ---------------------------------------------------------------- olaylar
    flight.events = _events(src, t0, vehicle)
    flight.commands = _commands(src, t0)

    if keep_raw:
        flight.raw = {name: df for name in src.message_counts() if (df := src.get(name)) is not None}
    flight.meta = {
        "engine": src.engine,
        "bad_bytes": src.bad_bytes,
        "truncated": src.truncated,
        "message_counts": src.message_counts(),
        **sensor_health(_sensor_records(src, t0, params)),
    }
    return flight


def _sensor_records(src: _Source, t0: float, params: dict[str, float]) -> Iterator[SensorRecord]:
    """Kullanılan her sensörün sağlık bayrakları.

    Yeni sürümlerde sensör numarası mesajın içindedir, eskilerde ikinci ve üçüncü sensörün kendi mesajı vardır.
    Kapatılmış sensör (``COMPASS_USE2 = 0`` gibi) uçuşu etkilemez, atlanır.
    """
    for kind, messages, flags, axes, use in HEALTH_SOURCES:
        for k, message in enumerate(messages):
            df = src.get(message)
            t = _time_s(df) if df is not None else None
            if df is None or t is None:
                continue
            flag = next((c for c in flags if c in df.columns), None)
            values = df[list(axes)].to_numpy(dtype=float) if axes and set(axes) <= set(df.columns) else None
            if flag is None and values is None:
                continue
            col = _instance_col(df)
            for inst, rows in df.groupby(col).indices.items() if col else [(0, np.arange(len(df)))]:
                number = k + int(inst)
                if use and params.get(f"{use}{number + 1 if number else ''}", 1) == 0:
                    continue
                healthy = df[flag].to_numpy()[rows] != 0 if flag else np.ones(len(rows), dtype=bool)
                yield SensorRecord(
                    kind, number, t[rows] - t0, healthy, None if values is None else values[rows]
                )


def _motor_channels(params: dict[str, float], rcou: pd.DataFrame) -> list[tuple[int, int]]:
    """(motor no, RCOU kanal no) listesi. SERVOn_FUNCTION > FRAME_CLASS > veri sezgisi."""
    by_func: dict[int, int] = {}
    for k, v in params.items():
        m = re.fullmatch(r"SERVO(\d+)_FUNCTION", k)
        if not m:
            continue
        f = int(v)
        if 33 <= f <= 40:
            by_func[f - 32] = int(m.group(1))
        elif 82 <= f <= 85:
            by_func[f - 73] = int(m.group(1))
    if by_func:
        return sorted(by_func.items())
    outputs = FRAME_CLASS_MOTORS.get(int(params.get("FRAME_CLASS", 0) or 0))
    if outputs:
        return [(k, k) for k in outputs]
    # sezgisel: değişen ve 900-2200 aralığındaki ilk kanallar
    active = []
    for ch in range(1, 15):
        col = f"C{ch}"
        if col not in rcou.columns:
            break
        s = rcou[col].astype(float)
        if s.max() > 900 and s.max() < 2300 and s.std() > 5:
            active.append(ch)
        elif active:
            break
    return [(i + 1, ch) for i, ch in enumerate(active)] or [(1, 1), (2, 2), (3, 3), (4, 4)]


def _mode_of(value: Any, modes: dict[int, str]) -> tuple[int, str]:
    """MODE kaydının (numara, ad) karşılığı. Eski metin loglarında numara yerine ad yazılıdır (ör. "AltHold")."""
    try:
        num = int(value)
    except ValueError:
        key = re.sub(r"[^A-Z0-9]", "", str(value).upper())
        num = next((n for n, m in modes.items() if m.replace("_", "") == key), -1)
        return num, modes.get(num, str(value).upper())
    return num, modes.get(num, f"MODE_{num}")


def _events(src: _Source, t0: float, vehicle: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    modes = MODES_BY_VEHICLE.get(vehicle, MODES_BY_VEHICLE["copter"])

    mode = src.get("MODE")
    num_col = next((c for c in ("ModeNum", "Mode") if mode is not None and c in mode.columns), None)
    if mode is not None and num_col is not None:
        tm = _time_s(mode)
        for i in range(len(mode)):
            num, mode_name = _mode_of(mode[num_col].iloc[i], modes)
            rsn = int(mode["Rsn"].iloc[i]) if "Rsn" in mode.columns else None
            rname, rtext = (
                MODE_REASONS.get(rsn, (str(rsn), "bilinmiyor")) if rsn is not None else (None, None)
            )
            events.append(
                {
                    "t": float(tm[i] - t0) if tm is not None else 0.0,
                    "type": "mode",
                    "mode": mode_name,
                    "mode_num": num,
                    "reason": rsn,
                    "reason_name": rname,
                    "reason_text": rtext,
                    "failsafe": rsn in FAILSAFE_REASONS if rsn is not None else False,
                    "text": f"Mod: {mode_name}" + (f" ({rtext})" if rtext else ""),
                }
            )

    err = src.get("ERR")
    if err is not None:
        tm = _time_s(err)
        for i in range(len(err)):
            sub = int(err["Subsys"].iloc[i])
            code = int(err["ECode"].iloc[i])
            name, _, is_fs = ERR_SUBSYSTEMS.get(sub, (f"SUBSYS_{sub}", "", False))
            etype = "error"
            if name == "CRASH_CHECK" and code in (1, 2):
                etype = "crash"
            elif is_fs and code != 0:
                etype = "failsafe"
            events.append(
                {
                    "t": float(tm[i] - t0) if tm is not None else 0.0,
                    "type": etype,
                    "subsys": sub,
                    "subsys_name": name,
                    "code": code,
                    "resolved": code == 0,
                    "text": err_code_text(sub, code, vehicle),
                }
            )

    has_arm_msg = False
    arm = src.get("ARM")
    if arm is not None and "ArmState" in arm.columns:
        has_arm_msg = True
        tm = _time_s(arm)
        prev = None
        for i in range(len(arm)):
            state = int(arm["ArmState"].iloc[i])
            if state == prev:
                continue
            prev = state
            events.append(
                {
                    "t": float(tm[i] - t0) if tm is not None else 0.0,
                    "type": "arm" if state else "disarm",
                    "text": "Motorlar arm edildi" if state else "Motorlar disarm edildi",
                }
            )

    ev = src.get("EV")
    if ev is not None:
        tm = _time_s(ev)
        for i in range(len(ev)):
            eid = int(ev["Id"].iloc[i])
            ename, etext = EVENTS.get(eid, (f"EV_{eid}", f"olay {eid}"))
            t = float(tm[i] - t0) if tm is not None else 0.0
            if eid in (10, 11) and not has_arm_msg:
                events.append({"t": t, "type": "arm" if eid == 10 else "disarm", "text": etext})
                continue
            if eid in (10, 11):
                continue
            etype = "event"
            if eid == 19:
                etype = "gps_lost"
            elif eid == 51:
                etype = "crash"
            events.append({"t": t, "type": etype, "id": eid, "name": ename, "text": etext})

    events.sort(key=lambda e: e["t"])
    return events


def _commands(src: _Source, t0: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cmd = src.get("CMD")
    if cmd is not None:
        tm = _time_s(cmd)
        for i in range(len(cmd)):
            r = cmd.iloc[i]
            out.append(
                {
                    "t": float(tm[i] - t0) if tm is not None else 0.0,
                    "source": "CMD",
                    "num": int(r.get("CNum", -1)),
                    "total": int(r.get("CTot", -1)),
                    "id": int(r.get("CId", -1)),
                    "lat": float(r.get("Lat", np.nan)),
                    "lon": float(r.get("Lng", np.nan)),
                    "alt": float(r.get("Alt", np.nan)),
                    "params": [float(r.get(f"Prm{k}", 0.0)) for k in range(1, 5)],
                    "frame": int(r.get("Frame", -1)),
                }
            )
    mavc = src.get("MAVC")
    if mavc is not None:
        tm = _time_s(mavc)
        for i in range(len(mavc)):
            r = mavc.iloc[i]
            out.append(
                {
                    "t": float(tm[i] - t0) if tm is not None else 0.0,
                    "source": "MAVC",
                    "id": int(r.get("Cmd", -1)),
                    "src_sys": int(r.get("SS", -1)),
                    "src_comp": int(r.get("SC", -1)),
                    "params": [float(r.get(f"P{k}", np.nan)) for k in range(1, 5)],
                    "result": int(r.get("Res", -1)),
                }
            )
    out.sort(key=lambda c: c["t"])
    return out
