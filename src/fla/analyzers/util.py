"""Analiz modülleri için ortak yardımcılar: uçuş fazları, aralık tespiti, spektrum."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal

from fla.models import FlightLog


# ---------------------------------------------------------------------- aralıklar
def runs(mask: np.ndarray, t: np.ndarray, min_duration: float = 0.0) -> list[tuple[float, float]]:
    """``mask`` True olan ardışık bölgelerin (t_başlangıç, t_bitiş) listesi."""
    mask = np.asarray(mask, dtype=bool)
    t = np.asarray(t, dtype=float)
    if len(mask) == 0 or not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    out = []
    for s, e in zip(starts, ends, strict=True):
        t0, t1 = float(t[s]), float(t[e])
        if t1 - t0 >= min_duration or (min_duration <= 0):
            out.append((t0, t1))
    return out


def in_intervals(t: np.ndarray | pd.Index, intervals: list[tuple[float, float]]) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    m = np.zeros(len(t), dtype=bool)
    for a, b in intervals:
        m |= (t >= a) & (t <= b)
    return m


def vibration_limits(autopilot: str | None, cfg: dict[str, Any]) -> tuple[float, float]:
    """(uyarı, kritik) titreşim sınırı, m/s².

    PX4'te metrik, filtrelenmiş sensor_combined ivmesinden türetilir: ArduPilot VIBE'dan düşük çıkar.
    Eşikler Flight Review'daki etiketli uçuşlardan seçildi (sağlıklı uçuşlarda p95 ≤ ~8 m/s²).
    """
    c = cfg.get("vibration", {}) or {}
    if autopilot == "px4":
        return float(c.get("px4_warn", 10.0)), float(c.get("px4_critical", 20.0))
    return float(c.get("warn", 30.0)), float(c.get("critical", 60.0))


def merge_intervals(intervals: list[tuple[float, float]], gap: float = 0.0) -> list[tuple[float, float]]:
    if not intervals:
        return []
    iv = sorted(intervals)
    out = [iv[0]]
    for a, b in iv[1:]:
        if a <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def total_duration(intervals: list[tuple[float, float]]) -> float:
    return float(sum(b - a for a, b in intervals))


def fmt_time(t: float | None) -> str:
    if t is None or (isinstance(t, float) and math.isnan(t)):
        return "-"
    m, s = divmod(round(max(0.0, float(t)), 1), 60)  # önce yuvarlanır: 59.97 → 01:00.0
    return f"{int(m):02d}:{s:04.1f}"


def fmt_span(t0: float | None, t1: float | None = None) -> str:
    """Zaman aralığı; tek bir an ise yalnızca o an."""
    a, b = fmt_time(t0), fmt_time(t1)
    return a if t1 is None or a == b else f"{a}–{b}"


def fmt_intervals(intervals: list[tuple[float, float]], limit: int = 3) -> str:
    parts = [fmt_span(a, b) for a, b in intervals[:limit]]
    if len(intervals) > limit:
        parts.append(f"(+{len(intervals) - limit} aralık)")
    return ", ".join(parts)


# ---------------------------------------------------------------------- uçuş fazları
def altitude_series(log: FlightLog) -> pd.Series | None:
    """Kalkış noktasına göre irtifa (m). Öncelik: CTUN.Alt > baro > GPS."""
    if log.ctun is not None and "alt" in log.ctun and log.ctun["alt"].notna().any():
        return log.ctun["alt"].astype(float)
    ref_t = _first_arm_time(log)
    for tbl, col in ((log.baro, "alt"), (log.gps, "alt")):
        if tbl is not None and col in tbl and tbl[col].notna().sum() > 5:
            s = tbl[col].astype(float).dropna()
            before = s[s.index <= ref_t] if ref_t is not None else s.iloc[:5]
            ground = float(before.iloc[-5:].median()) if len(before) else float(s.iloc[:5].median())
            return s - ground
    return None


def _first_arm_time(log: FlightLog) -> float | None:
    for e in log.events:
        if e.get("type") == "arm":
            return float(e["t"])
    return None


def throttle_series(log: FlightLog) -> pd.Series | None:
    if log.ctun is not None and "thr_out" in log.ctun:
        return log.ctun["thr_out"].astype(float)
    if log.motors is not None:
        pmin, pmax = log.motor_pwm_range
        return ((log.motors.mean(axis=1) - pmin) / (pmax - pmin)).clip(0, 1)
    return None


def airborne_intervals(log: FlightLog, cfg: dict[str, Any] | None = None) -> list[tuple[float, float]]:
    """Aracın havada olduğu zaman aralıkları (kara ve su altı aracında: arm'lı süre).

    Otopilotun iniş algılayıcısı kayıtlıysa karar onundur; yoksa arm'lı ve irtifa/gaz eşiği üstündeki süre alınır.
    Çok motorluda gazın sıfırda kaldığı süre iki durumda da çıkarılır (``_idle_on_ground``).
    """
    fcfg = (cfg or {}).get("flight", {})
    alt_thr = float(fcfg.get("airborne_alt_m", 1.0))
    thr_thr = float(fcfg.get("airborne_throttle", 0.2))
    min_s = float(fcfg.get("min_flight_s", 5.0))
    if log.vehicle_type in ("rover", "sub"):
        return [(a, b) for a, b in log.armed_intervals() if b - a >= min_s]
    open_iv = _undecided_by_land_detector(log)
    level, limit = altitude_series(log), alt_thr
    if level is None or len(level) <= 5:
        level, limit = throttle_series(log), thr_thr
    if level is not None and len(level) >= 5:
        t = level.index.to_numpy(dtype=float)
        sm = level.rolling(5, center=True, min_periods=1).median().to_numpy()
        iv = runs((sm > limit) & in_intervals(t, open_iv), t, 0.0)
    else:
        iv = open_iv
    iv = merge_intervals(iv + land_detector_intervals(log), gap=2.0)
    iv = _subtract(iv, _idle_on_ground(log, fcfg))
    return [(a, b) for a, b in iv if b - a >= min_s]


def _idle_on_ground(log: FlightLog, fcfg: dict[str, Any]) -> list[tuple[float, float]]:
    """Çok motorlu aracın arm'lı ama yerde durduğu aralıklar.

    Titreşim, rüzgâr veya eğimli zemin iniş algılayıcısını yanıltabilir: araç dokunduktan sonra motorlar disarm'a
    kadar en düşük devirde döner. Gaz sıfırken havada kalınamaz; 5 sn'lik serbest düşüş 100 m'den fazladır.
    Düşüş uçuşun parçasıdır: aralık, araç son yüksekliğine (3 m payla) indikten ve gazın kesilmesinden 2 sn sonra
    başlar; böylece dokunuş ya da çarpma anı da uçuşta kalır.
    """
    if log.vehicle_type != "copter" or log.ctun is None or "thr_out" not in log.ctun:
        return []
    thr = log.ctun["thr_out"].astype(float).dropna()
    alt = altitude_series(log)
    min_s = float(fcfg.get("idle_min_s", 5.0))
    out = []
    for a, b in runs(thr.to_numpy() < float(fcfg.get("idle_throttle", 0.05)), thr.index.to_numpy(), min_s):
        start = a + 2.0
        part = alt[(alt.index >= a) & (alt.index <= b)].dropna() if alt is not None else None
        if part is not None and len(part):
            start = max(start, float(part.index[int(np.argmax(part.to_numpy() <= float(part.min()) + 3.0))]))
        if start < b:
            out.append((start, b))
    return out


def _subtract(iv: list[tuple[float, float]], cut: list[tuple[float, float]]) -> list[tuple[float, float]]:
    for x, y in cut:
        iv = [p for a, b in iv for p in ((a, min(b, x)), (max(a, y), b)) if p[1] > p[0]]
    return iv


def land_detector_intervals(log: FlightLog) -> list[tuple[float, float]]:
    """Otopilotun kendi iniş algılayıcısına göre havada geçen aralıklar.

    ArduPilot ``EV`` 28 (NOT_LANDED) → 18 (LAND_COMPLETE), PX4 ``vehicle_land_detected``. Barometre
    kayması veya alçak (≈1 m) hover'da irtifa eşiği yetmediğinde uçuşu yine yakalar. Disarm da uçuşu bitirir.
    """
    evs = sorted(
        (
            e
            for e in log.events
            if e.get("name") in ("NOT_LANDED", "LAND_COMPLETE") or e.get("type") == "disarm"
        ),
        key=lambda e: e["t"],
    )
    out: list[tuple[float, float]] = []
    start: float | None = None
    for e in evs:
        if e.get("name") == "NOT_LANDED":
            if start is None:
                start = float(e["t"])
        elif start is not None:
            out.append((start, float(e["t"])))
            start = None
    if start is not None:
        out.append((start, log.duration_s))
    armed = log.armed_intervals()
    return [(max(a, x), min(b, y)) for a, b in out for x, y in armed if min(b, y) > max(a, x)]


def _undecided_by_land_detector(log: FlightLog) -> list[tuple[float, float]]:
    """Arm'lı sürenin iniş algılayıcının karar vermediği bölümü.

    NOT_LANDED kaydı varsa algılayıcı çalışıyordur; kalkıştan önce ve inişten sonra araç yerdedir (irtifa
    EKF/barometre ofseti yüzünden 1-2 m görünse bile). Log havadayken başladıysa ilk kayıt LAND_COMPLETE olur ve
    o ana kadarki bölüm belirsizdir.
    """
    armed = log.armed_intervals()
    marks = sorted(
        (e["t"], e["name"]) for e in log.events if e.get("name") in ("NOT_LANDED", "LAND_COMPLETE")
    )
    if not any(name == "NOT_LANDED" for _, name in marks):
        return armed
    t_first, first = marks[0]
    return [] if first == "NOT_LANDED" else [(a, min(b, t_first)) for a, b in armed if a < t_first]


def airborne_mask(
    log: FlightLog, index: pd.Index | np.ndarray, cfg: dict[str, Any] | None = None
) -> np.ndarray:
    return in_intervals(np.asarray(index, dtype=float), airborne_intervals(log, cfg))


def airborne_part(
    df: pd.DataFrame | None, log: FlightLog, cfg: dict[str, Any] | None = None, fallback_all: bool = True
) -> pd.DataFrame | None:
    """Tablonun havada geçen kısmı. Havada kalma tespit edilemezse (``fallback_all``) tamamı."""
    if df is None or df.empty:
        return None
    m = airborne_mask(log, df.index, cfg)
    if m.any():
        return df[m]
    return df if fallback_all else None


def hover_mask(log: FlightLog, index: pd.Index, cfg: dict[str, Any]) -> np.ndarray:
    """Hover anları: havada, düşük dikey hız, (varsa) düşük yatay hız ve küçük eğim.

    Rüzgâra karşı yatan araç yerinde dursa da motorları farklı çalışır; bu, ağırlık merkezi kayması değildir.
    """
    mcfg = cfg.get("motors", {})
    max_climb = float(mcfg.get("hover_max_climb_mps", 0.5))
    t = np.asarray(index, dtype=float)
    m = airborne_mask(log, index, cfg)
    alt = altitude_series(log)
    if alt is not None and len(alt) > 10:
        a = alt.astype(float)
        tt = a.index.to_numpy(dtype=float)
        dt = np.gradient(tt)
        dt[dt <= 0] = np.nan
        vz = (
            pd.Series(np.gradient(a.to_numpy()) / dt, index=a.index)
            .rolling(9, center=True, min_periods=1)
            .mean()
        )
        vz_i = np.interp(t, tt, np.nan_to_num(vz.to_numpy()))
        m &= np.abs(vz_i) < max_climb
    if log.gps is not None and "speed" in log.gps and log.gps["speed"].notna().sum() > 5:
        sp = log.gps["speed"].astype(float).ffill().fillna(0.0)
        sp_i = np.interp(t, sp.index.to_numpy(dtype=float), sp.to_numpy())
        m &= sp_i < 1.5
    if log.attitude is not None and has_attitude(log):
        lean = np.hypot(*lean_vector(log.attitude, t))
        m &= ~(lean > np.tan(np.radians(float(mcfg.get("hover_max_tilt_deg", 15.0)))))
    return m


# GUIDED/OFFBOARD listede yok: araç o modlarda bilgisayar komutuyla zaten hareket eder
HOLD_MODES = frozenset({"LOITER", "POSHOLD", "BRAKE", "POSCTL", "AUTO_LOITER", "POSITION_SLOW"})


# Kayıttaki istenen açının izlenmediği modlar. Uçakta MANUAL'de yüzeyleri pilot sürer, STABILIZE ve TRAINING'de
# hedef hep 0'dır (pilot kanadı doğrudan yatırır), ACRO'da açı değil dönüş hızı izlenir.
# PX4 multikopterinde MANUAL adı açı kontrollü moda aittir; bu yüzden liste araç tipine göredir.
UNTRACKED_MODES = {
    "copter": frozenset({"ACRO", "FLIP", "THROW", "TURTLE"}),
    "plane": frozenset({"MANUAL", "STABILIZE", "TRAINING", "ACRO", "QACRO", "INITIALISING"}),
}


def mode_mask(log: FlightLog, t: np.ndarray, modes: frozenset[str]) -> np.ndarray:
    """``modes`` içindeki bir modda geçen anlar (mod kaydı yoksa hiçbiri)."""
    ev = [e for e in log.events if e.get("type") == "mode"]
    ends = [float(e["t"]) for e in ev[1:]] + [log.duration_s]
    spans = [(float(e["t"]), end) for e, end in zip(ev, ends, strict=False) if str(e.get("mode")) in modes]
    return in_intervals(t, spans) if spans else np.zeros(len(t), dtype=bool)


def tracked_part(log: FlightLog, attitude: pd.DataFrame) -> pd.DataFrame:
    """Tutum kaydının, otopilotun istenen açıyı izlediği modlarda geçen bölümü."""
    modes = UNTRACKED_MODES.get(log.vehicle_type, frozenset())
    return attitude[~mode_mask(log, attitude.index.to_numpy(dtype=float), modes)]


def hold_mask(log: FlightLog, t: np.ndarray) -> np.ndarray:
    """Konum tutma modunda ve (kumanda kaydı varsa) yatay çubukların merkezde olduğu anlar."""
    m = mode_mask(log, t, HOLD_MODES)
    if log.rcin is not None and {"c1", "c2"} <= set(log.rcin.columns):
        for ch in ("c1", "c2"):
            m &= np.abs(interp_to(log.rcin[ch], t) - 1500) < 60
    return m


def bearing_deg(north: float, east: float) -> int:
    """Pusula yönü (0-359°)."""
    return round(float(np.degrees(np.arctan2(east, north)))) % 360


def has_attitude(log: FlightLog) -> bool:
    return log.attitude is not None and {"roll", "pitch", "yaw"} <= set(log.attitude.columns)


def lean_vector(attitude: pd.DataFrame, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """İtkinin yatay bileşeni / düşey bileşeni (kuzey, doğu): multikopterde yatay ivme = g × bu vektör."""
    roll, pitch, yaw = (np.radians(interp_to(attitude[c], t)) for c in ("roll", "pitch", "yaw"))
    fwd, right = -np.tan(np.clip(pitch, -1.2, 1.2)), np.tan(np.clip(roll, -1.2, 1.2))
    return fwd * np.cos(yaw) - right * np.sin(yaw), fwd * np.sin(yaw) + right * np.cos(yaw)


def lean_limit_deg(log: FlightLog) -> float | None:
    """Otopilotun multikoptere izin verdiği en büyük eğim (°); parametre loglanmamışsa ``None``."""
    if log.autopilot == "px4":
        return log.params.get("MPC_TILTMAX_AIR")
    centi = log.params.get("ANGLE_MAX")  # ArduPilot 4.7'de ATC_ANGLE_MAX (derece)
    return log.params.get("ATC_ANGLE_MAX") or (centi / 100.0 if centi else None)


def at_lean_limit(lean_n: np.ndarray, lean_e: np.ndarray, limit_deg: float) -> np.ndarray:
    """Otopilotun eğimi sınırladığı anlar. Sınırın çok üstündeki eğim komut değildir, kontrol kaybıdır."""
    lean = np.degrees(np.arctan(np.hypot(lean_n, lean_e)))
    return np.asarray((lean >= 0.9 * limit_deg) & (lean <= 1.25 * limit_deg))


def leaning_against(
    lean_n: np.ndarray, lean_e: np.ndarray, limit_deg: float, north: float, east: float
) -> bool:
    """Araç, (north, east) yönündeki harekete karşı eğim sınırında mı yatıyor?"""
    at_limit = at_lean_limit(lean_n, lean_e, limit_deg)
    ln, le = float(np.mean(lean_n)), float(np.mean(lean_e))
    size = np.hypot(ln, le) * np.hypot(north, east)
    return bool(at_limit.mean() > 0.5 and size > 0 and (ln * north + le * east) / size < -0.7)


def gps_local(log: FlightLog, rate: float = 5.0) -> pd.DataFrame | None:
    """GPS'i düzgün örneklemeli yerel NE (m), irtifa ve yer hızı bileşenleri tablosuna çevirir."""
    g = log.gps
    if g is None or not {"lat", "lon"} <= set(g.columns):
        return None
    ok = g[["lat", "lon"]].notna().all(axis=1)
    if "fix_type" in g:
        ok &= g["fix_type"] >= 3
    g = g[ok]
    if len(g) < 20:
        return None
    t = g.index.to_numpy(dtype=float)
    n, e = to_local_ne(
        g["lat"].to_numpy(), g["lon"].to_numpy(), float(g["lat"].iloc[0]), float(g["lon"].iloc[0])
    )
    tt = np.arange(t[0], t[-1], 1.0 / rate)
    df = pd.DataFrame(
        {"n": np.interp(tt, t, n), "e": np.interp(tt, t, e)},
        index=pd.Index(tt, name="t"),
    )
    if "alt" in g:
        df["alt"] = np.interp(tt, t, g["alt"].to_numpy(dtype=float))
    if {"speed", "course"} <= set(g.columns) and len(
        v := g[["speed", "course"]].astype(float).dropna()
    ) >= 20:
        tv, course = v.index.to_numpy(dtype=float), np.radians(v["course"].to_numpy())
        df["vn"] = np.interp(tt, tv, v["speed"].to_numpy() * np.cos(course))
        df["ve"] = np.interp(tt, tv, v["speed"].to_numpy() * np.sin(course))
    # kayıt boşluklarını (fix kaybı) işaretle
    gap = np.interp(tt, t[1:], np.diff(t)) if len(t) > 1 else np.zeros(len(tt))
    df["gap"] = gap > 2.0
    return df


def uniform(series: pd.Series, fs: float | None = None) -> tuple[np.ndarray, float]:
    """Seriyi düzgün örneklemeli diziye çevirir (spektrum analizi için)."""
    s = series.dropna()
    t = s.index.to_numpy(dtype=float)
    if len(t) < 4:
        return np.asarray(s.to_numpy(), dtype=float), fs or 1.0
    if fs is None:
        dt = np.median(np.diff(t))
        fs = 1.0 / dt if dt > 0 else 1.0
    tt = np.arange(t[0], t[-1], 1.0 / fs)
    return np.interp(tt, t, s.to_numpy(dtype=float)), float(fs)


def sample_rate(index: pd.Index) -> float:
    t = np.asarray(index, dtype=float)
    if len(t) < 3:
        return 0.0
    dt = np.median(np.diff(t))
    return float(1.0 / dt) if dt > 0 else 0.0


def dominant_peak(x: np.ndarray, fs: float, fmin: float, fmax: float) -> dict[str, float] | None:
    """Welch spektrumunda [fmin, fmax] aralığındaki baskın tepe.

    Dönüş: ``freq`` (Hz), ``ratio`` (tepe gücü / bant medyanı), ``amplitude`` (tepe bileşeninin
    yaklaşık sinüs genliği, sinyal biriminde).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 64 or fs <= 2 * fmin:
        return None
    nper = int(min(len(x), max(64, 2 ** int(np.log2(fs * 4)))))
    f, p = signal.welch(signal.detrend(x), fs=fs, nperseg=nper, scaling="spectrum")
    return peak_in_spectrum(f, p, fmin, min(fmax, fs / 2 * 0.98))


def fmt_ratio(r: float) -> str:
    """Tepe/medyan oranını okunur yazar: çok büyük oranlar (temiz sinüs) '>1000' olur."""
    return ">1000" if r > 1000 else f"{r:.0f}"


def peak_in_spectrum(f: np.ndarray, p: np.ndarray, fmin: float, fmax: float) -> dict[str, float] | None:
    """'spectrum' ölçekli güç spektrumunda [fmin, fmax] aralığındaki baskın tepe.

    Yalnızca gerçek yerel maksimumlar (iki komşusundan da büyük; bant kenarında bandın dışındaki
    komşuyla karşılaştırılır) aday olur: aşağı doğru azalan (1/f) bir spektrumda bant kenarı tepe
    sayılmaz. ``ratio`` tepenin çevresine göre (``[f/2, 2f]`` aralığının medyanı) hesaplanır.
    """
    band = np.flatnonzero((f >= fmin) & (f <= fmax))
    if len(band) < 3:
        return None
    cand = band[(band > 0) & (band < len(p) - 1)]
    cand = cand[(p[cand] > p[cand - 1]) & (p[cand] >= p[cand + 1])]
    if len(cand) == 0:
        return None
    i = int(cand[np.argmax(p[cand])])
    fpk = float(f[i])
    near = (f >= fpk / 2) & (f <= fpk * 2)
    med = float(np.median(p[near])) or 1e-12
    # 'spectrum' ölçeklemede tepe gücü ≈ A²/2 (pencere etkisiyle kabaca)
    amp = math.sqrt(2.0 * float(p[max(0, i - 1) : i + 2].sum()))
    return {"freq": fpk, "ratio": float(p[i] / med), "amplitude": amp}


def batch_spectrum(
    df: pd.DataFrame, col: str, max_nper: int = 1024, scaling: str = "spectrum"
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Batch sampler kesitlerinin ortalama Welch spektrumu: ``(f, p, fs)``.

    Her batch ayrı ayrı (kendi içinde sürekli olduğu için) analiz edilir ve spektrumlar
    ortalanır. Örnekleme hızı ilk geçerli batch'ten farklı olanlar karıştırılmaz.
    """
    if df is None or df.empty or col not in df or "batch" not in df or "rate" not in df:
        return None
    batches = df["batch"].to_numpy()
    vals = df[col].to_numpy(dtype=float)
    rates = df["rate"].to_numpy(dtype=float)
    cuts = np.flatnonzero(np.diff(batches)) + 1
    segs = [seg for seg in np.split(np.arange(len(df)), cuts) if len(seg) >= 64]
    segs = [
        seg
        for seg in segs
        if np.isfinite(rates[seg[0]]) and rates[seg[0]] > 0 and np.isfinite(vals[seg]).all()
    ]
    if not segs:
        return None
    fs_ref = float(rates[segs[0][0]])
    segs = [seg for seg in segs if abs(float(rates[seg[0]]) - fs_ref) <= 0.01 * fs_ref]
    # En sık görülen batch uzunluğu; farklı uzunluktakiler aynı frekans ızgarasını vermez
    lengths = np.array([len(seg) for seg in segs])
    L = int(np.argmax(np.bincount(lengths)))
    X = np.stack([vals[seg] for seg in segs if len(seg) == L])
    f, p = signal.welch(X, fs=fs_ref, nperseg=min(L, max_nper), detrend="linear", scaling=scaling, axis=-1)
    return f, p.mean(axis=0), fs_ref


def wrap180(a: np.ndarray | pd.Series) -> np.ndarray:
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def haversine_m(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def to_local_ne(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    r = 6378137.0
    n = np.radians(np.asarray(lat) - lat0) * r
    e = np.radians(np.asarray(lon) - lon0) * r * math.cos(math.radians(lat0))
    return n, e


def interp_to(series: pd.Series, index: pd.Index | np.ndarray) -> np.ndarray:
    s = series.dropna()
    if s.empty:
        return np.full(len(index), np.nan)
    return np.interp(np.asarray(index, dtype=float), s.index.to_numpy(dtype=float), s.to_numpy(dtype=float))


# Tek zayıf motorda diğer motorlar arasında kalan farkın, öne çıkan motorun farkına oranı (üst sınır). Dört motorda
# zayıf motoru yalnızca kendi komutu telafi eder, diğer üçü eşit kalır (kuramsal oran 0; yük kaymasında 1.5).
# Altı ve sekiz motorda karıştırıcı (mixer) telafiyi komşulara da dağıtır: 0.8 ve 1.0 (yük kaymasında 1.25 ve 1.5).
_SINGLE_MOTOR_SPREAD = {6: 1.0, 8: 1.2}


def single_outlier(values: pd.Series, low: bool = False) -> Any | None:
    """Motorlardan yalnızca biri diğerlerinin üstünde kalıyorsa onun etiketi, motorlar gruplar hâlinde ayrılıyorsa ``None``.

    ``low``: tek başına düşük kalan motor da aranır (RPM; büyük pervane daha yavaş döner).
    """
    if len(values) < 3:
        return None
    limit = _SINGLE_MOTOR_SPREAD.get(len(values), 0.5)
    for k in [values.idxmax()] + ([values.idxmin()] if low else []):
        others = values.drop(k)
        if float(others.max() - others.min()) <= limit * abs(float(values[k] - others.mean())):
            return k
    return None
