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
    t = max(0.0, float(t))
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"


def fmt_intervals(intervals: list[tuple[float, float]], limit: int = 3) -> str:
    parts = [f"{fmt_time(a)}–{fmt_time(b)}" for a, b in intervals[:limit]]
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
    """Aracın havada olduğu zaman aralıkları (arm'lı ve irtifa/gaz eşiği üstünde)."""
    fcfg = (cfg or {}).get("flight", {})
    alt_thr = float(fcfg.get("airborne_alt_m", 1.0))
    thr_thr = float(fcfg.get("airborne_throttle", 0.2))
    min_s = float(fcfg.get("min_flight_s", 5.0))
    armed = log.armed_intervals()
    alt = altitude_series(log)
    if alt is not None and len(alt) > 5:
        t = alt.index.to_numpy(dtype=float)
        sm = alt.rolling(5, center=True, min_periods=1).median().to_numpy()
        mask = (sm > alt_thr) & in_intervals(t, armed)
        iv = runs(mask, t, 0.0)
    else:
        thr = throttle_series(log)
        if thr is None or len(thr) < 5:
            return armed
        t = thr.index.to_numpy(dtype=float)
        mask = (thr.rolling(5, center=True, min_periods=1).median().to_numpy() > thr_thr) & in_intervals(
            t, armed
        )
        iv = runs(mask, t, 0.0)
    iv = merge_intervals(iv + land_detector_intervals(log), gap=2.0)
    return [(a, b) for a, b in iv if b - a >= min_s]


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
    """Hover anları: havada, düşük dikey hız, (varsa) düşük yatay hız."""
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
    return m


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
