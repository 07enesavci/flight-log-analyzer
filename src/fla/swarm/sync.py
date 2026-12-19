"""Çoklu log zaman senkronizasyonu ve ortak ızgaraya yeniden örnekleme.

Öncelik: GPS zamanı (log başlangıcının UTC karşılığı) — tüm araçlar aynı
mutlak saate oturur. GPS zamanı yoksa ilk arm anları hizalanır (yaklaşık).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fla.analyzers.util import airborne_intervals, altitude_series, in_intervals, interp_to
from fla.models import FlightLog


@dataclass
class SyncedTrack:
    name: str
    offset_s: float  # log zamanı + offset = ortak zaman (s)
    method: str  # "gps" | "arm" | "none"
    t: np.ndarray  # ortak ızgara (s)
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray  # deniz seviyesi/ortak referanslı irtifa (m)
    airborne: np.ndarray  # bool


def _first_arm(log: FlightLog) -> float | None:
    for e in log.events:
        if e.get("type") == "arm":
            return float(e["t"])
    return None


def offsets(logs: list[FlightLog]) -> list[tuple[float, str]]:
    """Her log için (ofset_s, yöntem). Ortak zamanın sıfırı en erken başlayan logdur."""
    if all(lg.start_time_utc is not None for lg in logs):
        starts = [pd.Timestamp(lg.start_time_utc).timestamp() for lg in logs]
        t0 = min(starts)
        return [(s - t0, "gps") for s in starts]
    arms = [_first_arm(lg) for lg in logs]
    if all(a is not None for a in arms):
        return [(-float(a), "arm") for a in arms]  # type: ignore[arg-type]
    return [(0.0, "none") for _ in logs]


def _abs_alt(log: FlightLog) -> pd.Series | None:
    """Ortak referanslı irtifa: GPS irtifası (AMSL) varsa o, yoksa kalkışa göre irtifa."""
    g = log.gps
    if g is not None and "alt" in g.columns and g["alt"].notna().sum() > 5:
        rel = altitude_series(log)
        if rel is not None and len(rel) > 5:
            # Göreli irtifa daha düzgün: kalkış noktası AMSL irtifasıyla kaydır
            home_alt = float(g["alt"].dropna().iloc[: max(1, min(25, g["alt"].notna().sum()))].median())
            return rel + home_alt
        return g["alt"].astype(float)
    return altitude_series(log)


def synchronize(logs: list[FlightLog], names: list[str], hz: float = 10.0) -> list[SyncedTrack]:
    offs = offsets(logs)
    spans = [(off, off + lg.duration_s) for lg, (off, _) in zip(logs, offs, strict=True)]
    t_start = max(a for a, _ in spans)
    t_end = min(b for _, b in spans)
    if t_end - t_start < 1.0:  # örtüşme yoksa tüm aralığı kullan (mesafe hesaplanamaz)
        t_start, t_end = min(a for a, _ in spans), max(b for _, b in spans)
    grid = np.arange(t_start, t_end, 1.0 / hz)
    out = []
    for lg, name, (off, method) in zip(logs, names, offs, strict=True):
        local = grid - off
        nan = np.full(len(grid), np.nan)
        lat = lon = nan
        g = lg.gps
        if g is not None and "lat" in g.columns and g["lat"].notna().sum() > 2:
            lat = interp_to(g["lat"], local)
            lon = interp_to(g["lon"], local)
            # GPS örtüşmesi dışında ekstrapolasyon yapma
            valid = g["lat"].dropna().index
            outside = (local < valid.min()) | (local > valid.max())
            lat[outside] = np.nan
            lon[outside] = np.nan
        alt_s = _abs_alt(lg)
        alt = interp_to(alt_s, local) if alt_s is not None else nan
        airborne = in_intervals(local, airborne_intervals(lg))
        out.append(SyncedTrack(name, off, method, grid, lat, lon, alt, airborne))
    return out
