"""Çoklu log zaman senkronizasyonu ve ortak ızgaraya yeniden örnekleme.

Öncelik: GPS zamanı (log başlangıcının UTC karşılığı) — tüm araçlar aynı
mutlak saate oturur. GPS zamanı yoksa ilk arm anları hizalanır (yaklaşık).

Izgara, en az iki logun birlikte kapsadığı süreleri içerir: bir aracın logu erken bitse de kalanlar
karşılaştırılır, farklı günlerin logları arasındaki boşluk ise ızgaraya girmez.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from fla.analyzers.util import airborne_intervals, altitude_series, in_intervals, interp_to, merge_intervals
from fla.models import FlightLog

MIN_OVERLAP_S = 1.0  # iki log en az bu kadar birlikte kayıt yaptıysa karşılaştırılır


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
    shared: bool = True  # logun en az bir başka logla ortak zamanı var mı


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


def synchronize(
    logs: list[FlightLog], names: list[str], hz: float = 10.0, cfg: dict[str, Any] | None = None
) -> list[SyncedTrack]:
    offs = offsets(logs)
    spans = [(off, off + lg.duration_s) for lg, (off, _) in zip(logs, offs, strict=True)]
    common: list[tuple[float, float]] = []
    shared: set[int] = set()
    for i, j in combinations(range(len(logs)), 2):
        a, b = max(spans[i][0], spans[j][0]), min(spans[i][1], spans[j][1])
        if b - a >= MIN_OVERLAP_S:
            common.append((a, b))
            shared |= {i, j}
    if shared:
        # ortak zamanın sıfırı, başka logla örtüşen en erken log (saati bozuk tek bir log ekseni kaydırmasın)
        t0 = min(offs[k][0] for k in shared) if offs[0][1] == "gps" else 0.0
        offs = [(off - t0, method) for off, method in offs]
        grid = np.concatenate([np.arange(a - t0, b - t0, 1.0 / hz) for a, b in merge_intervals(common)])
    else:  # hiçbir çift karşılaştırılamaz: her log yalnızca gösterim için kendi başlangıcından alınır
        grid = np.arange(0.0, max(lg.duration_s for lg in logs), 1.0 / hz)
    out = []
    for k, (lg, name, (off, method)) in enumerate(zip(logs, names, offs, strict=True)):
        local = grid - off if shared else grid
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
        alt = interp_to(alt_s, local) if alt_s is not None else nan.copy()
        alt[(local < -1.0) | (local > lg.duration_s + 1.0)] = np.nan
        airborne = in_intervals(local, airborne_intervals(lg, cfg))
        out.append(SyncedTrack(name, off, method, grid, lat, lon, alt, airborne, k in shared))
    return out
