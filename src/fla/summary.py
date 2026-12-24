"""Uçuş özeti: süreler, irtifa, hız, mesafe, modlar, zaman çizelgesi."""

from __future__ import annotations

from typing import Any

import numpy as np

from fla.analyzers.util import airborne_intervals, altitude_series, haversine_m, in_intervals, total_duration
from fla.models import FlightLog


def mode_durations(log: FlightLog) -> list[dict[str, Any]]:
    """Her modda (arm'lı) geçen süre."""
    modes = [e for e in log.events if e.get("type") == "mode"]
    armed = log.armed_intervals()
    out: dict[str, float] = {}
    for i, e in enumerate(modes):
        a = float(e["t"])
        b = float(modes[i + 1]["t"]) if i + 1 < len(modes) else log.duration_s
        dur = 0.0
        for x, y in armed:
            lo, hi = max(a, x), min(b, y)
            if hi > lo:
                dur += hi - lo
        name = str(e.get("mode"))
        out[name] = out.get(name, 0.0) + dur
    return [{"mode": k, "duration_s": round(v, 1)} for k, v in out.items() if v > 0]


def timeline(log: FlightLog, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """arm → kalkış → mod geçişleri → failsafe → iniş → disarm sıralı olay listesi."""
    items: list[dict[str, Any]] = []
    for e in log.events:
        typ = e.get("type")
        if typ in ("arm", "disarm", "mode", "failsafe", "crash", "error", "gps_lost") or (
            typ == "event" and e.get("id") in (18, 25, 28, 51, 54, 60, 62, 67)
        ):
            items.append({"t": round(float(e["t"]), 2), "type": typ, "text": e.get("text", "")})
    for a, b in airborne_intervals(log, cfg):
        items.append({"t": round(a, 2), "type": "takeoff", "text": "Kalkış"})
        items.append({"t": round(b, 2), "type": "landing", "text": "İniş"})
    items.sort(key=lambda x: x["t"])
    return items


def flight_summary(log: FlightLog, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    air = airborne_intervals(log, cfg)
    armed = log.armed_intervals()
    s: dict[str, Any] = {
        "autopilot": log.autopilot,
        "vehicle_type": log.vehicle_type,
        "firmware": log.firmware_version,
        "board": log.board,
        "start_time_utc": log.start_time_utc.isoformat() if log.start_time_utc is not None else None,
        "total_duration_s": round(log.duration_s, 1),
        "armed_s": round(total_duration(armed), 1),
        "airborne_s": round(total_duration(air), 1),
        "flights": len(air),
        "tables": log.available_tables(),
    }
    alt = altitude_series(log)
    if alt is not None and len(alt):
        a = alt[in_intervals(alt.index, air)] if air else alt
        if len(a):
            s["max_alt_m"] = round(float(np.nanmax(a)), 1)
    g = log.gps
    if g is not None and {"lat", "lon"} <= set(g.columns):
        gv = g.dropna(subset=["lat", "lon"])
        if "fix_type" in gv:
            gv = gv[gv["fix_type"] >= 3]
        if len(gv) > 1:
            ga = gv[in_intervals(gv.index, air)] if air else gv
            if len(ga) > 1:
                d = haversine_m(ga["lat"].to_numpy()[:-1], ga["lon"].to_numpy()[:-1],
                                ga["lat"].to_numpy()[1:], ga["lon"].to_numpy()[1:])  # fmt: skip
                dt = np.diff(ga.index.to_numpy(dtype=float))
                d = d[(dt > 0) & (d / np.maximum(dt, 1e-3) < 60)]  # glitch'leri mesafeden çıkar
                s["distance_m"] = round(float(d.sum()), 1)
                home = gv.iloc[0]
                s["max_dist_from_home_m"] = round(
                    float(
                        np.nanmax(
                            haversine_m(home["lat"], home["lon"], ga["lat"].to_numpy(), ga["lon"].to_numpy())
                        )
                    ),
                    1,
                )
                s["home"] = {"lat": float(home["lat"]), "lon": float(home["lon"])}
            if "speed" in gv:
                sp = gv["speed"][in_intervals(gv.index, air)] if air else gv["speed"]
                if len(sp):
                    s["max_speed_mps"] = round(float(np.nanpercentile(sp, 99.5)), 1)
    b = log.battery
    if b is not None and "voltage" in b and b["voltage"].notna().any():
        v = b["voltage"].dropna()
        s["battery_start_v"] = round(float(v.iloc[: max(1, len(v) // 50)].median()), 2)
        s["battery_end_v"] = round(float(v.iloc[-max(1, len(v) // 50) :].median()), 2)
        s["battery_min_v"] = round(float(v.rolling(5, min_periods=1).median().min()), 2)
        if "consumed_mah" in b and b["consumed_mah"].max() > b["consumed_mah"].min():
            s["consumed_mah"] = round(float(b["consumed_mah"].max() - b["consumed_mah"].min()), 0)
    s["modes"] = mode_durations(log)
    s["timeline"] = timeline(log, cfg)
    return s
