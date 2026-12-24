"""İki uçuşun karşılaştırılması (ör. PID ayarı, pervane değişimi öncesi/sonrası)."""

from __future__ import annotations

from typing import Any

import numpy as np

from fla.analyzers.util import airborne_part, throttle_series, tracked_part
from fla.models import AnalysisResult

# (anahtar, Türkçe ad, birim, düşük daha iyi mi)
METRICS: list[tuple[str, str, str, bool]] = [
    ("vibe_z", "Z titreşimi (ort.)", "m/s²", True),
    ("vibe_xy", "X/Y titreşimi (ort.)", "m/s²", True),
    ("clips", "Clipping sayısı", "", True),
    ("att_err", "Roll/pitch takip hatası (RMS)", "°", True),
    ("yaw_err", "Yaw takip hatası (RMS)", "°", True),
    ("hover_thr", "Gaz (medyan)", "%", True),
    ("motor_spread", "Motorlar arası fark (ort.)", "%", True),
    ("min_cell_v", "En düşük hücre voltajı", "V", False),
    ("current_avg", "Ortalama akım", "A", True),
    ("mah_per_min", "Dakika başına tüketim", "mAh/dk", True),
    ("nsats", "Uydu sayısı (medyan)", "", False),
    ("hdop", "HDOP (medyan)", "", True),
    ("ekf_p95", "EKF test oranı (%95)", "", True),
    ("vcc_std", "Kart voltajı dalgalanması", "V", True),
]


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def key_metrics(result: AnalysisResult, cfg: dict[str, Any] | None = None) -> dict[str, float | None]:
    """Uçuşun karşılaştırılabilir ölçümleri; havada geçen süreden ve verilen eşik ayarlarıyla hesaplanır."""
    from fla.analyzers.attitude import steady_yaw_error
    from fla.analyzers.battery import estimate_cells, voltage_is_impossible, voltage_is_noise
    from fla.config import load_config

    cfg = cfg if cfg is not None else load_config()
    lg = result.log
    out: dict[str, float | None] = {k: None for k, *_ in METRICS}
    v = airborne_part(lg.vibration, lg, cfg)
    if v is not None:
        if "vibe_z" in v:
            out["vibe_z"] = _num(v["vibe_z"].mean())
        xy = [c for c in ("vibe_x", "vibe_y") if c in v]
        if xy:
            out["vibe_xy"] = _num(v[xy].mean().mean())
        clips = [c for c in ("clip_0", "clip_1", "clip_2") if c in v]
        if clips:
            out["clips"] = _num((v[clips].max() - v[clips].min()).sum())
    a = airborne_part(lg.attitude, lg, cfg)
    a = a if a is None else tracked_part(lg, a)
    if a is not None and len(a) and {"des_roll", "roll", "des_pitch", "pitch"} <= set(a.columns):
        e = np.concatenate([(a["des_roll"] - a["roll"]).to_numpy(), (a["des_pitch"] - a["pitch"]).to_numpy()])
        out["att_err"] = _num(np.sqrt(np.nanmean(e**2)))
        if {"des_yaw", "yaw"} <= set(a.columns) and len(a) > 20:
            ey = steady_yaw_error(a, cfg.get("attitude", {}))
            if len(ey):
                out["yaw_err"] = _num(np.sqrt(np.mean(ey**2)))
    thr = throttle_series(lg)
    if thr is not None:
        tp = airborne_part(thr.to_frame("thr"), lg, cfg)
        if tp is not None:
            out["hover_thr"] = _num(tp["thr"].median() * 100)
    m = airborne_part(lg.motors, lg, cfg)
    if m is not None and m.shape[1] >= 2:
        pmin, pmax = lg.motor_pwm_range
        out["motor_spread"] = _num(((m - pmin) / max(pmax - pmin, 1)).std(axis=1).mean() * 100)
    b = airborne_part(lg.battery, lg, cfg)
    if b is not None and "voltage" in b and not voltage_is_noise(b["voltage"], cfg):
        cells = estimate_cells(lg, cfg)
        if cells and not voltage_is_impossible(b["voltage"], cells, cfg):
            out["min_cell_v"] = _num(b["voltage"].rolling(5, min_periods=1).median().min() / cells)
        if "current" in b and b["current"].abs().max() > 0.5:
            out["current_avg"] = _num(b["current"].mean())
        air = result.summary.get("airborne_s") or 0
        cons = result.summary.get("consumed_mah")
        if cons and air > 30:
            out["mah_per_min"] = _num(cons / (air / 60.0))
    g = airborne_part(lg.gps, lg, cfg)
    if g is not None:
        if "nsats" in g:
            out["nsats"] = _num(g["nsats"].median())
        if "hdop" in g:
            out["hdop"] = _num(g["hdop"].median())
    ekf = airborne_part(lg.ekf, lg, cfg)
    if ekf is not None:
        cols = [c for c in ("vel_ratio", "pos_ratio", "hgt_ratio", "mag_ratio") if c in ekf]
        if cols:
            out["ekf_p95"] = _num(np.nanpercentile(ekf[cols].to_numpy(dtype=float), 95))
    p = airborne_part(lg.power, lg, cfg)
    if p is not None and "vcc" in p:
        out["vcc_std"] = _num(p["vcc"].std())
    return out


def fmt_value(v: float) -> str:
    """Metrik değeri: üç anlamlı basamak, büyük sayılar üs göstermeden (1536, "1.54e+03" değil)."""
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}"


def compare_results(
    before: AnalysisResult, after: AnalysisResult, cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    mb, ma = key_metrics(before, cfg), key_metrics(after, cfg)
    metrics = []
    for key, name, unit, lower_better in METRICS:
        b, a = mb[key], ma[key]
        if b is None or a is None:
            continue
        if abs(b) < 1e-9 and abs(a) < 1e-9:
            change, verdict = "değişmedi", "same"
        else:
            pct = (a - b) / abs(b) * 100 if abs(b) > 1e-9 else float("inf")
            better = (a < b) if lower_better else (a > b)
            if abs(a - b) <= max(abs(b) * 0.05, 1e-6):
                verdict = "same"
                change = "≈ aynı"
            else:
                verdict = "better" if better else "worse"
                arrow = "iyileşti" if better else "kötüleşti"
                change = f"{pct:+.0f}% ({arrow})" if np.isfinite(pct) else arrow
        metrics.append({"key": key, "name": f"{name}" + (f" [{unit}]" if unit else ""), "before": b, "after": a,
                        "change": change, "verdict": verdict})  # fmt: skip
    titles = {f.code: f.title for f in [*before.health_findings, *after.health_findings]}
    cb = {f.code for f in before.health_findings if f.severity.value != "info"}
    ca = {f.code for f in after.health_findings if f.severity.value != "info"}
    pb, pa = before.log.params, after.log.params
    diff = []
    for k in sorted(set(pb) | set(pa)):
        vb, va = pb.get(k), pa.get(k)
        if vb is None or va is None or not np.isclose(vb, va, rtol=1e-6, atol=1e-9):
            diff.append({"name": k, "before": vb, "after": va})
    return {
        "before": before.log.source_path,
        "after": after.log.source_path,
        "score_before": before.score,
        "score_after": after.score,
        "score_delta": after.score - before.score,
        "resolved": sorted(cb - ca),
        "new": sorted(ca - cb),
        "persisting": sorted(cb & ca),
        "titles": {c: titles[c] for c in sorted(cb | ca)},
        "metrics": metrics,
        "param_diff": diff,
    }
