"""Kural tabanlı / ML / hibrit arıza tespitinin etiketli sentetik senaryolarda karşılaştırılması.

Metrikler pencere düzeyindedir (2 sn pencere, 1 sn adım, yalnızca havada):
  - precision, recall, F1: arıza etiketli pencerelerin doğru işaretlenmesi
  - gecikme: etiketli arıza başlangıcından ilk doğru işarete kadar geçen süre
  - yanlış alarm oranı: arızasız uçuşlarda işaretlenen pencere oranı
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from fla.ml.detect import detect_anomalies, make_model, synthetic_normal_flights
from fla.ml.features import window_features

SIGNAL_KINDS = {"low_battery", "vibration", "gps_loss", "gps_glitch", "spoof", "mag_interference", "brownout"}
EVAL_SCENARIOS = [
    "normal_hover", "normal_mission", "high_vibration", "gps_loss", "gps_glitch", "low_battery", "gps_spoofing",
    "brownout", "compass_interference", "inflight_param_change", "gcs_rtl", "mission_change",
]  # fmt: skip


def _rule_mask(result: Any, t: np.ndarray) -> np.ndarray:
    m = np.zeros(len(t), dtype=bool)
    for f in result.findings:
        if f.category == "anomaly" or f.severity.value == "info" or f.t_start is None:
            continue
        end = f.t_end if f.t_end is not None else f.t_start + 2.0
        m |= (t >= f.t_start - 1.0) & (t <= end + 1.0)
    return m


def _metrics(y: np.ndarray, p: np.ndarray, latencies: list[float], fa: list[float]) -> dict[str, Any]:
    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    fn = int((y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
        "mean_latency_s": float(np.mean(latencies)) if latencies else None,
        "detected_events": len(latencies),
        "false_alarm_rate": float(np.mean(fa)) if fa else 0.0,
    }  # fmt: skip


def evaluate(n_seeds: int = 3, model_types: tuple[str, ...] = ("iforest", "autoencoder")) -> dict[str, Any]:
    from fla.config import load_config
    from fla.parsers import load_log
    from fla.pipeline import analyze_flight
    from fla.sim.flight import labels_to_mask, simulate, write_bin
    from fla.sim.scenarios import get_scenario

    cfg = load_config()
    normal = synthetic_normal_flights()
    models = {}
    for mt in model_types:
        feats = [window_features(f, cfg) for f in normal]
        models[mt] = make_model(mt).fit(np.vstack([w.X for w in feats if not w.empty]), feats[0].names)

    methods = ["Kural"] + [f"ML ({mt})" for mt in model_types] + [f"Hibrit (kural+{model_types[0]})"]
    ys: list[np.ndarray] = []
    preds: dict[str, list[np.ndarray]] = {m: [] for m in methods}
    lat: dict[str, list[float]] = {m: [] for m in methods}
    fa: dict[str, list[float]] = {m: [] for m in methods}
    n_events = 0
    per_scenario: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as d:
        for name in EVAL_SCENARIOS:
            sc = get_scenario(name)
            for seed in range(n_seeds):
                sim = simulate(sc.config(seed))
                path = Path(d) / f"{name}_{seed}.bin"
                write_bin(sim, str(path))
                flight = load_log(str(path), use_cache=False)
                res = analyze_flight(flight, cfg)
                wf = window_features(flight, cfg)
                if wf.empty:
                    continue
                labels = [lab for lab in sim.labels if lab["kind"] in SIGNAL_KINDS]
                y = labels_to_mask(labels, wf.t)
                p: dict[str, np.ndarray] = {"Kural": _rule_mask(res, wf.t)}
                for mt, model in models.items():
                    out = detect_anomalies(flight, cfg, model=model)
                    s = np.asarray(out["series"]["score"]) if "series" in out else np.zeros(len(wf.t))
                    p[f"ML ({mt})"] = s > float(cfg["ml"]["score_threshold"])
                p[methods[-1]] = p["Kural"] | p[f"ML ({model_types[0]})"]
                ys.append(y)
                row: dict[str, Any] = {"scenario": name, "seed": seed}
                for m in methods:
                    preds[m].append(p[m])
                    if not labels:
                        fa[m].append(float(p[m].mean()))
                    for lab in labels:
                        t0 = lab["t_start"]
                        t1 = lab["t_end"] if lab["t_end"] is not None else wf.t[-1] + 1
                        hit = wf.t[p[m] & (wf.t >= t0 - 1.0) & (wf.t <= t1 + 1.0)]
                        if len(hit):
                            lat[m].append(max(0.0, float(hit[0] - t0)))
                    row[m] = bool((p[m] & y).any()) if labels else float(p[m].mean())
                n_events += len(labels)
                per_scenario.append(row)
    y_all = np.concatenate(ys) if ys else np.zeros(0, dtype=bool)
    out = {
        m: _metrics(y_all, np.concatenate(preds[m]) if preds[m] else np.zeros(0, dtype=bool), lat[m], fa[m])
        for m in methods
    }
    for m in methods:
        out[m]["event_recall"] = out[m]["detected_events"] / n_events if n_events else 0.0
    return {"methods": out, "n_events": n_events, "n_windows": int(len(y_all)), "per_scenario": per_scenario,
            "seeds": n_seeds}  # fmt: skip
