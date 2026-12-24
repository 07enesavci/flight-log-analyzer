"""Gerçek, etiketli loglarla kural motoru ve ML karşılaştırması.

Klasördeki dosyalar ``<grup>_<herhangi>.ulg|.bin`` adıyla verilmelidir (``fetch_px4_logs.py`` böyle indirir).
``normal`` grubu sağlıklı uçuşlar, diğer gruplar (vibration, sensor, crash ...) problemli uçuşlar sayılır.

Ölçülenler:

* **Kural motoru** — sağlık skoru: normal uçuşlarda yanlış alarm oranı (skor < 90) ve normal/problemli
  ayrımının ROC AUC değeri.
* **ML** — normal uçuşlar k katlı çapraz doğrulamayla bölünür: model eğitim katlarındaki normal uçuşlarla
  eğitilir, dışarıda bırakılan normal uçuşlar ve tüm problemli uçuşlar puanlanır. Uçuş puanı, havada geçen
  pencerelerin anomali skorlarının 95. yüzdeliğidir. Pakette gelen hazır model de aynı uçuşlarda puanlanır;
  bu sonuç yalnızca hazır modelin eğitiminde kullanılmayan loglarda (``--set dogrulama``) anlamlıdır.

AUC değerlerinin yanındaki aralık, uçuşların yeniden örneklenmesiyle (bootstrap) bulunan %95 güven aralığıdır.

``--save-model`` verilirse tüm normal uçuşlarla eğitilen model kaydedilir; analizde kullanmak için::

    fla analyze uçuş.ulg --ml --model-path model.joblib
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np


def _auc(neg: list[float], pos: list[float]) -> float | None:
    """Mann-Whitney ile ROC AUC (pos'un neg'den büyük olma olasılığı)."""
    if not neg or not pos:
        return None
    a, b = np.asarray(neg, float), np.asarray(pos, float)
    gt = (b[:, None] > a[None, :]).sum() + 0.5 * (b[:, None] == a[None, :]).sum()
    return float(gt / (len(a) * len(b)))


def auc_ci(
    neg: list[float], pos: list[float], n: int = 2000
) -> tuple[float | None, float | None, float | None]:
    """AUC ve %95 güven aralığı (uçuşlar yeniden örneklenerek)."""
    auc = _auc(neg, pos)
    if auc is None:
        return None, None, None
    rng = np.random.default_rng(0)
    a, b = np.asarray(neg, float), np.asarray(pos, float)
    draws = [_auc(list(rng.choice(a, len(a))), list(rng.choice(b, len(b)))) for _ in range(n)]
    low, high = np.percentile(np.asarray(draws, dtype=float), [2.5, 97.5])
    return auc, float(low), float(high)


def _show(ci: tuple[float | None, float | None, float | None]) -> str:
    return "-" if ci[0] is None else f"{ci[0]:.2f} ({ci[1]:.2f}–{ci[2]:.2f})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--models", default="iforest,autoencoder")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument(
        "--save-model", type=Path, default=None, help="tüm normal uçuşlarla eğitilen modeli kaydet"
    )
    ap.add_argument("--json", type=Path, default=None, help="sonuçları JSON olarak yaz")
    ap.add_argument(
        "--synthetic",
        type=int,
        default=0,
        help="eğitime eklenecek sentetik normal uçuş sayısı (ArduPilot benzeri)",
    )
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    from fla.config import load_config
    from fla.ml.detect import get_model, synthetic_normal_flights, train
    from fla.ml.features import window_features
    from fla.parsers import load_log
    from fla.pipeline import analyze_flight

    cfg = load_config()
    files = sorted(p for p in a.folder.iterdir() if p.suffix.lower() in (".ulg", ".bin") and "_" in p.name)
    flights: list[tuple[str, str, Any, Any]] = []  # (grup, ad, log, pencere özellikleri)
    rule: dict[str, list[float]] = {}
    for p in files:
        g = p.name.split("_", 1)[0]
        try:
            lg = load_log(p)
            res = analyze_flight(lg, cfg)
        except Exception as exc:
            print(f"atlandı {p.name}: {exc}", file=sys.stderr)
            continue
        wf = window_features(lg, cfg)
        if wf.empty or len(wf.t) < 20:  # havada en az ~20 sn
            continue
        rule.setdefault(g, []).append(float(res.score))
        flights.append((g, p.name, lg, wf))
    normal = [f for f in flights if f[0] == "normal"]
    bad = [f for f in flights if f[0] != "normal"]
    if len(normal) < a.folds or not bad:
        print("En az --folds kadar normal ve bir problemli uçuş gerekli.", file=sys.stderr)
        return 1

    out: dict[str, Any] = {"n_normal": len(normal), "n_problem": len(bad), "groups": {}}
    print(f"{len(normal)} normal, {len(bad)} problemli uçuş (havada ≥20 sn)\n")
    print("Kural motoru (sağlık skoru)")
    ns = rule.get("normal", [])
    rule_auc = auc_ci([-s for s in ns], [-s for g, v in rule.items() if g != "normal" for s in v])
    out["rules"] = {
        "normal_false_alarm_rate": float(np.mean(np.asarray(ns) < 90)),
        "auc": rule_auc[0],
        "auc_ci95": rule_auc[1:],
        "median_score": {g: float(np.median(v)) for g, v in rule.items()},
    }
    for g, v in sorted(rule.items()):
        print(
            f"  {g:10s} n={len(v):3d}  medyan skor {np.median(v):5.1f}  skor<90: %{np.mean(np.asarray(v) < 90) * 100:.0f}"
        )
    print(f"  AUC (normal vs problemli) = {_show(rule_auc)}\n")

    def flight_score(model: Any, wf: Any) -> float:
        return float(np.percentile(model.score(wf.X), 95))

    synth = synthetic_normal_flights(a.synthetic) if a.synthetic else []
    folds = np.array_split(np.random.default_rng(0).permutation(len(normal)), a.folds)
    for mt in [m.strip() for m in a.models.split(",") if m.strip()]:
        held: list[float] = []
        fold_bad: list[list[float]] = []
        for test_idx in folds:
            test = {int(i) for i in test_idx}
            model = train([normal[i][2] for i in range(len(normal)) if i not in test] + synth, mt, cfg)
            held += [flight_score(model, normal[i][3]) for i in test]
            fold_bad.append([flight_score(model, wf) for _, _, _, wf in bad])
        bad_mean = np.asarray(fold_bad).mean(axis=0)  # her problemli uçuş: katların ortalaması
        auc = auc_ci(held, list(bad_mean))
        packaged = get_model(mt)
        p_norm = [flight_score(packaged, f[3]) for f in normal]
        p_bad = [flight_score(packaged, f[3]) for f in bad]
        auc_p = auc_ci(p_norm, p_bad)
        per_group = {}
        for g in sorted({f[0] for f in bad}):
            sel = [i for i, f in enumerate(bad) if f[0] == g]
            per_group[g] = _auc(held, [float(bad_mean[i]) for i in sel])
        thr = float(cfg.get("ml", {}).get("score_threshold", 0.6))
        out[mt] = {
            "auc_real_trained": auc[0],
            "auc_real_trained_ci95": auc[1:],
            "auc_packaged": auc_p[0],
            "auc_packaged_ci95": auc_p[1:],
            "auc_per_group": per_group,
            "normal_false_alarm_rate": float(np.mean(np.asarray(held) > thr)),
            "packaged_normal_false_alarm_rate": float(np.mean(np.asarray(p_norm) > thr)),
            "packaged_problem_alarm_rate": float(np.mean(np.asarray(p_bad) > thr)),
        }
        print(f"ML {mt}")
        print(
            f"  bu normal uçuşlarla eğitilmiş ({a.folds} katlı ÇD): AUC {_show(auc)}  "
            f"normalde skor>{thr}: %{out[mt]['normal_false_alarm_rate'] * 100:.0f}"
        )
        print(
            f"  paketteki hazır model:                  AUC {_show(auc_p)}  "
            f"normalde skor>{thr}: %{out[mt]['packaged_normal_false_alarm_rate'] * 100:.0f}, "
            f"problemlide: %{out[mt]['packaged_problem_alarm_rate'] * 100:.0f}"
        )
        print(
            "  grup bazında AUC: " + ", ".join(f"{g} {v:.2f}" for g, v in per_group.items() if v is not None)
        )
        print()

    if a.save_model:
        mt = a.models.split(",")[0].strip()
        model = train([f[2] for f in normal] + synth, mt, cfg)
        model.save(a.save_model)
        print(f"Model kaydedildi: {a.save_model}  ({len(normal)} normal uçuş, {mt})")
    if a.json:
        a.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
