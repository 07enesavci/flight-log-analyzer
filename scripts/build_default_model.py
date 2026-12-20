"""Pakette dağıtılan varsayılan ML modellerini üretir.

Eğitim verisi: gerçek sağlıklı PX4 uçuşları (``fetch_px4_logs.py`` ile indirilen ``normal_*.ulg`` dosyaları)
ve ArduPilot benzeri sentetik normal uçuşlar. Modeller ``src/fla/data/models/<tip>_v<öznitelik sürümü>.joblib``
olarak yazılır ve kullanıcı kendi modelini eğitmediyse ``fla analyze --ml`` bunları kullanır.

Örnek::

    python scripts/fetch_px4_logs.py --out real_logs/px4
    python scripts/build_default_model.py real_logs/px4
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "src" / "fla" / "data" / "models"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path, help="normal_*.ulg / normal_*.bin dosyalarının klasörü")
    ap.add_argument("--models", default="iforest,autoencoder")
    ap.add_argument("--synthetic", type=int, default=16, help="eklenecek sentetik normal uçuş sayısı")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    import joblib

    from fla.ml.detect import synthetic_normal_flights, train
    from fla.ml.features import FEATURE_VERSION
    from fla.parsers import load_log

    files = sorted(
        p for p in a.folder.iterdir() if p.name.startswith("normal_") and p.suffix.lower() in (".ulg", ".bin")
    )
    if not files:
        print(f"{a.folder} içinde normal_* log yok.", file=sys.stderr)
        return 1
    real = [load_log(p) for p in files]
    synth = synthetic_normal_flights(a.synthetic) if a.synthetic else []
    note = (
        f"{len(real)} gerçek PX4 uçuşu (PX4 Flight Review, 'good/great' puanlı) + {len(synth)} sentetik uçuş"
    )
    a.out.mkdir(parents=True, exist_ok=True)
    for mt in [m.strip() for m in a.models.split(",") if m.strip()]:
        model = train(real + synth, mt)
        model.synth_version = None  # kullanıcı/paket modeli: simülatör sürümü değişince yeniden eğitilmez
        model.training_note = note
        p = a.out / f"{mt}_v{FEATURE_VERSION}.joblib"
        joblib.dump(model, p, compress=3)
        print(f"{p}  ({p.stat().st_size / 1024:.0f} KB, {model.n_train_} pencere) — {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
