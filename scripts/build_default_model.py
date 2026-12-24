"""Pakette dağıtılan varsayılan ML eğitim verisini üretir.

Eğitim verisi: gerçek sağlıklı PX4 uçuşları (``fetch_px4_logs.py`` ile indirilen ``normal_*.ulg`` dosyaları)
ve ArduPilot benzeri sentetik normal uçuşlar. Pencere öznitelikleri
``src/fla/data/models/normal_windows_v<öznitelik sürümü>.npz`` dosyasına yazılır. Kullanıcı kendi modelini
eğitmediyse ``fla analyze --ml`` ilk kullanımda bu veriyle modeli eğitip önbelleğe alır. Model nesnesi değil
veri dağıtılır, çünkü pickle'lanmış sklearn modelleri farklı sklearn sürümlerinde yüklenemeyebilir.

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
    ap.add_argument("--synthetic", type=int, default=16, help="eklenecek sentetik normal uçuş sayısı")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    import hashlib

    import numpy as np

    from fla.ml.detect import synthetic_normal_flights
    from fla.ml.features import FEATURE_VERSION, stack_flights, window_features
    from fla.parsers import load_log

    files = sorted(
        p for p in a.folder.iterdir() if p.name.startswith("normal_") and p.suffix.lower() in (".ulg", ".bin")
    )
    if not files:
        print(f"{a.folder} içinde normal_* log yok.", file=sys.stderr)
        return 1
    real = [load_log(p) for p in files]
    synth = synthetic_normal_flights(a.synthetic) if a.synthetic else []
    feats = [w for w in (window_features(f) for f in real + synth) if not w.empty]
    X, flights = stack_flights(feats)
    X = X.astype(np.float32)
    note = (
        f"{len(real)} gerçek PX4 uçuşu (PX4 Flight Review, 'good/great' puanlı) + {len(synth)} sentetik uçuş"
    )
    digest = hashlib.sha1(X.tobytes()).hexdigest()[:16]
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.out / f"normal_windows_v{FEATURE_VERSION}.npz"
    np.savez_compressed(p, X=X, flights=flights.astype(np.uint16), names=np.array(feats[0].names),
                        note=np.array(note), digest=np.array(digest))  # fmt: skip
    print(f"{p}  ({p.stat().st_size / 1024:.0f} KB, {len(X)} pencere × {X.shape[1]} öznitelik) — {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
