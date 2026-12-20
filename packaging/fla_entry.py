"""PyInstaller giriş noktası: tek dosyalık fla(.exe)."""

import multiprocessing

from fla.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()  # Windows'ta joblib/sklearn alt süreçleri için
    main()
