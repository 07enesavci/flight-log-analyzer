"""Python gerektirmeyen ``fla`` paketi oluşturur (klasör + zip).

Kullanım (proje kökünde, geliştirme ortamında):

    pip install pyinstaller
    python packaging/build_exe.py      # → dist/fla/fla.exe ve dist/fla-<sürüm>-<platform>.zip

Tek dosya (--onefile) yerine klasör kullanılır: tek dosya her çalıştırmada ~150 MB'ı geçici
klasöre açtığı için (antivirüs taramasıyla) açılışı dakikalar sürebiliyor; klasörde birkaç saniye.

Paket CLI'ı, HTML/PDF/JSON raporları, ML (scikit-learn) ve LLM istemcisini içerir. Web arayüzü
(Streamlit), REST API (FastAPI) ve PyTorch tabanlı LSTM boyutu çok büyüttüğü için dışarıda bırakılır.
"""

from __future__ import annotations

import sys
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parent.parent
SEP = ";" if sys.platform == "win32" else ":"


def main() -> None:
    args = [
        str(ROOT / "packaging" / "fla_entry.py"),
        "--name", "fla",
        "--onedir",
        "--console",
        "--noconfirm",
        "--clean",
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(ROOT / "build" / "pyinstaller"),
        "--specpath", str(ROOT / "build"),
        # eklenti olarak yüklenen analiz modülleri ve paket verileri
        "--collect-submodules", "fla",
        "--collect-data", "fla",
        "--collect-data", "plotly",
        "--collect-data", "folium",
        "--collect-data", "branca",
        "--collect-data", "fpdf",
        "--collect-data", "matplotlib",  # PDF grafikleri ve Türkçe karakterli DejaVu yazı tipi
        "--collect-submodules", "pyulog",
        # pymavlink dialect'i çalışma anında import edilir; yoksa XML'den üretmeye çalışıp çöker (fla tlog / live)
        "--hidden-import", "pymavlink.dialects.v10.ardupilotmega",
        "--hidden-import", "pymavlink.dialects.v20.ardupilotmega",
        "--hidden-import", "sklearn.utils._typedefs",
        "--hidden-import", "pyarrow.vendored.version",
        # boyutu büyüten ve tek dosyada çalışmayan isteğe bağlı kısımlar
        "--exclude-module", "torch",
        "--exclude-module", "streamlit",
        "--exclude-module", "fla.web.streamlit_app",
        "--exclude-module", "tkinter",
        "--exclude-module", "IPython",
        "--exclude-module", "pytest",
    ]  # fmt: skip
    PyInstaller.__main__.run(args)
    import platform
    import shutil

    from fla import __version__

    plat = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    archive = ROOT / "dist" / f"fla-{__version__}-{plat}-{platform.machine().lower()}"
    shutil.make_archive(str(archive), "zip", ROOT / "dist", "fla")
    print(f"Paket: {archive}.zip")


if __name__ == "__main__":
    main()
