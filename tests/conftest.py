"""Ortak test fikstürleri.

Testler gerçek log dosyası gerektirmez: senaryo logları sentetik uçuş
simülatörüyle, ilk istendikleri anda geçici klasöre üretilir. Önbellek ve ML model
klasörleri de geçici dizine yönlendirilir; kullanıcının dosyalarına dokunulmaz.
Geçici klasör oturum sonunda silinir.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="fla_tests_"))
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)
os.environ["FLA_CACHE_DIR"] = str(_TMP / "cache")
os.environ["FLA_MODEL_DIR"] = str(_TMP / "models")
os.environ.pop("FLA_CONFIG", None)
os.environ.setdefault("FLA_LLM_URL", "http://127.0.0.1:9")  # erişilemez adres: gerçek LLM çağrısı yapılmaz

import pytest  # noqa: E402

from fla.sim.scenarios import SCENARIOS, Scenario, get_scenario  # noqa: E402


class LazyLogs(dict[str, Path]):
    """Senaryo adı → log yolu. Log ilk erişimde üretilir; tek bir testi çalıştırmak 50 log üretmeyi beklemez."""

    def __init__(self, make: Callable[[Scenario], Path]) -> None:
        super().__init__()
        self._make = make

    def __missing__(self, name: str) -> Path:
        self[name] = path = self._make(get_scenario(name))
        return path


@pytest.fixture(scope="session")
def tmp_root() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def bin_logs(tmp_root: Path) -> dict[str, Path]:
    """Senaryoların ArduPilot .bin logları (seed 0)."""
    return LazyLogs(lambda s: s.write(tmp_root / "bin", seed=0))


@pytest.fixture(scope="session")
def ulg_logs(tmp_root: Path) -> dict[str, Path]:
    """Senaryoların PX4 .ulg logları (seed 0)."""
    from fla.sim.ulog_writer import write_ulg

    def make(s: Scenario) -> Path:
        p = tmp_root / "ulg" / f"{s.id:02d}_{s.name}.ulg"
        p.parent.mkdir(parents=True, exist_ok=True)
        write_ulg(s.simulate(0), str(p))
        return p

    return LazyLogs(make)


_RESULTS: dict[tuple[str, str], object] = {}


@pytest.fixture(scope="session")
def analyzed(bin_logs: dict[str, Path], ulg_logs: dict[str, Path]):  # type: ignore[no-untyped-def]
    """``analyzed(name, fmt="bin")`` → AnalysisResult (oturum boyunca önbellekli)."""
    from fla.pipeline import analyze_path

    def get(name: str, fmt: str = "bin"):  # type: ignore[no-untyped-def]
        key = (name, fmt)
        if key not in _RESULTS:
            path = (bin_logs if fmt == "bin" else ulg_logs)[name]
            _RESULTS[key] = analyze_path(str(path), use_cache=False)
        return _RESULTS[key]

    return get


@pytest.fixture(scope="session")
def scenario_map() -> dict[str, Scenario]:
    return {s.name: s for s in SCENARIOS}
