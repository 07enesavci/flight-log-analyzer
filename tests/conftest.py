"""Ortak test fikstürleri.

Testler gerçek log dosyası gerektirmez: senaryo logları sentetik uçuş
simülatörüyle oturum başında geçici klasöre üretilir. Önbellek ve ML model
klasörleri de geçici dizine yönlendirilir; kullanıcının dosyalarına dokunulmaz.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="fla_tests_"))
os.environ["FLA_CACHE_DIR"] = str(_TMP / "cache")
os.environ["FLA_MODEL_DIR"] = str(_TMP / "models")
os.environ.pop("FLA_CONFIG", None)
os.environ.setdefault("FLA_LLM_URL", "http://127.0.0.1:9")  # erişilemez adres: gerçek LLM çağrısı yapılmaz

import pytest  # noqa: E402

from fla.sim.scenarios import SCENARIOS, Scenario  # noqa: E402


@pytest.fixture(scope="session")
def tmp_root() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def bin_logs(tmp_root: Path) -> dict[str, Path]:
    """Tüm senaryoların ArduPilot .bin logları (seed 0)."""
    d = tmp_root / "bin"
    return {s.name: s.write(d, seed=0) for s in SCENARIOS}


@pytest.fixture(scope="session")
def ulg_logs(tmp_root: Path) -> dict[str, Path]:
    """Tüm senaryoların PX4 .ulg logları (seed 0)."""
    from fla.sim.ulog_writer import write_ulg

    d = tmp_root / "ulg"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in SCENARIOS:
        p = d / f"{s.id:02d}_{s.name}.ulg"
        write_ulg(s.simulate(0), str(p))
        out[s.name] = p
    return out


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
