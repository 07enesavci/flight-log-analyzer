"""``scripts/`` altındaki yardımcı betiklerin ve ``notebooks/`` altındaki defterin testleri."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_notebook_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keşif defteri, API değişince sessizce bozulmasın: kod hücreleri sırayla çalıştırılır."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)  # örnek log çalışma klasörüne yazılır
    nb = json.loads((SCRIPTS.parent / "notebooks" / "01_kesif.ipynb").read_text(encoding="utf-8"))
    ns: dict[str, Any] = {}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "01_kesif.ipynb", "exec"), ns)
    assert "Maks Z titreşimi" in capsys.readouterr().out and {f.code for f in ns["result"].findings} >= {
        "VIB_HIGH_Z"
    }
    assert ns["out"]["findings"], "ML hücresi titreşim arızasında bulgu üretmeli"


class _Vehicle:
    """Yalnızca verilen parametreleri tanıyan sahte MAVLink bağlantısı."""

    target_system = target_component = 1

    def __init__(self, params: dict[str, float]) -> None:
        self.params, self.asked, self.reply = params, [], []  # type: ignore[var-annotated]
        self.mav = SimpleNamespace(param_request_read_send=self._read)

    def _read(self, _sys: int, _comp: int, name: bytes, _index: int) -> None:
        self.asked.append(name.decode())
        if name.decode() in self.params:
            self.reply.append(SimpleNamespace(param_id=name.decode(), param_value=self.params[name.decode()]))

    def recv_match(self, **_: Any) -> Any:
        return self.reply.pop() if self.reply else None


def test_sitl_fault_can_grow_over_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """GPS aldatma konumu yavaşça sürükler: ``başlangıç-bitiş:AD=ilk..son`` yarım saniyelik adımlara bölünür."""
    flight = _load("sitl_flight")
    monkeypatch.setattr(
        flight, "_param_value", lambda m, name, timeout: getattr(m.recv_match(), "param_value", None)
    )
    m = _Vehicle({"SIM_GPS1_GLTCH_X": 0.0})
    steps = flight.timed_params(
        m, ["10-12:SIM_GPS_GLITCH_X=0..0.0004|SIM_GPS1_GLTCH_X=0..0.0004", "5:SIM_GPS1_GLTCH_X=1"]
    )
    assert [(t, name, round(v, 6)) for t, name, v in steps] == [
        (5.0, "SIM_GPS1_GLTCH_X", 1.0),
        (10.0, "SIM_GPS1_GLTCH_X", 0.0),
        (10.5, "SIM_GPS1_GLTCH_X", 0.0001),
        (11.0, "SIM_GPS1_GLTCH_X", 0.0002),
        (11.5, "SIM_GPS1_GLTCH_X", 0.0003),
        (12.0, "SIM_GPS1_GLTCH_X", 0.0004),
    ]
    with pytest.raises(flight.ParamError, match="araçta yok"):
        flight.timed_params(_Vehicle({}), ["10:SIM_YOK=1"])


def test_px4_log_sets_are_fixed_and_separate() -> None:
    """Eşikler bir setle ayarlanır, sonuç hiç kullanılmamış setlerle ölçülür: ortak log olmamalı."""
    fetch = _load("fetch_px4_logs")
    ids = {name: [i for group in groups.values() for i in group] for name, groups in fetch.log_sets().items()}
    assert set(ids) == {"ayar", "dogrulama", "dogrulama2"}
    assert len({i for group in ids.values() for i in group}) == sum(map(len, ids.values()))
    for name, groups in fetch.log_sets().items():
        assert set(groups) == {"normal", "vibration", "sensor", "crash"}, name
        assert len(set(ids[name])) == len(ids[name]) >= 55


def test_px4_log_set_download_needs_no_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetch = _load("fetch_px4_logs")
    got: dict[str, str] = {}
    monkeypatch.setattr(fetch, "fetch_dbinfo", lambda cache: pytest.fail("35 MB'lık liste indirilmemeli"))
    monkeypatch.setattr(fetch, "download", lambda url, dest: got.update({dest.name: url}) or True)
    assert fetch.main(["--out", str(tmp_path), "--set", "dogrulama"]) == 0
    group, ids = next(iter(fetch.log_sets()["dogrulama"].items()))
    assert got[f"{group}_{ids[0]}.ulg"].endswith(f"/{ids[0]}.ulg") and len(got) >= 55


def test_deleted_log_is_not_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Yükleyen kişi logunu silebilir (404): beklemenin anlamı yok."""
    from urllib.error import HTTPError

    fetch = _load("fetch_px4_logs")
    calls: list[str] = []

    def gone(req: Any, timeout: float) -> None:
        calls.append(req.full_url)
        raise HTTPError(req.full_url, 404, "Not Found", None, None)  # type: ignore[arg-type]

    monkeypatch.setattr(fetch.urllib.request, "urlopen", gone)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: pytest.fail("beklenmemeli"))
    assert fetch.download("https://example.invalid/x.ulg", tmp_path / "x.ulg") is False
    assert len(calls) == 1


def test_random_selection_options_are_not_silently_ignored(capsys: pytest.CaptureFixture[str]) -> None:
    fetch = _load("fetch_px4_logs")
    with pytest.raises(SystemExit) as exc:
        fetch.main(["--normal", "50", "--dry-run"])
    assert exc.value.code == 2 and "--set rastgele" in capsys.readouterr().err


def test_benchmark_auc_comes_with_its_uncertainty() -> None:
    """30 uçuşluk bir örnekte AUC ±0.1 oynayabilir; tek sayı yanıltır."""
    bench = _load("real_log_benchmark")
    good, bad = [10.0, 11.0, 12.0, 13.0] * 8, [12.5, 14.0, 9.0, 15.0] * 7
    auc, low, high = bench.auc_ci(good, bad)
    assert auc == pytest.approx(bench._auc(good, bad)) and low < auc < high
    assert 0.03 < high - low < 0.4
    assert bench.auc_ci(good, bad) == (auc, low, high)  # her çalıştırmada aynı sonuç
    assert bench.auc_ci([], bad) == (None, None, None)
