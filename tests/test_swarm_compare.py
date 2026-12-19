"""Sürü analizi ve öncesi/sonrası karşılaştırma testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fla.compare import compare_results, key_metrics
from fla.parsers import load_log
from fla.sim.swarm import generate_swarm
from fla.swarm.compare import analyze_swarm
from fla.swarm.sync import offsets, synchronize


@pytest.fixture(scope="module")
def swarm_paths(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    return generate_swarm(tmp_path_factory.mktemp("swarm"))


def test_swarm_detects_violation_and_weakest(swarm_paths: list[Path], tmp_path: Path) -> None:
    res = analyze_swarm([str(p) for p in swarm_paths], min_sep=3.0)
    assert len(res.vehicles) == 3
    assert res.weakest.startswith("iha3")
    assert res.min_distance is not None and res.min_distance < 3.0
    assert res.min_pair and "iha2" in res.min_pair and "iha3" in res.min_pair
    assert all(v["a"].startswith("iha2") and v["b"].startswith("iha3") for v in res.violations)
    codes = {f.code for f in res.findings}
    assert "SWARM_SEPARATION" in codes and "SWARM_SYNC_APPROX" not in codes
    assert res.pair_min[next(k for k in res.pair_min if "iha1" in k and "iha2" in k)] > 20
    d = res.to_dict()
    assert d["weakest"] == res.weakest and d["fleet_score"] <= 100
    v1 = next(v for v in res.vehicles if v["name"].startswith("iha1"))
    assert v1["offset_s"] == pytest.approx(2.0, abs=0.05) and v1["sync"] == "GPS zamanı"
    from fla.swarm.report import write_swarm_html

    html = write_swarm_html(res, tmp_path / "f.html", offline=False).read_text(encoding="utf-8")
    assert "Filo" in html and "SWARM_SEPARATION" in html


def test_swarm_no_violation_with_small_limit(swarm_paths: list[Path]) -> None:
    res = analyze_swarm([str(p) for p in swarm_paths], min_sep=1.0, names=["a", "b", "c"])
    assert not res.violations and res.names == ["a", "b", "c"]


def test_swarm_formation_file(swarm_paths: list[Path], tmp_path: Path) -> None:
    import json

    f = tmp_path / "form.json"
    f.write_text(json.dumps({"offsets": {"a": [100.0, 100.0]}}), encoding="utf-8")
    res = analyze_swarm([str(p) for p in swarm_paths], formation_path=str(f), names=["a", "b", "c"])
    assert res.formation_error["a"] > 50
    assert any(x.code == "SWARM_FORMATION_ERROR" for x in res.findings)


def test_sync_fallback_to_arm(swarm_paths: list[Path]) -> None:
    logs = [load_log(p) for p in swarm_paths]
    for lg in logs:
        lg.start_time_utc = None
    offs = offsets(logs)
    assert all(m == "arm" for _, m in offs)
    tracks = synchronize(logs, ["a", "b", "c"])
    assert len(tracks[0].t) == len(tracks[2].t) and tracks[0].method == "arm"
    for lg in logs:
        lg.events = []
    assert all(m == "none" for _, m in offsets(logs))


def test_compare(analyzed) -> None:  # type: ignore[no-untyped-def]
    before, after = analyzed("high_vibration"), analyzed("normal_hover")
    cmp = compare_results(before, after)
    assert cmp["score_delta"] > 0 and "VIB_HIGH_Z" in cmp["resolved"] and not cmp["new"]
    vz = next(m for m in cmp["metrics"] if m["key"] == "vibe_z")
    assert vz["verdict"] == "better" and "iyileşti" in vz["change"]
    same = compare_results(after, after)
    assert same["score_delta"] == 0 and not same["param_diff"]
    assert all(m["verdict"] == "same" for m in same["metrics"])
    km = key_metrics(analyzed("low_battery"))
    assert km["min_cell_v"] is not None and km["min_cell_v"] < 3.6


def test_swarm_plots_replay_and_decimation(swarm_paths: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    import fla.swarm.report as sr

    res = analyze_swarm([str(p) for p in swarm_paths], min_sep=3.0)
    rp = sr._replay_plot(res)
    assert rp is not None and rp.frames and len(rp.data) == 2 * len(res.tracks)
    assert {tr.type for tr in rp.data} == {"scatter"}
    assert rp.layout.sliders[0].steps and rp.layout.updatemenus[0].buttons[0].label.endswith("Oynat")
    full = sr._dist_plot(res)
    assert full is not None and full.data[0].type == "scatter"
    true_min = min(float(np.nanmin(d)) for d in res.distance_series.values())
    # seyreltme ihlal minimumunu kaybetmemeli
    monkeypatch.setattr(sr, "MAX_POINTS", 50)
    small = sr._dist_plot(res)
    assert small is not None and len(small.data[0].x) <= 60
    assert min(float(np.nanmin(np.asarray(tr.y, dtype=float))) for tr in small.data) == pytest.approx(
        true_min
    )
    html = sr.render_swarm_html(res, offline=False)
    assert 'id="tekrar"' in html
