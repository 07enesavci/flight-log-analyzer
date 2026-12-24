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


def test_custom_flight_thresholds_apply_to_the_swarm(swarm_paths: list[Path]) -> None:
    logs = [load_log(p) for p in swarm_paths]
    usual = synchronize(logs, ["a", "b", "c"])
    high = synchronize(
        logs, ["a", "b", "c"], cfg={"flight": {"airborne_alt_m": 500.0, "airborne_throttle": 2.0}}
    )
    assert all(t.airborne.any() for t in usual) and not any(t.airborne.any() for t in high)


def test_compare(analyzed) -> None:  # type: ignore[no-untyped-def]
    before, after = analyzed("high_vibration"), analyzed("normal_hover")
    cmp = compare_results(before, after)
    assert cmp["score_delta"] > 0 and "VIB_HIGH_Z" in cmp["resolved"] and not cmp["new"]
    vz = next(m for m in cmp["metrics"] if m["key"] == "vibe_z")
    assert vz["verdict"] == "better" and "iyileşti" in vz["change"]
    title = next(f.title for f in before.findings if f.code == "VIB_HIGH_Z")
    assert cmp["titles"]["VIB_HIGH_Z"] == title  # kullanıcı kodu ezbere bilmez
    same = compare_results(after, after)
    assert same["score_delta"] == 0 and not same["param_diff"]
    assert all(m["verdict"] == "same" for m in same["metrics"])
    km = key_metrics(analyzed("low_battery"))
    assert km["min_cell_v"] is not None and km["min_cell_v"] < 3.6


def test_compared_values_are_readable() -> None:
    from fla.compare import fmt_value

    shown = {43.6319: "43.6", 0.24771: "0.248", 3.9848: "3.98", 1536.4: "1536", 25.0: "25", 0.0: "0"}
    assert {v: fmt_value(v) for v in shown} == shown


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


# ---------------------------------------------------------------------- zaman aralığı, adlar, formasyon
def _shift_clock(monkeypatch: pytest.MonkeyPatch, shifts: dict[str, float]) -> None:
    """Adı verilen logların GPS saatini kaydırır (başka gün, bozuk saat)."""
    import pandas as pd

    import fla.parsers as parsers

    real = parsers.load_log

    def shifted(path: str, *a, **kw):  # type: ignore[no-untyped-def]
        lg = real(path, *a, **kw)
        lg.start_time_utc += pd.Timedelta(seconds=shifts.get(Path(path).stem, 0.0))
        return lg

    monkeypatch.setattr(parsers, "load_log", shifted)


def test_logs_from_different_days(swarm_paths: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Ortak zamanı olmayan loglar: mesafe üretilmez, kullanıcıya söylenir, bellek dolmaz."""
    from fla.swarm.report import render_swarm_html

    _shift_clock(monkeypatch, {"iha2": 86_400.0, "iha3": 2 * 86_400.0})
    res = analyze_swarm([str(p) for p in swarm_paths], names=["a", "b", "c"])
    assert "SWARM_NO_OVERLAP" in {f.code for f in res.findings}
    assert res.min_distance is None and not res.violations and not res.formation_error
    assert len(res.tracks[0].t) < 10_000
    html = render_swarm_html(res, offline=False)
    assert "SWARM_NO_OVERLAP" in html and 'id="tekrar"' not in html


def test_one_vehicle_without_common_time(swarm_paths: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Yalnız biri başka günden: diğer ikisinin mesafesi yine hesaplanır, dışarıda kalan araç adıyla bildirilir."""
    _shift_clock(monkeypatch, {"iha1": -400 * 86_400.0})
    res = analyze_swarm([str(p) for p in swarm_paths], names=["a", "b", "c"])
    assert list(res.pair_min) == ["b – c"] and res.violations
    (f,) = [f for f in res.findings if f.code == "SWARM_NO_OVERLAP"]
    assert f.title.startswith("a") and len(res.tracks[0].t) < 10_000


def test_early_ending_log_does_not_hide_other_pairs(swarm_paths: list[Path], tmp_path: Path) -> None:
    """Bir aracın logu erken biterse (düşme) kalan araçların ihlalleri sonrasında da görülür."""
    short = tmp_path / "iha1.bin"
    data = swarm_paths[0].read_bytes()
    short.write_bytes(data[: len(data) * 3 // 10])
    res = analyze_swarm([str(short), *map(str, swarm_paths[1:])], names=["a", "b", "c"])
    full = analyze_swarm([str(p) for p in swarm_paths], names=["a", "b", "c"])
    assert res.violations[-1]["t_end"] == pytest.approx(full.violations[-1]["t_end"], abs=0.5)
    assert res.tracks[0].t[-1] > res.results[0].log.duration_s + 10


def test_formation_file_uses_documented_names(swarm_paths: list[Path], tmp_path: Path) -> None:
    """Belgedeki örnekte adlar dosya adıdır (iha1); ekranda gösterilen ad 'iha1 (#1)' olsa da eşleşmeli."""
    import json

    f = tmp_path / "form.json"

    def error(offsets: dict[str, list[float]]) -> dict[str, float]:
        f.write_text(json.dumps({"offsets": offsets}), encoding="utf-8")
        return analyze_swarm([str(p) for p in swarm_paths], formation_path=str(f)).formation_error

    far = {"iha1": [500.0, 0.0], "iha2": [-250.0, 0.0], "iha3": [-250.0, 0.0]}
    assert error(far)["iha1 (#1)"] > 400
    assert error({"1": [500.0, 0.0]})["iha1 (#1)"] > 400  # sistem kimliği de olur
    # tüm araçların hedefi verildiyse yalnızca aralarındaki konum önemlidir, sıfır noktası değil
    moved = {k: [n + 1000.0, e] for k, (n, e) in far.items()}
    assert error(moved) == pytest.approx(error(far), abs=0.02)
    with pytest.raises(ValueError, match=r"iha9.*iha1"):
        error({"iha9": [0.0, 0.0]})
    f.write_text("{bozuk", encoding="utf-8")
    with pytest.raises(ValueError, match=r"form\.json"):
        analyze_swarm([str(p) for p in swarm_paths], formation_path=str(f))


def test_swarm_names_use_the_renamed_system_id(
    swarm_paths: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """ArduPilot 4.7'de SYSID_THISMAV → MAV_SYSID."""
    import fla.parsers as parsers

    real = parsers.load_log

    def renamed(path: str, *a, **kw):  # type: ignore[no-untyped-def]
        lg = real(path, *a, **kw)
        lg.params["MAV_SYSID"] = lg.params.pop("SYSID_THISMAV") + 40
        return lg

    monkeypatch.setattr(parsers, "load_log", renamed)
    assert analyze_swarm([str(p) for p in swarm_paths]).names == ["iha1 (#41)", "iha2 (#42)", "iha3 (#43)"]


def test_swarm_without_gps_time_or_arm_event(
    swarm_paths: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import fla.parsers as parsers

    real = parsers.load_log

    def bare(path: str, *a, **kw):  # type: ignore[no-untyped-def]
        lg = real(path, *a, **kw)
        lg.start_time_utc, lg.events = None, []
        return lg

    monkeypatch.setattr(parsers, "load_log", bare)
    res = analyze_swarm([str(p) for p in swarm_paths])
    (f,) = [f for f in res.findings if f.code == "SWARM_SYNC_APPROX"]
    assert "arm anına göre hizalandı" not in f.description and "başlangıç" in f.description


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_swarm_without_positions(swarm_paths: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    import fla.parsers as parsers
    from fla.swarm.report import render_swarm_html

    real = parsers.load_log

    def no_gps(path: str, *a, **kw):  # type: ignore[no-untyped-def]
        lg = real(path, *a, **kw)
        lg.gps = lg.pos = None
        return lg

    monkeypatch.setattr(parsers, "load_log", no_gps)
    res = analyze_swarm([str(p) for p in swarm_paths])
    assert res.min_distance is None and res.formation_error == {}
    assert "Filo" in render_swarm_html(res, offline=False)


def test_cli_swarm_and_compare_use_custom_thresholds(swarm_paths: list[Path], tmp_path: Path) -> None:
    import json

    from typer.testing import CliRunner

    from fla.cli import app

    cfg = tmp_path / "esik.yaml"
    cfg.write_text("swarm: {min_separation_m: 60.0}\nscore: {critical: 40}\n", encoding="utf-8")

    def run(*args: str) -> dict:  # type: ignore[type-arg]
        r = CliRunner().invoke(app, [*args, "--json"])
        assert r.exit_code == 0, r.output
        return json.loads(r.stdout)

    logs, out = [str(p) for p in swarm_paths], ["-o", str(tmp_path / "f.html")]
    assert run("swarm", *logs, *out)["min_separation_m"] == 3.0
    assert run("swarm", *logs, *out, "--config", str(cfg))["min_separation_m"] == 60.0
    assert run("swarm", *logs, *out, "--config", str(cfg), "--min-sep", "2")["min_separation_m"] == 2.0
    a, b = run("compare", *logs[1:]), run("compare", *logs[1:], "--config", str(cfg))
    assert b["score_after"] < a["score_after"]


def test_separation_finding_reports_the_closest_moment(swarm_paths) -> None:  # type: ignore[no-untyped-def]
    """Uzun süren bir yaklaşmada en yakın an, ihlalin başladığı andan farklıdır."""
    from fla.analyzers.util import fmt_time

    res = analyze_swarm(swarm_paths)
    worst = min(res.violations, key=lambda v: v["dist"])
    assert worst["t_start"] <= worst["t_min"] <= worst["t_end"]
    track = res.distance_series[f"{worst['a']} – {worst['b']}"]
    k = int(np.argmin(np.abs(res.tracks[0].t - worst["t_min"])))
    assert track[k] == pytest.approx(worst["dist"], abs=0.02)
    f = next(f for f in res.findings if f.code == "SWARM_SEPARATION")
    total = sum(v["t_end"] - v["t_start"] for v in res.violations)
    assert (
        f"{len(res.violations)} kez birbirine 3.0 m'den fazla yaklaştı (toplam {total:.0f} sn)"
        in f.description
    )
    assert f"{worst['dist']:.1f} m ({fmt_time(worst['t_min'])})" in f.description


def test_replay_legend_stays_clear_of_the_title(swarm_paths) -> None:  # type: ignore[no-untyped-def]
    from fla.swarm.report import _replay_plot

    fig = _replay_plot(analyze_swarm(swarm_paths))
    assert fig is not None
    legend, top = fig.layout.legend, fig.layout.margin.t
    assert (
        legend.yanchor == "bottom" and legend.y >= 1.0 and top >= 80
    )  # başlık + gösterge için ayrı satırlar
