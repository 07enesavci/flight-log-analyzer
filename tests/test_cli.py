"""Komut satırı arayüzü testleri (typer CliRunner)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from fla import __version__
from fla.cli import app

runner = CliRunner()


def run(*args: str):  # type: ignore[no-untyped-def]
    return runner.invoke(app, list(args), env={"COLUMNS": "140"})


def test_version_and_help() -> None:
    r = run("--version")
    assert r.exit_code == 0 and __version__ in r.output
    r = run("--help")
    assert r.exit_code == 0 and "analyze" in r.output


def test_analyze_json(bin_logs: dict[str, Path]) -> None:
    r = run("analyze", str(bin_logs["high_vibration"]), "--json", "--no-report")
    assert r.exit_code == 0, r.output
    d = json.loads(r.stdout)
    assert d["score"] < 60 and any(f["code"] == "VIB_HIGH_Z" for f in d["findings"])


def test_analyze_reports(bin_logs: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "rapor.html"
    r = run("analyze", str(bin_logs["low_battery"]), "-o", str(out), "--pdf", "--cdn")
    assert r.exit_code == 0, r.output
    assert out.exists() and out.with_suffix(".pdf").exists()
    assert "BAT_LOW_CELL" in r.output and "Önerilen adımlar" in r.output


def test_analyze_folder_and_fail_on(bin_logs: dict[str, Path], tmp_path: Path) -> None:
    d = tmp_path / "logs"
    d.mkdir()
    for n in ("normal_hover", "crash"):
        (d / bin_logs[n].name).write_bytes(bin_logs[n].read_bytes())
    r = run("analyze", str(d), "--no-report", "--hide-info", "--fail-on", "critical")
    assert r.exit_code == 2, r.output  # crash logunda kritik bulgu var
    r = run("analyze", str(d / bin_logs["normal_hover"].name), "--no-report", "--fail-on", "warning")
    assert r.exit_code == 0
    r = run("analyze", str(d), "--json", "--no-report")
    assert isinstance(json.loads(r.stdout), list)


def test_analyze_errors(tmp_path: Path, bin_logs: dict[str, Path]) -> None:
    assert run("analyze", str(tmp_path / "yok.bin")).exit_code == 1
    junk = tmp_path / "junk.bin"
    junk.write_bytes(b"not a log" * 50)
    r = run("analyze", str(junk), "--no-report")
    assert r.exit_code == 1 and "okunamadı" in r.output
    assert run("analyze", str(bin_logs["normal_hover"]), "--fail-on", "x").exit_code == 1
    assert run("analyze", str(bin_logs["normal_hover"]), "--only", "yok", "--no-report").exit_code == 1
    assert run("analyze", str(bin_logs["normal_hover"]), "--profile", "yok").exit_code == 1


def test_info_params(bin_logs: dict[str, Path]) -> None:
    r = run("info", str(bin_logs["normal_mission"]))
    assert r.exit_code == 0 and "CubeOrange" in r.output and "Mesaj tipleri" in r.output
    r = run("params", str(bin_logs["normal_hover"]), "--grep", "batt")
    assert r.exit_code == 0 and "BATT_CAPACITY" in r.output
    r = run("params", str(bin_logs["inflight_param_change"]), "--changes")
    assert r.exit_code == 0 and "Eski" in r.output
    r = run("params", str(bin_logs["normal_hover"]), "--changes")
    assert "değişikliği yok" in r.output


def test_lists() -> None:
    r = run("scenarios")
    assert r.exit_code == 0 and "gps_spoofing" in r.output
    r = run("analyzers")
    assert r.exit_code == 0 and "vibration" in r.output and "command_audit" in r.output


def test_demo(tmp_path: Path) -> None:
    r = run("demo", str(tmp_path / "d"), "-s", "high_vibration", "-s", "gps_loss", "--px4")
    assert r.exit_code == 0, r.output
    assert len(list((tmp_path / "d").glob("*.bin"))) == 2 and len(list((tmp_path / "d").glob("*.ulg"))) == 2
    assert "VIB_HIGH_Z" in r.output


def test_dataset(tmp_path: Path) -> None:
    import json

    d = tmp_path / "ds"
    r = run("dataset", str(d), "-n", "2", "-s", "gps_loss", "-s", "normal_hover", "--px4")
    assert r.exit_code == 0, r.output
    man = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    assert man["n_logs"] == 4 and man["format"] == 1
    by = {(e["scenario"], e["seed"]): e for e in man["entries"]}
    loss = by[("gps_loss", 1)]
    assert loss["normal"] is False and "GPS_FIX_LOST" in loss["expected_codes"]
    assert loss["faults"] and loss["faults"][0]["kind"] == "gps_loss"
    assert loss["faults"][0]["t_start"] < loss["faults"][0]["t_end"] <= loss["duration_s"]
    assert by[("normal_hover", 0)]["normal"] is True and by[("normal_hover", 0)]["faults"] == []
    for e in man["entries"]:
        assert len(e["files"]) == 2 and all((d / f).is_file() for f in e["files"])
    # etiketli dosya gerçekten beklenen bulguyu üretir
    from fla import analyze_file

    codes = {f.code for f in analyze_file(str(d / loss["files"][0]), use_cache=False).findings}
    assert "GPS_FIX_LOST" in codes
    assert run("dataset", str(d), "-s", "yok").exit_code == 1


def test_ml_evaluate_bad_model() -> None:
    r = run("ml", "evaluate", "--models", "xgb")
    assert r.exit_code == 1 and "Bilinmeyen model" in r.output


def test_config_commands(tmp_path: Path) -> None:
    p = tmp_path / "t.yaml"
    assert run("config", "init", str(p)).exit_code == 0 and p.exists()
    assert run("config", "init", str(p)).exit_code == 1  # üzerine yazmaz
    assert run("config", "init", str(p), "--force").exit_code == 0
    r = run("config", "show", "vibration", "--profile", "small")
    assert r.exit_code == 0 and "warn" in r.output


def test_cache_commands() -> None:
    assert "Konum" in run("cache", "info").output
    assert run("cache", "clear").exit_code == 0


def test_compare_and_swarm(bin_logs: dict[str, Path], tmp_path: Path) -> None:
    r = run("compare", str(bin_logs["bad_pid"]), str(bin_logs["normal_hover"]))
    assert r.exit_code == 0 and "ATT_OSCILLATION" in r.output and "ATC_RAT_RLL_P" in r.output
    r = run("compare", str(bin_logs["bad_pid"]), str(bin_logs["normal_hover"]), "--json")
    assert json.loads(r.stdout)["score_delta"] > 0
    from fla.sim.swarm import generate_swarm

    paths = generate_swarm(tmp_path / "sw")
    out = tmp_path / "filo.html"
    r = run("swarm", *map(str, paths), "--min-sep", "3", "-o", str(out))
    assert r.exit_code == 0, r.output
    assert out.exists() and "En zayıf halka" in r.output
    r = run("swarm", str(paths[0]))
    assert r.exit_code == 1


def test_ask_without_llm(bin_logs: dict[str, Path]) -> None:
    r = run("ask", str(bin_logs["normal_hover"]), "Uçuş nasıldı?")
    assert r.exit_code == 1 and "LLM" in r.output


def test_analyze_llm_fallback(bin_logs: dict[str, Path]) -> None:
    r = run("analyze", str(bin_logs["normal_hover"]), "--llm", "--no-report")
    assert r.exit_code == 0 and "şablon" in r.output


def test_web_in_frozen_package(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import sys

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    r = runner.invoke(app, ["web"])
    assert r.exit_code == 1 and "paket sürümünde yok" in r.output and ".[web]" in r.output
