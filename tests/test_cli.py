"""Komut satırı arayüzü testleri (typer CliRunner)."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import pytest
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
    assert r.exit_code == 0 and "(ATT_OSCILLATION)" in r.output and "ATC_RAT_RLL_P" in r.output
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


def test_wrong_llm_settings_are_named(bin_logs: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    log = str(bin_logs["normal_hover"])
    for name, value in (("FLA_LLM_BACKEND", "olama"), ("FLA_LLM_TIMEOUT", "uzun")):
        monkeypatch.setenv(name, value)
        r = run("ask", log, "Uçuş nasıldı?")
        assert r.exit_code == 1 and name in r.output
        r = run("analyze", log, "--llm", "--no-report")
        assert r.exit_code == 0 and name in r.output and "şablon" in r.output
        monkeypatch.delenv(name)


def test_analyze_llm_fallback(bin_logs: dict[str, Path]) -> None:
    r = run("analyze", str(bin_logs["normal_hover"]), "--llm", "--no-report")
    assert r.exit_code == 0 and "şablon" in r.output


@pytest.mark.parametrize("command", ["web", "api"])
def test_servers_in_frozen_package(monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *_, **__: None))
    r = runner.invoke(app, [command])
    assert r.exit_code == 1 and "paket sürümünde yok" in r.output and f".[{command}]" in r.output


def test_web_and_api_servers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Sunucu başlamazsa (ör. port dolu) çıkış kodu hata olmalı; hatalı ``FLA_CONFIG`` sunucu açılmadan bildirilir."""
    import os
    import subprocess

    pytest.importorskip("streamlit")
    uvicorn = pytest.importorskip("uvicorn")
    calls: list[list[str]] = []

    def streamlit(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 1)

    def replace_process(_: str, args: list[str]) -> None:
        raise SystemExit(streamlit(args).returncode)

    monkeypatch.setattr(subprocess, "run", streamlit)  # Windows
    monkeypatch.setattr(os, "execv", replace_process)  # Linux, macOS
    monkeypatch.setattr(uvicorn, "run", lambda name, host, port: calls.append([name, host, str(port)]))
    assert run("web", "--port", "8123").exit_code == 1 and "8123" in calls[0]
    assert run("api", "--port", "8124").exit_code == 0
    assert calls[1] == ["fla.web.api.app:app", "127.0.0.1", "8124"]
    for command in ("web", "api"):
        assert run(command, "--port", "99999").exit_code == 2
    cfg = tmp_path / "t.yaml"
    cfg.write_text("battery: 3\n", encoding="utf-8")
    monkeypatch.setenv("FLA_CONFIG", str(cfg))
    for command in ("web", "api"):
        _clean_error(run(command), "Yapılandırma hatası", "battery")
    assert len(calls) == 2


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX sinyalleri")
def test_web_server_stops_with_its_command(tmp_path: Path) -> None:
    """``docker stop`` ve systemd SIGTERM gönderir: ``fla web`` kapanınca sunucu da kapanmalı, port boşalmalı."""
    import os
    import signal
    import socket
    import subprocess
    import time

    pytest.importorskip("streamlit")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    def is_open() -> bool:
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) == 0

    code = "from fla.cli import main; main()"
    cmd = [sys.executable, "-c", code, "web", "--host", "127.0.0.1", "--port", str(port), "--headless"]
    with (tmp_path / "cikti.txt").open("wb") as out:
        server = subprocess.Popen(cmd, stdout=out, stderr=out, start_new_session=True)
    try:
        deadline = time.monotonic() + 60
        while not is_open() and server.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        assert is_open(), (tmp_path / "cikti.txt").read_text(encoding="utf-8", errors="replace")
        server.send_signal(signal.SIGTERM)
        server.wait(timeout=30)
        assert not is_open()
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGKILL)


def test_ml_evaluate_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import fla.ml.evaluate as ev

    row = {"precision": 1.0, "recall": 0.5, "f1": 0.67, "false_alarm_rate": 0.1, "mean_latency_s": None}
    monkeypatch.setattr(ev, "evaluate", lambda **k: {"methods": {"Kural": row}, "options": str(k)})
    out = tmp_path / "yeni" / "s.json"
    r = run("ml", "evaluate", "--seeds", "1", "--models", "iforest", "-o", str(out))
    assert r.exit_code == 0 and "0.67" in r.output and "%10.0" in r.output
    assert json.loads(out.read_text(encoding="utf-8"))["methods"]["Kural"]["recall"] == 0.5
    assert run("ml", "evaluate", "--seeds", "0").exit_code == 2  # ölçülecek uçuş yok


def test_unhandled_file_error_is_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import fla.cli as cli

    def full_disk() -> None:
        raise PermissionError(13, "Permission denied", "/kilitli/dosya")

    monkeypatch.setattr(cli, "app", full_disk)
    with pytest.raises(SystemExit) as done:
        cli.main()
    text = capsys.readouterr().err
    assert done.value.code == 1 and "/kilitli/dosya" in text and "Traceback" not in text


# ---------------------------------------------------------------------- hata iletileri ve dosya adları
def _clean_error(r, *needles: str) -> None:  # type: ignore[no-untyped-def]
    """Çıkış kodu 1, izleme dökümü yok, ileti kullanıcıya ne olduğunu söylüyor."""
    assert r.exit_code == 1, (r.exit_code, r.output, r.exception)
    assert isinstance(r.exception, SystemExit), repr(r.exception)
    flat = " ".join(r.output.split())
    for n in needles:
        assert n in flat, flat


@pytest.fixture
def junk(tmp_path: Path) -> Path:
    p = tmp_path / "junk.bin"
    p.write_bytes(b"not a log" * 50)
    return p


@pytest.mark.parametrize(
    "cmd",
    [
        ["info", "{p}"],
        ["params", "{p}"],
        ["compare", "{p}", "{ok}"],
        ["compare", "{ok}", "{p}"],
        ["swarm", "{p}", "{ok}"],
        ["ask", "{p}", "soru"],
        ["ml", "train", "{p}"],
    ],
    ids=lambda c: "-".join(x for x in c if "{" not in x) + f"-{c.index('{p}')}",
)
@pytest.mark.parametrize("kind", ["bozuk", "yok"])
def test_unreadable_file_is_a_clean_error(
    cmd: list[str], kind: str, junk: Path, tmp_path: Path, bin_logs: dict[str, Path]
) -> None:
    p = junk if kind == "bozuk" else tmp_path / "yok.bin"
    r = run(*(a.format(p=p, ok=bin_logs["normal_hover"]) for a in cmd))
    _clean_error(r, p.name)


def test_demo_unknown_scenario(tmp_path: Path) -> None:
    _clean_error(run("demo", str(tmp_path / "d"), "-s", "olmayan"), "Senaryo bulunamadı: olmayan")


def test_config_errors_are_clean(tmp_path: Path) -> None:
    _clean_error(run("config", "show", "--profile", "yok"), "yok")
    _clean_error(run("config", "show", "vibrasyon"), "vibrasyon", "vibration")
    broken = tmp_path / "bozuk.yaml"
    broken.write_text("vibration: [1, 2\n", encoding="utf-8")
    _clean_error(run("config", "show", "-c", str(broken)), "bozuk.yaml")
    _clean_error(run("live", "udpin:127.0.0.1:0", "--profile", "yok"), "yok")


def test_misspelled_setting_is_reported(
    tmp_path: Path, bin_logs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    user = tmp_path / "benim.yaml"
    user.write_text("battery: {cell_warn: 3.7}\n", encoding="utf-8")
    r = run("analyze", str(bin_logs["normal_hover"]), "--json", "-c", str(user))
    assert r.exit_code == 0 and json.loads(r.stdout)
    assert "battery.cell_warn" in r.stderr and "battery.cell_warn_v" in r.stderr and "benim.yaml" in r.stderr
    monkeypatch.setenv("FLA_CONFIG", str(user))
    r = run("config", "show", "battery")
    assert r.exit_code == 0 and "battery.cell_warn_v" in r.stderr


def test_config_init_creates_the_folder(tmp_path: Path) -> None:
    p = tmp_path / "ayar" / "esik.yaml"
    assert run("config", "init", str(p)).exit_code == 0 and p.is_file()


def test_live_connection_errors(tmp_path: Path) -> None:
    _clean_error(run("live", str(tmp_path / "yok.tlog")), "bulunamadı", "yok.tlog")
    _clean_error(run("live", str(tmp_path / "ttyYOK")), "ttyYOK")


def test_unknown_module_names(bin_logs: dict[str, Path]) -> None:
    log = str(bin_logs["normal_hover"])
    _clean_error(run("analyze", log, "--no-report", "--exclude", "vibrasyon"), "vibrasyon", "vibration")
    _clean_error(run("analyze", log, "--no-report", "--only", "vibrasyon"), "vibrasyon", "vibration")


def test_unexpected_reader_error_is_not_a_module_name_error(
    bin_logs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Beklenmeyen hata bir logu atlatır, kalanları durdurmaz ve 'bilinmeyen modül' diye görünmez."""
    import fla.parsers.ardupilot as ap

    d = tmp_path / "logs"
    d.mkdir()
    for n in ("normal_hover", "crash"):
        (d / f"{n}.bin").write_bytes(bin_logs[n].read_bytes())
    real = ap.parse_ardupilot

    def flaky(path: str, **kw):  # type: ignore[no-untyped-def]
        if "crash" in path:
            raise KeyError("Alt")
        return real(path, **kw)

    monkeypatch.setattr(ap, "parse_ardupilot", flaky)
    r = run("analyze", str(d), "--no-report", "--no-cache")
    assert r.exit_code == 0, r.output
    assert "crash.bin" in r.output and "KeyError" in r.output and "Sağlık skoru" in r.output
    _clean_error(run("analyze", str(d / "crash.bin"), "--no-report", "--no-cache"), "crash.bin", "KeyError")


def test_no_readable_log_is_a_failure(tmp_path: Path) -> None:
    for n in ("a.bin", "b.bin"):
        (tmp_path / n).write_bytes(b"not a log" * 50)
    _clean_error(run("analyze", str(tmp_path), "--no-report"), "a.bin", "b.bin")


def test_fail_on_cannot_pass_with_an_unreadable_log(bin_logs: dict[str, Path], tmp_path: Path) -> None:
    """CI'da okunamayan log 'sorun yok' sayılmamalı."""
    (tmp_path / "ok.bin").write_bytes(bin_logs["normal_hover"].read_bytes())
    (tmp_path / "junk.bin").write_bytes(b"not a log" * 50)
    assert run("analyze", str(tmp_path), "--no-report").exit_code == 0
    assert run("analyze", str(tmp_path), "--no-report", "--fail-on", "critical").exit_code == 1


def test_fail_on_counts_security_findings(bin_logs: dict[str, Path]) -> None:
    log = str(bin_logs["gps_spoofing"])
    r = run("analyze", log, "--json", "--no-report", "--fail-on", "warning", "--only", "gps_spoofing")
    found = {(f["category"], f["severity"]) for f in json.loads(r.stdout)["findings"]}
    assert ("security", "warning") in found and {c for c, _ in found} == {"security"}
    assert r.exit_code == 2


def test_json_shape_depends_on_the_request_not_on_failures(bin_logs: dict[str, Path], tmp_path: Path) -> None:
    (tmp_path / "ok.bin").write_bytes(bin_logs["normal_hover"].read_bytes())
    (tmp_path / "junk.bin").write_bytes(b"not a log" * 50)
    r = run("analyze", str(tmp_path), "--json", "--no-report")
    d = json.loads(r.stdout)
    assert isinstance(d, list) and len(d) == 1


def test_reports_do_not_overwrite_each_other(
    bin_logs: dict[str, Path], ulg_logs: dict[str, Path], tmp_path: Path
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "ucus.bin").write_bytes(bin_logs["normal_hover"].read_bytes())
    (a / "ucus.ulg").write_bytes(ulg_logs["normal_hover"].read_bytes())
    (b / "ucus.bin").write_bytes(bin_logs["crash"].read_bytes())
    r = run("analyze", str(a), "--cdn")
    assert r.exit_code == 0, r.output
    assert len(list(a.glob("*_rapor.html"))) == 2
    out = tmp_path / "out"
    r = run("analyze", str(a), str(b), "-o", str(out), "--cdn")
    assert r.exit_code == 0, r.output
    assert len(list(out.glob("*.html"))) == 3
    # tek başına analiz edilen logun rapor adı değişmez
    r = run("analyze", str(b / "ucus.bin"), "--cdn")
    assert (b / "ucus_rapor.html").is_file()


def test_out_option_edge_cases(bin_logs: dict[str, Path], tmp_path: Path) -> None:
    log = tmp_path / "x.bin"
    log.write_bytes(bin_logs["normal_hover"].read_bytes())
    other = tmp_path / "y.bin"
    other.write_bytes(bin_logs["normal_hover"].read_bytes())
    # iki log tek bir .html dosyasına yazılamaz
    _clean_error(run("analyze", str(log), str(other), "-o", str(tmp_path / "r.html"), "--cdn"), "klasör")
    assert not (tmp_path / "r.html").exists()
    # noktalı klasör adı kırpılmaz
    r = run("analyze", str(log), "-o", str(tmp_path / "surum1.5"), "--cdn")
    assert r.exit_code == 0, r.output
    assert (tmp_path / "surum1.5" / "x_rapor.html").is_file()


def test_unwritable_report_folder(bin_logs: dict[str, Path], tmp_path: Path) -> None:
    """SD kart yazma korumalı olabilir: analiz yine gösterilir, hata -o seçeneğini önerir."""
    blocker = tmp_path / "dosya"
    blocker.write_text("x")
    r = run("analyze", str(bin_logs["normal_hover"]), "-o", str(blocker / "alt"), "--cdn")
    _clean_error(r, "Rapor yazılamadı", "--out", "Sağlık skoru")


def test_markup_in_file_names(bin_logs: dict[str, Path], tmp_path: Path) -> None:
    d = tmp_path / "klasor["
    d.mkdir()
    logs = [d / "bold]ucus[red].bin", d / "ucus[1].bin"]  # yol: klasor[/bold]ucus[red].bin
    for p in logs:
        p.write_bytes(bin_logs["normal_hover"].read_bytes())
    for args in (
        ["analyze", *map(str, logs), "--cdn"],
        ["info", str(logs[0])],
        ["compare", *map(str, logs)],
        ["swarm", *map(str, logs), "-o", str(d / "bold]filo.html")],
    ):
        r = run(*args)
        assert r.exit_code == 0, (args[0], r.output, r.exception)
        assert "bold]ucus[red]" in "".join(r.output.split()), (args[0], r.output)
    junk = d / "bold]junk.bin"
    junk.write_bytes(b"not a log" * 50)
    _clean_error(run("analyze", str(junk), "--no-report"), "bold]junk.bin")
    _clean_error(run("analyze", str(d / "bold]yok.bin")), "klasor[/bold]yok.bin")
