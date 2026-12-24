"""Telemetri logu (.tlog) güvenlik denetimi."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fla.cli import app
from fla.security.tlog_audit import audit_tlog
from fla.sim.tlog_writer import TlogWriter

GCS, QUAD = 6, 2


def _base(signed: bool = False, v1: bool = False) -> TlogWriter:
    w = TlogWriter()
    for i in range(20):
        w.heartbeat(i, sysid=1, mav_type=QUAD, signed=signed, v1=v1)
        w.heartbeat(i + 0.5, sysid=255, compid=190, mav_type=GCS, signed=signed, v1=v1)
        w.add(i + 0.2, "attitude", sysid=1, signed=signed, v1=v1, roll=0.1)
    w.add(
        5.0,
        "command_long",
        sysid=255,
        compid=190,
        signed=signed,
        v1=v1,
        target_system=1,
        command=400,
        param1=1,
    )
    w.add(8.0, "set_mode", sysid=255, compid=190, signed=signed, v1=v1, target_system=1, custom_mode=6)
    return w


def _codes(path: Path) -> set[str]:
    return {f.code for f in audit_tlog(path).findings}


def test_unsigned_link(tmp_path: Path) -> None:
    a = audit_tlog(_base().save(tmp_path / "u.tlog"))
    assert a.packets == 62 and a.mavlink2 == 62 and a.signed == 0
    assert a.vehicles == {1: "quadrotor"} and a.gcs == {255}
    assert {x["what"] for x in a.commands} == {"COMMAND_LONG:ARM_DISARM", "SET_MODE"}
    codes = {f.code for f in a.findings}
    assert "SEC_TLOG_UNSIGNED" in codes
    assert not codes & {"SEC_TLOG_UNKNOWN_SOURCE", "SEC_TLOG_MULTIPLE_GCS", "SEC_TLOG_MIXED_SIGNING"}
    assert a.duration_s == pytest.approx(19.5)


def test_signed_link_is_clean(tmp_path: Path) -> None:
    a = audit_tlog(_base(signed=True).save(tmp_path / "s.tlog"))
    assert a.signed == a.mavlink2 == a.packets
    assert a.findings == []


def test_injected_unsigned_command_from_unknown_source(tmp_path: Path) -> None:
    w = _base(signed=True)
    w.add(
        12.0, "command_long", sysid=77, compid=1, target_system=1, command=20
    )  # imzasız RTL, bilinmeyen kaynak
    codes = _codes(w.save(tmp_path / "inj.tlog"))
    assert {"SEC_TLOG_MIXED_SIGNING", "SEC_TLOG_UNKNOWN_SOURCE"} <= codes
    f = next(f for f in audit_tlog(tmp_path / "inj.tlog").findings if f.code == "SEC_TLOG_MIXED_SIGNING")
    assert f.severity.value == "critical" and "77/1" in f.description and "RETURN_TO_LAUNCH" in f.description


def test_second_gcs_mavlink1_and_params(tmp_path: Path) -> None:
    w = _base()
    w.heartbeat(3.0, sysid=254, compid=190, mav_type=GCS)
    w.add(9.0, "command_long", sysid=254, compid=190, target_system=1, command=185)  # uçuşu sonlandır
    w.add(
        10.0, "param_set", sysid=255, compid=190, target_system=1, param_id=b"ATC_RAT_RLL_P", param_value=0.2
    )
    for i in range(5):
        w.heartbeat(i + 0.7, sysid=1, compid=1, mav_type=QUAD, v1=True)
    a = audit_tlog(w.save(tmp_path / "multi.tlog"))
    codes = {f.code for f in a.findings}
    assert {
        "SEC_TLOG_MULTIPLE_GCS",
        "SEC_TLOG_CRITICAL_CMD",
        "SEC_TLOG_PARAM_SET",
        "SEC_TLOG_MAVLINK1",
    } <= codes
    assert "SEC_TLOG_UNKNOWN_SOURCE" not in codes
    assert a.mavlink1 == 5
    assert any("ATC_RAT_RLL_P" in x["what"] for x in a.commands)


def test_query_commands_are_not_counted(tmp_path: Path) -> None:
    w = _base(signed=True)
    w.add(
        4.0, "command_long", sysid=88, compid=1, signed=True, target_system=1, command=512
    )  # REQUEST_MESSAGE
    assert audit_tlog(w.save(tmp_path / "q.tlog")).findings == []


def test_empty_file(tmp_path: Path) -> None:
    p = tmp_path / "e.tlog"
    p.write_bytes(b"\x00" * 64)
    assert _codes(p) == {"SEC_TLOG_EMPTY"}


def test_cli_tlog(tmp_path: Path) -> None:
    r = CliRunner()
    p = _base().save(tmp_path / "u.tlog")
    res = r.invoke(app, ["tlog", str(p), "--commands"])
    assert res.exit_code == 0, res.output
    assert "imzalama" in res.output.lower() and "ARM_DISARM" in res.output
    res = r.invoke(app, ["tlog", str(p), "--json"])
    assert json.loads(res.stdout)["gcs"] == [255]
    w = _base(signed=True)
    w.add(12.0, "command_long", sysid=77, target_system=1, command=20)
    assert r.invoke(app, ["tlog", str(w.save(tmp_path / "inj.tlog"))]).exit_code == 2  # kritik bulgu


def test_analyze_points_tlog_to_audit(tmp_path: Path) -> None:
    from fla.parsers import UnsupportedFormatError, load_log

    p = _base().save(tmp_path / "u.tlog")
    with pytest.raises(UnsupportedFormatError, match="fla tlog"):
        load_log(p, use_cache=False)


def test_file_that_is_not_a_tlog(tmp_path: Path) -> None:
    """Rastgele baytlardaki 0xFE/0xFD işaretleri MAVLink paketi sayılmamalı."""
    import random

    p = tmp_path / "cop.tlog"
    p.write_bytes(random.Random(1).randbytes(60_000))
    a = audit_tlog(p)
    assert (a.packets, a.mavlink1, a.sources, a.duration_s) == (0, 0, {}, 0.0)
    assert {f.code for f in a.findings} == {"SEC_TLOG_EMPTY"}


def test_truncated_tlog(tmp_path: Path) -> None:
    """Kayıt, daha önce hiç görülmemiş bir mesajın ortasında kesilmiş olabilir."""
    from fla.live import run
    from fla.sim.tlog_writer import TlogWriter

    w = TlogWriter()
    for i in range(30):
        w.heartbeat(i, sysid=1, mav_type=2, base_mode=129)
    w.add(30, "power_status", sysid=1, Vcc=5000)
    p = w.save(tmp_path / "yarim.tlog")
    p.write_bytes(p.read_bytes()[:-5])
    assert audit_tlog(p).packets == 30
    assert run(str(p)).state["packets"] == 30


def test_flight_log_given_as_tlog(
    tmp_path: Path, bin_logs: dict[str, Path], ulg_logs: dict[str, Path]
) -> None:
    from fla.live import run
    from fla.parsers import UnsupportedFormatError

    for p in (bin_logs["normal_hover"], ulg_logs["normal_hover"]):
        for read in (audit_tlog, lambda q: run(str(q))):
            with pytest.raises(UnsupportedFormatError, match="fla analyze"):
                read(p)
