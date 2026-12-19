"""Log ayrıştırıcı testleri: hızlı DataFlash okuyucu, pymavlink karşılaştırması, bozuk dosyalar, PX4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fla.parsers import UnsupportedFormatError, detect_format, load_log
from fla.parsers.dataflash import read_dataflash
from fla.sim.dataflash_writer import standard_writer


def _small_log(path: Path, n: int = 50) -> Path:
    w = standard_writer(["PARM", "MSG", "MODE", "ATT", "BAT"])
    t = np.arange(n) * 100_000 + 1_000_000
    w.add_records(
        "ATT",
        {
            "TimeUS": t,
            "DesRoll": np.linspace(0, 5, n),
            "Roll": np.linspace(0, 4, n),
            "DesPitch": 0.0,
            "Pitch": 1.5,
            "DesYaw": 90.0,
            "Yaw": 91.0,
            "ErrRP": 0.0,
            "ErrYaw": 0.0,
            "AEKF": 3,
        },
    )
    w.add_records(
        "BAT",
        {
            "TimeUS": t,
            "Inst": 0,
            "Volt": 16.0,
            "VoltR": 16.1,
            "Curr": 12.5,
            "CurrTot": 100.0,
            "EnrgTot": 1.0,
            "Temp": 25.0,
            "Res": 0.01,
        },
    )
    w.add_record("PARM", TimeUS=500_000, Name="BATT_CAPACITY", Value=5200.0)
    w.add_record("MSG", TimeUS=600_000, Message="ArduCopter V4.5.7 (2a3dc4b7)")
    w.add_record("MODE", TimeUS=700_000, Mode=5, ModeNum=5, Rsn=1)
    return w.write(path)


def test_writer_reader_roundtrip(tmp_path: Path) -> None:
    p = _small_log(tmp_path / "a.bin")
    log = read_dataflash(p)
    att = log.get("ATT")
    assert att is not None and len(att) == 50
    np.testing.assert_allclose(att["Roll"].to_numpy()[-1], 4.0, rtol=1e-5)
    assert log.get("MSG")["Message"].iloc[0].startswith("ArduCopter")  # type: ignore[index]
    assert log.counts()["BAT"] == 50
    assert not log.truncated
    assert log.get("NOPE") is None


def test_fast_reader_matches_pymavlink(bin_logs: dict[str, Path]) -> None:
    from fla.parsers.ardupilot import _frames_via_pymavlink

    path = bin_logs["gps_glitch"]
    fast = read_dataflash(path)
    ref = _frames_via_pymavlink(str(path), ["ATT", "GPS", "BAT", "MODE", "PARM"])
    for name in ("ATT", "GPS", "BAT", "MODE"):
        a, b = fast.get(name), ref[name]
        assert a is not None
        assert len(a) == len(b), name
        for col in b.columns:
            if col in a.columns and np.issubdtype(b[col].dtype, np.number):
                np.testing.assert_allclose(
                    a[col].to_numpy(dtype=float),
                    b[col].to_numpy(dtype=float),
                    rtol=1e-5,
                    atol=1e-6,
                    err_msg=f"{name}.{col}",
                )


def test_truncated_and_corrupted(tmp_path: Path) -> None:
    p = _small_log(tmp_path / "t.bin")
    data = p.read_bytes()
    # ortadan çöp bayt ekle + sonu kes → okuyucu senkronu yeniden yakalamalı
    mid = len(data) // 2
    bad = data[:mid] + b"\x00\xff\x13garbage" + data[mid:-7]
    q = tmp_path / "bad.bin"
    q.write_bytes(bad)
    log = read_dataflash(q)
    assert log.truncated
    assert log.bad_bytes > 0
    assert len(log.get("ATT")) >= 45  # type: ignore[arg-type]


def test_brownout_log_flags_truncation(bin_logs: dict[str, Path]) -> None:
    f = load_log(bin_logs["brownout"], use_cache=False)
    assert f.meta["truncated"] is True


def test_parse_ardupilot_fields(bin_logs: dict[str, Path]) -> None:
    f = load_log(bin_logs["normal_mission"], use_cache=False)
    assert f.autopilot == "ardupilot" and f.vehicle_type == "copter"
    assert f.firmware_version and "ArduCopter" in f.firmware_version
    assert f.board == "CubeOrange"
    assert f.start_time_utc is not None and f.start_time_utc.year >= 2020
    for t in (
        "vibration",
        "battery",
        "gps",
        "attitude",
        "motors",
        "mag",
        "ekf",
        "power",
        "baro",
        "rcin",
        "ctun",
        "imu",
    ):
        assert f.table(t) is not None, t
    assert f.motors is not None and f.motors.shape[1] == 4
    assert {"arm", "disarm", "mode"} <= {e["type"] for e in f.events}
    assert f.params["BATT_CAPACITY"] > 0
    assert f.commands, "görev komutları okunmalı"
    assert f.armed_intervals()


def test_param_changes_detected(bin_logs: dict[str, Path]) -> None:
    f = load_log(bin_logs["inflight_param_change"], use_cache=False)
    assert f.param_changes and f.param_changes[0]["name"]


def test_text_log(tmp_path: Path) -> None:
    lines = [
        "FMT, 128, 89, FMT, BBnNZ, Type,Length,Name,Format,Columns",
        "FMT, 129, 31, ATT, QffffffB, TimeUS,DesRoll,Roll,DesPitch,Pitch,DesYaw,Yaw,AEKF",
        "FMT, 130, 18, MODE, QMBB, TimeUS,Mode,ModeNum,Rsn",
    ]
    lines += [f"ATT, {1_000_000 + i * 100_000}, 1.0, 1.1, 0.0, 0.2, 10.0, 10.5, 3" for i in range(30)]
    lines.append("MODE, 1500000, 5, 5, 1")
    p = tmp_path / "x.log"
    p.write_text("\n".join(lines) + "\n", encoding="ascii")
    assert detect_format(p) == "ardupilot_text"
    f = load_log(p, use_cache=False)
    assert f.attitude is not None and len(f.attitude) == 30
    assert any(e["type"] == "mode" for e in f.events)


def test_detect_format_errors(tmp_path: Path) -> None:
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    with pytest.raises(UnsupportedFormatError, match="boş"):
        detect_format(empty)
    tlog = tmp_path / "x.tlog"
    tlog.write_bytes(bytes(8) + b"\xfd" + bytes(100))
    with pytest.raises(UnsupportedFormatError, match="tlog"):
        detect_format(tlog)
    junk = tmp_path / "junk.bin"
    junk.write_bytes(b"hello world" * 20)
    with pytest.raises(UnsupportedFormatError, match="Tanınmayan"):
        detect_format(junk)
    with pytest.raises(FileNotFoundError):
        detect_format(tmp_path / "missing.bin")


def test_message_format_duplicate_and_bad_chars() -> None:
    from fla.parsers.dataflash import DataFlashError, MessageFormat

    mf = MessageFormat(200, 3 + 8 + 8, "XYZ", "Qff", ["TimeUS", "A", "A"])
    assert mf.dtype().names == ("TimeUS", "A", "A_1")
    assert mf.payload_size() == 16
    with pytest.raises(DataFlashError):
        MessageFormat(201, 10, "BAD", "Q?", ["TimeUS", "X"]).dtype()


# ---------------------------------------------------------------------- PX4
def test_px4_fields(ulg_logs: dict[str, Path]) -> None:
    f = load_log(ulg_logs["normal_mission"], use_cache=False)
    assert f.autopilot == "px4"
    assert f.firmware_version and f.firmware_version.startswith("PX4")
    for t in (
        "vibration",
        "battery",
        "gps",
        "attitude",
        "motors",
        "mag",
        "ekf",
        "power",
        "baro",
        "rcin",
        "ctun",
        "imu",
    ):
        assert f.table(t) is not None, t
    assert f.motors is not None and f.motors.shape[1] == 4
    assert f.start_time_utc is not None
    modes = [e["mode"] for e in f.events if e["type"] == "mode"]
    assert (modes and "AUTO_MISSION" in modes) or "MISSION" in " ".join(modes)
    assert f.params["BAT1_N_CELLS"] == 4


def test_px4_failsafe_and_messages(ulg_logs: dict[str, Path]) -> None:
    f = load_log(ulg_logs["low_battery"], use_cache=False)
    fs = [e for e in f.events if e["type"] == "failsafe"]
    assert fs and fs[0]["subsys_name"] == "FAILSAFE_BATT"
    assert f.messages


def test_px4_param_change(ulg_logs: dict[str, Path]) -> None:
    f = load_log(ulg_logs["inflight_param_change"], use_cache=False)
    assert f.param_changes


def test_px4_corrupted(tmp_path: Path, ulg_logs: dict[str, Path]) -> None:
    from fla.parsers.px4 import PX4ParseError

    data = ulg_logs["normal_hover"].read_bytes()
    p = tmp_path / "trunc.ulg"
    p.write_bytes(data[: len(data) // 2])
    f = load_log(p, use_cache=False)  # yarım dosya da okunabilmeli
    assert f.duration_s > 0
    bad = tmp_path / "bad.ulg"
    bad.write_bytes(data[:16] + b"\xff" * 64)
    with pytest.raises((PX4ParseError, ValueError)):
        load_log(bad, use_cache=False)
