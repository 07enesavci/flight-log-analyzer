"""Log ayrıştırıcı testleri: hızlı DataFlash okuyucu, pymavlink karşılaştırması, bozuk dosyalar, PX4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fla.models import FlightLog
from fla.parsers import UnsupportedFormatError, detect_format, load_log
from fla.parsers.dataflash import read_dataflash
from fla.sim.dataflash_writer import DataFlashWriter, standard_writer


def _frames_via_pymavlink(path: str, types: list[str]) -> dict[str, pd.DataFrame]:
    """Bağımsız referans: aynı logu pymavlink ile okur."""
    from pymavlink import mavutil

    mlog = mavutil.mavlink_connection(path, dialect="ardupilotmega", zero_time_base=False)
    rows: dict[str, list[dict[str, Any]]] = {}
    while (m := mlog.recv_match(type=types)) is not None:
        d = m.to_dict()
        rows.setdefault(d.pop("mavpackettype", m.get_type()), []).append(d)
    return {k: pd.DataFrame(v) for k, v in rows.items()}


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


@pytest.mark.parametrize(
    ("old", "new", "lost"),
    [
        (b"float MC_ROLLRATE_P", b"flnat MC_ROLLRATE_P", "MC_ROLLRATE_P"),
        (b"battery_status:uint64_t timestamp;", b"battery_status:uint64_t timestanp;", "battery"),
        (b"int32_t lon;", b"int32_t lom;", "gps"),
    ],
)
def test_px4_one_damaged_definition_does_not_lose_the_log(
    old: bytes, new: bytes, lost: str, tmp_path: Path, ulg_logs: dict[str, Path]
) -> None:
    """Tür veya alan adı bozulan tek bir tanım yalnızca kendi verisini düşürür, logun kalanı okunur."""
    src = ulg_logs["normal_hover"]
    data = src.read_bytes()
    assert data.count(old) == 1
    p = tmp_path / "hasarli.ulg"
    p.write_bytes(data.replace(old, new))
    log, clean = load_log(p, use_cache=False), load_log(src, use_cache=False)
    assert log.duration_s == pytest.approx(clean.duration_s, abs=0.5)
    raw = load_log(p, use_cache=False, keep_raw=True).raw
    assert raw is not None and len(raw["vehicle_attitude"]) == len(clean.attitude)  # type: ignore[arg-type]
    assert set(clean.params) - set(log.params) == ({lost} if lost.startswith("MC_") else set())
    missing = set(clean.available_tables()) - set(log.available_tables())
    assert missing == ({lost} if lost in ("battery", "gps") else set())


# ---------------------------------------------------------------------- batch sampler (ISBH/ISBD)
def test_batch_sampler_roundtrip(tmp_path: Path) -> None:
    from fla.sim.scenarios import get_scenario

    sc = get_scenario("vibration_batch")
    sim = sc.simulate(0)
    p = sc.write(tmp_path, seed=0)
    lg = load_log(p, use_cache=False)
    b = lg.imu_batch
    assert b is not None and list(b.columns) == ["batch", "acc_x", "acc_y", "acc_z", "rate"]
    ref = sim.meta["batch"]["acc"]  # (nb, L, 3) m/s²
    assert b["batch"].nunique() == len(ref)
    first = b[b["batch"] == 0]
    assert len(first) == ref.shape[1] and float(first["rate"].iloc[0]) == 1000.0
    # int16 × mul nicemleme hatası ≤ 0.5/208 m/s²
    np.testing.assert_allclose(first["acc_z"].to_numpy(), ref[0, :, 2], atol=0.5 / 208 + 1e-6)
    dt = np.diff(first.index.to_numpy())
    np.testing.assert_allclose(dt, 1e-3, rtol=1e-6)
    # pymavlink aynı ISBD dizilerini okumalı
    fast = read_dataflash(p).get("ISBD")
    pm = _frames_via_pymavlink(str(p), ["ISBD"])["ISBD"]
    assert fast is not None and len(fast) == len(pm)
    np.testing.assert_array_equal(np.asarray(fast["z"].iat[5]), np.asarray(pm["z"].iat[5]))


def _batch_log(
    path: Path, batches: list[tuple[int, int, np.ndarray]], seqs: list[list[int]] | None = None
) -> Path:
    """(N, header_time_us, samples(cnt,3) m/s²) listesinden küçük bir batch sampler logu yazar."""
    from fla.sim.dataflash_writer import DataFlashWriter

    w = standard_writer(["PARM", "ATT"])
    w.add_records("ATT", {"TimeUS": np.arange(0, 3_000_000, 100_000) + 1_000_000, "Roll": 0.0})
    assert isinstance(w, DataFlashWriter)
    w.add_format("ISBH", "QHBBHHQf", "TimeUS,N,type,instance,mul,smp_cnt,SampleUS,smp_rate")
    w.add_format("ISBD", "QHHaaa", "TimeUS,N,seqno,x,y,z")
    for j, (n, t_us, acc) in enumerate(batches):
        cnt = len(acc)
        w.add_records("ISBH", {"TimeUS": t_us, "N": n, "type": 0, "instance": 0, "mul": 100, "smp_cnt": cnt,
                               "SampleUS": t_us - 100_000, "smp_rate": 1000.0}, n=1)  # fmt: skip
        q = np.round(acc * 100).astype(np.int16).reshape(cnt // 32, 32, 3)
        order = seqs[j] if seqs else list(range(cnt // 32))
        for s in order:
            w.add_records("ISBD", {"TimeUS": t_us + 10 * (s + 1), "N": n, "seqno": s, "x": q[s, :, 0][None],
                                   "y": q[s, :, 1][None], "z": q[s, :, 2][None]}, n=1)  # fmt: skip
    w.write(path)
    return path


def test_batch_sampler_repeated_n_and_bad_batches(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (128, 3))
    b = rng.normal(5, 1, (128, 3))
    short = rng.normal(0, 1, (32, 3))  # < 64 örnek: atlanır
    # aynı N (7) iki farklı zamanda: her başlık kendinden sonraki satırları almalı; ISBD sırası karışık
    p = _batch_log(tmp_path / "b.bin", [(7, 1_500_000, a), (7, 2_500_000, b), (9, 3_000_000, short)],
                   seqs=[[3, 1, 0, 2], [0, 1, 2, 3], [0]])  # fmt: skip
    df = load_log(p, use_cache=False).imu_batch
    assert df is not None and sorted(df["batch"].unique()) == [0, 1]
    np.testing.assert_allclose(df[df["batch"] == 0]["acc_x"].to_numpy(), a[:, 0], atol=0.006)
    np.testing.assert_allclose(df[df["batch"] == 1]["acc_y"].to_numpy(), b[:, 1], atol=0.006)


def test_batch_sampler_missing_parts(tmp_path: Path) -> None:
    from fla.sim.dataflash_writer import DataFlashWriter

    # yalnızca başlık var, veri yok → tablo yok, analiz yine çalışır
    w = standard_writer(["PARM", "ATT"])
    assert isinstance(w, DataFlashWriter)
    w.add_records("ATT", {"TimeUS": np.arange(0, 2_000_000, 100_000) + 1_000_000, "Roll": 0.0})
    w.add_format("ISBH", "QHBBHHQf", "TimeUS,N,type,instance,mul,smp_cnt,SampleUS,smp_rate")
    w.add_records("ISBH", {"TimeUS": 1_500_000, "N": 1, "type": 0, "instance": 0, "mul": 100, "smp_cnt": 1024,
                           "SampleUS": 1_400_000, "smp_rate": 1000.0}, n=1)  # fmt: skip
    p = tmp_path / "h.bin"
    w.write(p)
    assert load_log(p, use_cache=False).imu_batch is None


# ---------------------------------------------------------------------- ESC telemetrisi
def test_esc_telemetry_bin_and_ulg_match_simulation(tmp_path: Path) -> None:
    from fla.sim.flight import esc_series
    from fla.sim.scenarios import get_scenario
    from fla.sim.ulog_writer import write_ulg

    sc = get_scenario("esc_overheat")
    sim = sc.simulate(0)
    t, ref = esc_series(sim)
    p_bin = sc.write(tmp_path, seed=0)
    p_ulg = tmp_path / "esc.ulg"
    write_ulg(sim, str(p_ulg))
    for p in (p_bin, p_ulg):
        e = load_log(p, use_cache=False).esc
        assert e is not None and sorted(e["inst"].unique()) == [0, 1, 2, 3]
        m3 = e[e["inst"] == 2]
        assert len(m3) == len(t)
        # BIN sıcaklığı int16×0.01 (c), ULog float: ikisi de simülasyonla örtüşmeli
        np.testing.assert_allclose(m3["temp"].to_numpy(), ref["temp"][:, 2], atol=0.02)
        np.testing.assert_allclose(m3["rpm"].to_numpy(), ref["rpm"][:, 2], atol=1.0)
        assert float(m3["temp"].max()) > 100


def test_esc_absent_and_bad_columns(tmp_path: Path) -> None:
    from fla.parsers.ardupilot import _esc

    assert _esc({}, 0.0) is None  # type: ignore[arg-type]
    import pandas as pd

    no_inst = pd.DataFrame({"TimeUS": [1_000_000, 1_100_000], "RPM": [1.0, 2.0]})
    assert _esc({"ESC": no_inst}, 0.0) is None  # type: ignore[arg-type]


def test_px4_accel_fifo_matches_simulation(tmp_path: Path) -> None:
    from fla.sim.scenarios import get_scenario
    from fla.sim.ulog_writer import write_ulg

    sc = get_scenario("vibration_batch")
    sim = sc.simulate(0)
    p = tmp_path / "fifo.ulg"
    write_ulg(sim, str(p))
    b = load_log(p, use_cache=False).imu_batch
    ref = sim.meta["batch"]["acc"]
    assert b is not None and b["batch"].nunique() == len(ref) and float(b["rate"].iloc[0]) == 1000.0
    first = b[b["batch"] == 0]
    np.testing.assert_allclose(first["acc_z"].to_numpy(), ref[0, :1024, 2], atol=0.5 / 208 + 1e-4)
    assert np.allclose(np.diff(first.index.to_numpy()), 1e-3, atol=1e-6)  # örnekler 1 ms aralıklı


# ---------------------------------------------------------------------- eski (ArduPilot ≤3.4, TimeMS) loglar
def test_legacy_timems_log(tmp_path: Path) -> None:
    from fla.analyzers.util import airborne_intervals
    from fla.sim.dataflash_writer import DataFlashWriter

    w = DataFlashWriter()
    w.add_format("MSG", "Z", "Message")
    w.add_format("PARM", "Nf", "Name,Value")
    w.add_format("ATT", "IccccCC", "TimeMS,DesRoll,Roll,DesPitch,Pitch,DesYaw,Yaw")
    w.add_format("CTUN", "Ihhhffecchh", "TimeMS,ThrIn,AngBst,ThrOut,DAlt,Alt,BarAlt,DSAlt,SAlt,DCRt,CRt")
    w.add_format("RCOU", "Ihhhhhhhh", "TimeMS,Ch1,Ch2,Ch3,Ch4,Ch5,Ch6,Ch7,Ch8")
    w.add_format("EKF4", "IcccccccbbBB", "TimeMS,SV,SP,SH,SMX,SMY,SMZ,SVT,OFN,EFE,FS,StaticMode")
    w.add_format("MODE", "Mh", "Mode,ThrCrs")
    w.add_format("EV", "B", "Id")
    w.add_record("MSG", Message="ArduCopter V3.3-dev (7f383fac)")
    w.add_record("PARM", Name="FRAME", Value=1.0)
    t = np.arange(0, 60, 0.1)
    ms = (t * 1000).astype(np.int64) + 5000
    alt = np.clip(np.minimum(t - 10, 50 - t), 0, 0.8)  # alçak hover: irtifa eşiğinin (1 m) altında
    w.add_records("ATT", {"TimeMS": ms, "Roll": 1.0, "Pitch": -1.0, "Yaw": 90.0})
    w.add_records("CTUN", {"TimeMS": ms, "ThrOut": np.where(alt > 0, 550, 0), "Alt": alt, "CRt": 0})
    w.add_records("RCOU", {"TimeMS": ms, **{f"Ch{k}": np.where(alt > 0, 1550, 1000) for k in range(1, 5)}})
    w.add_records("EKF4", {"TimeMS": ms, "SV": 0.1, "SMX": 0.2, "SMY": -0.7, "SMZ": 0.1})
    for at, eid in ((9.0, 10), (10.5, 28), (50.5, 18), (55.0, 11)):  # ARM, NOT_LANDED, LAND_COMPLETE, DISARM
        w.add_record("EV", Id=eid, at_us=int(at * 1e6) + 5_000_000 + 50)
    w.add_record("MODE", Mode=2, ThrCrs=0, at_us=int(30e6) + 5_000_050)
    p = w.write(tmp_path / "old.bin")
    lg = load_log(p, use_cache=False)
    # zaman damgasız EV/MODE dosya sırasından zaman alır
    ev = {e.get("name") or e["type"]: e["t"] for e in lg.events}
    assert (
        abs(ev["arm"] - 9.0) < 0.15
        and abs(ev["NOT_LANDED"] - 10.5) < 0.15
        and abs(ev["disarm"] - 55.0) < 0.15
    )
    mode = next(e for e in lg.events if e["type"] == "mode")
    assert abs(mode["t"] - 30.0) < 0.15
    assert lg.motors is not None and list(lg.motors.columns)[:4] == ["m1", "m2", "m3", "m4"]
    assert lg.ctun is not None and abs(float(lg.ctun["thr_out"].max()) - 0.55) < 1e-6  # 0-1000 → 0-1
    assert (
        lg.ekf is not None and abs(float(lg.ekf["mag_ratio"].max()) - 0.7) < 0.011
    )  # max(|SMX|,|SMY|,|SMZ|)
    # irtifa 1 m'yi geçmese de otopilotun iniş algılayıcısı uçuşu gösterir
    air = airborne_intervals(lg)
    assert len(air) == 1 and abs(air[0][0] - 10.5) < 0.3 and abs(air[0][1] - 50.5) < 0.3


def _raw_fmt(type_id: int, length: int, name: str, fmt: str, cols: str) -> bytes:
    return (
        bytes((0xA3, 0x95, 0x80, type_id, length))
        + name.encode().ljust(4, b"\0")
        + fmt.encode().ljust(16, b"\0")
        + cols.encode().ljust(64, b"\0")
    )


def test_half_float_fields(tmp_path: Path) -> None:
    """ArduPilot'un ``g`` (16 bit float) alanı olan mesajlar okunmalı; bilinmeyen sayılıp atılmamalı."""
    import struct

    data = _raw_fmt(0x80, 89, "FMT", "BBnNZ", "Type,Length,Name,Format,Columns")
    data += _raw_fmt(0x90, 3 + 8 + 2 + 2, "HALF", "Qgg", "TimeUS,A,B")
    for i, (a, b) in enumerate([(1.5, -2.0), (0.25, 1024.0)]):
        data += bytes((0xA3, 0x95, 0x90)) + struct.pack("<Qee", i * 1000, a, b)
    p = tmp_path / "h.bin"
    p.write_bytes(data)
    df = read_dataflash(p).get("HALF")
    assert df is not None
    assert df["A"].tolist() == [1.5, 0.25] and df["B"].tolist() == [-2.0, 1024.0]


def test_text_log_units_match_binary(tmp_path: Path) -> None:
    """Metin (.log) loglarında da eski firmware'in cm/s dikey hızı m/s'ye çevrilmeli."""
    lines = [
        "FMT, 128, 89, FMT, BBnNZ, Type,Length,Name,Format,Columns",
        "FMT, 129, 75, MSG, QZ, TimeUS,Message",
        "FMT, 130, 31, CTUN, Qfffh, TimeUS,ThO,Alt,BAlt,CRt",
        "MSG, 1000, ArduCopter V4.0.0 (abcdef12)",
    ]
    lines += [f"CTUN, {1000 + i * 100000}, 0.4, {i * 0.1:.2f}, {i * 0.1:.2f}, 250" for i in range(50)]
    p = tmp_path / "t.log"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log = load_log(p, use_cache=False)
    assert log.ctun is not None
    assert log.ctun["climb_rate"].max() == pytest.approx(2.5)


def test_plane_throttle_is_fraction(tmp_path: Path) -> None:
    """ArduPlane CTUN.ThO yüzdedir (0-100); ortak tabloda gaz her araçta 0-1 olmalı."""
    w = DataFlashWriter()
    w.add_format("MSG", "QZ", "TimeUS,Message")
    w.add_format("CTUN", "QccccffffBfi", "TimeUS,NavRoll,Roll,NavPitch,Pitch,ThO,RdO,ThD,As,AsT,E2T,GU")
    w.add_record("MSG", TimeUS=0, Message="ArduPlane V4.5.7 (abcdef12)")
    n = 60
    w.add_records("CTUN", {"TimeUS": np.arange(n) * 100_000, "ThO": np.linspace(0, 80, n)})
    log = load_log(w.write(tmp_path / "plane.bin"), use_cache=False)
    assert log.vehicle_type == "plane" and log.ctun is not None
    assert log.ctun["thr_out"].max() == pytest.approx(0.8, abs=0.01)


def _to_text(src: Path, dst: Path) -> Path:
    """.bin logunu Mission Planner'ın metin (.log) biçimine çevirir."""
    log = read_dataflash(src)
    lines = [
        f"FMT, {f.type_id}, {f.length}, {f.name}, {f.fmt}, {','.join(f.columns)}"
        for f in log.formats.values()
    ]
    rows: list[tuple[int, str]] = []
    for name in log.message_types:
        df = log.get(name)
        assert df is not None
        offs = log.offsets[log.formats[name].type_id]
        rows += [
            (int(o), f"{name}, " + ", ".join(map(str, r)))
            for o, r in zip(offs, df.itertuples(index=False), strict=True)
        ]
    dst.write_text("\n".join(lines + [r for _, r in sorted(rows)]) + "\n", encoding="utf-8")
    return dst


def test_text_log_gives_same_flight_as_binary(bin_logs: dict[str, Path], tmp_path: Path) -> None:
    from fla.pipeline import analyze_path

    a = analyze_path(bin_logs["gps_loss"], use_cache=False)
    b = analyze_path(_to_text(bin_logs["gps_loss"], tmp_path / "gps_loss.log"), use_cache=False)
    assert b.log.meta["format"] == "ardupilot_text"
    assert b.log.available_tables() == a.log.available_tables()
    for name in a.log.available_tables():
        x, y = a.log.table(name), b.log.table(name)
        assert x is not None and y is not None
        np.testing.assert_allclose(
            y.to_numpy(dtype=float), x.to_numpy(dtype=float), rtol=1e-5, atol=1e-5, err_msg=name
        )
    assert b.log.params == pytest.approx(a.log.params)
    assert [(e["type"], e["text"]) for e in b.log.events] == [(e["type"], e["text"]) for e in a.log.events]
    assert {f.code for f in b.findings} == {f.code for f in a.findings}


def test_text_log_with_corrupted_bytes(bin_logs: dict[str, Path], tmp_path: Path) -> None:
    """Metin logundaki bozuk satırlar atlanır; tek bir geçersiz bayt tüm logu okunamaz yapmamalı."""
    p = _to_text(bin_logs["normal_hover"], tmp_path / "x.log")
    clean = load_log(p, use_cache=False)
    data = bytearray(p.read_bytes())
    for i, garbage in enumerate((b"\x80\xff\x00", b"\nATT, abc, 1", b"\nFMT, x, y, ?, ?, ?\n", b", ,,\n")):
        at = len(data) * (i + 3) // 8
        data[at : at + 5] = garbage
    p.write_bytes(bytes(data[:-7]))  # sonu da yarım
    log = load_log(p, use_cache=False)
    assert log.attitude is not None and clean.attitude is not None
    assert len(clean.attitude) - 10 <= len(log.attitude) <= len(clean.attitude)
    assert log.meta["bad_bytes"] > 0
    assert log.vehicle_type == "copter" and len(log.params) == len(clean.params)


def test_old_text_log_without_time_and_mode_number(tmp_path: Path) -> None:
    """Eski metin loglarında MODE satırı yalnızca mod adını içerir ve zaman damgası yoktur."""
    lines = [
        "FMT, 128, 89, FMT, BBnNZ, Type,Length,Name,Format,Columns",
        "FMT, 1, 19, ATT, IccccCCCC, TimeMS,DesRoll,Roll,DesPitch,Pitch,DesYaw,Yaw,ErrRP,ErrYaw",
        "FMT, 3, 6, MODE, Mh, Mode,ThrCrs",
        "FMT, 9, 67, MSG, Z, Message",
        "MSG, ArduCopter V3.1.5 (3c57e771)",
    ]
    att = [f"ATT, {1000 + i * 100}, 0.0, 1.0, 0.0, 1.0, 90.0, 90.0, 0.1, 0.1" for i in range(100)]
    lines += [*att[:40], "MODE, AltHold, 450", *att[40:70], "MODE, Loiter, 450", *att[70:]]
    p = tmp_path / "old.log"
    p.write_text("\r\n".join(lines) + "\r\n", encoding="ascii")
    log = load_log(p, use_cache=False)
    modes = [(e["mode"], e["mode_num"], round(e["t"], 1)) for e in log.events if e["type"] == "mode"]
    assert modes == [("ALT_HOLD", 2, 3.9), ("LOITER", 5, 6.9)]


# ---------------------------------------------------------------------- bozuk zaman damgaları
def _bin_record_offsets(path: Path, name: str) -> np.ndarray:
    log = read_dataflash(path)
    return log.offsets[log.formats[name].type_id]


@pytest.mark.parametrize(
    ("message", "column"),
    [("PARM", "Name"), ("PARM", "Value"), ("MSG", "Message"), ("EV", "Id"), ("ERR", "Subsys"), ("ERR", "ECode"),
     ("GPS", "Lat"), ("GPS", "Lng"), ("MODE", "ModeNum"), ("BAT", "Volt"), ("ATT", "Roll"), ("ATT", "DesPitch")],
)  # fmt: skip
def test_damaged_field_name_does_not_lose_the_log(
    message: str, column: str, bin_logs: dict[str, Path], tmp_path: Path
) -> None:
    """Alan adı tek baytla bozulmuş mesajın verisi atlanır, logun geri kalanı analiz edilir."""
    from fla.pipeline import analyze_flight

    data = bytearray(bin_logs["gps_loss"].read_bytes())
    at = data.index(b"\xa3\x95\x80")
    while (
        data[at + 5 : at + 9].rstrip(b"\0") != message.encode()
    ):  # FMT: tür, uzunluk, ad[4], biçim[16], alanlar[64]
        at = data.index(b"\xa3\x95\x80", at + 3)
    names = bytes(data[at + 25 : at + 89]).rstrip(b"\0").decode().split(",")
    data[at + 25 + sum(len(n) + 1 for n in names[: names.index(column)])] = ord("@")
    p = tmp_path / "bozuk.bin"
    p.write_bytes(bytes(data))
    log = load_log(p, use_cache=False)
    assert log.duration_s > 40 and log.imu is not None
    result = analyze_flight(log)
    assert result.analyzers_run and result.summary["airborne_s"] > 20
    assert not [why for why in result.analyzers_skipped.values() if why.startswith("hata")]


def _ulg_data_offsets(path: Path, topic: str) -> list[int]:
    """ULog'da ``topic`` veri mesajlarının zaman damgası (uint64) konumları."""
    import struct

    data = path.read_bytes()
    pos, ids, out = 16, set(), []
    while pos + 3 <= len(data):
        size, typ = struct.unpack_from("<HB", data, pos)
        body = pos + 3
        if typ == ord("A") and data[body + 3 : body + size].decode() == topic:
            ids.add(struct.unpack_from("<H", data, body + 1)[0])
        elif typ == ord("D") and struct.unpack_from("<H", data, body)[0] in ids:
            out.append(body + 2)
        pos = body + size
    return out


@pytest.mark.parametrize("which", ["ilk", "orta", "son"])
@pytest.mark.parametrize("fmt", ["bin", "ulg"])
def test_one_corrupt_timestamp_does_not_stretch_the_log(
    fmt: str, which: str, bin_logs: dict[str, Path], ulg_logs: dict[str, Path], tmp_path: Path
) -> None:
    """Kayıtlarda sağlama toplamı yoktur: tek bozuk bayt log süresini binlerce yıla çıkarmamalı."""
    src = (bin_logs if fmt == "bin" else ulg_logs)["normal_hover"]
    clean = load_log(src, use_cache=False)
    offs = (
        [int(o) + 3 for o in _bin_record_offsets(src, "ATT")]
        if fmt == "bin"
        else _ulg_data_offsets(src, "vehicle_attitude")
    )
    at = offs[{"ilk": 0, "orta": len(offs) // 2, "son": -1}[which]]
    data = bytearray(src.read_bytes())
    data[at + 6] ^= 0x40  # zaman damgası (µs, uint64) ≈ +571 yıl
    p = tmp_path / f"t.{fmt}"
    p.write_bytes(bytes(data))
    log = load_log(p, use_cache=False)
    assert log.duration_s == pytest.approx(clean.duration_s, abs=0.5)
    assert log.attitude is not None and clean.attitude is not None
    assert len(clean.attitude) - 1 <= len(log.attitude) <= len(clean.attitude)
    np.testing.assert_allclose(log.armed_intervals(), clean.armed_intervals(), atol=0.5)


def test_long_pauses_in_log_are_kept(tmp_path: Path) -> None:
    """Disarm'lıyken kayıt durabilir (LOG_DISARMED=0): saatlerce boşluk ve seyrek kayıtlar bozulma değildir."""
    w = standard_writer(["MSG", "ATT", "PARM"])
    w.add_record("MSG", TimeUS=0, Message="ArduCopter V4.6.2 (abcdef12)")
    flight = np.concatenate([np.arange(100) * 0.1, 7200 + np.arange(100) * 0.1])
    w.add_records("ATT", {"TimeUS": (flight * 1e6).astype(np.int64), "Roll": 1.0})
    sparse = 20 + 30.0 * np.arange(20)
    w.add_records("PARM", {"TimeUS": (sparse * 1e6).astype(np.int64), "Name": "X", "Value": np.arange(20.0)})
    w.add_record("PARM", TimeUS=int(7300e6), Name="X", Value=99.0)
    log = read_dataflash(w.write(tmp_path / "gap.bin"))
    assert len(log.get("ATT")) == 200 and len(log.get("PARM")) == 21  # type: ignore[arg-type]


def _ulg_with_gps(path: Path, info: dict[str, str | int]) -> Path:
    """İrtifa alanı olmayan, aynı zamanda iki kez yazılmış bir GPS kaydı içeren küçük ULog."""
    from fla.sim.ulog_writer import ULogWriter

    w = ULogWriter()
    for k, v in info.items():
        w.add_info(k, v)
    w.add_format("vehicle_gps_position", [("uint64_t", "timestamp"), ("uint64_t", "time_utc_usec"),
                                          ("int32_t", "lat"), ("int32_t", "lon"), ("uint8_t", "fix_type")])  # fmt: skip
    utc = np.array([10, 20, 20, 30, 40]) * 1_000_000 + 1_700_000_000_000_000
    w.add_data("vehicle_gps_position", {"timestamp": np.array([1, 2, 2, 3, 4]) * 1_000_000, "time_utc_usec": utc,
                                        "lat": 410000000, "lon": 290000000, "fix_type": 3})  # fmt: skip
    return w.write(path)


def test_px4_gps_time_stays_on_its_row(tmp_path: Path) -> None:
    log = load_log(_ulg_with_gps(tmp_path / "g.ulg", {}), use_cache=False)
    assert log.gps is not None and "alt" not in log.gps
    assert np.diff(log.gps["gps_ms"]).tolist() == [10_000.0, 10_000.0, 10_000.0]
    assert log.start_time_utc == pd.Timestamp(1_700_000_009, unit="s", tz="UTC")


def test_px4_impossible_gps_clock_is_ignored(tmp_path: Path) -> None:
    """Bozuk GPS saati (ör. 580 bin yıl sonrası) logun okunmasını engellememeli; ilk geçerli saat kullanılır."""
    src = _ulg_with_gps(tmp_path / "g.ulg", {})
    data = bytearray(src.read_bytes())
    rows = _ulg_data_offsets(src, "vehicle_gps_position")
    for at in rows[:3]:  # zaman damgasından sonraki alan: time_utc_usec
        data[at + 8 : at + 16] = (18_384_607_094_509_551_616).to_bytes(8, "little")
    p = tmp_path / "saat.ulg"
    p.write_bytes(bytes(data))
    log = load_log(p, use_cache=False)
    assert log.gps is not None and log.gps["gps_week"].isna().tolist() == [True, True, False, False]
    assert log.start_time_utc == pd.Timestamp(1_700_000_027, unit="s", tz="UTC")


@pytest.mark.parametrize(
    ("info", "want"),
    [
        ({"ver_sw": "abcdef1234567", "ver_sw_release": 0x010E03FF}, "PX4 v1.14.3 (abcdef12)"),
        ({"ver_sw": "abcdef1234567", "ver_sw_release": 0x01100000}, "PX4 abcdef12"),  # geliştirme sürümü
        ({"ver_sw": "v1.15.2"}, "PX4 v1.15.2"),
        ({}, None),
    ],
)
def test_px4_firmware_version_text(tmp_path: Path, info: dict[str, str | int], want: str | None) -> None:
    assert load_log(_ulg_with_gps(tmp_path / "v.ulg", info), use_cache=False).firmware_version == want


# ---------------------------------------------------------------------- kod tabloları (kaynak: ArduPilot AP_Logger.h)
def _event_log(tmp_path: Path, banner: str, **records: list[tuple[int, int]]) -> FlightLog:
    w = standard_writer(["MSG", "MODE", "EV", "ERR"])
    w.add_record("MSG", TimeUS=0, Message=banner)
    for i, (num, rsn) in enumerate(records.get("mode", [])):
        w.add_record("MODE", TimeUS=int((1 + i) * 1e6), Mode=num, ModeNum=num, Rsn=rsn)
    for i, (eid, _) in enumerate(records.get("ev", [])):
        w.add_record("EV", TimeUS=int((1 + i) * 1e6), Id=eid)
    for i, (sub, code) in enumerate(records.get("err", [])):
        w.add_record("ERR", TimeUS=int((1 + i) * 1e6), Subsys=sub, ECode=code)
    return load_log(w.write(tmp_path / "ev.bin"), use_cache=False)


def test_submarine_modes_and_events(tmp_path: Path) -> None:
    log = _event_log(
        tmp_path,
        "ArduSub V4.5.0 (abcdef12)",
        mode=[(19, 1), (9, 3), (21, 1)],
        ev=[(163, 0), (166, 0)],
        err=[(10, 16)],
    )
    assert log.vehicle_type == "sub"
    assert [e["mode"] for e in log.events if e["type"] == "mode"] == ["MANUAL", "SURFACE", "SURFTRAK"]
    assert [e["name"] for e in log.events if e["type"] == "event"] == ["SURFACED", "NOT_BOTTOMED"]
    assert [e["text"] for e in log.events if e["type"] == "error"] == ["POSHOLD moduna geçilemedi"]


def test_event_names(tmp_path: Path) -> None:
    ids = [26, 35, 46, 53, 74, 75, 82, 86, 90]
    log = _event_log(tmp_path, "ArduCopter V4.6.2 (abcdef12)", ev=[(i, 0) for i in ids])
    assert [e["name"] for e in log.events if e["type"] == "event"] == [
        "SET_SIMPLE_ON", "AUTOTUNE_REACHED_LIMIT", "GRIPPER_GRAB", "LANDING_GEAR_RETRACTED", "STANDBY_ENABLE",
        "STANDBY_DISABLE", "FENCE_POLYGON_ENABLE", "EK3_SOURCES_SET_TO_SECONDARY", "AIRSPEED_PRIMARY_CHANGED",
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("banner", "subsys", "code", "text"),
    [
        ("ArduPlane V4.5.7", 10, 11, "RTL moduna geçilemedi"),  # Copter'de 11 = DRIFT
        ("ArduRover V4.5.7", 10, 4, "HOLD moduna geçilemedi"),
        ("ArduCopter V4.5.7", 3, 4, "pusula: sağlıksız"),
        ("ArduCopter V4.5.7", 3, 1, "pusula: başlatılamadı"),
        ("ArduCopter V4.5.7", 13, 2, "Takla (flip) iptal edildi"),
        ("ArduCopter V4.5.7", 15, 2, "Paraşüt açılmadı: irtifa çok düşük"),
        ("ArduCopter V4.5.7", 18, 2, "Barometre sıçraması (glitch) algılandı"),
        ("ArduCopter V4.5.7", 21, 2, "Arazi verisi eksik"),
        ("ArduCopter V4.5.7", 22, 5, "Hedef nokta sanal çitin dışında"),
    ],
)
def test_error_texts(tmp_path: Path, banner: str, subsys: int, code: int, text: str) -> None:
    log = _event_log(tmp_path, banner, err=[(subsys, code)])
    assert [e["text"] for e in log.events if e["type"] == "error"] == [text]


def test_newer_mode_names() -> None:
    from fla.tables import MODE_REASONS, MODES_BY_VEHICLE, PX4_NAV_STATES

    assert MODES_BY_VEHICLE["plane"][26] == "AUTOLAND"
    assert (PX4_NAV_STATES[8], PX4_NAV_STATES[23], PX4_NAV_STATES[30]) == (
        "ALTITUDE_CRUISE",
        "EXTERNAL1",
        "EXTERNAL8",
    )
    assert set(range(56)) == set(MODE_REASONS)


def test_mission_items_keep_command_parameters(tmp_path: Path) -> None:
    w = standard_writer(["MSG", "CMD"])
    w.add_record("MSG", TimeUS=0, Message="ArduCopter V4.6.2 (abcdef12)")
    w.add_record("CMD", TimeUS=1_000_000, CTot=2, CNum=1, CId=177, Prm1=1.0, Prm2=5.0, Prm3=0.0, Prm4=0.0,
                 Lat=41.0, Lng=29.0, Alt=20.0, Frame=3)  # fmt: skip
    (cmd,) = load_log(w.write(tmp_path / "c.bin"), use_cache=False).commands
    assert cmd["params"] == [1.0, 5.0, 0.0, 0.0] and cmd["frame"] == 3


def test_px4_mission_change_is_seen_by_mission_id(tmp_path: Path) -> None:
    """PX4 ≥ 1.15: sayaç yerine mission_id; nokta sayısı aynı kalsa da görev değişebilir."""
    from fla.sim.ulog_writer import ULogWriter

    w = ULogWriter()
    w.add_format("mission", [("uint64_t", "timestamp"), ("uint32_t", "mission_id"), ("int32_t", "current_seq"),
                             ("uint16_t", "count"), ("uint8_t", "mission_dataman_id")])  # fmt: skip
    w.add_data("mission", {"timestamp": np.array([1, 20, 40]) * 1_000_000, "mission_id": np.array([7, 7, 9]),
                           "current_seq": np.array([0, 1, 1]), "count": 5, "mission_dataman_id": 0})  # fmt: skip
    cmds = load_log(w.write(tmp_path / "m.ulg"), use_cache=False).commands
    assert [(c["t"], c["total"]) for c in cmds] == [(1.0, 5), (40.0, 5)]
    assert cmds[0]["params"] != cmds[1]["params"]


def test_tricopter_motor_outputs_without_servo_functions() -> None:
    """Trikopterde motorlar 1, 2 ve 4. çıkıştadır; 3. çıkış boştur (yaw servosu 7. çıkışta)."""
    from fla.parsers.ardupilot import _motor_channels

    rcou = pd.DataFrame({f"C{k}": np.linspace(1100, 1900, 50) for k in range(1, 9)})
    assert _motor_channels({"FRAME_CLASS": 7.0}, rcou) == [(1, 1), (2, 2), (4, 4)]
    assert _motor_channels({"FRAME_CLASS": 1.0}, rcou) == [(1, 1), (2, 2), (3, 3), (4, 4)]


# ---------------------------------------------------------------------- hedef tutum ve motor kaynakları
def _px4_file(path: Path, params: dict[str, float], topics: dict[str, dict[str, tuple[str, Any]]]) -> Path:
    """``topics``: konu → {alan: (tip, değerler)}; ``timestamp`` saniye cinsinden verilir."""
    from fla.sim.ulog_writer import ULogWriter

    w = ULogWriter()
    for k, v in params.items():
        w.add_param(k, v)
    for name, fields in topics.items():
        w.add_format(name, [(typ, f) for f, (typ, _) in fields.items()])
        data = {f: v for f, (_, v) in fields.items()}
        data["timestamp"] = (np.asarray(data["timestamp"]) * 1e6).astype(np.int64)
        w.add_data(name, data)
    return w.write(path)


def _quat_rows(n: int, roll: float, pitch: float, yaw: float) -> np.ndarray:
    from fla.sim.ulog_writer import _quat

    return _quat(np.full(n, roll), np.full(n, pitch), np.full(n, yaw))


@pytest.mark.parametrize(
    ("target", "want"),
    [
        ((0.0, -20.0, 90.0), (20.0, 0.0)),  # hedef yön doğu, burun kuzeyde: doğuya eğim = sağa yatış
        ((0.0, -20.0, 180.0), (0.0, 20.0)),
        ((12.0, -7.0, 0.0), (12.0, -7.0)),  # yönler aynıysa hedef değişmez
    ],
)
def test_tilt_target_is_expressed_in_the_vehicle_heading(
    tmp_path: Path, target: tuple[float, float, float], want: tuple[float, float]
) -> None:
    """Yaw hedeften geriden gelirken aynı eğim, araca göre farklı roll/pitch demektir (görev dönüşleri)."""
    t = np.arange(0, 5, 0.05)
    n = len(t)
    ulg = _px4_file(tmp_path / "y.ulg", {"MAV_TYPE": 2}, {
        "vehicle_attitude": {"timestamp": ("uint64_t", t), "q": ("float[4]", _quat_rows(n, *want, 0.0))},
        "vehicle_attitude_setpoint": {"timestamp": ("uint64_t", t), "q_d": ("float[4]", _quat_rows(n, *target))},
    })  # fmt: skip
    w = standard_writer(["MSG", "ATT"])
    w.add_record("MSG", TimeUS=0, Message="ArduCopter V4.5.7 (abcdef12)")
    for x in t:
        w.add_record("ATT", TimeUS=int(x * 1e6), Roll=want[0], Pitch=want[1], Yaw=0.0,
                     DesRoll=target[0], DesPitch=target[1], DesYaw=target[2])  # fmt: skip
    for path in (ulg, w.write(tmp_path / "y.bin")):
        att = load_log(path, use_cache=False).attitude
        assert att is not None
        assert np.allclose(att[["des_roll", "des_pitch"]], att[["roll", "pitch"]], atol=0.05), path.suffix
        assert np.allclose(np.cos(np.radians(att["des_yaw"] - target[2])), 1.0, atol=1e-5)


def test_plane_tilt_target_is_kept_as_logged(tmp_path: Path) -> None:
    """ArduPlane'de DesYaw yer tutucudur (hep 0): hedefe yön düzeltmesi uygulanmaz."""
    w = standard_writer(["MSG", "ATT"])
    w.add_record("MSG", TimeUS=0, Message="ArduPlane V4.5.7 (abcdef12)")
    for k in range(50):
        w.add_record("ATT", TimeUS=k * 100_000, Roll=30.0, Pitch=2.0, Yaw=90.0, DesRoll=30.0, DesPitch=2.0,
                     DesYaw=0.0)  # fmt: skip
    att = load_log(w.write(tmp_path / "p.bin"), use_cache=False).attitude
    assert att is not None and np.allclose(att["des_roll"], 30.0) and np.allclose(att["des_pitch"], 2.0)


def test_px4_motor_commands_come_from_actuator_motors(tmp_path: Path) -> None:
    """PX4 ≥ 1.13: çıkış birimi (PWM, DShot, CAN) ve çıkış sırası ne olursa olsun motor komutu 0-1'dir."""
    t = np.arange(0, 20, 0.02)
    ctl = np.full((len(t), 12), np.nan)
    ctl[:, :4] = [0.5, 0.4, 0.6, 0.5]
    dshot = np.zeros((len(t), 16))
    dshot[:, :4] = 109 + ctl[:, [2, 0, 1, 3]] * 1890
    log = load_log(_px4_file(tmp_path / "m.ulg", {"CA_ROTOR_COUNT": 4, "MAV_TYPE": 2}, {
        "actuator_motors": {"timestamp": ("uint64_t", t), "control": ("float[12]", ctl)},
        "actuator_outputs": {"timestamp": ("uint64_t", t), "noutputs": ("uint32_t", 4),
                             "output": ("float[16]", dshot)},
    }), use_cache=False)  # fmt: skip
    assert log.motors is not None and list(log.motors.columns) == ["m1", "m2", "m3", "m4"]
    lo, hi = log.motor_pwm_range
    assert ((log.motors.median() - lo) / (hi - lo)).round(3).tolist() == [0.5, 0.4, 0.6, 0.5]


@pytest.mark.parametrize(
    ("params", "motors", "pwm_range"),
    [
        ({"MAV_TYPE": 2, "PWM_MIN": 1075, "PWM_MAX": 1950}, 4, (1000.0, 1950.0)),
        ({"MAV_TYPE": 13, "PWM_MAIN_MIN": 1100, "PWM_MAIN_MAX": 1900}, 6, (1000.0, 1900.0)),
        (
            {"MAV_TYPE": 2, "PWM_MAX": 1950, "PWM_MAIN_MAX1": -1},
            4,
            (1000.0, 1950.0),
        ),  # -1: ortak sınırı kullan
        ({"MAV_TYPE": 2, "DSHOT_CONFIG": 600}, 4, (0.0, 2000.0)),
    ],
)
def test_px4_motor_count_and_range_without_control_allocation(
    tmp_path: Path, params: dict[str, float], motors: int, pwm_range: tuple[float, float]
) -> None:
    """Eski PX4: sabit duran yardımcı çıkışlar (1500 µs) motor değildir; sayı MAV_TYPE'tan bilinir."""
    t = np.arange(0, 20, 0.05)
    out = np.zeros((len(t), 16))
    scale = 1.0 if "DSHOT_CONFIG" not in params else 0.7
    out[:, :6] = np.where(t < 2, 900.0, 1500.0)[:, None]
    out[:, :4] += np.where(t < 2, 0.0, 40.0 * np.sin(t))[:, None]
    log = load_log(_px4_file(tmp_path / "o.ulg", params, {
        "actuator_outputs": {"timestamp": ("uint64_t", t), "noutputs": ("uint32_t", 6),
                             "output": ("float[16]", out * scale)},
    }), use_cache=False)  # fmt: skip
    assert log.motors is not None and log.motors.shape[1] == motors
    assert log.motor_pwm_range == pwm_range


@pytest.mark.parametrize(
    ("level", "text", "kinds"),
    [
        (3, "[commander] DANGEROUS BATTERY LEVEL, LANDING ADVISED!", ["failsafe"]),
        (3, "[commander] CRITICAL BATTERY, RETURNING TO LAND", ["failsafe"]),
        (4, "[commander] LOW BATTERY, RETURN TO LAND ADVISED", ["failsafe"]),
        (
            3,
            "[health_and_arming_checks] Preflight Fail: low battery",
            [],
        ),  # arm edilmedi: ne arıza ne failsafe
        (3, "[vehicle_magnetometer] MAG #0 failed:  TIMEOUT!", ["error"]),
        (6, "[dds] created battery_status writer, flow control on", []),
    ],
)
def test_px4_message_becomes_at_most_one_event(
    tmp_path: Path, level: int, text: str, kinds: list[str]
) -> None:
    from fla.sim.ulog_writer import ULogWriter

    w = ULogWriter()
    w.add_format("vehicle_attitude", [("uint64_t", "timestamp"), ("float[4]", "q")])
    t = np.arange(1, 10) * 1_000_000
    w.add_data("vehicle_attitude", {"timestamp": t, "q": _quat_rows(len(t), 0.0, 0.0, 0.0)})
    w.add_logging(5_000_000, level, text)
    log = load_log(w.write(tmp_path / "m.ulg"), use_cache=False)
    assert [e["type"] for e in log.events] == kinds and [m["text"] for m in log.messages] == [text]


# ---------------------------------------------------------------------- PX4 mod değişikliğinin kaynağı
_VCMD_FORMAT = [("uint64_t", "timestamp"), ("float", "param1"), ("float", "param2"), ("uint32_t", "command"),
                ("uint8_t", "source_system"), ("uint16_t", "source_component"), ("bool", "from_external")]  # fmt: skip


def _px4_return_to_launch(path: Path, commands: list[tuple[float, int, int, int, bool]] | None) -> FlightLog:
    """40. sn'de görevden RTL'e geçen araç. ``commands``: (t, komut, sistem, bileşen, dıştan mı); None: konu izlenmiyor."""
    from fla.sim.ulog_writer import ULogWriter

    t = np.arange(0, 80, 0.5)
    ts = (t * 1e6).astype(np.int64) + 1_000_000
    w = ULogWriter()
    w.add_param("RC_MAP_FLTMODE", 5.0)
    w.add_param("MAV_SYS_ID", 1.0)
    w.add_format("vehicle_status", [("uint64_t", "timestamp"), ("uint8_t", "arming_state"),
                                    ("uint8_t", "nav_state"), ("bool", "failsafe")])  # fmt: skip
    w.add_data("vehicle_status", {"timestamp": ts, "arming_state": 2, "nav_state": np.where(t < 40, 3, 5),
                                  "failsafe": False})  # fmt: skip
    w.add_format("input_rc", [("uint64_t", "timestamp"), ("uint16_t[18]", "values")])
    w.add_data("input_rc", {"timestamp": ts, "values": np.full((len(t), 18), 1500)})
    if commands is not None:
        w.add_format("vehicle_command", _VCMD_FORMAT)
    for tc, cmd, sysid, comp, external in commands or []:
        w.add_data("vehicle_command", {"timestamp": np.array([int(tc * 1e6) + 1_000_000]), "command": cmd,
                                       "source_system": sysid, "source_component": comp,
                                       "from_external": external})  # fmt: skip
    return load_log(w.write(path), use_cache=False)


@pytest.mark.parametrize(
    ("commands", "reason", "reported"),
    [
        ([(39.9, 20, 1, 1, False)], "MISSION_CMD", False),  # görevin son adımı: "eve dön"
        ([(39.8, 20, 255, 190, True)], "GCS_COMMAND", True),
        ([(39.9, 512, 255, 190, True)], "NOT_COMMANDED", False),  # mod değiştirmeyen istek
        ([(20.0, 176, 255, 190, True)], "NOT_COMMANDED", False),  # komut var ama 20 sn önce
        ([], "NOT_COMMANDED", False),  # komutlar kaydediliyor, hiç komut yok
        (None, None, True),  # eski kayıt: kaynağı bilinmiyor, kumanda da oynamamış
    ],
)
def test_px4_mode_change_source_comes_from_the_command_log(
    tmp_path: Path,
    commands: list[tuple[float, int, int, int, bool]] | None,
    reason: str | None,
    reported: bool,
) -> None:
    from fla.analyzers import discover
    from fla.config import load_config

    log = _px4_return_to_launch(tmp_path / "rtl.ulg", commands)
    change = [e for e in log.events if e["type"] == "mode"][-1]
    assert (change["mode"], change["reason_name"]) == ("AUTO_RTL", reason)
    found = [
        f for f in discover()["mode_changes"]().analyze(log, load_config()) if f.code == "SEC_MODE_NO_RC"
    ]
    assert bool(found) is reported
    if reason == "GCS_COMMAND":
        assert "sistem 255, bileşen 190" in found[0].description
        assert [(c["source"], c["id"], c["src_sys"], c["src_comp"]) for c in log.commands] == [
            ("MAVC", 20, 255, 190)
        ]


def test_px4_failsafe_label_needs_a_failsafe_at_that_moment(tmp_path: Path) -> None:
    """Durum kaydı seyrektir (2 Hz): 4 sn sonraki failsafe, önceki mod değişikliğinin nedeni değildir."""
    t = np.arange(0, 60, 0.5)
    log = load_log(_px4_file(tmp_path / "fs.ulg", {}, {
        "vehicle_status": {"timestamp": ("uint64_t", t), "arming_state": ("uint8_t", 2),
                           "nav_state": ("uint8_t", np.where(t < 26, 3, np.where(t < 30, 2, 5))),
                           "failsafe": ("bool", t >= 30)},
    }), use_cache=False)  # fmt: skip
    assert [(e["mode"], e["failsafe"]) for e in log.events if e["type"] == "mode"] == [
        ("AUTO_MISSION", False), ("POSCTL", False), ("AUTO_RTL", True)]  # fmt: skip


@pytest.mark.parametrize(
    ("text", "advisory"),
    [
        ("LOW BATTERY, RETURN TO LAND ADVISED", True),
        ("DANGEROUS BATTERY LEVEL, LANDING ADVISED!", True),
        ("Low battery level", True),  # PX4'te "düşük" seviye hiçbir ayarda eylem başlatmaz
        ("CRITICAL BATTERY, RETURNING TO LAND", False),
        ("Critical battery level!, executing RTL", False),
        ("DANGEROUSLY LOW BATTERY, SHUT SYSTEM DOWN", False),
    ],
)
def test_px4_battery_message_tells_advice_from_action(tmp_path: Path, text: str, advisory: bool) -> None:
    from fla.sim.ulog_writer import ULogWriter

    w = ULogWriter()
    w.add_format("vehicle_attitude", [("uint64_t", "timestamp"), ("float[4]", "q")])
    t = np.arange(1, 10) * 1_000_000
    w.add_data("vehicle_attitude", {"timestamp": t, "q": _quat_rows(len(t), 0.0, 0.0, 0.0)})
    w.add_logging(5_000_000, 4, f"[commander] {text}")
    log = load_log(w.write(tmp_path / "b.ulg"), use_cache=False)
    assert [e["advisory"] for e in log.events if e["type"] == "failsafe"] == [advisory]


def test_px4_ground_speed_comes_from_velocity_components(tmp_path: Path) -> None:
    """Eski u-blox alıcılarında ``vel_m_s`` dikey hızı da içerir; bazı benzetimlerde ``cog_rad`` ters yöndedir."""
    t = np.arange(1.0, 11.0, 0.2)

    def gps(name: str, **more: float) -> pd.DataFrame:
        # 3B hız 5: yatay 3 + dikey 4
        values = {"lat": 410000000, "lon": 290000000, "fix_type": 3, "vel_m_s": 5.0, "cog_rad": 0.0, **more}
        types = {"lat": "int32_t", "lon": "int32_t", "fix_type": "uint8_t"}
        fields = {k: (types.get(k, "float"), np.full(len(t), v)) for k, v in values.items()}
        path = _px4_file(
            tmp_path / name, {}, {"vehicle_gps_position": {"timestamp": ("uint64_t", t), **fields}}
        )
        table = load_log(path, use_cache=False).gps
        assert table is not None
        return table

    g = gps("yeni.ulg", vel_n_m_s=0.0, vel_e_m_s=-3.0, vel_d_m_s=-4.0)
    assert g["speed"].to_numpy() == pytest.approx(3.0) and g["course"].to_numpy() == pytest.approx(270.0)
    old = gps("eski.ulg")
    assert old["speed"].to_numpy() == pytest.approx(5.0) and old["course"].to_numpy() == pytest.approx(0.0)


def test_px4_unknown_values_are_not_measurements(tmp_path: Path) -> None:
    """PX4 ölçemediği akımı, tüketimi ve kalan kapasiteyi -1, bilinmeyen HDOP'u 0 olarak kaydeder."""
    t = np.arange(1.0, 11.0, 0.2)

    def load(name: str, current: Any, used: Any) -> FlightLog:
        battery = {"voltage_v": 15.0, "current_a": current, "discharged_mah": used, "remaining": -1.0}
        gps = {"lat": 410000000, "lon": 290000000, "fix_type": 3, "hdop": 0.0}
        types = {"lat": "int32_t", "lon": "int32_t", "fix_type": "uint8_t"}
        topics = {
            topic: {
                "timestamp": ("uint64_t", t),
                **{k: (types.get(k, "float"), np.broadcast_to(v, t.shape)) for k, v in fields.items()},
            }
            for topic, fields in (("battery_status", battery), ("vehicle_gps_position", gps))
        }
        return load_log(_px4_file(tmp_path / name, {}, topics), use_cache=False)

    log = load("olcum_yok.ulg", -1.0, 0.0)
    assert log.battery is not None and log.gps is not None
    assert log.battery[["current", "remaining"]].isna().all().all() and "consumed_mah" not in log.battery
    assert log.gps["hdop"].isna().all()
    bat = load("gec_basladi.ulg", np.where(t < 3, -1.0, 12.0), np.linspace(0, 40, len(t))).battery
    assert bat is not None
    assert bat["current"].isna().sum() == (t < 3).sum() and bat["current"].max() == pytest.approx(12.0)
    assert bat["consumed_mah"].max() == pytest.approx(40.0)


def test_infinite_values_are_not_measurements(tmp_path: Path) -> None:
    """Akım kalibrasyonu bozuk güç modülünde PX4 akımı sonsuz yazar; ortalamalar ve JSON bozulmamalı."""
    t = np.arange(1.0, 31.0, 0.2)
    battery = {"voltage_v": np.full(len(t), 15.0), "current_a": np.where(t < 3, 1.0, np.inf)}
    topics = {
        "battery_status": {"timestamp": ("uint64_t", t), **{k: ("float", v) for k, v in battery.items()}}
    }
    log = load_log(_px4_file(tmp_path / "sonsuz.ulg", {}, topics), use_cache=False)
    assert log.battery is not None
    assert log.battery["current"].max() == 1.0 and log.battery["current"].isna().sum() == (t >= 3).sum()


def test_px4_vibration_stays_a_number_when_the_sensor_goes_silent() -> None:
    """Kayan ortalama yuvarlama hatasıyla eksi sonuç verebilir; karekökü titreşimi boş bırakmamalı."""
    from fla.parsers.px4 import _hp_rms

    noise = np.random.default_rng(0).normal(0, 1e4, 4000)
    x = np.concatenate([noise, np.zeros(4000)])
    with np.errstate(invalid="raise"):
        v = _hp_rms(x, 200.0)
    assert np.isfinite(v).all() and v[-1] == pytest.approx(0.0, abs=1e-2)


def test_px4_output_without_values_does_not_warn() -> None:
    import warnings

    from fla.parsers.px4 import _activity

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _activity({"output[0]": np.full(50, np.nan)}, 0) == (0.0, 0.0)
        gaps = np.where(np.arange(50) % 2, np.nan, np.arange(50.0))
        step, std = _activity({"output[0]": gaps}, 0)
    assert step == 2.0 and std > 0


def test_ardupilot_unknown_hdop_is_not_a_measurement(tmp_path: Path) -> None:
    """ArduPilot bilinmeyen HDOP'u 65535 olarak tutar; bu değer GPS mesajının ``c`` alanında -0.01 okunur."""
    w = DataFlashWriter()
    w.add_format("GPS", "QBBcLLf", "TimeUS,Status,NSats,HDop,Lat,Lng,Spd")
    i = np.arange(50)
    w.add_records("GPS", {"TimeUS": (i + 1) * 200_000, "Status": 3, "NSats": 12, "Lat": 41.0, "Lng": 29.0,
                          "HDop": np.where(i < 20, -0.01, 0.8), "Spd": 0.0})  # fmt: skip
    gps = load_log(w.write(tmp_path / "g.bin"), use_cache=False).gps
    assert gps is not None
    assert gps["hdop"].isna().sum() == 20 and gps["hdop"].min() == pytest.approx(0.8)


def test_px4_damaged_version_info(tmp_path: Path) -> None:
    p = _ulg_with_gps(tmp_path / "v.ulg", {"ver_sw": "abcdef1234567", "ver_sw_release": 0x010E03FF})
    data = p.read_bytes()
    for good, bad, want in (
        (b"int64_t ver_sw_release", b"int74_t ver_sw_release", "PX4 abcdef12"),
        (b"char[13] ver_sw", b"chaq[13] ver_sw", "PX4 v1.14.3"),
    ):
        assert data.count(good) == 1
        p.write_bytes(data.replace(good, bad))
        assert load_log(p, use_cache=False).firmware_version == want
