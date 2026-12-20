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


# ---------------------------------------------------------------------- batch sampler (ISBH/ISBD)
def test_batch_sampler_roundtrip(tmp_path: Path) -> None:
    from fla.parsers.ardupilot import _frames_via_pymavlink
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
