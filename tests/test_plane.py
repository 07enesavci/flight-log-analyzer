"""Sabit kanat (ArduPlane) hava hızı ve TECS kontrolleri: parser + analiz uçtan uca."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fla.models import FlightLog
from fla.parsers import load_log
from fla.pipeline import analyze_flight
from fla.sim.dataflash_writer import DataFlashWriter


def _plane_bin(path: Path, *, stall: bool = False, blocked: bool = False, tecs_bad: bool = False,
               thr_sat: bool = False) -> Path:  # fmt: skip
    """120 sn ArduPlane uçuşu: 10. sn kalkış, 100 m seyir, 110. sn iniş."""
    w = DataFlashWriter()
    w.add_format("MSG", "QZ", "TimeUS,Message")
    w.add_format("PARM", "QNf", "TimeUS,Name,Value")
    w.add_format("ARM", "QBIBH", "TimeUS,ArmState,ArmChecks,Forced,Method")
    w.add_format("ATT", "QccccCCCC", "TimeUS,DesRoll,Roll,DesPitch,Pitch,DesYaw,Yaw,ErrRP,ErrYaw")
    w.add_format("BARO", "QBffcf", "TimeUS,I,Alt,Press,Temp,CRt")
    w.add_format("GPS", "QBBIHBcLLeffffB", "TimeUS,I,Status,GMS,GWk,NSats,HDop,Lat,Lng,Alt,Spd,GCrs,VZ,Yaw,U")
    w.add_format("ARSP", "QBffcffBBffB", "TimeUS,I,Airspeed,DiffPress,Temp,RawPress,Offset,U,H,Hp,TR,Pri")
    w.add_format("TECS", "Qfffffffffffffff", "TimeUS,h,dh,hdem,dhdem,spdem,sp,dsp,ith,iph,th,ph,dspdem,w,f,u")
    w.add_record("MSG", TimeUS=1000, Message="ArduPlane V4.5.7 (a1b2c3d4)")
    for name, value in (("ARSPD_FBW_MIN", 12.0), ("ARSPD_FBW_MAX", 25.0)):
        w.add_record("PARM", TimeUS=1000, Name=name, Value=value)
    t = np.arange(0, 120, 0.1)
    us = (t * 1e6).astype(np.int64) + 2_000_000
    alt = np.clip(np.minimum((t - 10) * 5, (110 - t) * 5), 0, 100)
    w.add_records("ATT", {"TimeUS": us, "Roll": 5.0, "Pitch": 2.0, "Yaw": 90.0})
    w.add_records("BARO", {"TimeUS": us, "Alt": alt, "CRt": 0.0})
    gs = np.where(alt > 0, 18.0, 0.0)
    w.add_records("GPS", {"TimeUS": us, "Status": 3, "NSats": 14, "HDop": 0.8, "Lat": 47.0, "Lng": 8.0,
                          "Alt": 400 + alt, "Spd": gs})  # fmt: skip
    asp = np.where(alt > 0, 17.0, 0.0) + 0.3 * np.sin(t)
    if stall:
        asp = np.where((t > 50) & (t < 54), 8.0, asp)  # minimum 12 m/s; 8 < 0.75×12 → kritik
    if blocked:
        asp = np.where((t > 40) & (t < 70), 0.5, asp)
    w.add_records("ARSP", {"TimeUS": us, "Airspeed": asp, "U": 1, "H": 1})
    hdem = np.where(alt > 0, alt, 0.0)
    h = hdem + (12.0 * np.sin(t / 3) if tecs_bad else 1.0 * np.sin(t / 3))
    th = np.where(alt > 0, 100.0 if thr_sat else 55.0, 0.0)
    w.add_records("TECS", {"TimeUS": us, "h": h, "hdem": hdem, "sp": asp, "spdem": np.where(alt > 0, 17.0, 0.0),
                           "th": th})  # fmt: skip
    w.add_record("ARM", TimeUS=int(9e6) + 2_000_000, ArmState=1)
    w.add_record("ARM", TimeUS=int(115e6) + 2_000_000, ArmState=0)
    return w.write(path)


def _codes(p: Path) -> set[str]:
    return {f.code for f in analyze_flight(load_log(p, use_cache=False)).findings}


def test_plane_parser_tables(tmp_path: Path) -> None:
    lg = load_log(_plane_bin(tmp_path / "ok.bin"), use_cache=False)
    assert lg.vehicle_type == "plane"
    assert lg.airspeed is not None and abs(float(lg.airspeed["airspeed"].max()) - 17.3) < 0.1
    assert lg.tecs is not None and {"alt", "alt_dem", "spd", "spd_dem", "thr"} <= set(lg.tecs.columns)
    assert abs(float(lg.tecs["thr"].max()) - 0.55) < 1e-6  # yüzde → 0-1


def test_plane_yaw_target_exists_only_in_vertical_flight(tmp_path: Path) -> None:
    """ArduPlane ileri uçuşta istenen yaw yerine hep 0 yazar; dikey uçuşta (quadplane) gerçek hedefi yazar."""
    from fla.sim.dataflash_writer import standard_writer

    def load(name: str, hover: bool, yaw_error: float) -> FlightLog:
        w = standard_writer(["MSG", "ATT", "BARO", "ARM"])
        w.add_record("MSG", TimeUS=0, Message="ArduPlane V4.6.2 (abcdef12)")
        t = np.arange(0, 60, 0.1)
        us, vertical = (t * 1e6).astype(np.int64), hover & (t < 30)
        w.add_records("ATT", {"TimeUS": us, "Yaw": np.where(vertical, 90.0 - yaw_error, 120.0),
                              "DesYaw": np.where(vertical, 90.0, 0.0)})  # fmt: skip
        w.add_records("BARO", {"TimeUS": us, "Alt": np.where(t > 3, 50.0, 0.0)})
        w.add_record("ARM", TimeUS=1_000_000, ArmState=1)
        return load_log(w.write(tmp_path / name), use_cache=False)

    plane = load("ucak.bin", False, 0.0)
    assert plane.attitude is not None and "des_yaw" not in plane.attitude
    good, bad = load("iyi.bin", True, 0.0), load("kotu.bin", True, 25.0)
    assert good.attitude is not None and good.attitude["des_yaw"].notna().sum() == 300
    found = [
        {f.code for f in analyze_flight(log).findings} & {"ATT_YAW_TRACKING"} for log in (plane, good, bad)
    ]
    assert found == [set(), set(), {"ATT_YAW_TRACKING"}]


def test_healthy_plane_flight(tmp_path: Path) -> None:
    res = analyze_flight(load_log(_plane_bin(tmp_path / "ok.bin"), use_cache=False))
    assert not {f.code for f in res.findings if f.code.startswith("PLANE_")}
    assert "plane" not in res.analyzers_skipped
    assert "motors" in res.analyzers_skipped  # multikopter kontrolü uçakta çalışmaz


def test_plane_stall_risk(tmp_path: Path) -> None:
    f = next(
        f
        for f in analyze_flight(
            load_log(_plane_bin(tmp_path / "s.bin", stall=True), use_cache=False)
        ).findings
        if f.code == "PLANE_AIRSPEED_LOW"
    )
    assert f.severity.value == "critical" and f.metrics["airspeed_min_param"] == 12.0
    assert f.t_start is not None and 49 < f.t_start < 54


def test_plane_blocked_pitot(tmp_path: Path) -> None:
    codes = _codes(_plane_bin(tmp_path / "b.bin", blocked=True))
    assert "PLANE_AIRSPEED_BLOCKED" in codes
    assert "PLANE_AIRSPEED_LOW" not in codes  # tıkalı sensör ayrı raporlanır, stall sayılmaz


def test_plane_tecs_and_throttle(tmp_path: Path) -> None:
    codes = _codes(_plane_bin(tmp_path / "t.bin", tecs_bad=True, thr_sat=True))
    assert {"PLANE_TECS_ALT_ERROR", "PLANE_THROTTLE_SATURATED"} <= codes


def test_plane_plots(tmp_path: Path) -> None:
    from fla.config import load_config
    from fla.report.plots import PLOTS

    lg = load_log(_plane_bin(tmp_path / "ok.bin"), use_cache=False)
    cfg = load_config()
    assert PLOTS["airspeed"](lg, [], cfg) is not None and PLOTS["tecs"](lg, [], cfg) is not None
