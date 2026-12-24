"""Gerçek ve SITL ArduPilot loglarında (BASiC, ALFA) görülen hataların sentetik karşılıkları."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fla.models import AnalysisResult, FlightLog, Severity
from fla.parsers import load_log
from fla.pipeline import analyze_flight
from fla.sim.dataflash_writer import DataFlashWriter
from fla.sim.scenarios import get_scenario

T0 = 2_000_000


def _bin(path: Path, *, vehicle: str = "ArduCopter V4.5.7", sensors: dict[str, Any] | None = None,
         des_roll: Any = None, modes: list[tuple[float, int]] | None = None, params: list[tuple[float, str, float]] = (),
         cmds: list[tuple[float, int, float]] = (), events: list[tuple[float, int]] = ()) -> Path:  # fmt: skip
    """120 sn uçuş (10. sn kalkış, 110. sn iniş). ``sensors``: mesaj.sütun.örnek → t dizisinin fonksiyonu."""
    rng = np.random.default_rng(0)
    w = DataFlashWriter()
    w.add_format("MSG", "QZ", "TimeUS,Message")
    w.add_format("PARM", "QNf", "TimeUS,Name,Value")
    w.add_format("ARM", "QB", "TimeUS,ArmState")
    w.add_format("MODE", "QMBB", "TimeUS,Mode,ModeNum,Rsn")
    w.add_format("EV", "QB", "TimeUS,Id")
    w.add_format("CMD", "QHHHffffLLfB", "TimeUS,CTot,CNum,CId,Prm1,Prm2,Prm3,Prm4,Lat,Lng,Alt,Frame")
    w.add_format("ATT", "QccccCC", "TimeUS,DesRoll,Roll,DesPitch,Pitch,DesYaw,Yaw")
    w.add_format("BARO", "QBffB", "TimeUS,I,Alt,Press,Health")
    w.add_format("MAG", "QBhhhB", "TimeUS,I,MagX,MagY,MagZ,Health")
    w.add_format("IMU", "QBffffffBB", "TimeUS,I,GyrX,GyrY,GyrZ,AccX,AccY,AccZ,GH,AH")
    w.add_record("MSG", TimeUS=T0, Message=f"{vehicle} (a1b2c3d4)")
    t = np.arange(0, 120, 0.1)
    us = (t * 1e6).astype(np.int64) + T0
    alt = np.clip(np.minimum((t - 10) * 5, (110 - t) * 5), 0, 50)
    roll = 5.0 * np.sin(t / 5)
    w.add_records("ATT", {"TimeUS": us, "Roll": roll, "DesRoll": roll if des_roll is None else des_roll(t),
                          "Pitch": 2.0, "DesPitch": 2.0, "Yaw": 90.0, "DesYaw": 0.0 if "Plane" in vehicle else 90.0})  # fmt: skip
    s = sensors or {}

    def health(key: str) -> Any:
        return s[key](t).astype(np.uint8) if key in s else np.ones(len(t), np.uint8)

    for i in (0, 1):
        w.add_records("BARO", {"TimeUS": us, "I": i, "Alt": alt + rng.normal(0, 0.1, len(t)), "Press": 1e5,
                               "Health": health(f"BARO.Health.{i}")})  # fmt: skip
        w.add_records("MAG", {"TimeUS": us, "I": i, "MagX": 200, "MagY": 50, "MagZ": -400,
                              "Health": health(f"MAG.Health.{i}")})  # fmt: skip
        acc = rng.normal(0, 0.2, len(t))
        if f"IMU.frozen.{i}" in s:
            acc = np.where(s[f"IMU.frozen.{i}"](t), 0.37, acc)
        gyr = np.where(acc == 0.37, 0.01, rng.normal(0, 0.02, len(t)))
        w.add_records("IMU", {"TimeUS": us, "I": i, "GyrX": gyr, "AccX": acc, "AccZ": np.where(acc == 0.37, -9.8, acc - 9.8),
                              "GH": health(f"IMU.GH.{i}"), "AH": health(f"IMU.AH.{i}")})  # fmt: skip
    for tm, name, value in params:
        w.add_record("PARM", TimeUS=int(tm * 1e6) + T0, Name=name, Value=value)
    for tm, num in modes or [(0, 5)]:
        w.add_record("MODE", TimeUS=int(tm * 1e6) + T0, Mode=num, ModeNum=num, Rsn=1)
    for tm, eid in events:
        w.add_record("EV", TimeUS=int(tm * 1e6) + T0, Id=eid)
    for tm, num, lat in cmds:
        w.add_record("CMD", TimeUS=int(tm * 1e6) + T0, CTot=4, CNum=num, CId=16, Lat=lat, Lng=8.0, Alt=30.0)
    w.add_record("ARM", TimeUS=int(9e6) + T0, ArmState=1)
    w.add_record("ARM", TimeUS=int(115e6) + T0, ArmState=0)
    return w.write(path)


def _run(path: Path) -> tuple[FlightLog, AnalysisResult]:
    log = load_log(path, use_cache=False)
    return log, analyze_flight(log)


def _find(res: AnalysisResult, code: str) -> Any:
    return next((f for f in res.findings if f.code == code), None)


# ---------------------------------------------------------------- otopilotun sensör sağlık bayrakları
@pytest.mark.parametrize(
    ("key", "code", "severity"),
    [
        ("BARO.Health.0", "SENSOR_BARO_FAIL", Severity.WARNING),  # yedek barometre sağlam
        ("MAG.Health.1", "SENSOR_MAG_FAIL", Severity.WARNING),
        ("IMU.AH.0", "SENSOR_ACCEL_FAIL", Severity.CRITICAL),
        ("IMU.GH.1", "SENSOR_GYRO_FAIL", Severity.CRITICAL),
    ],
)
def test_sensor_health_flag_is_reported(tmp_path: Path, key: str, code: str, severity: Severity) -> None:
    _, res = _run(_bin(tmp_path / "s.bin", sensors={key: lambda t: ~((t > 60) & (t < 80))}))
    f = _find(res, code)
    assert f is not None and f.severity is severity
    assert f.t_start == pytest.approx(60, abs=0.5) and f.t_end == pytest.approx(80, abs=0.5)
    assert {x.code for x in res.findings if x.code.startswith("SENSOR_")} == {code}


def test_losing_every_barometer_is_critical(tmp_path: Path) -> None:
    dead = {f"BARO.Health.{i}": lambda t: t < 60 for i in (0, 1)}
    _, res = _run(_bin(tmp_path / "s.bin", sensors=dead))
    assert _find(res, "SENSOR_BARO_FAIL").severity is Severity.CRITICAL


def test_frozen_imu_is_reported_even_if_marked_healthy(tmp_path: Path) -> None:
    _, res = _run(_bin(tmp_path / "s.bin", sensors={"IMU.frozen.0": lambda t: (t > 50) & (t < 70)}))
    f = _find(res, "SENSOR_ACCEL_FAIL")
    assert f is not None and f.t_start == pytest.approx(50, abs=0.5)


def test_sensor_problem_outside_the_flight_is_ignored(tmp_path: Path) -> None:
    never = {"MAG.Health.1": lambda t: np.zeros_like(t, bool)}  # hiç çalışmayan (kapalı) pusula
    ground = {
        "BARO.Health.0": lambda t: t > 5,
        "IMU.AH.0": lambda t: ~((t > 60) & (t < 60.25)),
    }  # yerde / anlık
    _, res = _run(_bin(tmp_path / "s.bin", sensors=never | ground))
    assert not [f.code for f in res.findings if f.code.startswith("SENSOR_")]


def test_sensor_faults_survive_the_cache(tmp_path: Path) -> None:
    p = _bin(tmp_path / "s.bin", sensors={"BARO.Health.0": lambda t: t < 60})
    load_log(p)
    log = load_log(p)
    assert log.meta["from_cache"] and _find(analyze_flight(log), "SENSOR_BARO_FAIL") is not None


# ---------------------------------------------------------------- güvenlik yanlış alarmları
def test_autopilot_counters_are_not_parameter_changes(tmp_path: Path) -> None:
    own = [
        (0, "STAT_FLTTIME", 10),
        (40, "STAT_FLTTIME", 40),
        (0, "STAT_RUNTIME", 1),
        (40, "STAT_RUNTIME", 31),
    ]
    log, res = _run(_bin(tmp_path / "a.bin", params=own))
    assert _find(res, "SEC_PARAM_CHANGE_INFLIGHT") is None
    assert len(log.param_changes) == 2  # veri kaybolmaz; `fla params` yine gösterir
    user = [*own, (0, "ATC_RAT_RLL_P", 0.1), (50, "ATC_RAT_RLL_P", 0.2)]
    _, res = _run(_bin(tmp_path / "b.bin", params=user))
    f = _find(res, "SEC_PARAM_CHANGE_INFLIGHT")
    assert f.metrics["param_changes"] == 1 and "STAT_" not in f.description


def test_running_a_mission_is_not_changing_it(tmp_path: Path) -> None:
    upload = [(0.0, i, 47.0 + i / 1000) for i in range(4)]
    executed = [
        (20.0 + 10 * i, i, 47.0 + i / 1000) for i in range(1, 4)
    ]  # otopilot yürüttüğü komutu yeniden yazar
    _, res = _run(_bin(tmp_path / "a.bin", cmds=upload + executed))
    assert _find(res, "SEC_MISSION_CHANGED") is None
    _, res = _run(_bin(tmp_path / "b.bin", cmds=[*upload, *executed, (60.0, 2, 47.05)]))
    f = _find(res, "SEC_MISSION_CHANGED")
    assert f.metrics["mission_items_changed"] == 1 and f.t_start == pytest.approx(60, abs=0.1)


# ---------------------------------------------------------------- sabit kanat
def test_plane_heading_has_no_yaw_target(tmp_path: Path) -> None:
    _, res = _run(_bin(tmp_path / "p.bin", vehicle="ArduPlane V4.5.7", modes=[(0, 5)]))
    assert _find(res, "ATT_YAW_TRACKING") is None


@pytest.mark.parametrize(
    ("vehicle", "manual", "auto"), [("ArduPlane V4.5.7", 0, 10), ("ArduCopter V4.5.7", 1, 3)]
)
def test_tracking_is_measured_only_where_the_autopilot_tracks(
    tmp_path: Path, vehicle: str, manual: int, auto: int
) -> None:
    """MANUAL / ACRO'da istenen açı güncellenmez; oradaki fark kontrolcü hatası değildir."""
    stale = lambda t: np.where(t < 60, 5.0 * np.sin(t / 5) + 30.0, 5.0 * np.sin(t / 5))  # noqa: E731
    _, res = _run(_bin(tmp_path / "a.bin", vehicle=vehicle, des_roll=stale, modes=[(0, manual), (61, auto)]))
    assert _find(res, "ATT_TRACKING_ERROR") is None
    _, res = _run(_bin(tmp_path / "b.bin", vehicle=vehicle, des_roll=stale, modes=[(0, auto)]))
    assert _find(res, "ATT_TRACKING_ERROR") is not None


def test_landing_gear_events_have_names(tmp_path: Path) -> None:
    log, _ = _run(_bin(tmp_path / "e.bin", events=[(30, 53), (90, 52)]))
    texts = " ".join(str(e["text"]) for e in log.events)
    assert "iniş takımı" in texts and "olay 5" not in texts


def test_mission_change_scenario_still_detected(tmp_path: Path) -> None:
    _, res = _run(get_scenario("mission_change").write(tmp_path, seed=0))
    assert _find(res, "SEC_MISSION_CHANGED") is not None
