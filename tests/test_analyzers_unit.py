"""Analiz modüllerinin sentetik tablolarla birim testleri ve pipeline davranışı."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from fla.analyzers import discover, get_analyzers
from fla.analyzers.base import REGISTRY, BaseAnalyzer
from fla.config import load_config
from fla.models import Finding, FlightLog, Severity
from fla.pipeline import analyze_flight, sort_findings

CFG = load_config()
T = np.arange(0, 100, 0.1)


def _base_log(**tables: Any) -> FlightLog:
    """10-90 sn arası 10 m'de uçan, 5. sn'de arm/95. sn'de disarm olan araç."""
    log = FlightLog("synthetic.bin", "ardupilot", "copter", duration_s=100.0)
    alt = np.clip(np.minimum(T - 10, 90 - T), 0, 10)
    log.ctun = pd.DataFrame({"alt": alt, "thr_out": np.where(alt > 0.5, 0.45, 0.0)}, index=T)
    log.events = [{"t": 5.0, "type": "arm", "text": "arm"}, {"t": 95.0, "type": "disarm", "text": "disarm"}]
    for k, v in tables.items():
        setattr(log, k, v)
    return log


def _run(name: str, log: FlightLog) -> list[Finding]:
    return discover()[name]().analyze(log, CFG)


def _codes(fs: list[Finding]) -> set[str]:
    return {f.code for f in fs}


def test_registry_discovers_all() -> None:
    names = set(discover())
    assert {
        "vibration",
        "battery",
        "motors",
        "gps",
        "compass",
        "attitude",
        "ekf",
        "power",
        "events",
        "gps_spoofing",
        "command_audit",
        "mode_changes",
    } <= names
    assert [a.name for a in get_analyzers(["gps"])] == ["gps"]
    with pytest.raises(KeyError, match="Bilinmeyen analiz"):
        get_analyzers(["yok"])
    assert "gps" not in [a.name for a in get_analyzers(exclude=["gps"])]


def test_vibration_levels() -> None:
    rng = np.random.default_rng(0)
    vib = pd.DataFrame(
        {
            "vibe_x": 10 + rng.normal(0, 1, len(T)),
            "vibe_y": 10 + rng.normal(0, 1, len(T)),
            "vibe_z": np.where((T > 20) & (T < 80), 70.0, 12.0),
            "clip_0": 0,
            "clip_1": 0,
            "clip_2": np.where(T > 50, 40, 0),
        },
        index=T,
    )
    fs = _run("vibration", _base_log(vibration=vib))
    codes = _codes(fs)
    assert {"VIB_HIGH_Z", "VIB_CLIPPING"} <= codes
    z = next(f for f in fs if f.code == "VIB_HIGH_Z")
    assert z.severity is Severity.CRITICAL and 15 < (z.t_start or 0) < 30
    calm = vib.assign(vibe_z=12.0, clip_2=0)
    assert not {"VIB_HIGH_Z", "VIB_CLIPPING"} & _codes(_run("vibration", _base_log(vibration=calm)))


def test_battery_low_cell_and_no_current() -> None:
    volt = np.where(T < 70, 16.0, 13.0)  # 4S, 3.25 V/hücre
    bat = pd.DataFrame({"voltage": volt, "current": 0.0, "consumed_mah": 0.0}, index=T)
    log = _base_log(battery=bat)
    log.params["BATT_CAPACITY"] = 5000
    codes = _codes(_run("battery", log))
    assert "BAT_LOW_CELL" in codes and "BAT_NO_CURRENT" in codes


def test_gps_fix_lost_and_jump() -> None:
    lat = np.full(len(T), 41.0)
    lon = np.full(len(T), 29.0)
    lat[(T > 40) & (T < 40.5)] += 0.002  # ~220 m sıçrama
    fix = np.where((T > 60) & (T < 70), 1, 3)
    gps = pd.DataFrame(
        {
            "lat": np.where(fix >= 3, lat, np.nan),
            "lon": np.where(fix >= 3, lon, np.nan),
            "alt": 100.0,
            "nsats": np.where(fix >= 3, 14, 3),
            "hdop": np.where(fix >= 3, 0.8, 9.9),
            "fix_type": fix,
            "speed": 0.1,
        },
        index=T,
    )
    codes = _codes(_run("gps", _base_log(gps=gps)))
    assert {"GPS_FIX_LOST", "GPS_JUMP"} <= codes


def test_power_vcc() -> None:
    vcc = np.where((T > 30) & (T < 32), 4.3, 5.1)
    codes = _codes(_run("power", _base_log(power=pd.DataFrame({"vcc": vcc}, index=T))))
    assert "PWR_VCC_RANGE" in codes
    assert not _run("power", _base_log(power=pd.DataFrame({"vcc": 5.05}, index=T)))


def test_ekf_innovation() -> None:
    r = np.where((T > 40) & (T < 50), 1.4, 0.2)
    ekf = pd.DataFrame({"vel_ratio": r, "pos_ratio": r, "hgt_ratio": 0.1, "mag_ratio": 0.1}, index=T)
    assert "EKF_INNOVATION_HIGH" in _codes(_run("ekf", _base_log(ekf=ekf)))


def test_events_failsafe_and_crash() -> None:
    log = _base_log()
    log.events += [
        {"t": 50.0, "type": "failsafe", "subsys_name": "FAILSAFE_RADIO", "text": "Radio failsafe"},
        {"t": 60.0, "type": "crash", "text": "Crash detected"},
    ]
    log.events.sort(key=lambda e: e["t"])
    codes = _codes(_run("events", log))
    assert {"EVT_FAILSAFE", "EVT_CRASH"} <= codes


def test_attitude_tracking() -> None:
    rng = np.random.default_rng(1)
    roll = rng.normal(0, 0.3, len(T))
    att = pd.DataFrame(
        {
            "roll": roll,
            "des_roll": roll + np.where((T > 30) & (T < 60), 12.0, 0.0),
            "pitch": 0.0,
            "des_pitch": 0.0,
            "yaw": 90.0,
            "des_yaw": 90.0,
        },
        index=T,
    )
    assert "ATT_TRACKING_ERROR" in _codes(_run("attitude", _base_log(attitude=att)))


def test_motor_imbalance() -> None:
    m = pd.DataFrame({"m1": 1500.0, "m2": 1500.0, "m3": 1720.0, "m4": 1500.0}, index=T)
    log = _base_log(motors=m)
    log.params["FRAME_CLASS"] = 1
    log.params["FRAME_TYPE"] = 1
    codes = _codes(_run("motors", log))
    assert codes & {"MOT_IMBALANCE", "MOT_COG_OFFSET", "MOT_YAW_IMBALANCE"}


def test_command_audit_param_change() -> None:
    log = _base_log()
    log.param_changes = [{"t": 50.0, "name": "FS_THR_ENABLE", "old": 1.0, "new": 0.0}]
    fs = _run("command_audit", log)
    f = next(x for x in fs if x.code == "SEC_PARAM_CHANGE_INFLIGHT")
    assert f.severity is Severity.CRITICAL and f.category == "security"
    cfg = load_config()
    cfg["security"]["param_change_whitelist"] = ["FS_THR_ENABLE"]
    assert not [
        x for x in discover()["command_audit"]().analyze(log, cfg) if x.code == "SEC_PARAM_CHANGE_INFLIGHT"
    ]


def test_empty_log_runs_safely() -> None:
    res = analyze_flight(FlightLog("e.bin", "unknown", "unknown"), CFG)
    assert res.score == 100
    assert (
        "vibration" in res.analyzers_skipped and "veri yok" in res.analyzers_skipped["vibration"].lower()
    ) or res.analyzers_skipped["vibration"]


# ---------------------------------------------------------------------- pipeline
def test_pipeline_only_exclude_progress(bin_logs) -> None:  # type: ignore[no-untyped-def]
    from fla.parsers import load_log

    f = load_log(bin_logs["high_vibration"], use_cache=False)
    calls: list[tuple[str, float]] = []
    r = analyze_flight(f, CFG, only=["vibration"], progress=lambda m, x: calls.append((m, x)))
    assert r.analyzers_run == ["vibration"] and {x.analyzer for x in r.findings} == {"vibration"}
    assert calls and calls[-1][1] == 1.0
    r2 = analyze_flight(f, CFG, exclude=["vibration"])
    assert "vibration" not in r2.analyzers_run
    assert all(t >= 0 for t in r2.timings.values())


def test_pipeline_isolates_analyzer_errors(monkeypatch: pytest.MonkeyPatch, bin_logs) -> None:  # type: ignore[no-untyped-def]
    from fla.parsers import load_log

    class Boom(BaseAnalyzer):
        name = "boom_test"
        title_tr = "Patlayan"

        def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
            raise RuntimeError("kasıtlı hata")

    try:
        r = analyze_flight(load_log(bin_logs["normal_hover"], use_cache=False), CFG)
        assert r.analyzers_skipped["boom_test"].startswith("hata: RuntimeError")
        assert r.score == 100  # diğer modüller çalışmaya devam eder
    finally:
        REGISTRY.pop("boom_test", None)


def test_sort_findings_order() -> None:
    fs = [
        Finding("a", "A", Severity.INFO, "t", "d", "r"),
        Finding("a", "B", Severity.CRITICAL, "t", "d", "r", 50.0),
        Finding("a", "C", Severity.CRITICAL, "t", "d", "r", 10.0),
        Finding("a", "D", Severity.WARNING, "t", "d", "r"),
    ]
    assert [f.code for f in sort_findings(fs)][:2] == ["C", "B"]
    assert sort_findings(fs)[-1].code == "A"


def test_batch_spectrum_and_fft_from_batches() -> None:
    import pandas as pd

    from fla.analyzers.util import batch_spectrum, peak_in_spectrum

    rate, L = 1000.0, 512
    rng = np.random.default_rng(1)
    parts, idx = [], []
    for b in range(6):
        t = 10 + b * 2 + np.arange(L) / rate
        z = 8 * np.sin(2 * np.pi * 120 * t) + rng.normal(0, 0.5, L)
        r = rate if b < 5 else 500.0  # farklı hızdaki batch karıştırılmaz
        parts.append(pd.DataFrame({"batch": b, "acc_x": 0.0, "acc_y": 0.0, "acc_z": z, "rate": r}))
        idx.append(t)
    df = pd.concat(parts)
    df.index = pd.Index(np.concatenate(idx), name="t")
    sp = batch_spectrum(df, "acc_z")
    assert sp is not None and sp[2] == rate
    pk = peak_in_spectrum(sp[0], sp[1], 20, 490)
    assert pk is not None and abs(pk["freq"] - 120) < 2.5 and 5 < pk["amplitude"] < 11
    assert batch_spectrum(df.iloc[:40], "acc_z") is None  # çok kısa
    assert batch_spectrum(df, "yok") is None


def _esc_table(
    rpm: dict[int, np.ndarray], temp: float | dict[int, np.ndarray] = 40.0, err: float = 0.5
) -> pd.DataFrame:
    parts = []
    for k, r in rpm.items():
        tk = temp[k] if isinstance(temp, dict) else np.full(len(T), temp)
        parts.append(
            pd.DataFrame({"inst": k, "rpm": r, "volt": 16.0, "curr": 4.0, "temp": tk, "err": err}, index=T)
        )
    df = pd.concat(parts).sort_index(kind="stable")
    df.index.name = "t"
    return df


def test_esc_rpm_imbalance_and_errors() -> None:
    air = (T > 12) & (T < 88)
    base = np.where(air, 6000.0, 0.0)
    esc = _esc_table({0: base, 1: base * 1.01, 2: base * 1.18, 3: base * 0.99}, err=14.0)
    fs = _run("esc", _base_log(esc=esc))
    codes = _codes(fs)
    assert {"ESC_RPM_IMBALANCE", "ESC_TELEM_ERRORS"} <= codes
    imb = next(f for f in fs if f.code == "ESC_RPM_IMBALANCE")
    assert imb.metrics["esc"] == 3 and imb.severity is Severity.CRITICAL and "yüksek" in imb.title
    # dengeli motorlar, düşük hata: bulgu yok; iniş sonrası herkes 0 RPM: desync sayılmaz
    calm = _esc_table(dict.fromkeys(range(4), base))
    assert _run("esc", _base_log(esc=calm)) == []


def test_esc_temperature_single_hot_motor() -> None:
    temps = {k: np.full(len(T), 45.0) for k in range(4)}
    temps[1] = np.where(T > 40, 95.0, 45.0)
    air = (T > 12) & (T < 88)
    esc = _esc_table({k: np.where(air, 6000.0, 0.0) for k in range(4)}, temp=temps)
    f = next(x for x in _run("esc", _base_log(esc=esc)) if x.code == "ESC_TEMP_HIGH")
    assert f.severity is Severity.WARNING and f.metrics["esc"] == 2 and "bu ESC/motora özgü" in f.description


def test_motor_harmonic_from_esc_rpm() -> None:
    from fla.analyzers.vibration import motor_harmonic

    air = (T > 12) & (T < 88)
    esc = _esc_table({k: np.where(air, 6000.0, 0.0) for k in range(4)})  # 100 Hz dönüş
    log = _base_log(esc=esc)
    h = motor_harmonic(log, CFG, 201.0)
    assert h is not None and abs(h["rot_hz"] - 100.0) < 0.5 and h["harmonic"] == 2.0
    assert motor_harmonic(log, CFG, 100.0)["harmonic"] == 1.0  # type: ignore[index]
    assert motor_harmonic(log, CFG, 147.0)["harmonic"] == 0.0  # type: ignore[index]  # rezonans
    assert motor_harmonic(_base_log(), CFG, 100.0) is None  # ESC telemetrisi yok


def test_failsafe_on_ground_is_warning() -> None:
    log = _base_log()
    log.events = [
        {"t": 2.0, "type": "arm", "text": "arm"},
        {"t": 3.0, "type": "failsafe", "text": "batarya failsafe: TETİKLENDİ"},
        *log.events,
    ]
    fs = next(f for f in _run("events", log) if f.code == "EVT_FAILSAFE")
    assert fs.severity is Severity.WARNING and "yerde" in fs.title
    log.events.append({"t": 50.0, "type": "failsafe", "text": "GPS failsafe"})
    fs = next(f for f in _run("events", log) if f.code == "EVT_FAILSAFE")
    assert fs.severity is Severity.CRITICAL


def test_vehicle_gating_plane_and_rover() -> None:
    from fla.pipeline import analyze_flight

    roll = np.clip(np.minimum(T - 40, 46 - T), 0, 1) * 68 + 2  # 1 sn'de 70°'ye yatış, 4 sn tut, geri dön
    att = pd.DataFrame({"roll": roll, "pitch": 0.0}, index=T)
    mot = pd.DataFrame({f"m{k}": np.where((T > 12) & (T < 88), 1500.0, 1000.0) for k in range(1, 5)}, index=T)
    copter = analyze_flight(_base_log(attitude=att, motors=mot))
    assert "ATT_SUDDEN_JUMP" in {f.code for f in copter.findings}  # multikopterde 70° yatış olağan dışı
    plane = _base_log(attitude=att, motors=mot)
    plane.vehicle_type = "plane"
    res = analyze_flight(plane)
    assert "ATT_SUDDEN_JUMP" not in {f.code for f in res.findings}  # uçakta 70° normal manevra
    assert "araç tipi" in res.analyzers_skipped["motors"]
    rover = _base_log(attitude=att)
    rover.vehicle_type = "rover"
    assert "attitude" in analyze_flight(rover).analyzers_skipped


def test_px4_return_switch_is_pilot_mode_change() -> None:
    """PX4: ayrı RTL anahtarı (RC_MAP_RETURN_SW) ile yapılan geçiş kumanda girişi sayılır."""
    rc = pd.DataFrame({"c5": 1500.0, "c7": np.where(T > 50, 2000.0, 1000.0)}, index=T)
    log = _base_log(rcin=rc)
    log.autopilot = "px4"
    log.params = {"RC_MAP_FLTMODE": 5.0, "RC_MAP_RETURN_SW": 7.0}
    log.events += [
        {"t": 0.5, "type": "mode", "mode": "POSCTL"},
        {"t": 50.1, "type": "mode", "mode": "AUTO_RTL"},
    ]
    assert "SEC_MODE_NO_RC" not in _codes(_run("mode_changes", log))
    log.params = {"RC_MAP_FLTMODE": 5.0}  # anahtar eşlenmemişse dış komut sayılır
    assert "SEC_MODE_NO_RC" in _codes(_run("mode_changes", log))


def test_link_security_params() -> None:
    log = _base_log()
    log.params = {"SERIAL0_PROTOCOL": 1.0, "SERIAL1_PROTOCOL": 2.0, "SERIAL2_PROTOCOL": 1.0}
    fs = _run("link_security", log)
    assert _codes(fs) == {"SEC_MAVLINK1_LINK"} and "SERIAL2_PROTOCOL" in fs[0].description
    assert "SERIAL0" not in fs[0].description  # USB konsolu sayılmaz
    log.params = {"SERIAL1_PROTOCOL": 2.0}
    assert _run("link_security", log) == []
    log.autopilot = "px4"
    log.params = {"MAV_SIGN_CFG": 0.0, "MAV_PROTO_VER": 1.0}
    assert _codes(_run("link_security", log)) == {"SEC_SIGNING_OFF", "SEC_MAVLINK1_LINK"}
    log.params = {"MAV_SIGN_CFG": 1.0, "MAV_PROTO_VER": 0.0}
    assert _run("link_security", log) == []


def test_link_security_old_firmware_hint() -> None:
    log = _base_log()
    log.params = {"SERIAL1_PROTOCOL": 1.0}
    log.firmware_version = "ArduCopter V3.2.1 (36b405fb)"
    f = _run("link_security", log)[0]
    assert f.metrics["firmware_without_mavlink2"] and "güncelleyin" in f.recommendation
    log.firmware_version = "ArduCopter V4.5.7"
    assert not _run("link_security", log)[0].metrics["firmware_without_mavlink2"]
