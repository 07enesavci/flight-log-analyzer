"""Analiz modüllerinin sentetik tablolarla birim testleri ve pipeline davranışı."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from fla.analyzers import discover, get_analyzers
from fla.analyzers.base import REGISTRY, BaseAnalyzer
from fla.analyzers.util import airborne_intervals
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


def test_px4_protocol_setting_depends_on_firmware() -> None:
    """PX4 1.17'den beri MAV_PROTO_VER=1, MAVLink2 görülünce yükseltilir; öncesinde yalnızca MAVLink1 demekti."""
    log = _base_log()
    log.autopilot = "px4"
    log.params = {"MAV_PROTO_VER": 1.0}
    log.firmware_version = "PX4 v1.16.0 (abcdef12)"
    (f,) = _run("link_security", log)
    assert (
        f.code == "SEC_MAVLINK1_LINK" and "SERIAL" not in f.recommendation
    )  # ArduPilot parametresi önerilmez
    log.firmware_version = "PX4 v1.17.0 (abcdef12)"
    assert _run("link_security", log) == []


def test_link_security_old_firmware_hint() -> None:
    log = _base_log()
    log.params = {"SERIAL1_PROTOCOL": 1.0}
    log.firmware_version = "ArduCopter V3.2.1 (36b405fb)"
    f = _run("link_security", log)[0]
    assert f.metrics["firmware_without_mavlink2"] and "güncelleyin" in f.recommendation
    log.firmware_version = "ArduCopter V4.5.7"
    assert not _run("link_security", log)[0].metrics["firmware_without_mavlink2"]


# ---------------------------------------------------------------------- batarya
def _finding(name: str, log: FlightLog, code: str) -> Finding:
    return next(f for f in _run(name, log) if f.code == code)


def test_battery_sensor_noise_is_not_a_current_reading() -> None:
    """Bağlı olmayan akım girişi 0.1 A'in altında gürültü üretir; bundan uçuş süresi tahmini çıkarılamaz."""
    noise = np.abs(np.random.default_rng(3).normal(0, 0.02, len(T)))
    noise[500] = 0.085
    bat = pd.DataFrame(
        {"voltage": 12.0, "current": noise, "consumed_mah": np.linspace(3, 4, len(T))}, index=T
    )
    log = _base_log(battery=bat)
    log.params["BATT_CAPACITY"] = 5000
    codes = _codes(_run("battery", log))
    assert "BAT_NO_CURRENT" in codes and "BAT_CONSUMPTION" not in codes


def test_current_that_is_never_measured_is_reported() -> None:
    """Yalnızca voltaj ölçen güç modülü: akım sütunu vardır ama boştur."""
    bat = pd.DataFrame({"voltage": 16.0, "current": np.nan, "consumed_mah": np.nan}, index=T)
    fs = {f.code: f for f in _run("battery", _base_log(battery=bat))}
    assert set(fs) == {"BAT_NO_CURRENT"}
    assert "sıfır" not in fs["BAT_NO_CURRENT"].description


def _two_flights_log(ground_a: float, air_a: float, start_mah: float = 0.0) -> FlightLog:
    """100-200 ve 1100-1200 sn'de iki uçuş; arada araç yerde (arm'lı değil)."""
    t = np.arange(0, 1300, 0.5)
    air = ((t >= 100) & (t <= 200)) | ((t >= 1100) & (t <= 1200))
    cur = np.where(air, air_a, ground_a)
    log = FlightLog("two.bin", "ardupilot", "copter", duration_s=1300.0)
    log.ctun = pd.DataFrame({"alt": np.where(air, 10.0, 0.0), "thr_out": np.where(air, 0.4, 0.0)}, index=t)
    log.battery = pd.DataFrame(
        {"voltage": 16.0, "current": cur, "consumed_mah": start_mah + np.cumsum(cur * 0.5) / 3.6}, index=t
    )
    for a in (95.0, 1095.0):
        log.events += [
            {"t": a, "type": "arm", "text": "arm"},
            {"t": a + 110, "type": "disarm", "text": "disarm"},
        ]
    log.params["BATT_CAPACITY"] = 5000
    return log


def test_battery_consumption_counts_only_time_in_the_air() -> None:
    m = _finding("battery", _two_flights_log(ground_a=0.3, air_a=18.0), "BAT_CONSUMPTION").metrics
    assert m["mah_per_min"] == pytest.approx(300, rel=0.02)  # 18 A = 300 mAh/dk
    assert m["endurance_min"] == pytest.approx(4000 / 300, rel=0.02)


def test_battery_remaining_includes_charge_used_before_the_log() -> None:
    """CurrTot otopilot açılışından beri sayar: log başlamadan harcanan kapasite de bataryadan gitmiştir."""
    m = _finding("battery", _two_flights_log(0.0, 18.0, start_mah=2000.0), "BAT_CONSUMPTION").metrics
    assert m["consumed_mah"] == pytest.approx(1000, rel=0.02)
    assert m["remaining_min"] == pytest.approx((4000 - 3000) / 300, rel=0.05)


def test_battery_makes_no_flight_claims_when_never_airborne() -> None:
    bat = pd.DataFrame({"voltage": 12.3, "current": 0.15, "consumed_mah": np.linspace(0, 6, len(T))}, index=T)
    log = _base_log(battery=bat)
    log.ctun = pd.DataFrame({"alt": 0.0, "thr_out": 0.0}, index=T)
    log.params["BATT_CAPACITY"] = 5000
    assert _codes(_run("battery", log)) == set()


def test_rover_drive_time_is_armed_time() -> None:
    """Kara aracı yerden yükselmez; süre ve tüketim arm'lı bölümden hesaplanmalı."""
    from fla.summary import flight_summary

    log = _two_flights_log(ground_a=0.2, air_a=6.0)
    log.vehicle_type = "rover"
    assert log.ctun is not None
    log.ctun["alt"] = 0.0
    assert flight_summary(log)["airborne_s"] == pytest.approx(220, abs=2)
    m = _finding("battery", log, "BAT_CONSUMPTION").metrics
    assert 88 < m["mah_per_min"] < 100  # 6 A = 100 mAh/dk, arm'lı bekleme dahil


@pytest.mark.parametrize(
    ("volts", "params", "cells"),
    [
        (25.0, {"BATT_LOW_VOLT": 10.5}, 6),  # 6S pakette varsayılan (3S) parametre
        (16.6, {"BATT_LOW_VOLT": 10.5}, 4),
        (12.5, {"BATT_LOW_VOLT": 10.5}, 3),
        (8.7, {"BATT_LOW_VOLT": 10.5}, 3),  # derin deşarj: gizlenmemeli
        (8.4, {"BATT_LOW_VOLT": 10.5}, 2),  # dolu 2S; 10.5 V ArduPilot'un hiç değiştirilmemiş varsayılanı
        (13.2, {"BATT_LOW_VOLT": 10.5}, 4),  # boşalmış 4S (3.3 V/hücre), "aşırı dolu 3S" değil
        (13.2, {"BATT_LOW_VOLT": 10.5, "BATT_CRT_VOLT": 13.2}, 4),
        (25.0, {"BATT_LOW_VOLT": 18.0}, 6),  # Li-ion eşiği (3.0 V/hücre)
        (22.2, {"BATT_LOW_VOLT": 21.0}, 6),
        (16.0, {"BAT1_V_EMPTY": 3.5, "BAT1_N_CELLS": 4}, 4),
        (17.3, {}, 5),
        (16.8, {"BAT1_N_CELLS": 3}, 4),  # hücre başına 5.6 V olamaz: PX4 parametresi yanlış girilmiş
        (24.0, {"BAT1_N_CELLS": 3}, 6),
        (10.4, {"BAT1_N_CELLS": 4}, 4),  # derin deşarj: gizlenmemeli
    ],
)
def test_cell_count_estimate(volts: float, params: dict[str, float], cells: int) -> None:
    from fla.analyzers.battery import estimate_cells

    log = _base_log(battery=pd.DataFrame({"voltage": np.linspace(volts, volts * 0.9, len(T))}, index=T))
    log.params.update(params)
    assert estimate_cells(log, CFG) == cells


def test_cell_count_uses_configured_full_voltage() -> None:
    from fla.analyzers.battery import estimate_cells

    log = _base_log(battery=pd.DataFrame({"voltage": 17.3}, index=T))  # tam dolu 4S LiHV (4.33 V/hücre)
    assert estimate_cells(log, {"battery": {"cell_full_v": 4.35}}) == 4


def test_comparison_measures_the_flight_like_the_analyzers_do() -> None:
    """Emredilen dönüşler ve inişten sonra sökülen batarya uçuşu kötü göstermez; kullanıcı eşikleri geçerlidir."""
    from fla.compare import compare_results, key_metrics
    from fla.pipeline import analyze_flight

    def flight(target: np.ndarray, volts: np.ndarray):  # type: ignore[no-untyped-def]
        yaw = np.interp(T - 1.0, T, target)  # araç hedefe 1 sn sonra ulaşıyor
        att = pd.DataFrame(
            {"roll": 0.0, "des_roll": 0.0, "pitch": 0.0, "des_pitch": 0.0, "yaw": yaw, "des_yaw": target},
            index=T,
        )
        log = _base_log(attitude=att, battery=pd.DataFrame({"voltage": volts}, index=T))
        return analyze_flight(log, CFG)

    straight, turning = np.zeros(len(T)), np.where((T // 20) % 2 > 0, 90.0, 0.0)
    unplugged = np.where(T < 97.0, 22.2, 0.4)  # bilgisayara bağlı kart kaydı sürdürüyor
    a, b = key_metrics(flight(straight, np.full(len(T), 22.2))), key_metrics(flight(turning, unplugged))
    assert a["yaw_err"] == pytest.approx(0, abs=0.1) and b["yaw_err"] == pytest.approx(0, abs=0.5)
    assert a["min_cell_v"] == b["min_cell_v"] == pytest.approx(3.7)
    five = compare_results(
        flight(straight, unplugged), flight(straight, unplugged), {**CFG, "battery": {"cells": 5}}
    )
    assert next(m for m in five["metrics"] if m["key"] == "min_cell_v")["before"] == pytest.approx(22.2 / 5)


def test_battery_endurance_is_not_estimated_from_a_short_hop() -> None:
    bat = pd.DataFrame({"voltage": 12.0, "current": 5.0, "consumed_mah": 5.0 * T / 3.6}, index=T)
    log = _base_log(battery=bat)
    alt = np.where((T > 40) & (T < 47), 3.0, 0.0)  # 7 sn'lik sıçrama
    log.ctun = pd.DataFrame({"alt": alt, "thr_out": np.where(alt > 0, 0.4, 0.0)}, index=T)
    log.params["BATT_CAPACITY"] = 5000
    assert "endurance_min" not in _finding("battery", log, "BAT_CONSUMPTION").metrics


# ---------------------------------------------------------------------- motor yerleşimi
def _motor_log(high: tuple[int, ...], **params: float) -> FlightLog:
    air = (T >= 12) & (T <= 88)
    cols = {f"m{k}": np.where(air, 1650.0 if k in high else 1450.0, 1000.0) for k in range(1, 5)}
    log = _base_log(motors=pd.DataFrame(cols, index=T))
    log.params.update({"FRAME_CLASS": 1.0, **params})
    return log


@pytest.mark.parametrize(
    ("frame_type", "high", "side"),
    [
        (0, (3,), None),  # +: tek ön motor
        (1, (1, 3), "ön"),
        (1, (2, 4), "arka"),
        (12, (2, 4), "ön"),  # Betaflight X: 2 ön sağ, 4 ön sol
        (12, (1, 3), "arka"),
        (12, (1, 2), "sağ"),
        (13, (1, 2), "ön"),  # DJI X: 1 ön sağ, 2 ön sol
        (13, (3, 4), "arka"),
        (14, (1, 2), "sağ"),  # saat yönünde X: 1 ön sağ, 2 arka sağ
        (14, (3, 4), "sol"),
        (18, (2, 4), "ön"),
        (3, (1, 3), "ön"),  # H
        (17, (1, 3), "ön"),  # NYT X (yaw servolarla)
    ],
)
def test_centre_of_gravity_side_follows_frame_type(
    frame_type: int, high: tuple[int, ...], side: str | None
) -> None:
    fs = _run("motors", _motor_log(high, FRAME_TYPE=float(frame_type)))
    cog = [f.title for f in fs if f.code == "MOT_COG_OFFSET"]
    assert cog == ([f"Ağırlık merkezi {side} tarafa kaymış"] if side else [])


@pytest.mark.parametrize(
    ("frame_type", "high", "spin"),
    [(1, (1, 2), "CCW"), (3, (1, 2), "CW"), (12, (2, 3), "CCW"), (18, (2, 3), "CW"), (13, (1, 3), "CCW")],
)
def test_yaw_imbalance_spin_follows_frame_type(frame_type: int, high: tuple[int, ...], spin: str) -> None:
    f = _finding("motors", _motor_log(high, FRAME_TYPE=float(frame_type)), "MOT_YAW_IMBALANCE")
    assert f"({spin})" in f.description


@pytest.mark.parametrize("frame_type", [4, 5, 99])
def test_unknown_motor_geometry_is_not_guessed(frame_type: int) -> None:
    """V kuyruk gibi asimetrik gövdelerde ön/arka motorlar tasarım gereği farklı yüklenir."""
    codes = _codes(_run("motors", _motor_log((1, 3), FRAME_TYPE=float(frame_type))))
    assert not codes & {"MOT_COG_OFFSET", "MOT_YAW_IMBALANCE"}


def test_px4_motor_geometry_from_control_allocation() -> None:
    log = _motor_log((1, 2))
    log.autopilot = "px4"
    # 1 ön sağ, 2 arka sağ, 3 arka sol, 4 ön sol (PX4 varsayılanından farklı sıra)
    for k, (px, py, km) in enumerate(
        [(0.15, 0.2, 0.05), (-0.15, 0.2, -0.05), (-0.15, -0.2, 0.05), (0.15, -0.2, -0.05)]
    ):
        log.params.update({f"CA_ROTOR{k}_PX": px, f"CA_ROTOR{k}_PY": py, f"CA_ROTOR{k}_KM": km})
    assert _finding("motors", log, "MOT_COG_OFFSET").title == "Ağırlık merkezi sağ tarafa kaymış"


# ---------------------------------------------------------------------- GPS / tutum
def _gps_table(fix: np.ndarray) -> pd.DataFrame:
    ok = fix >= 3
    return pd.DataFrame(
        {"lat": np.where(ok, 41.0, np.nan), "lon": np.where(ok, 29.0, np.nan), "alt": 100.0,
         "nsats": np.where(ok, 14, 3), "hdop": np.where(ok, 0.8, 9.9), "fix_type": fix, "speed": 0.1},
        index=T,
    )  # fmt: skip


def test_gps_fix_loss_severity_depends_on_duration() -> None:
    short = _finding("gps", _base_log(gps=_gps_table(np.where((T > 40) & (T < 41), 1, 3))), "GPS_FIX_LOST")
    long = _finding("gps", _base_log(gps=_gps_table(np.where((T > 40) & (T < 45), 1, 3))), "GPS_FIX_LOST")
    assert (short.severity, long.severity) == (Severity.WARNING, Severity.CRITICAL)


def test_gps_without_any_fix_in_flight_is_reported() -> None:
    log = _base_log(gps=_gps_table(np.ones(len(T))))
    assert _codes(_run("gps", log)) == {"GPS_NO_FIX"}
    log.ctun = pd.DataFrame({"alt": 0.0, "thr_out": 0.0}, index=T)  # hiç uçmadı: masada fix beklenmez
    assert _run("gps", log) == []


def _event_at(code: str, t: float) -> Finding:
    """``t`` anında tek bir olay olan logda ``code`` bulgusu."""
    log = _base_log()
    if code == "GPS_JUMP":
        lat = np.where(np.isclose(T, t), 41.01, 41.0)
        log.gps = _gps_table(np.full(len(T), 3)).assign(lat=lat)
        log.events[0]["t"] = 0.0
        return _finding("gps", log, code)
    if code == "SEC_GPS_TIME_JUMP":
        ms = 1000.0 * (T + np.where(t - 0.01 <= T, 30.0, 0.0))
        log.gps = _gps_table(np.full(len(T), 3)).assign(gps_week=2300.0, gps_ms=ms)
        return _finding("gps_spoofing", log, code)
    if code == "SEC_SAT_JUMP":
        log.gps = _gps_table(np.full(len(T), 3)).assign(nsats=np.where(t - 0.01 <= T, 20.0, 9.0))
        return _finding("gps_spoofing", log, code)
    if code == "ATT_SUDDEN_JUMP":
        log.attitude = pd.DataFrame({"roll": np.where(t - 0.01 <= T, 120.0, 0.0), "pitch": 0.0}, index=T)
        return _finding("attitude", log, code)
    if code == "EVT_LOG_TRUNCATED":
        cut = t >= T
        log.ctun, log.duration_s, log.events = log.ctun[cut], t, log.events[:1]  # type: ignore[index]
        return _finding("events", log, code)
    if code == "SEC_MODE_NO_RC":
        log.events[1:1] = [_mode(5.1, "STABILIZE", 26), _mode(t, "AUTO", 2)]
        return _finding("mode_changes", log, code)
    if code == "SEC_UNEXPECTED_DISARM":
        log.events[-1]["t"] = t
        return _finding("command_audit", log, code)
    kind = {"EVT_FAILSAFE": "failsafe", "EVT_CRASH": "crash"}[code]
    log.events.insert(1, {"t": t, "type": kind, "text": kind})
    return _finding("events", log, code)


@pytest.mark.parametrize(
    ("code", "context_s"),
    [
        ("ATT_SUDDEN_JUMP", 10.0),
        ("EVT_CRASH", 10.0),
        ("EVT_FAILSAFE", 5.0),
        ("EVT_LOG_TRUNCATED", 10.0),
        ("GPS_JUMP", 0.5),
        ("SEC_GPS_TIME_JUMP", 2.0),
        ("SEC_MODE_NO_RC", 2.0),
        ("SEC_SAT_JUMP", 2.0),
        ("SEC_UNEXPECTED_DISARM", 5.0),
    ],
)
def test_finding_time_is_the_time_of_the_event(code: str, context_s: float) -> None:
    """Tabloda olayın kendi anı yazılır; öncesindeki saniyeler yalnızca grafikte vurgulanır."""
    f = _event_at(code, 60.0)
    assert f.t_start == pytest.approx(60.0, abs=0.11)
    assert f.t_end is None or f.t_end == pytest.approx(60.0, abs=0.21)
    assert f.context_s == context_s and f.span is not None
    assert f.span[0] == pytest.approx(60.0 - context_s, abs=0.11) and 60.4 < f.span[1] < 63


def test_satellite_jump_is_counted_once_and_compared_with_hdop_at_that_moment() -> None:
    def finding(hdop: Any) -> Finding:
        nsats = np.where(T >= 60, 20.0, 9.0)
        log = _base_log(gps=_gps_table(np.full(len(T), 3)).assign(nsats=nsats, hdop=hdop))
        return _finding("gps_spoofing", log, "SEC_SAT_JUMP")

    same, other = finding(np.where(T >= 60, 0.6, 1.5)), finding(np.where(T >= 20, 0.6, 1.5))
    assert same.metrics["sat_jumps"] == other.metrics["sat_jumps"] == 1
    assert "HDOP aynı anda iyileşti" in same.description and "HDOP" not in other.description


def test_highlight_never_starts_before_the_log() -> None:
    f = _event_at("GPS_JUMP", 0.2)
    assert f.t_start == pytest.approx(0.2) and f.span is not None and f.span[0] == 0.0


@pytest.mark.parametrize(
    ("roll", "pitch", "want"), [(50.0, 50.0, 65.6), (180.87, 0.0, 179.1), (0.0, 75.0, 75.0)]
)
def test_tilt_is_angle_from_vertical(roll: float, pitch: float, want: float) -> None:
    ramp = np.clip(np.minimum(T - 40, 60 - T), 0, 1)
    att = pd.DataFrame({"roll": roll * ramp, "pitch": pitch * ramp}, index=T)
    f = _finding("attitude", _base_log(attitude=att), "ATT_SUDDEN_JUMP")
    assert f.metrics["max_tilt_deg"] == pytest.approx(want, abs=0.1)


def test_tracking_is_checked_after_steep_but_allowed_tilt() -> None:
    """ANGLE_MAX=80° olan araçta 65° yatış olağandır; sonrasındaki takip hatası yine değerlendirilmeli."""
    roll = 65 * np.clip(np.minimum(T - 15, 20 - T), 0, 1)
    att = pd.DataFrame({"roll": roll, "pitch": 0.0, "des_pitch": 0.0}, index=T)
    att["des_roll"] = roll + np.where((T > 30) & (T < 80), 12.0, 0.0)
    log = _base_log(attitude=att)
    log.params["ANGLE_MAX"] = 8000.0
    codes = _codes(_run("attitude", log))
    assert "ATT_TRACKING_ERROR" in codes and "ATT_SUDDEN_JUMP" not in codes


# ---------------------------------------------------------------------- güvenlik: parametre / görev / mod / komut
def _param_log(*names: str, t: float = 50.0) -> FlightLog:
    log = _base_log()
    log.param_changes = [{"t": t, "name": n, "old": 1.0, "new": 2.0} for n in names]
    return log


@pytest.mark.parametrize(
    "name",
    ["STAT_RUNTIME", "STAT_FLTTIME", "MOT_THST_HOVER", "Q_M_THST_HOVER", "COMPASS_OFS_X", "COMPASS_OFS2_Z",
     "COMPASS_LEARN", "ARSPD_RATIO", "INS_GYR2OFFS_Y", "SR1_POSITION", "MAV2_EXTRA1", "MIS_TOTAL",
     "LND_FLIGHT_T_LO", "COM_FLIGHT_UUID", "EKF2_MAGBIAS_X", "CAL_MAG0_XOFF"],
)  # fmt: skip
def test_parameters_saved_by_the_autopilot_are_not_external_changes(name: str) -> None:
    """Sayaçlar, öğrenilen değerler ve telemetri hızları her uçuşta otopilot tarafından kaydedilir."""
    assert "SEC_PARAM_CHANGE_INFLIGHT" not in _codes(_run("command_audit", _param_log(name)))


@pytest.mark.parametrize(
    "name",
    [
        "FENCE_TOTAL",
        "RALLY_TOTAL",
        "MAV_GCS_SYSID",
        "MAV1_OPTIONS",
        "ARMING_SKIPCHK",
        "GPS1_TYPE",
        "FS_THR_VALUE",
    ],
)
def test_safety_parameter_change_in_flight_is_critical(name: str) -> None:
    f = _finding("command_audit", _param_log("STAT_RUNTIME", name), "SEC_PARAM_CHANGE_INFLIGHT")
    assert f.severity is Severity.CRITICAL and f.metrics["param_changes"] == 1


def test_param_whitelist_accepts_patterns() -> None:
    cfg = load_config()
    cfg["security"]["param_change_whitelist"] = ["ATC_RAT_*"]
    log = _param_log("ATC_RAT_RLL_P", "ATC_RAT_PIT_D")
    assert not _codes(discover()["command_audit"]().analyze(log, cfg))
    assert "SEC_PARAM_CHANGE_INFLIGHT" in _codes(_run("command_audit", log))


def test_gains_saved_by_autotune_are_not_external_changes() -> None:
    log = _param_log("ATC_RAT_RLL_P", "ATC_ANG_RLL_P", t=94.0)
    log.events.insert(1, _mode(30.0, "AUTOTUNE", 1))
    assert "SEC_PARAM_CHANGE_INFLIGHT" not in _codes(_run("command_audit", log))
    log.param_changes.append({"t": 94.0, "name": "FS_THR_ENABLE", "old": 1.0, "new": 0.0})
    assert _finding("command_audit", log, "SEC_PARAM_CHANGE_INFLIGHT").metrics["param_changes"] == 1


def _mode(t: float, name: str, reason: int | None) -> dict[str, Any]:
    from fla.tables import FAILSAFE_REASONS, MODE_REASONS

    rname, rtext = (
        MODE_REASONS.get(reason, (str(reason), "bilinmiyor")) if reason is not None else (None, None)
    )
    return {"t": t, "type": "mode", "mode": name, "reason": reason, "reason_name": rname, "reason_text": rtext,
            "failsafe": reason in FAILSAFE_REASONS, "text": f"Mod: {name}"}  # fmt: skip


def _wp(t: float, num: int, total: int = 4, lat: float | None = None) -> dict[str, Any]:
    return {"t": t, "source": "CMD", "num": num, "total": total, "id": 16, "lat": 41.0 + num * 1e-3 if lat is None else lat,
            "lon": 29.0, "alt": 20.0, "params": [0.0, 0.0, 0.0, 0.0]}  # fmt: skip


def _mission_items_changed(commands: list[dict[str, Any]]) -> int:
    log = _base_log()
    log.commands = commands
    fs = [f for f in _run("command_audit", log) if f.code == "SEC_MISSION_CHANGED"]
    return int(fs[0].metrics["mission_items_changed"]) if fs else 0


DUMP = [_wp(1.0 + 0.01 * k, k) for k in range(4)]


@pytest.mark.parametrize(
    ("commands", "changed"),
    [
        (DUMP, 0),
        # Copter < 4.6 her görev adımı başlarken aynı kaydı yeniden yazar
        ([*DUMP, _wp(20.0, 1), _wp(35.0, 2), _wp(50.0, 3)], 0),
        # log arm ile başlar ve görev dökümü arm'dan sonraki saniyelere yayılır
        ([_wp(5.5 + k, k) for k in range(4)], 0),
        # yerde (arm öncesi) yüklenen yeni görev
        ([*DUMP, *[_wp(3.0, k, 5, lat=42.0) for k in range(5)]], 0),
        ([*DUMP, _wp(40.0, 2, lat=41.5)], 1),
        # aynı uzunlukta yeniden yükleme: yalnızca değişen noktalar sayılır
        ([*DUMP, _wp(40.0, 0), _wp(40.1, 1), _wp(40.2, 2, lat=41.5), _wp(40.3, 3, lat=41.6)], 2),
        ([*DUMP, *[_wp(40.0 + 0.1 * k, k, 6) for k in range(6)]], 6),
        # log başında görev yoktu, uçuşta yüklendi
        ([_wp(40.0 + 0.1 * k, k) for k in range(4)], 4),
        # başlangıç dökümü loga girmemiş, tek bir adımın yürütme kaydı var
        ([_wp(40.0, 2)], 0),
    ],
)
def test_mission_change_compares_content(commands: list[dict[str, Any]], changed: int) -> None:
    assert _mission_items_changed(commands) == changed


def test_mission_change_sees_command_parameters() -> None:
    """Koordinat aynı kalıp bekleme süresi/tekrar sayısı değişse de görev değişmiştir."""
    assert _mission_items_changed([*DUMP, {**_wp(40.0, 2), "params": [30.0, 0.0, 0.0, 0.0]}]) == 1


def _rc(**moved: float) -> pd.DataFrame:
    """Tüm kanallar sabit; ``c7=40.0`` → 7. kanal 40. sn'de 1000 → 1900."""
    return pd.DataFrame(
        {f"c{k}": np.where(moved.get(f"c{k}", 1e9) <= T, 1900.0, 1000.0) for k in range(1, 9)}, index=T
    )


def _mode_codes(log: FlightLog, *modes: dict[str, Any]) -> set[str]:
    log.events = sorted([*log.events, _mode(0.4, "STABILIZE", 26), *modes], key=lambda e: e["t"])
    return _codes(_run("mode_changes", log))


def test_aux_switch_mode_change_is_a_pilot_action() -> None:
    log = _base_log(rcin=_rc(c7=40.0))
    log.params.update({"FLTMODE_CH": 5.0, "RC7_OPTION": 18.0})  # 18: LAND anahtarı
    assert _mode_codes(log, _mode(40.0, "LAND", 53)) == set()


def test_aux_function_without_a_moved_switch_came_from_mavlink() -> None:
    log = _base_log(rcin=_rc())
    log.params.update({"FLTMODE_CH": 5.0, "RC7_OPTION": 18.0})
    assert "SEC_MODE_NO_RC" in _mode_codes(log, _mode(40.0, "LAND", 53))


def test_rover_mode_channel_parameter() -> None:
    log = _base_log(rcin=_rc(c8=40.0))
    log.vehicle_type = "rover"
    log.params["MODE_CH"] = 8.0
    assert _mode_codes(log, _mode(40.0, "HOLD", 1)) == set()


def test_first_mode_record_is_the_state_at_log_start() -> None:
    """Log arm ile başlarsa ilk MODE kaydı 1-2 sn sonra yazılır; araç o modda zaten bekliyordur."""
    log = _base_log(rcin=_rc())
    log.events = [{"t": 0.0, "type": "arm", "text": "arm"}, _mode(1.3, "GUIDED", 2), log.events[-1]]
    assert _run("mode_changes", log) == []
    log.events.insert(2, _mode(40.0, "RTL", 2))
    assert {"SEC_MODE_NO_RC", "SEC_RETURN_NO_FAILSAFE"} == _codes(_run("mode_changes", log))


@pytest.mark.parametrize("reason", [8, 9, 23, 24, 35, 39, 43, 44, 45, 46, 48, 49, 54, 55])
def test_mode_changes_made_by_the_autopilot_are_not_external(reason: int) -> None:
    assert _mode_codes(_base_log(rcin=_rc()), _mode(40.0, "RTL", reason)) == set()


@pytest.mark.parametrize("reason", [2, 32, 42, 52])
def test_mode_changes_from_outside_are_reported(reason: int) -> None:
    assert "SEC_MODE_NO_RC" in _mode_codes(_base_log(rcin=_rc()), _mode(40.0, "RTL", reason))


@pytest.mark.parametrize(
    ("sources", "own", "want"),
    [
        ([(255, 190)], {"SYSID_THISMAV": 2.0}, None),
        ([(255, 190), (2, 191)], {"SYSID_THISMAV": 2.0}, Severity.INFO),  # GCS + aracın kendi bilgisayarı
        ([(255, 190), (3, 191)], {"MAV_SYSID": 3.0}, Severity.INFO),  # ArduPilot ≥ 4.7
        ([(255, 190), (255, 192)], {"SYSID_THISMAV": 2.0}, Severity.INFO),  # aynı GCS'in iki bileşeni
        ([(255, 190), (254, 190)], {"SYSID_THISMAV": 2.0}, Severity.WARNING),
        ([(255, 190), (2, 191), (77, 1)], {"SYSID_THISMAV": 2.0}, Severity.WARNING),
    ],
)
def test_command_source_severity(
    sources: list[tuple[int, int]], own: dict[str, float], want: Severity | None
) -> None:
    log = _base_log()
    log.params.update(own)
    log.commands = [
        {"t": 30.0 + i, "source": "MAVC", "id": 400, "src_sys": s, "src_comp": c}
        for i, (s, c) in enumerate(sources)
    ]
    found = [f.severity for f in _run("command_audit", log) if f.code == "SEC_MULTIPLE_COMMAND_SOURCES"]
    assert found == ([want] if want else [])


@pytest.mark.parametrize(("mode", "drift"), [("GUIDED", False), ("LOITER", True)])
def test_commanded_motion_in_guided_is_not_gps_drift(mode: str, drift: bool) -> None:
    """GUIDED'da araç bilgisayar komutuyla hareket eder; düzgün ilerleme GPS kayması değildir."""
    t = np.arange(0, 100, 0.2)
    lat = 41.0 + 1.5 * np.clip(t - 20, 0, 50) / 111_320
    gps = pd.DataFrame(
        {"lat": lat, "lon": 29.0, "alt": 100.0, "nsats": 14, "hdop": 0.8, "fix_type": 3}, index=t
    )
    log = _base_log(gps=gps)
    log.events.insert(1, _mode(12.0, mode, 1))
    assert ("SEC_GPS_DRIFT" in _codes(_run("gps_spoofing", log))) is drift


@pytest.mark.parametrize(("clips", "severity"), [(1, Severity.WARNING), (150, Severity.CRITICAL)])
def test_clipping_severity_follows_the_count(clips: int, severity: Severity) -> None:
    """ArduPilot kılavuzu: sert inişteki birkaç kırpma olağandır (< 100); sürekli artış ciddi titreşimdir."""
    vib = pd.DataFrame(
        {"vibe_x": 8.0, "vibe_y": 8.0, "vibe_z": 8.0, "clip_0": np.where(T > 88, clips, 0)}, index=T
    )
    assert _finding("vibration", _base_log(vibration=vib), "VIB_CLIPPING").severity is severity


def test_motor_balance_is_judged_only_in_hover() -> None:
    """Hızlı ileri uçuşta arka motorlar doğal olarak fazla çalışır; ağırlık merkezi kayması değildir."""
    log = _motor_log((2, 4))
    log.gps = pd.DataFrame({"lat": 41.0, "lon": 29.0, "alt": 100.0, "speed": 0.0}, index=T)
    assert "MOT_COG_OFFSET" in _codes(_run("motors", log))
    log.gps["speed"] = 9.0
    assert _codes(_run("motors", log)) == set()


def test_yaw_tracking_ignores_data_after_a_crash() -> None:
    crashed = T > 80
    att = pd.DataFrame({"roll": np.where(crashed, 120.0, 0.5), "pitch": 0.0, "yaw": np.where(crashed, 200.0, 90.0),
                        "des_yaw": 90.0}, index=T)  # fmt: skip
    codes = _codes(_run("attitude", _base_log(attitude=att)))
    assert "ATT_SUDDEN_JUMP" in codes and "ATT_YAW_TRACKING" not in codes


# ---------------------------------------------------------------------- gerçek uçuş loglarında görülen yanlış alarmlar
def _vcc_codes(vcc: Any) -> set[str]:
    return _codes(_run("power", _base_log(power=pd.DataFrame({"vcc": vcc}, index=T))))


def test_vcc_accepts_the_range_of_real_power_modules() -> None:
    """Yaygın güç modülleri 5.3-5.4 V verir; Pixhawk girişleri 4.9-5.5 V arasında çalışır."""
    assert _vcc_codes(5.37) == set()
    assert "PWR_VCC_RANGE" in _vcc_codes(5.7)
    assert "PWR_VCC_RANGE" in _vcc_codes(4.65)


@pytest.mark.parametrize("volts", [0.0, 1.99, 2.65])
def test_unmeasured_supply_rail_is_not_low_voltage(volts: float) -> None:
    """Bu voltajda kart çalışamaz ve log yazamaz: hat ölçülmüyor demektir."""
    assert _vcc_codes(volts) == set()


def test_vcc_ripple_is_judged_peak_to_peak() -> None:
    """0.10-0.15 V oynama olağandır; 0.3 V üstü besleme sorunudur (ArduPilot log kılavuzu)."""
    load = np.sin(2 * np.pi * T / 25.0)  # yük değiştikçe yavaşça oynayan voltaj
    assert _vcc_codes(5.1 + 0.11 * load) == set()
    assert _vcc_codes(5.1 + 0.18 * load) == {"PWR_VCC_UNSTABLE"}
    spike = np.where(T[400] == T, 0.5, 0.0)
    assert _vcc_codes(5.1 + spike) == set()  # tek örneklik okuma hatası


def test_floating_battery_input_is_reported_instead_of_judged() -> None:
    """Bağlı olmayan voltaj girişi 0.1 sn'de 14.8 V'tan 20.9 V'a sıçrar; bundan hücre voltajı çıkarılamaz."""
    volt = np.where(np.arange(len(T)) % 2 == 0, 14.8, 20.9) + np.random.default_rng(5).normal(0, 0.5, len(T))
    cur = 3.0 + 2.0 * np.sin(T)
    bat = pd.DataFrame(
        {"voltage": volt, "current": cur, "consumed_mah": np.linspace(0, 100, len(T))}, index=T
    )
    log = _base_log(battery=bat)
    log.params["BAT1_N_CELLS"] = 6
    fs = _run("battery", log)
    assert _codes(fs) == {"BAT_SENSOR_NOISE"} and fs[0].severity is Severity.WARNING


def test_errors_on_the_ground_are_information() -> None:
    """Açılıştaki ve inişten sonraki hata kayıtları uçuşu etkilememiştir."""

    def err(t: float, text: str) -> dict[str, Any]:
        return {"t": t, "type": "error", "subsys_name": "PX4_LOG", "code": 3, "resolved": False, "text": text}

    log = _base_log()
    log.events += [err(0.0, "driver start failed"), err(93.0, "mission update failed")]
    fs = [f for f in _run("events", log) if f.code == "EVT_ERROR"]
    assert [f.severity for f in fs] == [Severity.INFO] and "yerde" in fs[0].title.lower()

    log.events.append(err(50.0, "sensor timeout"))
    by_sev = {f.severity: f for f in _run("events", log) if f.code == "EVT_ERROR"}
    assert set(by_sev) == {Severity.INFO, Severity.WARNING}
    assert "sensor timeout" in by_sev[Severity.WARNING].description
    assert "driver start" not in by_sev[Severity.WARNING].description


def test_gps_time_updated_once_per_second_is_not_a_time_jump() -> None:
    """Bazı alıcılarda saat her beş konumda bir ilerler; arada örnek kaybolunca basamak 1 sn'yi aşar."""
    t = np.arange(0, 100, 0.2)
    t = np.delete(t, [k for k in range(len(t)) if k % 36 in (0, 1)])
    clock = t[np.arange(len(t)) // 5 * 5]
    g = pd.DataFrame({"lat": 41.0, "lon": 29.0, "alt": 100.0, "fix_type": 3, "gps_week": 2300,
                      "gps_ms": 1000.0 * clock}, index=t)  # fmt: skip
    assert "SEC_GPS_TIME_JUMP" not in _codes(_run("gps_spoofing", _base_log(gps=g)))
    g.loc[g.index > 70, "gps_ms"] += 30_000.0
    f = _finding("gps_spoofing", _base_log(gps=g), "SEC_GPS_TIME_JUMP")
    assert f.metrics["time_jumps"] == 1 and f.metrics["max_time_jump_s"] == pytest.approx(30.0, abs=1.0)


def _hover_motors(levels: list[float], **params: float) -> FlightLog:
    air = (T >= 12) & (T <= 88)
    cols = {f"m{k}": np.where(air, 1000.0 + 1000.0 * v, 1000.0) for k, v in enumerate(levels, 1)}
    log = _base_log(motors=pd.DataFrame(cols, index=T))
    log.params.update({"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0, **params})
    return log


@pytest.mark.parametrize(
    ("levels", "codes"),
    [
        ([0.62, 0.50, 0.50, 0.51], {"MOT_IMBALANCE"}),  # yalnızca 1 zorlanıyor
        ([0.55, 0.47, 0.50, 0.44], set()),  # sağlıklı araçlarda görülen dağılım
        ([0.62, 0.45, 0.56, 0.45], {"MOT_COG_OFFSET"}),  # ön ikili fazla çalışıyor, ama eşit değil
        ([0.58, 0.57, 0.49, 0.44], {"MOT_YAW_IMBALANCE"}),  # CCW çifti fazla çalışıyor
        ([0.58, 0.43, 0.50, 0.49], {"MOT_COG_OFFSET"}),  # yük sağ öne kaymış: iki eksende de sınırın altında
        ([0.66, 0.53, 0.52, 0.40], {"MOT_COG_OFFSET", "MOT_YAW_IMBALANCE"}),  # iki ayrı neden birlikte
    ],
)
def test_motor_pattern_decides_the_diagnosis(levels: list[float], codes: set[str]) -> None:
    assert _codes(_run("motors", _hover_motors(levels))) == codes


def test_diagonal_payload_offset_names_both_sides() -> None:
    f = _finding("motors", _hover_motors([0.58, 0.43, 0.50, 0.49]), "MOT_COG_OFFSET")
    assert f.title == "Ağırlık merkezi ön ve sağ tarafa kaymış"


def _six(top: float, by_angle: list[float]) -> list[float]:
    """ArduPilot altı motorlu X gövde sırası (açılar: 90, -90, -30, 150, 30, -150); değerler 1. motora göre."""
    angles = [90, -90, -30, 150, 30, -150]
    return [0.5 + top * by_angle[round(abs((a - 90 + 180) % 360 - 180) / 60)] for a in angles]


def test_hexacopter_motor_fault_and_payload_offset_differ() -> None:
    """Altı motorda zayıf motoru komşuları da telafi eder; yük kayınca ise açıyla orantılı bir desen oluşur."""
    weak = _hover_motors(_six(0.12, [1.0, 0.25, 0.25, -0.5]), FRAME_CLASS=2.0)
    assert [f.title for f in _run("motors", weak)] == ["Motor 1 sürekli yüksek çalışıyor"]
    offset = _hover_motors(_six(0.08, [1.0, 0.5, -0.5, -1.0]), FRAME_CLASS=2.0)
    assert _run("motors", offset) == []
    big = _hover_motors(_six(0.15, [1.0, 0.5, -0.5, -1.0]), FRAME_CLASS=2.0)
    assert [(f.code, f.severity, f.title) for f in _run("motors", big)] == [
        ("MOT_IMBALANCE", Severity.WARNING, "Motorlar arasında büyük fark var")
    ]


def test_esc_rpm_difference_of_a_shifted_payload_is_not_an_esc_fault() -> None:
    def esc(rpm: list[float]) -> pd.DataFrame:
        rows = [pd.DataFrame({"inst": k, "rpm": v}, index=T) for k, v in enumerate(rpm)]
        return pd.concat(rows).sort_index(kind="stable")

    assert _codes(_run("esc", _base_log(esc=esc([6000, 5000, 6000, 5000])))) == set()
    assert _codes(_run("esc", _base_log(esc=esc([6000, 5000, 5000, 5000])))) == {"ESC_RPM_IMBALANCE"}
    assert _codes(_run("esc", _base_log(esc=esc([4000, 5000, 5000, 5000])))) == {"ESC_RPM_IMBALANCE"}


@pytest.mark.parametrize(
    ("command", "reported"), [(1600.0, True), (1100.0, False), (None, False)]
)  # çalışması isteniyor / en düşük devir isteniyor / o çıkış motor değil (kullanılmayan ESC kanalı)
def test_motor_that_never_spins_in_flight_is_reported(command: float | None, reported: bool) -> None:
    """Altı motorlu araç bir motoru hiç dönmeden de uçabilir; ESC'si uçuş boyunca 0 devir bildirir."""
    rows = [
        pd.DataFrame({"inst": k, "rpm": 0.0 if k == 3 else 5000.0, "temp": 40.0}, index=T) for k in range(6)
    ]
    motors = pd.DataFrame({f"m{k}": 1500.0 for k in range(1, 7)}, index=T)
    log = _base_log(esc=pd.concat(rows).sort_index(kind="stable"), motors=motors)
    if command is None:
        log.motors = motors.drop(columns="m4")
    else:
        motors["m4"] = command
    found = [f for f in _run("esc", log) if f.code == "ESC_RPM_DROPOUT"]
    assert bool(found) is reported and all(f.metrics["motors"] == [4] for f in found)
    assert all("hiç dönmedi" in f.title and "düştü" not in f.title for f in found)


def _modes(*items: tuple[float, str]) -> list[dict[str, Any]]:
    return [{"t": t, "type": "mode", "mode": mode} for t, mode in items]


@pytest.mark.parametrize(
    ("vehicle", "mode", "tracked"),
    [("copter", "ACRO", False), ("copter", "FLIP", False), ("copter", "MANUAL", True), ("copter", "LOITER", True),
     ("plane", "MANUAL", False), ("plane", "STABILIZE", False), ("plane", "TRAINING", False),
     ("plane", "FBWA", True), ("plane", "AUTO", True)],
)  # fmt: skip
def test_tracking_error_is_judged_only_in_modes_with_an_angle_target(
    vehicle: str, mode: str, tracked: bool
) -> None:
    """Uçakta MANUAL/STABILIZE'da pilot kanadı doğrudan yatırır, kayıttaki hedef bununla ilgisizdir.

    PX4 multikopterinde ise MANUAL adı açı kontrollü moda aittir.
    """
    from fla.compare import key_metrics

    bank = np.where((T > 30) & (T < 60), 30.0, 0.0)
    att = pd.DataFrame({"roll": bank, "pitch": 0.0, "yaw": 0.0, "des_roll": 0.0, "des_pitch": 0.0}, index=T)
    log = _base_log(attitude=att, vehicle_type=vehicle)
    log.events = sorted([*log.events, *_modes((0.0, "LOITER"), (25.0, mode), (65.0, "LOITER"))], key=lambda e: e["t"])  # fmt: skip
    assert ("ATT_TRACKING_ERROR" in _codes(_run("attitude", log))) is tracked
    error = key_metrics(analyze_flight(log, CFG))["att_err"]
    assert error is not None and (error > 5.0) is tracked


@pytest.mark.parametrize(("mode", "reported"), [("MANUAL", False), ("FBWA", True), ("ACRO", True)])
def test_oscillation_without_a_controller_is_not_a_gain_problem(mode: str, reported: bool) -> None:
    """Uçakta MANUAL modda kumanda yüzeylerini pilot sürer; salınım PID kazancından olamaz."""
    fast = np.arange(0, 100, 0.01)
    shake = 60.0 * np.sin(2 * np.pi * 5.0 * fast)  # °/s
    imu = pd.DataFrame({"gyr_x": np.radians(shake), "gyr_y": 0.0, "gyr_z": 0.0}, index=fast)
    att = pd.DataFrame({"roll": 0.0, "pitch": 0.0, "yaw": 0.0}, index=T)
    log = _base_log(attitude=att, imu=imu, vehicle_type="plane")
    log.events = [*_modes((0.0, mode)), *log.events]
    assert ("ATT_OSCILLATION" in _codes(_run("attitude", log))) is reported


@pytest.mark.parametrize(("turn_rate", "reported"), [(40.0, False), (6.0, True)])
def test_yaw_catch_up_time_depends_on_the_size_of_the_turn(turn_rate: float, reported: bool) -> None:
    """Görev noktasında hedef 180° değişince sağlıklı araç da 4-5 sn geriden gelir."""
    target = np.where((T // 20) % 2 == 0, 0.0, 180.0)
    yaw = np.zeros(len(T))
    for i in range(1, len(T)):
        yaw[i] = yaw[i - 1] + np.clip(target[i] - yaw[i - 1], -turn_rate * 0.1, turn_rate * 0.1)
    att = pd.DataFrame({"roll": 0.0, "pitch": 0.0, "yaw": yaw, "des_yaw": target}, index=T)
    assert ("ATT_YAW_TRACKING" in _codes(_run("attitude", _base_log(attitude=att)))) is reported


def test_battery_advice_is_not_a_triggered_failsafe() -> None:
    """PX4 "RETURN ADVISED" dediğinde hiçbir eylem yapmaz: uyarıdır, tetiklenmiş failsafe değildir."""

    def fs(t: float, text: str, advisory: bool) -> dict[str, Any]:
        return {
            "t": t,
            "type": "failsafe",
            "subsys_name": "FAILSAFE_BATT",
            "text": text,
            "advisory": advisory,
        }

    log = _base_log(battery=pd.DataFrame({"voltage": 13.0}, index=T))
    log.params["BAT1_N_CELLS"] = 4
    log.events.append(fs(70.0, "LOW BATTERY, RETURN ADVISED", True))
    f = _finding("events", log, "EVT_FAILSAFE")
    assert f.severity is Severity.WARNING and "eylem" in f.title
    assert "tetiklendi" not in _finding("battery", log, "BAT_LOW_CELL").description
    log.events.append(fs(80.0, "CRITICAL BATTERY, RETURNING TO LAND", False))
    f = _finding("events", log, "EVT_FAILSAFE")
    assert f.severity is Severity.CRITICAL and "LOW BATTERY, RETURN ADVISED" in f.description
    assert "01:20" in _finding("battery", log, "BAT_LOW_CELL").description  # eylem anı


def _oscillating_log(rate_dps: float, hz: float, target_follows: bool = False, **attrs: Any) -> FlightLog:
    """ArduPilot varsayılan kayıt hızları: tutum 10 Hz, jiroskop 25 Hz."""
    ti = np.arange(0, 100, 0.04)
    roll = rate_dps / (2 * np.pi * hz) * np.sin(2 * np.pi * hz * T)
    att = pd.DataFrame({"roll": roll, "pitch": 0.0, "yaw": 0.0, "des_pitch": 0.0, "des_yaw": 0.0}, index=T)
    att["des_roll"] = roll if target_follows else 0.0
    gyr = {"gyr_x": np.radians(rate_dps * np.cos(2 * np.pi * hz * ti)), "gyr_y": 0.0, "gyr_z": 0.0}
    log = _base_log(attitude=att, imu=pd.DataFrame(gyr, index=ti))
    for k, v in attrs.items():
        setattr(log, k, v)
    return log


@pytest.mark.parametrize("hz", [7.3, 14.2, 21.7, 28.6])
def test_oscillation_faster_than_the_log_rate(hz: float) -> None:
    """Varsayılan kayıtta 5 Hz'in üstü tutumda görünmez; jiroskopla tutumun genlik oranı frekansı verir."""
    params = {"ATC_RAT_RLL_P": 0.45, "ATC_RAT_PIT_P": 0.45}
    f = next(
        f for f in _run("attitude", _oscillating_log(60.0, hz, params=params)) if f.code == "ATT_OSCILLATION"
    )
    assert f.severity is Severity.WARNING
    assert f.metrics["osc_freq_hz"] == pytest.approx(hz, rel=0.15)
    assert f.metrics["osc_rate_dps"] == pytest.approx(60, rel=0.15)
    assert "0.450" in f.description and "nan" not in f.description


def test_commanded_or_weak_fast_motion_is_not_oscillation() -> None:
    assert "ATT_OSCILLATION" not in _codes(_run("attitude", _oscillating_log(60.0, 2.6, target_follows=True)))
    assert "ATT_OSCILLATION" not in _codes(_run("attitude", _oscillating_log(12.0, 14.2)))


@pytest.mark.parametrize(
    ("autopilot", "params", "names"),
    [
        ("ardupilot", {"RLL_RATE_P": 0.31, "PTCH_RATE_P": 0.22}, ("RLL_RATE_P=0.310", "PTCH_RATE_P=0.220")),
        ("ardupilot", {}, ()),
        ("px4", {"FW_RR_P": 0.11}, ("FW_RR_P=0.110",)),
    ],
)
def test_oscillation_names_the_gains_of_the_vehicle(
    autopilot: str, params: dict[str, float], names: tuple[str, ...]
) -> None:
    """Sabit kanatta kopter parametresi (``ATC_RAT_RLL_P=nan``) yazılmamalı."""
    log = _oscillating_log(60.0, 14.2, vehicle_type="plane", autopilot=autopilot, params=params)
    f = next(f for f in _run("attitude", log) if f.code == "ATT_OSCILLATION")
    text = f.description + f.recommendation
    assert all(n in f.description for n in names)
    assert "nan" not in text and "ATC_RAT" not in text and "MC_ROLL" not in text


def _hold_log(
    north_mps: float = 0.0, gps_north_mps: float | None = None, lean_south: float = 0.0, jump_m: float = 0.0
) -> FlightLog:
    """20-80 sn arası LOITER'da, kumanda merkezde; konum kuzeye ``north_mps`` hızla ilerler.

    ``gps_north_mps``: alıcının bildirdiği hız (verilmezse konumla uyumlu).
    """
    t = np.arange(0, 100, 0.2)
    moving = np.clip(t - 30, 0, 40)
    north = north_mps * moving + jump_m * (t > 50)
    v = (north_mps if gps_north_mps is None else gps_north_mps) * ((t > 30) & (t < 70))
    gps = {"lat": 41.0 + north / 111_195, "lon": 29.0, "alt": 100.0, "nsats": 14, "hdop": 0.8, "fix_type": 3}
    gps |= {"speed": np.abs(v), "course": np.where(v < 0, 180.0, 0.0)}
    pitch = np.where((T > 25) & (T < 80), lean_south, 0.0)  # burun kuzeyde: burun yukarı = güneye eğim
    att = pd.DataFrame(
        {"roll": 0.0, "pitch": pitch, "yaw": 0.0, "des_roll": 0.0, "des_pitch": pitch}, index=T
    )
    rc = pd.DataFrame(dict.fromkeys(("c1", "c2", "c3", "c4"), 1500.0), index=T)
    log = _base_log(gps=pd.DataFrame(gps, index=t), attitude=att, rcin=rc)
    log.events.insert(1, _mode(20.0, "LOITER", 1))
    log.params["ANGLE_MAX"] = 3000.0
    return log


@pytest.mark.parametrize(("position", "velocity"), [(0.0, -1.1), (1.8, 0.0), (6.0, 4.0)])
def test_gps_position_moving_apart_from_gps_velocity(position: float, velocity: float) -> None:
    """Aldatılan konum yavaşça kayar; otopilot konumu sabit tutarken Doppler hızı gerçek hareketi gösterir."""
    f = _finding("gps_spoofing", _hold_log(position, velocity), "SEC_GPS_POS_VEL_DRIFT")
    assert f.severity is Severity.WARNING
    assert f.metrics["pos_vel_drift_mps"] == pytest.approx(position - velocity, abs=0.1)
    assert f.metrics["pos_vel_drift_bearing_deg"] in (359, 0, 1) and "360°" not in f.description
    assert f.t_start == pytest.approx(30, abs=3) and f.t_end == pytest.approx(70, abs=3)


def test_consistent_motion_or_a_single_jump_is_not_gps_drift_apart() -> None:
    for log in (_hold_log(12.0), _hold_log(jump_m=25.0), _hold_log(0.3, 0.0)):
        assert "SEC_GPS_POS_VEL_DRIFT" not in _codes(_run("gps_spoofing", log))


def test_wind_beyond_the_lean_limit_is_not_spoofing() -> None:
    """Eğim sınırında rüzgâra karşı yatarken sürüklenen araç gerçekten hareket ediyor: aldatma değil."""
    log = _hold_log(3.0, lean_south=30.0)
    assert "SEC_GPS_DRIFT" not in _codes(_run("gps_spoofing", log))
    f = _finding("attitude", log, "ATT_WIND_LIMIT")
    assert f.severity is Severity.WARNING and "sürüklendi" in f.description
    assert f.metrics["wind_drift_mps"] == pytest.approx(3.0, abs=0.2)
    # rüzgâr yönüne yatıyorsa (kontrolcü aracı sürüklemeye çalışıyor) bu rüzgâr değildir
    assert "SEC_GPS_DRIFT" in _codes(_run("gps_spoofing", _hold_log(3.0, lean_south=-30.0)))


@pytest.mark.parametrize(("lean", "warn"), [(28.0, True), (18.0, False), (55.0, False)])  # 55°: kontrol kaybı
def test_holding_position_with_no_lean_left(lean: float, warn: bool) -> None:
    fs = {f.code: f for f in _run("attitude", _hold_log(lean_south=lean))}
    assert ("ATT_WIND_LIMIT" in fs) is warn
    if warn:
        assert "sürüklendi" not in fs["ATT_WIND_LIMIT"].description


def test_motor_balance_is_not_judged_while_leaning_into_the_wind() -> None:
    pwm = pd.DataFrame({"m1": 1700.0, "m2": 1450.0, "m3": 1700.0, "m4": 1450.0}, index=T)
    leaning = _hold_log(lean_south=28.0)
    leaning.motors, leaning.motor_pwm_range = pwm, (1000.0, 2000.0)
    leaning.ctun = leaning.ctun[(leaning.ctun.index > 26) & (leaning.ctun.index < 79)]  # yalnızca eğik kısım
    level = _hold_log()
    level.motors, level.motor_pwm_range = pwm, (1000.0, 2000.0)
    assert "MOT_COG_OFFSET" in _codes(_run("motors", level))
    assert "MOT_COG_OFFSET" not in _codes(_run("motors", leaning))


@pytest.mark.parametrize(("command", "stopped"), [(1150.0, False), (1650.0, True)])
def test_motor_commanded_to_minimum_has_not_stopped(command: float, stopped: bool) -> None:
    """Alçalırken otopilot motoru en düşük devre indirebilir; 0 RPM ancak gaz verilirken motor durmasıdır."""
    t = np.arange(0, 100, 0.1)
    still = (t > 50) & (t < 52)
    esc = pd.concat(
        pd.DataFrame({"inst": k, "rpm": np.where(still & (k == 2), 0.0, 6000.0)}, index=t) for k in range(4)
    ).sort_index(kind="stable")
    motors = pd.DataFrame({f"m{k}": 1500.0 for k in range(1, 5)}, index=T)
    motors.loc[(T > 49.5) & (T < 52.5), "m3"] = command
    log = _base_log(esc=esc, motors=motors, motor_pwm_range=(1000.0, 2000.0))
    assert ("ESC_RPM_DROPOUT" in _codes(_run("esc", log))) is stopped


# ---------------------------------------------------------------------- iniş algılanmadığında yerde geçen süre
def _undetected_landing(alt: np.ndarray, thr: np.ndarray) -> FlightLog:
    """Otopilot kalkışı kaydetmiş, inişi algılayamamış (titreşim, zeminde kayma ...)."""
    log = _base_log()
    log.ctun = pd.DataFrame({"alt": alt, "thr_out": thr}, index=T)
    log.events.append({"t": 10.0, "type": "event", "name": "NOT_LANDED", "text": "kalkış"})
    return log


def test_idle_motors_on_the_ground_are_not_flight() -> None:
    alt = np.interp(T, [10, 20, 60, 70, 100], [0, 10, 10, 0, -1.5]) + 0.5 * np.sin(T)
    log = _undetected_landing(alt, np.where((T > 10) & (T < 70), 0.45, 0.0))
    ((a, b),) = airborne_intervals(log, CFG)
    assert a == pytest.approx(10, abs=1) and b == pytest.approx(72, abs=1)


def test_falling_with_motors_off_is_still_flight() -> None:
    alt = np.interp(T, [10, 30, 60, 80, 100], [0, 200, 200, 0, 0])
    ((a, b),) = airborne_intervals(_undetected_landing(alt, np.where((T > 10) & (T < 60), 0.45, 0.0)), CFG)
    assert a == pytest.approx(10, abs=1) and b == pytest.approx(80, abs=1)


def test_crash_right_after_a_low_throttle_cut_belongs_to_the_flight() -> None:
    """2 m'de motorlar kesilince araç bir saniye içinde yere çarpar; çarpma anı uçuşun parçasıdır."""
    alt = np.interp(T, [10, 12, 60, 60.7], [0, 2, 2, 0])
    ((_, b),) = airborne_intervals(_undetected_landing(alt, np.where((T > 10) & (T < 60), 0.45, 0.0)), CFG)
    assert 61 < b < 63


def test_short_throttle_cut_does_not_split_the_flight() -> None:
    alt = np.interp(T, [10, 20, 80, 90], [0, 10, 10, 0])
    thr = np.where((T > 10) & (T < 90) & ~((T > 50) & (T < 53)), 0.45, 0.0)
    assert len(airborne_intervals(_undetected_landing(alt, thr), CFG)) == 1


def test_esc_rpm_imbalance_ignores_short_disturbances() -> None:
    """Hover'ın dörtte birinde (rüzgâr, zemin teması) bir motor yavaş dönse de gerisinde hepsi eşitse sorun yoktur."""
    t = np.arange(0, 100, 0.1)

    def log(slow: np.ndarray) -> FlightLog:
        return _base_log(
            esc=pd.concat(
                pd.DataFrame({"inst": k, "rpm": np.where(slow & (k == 3), 3000.0, 6000.0)}, index=t)
                for k in range(4)
            ).sort_index(kind="stable")
        )

    assert "ESC_RPM_IMBALANCE" not in _codes(_run("esc", log((t > 60) & (t < 80))))
    assert "ESC_RPM_IMBALANCE" in _codes(_run("esc", log(t > 0)))


# ---------------------------------------------------------------------- ölçüm ve kayıt sorunları araç arızası değildir
@pytest.mark.parametrize("params", [{"BAT_N_CELLS": 3}, {}])
def test_impossible_battery_voltage_is_a_measurement_problem(params: dict[str, float]) -> None:
    """0.5 V'luk paketle uçulamaz: voltaj girişi bağlı değil ya da kalibre edilmemiş."""
    from fla.compare import key_metrics

    log = _base_log(battery=pd.DataFrame({"voltage": 0.52, "current": 5.0}, index=T))
    log.params.update(params)
    (f,) = _run("battery", log)
    assert (f.code, f.severity) == ("BAT_VOLTAGE_INVALID", Severity.INFO)
    assert key_metrics(analyze_flight(log, CFG))["min_cell_v"] is None
    log.ctun = pd.DataFrame({"alt": 0.0, "thr_out": 0.0}, index=T)  # masada USB ile çalışan kart: bulgu yok
    assert _run("battery", log) == []


@pytest.mark.parametrize(
    ("text", "severity"),
    [
        ("[parameters] get: param 65535 invalid", Severity.INFO),
        ("[param] Parameter MNT_MODE_IN not found", Severity.INFO),
        ("[mavlink] vehicle_command_ack lost, generation 1621 -> 1627", Severity.INFO),
        ("[mavlink] [timesync] Time jump detected. Resetting time synchroniser.", Severity.INFO),
        ("[logger] Failed to register ULog file to the hardfault handler (-1)", Severity.INFO),
        ("[navigator] mission check failed", Severity.INFO),
        ("[commander] MANUAL KILL SWITCH OFF", Severity.INFO),
        ("[commander] Manual kill-switch engaged", Severity.WARNING),
        ("[vehicle_air_data] BARO #1 failed:  TIMEOUT!", Severity.WARNING),
        (
            "[vehicle_angular_velocity] unable to find or subscribe to selected sensor (1310988)",
            Severity.WARNING,
        ),
    ],
)
def test_px4_software_messages_do_not_lower_the_score(text: str, severity: Severity) -> None:
    """PX4 parametre, telemetri ve log modüllerinin iç hatalarını da "hata" seviyesinde yazar."""
    error = {"t": 50.0, "type": "error", "subsys_name": "PX4_LOG", "resolved": False}
    log = _base_log()
    log.events = [*log.events, {**error, "text": text}]
    (f,) = [f for f in _run("events", log) if f.code == "EVT_ERROR"]
    assert f.severity is severity and text in f.description
    log.events = [*log.events, {**error, "text": "[mpu6000] FIFO overflow"}]
    found = {f.severity: f.description for f in _run("events", log) if f.code == "EVT_ERROR"}
    assert "FIFO overflow" in found[Severity.WARNING]
    assert (text in found[Severity.WARNING]) is (severity is Severity.WARNING)
