"""Sensör sağlığı: otopilotun sağlık bayrakları (sürümlere göre değişen adlarıyla) ve donmuş IMU değerleri."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fla.models import AnalysisResult, Finding, Severity
from fla.parsers import load_log
from fla.pipeline import analyze_flight
from fla.sim.dataflash_writer import DataFlashWriter
from fla.sim.ulog_writer import ULogWriter

T = np.arange(0, 100, 0.1)
US = (T * 1e6).astype(np.int64)
ALT = np.clip(np.minimum((T - 10) * 5, (90 - T) * 5), 0, 30)
FAULT = (T > 40) & (T < 60)
OK = np.ones(len(T), dtype=bool)


def _bin(path: Path, sensors: Callable[[DataFlashWriter], None], params: dict[str, float] | None = None,
         errors: tuple[tuple[float, int, int], ...] = ()) -> AnalysisResult:  # fmt: skip
    """10-90 sn arası uçan ArduCopter logu; ``sensors`` sınanan sensör mesajlarını ekler."""
    w = DataFlashWriter()
    w.add_format("MSG", "QZ", "TimeUS,Message")
    w.add_format("PARM", "QNf", "TimeUS,Name,Value")
    w.add_format("ARM", "QB", "TimeUS,ArmState")
    w.add_format("ERR", "QBB", "TimeUS,Subsys,ECode")
    w.add_format("CTUN", "Qff", "TimeUS,Alt,ThO")
    w.add_record("MSG", TimeUS=0, Message="ArduCopter V4.6.2 (abcdef12)")
    for name, value in (params or {}).items():
        w.add_record("PARM", TimeUS=0, Name=name, Value=value)
    w.add_records("CTUN", {"TimeUS": US, "Alt": ALT, "ThO": np.where(ALT > 0, 0.4, 0.0)})
    w.add_record("ARM", TimeUS=9_000_000, ArmState=1)
    w.add_record("ARM", TimeUS=95_000_000, ArmState=0)
    for t, sub, code in errors:
        w.add_record("ERR", TimeUS=int(t * 1e6), Subsys=sub, ECode=code)
    sensors(w)
    return analyze_flight(load_log(w.write(path), use_cache=False))


def _sensor(res: AnalysisResult) -> dict[str, Finding]:
    return {f.code: f for f in res.findings if f.code.startswith("SENSOR_")}


@pytest.mark.parametrize(
    ("messages", "columns", "flag", "code"),
    [
        (
            ("BARO", "BAR2"),
            "Alt,Press",
            "Health",
            "SENSOR_BARO_FAIL",
        ),  # 4.0 öncesi: her sensörün kendi mesajı
        (("BARO", "BARO"), "Alt,Press", "Health", "SENSOR_BARO_FAIL"),
        (("BARO", "BARO"), "Alt,Press", "H", "SENSOR_BARO_FAIL"),  # 2025'ten beri
        (("MAG", "MAG2"), "MagX,MagY", "Health", "SENSOR_MAG_FAIL"),
        (("IMU", "IMU2"), "AccX,AccY", "AcHlt", "SENSOR_ACCEL_FAIL"),  # 2017 öncesi
        (("IMU", "IMU"), "AccX,AccY", "AH", "SENSOR_ACCEL_FAIL"),
        (("IMU", "IMU2"), "GyrX,GyrY", "GyHlt", "SENSOR_GYRO_FAIL"),
        (("IMU", "IMU"), "GyrX,GyrY", "GH", "SENSOR_GYRO_FAIL"),
    ],
)
def test_health_flags_of_every_firmware_generation(
    tmp_path: Path, messages: tuple[str, str], columns: str, flag: str, code: str
) -> None:
    def sensors(w: DataFlashWriter) -> None:
        shared = messages[0] == messages[1]
        for name in dict.fromkeys(messages):
            w.add_format(name, "Q" + "B" * shared + "ffB", f"TimeUS,{'I,' * shared}{columns},{flag}")
        for k, name in enumerate(messages):
            values = {c: np.sin(T + k) for c in columns.split(",")}
            w.add_records(name, {"TimeUS": US, "I": k, **values, flag: OK if k == 0 else ~FAULT} if shared
                          else {"TimeUS": US, **values, flag: OK if k == 0 else ~FAULT})  # fmt: skip

    found = _sensor(_bin(tmp_path / "s.bin", sensors))
    assert set(found) == {code}
    f = found[code]
    assert (f.metrics["sensors"], f.metrics["installed"]) == ([2], 2)
    assert f.t_start == pytest.approx(40, abs=0.3) and f.t_end == pytest.approx(60, abs=0.3)


def test_empty_imu_slot_is_not_a_frozen_imu(tmp_path: Path) -> None:
    """Sağlık bayrağı olmayan eski sürümlerde takılı olmayan IMU'nun değerleri uçuş boyunca sabittir."""

    def sensors(w: DataFlashWriter) -> None:
        for k, message in enumerate(("IMU", "IMU2")):
            w.add_format(message, "Qffffff", "TimeUS,GyrX,GyrY,GyrZ,AccX,AccY,AccZ")
            noise = np.where(FAULT, 0.0, np.sin(T * 7)) if k == 0 else 0.0
            w.add_records(
                message, {"TimeUS": US, **{f"{a}{x}": noise for a in ("Gyr", "Acc") for x in "XYZ"}}
            )

    found = _sensor(_bin(tmp_path / "i.bin", sensors))
    assert set(found) == {"SENSOR_ACCEL_FAIL", "SENSOR_GYRO_FAIL"}
    assert {(tuple(f.metrics["sensors"]), f.metrics["installed"]) for f in found.values()} == {((1,), 1)}
    assert all("dondu" in f.description and "yedek kalmadı" in f.description for f in found.values())


def _compasses(*healthy: np.ndarray) -> Callable[[DataFlashWriter], None]:
    def sensors(w: DataFlashWriter) -> None:
        w.add_format("MAG", "QBhhhB", "TimeUS,I,MagX,MagY,MagZ,Health")
        for k, ok in enumerate(healthy):
            w.add_records("MAG", {"TimeUS": US, "I": k, "MagX": 200, "MagY": 50, "MagZ": -400, "Health": ok})

    return sensors


def test_corrupted_record_is_not_a_backup_sensor(tmp_path: Path) -> None:
    """Numarası bozulmuş tek bir kayıt, araçta çalışan ikinci bir pusula varmış gibi gösterir."""

    def sensors(w: DataFlashWriter) -> None:
        _compasses(~FAULT)(w)
        w.add_record("MAG", TimeUS=50_000_000, I=200, MagX=1, MagY=1, MagZ=1, Health=1)

    f = _sensor(_bin(tmp_path / "g.bin", sensors))["SENSOR_MAG_FAIL"]
    assert f.metrics["installed"] == 1 and f.severity is Severity.CRITICAL


def test_unused_compass_is_neither_a_fault_nor_a_backup(tmp_path: Path) -> None:
    """COMPASS_USE2 = 0 olan pusulayı otopilot kullanmaz: bozulması önemsizdir, birincinin yedeği de değildir."""
    off = {"COMPASS_USE2": 0.0}
    assert not _sensor(_bin(tmp_path / "a.bin", _compasses(OK, ~FAULT), off))
    with_backup = _sensor(_bin(tmp_path / "b.bin", _compasses(~FAULT, OK)))["SENSOR_MAG_FAIL"]
    without = _sensor(_bin(tmp_path / "c.bin", _compasses(~FAULT, OK), off))["SENSOR_MAG_FAIL"]
    assert (with_backup.severity, without.severity) == (Severity.WARNING, Severity.CRITICAL)
    assert "yedek kalmadı" in without.description and "yedek kalmadı" not in with_backup.description


def test_unhealthy_compass_is_not_charged_twice(tmp_path: Path) -> None:
    """Birincil pusula bozulunca ArduPilot ayrıca ERR COMPASS(3) kod 4 yazar: aynı olay iki bulgu olmamalı."""
    res = _bin(tmp_path / "e.bin", _compasses(~FAULT, OK), errors=((40.1, 3, 4), (60.1, 3, 0)))
    assert _sensor(res) and "EVT_ERROR" not in {f.code for f in res.findings}
    alone = _bin(tmp_path / "f.bin", _compasses(OK, OK), errors=((40.1, 3, 4), (40.3, 3, 0)))
    assert not _sensor(alone) and "EVT_ERROR" in {f.code for f in alone.findings}


def test_fault_is_highlighted_in_both_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Arıza aralığı, etkisinin görüldüğü grafikte (barometre: irtifa) işaretlenir."""
    from matplotlib.axes import Axes

    from fla.config import load_config
    from fla.report.pdf import render_pdf
    from fla.report.plots import PLOTS, all_figures

    def sensors(w: DataFlashWriter) -> None:
        w.add_format("BARO", "QffB", "TimeUS,Alt,Press,Health")
        w.add_records("BARO", {"TimeUS": US, "Alt": ALT, "Press": 1e5, "Health": ~FAULT})

    res = _bin(tmp_path / "h.bin", sensors)
    assert set(_sensor(res)["SENSOR_BARO_FAIL"].plot_hint) <= set(PLOTS)
    shapes = all_figures(res, load_config())["overview"].layout.shapes
    assert [s.x0 for s in shapes if s.type == "rect"] == [pytest.approx(40, abs=0.3)]
    spans: list[float] = []
    monkeypatch.setattr(Axes, "axvspan", lambda self, a, b, **kw: spans.append(a))
    assert render_pdf(res).startswith(b"%PDF") and spans == [pytest.approx(40, abs=0.3)]


def test_log_without_health_flags_says_so(tmp_path: Path) -> None:
    res = _bin(tmp_path / "n.bin", lambda w: None)
    assert "sensors" not in res.analyzers_run and "sağlık" in res.analyzers_skipped["sensors"]


def _ulg(path: Path, topics: dict[str, dict[str, Any]]) -> AnalysisResult:
    w = ULogWriter()
    us = US + 1_000_000
    w.add_format("vehicle_local_position", [("uint64_t", "timestamp"), ("float", "z")])
    w.add_data("vehicle_local_position", {"timestamp": us, "z": -ALT})
    w.add_format("vehicle_status", [("uint64_t", "timestamp"), ("uint8_t", "arming_state"), ("uint8_t", "vehicle_type")])  # fmt: skip
    w.add_data("vehicle_status", {"timestamp": us, "arming_state": np.where((T > 9) & (T < 95), 2, 1), "vehicle_type": 1})  # fmt: skip
    for name, fields in topics.items():
        kinds = {"priority": "uint8_t[4]", "device_ids": "uint32_t[4]"}
        types = [(next((v for end, v in kinds.items() if k.endswith(end)), "bool[4]"), k) for k in fields]
        w.add_format(name, [("uint64_t", "timestamp"), *types])
        columns = {k: np.column_stack([np.broadcast_to(v, len(T)) for v in per]) for k, per in fields.items()}
        w.add_data(name, {"timestamp": us, **columns})
    return analyze_flight(load_log(w.write(path), use_cache=False))


def test_px4_sensor_status(tmp_path: Path) -> None:
    """PX4 her tür için dört yer ayırır; boş yer hep sağlıksızdır, önceliği 0 olan sensör kullanılmaz."""
    imu = {
        "accel_healthy": [OK, ~FAULT, 0, 0],
        "accel_priority": [50, 50, 0, 0],
        "gyro_healthy": [OK, OK, 0, 0],
        "gyro_priority": [50, 50, 0, 0],
    }
    mag = {"healthy": [~FAULT, ~FAULT, 0, 0], "priority": [75, 0, 0, 0]}
    found = _sensor(_ulg(tmp_path / "p.ulg", {"sensors_status_imu": imu, "sensors_status_mag": mag}))
    assert set(found) == {"SENSOR_ACCEL_FAIL", "SENSOR_MAG_FAIL"}
    assert found["SENSOR_ACCEL_FAIL"].metrics["sensors"] == [2]
    assert (found["SENSOR_MAG_FAIL"].metrics["sensors"], found["SENSOR_MAG_FAIL"].severity) == ([1], Severity.CRITICAL)  # fmt: skip
    imu["accel_healthy"] = [OK, OK, 0, 0]
    assert not _sensor(_ulg(tmp_path / "q.ulg", {"sensors_status_imu": imu}))


def test_px4_sensor_broken_since_boot(tmp_path: Path) -> None:
    """Hiç sağlıklı olmayan yerde aygıt numarası varsa sensör takılıdır ve açılıştan beri bozuktur."""
    imu = {"gyro_healthy": [OK, 0, 0, 0], "gyro_device_ids": [1310988, 2490378, 0, 0]}
    f = _sensor(_ulg(tmp_path / "b.ulg", {"sensors_status_imu": imu}))["SENSOR_GYRO_FAIL"]
    assert (f.metrics["sensors"], f.metrics["installed"]) == ([2], 2) and f.severity is Severity.CRITICAL
