"""Canlı telemetri izleme (fla live): kural motoru, .tlog yeniden oynatma ve UDP akışı."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

from typer.testing import CliRunner

from fla.cli import app
from fla.config import load_config
from fla.live import LiveMonitor, run
from fla.models import Severity
from fla.sim.tlog_writer import TlogWriter

ARMED = 128 | 1


def _flight(path: Path, *, vibe: float = 5.0, cell_v: float = 3.9, gps_fix: int = 3, esc_stop: bool = False,
            gap: bool = False, n: int = 40) -> Path:  # fmt: skip
    """4S quad, 1 Hz telemetri; isteğe bağlı arızalar."""
    w = TlogWriter()
    for i in range(n):
        if gap and 20 <= i < 26:  # 6 sn telemetri kesintisi
            continue
        armed = 3 <= i < n - 2
        w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED if armed else 1)
        w.heartbeat(i + 0.5, sysid=255, compid=190, mav_type=6)
        w.add(i + 0.1, "sys_status", sysid=1, voltage_battery=int(cell_v * 4 * 1000), current_battery=1500,
              battery_remaining=60)  # fmt: skip
        w.add(i + 0.2, "vibration", sysid=1, vibration_x=vibe, vibration_y=vibe, vibration_z=vibe * 1.2,
              clipping_0=0, clipping_1=0, clipping_2=0)  # fmt: skip
        w.add(
            i + 0.3,
            "gps_raw_int",
            sysid=1,
            fix_type=gps_fix,
            satellites_visible=12 if gps_fix >= 3 else 3,
            eph=90,
        )
        rpm = [9000, 9100, 0 if esc_stop and i > 10 else 9050, 8950]
        w.add(i + 0.4, "esc_telemetry_1_to_4", sysid=1, temperature=[40, 41, 42, 40], voltage=[0] * 4,
              current=[0] * 4, totalcurrent=[0] * 4, rpm=rpm if armed else [0] * 4, count=[0] * 4)  # fmt: skip
        w.add(i + 0.6, "attitude", sysid=1, roll=0.05, pitch=-0.03)
    w.add(15.0, "statustext", sysid=1, severity=2, text=b"PreArm: Compass not healthy")
    return w.save(path)


def _codes(mon: LiveMonitor) -> set[str]:
    return {a.code for a in mon.alerts}


def test_healthy_flight_only_info(tmp_path: Path) -> None:
    w = TlogWriter()
    for i in range(30):
        w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED if 3 <= i < 28 else 1, signed=True)
        w.add(i + 0.1, "sys_status", sysid=1, signed=True, voltage_battery=16000, current_battery=900,
              battery_remaining=80)  # fmt: skip
        w.add(i + 0.2, "vibration", sysid=1, signed=True, vibration_x=4.0, vibration_y=4.0, vibration_z=6.0)
    mon = run(str(w.save(tmp_path / "ok.tlog")), load_config())
    assert _codes(mon) == {"LIVE_ARMED", "LIVE_DISARMED"}
    assert mon.state["cells"] == 4 and mon.state["cell_v"] == 4.0


def test_replay_detects_faults(tmp_path: Path) -> None:
    p = _flight(tmp_path / "bad.tlog", vibe=45.0, cell_v=3.4, gps_fix=1, esc_stop=True, gap=True)
    mon = run(str(p), load_config())
    codes = _codes(mon)
    assert {"LIVE_VIB_HIGH", "LIVE_BAT_LOW", "LIVE_GPS_BAD", "LIVE_ESC_DROPOUT", "LIVE_STATUSTEXT"} <= codes
    assert {"LIVE_LINK_LOST", "LIVE_LINK_RESTORED", "LIVE_UNSIGNED"} <= codes
    lost = next(a for a in mon.alerts if a.code == "LIVE_LINK_LOST")
    assert lost.severity is Severity.CRITICAL  # arm'lıyken kopma kritik
    # aynı uyarı bekleme süresi içinde tekrar edilmez
    assert sum(a.code == "LIVE_VIB_HIGH" for a in mon.alerts) == 2  # 40 sn uçuş, 30 sn bekleme


def test_rules_ignore_ground_and_other_systems(tmp_path: Path) -> None:
    w = TlogWriter()
    for i in range(20):
        w.heartbeat(i, sysid=1, mav_type=2, base_mode=1)  # hiç arm edilmiyor
        w.add(i + 0.2, "vibration", sysid=1, vibration_x=90.0, vibration_y=90.0, vibration_z=90.0)
        w.heartbeat(i + 0.3, sysid=2, mav_type=2, base_mode=ARMED)  # başka araç
        w.add(i + 0.4, "sys_status", sysid=2, voltage_battery=12800, current_battery=0, battery_remaining=5)
    mon = run(str(w.save(tmp_path / "g.tlog")), load_config())
    assert not _codes(mon) & {"LIVE_VIB_CRITICAL", "LIVE_VIB_HIGH", "LIVE_BAT_LOW", "LIVE_BAT_CRITICAL"}
    assert mon.state["sysid"] == 1 and "voltage" not in mon.state


def test_px4_vibration_scale(tmp_path: Path) -> None:
    w = TlogWriter()
    for i in range(10):
        w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED, autopilot=12)
        w.add(i + 0.2, "vibration", sysid=1, vibration_x=14.0, vibration_y=3.0, vibration_z=3.0)
    mon = run(str(w.save(tmp_path / "px4.tlog")), load_config())
    assert mon.state["autopilot"] == "px4" and "LIVE_VIB_HIGH" in _codes(mon)  # PX4 eşiği 10 m/s²


def test_udp_stream_and_record(tmp_path: Path) -> None:
    from pymavlink import mavutil

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    stop = threading.Event()

    def sender() -> None:
        out = mavutil.mavlink_connection(f"udpout:127.0.0.1:{port}", source_system=1, source_component=1)
        while not stop.is_set():
            out.mav.heartbeat_send(2, 3, ARMED, 0, 4)
            out.mav.sys_status_send(0, 0, 0, 0, 13200, 1000, 20, 0, 0, 0, 0, 0, 0)  # 4S, 3.3 V/hücre
            time.sleep(0.1)
        out.close()

    th = threading.Thread(target=sender, daemon=True)
    th.start()
    rec = tmp_path / "rec.tlog"
    try:
        mon = run(f"udpin:127.0.0.1:{port}", load_config(), duration_s=2.5, record=str(rec))
    finally:
        stop.set()
        th.join(2)
    assert mon.state.get("sysid") == 1 and mon.armed
    assert "LIVE_BAT_LOW" in _codes(mon) or "LIVE_BAT_CRITICAL" in _codes(mon)
    assert rec.stat().st_size > 100
    from fla.security.tlog_audit import audit_tlog

    assert audit_tlog(rec).vehicles == {1: "quadrotor"}  # kayıt fla tlog ile okunabilir


def test_cli_live_json_and_exit_code(tmp_path: Path) -> None:
    p = _flight(tmp_path / "bad.tlog", vibe=45.0, esc_stop=True)
    res = CliRunner().invoke(app, ["live", str(p), "--json"])
    assert res.exit_code == 2, res.output  # kritik uyarı (ESC durması)
    rows = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
    assert {"LIVE_VIB_HIGH", "LIVE_ESC_DROPOUT"} <= {r["code"] for r in rows}
    ok = _flight(tmp_path / "ok.tlog")
    res = CliRunner().invoke(app, ["live", str(ok)])
    assert "paket işlendi" in res.output
