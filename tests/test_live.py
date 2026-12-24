"""Canlı telemetri izleme (fla live): kural motoru, .tlog yeniden oynatma ve UDP akışı."""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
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


# ---------------------------------------------------------------------- araç tipine göre kurallar
def _esc(w: TlogWriter, t: float, name: str, rpm: list[int], temp: list[int]) -> None:
    w.add(t, name, sysid=1, temperature=temp, voltage=[0] * 4, current=[0] * 4, totalcurrent=[0] * 4,
          rpm=rpm, count=[0] * 4)  # fmt: skip


def test_hexa_without_esc_7_and_8_is_not_a_dropout(tmp_path: Path) -> None:
    """ArduPilot ESC telemetrisini dörtlü gruplar halinde gönderir; olmayan ESC'ler sıfır görünür."""
    w = TlogWriter()
    for i in range(15):
        w.heartbeat(i, sysid=1, mav_type=13, base_mode=ARMED)
        _esc(w, i + 0.1, "esc_telemetry_1_to_4", [9000] * 4, [40] * 4)
        _esc(w, i + 0.2, "esc_telemetry_5_to_8", [9000, 9000, 0, 0], [40, 40, 0, 0])
    mon = run(str(w.save(tmp_path / "hexa.tlog")), load_config())
    assert "LIVE_ESC_DROPOUT" not in _codes(mon)
    assert set(mon.state["esc_rpm"]) == {1, 2, 3, 4, 5, 6}


def test_dropout_beyond_eight_escs(tmp_path: Path) -> None:
    w = TlogWriter()
    for i in range(15):
        w.heartbeat(i, sysid=1, mav_type=29, base_mode=ARMED)
        for name in ("esc_telemetry_1_to_4", "esc_telemetry_5_to_8"):
            _esc(w, i + 0.1, name, [9000] * 4, [40] * 4)
        _esc(w, i + 0.2, "esc_telemetry_9_to_12", [9000, 9000, 9000, 0 if i > 8 else 9000], [40] * 4)
    mon = run(str(w.save(tmp_path / "dodeca.tlog")), load_config())
    drop = [a for a in mon.alerts if a.code == "LIVE_ESC_DROPOUT"]
    assert len(drop) == 1 and "12" in drop[0].message


def _servo(w: TlogWriter, t: float, values: list[int], port: int = 0) -> None:
    w.add(t, "servo_output_raw", sysid=1, time_usec=int(t * 1e6), port=port,
          **{f"servo{k + 1}_raw": v for k, v in enumerate(values)})  # fmt: skip


def test_motor_saturation_follows_the_vehicle_type(tmp_path: Path) -> None:
    def codes(mav_type: int, values: list[int], extra: bool = False) -> set[str]:
        w = TlogWriter()
        for i in range(20):
            w.heartbeat(i, sysid=1, mav_type=mav_type, base_mode=ARMED)
            _servo(w, i + 0.1, values)
            if extra:  # 17-32. kanallar ayrı mesajda (port 1) gelir
                _servo(w, i + 0.2, [0] * 8, port=1)
        return _codes(run(str(w.save(tmp_path / f"s{mav_type}.tlog")), load_config()))

    high = [1500, 1500, 1500, 1500, 1500, 1990, 1500, 1500]
    assert "LIVE_MOT_SATURATION" in codes(13, high)  # altı motorun altıncısı
    assert "LIVE_MOT_SATURATION" not in codes(2, high)  # dört motorluda 6. kanal başka bir servo
    assert "LIVE_MOT_SATURATION" in codes(13, high, extra=True)
    # sabit kanatta 1-4. kanallar kanatçık/irtifa dümeni: motor doyumu değil
    assert "LIVE_MOT_SATURATION" not in codes(1, [1990, 1990, 1500, 1500, 0, 0, 0, 0])


def test_no_gps_alarm_without_a_gps(tmp_path: Path) -> None:
    """GPS'siz araçta (fix_type hep 0) alarm yok; uçuşta GPS bağlantısı koparsa alarm var."""

    def codes(fix: list[int]) -> set[str]:
        w = TlogWriter()
        for i, f in enumerate(fix):
            w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED)
            w.add(i + 0.3, "gps_raw_int", sysid=1, fix_type=f, satellites_visible=12 if f > 2 else 0, eph=90)
        return _codes(run(str(w.save(tmp_path / "gps.tlog")), load_config()))

    assert "LIVE_GPS_BAD" not in codes([0] * 15)
    assert "LIVE_GPS_BAD" in codes([3] * 6 + [0] * 9)
    assert "LIVE_GPS_BAD" in codes([1] * 15)


def test_telemetry_before_the_first_heartbeat_is_ignored(tmp_path: Path) -> None:
    """Aracın kim olduğu belli olmadan gelen veri başka bir araca ait olabilir."""
    w = TlogWriter()
    w.add(0.0, "sys_status", sysid=7, voltage_battery=50400, current_battery=0, battery_remaining=5)
    for i in range(1, 10):
        w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED)
        w.add(i + 0.1, "sys_status", sysid=1, voltage_battery=15800, current_battery=0, battery_remaining=80)
    mon = run(str(w.save(tmp_path / "other.tlog")), load_config())
    assert mon.state["cells"] == 4 and "LIVE_BAT_CRITICAL" not in _codes(mon)


def test_link_loss_on_a_noisy_line(tmp_path: Path) -> None:
    """Hatta yalnızca çöp bayt akarken de bağlantı kaybı bildirilir."""
    from pymavlink import mavutil

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    stop = threading.Event()

    def sender() -> None:
        out = mavutil.mavlink_connection(f"udpout:127.0.0.1:{port}", source_system=1, source_component=1)
        t0 = time.time()
        while not stop.is_set():
            if time.time() - t0 < 1.0:
                out.mav.heartbeat_send(2, 3, ARMED, 0, 4)
            else:
                out.write(b"\x55\xaa\x13" * 20)
            time.sleep(0.01)
        out.close()

    th = threading.Thread(target=sender, daemon=True)
    th.start()
    cfg = load_config()
    cfg["live"]["heartbeat_timeout_s"] = 0.7
    try:
        mon = run(f"udpin:127.0.0.1:{port}", cfg, duration_s=3.0)
    finally:
        stop.set()
        th.join(2)
    assert "LIVE_LINK_LOST" in _codes(mon)


def test_supply_voltage_limits_come_from_the_settings(tmp_path: Path) -> None:
    def alerts(vcc_mv: int) -> list[str]:
        w = TlogWriter()
        for i in range(5):
            w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED)
            w.add(i + 0.1, "power_status", sysid=1, Vcc=vcc_mv, Vservo=0, flags=0)
        cfg = load_config()
        cfg["power"]["vcc_min"] = 4.9
        mon = run(str(w.save(tmp_path / f"v{vcc_mv}.tlog")), cfg)
        return [a.message for a in mon.alerts if a.code == "LIVE_VCC"]

    assert alerts(5370) == []  # yaygın güç modülü
    assert alerts(1990) == []  # kart bu voltajda çalışamaz: hat ölçülmüyor
    assert "4.85 V" in alerts(4850)[0] and "4.9–5.5 V" in alerts(4850)[0]


@pytest.mark.parametrize(("command", "stopped"), [(1150, False), (1650, True)])
def test_motor_commanded_to_minimum_is_not_a_live_dropout(
    tmp_path: Path, command: int, stopped: bool
) -> None:
    w = TlogWriter()
    for i in range(15):
        w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED)
        _servo(w, i + 0.1, [1500, 1500, command if i > 8 else 1500, 1500])
        _esc(w, i + 0.2, "esc_telemetry_1_to_4", [9000, 9000, 0 if i > 8 else 9000, 9000], [40] * 4)
    mon = run(str(w.save(tmp_path / "min.tlog")), load_config())
    assert ("LIVE_ESC_DROPOUT" in _codes(mon)) is stopped


def test_tricopter_tail_motor_uses_the_fourth_output(tmp_path: Path) -> None:
    """Tricopterin motorları 1, 2 ve 4. çıkıştadır; 4. motora en düşük devir komutu 3. motora ait sayılmamalı."""
    w = TlogWriter()
    for i in range(15):
        w.heartbeat(i, sysid=1, mav_type=15, base_mode=ARMED)
        _servo(w, i + 0.1, [1500, 1500, 0, 1100 if i > 8 else 1500])
        _esc(w, i + 0.2, "esc_telemetry_1_to_4", [9000, 9000, 0, 0 if i > 8 else 9000], [40, 40, 0, 40])
    assert "LIVE_ESC_DROPOUT" not in _codes(run(str(w.save(tmp_path / "tri.tlog")), load_config()))


# ---------------------------------------------------------------------- yavaş ve eksik akışlar
def _px4_radio(tmp_path: Path, vibe: list[float], ratio: float = 0.2) -> set[str]:
    """PX4'ün telsiz bağlantısında varsayılan hızları: VIBRATION 0.1 Hz, ESTIMATOR_STATUS 0.5 Hz."""
    w = TlogWriter()
    for i in range(10 * len(vibe)):
        w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED, autopilot=12)
        if i % 2 == 0:
            w.add(i + 0.1, "estimator_status", sysid=1, vel_ratio=ratio, pos_horiz_ratio=0.1)
        if i % 10 == 0:
            v = vibe[i // 10]
            w.add(i + 0.2, "vibration", sysid=1, vibration_x=v, vibration_y=v, vibration_z=v)
    return _codes(run(str(w.save(tmp_path / "radio.tlog")), load_config()))


def test_px4_radio_rates_still_raise_alerts(tmp_path: Path) -> None:
    codes = _px4_radio(tmp_path, [14.0] * 4, ratio=1.6)
    assert {"LIVE_VIB_HIGH", "LIVE_EKF"} <= codes


def test_one_high_sample_of_a_slow_stream_is_no_alert(tmp_path: Path) -> None:
    assert not {"LIVE_VIB_HIGH", "LIVE_VIB_CRITICAL"} & _px4_radio(tmp_path, [3.0, 3.0, 80.0, 3.0, 3.0])


def test_gps_alert_does_not_depend_on_exact_timing(tmp_path: Path) -> None:
    """1 Hz mesajlar tam birer saniye arayla gelmez; iki saniyelik pencere yine dolmalı."""
    w = TlogWriter()
    for i in range(20):
        t = i * 1.03
        w.heartbeat(t, sysid=1, mav_type=2, base_mode=ARMED)
        w.add(t + 0.1, "gps_raw_int", sysid=1, fix_type=3 if i < 8 else 1, satellites_visible=12, eph=90)
    assert "LIVE_GPS_BAD" in _codes(run(str(w.save(tmp_path / "gps.tlog")), load_config()))


def _px4_hexa(tmp_path: Path, stopped: set[int], temp_c: float = 45.0) -> LiveMonitor:
    """PX4 ESC verisini ESC_STATUS (devir) ve ESC_INFO (0.01 °C) ile dörtlü gruplar hâlinde gönderir."""
    w = TlogWriter()
    for i in range(15):
        w.heartbeat(i, sysid=1, mav_type=13, base_mode=ARMED, autopilot=12)
        for first in (0, 4):
            real = [first + k < 6 for k in range(4)]
            rpm = [
                0 if not real[k] or (i in stopped and first + k == 2) else 9000 * (-1) ** k for k in range(4)
            ]
            volt = [16.0 if r else 0.0 for r in real]
            # alan sırası ve CRC ek baytı MAVLink common.xml'den: pymavlink bu iki mesajı tanımaz
            w.raw(i + 0.1, 291, struct.pack("<Q4i4f4fB", 0, *rpm, *volt, *[0.0] * 4, first), 10, sysid=1)
            temp = [int(temp_c * 100) if r else 32767 for r in real]
            info = struct.pack("<Q4IH4H4h4B", 0, *[0] * 4, 0, *[0] * 4, *temp, first, 6, 0, 0)
            w.raw(i + 0.2, 290, info, 251, sysid=1)
    return run(str(w.save(tmp_path / "px4esc.tlog")), load_config())


def test_px4_esc_messages(tmp_path: Path) -> None:
    ok = _px4_hexa(tmp_path, stopped=set())
    assert set(ok.state["esc_rpm"]) == {1, 2, 3, 4, 5, 6} == set(ok.state["esc_temp"])
    assert not any(c.startswith("LIVE_ESC") for c in _codes(ok))  # ters dönen motor (eksi devir) durmuş değil
    bad = _px4_hexa(tmp_path, stopped=set(range(8, 15)), temp_c=95.0)
    assert {"LIVE_ESC_DROPOUT", "LIVE_ESC_TEMP_1", "LIVE_ESC_TEMP_6"} <= _codes(bad)
    assert "LIVE_ESC_DROPOUT" not in _codes(_px4_hexa(tmp_path, stopped={8}))  # tek eksik örnek alarm değil


def test_link_without_telemetry_data_is_reported(tmp_path: Path) -> None:
    """Yalnızca heartbeat gelen bağlantıda hiçbir kural çalışmaz; kullanıcı bunu bilmeli."""

    def alerts(data: bool, n: int = 45) -> list[tuple[str, Severity, str]]:
        w = TlogWriter()
        for i in range(n):
            w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED)
            if data:
                w.add(i + 0.1, "sys_status", sysid=1, voltage_battery=16000, current_battery=900)
                w.add(i + 0.2, "gps_raw_int", sysid=1, fix_type=3, satellites_visible=12, eph=90)
        mon = run(str(w.save(tmp_path / "data.tlog")), load_config())
        return [(a.code, a.severity, a.message) for a in mon.alerts if a.code == "LIVE_NO_DATA"]

    blind = alerts(data=False)
    assert blind and blind[0][1] is Severity.WARNING and "--request-hz" in blind[0][2]
    partial = alerts(data=True)
    assert len(partial) == 1 and partial[0][1] is Severity.INFO
    assert "titreşim" in partial[0][2] and "EKF" in partial[0][2] and "batarya" not in partial[0][2]


def test_streams_are_requested_only_on_demand(tmp_path: Path) -> None:
    """ArduPilot veriyi istenince gönderir. ``request_hz`` verilmedikçe araca hiçbir paket gitmez."""
    from pymavlink import mavutil

    def session(request_hz: int | None) -> tuple[LiveMonitor, list[str]]:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        stop, got = threading.Event(), []

        def vehicle() -> None:
            link = mavutil.mavlink_connection(
                f"udpout:127.0.0.1:{port}", source_system=1, source_component=1, dialect="ardupilotmega"
            )
            streaming = False
            while not stop.is_set():
                link.mav.heartbeat_send(2, 3, 1, 0, 3)
                if streaming:
                    link.mav.sys_status_send(0, 0, 0, 100, 16000, 900, 80, 0, 0, 0, 0, 0, 0)
                try:
                    msg = link.recv_match(blocking=True, timeout=0.1)
                except OSError:  # dinleyici henüz açılmadı (ICMP "port kapalı")
                    msg = None
                if msg is not None:
                    got.append(msg.get_type())
                    streaming |= (
                        msg.get_type() == "REQUEST_DATA_STREAM" and msg.req_message_rate == request_hz
                    )
            link.close()

        th = threading.Thread(target=vehicle, daemon=True)
        th.start()
        try:
            return run(f"udpin:127.0.0.1:{port}", load_config(), duration_s=2.0, request_hz=request_hz), got
        finally:
            stop.set()
            th.join(2)

    mon, got = session(4)
    assert set(got) == {"REQUEST_DATA_STREAM"} and mon.state["voltage"] == 16.0
    mon, got = session(None)
    assert got == [] and "voltage" not in mon.state


def test_replay_survives_a_damaged_clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows 3000 yılından sonrasını yerel saate çeviremez; kayıttaki bozuk bir zaman damgası izlemeyi durdurmamalı."""
    real = time.localtime

    def windows_localtime(t: float | None = None) -> time.struct_time:
        if t is not None and t > 32_536_850_399:
            raise OSError(22, "Invalid argument")
        return real(t)

    monkeypatch.setattr(time, "localtime", windows_localtime)
    w = TlogWriter()
    for t in (0, 1, 2, 1e12, 4):
        w.heartbeat(t, sysid=1, mav_type=2, base_mode=ARMED)
    res = CliRunner().invoke(app, ["live", str(w.save(tmp_path / "saat.tlog"))])
    assert "5 paket işlendi" in res.output, res.output[-300:]


def test_cli_live_request_needs_a_live_link(tmp_path: Path) -> None:
    p = _flight(tmp_path / "ok.tlog")
    res = CliRunner().invoke(app, ["live", str(p), "--request-hz", "4"])
    assert res.exit_code == 1 and "yeniden oynat" in res.output


def test_closed_tcp_link_is_reopened_quietly(capsys: pytest.CaptureFixture[str]) -> None:
    """Karşı uç kapanınca izleme sürmeli: kopma bildirilir, yeniden bağlanılır, stdout'a satır yağmaz."""
    from pymavlink.dialects.v20 import ardupilotmega as mav2

    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]
    stop = threading.Event()

    def vehicle() -> None:
        for _ in range(2):  # iki oturum: birincisi 0.6 sn sonra kapanır
            client, _ = server.accept()
            link = mav2.MAVLink(client.makefile("wb", buffering=0), srcSystem=1, srcComponent=1)
            for _ in range(6):
                link.heartbeat_send(2, 3, ARMED, 0, 4)
                time.sleep(0.1)
            client.shutdown(socket.SHUT_RDWR)
            client.close()
            if stop.wait(1.5):
                return

    th = threading.Thread(target=vehicle, daemon=True)
    th.start()
    cfg = load_config()
    cfg["live"]["heartbeat_timeout_s"] = 1.0
    updates: list[int] = []
    try:
        mon = run(
            f"tcp:127.0.0.1:{port}", cfg, duration_s=5.0, on_update=lambda _m, new: updates.append(len(new))
        )
    finally:
        stop.set()
        server.close()
        th.join(3)
    assert {"LIVE_LINK_LOST", "LIVE_LINK_RESTORED"} <= _codes(mon)
    assert len(updates) < 200, "bağlantı kapalıyken beklemeden dönüyor"
    assert capsys.readouterr().out == ""


def test_vehicle_messages_are_not_repeated_and_ground_checks_are_no_emergency(tmp_path: Path) -> None:
    """ArduPilot arm denetimlerini kritik önemle ve saniyede bir gönderir; yerdeyken bu bir acil durum değildir."""
    w = TlogWriter()
    for i in range(20):
        w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED if i >= 10 else 1)
        w.add(i + 0.1, "statustext", sysid=1, severity=2, text=b"PreArm: Need Position Estimate" if i < 10
              else b"GPS Glitch or Compass error")  # fmt: skip
        if i == 5:
            w.add(i + 0.2, "statustext", sysid=1, severity=2, text=b"PreArm: Battery 1 low voltage")
    mon = run(str(w.save(tmp_path / "st.tlog")), load_config())
    got = [(a.severity, a.message) for a in mon.alerts if a.code == "LIVE_STATUSTEXT"]
    assert got == [
        (Severity.WARNING, "Araç mesajı: PreArm: Need Position Estimate"),
        (Severity.WARNING, "Araç mesajı: PreArm: Battery 1 low voltage"),
        (Severity.CRITICAL, "Araç mesajı: GPS Glitch or Compass error"),
    ]


# ---------------------------------------------------------------------- hücre sayısı
def _battery_log(path: Path, volts: list[float], *, armed_from: int = 0, mav_type: int = 2, autopilot: int = 3,
                 cell_mv: list[int] | None = None, params: dict[str, tuple[float, int]] | None = None) -> Path:  # fmt: skip
    """1 Hz heartbeat + SYS_STATUS; isteğe bağlı BATTERY_STATUS hücreleri ve PARAM_VALUE mesajları."""
    w = TlogWriter()
    for i, v in enumerate(volts):
        armed = i >= armed_from
        w.heartbeat(i, sysid=1, mav_type=mav_type, autopilot=autopilot, base_mode=ARMED if armed else 1)
        if i == 0:
            for name, (value, ptype) in (params or {}).items():
                w.add(
                    0.05, "param_value", sysid=1, param_id=name.encode(), param_value=value, param_type=ptype
                )
        if cell_mv is not None:
            w.add(i + 0.08, "battery_status", sysid=1, voltages=(cell_mv + [65535] * 10)[:10],
                  voltages_ext=[0] * 4)  # fmt: skip
        w.add(i + 0.1, "sys_status", sysid=1, voltage_battery=round(v * 1000), current_battery=1500,
              battery_remaining=20)  # fmt: skip
    return w.save(path)


def test_cell_count_from_battery_status_when_joining_mid_flight(tmp_path: Path) -> None:
    p = _battery_log(tmp_path / "c.tlog", [19.5] * 10, cell_mv=[3250] * 6)
    mon = run(str(p), load_config())
    assert mon.state["cells"] == 6 and mon.state["cell_v"] == 3.25
    assert "LIVE_BAT_CRITICAL" in _codes(mon) and "LIVE_BAT_CELLS_UNSURE" not in _codes(mon)


def test_pack_voltage_in_battery_status_is_not_a_cell(tmp_path: Path) -> None:
    # hücre ölçümü olmayan ArduPilot toplam voltajı voltages[0]'a yazar
    p = _battery_log(tmp_path / "p.tlog", [16.0] * 10, cell_mv=[16000])
    assert run(str(p), load_config()).state["cells"] == 4


def test_cell_count_from_params(tmp_path: Path) -> None:
    p = _battery_log(tmp_path / "ap.tlog", [19.5] * 10, params={"BATT_LOW_VOLT": (21.0, 9)})
    assert run(str(p), load_config()).state["cells"] == 6
    # PX4 tamsayı parametreleri float alanına bit olarak yazar
    raw = struct.unpack("<f", struct.pack("<i", 6))[0]
    p = _battery_log(tmp_path / "px4.tlog", [19.5] * 10, autopilot=12, params={"BAT1_N_CELLS": (raw, 6)})
    assert run(str(p), load_config()).state["cells"] == 6
    # ArduPilot varsayılanı 10.5 V, 6S pakette 3S demek değildir
    p = _battery_log(tmp_path / "def.tlog", [24.0] * 10, armed_from=3, params={"BATT_LOW_VOLT": (10.5, 9)})
    assert run(str(p), load_config()).state["cells"] == 6


def test_ambiguous_cell_count_is_reported_not_hidden(tmp_path: Path) -> None:
    mon = run(str(_battery_log(tmp_path / "a.tlog", [19.5] * 60)), load_config())
    unsure = [a for a in mon.alerts if a.code == "LIVE_BAT_CELLS_UNSURE"]
    assert len(unsure) == 1 and unsure[0].severity is Severity.WARNING
    assert "6S" in unsure[0].message and "3.25" in unsure[0].message and "--cells" in unsure[0].message


def test_ambiguous_cell_count_warns_again_when_it_becomes_critical(tmp_path: Path) -> None:
    volts = [21.0] * 40 + [19.5] * 40
    mon = run(str(_battery_log(tmp_path / "d.tlog", volts)), load_config())
    unsure = [a for a in mon.alerts if a.code == "LIVE_BAT_CELLS_UNSURE"]
    assert len(unsure) == 2 and "kritik" in unsure[1].message


def test_critical_ambiguity_is_not_lost_in_cooldown(tmp_path: Path) -> None:
    # ilk uyarıdan 5 sn sonra (30 sn bekleme süresi içinde) voltaj 6S için kritik seviyeye düşüyor
    mon = run(str(_battery_log(tmp_path / "k.tlog", [21.0] * 5 + [19.5] * 10)), load_config())
    unsure = [a for a in mon.alerts if a.code == "LIVE_BAT_CELLS_UNSURE"]
    assert len(unsure) == 2 and "kritik" in unsure[1].message


def test_estimated_cells_grow_when_voltage_rises(tmp_path: Path) -> None:
    # ilk örnek güç verilirken düşük okundu; sonraki voltaj 4S için fiziksel olarak imkânsız
    mon = run(str(_battery_log(tmp_path / "r.tlog", [15.0] + [24.6] * 10, armed_from=5)), load_config())
    assert mon.state["cells"] == 6


@pytest.mark.parametrize("params", [{"BATT_LOW_VOLT": (14.0, 9)}, {}])
def test_unmeasured_voltage_is_not_an_empty_battery(
    tmp_path: Path, params: dict[str, tuple[float, int]]
) -> None:
    """Kalibre edilmemiş veya bağlı olmayan voltaj girişi 0.4 V okur; bu, "hemen inin" denecek bir batarya değildir."""
    mon = run(str(_battery_log(tmp_path / "z.tlog", [0.4] * 20, params=params)), load_config())
    assert not {"LIVE_BAT_CRITICAL", "LIVE_BAT_LOW"} & _codes(mon)
    invalid = [a for a in mon.alerts if a.code == "LIVE_BAT_INVALID"]
    assert len(invalid) == 1 and invalid[0].severity is Severity.INFO and "0.4 V" in invalid[0].message


def test_cli_live_cells_option(tmp_path: Path) -> None:
    p = _battery_log(tmp_path / "o.tlog", [19.5] * 10)
    res = CliRunner().invoke(app, ["live", str(p), "--json", "--cells", "6"])
    codes = {json.loads(line)["code"] for line in res.stdout.splitlines() if line.startswith("{")}
    assert res.exit_code == 2 and "LIVE_BAT_CRITICAL" in codes and "LIVE_BAT_CELLS_UNSURE" not in codes


def test_cell_count_is_not_fooled_by_a_spike_or_an_unplugged_battery(tmp_path: Path) -> None:
    # aktif frenleme dolu 4S'i bir an 17.4 V'a çıkarır: 5S değildir
    spike = run(str(_battery_log(tmp_path / "s.tlog", [16.6] * 5 + [17.4] + [16.5] * 10)), load_config())
    assert spike.state["cells"] == 4 and not {"LIVE_BAT_LOW", "LIVE_BAT_CRITICAL"} & _codes(spike)
    # bir hücresi çökmüş 6S yine altı hücredir (toplam 20.2 V, tek başına 5S gibi görünür)
    weak = run(
        str(_battery_log(tmp_path / "z.tlog", [20.2] * 10, cell_mv=[3600] * 5 + [2200])), load_config()
    )
    assert weak.state["cells"] == 6
    # batarya takılmadan önce ilk hücre alanında 2.3 V'luk boş giriş okunuyor: 1S değildir
    w = TlogWriter()
    for i in range(20):
        volts = 2.3 if i < 5 else 16.0
        w.heartbeat(i, sysid=1, mav_type=2, base_mode=ARMED if i > 8 else 1)
        w.add(
            i + 0.1,
            "battery_status",
            sysid=1,
            voltages=[round(volts * 1000)] + [65535] * 9,
            voltages_ext=[0] * 4,
        )
        w.add(
            i + 0.2,
            "sys_status",
            sysid=1,
            voltage_battery=round(volts * 1000),
            current_battery=0,
            battery_remaining=9,
        )
    assert run(str(w.save(tmp_path / "bos.tlog")), load_config()).state["cells"] == 4


def test_full_battery_seen_before_takeoff_leaves_no_doubt(tmp_path: Path) -> None:
    """Dururken 12.6 V dolu 3S'tir; 4S olsaydı 3.15 V/hücre ile tamamen boş olurdu."""
    waiting = run(
        str(_battery_log(tmp_path / "y.tlog", [12.6] * 5 + [12.0] * 10, armed_from=5)), load_config()
    )
    assert waiting.state["cells"] == 3 and "LIVE_BAT_CELLS_UNSURE" not in _codes(waiting)
    joined = run(str(_battery_log(tmp_path / "u.tlog", [12.6] * 10)), load_config())
    assert "LIVE_BAT_CELLS_UNSURE" in _codes(joined)


# ---------------------------------------------------------------------- hiç dönmeyen motor
def _esc_log(path: Path, mav_type: int, rpm_at: Callable[[int], list[int]], n: int = 20) -> Path:
    """Arm'lı uçuş, 1 Hz; ``rpm_at(i)`` ESC 1..4k devirleri (4'lü mesajlara bölünür)."""
    w = TlogWriter()
    for i in range(n):
        w.heartbeat(i, sysid=1, mav_type=mav_type, base_mode=ARMED)
        rpm = rpm_at(i)
        for k in range(0, len(rpm), 4):
            w.add(i + 0.1 + k / 100, f"esc_telemetry_{k + 1}_to_{k + 4}", sysid=1, temperature=[40] * 4,
                  voltage=[0] * 4, current=[0] * 4, totalcurrent=[0] * 4, rpm=rpm[k : k + 4], count=[0] * 4)  # fmt: skip
    return w.save(path)


def test_motor_that_never_spins_is_reported(tmp_path: Path) -> None:
    p = _esc_log(tmp_path / "q.tlog", 2, lambda i: [5000, 5000, 0, 5000])
    (a,) = [a for a in run(str(p), load_config()).alerts if a.code == "LIVE_ESC_DROPOUT"]
    assert a.message.startswith("Motor 3 durdu")


def test_esc_index_offset_does_not_look_like_dropout(tmp_path: Path) -> None:
    # quad motorları 5-8 numaralı ESC'lerde (ör. AUX çıkışları)
    p = _esc_log(tmp_path / "o.tlog", 2, lambda i: [0] * 4 + [5000] * 4)
    assert "LIVE_ESC_DROPOUT" not in _codes(run(str(p), load_config()))


def test_single_zero_rpm_sample_is_not_dropout(tmp_path: Path) -> None:
    p = _esc_log(tmp_path / "g.tlog", 2, lambda i: [5000, 0 if i == 8 else 5000, 5000, 5000])
    assert "LIVE_ESC_DROPOUT" not in _codes(run(str(p), load_config()))


def test_missing_motor_is_found_on_shifted_esc_numbers(tmp_path: Path) -> None:
    """Motorlar 5-8 numaralı ESC'lerdeyse dönmeyeni de o grupta aranır."""
    p = _esc_log(tmp_path / "k.tlog", 2, lambda i: [0] * 4 + [5000, 5000, 0, 5000])
    (a,) = [a for a in run(str(p), load_config()).alerts if a.code == "LIVE_ESC_DROPOUT"]
    assert a.message.startswith("Motor 7 durdu")


def test_motors_starting_one_after_another_are_not_stopped(tmp_path: Path) -> None:
    w = TlogWriter()
    for i in range(60):  # 10 Hz; motorlar 0.5 sn arayla dönmeye başlıyor
        w.heartbeat(i / 10, sysid=1, mav_type=2, base_mode=ARMED)
        rpm = [5000 if i >= 5 * k else 0 for k in range(4)]
        _esc(w, i / 10 + 0.01, "esc_telemetry_1_to_4", rpm, [40] * 4)
    assert "LIVE_ESC_DROPOUT" not in _codes(run(str(w.save(tmp_path / "sira.tlog")), load_config()))
