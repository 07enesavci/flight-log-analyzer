"""ArduPilot SITL'e bağlanıp tek bir test uçuşu yapar ve arızayı zamanında enjekte eder.

generate_sitl_logs.sh tarafından çağrılır; elle de kullanılabilir:
    python scripts/sitl_flight.py --connect tcp:127.0.0.1:5760 --hover 40 \\
        --param SIM_VIB_MOT_MAX=350 --at 20:SIM_GPS_DISABLE=1

Akış: (önceden) parametreler, GUIDED, arm, 20 m kalkış, LOITER'da bekleme
(--at ile verilen parametreler kalkıştan t saniye sonra uygulanır), LAND, disarm.
"""

from __future__ import annotations

import argparse
import sys
import time

from pymavlink import mavutil


def _kv(s: str) -> tuple[str, float]:
    k, v = s.split("=", 1)
    return k.strip(), float(v)


def set_param(m: mavutil.mavfile, name: str, value: float) -> None:
    m.mav.param_set_send(m.target_system, m.target_component, name.encode(), value,
                         mavutil.mavlink.MAV_PARAM_TYPE_REAL32)  # fmt: skip
    t0 = time.time()
    while time.time() - t0 < 5:
        msg = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
        if msg and msg.param_id.rstrip("\x00") == name:
            return
    print(f"uyarı: {name} onaylanmadı", file=sys.stderr)


def wait_alt(m: mavutil.mavfile, alt: float, timeout: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        msg = m.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=1)
        if msg and msg.relative_alt / 1000 >= alt * 0.95:
            return
    raise TimeoutError("kalkış irtifasına ulaşılamadı")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--connect", default="tcp:127.0.0.1:5760")
    ap.add_argument("--alt", type=float, default=20.0)
    ap.add_argument("--hover", type=float, default=40.0, help="LOITER'da kalma süresi (s)")
    ap.add_argument("--param", action="append", default=[], help="Kalkıştan önce: AD=değer")
    ap.add_argument("--at", action="append", default=[], help="Kalkıştan t sn sonra: t:AD=değer")
    a = ap.parse_args()

    m = mavutil.mavlink_connection(a.connect)
    if m.wait_heartbeat(timeout=60) is None:
        print("SITL'den heartbeat alınamadı", file=sys.stderr)
        return 1
    for p in a.param:
        set_param(m, *_kv(p))
    timed = sorted((float(s.split(":", 1)[0]), *_kv(s.split(":", 1)[1])) for s in a.at)

    # GPS kilidi ve EKF hazır olana kadar arm denemeye devam et
    m.set_mode_apm("GUIDED")
    t0 = time.time()
    while not m.motors_armed():
        if time.time() - t0 > 120:
            print("arm edilemedi (PreArm hataları için SITL konsoluna bakın)", file=sys.stderr)
            return 1
        m.arducopter_arm()
        m.recv_match(type="HEARTBEAT", blocking=True, timeout=3)
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                            0, 0, 0, 0, 0, 0, 0, a.alt)  # fmt: skip
    wait_alt(m, a.alt)
    m.set_mode_apm("LOITER")
    t_air = time.time()
    while (el := time.time() - t_air) < a.hover:
        while timed and el >= timed[0][0]:
            _, k, v = timed.pop(0)
            print(f"t+{el:.0f}s {k}={v}")
            set_param(m, k, v)
        m.recv_match(blocking=True, timeout=0.5)
    m.set_mode_apm("LAND")
    t0 = time.time()
    while m.motors_armed() and time.time() - t0 < 90:
        m.recv_match(type="HEARTBEAT", blocking=True, timeout=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
