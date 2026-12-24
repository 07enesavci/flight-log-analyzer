"""ArduPilot SITL'e bağlanıp tek bir test uçuşu yapar ve arızayı zamanında enjekte eder.

generate_sitl_logs.sh tarafından çağrılır; elle de kullanılabilir:
    python scripts/sitl_flight.py --connect tcp:127.0.0.1:5760 --hover 40 \\
        --param SIM_VIB_MOT_MAX=350 --at 20:SIM_GPS_DISABLE=1

Akış: (önceden) parametreler, GUIDED, arm, 20 m kalkış, LOITER'da bekleme
(--at ile verilen parametreler kalkıştan t saniye sonra uygulanır), LAND, disarm.

Adı ArduPilot sürümüne göre değişen parametreler ``|`` ile ayrılarak verilir; araçta bulunan ilki kullanılır:
    --at "20:SIM_GPS_DISABLE=1|SIM_GPS1_ENABLE=0"

Yavaş büyüyen arıza (GPS aldatması): değer başlangıç ile bitiş arasında yarım saniyelik adımlarla değiştirilir:
    --at "15-45:SIM_GPS_GLITCH_X=0..0.0003"

Çıkış kodu: 0 = uçuş tamamlandı, 1 = uçuş tamamlanamadı, 2 = parametre uygulanamadı (log etiketine uymaz).
"""

from __future__ import annotations

import argparse
import sys
import time

from pymavlink import mavutil

RAMP_STEP_S = 0.5


def _kv(s: str) -> tuple[str, float]:
    k, v = s.split("=", 1)
    return k.strip(), float(v)


class ParamError(Exception):
    """Parametre araçta yok veya değiştirilemedi."""


def _param_value(m: mavutil.mavfile, name: str, timeout: float) -> float | None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        msg = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
        if msg and msg.param_id.rstrip("\x00") == name:
            return float(msg.param_value)
    return None


def find_param(m: mavutil.mavfile, options: str) -> tuple[str, float]:
    """``AD=değer|YENİ_AD=değer`` seçeneklerinden araçta bulunan ilkini döndürür."""
    choices = [_kv(x) for x in options.split("|")]
    for _ in range(3):  # açılışta istek kaybolabilir
        for name, value in choices:
            m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
            if _param_value(m, name, 2) is not None:
                return name, value
    raise ParamError(f"araçta yok: {' / '.join(name for name, _ in choices)}")


def set_param(m: mavutil.mavfile, name: str, value: float) -> None:
    m.mav.param_set_send(m.target_system, m.target_component, name.encode(), value,
                         mavutil.mavlink.MAV_PARAM_TYPE_REAL32)  # fmt: skip
    got = _param_value(m, name, 5)
    if got is None or abs(got - value) > 1e-6 * max(1.0, abs(value)):
        raise ParamError(f"{name}={value:g} uygulanamadı (araçtaki değer: {got})")


def timed_params(m: mavutil.mavfile, specs: list[str]) -> list[tuple[float, str, float]]:
    """``t:AD=değer`` ve ``t1-t2:AD=ilk..son`` tanımlarını zamana göre sıralı (t, ad, değer) adımlarına çevirir."""
    out = []
    for spec in specs:
        when, options = spec.split(":", 1)
        t1, _, t2 = when.partition("-")
        ranges = {}
        for option in options.split("|"):
            name, value = option.split("=", 1)
            first, _, last = value.partition("..")
            ranges[name.strip()] = (float(first), float(last or first))
        name, _ = find_param(m, "|".join(f"{k}={v[0]}" for k, v in ranges.items()))
        start, first_v, last_v = float(t1), *ranges[name]
        n = round((float(t2) - start) / RAMP_STEP_S) if t2 else 0
        out += [
            (start + k * RAMP_STEP_S, name, first_v + (last_v - first_v) * k / max(n, 1))
            for k in range(n + 1)
        ]
    return sorted(out)


def center_throttle(m: mavutil.mavfile) -> None:
    """Gaz çubuğunu ortada tutar; araç kumandayı 3 sn sonra geri aldığından sürekli yinelenir.

    SITL kumandasında gaz çubuğu en alttadır: bu yapılmazsa araç LOITER'a geçtiği anda alçalıp iner.
    """
    keep = 65535  # bu kanalı değiştirme
    m.mav.rc_channels_override_send(m.target_system, m.target_component, keep, keep, 1500, *[keep] * 5)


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
    ap.add_argument("--param", action="append", default=[], help="Kalkıştan önce: AD=değer[|YENİ_AD=değer]")
    ap.add_argument(
        "--at",
        action="append",
        default=[],
        help="Kalkıştan t sn sonra: t:AD=değer[|...] veya t1-t2:AD=ilk..son",
    )
    a = ap.parse_args()
    try:
        return fly(a)
    except ParamError as exc:
        print(f"Parametre {exc}", file=sys.stderr)
        return 2
    except (TimeoutError, ConnectionError) as exc:
        print(f"Uçuş yarıda kaldı: {exc}", file=sys.stderr)
        return 1


def fly(a: argparse.Namespace) -> int:
    m = mavutil.mavlink_connection(a.connect)
    if m.wait_heartbeat(timeout=60) is None:
        print("SITL'den heartbeat alınamadı", file=sys.stderr)
        return 1
    for p in a.param:
        set_param(m, *find_param(m, p))
    timed = timed_params(m, a.at)

    # wait_alt'ın beklediği konum iletileri kendiliğinden gelmeyebilir
    m.mav.request_data_stream_send(
        m.target_system, m.target_component, mavutil.mavlink.MAV_DATA_STREAM_POSITION, 5, 1
    )
    # GPS kilidi ve EKF hazır olana kadar denemeye devam et. Mod her turda yeniden istenir: açılışta ilk kumanda
    # verisi gelince araç mod anahtarının gösterdiği moda döner.
    t0 = time.time()
    while not (m.motors_armed() and m.flightmode == "GUIDED"):
        if time.time() - t0 > 120:
            print("arm edilemedi (PreArm hataları için SITL konsoluna bakın)", file=sys.stderr)
            return 1
        if m.flightmode == "GUIDED":
            m.arducopter_arm()
        else:
            m.set_mode_apm("GUIDED")
        m.recv_match(type="HEARTBEAT", blocking=True, timeout=3)
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                            0, 0, 0, 0, 0, 0, 0, a.alt)  # fmt: skip
    wait_alt(m, a.alt)
    center_throttle(m)
    m.set_mode_apm("LOITER")
    t_air = time.time()
    t_stick = t_air
    while (el := time.time() - t_air) < a.hover:
        if time.time() - t_stick > 0.5:
            center_throttle(m)
            t_stick = time.time()
        while timed and el >= timed[0][0]:
            _, k, v = timed.pop(0)
            print(f"t+{el:.0f}s {k}={v}")
            set_param(m, k, v)
        m.recv_match(blocking=True, timeout=0.5)
    m.set_mode_apm("LAND")
    t0 = time.time()
    while m.motors_armed() and time.time() - t0 < 90:
        m.recv_match(type="HEARTBEAT", blocking=True, timeout=2)
    if m.motors_armed():  # ör. titreşim iniş algılayıcısını yanıltır; log yine de kullanılır
        print("Uyarı: otopilot inişi 90 sn içinde algılamadı, motorlar disarm olmadı.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
