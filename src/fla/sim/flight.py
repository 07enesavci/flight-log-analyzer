"""Basitleştirilmiş multikopter uçuş simülatörü + arıza enjeksiyonu.

ArduPilot SITL olmadan, tekrarlanabilir (seed'li) ve arıza başlangıç zamanı
bilinen (etiketli) uçuş verisi üretir. Fizik modeli bilerek sadedir: amaç
analiz modüllerinin doğru bulguyu doğru zaman aralığında ürettiğini test
etmek ve ML modelleri için etiketli veri sağlamaktır.

Çıktı :class:`SimFlight` nesnesidir; :func:`write_bin` (ArduPilot DataFlash)
veya :func:`fla.sim.ulog_writer.write_ulg` (PX4 ULog) ile dosyaya yazılır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

G = 9.80665
EARTH_R = 6378137.0
GPS_EPOCH_UNIX = 315964800  # 1980-01-06
GPS_LEAP_S = 18

# ArduCopter mod numaraları
COPTER_MODES = {
    "STABILIZE": 0,
    "ACRO": 1,
    "ALT_HOLD": 2,
    "AUTO": 3,
    "GUIDED": 4,
    "LOITER": 5,
    "RTL": 6,
    "CIRCLE": 7,
    "LAND": 9,
    "POSHOLD": 16,
    "BRAKE": 17,
    "SMART_RTL": 21,
}
# RC5 (mod anahtarı) PWM değerleri
MODE_SWITCH_PWM = {
    "STABILIZE": 1165,
    "ALT_HOLD": 1295,
    "LOITER": 1425,
    "AUTO": 1555,
    "RTL": 1685,
    "LAND": 1815,
}

# Quad-X motor karıştırma (ArduPilot sırası): (roll, pitch, yaw) faktörleri
QUAD_X_MIX = np.array(
    [
        [-1.0, 1.0, 1.0],  # M1 ön sağ, CCW
        [1.0, -1.0, 1.0],  # M2 arka sol, CCW
        [1.0, 1.0, -1.0],  # M3 ön sol, CW
        [-1.0, -1.0, -1.0],  # M4 arka sağ, CW
    ]
)


@dataclass
class Fault:
    """Enjekte edilecek arıza."""

    kind: str
    t_start: float = 0.0  # kalkıştan sonraki göreli değil, log zamanı (s); <0 → otomatik
    t_end: float | None = None
    magnitude: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimConfig:
    seed: int = 0
    mission: str = "hover"  # "hover" | "square"
    hover_s: float = 60.0
    target_alt: float = 10.0
    cruise_speed: float = 5.0
    square_size: float = 40.0
    pre_arm_s: float = 5.0
    post_s: float = 3.0
    fs: float = 50.0  # iç simülasyon hızı
    imu_rate: float = 200.0  # IMU mesajı kayıt hızı (gerçek ArduPilot loglarında çoğunlukla 25-50 Hz)
    batch_rate: float = 0.0  # >0: ArduPilot batch sampler (ISBH/ISBD) bu hızda ivme örnekleri yazar
    batch_len: int = 1024  # batch başına örnek
    batch_every_s: float = 2.0  # batch aralığı (s)
    esc_telemetry: bool = False  # DShot/BLHeli ESC telemetrisi (ESC mesajı: RPM, sıcaklık, akım, hata)
    cells: int = 4
    capacity_mah: float = 5000.0
    start_soc: float = 0.98
    cell_res_ohm: float = 0.004
    hover_current: float = 16.0
    hover_throttle: float = 0.38
    home_lat: float = 40.9785  # Sabiha Gökçen civarı (TEKNOFEST)
    home_lon: float = 29.2335
    home_alt: float = 85.0
    gps_week: int = 2400
    gps_start_ms: int = 216000000
    wind_mps: float = 0.0
    current_sensor: bool = True
    faults: list[Fault] = field(default_factory=list)
    sysid: int = 1
    offset_n: float = 0.0  # sürü: kalkış noktasının kuzey ofseti (m)
    offset_e: float = 0.0
    firmware: str = "ArduCopter V4.5.7 (2a3dc4b7)"
    board: str = "CubeOrange"

    def fault(self, kind: str) -> Fault | None:
        for f in self.faults:
            if f.kind == kind:
                return f
        return None


@dataclass
class SimFlight:
    """Simülasyon çıktısı: zaman serileri (fs Hz) + olaylar + etiketler."""

    cfg: SimConfig
    t: np.ndarray
    data: dict[str, np.ndarray]
    imu_t: np.ndarray
    imu: dict[str, np.ndarray]
    events: list[dict[str, Any]]
    messages: list[tuple[float, str]]
    params: dict[str, float]
    param_changes: list[tuple[float, str, float]]
    commands: list[dict[str, Any]]
    labels: list[dict[str, Any]]  # {"kind", "t_start", "t_end"} etiketli arıza aralıkları
    end_time: float
    truncated: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


def _smooth(x: np.ndarray, sigma_s: float, fs: float) -> np.ndarray:
    return gaussian_filter1d(x, sigma=max(sigma_s * fs, 1e-6), mode="nearest")


def _colored(rng: np.random.Generator, n: int, sigma_s: float, fs: float) -> np.ndarray:
    """Birim standart sapmalı, zamanda ilişkili (renkli) gürültü."""
    x = _smooth(rng.normal(0, 1, n), sigma_s, fs)
    sd = float(np.std(x))
    return x / sd if sd > 0 else x


def _lowpass(x: np.ndarray, tau: float, fs: float) -> np.ndarray:
    """Birinci derece alçak geçiren filtre (gecikme benzetimi)."""
    a = 1.0 / (1.0 + tau * fs)
    out = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc += a * (v - acc)
        out[i] = acc
    return out


def _ocv(soc: np.ndarray) -> np.ndarray:
    """LiPo hücre açık devre voltajı (yaklaşık)."""
    s = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 1.0])
    v = np.array([3.00, 3.30, 3.50, 3.65, 3.72, 3.80, 3.90, 4.05, 4.20])
    return np.interp(soc, s, v)


def _in(t: np.ndarray, f: Fault | None, default_end: float) -> np.ndarray:
    if f is None:
        return np.zeros_like(t, dtype=bool)
    end = f.t_end if f.t_end is not None else default_end
    return (t >= f.t_start) & (t < end)


def simulate(cfg: SimConfig) -> SimFlight:
    """Uçuşu simüle eder. Düşük batarya failsafe'i varsa iki geçiş yapılır (iniş anı bulunur)."""
    sim = _simulate(cfg, land_at=None)
    t_fs = sim.meta.get("t_failsafe")
    if cfg.fault("low_battery") is not None and t_fs is not None and t_fs < sim.meta["t_land_start"]:
        sim = _simulate(cfg, land_at=float(t_fs))
    return sim


def _simulate(cfg: SimConfig, land_at: float | None) -> SimFlight:
    rng = np.random.default_rng(cfg.seed)
    fs = cfg.fs
    climb_rate, land_rate = 1.5, 0.8

    t_arm = cfg.pre_arm_s
    t_takeoff = t_arm + 2.0
    t_climb_end = t_takeoff + cfg.target_alt / climb_rate
    if cfg.mission == "square":
        leg = cfg.square_size / cfg.cruise_speed
        mission_s = 4 * leg + 8.0
    else:
        mission_s = cfg.hover_s
    t_land_start = t_climb_end + mission_s
    t_land_nominal = t_land_start
    floss0 = cfg.fault("gps_loss")
    if floss0 is not None and floss0.t_start + 1.2 < t_land_start:
        t_land_start = floss0.t_start + 1.2  # EKF failsafe → LAND
    if land_at is not None:
        t_land_start = min(t_land_start, land_at)
    t_touch = t_land_start + cfg.target_alt / land_rate
    t_disarm = t_touch + 2.0
    t_end = t_disarm + cfg.post_s

    # Erken sonlanma: düşük batarya failsafe → iniş öne alınır; crash/brownout → log kesilir
    lowbat = cfg.fault("low_battery")
    crash = cfg.fault("crash")
    brownout = cfg.fault("brownout")

    t = np.arange(0.0, t_end, 1.0 / fs)
    n = len(t)

    # ---------------------------------------------------------------- rota (NED)
    up = np.interp(
        t,
        [0, t_takeoff, t_climb_end, t_land_start, t_touch, t_end],
        [0, 0, cfg.target_alt, cfg.target_alt, 0, 0],
    )
    north = np.zeros(n)
    east = np.zeros(n)
    if cfg.mission == "square":
        s = cfg.square_size
        leg = s / cfg.cruise_speed
        wp_t = [t_climb_end + 2.0 + i * leg for i in range(5)]
        north = np.interp(t, [0, wp_t[0], wp_t[1], wp_t[2], wp_t[3], wp_t[4], t_end], [0, 0, s, s, 0, 0, 0])
        east = np.interp(t, [0, wp_t[0], wp_t[1], wp_t[2], wp_t[3], wp_t[4], t_end], [0, 0, 0, s, s, 0, 0])
    else:
        # hover: küçük konum tutma salınımı
        north = _smooth(rng.normal(0, 1.0, n), 3.0, fs) * 4.0
        east = _smooth(rng.normal(0, 1.0, n), 3.0, fs) * 4.0
        airborne_mask = (t > t_takeoff) & (t < t_touch)
        north *= airborne_mask
        east *= airborne_mask
    up = _smooth(up, 0.6, fs)
    north = _smooth(north, 0.8, fs)
    east = _smooth(east, 0.8, fs)
    up = np.maximum(up, 0.0)
    north = north + cfg.offset_n
    east = east + cfg.offset_e

    vn, ve, vu = (np.gradient(x, 1.0 / fs) for x in (north, east, up))
    an, ae, au = (np.gradient(x, 1.0 / fs) for x in (vn, ve, vu))
    airborne = up > 0.3
    armed = (t >= t_arm) & (t < t_disarm)

    # ---------------------------------------------------------------- yaw
    speed_h = np.hypot(vn, ve)
    course = np.degrees(np.arctan2(ve, vn)) % 360
    yaw_des = np.zeros(n)
    hold = 0.0
    for i in range(n):
        if speed_h[i] > 1.5:
            hold = course[i]
        yaw_des[i] = hold
    yaw_des = np.degrees(np.unwrap(np.radians(yaw_des)))
    yaw_des = _smooth(yaw_des, 0.5, fs)
    psi = np.radians(yaw_des)

    # ---------------------------------------------------------------- tutum
    a_fwd = an * np.cos(psi) + ae * np.sin(psi)
    a_right = -an * np.sin(psi) + ae * np.cos(psi)
    pitch_des = -np.degrees(np.arctan2(a_fwd, G))
    roll_des = np.degrees(np.arctan2(a_right, G))

    wind = cfg.wind_mps
    fw = cfg.fault("wind")
    if fw is not None:
        wind = fw.magnitude
    wind_dir = math.radians(60.0)
    gust = np.zeros(n)
    if wind > 0:
        lean = math.degrees(math.atan(0.0035 * wind**2))
        wn, we = math.cos(wind_dir), math.sin(wind_dir)
        # rüzgâra karşı eğilme (gövde eksenine göre)
        roll_des += airborne * lean * (-wn * np.sin(psi) + we * np.cos(psi))
        pitch_des += airborne * -lean * (wn * np.cos(psi) + we * np.sin(psi))
        gust = _colored(rng, n, 0.4, fs) * wind * 0.3 * airborne
    roll_des = _smooth(roll_des, 0.15, fs)
    pitch_des = _smooth(pitch_des, 0.15, fs)

    # Küçük tutum düzeltmeleri gerçek uçuşlarda ~1.5 Hz'dir. Örnekten örneğe bağımsız gürültü, jiroskopta
    # gerçekte olmayan 20 °/s'lik bir titreşim üretirdi.
    roll = _lowpass(roll_des, 0.06, fs) + 0.25 * _colored(rng, n, 0.08, fs) * airborne
    pitch = _lowpass(pitch_des, 0.06, fs) + 0.25 * _colored(rng, n, 0.08, fs) * airborne
    yaw = _lowpass(yaw_des, 0.15, fs) + 0.4 * _colored(rng, n, 0.15, fs) * airborne
    if wind > 0:
        roll += gust
        pitch += _colored(rng, n, 0.4, fs) * wind * 0.27 * airborne
        yaw += _colored(rng, n, 0.6, fs) * wind * 0.15 * airborne

    fpid = cfg.fault("bad_pid")
    if fpid is not None:
        m = _in(t, fpid, t_touch) & airborne
        f_osc = fpid.params.get("freq_hz", 6.0)
        amp = fpid.magnitude
        env = _smooth(m.astype(float), 0.3, fs)
        roll += env * amp * np.sin(2 * np.pi * f_osc * t)
        pitch += env * amp * 0.8 * np.sin(2 * np.pi * f_osc * t + 1.0)

    # ---------------------------------------------------------------- gaz ve motorlar
    hover_thr = cfg.hover_throttle
    if (fh := cfg.fault("heavy")) is not None:
        hover_thr = fh.magnitude
    tilt = np.cos(np.radians(roll)) * np.cos(np.radians(pitch))
    thr = hover_thr * (1.0 + au / G) / np.maximum(tilt, 0.5)
    thr += (wind / 15.0) * 0.08 * airborne + np.abs(gust) * 0.004
    thr = np.where(airborne | ((t > t_takeoff) & (t < t_touch)), thr, 0.0)
    thr = np.clip(thr + rng.normal(0, 0.006, n) * airborne, 0.0, 1.0)

    # kontrol eforu: açısal ivme talebi + hata
    def effort(actual: np.ndarray, des: np.ndarray, k: float) -> np.ndarray:
        acc = np.gradient(np.gradient(_smooth(actual, 0.05, fs), 1.0 / fs), 1.0 / fs)
        return k * (0.0006 * acc + 0.02 * (des - actual))

    u_roll = effort(roll, roll_des, 1.0)
    u_pitch = effort(pitch, pitch_des, 1.0)
    u_yaw = 0.004 * (yaw_des - yaw) + rng.normal(0, 0.004, n)
    u = np.stack([u_roll, u_pitch, u_yaw], axis=1) * airborne[:, None]
    u = np.clip(u, -0.25, 0.25)
    motor_thr = thr[:, None] + u @ QUAD_X_MIX.T  # (n, 4)

    fcog = cfg.fault("cog_shift")
    if fcog is not None:
        # ağırlık merkezi öne kaymış: ön motorlar (M1, M3) daha çok çalışır
        motor_thr[:, [0, 2]] += fcog.magnitude * airborne[:, None]
        motor_thr[:, [1, 3]] -= fcog.magnitude * airborne[:, None]
    fmot = cfg.fault("motor_weak")
    if fmot is not None:
        k = int(fmot.params.get("motor", 1)) - 1
        m = _in(t, fmot, t_end) & airborne
        mul = fmot.magnitude
        motor_thr[m, k] = motor_thr[m, k] / mul
        # yaw dengesini korumak için aynı yöndeki diğer motor biraz düşer
        same_dir = [i for i in range(4) if QUAD_X_MIX[i, 2] == QUAD_X_MIX[k, 2] and i != k]
        for j in same_dir:
            motor_thr[m, j] -= (motor_thr[m, k] - thr[m]) * 0.3
    pwm_min, pwm_max = 1000.0, 2000.0
    spin_arm = 0.1
    motor_thr = np.where(armed[:, None], np.maximum(motor_thr, spin_arm), 0.0)
    pwm = np.clip(pwm_min + (pwm_max - pwm_min) * motor_thr, pwm_min, pwm_max)

    # ---------------------------------------------------------------- batarya
    cells = cfg.cells
    capacity = cfg.capacity_mah
    start_soc = cfg.start_soc
    r_cell = cfg.cell_res_ohm
    if lowbat is not None:
        capacity = lowbat.params.get("capacity_mah", 2200.0)
        start_soc = lowbat.params.get("start_soc", 0.42)
        r_cell = lowbat.params.get("cell_res_ohm", 0.012)
    current = np.where(armed, 1.5, 0.45) + np.where(
        airborne, cfg.hover_current * (np.maximum(thr, 0.05) / hover_thr) ** 1.5, 0.0
    )
    current = current + rng.normal(0, 0.15, n)
    current = np.maximum(current, 0.0)
    consumed = np.cumsum(current) / fs / 3.6  # mAh
    soc = np.clip(start_soc - consumed / capacity, 0.0, 1.0)
    cell_v = _ocv(soc) - current * r_cell
    if (fs_sag := cfg.fault("battery_sag")) is not None:
        cell_v -= current * fs_sag.magnitude
    voltage = cells * cell_v + rng.normal(0, 0.01, n)

    events: list[dict[str, Any]] = []
    messages: list[tuple[float, str]] = []
    labels: list[dict[str, Any]] = []

    # Düşük batarya failsafe: voltaj BATT_LOW_VOLT altına 10 sn kalırsa LAND
    batt_low_volt = 3.5 * cells
    t_failsafe: float | None = None
    if lowbat is not None:
        below = (voltage < batt_low_volt) & airborne
        cnt = 0
        for i in range(n):
            cnt = cnt + 1 if below[i] else 0
            if cnt >= 10 * fs:
                t_failsafe = float(t[i])
                break
    if land_at is not None and lowbat is not None:
        t_failsafe = land_at  # ikinci geçiş: iniş bu anda başladı
    if lowbat is not None and t_failsafe is not None:
        labels.append({"kind": "low_battery", "t_start": t_failsafe - 10.0, "t_end": t_touch})

    # ---------------------------------------------------------------- titreşim
    vib_x = np.where(airborne, 7.0, 1.0) + np.abs(rng.normal(0, 1.2, n))
    vib_y = np.where(airborne, 7.5, 1.0) + np.abs(rng.normal(0, 1.2, n))
    vib_z = np.where(airborne, 11.0, 1.5) + np.abs(rng.normal(0, 1.8, n))
    clip = np.zeros(n)
    fvib = cfg.fault("vibration")
    vib_amp = np.where(airborne, 0.8, 0.05)  # IMU'daki motor frekansı bileşeni genliği (m/s²)
    if fvib is not None:
        m = _in(t, fvib, t_end) & airborne
        mag = fvib.magnitude
        env = _smooth(m.astype(float), 1.0, fs)
        vib_z = vib_z + env * (mag - 11.0) + env * np.abs(rng.normal(0, 4, n))
        vib_x = vib_x + env * (mag * 0.45 - 7.0) + env * np.abs(rng.normal(0, 2, n))
        vib_y = vib_y + env * (mag * 0.45 - 7.5) + env * np.abs(rng.normal(0, 2, n))
        vib_amp = vib_amp + env * mag * 1.3
        if mag > 50:
            rate = (mag - 50) / 20.0  # saniyede ortalama clip
            clip = np.cumsum(rng.poisson(rate / fs, n) * m)
        labels.append({"kind": "vibration", "t_start": fvib.t_start, "t_end": fvib.t_end or t_touch})

    # ---------------------------------------------------------------- GPS
    noise_n = _smooth(rng.normal(0, 1, n), 2.0, fs) * 0.6
    noise_e = _smooth(rng.normal(0, 1, n), 2.0, fs) * 0.6
    gps_n = north + noise_n
    gps_e = east + noise_e
    gps_up = up + _smooth(rng.normal(0, 1, n), 2.0, fs) * 0.8
    nsats = np.round(15 + _smooth(rng.normal(0, 1, n), 5.0, fs) * 4).clip(10, 20)
    hdop = (0.75 + _smooth(rng.normal(0, 1, n), 5.0, fs) * 0.3).clip(0.55, 1.2)
    fix = np.full(n, 3.0)  # ArduPilot: 3=3D, 4=DGPS, 5=RTK float, 6=RTK fixed
    ekf_sv = np.abs(rng.normal(0.08, 0.04, n))
    ekf_sp = np.abs(rng.normal(0.10, 0.05, n))
    ekf_sh = np.abs(rng.normal(0.10, 0.05, n))
    ekf_sm = np.abs(rng.normal(0.08, 0.04, n))

    floss = cfg.fault("gps_loss")
    if floss is not None:
        m = _in(t, floss, t_end)
        fix[m] = 1.0
        nsats[m] = 3
        hdop[m] = 99.99
        ekf_sv[m] += 1.5 + np.abs(rng.normal(0, 0.3, int(m.sum())))
        ekf_sp[m] += 1.8 + np.abs(rng.normal(0, 0.3, int(m.sum())))
        t0 = floss.t_start
        events += [
            {"t": t0 + 0.2, "kind": "EV", "Id": 19},
            {"t": t0 + 1.0, "kind": "ERR", "Subsys": 16, "ECode": 2},
            {"t": t0 + 1.1, "kind": "ERR", "Subsys": 17, "ECode": 1},
            {"t": t0 + 1.2, "kind": "MODE", "mode": "LAND", "Rsn": 6},
        ]
        messages.append((t0 + 1.0, "EKF variance"))
        messages.append((t0 + 1.2, "EKF Failsafe: changed to LAND Mode"))
        labels.append({"kind": "gps_loss", "t_start": floss.t_start, "t_end": floss.t_end or t_end})

    fgl = cfg.fault("gps_glitch")
    if fgl is not None:
        m = _in(t, fgl, t_end)
        dist = fgl.magnitude
        env = m.astype(float)
        gps_e = gps_e + env * dist
        gps_n = gps_n + env * dist * 0.3
        hdop[m] += 1.2
        ekf_sp[m] += 2.0 + np.abs(rng.normal(0, 0.5, int(m.sum())))
        ekf_sv[m] += 0.8
        events += [
            {"t": fgl.t_start + 0.3, "kind": "ERR", "Subsys": 11, "ECode": 2},
            {"t": (fgl.t_end or fgl.t_start + 3) + 1.0, "kind": "ERR", "Subsys": 11, "ECode": 0},
        ]
        messages.append((fgl.t_start + 0.3, "GPS Glitch or Compass error"))
        labels.append({"kind": "gps_glitch", "t_start": fgl.t_start, "t_end": fgl.t_end})

    fsp = cfg.fault("spoof")
    if fsp is not None:
        m = _in(t, fsp, t_end) & armed
        tau = np.where(m, t - fsp.t_start, 0.0)
        v_max = fsp.magnitude  # m/s
        acc = fsp.params.get("accel", 0.25)
        t_ramp = v_max / acc
        drift = np.where(tau < t_ramp, 0.5 * acc * tau**2, 0.5 * acc * t_ramp**2 + v_max * (tau - t_ramp))
        ang = math.radians(fsp.params.get("bearing_deg", 90.0))
        gps_n = gps_n + drift * math.cos(ang)
        gps_e = gps_e + drift * math.sin(ang)
        dv = np.gradient(drift, 1.0 / fs)
        spoof_vn, spoof_ve = dv * math.cos(ang), dv * math.sin(ang)
        gps_up = gps_up + drift * fsp.params.get("alt_ratio", 0.35)
        nsats = np.where(m, np.minimum(nsats + 7, 24), nsats)
        hdop = np.where(m, np.maximum(hdop - 0.25, 0.5), hdop)
        ekf_sp = ekf_sp + m * np.clip(tau / 40.0, 0, 0.7)
        ekf_sh = ekf_sh + m * np.clip(tau / 50.0, 0, 0.6)
        labels.append({"kind": "spoof", "t_start": fsp.t_start, "t_end": fsp.t_end or t_end})

    lat = cfg.home_lat + np.degrees(gps_n / EARTH_R)
    lon = cfg.home_lon + np.degrees(gps_e / (EARTH_R * math.cos(math.radians(cfg.home_lat))))
    # GPS hızı Doppler ölçümüdür: konum sıçramalarından etkilenmez (gerçek hız + gürültü)
    dop_n = vn + rng.normal(0, 0.05, n)
    dop_e = ve + rng.normal(0, 0.05, n)
    if fsp is not None:  # aldatıcı tutarlı sahte Doppler de üretir
        dop_n = dop_n + spoof_vn
        dop_e = dop_e + spoof_ve
    gps_speed = np.hypot(dop_n, dop_e)
    gps_course = np.degrees(np.arctan2(dop_e, dop_n)) % 360
    gps_alt = cfg.home_alt + gps_up

    # ---------------------------------------------------------------- pusula
    b_n, b_e, b_d = 230.0, 25.0, 410.0
    k_int = 0.25
    fmag = cfg.fault("mag_interference")
    if fmag is not None:
        k_int = fmag.magnitude
        ekf_sm = ekf_sm + airborne * np.clip(current / 40.0, 0, 1.2)
        labels.append({"kind": "mag_interference", "t_start": t_takeoff, "t_end": t_touch})
    yaw_r = np.radians(yaw)
    mag_x = b_n * np.cos(yaw_r) + b_e * np.sin(yaw_r) + k_int * current * 0.6 + rng.normal(0, 2.5, n)
    mag_y = -b_n * np.sin(yaw_r) + b_e * np.cos(yaw_r) + k_int * current * 0.4 + rng.normal(0, 2.5, n)
    mag_z = b_d + k_int * current * 0.7 + rng.normal(0, 2.5, n)
    k2 = 0.2
    mag2_x = b_n * np.cos(yaw_r) + b_e * np.sin(yaw_r) + k2 * current * 0.5 + rng.normal(0, 2.0, n)
    mag2_y = -b_n * np.sin(yaw_r) + b_e * np.cos(yaw_r) + k2 * current * 0.3 + rng.normal(0, 2.0, n)
    mag2_z = b_d + k2 * current * 0.5 + rng.normal(0, 2.0, n)

    # ---------------------------------------------------------------- baro / güç
    baro_alt = up + _smooth(rng.normal(0, 1, n), 1.0, fs) * 0.15 + np.linspace(0, 0.4, n)
    vcc = 5.08 + rng.normal(0, 0.006, n)
    vservo = 5.2 + rng.normal(0, 0.01, n)
    fpw = cfg.fault("power_noise")
    if fpw is not None:
        vcc = vcc + rng.normal(0, fpw.magnitude, n) + 0.12 * np.sin(2 * np.pi * 0.3 * t)
    end_time = t_end
    truncated = False
    if brownout is not None:
        tb = brownout.t_start
        dec = (t > tb - 2.5) & (t <= tb)
        vcc = np.where(dec, vcc - (t - (tb - 2.5)) / 2.5 * 0.75, vcc)
        end_time = tb
        truncated = True
        labels.append({"kind": "brownout", "t_start": tb - 2.5, "t_end": tb})

    # ---------------------------------------------------------------- crash
    if crash is not None:
        tc = crash.t_start
        m = t >= tc
        kc = np.clip((t - tc) / 0.6, 0, 1)
        roll = np.where(m, roll + kc * 95.0, roll)
        pitch = np.where(m, pitch - kc * 40.0, pitch)
        up = np.where(m, np.maximum(up - (t - tc) * 8.0, 0.0), up)
        events += [
            {"t": tc + 1.0, "kind": "ERR", "Subsys": 12, "ECode": 1},
            {"t": tc + 1.0, "kind": "MSG", "text": "Crash: Disarming"},
            {"t": tc + 1.05, "kind": "DISARM"},
        ]
        t_disarm = tc + 1.05
        armed = (t >= t_arm) & (t < t_disarm)
        pwm = np.where(armed[:, None], pwm, pwm_min)
        end_time = min(end_time, tc + 4.0)
        labels.append({"kind": "crash", "t_start": tc, "t_end": tc + 1.0})

    # ---------------------------------------------------------------- RC girişleri
    rc = np.zeros((n, 8))
    rc[:, 0] = 1500 + roll_des * 8 + rng.normal(0, 2, n)
    rc[:, 1] = 1500 - pitch_des * 8 + rng.normal(0, 2, n)
    rc[:, 2] = np.where(airborne, 1500, 1000) + rng.normal(0, 2, n)
    rc[:, 3] = 1500 + rng.normal(0, 2, n)
    rc[:, 4] = MODE_SWITCH_PWM["STABILIZE"]
    rc[:, 5:] = 1000

    # ---------------------------------------------------------------- olaylar
    flight_mode = "LOITER" if cfg.mission == "hover" else "AUTO"
    mode_seq: list[tuple[float, str, int]] = [(0.5, "STABILIZE", 26)]
    mode_seq.append((t_arm - 1.0, "LOITER", 1))
    if flight_mode == "AUTO":
        mode_seq.append((t_climb_end + 1.0, "AUTO", 1))
    if lowbat is not None and t_failsafe is not None:
        mode_seq.append((t_failsafe, "LAND", 4))
        events += [
            {"t": t_failsafe, "kind": "ERR", "Subsys": 6, "ECode": 1},
        ]
        messages.append((t_failsafe, f"Battery 1 is low {batt_low_volt - 0.05:.2f}V used 1520 mAh"))
    elif crash is None and floss is None:
        mode_seq.append((t_land_start, "LAND", 1))
    fgcs = cfg.fault("gcs_mode")
    if fgcs is not None:
        mode_seq.append((fgcs.t_start, fgcs.params.get("mode", "RTL"), int(fgcs.params.get("rsn", 2))))
        labels.append({"kind": "gcs_mode", "t_start": fgcs.t_start, "t_end": fgcs.t_start + 1})
    for e in events:
        if e.get("kind") == "MODE":
            mode_seq.append((e["t"], e["mode"], e["Rsn"]))
    events = [e for e in events if e.get("kind") != "MODE"]
    mode_seq.sort()
    for tm, name, rsn in mode_seq:
        if rsn == 1 and name in MODE_SWITCH_PWM:
            rc[t >= tm, 4] = MODE_SWITCH_PWM[name]
        events.append({"t": tm, "kind": "MODE", "mode": name, "Rsn": rsn})

    events += [
        {"t": t_arm, "kind": "ARM"},
        {"t": t_arm, "kind": "EV", "Id": 10},
        {"t": 2.0, "kind": "EV", "Id": 25},
    ]
    if crash is None:
        events += [
            {"t": t_touch + 0.5, "kind": "EV", "Id": 18},
            {"t": t_disarm, "kind": "DISARM"},
            {"t": t_disarm, "kind": "EV", "Id": 11},
        ]
    else:
        events.append({"t": t_disarm, "kind": "EV", "Id": 11})

    messages += [
        (0.05, cfg.firmware),
        (0.06, "ChibiOS: 6a85082c"),
        (0.07, f"{cfg.board} 003A0024 3131510A 31383839"),
        (0.08, "Frame: QUAD/X"),
        (0.09, "RCOut: PWM:1-14"),
        (t_arm + 0.01, "Arming motors"),
    ]
    if cfg.mission == "square":
        messages.append((t_climb_end + 1.2, "Mission: 1 WP"))

    # ---------------------------------------------------------------- parametreler
    params: dict[str, float] = {
        "FRAME_CLASS": 1.0,
        "FRAME_TYPE": 1.0,
        "MOT_PWM_MIN": pwm_min,
        "MOT_PWM_MAX": pwm_max,
        "MOT_SPIN_ARM": spin_arm,
        "MOT_THST_HOVER": float(hover_thr),
        "BATT_MONITOR": 4.0,
        "BATT_CAPACITY": float(capacity),
        "BATT_LOW_VOLT": batt_low_volt,
        "BATT_CRT_VOLT": 3.3 * cells,
        "BATT_FS_LOW_ACT": 1.0,
        "INS_HNTCH_ENABLE": 0.0,
        "INS_HNTCH_FREQ": 80.0,
        "ATC_RAT_RLL_P": 0.135 * (3.0 if fpid is not None else 1.0),
        "ATC_RAT_PIT_P": 0.135 * (3.0 if fpid is not None else 1.0),
        "ATC_RAT_YAW_P": 0.18,
        "COMPASS_USE": 1.0,
        "COMPASS_USE2": 1.0,
        "COMPASS_MOTCT": 0.0,
        "EK3_ENABLE": 1.0,
        "FS_THR_ENABLE": 1.0,
        "FS_GCS_ENABLE": 0.0,
        "LOG_BITMASK": 180222.0,
        "SYSID_THISMAV": float(cfg.sysid),
    }
    param_changes: list[tuple[float, str, float]] = []
    fpar = cfg.fault("param_change")
    if fpar is not None:
        for name, value in fpar.params.get("changes", {"ATC_RAT_RLL_P": 0.3}).items():
            param_changes.append((fpar.t_start, name, float(value)))
        labels.append({"kind": "param_change", "t_start": fpar.t_start, "t_end": fpar.t_start + 1})

    commands: list[dict[str, Any]] = []
    if cfg.mission == "square":
        s = cfg.square_size
        wps = [(0, 0), (s, 0), (s, s), (0, s), (0, 0)]
        commands.append({"t": 1.0, "CNum": 0, "CId": 16, "north": 0.0, "east": 0.0, "Alt": 0.0, "CTot": 7})
        commands.append(
            {"t": 1.0, "CNum": 1, "CId": 22, "north": 0.0, "east": 0.0, "Alt": cfg.target_alt, "CTot": 7}
        )
        for i, (wn_, we_) in enumerate(wps, start=2):
            commands.append(
                {"t": 1.0, "CNum": i, "CId": 16, "north": wn_, "east": we_, "Alt": cfg.target_alt, "CTot": 7}
            )
    for kind in ("esc_overheat", "esc_desync"):
        fe = cfg.fault(kind)
        if fe is not None:
            labels.append(
                {
                    "kind": kind,
                    "t_start": fe.t_start,
                    "t_end": fe.t_end or (fe.t_start + 1.5 if kind == "esc_desync" else t_end),
                }
            )
    fmis = cfg.fault("mission_change")
    if fmis is not None:
        commands.append(
            {"t": fmis.t_start, "CNum": 3, "CId": 16, "north": 300.0, "east": -200.0, "Alt": 60.0, "CTot": 7}
        )
        labels.append({"kind": "mission_change", "t_start": fmis.t_start, "t_end": fmis.t_start + 1})

    # ---------------------------------------------------------------- IMU (yüksek hız)
    imu_t = np.arange(0.0, end_time, 1.0 / cfg.imu_rate)
    ax_n = np.interp(imu_t, t, an)
    ay_e = np.interp(imu_t, t, ae)
    az_u = np.interp(imu_t, t, au)
    psi_i = np.interp(imu_t, t, psi)
    roll_i = np.radians(np.interp(imu_t, t, roll))
    pitch_i = np.radians(np.interp(imu_t, t, pitch))
    air_i = np.interp(imu_t, t, airborne.astype(float))
    f_fwd = ax_n * np.cos(psi_i) + ay_e * np.sin(psi_i)
    f_right = -ax_n * np.sin(psi_i) + ay_e * np.cos(psi_i)
    # özgül kuvvet (gövde): multikopterde itki gövde z ekseninde olduğu için yatay
    # eksenlerde yalnızca sürüklenme (drag) kadar küçük bir bileşen görülür
    acc_x = -0.05 * f_fwd + rng.normal(0, 0.15, len(imu_t))
    acc_y = -0.05 * f_right + rng.normal(0, 0.15, len(imu_t))
    acc_z = -(G + az_u) / np.maximum(np.cos(roll_i) * np.cos(pitch_i), 0.3) + rng.normal(0, 0.2, len(imu_t))
    on_ground_i = air_i < 0.5
    acc_z = np.where(on_ground_i, -G + rng.normal(0, 0.05, len(imu_t)), acc_z)
    vib_f = float(fvib.params.get("freq_hz", 62.0)) if fvib is not None else 62.0
    if fvib is not None and "harmonic" in fvib.params:
        # pervane dengesizliği: titreşim motor dönüş frekansının k. harmoniğinde (ESC RPM ile aynı model)
        thr_air = np.clip((pwm[airborne] - 1000.0) / 1000.0, 0.0, 1.0)
        rot_hz = (ESC_RPM_IDLE + ESC_RPM_SPAN * float(np.median(thr_air))) / 60.0 if thr_air.size else 100.0
        vib_f = float(fvib.params["harmonic"]) * rot_hz
    base_acc = (acc_x, acc_y, acc_z)

    def _add_vibration(
        tt: np.ndarray, ax: np.ndarray, ay: np.ndarray, az: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        amp = np.interp(tt, t, vib_amp)
        air = np.interp(tt, t, airborne.astype(float))
        ph = 2 * np.pi * vib_f * tt
        k = len(tt)
        return (
            ax + 0.5 * amp * np.sin(ph + 0.3) + air * rng.normal(0, 0.6, k),
            ay + 0.5 * amp * np.sin(ph + 1.1) + air * rng.normal(0, 0.6, k),
            az + amp * np.sin(ph) + air * rng.normal(0, 0.9, k),
        )

    acc_x, acc_y, acc_z = _add_vibration(imu_t, acc_x, acc_y, acc_z)
    gyr_x = np.gradient(roll_i, 1.0 / cfg.imu_rate) + rng.normal(0, 0.01, len(imu_t))
    gyr_y = np.gradient(pitch_i, 1.0 / cfg.imu_rate) + rng.normal(0, 0.01, len(imu_t))
    gyr_z = np.radians(np.gradient(np.interp(imu_t, t, yaw), 1.0 / cfg.imu_rate)) + rng.normal(
        0, 0.01, len(imu_t)
    )
    batch: dict[str, np.ndarray] | None = None
    if cfg.batch_rate > 0:
        # Batch sampler: belirli aralıklarla batch_len örneklik yüksek hızlı ivme kesitleri
        L = int(cfg.batch_len)
        starts = np.arange(1.0, end_time - L / cfg.batch_rate - 0.1, cfg.batch_every_s)
        chunks = []
        for t0b in starts:
            tb = t0b + np.arange(L) / cfg.batch_rate
            bx, by, bz = (np.interp(tb, imu_t, b) for b in base_acc)
            bx, by, bz = _add_vibration(tb, bx, by, bz)
            chunks.append(np.column_stack([bx, by, np.clip(bz, -156.0, 156.0)]))
        batch = {
            "t0": starts,
            "acc": np.asarray(chunks).reshape(len(starts), L, 3),
            "rate": np.array(cfg.batch_rate),
        }

    imu = {
        "acc_x": acc_x,
        "acc_y": acc_y,
        "acc_z": np.clip(acc_z, -156.0, 156.0),
        "gyr_x": gyr_x,
        "gyr_y": gyr_y,
        "gyr_z": gyr_z,
    }

    # Uçuş sırasında crash: motorlar kesildikten sonra irtifa sıfır
    data = {
        "north": north,
        "east": east,
        "up": up,
        "vn": vn,
        "ve": ve,
        "vu": vu,
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw % 360,
        "roll_des": roll_des,
        "pitch_des": pitch_des,
        "yaw_des": yaw_des % 360,
        "thr": thr,
        "pwm": pwm,
        "voltage": voltage,
        "current": current if cfg.current_sensor else np.zeros(n),
        "consumed": consumed if cfg.current_sensor else np.zeros(n),
        "vib_x": vib_x,
        "vib_y": vib_y,
        "vib_z": vib_z,
        "clip": clip,
        "lat": lat,
        "lon": lon,
        "gps_alt": gps_alt,
        "gps_speed": gps_speed,
        "gps_course": gps_course,
        "gps_vz": -np.gradient(gps_up, 1.0 / fs),
        "nsats": nsats,
        "hdop": hdop,
        "fix": fix,
        "mag_x": mag_x,
        "mag_y": mag_y,
        "mag_z": mag_z,
        "mag2_x": mag2_x,
        "mag2_y": mag2_y,
        "mag2_z": mag2_z,
        "ekf_sv": ekf_sv,
        "ekf_sp": ekf_sp,
        "ekf_sh": ekf_sh,
        "ekf_sm": ekf_sm,
        "baro_alt": baro_alt,
        "vcc": vcc,
        "vservo": vservo,
        "rc": rc,
        "armed": armed.astype(float),
        "airborne": airborne.astype(float),
    }
    return SimFlight(
        cfg=cfg,
        t=t,
        data=data,
        imu_t=imu_t,
        imu=imu,
        events=sorted(events, key=lambda e: e["t"]),
        messages=sorted(messages),
        params=params,
        param_changes=param_changes,
        commands=commands,
        labels=labels,
        end_time=end_time,
        truncated=truncated,
        meta={
            "t_arm": t_arm,
            "t_takeoff": t_takeoff,
            "t_land_start": t_land_nominal,
            "t_touch": t_touch,
            "t_disarm": t_disarm,
            "t_failsafe": t_failsafe,
            "batch": batch,
        },
    )


# ====================================================================== .bin yazımı
def _decimate(sim: SimFlight, rate: float) -> np.ndarray:
    """``rate`` Hz için iç örnek indeksleri (log bitiş zamanına kadar)."""
    step = max(1, round(sim.cfg.fs / rate))
    idx = np.arange(0, len(sim.t), step)
    return idx[sim.t[idx] < sim.end_time]


def write_bin(sim: SimFlight, path: str, truncate_bytes: int | None = None) -> str:
    """Simülasyonu ArduPilot DataFlash (.bin) olarak yazar."""
    from fla.sim.dataflash_writer import standard_writer

    cfg = sim.cfg
    d = sim.data
    w = standard_writer()
    us = lambda tt: (np.asarray(tt) * 1e6).astype(np.int64) + 1_000_000  # noqa: E731 (log 1. saniyeden başlar)

    for name, value in sim.params.items():
        w.add_record("PARM", TimeUS=int(us(0.01)), Name=name, Value=value)
    for tc, name, value in sim.param_changes:
        w.add_record("PARM", TimeUS=int(us(tc)), Name=name, Value=value)
    for tm, text in sim.messages:
        if tm < sim.end_time:
            w.add_record("MSG", TimeUS=int(us(tm)), Message=text)

    for e in sim.events:
        if e["t"] >= sim.end_time:
            continue
        tu = int(us(e["t"]))
        k = e["kind"]
        if k == "MODE":
            w.add_record(
                "MODE", TimeUS=tu, Mode=COPTER_MODES[e["mode"]], ModeNum=COPTER_MODES[e["mode"]], Rsn=e["Rsn"]
            )
        elif k == "ERR":
            w.add_record("ERR", TimeUS=tu, Subsys=e["Subsys"], ECode=e["ECode"])
        elif k == "EV":
            w.add_record("EV", TimeUS=tu, Id=e["Id"])
        elif k == "ARM":
            w.add_record("ARM", TimeUS=tu, ArmState=1, ArmChecks=0xFFFF, Forced=0, Method=0)
        elif k == "DISARM":
            w.add_record("ARM", TimeUS=tu, ArmState=0, ArmChecks=0xFFFF, Forced=0, Method=2)
        elif k == "MSG":
            w.add_record("MSG", TimeUS=tu, Message=e["text"])

    lat0, lon0 = cfg.home_lat, cfg.home_lon
    for c in sim.commands:
        lat = lat0 + math.degrees(c["north"] / EARTH_R)
        lon = lon0 + math.degrees(c["east"] / (EARTH_R * math.cos(math.radians(lat0))))
        w.add_record(
            "CMD", TimeUS=int(us(c["t"])), CTot=c["CTot"], CNum=c["CNum"], CId=c["CId"],
            Lat=lat, Lng=lon, Alt=c["Alt"], Frame=3,
        )  # fmt: skip

    i10 = _decimate(sim, 10)
    t10 = us(sim.t[i10])
    w.add_records(
        "ATT",
        {
            "TimeUS": t10,
            "DesRoll": d["roll_des"][i10],
            "Roll": d["roll"][i10],
            "DesPitch": d["pitch_des"][i10],
            "Pitch": d["pitch"][i10],
            "DesYaw": d["yaw_des"][i10],
            "Yaw": d["yaw"][i10],
            "ErrRP": np.full(len(i10), 0.02),
            "ErrYaw": np.full(len(i10), 0.05),
        },
    )
    rcou = {f"C{k + 1}": d["pwm"][i10, k] for k in range(4)}
    rcou.update({f"C{k + 1}": np.zeros(len(i10)) for k in range(4, 8)})
    w.add_records("RCOU", {"TimeUS": t10, **rcou})
    w.add_records("RCIN", {"TimeUS": t10, **{f"C{k + 1}": d["rc"][i10, k] for k in range(8)}})
    w.add_records(
        "VIBE",
        {"TimeUS": t10, "IMU": 0, "VibeX": d["vib_x"][i10], "VibeY": d["vib_y"][i10],
         "VibeZ": d["vib_z"][i10], "Clip": d["clip"][i10]},
    )  # fmt: skip
    w.add_records(
        "VIBE",
        {"TimeUS": t10, "IMU": 1, "VibeX": d["vib_x"][i10] * 0.9, "VibeY": d["vib_y"][i10] * 0.9,
         "VibeZ": d["vib_z"][i10] * 0.9, "Clip": np.zeros(len(i10))},
    )  # fmt: skip
    w.add_records(
        "BAT",
        {"TimeUS": t10, "Inst": 0, "Volt": d["voltage"][i10], "VoltR": d["voltage"][i10] + 0.1,
         "Curr": d["current"][i10], "CurrTot": d["consumed"][i10], "EnrgTot": d["consumed"][i10] * 0.015,
         "Temp": 30.0, "Res": cfg.cell_res_ohm * cfg.cells},
    )  # fmt: skip
    w.add_records(
        "MAG",
        {"TimeUS": t10, "I": 0, "MagX": d["mag_x"][i10], "MagY": d["mag_y"][i10], "MagZ": d["mag_z"][i10],
         "Health": 1},
    )  # fmt: skip
    w.add_records(
        "MAG",
        {"TimeUS": t10, "I": 1, "MagX": d["mag2_x"][i10], "MagY": d["mag2_y"][i10], "MagZ": d["mag2_z"][i10],
         "Health": 1},
    )  # fmt: skip
    w.add_records(
        "XKF4",
        {"TimeUS": t10, "C": 0, "SV": d["ekf_sv"][i10], "SP": d["ekf_sp"][i10], "SH": d["ekf_sh"][i10],
         "SM": d["ekf_sm"][i10], "SVT": 0.0, "SS": 0},
    )  # fmt: skip
    w.add_records(
        "POWR",
        {"TimeUS": t10, "Vcc": d["vcc"][i10], "VServo": d["vservo"][i10], "Flags": 3, "AccFlags": 3},
    )
    w.add_records(
        "BARO",
        {"TimeUS": t10, "I": 0, "Alt": d["baro_alt"][i10], "Press": 101325 - d["baro_alt"][i10] * 12.0,
         "Temp": 35.0, "CRt": d["vu"][i10], "Health": 1},
    )  # fmt: skip
    w.add_records(
        "CTUN",
        {"TimeUS": t10, "ThI": d["thr"][i10], "ThO": d["thr"][i10], "ThH": cfg.hover_throttle,
         "DAlt": d["up"][i10], "Alt": d["up"][i10], "BAlt": d["baro_alt"][i10], "CRt": d["vu"][i10],
         "DCRt": d["vu"][i10]},
    )  # fmt: skip

    i5 = _decimate(sim, 5)
    t5 = sim.t[i5]
    gms_total = cfg.gps_start_ms + np.round(t5 * 1000).astype(np.int64)
    gwk = cfg.gps_week + gms_total // (7 * 86400 * 1000)
    gms = gms_total % (7 * 86400 * 1000)
    fix = d["fix"][i5]
    glat = np.where(fix >= 3, d["lat"][i5], 0.0)
    glon = np.where(fix >= 3, d["lon"][i5], 0.0)
    w.add_records(
        "GPS",
        {"TimeUS": us(t5), "I": 0, "Status": fix, "GMS": gms, "GWk": gwk, "NSats": d["nsats"][i5],
         "HDop": d["hdop"][i5], "Lat": glat, "Lng": glon, "Alt": d["gps_alt"][i5], "Spd": d["gps_speed"][i5],
         "GCrs": d["gps_course"][i5], "VZ": d["gps_vz"][i5], "Yaw": 0.0},
    )  # fmt: skip

    ti = us(sim.imu_t)
    w.add_records(
        "IMU",
        {"TimeUS": ti, "I": 0, "GyrX": sim.imu["gyr_x"], "GyrY": sim.imu["gyr_y"], "GyrZ": sim.imu["gyr_z"],
         "AccX": sim.imu["acc_x"], "AccY": sim.imu["acc_y"], "AccZ": sim.imu["acc_z"], "T": 40.0,
         "GH": 1, "AH": 1},
    )  # fmt: skip
    if cfg.esc_telemetry:
        _write_esc(w, sim, us)
    batch = sim.meta.get("batch")
    if batch is not None:
        # ArduPilot AP_InertialSensor batch sampler: ISBH başlık + smp_cnt/32 adet ISBD (int16 × mul)
        w.add_format("ISBH", "QHBBHHQf", "TimeUS,N,type,instance,mul,smp_cnt,SampleUS,smp_rate")
        w.add_format("ISBD", "QHHaaa", "TimeUS,N,seqno,x,y,z")
        mul = 208  # ≈ INT16_MAX / (16 g)
        rate = float(batch["rate"])
        nb, L, _ = batch["acc"].shape
        t_hdr = batch["t0"] + L / rate
        w.add_records(
            "ISBH",
            {"TimeUS": us(t_hdr), "N": np.arange(nb) % 65536, "type": 0, "instance": 0, "mul": mul,
             "smp_cnt": L, "SampleUS": us(batch["t0"]), "smp_rate": rate},
        )  # fmt: skip
        q = np.clip(np.round(batch["acc"] * mul), -32767, 32767).astype(np.int16)  # (nb, L, 3)
        k = L // 32
        q = q[:, : k * 32].reshape(nb, k, 32, 3)
        seq = np.tile(np.arange(k), nb)
        w.add_records(
            "ISBD",
            {"TimeUS": us(np.repeat(t_hdr, k)) + 20 * (seq + 1), "N": np.repeat(np.arange(nb) % 65536, k),
             "seqno": seq, "x": q[..., 0].reshape(-1, 32), "y": q[..., 1].reshape(-1, 32),
             "z": q[..., 2].reshape(-1, 32)},
        )  # fmt: skip
    if truncate_bytes is None:
        truncate_bytes = 37 if sim.truncated else 0
    w.write(path, truncate_bytes=truncate_bytes)
    return path


ESC_RPM_IDLE, ESC_RPM_SPAN = 1200.0, 9800.0  # sim motor modeli: RPM = boşta + aralık × motor komutu


def esc_series(sim: SimFlight) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """ESC telemetri sinyalleri, 10 Hz: ``(t, {"rpm","volt","curr","temp","err"})``; her dizi (n, motor).

    RPM motor komutuyla orantılıdır; sıcaklık motor akımıyla birinci dereceden ısınır.
    Arızalar: ``esc_overheat`` (motor ``params.motor`` sıcaklığı ``magnitude`` °C'ye tırmanır),
    ``esc_desync`` (aralık boyunca o motorun RPM'i 0 ve hata oranı yüksek).
    """
    cfg, d = sim.cfg, sim.data
    rng = np.random.default_rng(cfg.seed + 7919)
    i10 = _decimate(sim, 10.0)
    t = sim.t[i10]
    n = len(t)
    armed = d["armed"][i10] > 0.5
    thr_m = np.clip((d["pwm"][i10] - 1000.0) / 1000.0, 0.0, 1.0)  # (n, motor)
    nm = thr_m.shape[1]
    tot = np.maximum(d["current"][i10], 0.0)
    share = thr_m**1.5 / np.maximum((thr_m**1.5).sum(axis=1, keepdims=True), 1e-6)
    hot = cfg.fault("esc_overheat")
    desync = cfg.fault("esc_desync")
    dt = 0.1
    rpm = np.where(armed[:, None], ESC_RPM_IDLE + ESC_RPM_SPAN * thr_m, 0.0) * (
        1 + rng.normal(0, 0.01, (n, nm))
    )
    curr = tot[:, None] * share
    temp = np.empty((n, nm))
    err = np.abs(rng.normal(0.3, 0.2, (n, nm)))
    for k in range(nm):
        temp_c = 28.0
        target_hot = (
            float(hot.magnitude) if hot is not None and int(hot.params.get("motor", 1)) - 1 == k else None
        )
        for i in range(n):
            target = 28.0 + 2.2 * curr[i, k]
            if target_hot is not None and hot is not None and t[i] >= hot.t_start:
                target = target_hot
            temp_c += (target - temp_c) * dt / 25.0  # ~25 s zaman sabiti
            temp[i, k] = temp_c
        if desync is not None and int(desync.params.get("motor", 1)) - 1 == k:
            m = (t >= desync.t_start) & (t <= (desync.t_end or desync.t_start + 1.5))
            rpm[m, k] = 0.0
            err[m, k] = 60.0
    volt = np.repeat(d["voltage"][i10][:, None], nm, axis=1)
    return t, {"rpm": rpm, "volt": volt, "curr": curr, "temp": temp, "err": err}


def _write_esc(w: Any, sim: SimFlight, us: Any) -> None:
    """ESC telemetrisi (ArduPilot AP_ESC_Telem 'ESC' mesajı), motor başına."""
    w.add_format("ESC", "QBffffcfcf", "TimeUS,Instance,RPM,RawRPM,Volt,Curr,Temp,CTot,MotTemp,Err")
    t, e = esc_series(sim)
    for k in range(e["rpm"].shape[1]):
        w.add_records(
            "ESC",
            {"TimeUS": us(t) + 50 * k, "Instance": k, "RPM": e["rpm"][:, k], "RawRPM": e["rpm"][:, k],
             "Volt": e["volt"][:, k], "Curr": e["curr"][:, k], "Temp": e["temp"][:, k],
             "CTot": np.cumsum(e["curr"][:, k]) * 0.1 / 3.6, "MotTemp": e["temp"][:, k] - 5.0, "Err": e["err"][:, k]},
        )  # fmt: skip


def labels_to_mask(labels: list[dict[str, Any]], t: np.ndarray, kinds: set[str] | None = None) -> np.ndarray:
    """Etiketli arıza aralıklarını zaman ekseni üzerinde boolean maskeye çevirir."""
    m = np.zeros(len(t), dtype=bool)
    for lab in labels:
        if kinds is not None and lab["kind"] not in kinds:
            continue
        end = lab["t_end"] if lab["t_end"] is not None else np.inf
        m |= (t >= lab["t_start"]) & (t < end)
    return m
