"""Etiketli test senaryoları (Proje Planı Bölüm 10.2 + ek senaryolar).

Her senaryo bir :class:`SimConfig` üretir ve analizden beklenen bulgu
kodlarını (``expected``) ve kesinlikle çıkmaması gereken kodları
(``forbidden``) tanımlar. Regresyon testleri ve ``fla demo`` komutu bu
kataloğu kullanır.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from fla.sim.flight import Fault, SimConfig, SimFlight, simulate, write_bin

# Normal uçuşta asla çıkmaması gereken (WARNING/CRITICAL) kodlar için genel yasak listesi
HEALTH_ALARMS = {
    "VIB_HIGH_X", "VIB_HIGH_Y", "VIB_HIGH_Z", "VIB_CLIPPING", "BAT_LOW_CELL", "BAT_SAG",
    "GPS_FIX_LOST", "GPS_JUMP", "GPS_LOW_SATS", "GPS_HIGH_HDOP", "MOT_IMBALANCE", "MOT_SATURATION",
    "ATT_OSCILLATION", "ATT_TRACKING_ERROR", "EKF_INNOVATION_HIGH", "PWR_VCC_RANGE", "PWR_BROWNOUT",
    "EVT_FAILSAFE", "EVT_CRASH", "EVT_LOG_TRUNCATED", "MAG_CURRENT_CORRELATION", "MAG_FIELD_VARIATION",
    "ESC_TEMP_HIGH", "ESC_RPM_IMBALANCE", "ESC_RPM_DROPOUT", "ESC_TELEM_ERRORS",
}  # fmt: skip


@dataclass
class Scenario:
    id: int
    name: str
    title_tr: str
    make: Callable[[int], SimConfig]
    expected: set[str]
    forbidden: set[str] = field(default_factory=set)
    expected_security: set[str] = field(default_factory=set)
    # Yalnızca ArduPilot formatında beklenen kodlar (ör. batch sampler FFT'si PX4 yazıcısında yok)
    ardupilot_only: set[str] = field(default_factory=set)

    def config(self, seed: int = 0) -> SimConfig:
        return self.make(seed)

    def simulate(self, seed: int = 0) -> SimFlight:
        return simulate(self.config(seed))

    def write(self, directory: str | Path, seed: int = 0) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{self.id:02d}_{self.name}.bin"
        write_bin(self.simulate(seed), str(path))
        return path


def _hover(seed: int, **kw: object) -> SimConfig:
    kw.setdefault("hover_s", 60.0)
    return SimConfig(seed=seed, mission="hover", **kw)  # type: ignore[arg-type]


def _square(seed: int, **kw: object) -> SimConfig:
    return SimConfig(seed=seed, mission="square", **kw)  # type: ignore[arg-type]


SCENARIOS: list[Scenario] = [
    Scenario(1, "normal_hover", "Normal hover", lambda s: _hover(s), expected=set(), forbidden=HEALTH_ALARMS),
    Scenario(2, "normal_mission", "Normal görev (kare rota, ESC telemetrili)", lambda s: _square(s, esc_telemetry=True), expected=set(),
             forbidden=HEALTH_ALARMS),
    Scenario(3, "high_vibration", "Yüksek titreşim", lambda s: _hover(
        s, faults=[Fault("vibration", t_start=20.0, t_end=60.0, magnitude=68.0, params={"freq_hz": 62.0})]),
        expected={"VIB_HIGH_Z", "VIB_CLIPPING"}, forbidden={"GPS_FIX_LOST", "BAT_LOW_CELL"}),
    Scenario(4, "gps_loss", "GPS kaybı", lambda s: _hover(
        s, faults=[Fault("gps_loss", t_start=35.0, t_end=50.0)]),
        expected={"GPS_FIX_LOST", "EVT_FAILSAFE"}, forbidden={"VIB_HIGH_Z", "BAT_LOW_CELL"}),
    Scenario(5, "gps_glitch", "GPS sıçraması (glitch)", lambda s: _hover(
        s, faults=[Fault("gps_glitch", t_start=40.0, t_end=43.0, magnitude=120.0)]),
        expected={"GPS_JUMP", "EKF_INNOVATION_HIGH"}, forbidden={"VIB_HIGH_Z"}),
    Scenario(6, "motor_weak", "Motor zayıflığı", lambda s: _hover(
        s, faults=[Fault("motor_weak", t_start=0.0, magnitude=0.7, params={"motor": 2})]),
        expected={"MOT_IMBALANCE"}, forbidden={"VIB_HIGH_Z", "GPS_FIX_LOST"}),
    Scenario(7, "low_battery", "Düşük batarya + failsafe", lambda s: _hover(
        s, hover_s=240.0, faults=[Fault("low_battery")]),
        expected={"BAT_LOW_CELL", "EVT_FAILSAFE"}, forbidden={"VIB_HIGH_Z", "GPS_FIX_LOST"}),
    Scenario(8, "bad_pid", "Kötü PID (salınım)", lambda s: _hover(
        s, faults=[Fault("bad_pid", t_start=20.0, t_end=65.0, magnitude=5.0, params={"freq_hz": 6.0})]),
        expected={"ATT_OSCILLATION"}, forbidden={"GPS_FIX_LOST", "BAT_LOW_CELL"}),
    Scenario(9, "strong_wind", "Kuvvetli rüzgâr", lambda s: _square(
        s, faults=[Fault("wind", magnitude=16.0)]),
        expected={"ATT_TRACKING_ERROR"}, forbidden={"GPS_FIX_LOST", "BAT_LOW_CELL"}),
    Scenario(10, "gps_spoofing", "GPS aldatma (sim.)", lambda s: _hover(
        s, hover_s=90.0, faults=[Fault("spoof", t_start=40.0, magnitude=3.0,
                                       params={"accel": 0.3, "bearing_deg": 70.0})]),
        expected=set(), forbidden={"VIB_HIGH_Z", "BAT_LOW_CELL"},
        expected_security={"SEC_GPS_IMU_MISMATCH", "SEC_GPS_DRIFT"}),
    # ---------------------------------------------------------------- ek senaryolar
    Scenario(11, "crash", "Çarpma (crash)", lambda s: _hover(
        s, faults=[Fault("crash", t_start=45.0)]),
        expected={"EVT_CRASH", "ATT_SUDDEN_JUMP"}, forbidden={"BAT_LOW_CELL"}),
    Scenario(12, "brownout", "Güç kesintisi (brownout)", lambda s: _hover(
        s, faults=[Fault("brownout", t_start=50.0)]),
        expected={"PWR_BROWNOUT", "EVT_LOG_TRUNCATED"}, forbidden={"VIB_HIGH_Z"}),
    Scenario(13, "compass_interference", "Pusula paraziti (akım)", lambda s: _square(
        s, faults=[Fault("mag_interference", magnitude=4.5)]),
        expected={"MAG_CURRENT_CORRELATION"}, forbidden={"GPS_FIX_LOST", "VIB_HIGH_Z"}),
    Scenario(14, "heavy_vehicle", "Aşırı ağır araç", lambda s: _hover(
        s, faults=[Fault("heavy", magnitude=0.72)]),
        expected={"MOT_HOVER_THROTTLE_HIGH"}, forbidden={"GPS_FIX_LOST"}),
    Scenario(15, "cog_shift", "Ağırlık merkezi kayması", lambda s: _hover(
        s, faults=[Fault("cog_shift", magnitude=0.05)]),
        expected={"MOT_COG_OFFSET"}, forbidden={"GPS_FIX_LOST"}),
    Scenario(16, "inflight_param_change", "Uçuşta parametre değişikliği", lambda s: _hover(
        s, faults=[Fault("param_change", t_start=40.0, params={"changes": {"ATC_RAT_RLL_P": 0.30,
                                                                             "FENCE_ENABLE": 0.0}})]),
        expected=set(), forbidden={"GPS_FIX_LOST"}, expected_security={"SEC_PARAM_CHANGE_INFLIGHT"}),
    Scenario(17, "gcs_rtl", "GCS'den beklenmedik RTL", lambda s: _hover(
        s, faults=[Fault("gcs_mode", t_start=45.0, params={"mode": "RTL", "rsn": 2})]),
        expected=set(), forbidden={"GPS_FIX_LOST"}, expected_security={"SEC_MODE_NO_RC"}),
    Scenario(18, "mission_change", "Uçuşta görev değişikliği", lambda s: _square(
        s, faults=[Fault("mission_change", t_start=30.0)]),
        expected=set(), forbidden={"GPS_FIX_LOST"}, expected_security={"SEC_MISSION_CHANGED"}),
    Scenario(19, "no_current_sensor", "Akım sensörü yok", lambda s: _hover(s, current_sensor=False),
             expected={"BAT_NO_CURRENT"}, forbidden={"BAT_LOW_CELL", "GPS_FIX_LOST"}),
    Scenario(20, "power_noise", "Dalgalı Vcc (BEC sorunu)", lambda s: _hover(
        s, faults=[Fault("power_noise", magnitude=0.09)]),
        expected={"PWR_VCC_UNSTABLE"}, forbidden={"GPS_FIX_LOST"}),
    # Gerçek ArduPilot loglarına benzer kayıt: IMU 25 Hz (FFT için yetersiz) + 1 kHz batch sampler
    Scenario(21, "vibration_batch", "Pervane dengesizliği (batch sampler FFT)", lambda s: _hover(
        s, imu_rate=25.0, batch_rate=1000.0,
        faults=[Fault("vibration", t_start=15.0, magnitude=38.0, params={"freq_hz": 87.0})]),
        expected={"VIB_HIGH_Z", "VIB_FFT_PEAK"}, forbidden={"VIB_CLIPPING", "GPS_FIX_LOST", "BAT_LOW_CELL"}),
    Scenario(22, "aged_battery", "Yaşlı batarya (yüksek iç direnç)", lambda s: _square(s, cell_res_ohm=0.02),
             expected={"BAT_SAG"}, forbidden={"GPS_FIX_LOST", "VIB_HIGH_Z", "MOT_IMBALANCE"}),
    Scenario(23, "esc_overheat", "ESC aşırı ısınması", lambda s: _hover(
        s, esc_telemetry=True, faults=[Fault("esc_overheat", t_start=15.0, magnitude=112.0, params={"motor": 3})]),
        expected={"ESC_TEMP_HIGH"}, forbidden={"ESC_RPM_DROPOUT", "ESC_RPM_IMBALANCE", "GPS_FIX_LOST"}),
    Scenario(24, "esc_desync", "ESC senkron kaybı (desync)", lambda s: _hover(
        s, esc_telemetry=True, faults=[Fault("esc_desync", t_start=40.0, t_end=41.2, params={"motor": 2})]),
        expected={"ESC_RPM_DROPOUT"}, forbidden={"ESC_TEMP_HIGH", "ESC_TELEM_ERRORS", "GPS_FIX_LOST"}),
    Scenario(25, "prop_imbalance", "Pervane dengesizliği (RPM harmoniği, ESC telemetrili)", lambda s: _hover(
        s, imu_rate=25, batch_rate=1000, esc_telemetry=True,
        faults=[Fault("vibration", t_start=12.0, magnitude=36.0, params={"harmonic": 2})]),
        expected={"VIB_HIGH_Z", "VIB_FFT_PEAK"}, forbidden={"ESC_RPM_IMBALANCE", "GPS_FIX_LOST"}),
]  # fmt: skip

SCENARIOS_BY_NAME = {s.name: s for s in SCENARIOS}


def get_scenario(key: int | str) -> Scenario:
    if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
        for s in SCENARIOS:
            if s.id == int(key):
                return s
        raise KeyError(f"Senaryo bulunamadı: {key}")
    if key not in SCENARIOS_BY_NAME:
        raise KeyError(f"Senaryo bulunamadı: {key}. Mevcut: {', '.join(SCENARIOS_BY_NAME)}")
    return SCENARIOS_BY_NAME[key]


def select_scenarios(names: list[str] | None = None) -> list[Scenario]:
    """Adı veya numarası verilen senaryolar (``None``: tümü); bilinmeyen adda ``KeyError``."""
    if not names:
        return list(SCENARIOS)
    wanted = {get_scenario(n).id for n in names}
    return [s for s in SCENARIOS if s.id in wanted]


def generate_all(directory: str | Path, seed: int = 0, names: list[str] | None = None) -> list[Path]:
    """Tüm (veya seçili) senaryoları ``directory`` altına .bin olarak yazar."""
    return [s.write(directory, seed=seed) for s in select_scenarios(names)]
