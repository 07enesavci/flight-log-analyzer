"""Ortak veri modelleri: FlightLog, Finding, Severity, AnalysisResult.

Tüm tablolar (DataFrame) ``t`` adlı, saniye cinsinden, log başlangıcına göre
göreli zaman indeksi kullanır. Analiz modülleri yalnızca bu ortak formatla
çalışır; log dosyasının ArduPilot mu PX4 mü olduğunu bilmez.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum, StrEnum
from typing import Any

import numpy as np
import pandas as pd

# FlightLog içindeki tablo alanları (sıra: rapor/önbellek sırası)
TABLE_FIELDS: tuple[str, ...] = (
    "vibration",
    "battery",
    "gps",
    "attitude",
    "motors",
    "mag",
    "ekf",
    "power",
    "baro",
    "rcin",
    "ctun",
    "imu",
    "imu_batch",
    "esc",
    "airspeed",
    "tecs",
)

# Raporlarda gösterilen adlar
AUTOPILOT_LABELS = {"ardupilot": "ArduPilot", "px4": "PX4"}
VEHICLE_LABELS = {
    "copter": "multikopter",
    "plane": "sabit kanat",
    "rover": "kara aracı",
    "sub": "su altı aracı",
    "blimp": "zeplin",
}


class Severity(StrEnum):
    """Bulgu önem seviyesi."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"info": 0, "warning": 1, "critical": 2}[self.value]

    @property
    def label_tr(self) -> str:
        return {"info": "Bilgi", "warning": "Uyarı", "critical": "Kritik"}[self.value]

    @property
    def color(self) -> str:
        return {"info": "#2f7ed8", "warning": "#e6a700", "critical": "#d62728"}[self.value]


@dataclass
class FlightLog:
    """Formattan bağımsız uçuş logu."""

    source_path: str
    autopilot: str  # "ardupilot" | "px4" | "unknown"
    vehicle_type: str  # "copter" | "plane" | "rover" | "sub" | "blimp" | "unknown"
    firmware_version: str | None = None
    start_time_utc: pd.Timestamp | None = None
    duration_s: float = 0.0
    board: str | None = None
    # Ortak isimlendirilmiş tablolar (index: t, saniye)
    vibration: pd.DataFrame | None = None  # vibe_x, vibe_y, vibe_z, clip_0..2
    battery: pd.DataFrame | None = None  # voltage, current, consumed_mah, [temp, remaining]
    gps: pd.DataFrame | None = None  # lat, lon, alt, nsats, hdop, fix_type, speed, [vz, gps_week, gps_ms]
    attitude: pd.DataFrame | None = None  # roll, pitch, yaw, des_roll, des_pitch, des_yaw (derece)
    motors: pd.DataFrame | None = None  # m1..mN (PWM)
    mag: pd.DataFrame | None = None  # mag_x, mag_y, mag_z (mGauss)
    ekf: pd.DataFrame | None = None  # vel_ratio, pos_ratio, hgt_ratio, mag_ratio
    power: pd.DataFrame | None = None  # vcc, vservo, flags
    baro: pd.DataFrame | None = None  # alt (m, kalkışa göre)
    rcin: pd.DataFrame | None = None  # c1..cN (PWM)
    ctun: pd.DataFrame | None = None  # thr_out (0-1), alt, des_alt, climb_rate
    imu: pd.DataFrame | None = None  # acc_x/y/z (m/s²), gyr_x/y/z (rad/s)
    # Yüksek hızlı ivme örnekleri (ArduPilot batch sampler ISBH/ISBD): index örnek zamanı (s);
    # batch (no), acc_x/y/z (m/s²), rate (Hz). FFT için; düşük hızlı IMU kaydını tamamlar.
    imu_batch: pd.DataFrame | None = None
    esc: pd.DataFrame | None = None  # ESC telemetrisi (uzun biçim): inst, rpm, volt, curr, temp, err
    airspeed: pd.DataFrame | None = None  # airspeed (m/s, gösterilen), [healthy (0/1)] — sabit kanat
    tecs: pd.DataFrame | None = None  # alt, alt_dem (m), spd, spd_dem (m/s), [thr (0-1)] — sabit kanat TECS
    extra_mags: list[pd.DataFrame] = field(default_factory=list)  # ikinci/üçüncü pusula
    events: list[dict[str, Any]] = field(default_factory=list)  # mod, hata, failsafe, arm...
    messages: list[dict[str, Any]] = field(default_factory=list)  # MSG / log metinleri
    params: dict[str, float] = field(default_factory=dict)
    param_changes: list[dict[str, Any]] = field(default_factory=list)  # uçuş sırasında değişen parametreler
    commands: list[dict[str, Any]] = field(default_factory=list)  # CMD / MAVC (görev ve komutlar)
    motor_pwm_range: tuple[float, float] = (1000.0, 2000.0)
    raw: dict[str, pd.DataFrame] = field(default_factory=dict)  # ham mesajlar (isteğe bağlı)
    meta: dict[str, Any] = field(default_factory=dict)  # okuyucu bilgisi (motor, bozuk bayt...)

    # ------------------------------------------------------------------ yardımcılar
    @property
    def vehicle_label(self) -> str:
        """Raporlarda gösterilen ad, ör. "ArduPilot multikopter"."""
        ap = AUTOPILOT_LABELS.get(self.autopilot, self.autopilot)
        return f"{ap} {VEHICLE_LABELS.get(self.vehicle_type, 'araç')}"

    def table(self, name: str) -> pd.DataFrame | None:
        value = getattr(self, name, None)
        if isinstance(value, pd.DataFrame) and not value.empty:
            return value
        return None

    def has(self, *names: str) -> bool:
        return all(self.table(n) is not None for n in names)

    def available_tables(self) -> list[str]:
        return [n for n in TABLE_FIELDS if self.table(n) is not None]

    def events_of(self, *types: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("type") in types]

    @property
    def system_id(self) -> int | None:
        """Aracın MAVLink sistem kimliği (ArduPilot ≥ 4.7: MAV_SYSID, öncesi: SYSID_THISMAV, PX4: MAV_SYS_ID)."""
        for name in ("MAV_SYSID", "SYSID_THISMAV", "MAV_SYS_ID"):
            if name in self.params:
                return int(self.params[name])
        return None

    def armed_intervals(self) -> list[tuple[float, float]]:
        """Arm'lı zaman aralıkları. Olay yoksa tüm log arm'lı kabul edilir."""
        arms = sorted((e for e in self.events if e.get("type") in ("arm", "disarm")), key=lambda e: e["t"])
        if not arms:
            return [(0.0, self.duration_s)] if self.duration_s > 0 else []
        intervals: list[tuple[float, float]] = []
        start: float | None = None
        for e in arms:
            if e["type"] == "arm" and start is None:
                start = float(e["t"])
            elif e["type"] == "disarm" and start is not None:
                intervals.append((start, float(e["t"])))
                start = None
            elif e["type"] == "disarm" and start is None and not intervals:
                # log arm'lı başlamış
                intervals.append((0.0, float(e["t"])))
        if start is not None:
            intervals.append((start, self.duration_s))
        return intervals


@dataclass
class Finding:
    """Bir analiz modülünün tespit ettiği bulgu."""

    analyzer: str  # "vibration"
    code: str  # "VIB_HIGH_Z"
    severity: Severity
    title: str  # "Z ekseninde yüksek titreşim"
    description: str  # ne bulundu, sayısal değerlerle
    recommendation: str  # ne yapmalı
    t_start: float | None = None  # olayın başladığı an
    t_end: float | None = None  # None: tek bir an
    metrics: dict[str, Any] = field(default_factory=dict)
    plot_hint: list[str] = field(default_factory=list)
    category: str = "health"  # "health" | "security" | "anomaly" | "summary"
    context_s: float = 0.0  # olaydan önce de incelenmesi gereken süre (sn)

    @property
    def span(self) -> tuple[float, float] | None:
        """Grafik ve haritada vurgulanan aralık: olayın kendisi ve öncesindeki ``context_s`` saniye."""
        if self.t_start is None:
            return None
        end = self.t_start + 2.0 if self.t_end is None else max(self.t_end, self.t_start + 0.5)
        return max(0.0, self.t_start - self.context_s), end

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        d["metrics"] = {k: _jsonable(v) for k, v in self.metrics.items()}
        d["t_start"] = _jsonable(self.t_start)
        d["t_end"] = _jsonable(self.t_end)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Finding:
        d = dict(d)
        d["severity"] = Severity(d["severity"])
        return cls(**d)


@dataclass
class AnalysisResult:
    """Bir logun tam analiz sonucu."""

    log: FlightLog
    findings: list[Finding]
    score: int
    summary: dict[str, Any]
    analyzers_run: list[str] = field(default_factory=list)
    analyzers_skipped: dict[str, str] = field(default_factory=dict)
    anomaly: dict[str, Any] | None = None  # ML sonuçları (opsiyonel)
    security: dict[str, Any] | None = None  # güvenlik değerlendirmesi
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def health_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.category not in ("security", "anomaly")]

    @property
    def anomaly_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.category == "anomaly"]

    @property
    def security_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.category == "security"]

    def counts(self) -> dict[str, int]:
        c = {s.value: 0 for s in Severity}
        for f in self.findings:
            c[f.severity.value] += 1
        return c

    @property
    def has_critical(self) -> bool:
        return any(f.severity is Severity.CRITICAL for f in self.health_findings)

    @property
    def score_color(self) -> str:
        return score_color(self.score, self.has_critical)

    @property
    def score_label(self) -> str:
        return score_label(self.score, self.has_critical)

    def to_dict(self) -> dict[str, Any]:
        log = self.log
        return {
            "file": log.source_path,
            "autopilot": log.autopilot,
            "vehicle_type": log.vehicle_type,
            "firmware_version": log.firmware_version,
            "board": log.board,
            "start_time_utc": log.start_time_utc.isoformat() if log.start_time_utc is not None else None,
            "duration_s": round(log.duration_s, 2),
            "score": self.score,
            "score_label": self.score_label,
            "counts": self.counts(),
            "summary": {k: _jsonable(v) for k, v in self.summary.items()},
            "findings": [f.to_dict() for f in self.findings],
            "analyzers_run": self.analyzers_run,
            "analyzers_skipped": self.analyzers_skipped,
            "security": _jsonable(self.security),
            "anomaly": _jsonable(
                {k: v for k, v in (self.anomaly or {}).items() if k != "series"} if self.anomaly else None
            ),
            "timings": {k: round(v, 3) for k, v in self.timings.items()},
        }


# ---------------------------------------------------------------------- skor
def compute_score(findings: list[Finding], weights: dict[str, float] | None = None) -> int:
    """Sağlık skoru: 100'den başla, CRITICAL −20, WARNING −7, INFO 0; alt sınır 0.

    Güvenlik bulguları (ayrı risk seviyesi olarak raporlanır) ve ML anomali
    bulguları (doğrulanmamış işaretler) sağlık skorunu etkilemez.
    """
    w = {"critical": 20.0, "warning": 7.0, "info": 0.0}
    if weights:
        w.update(weights)
    score = 100.0
    for f in findings:
        if f.category in ("security", "anomaly"):
            continue
        score -= w.get(f.severity.value, 0.0)
    return int(max(0, min(100, round(score))))


def score_color(score: int, has_critical: bool = False) -> str:
    """Skor rengi. Kritik bulgu varsa skor yüksek olsa bile en iyi ihtimalle sarı."""
    if score >= 80 and not has_critical:
        return "#2ca02c"
    if score >= 50:
        return "#e6a700"
    return "#d62728"


def score_label(score: int, has_critical: bool = False) -> str:
    """Skor etiketi. Kritik bulgu varsa skor yüksek olsa bile en iyi ihtimalle "Dikkat"."""
    if score >= 80 and not has_critical:
        return "İyi"
    if score >= 50:
        return "Dikkat"
    return "Kötü"


def _jsonable(v: Any) -> Any:
    """numpy/pandas değerlerini JSON'a uygun hale getirir."""
    if v is None or isinstance(v, (str, bool)):
        return v
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 4)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, Enum):
        return v.value
    return str(v)
