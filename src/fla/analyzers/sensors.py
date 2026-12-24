"""Sensör sağlığı: uçuşta bozulan ivmeölçer, jiroskop, barometre ve pusula.

Otopilotun kendi sağlık bayraklarına (ArduPilot ``IMU.AH/GH``, ``BARO.Health``, ``MAG.Health``; PX4
``sensors_status_*``) ve değeri donmuş IMU'lara bakar. Arıza aralıklarını ayrıştırıcı çıkarır.
"""

from __future__ import annotations

from typing import Any

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_intervals, fmt_intervals, merge_intervals, total_duration
from fla.models import Finding, FlightLog, Severity

Intervals = list[tuple[float, float]]

_BOARD = (
    "Bu uçuş kontrol kartıyla uçmayın: IMU arızası kontrol kaybına yol açar. {check}; arıza tekrarlarsa kartı "
    "değiştirin. Aşırı titreşimi ve gevşek montajı da kontrol edin."
)
# tür → (kod, ad, ilgili grafikler, öneri)
SENSORS = {
    "accel": (
        "SENSOR_ACCEL_FAIL",
        "ivmeölçer",
        ["vibration", "attitude", "ekf"],
        _BOARD.format(check="İvmeölçeri yeniden kalibre edin"),
    ),
    "gyro": (
        "SENSOR_GYRO_FAIL",
        "jiroskop",
        ["attitude", "ekf"],
        _BOARD.format(check="Kartı hareketsizken yeniden başlatıp jiroskop kalibrasyonunu kontrol edin"),
    ),
    "baro": (
        "SENSOR_BARO_FAIL",
        "barometre",
        ["overview", "ekf"],
        "Barometrenin bağlantısını (harici ise I2C kablosunu) ve kutudaki nemi, tozu kontrol edin. Barometre yoksa "
        "irtifa GPS'e kalır: sorun giderilmeden görev uçuşu ve alçak uçuş yapmayın.",
    ),
    "mag": (
        "SENSOR_MAG_FAIL",
        "pusula",
        ["compass", "ekf"],
        "Harici pusulanın I2C kablosunu ve konnektörünü kontrol edin (en sık neden uzun veya gevşek kablodur). "
        "Arızalı pusulayı kapatın (ArduPilot: COMPASS_USEx = 0; PX4: CAL_MAGx_PRIO = 0) veya değiştirip kalibre edin.",
    ),
}


def _overlap(a: Intervals, b: Intervals) -> Intervals:
    return [(max(x0, y0), min(x1, y1)) for x0, x1 in a for y0, y1 in b if min(x1, y1) > max(x0, y0)]


def faults_in_flight(log: FlightLog, cfg: dict[str, Any], kind: str) -> dict[int, Intervals]:
    """Uçuşta en az ``sensors.min_fault_s`` süren arızalar: sensör no → aralıklar."""
    min_s = float((cfg.get("sensors") or {}).get("min_fault_s", 0.5))
    air = airborne_intervals(log, cfg)
    out: dict[int, Intervals] = {}
    for f in log.meta.get("sensor_faults", []):
        iv = _overlap([(f["t0"], f["t1"])], air) if f["kind"] == kind else []
        if iv and total_duration(iv) >= min_s:
            out.setdefault(int(f["instance"]), []).extend(iv)
    return {k: merge_intervals(iv) for k, iv in out.items()}


class SensorHealthAnalyzer(BaseAnalyzer):
    name = "sensors"
    title_tr = "Sensör sağlığı"
    required = []
    order = 65

    def can_run(self, log: FlightLog) -> bool:
        return bool(log.meta.get("sensor_counts"))

    def missing(self, log: FlightLog) -> list[str]:
        return ["sensör sağlık bayrakları"]

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        min_s = float(self.section(cfg, "sensors").get("min_fault_s", 0.5))
        out = []
        for kind, (code, name, plots, advice) in SENSORS.items():
            faults = faults_in_flight(log, cfg, kind)
            if not faults:
                continue
            installed = max(int(log.meta["sensor_counts"].get(kind, 0)), len(faults))
            every = merge_intervals([x for iv in faults.values() for x in iv])
            together = every
            for iv in faults.values():
                together = _overlap(together, iv)
            no_backup = len(faults) == installed and total_duration(together) >= min_s
            records = [
                f
                for f in log.meta["sensor_faults"]
                if f["kind"] == kind and _overlap([(f["t0"], f["t1"])], every)
            ]
            signs = ["otopilotça sağlıksız işaretlendi"] if any(not f["frozen"] for f in records) else []
            signs += ["hep aynı değeri verdi (dondu)"] if any(f["frozen"] for f in records) else []
            out.append(
                self.finding(
                    code,
                    Severity.CRITICAL if no_backup or kind in ("accel", "gyro") else Severity.WARNING,
                    f"Uçuşta {name} arızası",
                    f"{', '.join(str(k + 1) for k in sorted(faults))} numaralı {name} (toplam {installed} adet) "
                    f"{total_duration(every):.1f} sn boyunca {' ve '.join(signs)}: {fmt_intervals(every)}. "
                    + ("Çalışan yedek kalmadı." if no_backup else "Diğer sensörler çalışmaya devam etti."),
                    advice,
                    t_start=every[0][0],
                    t_end=every[-1][1],
                    metrics={
                        "sensors": [k + 1 for k in sorted(faults)],
                        "installed": installed,
                        "duration_s": total_duration(every),
                    },
                    plot_hint=plots,
                )
            )
        return out
