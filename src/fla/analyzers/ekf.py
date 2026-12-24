"""EKF analizi: innovation test oranları, çekirdek değişimi."""

from __future__ import annotations

from typing import Any

import numpy as np

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_part, fmt_intervals, fmt_time, runs, total_duration
from fla.models import Finding, FlightLog, Severity

RATIO_INFO = {
    "vel_ratio": ("hız", "GPS hız ölçümü", "gps"),
    "pos_ratio": ("konum", "GPS konum ölçümü", "gps"),
    "hgt_ratio": ("irtifa", "barometre / GPS irtifa", "baro"),
    "mag_ratio": ("pusula", "manyetometre", "compass"),
    "tas_ratio": ("hava hızı", "hava hızı sensörü", "airspeed"),
}
REC = {
    "gps": "GPS kalitesini (GPS bulguları), GPS glitch ve parazit kaynaklarını kontrol edin.",
    "baro": "Barometreyi pervane hava akımından ve ışıktan köpükle koruyun; titreşimi azaltın.",
    "compass": "Pusula kalibrasyonunu yenileyin, akım kaynaklı paraziti (pusula bulguları) giderin.",
    "airspeed": "Pitot tüpünü ve hava hızı kalibrasyonunu kontrol edin.",
}


class EKFAnalyzer(BaseAnalyzer):
    name = "ekf"
    title_tr = "EKF (konum kestirimi)"
    required = ["ekf"]
    order = 70

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "ekf")
        ekf = airborne_part(log.ekf, log, cfg)
        assert ekf is not None
        t = ekf.index.to_numpy(dtype=float)
        warn = float(c.get("ratio_warn", 1.0))
        elev = float(c.get("ratio_elevated", 0.5))
        min_dur = float(c.get("min_reject_duration_s", 0.5))
        out: list[Finding] = []
        rejected: list[str] = []
        all_iv: list[tuple[float, float]] = []
        metrics: dict[str, Any] = {}
        for col, (tr, _sensor, _) in RATIO_INFO.items():
            if col not in ekf:
                continue
            s = ekf[col].astype(float).to_numpy()
            if not np.isfinite(s).any():
                continue
            metrics[f"max_{col}"] = float(np.nanmax(s))
            iv = runs(s > warn, t, min_dur)
            if iv:
                rejected.append(f"{tr} (maks {np.nanmax(s):.2f}, {total_duration(iv):.1f} sn)")
                all_iv += iv
        if rejected:
            worst_col = max(
                (k for k in RATIO_INFO if f"max_{k}" in metrics), key=lambda k: metrics[f"max_{k}"]
            )
            out.append(
                self.finding(
                    "EKF_INNOVATION_HIGH",
                    Severity.WARNING,
                    "EKF ölçümleri reddetti (innovation oranı > 1)",
                    "EKF test oranı 1'i aşan ölçümler: " + "; ".join(rejected) + f". Aralıklar: "
                    f"{fmt_intervals(sorted(all_iv))}. Oran > 1, sensör ölçümünün EKF tahminiyle uyuşmadığı "
                    f"ve reddedildiği anlamına gelir; uzun sürerse EKF failsafe tetiklenir.",
                    REC[RATIO_INFO[worst_col][2]],
                    t_start=min(a for a, _ in all_iv),
                    t_end=max(b for _, b in all_iv),
                    metrics=metrics,
                    plot_hint=["ekf"],
                )
            )
        # uzun süreli yüksek oran (eğilim)
        frac_min = float(c.get("elevated_fraction", 0.2))
        for col, (tr, sensor, key) in RATIO_INFO.items():
            if col not in ekf:
                continue
            s = ekf[col].astype(float)
            frac = float((s > elev).mean())
            if frac > frac_min:
                out.append(
                    self.finding(
                        "EKF_RATIO_ELEVATED",
                        Severity.INFO if rejected else Severity.WARNING,
                        f"EKF {tr} test oranı uzun süre yüksek",
                        f"{sensor} test oranı uçuşun %{frac * 100:.0f} kadarında {elev} üstünde (medyan "
                        f"{s.median():.2f}). Sensörde sistematik bir sorun eğilimi.",
                        REC[key],
                        metrics={f"elevated_frac_{col}": frac},
                        plot_hint=["ekf"],
                    )
                )
        # çekirdek değişimi
        switches = [e for e in log.events if e.get("subsys_name") == "EKF_PRIMARY"]
        if switches:
            out.append(
                self.finding(
                    "EKF_LANE_SWITCH",
                    Severity.INFO,
                    "EKF birincil çekirdek değişti",
                    f"{len(switches)} kez EKF çekirdek değişimi (lane switch): "
                    + ", ".join(fmt_time(e["t"]) for e in switches[:5])
                    + ". Bir IMU/sensör diğerlerinden farklı ölçüm veriyor.",
                    "IMU'ların titreşim ve sıcaklık farklarını karşılaştırın; sorunlu IMU'yu tespit edin.",
                    t_start=switches[0]["t"],
                    plot_hint=["ekf"],
                )
            )
        return out
