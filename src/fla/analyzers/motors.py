"""Motor dengesi analizi: hover dengesizliği, ağırlık merkezi, yaw dengesi, doyum, hover gazı."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_part, hover_mask, interp_to, runs, throttle_series
from fla.models import Finding, FlightLog, Severity

# Quad motor konumları (x: ileri +, y: sağ +) ve dönüş yönü (+1 CCW, -1 CW) — ArduPilot sıralaması
QUAD_LAYOUTS: dict[str, dict[int, tuple[float, float, int]]] = {
    "X": {1: (1, 1, 1), 2: (-1, -1, 1), 3: (1, -1, -1), 4: (-1, 1, -1)},
    "PLUS": {1: (0, 1, 1), 2: (0, -1, 1), 3: (1, 0, -1), 4: (-1, 0, -1)},
}
SIDE_TR = {(1, 0): "ön", (-1, 0): "arka", (0, 1): "sağ", (0, -1): "sol"}


def quad_layout(log: FlightLog) -> dict[int, tuple[float, float, int]] | None:
    if log.motors is None or log.motors.shape[1] != 4:
        return None
    if log.autopilot == "px4":
        # PX4 quad X: 1 ön sağ CCW, 2 arka sol CCW, 3 ön sol CW, 4 arka sağ CW (ArduPilot ile aynı düzen)
        return QUAD_LAYOUTS["X"]
    ftype = int(log.params.get("FRAME_TYPE", 1))
    return QUAD_LAYOUTS["PLUS"] if ftype == 0 else QUAD_LAYOUTS["X"]


class MotorAnalyzer(BaseAnalyzer):
    name = "motors"
    title_tr = "Motor dengesi"
    required = ["motors"]
    order = 30
    vehicles = frozenset({"copter"})  # hover, motor karışımı: multikopter

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "motors")
        motors = log.motors
        assert motors is not None
        pmin, pmax = log.motor_pwm_range
        norm = ((motors - pmin) / (pmax - pmin)).clip(-0.1, 1.1)
        air = airborne_part(norm, log, cfg, fallback_all=False)
        if air is None or len(air) < 10:
            return []
        out: list[Finding] = []

        # ---------------------------------------------------------------- hover dengesizliği
        hm = hover_mask(log, norm.index, cfg)
        hover = norm[hm]
        hover_s = float(hm.sum()) / max(_rate(norm), 1e-6)
        if hover_s < float(c.get("hover_min_duration_s", 3.0)):
            hover = air  # hover bulunamadı: tüm uçuş
        means = hover.mean()
        overall = float(means.mean())
        if overall > 0.05:
            dev = (means - overall) / overall
            warn = float(c.get("hover_imbalance_warn", 0.10))
            crit = float(c.get("hover_imbalance_critical", 0.20))
            high = [int(m[1:]) for m, d in dev.items() if d > warn]
            layout = quad_layout(log)
            metrics = {f"hover_{k}": float(v) for k, v in means.items()}
            metrics.update({f"dev_{k}": float(v) for k, v in dev.items()})
            classified = False
            if layout and len(high) == 2:
                a, b = (layout[high[0]], layout[high[1]])
                if a[2] != b[2]:  # farklı dönüş yönü → komşu motorlar → ağırlık merkezi
                    side = (np.sign(a[0] + b[0]), np.sign(a[1] + b[1]))
                    side_txt = SIDE_TR.get((int(side[0]), int(side[1])), "bir")
                    classified = True
                    out.append(
                        self.finding(
                            "MOT_COG_OFFSET",
                            Severity.WARNING,
                            f"Ağırlık merkezi {side_txt} tarafa kaymış",
                            f"Hover'da {side_txt} taraftaki motorlar (M{high[0]}, M{high[1]}) ortalamadan "
                            f"%{dev.iloc[high[0] - 1] * 100:.0f} / %{dev.iloc[high[1] - 1] * 100:.0f} daha fazla "
                            f"çalışıyor. Bu, ağırlık merkezinin {side_txt} tarafa kaydığını gösterir.",
                            "Batarya ve yük konumunu ayarlayarak ağırlık merkezini gövde merkezine getirin; "
                            "denge noktasını gövdeyi iki parmakla kaldırarak kontrol edin.",
                            metrics=metrics,
                            plot_hint=["motors"],
                        )
                    )
                else:  # çapraz (aynı yönde dönen) çift → yaw dengesizliği
                    classified = True
                    out.append(self._yaw_finding(dev, layout, metrics, both_high=high))
            if not classified and len(high) >= 1:
                k = int(dev.idxmax()[1:])
                d = float(dev.max())
                sev = Severity.CRITICAL if d > crit else Severity.WARNING
                out.append(
                    self.finding(
                        "MOT_IMBALANCE",
                        sev,
                        f"Motor {k} sürekli yüksek çalışıyor",
                        f"Hover'da M{k} çıkışı ortalamadan %{d * 100:.0f} fazla (sınır %{warn * 100:.0f}). "
                        f"Ortalama motor çıkışları: "
                        + ", ".join(f"{m.upper()}={v:.2f}" for m, v in means.items())
                        + ". Tek bir motorun sürekli fazla çalışması o motorun itki üretemediğini gösterir.",
                        f"M{k} için: motor yataklarını ve sargısını, ESC'yi, pervaneyi (doğru yön, hasar, sıkılık) "
                        "kontrol edin; motorun gövdeye dik monte edildiğinden emin olun. Motorlar arası sıcaklık "
                        "farkı (uçuş sonrası elle) ipucu verir.",
                        metrics=metrics,
                        plot_hint=["motors"],
                    )
                )
            # CW/CCW grup farkı (dengesizlik zaten yaw olarak sınıflanmadıysa)
            if layout and not any(f.code == "MOT_YAW_IMBALANCE" for f in out):
                ccw = np.mean([means.iloc[m - 1] for m, v in layout.items() if v[2] == 1])
                cw = np.mean([means.iloc[m - 1] for m, v in layout.items() if v[2] == -1])
                gdiff = (ccw - cw) / overall
                metrics["yaw_group_diff"] = float(gdiff)
                if abs(gdiff) > float(c.get("yaw_group_imbalance_warn", 0.15)) and not out:
                    out.append(self._yaw_finding(dev, layout, metrics, group_diff=float(gdiff)))

        # ---------------------------------------------------------------- doyum
        margin = float(c.get("saturation_margin_pwm", 50)) / (pmax - pmin)
        sat = (air >= 1.0 - margin).any(axis=1)
        frac = float(sat.mean())
        if frac > float(c.get("saturation_fraction_warn", 0.02)):
            per_motor = (air >= 1.0 - margin).mean()
            worst = str(per_motor.idxmax())
            iv = runs(sat.to_numpy(), air.index.to_numpy(dtype=float), 0.2)
            out.append(
                self.finding(
                    "MOT_SATURATION",
                    Severity.CRITICAL if frac > 0.10 else Severity.WARNING,
                    "Motor çıkışı doyumda (maksimuma yakın)",
                    f"Uçuşun %{frac * 100:.1f}'inde en az bir motor maksimum PWM'e ({pmax:.0f}) "
                    f"{c.get('saturation_margin_pwm', 50)} µs'den yakın; en çok {worst.upper()} "
                    f"(%{per_motor[worst] * 100:.1f}). Doyumda kontrolcü tutum ve irtifayı aynı anda "
                    f"koruyamaz; kontrol otoritesi kaybı riski vardır.",
                    "Araç ağırlığını azaltın veya daha güçlü motor/pervane/batarya (daha yüksek hücre sayısı) "
                    "kullanın; agresif manevraları ve kuvvetli rüzgârda uçuşu sınırlayın.",
                    t_start=iv[0][0] if iv else None,
                    t_end=iv[-1][1] if iv else None,
                    metrics={"saturation_fraction": frac},
                    plot_hint=["motors"],
                )
            )

        # ---------------------------------------------------------------- hover gazı
        thr = throttle_series(log)
        hover_thr = None
        if thr is not None:
            vals = interp_to(thr, norm.index[hm]) if hm.sum() > 5 else interp_to(thr, air.index)
            if len(vals):
                hover_thr = float(np.nanmedian(vals))
        if hover_thr is None or not np.isfinite(hover_thr):
            hover_thr = log.params.get("MOT_THST_HOVER")
        if hover_thr is not None and hover_thr > float(c.get("hover_throttle_warn", 0.6)):
            out.append(
                self.finding(
                    "MOT_HOVER_THROTTLE_HIGH",
                    Severity.WARNING,
                    "Hover gazı yüksek (araç ağır)",
                    f"Hover gaz seviyesi ≈{hover_thr:.2f} (sınır {c.get('hover_throttle_warn', 0.6)}). "
                    f"Manevra ve rüzgâr için yeterli itki payı kalmıyor; ideal hover gazı 0.3–0.5 aralığıdır.",
                    "Ağırlığı azaltın veya daha yüksek itki üreten motor/pervane kombinasyonuna geçin. "
                    "ArduPilot'ta MOT_THST_HOVER öğrenilen değerini ve MOT_HOVER_LEARN'ü kontrol edin.",
                    metrics={"hover_throttle": hover_thr},
                    plot_hint=["motors"],
                )
            )
        return out

    def _yaw_finding(
        self,
        dev: pd.Series,
        layout: dict[int, tuple[float, float, int]],
        metrics: dict[str, Any],
        both_high: list[int] | None = None,
        group_diff: float | None = None,
    ) -> Finding:
        if both_high:
            spin = "saat yönünün tersine (CCW)" if layout[both_high[0]][2] == 1 else "saat yönünde (CW)"
            detail = (
                f"çapraz motorlar M{both_high[0]} ve M{both_high[1]} ({spin} dönen grup) daha fazla çalışıyor"
            )
        else:
            spin = "CCW" if (group_diff or 0) > 0 else "CW"
            detail = f"{spin} grubu ortalamadan %{abs(group_diff or 0) * 100:.0f} fazla çalışıyor"
        return self.finding(
            "MOT_YAW_IMBALANCE",
            Severity.WARNING,
            "Yaw (dönüş) dengesizliği",
            f"Hover'da {detail}. Kontrolcü aracın kendi ekseni etrafında dönmesini engellemek için bir "
            "dönüş yönündeki motorları sürekli daha fazla çalıştırıyor.",
            "Motorların gövdeye tam dik monte edildiğini (eğik motor) kontrol edin; kolların burulmasını, "
            "pervane yönlerini ve aynı tip pervane kullanıldığını doğrulayın.",
            metrics=metrics,
            plot_hint=["motors"],
        )


def _rate(df: pd.DataFrame) -> float:
    t = df.index.to_numpy(dtype=float)
    if len(t) < 3:
        return 1.0
    dt = float(np.median(np.diff(t)))
    return 1.0 / dt if dt > 0 else 1.0
