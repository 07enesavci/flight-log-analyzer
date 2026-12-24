"""Motor dengesi analizi: hover dengesizliği, ağırlık merkezi, yaw dengesi, doyum, hover gazı."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import (
    airborne_part,
    hover_mask,
    interp_to,
    runs,
    single_outlier,
    throttle_series,
)
from fla.models import Finding, FlightLog, Severity

Layout = dict[int, tuple[float, float, int]]

# Quad motor konumları (x: ileri +, y: sağ +) ve dönüş yönü (+1 CCW, -1 CW, 0 yaw'a katkısı yok).
# Anahtar ArduPilot FRAME_TYPE; kaynak: AP_MotorsMatrix::setup_quad_matrix. V kuyruk (4) ve A kuyruk (5)
# gövdelerde ön/arka motorlar tasarım gereği farklı yüklendiğinden denge yorumu yapılmaz.
_X: Layout = {1: (1, 1, 1), 2: (-1, -1, 1), 3: (1, -1, -1), 4: (-1, 1, -1)}
_PLUS: Layout = {1: (0, 1, 1), 2: (0, -1, 1), 3: (1, 0, -1), 4: (-1, 0, -1)}
_BF_X: Layout = {1: (-1, 1, -1), 2: (1, 1, 1), 3: (-1, -1, 1), 4: (1, -1, -1)}


def _spin(layout: Layout, factor: int) -> Layout:
    return {m: (x, y, yaw * factor) for m, (x, y, yaw) in layout.items()}


QUAD_LAYOUTS: dict[int, Layout] = {
    0: _PLUS,
    1: _X,
    2: _X,  # V
    3: _spin(_X, -1),  # H
    6: _spin(_PLUS, -1),
    12: _BF_X,
    13: {1: (1, 1, 1), 2: (1, -1, -1), 3: (-1, -1, 1), 4: (-1, 1, -1)},  # DJI X
    14: {1: (1, 1, 1), 2: (-1, 1, -1), 3: (-1, -1, 1), 4: (1, -1, -1)},  # saat yönünde X
    16: _spin(_PLUS, 0),  # NYT: yaw servolarla
    17: _spin(_X, 0),
    18: _spin(_BF_X, -1),
    19: {1: (1, 1, 1), 2: (-1, 0, -1), 3: (-1, 0, 1), 4: (1, -1, -1)},  # Y4
}


def quad_layout(log: FlightLog) -> Layout | None:
    """Dört motorlu gövdede motorların konumu ve dönüş yönü; bilinmeyen gövde tipinde ``None``."""
    if log.motors is None or log.motors.shape[1] != 4:
        return None
    if log.autopilot == "px4":
        rotors = [[log.params.get(f"CA_ROTOR{k}_{f}", 0.0) for f in ("PX", "PY", "KM")] for k in range(4)]
        if all(km and (px or py) for px, py, km in rotors):
            return {
                k + 1: (float(np.sign(px)), float(np.sign(py)), int(np.sign(km)))
                for k, (px, py, km) in enumerate(rotors)
            }
        return _X  # PX4 quad X varsayılanı ArduPilot X ile aynı düzendedir
    return QUAD_LAYOUTS.get(int(log.params.get("FRAME_TYPE", 1)))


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
        # Yeterli hover yoksa denge yorumlanmaz: ileri uçuşta ve manevrada motorlar doğal olarak farklı çalışır
        hm = hover_mask(log, norm.index, cfg)
        hover_s = float(hm.sum()) / max(_rate(norm), 1e-6)
        has_hover = hover_s >= float(c.get("hover_min_duration_s", 3.0))
        means = norm[hm].mean()
        overall = float(means.mean())
        if has_hover and overall > 0.05:
            dev = (means - overall) / overall
            warn = float(c.get("hover_imbalance_warn", 0.10))
            crit = float(c.get("hover_imbalance_critical", 0.20))
            metrics = {f"hover_{k}": float(v) for k, v in means.items()}
            metrics.update({f"dev_{k}": float(v) for k, v in dev.items()})
            weak = single_outlier(means)
            if weak is not None and dev[weak] > warn:
                out.append(self._single_finding(str(weak), means, dev, warn, crit, metrics))
            else:
                out += self._group_findings(quad_layout(log), means, overall, c, metrics)
                if len(means) > 4 and float(dev.max()) > crit:  # altı ve sekiz motorda grup yorumu yapılmıyor
                    out.append(self._mixed_finding(means, dev, metrics))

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
                    f"Uçuşun %{frac * 100:.1f} kadarında en az bir motor maksimum PWM'e ({pmax:.0f}) "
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
        if thr is not None and has_hover:
            hover_thr = float(np.nanmedian(interp_to(thr, norm.index[hm])))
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

    def _single_finding(
        self,
        motor: str,
        means: pd.Series,
        dev: pd.Series,
        warn: float,
        crit: float,
        metrics: dict[str, Any],
    ) -> Finding:
        k, d = motor.upper(), float(dev[motor])
        return self.finding(
            "MOT_IMBALANCE",
            Severity.CRITICAL if d > crit else Severity.WARNING,
            f"Motor {k[1:]} sürekli yüksek çalışıyor",
            f"Hover'da {k} çıkışı ortalamadan %{d * 100:.0f} fazla (sınır %{warn * 100:.0f}). Ortalama motor "
            f"çıkışları: {_levels(means)}. Diğer motorlar birbirine yakınken tek bir motorun sürekli fazla "
            "çalışması, o motorun itki üretemediğini gösterir.",
            f"{k} için: motor yataklarını ve sargısını, ESC'yi, pervaneyi (doğru yön, hasar, sıkılık) "
            "kontrol edin; motorun gövdeye dik monte edildiğinden emin olun. Motorlar arası sıcaklık "
            "farkı (uçuş sonrası elle) ipucu verir.",
            metrics=metrics,
            plot_hint=["motors"],
        )

    def _mixed_finding(self, means: pd.Series, dev: pd.Series, metrics: dict[str, Any]) -> Finding:
        return self.finding(
            "MOT_IMBALANCE",
            Severity.WARNING,
            "Motorlar arasında büyük fark var",
            f"Hover'da en çok çalışan motor ({str(dev.idxmax()).upper()}) ortalamadan %{dev.max() * 100:.0f} fazla. "
            f"Ortalama motor çıkışları: {_levels(means)}. Fark tek bir motora veya tek bir nedene "
            "bağlanamıyor; ağırlık merkezi kayması, eğik motor ve zayıf motor birlikte olabilir.",
            "Önce ağırlık merkezini ortalayın ve motorların gövdeye dik olduğunu doğrulayın; fark sürerse en çok "
            "çalışan motorun pervanesini, yataklarını ve ESC'sini kontrol edin.",
            metrics=metrics,
            plot_hint=["motors"],
        )

    def _group_findings(
        self,
        layout: Layout | None,
        means: pd.Series,
        overall: float,
        c: dict[str, Any],
        metrics: dict[str, Any],
    ) -> list[Finding]:
        """Ön-arka, sağ-sol ve CCW-CW grup farkları: dört motorda birbirinden bağımsız üç denge ekseni."""
        if layout is None:
            return []

        def split(axis: int) -> tuple[float, list[int], list[int]]:
            plus = [m for m, v in layout.items() if v[axis] > 0]
            minus = [m for m, v in layout.items() if v[axis] < 0]
            if not plus or not minus:
                return 0.0, plus, minus
            diff = float(np.mean([means[f"m{m}"] for m in plus]) - np.mean([means[f"m{m}"] for m in minus]))
            return diff / overall, plus, minus

        out: list[Finding] = []
        cog_limit = float(c.get("cog_group_imbalance_warn", 0.20))
        axes = (
            ("front_back_diff", ("ön", "arka"), split(0)),
            ("right_left_diff", ("sağ", "sol"), split(1)),
        )
        # Kayma her yöne olabilir: iki eksendeki fark birlikte değerlendirilir, çapraz kaymada iki yön de söylenir
        shift = float(np.hypot(axes[0][2][0], axes[1][2][0]))
        sides, details = [], []
        for key, names, (diff, plus, minus) in axes:
            metrics[key] = diff
            if shift > cog_limit and abs(diff) > 0.4 * shift:
                high, low = names if diff > 0 else names[::-1]
                sides.append(high)
                details.append(
                    f"{high} taraftaki motorlar ({_names(plus if diff > 0 else minus)}) {low} taraftakilerden "
                    f"%{abs(diff) * 100:.0f} fazla"
                )
        yaw_diff, ccw, cw = split(2)
        metrics["yaw_group_diff"] = yaw_diff
        if sides:
            side = " ve ".join(sides)
            out.append(
                self.finding(
                    "MOT_COG_OFFSET",
                    Severity.WARNING,
                    f"Ağırlık merkezi {side} tarafa kaymış",
                    f"Hover'da {'; '.join(details)} çalışıyor (sınır %{cog_limit * 100:.0f}). Bu, ağırlık merkezinin "
                    f"{side} tarafa kaydığını gösterir.",
                    "Batarya ve yük konumunu ayarlayarak ağırlık merkezini gövde merkezine getirin; "
                    "denge noktasını gövdeyi iki parmakla kaldırarak kontrol edin.",
                    metrics=metrics,
                    plot_hint=["motors"],
                )
            )
        yaw_limit = float(c.get("yaw_group_imbalance_warn", 0.15))
        if abs(yaw_diff) > yaw_limit:
            spin, group = ("saat yönünün tersine (CCW)", ccw) if yaw_diff > 0 else ("saat yönünde (CW)", cw)
            out.append(
                self.finding(
                    "MOT_YAW_IMBALANCE",
                    Severity.WARNING,
                    "Yaw (dönüş) dengesizliği",
                    f"Hover'da {spin} dönen motorlar ({_names(group)}) diğer gruptan %{abs(yaw_diff) * 100:.0f} fazla "
                    f"çalışıyor (sınır %{yaw_limit * 100:.0f}). Kontrolcü aracın kendi ekseni etrafında dönmesini "
                    "engellemek için bir dönüş yönündeki motorları sürekli daha fazla çalıştırıyor.",
                    "Motorların gövdeye tam dik monte edildiğini (eğik motor) kontrol edin; kolların burulmasını, "
                    "pervane yönlerini ve aynı tip pervane kullanıldığını doğrulayın.",
                    metrics=metrics,
                    plot_hint=["motors"],
                )
            )
        return out


def _levels(means: pd.Series) -> str:
    return ", ".join(f"{str(m).upper()}={v:.2f}" for m, v in means.items())


def _names(motors: list[int]) -> str:
    return ", ".join(f"M{m}" for m in motors)


def _rate(df: pd.DataFrame) -> float:
    t = df.index.to_numpy(dtype=float)
    if len(t) < 3:
        return 1.0
    dt = float(np.median(np.diff(t)))
    return 1.0 / dt if dt > 0 else 1.0
