"""Pusula analizi: alan büyüklüğü değişimi, akım/gaz paraziti, çoklu pusula tutarlılığı, yön-rota farkı."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_part, interp_to, throttle_series, wrap180
from fla.models import Finding, FlightLog, Severity


def field_strength(mag: pd.DataFrame) -> pd.Series:
    return np.sqrt(mag["mag_x"] ** 2 + mag["mag_y"] ** 2 + mag["mag_z"] ** 2)


def mag_heading(mag: pd.DataFrame) -> np.ndarray:
    """Eğim düzeltmesiz yaklaşık manyetik yön (derece)."""
    return np.degrees(np.arctan2(-mag["mag_y"].to_numpy(), mag["mag_x"].to_numpy())) % 360


class CompassAnalyzer(BaseAnalyzer):
    name = "compass"
    title_tr = "Pusula"
    required = ["mag"]
    order = 50

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "compass")
        mag = airborne_part(log.mag, log, cfg)
        assert mag is not None
        if not {"mag_x", "mag_y", "mag_z"} <= set(mag.columns) or len(mag) < 20:
            return []
        out: list[Finding] = []
        b = field_strength(mag).astype(float)
        b_med = float(b.median())
        if b_med <= 0:
            return []
        lo, hi = np.percentile(b.dropna(), [1, 99])
        var = float((hi - lo) / b_med)

        # ---------------------------------------------------------------- akım/gaz korelasyonu
        # Korelasyon TÜM log üzerinden: yerdeki düşük akım ile uçuştaki yüksek akım arasındaki fark,
        # CompassMot kalibrasyonunun da kullandığı en güçlü sinyaldir.
        mag_all = log.mag
        assert mag_all is not None
        b_all = field_strength(mag_all).astype(float)
        ref_name, ref = None, None
        if log.battery is not None and "current" in log.battery and log.battery["current"].abs().max() > 0.5:
            ref_name, ref = "akım", interp_to(log.battery["current"].astype(float), mag_all.index)
        else:
            thr = throttle_series(log)
            if thr is not None:
                ref_name, ref = "gaz", interp_to(thr, mag_all.index)
        corr_found = False
        if ref is not None and np.nanstd(ref) > (0.5 if ref_name == "akım" else 0.02):
            bv = b_all.to_numpy()
            ok = np.isfinite(bv) & np.isfinite(ref)
            # Sabit (hard-iron) ofsetler |B|'yi burun yönüne göre değiştirir; bu etkiyi cos/sin(yaw)
            # ile modelleyip çıkararak akımın KISMİ korelasyonunu hesapla.
            Z = np.ones((len(bv), 1))
            if log.attitude is not None and "yaw" in log.attitude:
                yaw = np.radians(interp_to(log.attitude["yaw"], mag_all.index))
                if np.isfinite(yaw).all():
                    Z = np.column_stack([Z, np.cos(yaw), np.sin(yaw), np.cos(2 * yaw), np.sin(2 * yaw)])
            if ok.sum() > 20:
                Zk = Z[ok]
                rb = bv[ok] - Zk @ np.linalg.lstsq(Zk, bv[ok], rcond=None)[0]
                ri = ref[ok] - Zk @ np.linalg.lstsq(Zk, ref[ok], rcond=None)[0]
                denom = float(np.sqrt(np.sum(rb**2) * np.sum(ri**2)))
                r = float(np.sum(rb * ri) / denom) if denom > 0 else 0.0
                slope = float(np.sum(rb * ri) / np.sum(ri**2)) if np.sum(ri**2) > 0 else 0.0
                span = float(np.percentile(ref[ok], 95) - np.percentile(ref[ok], 5))
                impact = abs(slope) * span / b_med
                warn_r, crit_r = (
                    float(c.get("current_corr_warn", 0.5)),
                    float(c.get("current_corr_critical", 0.75)),
                )
                min_impact = float(c.get("current_impact_warn", 0.03))
                if abs(r) > warn_r and impact > min_impact:
                    corr_found = True
                    motct = log.params.get("COMPASS_MOTCT")
                    sev = (
                        Severity.CRITICAL if abs(r) > crit_r and impact > 2 * min_impact else Severity.WARNING
                    )
                    out.append(
                        self.finding(
                            "MAG_CURRENT_CORRELATION",
                            sev,
                            f"Pusula {ref_name} ile değişiyor (elektromanyetik parazit)",
                            f"Manyetik alan büyüklüğü |B| ile {ref_name} arasında korelasyon r={r:.2f}; "
                            f"{ref_name} değişimi |B|'yi ≈%{impact * 100:.0f} oynatıyor. Güç kablolarından "
                            f"geçen akım pusulayı etkiliyor; yön (heading) hatası ve 'tuvalet çukuru' "
                            f"(toilet bowling) davranışı görülebilir."
                            + (" COMPASS_MOTCT=0: motor kompanzasyonu yapılmamış." if motct == 0 else ""),
                            "Pusulayı (GPS+pusula modülünü) güç kablolarından uzağa, bir direk üzerine taşıyın; "
                            "batarya kablolarını bükümlü (twisted) ve kısa yapın; ArduPilot'ta 'CompassMot' "
                            "kalibrasyonu yapın (COMPASS_MOTCT=2, akım tabanlı). Dahili pusulayı devre dışı "
                            "bırakmayı (COMPASS_USE=0 dahili için) değerlendirin.",
                            metrics={"mag_current_r": r, "mag_impact": impact, "mag_slope": slope},
                            plot_hint=["compass"],
                        )
                    )

        # ---------------------------------------------------------------- alan değişimi
        warn_v, crit_v = float(c.get("field_change_warn", 0.25)), float(c.get("field_change_critical", 0.45))
        if var > warn_v:
            out.append(
                self.finding(
                    "MAG_FIELD_VARIATION",
                    Severity.CRITICAL if var > crit_v else Severity.WARNING,
                    "Manyetik alan büyüklüğü uçuşta çok değişiyor",
                    f"|B| medyanı {b_med:.0f} mGauss; uçuş içinde %{var * 100:.0f} değişim (normalde "
                    f"<%{warn_v * 100:.0f}). Yerel manyetik bozulma, kalibrasyon hatası veya güç kaynaklı parazit."
                    + (" Değişim akımla ilişkili görünüyor." if corr_found else ""),
                    "Pusula kalibrasyonunu açık alanda, metal yapılardan uzakta tekrarlayın; "
                    "kalkış noktasında beton altı demir, araç vb. bulunmadığından emin olun.",
                    metrics={"field_median": b_med, "field_variation": var},
                    plot_hint=["compass"],
                )
            )

        # ---------------------------------------------------------------- çoklu pusula
        for i, extra in enumerate(log.extra_mags, start=2):
            ex = airborne_part(extra, log, cfg)
            if ex is None or len(ex) < 20 or not {"mag_x", "mag_y"} <= set(ex.columns):
                continue
            h1 = mag_heading(mag)
            h2 = np.interp(mag.index.to_numpy(dtype=float), ex.index.to_numpy(dtype=float),
                           np.unwrap(np.radians(mag_heading(ex))))  # fmt: skip
            diff = np.abs(wrap180(h1 - np.degrees(h2) % 360))
            med = float(np.median(diff))
            p95 = float(np.percentile(diff, 95))
            if med > float(c.get("multi_mag_diff_warn_deg", 15)) or p95 > 2 * float(
                c.get("multi_mag_diff_warn_deg", 15)
            ):
                out.append(
                    self.finding(
                        "MAG_INCONSISTENT",
                        Severity.WARNING,
                        f"Pusula 1 ile pusula {i} tutarsız",
                        f"İki pusuladan hesaplanan yönler arasında medyan {med:.0f}°, %95'lik {p95:.0f}° fark var.",
                        "Her iki pusulayı birlikte yeniden kalibre edin; yön (orientation) ayarlarını "
                        "(COMPASS_ORIENT) kontrol edin; parazitli olanı devre dışı bırakın.",
                        metrics={"mag_heading_diff_med": med, "mag_heading_diff_p95": p95},
                        plot_hint=["compass"],
                    )
                )

        # ---------------------------------------------------------------- yön vs yer izi
        if log.attitude is not None and log.gps is not None and {"speed", "course"} <= set(log.gps.columns):
            g = airborne_part(log.gps, log, cfg, fallback_all=False)
            if g is not None and len(g) > 10:
                fast = g[g["speed"] > float(c.get("min_ground_speed_mps", 4.0))]
                if len(fast) > 10:
                    crs = fast["course"].astype(float)
                    steady = np.abs(wrap180(np.gradient(np.unwrap(np.radians(crs.to_numpy())) * 57.3))) < 3
                    fast = fast[steady]
                    if len(fast) > 10:
                        yaw = interp_to(log.attitude["yaw"], fast.index)
                        diff = np.abs(wrap180(yaw - fast["course"].to_numpy()))
                        med = float(np.median(diff))
                        if med > float(c.get("heading_track_diff_warn_deg", 30)):
                            out.append(
                                self.finding(
                                    "MAG_HEADING_TRACK_DIFF",
                                    Severity.INFO,
                                    "Burun yönü ile yer izi (rota) arasında fark",
                                    f"Düz ileri uçuşlarda burun yönü ile GPS yer izi arasında medyan {med:.0f}° "
                                    f"fark var. Yan rüzgâr veya bilerek yan uçuş dışında pusula hatasına işaret eder.",
                                    "Rüzgârsız bir günde düz hat uçarak tekrar kontrol edin; fark sürerse pusula "
                                    "kalibrasyonu ve montaj yönünü kontrol edin.",
                                    metrics={"heading_track_diff_med": med},
                                    plot_hint=["compass"],
                                )
                            )
        return out
