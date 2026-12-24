"""GPS analizi: uydu sayısı, HDOP, fix kaybı, konum sıçraması."""

from __future__ import annotations

from typing import Any

import numpy as np

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import (
    airborne_intervals,
    fmt_intervals,
    fmt_time,
    haversine_m,
    in_intervals,
    runs,
    total_duration,
)
from fla.models import Finding, FlightLog, Severity

REC_GPS = (
    "GPS anteninin gökyüzünü net gördüğünden emin olun; GPS'i video verici, ESC ve güç kablolarından "
    "uzaklaştırın (direk kullanın); USB3/HDMI gibi parazit kaynaklarını kontrol edin. Kalkıştan önce "
    "yeterli uydu (≥10) ve HDOP < 1.4 bekleyin."
)


class GPSAnalyzer(BaseAnalyzer):
    name = "gps"
    title_tr = "GPS"
    required = ["gps"]
    order = 40

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "gps")
        gps = log.gps
        assert gps is not None
        armed = log.armed_intervals()
        t_all = gps.index.to_numpy(dtype=float)
        in_arm = in_intervals(t_all, armed)
        g = gps[in_arm] if in_arm.any() else gps
        t = g.index.to_numpy(dtype=float)
        min_dur = float(c.get("min_bad_duration_s", 2.0))
        min_fix = float(c.get("min_fix_type", 3))
        out: list[Finding] = []
        has_fix = g["fix_type"].to_numpy() >= min_fix if "fix_type" in g else np.ones(len(g), dtype=bool)

        # ---------------------------------------------------------------- fix kaybı
        if not has_fix.any() and airborne_intervals(log, cfg):
            out.append(
                self.finding(
                    "GPS_NO_FIX",
                    Severity.WARNING,
                    "Uçuş boyunca GPS 3D fix yok",
                    f"GPS bağlı ama arm'lı süre boyunca hiç 3D fix alınamadı (en iyi fix tipi "
                    f"{int(g['fix_type'].max())}). Konum tutan modlar ve RTL (GPS'e dayanıyorsa) çalışamaz.",
                    REC_GPS + " Kapalı alanda uçuyorsanız bu beklenen bir durumdur.",
                    metrics={"best_fix_type": float(g["fix_type"].max())},
                    plot_hint=["gps_quality"],
                )
            )
        if "fix_type" in g and has_fix.any():
            first_fix = int(np.argmax(has_fix))
            lost = (~has_fix) & (np.arange(len(g)) > first_fix)
            iv = runs(lost, t, 0.0)
            if iv:
                worst = int(g["fix_type"].to_numpy()[lost].min())
                longest = max(b - a for a, b in iv)
                out.append(
                    self.finding(
                        "GPS_FIX_LOST",
                        Severity.CRITICAL if longest >= min_dur else Severity.WARNING,
                        "GPS 3D fix kaybı",
                        f"Arm'lı iken GPS fix'i {len(iv)} kez 3D'nin altına düştü (en kötü fix tipi {worst}); "
                        f"toplam {total_duration(iv):.1f} sn. Aralıklar: {fmt_intervals(iv)}. Fix kaybında "
                        f"konum tutan modlar (LOITER, AUTO, RTL) çalışamaz ve EKF failsafe tetiklenebilir.",
                        REC_GPS,
                        t_start=iv[0][0],
                        t_end=iv[-1][1],
                        metrics={"fix_lost_count": len(iv), "fix_lost_s": total_duration(iv)},
                        plot_hint=["gps_quality", "map"],
                    )
                )

        # ---------------------------------------------------------------- uydu sayısı
        if "nsats" in g:
            low = (g["nsats"].to_numpy() < float(c.get("min_sats_warn", 6))) & has_fix
            iv = runs(low, t, min_dur)
            if iv:
                out.append(
                    self.finding(
                        "GPS_LOW_SATS",
                        Severity.WARNING,
                        "Düşük uydu sayısı",
                        f"Uydu sayısı {total_duration(iv):.0f} sn boyunca {c.get('min_sats_warn', 6)} sınırının "
                        f"altında kaldı (min {int(g['nsats'].min())}). Aralıklar: {fmt_intervals(iv)}.",
                        REC_GPS,
                        t_start=iv[0][0],
                        t_end=iv[-1][1],
                        metrics={"min_sats": float(g["nsats"].min()), "low_sats_s": total_duration(iv)},
                        plot_hint=["gps_quality"],
                    )
                )

        # ---------------------------------------------------------------- HDOP
        if "hdop" in g:
            hd = g["hdop"].to_numpy(dtype=float)
            bad = (hd > float(c.get("hdop_warn", 2.0))) & has_fix
            iv = runs(bad, t, min_dur)
            if iv:
                out.append(
                    self.finding(
                        "GPS_HIGH_HDOP",
                        Severity.WARNING,
                        "Yüksek HDOP (zayıf konum doğruluğu)",
                        f"HDOP {total_duration(iv):.0f} sn boyunca {c.get('hdop_warn', 2.0)} üstünde "
                        f"(maks {np.nanmax(hd[has_fix]):.2f}; iyi değer < {c.get('hdop_good', 1.4)}). "
                        f"Aralıklar: {fmt_intervals(iv)}.",
                        REC_GPS,
                        t_start=iv[0][0],
                        t_end=iv[-1][1],
                        metrics={
                            "max_hdop": float(np.nanmax(hd[has_fix])),
                            "high_hdop_s": total_duration(iv),
                        },
                        plot_hint=["gps_quality"],
                    )
                )

        # ---------------------------------------------------------------- konum sıçraması
        if {"lat", "lon"} <= set(g.columns):
            valid = g[["lat", "lon"]].notna().all(axis=1).to_numpy() & has_fix
            gv = g[valid]
            if len(gv) > 3:
                tv = gv.index.to_numpy(dtype=float)
                d = haversine_m(gv["lat"].to_numpy()[:-1], gv["lon"].to_numpy()[:-1],
                                gv["lat"].to_numpy()[1:], gv["lon"].to_numpy()[1:])  # fmt: skip
                dt = np.diff(tv)
                ok = dt > 1e-3
                spd = np.zeros_like(d)
                spd[ok] = d[ok] / dt[ok]
                rep = gv["speed"].to_numpy()[1:] if "speed" in gv else np.zeros_like(spd)
                max_spd = float(c.get("max_speed_mps", 50.0))
                if log.vehicle_type == "plane":
                    max_spd *= 3
                jump = ok & (spd > max_spd) & (spd > 3 * np.nan_to_num(rep) + 5)
                if jump.any():
                    idx = np.flatnonzero(jump)
                    tj = tv[idx + 1]
                    out.append(
                        self.finding(
                            "GPS_JUMP",
                            Severity.WARNING,
                            "GPS konum sıçraması (glitch)",
                            f"{len(idx)} kez ardışık GPS noktaları arasında fiziksel olarak imkânsız hız "
                            f"görüldü (maks {spd[idx].max():.0f} m/s, sıçrama {d[idx].max():.0f} m). İlk "
                            f"sıçrama: {fmt_time(tj[0])}. Glitch anında araç yanlış konuma doğru hareket edebilir.",
                            REC_GPS + " İkinci bir GPS (GPS_AUTO_SWITCH / blending) güvenilirliği artırır.",
                            t_start=float(tj[0]),
                            t_end=float(tj[-1]) if len(tj) > 1 else None,
                            context_s=0.5,  # sıçramadan önceki nokta da haritada görünsün
                            metrics={
                                "jump_count": len(idx),
                                "max_jump_m": float(d[idx].max()),
                                "max_jump_speed": float(spd[idx].max()),
                            },
                            plot_hint=["map", "gps_quality"],
                        )
                    )
        return out
