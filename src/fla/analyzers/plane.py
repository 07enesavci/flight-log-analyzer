"""Sabit kanat (plane) kontrolleri: düşük hava hızı (stall riski), hava hızı sensörü, TECS takibi, gaz doyumu."""

from __future__ import annotations

from typing import Any

import numpy as np

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_part, altitude_series, fmt_intervals, interp_to, runs, total_duration
from fla.models import Finding, FlightLog, Severity


def _min_airspeed(log: FlightLog, c: dict[str, Any]) -> tuple[float, str]:
    """Aracın minimum uçuş hava hızı ve kaynağı."""
    p = log.params
    for name in ("ARSPD_FBW_MIN", "AIRSPEED_MIN", "FW_AIRSPD_STALL", "FW_AIRSPD_MIN"):
        v = p.get(name)
        if v is not None and v > 1:
            return float(v), name
    return float(c.get("airspeed_min_default", 9.0)), "varsayılan"


class PlaneAnalyzer(BaseAnalyzer):
    name = "plane"
    title_tr = "Sabit kanat (hava hızı, TECS)"
    required = []
    order = 75
    vehicles = frozenset({"plane"})

    def can_run(self, log: FlightLog) -> bool:
        return log.airspeed is not None or log.tecs is not None

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "plane")
        out: list[Finding] = []
        if log.airspeed is not None and "airspeed" in log.airspeed:
            out += self._airspeed(log, cfg, c)
        if log.tecs is not None:
            out += self._tecs(log, cfg, c)
        return out

    # ------------------------------------------------------------------ hava hızı
    def _airspeed(self, log: FlightLog, cfg: dict[str, Any], c: dict[str, Any]) -> list[Finding]:
        out: list[Finding] = []
        a = airborne_part(log.airspeed, log, cfg)
        if a is None or len(a) < 20:
            return out
        t = a.index.to_numpy(dtype=float)
        asp = a["airspeed"].to_numpy(dtype=float)
        alt = altitude_series(log)
        high = (
            interp_to(alt, t) > float(c.get("min_check_alt_m", 10.0))
            if alt is not None
            else np.ones(len(t), bool)
        )

        # sensör sağlığı / tıkalı pitot: GPS hızı yüksekken hava hızı ~0
        gs = None
        if log.gps is not None and "speed" in log.gps:
            gs = interp_to(log.gps["speed"], t)
            blocked = (asp < float(c.get("pitot_block_airspeed", 3.0))) & (
                gs > float(c.get("pitot_block_groundspeed", 10.0))
            )
            iv = runs(blocked & high, t, 1.0)
            iv = [x for x in iv if x[1] - x[0] >= float(c.get("pitot_block_min_s", 5.0))]
            if iv:
                out.append(
                    self.finding(
                        "PLANE_AIRSPEED_BLOCKED",
                        Severity.CRITICAL,
                        "Hava hızı sensörü okumuyor (tıkalı pitot?)",
                        f"Araç GPS'e göre hızla ilerlerken hava hızı ~0 m/s: {fmt_intervals(iv)}. Tıkalı/donmuş pitot "
                        "tüpü veya kopuk hortum hava hızına güvenen kontrolcüyü (TECS) stall'a sürükleyebilir.",
                        "Pitot tüpünü ve hortumlarını kontrol edin; uçuş öncesi pitota üfleyerek hava hızının "
                        "arttığını görün. Sensör güvenilmezse ArduPilot'ta ARSPD_USE=0, PX4'te ASPD_PRIMARY=0 ile "
                        "hava hızsız uçuşa geçin.",
                        t_start=iv[0][0],
                        t_end=iv[-1][1],
                        metrics={"blocked_s": total_duration(iv)},
                        plot_hint=["airspeed"],
                    )
                )
        if "healthy" in a:
            bad = (a["healthy"].to_numpy(dtype=float) < 0.5) & high
            iv = runs(bad, t, 1.0)
            if iv and total_duration(iv) >= 2.0:
                out.append(
                    self.finding(
                        "PLANE_AIRSPEED_UNHEALTHY",
                        Severity.WARNING,
                        "Hava hızı sensörü sağlıksız raporlandı",
                        f"Otopilot hava hızı sensörünü sağlıksız işaretledi: {fmt_intervals(iv)}.",
                        "Sensör bağlantısını (I2C/analog) ve kalibrasyonu (ARSPD_OFFSET, ARSPD_RATIO) kontrol edin.",
                        t_start=iv[0][0],
                        t_end=iv[-1][1],
                        plot_hint=["airspeed"],
                    )
                )
        if gs is not None and not any(f.code == "PLANE_AIRSPEED_BLOCKED" for f in out):
            diff = float(np.nanmedian(np.abs(asp[high] - gs[high]))) if high.any() else 0.0
            if diff > float(c.get("airspeed_gps_diff_warn", 12.0)):
                out.append(
                    self.finding(
                        "PLANE_AIRSPEED_CALIBRATION",
                        Severity.WARNING,
                        "Hava hızı ile yer hızı sürekli çok farklı",
                        f"Hava hızı ile GPS yer hızı arasındaki fark uçuş boyunca medyan {diff:.1f} m/s. Bu kadar "
                        "sürekli fark rüzgârla açıklanamaz; hava hızı ölçeği (ratio) hatalı olabilir.",
                        "Hava hızı kalibrasyonunu yenileyin (ArduPilot: ARSPD_AUTOCAL=1 ile uçuşta otomatik "
                        "ayarlama; PX4: ASPD_SCALE_1).",
                        metrics={"median_abs_diff_mps": diff},
                        plot_hint=["airspeed"],
                    )
                )

        # düşük hava hızı → stall riski
        vmin, src = _min_airspeed(log, c)
        margin = float(c.get("stall_margin", 0.9))
        blocked_any = any(f.code == "PLANE_AIRSPEED_BLOCKED" for f in out)
        low = (asp < vmin * margin) & high & (asp > float(c.get("pitot_block_airspeed", 3.0)))
        iv = runs(low, t, 0.5)
        iv = [x for x in iv if x[1] - x[0] >= float(c.get("low_airspeed_min_s", 1.0))]
        if iv and not blocked_any:
            amin = float(np.nanmin(asp[low]))
            out.append(
                self.finding(
                    "PLANE_AIRSPEED_LOW",
                    Severity.CRITICAL if amin < vmin * 0.75 else Severity.WARNING,
                    "Hava hızı minimumun altına düştü (stall riski)",
                    f"Hava hızı {amin:.1f} m/s'ye kadar düştü; minimum uçuş hızı {vmin:.1f} m/s ({src}). "
                    f"Düşük hız aralıkları: {fmt_intervals(iv)}. Bu bölgelerde kanat stall'a yakındır.",
                    "Sert tırmanma/dönüşlerde hız kaybını önleyin; TECS ayarlarını (ArduPilot: TECS_SPDWEIGHT, "
                    "TRIM_THROTTLE, THR_MAX; PX4: FW_T_SPDWEIGHT, FW_THR_MAX) ve itki payını kontrol edin. Minimum "
                    "hız parametresinin stall hızının en az %20 üstünde olduğundan emin olun.",
                    t_start=iv[0][0],
                    t_end=iv[-1][1],
                    metrics={"min_airspeed": amin, "airspeed_min_param": vmin, "low_s": total_duration(iv)},
                    plot_hint=["airspeed"],
                )
            )
        return out

    # ------------------------------------------------------------------ TECS
    def _tecs(self, log: FlightLog, cfg: dict[str, Any], c: dict[str, Any]) -> list[Finding]:
        out: list[Finding] = []
        tc = airborne_part(log.tecs, log, cfg)
        if tc is None or len(tc) < 50:
            return out
        alt = altitude_series(log)
        if alt is not None:
            tc = tc[interp_to(alt, tc.index.to_numpy(dtype=float)) > float(c.get("min_check_alt_m", 10.0))]
        if len(tc) < 50:
            return out
        for key, dem, code, unit, w, cr, title, rec in (
            ("alt", "alt_dem", "PLANE_TECS_ALT_ERROR", "m", "tecs_alt_rms_warn_m", "tecs_alt_rms_critical_m",
             "İrtifa takibi zayıf (TECS)",
             "TECS irtifa ayarlarını gözden geçirin (ArduPilot: TECS_TIME_CONST, TECS_PTCH_DAMP, PTCH_LIM_MAX_DEG; "
             "PX4: FW_T_ALT_TC). Gaz doyumu varsa itki yetersizdir."),
            ("spd", "spd_dem", "PLANE_TECS_SPEED_ERROR", "m/s", "tecs_spd_rms_warn_mps", "tecs_spd_rms_critical_mps",
             "Hız takibi zayıf (TECS)",
             "TECS hız ayarlarını gözden geçirin (ArduPilot: TECS_SPDWEIGHT, TRIM_THROTTLE; PX4: FW_T_SPDWEIGHT, "
             "FW_THR_TRIM). Hava hızı sensörünün kalibrasyonunu kontrol edin."),
        ):  # fmt: skip
            if key not in tc or dem not in tc:
                continue
            e = (tc[dem] - tc[key]).to_numpy(dtype=float)
            e = e[np.isfinite(e)]
            if len(e) < 50:
                continue
            rms = float(np.sqrt(np.mean(e**2)))
            warn = float(c.get(w, 5.0 if unit == "m" else 3.0))
            crit = float(c.get(cr, 10.0 if unit == "m" else 5.0))
            if rms > warn:
                out.append(
                    self.finding(
                        code,
                        Severity.CRITICAL if rms > crit else Severity.WARNING,
                        title,
                        f"İstenen ve gerçekleşen arasındaki fark RMS {rms:.1f} {unit} (sınır {warn:.0f} {unit}); "
                        f"en büyük {float(np.max(np.abs(e))):.1f} {unit}.",
                        rec,
                        metrics={f"rms_{key}_error": rms},
                        plot_hint=["tecs"],
                    )
                )
        if "thr" in tc:
            thr = tc["thr"].to_numpy(dtype=float)
            frac = float(np.mean(thr >= float(c.get("thr_saturation_level", 0.95))))
            if frac > float(c.get("thr_saturation_fraction_warn", 0.3)):
                out.append(
                    self.finding(
                        "PLANE_THROTTLE_SATURATED",
                        Severity.WARNING,
                        "Gaz sürekli maksimumda (itki yetersiz)",
                        f"Uçuşun %{frac * 100:.0f} kadarında TECS gazı maksimumda. Araç istenen hız ve irtifayı ancak tam "
                        "gazla koruyabiliyor; tırmanma ve rüzgâr için pay kalmıyor.",
                        "Ağırlığı azaltın, pervane/motor/batarya kombinasyonunu güçlendirin veya seyir hızını "
                        "(ArduPilot: AIRSPEED_CRUISE/TRIM_ARSPD_CM; PX4: FW_AIRSPD_TRIM) düşürün.",
                        metrics={"thr_saturated_fraction": frac},
                        plot_hint=["tecs"],
                    )
                )
        return out
