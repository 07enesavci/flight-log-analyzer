"""GPS aldatma (spoofing) belirtileri.

Kontroller:
- GPS–tutum dinamik tutarsızlığı: multikopterde yatay ivme ≈ g·tan(eğim). GPS'ten türetilen hız
  değişimi, tutumdan beklenen hız değişimiyle uyuşmuyorsa GPS'e dışarıdan müdahale belirtisidir.
- GPS konumu ile alıcının Doppler hızı arasında sürekli ayrışma
- GPS–baro irtifa tutarsızlığı (sistematik ayrışma)
- Ani uydu sayısı artışı (güçlü sahte sinyal)
- Fiziksel olarak imkânsız hız/ivme
- Konum tutma modunda yavaş, tek yönlü sistematik konum kayması
- GPS zamanı ile sistem zamanı arasında sıçrama
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import (
    airborne_mask,
    bearing_deg,
    fmt_intervals,
    fmt_time,
    gps_local,
    has_attitude,
    hold_mask,
    in_intervals,
    interp_to,
    lean_limit_deg,
    lean_vector,
    leaning_against,
    runs,
    total_duration,
)
from fla.models import Finding, FlightLog, Severity

G = 9.80665


class GPSSpoofingAnalyzer(BaseAnalyzer):
    name = "gps_spoofing"
    title_tr = "GPS aldatma belirtileri"
    required = ["gps"]
    category = "security"
    order = 200

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "security")
        out: list[Finding] = []
        loc = gps_local(log)
        out += self._sat_jump(log, c)
        out += self._time_jump(log, c)
        if loc is None:
            return out
        air = airborne_mask(log, loc.index, cfg)
        out += self._dynamics(log, loc, air, c)
        out += self._pos_vel(loc, air, c)
        out += self._baro(log, loc, air, c)
        out += self._impossible(loc, air, c, log)
        out += self._drift(log, loc, air, c)
        return out

    # ------------------------------------------------------------------ GPS–tutum
    def _dynamics(
        self, log: FlightLog, loc: pd.DataFrame, air: np.ndarray, c: dict[str, Any]
    ) -> list[Finding]:
        if (
            log.attitude is None
            or not has_attitude(log)
            or air.sum() < 50
            or log.vehicle_type not in ("copter", "unknown")
        ):
            return []
        rate = 5.0
        t = loc.index.to_numpy(dtype=float)
        vn = np.gradient(uniform_filter1d(loc["n"].to_numpy(), 5), 1.0 / rate)
        ve = np.gradient(uniform_filter1d(loc["e"].to_numpy(), 5), 1.0 / rate)
        an, ae = (G * x for x in lean_vector(log.attitude, t))
        win = int(10.0 * rate)
        if len(t) < 3 * win:
            return []
        valid = air & ~loc["gap"].to_numpy()
        mism = np.zeros(len(t))
        gps_int = np.zeros(len(t))
        pred_int = np.zeros(len(t))
        for v, a in ((vn, an), (ve, ae)):
            # model: dv/dt = a_tutum − c·v + b. Kazanç fiziksel olarak 1'dir (a = g·tanθ); uydurulmaz,
            # çünkü gürültülü girdide (rüzgâr darbesi) en küçük kareler kazancı olduğundan küçük bulur.
            # Yalnızca sürüklenme (c) ve sabit eğilim (b, ör. rüzgâra karşı yatış) uydurulur.
            dv = np.gradient(v, 1.0 / rate)
            X = np.column_stack([-v, np.ones_like(v)])
            y = dv - a
            coef, *_ = np.linalg.lstsq(X[valid], y[valid], rcond=None)
            for _ in range(2):  # aykırı değerlere dayanıklı yeniden uydurma
                res = y - X @ coef
                thr = 3 * np.std(res[valid]) + 1e-6
                keep = valid & (np.abs(res) < thr)
                if keep.sum() < 20:
                    break
                coef, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
            pred = a + X @ coef
            res = np.where(valid, dv - pred, 0.0)
            scale = win / rate
            integ = uniform_filter1d(res, win) * scale  # pencere içi hız uyuşmazlığı (m/s)
            mism = np.hypot(mism, integ)
            gps_int = np.hypot(gps_int, uniform_filter1d(np.where(valid, dv, 0.0), win) * scale)
            pred_int = np.hypot(pred_int, uniform_filter1d(np.where(valid, pred, 0.0), win) * scale)
        thr_v = float(c.get("gps_imu_vel_diff_warn", 2.0))
        # Uyuşmazlığı GPS "yönetmeli": GPS hız değişimi büyük, tutumun açıkladığı kısım küçük.
        # (Rüzgâr darbelerinde tersi olur: tutum dalgalanır, GPS sakin kalır.)
        gps_led = (gps_int > thr_v) & (pred_int < 0.5 * thr_v) & (gps_int > 2.0 * pred_int)
        iv = runs((mism > thr_v) & gps_led & valid, t, float(c.get("gps_imu_min_duration_s", 3.0)))
        if not iv:
            return []
        return [
            self.finding(
                "SEC_GPS_IMU_MISMATCH",
                Severity.WARNING,
                "GPS hareketi ile aracın tutumu uyuşmuyor",
                f"GPS'ten türetilen hız değişimi, aracın eğim açılarından beklenen ivmeyle "
                f"{total_duration(iv):.0f} sn boyunca uyuşmuyor (10 sn pencerede maks {np.max(mism):.1f} m/s fark). "
                f"Aralıklar: {fmt_intervals(iv)}. GPS'in bildirdiği hareket, aracın fiziksel olarak yaptığı "
                f"hareketle tutarsız: GPS aldatma veya ciddi GPS arızası belirtisi.",
                "Aynı zaman aralığında uydu sayısı, HDOP, GPS–baro irtifa farkı ve EKF konum oranını kontrol edin. "
                "Çoklu GNSS (GPS+Galileo+GLONASS), anti-spoofing destekli alıcı ve ikinci bir GPS kullanmayı "
                "değerlendirin.",
                t_start=iv[0][0],
                t_end=iv[-1][1],
                metrics={"max_vel_mismatch": float(np.max(mism)), "mismatch_s": total_duration(iv)},
                plot_hint=["map", "gps_quality"],
            )
        ]

    # ------------------------------------------------------------------ GPS konumu–GPS hızı
    def _pos_vel(self, loc: pd.DataFrame, air: np.ndarray, c: dict[str, Any]) -> list[Finding]:
        if "vn" not in loc:
            return []
        k, win = (
            5,
            51,
        )  # 1 sn'lik farklar, ~10 sn'lik ortanca (tek sıçrama sonucu etkilemez, sürekli kayma kalır)
        t = loc.index.to_numpy(dtype=float)
        if len(t) < win + k:
            return []
        ok = air & ~loc["gap"].to_numpy()
        ok = ok[k:] & ok[:-k]
        rate = []
        for pos, vel in (("n", "vn"), ("e", "ve")):
            d = loc[pos].to_numpy() - np.cumsum(loc[vel].to_numpy()) / 5.0
            rate.append(median_filter(np.where(ok, d[k:] - d[:-k], 0.0), win))
        drift = np.hypot(*rate)
        speed = np.hypot(loc["vn"].to_numpy(), loc["ve"].to_numpy())[k:]
        warn = float(c.get("gps_pos_vel_drift_warn", 0.5))
        tt = t[k:] - 0.5
        bad = drift > warn + 0.03 * speed
        iv = runs(bad, tt, float(c.get("gps_pos_vel_min_duration_s", 8.0)))
        if not iv:
            return []
        m = bad & in_intervals(tt, iv)
        v, brg = (
            float(np.median(drift[m])),
            bearing_deg(np.median(rate[0][m]), np.median(rate[1][m])),
        )
        return [
            self.finding(
                "SEC_GPS_POS_VEL_DRIFT",
                Severity.WARNING,
                "GPS konumu, GPS hızından bağımsız kayıyor",
                f"GPS konumu, alıcının aynı anda bildirdiği (Doppler) hıza göre {total_duration(iv):.0f} sn boyunca "
                f"≈{v:.1f} m/s hızla {brg}° yönüne kaydı (toplam ≈{v * total_duration(iv):.0f} m; sınır "
                f"{warn:.1f} m/s). Aralıklar: {fmt_intervals(iv)}. Sağlam bir alıcıda iki ölçüm birbirini tutar. "
                f"Otopilot konumu sabit tutmaya çalışırken aracı gerçekte ters yöne sürüklemiş olabilir.",
                "Aracın gerçek konumunu (video, yer tanığı) logdaki konumla karşılaştırın. Aynı anda uydu sayısı, "
                "HDOP ve EKF oranlarına bakın; ikinci bir GPS ve aldatma algılayan bir alıcı kullanın.",
                t_start=iv[0][0],
                t_end=iv[-1][1],
                metrics={
                    "pos_vel_drift_mps": v,
                    "pos_vel_drift_bearing_deg": brg,
                    "drift_s": total_duration(iv),
                },
                plot_hint=["map", "gps_quality"],
            )
        ]

    # ------------------------------------------------------------------ GPS–baro
    def _baro(self, log: FlightLog, loc: pd.DataFrame, air: np.ndarray, c: dict[str, Any]) -> list[Finding]:
        if "alt" not in loc or log.baro is None or "alt" not in log.baro or air.sum() < 50:
            return []
        t = loc.index.to_numpy(dtype=float)
        baro = interp_to(log.baro["alt"], t)
        diff = loc["alt"].to_numpy() - baro
        valid = air & np.isfinite(diff) & ~loc["gap"].to_numpy()
        if valid.sum() < 50:
            return []
        first = np.flatnonzero(valid)[: (15 * 5)]  # ilk 15 sn havada: ofset
        diff = diff - np.median(diff[first])
        sm = uniform_filter1d(np.where(valid, diff, 0.0), 25)
        thr = float(c.get("gps_baro_diff_warn_m", 15.0))
        iv = runs((np.abs(sm) > thr) & valid, t, 5.0)
        if not iv:
            return []
        # sistematik ayrışma hızı
        tv, dv = t[valid], diff[valid]
        slope = float(np.polyfit(tv, dv, 1)[0]) if len(tv) > 10 else 0.0
        return [
            self.finding(
                "SEC_GPS_BARO_MISMATCH",
                Severity.WARNING,
                "GPS irtifası ile barometre irtifası ayrışıyor",
                f"Başlangıç ofseti çıkarıldıktan sonra GPS–baro irtifa farkı {np.nanmax(np.abs(sm)):.0f} m'ye ulaştı "
                f"(sınır {thr:.0f} m; ortalama ayrışma {slope:+.2f} m/s). Aralıklar: {fmt_intervals(iv)}. "
                f"Baro kayması genellikle yavaştır (birkaç metre); büyük ve sistematik fark GPS'e müdahale "
                f"belirtisi olabilir.",
                "Barometre sağlığını ve sıcaklık kaymasını kontrol edin; GPS bulgularıyla birlikte değerlendirin.",
                t_start=iv[0][0],
                t_end=iv[-1][1],
                metrics={"max_gps_baro_diff": float(np.nanmax(np.abs(sm))), "gps_baro_slope": slope},
                plot_hint=["gps_quality"],
            )
        ]

    # ------------------------------------------------------------------ uydu sayısı
    def _sat_jump(self, log: FlightLog, c: dict[str, Any]) -> list[Finding]:
        g = log.gps
        if g is None or "nsats" not in g or len(g) < 10:
            return []
        armed = in_intervals(g.index, log.armed_intervals())
        ns = g["nsats"].astype(float)
        t = ns.index.to_numpy(dtype=float)
        jump_thr = float(c.get("sat_jump", 5))
        # art arda gelen örnekler aynı artışı görür: her artış bir kez sayılır
        jumps = [a for a, _ in runs(_sat_jump_mask(t, ns.to_numpy(dtype=float), armed, jump_thr), t)]
        if not jumps:
            return []
        hd = ""
        if "hdop" in g:
            around = g["hdop"][(t >= jumps[0] - 2) & (t <= jumps[0] + 2)].dropna()
            better = len(around) > 1 and around.iloc[0] - around.iloc[-1] > 0.1
            hd = " HDOP aynı anda iyileşti." if better else ""
        return [
            self.finding(
                "SEC_SAT_JUMP",
                Severity.INFO,
                "Ani uydu sayısı artışı",
                f"Uçuş sırasında uydu sayısı 1 saniyede {jump_thr:.0f}+ arttı (ilk: {fmt_time(jumps[0])}).{hd} "
                f"Gökyüzü görüşü değişmeden ani artış, güçlü sahte GNSS sinyali yayınlayan bir kaynağa işaret "
                f"edebilir.",
                "Aynı anda konum sıçraması veya kayma olup olmadığını kontrol edin; varsa sinyal gücü (C/N0) "
                "verisini inceleyin.",
                t_start=jumps[0],
                t_end=jumps[-1] if len(jumps) > 1 else None,
                context_s=2.0,
                metrics={"sat_jumps": len(jumps)},
                plot_hint=["gps_quality"],
            )
        ]

    # ------------------------------------------------------------------ GPS zamanı
    def _time_jump(self, log: FlightLog, c: dict[str, Any]) -> list[Finding]:
        g = log.gps
        if g is None or not {"gps_week", "gps_ms"} <= set(g.columns):
            return []
        ok = g["gps_week"] > 1000
        if "fix_type" in g:
            ok &= g["fix_type"] >= 3
        gg = g[ok]
        if len(gg) < 10:
            return []
        gps_s = gg["gps_week"].to_numpy(dtype=float) * 604800.0 + gg["gps_ms"].to_numpy(dtype=float) / 1000.0
        # Bazı alıcılar saati konumdan seyrek günceller (ör. 5 Hz konum, 1 Hz saat): aradaki örneklerde tekrar eden
        # eski saat, sistem zamanından geri kalmış görünür. Yalnızca saatin ilerlediği örnekler karşılaştırılır.
        tick = np.append(True, np.diff(gps_s) != 0)
        gg, gps_s = gg[tick], gps_s[tick]
        offset = gps_s - gg.index.to_numpy(dtype=float)
        step = np.abs(np.diff(offset))
        thr = float(c.get("gps_time_jump_s", 1.0))
        bad = np.flatnonzero(step > thr)
        if len(bad) == 0:
            return []
        tj = float(gg.index[bad[0] + 1])
        return [
            self.finding(
                "SEC_GPS_TIME_JUMP",
                Severity.WARNING,
                "GPS zamanında sıçrama",
                f"GPS zamanı ile sistem zamanı arasındaki fark {len(bad)} kez {thr:.0f} sn'den fazla sıçradı "
                f"(maks {step.max():.1f} sn; ilk: {fmt_time(tj)}). Gerçek GNSS zamanı sürekli akar; sıçrama "
                f"zaman aldatması (time spoofing) veya alıcı yeniden başlaması belirtisidir.",
                "GPS alıcısının yeniden başlayıp başlamadığını (MSG kayıtları) kontrol edin.",
                t_start=tj,
                context_s=2.0,
                metrics={"time_jumps": len(bad), "max_time_jump_s": float(step.max())},
                plot_hint=["gps_quality"],
            )
        ]

    # ------------------------------------------------------------------ imkânsız hareket
    def _impossible(
        self, loc: pd.DataFrame, air: np.ndarray, c: dict[str, Any], log: FlightLog
    ) -> list[Finding]:
        rate = 5.0
        vn = np.gradient(loc["n"].to_numpy(), 1.0 / rate)
        ve = np.gradient(loc["e"].to_numpy(), 1.0 / rate)
        acc = np.hypot(np.gradient(vn, 1.0 / rate), np.gradient(ve, 1.0 / rate))
        acc[loc["gap"].to_numpy()] = 0.0
        thr = float(c.get("max_accel_mps2", 30.0)) * (2.0 if log.vehicle_type == "plane" else 1.0)
        bad = acc > thr
        if not bad.any():
            return []
        t = loc.index.to_numpy(dtype=float)
        iv = runs(bad, t, 0.0)
        return [
            self.finding(
                "SEC_IMPOSSIBLE_MOTION",
                Severity.INFO,
                "GPS'te fiziksel olarak imkânsız ivme",
                f"GPS konumundan türetilen yatay ivme {acc.max():.0f} m/s²'ye ulaştı (sınır {thr:.0f} m/s²); "
                f"{len(iv)} olay. GPS glitch veya konumun dışarıdan değiştirilmesi belirtisi.",
                "GPS bulgularındaki sıçrama (GPS_JUMP) kayıtlarıyla birlikte değerlendirin.",
                t_start=iv[0][0],
                t_end=iv[-1][1],
                metrics={"max_gps_accel": float(acc.max())},
                plot_hint=["map"],
            )
        ]

    # ------------------------------------------------------------------ yavaş kayma
    def _drift(self, log: FlightLog, loc: pd.DataFrame, air: np.ndarray, c: dict[str, Any]) -> list[Finding]:
        rate = 5.0
        t = loc.index.to_numpy(dtype=float)
        mask = air & hold_mask(log, t) & ~loc["gap"].to_numpy()  # çubuk girişi varsa hareket meşrudur
        limit = lean_limit_deg(log) if log.vehicle_type != "plane" else None
        lean = (
            lean_vector(log.attitude, t) if limit and log.attitude is not None and has_attitude(log) else None
        )
        win = int(float(c.get("drift_min_duration_s", 10.0)) * rate)
        min_m = float(c.get("drift_min_m", 10.0))
        if mask.sum() < win:
            return []
        n, e = loc["n"].to_numpy(), loc["e"].to_numpy()
        flags = np.zeros(len(t), dtype=bool)
        best: tuple[float, int, float] = (0.0, 0, 0.0)
        for i in range(0, len(t) - win, max(1, win // 4)):
            j = i + win
            if not mask[i:j].all():
                continue
            steps = np.hypot(np.diff(n[i:j]), np.diff(e[i:j]))
            if steps.max() * rate > 15.0:  # ani sıçrama (glitch) — yavaş kayma değil
                continue
            dn, de = n[j - 1] - n[i], e[j - 1] - e[i]
            net = math.hypot(dn, de)
            path = float(np.sum(steps)) + 1e-6
            if net > min_m and net / path > 0.8:
                # eğim sınırında harekete karşı yatıyorsa rüzgârla gerçekten sürükleniyor (ATT_WIND_LIMIT)
                if lean and limit and leaning_against(lean[0][i:j], lean[1][i:j], limit, dn, de):
                    continue
                flags[i:j] = True
                if net > best[0]:
                    best = (net, bearing_deg(dn, de), net / (win / rate))
        iv = runs(flags, t, 0.0)
        if not iv:
            return []
        ekf_note = ""
        if log.ekf is not None and "pos_ratio" in log.ekf:
            pr = log.ekf["pos_ratio"][(log.ekf.index >= iv[0][0]) & (log.ekf.index <= iv[-1][1])]
            if len(pr) and pr.median() > 0.3:
                ekf_note = f" Aynı aralıkta EKF konum test oranı medyanı {pr.median():.2f} (sürekli yüksek)."
        return [
            self.finding(
                "SEC_GPS_DRIFT",
                Severity.WARNING,
                "Konum tutma modunda sistematik GPS kayması",
                f"Araç konum tutma modundayken ve pilot çubuk girişi yokken GPS konumu tek yönde (≈{best[1]}°) "
                f"kaydı: 10 sn'de {best[0]:.0f} m (≈{best[2]:.1f} m/s). Toplam {total_duration(iv):.0f} sn. "
                f"Aralıklar: {fmt_intervals(iv)}.{ekf_note} Yavaş ve düzgün kayma, aracı fark ettirmeden "
                f"yönlendirmeye çalışan GPS aldatma saldırılarının tipik izidir.",
                "Kayma sırasında aracın gerçek konumunu (görsel/video kaydı) GPS ile karşılaştırın; rüzgârla "
                "sürüklenme ise tutum açıları buna uygun olmalıdır.",
                t_start=iv[0][0],
                t_end=iv[-1][1],
                metrics={"drift_m_per_10s": best[0], "drift_bearing_deg": best[1], "drift_speed": best[2]},
                plot_hint=["map"],
            )
        ]


def _sat_jump_mask(t: np.ndarray, ns: np.ndarray, armed: np.ndarray, jump_thr: float) -> np.ndarray:
    """Son 1 saniyedeki (iki uç dahil) en düşük değere göre ``jump_thr`` kadar artan örnekler.

    Pencerenin ilk örneği en az 4 uydu olmalı (fix yokken sayının artması normaldir).
    """
    n = len(t)
    if n < 2:
        return np.zeros(n, dtype=bool)
    s = pd.Series(ns, index=pd.to_timedelta(t, unit="s"))
    rmin = s.rolling(pd.Timedelta(seconds=1), closed="both").min().to_numpy()
    j = np.searchsorted(t, t - 1.0)
    m = armed & (ns - rmin >= jump_thr) & (ns[j] >= 4)
    m[0] = False
    return m
