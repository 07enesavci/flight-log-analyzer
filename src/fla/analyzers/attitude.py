"""Tutum / PID analizi: takip hatası, salınım (FFT), yaw otoritesi, ani tutum sıçramaları."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import uniform_filter1d

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import (
    airborne_part,
    at_lean_limit,
    bearing_deg,
    dominant_peak,
    fmt_intervals,
    fmt_ratio,
    fmt_time,
    gps_local,
    has_attitude,
    hold_mask,
    lean_limit_deg,
    lean_vector,
    mode_mask,
    runs,
    sample_rate,
    tracked_part,
    uniform,
    wrap180,
)
from fla.models import Finding, FlightLog, Severity

OSC_WINDOW_S = 2.0
OSC_LIMIT_HZ = 40.0  # kontrol döngüsü bunun üstünde salınmaz; daha hızlısı motor titreşimidir
PILOT_ONLY = frozenset({"MANUAL", "INITIALISING"})  # uçakta kontrolcünün devrede olmadığı modlar


def _angle_rate(att: Any, dt: np.ndarray, min_dt: float = 0.02) -> np.ndarray:
    """Roll/pitch açısal değişim hızı (°/s), ardışık örnekler arası.

    Açı farkı ±180° sarmasına göre alınır (−180 → 179 = 1°). Zaman farkı en az ``min_dt`` kabul edilir:
    gerçek loglarda ~1 ms arayla yinelenen kayıtlar küçük açı farklarını dev hızlara çevirmesin.
    """
    out = []
    for ax in ("roll", "pitch"):
        d = np.diff(att[ax].to_numpy(dtype=float))
        d = np.abs((d + 180.0) % 360.0 - 180.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(np.where(dt > 0, d / np.maximum(dt, min_dt), 0.0))
    return np.asarray(np.nanmax(np.vstack(out), axis=0))


def _tilt_deg(att: Any) -> np.ndarray:
    """Gövdenin düşeyden sapma açısı (°): roll ve pitch birlikte."""
    r, p = np.radians(att["roll"].to_numpy(dtype=float)), np.radians(att["pitch"].to_numpy(dtype=float))
    return np.asarray(np.degrees(np.arccos(np.clip(np.cos(r) * np.cos(p), -1.0, 1.0))))


def _tilt_limit(log: FlightLog) -> float:
    """Olağan manevrada beklenmeyen yatış açısı (°): otopilotun izin verdiği açıya pay eklenmiş hali."""
    if log.vehicle_type == "plane":
        # sabit kanat: normal yatış sınırı (ör. 45-65°); manevra payıyla 90° üstü olağan dışı
        roll_max = log.params.get("ROLL_LIMIT_DEG") or log.params.get("LIM_ROLL_CD", 4500.0) / 100.0
        return max(90.0, 1.5 * float(roll_max))
    if log.autopilot == "px4":
        angle_max = log.params.get("MPC_TILTMAX_AIR", 45.0)
    else:
        angle_max = log.params.get("ATC_ANGLE_MAX") or log.params.get("ANGLE_MAX", 3000.0) / 100.0
    return max(60.0, 2.0 * float(angle_max))


def _response_lag(att: Any, max_lag_s: float) -> int:
    """Aracın hedef tutumu izlerken doğal tepki gecikmesi (örnek sayısı).

    Kapalı çevrimli kontrolcü hedefi her zaman bir miktar geriden izler (PX4'te ~0.1-0.2 s). Bu gecikme
    takip hatası sayılırsa sağlıklı ama hareketli uçuşlarda (görev, manuel manevra) yanlış alarm çıkar.
    ``max_lag_s``'e kadar roll+pitch hata karesini en aza indiren kaydırma seçilir.
    """
    fs = sample_rate(att.index)
    kmax = max(0, min(int(max_lag_s * fs), len(att) // 4))
    best, best_k = np.inf, 0
    for k in range(kmax + 1):
        e = np.concatenate(
            [
                (att["des_roll"].shift(k) - att["roll"]).to_numpy(),
                (att["des_pitch"].shift(k) - att["pitch"]).to_numpy(),
            ]
        ).astype(float)
        v = float(np.nanmean(e**2)) if np.isfinite(e).any() else np.inf
        if v < best:
            best, best_k = v, k
    return best_k


def _spread(x: np.ndarray) -> float:
    """Doğrusal eğilimi çıkarılmış standart sapma; eksik örnek varsa NaN."""
    return float(signal.detrend(x).std()) if len(x) > 2 and np.isfinite(x).all() else float("nan")


def _rate_gains(log: FlightLog) -> tuple[tuple[str, str], str]:
    """Aracın rate P parametreleri (roll, pitch) ve otomatik ayar yöntemi."""
    plane = log.vehicle_type == "plane"
    if log.autopilot == "px4":
        names = ("FW_RR_P", "FW_PR_P") if plane else ("MC_ROLLRATE_P", "MC_PITCHRATE_P")
        return names, "QGroundControl'deki otomatik ayar (Autotune)"
    if plane:
        old = "RLL2SRV_P" in log.params and "RLL_RATE_P" not in log.params  # ArduPlane 4.0 ve öncesi
        return (("RLL2SRV_P", "PTCH2SRV_P") if old else ("RLL_RATE_P", "PTCH_RATE_P")), "AUTOTUNE modu"
    return ("ATC_RAT_RLL_P", "ATC_RAT_PIT_P"), "AutoTune modu"


def steady_yaw_error(att: pd.DataFrame, c: dict[str, Any]) -> np.ndarray:
    """Yaw takip hatası (°), yalnızca hedefin sabit olduğu anlarda.

    Hedef değişirken (görev noktası dönüşü, çubuk) aracın dönüş hızı sınırıyla geriden gelmesi normaldir, yaw
    otoritesi sorunu değildir.
    """
    ey = np.asarray(wrap180(att["des_yaw"] - att["yaw"]), dtype=float)
    tt = att.index.to_numpy(dtype=float)
    dsp = np.abs(
        wrap180(np.gradient(att["des_yaw"].to_numpy(dtype=float))) / np.maximum(np.gradient(tt), 1e-3)
    )
    steady = dsp < float(c.get("yaw_steady_rate_dps", 20.0))
    # Hedef durduktan sonra yakalama süresi: 2 sn + kalan açının dönüş hızı sınırıyla kapanma süresi
    catch_up_dps = float(c.get("yaw_catch_up_dps", 30.0))
    for k in np.flatnonzero(~steady[:-1] & steady[1:]).tolist():  # hedefin son değiştiği örnekler
        left = abs(float(ey[k + 1])) if np.isfinite(ey[k + 1]) else 0.0
        steady &= ~((tt > tt[k]) & (tt <= tt[k] + 2.0 + left / catch_up_dps))
    return ey[steady & np.isfinite(ey)]


class AttitudeAnalyzer(BaseAnalyzer):
    name = "attitude"
    title_tr = "Tutum / PID"
    required = ["attitude"]
    order = 60
    vehicles = frozenset({"copter", "plane"})  # rover tutumu yalnızca arazi eğimi

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "attitude")
        att = airborne_part(log.attitude, log, cfg, fallback_all=False)
        if att is None or len(att) < 20:
            return []
        out: list[Finding] = []
        has_des = {"des_roll", "des_pitch"} <= set(att.columns) and att["des_roll"].notna().any()

        # Çarpma/ani tutum sıçraması sonrası veri kontrolcü performansını yansıtmaz: kes.
        cut = [float(e["t"]) for e in log.events if e.get("type") == "crash"]
        jump_t = self._first_jump_time(log, att, c)
        if jump_t is not None:
            cut.append(jump_t)
        att_trk = att[att.index < min(cut) - 1.0] if cut else att

        # ---------------------------------------------------------------- salınım
        osc = self._oscillation(log, att, att_trk, cfg, c)
        if osc:
            axis, pk, evidence = osc
            gains, tuning = _rate_gains(log)
            now = ", ".join(f"{n}={float(log.params[n]):.3f}" for n in gains if n in log.params)
            out.append(
                self.finding(
                    "ATT_OSCILLATION",
                    Severity.WARNING if pk["amp_deg"] < 4 else Severity.CRITICAL,
                    f"{axis} ekseninde {pk['freq']:.1f} Hz salınım (PID fazla agresif)",
                    f"{evidence} Hedef sabitken süren hızlı salınım genellikle rate kontrolcüsü kazançlarının (P/D) "
                    f"fazla yüksek olduğunu gösterir." + (f" Mevcut {now}." if now else ""),
                    f"Rate P ve D kazançlarını %20–30 azaltın ({'/D, '.join(gains)}/D), ardından {tuning} ile "
                    "yeniden ayarlayın. Gevşek kol, motor veya kumanda yüzeyi montajı da salınıma yol açar.",
                    metrics={
                        "osc_freq_hz": pk["freq"],
                        "osc_amp_deg": pk["amp_deg"],
                        "osc_rate_dps": pk["amp_deg"] * 2 * np.pi * pk["freq"],
                    },
                    plot_hint=["attitude"],
                )
            )

        # ---------------------------------------------------------------- rüzgâr payı
        if wind := self._wind_limit(log, att, c):
            out.append(wind)

        # ---------------------------------------------------------------- takip hatası
        att_trk = tracked_part(log, att_trk)
        if has_des and len(att_trk) >= 20:
            lag = _response_lag(att_trk, float(c.get("max_response_lag_s", 0.25)))
            err_r = (att_trk["des_roll"].shift(lag) - att_trk["roll"]).to_numpy(dtype=float)
            err_p = (att_trk["des_pitch"].shift(lag) - att_trk["pitch"]).to_numpy(dtype=float)
            stats = {}
            for ax, e in (("roll", err_r), ("pitch", err_p)):
                e = e[np.isfinite(e)]
                if len(e):
                    stats[ax] = (float(np.sqrt(np.mean(e**2))), float(np.percentile(np.abs(e), 99)))
            if stats:
                worst = max(stats, key=lambda k: stats[k][0])
                rms, p99 = stats[worst]
                warn, crit = float(c.get("rms_err_warn_deg", 4.0)), float(c.get("rms_err_critical_deg", 6.0))
                max_warn = float(c.get("max_err_warn_deg", 15.0))
                if (rms > warn or p99 > max_warn) and not osc:
                    sev = Severity.CRITICAL if rms > crit else Severity.WARNING
                    big = np.abs(err_r if worst == "roll" else err_p) > max(warn * 2, 5.0)
                    iv = runs(big, att_trk.index.to_numpy(dtype=float), 0.5)
                    axis_tr = {"roll": "Roll (yatış)", "pitch": "Pitch (yunuslama)"}[worst]
                    out.append(
                        self.finding(
                            "ATT_TRACKING_ERROR",
                            sev,
                            f"{axis_tr} takip hatası yüksek",
                            f"İstenen ve gerçekleşen tutum arasındaki fark: RMS {rms:.1f}°, %99'luk {p99:.1f}° "
                            f"(sınır RMS {warn:.0f}°). "
                            + ", ".join(f"{k}: RMS {v[0]:.1f}°" for k, v in stats.items())
                            + (f". Büyük hata aralıkları: {fmt_intervals(iv)}." if iv else ".")
                            + " Kuvvetli rüzgâr, motor doyumu veya zayıf PID kazançları olası nedenlerdir.",
                            "Önce motor doyumu ve titreşim bulgularını giderin. Rüzgâr yoksa kontrolcü zayıftır: "
                            "AutoTune yapın veya rate P/I kazançlarını kademeli artırın "
                            "(ArduPilot: ATC_RAT_RLL_P/I, ATC_ANG_RLL_P; PX4: MC_ROLLRATE_P, MC_ROLL_P).",
                            t_start=iv[0][0] if iv else None,
                            t_end=iv[-1][1] if iv else None,
                            metrics={f"rms_err_{k}": v[0] for k, v in stats.items()}
                            | {f"p99_err_{k}": v[1] for k, v in stats.items()},
                            plot_hint=["attitude"],
                        )
                    )

        # ---------------------------------------------------------------- yaw
        if "des_yaw" in att_trk and att_trk["des_yaw"].notna().any() and len(att_trk) > 20:
            ey = steady_yaw_error(att_trk, c)
            if len(ey) > 20:
                yrms = float(np.sqrt(np.mean(ey**2)))
                if yrms > float(c.get("yaw_rms_err_warn_deg", 10.0)):
                    out.append(
                        self.finding(
                            "ATT_YAW_TRACKING",
                            Severity.WARNING,
                            "Yaw takip hatası yüksek (yaw otoritesi yetersiz)",
                            f"Yaw (dönüş) takip hatası RMS {yrms:.1f}°.",
                            "Motorların dik montajını (eğiklik) ve pervane yönlerini kontrol edin; yaw otoritesi "
                            "için motorları dönüş yönüne 2–3° eğmek yardımcı olur. ATC_RAT_YAW_P / MC_YAWRATE_P'yi "
                            "kontrol edin.",
                            metrics={"rms_err_yaw": yrms},
                            plot_hint=["attitude"],
                        )
                    )

        # ---------------------------------------------------------------- ani sıçrama / aşırı yatış
        t = att.index.to_numpy(dtype=float)
        dt = np.diff(t)
        if len(dt) > 2:
            rate, tilt, limit = _angle_rate(att, dt), _tilt_deg(att), _tilt_limit(log)
            jump = rate > float(c.get("jump_deg_per_s", 400.0))
            over = tilt[1:] > limit
            bad = jump | over
            if bad.any():
                i = int(np.argmax(bad))
                out.append(
                    self.finding(
                        "ATT_SUDDEN_JUMP",
                        Severity.CRITICAL,
                        "Ani tutum değişimi / aşırı yatış (çarpma adayı)",
                        f"{fmt_time(t[i + 1])} anında tutumda ani değişim: maks yatış {np.nanmax(tilt):.0f}° "
                        f"(sınır {limit:.0f}°), maks açısal değişim {np.nanmax(rate):.0f}°/s. Çarpma, pervane "
                        f"kopması, motor/ESC arızası veya kontrol kaybı adayıdır.",
                        "Bu andan önceki 10 saniyede motor, batarya ve titreşim verilerini inceleyin; pervane ve "
                        "motorları fiziksel olarak kontrol edin.",
                        t_start=float(t[i + 1]),
                        context_s=10.0,
                        metrics={
                            "max_tilt_deg": float(np.nanmax(tilt)),
                            "max_rate_dps": float(np.nanmax(rate)),
                        },
                        plot_hint=["attitude", "motors"],
                    )
                )
        return out

    @staticmethod
    def _first_jump_time(log: FlightLog, att: Any, c: dict[str, Any]) -> float | None:
        t = att.index.to_numpy(dtype=float)
        if len(t) < 3:
            return None
        dt = np.diff(t)
        rate = _angle_rate(att, dt)
        bad = (rate > float(c.get("jump_deg_per_s", 400.0))) | (_tilt_deg(att)[1:] > _tilt_limit(log))
        return float(t[1:][np.argmax(bad)]) if bad.any() else None

    def _wind_limit(self, log: FlightLog, att: Any, c: dict[str, Any]) -> Finding | None:
        """Konum tutarken eğim sınırına dayanan araç: rüzgâr payı bitmiş ya da araç sürükleniyor."""
        limit = lean_limit_deg(log)
        if not limit or log.vehicle_type == "plane" or not has_attitude(log):
            return None
        t, fs = att.index.to_numpy(dtype=float), sample_rate(att.index)
        north, east = lean_vector(att, t)
        lean, hold = np.hypot(north, east), hold_mask(log, t)
        near = hold & at_lean_limit(north, east, limit)
        share = near.sum() / max(hold.sum(), 1)
        near_s = near.sum() / max(fs, 1e-6)
        if near_s < 10.0 or share < float(c.get("wind_limit_fraction", 0.2)):
            return None
        n, e = float(north[near].mean()), float(east[near].mean())
        size = float(np.hypot(n, e))
        if size < 0.8 * lean[near].mean():  # hep aynı yöne değil: manevra ya da salınım
            return None
        drift = 0.0
        if (loc := gps_local(log)) is not None:
            m = np.interp(loc.index.to_numpy(dtype=float), t, near.astype(float)) > 0.5
            vn, ve = (np.gradient(uniform_filter1d(loc[a].to_numpy(), 5), 0.2)[m] for a in ("n", "e"))
            drift = float(np.median(-(vn * n + ve * e) / size)) if m.any() else 0.0
        drifting = drift > 0.5
        into = bearing_deg(n, e)
        return self.finding(
            "ATT_WIND_LIMIT",
            Severity.WARNING,
            "Araç rüzgârda konumunu koruyamadı" if drifting else "Rüzgâra karşı eğim payı kalmadı",
            f"Araç konum tutarken {near_s:.0f} sn boyunca (konum tutma süresinin %{share * 100:.0f} kadarı) eğim "
            f"sınırına ({limit:.0f}°) dayandı ve hep {into}° yönüne yattı. "
            + (
                f"Buna rağmen ters yöne ≈{drift:.1f} m/s hızla sürüklendi: rüzgâr, aracın yenebileceğinden güçlü."
                if drifting
                else "Biraz daha güçlü bir esintide konumunu koruyamaz."
            ),
            "Rüzgâr azalınca uçun; dönüş yolunu ve batarya payını rüzgâra göre planlayın. İtki payı yeterliyse eğim "
            "sınırını artırın (ArduPilot: ANGLE_MAX, 4.7 ve sonrası ATC_ANGLE_MAX; PX4: MPC_TILTMAX_AIR).",
            t_start=float(t[near][0]),
            t_end=float(t[near][-1]),
            metrics={"wind_limit_s": near_s, "wind_drift_mps": drift, "wind_lean_bearing_deg": into},
            plot_hint=["attitude", "map"],
        )

    def _oscillation(
        self, log: FlightLog, att: Any, att_trk: Any, cfg: dict[str, Any], c: dict[str, Any]
    ) -> tuple[str, dict[str, float], str] | None:
        """En güçlü salınım: (eksen, tepe bilgisi, kanıt cümlesi)."""
        fmin, fmax = float(c.get("osc_min_hz", 2.0)), float(c.get("osc_max_hz", 15.0))
        min_ratio = float(c.get("osc_peak_ratio", 8.0))
        min_amp = float(c.get("osc_min_amplitude_deg", 1.0))

        def strongest(peaks: list[tuple[str, dict[str, float] | None]], src: str) -> Any:
            ok = [(a, p) for a, p in peaks if p and p["ratio"] > min_ratio and p["amp_deg"] > min_amp]
            if not ok:
                return None
            axis, pk = max(ok, key=lambda x: x[1]["amp_deg"])
            return axis, pk, (
                f"{src} spektrumunda {pk['freq']:.1f} Hz'de belirgin tepe (oran {fmt_ratio(pk['ratio'])}, "
                f"genlik ≈{pk['amp_deg']:.1f}°)."
            )  # fmt: skip

        imu = airborne_part(log.imu, log, cfg, fallback_all=False)
        if log.vehicle_type == "plane":
            att, att_trk, imu = (
                df if df is None else df[~mode_mask(log, df.index.to_numpy(dtype=float), PILOT_ONLY)]
                for df in (att, att_trk, imu)
            )
        # 1) yüksek hızlı jiroskop verisi (tercih)
        if imu is not None and len(imu) > 256 and sample_rate(imu.index) > 2.5 * fmax:
            fs = sample_rate(imu.index)
            peaks = []
            for col, axis in (("gyr_x", "Roll"), ("gyr_y", "Pitch")):
                pk = dominant_peak(np.degrees(imu[col].to_numpy(dtype=float)), fs, fmin, fmax) if col in imu else None  # fmt: skip
                if pk:
                    pk["amp_deg"] = pk["amplitude"] / (2 * np.pi * pk["freq"])
                peaks.append((axis, pk))
            if best := strongest(peaks, "Jiroskop"):
                return best
        # 2) kayıt hızından bağımsız: jiroskop ve tutum genliklerinin oranı
        if fast := self._fast_oscillation(imu, att_trk, c, fmin):
            return fast
        # 3) tutum hata sinyali (ATT hızı yeterliyse)
        fs_att = sample_rate(att.index)
        if fs_att > 2.5 * fmin and {"des_roll", "roll"} <= set(att.columns):
            peaks = []
            for des, act, axis in (("des_roll", "roll", "Roll"), ("des_pitch", "pitch", "Pitch")):
                x, fs = uniform((att[des] - att[act]).astype(float))
                pk = dominant_peak(x, fs, fmin, min(fmax, fs / 2))
                if pk:
                    pk["amp_deg"] = pk["amplitude"]
                peaks.append((axis, pk))
            return strongest(peaks, "Tutum hatası")
        return None

    @staticmethod
    def _fast_oscillation(
        imu: Any, att: Any, c: dict[str, Any], fmin: float
    ) -> tuple[str, dict[str, float], str] | None:
        """Kayıt hızından daha hızlı salınım.

        ArduPilot varsayılan ayarda tutumu 10 Hz, jiroskobu 25 Hz kaydeder; daha hızlı bir salınım spektrumda
        yanlış (örtüşmüş) frekansta görünür. Genlikler bundan etkilenmez: açısal hız genliği / (2π · açı genliği)
        hareketin gerçek frekansıdır. Hedefin de aynı biçimde hareket ettiği pencereler (komut) sayılmaz.
        """
        if imu is None or len(imu) < 50 or len(att) < 20:
            return None
        limit = float(c.get("osc_rate_rms_dps", 15.0))
        min_fraction = float(c.get("osc_min_fraction", 0.2))
        ti, ta, fs = imu.index.to_numpy(float), att.index.to_numpy(float), sample_rate(imu.index)
        best = None
        for gyr, act, axis in (("gyr_x", "roll", "Roll"), ("gyr_y", "pitch", "Pitch")):
            if gyr not in imu or act not in att:
                continue
            rate = np.degrees(imu[gyr].to_numpy(dtype=float))
            if fs > 2.5 * OSC_LIMIT_HZ and np.isfinite(rate).all():  # motor titreşimini ayıkla
                rate = signal.sosfiltfilt(signal.butter(2, OSC_LIMIT_HZ, fs=fs, output="sos"), rate)
            angle = att[act].to_numpy(dtype=float)
            target = att[f"des_{act}"].to_numpy(dtype=float) if f"des_{act}" in att else np.zeros(len(att))
            n, hits = 0, []
            for t0 in np.arange(ta[0], ta[-1] - OSC_WINDOW_S, OSC_WINDOW_S):
                i = slice(*np.searchsorted(ti, [t0, t0 + OSC_WINDOW_S]))
                k = slice(*np.searchsorted(ta, [t0, t0 + OSC_WINDOW_S]))
                w = _spread(rate[i]), _spread(angle[k]), _spread(target[k])
                if i.stop - i.start < 0.7 * OSC_WINDOW_S * fs or k.stop - k.start < 8 or not np.isfinite(w[:2]).all():  # fmt: skip
                    continue
                n += 1
                freq = w[0] / (2 * np.pi * max(w[1], 1e-3))
                if w[0] > limit and fmin <= freq <= OSC_LIMIT_HZ and not w[2] > 0.5 * w[1]:
                    hits.append((freq, w[0], w[1]))
            if len(hits) < 3 or len(hits) < min_fraction * n:
                continue
            f, r, a = np.median(np.array(hits), axis=0)
            if best is None or r > best[1]["rate_rms"]:
                share = len(hits) / n * 100
                best = (axis, {"freq": float(f), "amp_deg": float(a * np.sqrt(2)), "rate_rms": float(r)}, (
                    f"Jiroskop ±{r * np.sqrt(2):.0f} °/s salınıyor (uçuş süresinin %{share:.0f} oranında; açı "
                    f"genliği ≈{a * np.sqrt(2):.1f}°, frekans bu iki genliğin oranından hesaplandı)."
                ))  # fmt: skip
        return best
