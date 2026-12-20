"""Tutum / PID analizi: takip hatası, salınım (FFT), yaw otoritesi, ani tutum sıçramaları."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import (
    airborne_part,
    dominant_peak,
    fmt_intervals,
    fmt_ratio,
    runs,
    sample_rate,
    uniform,
    wrap180,
)
from fla.models import Finding, FlightLog, Severity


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
        px4 = log.autopilot == "px4"
        p_roll = "MC_ROLLRATE_P" if px4 else "ATC_RAT_RLL_P"
        p_pitch = "MC_PITCHRATE_P" if px4 else "ATC_RAT_PIT_P"
        has_des = {"des_roll", "des_pitch"} <= set(att.columns) and att["des_roll"].notna().any()

        # ---------------------------------------------------------------- salınım
        osc = self._oscillation(log, att, cfg, c)
        if osc:
            axis, pk, src = osc
            out.append(
                self.finding(
                    "ATT_OSCILLATION",
                    Severity.WARNING if pk["amp_deg"] < 4 else Severity.CRITICAL,
                    f"{axis} ekseninde {pk['freq']:.1f} Hz salınım (PID fazla agresif)",
                    f"{src} spektrumunda {pk['freq']:.1f} Hz'de belirgin tepe (oran {fmt_ratio(pk['ratio'])}, "
                    f"genlik ≈{pk['amp_deg']:.1f}°). Bu frekans aralığındaki (2–15 Hz) sürekli salınım genellikle "
                    f"rate kontrolcüsü kazançlarının (P/D) fazla yüksek olduğunu gösterir. Mevcut {p_roll}="
                    f"{log.params.get(p_roll, float('nan')):.3f}, {p_pitch}={log.params.get(p_pitch, float('nan')):.3f}.",
                    (
                        "Rate P ve D kazançlarını %20–30 azaltın (ArduPilot: ATC_RAT_RLL_P/D, ATC_RAT_PIT_P/D; "
                        "PX4: MC_ROLLRATE_P/D, MC_PITCHRATE_P/D), ardından AutoTune (ArduPilot) veya PX4 "
                        "otomatik ayarlama ile yeniden ayarlayın. Gevşek kol/motor montajı da salınıma yol açar."
                    ),
                    metrics={
                        "osc_freq_hz": pk["freq"],
                        "osc_ratio": pk["ratio"],
                        "osc_amp_deg": pk["amp_deg"],
                    },
                    plot_hint=["attitude", "attitude_error"],
                )
            )

        # ---------------------------------------------------------------- takip hatası
        # Çarpma/ani tutum sıçraması sonrası veri kontrolcü performansını yansıtmaz: kes.
        cut = [float(e["t"]) for e in log.events if e.get("type") == "crash"]
        jump_t = self._first_jump_time(log, att, c)
        if jump_t is not None:
            cut.append(jump_t)
        att_trk = att[att.index < min(cut) - 1.0] if cut else att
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
                            plot_hint=["attitude", "attitude_error"],
                        )
                    )

        # ---------------------------------------------------------------- yaw
        if "des_yaw" in att and att["des_yaw"].notna().any():
            ey = wrap180(att["des_yaw"] - att["yaw"])
            # Yalnızca yaw hedefinin sabit olduğu anlar: hedef değişirken (görev noktası dönüşü, çubuk)
            # aracın dönüş hızı sınırıyla geriden gelmesi normaldir, yaw otoritesi sorunu değildir.
            tt = att.index.to_numpy(dtype=float)
            dsp = np.abs(
                wrap180(np.gradient(att["des_yaw"].to_numpy(dtype=float))) / np.maximum(np.gradient(tt), 1e-3)
            )
            steady = pd.Series(dsp < float(c.get("yaw_steady_rate_dps", 20.0)), index=att.index)
            # dönüş bittikten sonraki 2 sn de yakalama süresi sayılır
            win = max(1, round(2.0 * sample_rate(att.index)))
            steady = steady & ~(~steady).rolling(win, min_periods=1).max().astype(bool)
            ey = np.asarray(ey, dtype=float)
            ey = ey[steady.to_numpy() & np.isfinite(ey)]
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
            rate = _angle_rate(att, dt)
            if log.vehicle_type == "plane":
                # sabit kanat: normal yatış LIM_ROLL_CD (ör. 45-65°); manevra payıyla 90° üstü olağan dışı
                limit = max(90.0, 1.5 * float(log.params.get("LIM_ROLL_CD", 4500.0)) / 100.0)
            else:
                angle_max = (
                    (log.params.get("ANGLE_MAX", 3000.0) / 100.0)
                    if not px4
                    else log.params.get("MPC_TILTMAX_AIR", 45.0)
                )
                limit = max(60.0, 2.0 * float(angle_max))
            tilt = np.maximum(np.abs(att["roll"].to_numpy()), np.abs(att["pitch"].to_numpy()))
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
                        f"{t[i + 1]:.1f} sn'de tutumda ani değişim: maks yatış {np.nanmax(tilt):.0f}° "
                        f"(sınır {limit:.0f}°), maks açısal değişim {np.nanmax(rate):.0f}°/s. Çarpma, pervane "
                        f"kopması, motor/ESC arızası veya kontrol kaybı adayıdır.",
                        "Bu andan önceki 10 saniyede motor, batarya ve titreşim verilerini inceleyin; pervane ve "
                        "motorları fiziksel olarak kontrol edin.",
                        t_start=float(t[i + 1]) - 10.0,
                        t_end=float(t[i + 1]) + 1.0,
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
        tilt = np.maximum(np.abs(att["roll"].to_numpy()), np.abs(att["pitch"].to_numpy()))[1:]
        bad = (rate > float(c.get("jump_deg_per_s", 400.0))) | (
            tilt > (90.0 if log.vehicle_type == "plane" else 60.0)
        )
        return float(t[1:][np.argmax(bad)]) if bad.any() else None

    def _oscillation(self, log: FlightLog, att: Any, cfg: dict[str, Any], c: dict[str, Any]) -> Any:
        fmin, fmax = float(c.get("osc_min_hz", 2.0)), float(c.get("osc_max_hz", 15.0))
        min_ratio = float(c.get("osc_peak_ratio", 8.0))
        min_amp = float(c.get("osc_min_amplitude_deg", 1.0))
        best = None
        # 1) yüksek hızlı gyro verisi (tercih)
        imu = airborne_part(log.imu, log, cfg, fallback_all=False)
        if imu is not None and len(imu) > 256 and sample_rate(imu.index) > 2.5 * fmax:
            fs = sample_rate(imu.index)
            for col, axis in (("gyr_x", "Roll"), ("gyr_y", "Pitch")):
                if col not in imu:
                    continue
                pk = dominant_peak(np.degrees(imu[col].to_numpy(dtype=float)), fs, fmin, fmax)
                if pk:
                    pk["amp_deg"] = pk["amplitude"] / (2 * np.pi * pk["freq"])
                    if (
                        pk["ratio"] > min_ratio
                        and pk["amp_deg"] > min_amp
                        and (best is None or pk["amp_deg"] > best[1]["amp_deg"])
                    ):
                        best = (axis, pk, "Gyro (IMU)")
            if best:
                return best
        # 2) tutum hata sinyali (ATT hızı yeterliyse)
        fs_att = sample_rate(att.index)
        if fs_att > 2.5 * fmin and {"des_roll", "roll"} <= set(att.columns):
            for des, act, axis in (("des_roll", "roll", "Roll"), ("des_pitch", "pitch", "Pitch")):
                x, fs = uniform((att[des] - att[act]).astype(float))
                pk = dominant_peak(x, fs, fmin, min(fmax, fs / 2))
                if pk:
                    pk["amp_deg"] = pk["amplitude"]
                    if (
                        pk["ratio"] > min_ratio
                        and pk["amp_deg"] > min_amp
                        and (best is None or pk["amp_deg"] > best[1]["amp_deg"])
                    ):
                        best = (axis, pk, "Tutum hatası")
        return best
