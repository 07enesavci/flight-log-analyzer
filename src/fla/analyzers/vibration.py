"""Titreşim analizi (ArduPilot VIBE / PX4 IMU titreşim metrikleri + FFT)."""

from __future__ import annotations

from typing import Any

import numpy as np

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import (
    airborne_part,
    batch_spectrum,
    dominant_peak,
    fmt_intervals,
    fmt_ratio,
    peak_in_spectrum,
    runs,
    sample_rate,
)
from fla.models import Finding, FlightLog, Severity

AXIS_TR = {"x": "X (ileri-geri)", "y": "Y (sağ-sol)", "z": "Z (dikey)"}
REC_VIB = (
    "Pervaneleri balans cihazıyla dengeleyin ve çatlak/çentik kontrolü yapın; uçuş kontrol kartının "
    "titreşim sönümleyici (damper/köpük) montajını kontrol edin; motor yataklarını, gevşek vida ve "
    "kabloları kontrol edin. Ayrıntı: ArduPilot 'Measuring Vibration' dokümanı."
)


class VibrationAnalyzer(BaseAnalyzer):
    name = "vibration"
    title_tr = "Titreşim"
    required = ["vibration"]
    order = 10

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "vibration")
        warn, crit = float(c.get("warn", 30.0)), float(c.get("critical", 60.0))
        frac_min = float(c.get("sustained_fraction", 0.05))
        vib = airborne_part(log.vibration, log, cfg)
        assert vib is not None
        out: list[Finding] = []
        t = vib.index.to_numpy(dtype=float)
        stats: dict[str, dict[str, float]] = {}
        for ax in ("x", "y", "z"):
            col = f"vibe_{ax}"
            if col not in vib:
                continue
            s = vib[col].astype(float).dropna()
            if s.empty:
                continue
            st = {
                "mean": float(s.mean()),
                "max": float(s.max()),
                "p95": float(np.percentile(s, 95)),
                "frac_warn": float((s > warn).mean()),
                "frac_crit": float((s > crit).mean()),
            }
            stats[ax] = st
            sev = None
            if st["p95"] > crit or st["frac_crit"] > frac_min:
                sev = Severity.CRITICAL
            elif st["p95"] > warn or st["frac_warn"] > frac_min:
                sev = Severity.WARNING
            if sev is None:
                continue
            thr = crit if sev is Severity.CRITICAL else warn
            iv = runs(vib[col].to_numpy() > warn, t, 0.5)
            out.append(
                self.finding(
                    f"VIB_HIGH_{ax.upper()}",
                    sev,
                    f"{AXIS_TR[ax]} ekseninde yüksek titreşim",
                    f"{ax.upper()} ekseni titreşimi: ortalama {st['mean']:.1f}, %95'lik {st['p95']:.1f}, "
                    f"maks {st['max']:.1f} m/s². Uçuşun %{st['frac_warn'] * 100:.0f}'i {warn:.0f} m/s² "
                    f"eşiğinin üstünde (sınır {thr:.0f} m/s²). Yüksek titreşim konum/irtifa tutmayı bozar, "
                    f"EKF'in ivmeölçere güvenini azaltır ve ciddi durumda aracın tırmanıp kontrolden çıkmasına "
                    f"yol açabilir. Aralıklar: {fmt_intervals(iv)}.",
                    REC_VIB,
                    t_start=iv[0][0] if iv else None,
                    t_end=iv[-1][1] if iv else None,
                    metrics={
                        f"mean_vibe_{ax}": st["mean"],
                        f"p95_vibe_{ax}": st["p95"],
                        f"max_vibe_{ax}": st["max"],
                    },
                    plot_hint=["vibration"],
                )
            )

        # ---------------------------------------------------------------- clip
        clip_cols = [col for col in log.vibration.columns if col.startswith("clip_")]  # type: ignore[union-attr]
        clip_total = 0.0
        clip_detail = []
        first_clip_t = None
        for col in clip_cols:
            s = log.vibration[col].astype(float).dropna()  # type: ignore[index]
            if s.empty:
                continue
            inc = float(s.max() - s.min())
            if inc > 0:
                clip_total += inc
                clip_detail.append(f"IMU{col[-1]}: {inc:.0f}")
                tt = float(s.index[np.argmax(s.to_numpy() > s.min())])
                first_clip_t = tt if first_clip_t is None else min(first_clip_t, tt)
        crit_inc = float(c.get("clip_increase_critical", 1))
        warn_inc = float(c.get("clip_increase_warn", 1))
        if clip_total >= min(crit_inc, warn_inc):
            sev = Severity.CRITICAL if clip_total >= crit_inc else Severity.WARNING
            out.append(
                self.finding(
                    "VIB_CLIPPING",
                    sev,
                    "İvmeölçer doyuma ulaştı (clipping)",
                    f"Uçuş boyunca ivmeölçer kırpılma (clip) sayacı arttı: toplam {clip_total:.0f} "
                    f"({', '.join(clip_detail)}). Clip, titreşimin sensörün ölçüm sınırını (±16 g) aştığı "
                    f"anlamına gelir; bu anlarda ivme verisi yanlıştır ve konum kestirimi bozulur.",
                    "Clip sayısı sıfır olmalıdır. " + REC_VIB,
                    t_start=first_clip_t,
                    metrics={"clip_increase": clip_total},
                    plot_hint=["vibration"],
                )
            )

        # ---------------------------------------------------------------- Z baskınlığı
        if {"x", "y", "z"} <= stats.keys():
            ratio = float(c.get("z_dominance_ratio", 1.6))
            zmin = float(c.get("z_dominance_min", 15.0))
            xy = max(stats["x"]["mean"], stats["y"]["mean"], 1e-6)
            if stats["z"]["mean"] > ratio * xy and stats["z"]["mean"] > zmin:
                out.append(
                    self.finding(
                        "VIB_Z_DOMINANT",
                        Severity.INFO,
                        "Z ekseni titreşimi X/Y'ye göre belirgin yüksek",
                        f"Z ortalaması {stats['z']['mean']:.1f} m/s², X/Y ortalamasının "
                        f"{stats['z']['mean'] / xy:.1f} katı. Bu desen genellikle pervane dengesizliği "
                        f"(dikey itki dalgalanması) veya kartın gövdeye sert montajından kaynaklanır.",
                        "Pervane balansını kontrol edin; kartı yumuşak (damperli) montaja alın.",
                        metrics={"z_xy_ratio": stats["z"]["mean"] / xy},
                        plot_hint=["vibration"],
                    )
                )

        # ---------------------------------------------------------------- FFT
        out.extend(self._fft(log, cfg, c, high=any(f.code.startswith("VIB_HIGH") for f in out)))
        return out

    def _fft(self, log: FlightLog, cfg: dict[str, Any], c: dict[str, Any], high: bool) -> list[Finding]:
        fmin = float(c.get("fft_min_freq_hz", 20.0))
        best: tuple[str, dict[str, float]] | None = None
        source, fs = "", 0.0
        # 1) Batch sampler (ISBH/ISBD): yüksek hızlı, gerçek loglarda FFT için asıl kaynak
        batch = airborne_part(log.imu_batch, log, cfg, fallback_all=False)
        if batch is not None and len(batch) >= 256:
            for col in ("acc_z", "acc_x", "acc_y"):
                sp = batch_spectrum(batch, col)
                if sp is None or sp[2] < 2.2 * fmin:
                    continue
                pk = peak_in_spectrum(sp[0], sp[1], fmin, sp[2] / 2 * 0.98)
                if pk and (best is None or pk["amplitude"] > best[1]["amplitude"]):
                    best, source, fs = (col, pk), "batch sampler (ISBD) ivme verisinin", sp[2]
        # 2) IMU mesajı: yalnızca kayıt hızı yeterliyse (Nyquist > fft_min_freq_hz)
        if best is None:
            imu = airborne_part(log.imu, log, cfg, fallback_all=False)
            if imu is None or len(imu) < 256:
                return []
            fs = sample_rate(imu.index)
            if fs < 2.2 * fmin:
                return []
            for col in ("acc_z", "acc_x", "acc_y"):
                if col not in imu:
                    continue
                pk = dominant_peak(imu[col].to_numpy(dtype=float), fs, fmin, fs / 2)
                if pk and (best is None or pk["amplitude"] > best[1]["amplitude"]):
                    best, source = (col, pk), "Ham IMU verisinin"
        if best is None:
            return []
        col, pk = best
        min_ratio = float(c.get("fft_min_peak_ratio", 6.0))
        if pk["ratio"] < min_ratio or (pk["amplitude"] < 3.0 and not high):
            return []
        notch_on = log.params.get("INS_HNTCH_ENABLE", 0.0) == 1.0
        freq = pk["freq"]
        rec = (
            f"Baskın titreşim ~{freq:.0f} Hz. Bu genellikle motor/pervane dönüş frekansı veya harmoniğidir. "
            f"Harmonik notch filtre önerisi: INS_HNTCH_ENABLE=1, INS_HNTCH_FREQ≈{freq:.0f}, "
            f"INS_HNTCH_BW≈{freq / 2:.0f}, INS_HNTCH_MODE=1 (gaz tabanlı) veya ESC telemetrisi varsa 3."
        )
        if notch_on:
            rec = (
                f"Notch filtre açık ancak ~{freq:.0f} Hz'de belirgin tepe var: INS_HNTCH_FREQ "
                f"(şu an {log.params.get('INS_HNTCH_FREQ', 0):.0f} Hz) ve bant genişliğini bu frekansa göre ayarlayın."
            )
        if log.autopilot == "px4":
            rec = (
                f"Baskın titreşim ~{freq:.0f} Hz. PX4'te IMU_GYRO_DNF_EN (dinamik notch) ve IMU_GYRO_NF0_FRQ≈"
                f"{freq:.0f} parametreleriyle notch filtre ayarlayın; önce mekanik kaynağı giderin."
            )
        return [
            self.finding(
                "VIB_FFT_PEAK",
                Severity.WARNING if high else Severity.INFO,
                f"Titreşim spektrumunda {freq:.0f} Hz baskın tepe",
                f"{source} ({col}, {fs:.0f} Hz) frekans analizinde {freq:.1f} Hz'de baskın tepe "
                f"bulundu (tepe/medyan oranı {fmt_ratio(pk['ratio'])}, genlik ≈{pk['amplitude']:.1f} m/s²).",
                rec,
                metrics={
                    "fft_peak_hz": freq,
                    "fft_peak_ratio": pk["ratio"],
                    "fft_peak_amp": pk["amplitude"],
                    "fft_sample_rate_hz": fs,
                    "fft_source": "batch" if source.startswith("batch") else "imu",
                },
                plot_hint=["imu_fft"],
            )
        ]
