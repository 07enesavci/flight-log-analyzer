"""Batarya analizi: hücre voltajı, voltaj çökmesi (sag), tüketim, sensör durumu."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_part, fmt_intervals, fmt_time, runs, sample_rate, total_duration
from fla.models import Finding, FlightLog, Severity


def estimate_cells(log: FlightLog, cfg: dict[str, Any]) -> int | None:
    """Hücre sayısını tahmin eder: yapılandırma > BATT_LOW_VOLT > başlangıç voltajı."""
    c = cfg.get("battery", {})
    if c.get("cells"):
        return int(c["cells"])
    for p, per in (("BATT_LOW_VOLT", 3.5), ("BATT_CRT_VOLT", 3.3), ("BAT1_V_EMPTY", 3.5)):
        v = log.params.get(p)
        if v and v > 2.5:
            n = round(v / per)
            if 1 <= n <= 16:
                if p == "BAT1_V_EMPTY":  # PX4: hücre başı değer
                    break
                return int(n)
    n_px4 = log.params.get("BAT1_N_CELLS") or log.params.get("BAT_N_CELLS")
    if n_px4 and 1 <= n_px4 <= 16:
        return int(n_px4)
    bat = log.battery
    if bat is None or "voltage" not in bat:
        return None
    v = bat["voltage"].astype(float)
    v = v[v > 1.0]
    if v.empty:
        return None
    v0 = float(v.iloc[: max(3, len(v) // 50)].median())
    n = max(1, math.ceil(v0 / 4.25))
    return int(n) if v0 / n >= 3.0 else None


class BatteryAnalyzer(BaseAnalyzer):
    name = "battery"
    title_tr = "Batarya"
    required = ["battery"]
    order = 20

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "battery")
        bat_all = log.battery
        assert bat_all is not None
        if "voltage" not in bat_all or bat_all["voltage"].dropna().empty:
            return []
        out: list[Finding] = []
        bat = airborne_part(bat_all, log, cfg)
        assert bat is not None
        cells = estimate_cells(log, cfg)
        volt = bat["voltage"].astype(float)
        sm = volt.rolling(5, center=True, min_periods=1).median()
        t = sm.index.to_numpy(dtype=float)

        failsafes = [
            e
            for e in log.events
            if (e.get("subsys_name") == "FAILSAFE_BATT" and not e.get("resolved"))
            or e.get("reason") == 4
            or ("battery" in str(e.get("text", "")).lower() and e.get("type") == "failsafe")
        ]
        fs_text = ""
        if failsafes:
            fs_text = f" Batarya failsafe {fmt_time(failsafes[0]['t'])} anında tetiklendi."

        # ---------------------------------------------------------------- hücre voltajı
        if cells:
            # Hücre voltajı sürekli seviyeden değerlendirilir (varsayılan 2 sn kayan medyan): kalkış/tırmanıştaki
            # yarım saniyelik çökmeler ayrı (BAT_SAG) raporlanır, burada düşük batarya sayılmaz.
            w = max(5, int(float(c.get("low_cell_window_s", 2.0)) * sample_rate(volt.index)))
            cell = volt.rolling(w, center=True, min_periods=1).median() / cells
            vmin = float(cell.min())
            warn_v, crit_v = float(c.get("cell_warn_v", 3.5)), float(c.get("cell_critical_v", 3.3))
            sev = Severity.CRITICAL if vmin < crit_v else Severity.WARNING if vmin < warn_v else None
            if sev is not None:
                thr = crit_v if sev is Severity.CRITICAL else warn_v
                iv = runs(cell.to_numpy() < warn_v, t, 0.0)
                out.append(
                    self.finding(
                        "BAT_LOW_CELL",
                        sev,
                        "Hücre voltajı düşük",
                        f"{cells}S batarya için yük altında hücre başı minimum voltaj {vmin:.2f} V "
                        f"(paket {vmin * cells:.2f} V); sınır {thr:.2f} V. Düşük voltaj aralıkları: "
                        f"{fmt_intervals(iv)}.{fs_text}",
                        "Bataryayı daha erken değiştirin/şarj edin; uçuş süresini kısaltın. Batarya failsafe "
                        "eşiklerini (ArduPilot: BATT_LOW_VOLT, BATT_CRT_VOLT, BATT_FS_LOW_ACT; PX4: "
                        "BAT_LOW_THR, COM_LOW_BAT_ACT) kontrol edin. Hücreler arası dengesizlik için "
                        "bataryayı denge şarjında ölçün.",
                        t_start=iv[0][0] if iv else None,
                        t_end=iv[-1][1] if iv else None,
                        metrics={"min_cell_v": vmin, "cells": cells, "min_pack_v": vmin * cells},
                        plot_hint=["battery"],
                    )
                )

        # ---------------------------------------------------------------- akım sensörü
        has_current = "current" in bat and bat["current"].dropna().abs().max() > float(
            c.get("current_zero_eps_a", 0.05)
        )
        if "current" in bat_all and not has_current:
            out.append(
                self.finding(
                    "BAT_NO_CURRENT",
                    Severity.INFO,
                    "Akım ölçümü yok",
                    "Uçuş boyunca akım değeri sıfır: akım sensörü bağlı değil veya kalibre edilmemiş. "
                    "Tüketim (mAh), kalan süre tahmini ve pusula-akım parazit analizi yapılamıyor.",
                    "Güç modülünün akım çıkışını bağlayın ve kalibre edin (ArduPilot: BATT_MONITOR=4, "
                    "BATT_AMP_PERVLT; PX4: BAT1_A_PER_V).",
                    plot_hint=["battery"],
                )
            )

        # ---------------------------------------------------------------- voltaj çökmesi (sag)
        if has_current and cells and len(bat) > int(c.get("min_samples", 10)):
            cur = bat["current"].astype(float).to_numpy()
            v = volt.to_numpy()
            win = max(1, round(float(c.get("sag_window_s", 1.0)) * max(1.0, _rate(bat))))
            dv = v[win:] - v[:-win]
            di = cur[win:] - cur[:-win]
            ok = np.isfinite(dv) & np.isfinite(di)
            if ok.sum() > 10 and np.var(di[ok]) > 0.5:
                r_pack = float(-np.cov(dv[ok], di[ok])[0, 1] / np.var(di[ok]))
                i_max = float(np.nanpercentile(cur, 99))
                i_min = float(np.nanpercentile(cur, 5))
                sag_cell = max(0.0, r_pack) * (i_max - min(i_min, 2.0)) / cells
                if sag_cell > float(c.get("sag_drop_v_per_cell", 0.25)):
                    out.append(
                        self.finding(
                            "BAT_SAG",
                            Severity.WARNING,
                            "Gaz artışında belirgin voltaj çökmesi (yüksek iç direnç)",
                            f"Akım-voltaj ilişkisinden tahmini paket iç direnci {r_pack * 1000:.0f} mΩ "
                            f"(hücre başı {r_pack / cells * 1000:.1f} mΩ). {i_max:.0f} A'de hücre başı "
                            f"≈{sag_cell:.2f} V düşüş. Yaşlı/hasarlı batarya veya yetersiz C değeri belirtisi.",
                            "Bataryanın iç direncini şarj cihazıyla ölçün; şişmiş veya yaşlı hücreleri değiştirin; "
                            "daha yüksek C değerli batarya ve kalın/kısa güç kabloları kullanın.",
                            metrics={
                                "r_pack_mohm": r_pack * 1000,
                                "sag_v_per_cell": sag_cell,
                                "i_max_a": i_max,
                            },
                            plot_hint=["battery"],
                        )
                    )

        # ---------------------------------------------------------------- tüketim
        if has_current and "consumed_mah" in bat_all:
            cons = bat_all["consumed_mah"].astype(float).dropna()
            air = bat.index
            if len(cons) > 2 and len(air) > 2:
                used = float(cons.max() - cons.min())
                air_iv = runs(np.ones(len(air), dtype=bool), air.to_numpy(dtype=float))
                dur_min = max(total_duration(air_iv) / 60.0, 1e-6)
                c_air = cons[(cons.index >= air[0]) & (cons.index <= air[-1])]
                rate = float((c_air.max() - c_air.min()) / dur_min) if len(c_air) > 1 else 0.0
                capacity = log.params.get("BATT_CAPACITY") or log.params.get("BAT1_CAPACITY") or 0.0
                metrics: dict[str, Any] = {"consumed_mah": used, "mah_per_min": rate}
                desc = f"Toplam tüketim {used:.0f} mAh; havada ortalama {rate:.0f} mAh/dk."
                if capacity and capacity > 0 and rate > 0:
                    usable = 0.8 * capacity
                    remaining = max(0.0, usable - used)
                    metrics.update(
                        {
                            "capacity_mah": capacity,
                            "remaining_min": remaining / rate,
                            "endurance_min": usable / rate,
                        }
                    )
                    desc += (
                        f" Kapasite {capacity:.0f} mAh (%80 kullanılabilir varsayımıyla) toplam uçuş süresi "
                        f"≈{usable / rate:.1f} dk; inişte kalan ≈{remaining / rate:.1f} dk."
                    )
                out.append(
                    self.finding(
                        "BAT_CONSUMPTION",
                        Severity.INFO,
                        "Batarya tüketimi ve dayanıklılık tahmini",
                        desc,
                        "Görev planlamasında bu tüketim hızını ve %20 yedek kapasiteyi esas alın.",
                        metrics=metrics,
                        plot_hint=["battery"],
                    )
                )

        # ---------------------------------------------------------------- sıcaklık
        if "temp" in bat and bat["temp"].dropna().nunique() > 1:
            tmax = float(bat["temp"].max())
            if tmax > float(c.get("temp_warn_c", 60.0)):
                out.append(
                    self.finding(
                        "BAT_HOT",
                        Severity.WARNING,
                        "Batarya sıcaklığı yüksek",
                        f"Batarya sıcaklığı {tmax:.0f} °C'ye ulaştı.",
                        "Aşırı akım çekimini azaltın, bataryanın hava almasını sağlayın; LiPo için 60 °C üstü "
                        "hücre ömrünü ciddi kısaltır.",
                        metrics={"max_temp_c": tmax},
                        plot_hint=["battery"],
                    )
                )
        return out


def _rate(df: Any) -> float:
    t = df.index.to_numpy(dtype=float)
    if len(t) < 3:
        return 1.0
    dt = float(np.median(np.diff(t)))
    return 1.0 / dt if dt > 0 else 1.0
