"""Batarya analizi: hücre voltajı, voltaj çökmesi (sag), tüketim, sensör durumu."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import (
    airborne_intervals,
    airborne_part,
    fmt_intervals,
    fmt_time,
    in_intervals,
    runs,
    sample_rate,
    total_duration,
)
from fla.models import Finding, FlightLog, Severity

# ArduPilot'un BATT_LOW_VOLT varsayılanı: ayarlanmamış araçta hücre sayısını göstermez
DEFAULT_LOW_VOLT = 10.5


def cells_from_params(params: dict[str, float], volts: float | None, full: float) -> int | None:
    """Araç parametrelerinin gösterdiği hücre sayısı: PX4 hücre sayısı > failsafe voltajı.

    Ölçülen paket voltajıyla bağdaşmayan sayı (yanlış girilmiş ``BAT1_N_CELLS`` gibi) kullanılmaz.
    """
    counts = [params.get("BAT1_N_CELLS") or params.get("BAT_N_CELLS") or 0]
    for p, per in (("BATT_LOW_VOLT", 3.5), ("BATT_CRT_VOLT", 3.3)):
        limit = params.get(p) or 0
        counts.append(round(limit / per) if limit > 2.5 and abs(limit - DEFAULT_LOW_VOLT) > 0.01 else 0)
    return next(
        (int(n) for n in counts if 1 <= n <= 16 and (volts is None or volts / n <= full + 0.25)), None
    )


def cells_from_voltage(volts: float, full: float) -> int | None:
    """Paket voltajını açıklayan en küçük hücre sayısı (batarya doluya yakın sayılır)."""
    n = max(1, math.ceil(volts / (full + 0.05)))
    return n if volts / n >= 3.0 else None


def estimate_cells(log: FlightLog, cfg: dict[str, Any]) -> int | None:
    """Hücre sayısını tahmin eder: yapılandırma > araç parametreleri > başlangıç voltajı."""
    c = cfg.get("battery", {})
    if c.get("cells"):
        return int(c["cells"])
    full = float(c.get("cell_full_v", 4.2))
    v0 = None
    if log.battery is not None and "voltage" in log.battery:
        v = log.battery["voltage"].astype(float)
        v = v[v > 1.0]
        if len(v):
            v0 = float(v.iloc[: max(3, len(v) // 50)].median())
    n = cells_from_params(log.params, v0, full)
    if n is None and v0 is not None:
        n = cells_from_voltage(v0, full)
        if n is None and log.params.get("BATT_LOW_VOLT") and v0 / 3 <= full:
            n = 3  # voltaj hiçbir sağlıklı pakete uymuyor; varsayılan sınırın yazıldığı 3S derin deşarj olmuş
    return n


def voltage_is_noise(volt: pd.Series, cfg: dict[str, Any]) -> bool:
    """Voltaj girişi boşta mı? Bağlı olmayan giriş her örnekte rastgele bir değer okur.

    Gerçek uçuşlarda ardışık iki örnek arasındaki fark, voltajın medyan %3'ünü geçmez; boştaki girişte %19-24'tür.
    """
    v = volt.dropna().to_numpy(dtype=float)
    if len(v) < 10 or np.median(v) <= 0:
        return False
    limit = float(cfg.get("battery", {}).get("voltage_noise_max", 0.08))
    return float(np.median(np.abs(np.diff(v)))) / float(np.median(v)) > limit


def voltage_is_impossible(volt: pd.Series, cells: int | None, cfg: dict[str, Any]) -> bool:
    """Tipik voltaj, uçan bir aracı besleyemeyecek kadar düşük mü? Hücre sayısı bilinmiyorsa 1S sayılır."""
    limit = float(cfg.get("battery", {}).get("cell_impossible_v", 2.0))
    return float(volt.median()) / (cells or 1) < limit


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
        volt = bat["voltage"].astype(float)
        if voltage_is_noise(volt, cfg):
            return [
                self.finding(
                    "BAT_SENSOR_NOISE",
                    Severity.WARNING,
                    "Batarya voltajı ölçülemiyor (giriş boşta)",
                    f"Voltaj değeri örnekten örneğe rastgele değişiyor ({volt.min():.1f}–{volt.max():.1f} V arası). "
                    "Bu bir bataryadan gelemez: güç modülü bağlı değil veya otopilot yanlış girişi okuyor. Hücre "
                    "voltajı, iç direnç ve tüketim bu verilerle değerlendirilmedi.",
                    "Güç modülünün kablosunu ve ayarını (ArduPilot: BATT_MONITOR, BATT_VOLT_PIN; PX4: BAT1_SOURCE, "
                    "BAT1_V_CHANNEL) kontrol edin. Batarya ölçülmeden uçulursa batarya failsafe'i de çalışmaz.",
                    metrics={"voltage_min": float(volt.min()), "voltage_max": float(volt.max())},
                    plot_hint=["battery"],
                )
            ]
        cells = estimate_cells(log, cfg)
        air_iv = airborne_intervals(log, cfg)
        if voltage_is_impossible(volt, cells, cfg):
            if not air_iv:  # masada, USB'den beslenen kart
                return []
            typical = float(volt.median())
            return [
                self.finding(
                    "BAT_VOLTAGE_INVALID",
                    Severity.INFO,
                    "Batarya voltajı ölçülmüyor",
                    f"Uçuş boyunca paket voltajı {typical:.2f} V okunuyor; bu voltajla uçulamaz. Voltaj girişi "
                    "bağlı değil veya kalibre edilmemiş. Batarya bu verilerle değerlendirilmedi.",
                    "Güç modülünün kablosunu ve voltaj çarpanını (ArduPilot: BATT_VOLT_MULT; PX4: BAT1_V_DIV) "
                    "kontrol edin. Batarya ölçülmeden uçulursa batarya failsafe'i de çalışmaz.",
                    metrics={"median_pack_v": typical, "cells": cells},
                    plot_hint=["battery"],
                )
            ]
        sm = volt.rolling(5, center=True, min_periods=1).median()
        t = sm.index.to_numpy(dtype=float)

        failsafes = [
            e
            for e in log.events
            if not e.get("advisory")
            and (
                (e.get("subsys_name") == "FAILSAFE_BATT" and not e.get("resolved"))
                or e.get("reason") == 4
                or ("battery" in str(e.get("text", "")).lower() and e.get("type") == "failsafe")
            )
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
        # Bağlı olmayan akım girişi gürültü üretir (gerçek loglarda < 0.1 A): tek tek tepeler ölçüm sayılmaz.
        # Hiç havalanmamış logda motorlar akım çekmez; akım ve tüketim hakkında sonuç çıkarılmaz.
        flown = bool(air_iv) and "current" in bat
        measured = flown and bool(bat["current"].notna().any())
        has_current = measured and float(bat["current"].abs().quantile(0.95)) > float(
            c.get("current_zero_eps_a", 0.5)
        )
        if flown and not has_current:
            out.append(
                self.finding(
                    "BAT_NO_CURRENT",
                    Severity.INFO,
                    "Akım ölçümü yok",
                    (
                        "Uçuş boyunca akım değeri sıfır: akım sensörü bağlı değil veya kalibre edilmemiş. "
                        if measured
                        else "Otopilot akımı ölçmüyor, yalnızca voltaj kaydediliyor. "
                    )
                    + "Tüketim (mAh) ve kalan süre tahmini yapılamıyor.",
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
            if len(cons) > 2:
                used = float(cons.max() - cons.min())
                drained = float(cons.max())  # otopilot açılışından beri: log başlamadan harcanan da dahil
                in_air = [cons[in_intervals(cons.index, [iv])] for iv in air_iv]
                air_s = total_duration(air_iv)
                dur_min = max(air_s / 60.0, 1e-6)
                rate = sum(float(x.iloc[-1] - x.iloc[0]) for x in in_air if len(x) > 1) / dur_min
                capacity = log.params.get("BATT_CAPACITY") or log.params.get("BAT1_CAPACITY") or 0.0
                metrics: dict[str, Any] = {"consumed_mah": used, "mah_per_min": rate}
                desc = f"Toplam tüketim {used:.0f} mAh; havada ortalama {rate:.0f} mAh/dk."
                # birkaç saniyelik sıçramanın tüketimi uçuş süresi tahminine temel olamaz
                if capacity > 0 and rate > 0 and air_s >= float(c.get("endurance_min_flight_s", 30.0)):
                    usable = 0.8 * capacity
                    remaining = max(0.0, usable - drained)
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
