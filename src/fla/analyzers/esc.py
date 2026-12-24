"""ESC telemetrisi analizi (DShot/BLHeli/KISS telemetrisi: ArduPilot ``ESC`` mesajı).

ESC telemetrisi motor sorunlarını PWM komutundan daha doğrudan gösterir:
  - ESC sıcaklığı (aşırı ısınma → yetersiz soğutma, ağır yük, arızalı motor)
  - hover'da motorlar arası RPM farkı (hasarlı/yanlış pervane, sürtünen yatak)
  - havadayken RPM'in sıfıra düşmesi (desync, motor durması veya telemetri kesintisi)
  - telemetri hata oranı (kablo/parazit sorunu)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_mask, fmt_intervals, hover_mask, runs, single_outlier
from fla.models import Finding, FlightLog, Severity


class EscAnalyzer(BaseAnalyzer):
    name = "esc"
    title_tr = "ESC telemetrisi"
    required = ["esc"]
    order = 35

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "esc")
        esc = log.esc
        assert esc is not None
        air = airborne_mask(log, esc.index, cfg)
        if not air.any():
            return []
        out: list[Finding] = []
        groups = {int(k): g for k, g in esc.groupby("inst", sort=True)}
        out += self._temperature(groups, log, cfg, c)
        if log.vehicle_type in ("copter", "unknown"):  # hover karşılaştırması multikopter için
            out += self._rpm_imbalance(esc, log, cfg, c)
        out += self._rpm_dropout(groups, log, cfg, c)
        out += self._errors(esc[air], c)
        return out

    # ------------------------------------------------------------------ sıcaklık
    def _temperature(
        self, groups: dict[int, pd.DataFrame], log: FlightLog, cfg: dict[str, Any], c: dict[str, Any]
    ) -> list[Finding]:
        warn, crit = float(c.get("temp_warn_c", 85.0)), float(c.get("temp_critical_c", 105.0))
        min_s = float(c.get("temp_min_duration_s", 2.0))
        worst: tuple[float, int, list[tuple[float, float]]] | None = None
        hot: dict[int, float] = {}
        for k, g in groups.items():
            if "temp" not in g or g["temp"].dropna().empty:
                continue
            temp = g["temp"].astype(float).rolling(5, center=True, min_periods=1).median()
            t = temp.index.to_numpy(dtype=float)
            iv = runs((temp > warn).to_numpy(), t, min_s)
            if iv:
                tmax = float(temp.max())
                hot[k] = tmax
                if worst is None or tmax > worst[0]:
                    worst = (tmax, k, iv)
        if worst is None:
            return []
        tmax, k, iv = worst
        others = [f"ESC{i + 1}: {v:.0f} °C" for i, v in sorted(hot.items()) if i != k]
        all_max = {
            i: float(g["temp"].max()) for i, g in groups.items() if "temp" in g and g["temp"].notna().any()
        }
        median_others = (
            float(np.median([v for i, v in all_max.items() if i != k])) if len(all_max) > 1 else None
        )
        single = median_others is not None and tmax - median_others > 20
        desc = (
            f"ESC{k + 1} sıcaklığı {tmax:.0f} °C'ye çıktı (uyarı sınırı {warn:.0f} °C, kritik {crit:.0f} °C). "
            f"Aralıklar: {fmt_intervals(iv)}."
        )
        if others:
            desc += " Diğer sıcak ESC'ler: " + ", ".join(others) + "."
        if single:
            desc += f" Diğer ESC'lerin en yüksek sıcaklıklarının medyanı {median_others:.0f} °C; sorun bu ESC/motora özgü."
        rec = (
            "Tek bir ESC'nin belirgin sıcak olması o motorun zorlandığını (sürtünen yatak, hasarlı veya büyük pervane, "
            "kısmi kısa devre) ya da ESC'nin soğutmasının yetersiz olduğunu gösterir: motoru elle çevirip sürtünme "
            "kontrol edin, pervaneyi değiştirin, ESC'nin hava akışını ve lehimlerini kontrol edin."
            if single
            else "Tüm ESC'ler sıcaksa araç ağır veya pervaneler motor/ESC için fazla büyük olabilir; ESC akım değerini, "
            "pervane boyutunu ve hava akışını gözden geçirin. Uzun hover'larda ESC termal korumaya girip motoru "
            "yavaşlatabilir."
        )
        return [
            self.finding(
                "ESC_TEMP_HIGH", Severity.CRITICAL if tmax >= crit else Severity.WARNING,
                f"ESC{k + 1} aşırı ısınıyor", desc, rec,
                t_start=iv[0][0], t_end=iv[-1][1],
                metrics={"esc": k + 1, "temp_max_c": tmax, "others_median_c": median_others},
                plot_hint=["esc"],
            )
        ]  # fmt: skip

    # ------------------------------------------------------------------ RPM dengesizliği
    def _rpm_imbalance(
        self, esc: pd.DataFrame, log: FlightLog, cfg: dict[str, Any], c: dict[str, Any]
    ) -> list[Finding]:
        if "rpm" not in esc:
            return []
        hov = hover_mask(log, esc.index, cfg)
        h = esc[hov & (esc["rpm"] > 0)]
        if h.empty:
            return []
        # ortanca: kısa bir bozulma (rüzgâr, zemin teması) bir motorun değerini kaydırmasın
        typical = h.groupby("inst")["rpm"].median()
        typical = typical[h.groupby("inst")["rpm"].size() >= 10]
        if len(typical) < 3:
            return []
        # Yük bir tarafa kayınca motorlar ikişer ikişer ayrılır; bu ESC/pervane sorunu değildir (MOT_COG_OFFSET)
        out_of_line = single_outlier(typical, low=True)
        if out_of_line is None:
            return []
        k = int(out_of_line)
        ref = float(typical.median())
        d = (float(typical.loc[k]) - ref) / ref
        warn, crit = float(c.get("rpm_imbalance_warn", 0.08)), float(c.get("rpm_imbalance_critical", 0.15))
        if abs(d) < warn:
            return []
        table = ", ".join(f"ESC{int(i) + 1}: {v:.0f}" for i, v in typical.items())
        direction = "yüksek" if d > 0 else "düşük"
        return [
            self.finding(
                "ESC_RPM_IMBALANCE", Severity.CRITICAL if abs(d) >= crit else Severity.WARNING,
                f"Hover'da ESC{k + 1} RPM'i diğerlerinden %{abs(d) * 100:.0f} {direction}",
                f"Hover sırasında tipik (ortanca) RPM'ler: {table}. ESC{k + 1} motorların ortancasından ({ref:.0f}) "
                f"%{d * 100:+.0f} sapıyor. Aynı itkiyi üretmek için bir motorun belirgin farklı hızda dönmesi "
                "o motor/pervane çiftinde verim farkı olduğunu gösterir.",
                "Yüksek RPM: pervane hasarlı, kırık uçlu veya yanlış (küçük/düşük adımlı) olabilir. Düşük RPM: pervane "
                "büyük/yüksek adımlı veya motor zorlanıyor (yatak, sargı). Pervaneleri aynı model ve yönle "
                "değiştirip tekrar ölçün; motorların KV değerlerinin aynı olduğundan emin olun.",
                metrics={"esc": k + 1, "deviation": d, "rpm_medians": {int(i) + 1: float(v) for i, v in typical.items()}},
                plot_hint=["esc"],
            )
        ]  # fmt: skip

    @staticmethod
    def _wanted_to_spin(log: FlightLog, esc: int, a: float, b: float, c: dict[str, Any]) -> bool | None:
        """Otopilot o anda motorun dönmesini mi istiyordu? (hızlı alçalmada en düşük devir istenir)

        ESC'nin karşılığı olan bir motor çıkışı yoksa ``None``.
        """
        col = f"m{esc + 1}"
        if log.motors is None or col not in log.motors:
            return None
        low, high = log.motor_pwm_range
        out = log.motors[col][(log.motors.index >= a - 0.2) & (log.motors.index <= b)]
        if out.empty:
            return None
        return bool(out.median() >= low + float(c.get("dropout_min_output", 0.2)) * (high - low))

    # ------------------------------------------------------------------ RPM kaybı
    def _rpm_dropout(
        self, groups: dict[int, pd.DataFrame], log: FlightLog, cfg: dict[str, Any], c: dict[str, Any]
    ) -> list[Finding]:
        min_s = float(c.get("dropout_min_s", 0.3))
        events: list[tuple[int, float, float]] = []
        spinning = {k: g for k, g in groups.items() if "rpm" in g and (g["rpm"] > 0).any()}
        if len(spinning) < 2:
            return []
        for k, g in groups.items():
            if "rpm" not in g:
                continue
            t = g.index.to_numpy(dtype=float)
            air = airborne_mask(log, g.index, cfg)
            zero = air & (g["rpm"].to_numpy(dtype=float) <= 1.0)
            for a, b in runs(zero, t, min_s):
                # diğer motorlar o anda dönüyor mu? (iniş/disarm değil, tek motora özgü)
                others_spin = all(
                    (o["rpm"][(o.index >= a) & (o.index <= b)] > 0).mean() > 0.8
                    for j, o in spinning.items()
                    if j != k and ((o.index >= a) & (o.index <= b)).any()
                )
                wanted = self._wanted_to_spin(log, k, a, b, c)
                # Hiç devir bildirmeyen ESC boş bir kanal da olabilir: yalnızca motoruna komut veriliyorsa sayılır
                if others_spin and (wanted or (wanted is None and k in spinning)):
                    events.append((k, a, b))
        if not events:
            return []
        motors = sorted({k + 1 for k, _, _ in events})
        iv = [(a, b) for _, a, b in events]
        total = sum(b - a for a, b in iv)
        if any(k in spinning for k, _, _ in events):
            title = "Havadayken motor RPM'i sıfıra düştü (desync / motor durması)"
            cause = "Bu bir ESC senkron kaybı (desync), anlık motor durması"
        else:
            title = "Motor uçuşta hiç dönmedi (0 RPM)"
            cause = "Çıkışına komut verildiği hâlde log boyunca devir bildirmedi: motor veya ESC arızası"
        return [
            self.finding(
                "ESC_RPM_DROPOUT", Severity.CRITICAL,
                title,
                f"ESC{', ESC'.join(map(str, motors))} havadayken diğer motorlar dönerken 0 RPM bildirdi: "
                f"{fmt_intervals(iv)} (toplam {total:.1f} sn). {cause} veya ESC telemetri kablosunda kesinti olabilir.",
                "Aynı anlarda tutum bozulması/irtifa kaybı varsa gerçek motor durmasıdır: ESC firmware'ini güncelleyin, "
                "BLHeli'de 'timing' ve 'demag compensation' ayarlarını yükseltin, motor-ESC kablolarını ve lehimleri "
                "kontrol edin. Tutum etkilenmediyse telemetri kablosunu/DShot sinyal hattını kontrol edin.",
                t_start=iv[0][0], t_end=iv[-1][1],
                metrics={"motors": motors, "total_s": total, "events": len(iv)},
                plot_hint=["esc", "attitude"],
            )
        ]  # fmt: skip

    # ------------------------------------------------------------------ hata oranı
    def _errors(self, air: pd.DataFrame, c: dict[str, Any]) -> list[Finding]:
        if "err" not in air or air["err"].dropna().empty:
            return []
        warn = float(c.get("err_warn_pct", 10.0))
        rates = air.groupby("inst")["err"].median()
        bad = rates[rates > warn]
        if bad.empty:
            return []
        txt = ", ".join(f"ESC{int(i) + 1}: %{v:.0f}" for i, v in bad.items())
        return [
            self.finding(
                "ESC_TELEM_ERRORS", Severity.WARNING,
                "ESC telemetri hata oranı yüksek",
                f"Uçuş boyunca medyan telemetri hata oranı: {txt} (sınır %{warn:.0f}). Yüksek hata oranı RPM ve "
                "sıcaklık verisinin güvenilmez olmasına, RPM tabanlı notch filtrenin yanlış çalışmasına yol açar.",
                "Telemetri kablosunu, ortak toprak bağlantısını ve sinyal kablolarının güç kablolarından uzaklığını "
                "kontrol edin; SERVO_BLH_* / SERIALn ayarlarını doğrulayın.",
                metrics={"err_median_pct": {int(i) + 1: float(v) for i, v in bad.items()}},
                plot_hint=["esc"],
            )
        ]  # fmt: skip
