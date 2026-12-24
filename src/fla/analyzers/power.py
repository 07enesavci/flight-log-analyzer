"""Güç analizi: kart besleme voltajı (Vcc), dalgalanma, brownout şüphesi, güç bayrakları."""

from __future__ import annotations

from typing import Any

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.util import airborne_part, altitude_series, fmt_intervals, runs
from fla.models import Finding, FlightLog, Severity

VCC_NOT_MEASURED_V = 3.0  # kart bu voltajda çalışıp log yazamaz: değer gerçek bir ölçüm değildir

POWR_FLAGS = {8: "çevre birimi aşırı akım", 16: "yüksek güç çıkışı aşırı akım"}


class PowerAnalyzer(BaseAnalyzer):
    name = "power"
    title_tr = "Güç (kart besleme)"
    required = ["power"]
    order = 80

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "power")
        pw = log.power
        assert pw is not None
        if "vcc" not in pw or pw["vcc"].dropna().empty or pw["vcc"].median() < VCC_NOT_MEASURED_V:
            return []
        out: list[Finding] = []
        vcc_all = pw["vcc"].astype(float)
        air = airborne_part(pw, log, cfg)
        assert air is not None
        vcc = air["vcc"].astype(float)
        sm = vcc.rolling(5, center=True, min_periods=1).median()
        t = sm.index.to_numpy(dtype=float)
        vmin, vmax = float(c.get("vcc_min", 4.8)), float(c.get("vcc_max", 5.5))
        bad = (sm < vmin) | (sm > vmax)
        iv = runs(bad.to_numpy(), t, 0.3)
        if iv:
            out.append(
                self.finding(
                    "PWR_VCC_RANGE",
                    Severity.WARNING,
                    "Kart besleme voltajı (Vcc) aralık dışında",
                    f"Vcc min {sm.min():.2f} V, maks {sm.max():.2f} V (güvenli aralık {vmin}–{vmax} V). "
                    f"Aralıklar: {fmt_intervals(iv)}. Düşük Vcc sensör hatalarına ve kartın yeniden "
                    f"başlamasına (brownout) yol açabilir.",
                    "Güç modülünü/BEC'i kontrol edin; servo ve çevre birimlerini ayrı bir BEC'ten besleyin; "
                    "konnektör ve kablo kesitlerini kontrol edin.",
                    t_start=iv[0][0],
                    t_end=iv[-1][1],
                    metrics={"vcc_min": float(sm.min()), "vcc_max": float(sm.max())},
                    plot_hint=["power"],
                )
            )
        # dalgalanma: tek örneklik okuma hatalarını dışarıda bırakan tepeden tepeye oynama
        ripple = float(vcc.quantile(0.995) - vcc.quantile(0.005))
        limit = float(c.get("vcc_ripple_warn_v", 0.3))
        if ripple > limit:
            out.append(
                self.finding(
                    "PWR_VCC_UNSTABLE",
                    Severity.WARNING,
                    "Vcc dalgalı (güç modülü / BEC sorunu)",
                    f"Vcc uçuş boyunca tepeden tepeye {ripple:.2f} V oynadı (sınır {limit:.2f} V; 0.10–0.15 V "
                    f"olağandır). Kararsız besleme, zayıf BEC, gevşek konnektör veya yüksek akım çeken çevre "
                    f"birimlerine işaret eder.",
                    "Güç modülünü değiştirin veya kaliteli bir BEC kullanın; kartın beslemesine kondansatör "
                    "ekleyin; servo/kamera gibi yükleri ayrı hattan besleyin.",
                    metrics={"vcc_ripple_v": ripple},
                    plot_hint=["power"],
                )
            )
        # brownout: log aniden bitiyor + son saniyelerde Vcc düşüşü + havada
        window = float(c.get("brownout_window_s", 3.0))
        t_end = float(vcc_all.index[-1])
        tail = vcc_all[vcc_all.index >= t_end - window]
        head = vcc_all[(vcc_all.index < t_end - window) & (vcc_all.index >= t_end - window - 20)]
        alt = altitude_series(log)
        alt_end = float(alt.iloc[-5:].median()) if alt is not None and len(alt) > 5 else 0.0
        disarmed_end = any(e.get("type") == "disarm" for e in log.events if e["t"] > t_end - 30)
        if len(tail) > 2 and len(head) > 2 and not disarmed_end:
            drop = float(head.median() - tail.min())
            if (tail.min() < float(c.get("brownout_vcc", 4.6)) or drop > 0.3) and alt_end > 2.0:
                out.append(
                    self.finding(
                        "PWR_BROWNOUT",
                        Severity.CRITICAL,
                        "Güç kesintisi (brownout) şüphesi",
                        f"Log araç havadayken (irtifa ≈{alt_end:.0f} m) aniden bitiyor ve son {window:.0f} sn'de "
                        f"Vcc {head.median():.2f} V'tan {tail.min():.2f} V'a düştü. Uçuş kontrol kartının "
                        f"beslemesi kesilmiş olabilir.",
                        "Kartın güç zincirini (güç modülü, BEC, konnektörler, batarya fişi) ayrıntılı kontrol "
                        "edin; yedek besleme (ikinci güç modülü veya servo rayından yedek) ekleyin.",
                        t_start=t_end - window,
                        t_end=t_end,
                        metrics={"vcc_end": float(tail.min()), "vcc_drop": drop, "alt_at_end": alt_end},
                        plot_hint=["power"],
                    )
                )
        # bayraklar
        if "flags" in pw:
            flags = pw["flags"].fillna(0).astype(int)
            hits = [txt for bit, txt in POWR_FLAGS.items() if (flags & bit).any()]
            if hits:
                out.append(
                    self.finding(
                        "PWR_OVERCURRENT",
                        Severity.WARNING,
                        "Kart güç çıkışında aşırı akım bayrağı",
                        "POWR bayrakları: " + ", ".join(hits) + ".",
                        "Karta bağlı çevre birimlerinin (telemetri, GPS, kamera) çektiği akımı azaltın.",
                        plot_hint=["power"],
                    )
                )
            if (
                (flags & 4).any()
                and air is not None
                and "flags" in air
                and (air["flags"].fillna(0).astype(int) & 4).any()
            ):
                out.append(
                    self.finding(
                        "PWR_USB_IN_FLIGHT",
                        Severity.INFO,
                        "Uçuşta USB bağlı görünüyor",
                        "POWR bayraklarında USB bağlantısı uçuş sırasında aktif.",
                        "USB kablosunu uçuştan önce çıkarın; USB beslemesi Vcc ölçümünü yanıltabilir.",
                    )
                )
        return out
