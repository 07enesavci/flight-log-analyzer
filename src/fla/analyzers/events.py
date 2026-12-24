"""Olay analizi: failsafe, crash, hatalar, önemli mesajlar, beklenmedik log sonu."""

from __future__ import annotations

import re
from typing import Any

from fla.analyzers.base import BaseAnalyzer
from fla.analyzers.sensors import faults_in_flight
from fla.analyzers.util import airborne_intervals, altitude_series, fmt_time, throttle_series
from fla.models import Finding, FlightLog, Severity

NOTABLE = [
    (re.compile(r"thrust loss", re.I), "İtki kaybı uyarısı"),
    (re.compile(r"vibration compensation", re.I), "Titreşim telafisi devreye girdi"),
    (re.compile(r"yaw imbalance", re.I), "Yaw dengesizliği uyarısı"),
    (re.compile(r"ekf.*(variance|failsafe|lane|yaw reset)", re.I), "EKF uyarısı"),
    (re.compile(r"(gps|compass).*(glitch|error|bad)", re.I), "GPS/pusula uyarısı"),
    (re.compile(r"failsafe", re.I), "Failsafe mesajı"),
    (re.compile(r"crash", re.I), "Çarpma mesajı"),
    (re.compile(r"battery.*(low|critical)", re.I), "Batarya uyarısı"),
    (re.compile(r"(error|fail|unhealthy)", re.I), "Hata mesajı"),
]


# PX4'ün "hata" seviyesinde yazdığı, aracın sağlığını göstermeyen yazılım kayıtları: parametre, telemetri ve log
# modülleri, reddedilen görev planı, acil durdurma anahtarının kapatılması
PX4_SOFTWARE = re.compile(
    r"^\[(parameters|param|mavlink|logger|\w*dds_client|micrortps_client)\]"
    r"|^\[navigator\] mission (check|update) failed|kill.?switch (off|disengaged)",
    re.I,
)
# Hata kayıtlarının üç grubu: (önem, başlık, açıklama eki, öneri)
ERROR_KINDS = {
    "flight": (
        Severity.WARNING,
        "Otopilot hata kaydı",
        "",
        "İlgili alt sistemin bulgularına bakın; hata uçuş boyunca düzelmediyse donanımı kontrol edin.",
    ),
    "ground": (
        Severity.INFO,
        "Yerde otopilot hata kaydı",
        "araç yerdeyken ",
        "Her açılışta tekrarlanıyorsa ilgili sensörü veya ayarı kontrol edin.",
    ),
    "software": (
        Severity.INFO,
        "Otopilot yazılım kaydı",
        "araç sağlığıyla ilgisi olmayan (parametre, telemetri, log, görev planı) ",
        "Skoru etkilemez. Telemetri, görev veya ayar sorunu yaşadıysanız kayıtların saatleriyle karşılaştırın.",
    ),
}


ERR_UNHEALTHY = 4  # ArduPilot ERR: birincil pusula veya barometre sağlıksız
SENSOR_OF = {"COMPASS": "mag", "BARO": "baro"}


class EventsAnalyzer(BaseAnalyzer):
    name = "events"
    title_tr = "Olaylar"
    required = []
    order = 90

    def can_run(self, log: FlightLog) -> bool:
        return True

    def analyze(self, log: FlightLog, cfg: dict[str, Any]) -> list[Finding]:
        c = self.section(cfg, "events")
        out: list[Finding] = []

        # ---------------------------------------------------------------- failsafe
        fs_events = [e for e in log.events if e.get("type") == "failsafe"]
        fs_modes = [e for e in log.events if e.get("type") == "mode" and e.get("failsafe")]
        if fs_events or fs_modes:
            lines = [f"{fmt_time(e['t'])} {e.get('text', '')}" for e in fs_events]
            lines += [
                f"{fmt_time(e['t'])} {e.get('mode')} moduna geçiş ({e.get('reason_text')})" for e in fs_modes
            ]
            t0 = min(e["t"] for e in fs_events + fs_modes)
            air = airborne_intervals(log, cfg)
            in_air = [e for e in fs_events + fs_modes if any(a - 1.0 <= e["t"] <= b + 1.0 for a, b in air)]
            advice = all(e.get("advisory") for e in in_air or fs_events + fs_modes)
            if advice:
                sev = Severity.WARNING if in_air else Severity.INFO
                title = f"{'Uçuşta' if in_air else 'Yerde'} batarya uyarısı (failsafe eylemi yok)"
                lead = "Otopilot yalnızca uyardı, aracı döndürmedi veya indirmedi: "
                rec = (
                    "Bataryayı daha erken değiştirin. Batarya azaldığında aracın kendiliğinden dönmesini veya "
                    "inmesini istiyorsanız failsafe eylemini açın (PX4: COM_LOW_BAT_ACT)."
                )
            elif in_air:
                sev, title, lead = (
                    Severity.CRITICAL,
                    "Failsafe tetiklendi",
                    "Uçuş sırasında failsafe olayları: ",
                )
                rec = (
                    "Failsafe nedenini ilgili modül bulgularından (batarya, GPS, EKF, kumanda) inceleyin. "
                    "Failsafe eylemlerinin (RTL/LAND) beklendiği gibi çalıştığını doğrulayın."
                )
            else:
                sev, title = Severity.WARNING, "Failsafe yerde tetiklendi (kalkıştan önce / inişten sonra)"
                lead = "Araç yerdeyken failsafe olayları: "
                rec = (
                    "Yerde tetiklenen failsafe uçuşu doğrudan etkilememiştir, ancak nedeni giderilmeden kalkış "
                    "yapılmamalıdır: batarya failsafe'i için bataryanın dolu olduğunu ve BATT_LOW_VOLT / "
                    "BATT_ARM_VOLT eşiklerinin hücre sayısına uygun olduğunu kontrol edin."
                )
            out.append(
                self.finding(
                    "EVT_FAILSAFE",
                    sev,
                    title,
                    lead + "; ".join(lines[:6]) + ".",
                    rec,
                    t_start=t0,
                    context_s=float(c.get("pre_crash_window_s", 10.0)) / 2,
                    metrics={"failsafe_count": len(fs_events) + len(fs_modes)},
                    plot_hint=["overview"],
                )
            )

        # ---------------------------------------------------------------- crash
        crashes = [e for e in log.events if e.get("type") == "crash"]
        if crashes:
            tc = float(crashes[0]["t"])
            win = float(c.get("pre_crash_window_s", 10.0))
            out.append(
                self.finding(
                    "EVT_CRASH",
                    Severity.CRITICAL,
                    "Çarpma (crash) algılandı",
                    f"{fmt_time(tc)} anında: {crashes[0].get('text', 'crash')}. Öncesindeki {win:.0f} saniye tüm "
                    f"grafiklerde vurgulandı; kök neden genellikle bu aralıkta motor/batarya/titreşim/GPS "
                    f"verilerinde görülür.",
                    "Pervane, motor ve ESC'leri fiziksel olarak kontrol edin. Çarpma öncesi aralıkta motor "
                    "doyumu, ani voltaj düşüşü veya tutum sıçraması olup olmadığına bakın.",
                    t_start=tc,
                    context_s=win,
                    metrics={"crash_t": tc},
                    plot_hint=["attitude", "motors", "battery", "overview"],
                )
            )

        # ---------------------------------------------------------------- diğer hatalar
        errors = [e for e in log.events if e.get("type") == "error" and not e.get("resolved")]
        flights = airborne_intervals(log, cfg)
        by_sub: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for e in errors:
            sub = str(e.get("subsys_name", "?"))
            if sub == "PX4_LOG" and PX4_SOFTWARE.search(str(e.get("text", ""))):
                kind = "software"
            elif flights and not any(a - 1.0 <= e["t"] <= b + 1.0 for a, b in flights):
                # açılışta, kalkıştan önce ve inişten sonra yazılan hatalar uçuşu etkilememiştir
                kind = "ground"
            else:
                kind = "flight"
                if e.get("code") == ERR_UNHEALTHY and faults_in_flight(log, cfg, SENSOR_OF.get(sub, "")):
                    continue  # sensör sağlığı modülünde raporlanır
            by_sub.setdefault((sub, kind), []).append(e)
        for (sub, kind), evs in by_sub.items():
            if sub in ("EKF_PRIMARY",):
                continue  # EKF modülünde raporlanır
            sev, title, where, rec = ERROR_KINDS[kind]
            out.append(
                self.finding(
                    "EVT_ERROR",
                    sev,
                    f"{title}: {evs[0].get('text', sub)}",
                    f"{sub} alt sisteminde {where}{len(evs)} hata kaydı: "
                    + ", ".join(f"{fmt_time(e['t'])} {e.get('text', '')}" for e in evs[:4])
                    + ".",
                    rec,
                    t_start=evs[0]["t"],
                    metrics={"subsys": sub, "count": len(evs)},
                    plot_hint=["overview"],
                )
            )

        # ---------------------------------------------------------------- beklenmedik log sonu
        alt = altitude_series(log)
        thr = throttle_series(log)
        alt_end = float(alt.iloc[-5:].median()) if alt is not None and len(alt) > 5 else None
        thr_end = float(thr.iloc[-5:].median()) if thr is not None and len(thr) > 5 else None
        arm_t = [e["t"] for e in log.events if e.get("type") == "arm"]
        disarm_t = [e["t"] for e in log.events if e.get("type") == "disarm"]
        # son arm'dan sonra disarm yoksa araç log sonunda hâlâ arm'lı (disarm logun son anında da olabilir)
        still_armed = (not disarm_t) if not arm_t else not any(t >= max(arm_t) for t in disarm_t)
        idle_thr = float(c.get("idle_throttle", 0.15))
        airborne_end = (
            alt_end is not None
            and alt_end > float(c.get("unexpected_end_alt_m", 3.0))
            # barometre kayması: gaz boştaysa motorlar dönmüyor, araç yerde
            and (thr_end is None or thr_end > idle_thr)
        ) or (
            alt_end is None
            and thr_end is not None
            and thr_end > float(c.get("unexpected_end_throttle", 0.25))
        )
        truncated = bool(log.meta.get("truncated"))
        if airborne_end and still_armed:
            out.append(
                self.finding(
                    "EVT_LOG_TRUNCATED",
                    Severity.CRITICAL,
                    "Log araç havadayken beklenmedik şekilde bitiyor",
                    f"Log {fmt_time(log.duration_s)} anında araç havadayken"
                    + (f" (irtifa ≈{alt_end:.0f} m)" if alt_end is not None else "")
                    + " ve disarm kaydı olmadan sona eriyor"
                    + (" (dosyanın son mesajı yarım)" if truncated else "")
                    + ". Güç kesintisi (brownout), çarpma veya SD kart sorunu adayıdır.",
                    "Güç bulgularını (Vcc) ve son saniyelerdeki tutum/irtifa verisini inceleyin; SD kartı kontrol "
                    "edin (hızlı, sağlam bir kart kullanın).",
                    t_start=log.duration_s,
                    context_s=10.0,
                    metrics={"alt_at_end": alt_end, "file_truncated": truncated},
                    plot_hint=["overview", "power"],
                )
            )
        elif truncated:
            out.append(
                self.finding(
                    "EVT_FILE_TRUNCATED",
                    Severity.INFO,
                    "Log dosyasının sonu yarım",
                    "Dosyanın son mesajı yarım kalmış; araç yerde olduğu için büyük olasılıkla güç kapatılırken "
                    "log kesildi.",
                    "Gücü kesmeden önce disarm sonrası birkaç saniye bekleyin.",
                )
            )

        # ---------------------------------------------------------------- önemli mesajlar
        notable = []
        for m in log.messages:
            text = str(m.get("text", ""))
            if text.lower().startswith("prearm"):
                continue
            for pat, label in NOTABLE:
                if pat.search(text):
                    notable.append(f"{fmt_time(m['t'])} [{label}] {text}")
                    break
        if notable:
            out.append(
                self.finding(
                    "EVT_NOTABLE_MESSAGES",
                    Severity.INFO,
                    f"Otopilot {len(notable)} önemli mesaj kaydetti",
                    "; ".join(notable[:8]) + (f" (+{len(notable) - 8} mesaj)" if len(notable) > 8 else ""),
                    "Mesajların zaman çizelgesindeki konumunu diğer bulgularla karşılaştırın.",
                    plot_hint=["overview"],
                    metrics={"count": len(notable)},
                )
            )
        thrust = [m for m in log.messages if re.search(r"thrust loss", str(m.get("text", "")), re.I)]
        if thrust:
            out.append(
                self.finding(
                    "EVT_THRUST_LOSS",
                    Severity.WARNING,
                    "Potansiyel itki kaybı",
                    f"Otopilot {fmt_time(thrust[0]['t'])} anında itki kaybı uyarısı verdi: {thrust[0]['text']}.",
                    "Motor doyumu, batarya voltajı ve ağırlığı kontrol edin; arızalı motor/ESC olabilir.",
                    t_start=thrust[0]["t"],
                    plot_hint=["motors"],
                )
            )
        return out
