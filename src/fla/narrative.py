"""LLM gerektirmeyen, şablon tabanlı Türkçe uçuş özeti.

LLM kurulu olmasa da kullanıcı "ne oldu, neden oldu, ne yapmalı" sorularının
cevabını düz Türkçe metin olarak alır. Tüm cümleler bulgulardan ve
metriklerden türetilir; hiçbir sorun uydurulmaz.
"""

from __future__ import annotations

from typing import Any

from fla.analyzers.util import fmt_time
from fla.models import AnalysisResult, Severity


def _dur(s: float | None) -> str:
    if not s:
        return "0 sn"
    m, sec = divmod(round(s), 60)
    return f"{m} dk {sec} sn" if m else f"{sec} sn"


def build_narrative(result: AnalysisResult) -> dict[str, Any]:
    """Bölümlere ayrılmış Türkçe özet döndürür: genel, kritik, öneriler, güvenlik."""
    s = result.summary
    log = result.log
    health = result.health_findings
    crit = [f for f in health if f.severity is Severity.CRITICAL]
    warn = [f for f in health if f.severity is Severity.WARNING]

    parts = [
        f"{log.vehicle_label} logu ({log.firmware_version or 'sürüm bilinmiyor'}). "
        f"Log {_dur(s.get('total_duration_s'))}, havada kalma {_dur(s.get('airborne_s'))}."
    ]
    extras = []
    if s.get("max_alt_m") is not None:
        extras.append(f"maks irtifa {s['max_alt_m']:.0f} m")
    if s.get("max_speed_mps") is not None:
        extras.append(f"maks hız {s['max_speed_mps']:.1f} m/s")
    if s.get("distance_m") is not None:
        extras.append(f"kat edilen mesafe {s['distance_m']:.0f} m")
    if extras:
        parts.append("Uçuşta " + ", ".join(extras) + ".")
    modes = s.get("modes") or []
    if modes:
        parts.append(
            "Kullanılan modlar: " + ", ".join(f"{m['mode']} ({_dur(m['duration_s'])})" for m in modes) + "."
        )
    parts.append(f"Genel sağlık skoru {result.score}/100 ({result.score_label}).")
    if not crit and not warn:
        parts.append("Sağlık kontrollerinde uyarı veya kritik sorun bulunmadı.")
    else:
        parts.append(f"{len(crit)} kritik ve {len(warn)} uyarı seviyesinde sağlık bulgusu var.")
    # skor kartı bütün bulguları sayar: aradaki fark açıklanır
    others = [(result.security_findings, "güvenlik"), (result.anomaly_findings, "ML")]
    counted = [(sum(f.severity is not Severity.INFO for f in fs), name) for fs, name in others]
    if any(n for n, _ in counted):
        listed = " ve ".join(f"{n} {name}" for n, name in counted if n)
        parts.append(f"Skora katılmayan {listed} bulgusu {'da ' if crit or warn else ''}var.")
    general = " ".join(parts)

    issues = []
    for f in (crit + warn)[:6]:
        when = f" ({fmt_time(f.t_start)} civarı)" if f.t_start is not None else ""
        issues.append(f"[{f.severity.label_tr}] {f.title}{when}: {f.description}")

    # Aynı öneriyi paylaşan bulgular (ör. X/Y/Z titreşimi) tek maddede birleştirilir
    grouped: dict[str, list[str]] = {}
    for f in crit + warn:
        if f.recommendation:
            titles = grouped.setdefault(f.recommendation, [])
            if f.title not in titles:
                titles.append(f.title)
    recs = [f"{'; '.join(titles)}: {rec}" for rec, titles in grouped.items()]
    if not recs:
        recs.append("Belirgin sorun yok. Düzenli bakım: pervane, motor yatakları ve batarya iç direncini kontrol "
                    "etmeye devam edin.")  # fmt: skip

    sec = result.security or {}
    sec_text = ""
    if sec:
        sf = result.security_findings
        if any(f.severity is not Severity.INFO for f in sf):
            sec_text = (
                f"Güvenlik risk seviyesi: {sec.get('risk_level')}. Belirtiler: "
                + "; ".join(f.title for f in sf if f.severity is not Severity.INFO)
                + ". "
                + sec.get("note", "")
            )
        else:
            sec_text = f"Güvenlik risk seviyesi: {sec.get('risk_level')}. Saldırı/yetkisiz müdahale belirtisi bulunmadı."
    if result.anomaly and result.anomaly.get("n_windows"):
        a = result.anomaly
        sec_text += (
            f" ML anomali modeli ({a.get('model')}) uçuşun %{a.get('anomaly_fraction', 0) * 100:.0f} kadarını "
            f"olağandışı buldu."
        )

    return {"general": general, "issues": issues, "recommendations": recs, "security": sec_text.strip()}


def ml_note(result: AnalysisResult) -> str:
    """ML bölümünün açıklaması; her raporda bir kez yazılır (model çalışmadıysa boş)."""
    a = result.anomaly
    if not a:
        return ""
    if not a.get("n_windows"):
        return "İncelenecek uçuş penceresi yok; bulgu üretilmedi."
    text = (
        f"{a['n_windows']} pencere incelendi; eşik üstü oran %{100 * a.get('anomaly_fraction', 0):.1f}. "
        "ML bulguları kuralların açıklayamadığı durumları işaret eder, sağlık skoruna katılmaz."
    )
    return text + (f" Modelin eğitim verisi: {a['training']}." if a.get("training") else "")


def same_advice(first: str, title: str) -> str:
    """Önerisi daha önce yazılan bulguda önerinin yerine geçen metin."""
    return f"{'İlk ' if first == title else ''}“{first}” bulgusundaki öneriyle aynı."


def narrative_text(result: AnalysisResult) -> str:
    n = build_narrative(result)
    lines = ["UÇUŞ ÖZETİ", n["general"], ""]
    if n["issues"]:
        lines.append("EN ÖNEMLİ SORUNLAR")
        lines += [f"{i}. {x}" for i, x in enumerate(n["issues"], 1)]
        lines.append("")
    lines.append("ÖNERİLEN ADIMLAR")
    lines += [f"{i}. {x}" for i, x in enumerate(n["recommendations"], 1)]
    if n["security"]:
        lines += ["", "GÜVENLİK", n["security"]]
    return "\n".join(lines)
