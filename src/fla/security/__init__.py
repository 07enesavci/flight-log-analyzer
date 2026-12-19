"""Güvenlik analizleri: loglarda saldırı/yetkisiz müdahale BELİRTİLERİNİ arar.

Amaç saldırı yapmak değil, belirti tespit etmektir. Bulgular saldırı kanıtı
değildir; inceleme gerektiren işaretlerdir.
"""

from __future__ import annotations

from typing import Any

from fla.models import Finding, Severity

DISCLAIMER = (
    "Bu bulgular bir saldırının KANITI değildir; sensör arızası, ortam koşulları veya normal operasyon da "
    "benzer izler bırakabilir. İnceleme gerektiren belirtiler olarak değerlendirin."
)


def assess(findings: list[Finding]) -> dict[str, Any]:
    """Güvenlik bulgularından genel risk seviyesi üretir."""
    sec = [f for f in findings if f.category == "security"]
    crit = sum(f.severity is Severity.CRITICAL for f in sec)
    warn = sum(f.severity is Severity.WARNING for f in sec)
    if crit or warn >= 2:
        level, color = "Yüksek", "#d62728"
    elif warn == 1:
        level, color = "Orta", "#e6a700"
    else:
        level, color = "Düşük", "#2ca02c"
    return {
        "risk_level": level,
        "color": color,
        "critical": crit,
        "warning": warn,
        "info": sum(f.severity is Severity.INFO for f in sec),
        "codes": sorted({f.code for f in sec}),
        "note": DISCLAIMER,
    }
