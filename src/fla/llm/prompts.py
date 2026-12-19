"""LLM istemleri: yalnızca analiz bulgularına ve özet metriklere dayalı, Türkçe.

Uydurmayı (halüsinasyon) azaltmak için:
  - model yalnızca verilen JSON bağlamını ve bilgi notlarını kullanmaya zorlanır,
  - sıcaklık düşük tutulur,
  - yanıttaki sayılar bağlamla karşılaştırılır; bağlamda olmayan sayılar
    kullanıcıya not olarak bildirilir (``unsupported_numbers``).
"""

from __future__ import annotations

import contextlib
import json
import re
from typing import Any

from fla.analyzers.util import fmt_time
from fla.llm.rag import context_for

SYSTEM_TR = (
    "Sen deneyimli bir İHA (drone) bakım ve uçuş analizi uzmanısın. Görevin, otomatik analiz aracının "
    "bulgularını Türkçe, sade ve doğru biçimde açıklamak.\n"
    "KURALLAR:\n"
    "1. YALNIZCA 'ANALİZ VERİSİ' ve 'BİLGİ NOTLARI' bölümlerindeki bilgileri kullan. Veride olmayan sayı, "
    "olay, parametre değeri veya bulgu UYDURMA.\n"
    "2. Emin olmadığın konuda 'veride bu bilgi yok' de.\n"
    "3. Kritik bulgulardan başla; her sorun için nedenini ve somut çözüm adımlarını yaz.\n"
    "4. Teknik terimleri ilk geçtiğinde kısaca açıkla (ör. 'clipping: sensörün ölçüm sınırına ulaşması').\n"
    "5. Güvenlik bulgularını 'olası' dille yaz; kesin saldırı iddiasında bulunma.\n"
    "6. Kısa paragraflar ve madde işaretleri kullan; gereksiz giriş/kapanış cümlesi yazma."
)


def result_context(result: Any, max_findings: int = 25) -> dict[str, Any]:
    s = result.summary or {}
    keep = ("total_duration_s", "airborne_s", "max_alt_m", "distance_m", "max_dist_home_m", "max_speed_mps",
            "battery_start_v", "battery_end_v", "battery_min_v", "consumed_mah", "flights")  # fmt: skip
    findings = []
    for f in result.findings[:max_findings]:
        d = {
            "kod": f.code,
            "seviye": f.severity.label_tr,
            "kategori": f.category,
            "başlık": f.title,
            "açıklama": f.description,
            "öneri": f.recommendation,
        }
        if f.t_start is not None:
            d["zaman"] = fmt_time(f.t_start) + (f"–{fmt_time(f.t_end)}" if f.t_end is not None else "")
        findings.append(d)
    return {
        "log": {
            "otopilot": result.log.autopilot,
            "araç": result.log.vehicle_type,
            "firmware": result.log.firmware_version,
        },
        "sağlık_skoru": f"{result.score}/100 ({result.score_label})",
        "özet": {
            k: (round(v, 2) if isinstance(v, float) else v)
            for k, v in s.items()
            if k in keep and v is not None
        },
        "modlar": [{"mod": m["mode"], "süre_s": round(m["duration_s"], 1)} for m in s.get("modes", [])][:12],
        "bulgular": findings,
        "güvenlik_risk": (result.security or {}).get("risk_level"),
    }


def _messages(
    result: Any, task: str, query_for_rag: str, client: Any = None
) -> tuple[list[dict[str, str]], str]:
    """LLM mesajları ve modele verilen bilgi notları (uydurma sayı kontrolünde kullanılır)."""
    ctx = result_context(result)
    codes = [f.code for f in result.findings]
    notes = context_for(query_for_rag, codes=codes, client=client)
    user = (
        f"ANALİZ VERİSİ (JSON):\n{json.dumps(ctx, ensure_ascii=False, indent=1)}\n\n"
        f"BİLGİ NOTLARI:\n{notes or '(yok)'}\n\n"
        f"GÖREV: {task}"
    )
    return [{"role": "system", "content": SYSTEM_TR}, {"role": "user", "content": user}], notes


NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")


def unsupported_numbers(answer: str, result: Any, notes: str | None = None) -> list[str]:
    """Yanıtta geçen ama analiz bağlamında (ve modele verilen notlarda) bulunmayan sayılar (olası uydurma)."""
    ctx_text = json.dumps(result_context(result, max_findings=200), ensure_ascii=False)
    ctx_text += " " + context_for(
        " ".join(f.code for f in result.findings), [f.code for f in result.findings]
    )
    if notes:
        ctx_text += " " + notes
    ctx_nums = {n.replace(",", ".") for n in NUM_RE.findall(ctx_text)}
    ctx_vals = set()
    for n in ctx_nums:
        with contextlib.suppress(ValueError):
            ctx_vals.add(round(float(n), 1))
    bad = []
    for n in NUM_RE.findall(answer):
        v = n.replace(",", ".")
        try:
            fv = float(v)
        except ValueError:
            continue
        if abs(fv) <= 10 and fv == int(fv):  # küçük tamsayılar (madde no, adım sayısı) serbest
            continue
        if v in ctx_nums or round(fv, 1) in ctx_vals or round(fv) in ctx_vals:
            continue
        bad.append(n)
    return sorted(set(bad))


def _with_check(text: str, result: Any, notes: str | None = None) -> str:
    bad = unsupported_numbers(text, result, notes)
    if bad:
        text += "\n\nNot: Yanıttaki şu sayılar analiz verisinde bulunamadı, doğrulayın: " + ", ".join(
            bad[:10]
        )
    return text


def summarize(result: Any, client: Any) -> str:
    task = (
        "Bu uçuşun Türkçe özetini yaz: (1) 2-3 cümlelik genel değerlendirme, (2) tespit edilen sorunlar "
        "önem sırasıyla ve olası nedenleri, (3) önerilen adımlar numaralı liste halinde. En fazla 350 kelime."
    )
    q = " ".join(f"{f.code} {f.title}" for f in result.findings[:10]) or "normal uçuş"
    msgs, notes = _messages(result, task, q, client)
    return _with_check(client.chat(msgs), result, notes)


def answer_question(result: Any, question: str, client: Any) -> str:
    task = f"Kullanıcının sorusunu yanıtla. Soru: {question}"
    msgs, notes = _messages(result, task, question, client)
    return _with_check(client.chat(msgs), result, notes)
