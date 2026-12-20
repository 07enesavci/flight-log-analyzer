"""Analiz akışı: log yükle → modülleri çalıştır → bulgular + skor + özet."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from fla.analyzers import get_analyzers
from fla.config import load_config
from fla.models import AnalysisResult, Finding, FlightLog, compute_score
from fla.security import assess
from fla.summary import flight_summary

log = logging.getLogger(__name__)

ProgressFn = Callable[[str, float], None]


def sort_findings(findings: list[Finding]) -> list[Finding]:
    return sorted(
        findings,
        key=lambda f: (
            f.category == "security",
            -f.severity.rank,
            f.t_start if f.t_start is not None else 1e12,
        ),
    )


def analyze_flight(
    flight: FlightLog,
    cfg: dict[str, Any] | None = None,
    only: list[str] | None = None,
    exclude: list[str] | None = None,
    ml: bool = False,
    progress: ProgressFn | None = None,
) -> AnalysisResult:
    """Bir FlightLog üzerinde tüm (veya seçili) analizleri çalıştırır."""
    cfg = cfg or load_config()
    findings: list[Finding] = []
    run: list[str] = []
    skipped: dict[str, str] = {}
    timings: dict[str, float] = {}
    analyzers = get_analyzers(only, exclude)
    for i, a in enumerate(analyzers):
        if progress:
            progress(a.title_tr or a.name, i / max(1, len(analyzers)))
        if not a.vehicle_ok(flight):
            skipped[a.name] = f"bu araç tipi için geçerli değil ({flight.vehicle_type})"
            continue
        if not a.can_run(flight):
            missing = a.missing(flight)
            skipped[a.name] = ("eksik veri: " + ", ".join(missing)) if missing else "uygun veri yok"
            continue
        t0 = time.perf_counter()
        try:
            res = a.analyze(flight, cfg)
            findings.extend(res)
            run.append(a.name)
        except Exception as exc:  # bir modülün hatası tüm analizi durdurmasın
            log.exception("%s analizinde hata", a.name)
            skipped[a.name] = f"hata: {type(exc).__name__}: {exc}"
        timings[a.name] = time.perf_counter() - t0

    anomaly = None
    if (
        ml
        and flight.vehicle_type not in ("copter", "unknown")
        and not (cfg.get("ml", {}) or {}).get("model_path")
    ):
        # varsayılan model multikopter uçuşlarıyla eğitildi; uçak/rover için kendi modeliniz gerekir
        skipped["ml"] = (
            f"varsayılan model {flight.vehicle_type} için eğitilmedi (fla ml train ile kendi modelinizi eğitin)"
        )
    elif ml:
        if progress:
            progress("ML anomali tespiti", 0.95)
        t0 = time.perf_counter()
        try:
            from fla.ml.detect import detect_anomalies

            anomaly = detect_anomalies(flight, cfg)
            findings.extend(anomaly.pop("findings", []))
        except Exception as exc:
            log.exception("ML anomali tespiti başarısız")
            skipped["ml"] = f"hata: {type(exc).__name__}: {exc}"
        timings["ml"] = time.perf_counter() - t0

    findings = sort_findings(findings)
    score = compute_score(findings, cfg.get("score"))
    summary = flight_summary(flight, cfg)
    if progress:
        progress("Tamamlandı", 1.0)
    return AnalysisResult(
        log=flight,
        findings=findings,
        score=score,
        summary=summary,
        analyzers_run=run,
        analyzers_skipped=skipped,
        anomaly=anomaly,
        security=assess(findings),
        timings=timings,
    )


def analyze_path(
    path: str,
    config_path: str | None = None,
    profile: str | None = None,
    use_cache: bool = True,
    ml: bool = False,
    only: list[str] | None = None,
    exclude: list[str] | None = None,
    progress: ProgressFn | None = None,
) -> AnalysisResult:
    from fla.parsers import load_log

    t0 = time.perf_counter()
    if progress:
        progress("Log okunuyor", 0.0)
    flight = load_log(path, use_cache=use_cache)
    t_parse = time.perf_counter() - t0
    cfg = load_config(config_path, profile)
    res = analyze_flight(flight, cfg, only=only, exclude=exclude, ml=ml, progress=progress)
    res.timings["parse"] = t_parse
    res.timings["total"] = time.perf_counter() - t0
    return res
