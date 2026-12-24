"""Jinja2 tabanlı, tek dosyalık (self-contained) HTML rapor."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

from fla import __version__
from fla.analyzers.util import fmt_span, fmt_time
from fla.config import load_config
from fla.models import AnalysisResult
from fla.narrative import build_narrative, ml_note, same_advice
from fla.report.maps import flight_map, map_html
from fla.report.plots import TIME_PLOTS, all_figures

SEV_TR = {"info": "Bilgi", "warning": "Uyarı", "critical": "Kritik"}
PLOTLY_CONFIG = {"displaylogo": False, "responsive": True, "scrollZoom": True,
                 "toImageButtonOptions": {"format": "png", "scale": 2}}  # fmt: skip


def _env() -> Environment:
    env = Environment(
        loader=PackageLoader("fla.report", "templates"), autoescape=select_autoescape(["html", "j2"])
    )
    env.globals["fmt_time"] = fmt_time
    env.globals["fmt_span"] = fmt_span
    return env


def plotly_js(offline: bool = True) -> str:
    from plotly.offline import get_plotlyjs, get_plotlyjs_version

    if offline:
        return f'<script type="text/javascript">{get_plotlyjs()}</script>'
    # grafik verisini üreten kütüphane hangi plotly.js ile geliyorsa o sürüm
    return (
        f'<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js" charset="utf-8"></script>'
    )


def _stats(result: AnalysisResult) -> list[tuple[str, str]]:
    s = result.summary
    out = [
        ("Log süresi", fmt_time(s.get("total_duration_s"))),
        ("Havada", fmt_time(s.get("airborne_s"))),
    ]
    if s.get("max_alt_m") is not None:
        out.append(("Maks irtifa", f"{s['max_alt_m']:.0f} m"))
    if s.get("max_speed_mps") is not None:
        out.append(("Maks hız", f"{s['max_speed_mps']:.1f} m/s"))
    if s.get("distance_m") is not None:
        out.append(("Mesafe", f"{s['distance_m']:.0f} m"))
    if s.get("battery_min_v") is not None:
        out.append(("Min batarya", f"{s['battery_min_v']:.2f} V"))
    if s.get("consumed_mah"):
        out.append(("Tüketim", f"{s['consumed_mah']:.0f} mAh"))
    return out


def render_html(
    result: AnalysisResult,
    cfg: dict[str, Any] | None = None,
    llm_summary: str | None = None,
    llm_model: str | None = None,
    offline: bool = True,
) -> str:
    cfg = cfg or load_config()
    figs = all_figures(result, cfg)
    plots = []
    for key, fig in figs.items():
        html = fig.to_html(
            full_html=False, include_plotlyjs=False, config=PLOTLY_CONFIG, div_id=f"plot-{key}"
        )
        plots.append((key, key in TIME_PLOTS, html))
    fmap = None
    try:
        fmap = flight_map(result)
    except Exception:  # pragma: no cover
        fmap = None
    log = result.log
    meta = log.meta
    log_info = [
        ("Dosya", Path(log.source_path).name),
        ("Format", meta.get("format", log.autopilot)),
        ("Okuyucu", meta.get("engine", "-")),
        (
            "Okuma süresi",
            f"{meta.get('parse_s', 0):.2f} sn" + (" (önbellekten)" if meta.get("from_cache") else ""),
        ),
        ("Bozuk bayt", meta.get("bad_bytes", 0)),
        ("Parametre sayısı", len(log.params)),
        ("Tablolar", ", ".join(log.available_tables())),
    ]
    targets = {*figs, "map"} if fmap is not None else set(figs)
    f_dicts = [
        {**f.to_dict(), "span": f.span, "plots": [h for h in f.plot_hint if h in targets]}
        for f in result.findings
    ]
    # Aynı öneri birden çok bulguda tekrarlanmasın: ilk geçtiği bulgunun başlığına atıf yap
    first_rec: dict[str, str] = {}
    for d in f_dicts:
        rec = d.get("recommendation") or ""
        if rec and rec in first_rec:
            d["recommendation"] = same_advice(first_rec[rec], d["title"])
        elif rec:
            first_rec[rec] = d["title"]
    tpl = _env().get_template("report.html.j2")
    return tpl.render(
        file_name=Path(log.source_path).name,
        vehicle=log.vehicle_label,
        firmware=log.firmware_version,
        board=log.board,
        start_time=log.start_time_utc.strftime("%Y-%m-%d %H:%M UTC")
        if log.start_time_utc is not None
        else None,
        score=result.score,
        score_color=result.score_color,
        score_label=result.score_label,
        counts=result.counts(),
        stats=_stats(result),
        narrative=build_narrative(result),
        llm_summary=llm_summary,
        llm_model=llm_model,
        health_findings=[d for d in f_dicts if d["category"] not in ("security", "anomaly")],
        ml_findings=[d for d in f_dicts if d["category"] == "anomaly"],
        security_findings=[d for d in f_dicts if d["category"] == "security"],
        security=result.security,
        ml_model=(result.anomaly or {}).get("model", ""),
        ml_note=ml_note(result),
        map_html=map_html(fmap) if fmap is not None else "",
        plots=plots,
        timeline=result.summary.get("timeline", []),
        modes=result.summary.get("modes", []),
        analyzers_run=result.analyzers_run,
        analyzers_skipped=result.analyzers_skipped,
        log_info=log_info,
        sev_tr=SEV_TR,
        plotly_js=plotly_js(offline),
        version=__version__,
        generated=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
    )


def write_html(result: AnalysisResult, path: str | Path, **kwargs: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_html(result, **kwargs), encoding="utf-8")
    return p
