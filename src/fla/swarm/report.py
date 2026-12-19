"""Sürü (filo) HTML raporu."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from fla import __version__
from fla.models import score_color
from fla.report.html import PLOTLY_CONFIG, SEV_TR, _env, plotly_js
from fla.report.maps import map_html, swarm_map
from fla.swarm.compare import SwarmResult

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]


def _dist_plot(res: SwarmResult) -> go.Figure | None:
    if not res.distance_series:
        return None
    t = res.tracks[0].t
    fig = go.Figure()
    for i, (key, d) in enumerate(res.distance_series.items()):
        fig.add_trace(go.Scattergl(x=t, y=d, name=key, line={"color": COLORS[i % len(COLORS)], "width": 1.6}))
    fig.add_hline(y=res.min_sep, line={"color": "#d62728", "dash": "dash"},
                  annotation_text=f"güvenli sınır {res.min_sep:.1f} m")  # fmt: skip
    for v in res.violations[:100]:
        fig.add_vrect(x0=v["t_start"], x1=max(v["t_end"], v["t_start"] + 0.2), fillcolor="#d62728", opacity=0.06,
                      line_width=0)  # fmt: skip
    fig.update_layout(title="Araçlar arası 3B mesafe", xaxis_title="ortak zaman (s)", yaxis_title="m", height=380,
                      margin={"l": 50, "r": 20, "t": 50, "b": 40}, hovermode="x unified", template="plotly_white",
                      legend={"orientation": "h", "y": -0.2})  # fmt: skip
    return fig


def _alt_plot(res: SwarmResult) -> go.Figure | None:
    fig = go.Figure()
    for i, tr in enumerate(res.tracks):
        if np.isfinite(tr.alt).any():
            fig.add_trace(
                go.Scattergl(x=tr.t, y=tr.alt, name=tr.name, line={"color": COLORS[i % len(COLORS)]})
            )
    if not fig.data:
        return None
    fig.update_layout(title="İrtifa (ortak referans)", xaxis_title="ortak zaman (s)", yaxis_title="m", height=320,
                      margin={"l": 50, "r": 20, "t": 50, "b": 40}, hovermode="x unified", template="plotly_white",
                      legend={"orientation": "h", "y": -0.25})  # fmt: skip
    return fig


def render_swarm_html(res: SwarmResult, offline: bool = True) -> str:
    vehicles = res.vehicles
    for v in vehicles:
        v["color"] = score_color(v["score"], v["critical"] > 0)
    dist = _dist_plot(res)
    alt = _alt_plot(res)
    fmap = swarm_map([r.log for r in res.results], res.names, res.violations)
    md = res.min_distance
    methods = {tr.method for tr in res.tracks}
    sync_text = (
        "GPS zamanı" if methods == {"gps"} else ("arm anı (yaklaşık)" if "none" not in methods else "yok")
    )
    return (
        _env()
        .get_template("swarm.html.j2")
        .render(
            plotly_js=plotly_js(offline),
            n=len(res.names),
            sync_text=sync_text,
            generated=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
            version=__version__,
            fleet_score=res.fleet_score,
            fleet_color=score_color(res.fleet_score),
            weakest=res.weakest,
            min_distance=f"{md:.1f} m" if md is not None else "-",
            min_pair=res.min_pair,
            min_bad=md is not None and md < res.min_sep,
            min_sep=res.min_sep,
            violations=res.violations,
            findings=[f.to_dict() for f in res.findings],
            sev_tr=SEV_TR,
            vehicles=vehicles,
            dist_plot=dist.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_CONFIG)
            if dist
            else "",
            alt_plot=alt.to_html(full_html=False, include_plotlyjs=False, config=PLOTLY_CONFIG)
            if alt
            else "",
            map_html=map_html(fmap) if fmap is not None else "",
        )
    )


def write_swarm_html(res: SwarmResult, path: str | Path, offline: bool = True) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_swarm_html(res, offline), encoding="utf-8")
    return p
