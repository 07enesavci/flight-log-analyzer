"""Sürü (filo) HTML raporu."""

from __future__ import annotations

import datetime as dt
import warnings
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from fla import __version__
from fla.models import score_color
from fla.report.html import PLOTLY_CONFIG, SEV_TR, _env, plotly_js
from fla.report.maps import map_html, swarm_map
from fla.swarm.compare import SwarmResult

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]


MAX_POINTS = 4000  # SVG çizimi için seri başına en fazla nokta


def _stride(n: int) -> slice:
    return slice(None, None, max(1, -(-n // MAX_POINTS)))


def _dist_plot(res: SwarmResult) -> go.Figure | None:
    if not res.distance_series:
        return None
    t = res.tracks[0].t
    sl = _stride(len(t))
    fig = go.Figure()
    for i, (key, d) in enumerate(res.distance_series.items()):
        # seyreltmede ihlal anları kaybolmasın: dilim içindeki minimumu kullan
        dd = np.asarray(d, dtype=float)
        k = sl.step or 1
        if k > 1:
            m = len(dd) // k * k
            with warnings.catch_warnings():  # yalnızca NaN içeren dilimler (araçlar yerde)
                warnings.simplefilter("ignore", RuntimeWarning)
                dmin = np.nanmin(dd[:m].reshape(-1, k), axis=1)
            tx = t[:m:k]
        else:
            dmin, tx = dd, t
        fig.add_trace(
            go.Scatter(x=tx, y=dmin, name=key, line={"color": COLORS[i % len(COLORS)], "width": 1.6})
        )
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
                go.Scatter(
                    x=tr.t[_stride(len(tr.t))],
                    y=tr.alt[_stride(len(tr.t))],
                    name=tr.name,
                    line={"color": COLORS[i % len(COLORS)]},
                )
            )
    if not fig.data:
        return None
    fig.update_layout(title="İrtifa (ortak referans)", xaxis_title="ortak zaman (s)", yaxis_title="m", height=320,
                      margin={"l": 50, "r": 20, "t": 50, "b": 40}, hovermode="x unified", template="plotly_white",
                      legend={"orientation": "h", "y": -0.25})  # fmt: skip
    return fig


def _replay_plot(
    res: SwarmResult, step_s: float = 1.0, trail_s: float = 15.0, max_frames: int = 600
) -> go.Figure | None:
    """Kuşbakışı animasyonlu tekrar: her araç bir nokta + son ``trail_s`` saniyelik iz."""
    from fla.report.plots import local_xy

    # ortak zamanı olmayan araçlar birlikte uçmuş gibi oynatılmaz
    tracks = [tr for tr in res.tracks if tr.shared and np.isfinite(tr.lat).any()]
    if not tracks or len(tracks[0].t) < 3:
        return None
    t = tracks[0].t
    lat0 = float(np.nanmedian(np.concatenate([tr.lat for tr in tracks])))
    lon0 = float(np.nanmedian(np.concatenate([tr.lon for tr in tracks])))
    xy = [local_xy(tr.lat, tr.lon, lat0, lon0) for tr in tracks]
    dt = float(np.median(np.diff(t))) or 0.1
    stride = max(1, round(step_s / dt))
    idx = np.arange(0, len(t), stride)
    if len(idx) > max_frames:
        idx = idx[np.linspace(0, len(idx) - 1, max_frames).round().astype(int)]
    trail = max(1, round(trail_s / dt))
    allx = np.concatenate([e for e, _ in xy])
    ally = np.concatenate([n for _, n in xy])
    pad = 5.0
    xr = [float(np.nanmin(allx)) - pad, float(np.nanmax(allx)) + pad]
    yr = [float(np.nanmin(ally)) - pad, float(np.nanmax(ally)) + pad]

    def frame_data(k: int) -> list[go.Scatter]:
        out = []
        for i, ((e, n), tr) in enumerate(zip(xy, tracks, strict=True)):
            c = COLORS[i % len(COLORS)]
            lo = max(0, k - trail)
            out.append(go.Scatter(x=e[lo : k + 1], y=n[lo : k + 1], mode="lines", line={"color": c, "width": 2},
                                  opacity=0.5, showlegend=False, hoverinfo="skip"))  # fmt: skip
            alt = tr.alt[k] if np.isfinite(tr.alt[k]) else float("nan")
            out.append(go.Scatter(x=[e[k]], y=[n[k]], mode="markers+text", text=[tr.name],
                                  textposition="top center" if i % 2 == 0 else "bottom center",
                                  marker={"size": 12 if tr.airborne[k] else 8, "color": c,
                                          "line": {"color": "white", "width": 1}},
                                  name=tr.name, hovertemplate=f"{tr.name}<br>irtifa {alt:.1f} m<extra></extra>"))  # fmt: skip
        return out

    frames = [go.Frame(data=frame_data(int(k)), name=f"{t[k]:.0f}") for k in idx]
    fig = go.Figure(data=frame_data(int(idx[0])), frames=frames)
    btn = {"type": "buttons", "showactive": False, "x": 0.0, "y": -0.12, "xanchor": "left", "direction": "left",
           "buttons": [
               {"label": "▶ Oynat", "method": "animate",
                "args": [None, {"frame": {"duration": 120, "redraw": False}, "fromcurrent": True,
                                "transition": {"duration": 0}}]},
               {"label": "⏸ Durdur", "method": "animate",
                "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
           ]}  # fmt: skip
    slider = {"active": 0, "x": 0.18, "len": 0.82, "y": -0.06, "currentvalue": {"prefix": "ortak zaman: ", "suffix": " s"},
              "steps": [{"label": fr.name, "method": "animate",
                         "args": [[fr.name], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}}]}
                        for fr in frames]}  # fmt: skip
    fig.update_layout(
        title="Animasyonlu tekrar (kuşbakışı)", height=560, template="plotly_white",
        margin={"l": 50, "r": 20, "t": 90, "b": 90}, updatemenus=[btn], sliders=[slider],
        xaxis={"title": "Doğu (m)", "range": xr}, yaxis={"title": "Kuzey (m)", "range": yr, "scaleanchor": "x"},
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom"}, title_y=0.97, title_yanchor="top",
    )  # fmt: skip
    return fig


def render_swarm_html(res: SwarmResult, offline: bool = True) -> str:
    vehicles = res.vehicles
    for v in vehicles:
        v["color"] = score_color(v["score"], v["critical"] > 0)
    dist = _dist_plot(res)
    alt = _alt_plot(res)
    replay = _replay_plot(res)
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
            replay_plot=replay.to_html(
                full_html=False, include_plotlyjs=False, config=PLOTLY_CONFIG, auto_play=False
            )
            if replay
            else "",
            map_html=map_html(fmap) if fmap is not None else "",
        )
    )


def write_swarm_html(res: SwarmResult, path: str | Path, offline: bool = True) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_swarm_html(res, offline), encoding="utf-8")
    return p
