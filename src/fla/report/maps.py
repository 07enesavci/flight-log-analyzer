"""Folium (Leaflet) haritaları: rota, sorunlu bölümler, olay işaretleri, çoklu araç."""

from __future__ import annotations

from html import escape
from typing import Any

import numpy as np
import pandas as pd

from fla.analyzers.util import fmt_span, fmt_time, in_intervals
from fla.models import AnalysisResult, FlightLog, Severity

ROUTE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def _valid_track(log: FlightLog) -> pd.DataFrame | None:
    g = log.gps
    if g is None or not {"lat", "lon"} <= set(g.columns):
        return None
    g = g.dropna(subset=["lat", "lon"])
    if "fix_type" in g:
        g = g[g["fix_type"] >= 3]
    g = g[(g["lat"].abs() > 1e-6) | (g["lon"].abs() > 1e-6)]
    if len(g) < 2:
        return None
    if len(g) > 3000:
        g = g.iloc[:: int(np.ceil(len(g) / 3000))]
    return g


# Harita kitaplığı ve görüntüleri internetten gelir. Kitaplık yüklenemezse boş kutu yerine nedeni yazılır.
OFFLINE_NOTICE = """<script>
if (typeof L === "undefined") {
  document.body.innerHTML = '<p style="font:15px/1.6 sans-serif;color:#667085;text-align:center;margin:60px 24px">' +
    'Harita yüklenemedi: harita kitaplığı ve görüntüleri internetten alınır.<br>' +
    'Rota, grafiklerde internet olmadan da görünür.</p>';
}
</script>"""


def _base_map(lat: float, lon: float) -> Any:
    import folium

    m = folium.Map(location=[lat, lon], zoom_start=17, tiles=None, control_scale=True)
    figure: Any = m.get_root()
    figure.html.add_child(folium.Element(OFFLINE_NOTICE))
    folium.TileLayer("OpenStreetMap", name="Harita").add_to(m)
    folium.TileLayer(ESRI, attr="Esri World Imagery", name="Uydu", max_zoom=19, show=False).add_to(m)
    return m


def flight_map(result: AnalysisResult) -> Any | None:
    """Tek uçuş haritası. Folium yoksa veya GPS yoksa ``None``."""
    try:
        import folium
    except ImportError:  # pragma: no cover
        return None
    log = result.log
    g = _valid_track(log)
    if g is None:
        return None
    m = _base_map(float(g["lat"].median()), float(g["lon"].median()))
    t = g.index.to_numpy(dtype=float)
    pts = list(zip(g["lat"].to_numpy(), g["lon"].to_numpy(), strict=True))
    route = folium.FeatureGroup(name="Rota")
    folium.PolyLine(pts, color="#1f77b4", weight=3, opacity=0.85, tooltip="Rota").add_to(route)
    route.add_to(m)

    # sorunlu bölümler (zaman aralığı olan WARNING/CRITICAL bulgular)
    bad = folium.FeatureGroup(name="Sorunlu bölümler")
    for f in result.findings:
        if f.severity is Severity.INFO or f.span is None:
            continue
        mask = in_intervals(t, [f.span])
        if mask.sum() < 2:
            continue
        seg = [p for p, k in zip(pts, mask, strict=True) if k]
        folium.PolyLine(
            seg, color=f.severity.color, weight=7, opacity=0.75,
            tooltip=escape(f"{f.code}: {f.title} ({fmt_span(f.t_start, f.t_end)})"),
        ).add_to(bad)  # fmt: skip
    bad.add_to(m)

    # olay işaretleri
    ev = folium.FeatureGroup(name="Olaylar")
    icons = {"mode": ("blue", "info-sign"), "failsafe": ("red", "warning-sign"), "crash": ("darkred", "remove"),
             "arm": ("green", "play"), "disarm": ("gray", "stop"), "gps_lost": ("orange", "signal")}  # fmt: skip
    for e in log.events:
        typ = e.get("type")
        if typ not in icons or len(t) == 0:
            continue
        i = int(np.clip(np.searchsorted(t, e["t"]), 0, len(t) - 1))
        color, icon = icons[typ]
        folium.Marker(
            pts[i], tooltip=escape(f"{fmt_time(e['t'])} — {e.get('text', typ)}"),
            icon=folium.Icon(color=color, icon=icon),
        ).add_to(ev)  # fmt: skip
    ev.add_to(m)
    folium.CircleMarker(pts[0], radius=7, color="#2ca02c", fill=True, tooltip="Başlangıç / ev").add_to(m)
    folium.CircleMarker(pts[-1], radius=7, color="#d62728", fill=True, tooltip="Bitiş").add_to(m)

    # görev noktaları
    cmds = [c for c in log.commands if c.get("source") == "CMD" and abs(c.get("lat", 0) or 0) > 1e-6]
    if cmds:
        wp = folium.FeatureGroup(name="Görev noktaları")
        for c in cmds:
            folium.CircleMarker((c["lat"], c["lon"]), radius=4, color="#9467bd", fill=True,
                                tooltip=escape(f"WP {c.get('num')} ({fmt_time(c['t'])})")).add_to(wp)  # fmt: skip
        wp.add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    m.fit_bounds(
        [[float(g["lat"].min()), float(g["lon"].min())], [float(g["lat"].max()), float(g["lon"].max())]],
        padding=(30, 30),
        max_zoom=18,
    )
    return m


def swarm_map(
    logs: list[FlightLog], names: list[str], violations: list[dict[str, Any]] | None = None
) -> Any | None:
    try:
        import folium
    except ImportError:  # pragma: no cover
        return None
    tracks: list[tuple[str, pd.DataFrame]] = []
    for n, lg in zip(names, logs, strict=True):
        g = _valid_track(lg)
        if g is not None:
            tracks.append((n, g))
    if not tracks:
        return None
    lat = float(np.median([g["lat"].median() for _, g in tracks]))
    lon = float(np.median([g["lon"].median() for _, g in tracks]))
    m = _base_map(lat, lon)
    for i, (name, g) in enumerate(tracks):
        color = ROUTE_COLORS[i % len(ROUTE_COLORS)]
        fg = folium.FeatureGroup(name=name)
        folium.PolyLine(
            list(zip(g["lat"], g["lon"], strict=True)), color=color, weight=3, tooltip=escape(name)
        ).add_to(fg)
        folium.CircleMarker((g["lat"].iloc[0], g["lon"].iloc[0]), radius=6, color=color, fill=True,
                            tooltip=escape(f"{name} başlangıç")).add_to(fg)  # fmt: skip
        fg.add_to(m)
    if violations:
        vg = folium.FeatureGroup(name="Ayrılma ihlalleri")
        for v in violations[:200]:
            if v.get("lat") is not None:
                folium.CircleMarker((v["lat"], v["lon"]), radius=8, color="#d62728", fill=True, fill_opacity=0.6,
                                    tooltip=escape(f"{v['a']}–{v['b']}: {v['dist']:.1f} m")).add_to(vg)  # fmt: skip
        vg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    all_lat = np.concatenate([g["lat"].to_numpy() for _, g in tracks])
    all_lon = np.concatenate([g["lon"].to_numpy() for _, g in tracks])
    m.fit_bounds(
        [[float(all_lat.min()), float(all_lon.min())], [float(all_lat.max()), float(all_lon.max())]],
        padding=(30, 30),
        max_zoom=18,
    )
    return m


def map_html(m: Any) -> str:
    """Folium haritasını rapora gömülebilir iframe HTML'ine çevirir."""
    if m is None:
        return ""
    return f'<iframe title="Rota haritası" srcdoc="{escape(m.get_root().render())}" allowfullscreen></iframe>'
