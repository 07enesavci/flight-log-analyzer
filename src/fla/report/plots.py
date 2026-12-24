"""Plotly grafikleri. Her fonksiyon bir ``go.Figure`` (veya veri yoksa ``None``) döndürür.

Bulguların zaman aralıkları grafiklerde önem seviyesine göre renkli bantlarla
gösterilir; crash varsa öncesindeki saniyeler her zaman grafiğinde vurgulanır.
Ölçeği farklı büyüklükler (ör. voltaj ve akım) ikinci eksende değil, ortak zaman
eksenli ayrı çizim alanlarında gösterilir.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fla.analyzers.util import (
    altitude_series,
    batch_spectrum,
    sample_rate,
    vibration_limits,
)
from fla.models import AnalysisResult, Finding, FlightLog, Severity

MAX_POINTS = 4000
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
           "#bcbd22", "#17becf", "#393b79", "#637939"]  # fmt: skip
FIX_NAMES = {0: "yok", 1: "fix yok", 2: "2D", 3: "3D", 4: "DGPS", 5: "RTK float", 6: "RTK sabit"}
LAYOUT = {
    "template": "plotly_white",
    "height": 340,
    "margin": {"l": 55, "r": 20, "t": 45, "b": 40},
    "legend": {"orientation": "h", "y": -0.18},
    "hovermode": "x unified",
    "font": {"family": "Segoe UI, Roboto, Helvetica, Arial, sans-serif", "size": 12},
}


def decimate(s: pd.Series | pd.DataFrame, max_points: int = MAX_POINTS) -> Any:
    """Büyük serileri min/maks koruyarak seyreltir (tepe değerler kaybolmaz)."""
    n = len(s)
    if n <= max_points:
        return s
    step = int(np.ceil(n / (max_points / 2)))
    if isinstance(s, pd.Series):
        v = s.to_numpy(dtype=float)
        k = n // step
        blocks = v[: k * step].reshape(k, step)
        filled_lo = np.where(np.isfinite(blocks), blocks, np.inf)
        filled_hi = np.where(np.isfinite(blocks), blocks, -np.inf)
        base = np.arange(k) * step
        idx = np.concatenate([base + filled_lo.argmin(axis=1), base + filled_hi.argmax(axis=1),
                              np.arange(k * step, n)])  # fmt: skip
        return s.iloc[np.unique(idx)]
    return s.iloc[:: max(1, n // max_points)]


def _panels(*heights: float) -> go.Figure:
    """Ortak zaman eksenli, alt alta çizim alanları; ``heights`` yükseklik oranlarıdır."""
    return make_subplots(
        rows=len(heights), cols=1, shared_xaxes=True, row_heights=list(heights), vertical_spacing=0.06
    )


def _line(fig: go.Figure, s: pd.Series, name: str, color: str | None = None, row: int | None = None,
          dash: str | None = None, width: float = 1.4) -> None:  # fmt: skip
    s = decimate(s.dropna())
    trace = go.Scatter(
        x=s.index.to_numpy(), y=s.to_numpy(), name=name, mode="lines",
        line={"color": color, "width": width, "dash": dash},
    )  # fmt: skip
    kw: dict[str, Any] = {}
    if row is not None:
        kw.update(row=row, col=1)
    fig.add_trace(trace, **kw)


def bands(findings: list[Finding]) -> dict[tuple[float, float], list[Finding]]:
    """Vurgulanacak aralıklar; aynı aralığı paylaşan bulgular (ör. X/Y/Z titreşimi) bir kez boyanır."""
    out: dict[tuple[float, float], list[Finding]] = {}
    for f in findings:
        if f.span is not None:
            out.setdefault((round(f.span[0], 1), round(f.span[1], 1)), []).append(f)
    return {span: sorted(fs, key=lambda f: -f.severity.rank) for span, fs in out.items()}


CHAR_SHARE = 0.0055  # 9 punto bir harfin çizim alanı genişliğine yaklaşık oranı


def _shade(fig: go.Figure, findings: list[Finding], codes_prefix: tuple[str, ...] | None = None,
           hint: str | None = None, inside: bool = False) -> None:  # fmt: skip
    """Grafikle ilgili bulguların aralıklarını gösterir. Çarpma öncesi her zaman grafiğinde vurgulanır.

    Bulgu kodu çizim alanının üstüne yazılır (sınır çizgilerinin adıyla çakışmaz); üstü doluysa ``inside``.
    """
    related = [
        f
        for f in findings
        if f.code == "EVT_CRASH"
        or (not hint and not codes_prefix)
        or (hint is not None and hint in f.plot_hint)
        or (codes_prefix and f.code.startswith(codes_prefix))
    ]
    ends = [(float(tr.x[0]), float(tr.x[-1])) for tr in fig.data if tr.x is not None and len(tr.x)]
    start, end = (min(a for a, _ in ends), max(b for _, b in ends)) if ends else (0.0, 0.0)
    labelled: list[tuple[float, float]] = []  # etiketler üst üste binmesin: sığmayan kod yazılmaz
    for (t0, t1), group in bands(related).items():
        f = group[0]
        fig.add_shape(type="rect", xref="x", yref="paper", x0=t0, x1=t1, y0=0, y1=1, fillcolor=f.severity.color,
                      opacity=0.13 if f.severity is Severity.CRITICAL else 0.08, line_width=0, layer="below")  # fmt: skip
        text = f"çarpma öncesi {f.context_s:.0f} sn" if f.code == "EVT_CRASH" else f.code
        text += f" +{len(group) - 1}" if len(group) > 1 else ""
        size = CHAR_SHARE * len(text) * (end - start)
        left = t0 + size <= end  # sağ kenardan taşacak etiket sola doğru yazılır
        a, b = (t0, t0 + size) if left else (min(t1, end) - size, min(t1, end))
        if any(a < y and x < b for x, y in labelled):
            continue
        labelled.append((a, b))
        fig.add_annotation(x=a if left else b, y=1, xref="x", yref="paper", xanchor="left" if left else "right",
                           yanchor="top" if inside else "bottom", text=text, showarrow=False, font={"size": 9})  # fmt: skip


@dataclass(frozen=True)
class EventMark:
    """Uçuş profilinde etiketlenen olay."""

    t: float
    label: str
    color: str


EVENTS = {
    "failsafe": ("FAILSAFE", "#d62728"),
    "crash": ("CRASH", "#d62728"),
    "arm": ("ARM", "#2ca02c"),
    "disarm": ("DISARM", "#2ca02c"),
    "mode": ("", "#555555"),
}


def event_marks(log: FlightLog, min_gap_s: float) -> list[EventMark]:
    """Mod, arm, failsafe ve çarpma etiketleri. Yazılar üst üste binmesin diye yakın olaylar tek etikette toplanır."""
    groups: list[tuple[float, list[tuple[str, str]]]] = []
    for e in sorted((e for e in log.events if e.get("type") in EVENTS), key=lambda e: float(e["t"])):
        name, color = EVENTS[e["type"]]
        item = (name or str(e.get("mode")), color)
        if not groups or float(e["t"]) - groups[-1][0] >= min_gap_s:
            groups.append((float(e["t"]), [item]))
        elif item not in groups[-1][1]:
            groups[-1][1].append(item)
    rank = [EVENTS["failsafe"][1], EVENTS["arm"][1], EVENTS["mode"][1]]
    out = []
    for t, items in groups:
        items.sort(key=lambda it: it[1] != rank[0])  # failsafe ve çarpma önce yazılır
        more = f" +{len(items) - 2}" if len(items) > 2 else ""
        out.append(
            EventMark(
                t, " · ".join(n for n, _ in items[:2]) + more, min((c for _, c in items), key=rank.index)
            )
        )
    return out


def _hline(fig: go.Figure, y: float, text: str, color: str, row: int | None = None) -> None:
    kw: dict[str, Any] = {"row": row, "col": 1} if row else {}
    fig.add_hline(y=y, line_dash="dot", line_color=color, line_width=1, annotation_text=text,
                  annotation_font_size=9, annotation_position="top right", **kw)  # fmt: skip


def _finish(fig: go.Figure, title: str, ytitle: str = "", height: int | None = None) -> go.Figure:
    fig.update_layout(title={"text": title, "x": 0.01, "font": {"size": 14}}, **LAYOUT)
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(showgrid=True, gridcolor="#eee")
    axes = [k for k in fig.layout if k.startswith("xaxis")]
    fig.layout[max(axes, key=lambda k: int(k[5:] or 1))].title.text = "Zaman (s)"  # yalnızca en alttaki alan
    per_panel = Counter(tr.yaxis or "y" for tr in fig.data)
    if per_panel and max(per_panel.values()) == 1:
        fig.update_layout(showlegend=False)  # her alanda tek çizgi var; adı eksen başlığında yazar
    if ytitle:
        fig.update_yaxes(title_text=ytitle)
    return fig


# ---------------------------------------------------------------------- grafikler
def plot_overview(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    alt = altitude_series(log)
    if alt is None:
        return None
    speed = (
        log.gps["speed"].dropna() if log.gps is not None and "speed" in log.gps else pd.Series(dtype=float)
    )
    fig = _panels(*((0.66, 0.34) if len(speed) else (1.0,)))
    _line(fig, alt, "İrtifa (m)", PALETTE[0], row=1, width=2)
    lo, hi = min(0.0, float(alt.min())), max(0.0, float(alt.max()))
    room = 0.12 * ((hi - lo) or 1.0)  # üstte vurgu etiketi çizgiye binmesin
    fig.update_yaxes(title_text="İrtifa (m)", range=[lo - 0.4 * room, hi + room], row=1, col=1)
    if len(speed):
        _line(fig, speed, "Yer hızı (m/s)", PALETTE[1], row=2)
        vmax = max(1.0, float(np.percentile(speed, 99.5)) * 1.15)  # tek bir hatalı örnek ölçeği bozmasın
        fig.update_yaxes(title_text="Yer hızı (m/s)", range=[0, vmax], row=2, col=1)
    for e in log.events:
        if e.get("type") in EVENTS:
            fig.add_shape(type="line", xref="x", yref="paper", x0=e["t"], x1=e["t"], y0=0, y1=1, line_width=1,
                          line_dash="dash" if e["type"] == "mode" else "solid", line_color=EVENTS[e["type"]][1])  # fmt: skip
    for m in event_marks(log, min_gap_s=0.03 * float(log.duration_s or 1.0)):
        fig.add_annotation(x=m.t, y=1, xref="x", yref="paper", xanchor="left", yanchor="bottom", text=m.label,
                           showarrow=False, textangle=-30, font={"size": 9, "color": m.color})  # fmt: skip
    _shade(fig, findings, ("EVT_CRASH", "SENSOR_BARO"), inside=True)  # üst kenarda olay adları yazar
    _finish(fig, "Uçuş profili ve olaylar", height=460 if len(speed) else 380)
    fig.update_layout(margin_t=100, title_y=0.98, title_yanchor="top")
    return fig


def plot_vibration(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    v = log.vibration
    if v is None:
        return None
    clip_cols = [c for c in v.columns if c.startswith("clip_")]
    fig = _panels(*((0.72, 0.28) if clip_cols else (1.0,)))
    for i, ax in enumerate("xyz"):
        if f"vibe_{ax}" in v:
            _line(fig, v[f"vibe_{ax}"], f"Titreşim {ax.upper()}", PALETTE[i], row=1)
    warn, crit = vibration_limits(log.autopilot, cfg)
    _hline(fig, warn, "uyarı", Severity.WARNING.color, row=1)
    _hline(fig, crit, "kritik", Severity.CRITICAL.color, row=1)
    for i, col in enumerate(clip_cols):
        _line(fig, v[col], f"Clip {col[-1]}", PALETTE[4 + i], row=2)
    _shade(fig, findings, ("VIB_",), "vibration")
    fig.update_yaxes(title_text="m/s²", row=1, col=1)
    if clip_cols:
        fig.update_yaxes(title_text="clip", row=2, col=1)
    return _finish(fig, "Titreşim (VIBE)", height=420)


def plot_esc(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    e = log.esc
    if e is None or e.empty or "inst" not in e:
        return None
    has_temp = "temp" in e and e["temp"].notna().any()
    has_rpm = "rpm" in e and e["rpm"].notna().any()
    if not (has_temp or has_rpm):
        return None
    rows = int(has_rpm) + int(has_temp)
    fig = _panels(*([1.0] * rows))
    for i, (k, g) in enumerate(e.groupby("inst", sort=True)):
        r = 1
        if has_rpm:
            _line(fig, g["rpm"], f"ESC{int(k) + 1} RPM", PALETTE[i % len(PALETTE)], row=1)
            r = 2
        if has_temp:
            _line(fig, g["temp"], f"ESC{int(k) + 1} °C", PALETTE[i % len(PALETTE)], row=r, dash="dot")
    if has_temp:
        c = cfg.get("esc", {})
        _hline(fig, float(c.get("temp_warn_c", 85)), "uyarı", Severity.WARNING.color, row=rows)
    _shade(fig, findings, ("ESC_",), "esc")
    if has_rpm:
        fig.update_yaxes(title_text="RPM", row=1, col=1)
    if has_temp:
        fig.update_yaxes(title_text="°C", row=rows, col=1)
    return _finish(fig, "ESC telemetrisi (RPM ve sıcaklık)", height=420 if rows == 2 else 320)


def plot_airspeed(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    a = log.airspeed
    if a is None or a.empty or "airspeed" not in a:
        return None
    fig = go.Figure()
    _line(fig, a["airspeed"], "hava hızı", PALETTE[0])
    if log.gps is not None and "speed" in log.gps:
        _line(fig, log.gps["speed"], "yer hızı (GPS)", PALETTE[1], dash="dot")
    from fla.analyzers.plane import _min_airspeed

    vmin, src = _min_airspeed(log, cfg.get("plane", {}))
    _hline(fig, vmin, f"minimum ({src})", Severity.WARNING.color)
    _shade(fig, findings, ("PLANE_AIRSPEED",), "airspeed")
    return _finish(fig, "Hava hızı", "m/s")


def plot_tecs(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    tc = log.tecs
    if tc is None or tc.empty:
        return None
    has_spd = "spd" in tc and tc["spd"].notna().any()
    rows = 2 if has_spd else 1
    fig = _panels(*([1.0] * rows))
    if "alt" in tc:
        _line(fig, tc["alt"], "irtifa", PALETTE[0], row=1)
    if "alt_dem" in tc:
        _line(fig, tc["alt_dem"], "istenen irtifa", PALETTE[1], row=1, dash="dot")
    if has_spd:
        _line(fig, tc["spd"], "hız", PALETTE[2], row=2)
        if "spd_dem" in tc:
            _line(fig, tc["spd_dem"], "istenen hız", PALETTE[3], row=2, dash="dot")
    _shade(fig, findings, ("PLANE_TECS", "PLANE_THROTTLE"), "tecs")
    fig.update_yaxes(title_text="m", row=1, col=1)
    if has_spd:
        fig.update_yaxes(title_text="m/s", row=2, col=1)
    return _finish(fig, "TECS: irtifa ve hız takibi", height=420 if rows == 2 else 320)


def plot_imu_fft(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    from scipy import signal

    fig = go.Figure()
    batch = log.imu_batch
    sp_z = (
        batch_spectrum(batch, "acc_z", scaling="density") if batch is not None and len(batch) >= 256 else None
    )
    if sp_z is not None and sp_z[2] >= 40:
        fs, src = sp_z[2], ("IMU FIFO" if log.autopilot == "px4" else "batch sampler")
        for i, col in enumerate(("acc_x", "acc_y", "acc_z")):
            sp = sp_z if col == "acc_z" else batch_spectrum(batch, col, scaling="density")
            if sp is not None:
                fig.add_trace(go.Scatter(x=sp[0], y=sp[1], name=col.replace("acc_", "İvme "),
                                         line={"color": PALETTE[i]}))  # fmt: skip
    else:
        imu = log.imu
        if imu is None or len(imu) < 256:
            return None
        fs, src = sample_rate(imu.index), "IMU"
        if fs < 40:
            return None
        for i, col in enumerate(("acc_x", "acc_y", "acc_z")):
            if col not in imu:
                continue
            x = imu[col].to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            f, p = signal.welch(signal.detrend(x), fs=fs, nperseg=min(len(x), 1024))
            fig.add_trace(go.Scatter(x=f, y=p, name=col.replace("acc_", "İvme "), line={"color": PALETTE[i]}))
    for (
        finding
    ) in findings:  # her spektrumda bir en yüksek nokta vardır; yalnızca bulgu olan tepe işaretlenir
        if finding.code == "VIB_FFT_PEAK":
            freq = float(finding.metrics["fft_peak_hz"])
            fig.add_vline(x=freq, line_dash="dot", line_color="#d62728", annotation_text=f"{freq:.0f} Hz",
                          annotation_font_size=10)  # fmt: skip
    fig.update_yaxes(type="log", title_text="Güç yoğunluğu")
    _finish(fig, f"İvme spektrumu (FFT, {src}, {fs:.0f} Hz örnekleme)")
    fig.update_xaxes(title_text="Frekans (Hz)")
    fig.update_layout(hovermode="closest")
    return fig


def plot_battery(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    b = log.battery
    if b is None or "voltage" not in b:
        return None
    from fla.analyzers.battery import estimate_cells

    has_current = "current" in b and b["current"].abs().max() > 0.05
    fig = _panels(*((0.6, 0.4) if has_current else (1.0,)))
    _line(fig, b["voltage"], "Voltaj (V)", PALETTE[0], row=1, width=1.8)
    fig.update_yaxes(title_text="Voltaj (V)", row=1, col=1)
    if has_current:
        _line(fig, b["current"], "Akım (A)", PALETTE[1], row=2)
        fig.update_yaxes(title_text="Akım (A)", row=2, col=1)
    cells = estimate_cells(log, cfg)
    if cells:
        c = cfg.get("battery", {})
        for key, default, name, sev in (("cell_warn_v", 3.5, "uyarı", Severity.WARNING),
                                        ("cell_critical_v", 3.3, "kritik", Severity.CRITICAL)):  # fmt: skip
            _hline(fig, float(c.get(key, default)) * cells, f"{cells}S {name}", sev.color, row=1)
    _shade(fig, findings, ("BAT_",), "battery")
    return _finish(fig, "Batarya", height=420 if has_current else None)


def plot_motors(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    m = log.motors
    if m is None:
        return None
    fig = go.Figure()
    for i, col in enumerate(m.columns):
        _line(fig, m[col], col.upper(), PALETTE[i % len(PALETTE)])
    _, pmax = log.motor_pwm_range
    _hline(fig, pmax, "PWM maks", Severity.CRITICAL.color)
    _shade(fig, findings, ("MOT_",), "motors")
    return _finish(fig, "Motor çıkışları (PWM)", "PWM (µs)")


def plot_attitude(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    a = log.attitude
    if a is None:
        return None
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05)
    for row, ax, tr in ((1, "roll", "Roll"), (2, "pitch", "Pitch"), (3, "yaw", "Yaw")):
        if f"des_{ax}" in a:
            _line(fig, a[f"des_{ax}"], f"İstenen {tr}", "#999", row=row, dash="dot")
        if ax in a:
            _line(fig, a[ax], tr, PALETTE[row - 1], row=row)
        fig.update_yaxes(title_text=f"{tr} (°)", row=row, col=1)
    _shade(fig, findings, ("ATT_",), "attitude")
    return _finish(fig, "Tutum: istenen vs gerçekleşen", height=560)


def plot_gps(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    g = log.gps
    if g is None:
        return None
    panels = [
        (col, name, color, height)
        for col, name, color, height in (
            ("nsats", "Uydu sayısı", PALETTE[0], 0.42),
            ("fix_type", "Fix tipi", PALETTE[2], 0.24),
            ("hdop", "HDOP", PALETTE[3], 0.34),
        )
        if col in g and g[col].notna().any()
    ]
    if not panels:
        return None
    fig = _panels(*(h for *_, h in panels))
    for row, (col, name, color, _) in enumerate(panels, start=1):
        s = g[col].clip(upper=10) if col == "hdop" else g[col]
        _line(fig, s, name, color, row=row)
        fig.update_yaxes(title_text=name, row=row, col=1)
        if col == "nsats":
            limit = float(cfg.get("gps", {}).get("min_sats_warn", 6))
            _hline(fig, limit, "min uydu", Severity.WARNING.color, row=row)
        elif col == "fix_type":
            seen = sorted({int(v) for v in s.dropna()})
            fig.update_yaxes(tickvals=seen, ticktext=[FIX_NAMES.get(v, str(v)) for v in seen],
                             range=[seen[0] - 0.5, seen[-1] + 0.5], row=row, col=1)  # fmt: skip
    _shade(fig, findings, ("GPS_", "SEC_GPS", "SEC_SAT"), "gps_quality")
    return _finish(fig, "GPS kalitesi", height=160 + 110 * len(panels))


def plot_compass(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    from fla.analyzers.compass import field_strength

    m = log.mag
    if m is None:
        return None
    cur = (
        log.battery["current"]
        if log.battery is not None and "current" in log.battery
        else pd.Series(dtype=float)
    )
    has_current = bool(cur.abs().max() > 0.5)
    fig = _panels(*((0.65, 0.35) if has_current else (1.0,)))
    _line(fig, field_strength(m), "|B| pusula 1", PALETTE[0], row=1)
    for i, ex in enumerate(log.extra_mags, start=2):
        if {"mag_x", "mag_y", "mag_z"} <= set(ex.columns):
            _line(fig, field_strength(ex), f"|B| pusula {i}", PALETTE[i], row=1)
    fig.update_yaxes(title_text="mGauss", row=1, col=1)
    if has_current:
        _line(fig, cur, "Akım (A)", PALETTE[1], row=2)
        fig.update_yaxes(title_text="Akım (A)", row=2, col=1)
    _shade(fig, findings, ("MAG_",), "compass")
    return _finish(
        fig,
        "Pusula: manyetik alan büyüklüğü" + (" ve akım" if has_current else ""),
        height=420 if has_current else None,
    )


def plot_ekf(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    e = log.ekf
    if e is None:
        return None
    names = {"vel_ratio": "Hız", "pos_ratio": "Konum", "hgt_ratio": "İrtifa", "mag_ratio": "Pusula"}
    fig = go.Figure()
    for i, (col, tr) in enumerate(names.items()):
        if col in e:
            _line(fig, e[col], tr, PALETTE[i])
    _hline(fig, 1.0, "red sınırı", Severity.CRITICAL.color)
    _hline(fig, 0.5, "dikkat", Severity.WARNING.color)
    _shade(fig, findings, ("EKF_",), "ekf")
    return _finish(fig, "EKF innovation test oranları", "oran")


def plot_power(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    p = log.power
    if p is None or "vcc" not in p:
        return None
    fig = go.Figure()
    _line(fig, p["vcc"], "Vcc (V)", PALETTE[0])
    if "vservo" in p and p["vservo"].abs().max() > 0.5:
        _line(fig, p["vservo"], "VServo (V)", PALETTE[1])
    c = cfg.get("power", {})
    _hline(fig, float(c.get("vcc_min", 4.8)), "min", Severity.WARNING.color)
    _hline(fig, float(c.get("vcc_max", 5.5)), "maks", Severity.WARNING.color)
    _shade(fig, findings, ("PWR_",), "power")
    return _finish(fig, "Kart besleme voltajı", "V")


def local_xy(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """Enlem/boylamı (lat0, lon0) noktasına göre doğu/kuzey metreye çevirir (küçük alanlar için)."""
    r = 6371000.0
    e = np.radians(np.asarray(lon, dtype=float) - lon0) * r * np.cos(np.radians(lat0))
    n = np.radians(np.asarray(lat, dtype=float) - lat0) * r
    return e, n


def plot_path3d(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    """Kalkış noktasına göre 3B uçuş yolu; renk zamanı, kırmızı noktalar sorunlu anları gösterir."""
    g = log.gps
    alt = altitude_series(log)
    if g is None or alt is None or not {"lat", "lon"} <= set(g.columns):
        return None
    if "fix_type" in g:
        g = g[g["fix_type"].fillna(0) >= 3]
    g = g[(g["lat"].abs() > 1e-6) & (g["lon"].abs() > 1e-6)].dropna(subset=["lat", "lon"])
    if len(g) < 10:
        return None
    g = decimate(g, 3000)
    t = g.index.to_numpy(dtype=float)
    e, n = local_xy(
        g["lat"].to_numpy(), g["lon"].to_numpy(), float(g["lat"].iloc[0]), float(g["lon"].iloc[0])
    )
    z = np.interp(t, alt.index.to_numpy(dtype=float), alt.to_numpy(dtype=float))
    if np.ptp(e) + np.ptp(n) + np.ptp(z) < 0.5:
        return None
    hover = [
        f"t={ti:.1f} s<br>K {ni:.1f} m · D {ei:.1f} m<br>irtifa {zi:.1f} m"
        for ti, ni, ei, zi in zip(t, n, e, z, strict=True)
    ]
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=e, y=n, z=z, mode="lines", name="Uçuş yolu", text=hover, hoverinfo="text",
                               line={"color": t, "colorscale": "Viridis", "width": 5,
                                     "colorbar": {"title": "t (s)", "thickness": 12, "len": 0.6}}))  # fmt: skip
    fig.add_trace(go.Scatter3d(x=e, y=n, z=np.zeros_like(z), mode="lines", name="Yer izdüşümü",
                               line={"color": "#bbb", "width": 2}, hoverinfo="skip"))  # fmt: skip
    bad = np.zeros(len(t), dtype=bool)
    for f in findings:
        if f.severity == Severity.INFO or f.span is None or f.category == "anomaly":
            continue
        bad |= (t >= f.span[0]) & (t <= f.span[1])
    if bad.any():
        fig.add_trace(go.Scatter3d(x=e[bad], y=n[bad], z=z[bad], mode="markers", name="Sorunlu bölüm",
                                   marker={"size": 3, "color": "#d62728"}, hoverinfo="skip"))  # fmt: skip
    fig.add_trace(go.Scatter3d(x=[e[0]], y=[n[0]], z=[z[0]], mode="markers+text", text=["Başlangıç"],
                               textposition="bottom center", name="Başlangıç", marker={"size": 5, "color": "#2ca02c"}, showlegend=False))  # fmt: skip
    span = max(float(np.ptp(e)), float(np.ptp(n)), 1.0)
    aspect = {"x": max(float(np.ptp(e)) / span, 0.15), "y": max(float(np.ptp(n)) / span, 0.15),
              "z": min(max(float(np.ptp(z)) / span, 0.3), 1.0)}  # fmt: skip
    fig.update_layout(
        title={"text": "3B uçuş yolu (kalkış noktasına göre)", "x": 0.01, "font": {"size": 14}},
        height=520, margin={"l": 0, "r": 0, "t": 40, "b": 0}, template="plotly_white",
        legend={"orientation": "h", "y": 0.02},
        scene={"xaxis_title": "Doğu (m)", "yaxis_title": "Kuzey (m)", "zaxis_title": "İrtifa (m)",
               "aspectmode": "manual", "aspectratio": aspect},
    )  # fmt: skip
    return fig


def plot_anomaly(result: AnalysisResult) -> go.Figure | None:
    a = result.anomaly
    if not a or "series" not in a:
        return None
    s = a["series"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s["t"], y=s["score"], name="Anomali skoru", fill="tozeroy",
                             line={"color": "#9467bd"}))  # fmt: skip
    if "threshold" in a:
        _hline(fig, a["threshold"], "eşik", Severity.CRITICAL.color)
    _shade(fig, [f for f in result.findings if f.category == "anomaly"])
    return _finish(fig, f"ML anomali skoru ({a.get('model', '')})", "skor (0-1)")


PLOTS: dict[str, Callable[[FlightLog, list[Finding], dict[str, Any]], go.Figure | None]] = {
    "overview": plot_overview,
    "vibration": plot_vibration,
    "imu_fft": plot_imu_fft,
    "battery": plot_battery,
    "motors": plot_motors,
    "esc": plot_esc,
    "airspeed": plot_airspeed,
    "tecs": plot_tecs,
    "attitude": plot_attitude,
    "gps_quality": plot_gps,
    "compass": plot_compass,
    "ekf": plot_ekf,
    "power": plot_power,
    "path3d": plot_path3d,
}

PLOT_TITLES = {
    "overview": "Genel bakış",
    "vibration": "Titreşim",
    "imu_fft": "Titreşim spektrumu",
    "battery": "Batarya",
    "motors": "Motorlar",
    "esc": "ESC telemetrisi",
    "airspeed": "Hava hızı",
    "tecs": "TECS",
    "attitude": "Tutum",
    "gps_quality": "GPS",
    "compass": "Pusula",
    "ekf": "EKF",
    "power": "Güç",
    "path3d": "3B uçuş yolu",
    "anomaly": "Anomali",
}

NOT_TIME_PLOTS = ("imu_fft", "path3d")  # yatay ekseni zaman olmayan grafikler
TIME_PLOTS = tuple(k for k in PLOT_TITLES if k not in NOT_TIME_PLOTS)


def all_figures(result: AnalysisResult, cfg: dict[str, Any]) -> dict[str, go.Figure]:
    out: dict[str, go.Figure] = {}
    for key, fn in PLOTS.items():
        try:
            fig = fn(result.log, result.findings, cfg)
        except Exception:  # pragma: no cover - grafik hatası raporu bozmasın
            fig = None
        if fig is not None:
            out[key] = fig
    an = plot_anomaly(result)
    if an is not None:
        out["anomaly"] = an
    return out


def raw_plot(log: FlightLog, table: str, columns: list[str]) -> go.Figure | None:
    """Ham veri gezgini: herhangi bir tablodan seçili sütunlar."""
    df = log.table(table)
    if df is None and table in log.raw:
        df = log.raw[table]
        if "TimeUS" in df:
            df = df.set_index(df["TimeUS"] / 1e6)
    if df is None:
        return None
    fig = go.Figure()
    for i, col in enumerate(columns):
        if col in df:
            _line(fig, pd.to_numeric(df[col], errors="coerce"), col, PALETTE[i % len(PALETTE)])
    return _finish(fig, f"{table}: {', '.join(columns)}")
