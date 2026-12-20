"""Plotly grafikleri. Her fonksiyon bir ``go.Figure`` (veya veri yoksa ``None``) döndürür.

Bulguların zaman aralıkları grafiklerde önem seviyesine göre renkli bantlarla
gösterilir; crash varsa öncesindeki 10 saniye vurgulanır.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fla.analyzers.util import altitude_series, batch_spectrum, dominant_peak, peak_in_spectrum, sample_rate
from fla.models import AnalysisResult, Finding, FlightLog, Severity

MAX_POINTS = 4000
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
           "#bcbd22", "#17becf", "#393b79", "#637939"]  # fmt: skip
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


def _line(fig: go.Figure, s: pd.Series, name: str, color: str | None = None, row: int | None = None,
          dash: str | None = None, width: float = 1.4, secondary_y: bool | None = None) -> None:  # fmt: skip
    s = decimate(s.dropna())
    trace = go.Scatter(
        x=s.index.to_numpy(), y=s.to_numpy(), name=name, mode="lines",
        line={"color": color, "width": width, "dash": dash},
    )  # fmt: skip
    kw: dict[str, Any] = {}
    if row is not None:
        kw.update(row=row, col=1)
    if secondary_y is not None:
        kw["secondary_y"] = secondary_y
    fig.add_trace(trace, **kw)


def _shade(fig: go.Figure, findings: list[Finding], codes_prefix: tuple[str, ...] | None = None,
           hint: str | None = None) -> None:  # fmt: skip
    labelled: list[float] = []  # etiket konulan başlangıç zamanları (üst üste binmeyi önlemek için)
    sel = []
    for f in findings:
        if f.t_start is None:
            continue
        if hint and hint not in f.plot_hint and not (codes_prefix and f.code.startswith(codes_prefix)):
            continue
        sel.append(f)
    starts = [float(f.t_start) for f in sel if f.t_start is not None]
    ends = [float(f.t_end if f.t_end is not None else f.t_start) for f in sel if f.t_start is not None]
    span = max(ends) - min(starts) if starts else 0.0
    min_gap = max(span * 0.08, 3.0)
    for f in sel:
        assert f.t_start is not None
        t1 = f.t_end if f.t_end is not None else f.t_start + 1.0
        # Aynı bölgede birden fazla bulgu varsa yalnızca ilkinin kodunu yaz; diğerleri gölge olarak kalır
        show = all(abs(f.t_start - x) > min_gap for x in labelled)
        if show:
            labelled.append(f.t_start)
        ann: dict[str, Any] = (
            {"annotation_text": f.code, "annotation_position": "top left", "annotation_font_size": 9}
            if show
            else {}
        )
        fig.add_vrect(
            x0=f.t_start, x1=max(t1, f.t_start + 0.5), fillcolor=f.severity.color,
            opacity=0.08 if f.severity is not Severity.CRITICAL else 0.13, line_width=0, **ann,
        )  # fmt: skip


def _hline(fig: go.Figure, y: float, text: str, color: str, row: int | None = None) -> None:
    kw: dict[str, Any] = {"row": row, "col": 1} if row else {}
    fig.add_hline(y=y, line_dash="dot", line_color=color, line_width=1, annotation_text=text,
                  annotation_font_size=9, annotation_position="top right", **kw)  # fmt: skip


def _finish(fig: go.Figure, title: str, ytitle: str = "", height: int | None = None) -> go.Figure:
    fig.update_layout(title={"text": title, "x": 0.01, "font": {"size": 14}}, **LAYOUT)
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(title_text="Zaman (s)", showgrid=True, gridcolor="#eee")
    if ytitle:
        fig.update_yaxes(title_text=ytitle)
    return fig


# ---------------------------------------------------------------------- grafikler
def plot_overview(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    alt = altitude_series(log)
    if alt is None:
        return None
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    _line(fig, alt, "İrtifa (m)", PALETTE[0], width=2, secondary_y=False)
    if log.gps is not None and "speed" in log.gps:
        _line(fig, log.gps["speed"], "Yer hızı (m/s)", PALETTE[1], secondary_y=True)
    ymax = float(np.nanmax(alt)) if len(alt) else 1.0
    for e in log.events:
        typ = e.get("type")
        if typ not in ("mode", "failsafe", "crash", "arm", "disarm"):
            continue
        color = {
            "mode": "#555",
            "failsafe": "#d62728",
            "crash": "#d62728",
            "arm": "#2ca02c",
            "disarm": "#2ca02c",
        }[typ]
        label = e.get("mode") if typ == "mode" else {"failsafe": "FAILSAFE", "crash": "CRASH", "arm": "ARM",
                                                       "disarm": "DISARM"}[typ]  # fmt: skip
        fig.add_vline(
            x=e["t"], line_width=1, line_dash="dash" if typ == "mode" else "solid", line_color=color
        )
        fig.add_annotation(x=e["t"], y=ymax, text=str(label), showarrow=False, yshift=10, textangle=-30,
                           font={"size": 9, "color": color})  # fmt: skip
    for f in findings:
        if f.code == "EVT_CRASH" and f.t_start is not None:
            fig.add_vrect(x0=f.t_start, x1=f.t_end, fillcolor="#d62728", opacity=0.12, line_width=0,
                          annotation_text="crash öncesi 10 sn", annotation_font_size=9)  # fmt: skip
    fig.update_yaxes(title_text="İrtifa (m)", secondary_y=False)
    vmax = 1.0
    if log.gps is not None and "speed" in log.gps and log.gps["speed"].notna().any():
        vmax = max(1.0, float(np.nanpercentile(log.gps["speed"], 99.5)) * 1.15)
    fig.update_yaxes(title_text="Hız (m/s)", secondary_y=True, showgrid=False, range=[0, vmax])
    fig.update_yaxes(rangemode="tozero", secondary_y=False)
    return _finish(fig, "Uçuş profili ve olaylar", height=380)


def plot_vibration(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    v = log.vibration
    if v is None:
        return None
    clip_cols = [c for c in v.columns if c.startswith("clip_")]
    fig = make_subplots(rows=2 if clip_cols else 1, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28]
                        if clip_cols else None, vertical_spacing=0.06)  # fmt: skip
    for i, ax in enumerate("xyz"):
        if f"vibe_{ax}" in v:
            _line(fig, v[f"vibe_{ax}"], f"Titreşim {ax.upper()}", PALETTE[i], row=1)
    c = cfg.get("vibration", {})
    _hline(fig, float(c.get("warn", 30)), "uyarı", Severity.WARNING.color, row=1)
    _hline(fig, float(c.get("critical", 60)), "kritik", Severity.CRITICAL.color, row=1)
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
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.07)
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
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.07)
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

    fmin = float(cfg.get("vibration", {}).get("fft_min_freq_hz", 20))
    fig = go.Figure()
    pk = None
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
        spz = batch_spectrum(batch, "acc_z")
        pk = peak_in_spectrum(spz[0], spz[1], fmin, fs / 2 * 0.98) if spz is not None else None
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
        pk = dominant_peak(imu["acc_z"].to_numpy(dtype=float), fs, fmin, fs / 2) if "acc_z" in imu else None
    if pk:
        fig.add_vline(x=pk["freq"], line_dash="dot", line_color="#d62728",
                      annotation_text=f"{pk['freq']:.0f} Hz", annotation_font_size=10)  # fmt: skip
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

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    _line(fig, b["voltage"], "Voltaj (V)", PALETTE[0], width=1.8, secondary_y=False)
    if "current" in b and b["current"].abs().max() > 0.05:
        _line(fig, b["current"], "Akım (A)", PALETTE[1], secondary_y=True)
    cells = estimate_cells(log, cfg)
    if cells:
        c = cfg.get("battery", {})
        _hline(fig, float(c.get("cell_warn_v", 3.5)) * cells, f"{cells}S uyarı", Severity.WARNING.color)
        _hline(fig, float(c.get("cell_critical_v", 3.3)) * cells, f"{cells}S kritik", Severity.CRITICAL.color)
    _shade(fig, findings, ("BAT_",), "battery")
    fig.update_yaxes(title_text="Voltaj (V)", secondary_y=False)
    fig.update_yaxes(title_text="Akım (A)", secondary_y=True, showgrid=False)
    return _finish(fig, "Batarya")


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
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if "nsats" in g:
        _line(fig, g["nsats"], "Uydu sayısı", PALETTE[0], secondary_y=False)
    if "fix_type" in g:
        _line(fig, g["fix_type"], "Fix tipi", PALETTE[2], secondary_y=False, dash="dot")
    if "hdop" in g:
        _line(fig, g["hdop"].clip(upper=10), "HDOP", PALETTE[3], secondary_y=True)
    c = cfg.get("gps", {})
    _hline(fig, float(c.get("min_sats_warn", 6)), "min uydu", Severity.WARNING.color)
    _shade(fig, findings, ("GPS_", "SEC_GPS", "SEC_SAT"), "gps_quality")
    fig.update_yaxes(title_text="Uydu / fix", secondary_y=False)
    fig.update_yaxes(title_text="HDOP", secondary_y=True, showgrid=False)
    return _finish(fig, "GPS kalitesi")


def plot_compass(log: FlightLog, findings: list[Finding], cfg: dict[str, Any]) -> go.Figure | None:
    from fla.analyzers.compass import field_strength

    m = log.mag
    if m is None:
        return None
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    _line(fig, field_strength(m), "|B| pusula 1", PALETTE[0], secondary_y=False)
    for i, ex in enumerate(log.extra_mags, start=2):
        if {"mag_x", "mag_y", "mag_z"} <= set(ex.columns):
            _line(fig, field_strength(ex), f"|B| pusula {i}", PALETTE[i], secondary_y=False)
    if log.battery is not None and "current" in log.battery and log.battery["current"].abs().max() > 0.5:
        _line(fig, log.battery["current"], "Akım (A)", PALETTE[1], secondary_y=True, dash="dot")
    _shade(fig, findings, ("MAG_",), "compass")
    fig.update_yaxes(title_text="mGauss", secondary_y=False)
    fig.update_yaxes(title_text="Akım (A)", secondary_y=True, showgrid=False)
    return _finish(fig, "Pusula: manyetik alan büyüklüğü ve akım")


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
    _hline(fig, float(c.get("vcc_max", 5.3)), "maks", Severity.WARNING.color)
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
        if f.severity == Severity.INFO or f.t_start is None or f.category == "anomaly":
            continue
        end = f.t_end if f.t_end is not None else f.t_start + 1.0
        bad |= (t >= f.t_start) & (t <= end)
    if bad.any():
        fig.add_trace(go.Scatter3d(x=e[bad], y=n[bad], z=z[bad], mode="markers", name="Sorunlu bölüm",
                                   marker={"size": 3, "color": "#d62728"}, hoverinfo="skip"))  # fmt: skip
    fig.add_trace(go.Scatter3d(x=[e[0]], y=[n[0]], z=[z[0]], mode="markers+text", text=["Başlangıç"],
                               name="Başlangıç", marker={"size": 5, "color": "#2ca02c"}, showlegend=False))  # fmt: skip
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
