"""PDF rapor: fpdf2 + matplotlib (saf Python; Windows/Linux'ta ek sistem kütüphanesi gerektirmez).

Türkçe karakterler için matplotlib ile birlikte gelen DejaVu Sans fontu kullanılır.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF

from fla import __version__
from fla.analyzers.util import altitude_series, fmt_time
from fla.config import load_config
from fla.models import AnalysisResult, Finding, Severity
from fla.narrative import build_narrative

SEV_RGB = {"info": (47, 126, 216), "warning": (230, 167, 0), "critical": (214, 39, 40)}


def _font_paths() -> tuple[str, str]:
    base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return str(base / "DejaVuSans.ttf"), str(base / "DejaVuSans-Bold.ttf")


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


class _PDF(FPDF):
    def __init__(self, title: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        reg, bold = _font_paths()
        self.add_font("DejaVu", "", reg)
        self.add_font("DejaVu", "B", bold)
        self.set_auto_page_break(auto=True, margin=15)
        self.report_title = title
        self.set_title(title)
        self.set_creator(f"flight-log-analyzer {__version__}")

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("DejaVu", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, self.report_title, align="L")
        self.ln(8)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, f"flight-log-analyzer {__version__} · sayfa {self.page_no()}", align="C")

    def h2(self, text: str) -> None:
        self.ln(2)
        self.set_font("DejaVu", "B", 13)
        self.set_text_color(22, 50, 92)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(30, 30, 30)

    def para(self, text: str, size: float = 10, style: str = "") -> None:
        self.set_font("DejaVu", style, size)
        self.multi_cell(0, 5, text, new_x="LMARGIN", new_y="NEXT")


def _fig_png(fig: Any) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _shade(ax: Any, findings: list[Finding], prefixes: tuple[str, ...]) -> None:
    for f in findings:
        if f.t_start is None or not f.code.startswith(prefixes) or f.severity is Severity.INFO:
            continue
        t1 = f.t_end if f.t_end is not None else f.t_start + 1
        ax.axvspan(f.t_start, t1, color=f.severity.color, alpha=0.15, lw=0)


def _charts(result: AnalysisResult, cfg: dict[str, Any]) -> list[tuple[str, io.BytesIO]]:
    log = result.log
    fs = result.findings
    out: list[tuple[str, io.BytesIO]] = []
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": 0.3})

    def new(title: str) -> tuple[Any, Any]:
        fig, ax = plt.subplots(figsize=(7.5, 2.4))
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
        ax.set_xlabel("Zaman (s)")
        return fig, ax

    alt = altitude_series(log)
    if alt is not None:
        fig, ax = new("Uçuş profili")
        ax.plot(alt.index, alt.values, lw=1.2, label="İrtifa (m)")
        for e in log.events:
            if e.get("type") in ("failsafe", "crash"):
                ax.axvline(e["t"], color="#d62728", lw=1)
            elif e.get("type") == "mode":
                ax.axvline(e["t"], color="#888", lw=0.6, ls="--")
                ax.text(e["t"], ax.get_ylim()[1], str(e.get("mode")), fontsize=6, rotation=30, va="bottom")
        _shade(ax, fs, ("EVT_",))
        ax.set_ylabel("m")
        out.append(("overview", _fig_png(fig)))
    if log.vibration is not None:
        fig, ax = new("Titreşim")
        for ax_name, col in (("X", "vibe_x"), ("Y", "vibe_y"), ("Z", "vibe_z")):
            if col in log.vibration:
                ax.plot(log.vibration.index, log.vibration[col], lw=0.8, label=ax_name)
        c = cfg.get("vibration", {})
        ax.axhline(float(c.get("warn", 30)), color="#e6a700", ls=":", lw=1)
        ax.axhline(float(c.get("critical", 60)), color="#d62728", ls=":", lw=1)
        _shade(ax, fs, ("VIB_",))
        ax.set_ylabel("m/s²")
        ax.legend(loc="upper right", fontsize=7)
        out.append(("vibration", _fig_png(fig)))
    if log.battery is not None and "voltage" in log.battery:
        fig, ax = new("Batarya")
        ax.plot(log.battery.index, log.battery["voltage"], lw=1, label="Voltaj (V)")
        ax.set_ylabel("V")
        if "current" in log.battery and log.battery["current"].abs().max() > 0.05:
            ax2 = ax.twinx()
            ax2.plot(log.battery.index, log.battery["current"], lw=0.7, color="#ff7f0e", label="Akım (A)")
            ax2.set_ylabel("A")
            ax2.grid(False)
        _shade(ax, fs, ("BAT_",))
        out.append(("battery", _fig_png(fig)))
    if log.motors is not None:
        fig, ax = new("Motor çıkışları (PWM)")
        for col in log.motors.columns:
            ax.plot(log.motors.index, log.motors[col], lw=0.7, label=col.upper())
        _shade(ax, fs, ("MOT_",))
        ax.legend(loc="upper right", fontsize=7, ncol=4)
        out.append(("motors", _fig_png(fig)))
    if log.attitude is not None:
        fig, ax = new("Roll: istenen vs gerçek")
        a = log.attitude
        if "des_roll" in a:
            ax.plot(a.index, a["des_roll"], lw=0.8, color="#999", ls="--", label="İstenen")
        ax.plot(a.index, a["roll"], lw=0.8, label="Gerçek")
        _shade(ax, fs, ("ATT_",))
        ax.set_ylabel("°")
        ax.legend(loc="upper right", fontsize=7)
        out.append(("attitude", _fig_png(fig)))
    if log.gps is not None and "nsats" in log.gps:
        fig, ax = new("GPS kalitesi")
        ax.plot(log.gps.index, log.gps["nsats"], lw=0.9, label="Uydu")
        if "hdop" in log.gps:
            ax2 = ax.twinx()
            ax2.plot(log.gps.index, np.clip(log.gps["hdop"], 0, 10), lw=0.8, color="#d62728", label="HDOP")
            ax2.set_ylabel("HDOP")
            ax2.grid(False)
        _shade(ax, fs, ("GPS_",))
        out.append(("gps", _fig_png(fig)))
    return out


def render_pdf(
    result: AnalysisResult, cfg: dict[str, Any] | None = None, llm_summary: str | None = None
) -> bytes:
    cfg = cfg or load_config()
    log = result.log
    name = Path(log.source_path).name
    pdf = _PDF(f"Uçuş Analiz Raporu — {name}")
    pdf.add_page()

    # ------------------------------------------------------------ başlık + skor
    pdf.set_fill_color(22, 50, 92)
    pdf.rect(0, 0, 210, 30, "F")
    pdf.set_xy(12, 8)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("DejaVu", "B", 18)
    pdf.cell(0, 8, "Uçuş Analiz Raporu", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(12)
    pdf.set_font("DejaVu", "", 9)
    sub = f"{name} · {log.autopilot} {log.vehicle_type} · {log.firmware_version or '-'}"
    if log.start_time_utc is not None:
        sub += f" · {log.start_time_utc.strftime('%Y-%m-%d %H:%M UTC')}"
    pdf.cell(0, 6, sub)
    pdf.set_text_color(30, 30, 30)
    pdf.set_xy(12, 36)
    r, g, b = _hex_rgb(result.score_color)
    pdf.set_font("DejaVu", "B", 30)
    pdf.set_text_color(r, g, b)
    pdf.cell(32, 14, str(result.score))
    pdf.set_font("DejaVu", "B", 12)
    pdf.cell(0, 14, f"/ 100   Sağlık skoru: {result.score_label}")
    pdf.ln(14)
    pdf.set_text_color(30, 30, 30)
    cnt = result.counts()
    pdf.para(f"Kritik: {cnt['critical']}   Uyarı: {cnt['warning']}   Bilgi: {cnt['info']}", 10)
    s = result.summary
    stats = [f"Log süresi {fmt_time(s.get('total_duration_s'))}", f"havada {fmt_time(s.get('airborne_s'))}"]
    if s.get("max_alt_m") is not None:
        stats.append(f"maks irtifa {s['max_alt_m']:.0f} m")
    if s.get("max_speed_mps") is not None:
        stats.append(f"maks hız {s['max_speed_mps']:.1f} m/s")
    if s.get("distance_m") is not None:
        stats.append(f"mesafe {s['distance_m']:.0f} m")
    pdf.para(" · ".join(stats), 9)

    # ------------------------------------------------------------ özet
    nar = build_narrative(result)
    pdf.h2("Özet")
    if llm_summary:
        pdf.para(llm_summary, 10)
    else:
        pdf.para(nar["general"], 10)

    # ------------------------------------------------------------ bulgular
    shown_recs: dict[str, str] = {}

    def finding_block(f: Finding) -> None:
        if pdf.get_y() > 265:
            pdf.add_page()
        rr, gg, bb = SEV_RGB[f.severity.value]
        pdf.set_fill_color(rr, gg, bb)
        y = pdf.get_y()
        pdf.rect(pdf.l_margin, y, 1.6, 5.5, "F")
        pdf.set_x(pdf.l_margin + 3)
        pdf.set_font("DejaVu", "B", 10)
        pdf.set_text_color(rr, gg, bb)
        pdf.cell(18, 5.5, f.severity.label_tr)
        pdf.set_text_color(30, 30, 30)
        when = f"  [{fmt_time(f.t_start)}]" if f.t_start is not None else ""
        pdf.multi_cell(0, 5.5, f"{f.title}  ({f.code}){when}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin + 3)
        pdf.set_font("DejaVu", "", 9)
        pdf.multi_cell(0, 4.6, f.description, new_x="LMARGIN", new_y="NEXT")
        if f.recommendation:
            pdf.set_x(pdf.l_margin + 3)
            pdf.set_font("DejaVu", "", 9)
            pdf.set_text_color(31, 78, 140)
            if f.recommendation in shown_recs:
                rec = f"“{shown_recs[f.recommendation]}” bulgusundaki öneriyle aynı."
            else:
                rec = f.recommendation
                shown_recs[f.recommendation] = f.title
            pdf.multi_cell(0, 4.6, "**Ne yapmalı:** " + rec.replace("**", ""), new_x="LMARGIN", new_y="NEXT",
                           markdown=True)  # fmt: skip
            pdf.set_text_color(30, 30, 30)
        pdf.ln(2)

    pdf.h2(f"Bulgular ({len(result.health_findings)})")
    if not result.health_findings:
        pdf.para("Bulgu yok — uçuş verisi tüm kontrollerden geçti.", 10)
    for f in result.health_findings:
        finding_block(f)

    if result.security:
        pdf.h2(f"Güvenlik Değerlendirmesi — risk: {result.security['risk_level']}")
        pdf.para(result.security.get("note", ""), 8.5)
        if not result.security_findings:
            pdf.para("Saldırı veya yetkisiz müdahale belirtisi bulunmadı.", 10)
        for f in result.security_findings:
            finding_block(f)

    if result.anomaly:
        pdf.h2(f"ML Anomali Tespiti ({result.anomaly.get('model', '')})")
        pdf.para(
            f"{result.anomaly.get('n_windows', 0)} pencere incelendi; eşik üstü oran "
            f"%{100 * result.anomaly.get('anomaly_fraction', 0):.1f}. ML bulguları sağlık skoruna dahil edilmez."
            + (
                f" Modelin eğitim verisi: {result.anomaly['training']}."
                if result.anomaly.get("training")
                else ""
            ),
            8.5,
        )
        for f in result.anomaly_findings:
            finding_block(f)

    pdf.h2("Önerilen adımlar")
    for i, rec in enumerate(nar["recommendations"], 1):
        pdf.para(f"{i}. {rec}", 9)

    # ------------------------------------------------------------ grafikler
    charts = _charts(result, cfg)
    if charts:
        pdf.add_page()
        pdf.h2("Grafikler")
        for _, buf in charts:
            if pdf.get_y() > 230:
                pdf.add_page()
            pdf.image(buf, x=pdf.l_margin, w=186)
            pdf.ln(2)

    # ------------------------------------------------------------ zaman çizelgesi
    tl = s.get("timeline", [])
    if tl:
        pdf.h2("Zaman çizelgesi")
        pdf.set_font("DejaVu", "", 9)
        for e in tl[:80]:
            pdf.cell(22, 5, fmt_time(e["t"]))
            pdf.multi_cell(0, 5, str(e.get("text", "")), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def write_pdf(result: AnalysisResult, path: str | Path, **kwargs: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(render_pdf(result, **kwargs))
    return p
