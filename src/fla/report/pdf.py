"""PDF rapor: fpdf2 + matplotlib (saf Python; Windows/Linux'ta ek sistem kütüphanesi gerektirmez).

Türkçe karakterler için matplotlib ile birlikte gelen DejaVu Sans fontu kullanılır.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
from fpdf import FPDF
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from fla import __version__
from fla.analyzers.util import altitude_series, fmt_span, fmt_time, vibration_limits
from fla.config import load_config
from fla.models import AnalysisResult, Finding, Severity
from fla.narrative import build_narrative, ml_note, same_advice
from fla.report.plots import EVENTS, bands, decimate, event_marks

SEV_RGB = {"info": (47, 126, 216), "warning": (230, 167, 0), "critical": (214, 39, 40)}
MAX_TIMELINE = 80  # zaman çizelgesinde en fazla satır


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
        self.cell(0, 6, _fit(self, self.report_title, self.epw), align="L")
        self.ln(8)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, f"flight-log-analyzer {__version__} · sayfa {self.page_no()}", align="C")

    def need(self, height: float) -> None:
        """Sayfada bu kadar (mm) yer kalmadıysa yeni sayfaya geçer."""
        if self.will_page_break(height) and height < self.eph:
            self.add_page()

    def height_of(self, text: str, width: float, line: float, size: float, style: str = "") -> float:
        self.set_font("DejaVu", style, size)
        height: Any = self.multi_cell(width, line, text, align="L", dry_run=True, output="HEIGHT")
        return float(height)

    def h2(self, text: str, keep: float = 25.0) -> None:
        """Bölüm başlığı; ``keep`` mm'lik içerik başlıkla aynı sayfada kalır."""
        self.need(10 + keep)
        self.ln(2)
        self.set_font("DejaVu", "B", 13)
        self.set_text_color(22, 50, 92)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(30, 30, 30)

    def para(self, text: str, size: float = 10, style: str = "") -> None:
        self.set_font("DejaVu", style, size)
        self.multi_cell(0, 5, text, align="L", new_x="LMARGIN", new_y="NEXT")


def _fit(pdf: FPDF, text: str, width: float) -> str:
    """Metni ``width`` mm'ye sığdırır: sığmayan metnin ortası "…" olur, başı ve sonu (dosya uzantısı) görünür kalır."""
    if pdf.get_string_width(text) <= width:
        return text

    def cut(keep: int) -> str:
        tail = keep // 3
        return text[: keep - tail] + "…" + text[len(text) - tail :]

    lo, hi = 0, len(text)
    while lo < hi:  # sığan en uzun kısaltma
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if pdf.get_string_width(cut(mid)) <= width else (lo, mid - 1)
    return cut(lo)


def _shade(ax: Any, findings: list[Finding], prefixes: tuple[str, ...]) -> None:
    shown = [
        f for f in findings if f.severity is not Severity.INFO and f.code.startswith((*prefixes, "EVT_CRASH"))
    ]
    for (t0, t1), group in bands(shown).items():
        ax.axvspan(t0, t1, color=group[0].severity.color, alpha=0.15, lw=0)


def _charts(result: AnalysisResult, cfg: dict[str, Any]) -> list[io.BytesIO]:
    log = result.log
    out: list[io.BytesIO] = []

    def new(title: str, *ylabels: str, shade: tuple[str, ...] = ()) -> tuple[Any, list[Any]]:
        # pyplot genel durum tutar: çağıranın (Jupyter) arka ucunu ve ayarlarını değiştirir, web sunucusunun
        # eş zamanlı isteklerinde şekilleri karıştırabilir. Bu yüzden şekil doğrudan oluşturulur.
        height = 2.3 if len(ylabels) == 1 else 3.1
        fig = Figure(figsize=(7.5, height))
        FigureCanvasAgg(fig)
        axes = list(fig.subplots(len(ylabels), 1, sharex=True, squeeze=False)[:, 0])
        # sabit kenar boşluğu: alt alta gelen grafiklerin zaman eksenleri hizalı durur
        fig.subplots_adjust(left=0.09, right=0.985, top=1 - 0.27 / height, bottom=0.42 / height, hspace=0.12)
        axes[0].set_title(title, loc="left", fontsize=9, fontweight="bold")
        axes[-1].set_xlabel("Zaman (s)", fontsize=8)
        for ax, ylabel in zip(axes, ylabels, strict=True):
            ax.set_ylabel(ylabel, fontsize=8)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)
            _shade(ax, result.findings, shade)
        if log.duration_s > 0:
            axes[0].set_xlim(0, log.duration_s)
        return fig, axes

    def line(ax: Any, s: pd.Series, **kw: Any) -> None:
        s = decimate(s.dropna())
        ax.plot(s.index, s.to_numpy(), **{"lw": 0.9, **kw})

    def done(fig: Any, legend: Any = None) -> None:
        if legend is not None:  # göstergeyi çizgilerin üstüne değil, başlık satırının sağına koy
            legend.legend(loc="lower right", bbox_to_anchor=(1.0, 0.97), ncol=8, fontsize=7, frameon=False)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130)
        buf.seek(0)
        out.append(buf)

    alt = altitude_series(log)
    if alt is not None and alt.notna().any():
        fig, (ax,) = new("Uçuş profili", "İrtifa (m)", shade=("EVT_", "SENSOR_BARO"))
        line(ax, alt, lw=1.2, zorder=4)  # olay yazılarının zemininin önünde
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.45 * (hi - lo))  # olay etiketleri çizginin üstünde kalsın
        for e in log.events:
            if e.get("type") in EVENTS:
                ax.axvline(
                    e["t"], color=EVENTS[e["type"]][1], lw=0.7, ls="--" if e["type"] == "mode" else "-"
                )
        for m in event_marks(log, min_gap_s=0.03 * (log.duration_s or 1.0)):
            # çizginin sağında; altından geçen komşu olay çizgileri yazıyı bozmasın diye zemini açık
            ax.annotate(m.label, (m.t, 0.97), xycoords=ax.get_xaxis_transform(), xytext=(2, 0),
                        textcoords="offset points", fontsize=6, rotation=90, ha="left", va="top", color=m.color,
                        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.4})  # fmt: skip
        done(fig)
    if log.vibration is not None:
        fig, (ax,) = new("Titreşim", "m/s²", shade=("VIB_", "SENSOR_ACCEL"))
        for name, col in (("X", "vibe_x"), ("Y", "vibe_y"), ("Z", "vibe_z")):
            if col in log.vibration:
                line(ax, log.vibration[col], label=name)
        warn, crit = vibration_limits(log.autopilot, cfg)
        ax.axhline(warn, color="#e6a700", ls=":", lw=1, label="uyarı")
        ax.axhline(crit, color="#d62728", ls=":", lw=1, label="kritik")
        done(fig, ax)
    b = log.battery
    if b is not None and "voltage" in b:
        has_current = "current" in b and b["current"].abs().max() > 0.05
        fig, axes = new("Batarya", "Voltaj (V)", *(["Akım (A)"] if has_current else []), shade=("BAT_",))
        line(axes[0], b["voltage"], lw=1.1)
        if has_current:
            line(axes[1], b["current"], color="#ff7f0e")
        done(fig)
    if log.motors is not None:
        fig, (ax,) = new("Motor çıkışları", "PWM (µs)", shade=("MOT_",))
        for col in log.motors.columns:
            line(ax, log.motors[col], lw=0.7, label=col.upper())
        done(fig, ax)
    a = log.attitude
    shown = [(n, c) for n, c in (("Roll (°)", "roll"), ("Pitch (°)", "pitch")) if a is not None and c in a]
    if a is not None and shown:
        fig, axes = new("Tutum: istenen ve gerçekleşen", *(n for n, _ in shown),
                        shade=("ATT_", "SENSOR_ACCEL", "SENSOR_GYRO"))  # fmt: skip
        for ax, (_, col) in zip(axes, shown, strict=True):
            if f"des_{col}" in a:
                line(ax, a[f"des_{col}"], color="#999", ls="--", label="İstenen")
            line(ax, a[col], color="#1f77b4", label="Gerçek")
        done(fig, axes[0])
    g = log.gps
    if g is not None and "nsats" in g:
        has_hdop = "hdop" in g and g["hdop"].notna().any()
        fig, axes = new("GPS kalitesi", "Uydu", *(["HDOP"] if has_hdop else []), shade=("GPS_",))
        line(axes[0], g["nsats"])
        if has_hdop:
            line(axes[1], g["hdop"].clip(0, 10), color="#d62728")
        done(fig)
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
    pdf.rect(0, 0, pdf.w, 34, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_y(7)
    pdf.set_font("DejaVu", "B", 18)
    pdf.cell(0, 9, "Uçuş Analiz Raporu", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 10)
    pdf.cell(0, 6, _fit(pdf, name, pdf.epw), new_x="LMARGIN", new_y="NEXT")
    sub = [log.vehicle_label, log.firmware_version or "sürüm bilinmiyor", log.board or ""]
    if log.start_time_utc is not None:
        sub.append(log.start_time_utc.strftime("%Y-%m-%d %H:%M UTC"))
    pdf.set_font("DejaVu", "", 9)
    pdf.cell(0, 5, _fit(pdf, " · ".join(x for x in sub if x), pdf.epw))
    pdf.set_y(39)
    pdf.set_font("DejaVu", "B", 30)
    pdf.set_text_color(*_hex_rgb(result.score_color))
    pdf.cell(pdf.get_string_width(str(result.score)) + 3, 14, str(result.score))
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
    shown_recs: dict[str, Finding] = {}
    indent, label_w = 3.0, 18.0

    def texts(f: Finding) -> tuple[str, str]:
        when = f"  [{fmt_span(f.t_start, f.t_end)}]" if f.t_start is not None else ""
        rec = f.recommendation
        if rec and shown_recs.get(rec, f) is not f:
            rec = same_advice(shown_recs[rec].title, f.title)
        return f"{f.title}  ({f.code}){when}", rec

    def block_height(f: Finding) -> float:
        title, rec = texts(f)
        width = pdf.epw - indent
        h = pdf.height_of(title, width - label_w, 5.5, 10, "B") + pdf.height_of(f.description, width, 4.6, 9)
        return h + (pdf.height_of("Ne yapmalı: " + rec, width, 4.6, 9, "B") if rec else 0.0) + 2

    def finding_block(f: Finding) -> None:
        pdf.need(block_height(f))  # başlık, açıklama ve öneri aynı sayfada kalır
        title, rec = texts(f)
        rgb = SEV_RGB[f.severity.value]
        pdf.set_fill_color(*rgb)
        pdf.rect(pdf.l_margin, pdf.get_y(), 1.6, 5.5, "F")
        pdf.set_x(pdf.l_margin + indent)
        pdf.set_font("DejaVu", "B", 10)
        pdf.set_text_color(*rgb)
        pdf.cell(label_w, 5.5, f.severity.label_tr)
        pdf.set_text_color(30, 30, 30)
        pdf.multi_cell(0, 5.5, title, align="L", new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(pdf.l_margin + indent)
        pdf.set_font("DejaVu", "", 9)
        pdf.multi_cell(0, 4.6, f.description, align="L", new_x="LMARGIN", new_y="NEXT")
        if rec:
            shown_recs.setdefault(f.recommendation, f)
            pdf.set_x(pdf.l_margin + indent)
            pdf.set_text_color(31, 78, 140)
            pdf.multi_cell(0, 4.6, "**Ne yapmalı:** " + rec.replace("**", ""), align="L", new_x="LMARGIN",
                           new_y="NEXT", markdown=True)  # fmt: skip
            pdf.set_text_color(30, 30, 30)
        pdf.ln(2)

    def section(title: str, intro: str, findings: list[Finding], empty: str = "") -> None:
        intro_h = pdf.height_of(intro, pdf.epw, 5, 8.5) if intro else 0.0
        pdf.h2(title, keep=intro_h + (block_height(findings[0]) if findings else 6.0))
        if intro:
            pdf.para(intro, 8.5)
        if not findings and empty:
            pdf.para(empty, 10)
        for f in findings:
            finding_block(f)

    section(f"Bulgular ({len(result.health_findings)})", "", result.health_findings,
            "Bulgu yok — uçuş verisi tüm kontrollerden geçti.")  # fmt: skip
    if result.security:
        section(f"Güvenlik Değerlendirmesi — risk: {result.security['risk_level']}", result.security.get("note", ""),
                result.security_findings, "Saldırı veya yetkisiz müdahale belirtisi bulunmadı.")  # fmt: skip
    if result.anomaly:
        section(f"ML Anomali Tespiti ({result.anomaly.get('model', '')})", ml_note(result), result.anomaly_findings,
                "Normal uçuşlardan sapan bölüm bulunmadı.")  # fmt: skip

    pdf.h2("Önerilen adımlar")
    for i, rec in enumerate(nar["recommendations"], 1):
        pdf.para(f"{i}. {rec}", 9)

    # ------------------------------------------------------------ zaman çizelgesi
    tl = s.get("timeline", [])
    if tl:
        pdf.h2("Zaman çizelgesi")
        pdf.set_font("DejaVu", "", 9)
        for e in tl[:MAX_TIMELINE]:
            pdf.cell(22, 5, fmt_time(e["t"]))
            pdf.multi_cell(0, 5, str(e.get("text", "")), align="L", new_x="LMARGIN", new_y="NEXT")
        if len(tl) > MAX_TIMELINE:
            pdf.para(f"… ve {len(tl) - MAX_TIMELINE} olay daha (tamamı HTML raporda).", 9)

    # ------------------------------------------------------------ grafikler
    charts = _charts(result, cfg)
    if charts:
        pdf.add_page()
        pdf.h2("Grafikler")
        for buf in charts:
            pdf.image(buf, x=pdf.l_margin, w=pdf.epw)
            pdf.ln(2)
    return bytes(pdf.output())


def write_pdf(result: AnalysisResult, path: str | Path, **kwargs: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(render_pdf(result, **kwargs))
    return p
