"""HTML/PDF rapor, grafik ve harita testleri."""

from __future__ import annotations

from pathlib import Path

import pytest

from fla.config import load_config


@pytest.mark.parametrize("name", ["high_vibration", "gps_spoofing", "crash", "normal_mission"])
def test_html_report(name: str, analyzed, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from fla.report.html import render_html, write_html

    r = analyzed(name)
    html = render_html(r, offline=False)
    assert html.startswith("<!DOCTYPE html>") and "</html>" in html
    assert 'src="https://cdn.plot.ly' in html
    for f in r.findings:
        assert f.code in html
    assert "Sağlık" in html or "skor" in html.lower()
    if r.security_findings:
        assert "Güvenlik" in html
    p = write_html(r, tmp_path / "r.html", offline=True)
    text = p.read_text(encoding="utf-8")
    assert 'src="https://cdn.plot.ly' not in text and len(text) > 1_000_000  # plotly.js gömülü (çevrimdışı)


def test_html_with_llm_and_escaping(analyzed) -> None:  # type: ignore[no-untyped-def]
    from fla.report.html import render_html

    r = analyzed("normal_hover")
    html = render_html(r, llm_summary="<script>alert(1)</script> özet", llm_model="test", offline=False)
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html


def test_pdf_report(analyzed, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from fla.report.pdf import render_pdf, write_pdf

    data = render_pdf(analyzed("high_vibration"), llm_summary="Kısa özet: ğüşiöç")
    assert data[:5] == b"%PDF-" and len(data) > 20_000
    p = write_pdf(analyzed("gps_spoofing"), tmp_path / "x.pdf")
    assert p.stat().st_size > 20_000


def test_all_figures(analyzed) -> None:  # type: ignore[no-untyped-def]
    from fla.report.plots import PLOT_TITLES, all_figures, decimate, raw_plot

    r = analyzed("normal_mission")
    figs = all_figures(r, load_config())
    assert {
        "overview",
        "vibration",
        "battery",
        "motors",
        "attitude",
        "gps_quality",
        "compass",
        "ekf",
        "power",
    } <= set(figs)
    assert set(figs) <= set(PLOT_TITLES)
    for fig in figs.values():
        for tr in fig.data:
            assert len(tr.x) <= 12_000  # seyreltme (decimation) çalışmalı
    assert raw_plot(r.log, "battery", ["voltage", "current"]) is not None
    assert raw_plot(r.log, "yok", ["a"]) is None
    import pandas as pd

    s = pd.Series(range(100_000), index=[i / 100 for i in range(100_000)], dtype=float)
    assert len(decimate(s, 2000)) <= 4000


def test_maps(analyzed) -> None:  # type: ignore[no-untyped-def]
    from fla.report.maps import flight_map, map_html

    m = flight_map(analyzed("gps_glitch"))
    assert m is not None
    html = map_html(m)
    assert "leaflet" in html.lower() and "GPS_JUMP" in html
    assert map_html(None) == ""
    from fla.models import AnalysisResult, FlightLog

    empty = AnalysisResult(log=FlightLog("x", "ardupilot", "copter"), findings=[], score=100, summary={})
    assert flight_map(empty) is None


def test_map_explains_itself_without_internet(analyzed) -> None:  # type: ignore[no-untyped-def]
    """Harita kitaplığı internetten gelir; yüklenemezse boş kutu veya folium'un not defteri iletisi görünmemeli."""
    from fla.report.maps import flight_map, map_html

    html = map_html(flight_map(analyzed("normal_mission")))
    assert html.startswith("<iframe") and "Trust" not in html
    assert "Harita yüklenemedi" in html and "typeof L" in html


def test_map_escapes_log_text(analyzed) -> None:  # type: ignore[no-untyped-def]
    import copy

    from fla.report.maps import flight_map, map_html

    r = copy.copy(analyzed("normal_mission"))
    r.log = copy.copy(r.log)
    r.log.events = [*r.log.events, {"t": 30.0, "type": "failsafe", "text": "<img src=x onerror=alert(1)>"}]
    html = map_html(flight_map(r))
    assert "<img src=x onerror" not in html


def test_package_data_not_gitignored() -> None:
    """Paket veri dosyaları (.gitignore'daki *.html gibi kurallara takılıp) wheel dışında kalmamalı."""
    import subprocess

    import fla

    root = Path(fla.__file__).parent
    data = [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix not in {".py", ".pyc"} and "__pycache__" not in p.parts
    ]
    assert data, "paket veri dosyası bulunamadı"
    try:
        out = subprocess.run(
            ["git", "check-ignore", *[str(p) for p in data]],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        pytest.skip("git yok")
    if out.returncode == 128:
        pytest.skip("git deposu değil")
    assert out.stdout.strip() == "", f"Yok sayılan paket dosyaları: {out.stdout}"


def test_figures_do_not_use_webgl(analyzed) -> None:  # type: ignore[no-untyped-def]
    """Tarayıcılar ~16 WebGL bağlamına izin verir; fazlası en eski grafikleri boşaltır.
    Bu yüzden 2B grafikler SVG (Scatter) olmalı; tek WebGL kullanıcısı 3B uçuş yolu."""
    from fla.config import load_config
    from fla.report.plots import all_figures

    figs = all_figures(analyzed("normal_mission"), load_config())
    assert "path3d" in figs
    gl = [k for k, f in figs.items() for tr in f.data if tr.type in ("scattergl", "heatmapgl")]
    assert not gl, gl
    n3d = sum(1 for f in figs.values() for tr in f.data if tr.type == "scatter3d")
    assert n3d >= 2  # yol + yer izdüşümü


def test_path3d_none_without_gps() -> None:
    from fla.models import FlightLog
    from fla.report.plots import plot_path3d

    assert plot_path3d(FlightLog("x", "ardupilot", "copter"), [], {}) is None


def test_repeated_recommendations_reference_first(analyzed, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from fla.report.html import render_html

    r = analyzed("high_vibration")
    recs = [f.recommendation for f in r.findings]
    assert len(recs) != len(set(recs)), "senaryoda tekrar eden öneri olmalı (VIB_HIGH_X/Y/Z)"
    html = render_html(r, cfg=load_config(), offline=False)
    first = next(f for f in r.findings if recs.count(f.recommendation) > 1)
    from markupsafe import escape

    esc = str(escape(first.recommendation))
    assert html.count(f"<b>Ne yapmalı:</b> {esc}</div>") == 1  # kartlarda tam metin bir kez
    # "Önerilen adımlar" listesinde aynı öneriyi paylaşan bulgular tek maddede
    assert html.count(f": {esc}</li>") == 1
    assert str(escape(f"“{first.title}” bulgusundaki öneriyle aynı.")) in html


def test_fmt_ratio() -> None:
    from fla.analyzers.util import fmt_ratio

    assert fmt_ratio(12.4) == "12" and fmt_ratio(356157) == ">1000"


def _px4(analyzed_result):  # type: ignore[no-untyped-def]
    import copy

    r = copy.copy(analyzed_result)
    r.log = copy.copy(r.log)
    r.log.autopilot = "px4"
    return r


def test_px4_vibration_limits_in_charts(analyzed, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    """PX4 titreşim ölçeği farklıdır (10/20 m/s²); grafiklerde ArduPilot sınırı (30/60) çizilmemeli."""
    from matplotlib.axes import Axes

    from fla.report.pdf import render_pdf
    from fla.report.plots import all_figures

    cfg = load_config()
    drawn: list[float] = []
    real = Axes.axhline

    def spy(self, y=0, *a, **kw):  # type: ignore[no-untyped-def]
        drawn.append(float(y))
        return real(self, y, *a, **kw)

    monkeypatch.setattr(Axes, "axhline", spy)
    for result, want in (
        (analyzed("normal_hover"), {30.0, 60.0}),
        (_px4(analyzed("normal_hover")), {10.0, 20.0}),
    ):
        lines = {float(s.y0) for s in all_figures(result, cfg)["vibration"].layout.shapes if s.y0 == s.y1}
        assert lines == want
        drawn.clear()
        render_pdf(result, cfg)
        assert set(drawn) == want


def test_cdn_script_matches_the_plotly_library() -> None:
    """Grafik verisini üreten kütüphane ile tarayıcıdaki plotly.js aynı sürüm olmalı."""
    from plotly.offline import get_plotlyjs_version

    from fla.report.html import plotly_js

    assert f"plotly-{get_plotlyjs_version()}.min.js" in plotly_js(offline=False)


def test_pdf_does_not_change_matplotlib_settings() -> None:
    """PDF üretmek not defterindeki (Jupyter) grafik arka ucunu ve ayarları bozmamalı."""
    import subprocess
    import sys

    code = """
import matplotlib, numpy as np, pandas as pd
matplotlib.use("svg")
matplotlib.rcParams["font.size"] = 17
before = dict(matplotlib.rcParams)
from fla.models import AnalysisResult, FlightLog
from fla.report.pdf import render_pdf
from fla.summary import flight_summary
log = FlightLog("x.bin", "ardupilot", "copter", duration_s=10.0)
log.battery = pd.DataFrame({"voltage": np.linspace(16, 15, 50)}, index=np.linspace(0, 10, 50))
assert render_pdf(AnalysisResult(log=log, findings=[], score=100, summary=flight_summary(log)))[:5] == b"%PDF-"
assert matplotlib.get_backend() == "svg", matplotlib.get_backend()
assert dict(matplotlib.rcParams) == before
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr[-800:]


# ---------------------------------------------------------------------- grafik düzeni
def test_findings_point_to_charts_that_exist() -> None:
    """Bulgunun "grafikte göster" bağlantısı gerçekten var olan bir grafiği (veya haritayı) göstermeli."""
    import re

    import fla
    from fla.report.plots import PLOT_TITLES

    root = Path(fla.__file__).parent
    hints = {
        name
        for path in root.rglob("*.py")
        for group in re.findall(r"plot_hint=\[([^\]]*)\]", path.read_text(encoding="utf-8"))
        for name in re.findall(r'"([^"]+)"', group)
    }
    assert hints and hints <= set(PLOT_TITLES) | {"map"}


@pytest.mark.parametrize("name", ["normal_mission", "gps_loss", "crash", "motor_weak", "esc_desync"])
def test_chart_panels_have_one_scale_and_one_time_title(name: str, analyzed) -> None:  # type: ignore[no-untyped-def]
    """İki ölçekli grafikte hangi çizginin hangi eksene ait olduğu anlaşılmaz; büyüklükler alt alta çizilir."""
    from fla.report.plots import TIME_PLOTS, all_figures

    for key, fig in all_figures(analyzed(name), load_config()).items():
        assert not any(ax.overlaying for ax in fig.select_yaxes()), key
        if key in TIME_PLOTS:
            titles = [ax.title.text for ax in fig.select_xaxes() if ax.title.text]
            assert titles == ["Zaman (s)"], key


def test_overview_leaves_room_for_the_label_above_the_line(analyzed) -> None:  # type: ignore[no-untyped-def]
    from fla.report.plots import plot_overview

    r = analyzed("crash")
    fig = plot_overview(r.log, r.findings, load_config())
    assert fig is not None
    top = max(fig.data[0].y)
    lo, hi = fig.layout.yaxis.range
    assert lo <= 0 and hi - top >= 0.08 * (hi - lo)


def test_events_at_the_same_moment_share_one_label() -> None:
    from fla.models import FlightLog
    from fla.report.plots import event_marks

    log = FlightLog("x.bin", "ardupilot", "copter", duration_s=100.0)
    log.events = [
        {"t": 10.0, "type": "mode", "mode": "GUIDED"},
        {"t": 10.0, "type": "arm"},
        {"t": 50.0, "type": "failsafe"},
        {"t": 50.4, "type": "mode", "mode": "LAND"},
        {"t": 50.8, "type": "mode", "mode": "LAND"},
        {"t": 51.0, "type": "mode", "mode": "RTL"},
        {"t": 90.0, "type": "disarm"},
        {"t": 95.0, "type": "event", "text": "önemsiz"},
    ]
    marks = event_marks(log, min_gap_s=3.0)
    assert [(m.t, m.label) for m in marks] == [
        (10.0, "GUIDED · ARM"),
        (50.0, "FAILSAFE · LAND +1"),
        (90.0, "DISARM"),
    ]
    assert marks[1].color == marks[1].color.lower() == "#d62728"  # failsafe rengi moddan önceliklidir


def test_spectrum_marks_a_peak_only_when_it_is_a_finding(analyzed) -> None:  # type: ignore[no-untyped-def]
    from fla.report.plots import plot_imu_fft

    cfg = load_config()
    quiet, shaky = analyzed("normal_hover"), analyzed("high_vibration")
    assert not any(f.code == "VIB_FFT_PEAK" for f in quiet.findings)
    fig = plot_imu_fft(quiet.log, quiet.findings, cfg)
    assert fig is not None and not fig.layout.shapes
    peak = next(f for f in shaky.findings if f.code == "VIB_FFT_PEAK")
    fig = plot_imu_fft(shaky.log, shaky.findings, cfg)
    assert fig is not None and [s.x0 for s in fig.layout.shapes] == [peak.metrics["fft_peak_hz"]]


def test_crash_window_is_highlighted_in_every_time_chart(analyzed, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    """Bulgu metni "öncesindeki 10 saniye tüm grafiklerde vurgulandı" der."""
    from matplotlib.axes import Axes

    from fla.report.pdf import render_pdf
    from fla.report.plots import TIME_PLOTS, all_figures

    r = analyzed("crash")
    crash = next(f for f in r.findings if f.code == "EVT_CRASH")
    assert crash.span is not None and crash.span[0] == pytest.approx(crash.t_start - 10)
    for key, fig in all_figures(r, load_config()).items():
        if key in TIME_PLOTS and key != "anomaly":
            assert any((s.x0, s.x1) == crash.span for s in fig.layout.shapes), key
    spans: list[tuple[float, float]] = []
    real = Axes.axvspan
    monkeypatch.setattr(
        Axes, "axvspan", lambda self, a, b, **kw: (spans.append((a, b)), real(self, a, b, **kw))[1]
    )
    render_pdf(r)
    assert spans.count(crash.span) >= 5


def test_html_card_shows_event_time_and_zooms_to_its_context(analyzed) -> None:  # type: ignore[no-untyped-def]
    import re

    from fla.analyzers.util import fmt_time
    from fla.report.html import render_html

    r = analyzed("crash")
    f = next(f for f in r.findings if f.code == "EVT_CRASH")
    html = render_html(r, offline=False)
    card = re.search(r'<div class="finding[^>]*>(?:(?!class="finding).)*?EVT_CRASH.*?</div>', html, re.S)
    assert card is not None and f.span is not None
    text = card.group(0)
    assert f'data-t0="{f.span[0]}"' in text and f'data-t1="{f.span[1]}"' in text
    assert re.search(rf'class="time">\s*{re.escape(fmt_time(f.t_start))} · grafikte göster', text)
    # yatay ekseni zaman olmayan grafiklere zaman aralığı uygulanmaz
    assert 'id="wrap-overview" data-time' in html and 'id="wrap-path3d" data-time' not in html


def test_finding_labels_stay_clear_of_limits_and_edges() -> None:
    """Bulgu kodu çizim alanının üstünde durur; sağ kenara yakınsa sola doğru yazılır."""
    import plotly.graph_objects as go

    from fla.models import Finding, Severity
    from fla.report.plots import _hline, _shade

    def finding(code: str, t0: float, t1: float) -> Finding:
        return Finding("vibration", code, Severity.WARNING, code, "", "", t_start=t0, t_end=t1)

    fig = go.Figure(go.Scatter(x=[0.0, 100.0], y=[0.0, 60.0]))
    _hline(fig, 60, "kritik", "red")
    same = [finding(f"VIB_HIGH_{ax}", 10.0, 60.0) for ax in "XYZ"]
    _shade(fig, [*same, finding("VIB_CLIPPING", 97.0, 99.0)], ("VIB_",))
    bands = [s for s in fig.layout.shapes if s.type == "rect"]
    assert [(b.x0, b.x1) for b in bands] == [(10.0, 60.0), (97.0, 99.0)]  # aynı aralık bir kez boyanır
    labels = {a.text: a for a in fig.layout.annotations}
    assert set(labels) == {"kritik", "VIB_HIGH_X +2", "VIB_CLIPPING"}
    assert labels["VIB_HIGH_X +2"].xanchor == "left" and labels["VIB_HIGH_X +2"].x == 10.0
    assert labels["VIB_CLIPPING"].xanchor == "right" and labels["VIB_CLIPPING"].x <= 100.0
    for text in ("VIB_HIGH_X +2", "VIB_CLIPPING"):
        assert labels[text].yref == "paper" and labels[text].y == 1 and labels[text].yanchor == "bottom"


def test_ml_note_is_written_once_per_report(analyzed, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from dataclasses import replace

    from markupsafe import escape

    from fla.models import Finding, Severity
    from fla.narrative import ml_note
    from fla.report.html import render_html

    r = analyzed("normal_hover")
    assert ml_note(r) == ""  # model çalışmadıysa not da yok
    found = [Finding("ml", "ML_ANOMALY", Severity.WARNING, "ML: olağan dışı davranış", f"{a} sn", "Bakın.",
                     t_start=a, t_end=a + 5, category="anomaly") for a in (20.0, 40.0)]  # fmt: skip
    an = {"model": "iforest", "training": "deneme uçuşları", "n_windows": 135, "anomaly_fraction": 0.252,
          "threshold": 0.6, "series": {"t": [1.0, 2.0], "score": [0.1, 0.9]}}  # fmt: skip
    r = replace(r, findings=[*r.findings, *found], anomaly=an)
    note = ml_note(r)
    assert (
        "135 pencere" in note and "%25.2" in note and "deneme uçuşları" in note and "skoruna katılmaz" in note
    )
    html = render_html(r, offline=False)
    assert html.count(str(escape(note))) == 1
    # aynı başlıklı ikinci bulgu öneriyi yinelemez, ilkine yönlendirir
    assert html.count("Bakın.") == 1
    assert str(escape("İlk “ML: olağan dışı davranış” bulgusundaki öneriyle aynı.")) in html


# ---------------------------------------------------------------------- PDF düzeni
def test_pdf_shortens_text_that_does_not_fit() -> None:
    from fla.report.pdf import _PDF, _fit

    pdf = _PDF("x")
    pdf.add_page()
    pdf.set_font("DejaVu", "", 9)
    name = "cok_uzun_" * 30 + "ucus.ulg"
    short = _fit(pdf, name, 180)
    assert pdf.get_string_width(short) <= 180 and "…" in short
    assert short.startswith("cok_uzun_") and short.endswith("ucus.ulg")
    assert _fit(pdf, "kisa.bin", 180) == "kisa.bin"


def test_pdf_profile_labels_stand_beside_their_lines(analyzed, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    from matplotlib.figure import Figure

    from fla.report.pdf import render_pdf
    from fla.report.plots import event_marks

    figures: list[Figure] = []
    real = Figure.savefig
    monkeypatch.setattr(
        Figure, "savefig", lambda fig, *a, **kw: (figures.append(fig), real(fig, *a, **kw))[1]
    )
    r = analyzed("crash")
    render_pdf(r, load_config())
    ax = figures[0].axes[0]
    labels = {t.get_text().strip(): t.get_window_extent().x0 for t in ax.texts}
    marks = event_marks(r.log, min_gap_s=0.03 * r.log.duration_s)
    assert marks and set(labels) == {m.label for m in marks}
    for m in marks:
        assert labels[m.label] > ax.transData.transform((m.t, 0))[0] + 1, m.label
    curve = max(ax.lines, key=lambda ln: len(ln.get_xdata()))
    assert curve.get_zorder() > max(t.get_zorder() for t in ax.texts)  # yazının zemini eğriyi örtmesin


def test_pdf_profile_draws_a_line_for_every_labelled_event(analyzed, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    from matplotlib.axes import Axes

    from fla.report.pdf import render_pdf
    from fla.report.plots import event_marks

    lines: list[float] = []
    real = Axes.axvline
    monkeypatch.setattr(Axes, "axvline", lambda ax, x, **kw: (lines.append(x), real(ax, x, **kw))[1])
    r = analyzed("crash")
    render_pdf(r, load_config())
    assert {m.t for m in event_marks(r.log, 0.0)} <= set(lines)


def test_pdf_keeps_each_finding_on_one_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """Başlık bir sayfada, açıklaması ve önerisi sonraki sayfada kalmamalı; metin kenardan taşmamalı."""
    from fla.models import AnalysisResult, Finding, FlightLog, Severity
    from fla.report import pdf as module

    pages: dict[str, set[int]] = {}
    measuring: list[bool] = []
    real = module._PDF.multi_cell

    def spy(self, w, h=None, text="", *a, **kw):  # type: ignore[no-untyped-def]
        assert kw.get("align", "L") == "L"
        if kw.get("dry_run"):  # yalnızca yükseklik ölçümü; fpdf2 içeride aynı yöntemi yeniden çağırır
            measuring.append(True)
            out = real(self, w, h, text, *a, **kw)
            measuring.pop()
            return out
        out = real(self, w, h, text, *a, **kw)
        if not measuring and not text[0].isdigit():  # "Önerilen adımlar" maddeleri hariç
            for key in text.split():
                if key.startswith("BULGU"):
                    pages.setdefault(key, set()).add(self.page_no())
        return out

    monkeypatch.setattr(module._PDF, "multi_cell", spy)
    findings = [
        Finding("a", f"K{i}", Severity.WARNING, f"BULGU{i} başlığı", f"BULGU{i} " + "uzun açıklama " * 40,
                f"BULGU{i} " + "öneri " * 30)
        for i in range(12)
    ]  # fmt: skip
    log = FlightLog("x.bin", "ardupilot", "copter", duration_s=10.0)
    module.render_pdf(AnalysisResult(log=log, findings=findings, score=10, summary={}))
    assert len(pages) == 12 and all(len(p) == 1 for p in pages.values())
    assert len({min(p) for p in pages.values()}) > 1  # birden çok sayfaya yayıldı


def test_reports_name_the_vehicle_the_same_way(analyzed) -> None:  # type: ignore[no-untyped-def]
    from fla.report.html import render_html

    r = analyzed("normal_hover")
    assert r.log.vehicle_label == "ArduPilot multikopter"
    assert " · ArduPilot multikopter · " in render_html(r, offline=False)
