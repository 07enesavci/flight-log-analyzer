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
