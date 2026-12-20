"""fla web arayüzü (Streamlit).

Çalıştırma:  fla web   (veya)   streamlit run src/fla/web/streamlit_app.py
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from fla import __version__
from fla.analyzers.util import fmt_time
from fla.config import load_config
from fla.models import TABLE_FIELDS, AnalysisResult

st.set_page_config(
    page_title="Uçuş Log Analizcisi", page_icon="🛩️", layout="wide", initial_sidebar_state="expanded"
)

SEV_ICON = {"critical": "🔴", "warning": "🟠", "info": "🔵"}
SEV_TR = {"critical": "Kritik", "warning": "Uyarı", "info": "Bilgi"}
TMP = Path(tempfile.gettempdir()) / "fla_web_uploads"


# ---------------------------------------------------------------------- önbellekli işlemler
def _save_upload(name: str, data: bytes) -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(data).hexdigest()[:16]
    safe = "".join(c for c in Path(name).name if c.isalnum() or c in "._-") or "log.bin"
    p = TMP / f"{digest}_{safe}"
    if not p.exists():
        p.write_bytes(data)
    return p


def _cfg_path(config_text: str | None) -> str | None:
    if not config_text:
        return None
    TMP.mkdir(parents=True, exist_ok=True)
    cp = TMP / f"cfg_{hashlib.sha1(config_text.encode()).hexdigest()[:12]}.yaml"
    if not cp.exists():
        cp.write_text(config_text, encoding="utf-8")
    return str(cp)


def _cfg(profile: str | None, config_text: str | None) -> dict[str, Any]:
    return load_config(_cfg_path(config_text), profile)


@st.cache_resource(show_spinner=False, max_entries=8)
def _analyze(path: str, profile: str | None, ml: bool, config_text: str | None) -> AnalysisResult:
    from fla.pipeline import analyze_path

    return analyze_path(path, config_path=_cfg_path(config_text), profile=profile, ml=ml)


@st.cache_resource(show_spinner=False, max_entries=4)
def _figures(path: str, profile: str | None, ml: bool, config_text: str | None) -> dict[str, Any]:
    from fla.report.plots import all_figures

    res = _analyze(path, profile, ml, config_text)
    return all_figures(res, _cfg(profile, config_text))


@st.cache_data(show_spinner=False, max_entries=4)
def _html_report(path: str, profile: str | None, ml: bool, config_text: str | None, llm: str | None) -> bytes:
    from fla.report.html import render_html

    res = _analyze(path, profile, ml, config_text)
    return render_html(res, cfg=_cfg(profile, config_text), llm_summary=llm).encode("utf-8")


@st.cache_data(show_spinner=False, max_entries=4)
def _pdf_report(path: str, profile: str | None, ml: bool, config_text: str | None, llm: str | None) -> bytes:
    from fla.report.pdf import render_pdf

    res = _analyze(path, profile, ml, config_text)
    return render_pdf(res, cfg=_cfg(profile, config_text), llm_summary=llm)


@st.cache_resource(show_spinner=False)
def _demo_log(name: str) -> str:
    from fla.sim.scenarios import get_scenario

    d = TMP / "demo"
    return str(get_scenario(name).write(d, seed=0))


# ---------------------------------------------------------------------- bileşenler
def score_gauge(score: int, color: str, label: str) -> None:
    import plotly.graph_objects as go

    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": "/100", "font": {"size": 34}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "steps": [{"range": [0, 50], "color": "#fdecea"}, {"range": [50, 80], "color": "#fff6dd"},
                         {"range": [80, 100], "color": "#e8f5e9"}]},
        title={"text": f"Sağlık skoru: <b>{label}</b>", "font": {"size": 16}},
    ))  # fmt: skip
    fig.update_layout(height=230, margin={"l": 20, "r": 20, "t": 50, "b": 10})
    st.plotly_chart(fig, config={"displayModeBar": False}, key="gauge")


def stats_row(res: AnalysisResult) -> None:
    s = res.summary
    items = [("Log süresi", fmt_time(s.get("total_duration_s"))), ("Havada", fmt_time(s.get("airborne_s")))]
    if s.get("max_alt_m") is not None:
        items.append(("Maks irtifa", f"{s['max_alt_m']:.0f} m"))
    if s.get("max_speed_mps") is not None:
        items.append(("Maks hız", f"{s['max_speed_mps']:.1f} m/s"))
    if s.get("distance_m") is not None:
        items.append(("Mesafe", f"{s['distance_m']:.0f} m"))
    if s.get("battery_min_v") is not None:
        items.append(("Min batarya", f"{s['battery_min_v']:.2f} V"))
    for i in range(0, len(items), 3):
        cols = st.columns(3)
        for c, (k, v) in zip(cols, items[i : i + 3], strict=False):
            c.metric(k, v)


def embed_html(html: str, height: int) -> None:
    """Kendi ürettiğimiz (log metinleri kaçışlanmış) HTML'i gömer."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # eski Streamlit sürümleri
        import streamlit.components.v1 as components

        components.html(html, height=height, scrolling=True)


def zoom(fig: Any, t0: float | None, t1: float | None) -> Any:
    if t0 is None:
        return fig
    import copy

    f = copy.deepcopy(fig)
    pad = max(3.0, ((t1 or t0) - t0) * 0.3)
    rng = [t0 - pad, (t1 if t1 is not None else t0) + pad]
    for ax in [k for k in f.layout if k.startswith("xaxis")]:
        f.layout[ax].range = rng
    f.add_vrect(x0=t0, x1=t1 if t1 is not None else t0 + 0.5, fillcolor="#ffd54f", opacity=0.25, line_width=0)
    return f


def finding_card(f: Any, idx: int, figs: dict[str, Any]) -> None:
    sev = f.severity.value
    when = (
        f" · {fmt_time(f.t_start)}" + (f"–{fmt_time(f.t_end)}" if f.t_end is not None else "")
        if f.t_start is not None
        else ""
    )
    tag = " · 🛡️ güvenlik" if f.category == "security" else (" · 🤖 ML" if f.category == "anomaly" else "")
    with st.expander(
        f"{SEV_ICON[sev]} **{SEV_TR[sev]}** — {f.title}{when}{tag}", expanded=(sev == "critical")
    ):
        st.markdown(f.description)
        st.info(f"**Ne yapmalı:** {f.recommendation}")
        st.caption(f"Kod: `{f.code}` · modül: {f.analyzer}")
        hints = [h for h in (f.plot_hint or []) if h in figs]
        if hints and st.toggle("Grafikte göster", key=f"show_{idx}"):
            for h in hints[:2]:
                st.plotly_chart(zoom(figs[h], f.t_start, f.t_end), key=f"fz_{idx}_{h}")
        if f.metrics:
            with st.popover("Ölçümler"):
                st.json(json.loads(json.dumps(f.to_dict()["metrics"])), expanded=True)


# ---------------------------------------------------------------------- sayfalar
def page_single(
    path: str, display: str, profile: str | None, ml: bool, cfg_text: str | None, use_llm: bool
) -> None:
    with st.spinner(f"{display} analiz ediliyor..."):
        try:
            res = _analyze(path, profile, ml, cfg_text)
        except Exception as exc:  # kullanıcıya anlaşılır hata
            st.error(f"Log okunamadı: {exc}")
            return
        figs = _figures(path, profile, ml, cfg_text)
    log = res.log
    st.markdown(f"### {display}")
    st.caption(f"{log.autopilot} {log.vehicle_type} · {log.firmware_version or 'sürüm ?'} · {log.board or ''}"
               + (f" · {log.start_time_utc:%Y-%m-%d %H:%M} UTC" if log.start_time_utc is not None else ""))  # fmt: skip

    llm_text = st.session_state.get(f"llm_{path}")
    tabs = st.tabs(["📋 Özet", "📈 Grafikler", "🗺️ Harita", "🛡️ Güvenlik", "🔎 Ham veri", "⚙️ Parametreler",
                    "⬇️ Rapor"])  # fmt: skip
    with tabs[0]:
        c1, c2 = st.columns([1, 2.2])
        with c1:
            score_gauge(res.score, res.score_color, res.score_label)
            cnt = res.counts()
            st.markdown(f"🔴 {cnt['critical']} kritik  🟠 {cnt['warning']} uyarı  🔵 {cnt['info']} bilgi")
        with c2:
            stats_row(res)
            from fla.narrative import build_narrative

            n = build_narrative(res)
            st.markdown(n["general"])
            if use_llm and st.button("🤖 Yapay zekâ özeti üret (yerel LLM)", key=f"llmbtn_{path}"):
                from fla.llm.client import LLMUnavailableError, OllamaClient
                from fla.llm.prompts import summarize

                try:
                    with st.spinner("Yerel model yazıyor..."):
                        llm_text = summarize(res, OllamaClient())
                    st.session_state[f"llm_{path}"] = llm_text
                except LLMUnavailableError as exc:
                    st.warning(f"LLM kullanılamıyor: {exc}")
            if llm_text:
                st.success(llm_text)
        st.divider()
        f1, f2 = st.columns([2, 2])
        sev_sel = f1.multiselect("Seviye", ["critical", "warning", "info"], default=["critical", "warning", "info"],
                                 format_func=lambda x: f"{SEV_ICON[x]} {SEV_TR[x]}", key=f"sev_{path}")  # fmt: skip
        cats = sorted({f.category for f in res.findings})
        cat_tr = {"health": "Sağlık", "security": "Güvenlik", "anomaly": "ML anomali"}
        cat_sel = f2.multiselect("Kategori", cats, default=cats, format_func=lambda x: cat_tr.get(x, x),
                                 key=f"cat_{path}")  # fmt: skip
        shown = [f for f in res.findings if f.severity.value in sev_sel and f.category in cat_sel]
        if not res.findings:
            st.success("Bulgu yok — tüm kontroller geçti. ✅")
        for i, f in enumerate(shown):
            finding_card(f, i, figs)
        if n["recommendations"] and (cnt["critical"] or cnt["warning"]):
            st.subheader("Önerilen adımlar")
            for i, r in enumerate(n["recommendations"], 1):
                st.markdown(f"{i}. {r}")
        if res.analyzers_skipped:
            with st.expander("Atlanan modüller"):
                for k, v in res.analyzers_skipped.items():
                    st.write(f"- **{k}**: {v}")
    with tabs[1]:
        from fla.report.plots import PLOT_TITLES

        if not figs:
            st.info("Grafik çizilecek veri yok.")
        keys = list(figs)
        sel = st.multiselect("Grafikler", keys, default=keys[: min(4, len(keys))],
                             format_func=lambda k: PLOT_TITLES.get(k, k), key=f"plots_{path}")  # fmt: skip
        dur = float(log.duration_s or 1)
        rng = st.slider(
            "Zaman aralığı (s)", 0.0, max(dur, 1.0), (0.0, max(dur, 1.0)), step=0.5, key=f"rng_{path}"
        )
        for k in sel:
            fig = figs[k]
            if rng != (0.0, max(dur, 1.0)) and k not in ("imu_fft", "path3d"):
                import copy

                fig = copy.deepcopy(fig)
                for ax in [a for a in fig.layout if a.startswith("xaxis")]:
                    fig.layout[ax].range = list(rng)
            st.plotly_chart(fig, key=f"plot_{k}")
    with tabs[2]:
        from fla.report.maps import flight_map

        fmap = flight_map(res)
        if fmap is None:
            st.info("Bu logda geçerli GPS konumu yok.")
        else:
            embed_html(fmap.get_root().render(), height=560)
        if "path3d" in figs:
            st.plotly_chart(figs["path3d"], key=f"p3d_{path}")
    with tabs[3]:
        sec = res.security or {}
        st.markdown(f"**Risk seviyesi:** {sec.get('risk_level', '-')}")
        st.caption(sec.get("note", ""))
        if not res.security_findings:
            st.success("Saldırı veya yetkisiz müdahale belirtisi bulunmadı.")
        for i, f in enumerate(res.security_findings):
            finding_card(f, 1000 + i, figs)
    with tabs[4]:
        tables = [t for t in TABLE_FIELDS if log.table(t) is not None]
        if tables:
            t = st.selectbox("Tablo", tables, key=f"tbl_{path}")
            df = log.table(t)
            assert df is not None
            cols = st.multiselect(
                "Sütunlar", list(df.columns), default=list(df.columns)[:3], key=f"col_{path}_{t}"
            )
            if cols:
                from fla.report.plots import raw_plot

                fig = raw_plot(log, t, cols)
                if fig is not None:
                    st.plotly_chart(fig, key=f"raw_{t}")
            st.dataframe(df.head(5000), height=300)
            st.download_button("CSV indir", df.to_csv().encode("utf-8"), file_name=f"{Path(display).stem}_{t}.csv",
                               mime="text/csv", key=f"csv_{t}")  # fmt: skip
        events = pd.DataFrame(log.events)
        if not events.empty:
            st.markdown("**Olaylar**")
            events["zaman"] = events["t"].map(fmt_time)
            st.dataframe(events[["zaman", "type", "text"]], hide_index=True, height=250)
    with tabs[5]:
        q = st.text_input("Parametre ara", key=f"pq_{path}")
        p = pd.DataFrame(sorted(log.params.items()), columns=["Parametre", "Değer"])
        if q:
            p = p[p["Parametre"].str.contains(q, case=False, regex=False)]
        st.dataframe(p, hide_index=True, height=420)
        if log.param_changes:
            st.markdown("**Uçuşta değişen parametreler**")
            pc = pd.DataFrame(log.param_changes)
            pc["t"] = pc["t"].map(fmt_time)
            st.dataframe(pc, hide_index=True)
    with tabs[6]:
        stem = Path(display).stem
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("HTML raporu hazırla", key=f"h_{path}"):
                st.session_state[f"html_{path}"] = _html_report(path, profile, ml, cfg_text, llm_text)
            if f"html_{path}" in st.session_state:
                st.download_button("⬇️ HTML indir", st.session_state[f"html_{path}"], file_name=f"{stem}_rapor.html",
                                   mime="text/html", key=f"hd_{path}")  # fmt: skip
        with c2:
            if st.button("PDF raporu hazırla", key=f"p_{path}"):
                with st.spinner("PDF oluşturuluyor..."):
                    st.session_state[f"pdf_{path}"] = _pdf_report(path, profile, ml, cfg_text, llm_text)
            if f"pdf_{path}" in st.session_state:
                st.download_button("⬇️ PDF indir", st.session_state[f"pdf_{path}"], file_name=f"{stem}_rapor.pdf",
                                   mime="application/pdf", key=f"pd_{path}")  # fmt: skip
        with c3:
            st.download_button("⬇️ JSON indir", json.dumps(res.to_dict(), ensure_ascii=False, indent=2).encode("utf-8"),
                               file_name=f"{stem}_analiz.json", mime="application/json", key=f"j_{path}")  # fmt: skip


def page_multi(paths: list[str], names: list[str], profile: str | None) -> None:
    mode = st.radio(
        "Çoklu log modu", ["Sürü (eş zamanlı uçuş)", "Öncesi / sonrası karşılaştırma"], horizontal=True
    )
    if mode.startswith("Sürü"):
        from fla.swarm.compare import analyze_swarm
        from fla.swarm.report import render_swarm_html

        min_sep = st.number_input("Minimum güvenli mesafe (m)", 0.5, 100.0, 3.0, 0.5)
        with st.spinner("Loglar senkronize ediliyor..."):
            res = analyze_swarm(paths, min_sep=min_sep, names=[Path(n).stem for n in names])
        embed_html(render_swarm_html(res, offline=False), height=1700)
    else:
        from fla.compare import compare_results

        c1, c2 = st.columns(2)
        a = c1.selectbox("Önce", range(len(names)), format_func=lambda i: names[i])
        b = c2.selectbox(
            "Sonra", range(len(names)), index=min(1, len(names) - 1), format_func=lambda i: names[i]
        )
        ra, rb = _analyze(paths[a], profile, False, None), _analyze(paths[b], profile, False, None)
        cmp = compare_results(ra, rb)
        st.metric("Sağlık skoru", cmp["score_after"], delta=cmp["score_delta"])
        if cmp["resolved"]:
            st.success("Giderilen: " + ", ".join(cmp["resolved"]))
        if cmp["new"]:
            st.error("Yeni: " + ", ".join(cmp["new"]))
        st.dataframe(pd.DataFrame(cmp["metrics"])[["name", "before", "after", "change"]]
                     .rename(columns={"name": "Metrik", "before": "Önce", "after": "Sonra", "change": "Değişim"}),
                     hide_index=True)  # fmt: skip
        if cmp["param_diff"]:
            st.markdown("**Parametre farkları**")
            st.dataframe(pd.DataFrame(cmp["param_diff"]), hide_index=True)


def page_tlog(path: str, name: str) -> None:
    """Telemetri logu (.tlog) güvenlik denetimi sayfası."""
    from fla.security.tlog_audit import audit_tlog

    st.header(f"🛡️ Telemetri denetimi: {name}")
    with st.spinner("MAVLink paketleri okunuyor..."):
        a = audit_tlog(path)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Paket", f"{a.packets:,}".replace(",", "."))
    c2.metric("Süre", f"{a.duration_s / 60:.1f} dk")
    c3.metric("MAVLink2", f"%{100 * a.mavlink2 / max(a.packets, 1):.0f}")
    c4.metric("İmzalı", f"%{100 * a.signed_fraction:.0f}")
    st.caption(
        "Araçlar: " + (", ".join(f"{k} ({v})" for k, v in sorted(a.vehicles.items())) or "-")
        + " · GCS: " + (", ".join(map(str, sorted(a.gcs))) or "-")
    )  # fmt: skip
    if not a.findings:
        st.success("Bağlantı güvenliği sorunu bulunmadı.")
    for f in a.findings:
        box = {"critical": st.error, "warning": st.warning}.get(f.severity.value, st.info)
        box(f"**{f.title}** ({f.code})\n\n{f.description}\n\n→ {f.recommendation}")
    st.subheader("Paket kaynakları (sysid/compid)")
    st.dataframe(
        [{"Kaynak": k, "Paket": v["packets"], "İmzalı": v["signed"], "MAVLink1": v["mavlink1"],
          "En sık mesajlar": ", ".join(list(v["types"])[:5])} for k, v in a.sources.items()],
        use_container_width=True, hide_index=True,
    )  # fmt: skip
    if a.commands:
        st.subheader(f"Araca gönderilen komutlar ({len(a.commands)})")
        st.dataframe(
            [{"Zaman (s)": x["t"], "Kaynak": x["source"], "Hedef": x["target"], "Komut": x["what"],
              "İmzalı": "evet" if x["signed"] else "hayır"} for x in a.commands],
            use_container_width=True, hide_index=True,
        )  # fmt: skip


def main() -> None:
    from fla.sim.scenarios import SCENARIOS

    with st.sidebar:
        st.title("🛩️ Uçuş Log Analizcisi")
        st.caption(f"ArduPilot .bin/.log · PX4 .ulg · v{__version__}")
        files = st.file_uploader("Log dosyası yükleyin (birden fazla seçilebilir)", type=["bin", "ulg", "log", "tlog"],
                                 accept_multiple_files=True,
                                 help=".tlog (yer istasyonu telemetri kaydı) yüklenirse bağlantı güvenliği denetlenir.")  # fmt: skip
        demo = st.selectbox("…veya örnek log deneyin", ["—"] + [s.name for s in SCENARIOS],
                            format_func=lambda n: n if n == "—" else
                            next(f"{s.id}. {s.title_tr}" for s in SCENARIOS if s.name == n))  # fmt: skip
        with st.expander("Ayarlar"):
            profile = st.selectbox("Araç profili", ["varsayılan", "small", "large", "liion"])
            ml = st.toggle(
                "ML anomali tespiti",
                value=False,
                help="Gerçek ve sentetik normal uçuşlarla eğitilmiş hazır model kullanılır; kendi uçuşlarınızla "
                "eğitmek için: fla ml train",
            )
            use_llm = st.toggle("Yerel LLM özeti (Ollama)", value=False)
            cfg_file = st.file_uploader("Özel eşik dosyası (YAML)", type=["yaml", "yml"])
        st.markdown("---")
        st.caption("Veriler bilgisayarınızda işlenir; hiçbir yere gönderilmez.")
    prof = None if profile == "varsayılan" else profile
    cfg_text = cfg_file.getvalue().decode("utf-8") if cfg_file else None

    paths: list[str] = []
    names: list[str] = []
    for f in files or []:
        p = _save_upload(f.name, f.getvalue())
        if p.suffix.lower() == ".tlog":
            page_tlog(str(p), f.name)
            continue
        paths.append(str(p))
        names.append(f.name)
    if not paths and any(f.name.lower().endswith(".tlog") for f in files or []):
        return
    if not paths and demo != "—":
        with st.spinner("Örnek log üretiliyor..."):
            paths, names = [_demo_log(demo)], [f"{demo}.bin (örnek)"]
    if not paths:
        st.header("Uçuş logunuzu yükleyin")
        st.markdown(
            "Sol taraftan bir **ArduPilot (.bin / .log)** veya **PX4 (.ulg)** logu yükleyin ya da örnek logları "
            "deneyin. Araç titreşim, batarya, motor dengesi, GPS, pusula, EKF, güç, failsafe ve siber güvenlik "
            "(GPS aldatma, yetkisiz komut) kontrollerini otomatik yapar; sorunları Türkçe açıklar ve ne "
            "yapmanız gerektiğini söyler.\n\n"
            "**Birden fazla log** yüklerseniz sürü (eş zamanlı uçuş) analizi veya öncesi/sonrası karşılaştırması "
            "yapabilirsiniz."
        )
        return
    if len(paths) == 1:
        page_single(paths[0], names[0], prof, ml, cfg_text, use_llm)
    else:
        choice = st.selectbox("Görünüm", ["Çoklu analiz", *names])
        if choice == "Çoklu analiz":
            page_multi(paths, names, prof)
        else:
            i = names.index(choice)
            page_single(paths[i], names[i], prof, ml, cfg_text, use_llm)


main()
