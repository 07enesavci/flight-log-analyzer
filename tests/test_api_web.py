"""REST API (FastAPI) ve web arayüzü (Streamlit AppTest) testleri."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)


@pytest.fixture(scope="module")
def client():  # type: ignore[no-untyped-def]
    from fastapi.testclient import TestClient

    from fla.web.api.app import app

    return TestClient(app)


@pytest.fixture(scope="module")
def swarm_logs(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    from fla.sim.swarm import generate_swarm

    return generate_swarm(tmp_path_factory.mktemp("suru"))


def test_health_and_analyzers(client) -> None:  # type: ignore[no-untyped-def]
    assert client.get("/health").json()["status"] == "ok"
    names = {a["name"] for a in client.get("/analyzers").json()}
    assert {"vibration", "gps_spoofing"} <= names


def test_analyze_endpoint(client, bin_logs: dict[str, Path]) -> None:  # type: ignore[no-untyped-def]
    with open(bin_logs["high_vibration"], "rb") as fh:
        r = client.post("/analyze", files={"file": ("v.bin", fh)})
    assert r.status_code == 200
    d = r.json()
    assert d["file"] == "v.bin" and d["score"] < 60 and d["findings"]
    with open(bin_logs["normal_hover"], "rb") as fh:
        r = client.post("/analyze?profile=yok", files={"file": ("n.bin", fh)})
    assert r.status_code == 400


def test_report_endpoint(client, bin_logs: dict[str, Path]) -> None:  # type: ignore[no-untyped-def]
    for fmt, ctype in (("pdf", "application/pdf"), ("html", "text/html")):
        with open(bin_logs["gps_loss"], "rb") as fh:
            r = client.post(f"/report?format={fmt}", files={"file": ("g.bin", fh)})
        assert r.status_code == 200 and r.headers["content-type"].startswith(ctype)
    with open(bin_logs["gps_loss"], "rb") as fh:
        assert client.post("/report?format=doc", files={"file": ("g.bin", fh)}).status_code == 422


def test_api_errors(client, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    assert client.post("/analyze", files={"file": ("a.txt", b"x")}).status_code == 415
    assert client.post("/analyze", files={"file": ("a.bin", b"junk" * 10)}).status_code == 422
    import fla.web.api.app as api

    monkeypatch.setattr(api, "MAX_UPLOAD_MB", 0.00001)
    assert client.post("/analyze", files={"file": ("a.bin", b"x" * 100)}).status_code == 413


def test_swarm_endpoint(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from fla.sim.swarm import generate_swarm

    paths = generate_swarm(tmp_path)
    files = [("files", (p.name, p.read_bytes())) for p in paths]
    r = client.post("/swarm?min_sep=3", files=files)
    assert r.status_code == 200 and r.json()["min_distance_m"] < 3
    assert client.post("/swarm", files=files[:1]).status_code == 400


@pytest.mark.slow
def test_streamlit_app_demo() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(
        str(Path(__file__).parents[1] / "src/fla/web/streamlit_app.py"), default_timeout=180
    )
    at.run()
    assert not at.exception
    assert any("yükleyin" in h.value for h in at.header)
    privacy = " ".join(c.value for c in at.sidebar.caption)
    assert "bilgisayarınızda işlenir" in privacy and "harita görüntüleri internetten" in privacy
    at.sidebar.selectbox[0].select("gps_loss").run()
    assert not at.exception
    assert len(at.expander) >= 3
    assert any("gps_loss" in m.value for m in at.markdown)


@pytest.mark.slow
def test_streamlit_new_scenarios_and_time_slider() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(
        str(Path(__file__).parents[1] / "src/fla/web/streamlit_app.py"), default_timeout=180
    )
    at.run()
    for name in ("vibration_batch", "normal_mission"):
        at.sidebar.selectbox[0].select(name).run()
        assert not at.exception, name
    # zaman aralığını daralt: 3B ve spektrum grafikleri bozulmamalı
    at.slider[0].set_value((10.0, 40.0)).run()
    assert not at.exception


def test_tlog_endpoint(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from fla.sim.tlog_writer import TlogWriter

    w = TlogWriter()
    for i in range(5):
        w.heartbeat(i, sysid=1, mav_type=2)
        w.heartbeat(i + 0.5, sysid=255, compid=190, mav_type=6)
    w.add(3.0, "command_long", sysid=66, target_system=1, command=400)
    p = w.save(tmp_path / "u.tlog")
    r = client.post("/tlog", files={"file": ("u.tlog", p.read_bytes())})
    assert r.status_code == 200
    codes = {f["code"] for f in r.json()["findings"]}
    assert {"SEC_TLOG_UNSIGNED", "SEC_TLOG_UNKNOWN_SOURCE"} <= codes and r.json()["path"] == "u.tlog"
    assert client.post("/tlog", files={"file": ("a.bin", b"x")}).status_code == 415
    assert client.post("/analyze", files={"file": ("u.tlog", b"x")}).status_code == 415


def test_streamlit_tlog_page(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    from fla.sim.tlog_writer import TlogWriter

    w = TlogWriter()
    for i in range(5):
        w.heartbeat(i, sysid=1, mav_type=2)
        w.heartbeat(i + 0.5, sysid=255, compid=190, mav_type=6)
    w.add(3.0, "set_mode", sysid=255, compid=190, target_system=1, custom_mode=6)
    p = w.save(tmp_path / "u.tlog")
    script = f"from fla.web import streamlit_app as app\napp.page_tlog({str(p)!r}, 'u.tlog')\n"
    at = AppTest.from_string(script, default_timeout=120)
    at.run()
    assert not at.exception
    assert any("Telemetri denetimi" in h.value for h in at.header)
    assert any("imzalama" in w_.value for w_ in at.warning)
    assert len(at.dataframe) == 2  # kaynaklar + komutlar


# ---------------------------------------------------------------------- dosya adları ve bozuk dosyalar
@pytest.mark.parametrize(
    "name", ["uçuş İzmir ğş.bin", 'a"b;c.bin', "..\\..\\x.bin", "ad" * 200 + ".bin", "satır\nbaşı.bin"]
)
def test_report_with_unusual_file_names(client, bin_logs: dict[str, Path], name: str) -> None:  # type: ignore[no-untyped-def]
    from urllib.parse import unquote

    data = bin_logs["normal_hover"].read_bytes()
    for fmt in ("html", "pdf"):
        r = client.post(f"/report?format={fmt}", files={"file": (name, data)})
        assert r.status_code == 200, (fmt, r.text[:300])
        head = r.headers["content-disposition"]
        assert head.isascii() and "\n" not in head
        assert unquote(head.split("filename*=UTF-8''")[1]).endswith(f"_rapor.{fmt}")
    if name.startswith("uçuş"):
        assert "uçuş İzmir ğş_rapor.pdf" in unquote(head)
        html = client.post("/report", files={"file": (name, data)}).text
        assert (
            name in html and "0_uçuş" not in html
        )  # raporda sunucudaki geçici ad değil, kullanıcının dosyası


def test_long_upload_names_fit_windows_paths() -> None:
    """Windows'ta yolun tamamı varsayılan olarak 259 karakterle sınırlıdır; geçici klasör bunun 100 kadarını kullanabilir."""
    from fla.web.uploads import clean_name

    for name in ("ad" * 200 + ".bin", "ş" * 300 + ".ulg"):
        assert len(clean_name(name)) <= 150 and clean_name(name).endswith(name[-4:])


def test_unreadable_uploads_are_client_errors(
    client,  # type: ignore[no-untyped-def]
    bin_logs: dict[str, Path],
) -> None:
    good, junk = bin_logs["normal_hover"].read_bytes(), b"junk" * 100
    r = client.post("/swarm", files=[("files", ("iyi.bin", good)), ("files", ("bozuk.bin", junk))])
    assert r.status_code == 422 and "bozuk.bin" in r.json()["detail"]
    for path in ("/analyze", "/report"):
        assert client.post(path, files={"file": ("bos.bin", b"")}).status_code == 422
    r = client.post("/tlog", files={"file": ("ucus.tlog", good)})
    assert r.status_code == 422 and "uçuş logu" in r.json()["detail"]


def test_reader_failure_is_not_reported_as_a_bad_profile(
    client,  # type: ignore[no-untyped-def]
    bin_logs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fla.parsers as parsers

    def broken(*a, **kw):  # type: ignore[no-untyped-def]
        raise KeyError("Alt")

    monkeypatch.setattr(parsers, "load_log", broken)
    with open(bin_logs["normal_hover"], "rb") as fh, pytest.raises(KeyError):
        client.post("/analyze", files={"file": ("n.bin", fh)})


def test_damaged_upload_that_breaks_the_parser_is_a_client_error(
    client,  # type: ignore[no-untyped-def]
    bin_logs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ayrıştırıcının öngörmediği bir bozulma da istemciye açıklamalı 422 olarak döner, düz 500 olarak değil."""
    import fla.parsers.ardupilot as reader

    def broken(*a, **kw):  # type: ignore[no-untyped-def]
        raise KeyError("Alt")

    monkeypatch.setattr(reader, "parse_ardupilot", broken)
    r = client.post("/analyze", files={"file": ("ucus7.bin", bin_logs["normal_hover"].read_bytes())})
    assert r.status_code == 422 and "ucus7.bin" in r.json()["detail"] and "bozuk" in r.json()["detail"]


def test_uploads_are_not_kept_on_the_server(
    client,  # type: ignore[no-untyped-def]
    swarm_logs: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loglar konum bilgisi içerir: istek bitince sunucuda (geçici klasör, önbellek) kopyası kalmaz."""
    monkeypatch.setenv("FLA_CACHE_DIR", str(tmp_path / "cache"))
    r = client.post("/swarm", files=[("files", (p.name, p.read_bytes())) for p in swarm_logs])
    assert r.status_code == 200
    assert not (tmp_path / "cache").exists()


# ---------------------------------------------------------------------- web arayüzü: çoklu log, ayarlar
def _page(body: str):  # type: ignore[no-untyped-def]
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string("from fla.web import streamlit_app as app\n" + body, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


CUSTOM = "swarm: {min_separation_m: 42.0}\\nscore: {critical: 50}\\n"


def test_multi_page_uses_custom_thresholds(swarm_logs: list[Path]) -> None:
    paths = [str(p) for p in swarm_logs]
    call = f"app.page_multi({paths!r}, ['a.bin', 'b.bin', 'c.bin'], None, {{cfg}})\n"
    for cfg, want in (("None", 3.0), (f'"{CUSTOM}"', 42.0)):
        at = _page(call.format(cfg=cfg))
        assert at.number_input[0].value == want
    scores = []
    for cfg in ("None", f'"{CUSTOM}"'):
        at = _page(call.format(cfg=cfg))
        at.radio[0].set_value("Öncesi / sonrası karşılaştırma").run()
        at.selectbox[-1].set_value(2).run()  # iha3: titreşimli araç
        assert not at.exception
        scores.append(int(at.metric[0].value))
    assert scores[1] < scores[0]


def test_comparison_page_is_readable(bin_logs: dict[str, Path]) -> None:
    paths = [str(bin_logs["bad_pid"]), str(bin_logs["normal_hover"])]
    at = _page(f"app.page_multi({paths!r}, ['a.bin', 'b.bin'], None, None)\n")
    at.radio[0].set_value("Öncesi / sonrası karşılaştırma").run()
    assert not at.exception
    assert any("(ATT_OSCILLATION)" in s.value for s in at.success)
    metrics, params = at.dataframe[0], at.dataframe[1]
    assert list(metrics.value.columns) == ["Metrik", "Önce", "Sonra", "Değişim"]
    digits = [len(v.lstrip("-0.").replace(".", "")) for v in metrics.value["Önce"] if float(v) < 100]
    assert max(digits) <= 3  # "0.24771" değil "0.248"
    assert list(params.value.columns) == ["Parametre", "Önce", "Sonra"]


def test_multi_page_with_a_broken_log(swarm_logs: list[Path], tmp_path: Path) -> None:
    junk = tmp_path / "bozuk.bin"
    junk.write_bytes(b"junk" * 100)
    at = _page(f"app.page_multi({[str(swarm_logs[0]), str(junk)]!r}, ['iyi.bin', 'bozuk.bin'], None, None)\n")
    assert any("bozuk.bin" in e.value for e in at.error)
    at.radio[0].set_value("Öncesi / sonrası karşılaştırma").run()
    assert not at.exception and any("bozuk.bin" in e.value for e in at.error)


def test_same_file_name_uploaded_twice(bin_logs: dict[str, Path]) -> None:
    """Farklı araçlardan aynı adlı iki log: seçilen satır doğru logu açmalı."""
    paths = [str(bin_logs["normal_hover"]), str(bin_logs["high_vibration"])]
    at = _page(f"app.page_logs({paths!r}, ['ucus.bin', 'ucus.bin'], None, False, None, False)\n")
    view = next(s for s in at.selectbox if s.label == "Görünüm")
    assert len(set(view.options)) == 3
    view.set_value(2).run()  # select_index eski Streamlit'te format_func'a metin verir
    assert not at.exception
    assert any("VIB_HIGH" in c.value for c in at.caption)


def test_bad_threshold_file_is_explained() -> None:
    at = _page("import streamlit as st\nst.write(repr(app.config_error(None, 'vibration: [1, 2')))\n"
               "st.write(repr(app.config_error(None, 'vibration: {warn: 20}')))\n")  # fmt: skip
    values = [m.value for m in at.markdown]
    assert any("YAML" in v for v in values) and "None" in values


def test_page_explains_a_broken_server_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    import fla.web

    app_file = Path(fla.web.__file__).with_name("streamlit_app.py")
    broken = tmp_path / "t.yaml"
    broken.write_text("battery: 3\n", encoding="utf-8")
    for cfg in (tmp_path / "yok.yaml", broken):
        monkeypatch.setenv("FLA_CONFIG", str(cfg))
        at = AppTest.from_file(str(app_file), default_timeout=120).run()
        assert not at.exception
        assert [e.value for e in at.error if "FLA_CONFIG" in e.value] and not at.header


def test_time_zoom_leaves_frequency_axes_alone() -> None:
    """FFT grafiğinin yatay ekseni frekanstır; bulgunun zaman aralığına kırpılmaz."""
    at = _page(
        "import plotly.graph_objects as go, streamlit as st\n"
        "fig = go.Figure(go.Scatter(x=[0, 100], y=[0, 1]))\n"
        "for k in ('imu_fft', 'path3d', 'battery'):\n"
        '    st.write(f"{k}={app.zoom(k, fig, (10.0, 20.0)).layout.xaxis.range is None}")\n'
    )
    assert {"imu_fft=True", "path3d=True", "battery=False"} <= {m.value for m in at.markdown}


def test_upload_folder_is_private() -> None:
    import os

    at = _page("import streamlit as st\nst.write('dir=' + str(app.upload_dir()))\n")
    d = Path(next(m.value for m in at.markdown if m.value.startswith("dir="))[4:])
    assert d.is_dir()
    if os.name == "posix":
        assert d.stat().st_mode & 0o077 == 0


def test_tlog_page_with_a_flight_log(bin_logs: dict[str, Path]) -> None:
    at = _page(f"app.page_tlog({str(bin_logs['normal_hover'])!r}, 'u.tlog')\n")
    assert any("uçuş logu" in e.value for e in at.error)


def test_api_reports_a_broken_server_config(  # type: ignore[no-untyped-def]
    client, bin_logs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sunucunun eşik dosyası hatalıysa bu, yüklenen logun hatası gibi görünmez; dosya yolu da dışarı verilmez."""
    for text in (None, "battery: 3\n", "battery: [1, 2\n"):
        cfg = tmp_path / "gizli_yol.yaml"
        cfg.unlink(missing_ok=True)
        if text is not None:
            cfg.write_text(text, encoding="utf-8")
        monkeypatch.setenv("FLA_CONFIG", str(cfg))
        with bin_logs["normal_hover"].open("rb") as fh:
            r = client.post("/analyze", files={"file": ("u.bin", fh)})
        assert r.status_code == 500 and "FLA_CONFIG" in r.json()["detail"]
        assert "gizli_yol" not in r.text
