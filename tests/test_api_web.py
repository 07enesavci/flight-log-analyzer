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
