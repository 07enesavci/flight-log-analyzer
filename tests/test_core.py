"""Çekirdek birim testleri: modeller, yapılandırma, önbellek, yardımcı fonksiyonlar, özet."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fla.analyzers import util
from fla.config import deep_merge, load_config, section
from fla.models import AnalysisResult, Finding, FlightLog, Severity, compute_score, score_color, score_label


def _f(sev: Severity, cat: str = "health", code: str = "X_Y") -> Finding:
    return Finding(
        "t", code, sev, "başlık", "açıklama", "öneri", 1.0, 2.0, {"v": np.float64(1.5)}, category=cat
    )


# ---------------------------------------------------------------------- modeller
def test_compute_score_rules() -> None:
    assert compute_score([]) == 100
    assert compute_score([_f(Severity.CRITICAL)]) == 80
    assert compute_score([_f(Severity.WARNING), _f(Severity.INFO)]) == 93
    assert compute_score([_f(Severity.CRITICAL)] * 10) == 0
    # güvenlik ve ML bulguları sağlık skorunu etkilemez
    assert compute_score([_f(Severity.CRITICAL, "security"), _f(Severity.WARNING, "anomaly")]) == 100
    assert compute_score([_f(Severity.WARNING)], {"warning": 10}) == 90


def test_score_label_and_color() -> None:
    assert score_label(95) == "İyi" and score_label(60) == "Dikkat" and score_label(10) == "Kötü"
    assert score_label(85, has_critical=True) == "Dikkat"
    assert (
        score_color(85) == "#2ca02c" and score_color(85, True) == "#e6a700" and score_color(20) == "#d62728"
    )


def test_finding_roundtrip() -> None:
    f = _f(Severity.WARNING)
    d = f.to_dict()
    json.dumps(d)  # numpy değerleri JSON'a uygun olmalı
    g = Finding.from_dict(d)
    assert g.severity is Severity.WARNING and g.code == f.code and g.t_start == 1.0
    assert Severity.CRITICAL.rank > Severity.WARNING.rank > Severity.INFO.rank
    assert Severity.CRITICAL.label_tr == "Kritik"


def test_result_to_dict_is_json(analyzed) -> None:  # type: ignore[no-untyped-def]
    r: AnalysisResult = analyzed("gps_spoofing")
    d = r.to_dict()
    s = json.dumps(d, ensure_ascii=False)
    assert "SEC_GPS_IMU_MISMATCH" in s
    assert d["counts"] == r.counts()
    assert r.health_findings and r.security_findings
    assert all(f.category == "security" for f in r.security_findings)


def test_flightlog_helpers() -> None:
    log = FlightLog("x.bin", "ardupilot", "copter", duration_s=100.0)
    log.events = [{"t": 10.0, "type": "arm"}, {"t": 50.0, "type": "disarm"}, {"t": 60.0, "type": "arm"}]
    assert log.armed_intervals() == [(10.0, 50.0), (60.0, 100.0)]
    assert log.events_of("arm") and not log.has("gps")
    log.gps = pd.DataFrame({"lat": [1.0]}, index=[0.0])
    assert log.has("gps") and "gps" in log.available_tables()
    assert log.table("nope") is None


# ---------------------------------------------------------------------- yapılandırma
def test_config_default_and_profile(tmp_path: Path) -> None:
    cfg = load_config()
    assert cfg["vibration"]["warn"] == 30.0
    large = load_config(profile="large")
    assert large["vibration"] != cfg["vibration"] or large["motors"] != cfg["motors"]
    with pytest.raises(KeyError, match="Bilinmeyen profil"):
        load_config(profile="yok")
    user = tmp_path / "u.yaml"
    user.write_text("vibration:\n  warn: 12.5\n", encoding="utf-8")
    c = load_config(user)
    assert c["vibration"]["warn"] == 12.5 and c["vibration"]["critical"] == 60.0
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad)


def test_config_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    user = tmp_path / "e.yaml"
    user.write_text("battery:\n  cell_warn: 3.7\n", encoding="utf-8")
    monkeypatch.setenv("FLA_CONFIG", str(user))
    assert load_config()["battery"]["cell_warn"] == 3.7


def test_deep_merge_and_section() -> None:
    a = {"x": {"y": 1, "z": 2}, "k": 1}
    b = {"x": {"y": 5}, "n": 3}
    m = deep_merge(a, b)
    assert m == {"x": {"y": 5, "z": 2}, "k": 1, "n": 3}
    assert a["x"]["y"] == 1  # girdi değişmemeli
    assert section({"a": {"b": 1}}, "a") == {"b": 1}
    assert section({}, "a") == {}


# ---------------------------------------------------------------------- önbellek
def test_cache_roundtrip_and_invalidation(tmp_path: Path, bin_logs: dict[str, Path]) -> None:
    import shutil

    from fla import cache
    from fla.parsers import load_log

    p = tmp_path / "c.bin"
    shutil.copy(bin_logs["low_battery"], p)
    first = load_log(p)
    assert not first.meta.get("from_cache")
    second = load_log(p)
    assert second.meta.get("from_cache")
    pd.testing.assert_frame_equal(first.battery, second.battery, check_freq=False)
    assert second.events == first.events and second.params == first.params
    assert second.start_time_utc == first.start_time_utc
    assert cache.size_bytes() > 0
    # dosya değişirse önbellek geçersiz olmalı
    data = p.read_bytes()
    p.write_bytes(data[:-100])
    third = load_log(p)
    assert not third.meta.get("from_cache")
    assert cache.clear() >= 1
    assert cache.load(p) is None


def test_cache_dir_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from fla import cache

    monkeypatch.setenv("FLA_CACHE_DIR", str(tmp_path / "cc"))
    assert cache.cache_dir() == tmp_path / "cc"
    monkeypatch.delenv("FLA_CACHE_DIR")
    assert cache.cache_dir().name in ("cache", "fla")


# ---------------------------------------------------------------------- yardımcılar
def test_runs_and_intervals() -> None:
    t = np.arange(10, dtype=float)
    m = np.array([0, 1, 1, 0, 0, 1, 1, 1, 0, 1], dtype=bool)
    assert util.runs(m, t) == [(1.0, 2.0), (5.0, 7.0), (9.0, 9.0)]
    assert util.runs(m, t, min_duration=1.5) == [(5.0, 7.0)]
    assert util.runs(np.zeros(3, bool), t[:3]) == []
    assert util.merge_intervals([(5, 6), (0, 1), (1.5, 2)], gap=0.6) == [(0, 2), (5, 6)]
    assert util.total_duration([(0, 1), (2, 4)]) == 3.0
    assert list(util.in_intervals(t, [(2, 3)])) == [False, False, True, True] + [False] * 6


def test_fmt_helpers() -> None:
    assert util.fmt_time(None) == "-" and util.fmt_time(float("nan")) == "-"
    assert util.fmt_time(75.25) == "01:15.2" or util.fmt_time(75.25) == "01:15.3"
    assert util.fmt_time(-3) == "00:00.0"
    assert "(+1 aralık)" in util.fmt_intervals([(0, 1), (2, 3), (4, 5), (6, 7)])


def test_geo_and_angles() -> None:
    np.testing.assert_allclose(util.wrap180(np.array([190.0, -190.0, 10.0])), [-170.0, 170.0, 10.0])
    d = util.haversine_m(np.array([41.0]), np.array([29.0]), np.array([41.001]), np.array([29.0]))
    assert 110 < d[0] < 112
    n, e = util.to_local_ne(np.array([41.001]), np.array([29.001]), 41.0, 29.0)
    assert 110 < float(n[0]) < 112 and 80 < float(e[0]) < 86


def test_dominant_peak_and_uniform() -> None:
    fs = 200.0
    t = np.arange(0, 20, 1 / fs)
    x = 3 * np.sin(2 * np.pi * 62 * t) + np.random.default_rng(0).normal(0, 0.5, len(t))
    pk = util.dominant_peak(x, fs, 10, 95)
    assert pk is not None and abs(pk["freq"] - 62) < 1.5 and pk["ratio"] > 10 and 2 < pk["amplitude"] < 4
    assert util.dominant_peak(x[:10], fs, 10, 95) is None
    s = pd.Series(x[:400], index=t[:400])
    arr, f = util.uniform(s)
    assert abs(f - fs) < 1 and len(arr) >= 399
    assert abs(util.sample_rate(s.index) - fs) < 1
    np.testing.assert_allclose(util.interp_to(pd.Series([0.0, 10.0], index=[0.0, 10.0]), [5.0]), [5.0])
    assert np.isnan(util.interp_to(pd.Series([np.nan], index=[0.0]), [1.0])).all()


def test_flight_phases(bin_logs: dict[str, Path]) -> None:
    from fla.parsers import load_log

    f = load_log(bin_logs["normal_hover"], use_cache=False)
    ivs = util.airborne_intervals(f)
    assert len(ivs) == 1 and ivs[0][1] - ivs[0][0] > 50
    alt = util.altitude_series(f)
    assert alt is not None and 9 < alt.max() < 12
    thr = util.throttle_series(f)
    assert thr is not None and 0.2 < thr.median() < 0.7
    assert util.airborne_part(None, f) is None


# ---------------------------------------------------------------------- özet ve anlatım
def test_summary_and_narrative(analyzed) -> None:  # type: ignore[no-untyped-def]
    from fla.narrative import build_narrative, narrative_text

    r = analyzed("low_battery")
    s = r.summary
    assert s["flights"] == 1 and s["airborne_s"] > 60 and s["battery_min_v"] < s["battery_start_v"]
    assert any(m["mode"] == "LAND" for m in s["modes"])
    assert s["timeline"]
    n = build_narrative(r)
    assert "ArduPilot" in n["general"] and n["issues"] and n["recommendations"]
    txt = narrative_text(r)
    assert "UÇUŞ ÖZETİ" in txt
    clean = build_narrative(analyzed("normal_hover"))
    assert not clean["issues"]


def test_security_assessment_levels() -> None:
    from fla.security import assess

    assert assess([])["risk_level"] == "Düşük"
    assert assess([_f(Severity.WARNING, "security")])["risk_level"] == "Orta"
    assert assess([_f(Severity.CRITICAL, "security")])["risk_level"] == "Yüksek"
    assert assess([_f(Severity.CRITICAL, "health")])["risk_level"] == "Düşük"
