"""Çekirdek birim testleri: modeller, yapılandırma, önbellek, yardımcı fonksiyonlar, özet."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fla.analyzers import util
from fla.config import deep_merge, load_config, section, unknown_keys
from fla.models import AnalysisResult, Finding, FlightLog, Severity, compute_score, score_color, score_label

ROOT = Path(__file__).resolve().parents[1]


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


def test_config_names_settings_that_have_no_effect(tmp_path: Path) -> None:
    """Yanlış yazılan ayar sessizce yok sayılırsa kullanıcı eşiği değiştirdiğini sanır."""
    user = tmp_path / "u.yaml"
    user.write_text(
        "battery: {cell_warn: 3.7, cell_critical_v: 3.1}\n"
        "batery: {cells: 4}\n"
        "cell_warn_v: 3.6\n"
        "zzz: {a: 1}\n"
        "profiles:\n"
        "  benim: {vibration: {warm: 20, critical: 50}}\n"
        "  large: {motors: {hover_throttle_warn: 0.7}}\n",
        encoding="utf-8",
    )
    assert unknown_keys(user) == [
        ("battery.cell_warn", "battery.cell_warn_v"),
        ("batery", "battery"),
        ("cell_warn_v", "battery.cell_warn_v"),
        ("zzz", None),
        ("profiles.benim.vibration.warm", "profiles.benim.vibration.warn"),
    ]
    assert unknown_keys(None) == [] == unknown_keys(ROOT / "config/thresholds.yaml")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("battery:\n  cell_warn_v: 3,6", "battery.cell_warn_v.*nokta"),  # ondalık virgül metin olarak okunur
        ("battery:\n  cell_warn_v:", "battery.cell_warn_v.*sayı"),
        ("battery:\n  cells: 4S", "battery.cells.*sayı"),
        ("battery: 3.5", "battery.*alt ayar"),
        ("security:\n  param_change_whitelist: WPNAV_*", "param_change_whitelist.*liste"),
        ("ml:\n  model: 3", "ml.model.*metin"),
        ("profiles:\n  benim:\n    battery: {cell_warn_v: abc}", "profiles.benim.battery.cell_warn_v.*sayı"),
        ("profiles:\n  benim: 3", "profiles.benim.*alt ayar"),
    ],
)
def test_config_rejects_wrong_types(tmp_path: Path, text: str, message: str) -> None:
    user = tmp_path / "u.yaml"
    user.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(user)


def test_config_accepts_valid_values(tmp_path: Path) -> None:
    user = tmp_path / "u.yaml"
    user.write_text(
        "battery: {cells: 6, cell_warn_v: 3}\nml: {model_path: m.joblib}\nesc:\n"
        "security: {param_change_whitelist: [WPNAV_*]}\n",
        encoding="utf-8",
    )
    cfg = load_config(user)
    assert cfg["battery"]["cells"] == 6 and cfg["ml"]["model_path"] == "m.joblib"
    assert cfg["esc"] == load_config()["esc"]  # boş bırakılan bölüm varsayılanları silmez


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


def test_cache_clear_only_removes_cached_logs(
    tmp_path: Path, bin_logs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Linux'ta eğitilmiş modeller önbellekle aynı klasördedir; FLA_CACHE_DIR ise herhangi bir klasör olabilir."""
    from fla import cache
    from fla.ml.detect import model_dir
    from fla.parsers import load_log

    root = tmp_path / "fla"
    monkeypatch.setenv("FLA_CACHE_DIR", str(root))
    monkeypatch.delenv("FLA_MODEL_DIR")
    model_dir().mkdir(parents=True)
    model = model_dir() / "iforest.joblib"
    model.write_bytes(b"egitilmis model")
    (root / "rag").mkdir()
    (root / "rag" / "abc.npy").write_bytes(b"x")
    foreign = [root / "notlar.txt", root / "projem" / "veri.csv"]
    for f in foreign:
        f.parent.mkdir(exist_ok=True)
        f.write_text("kullanıcı dosyası", encoding="utf-8")
    log = bin_logs["normal_hover"]
    load_log(log)
    assert cache.load(log) is not None

    assert cache.clear() == 1
    assert cache.load(log) is None and not (root / "rag" / "abc.npy").exists()
    assert model.read_bytes() == b"egitilmis model"
    assert all(f.exists() for f in foreign)


def test_cache_drops_the_least_recently_used_logs(
    tmp_path: Path, bin_logs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Önbellek sınırsız büyümez: sınır aşılınca en uzun süredir açılmayan log silinir, başka dosyalar kalır."""
    import os
    import shutil

    from fla import cache
    from fla.parsers import load_log

    monkeypatch.setenv("FLA_CACHE_DIR", str(tmp_path / "c"))
    logs = [Path(shutil.copy(bin_logs["normal_hover"], tmp_path / f"{n}.bin")) for n in "abc"]
    for i, p in enumerate(logs):
        os.utime(p, (1_700_000_000 + i, 1_700_000_000 + i))  # ayrı kayıtlar, aynı boyut
    a, b, c = logs
    for p in (a, b):
        load_log(p)
    one = cache.size_bytes() / 2e6
    for age, p in ((2000, a), (1000, b)):
        t = time.time() - age
        os.utime(cache.cache_dir() / cache.file_key(p), (t, t))
    own_file = tmp_path / "c" / "modelim.joblib"
    own_file.write_bytes(b"x")
    assert cache.load(a) is not None  # yeniden açıldı: artık en eski kullanılan b
    monkeypatch.setenv("FLA_CACHE_MAX_MB", str(2.5 * one))
    load_log(c)
    assert [cache.load(p) is not None for p in logs] == [True, False, True]
    assert own_file.exists()
    monkeypatch.setenv("FLA_CACHE_MAX_MB", "0")  # sınırsız
    load_log(b)
    assert all(cache.load(p) is not None for p in logs)


def test_cache_survives_two_writers(tmp_path: Path, bin_logs: dict[str, Path], monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Aynı logu iki süreç aynı anda önbelleğe yazarsa eksik tablolu kayıt oluşmamalı."""
    import threading

    from fla import cache
    from fla.parsers import load_log

    monkeypatch.setenv("FLA_CACHE_DIR", str(tmp_path / "cc"))
    flight = load_log(bin_logs["normal_hover"], use_cache=False)
    real = pd.DataFrame.to_parquet
    first_done, second_started = threading.Event(), threading.Event()
    second = threading.Thread(target=lambda: cache.save(flight))
    written = {"first": 0, "second": 0}

    def paused(df: pd.DataFrame, *a: object, **k: object) -> object:
        who = "second" if threading.current_thread() is second else "first"
        written[who] += 1
        if who == "first" and written[who] == 4:  # birinci yarıdayken ikinci yazmaya başlar
            second.start()
            assert second_started.wait(20)
        out = real(df, *a, **k)  # type: ignore[arg-type]
        if who == "second" and written[who] == 1:  # ikinci, birinci bitene kadar bekler
            second_started.set()
            assert first_done.wait(20)
        return out

    monkeypatch.setattr(pd.DataFrame, "to_parquet", paused)
    cache.save(flight)
    first_done.set()
    second.join(30)
    cached = cache.load(flight.source_path)
    assert cached is not None and cached.available_tables() == flight.available_tables()
    assert len(list((tmp_path / "cc").iterdir())) == 1  # yarım kalmış geçici klasör yok


def test_cache_with_missing_table_is_discarded(
    tmp_path: Path, bin_logs: dict[str, Path], monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    from fla.parsers import load_log

    monkeypatch.setenv("FLA_CACHE_DIR", str(tmp_path / "cc"))
    log = bin_logs["normal_hover"]
    load_log(log)
    (entry,) = (tmp_path / "cc").iterdir()
    (entry / "battery.parquet").unlink()
    again = load_log(log)
    assert not again.meta.get("from_cache") and again.battery is not None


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
    assert util.fmt_time(59.97) == "01:00.0" and util.fmt_time(119.96) == "02:00.0"
    assert util.fmt_span(75.24, 80.0) == "01:15.2–01:20.0"
    assert util.fmt_span(75.24) == util.fmt_span(75.24, 75.24) == "01:15.2"
    assert util.fmt_intervals([(9.0, 9.0), (12, 13)]) == "00:09.0, 00:12.0–00:13.0"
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


def _alt_log(alt: list[float], events: list[dict[str, object]], dt: float = 1.0) -> FlightLog:
    t = np.arange(len(alt)) * dt
    log = FlightLog("x.bin", "ardupilot", "copter", duration_s=float(t[-1]))
    log.ctun = pd.DataFrame({"alt": alt}, index=t)
    log.events = events  # type: ignore[assignment]
    return log


def test_airborne_ignores_altitude_offset_on_ground() -> None:
    """CTUN.Alt yerde 0 olmayabilir (EKF/baro ofseti). İniş algılayıcı kayıtları varsa yerde/havada kararı onundur."""
    alt = [1.9] * 30 + [10.0] * 40 + [1.6] * 30
    log = _alt_log(alt, [
        {"t": 0.0, "type": "arm"},
        {"t": 30.0, "type": "event", "name": "NOT_LANDED"},
        {"t": 71.0, "type": "event", "name": "LAND_COMPLETE"},
        {"t": 95.0, "type": "disarm"},
    ])  # fmt: skip
    assert util.airborne_intervals(log) == [(30.0, 71.0)]


def test_airborne_when_log_starts_in_flight() -> None:
    """Log havadayken başlarsa ilk kayıt LAND_COMPLETE olur; öncesi uçuş sayılmalı."""
    log = _alt_log([20.0] * 50 + [0.1] * 20, [
        {"t": 50.0, "type": "event", "name": "LAND_COMPLETE"},
        {"t": 55.0, "type": "disarm"},
    ])  # fmt: skip
    ((a, b),) = util.airborne_intervals(log)
    assert a == 0.0 and 48.0 <= b <= 50.0


def test_airborne_from_altitude_without_land_detector() -> None:
    log = _alt_log(
        [0.0] * 10 + [5.0] * 20 + [0.0] * 10, [{"t": 0.0, "type": "arm"}, {"t": 39.0, "type": "disarm"}]
    )
    ((a, b),) = util.airborne_intervals(log)
    assert 8.0 <= a <= 12.0 and 27.0 <= b <= 31.0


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


def test_narrative_counts_match_the_score_card() -> None:
    """Skor kartı bütün bulguları sayar; özet, skora katılmayanları ayrıca söylemeli."""
    from fla.narrative import build_narrative

    def text(*kinds: tuple[str, Severity]) -> str:
        fs = [Finding("a", f"X{i}", sev, "t", "d", "r", category=cat) for i, (cat, sev) in enumerate(kinds)]
        log = FlightLog("x.bin", "ardupilot", "copter")
        return str(build_narrative(AnalysisResult(log=log, findings=fs, score=50, summary={}))["general"])

    warn, crit, info = Severity.WARNING, Severity.CRITICAL, Severity.INFO
    mixed = text(("health", crit), ("health", warn), ("security", warn), ("security", crit), ("anomaly", warn),
                 ("anomaly", info))  # fmt: skip
    assert "1 kritik ve 1 uyarı seviyesinde sağlık bulgusu var." in mixed
    assert "Skora katılmayan 2 güvenlik ve 1 ML bulgusu da var." in mixed
    clean = text(("security", warn))
    assert "Sağlık kontrollerinde uyarı veya kritik sorun bulunmadı." in clean
    assert "Skora katılmayan 1 güvenlik bulgusu var." in clean
    assert "Skora katılmayan" not in text(("health", warn), ("security", info))


@pytest.mark.parametrize("vehicle", ["copter", "plane", "rover", "sub", "blimp"])
def test_narrative_names_the_vehicle(vehicle: str) -> None:
    from fla.narrative import build_narrative

    log = FlightLog("x.bin", "ardupilot", vehicle)
    text = build_narrative(AnalysisResult(log=log, findings=[], score=100, summary={}))["general"]
    assert not text.startswith("ArduPilot araç")


def test_timeline_and_flight_count_use_the_same_limits() -> None:
    """Kullanıcının irtifa eşiği özet sayısına da zaman çizelgesine de uygulanmalı."""
    from fla.summary import flight_summary

    t = np.arange(0, 60, 0.1)
    log = FlightLog("x.bin", "ardupilot", "copter", duration_s=60.0)
    log.baro = pd.DataFrame({"alt": np.where((t > 10) & (t < 40), 4.0, 0.0)}, index=t)
    log.events = [{"t": 1.0, "type": "arm"}, {"t": 50.0, "type": "disarm"}]
    for limit, flights in ((1.0, 1), (5.0, 0)):
        s = flight_summary(log, {"flight": {"airborne_alt_m": limit}})
        assert s["flights"] == flights
        assert sum(e["type"] == "takeoff" for e in s["timeline"]) == flights


def test_security_assessment_levels() -> None:
    from fla.security import assess

    assert assess([])["risk_level"] == "Düşük"
    assert assess([_f(Severity.WARNING, "security")])["risk_level"] == "Orta"
    assert assess([_f(Severity.CRITICAL, "security")])["risk_level"] == "Yüksek"
    assert assess([_f(Severity.CRITICAL, "health")])["risk_level"] == "Düşük"


def test_every_threshold_has_an_effect() -> None:
    """thresholds.yaml'da duran ama hiçbir yerde okunmayan ayar kullanıcıyı yanıltır."""
    import re

    import fla

    root = Path(fla.__file__).parent
    code = "\n".join(p.read_text(encoding="utf-8") for p in root.rglob("*.py"))

    def leaves(d: dict, prefix: str = "") -> list[tuple[str, str]]:  # type: ignore[type-arg]
        out: list[tuple[str, str]] = []
        for k, v in d.items():
            out += leaves(v, f"{prefix}{k}.") if isinstance(v, dict) else [(f"{prefix}{k}", str(k))]
        return out

    cfg = {k: v for k, v in load_config().items() if k != "profiles"}
    unused = [full for full, key in leaves(cfg) if not re.search(rf"[\"']{re.escape(key)}[\"']", code)]
    assert unused == []


def test_packaged_thresholds_match_the_repo_copy() -> None:
    assert (ROOT / "config/thresholds.yaml").read_text(encoding="utf-8") == (
        ROOT / "src/fla/data/thresholds.yaml"
    ).read_text(encoding="utf-8")


def _finding_codes(*folders: str) -> set[str]:
    """Kaynak koddaki bulgu kodları (aynı önekli otopilot parametreleri ve kod önekleri hariç)."""
    text = "\n".join(
        p.read_text(encoding="utf-8") for d in folders for p in (ROOT / "src/fla" / d).glob("*.py")
    )
    prefixes = "VIB|BAT|MOT|ESC|GPS|MAG|SENSOR|ATT|EKF|PWR|EVT|PLANE|SEC|ML|SWARM"
    found = set(re.findall(rf"""["']((?:{prefixes})_[A-Z0-9_]+)["']""", text))
    return found - {"BAT_N_CELLS", "EKF_PRIMARY", "MOT_THST_HOVER", "VIB_HIGH"}


def test_every_finding_code_is_documented() -> None:
    doc = (ROOT / "docs/analizler.md").read_text(encoding="utf-8")
    assert {c for c in _finding_codes("analyzers", "security", "ml", "swarm") if c not in doc} == set()


def test_every_live_alert_is_documented() -> None:
    code = (ROOT / "src/fla/live.py").read_text(encoding="utf-8")
    table = (ROOT / "docs/kullanim.md").read_text(encoding="utf-8")
    alerts = {c.rstrip("_") for c in re.findall(r"""["'](LIVE_[A-Z_]+)""", code)}
    assert {a for a in alerts if a not in table} == set()


def test_every_finding_code_has_a_knowledge_note() -> None:
    """Bir log analizinde çıkabilecek her bulgunun, dil modeline verilen notlarda karşılığı olmalı."""
    from fla.llm.rag import load_chunks

    known = {code for c in load_chunks() for code in c.codes}
    assert _finding_codes("analyzers", "security", "ml") - known == set()


def test_consumption_is_reported_only_when_the_counter_moves() -> None:
    """Akım sensörü yoksa otopilot tüketimi hep 0 yazar; bu bir ölçüm değildir."""
    from fla.models import FlightLog
    from fla.summary import flight_summary

    t = pd.Index(np.arange(0, 60, 0.5), name="t")
    log = FlightLog("x", "ardupilot", "copter")
    log.battery = pd.DataFrame({"voltage": 15.0, "consumed_mah": 0.0}, index=t)
    assert "consumed_mah" not in flight_summary(log)
    log.battery["consumed_mah"] = np.linspace(100.0, 400.0, len(t))
    assert flight_summary(log)["consumed_mah"] == 300.0
