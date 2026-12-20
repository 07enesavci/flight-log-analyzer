"""ML anomali tespiti testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fla.ml.base import AnomalyModel
from fla.ml.detect import MODEL_TYPES, detect_anomalies, get_model, make_model, train, train_from_logs
from fla.ml.features import CHANNELS, STATS, channel_grid, feature_names, window_features
from fla.parsers import load_log


@pytest.fixture(scope="module")
def normal_flights(bin_logs: dict[str, Path]):  # type: ignore[no-untyped-def]
    from fla.ml.detect import synthetic_normal_flights

    return synthetic_normal_flights(n=8)


def test_features(bin_logs: dict[str, Path]) -> None:
    f = load_log(bin_logs["normal_mission"], use_cache=False)
    grid = channel_grid(f)
    assert list(grid.columns) == list(CHANNELS) and len(grid) > 400
    wf = window_features(f)
    assert wf.X.shape == (len(wf.t), len(CHANNELS) * len(STATS)) and wf.names == feature_names()
    assert np.all(np.diff(wf.t) > 0)
    # pencere merkezleri havada geçen süre içinde
    assert wf.t.min() > 5 and wf.t.max() < f.duration_s


def test_features_missing_tables() -> None:
    from fla.models import FlightLog

    wf = window_features(FlightLog("e", "ardupilot", "copter"))
    assert wf.empty and wf.X.shape[1] == len(feature_names())


@pytest.mark.parametrize("mt", MODEL_TYPES)
def test_models_detect_vibration(mt: str, normal_flights, bin_logs: dict[str, Path], tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    if mt == "lstm":
        pytest.importorskip("torch")
    model = train(normal_flights, mt)
    assert model.kind == mt and model.n_train_ > 100
    vib = load_log(bin_logs["high_vibration"], use_cache=False)
    out = detect_anomalies(vib, model=model)
    assert out["findings"], f"{mt} titreşim anomalisini bulmalı"
    assert all(f.code == "ML_ANOMALY" and f.category == "anomaly" for f in out["findings"])
    assert any("titreşim" in f.description.lower() for f in out["findings"]), [
        f.description for f in out["findings"]
    ]
    assert len(out["series"]["t"]) == out["n_windows"] == len(out["series"]["score"])
    assert min(out["series"]["score"]) >= 0.0 and max(out["series"]["score"]) <= 1.0
    normal = load_log(bin_logs["normal_hover"], use_cache=False)
    # OCSVM daha pürüzsüz sınır çizer ve kalkış/iniş geçişlerinde biraz daha fazla işaret üretir
    assert detect_anomalies(normal, model=model)["anomaly_fraction"] < (0.10 if mt == "ocsvm" else 0.05)
    # kaydet / yükle
    p = model.save(tmp_path / f"{mt}.joblib")
    m2 = AnomalyModel.load(p)
    wf = window_features(vib)
    np.testing.assert_allclose(m2.score(wf.X), model.score(wf.X))


def test_model_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Bilinmeyen model"):
        make_model("xgb")
    with pytest.raises(ValueError, match="çok az"):
        make_model("iforest").fit(np.zeros((5, 3)), ["a__mean", "b__mean", "c__mean"])
    import joblib

    p = tmp_path / "bad.joblib"
    joblib.dump({"not": "a model"}, p)
    with pytest.raises(ValueError):
        AnomalyModel.load(p)
    m = make_model("iforest").fit(
        np.random.default_rng(0).normal(size=(200, 3)), ["a__mean", "b__mean", "c__mean"]
    )
    m.feature_version = -1
    m.save(tmp_path / "old.joblib")
    with pytest.raises(ValueError, match="sürümü"):
        AnomalyModel.load(tmp_path / "old.joblib")
    assert m.score(np.empty((0, 3))).size == 0


def test_explain_ranks_channels() -> None:
    rng = np.random.default_rng(0)
    names = ["vibe_z__mean", "hdop__mean", "mag_rel__mean"]
    m = make_model("iforest").fit(rng.normal(size=(300, 3)), names)
    top = m.explain(np.array([[0.0, 40.0, 0.0]]), top=2)
    assert top[0][0] == "hdop" and top[0][1] == "HDOP"
    # eğitim aralığı dışı koruması: uç değer yüksek skor almalı
    assert m.score(np.array([[0.0, 40.0, 0.0]]))[0] >= 0.9
    assert m.score(np.array([[0.0, 0.0, 0.0]]))[0] < 0.6


def test_get_model_trains_default_and_caches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import fla.ml.detect as det

    original = det.synthetic_normal_flights
    monkeypatch.setenv("FLA_MODEL_DIR", str(tmp_path / "m"))
    monkeypatch.setenv("FLA_PACKAGED_MODEL", "0")  # paket modeli yokmuş gibi: sentetik eğitim yolu
    monkeypatch.setattr(det, "_MODEL_CACHE", {})
    monkeypatch.setattr(det, "synthetic_normal_flights", lambda: original(n=4))
    m = get_model("iforest")
    assert list((tmp_path / "m").glob("iforest_v*.joblib"))
    assert get_model("iforest") is m
    det._MODEL_CACHE.clear()
    assert get_model("iforest").n_train_ == m.n_train_  # diskten yüklenir
    with pytest.raises(FileNotFoundError):
        get_model("iforest", tmp_path / "missing.joblib")
    assert m.synth_version == det.SYNTH_VERSION

    # simülatör sürümü değişince eski sentetik model yeniden eğitilir ...
    calls = []
    monkeypatch.setattr(det, "synthetic_normal_flights", lambda: calls.append(1) or original(n=4))
    m.synth_version = det.SYNTH_VERSION - 1
    m.save(det.default_model_path("iforest"))
    det._MODEL_CACHE.clear()
    assert get_model("iforest").synth_version == det.SYNTH_VERSION and calls == [1]
    # ... ama kullanıcının kendi loglarıyla eğittiği model (synth_version=None) korunur
    m.synth_version = None
    m.save(det.default_model_path("iforest"))
    det._MODEL_CACHE.clear()
    assert get_model("iforest").synth_version is None and calls == [1]


def test_train_from_logs_and_pipeline(
    bin_logs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fla.ml.detect as det

    out = tmp_path / "my.joblib"
    p, info = train_from_logs([str(bin_logs["normal_hover"]), str(bin_logs["normal_mission"])], out=out)
    assert p == out and out.exists() and info["n_flights"] == 2
    from fla.config import load_config
    from fla.pipeline import analyze_flight

    cfg = load_config()
    cfg["ml"]["model_path"] = str(out)
    monkeypatch.setattr(det, "_MODEL_CACHE", {})
    r = analyze_flight(load_log(bin_logs["gps_loss"], use_cache=False), cfg, ml=True)
    assert r.anomaly is not None and r.anomaly["n_windows"] > 10
    assert "ml" not in r.analyzers_skipped
    assert (
        r.score == analyze_flight(load_log(bin_logs["gps_loss"], use_cache=False), cfg).score
    )  # ML skoru etkilemez
    assert "anomaly" in r.to_dict() and "series" not in (r.to_dict()["anomaly"] or {})


@pytest.mark.slow
def test_evaluate_rule_ml_hybrid() -> None:
    from fla.ml.evaluate import evaluate

    res = evaluate(n_seeds=1, model_types=("iforest",))
    m = res["methods"]
    assert m["ML (iforest)"]["f1"] > 0.6 and m["Kural"]["f1"] > 0.5
    assert m["Hibrit (kural+iforest)"]["recall"] >= m["Kural"]["recall"]
    assert m["ML (iforest)"]["false_alarm_rate"] < 0.05


def test_lstm_sequences_and_missing_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from fla.ml.lstm import LSTMAutoencoderModel, _sequences

    Z = np.arange(12, dtype=float).reshape(4, 3)
    S = _sequences(Z, 3)
    assert S.shape == (4, 3, 3)
    np.testing.assert_array_equal(S[0], [Z[0], Z[0], Z[0]])  # başta ilk satırla dolgu
    np.testing.assert_array_equal(S[3], Z[1:4])  # pencere kendisiyle biter

    real_import = builtins.__import__

    def fake_import(name: str, *a: object, **k: object) -> object:
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="deep"):
        LSTMAutoencoderModel().fit(
            np.random.default_rng(0).normal(size=(50, 3)), ["a__mean", "b__mean", "c__mean"]
        )


def test_packaged_real_model_is_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Paketteki normal uçuş verisiyle model eğitilir (sentetik eğitim yok); kullanıcı modeli önceliklidir."""
    import fla.ml.detect as det

    pk = det.packaged_training_data()
    assert pk is not None, "paket eğitim verisi eksik (scripts/build_default_model.py)"
    assert pk.X.shape[1] == len(pk.names) and len(pk.X) > 1000 and "gerçek" in pk.note
    monkeypatch.setenv("FLA_MODEL_DIR", str(tmp_path / "m"))
    monkeypatch.setattr(det, "_MODEL_CACHE", {})
    monkeypatch.setattr(
        det, "synthetic_normal_flights", lambda *a, **k: pytest.fail("sentetik eğitim yapılmamalı")
    )
    for mt in ("iforest", "autoencoder"):
        m = get_model(mt)
        assert m.synth_version is None and m.packaged_digest == pk.digest and "gerçek" in m.training_note
        assert det.default_model_path(mt).exists()  # önbelleğe kaydedildi
    det._MODEL_CACHE.clear()
    assert get_model("iforest").packaged_digest == pk.digest  # diskten yüklenir

    rng = np.random.default_rng(0)
    other = det.make_model("iforest").fit(rng.normal(size=(200, len(pk.names))), pk.names)
    # varsayılan konumda eski sentetik model → paket verisiyle yeniden eğitilir
    other.synth_version = det.SYNTH_VERSION
    other.save(det.default_model_path("iforest"))
    det._MODEL_CACHE.clear()
    assert get_model("iforest").packaged_digest == pk.digest
    # paket verisi değişmişse (eski özet) yeniden eğitilir
    other.synth_version, other.packaged_digest = None, "eski"
    other.save(det.default_model_path("iforest"))
    det._MODEL_CACHE.clear()
    assert get_model("iforest").packaged_digest == pk.digest
    # kullanıcının kendi eğittiği model (synth_version=None, paket özeti yok) korunur
    other.packaged_digest = None
    other.save(det.default_model_path("iforest"))
    det._MODEL_CACHE.clear()
    m = get_model("iforest")
    assert m.packaged_digest is None and m.training_note == ""
