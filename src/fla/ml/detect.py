"""ML anomali tespiti: model seçimi/yükleme, eğitim ve uçuş üzerinde çıkarım."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fla.analyzers.util import merge_intervals
from fla.ml.base import AnomalyModel
from fla.ml.features import FEATURE_VERSION, feature_names, stack_flights, window_features
from fla.models import Finding, FlightLog, Severity

log = logging.getLogger(__name__)

MODEL_TYPES = ("iforest", "ocsvm", "autoencoder", "lstm")
_MODEL_CACHE: dict[str, AnomalyModel] = {}


def make_model(model_type: str = "iforest", **params: Any) -> AnomalyModel:
    if model_type == "iforest":
        from fla.ml.isolation_forest import IsolationForestModel

        return IsolationForestModel(**params)
    if model_type == "ocsvm":
        from fla.ml.isolation_forest import OneClassSVMModel

        return OneClassSVMModel(**params)
    if model_type == "autoencoder":
        from fla.ml.autoencoder import AutoencoderModel

        return AutoencoderModel(**params)
    if model_type == "lstm":
        from fla.ml.lstm import LSTMAutoencoderModel

        return LSTMAutoencoderModel(**params)
    raise ValueError(f"Bilinmeyen model tipi: {model_type} (seçenekler: {', '.join(MODEL_TYPES)})")


def model_dir() -> Path:
    env = os.environ.get("FLA_MODEL_DIR")
    if env:
        return Path(env)
    from fla.cache import cache_dir

    return cache_dir().parent / "models" if cache_dir().name == "cache" else cache_dir() / "models"


# Varsayılan model sentetik uçuşlarla eğitilir. Simülatörün davranışı (rüzgâr, gürültü ...) her
# değiştiğinde bu sayı artırılmalıdır; diskteki eski sentetik model o zaman kendiliğinden yeniden
# eğitilir (yoksa yeni normal uçuşları anomali sayar). Kullanıcının kendi loglarıyla eğittiği
# modeller (synth_version=None) bundan etkilenmez.
SYNTH_VERSION = 2


def default_model_path(model_type: str = "iforest") -> Path:
    return model_dir() / f"{model_type}_v{FEATURE_VERSION}.joblib"


@dataclass
class PackagedData:
    X: np.ndarray
    flights: np.ndarray  # her pencerenin uçuş numarası
    names: list[str]
    note: str
    digest: str


def packaged_data_path() -> Path:
    return (
        Path(__file__).resolve().parent.parent / "data" / "models" / f"normal_windows_v{FEATURE_VERSION}.npz"
    )


def packaged_training_data() -> PackagedData | None:
    """Pakette gelen normal uçuş pencereleri (gerçek PX4 + sentetik; ``scripts/build_default_model.py``).

    Model nesnesi değil özellik matrisi dağıtılır: pickle'lanmış sklearn modelleri farklı sklearn/numpy
    sürümlerinde yüklenemeyebilir, özellik matrisi ise her sürümde aynı modeli eğitir.
    ``FLA_PACKAGED_MODEL=0`` ile devre dışı bırakılır (o zaman sentetik uçuşlarla eğitilir).
    """
    if os.environ.get("FLA_PACKAGED_MODEL", "1") == "0":
        return None
    p = packaged_data_path()
    if not p.is_file():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            names = [str(n) for n in z["names"]]
            if names != feature_names():
                log.warning("Paket eğitim verisinin öznitelikleri güncel değil, kullanılmıyor: %s", p)
                return None
            return PackagedData(
                np.asarray(z["X"], dtype=float), z["flights"], names, str(z["note"]), str(z["digest"])
            )
    except Exception as exc:
        log.warning("Paket eğitim verisi okunamadı (%s): %s", p, exc)
        return None


def train(
    flights: list[FlightLog], model_type: str = "iforest", cfg: dict[str, Any] | None = None
) -> AnomalyModel:
    feats = [window_features(f, cfg) for f in flights]
    feats = [w for w in feats if not w.empty]
    if not feats:
        raise ValueError("Eğitim uçuşlarında havada geçen süre bulunamadı.")
    X, numbers = stack_flights(feats)
    return make_model(model_type).fit(X, feats[0].names, numbers)


def synthetic_normal_flights(n: int = 16, seed0: int = 1000) -> list[FlightLog]:
    """Varsayılan model için sentetik normal uçuşlar (hover + görev, hafif rüzgâr çeşitliliği)."""
    import tempfile

    from fla.parsers import load_log
    from fla.sim.flight import simulate, write_bin
    from fla.sim.scenarios import get_scenario

    flights = []
    with tempfile.TemporaryDirectory() as d:
        for i in range(n):
            sc = get_scenario("normal_hover" if i % 2 == 0 else "normal_mission")
            cfg = sc.config(seed0 + i)
            cfg.wind_mps = 1.0 + (i % 4) * 0.8
            p = Path(d) / f"n{i}.bin"
            write_bin(simulate(cfg), str(p))
            flights.append(load_log(str(p), use_cache=False))
    return flights


def _report_own_old_model(model_type: str) -> None:
    """Kullanıcının kendi loglarıyla eğittiği model eski öznitelik sürümünden kaldıysa yeniden eğitmesini söyler."""
    import joblib

    for p in sorted(model_dir().glob(f"{model_type}_v*.joblib")):
        if p == default_model_path(model_type):
            continue
        try:
            m = joblib.load(p)
        except Exception as exc:  # okunamayan eski dosya zaten kullanılmıyor
            log.debug("Eski model okunamadı (%s): %s", p, exc)
            continue
        if getattr(m, "synth_version", None) is None and getattr(m, "packaged_digest", None) is None:
            log.warning(
                "Kendi uçuşlarınızla eğitilmiş %s modeli eski sürümden kaldığı için kullanılmıyor (%s); "
                "hazır model kullanılacak. Yeniden eğitmek için: fla ml train <loglar> --model %s",
                model_type, p, model_type,
            )  # fmt: skip


def get_model(model_type: str = "iforest", path: str | Path | None = None) -> AnomalyModel:
    """Model yükler.

    Sıra: ``path`` verilmişse o dosya; yoksa kullanıcının ``fla ml train`` ile eğittiği varsayılan konumdaki
    model; o da yoksa paketteki normal uçuş verisiyle (gerçek PX4 + sentetik) eğitilip kaydedilen model; o da
    yoksa sentetik normal uçuşlarla eğitilip kaydedilen model.
    """
    p = Path(path) if path else default_model_path(model_type)
    key = str(p)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    model: AnomalyModel | None = None
    if p.exists():
        try:
            model = AnomalyModel.load(p)
        except Exception as exc:  # bozuk/eski model → yeniden eğit
            log.warning("Model yüklenemedi (%s): %s — yeniden eğitiliyor", p, exc)
        sv = getattr(model, "synth_version", None)  # alan yoksa/None: kullanıcı loglarıyla eğitilmiş, dokunma
        if model is not None and not path and sv is not None and sv != SYNTH_VERSION:
            log.info("Varsayılan model eski simülatör sürümüyle (%s) eğitilmiş, yeniden eğitiliyor", sv)
            model = None
        pk = packaged_training_data() if model is not None and not path else None
        if pk is not None and model is not None:
            pdig = getattr(model, "packaged_digest", None)
            if sv is not None or (pdig is not None and pdig != pk.digest):
                model = (
                    None  # sentetik ya da eski paket verisiyle eğitilmiş: güncel paket verisiyle yeniden eğit
                )
    if model is None and not path:
        _report_own_old_model(model_type)
        pk = packaged_training_data()
        if pk is not None:
            log.info("Varsayılan %s modeli paketteki normal uçuş verisiyle eğitiliyor", model_type)
            model = make_model(model_type).fit(pk.X, pk.names, pk.flights)
            model.training_note = pk.note
            model.packaged_digest = pk.digest
            try:
                model.save(p)
            except OSError as exc:
                log.warning("Model kaydedilemedi: %s", exc)
    if model is None:
        if path:
            raise FileNotFoundError(f"Model dosyası bulunamadı: {p}")
        log.info("Varsayılan %s modeli sentetik normal uçuşlarla eğitiliyor", model_type)
        model = train(synthetic_normal_flights(), model_type)
        model.synth_version = SYNTH_VERSION
        try:
            model.save(p)
        except OSError as exc:  # salt okunur ortam: bellekte kullan
            log.warning("Model kaydedilemedi: %s", exc)
    _MODEL_CACHE[key] = model
    return model


def train_from_logs(
    paths: list[str], model_type: str = "iforest", out: str | Path | None = None
) -> tuple[Path, dict[str, Any]]:
    from fla.parsers import load_log

    make_model(model_type)  # yanlış ad veya eksik PyTorch, loglar okunmadan önce anlaşılsın
    flights, skipped = [], {}
    for p in paths:
        try:
            flights.append(load_log(p))
        except (OSError, ValueError) as exc:  # bozuk veya boş tek log eğitimi durdurmasın
            skipped[p] = str(exc)
    if not flights:
        raise ValueError("Okunabilen log yok. " + " ".join(skipped.values()))
    model = train(flights, model_type)
    target = Path(out) if out else default_model_path(model_type)
    model.save(target)
    _MODEL_CACHE.pop(str(target), None)
    info = {"n_windows": model.n_train_, "n_features": len(model.names), "n_flights": len(flights)}
    return target, {**info, "skipped": skipped}


def detect_anomalies(
    flight: FlightLog,
    cfg: dict[str, Any] | None = None,
    model: AnomalyModel | None = None,
    model_type: str | None = None,
) -> dict[str, Any]:
    """Uçuşun pencere bazında anomali skorları + eşik üstü bölgeler için bulgular."""
    mcfg = (cfg or {}).get("ml", {})
    mt = model_type or str(mcfg.get("model", "iforest"))
    model = model or get_model(mt, mcfg.get("model_path"))
    thr = float(mcfg.get("score_threshold", 0.6))
    note = getattr(model, "training_note", "") or (
        "sentetik normal uçuşlar"
        if getattr(model, "synth_version", None) is not None
        else "kullanıcı uçuşları"
    )
    wf = window_features(flight, cfg)
    if wf.empty:
        return {
            "findings": [],
            "model": model.kind,
            "training": note,
            "n_windows": 0,
            "threshold": thr,
            "anomaly_fraction": 0.0,
        }
    score = model.score(wf.X)
    half = float(mcfg.get("window_s", 2.0)) / 2
    hit = score > thr
    ivs = merge_intervals([(t - half, t + half) for t in wf.t[hit]], gap=1.0)
    min_dur = float(mcfg.get("min_duration_s", 2.0))
    findings: list[Finding] = []
    for a, b in ivs:
        if b - a < min_dur:
            continue
        sel = (wf.t >= a) & (wf.t <= b)
        peak = float(score[sel].max())
        top = model.explain(wf.X[sel])
        chans = ", ".join(f"{tr} (z≈{z:.0f})" for _, tr, z in top)
        sev = Severity.WARNING if peak >= float(mcfg.get("warning_score", 0.9)) else Severity.INFO
        findings.append(
            Finding(
                analyzer="ml",
                code="ML_ANOMALY",
                severity=sev,
                title="ML: olağan dışı davranış",
                description=(
                    f"Uçuş {b - a:.0f} sn boyunca normal uçuşlardan saptı (en yüksek skor {peak:.2f}, eşik "
                    f"{thr:.2f}). En çok sapan sinyaller: {chans}."
                ),
                recommendation=(
                    "Bu zaman aralığını grafiklerde inceleyin. Kural tabanlı bir bulgu aynı aralıkta değilse, "
                    "sapan sinyalleri (yukarıda) kontrol edin. Kendi normal uçuşlarınızla modeli eğitmek "
                    "(fla ml train) yanlış alarmları azaltır."
                ),
                t_start=a,
                t_end=b,
                metrics={"peak_score": round(peak, 3), "top_channels": [c for c, _, _ in top]},
                plot_hint=["anomaly"],
                category="anomaly",
            )
        )
    return {
        "findings": findings,
        "series": {"t": wf.t.tolist(), "score": np.round(score, 4).tolist()},
        "threshold": thr,
        "model": model.kind,
        "training": note,
        "n_windows": len(wf.t),
        "anomaly_fraction": float(hit.mean()),
    }
