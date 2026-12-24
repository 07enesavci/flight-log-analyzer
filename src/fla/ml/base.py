"""Anomali modelleri için ortak taban: ön işleme, skor kalibrasyonu, açıklama, kaydet/yükle."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from fla.ml.features import CHANNELS, FEATURE_VERSION


class AnomalyModel:
    """Normal uçuş pencereleriyle eğitilen, 0-1 arası anomali skoru üreten model.

    Skor kalibrasyonu: 0.5, modelin görmediği normal uçuşların en uç %1'idir; varsayılan
    eşik 0.6. Sınır eğitim verisinde ölçülseydi her yeni uçuş olağan dışı görünürdü, çünkü
    her uçuşun kendi seviyesi vardır (araç, rüzgâr, sensör). Bu yüzden uçuşlar beş gruba
    ayrılır ve her grup, kalanlarla eğitilen bir modelle skorlanır (``_unseen_limit``).

    Aralık koruması: ağaç/çekirdek tabanlı modeller eğitim aralığının çok dışındaki
    değerleri her zaman yüksek skorlamaz (ör. Isolation Forest yalnızca bölme yapılan
    eksende izole eder). Bu yüzden eğitimde görülen aralığı aşan pencere, aşım kadar yüksek
    skor alır (``_severity``). Kalibrasyon iki ölçüyü ayrı ayrı değil birleşimini ölçekler;
    yoksa pencerelerin sırası, yani modelin ayırt etme gücü değişir.
    """

    kind: ClassVar[str] = "base"
    folds: ClassVar[int] = 5

    def __init__(self, **params: Any) -> None:
        self.params = params
        self.names: list[str] = []
        self.median_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.raw_med_ = 0.0
        self.raw_p99_ = 1.0
        # görülmeyen normal uçuşların %99'luk ``_severity`` değeri (1 = eğitim verisininki)
        self.unseen_ = 1.0
        self.n_train_ = 0
        self.zmin_: np.ndarray | None = None
        self.zmax_: np.ndarray | None = None
        self.feature_version = FEATURE_VERSION
        # sentetik veriyle eğitilen varsayılan model için simülatör sürümü (None: gerçek loglarla eğitildi)
        self.synth_version: int | None = None
        self.training_note: str = ""  # eğitim verisinin kısa açıklaması (raporda gösterilir)
        self.packaged_digest: str | None = None  # paket verisiyle eğitildiyse o verinin özeti

    # ---------------------------------------------------------------- ön işleme
    def _prep_fit(self, X: np.ndarray) -> np.ndarray:
        self.median_ = np.nanmedian(X, axis=0)
        self.median_ = np.where(np.isfinite(self.median_), self.median_, 0.0)
        Xf = np.where(np.isnan(X), self.median_, X)
        self.mean_ = Xf.mean(axis=0)
        # Sabit kanalların ölçeği 0 olmasın; küçük taban ölçek aşırı hassasiyeti önler
        q75, q25 = np.percentile(Xf, [75, 25], axis=0)
        robust = (q75 - q25) / 1.349
        self.scale_ = np.maximum(np.maximum(Xf.std(axis=0), robust), 1e-2 + 0.05 * np.abs(self.mean_))
        return (Xf - self.mean_) / self.scale_

    def _prep(self, X: np.ndarray) -> np.ndarray:
        assert self.median_ is not None and self.mean_ is not None and self.scale_ is not None
        Xf = np.where(np.isnan(X), self.median_, X)
        Z = (Xf - self.mean_) / self.scale_
        return np.clip(Z, -50, 50)

    # ---------------------------------------------------------------- alt sınıflar uygular
    def _fit(self, Z: np.ndarray) -> None:
        raise NotImplementedError

    def _raw(self, Z: np.ndarray) -> np.ndarray:
        """Yüksek = daha anormal ham skor."""
        raise NotImplementedError

    # ---------------------------------------------------------------- genel arayüz
    def fit(self, X: np.ndarray, names: list[str], flights: np.ndarray | None = None) -> AnomalyModel:
        """``flights``: her pencerenin ait olduğu uçuşun numarası (kalibrasyon için)."""
        if len(X) < 20:
            raise ValueError(f"Eğitim için çok az pencere ({len(X)}); daha fazla/uzun normal uçuş gerekli.")
        self.names = list(names)
        self._fit_raw(X)
        self.unseen_ = self._unseen_limit(X, flights)
        return self

    def _fit_raw(self, X: np.ndarray) -> None:
        Z = self._prep_fit(X)
        self.zmin_, self.zmax_ = Z.min(axis=0), Z.max(axis=0)
        self._fit(Z)
        raw = self._raw(Z)
        self.raw_med_ = float(np.median(raw))
        self.raw_p99_ = float(np.percentile(raw, 99))
        if self.raw_p99_ - self.raw_med_ < 1e-9:
            self.raw_p99_ = self.raw_med_ + 1e-3
        self.n_train_ = len(X)

    def _unseen_limit(self, X: np.ndarray, flights: np.ndarray | None) -> float:
        """Dışarıda bırakılan uçuşların %99'luk ``_severity`` değeri."""
        if flights is None or len(np.unique(flights)) < self.folds:
            # Uçuş sayısı az veya bilinmiyor: pencereler zaman sıralıdır, ardışık dilimler uçuş yerine geçer
            flights = np.arange(len(X)) * (5 * self.folds) // len(X)
        left_out_scores = []
        for part in np.array_split(np.random.default_rng(0).permutation(np.unique(flights)), self.folds):
            left_out = np.isin(flights, part)
            m = type(self)(**self.params)
            m._fit_raw(X[~left_out])
            left_out_scores.append(m._severity(m._prep(X[left_out])))
        return max(float(np.percentile(np.concatenate(left_out_scores), 99)), 1.0)

    def _severity(self, Z: np.ndarray) -> np.ndarray:
        """Eğitim verisinin medyanı 0, %99'luk dilimi 1; eğitim aralığını aşan pencere 1'in üstünde."""
        inside = (self._raw(Z) - self.raw_med_) / (self.raw_p99_ - self.raw_med_)
        excess = self.range_excess(Z)
        return np.maximum(inside, np.where(excess > 0, 1.0 + 0.2 * excess, 0.0))

    def score(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0)
        return np.clip(0.5 * self._severity(self._prep(X)) / self.unseen_, 0.0, 1.0)

    def range_excess(self, Z: np.ndarray) -> np.ndarray:
        """Her pencere için eğitim aralığının en çok aşıldığı miktar (ölçek birimi)."""
        if self.zmin_ is None or self.zmax_ is None:
            return np.zeros(len(Z))
        over = np.maximum(Z - self.zmax_, self.zmin_ - Z)
        return np.maximum(over.max(axis=1), 0.0)

    def explain(self, X: np.ndarray, top: int = 3) -> list[tuple[str, str, float]]:
        """Pencere(ler)de normalden en çok sapan kanallar: (kanal, Türkçe ad, |z|)."""
        Z = np.abs(self._prep(np.atleast_2d(X))).max(axis=0)
        per_ch: dict[str, float] = {}
        for name, z in zip(self.names, Z, strict=False):
            ch = name.split("__")[0]
            per_ch[ch] = max(per_ch.get(ch, 0.0), float(z))
        ranked = sorted(per_ch.items(), key=lambda kv: -kv[1])[:top]
        return [(ch, CHANNELS.get(ch, ch), z) for ch, z in ranked]

    def save(self, path: str | Path) -> Path:
        import joblib

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)
        return p

    @staticmethod
    def load(path: str | Path) -> AnomalyModel:
        import joblib

        m = joblib.load(path)
        if not isinstance(m, AnomalyModel):
            raise ValueError(f"{path} geçerli bir fla anomali modeli değil.")
        if m.feature_version != FEATURE_VERSION:
            raise ValueError(
                f"Model öznitelik sürümü ({m.feature_version}) güncel değil ({FEATURE_VERSION}); yeniden eğitin."
            )
        return m
