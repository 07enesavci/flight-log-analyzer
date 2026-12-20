"""Anomali modelleri için ortak taban: ön işleme, skor kalibrasyonu, açıklama, kaydet/yükle."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from fla.ml.features import CHANNELS, FEATURE_VERSION


class AnomalyModel:
    """Normal uçuş pencereleriyle eğitilen, 0-1 arası anomali skoru üreten model.

    Skor kalibrasyonu: eğitim verisinde ham skorun medyanı 0, %99'luk dilimi 0.5
    olacak şekilde doğrusal ölçeklenir ve [0, 1] aralığına kırpılır. Yani 0.5
    "normal uçuşların en uç %1'i" düzeyidir; varsayılan eşik 0.6.

    Aralık koruması: ağaç/çekirdek tabanlı modeller eğitim aralığının çok dışındaki
    değerleri her zaman yüksek skorlamaz (ör. Isolation Forest yalnızca bölme yapılan
    eksende izole eder). Bu yüzden herhangi bir öznitelik eğitimde görülen aralığı
    ``guard_margin`` ölçek biriminden fazla aşarsa skor buna göre yükseltilir:
    ``0.5 + 0.1 × (aşım / ölçek)``; aşım 1 birim → 0.6 (eşik), 5 birim → 1.0.
    """

    kind: ClassVar[str] = "base"

    def __init__(self, **params: Any) -> None:
        self.params = params
        self.names: list[str] = []
        self.median_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.raw_med_ = 0.0
        self.raw_p99_ = 1.0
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
    def fit(self, X: np.ndarray, names: list[str]) -> AnomalyModel:
        if len(X) < 20:
            raise ValueError(f"Eğitim için çok az pencere ({len(X)}); daha fazla/uzun normal uçuş gerekli.")
        self.names = list(names)
        Z = self._prep_fit(X)
        self.zmin_, self.zmax_ = Z.min(axis=0), Z.max(axis=0)
        self._fit(Z)
        raw = self._raw(Z)
        self.raw_med_ = float(np.median(raw))
        self.raw_p99_ = float(np.percentile(raw, 99))
        if self.raw_p99_ - self.raw_med_ < 1e-9:
            self.raw_p99_ = self.raw_med_ + 1e-3
        self.n_train_ = len(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0)
        Z = self._prep(X)
        raw = self._raw(Z)
        s = np.clip(0.5 * (raw - self.raw_med_) / (self.raw_p99_ - self.raw_med_), 0.0, 1.0)
        ex = self.range_excess(Z)
        guard = np.where(ex > 0, np.clip(0.5 + 0.1 * ex, 0.0, 1.0), 0.0)
        return np.maximum(s, guard)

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
