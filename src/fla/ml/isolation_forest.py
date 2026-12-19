"""Isolation Forest ve One-Class SVM tabanlı anomali modelleri (scikit-learn)."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from fla.ml.base import AnomalyModel


class IsolationForestModel(AnomalyModel):
    """Hızlı, ölçek gerektirmeyen, az veriyle iyi çalışan varsayılan model."""

    kind: ClassVar[str] = "iforest"

    def _fit(self, Z: np.ndarray) -> None:
        from sklearn.ensemble import IsolationForest

        p: dict[str, Any] = {"n_estimators": 200, "contamination": "auto", "random_state": 0, "n_jobs": 1}
        p.update(self.params)
        self.model_ = IsolationForest(**p).fit(Z)

    def _raw(self, Z: np.ndarray) -> np.ndarray:
        return -self.model_.score_samples(Z)


class OneClassSVMModel(AnomalyModel):
    """RBF çekirdekli tek sınıflı SVM: daha pürüzsüz karar sınırı, büyük veride yavaş."""

    kind: ClassVar[str] = "ocsvm"

    def _fit(self, Z: np.ndarray) -> None:
        from sklearn.svm import OneClassSVM

        if len(Z) > 5000:  # O(n²) bellek/zaman: alt örnekle
            Z = Z[np.random.default_rng(0).choice(len(Z), 5000, replace=False)]
        p: dict[str, Any] = {"kernel": "rbf", "nu": 0.02, "gamma": "scale"}
        p.update(self.params)
        self.model_ = OneClassSVM(**p).fit(Z)

    def _raw(self, Z: np.ndarray) -> np.ndarray:
        return -self.model_.score_samples(Z)
