"""Autoencoder tabanlı anomali modeli.

Varsayılan uygulama scikit-learn ``MLPRegressor`` ile girdiyi kendine
eşleyen dar boğazlı (bottleneck) bir ağdır; PyTorch gerektirmez. Anomali
skoru yeniden yapılandırma (reconstruction) hatasıdır: model yalnızca normal
uçuşları gördüğü için olağan dışı pencereleri kötü yeniden üretir.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from fla.ml.base import AnomalyModel


class AutoencoderModel(AnomalyModel):
    kind: ClassVar[str] = "autoencoder"

    def _fit(self, Z: np.ndarray) -> None:
        import warnings

        from sklearn.exceptions import ConvergenceWarning
        from sklearn.neural_network import MLPRegressor

        n = Z.shape[1]
        bottleneck = max(4, n // 8)
        p: dict[str, Any] = {
            "hidden_layer_sizes": (max(16, n // 2), bottleneck, max(16, n // 2)),
            "activation": "tanh",
            "alpha": 1e-3,
            "learning_rate_init": 3e-3,
            "max_iter": 300,
            "early_stopping": True,
            "random_state": 0,
        }
        p.update(self.params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model_ = MLPRegressor(**p).fit(Z, Z)

    def _raw(self, Z: np.ndarray) -> np.ndarray:
        rec = self.model_.predict(Z)
        err = (Z - rec) ** 2
        # Tek kanaldaki büyük sapma ortalamada kaybolmasın: ortalama + maksimumun karışımı
        return 0.5 * err.mean(axis=1) + 0.5 * err.max(axis=1) / Z.shape[1] ** 0.5
