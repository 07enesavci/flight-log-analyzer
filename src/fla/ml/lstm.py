"""LSTM autoencoder (PyTorch) — zamansal örüntüleri yakalayan anomali modeli.

Her pencere, kendisiyle biten ``seq_len`` ardışık pencerelik bir dizinin son
elemanı olarak ele alınır. Kodlayıcı LSTM diziyi sabit boyutlu bir gizli vektöre
sıkıştırır, çözücü LSTM bu vektörden diziyi yeniden üretir. Anomali skoru, dizinin
son penceresinin yeniden üretme hatasıdır. Böylece tek başına normal görünen ama
önceki saniyelerle tutarsız olan (ör. aniden değişen) davranışlar da yakalanır.

PyTorch isteğe bağlıdır: ``pip install "flight-log-analyzer[deep]"``.
"""

from __future__ import annotations

import io
from typing import Any, ClassVar

import numpy as np

from fla.ml.base import AnomalyModel


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as e:  # pragma: no cover - torch kurulu ortamda test edilir
        raise ImportError(
            'LSTM modeli PyTorch gerektirir: pip install "flight-log-analyzer[deep]" '
            "(veya --model iforest / autoencoder kullanın)."
        ) from e
    return torch


def _sequences(Z: np.ndarray, seq_len: int) -> np.ndarray:
    """(n, f) → (n, seq_len, f); başlangıçta ilk satır tekrarlanarak doldurulur."""
    pad = np.repeat(Z[:1], seq_len - 1, axis=0)
    P = np.vstack([pad, Z])
    idx = np.arange(len(Z))[:, None] + np.arange(seq_len)[None, :]
    return P[idx]


class LSTMAutoencoderModel(AnomalyModel):
    kind: ClassVar[str] = "lstm"

    def _net(self, n_feat: int) -> Any:
        torch = _require_torch()
        nn = torch.nn
        hidden = int(self.params.get("hidden", 32))
        latent = int(self.params.get("latent", 12))

        class Net(nn.Module):  # type: ignore[name-defined]
            def __init__(self) -> None:
                super().__init__()
                self.enc = nn.LSTM(n_feat, hidden, batch_first=True)
                self.to_latent = nn.Linear(hidden, latent)
                self.from_latent = nn.Linear(latent, hidden)
                self.dec = nn.LSTM(hidden, hidden, batch_first=True)
                self.out = nn.Linear(hidden, n_feat)

            def forward(self, x: Any) -> Any:
                _, (h, _) = self.enc(x)
                z = torch.tanh(self.to_latent(h[-1]))
                rep = self.from_latent(z).unsqueeze(1).repeat(1, x.shape[1], 1)
                y, _ = self.dec(rep)
                return self.out(y)

        return Net()

    def _fit(self, Z: np.ndarray) -> None:
        torch = _require_torch()
        torch.manual_seed(int(self.params.get("random_state", 0)))
        self.seq_len_ = int(self.params.get("seq_len", 6))
        epochs = int(self.params.get("epochs", 40))
        batch = int(self.params.get("batch_size", 64))
        S = torch.tensor(_sequences(np.clip(Z, -10, 10), self.seq_len_), dtype=torch.float32)
        self.net_ = self._net(Z.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=float(self.params.get("lr", 3e-3)))
        gen = torch.Generator().manual_seed(0)
        self.net_.train()
        for _ in range(epochs):
            perm = torch.randperm(len(S), generator=gen)
            for i in range(0, len(S), batch):
                xb = S[perm[i : i + batch]]
                opt.zero_grad()
                loss = torch.mean((self.net_(xb) - xb) ** 2)
                loss.backward()
                opt.step()
        self.net_.eval()

    def _raw(self, Z: np.ndarray) -> np.ndarray:
        torch = _require_torch()
        S = torch.tensor(_sequences(np.clip(Z, -10, 10), self.seq_len_), dtype=torch.float32)
        with torch.no_grad():
            rec = self.net_(S).numpy()
        err = (S.numpy()[:, -1, :] - rec[:, -1, :]) ** 2
        return 0.5 * err.mean(axis=1) + 0.5 * err.max(axis=1) / Z.shape[1] ** 0.5

    # torch modülü doğrudan pickle'lanmaz: durum sözlüğünü bayt olarak sakla
    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy()
        net = st.pop("net_", None)
        if net is not None:
            torch = _require_torch()
            buf = io.BytesIO()
            torch.save(net.state_dict(), buf)
            st["_net_state"] = buf.getvalue()
            st["_n_feat"] = net.out.out_features
        return st

    def __setstate__(self, st: dict[str, Any]) -> None:
        blob = st.pop("_net_state", None)
        n_feat = st.pop("_n_feat", None)
        self.__dict__.update(st)
        if blob is not None and n_feat is not None:
            torch = _require_torch()
            self.net_ = self._net(int(n_feat))
            self.net_.load_state_dict(torch.load(io.BytesIO(blob), weights_only=True))
            self.net_.eval()
