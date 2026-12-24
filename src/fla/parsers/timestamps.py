"""Bozuk zaman damgalarının ayıklanması.

DataFlash ve ULog kayıtlarında sağlama toplamı yoktur; SD kartta bozulan tek bir bit bir kaydı yıllarca
ileri atıp log süresini ve buna dayanan bütün analizleri anlamsızlaştırabilir.
"""

from __future__ import annotations

import numpy as np

WINDOW = 11  # komşuluk (kayıt sayısı)
MAX_DEV_S = 10.0  # komşularından bu kadar uzak kayıt bozuktur
MAX_EDGE_DEV_S = 3600.0  # logun ilk/son kayıtlarında tek yönde komşu vardır: yalnızca bariz sapmalar atılır


def valid_times(t_s: np.ndarray) -> np.ndarray:
    """Dosya sırasındaki zaman damgalarından (s) komşularıyla tutarlı olanların maskesi.

    Kayıtlar zaman sırasıyla yazılır. Bir kayıt, komşuluğundaki en uç ikişer değer dışlanınca kalan aralığın
    dışındaysa geçersizdir. Uzun duraklamalar (disarm'lıyken kaydın durması) ve seyrek kayıtlar tutarlıdır, kalır.
    """
    t = np.asarray(t_s, dtype=np.float64)
    ok = np.ones(len(t), dtype=bool)
    if len(t) <= WINDOW:
        return ok
    step = np.diff(t)
    if step.min() >= -MAX_DEV_S and step.max() <= MAX_EDGE_DEV_S:
        return ok
    from scipy.ndimage import rank_filter

    lo = rank_filter(t, rank=2, size=WINDOW, mode="mirror")
    hi = rank_filter(t, rank=-3, size=WINDOW, mode="mirror")
    tol = np.full(len(t), MAX_DEV_S)
    edge = WINDOW // 2
    tol[:edge] = tol[-edge:] = MAX_EDGE_DEV_S
    return np.asarray((t >= lo - tol) & (t <= hi + tol))
