"""Otopilotların "ölçülmüyor / bilinmiyor" anlamında yazdığı sayıların ayıklanması.

Bu değerler ölçüm sanılırsa rapor "-1 A" veya "HDOP 0" gibi gerçekte var olmayan sonuçlar üretir.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from fla.models import FlightLog


def known_dop(values: Any) -> np.ndarray:
    """HDOP. PX4 bilinmeyeni 0 bırakır; ArduPilot 65535 tutar (``c`` alanında -0.01, ``C`` alanında 655.35)."""
    v = np.asarray(values, dtype=np.float64)
    return np.where((v > 0) & (v < 655), v, np.nan)


def not_minus_one(values: Any) -> np.ndarray:
    """PX4 ``battery_status``: ölçülemeyen akım, tüketim ve kalan kapasite -1 yazılır."""
    v = np.asarray(values, dtype=np.float64)
    return np.where(v == -1, np.nan, v)


def drop_infinite(log: FlightLog) -> None:
    """Sonsuz değer ölçüm değildir (ör. akım kalibrasyonu 0 olan güç modülü); yeri boş bırakılır."""
    for name in log.available_tables():
        df = log.table(name)
        if df is None:
            continue
        num = df.select_dtypes("number")
        bad = {c: df[c].where(np.isfinite(df[c])) for c in num if np.isinf(num[c].to_numpy()).any()}
        if bad:
            setattr(log, name, df.assign(**bad))
