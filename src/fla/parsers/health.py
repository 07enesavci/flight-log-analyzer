"""Sensör sağlık kayıtlarından arıza aralıkları.

Otopilotlar her sensör için "sağlıklı" bayrağı kaydeder. Ortak tablolarda yalnızca birinci sensör bulunduğundan
arızalar ayrıştırma sırasında çıkarılır ve ``FlightLog.meta`` içinde saklanır.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, NamedTuple

import numpy as np

from fla.analyzers.util import merge_intervals, runs

FROZEN_S = 1.0  # IMU değeri gürültü nedeniyle hiç sabit kalmaz; üç eksen bu kadar süre aynıysa donmuştur
JOIN_S = 1.0  # sık sık gidip gelen bayrağın aralıkları birleştirilir
MIN_RECORDS = 10  # daha az kaydı olan sensör gerçek değildir: numarası bozulmuş kayıt


class SensorRecord(NamedTuple):
    kind: str  # accel, gyro, baro, mag
    number: int  # 0'dan başlar
    t: np.ndarray
    healthy: np.ndarray
    axes: np.ndarray | None = None  # donma denetimi yapılacak değerler (n, 3)
    installed: bool = False  # takılı olduğu kesin biliniyor


def sensor_health(records: Iterable[SensorRecord]) -> dict[str, Any]:
    """``FlightLog.meta`` alanları: ``sensor_faults`` (arıza aralıkları) ve ``sensor_counts`` (tür → sensör sayısı).

    Hiç sağlıklı olmamış veya değeri log boyunca hiç değişmemiş sensör, takılı olduğu bilinmiyorsa yok sayılır: ne
    arıza ne de yedektir.
    """
    faults: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for r in records:
        if len(r.t) < MIN_RECORDS:
            continue
        changes = r.axes is None or bool(np.any(r.axes[1:] != r.axes[:-1]))
        if not r.installed and not (changes and r.healthy.any()):
            continue
        counts[r.kind] = counts.get(r.kind, 0) + 1
        found = [(iv, False) for iv in merge_intervals(runs(~r.healthy, r.t), JOIN_S)]
        if r.axes is not None:
            same = np.concatenate([[False], np.all(r.axes[1:] == r.axes[:-1], axis=1)])
            found += [(iv, True) for iv in runs(same, r.t, FROZEN_S)]
        faults += [
            {"kind": r.kind, "instance": r.number, "t0": a, "t1": b, "frozen": frozen}
            for (a, b), frozen in found
        ]
    return {"sensor_faults": faults, "sensor_counts": counts}
