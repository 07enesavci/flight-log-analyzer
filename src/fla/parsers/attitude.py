"""Hedef tutumun aracın yönüne çevrilmesi (ArduPilot ve PX4 ayrıştırıcıları ortak kullanır)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def align_tilt_target(att: pd.DataFrame | None) -> pd.DataFrame | None:
    """Hedef roll/pitch'i aracın o anki burun yönüne (yaw) göre ifade eder.

    Multikopterde otopilot hedef tutumu *hedef* yaw'a göre kaydeder. Görev noktasında yaw hedefi bir anda 90°
    değişebilir, araç ise yavaşça döner. Bu sırada araç istenen yöne tam istenen kadar eğilse bile, aynı eğim iki
    çerçevede farklı roll/pitch açılarıyla yazılır ve fark dev bir "takip hatası" gibi görünür. Burada hedef itki
    ekseni aracın gerçek yönüne çevrilir; hedef ve gerçek açılar aynı çerçevede karşılaştırılabilir.
    """
    if att is None or not {"yaw", "des_roll", "des_pitch", "des_yaw"} <= set(att.columns):
        return att
    roll, pitch = (np.radians(att[c].to_numpy(dtype=float)) for c in ("des_roll", "des_pitch"))
    turn = np.radians((att["des_yaw"] - att["yaw"]).to_numpy(dtype=float))
    # hedef itki ekseninin (gövde z) aracın yön çerçevesindeki bileşenleri: ileri, sağ, aşağı
    x = np.cos(turn) * np.sin(pitch) * np.cos(roll) + np.sin(turn) * np.sin(roll)
    y = np.sin(turn) * np.sin(pitch) * np.cos(roll) - np.cos(turn) * np.sin(roll)
    z = np.cos(pitch) * np.cos(roll)
    # Ters uçuşta (takla) aynı eksen iki farklı roll/pitch ile yazılabilir: kayıttaki değer bırakılır
    ok = np.isfinite(turn) & (z > 0)
    return att.assign(
        des_roll=np.where(ok, np.degrees(-np.arcsin(np.clip(y, -1.0, 1.0))), att["des_roll"]),
        des_pitch=np.where(ok, np.degrees(np.arctan2(x, z)), att["des_pitch"]),
    )
