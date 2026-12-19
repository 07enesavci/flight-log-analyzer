"""Eşik değerlerini yükleme ve birleştirme."""

from __future__ import annotations

import copy
import os
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

DEFAULT_THRESHOLDS = "thresholds.yaml"


def _read_default() -> dict[str, Any]:
    text = resources.files("fla.data").joinpath(DEFAULT_THRESHOLDS).read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):  # pragma: no cover - paket dosyası bozuksa
        raise ValueError("Varsayılan eşik dosyası bozuk")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """``override`` değerlerini ``base`` üzerine derinlemesine yazar (yeni sözlük döndürür)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | os.PathLike[str] | None = None, profile: str | None = None) -> dict[str, Any]:
    """Varsayılan eşikleri yükler; kullanıcı dosyası ve profil varsa üzerine yazar.

    Args:
        path: Kullanıcının YAML dosyası (opsiyonel). ``FLA_CONFIG`` ortam değişkeni de kullanılabilir.
        profile: ``profiles`` altındaki profil adı (ör. ``large``).
    """
    cfg = _read_default()
    path = path or os.environ.get("FLA_CONFIG")
    if path:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Yapılandırma dosyası bulunamadı: {p}")
        user = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(user, dict):
            raise ValueError(f"Yapılandırma dosyası bir YAML sözlüğü olmalı: {p}")
        cfg = deep_merge(cfg, user)
    if profile:
        profiles = cfg.get("profiles", {})
        if profile not in profiles:
            raise KeyError(
                f"Bilinmeyen profil: {profile!r}. Mevcut profiller: {', '.join(sorted(profiles)) or '-'}"
            )
        cfg = deep_merge(cfg, profiles[profile])
    return cfg


def section(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    """Bir analiz modülünün eşik bölümünü döndürür (yoksa boş sözlük)."""
    value = cfg.get(name, {})
    return value if isinstance(value, dict) else {}
