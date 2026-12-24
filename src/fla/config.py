"""Eşik değerlerini yükleme ve birleştirme."""

from __future__ import annotations

import copy
import difflib
import os
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

DEFAULT_THRESHOLDS = "thresholds.yaml"
# Varsayılanı boş olan ayarların türü (boş bırakılabilir)
_OPTIONAL_TYPES: dict[str, type] = {"battery.cells": int, "ml.model_path": str}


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


def _user_config(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    """Kullanıcının eşik dosyası (``path`` veya ``FLA_CONFIG``); verilmediyse boş sözlük."""
    path = path or os.environ.get("FLA_CONFIG")
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Yapılandırma dosyası bulunamadı: {p}")
    user = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(user, dict):
        raise ValueError(f"Yapılandırma dosyası bir YAML sözlüğü olmalı: {p}")
    return {k: v for k, v in user.items() if v is not None}  # adı yazılıp boş bırakılan bölüm


def _check_types(user: Any, base: dict[str, Any], where: str = "") -> None:
    """Yanlış türdeki değeri analiz sırasında değil, dosya okunurken bildirir."""
    if not isinstance(user, dict):
        raise ValueError(f"{where[:-1]} bir bölümdür; altına 'alt ayar: değer' satırları yazılmalı")
    for key, value in user.items():
        name = f"{where}{key}"
        if name == "profiles" and isinstance(value, dict):
            for profile, content in value.items():
                _check_types(content, base, f"profiles.{profile}.")
        elif key not in base:
            continue  # unknown_keys bildirir
        elif isinstance(base[key], dict):
            _check_types(value, base[key], f"{name}.")
        else:
            _check_value(name, value, base[key])


def _check_value(name: str, value: Any, default: Any) -> None:
    if default is None and value is None:
        return
    kind = _OPTIONAL_TYPES.get(".".join(name.split(".")[-2:]), object) if default is None else type(default)
    if kind in (int, float):
        ok, expected = isinstance(value, (int, float)) and not isinstance(value, bool), "sayı"
        if isinstance(value, str) and "," in value:
            expected += " (ondalık ayırıcı nokta)"
    else:
        ok, expected = isinstance(value, kind), "metin" if kind is str else 'liste (ör. ["WPNAV_*"])'
    if not ok:
        raise ValueError(f"{name} bir {expected} olmalı, verilen: {value!r}")


def unknown_keys(path: str | os.PathLike[str] | None = None) -> list[tuple[str, str | None]]:
    """Kullanıcı dosyasındaki tanınmayan, yani etkisi olmayan ayarlar: (ad, varsa en yakın geçerli ad)."""
    base = _read_default()
    sections = {k: v for k, v in base.items() if k != "profiles"}
    owner = {key: f"{name}.{key}" for name, keys in sections.items() for key in keys}
    out: list[tuple[str, str | None]] = []

    def visit(user: dict[str, Any], known: dict[str, Any], where: str) -> None:
        for key, value in user.items():
            if key not in known:
                near = difflib.get_close_matches(str(key), known, n=1)
                out.append((f"{where}{key}", f"{where}{near[0]}" if near else owner.get(key)))
            elif isinstance(value, dict):
                visit(value, known[key], f"{where}{key}.")

    user = _user_config(path)
    profiles = user.pop("profiles", {})
    visit(user, sections, "")
    for name, content in profiles.items():
        visit(content, sections, f"profiles.{name}.")
    return out


def load_config(path: str | os.PathLike[str] | None = None, profile: str | None = None) -> dict[str, Any]:
    """Varsayılan eşikleri yükler; kullanıcı dosyası ve profil varsa üzerine yazar.

    Args:
        path: Kullanıcının YAML dosyası (opsiyonel). ``FLA_CONFIG`` ortam değişkeni de kullanılabilir.
        profile: ``profiles`` altındaki profil adı (ör. ``large``).

    Tanınmayan ayarlar hata değildir; ``unknown_keys`` ile listelenir.
    """
    cfg = _read_default()
    user = _user_config(path)
    _check_types(user, cfg)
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
