"""Analiz modülleri. Paket içindeki her modül otomatik keşfedilir ve kaydedilir."""

from __future__ import annotations

import importlib
import pkgutil

from fla.analyzers.base import REGISTRY, BaseAnalyzer

_DISCOVERED = False


def discover() -> dict[str, type[BaseAnalyzer]]:
    """``fla.analyzers`` ve ``fla.security`` paketlerindeki tüm modülleri içe aktarır."""
    global _DISCOVERED
    if not _DISCOVERED:
        for pkg_name in ("fla.analyzers", "fla.security"):
            pkg = importlib.import_module(pkg_name)
            for mod in pkgutil.iter_modules(pkg.__path__):
                if mod.name.startswith("_") or mod.name in ("base", "util"):
                    continue
                importlib.import_module(f"{pkg_name}.{mod.name}")
        _DISCOVERED = True
    return dict(sorted(REGISTRY.items(), key=lambda kv: (kv[1].order, kv[0])))


def get_analyzers(names: list[str] | None = None, exclude: list[str] | None = None) -> list[BaseAnalyzer]:
    reg = discover()
    unknown = [n for n in [*(names or []), *(exclude or [])] if n not in reg]
    if unknown:
        raise KeyError(f"Bilinmeyen analiz modülü: {', '.join(unknown)}. Mevcut: {', '.join(reg)}")
    out = []
    for name, cls in reg.items():
        if names and name not in names:
            continue
        if exclude and name in exclude:
            continue
        out.append(cls())
    return out


__all__ = ["REGISTRY", "BaseAnalyzer", "discover", "get_analyzers"]
