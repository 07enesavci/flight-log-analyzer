"""Basit RAG: paketle gelen Türkçe bilgi notlarında TF-IDF ile arama.

Notlar ``fla/llm/docs/*.md`` içindedir; her ``## `` başlığı ayrı bir parça
olarak indekslenir. Kendi notlarınızı FLA_RAG_DIR klasörüne ``.md`` olarak
koyarsanız onlar da eklenir. Gömme (embedding) modeli gerektirmez.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Chunk:
    source: str
    title: str
    text: str
    codes: tuple[str, ...]


CODE_RE = re.compile(r"\b(?:VIB|BAT|MOT|GPS|MAG|ATT|EKF|PWR|EVT|SEC|ML)_[A-Z_]+\b")


def _split(source: str, text: str) -> list[Chunk]:
    chunks = []
    parts = re.split(r"(?m)^## ", text)
    for part in parts[1:]:
        title, _, body = part.partition("\n")
        body = body.strip()
        if body:
            chunks.append(
                Chunk(source, title.strip(), body, tuple(sorted(set(CODE_RE.findall(body + title)))))
            )
    return chunks


@lru_cache(maxsize=1)
def load_chunks() -> tuple[Chunk, ...]:
    out: list[Chunk] = []
    pkg = resources.files("fla.llm").joinpath("docs")
    for f in sorted(pkg.iterdir(), key=lambda p: p.name):
        if f.name.endswith(".md"):
            out += _split(f.name, f.read_text(encoding="utf-8"))
    extra = os.environ.get("FLA_RAG_DIR")
    if extra and Path(extra).is_dir():
        for p in sorted(Path(extra).glob("*.md")):
            out += _split(p.name, p.read_text(encoding="utf-8"))
    return tuple(out)


def _normalize(s: str) -> str:
    tr = str.maketrans("İIıŞşĞğÜüÖöÇç", "iiissgguuoocc")
    return s.translate(tr).lower()


@lru_cache(maxsize=1)
def _index() -> tuple[Any, Any]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    chunks = load_chunks()
    vec = TfidfVectorizer(preprocessor=_normalize, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    mat = vec.fit_transform([c.title + "\n" + c.text for c in chunks])
    return vec, mat


def search(query: str, k: int = 4, codes: list[str] | None = None) -> list[Chunk]:
    """Sorguya en ilgili parçalar; ``codes`` verilirse o bulgu kodlarını içeren parçalar öne alınır."""
    chunks = load_chunks()
    if not chunks:
        return []
    vec, mat = _index()
    sims = (mat @ vec.transform([query]).T).toarray().ravel()
    if codes:
        boost = np.array([0.5 * len(set(c.codes) & set(codes)) for c in chunks])
        sims = sims + boost
    order = np.argsort(-sims)
    return [chunks[i] for i in order[:k] if sims[i] > 0.02]


def context_for(query: str, codes: list[str] | None = None, k: int = 4, max_chars: int = 3500) -> str:
    out, total = [], 0
    for c in search(query, k=k, codes=codes):
        piece = f"[{c.source} › {c.title}]\n{c.text}"
        if total + len(piece) > max_chars:
            break
        out.append(piece)
        total += len(piece)
    return "\n\n".join(out)
