"""RAG: paketle gelen Türkçe bilgi notlarında arama.

Notlar ``fla/llm/docs/*.md`` içindedir; her ``## `` başlığı ayrı bir parça
olarak indekslenir. Kendi notlarınızı FLA_RAG_DIR klasörüne ``.md`` olarak
koyarsanız onlar da eklenir.

Arama her zaman TF-IDF (karakter n-gram, Türkçe karakter normalizasyonu) ile
yapılır. LLM sunucusunda çok dilli bir gömme modeli (ör. ``ollama pull bge-m3``)
varsa anlamsal benzerlik de eklenir (hibrit arama); parça vektörleri önbellek
klasöründe saklanır. Gömme modeli yoksa veya hata olursa TF-IDF yeterlidir.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Chunk:
    source: str
    title: str
    text: str
    codes: tuple[str, ...]


CODE_RE = re.compile(r"\b(?:VIB|BAT|MOT|ESC|GPS|MAG|SENSOR|ATT|EKF|PWR|EVT|PLANE|SEC|ML|SWARM)_[A-Z0-9_]+\b")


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


def _read_note(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # Türkçe Windows'ta eski Not Defteri kodlaması
        return raw.decode("cp1254", "replace")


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
            out += _split(p.name, _read_note(p))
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


_EMB_MEM: dict[str, np.ndarray] = {}


def _unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return np.asarray(m / np.where(n > 0, n, 1.0))


def _chunk_embeddings(client: Any, model: str, chunks: tuple[Chunk, ...]) -> np.ndarray:
    texts = [c.title + "\n" + c.text for c in chunks]
    key = hashlib.sha1(("\x00".join([client.base_url, model, *texts])).encode("utf-8")).hexdigest()[:20]
    if key in _EMB_MEM:
        return _EMB_MEM[key]
    from fla.cache import cache_dir

    path = cache_dir() / "rag" / f"{key}.npy"
    if path.exists():
        try:
            emb = np.load(path)
            if emb.shape[0] == len(texts):
                _EMB_MEM[key] = emb
                return emb
        except (OSError, ValueError, EOFError):  # yarım kalmış dosya: yeniden hesapla
            pass
    emb = _unit(np.asarray(client.embed(texts, model), dtype=np.float32))
    if emb.shape[0] != len(texts):
        raise ValueError("gömme sayısı parça sayısıyla uyuşmuyor")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
    except OSError:
        pass
    _EMB_MEM[key] = emb
    return emb


def _embedding_sims(query: str, chunks: tuple[Chunk, ...], client: Any) -> np.ndarray | None:
    """Sorgu ile parçalar arasındaki kosinüs benzerliği; gömme kullanılamıyorsa ``None``."""
    if client is None or os.environ.get("FLA_RAG_EMBED", "1") == "0":
        return None
    try:
        model = client.embedding_model()
        if not model:
            return None
        emb = _chunk_embeddings(client, model, chunks)
        q = _unit(np.asarray(client.embed([query], model), dtype=np.float32))[0]
        if q.shape[0] != emb.shape[1]:
            return None
        return np.asarray(emb @ q, dtype=float)
    except Exception as exc:  # gömme isteğe bağlı: her hatada TF-IDF'e dön
        log.debug("RAG gömme kullanılamadı: %s", exc)
        return None


def search(query: str, k: int = 4, codes: list[str] | None = None, client: Any = None) -> list[Chunk]:
    """Sorguya en ilgili parçalar.

    ``codes`` verilirse o bulgu kodlarını içeren parçalar öne alınır. ``client`` (LLM istemcisi)
    verilirse ve sunucuda gömme modeli varsa TF-IDF ile anlamsal benzerlik birleştirilir.
    """
    chunks = load_chunks()
    if not chunks:
        return []
    vec, mat = _index()
    sims = (mat @ vec.transform([query]).T).toarray().ravel()
    keep = sims > 0.02
    emb = _embedding_sims(query, chunks, client)
    if emb is not None:
        # gömme benzerliği genelde 0.2-0.9 arasında: ilgisizleri ele, TF-IDF ile ağırlıklı birleştir
        keep = keep | (emb > 0.45)
        sims = 0.4 * sims + 0.6 * np.clip(emb, 0.0, 1.0)
    if codes:
        boost = np.array([0.5 * len(set(c.codes) & set(codes)) for c in chunks])
        keep = keep | (boost > 0)
        sims = sims + boost
    order = np.argsort(-sims)
    return [chunks[i] for i in order[:k] if keep[i]]


def context_for(
    query: str, codes: list[str] | None = None, k: int = 4, max_chars: int = 3500, client: Any = None
) -> str:
    out, left = [], max_chars
    for c in search(query, k=k, codes=codes, client=client):
        piece = f"[{c.source} › {c.title}]\n{c.text}"
        if len(piece) > max_chars // 2:  # uzun bir not diğerlerine yer bıraksın
            piece = piece[: max_chars // 2 - 1].rstrip() + "…"
        if len(piece) <= left:
            out.append(piece)
            left -= len(piece) + 2  # aradaki boş satır
    return "\n\n".join(out)
