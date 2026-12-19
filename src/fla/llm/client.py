"""Yerel LLM istemcisi (isteğe bağlı).

Desteklenen arka uçlar:
  - ``ollama``  (varsayılan): http://localhost:11434, /api/chat
  - ``openai``: OpenAI uyumlu yerel sunucular (LM Studio, llama.cpp server, vLLM),
    ör. FLA_LLM_URL=http://localhost:1234/v1

Ortam değişkenleri: FLA_LLM_BACKEND, FLA_LLM_URL, FLA_LLM_MODEL, FLA_LLM_TIMEOUT,
FLA_RAG_EMBED_MODEL (RAG için gömme modeli; varsayılan: sunucuda varsa bge-m3 / nomic-embed-text ...).
Yalnızca standart kütüphane kullanılır; LLM yoksa araç şablon tabanlı özetle çalışır.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_MODELS = ("qwen2.5:7b", "llama3.1:8b", "gemma2:9b", "mistral:7b")
# Çok dilli (Türkçe destekli) gömme modelleri, tercih sırasıyla
EMBED_MODELS = ("bge-m3", "nomic-embed-text", "mxbai-embed-large", "snowflake-arctic-embed", "all-minilm")


def _is_embedding_model(name: str) -> bool:
    n = name.lower()
    return "embed" in n or n.startswith(("bge-", "bge:", "all-minilm", "e5-", "multilingual-e5"))


class LLMUnavailableError(RuntimeError):
    pass


class OllamaClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        backend: str | None = None,
        timeout: float | None = None,
        temperature: float = 0.2,
    ) -> None:
        self.backend = (backend or os.environ.get("FLA_LLM_BACKEND") or "ollama").lower()
        if self.backend not in ("ollama", "openai"):
            raise ValueError("backend 'ollama' veya 'openai' olmalı")
        default_url = "http://localhost:11434" if self.backend == "ollama" else "http://localhost:1234/v1"
        self.base_url = (base_url or os.environ.get("FLA_LLM_URL") or default_url).rstrip("/")
        self.timeout = float(timeout or os.environ.get("FLA_LLM_TIMEOUT", 180))
        self.temperature = temperature
        self._model = model or os.environ.get("FLA_LLM_MODEL")

    # ---------------------------------------------------------------- HTTP
    def _request(self, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        url = self.base_url + path
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                     method="POST" if data else "GET")  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            raise LLMUnavailableError(f"LLM sunucusu hata döndürdü ({exc.code}): {body}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise LLMUnavailableError(
                f"LLM sunucusuna ulaşılamadı ({self.base_url}). Ollama kurulu ve çalışıyor mu? ({exc})"
            ) from exc

    def list_models(self) -> list[str]:
        if self.backend == "ollama":
            data = self._request("/api/tags", timeout=5)
            return [m["name"] for m in data.get("models", [])]
        data = self._request("/models", timeout=5)
        return [m["id"] for m in data.get("data", [])]

    def available(self) -> bool:
        try:
            self.list_models()
            return True
        except LLMUnavailableError:
            return False

    @property
    def model(self) -> str:
        if self._model:
            return self._model
        models = self.list_models()
        if not models:
            raise LLMUnavailableError("Sunucuda yüklü model yok. Örn.: ollama pull qwen2.5:7b")
        chat_models = [m for m in models if not _is_embedding_model(m)]
        if not chat_models:
            raise LLMUnavailableError(
                "Sunucuda sohbet modeli yok (yalnızca gömme modeli). Örn.: ollama pull qwen2.5:7b"
            )
        for pref in DEFAULT_MODELS:
            for m in chat_models:
                if m == pref or m.startswith(pref.split(":")[0]):
                    self._model = m
                    return m
        self._model = chat_models[0]
        return self._model

    def embedding_model(self) -> str | None:
        """RAG için kullanılacak gömme modeli; sunucuda yoksa ``None`` (TF-IDF kullanılır)."""
        env = os.environ.get("FLA_RAG_EMBED_MODEL")
        if env is not None:
            return env or None  # boş değer: gömmeyi kapat
        try:
            models = self.list_models()
        except LLMUnavailableError:
            return None
        for pref in EMBED_MODELS:
            for m in models:
                if m == pref or m.split(":")[0] == pref:
                    return m
        return next((m for m in models if _is_embedding_model(m)), None)

    def embed(self, texts: list[str], model: str) -> list[list[float]]:
        """Metinlerin gömme vektörleri (Ollama /api/embed veya OpenAI uyumlu /embeddings)."""
        if not texts:
            return []
        if self.backend == "ollama":
            try:
                data = self._request("/api/embed", {"model": model, "input": texts})
                return [list(map(float, v)) for v in data["embeddings"]]
            except LLMUnavailableError as exc:
                if "(404)" not in str(exc):
                    raise
            # eski Ollama sürümleri: tek tek /api/embeddings
            return [
                list(map(float, self._request("/api/embeddings", {"model": model, "prompt": t})["embedding"]))
                for t in texts
            ]
        data = self._request("/embeddings", {"model": model, "input": texts})
        return [
            list(map(float, d["embedding"])) for d in sorted(data["data"], key=lambda d: d.get("index", 0))
        ]

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 1200) -> str:
        if self.backend == "ollama":
            data = self._request("/api/chat", {
                "model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": self.temperature, "num_predict": max_tokens},
            })  # fmt: skip
            return str(data.get("message", {}).get("content", "")).strip()
        data = self._request("/chat/completions", {
            "model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": max_tokens,
        })  # fmt: skip
        return str(data["choices"][0]["message"]["content"]).strip()
