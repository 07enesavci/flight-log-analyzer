"""Yerel LLM istemcisi (isteğe bağlı).

Desteklenen arka uçlar:
  - ``ollama``  (varsayılan): http://localhost:11434, /api/chat
  - ``openai``: OpenAI uyumlu yerel sunucular (LM Studio, llama.cpp server, vLLM),
    ör. FLA_LLM_URL=http://localhost:1234/v1

Adreste ``http://`` yazılmamışsa eklenir (Ollama'nın OLLAMA_HOST ayarındaki gibi ``127.0.0.1:11434``).

Ortam değişkenleri: FLA_LLM_BACKEND, FLA_LLM_URL, FLA_LLM_MODEL, FLA_LLM_TIMEOUT,
FLA_RAG_EMBED_MODEL (RAG için gömme modeli; varsayılan: sunucuda varsa bge-m3 / nomic-embed-text ...).
Yalnızca standart kütüphane kullanılır; LLM yoksa araç şablon tabanlı özetle çalışır.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

DEFAULT_MODELS = ("qwen2.5:7b", "llama3.1:8b", "gemma2:9b", "mistral:7b")
# Çok dilli (Türkçe destekli) gömme modelleri, tercih sırasıyla
EMBED_MODELS = ("bge-m3", "nomic-embed-text", "mxbai-embed-large", "snowflake-arctic-embed", "all-minilm")


def _is_embedding_model(name: str) -> bool:
    n = name.lower()
    return "embed" in n or n.startswith(("bge-", "bge:", "all-minilm", "e5-", "multilingual-e5"))


# qwen3, deepseek-r1 gibi modellerin yanıta koyduğu düşünme metni (yanıt sınırında kesilmiş olabilir)
THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


class LLMUnavailableError(RuntimeError):
    """Dil modeli kullanılamıyor (sunucu yok, yanıt geçersiz, ayar hatalı); iletisi kullanıcıya gösterilir."""


class LLMSettingError(LLMUnavailableError, ValueError):
    """FLA_LLM_* ayarı veya kurucu argümanı geçersiz."""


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
            raise LLMSettingError(
                f"FLA_LLM_BACKEND 'ollama' veya 'openai' olmalı (verilen: {self.backend!r})"
            )
        default_url = "http://localhost:11434" if self.backend == "ollama" else "http://localhost:1234/v1"
        url = (base_url or os.environ.get("FLA_LLM_URL") or default_url).strip().rstrip("/")
        self.base_url = url if "://" in url else f"http://{url}"
        limit = timeout or os.environ.get("FLA_LLM_TIMEOUT") or 180
        try:
            self.timeout = float(limit)
        except ValueError:
            self.timeout = 0.0
        if not self.timeout > 0:
            raise LLMSettingError(
                f"FLA_LLM_TIMEOUT sıfırdan büyük bir saniye değeri olmalı (verilen: {limit!r})"
            )
        self.temperature = temperature
        self._model = model or os.environ.get("FLA_LLM_MODEL")

    # ---------------------------------------------------------------- HTTP
    def _request(self, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        try:
            req = urllib.request.Request(self.base_url + path, data=data, method="POST" if data else "GET",
                                         headers={"Content-Type": "application/json"})  # fmt: skip
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            raise LLMUnavailableError(f"LLM sunucusu hata döndürdü ({exc.code}): {body}") from exc
        except (OSError, http.client.HTTPException, ValueError) as exc:  # ValueError: geçersiz adres
            raise LLMUnavailableError(
                f"LLM sunucusuna ulaşılamadı ({self.base_url}). Ollama kurulu ve çalışıyor mu? ({exc})"
            ) from exc
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise self._unexpected(path, raw.decode("utf-8", "replace")) from exc

    def _unexpected(self, path: str, answer: Any) -> LLMUnavailableError:
        hint = " Adres genellikle /v1 ile biter." if self.backend == "openai" else ""
        return LLMUnavailableError(
            f"{self.base_url}{path} beklenmeyen bir yanıt verdi: {str(answer)[:120]}\n"
            f"FLA_LLM_URL ve FLA_LLM_BACKEND ({self.backend}) ayarlarını kontrol edin.{hint}"
        )

    def list_models(self) -> list[str]:
        path, group, name = (
            ("/api/tags", "models", "name") if self.backend == "ollama" else ("/models", "data", "id")
        )
        data = self._request(path, timeout=5)
        try:
            return [str(m[name]) for m in data[group] or []]
        except (KeyError, TypeError) as exc:
            raise self._unexpected(path, data) from exc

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
        ollama = self.backend == "ollama"
        path = "/api/chat" if ollama else "/chat/completions"
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if ollama:
            payload |= {
                "stream": False,
                "options": {"temperature": self.temperature, "num_predict": max_tokens},
            }
        else:
            payload |= {"temperature": self.temperature, "max_tokens": max_tokens}
        data = self._request(path, payload)
        try:
            text = (data if ollama else data["choices"][0])["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise self._unexpected(path, data) from exc
        text = THINK_RE.sub("", str(text or "")).strip()
        if not text:
            raise LLMUnavailableError(
                f"{self.model} boş yanıt verdi; başka bir model deneyin (FLA_LLM_MODEL)."
            )
        return text
