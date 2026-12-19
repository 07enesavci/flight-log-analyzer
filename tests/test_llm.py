"""LLM istemcisi (sahte yerel HTTP sunucusuyla), istemler, RAG ve uydurma sayı kontrolü."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fla.llm.client import LLMUnavailableError, OllamaClient
from fla.llm.prompts import answer_question, result_context, summarize, unsupported_numbers
from fla.llm.rag import context_for, load_chunks, search


class _Handler(BaseHTTPRequestHandler):
    calls: list[dict] = []

    def log_message(self, *a: object) -> None:  # sessiz
        pass

    def _send(self, obj: object, code: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/tags":
            self._send({"models": [{"name": "llama3.1:8b"}, {"name": "qwen2.5:7b"}]})
        elif self.path == "/v1/models":
            self._send({"data": [{"id": "local-model"}]})
        else:
            self._send({"error": "yok"}, 404)

    def do_POST(self) -> None:
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.calls.append({"path": self.path, "payload": payload})
        if self.path == "/api/chat":
            self._send({"message": {"content": " Titreşim yüksek; pervaneleri kontrol edin. "}})
        elif self.path == "/v1/chat/completions":
            self._send({"choices": [{"message": {"content": "OpenAI uyumlu yanıt"}}]})
        else:
            self._send({"error": "bad"}, 500)


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_ollama_client(server: str) -> None:
    c = OllamaClient(base_url=server, backend="ollama")
    assert c.available() and c.list_models() == ["llama3.1:8b", "qwen2.5:7b"]
    assert c.model == "qwen2.5:7b"  # tercih sırası
    assert c.chat([{"role": "user", "content": "x"}]) == "Titreşim yüksek; pervaneleri kontrol edin."
    p = _Handler.calls[-1]["payload"]
    assert p["stream"] is False and p["options"]["temperature"] == 0.2


def test_openai_compatible_client(server: str) -> None:
    c = OllamaClient(base_url=server + "/v1", backend="openai")
    assert c.model == "local-model"
    assert c.chat([{"role": "user", "content": "x"}]) == "OpenAI uyumlu yanıt"


def test_client_errors(server: str) -> None:
    with pytest.raises(ValueError):
        OllamaClient(backend="nope")
    down = OllamaClient(base_url="http://127.0.0.1:9", timeout=1)
    assert not down.available()
    with pytest.raises(LLMUnavailableError, match="ulaşılamadı"):
        _ = down.model
    bad = OllamaClient(base_url=server + "/missing", model="m")
    with pytest.raises(LLMUnavailableError, match="hata"):
        bad.chat([{"role": "user", "content": "x"}])


def test_summarize_with_server(server: str, analyzed) -> None:  # type: ignore[no-untyped-def]
    r = analyzed("high_vibration")
    text = summarize(r, OllamaClient(base_url=server, model="qwen2.5:7b"))
    assert "pervane" in text
    sent = _Handler.calls[-1]["payload"]["messages"]
    assert sent[0]["role"] == "system" and "UYDURMA" in sent[0]["content"]
    user = sent[1]["content"]
    assert "VIB_HIGH_Z" in user and "BİLGİ NOTLARI" in user and "notch" in user.lower()
    ans = answer_question(r, "Neden titreşim yüksek?", OllamaClient(base_url=server, model="m"))
    assert ans


def test_result_context(analyzed) -> None:  # type: ignore[no-untyped-def]
    ctx = result_context(analyzed("gps_spoofing"))
    json.dumps(ctx, ensure_ascii=False)
    assert ctx["güvenlik_risk"] in ("Orta", "Yüksek")
    assert any(b["kod"] == "SEC_GPS_IMU_MISMATCH" for b in ctx["bulgular"])


def test_unsupported_numbers(analyzed) -> None:  # type: ignore[no-untyped-def]
    r = analyzed("high_vibration")
    z = next(f for f in r.findings if f.code == "VIB_HIGH_Z")
    real = f"{z.metrics.get('mean', 43.6)}"
    assert unsupported_numbers(f"Ortalama {real} m/s², 3 adım öneriyorum.", r) == []
    assert unsupported_numbers("Titreşim 987.6 m/s² ölçüldü.", r) == ["987.6"]


def test_rag() -> None:
    chunks = load_chunks()
    assert len(chunks) >= 25 and all(c.text for c in chunks)
    top = search("gps sahte sinyal kayma", k=2)
    assert top and "aldatma" in top[0].title.lower()
    by_code = search("x", k=1, codes=["MAG_CURRENT_CORRELATION"])
    assert by_code and "MAG_CURRENT_CORRELATION" in by_code[0].codes
    assert len(context_for("titreşim pervane", max_chars=500)) <= 500


def test_rag_extra_dir(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    import fla.llm.rag as rag

    (tmp_path / "ozel.md").write_text(
        "# Özel\n\n## Kanat çırpma sorunu\nKanatlı araçta zebra deseni.\n", encoding="utf-8"
    )
    monkeypatch.setenv("FLA_RAG_DIR", str(tmp_path))
    rag.load_chunks.cache_clear()
    rag._index.cache_clear()
    try:
        assert search("kanat zebra", k=1)[0].source == "ozel.md"
    finally:
        monkeypatch.delenv("FLA_RAG_DIR")
        rag.load_chunks.cache_clear()
        rag._index.cache_clear()
