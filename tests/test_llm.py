"""LLM istemcisi (sahte yerel HTTP sunucusuyla), istemler, RAG ve uydurma sayı kontrolü."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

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


def test_settings_mistakes_are_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLA_LLM_BACKEND", "olama")
    with pytest.raises(LLMUnavailableError, match="FLA_LLM_BACKEND"):
        OllamaClient()
    monkeypatch.delenv("FLA_LLM_BACKEND")
    monkeypatch.setenv("FLA_LLM_TIMEOUT", "uzun")
    with pytest.raises(LLMUnavailableError, match="FLA_LLM_TIMEOUT"):
        OllamaClient()
    monkeypatch.setenv("FLA_LLM_TIMEOUT", "")
    assert OllamaClient().timeout == 180


def test_address_without_scheme(server: str) -> None:
    """Ollama'nın kendi OLLAMA_HOST ayarı gibi ``127.0.0.1:11434`` de geçerlidir."""
    assert OllamaClient(base_url=server.removeprefix("http://")).available()


class _OddHandler(_Handler):
    """200 döner ama beklenen yanıtı vermez (yanlış adres, bozuk vekil sunucu, düşünen model)."""

    body: bytes = b""

    def do_GET(self) -> None:
        self._raw()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self._raw()

    def _raw(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)


@pytest.fixture(scope="module")
def odd_server() -> Iterator[str]:
    srv = HTTPServer(("127.0.0.1", 0), _OddHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.mark.parametrize("backend", ["ollama", "openai"])
@pytest.mark.parametrize(
    "body", [b"<html>Streamlit</html>", b"\xff\xfe", b'{"error": "Unexpected endpoint"}', b"[]"]
)
def test_unexpected_answers_are_explained(odd_server: str, backend: str, body: bytes) -> None:
    _OddHandler.body = body
    c = OllamaClient(base_url=odd_server, backend=backend, model="m")
    with pytest.raises(LLMUnavailableError, match="beklenmeyen"):
        c.chat([{"role": "user", "content": "x"}])
    with pytest.raises(LLMUnavailableError, match="beklenmeyen"):
        c.list_models()
    assert not c.available()


@pytest.mark.parametrize("text", ["", "  ", "<think>uzun düşünce"])
def test_empty_answer_is_an_error(odd_server: str, text: str) -> None:
    _OddHandler.body = json.dumps({"message": {"content": text}}).encode()
    with pytest.raises(LLMUnavailableError, match="boş"):
        OllamaClient(base_url=odd_server, model="m").chat([{"role": "user", "content": "x"}])


def test_reasoning_text_is_removed(odd_server: str) -> None:
    """qwen3 / deepseek-r1 gibi modeller düşünme metnini yanıtın başına koyabilir."""
    _OddHandler.body = json.dumps({"message": {"content": "<think>hmm 987</think>\n\nYanıt"}}).encode()
    assert OllamaClient(base_url=odd_server, model="m").chat([{"role": "user", "content": "x"}]) == "Yanıt"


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


def test_context_has_every_summary_number(analyzed) -> None:  # type: ignore[no-untyped-def]
    r = analyzed("normal_mission")
    ctx = result_context(r)["özet"]
    for key in ("max_dist_from_home_m", "max_alt_m", "airborne_s", "battery_min_v", "consumed_mah"):
        assert ctx[key] == pytest.approx(r.summary[key], abs=0.01), key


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


@pytest.fixture()
def notes_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Kullanıcının kendi not klasörü (FLA_RAG_DIR)."""
    import fla.llm.rag as rag

    monkeypatch.setenv("FLA_RAG_DIR", str(tmp_path))
    rag.load_chunks.cache_clear()
    rag._index.cache_clear()
    yield tmp_path
    rag.load_chunks.cache_clear()
    rag._index.cache_clear()


def test_rag_extra_dir(notes_dir: Path) -> None:
    (notes_dir / "ozel.md").write_text(
        "# Özel\n\n## Kanat çırpma sorunu\nKanatlı araçta zebra deseni.\n", encoding="utf-8"
    )
    assert search("kanat zebra", k=1)[0].source == "ozel.md"


def test_note_in_another_encoding_is_read(notes_dir: Path) -> None:
    (notes_dir / "eski.md").write_bytes("## Zebra deseni\nTitreşim ölçümü.\n".encode("cp1254"))
    assert search("zebra deseni", k=1)[0].source == "eski.md"


def test_long_note_is_shortened_not_dropped(notes_dir: Path) -> None:
    (notes_dir / "uzun.md").write_text("## Zebra deseni\n" + "zebra " * 2000, encoding="utf-8")
    text = context_for("zebra deseni", max_chars=1000)
    assert "Zebra deseni" in text and len(text) <= 1000


def test_long_note_does_not_hide_the_others(notes_dir: Path) -> None:
    (notes_dir / "uzun.md").write_text("## Zebra deseni\n" + "zebra " * 2000, encoding="utf-8")
    text = context_for("zebra deseni", codes=["VIB_CLIPPING"], max_chars=2000)
    assert "Zebra deseni" in text and "VIB_CLIPPING" in text


# ---------------------------------------------------------------------- gömme (embedding) ile hibrit RAG
_SYN = [("batarya", "akü", "pil", "gerilim", "voltaj", "hücre"), ("titreşim", "sarsıntı"), ("pusula", "manyetik"),
        ("gps", "uydu"), ("motor", "esc")]  # fmt: skip


def _fake_vec(text: str) -> list[float]:
    t = text.lower()
    return [float(sum(t.count(w) for w in group)) + 0.01 for group in _SYN]


class _EmbedHandler(_Handler):
    legacy = False  # True: /api/embed yok (eski Ollama), /api/embeddings var

    def do_GET(self) -> None:
        if self.path == "/api/tags":
            self._send({"models": [{"name": "bge-m3:latest"}, {"name": "qwen2.5:7b"}]})
        else:
            self._send({"error": "yok"}, 404)

    def do_POST(self) -> None:
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.calls.append({"path": self.path, "payload": payload})
        if self.path == "/api/embed" and not self.legacy:
            self._send({"embeddings": [_fake_vec(x) for x in payload["input"]]})
        elif self.path == "/api/embeddings":
            self._send({"embedding": _fake_vec(payload["prompt"])})
        elif self.path == "/api/chat":
            self._send({"message": {"content": "yanıt"}})
        else:
            self._send({"error": "yok"}, 404)


@pytest.fixture()
def embed_server(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[str]:  # type: ignore[no-untyped-def]
    import fla.llm.rag as rag

    monkeypatch.setenv("FLA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("FLA_RAG_EMBED_MODEL", raising=False)
    rag._EMB_MEM.clear()
    _EmbedHandler.legacy = False
    srv = HTTPServer(("127.0.0.1", 0), _EmbedHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    rag._EMB_MEM.clear()


def test_embedding_rag_finds_synonyms(embed_server: str, tmp_path) -> None:  # type: ignore[no-untyped-def]
    c = OllamaClient(base_url=embed_server)
    assert c.embedding_model() == "bge-m3:latest"
    assert c.model == "qwen2.5:7b"  # gömme modeli sohbet için seçilmez
    q = "akü gerilimi çok çabuk düşüyor"
    plain = search(q, k=2)
    hybrid = search(q, k=2, client=c)
    assert hybrid and "batarya" in hybrid[0].source
    assert not plain or "batarya" not in plain[0].source  # TF-IDF eş anlamlıyı bulamaz
    assert list((tmp_path / "cache" / "rag").glob("*.npy")), "parça vektörleri diske önbelleklenmeli"
    n_calls = len(_Handler.calls)
    search(q, k=2, client=c)  # ikinci arama: yalnızca sorgu gömülür
    assert len(_Handler.calls) == n_calls + 1


def test_broken_vector_cache_is_rebuilt(embed_server: str, tmp_path: Path) -> None:
    import fla.llm.rag as rag

    q = "akü gerilimi çok çabuk düşüyor"
    c = OllamaClient(base_url=embed_server)
    search(q, k=2, client=c)
    (cached,) = (tmp_path / "cache" / "rag").glob("*.npy")
    good = cached.read_bytes()
    for broken in (b"", good[: len(good) // 2]):
        cached.write_bytes(broken)
        rag._EMB_MEM.clear()
        assert "batarya" in search(q, k=2, client=c)[0].source
        assert cached.read_bytes() == good


def test_embedding_legacy_endpoint_and_disable(embed_server: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _EmbedHandler.legacy = True
    c = OllamaClient(base_url=embed_server)
    vecs = c.embed(["batarya", "gps"], "bge-m3:latest")
    assert len(vecs) == 2 and vecs[0][0] > vecs[0][3]
    assert _Handler.calls[-1]["path"] == "/api/embeddings"
    monkeypatch.setenv("FLA_RAG_EMBED", "0")
    before = len(_Handler.calls)
    search("akü", client=c)
    assert len(_Handler.calls) == before  # kapalıyken sunucuya gidilmez
    monkeypatch.setenv("FLA_RAG_EMBED_MODEL", "")
    assert c.embedding_model() is None


def test_embedding_failure_falls_back_to_tfidf() -> None:
    down = OllamaClient(base_url="http://127.0.0.1:9", timeout=1)
    assert search("titreşim yüksek", k=1, client=down)  # sunucu yok: TF-IDF sonucu döner


def test_only_embedding_model_installed(embed_server: str) -> None:
    class _Only(_EmbedHandler):
        def do_GET(self) -> None:
            self._send({"models": [{"name": "nomic-embed-text:latest"}]})

    srv = HTTPServer(("127.0.0.1", 0), _Only)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        c = OllamaClient(base_url=f"http://127.0.0.1:{srv.server_address[1]}")
        with pytest.raises(LLMUnavailableError, match="sohbet modeli"):
            _ = c.model
        assert c.embedding_model() == "nomic-embed-text:latest"
    finally:
        srv.shutdown()


def test_number_check_uses_notes_given_to_model(analyzed) -> None:  # type: ignore[no-untyped-def]
    r = analyzed("high_vibration")
    answer = "Notlara göre eşik 4242 değeridir."
    assert "4242" in unsupported_numbers(answer, r)
    assert "4242" not in unsupported_numbers(answer, r, notes="[not] eşik 4242")
