# Kurulum

`fla` Python 3.11 veya üstü gerektirir. Windows, Linux ve macOS'ta çalışır.

## 1. Python ile (önerilen)

### Windows (PowerShell)

```powershell
# Python yoksa: https://www.python.org/downloads/ (kurulumda "Add to PATH" işaretleyin)
# veya: winget install Python.Python.3.12
git clone https://github.com/07enesavci/flight-log-analyzer.git
cd flight-log-analyzer
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[all]"       # kaynak koddan
fla --version
```

PowerShell betik çalıştırmayı engelliyorsa bir kez şunu çalıştırın: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### Linux / macOS

```bash
git clone https://github.com/07enesavci/flight-log-analyzer.git
cd flight-log-analyzer
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
fla --version
```

### uv ile (daha hızlı)

```bash
uv venv && uv pip install -e ".[all]"
```

## 2. Kurulum seçenekleri (extras)

| Komut | İçerik |
|---|---|
| `pip install -e .` | Çekirdek: ayrıştırıcılar, analizler, CLI, HTML/PDF rapor, ML (scikit-learn) |
| `pip install -e ".[web]"` | + Streamlit web arayüzü |
| `pip install -e ".[api]"` | + FastAPI REST servisi |
| `pip install -e ".[deep]"` | + PyTorch (LSTM autoencoder) |
| `pip install -e ".[all]"` | Hepsi (PyTorch hariç) |
| `pip install "flight-log-analyzer[dev]"` | Geliştirici araçları (pytest, ruff, mypy) |

LLM özelliği ek Python paketi gerektirmez. Yerel bir LLM sunucusu yeterlidir (aşağıya bakın).

## 3. Docker

```bash
docker build -t fla .
docker run --rm -p 8501:8501 fla                          # web arayüzü → http://localhost:8501
docker run --rm -v "$PWD:/data" fla fla analyze /data/ucus.bin --out /data/   # CLI
docker run --rm -p 8000:8000 fla fla api --host 0.0.0.0    # REST API → http://localhost:8000/docs
```

Windows PowerShell'de `$PWD` yerine `${PWD}` kullanın.

## 4. Yerel LLM (isteğe bağlı)

Türkçe yapay zekâ özeti ve `fla ask` için yerel bir dil modeli gerekir. Verileriniz bilgisayarınızdan çıkmaz.

1. [Ollama](https://ollama.com) kurun (Windows/Linux/macOS).
2. Türkçesi iyi bir model indirin:
   ```bash
   ollama pull qwen2.5:7b        # ~4.7 GB, 8 GB+ RAM önerilir
   ollama pull llama3.2:3b       # düşük donanım için
   ```
3. Kullanın:
   ```bash
   fla analyze ucus.bin --llm
   fla ask ucus.bin "Bu uçuşta en ciddi sorun neydi?"
   ```

İsteğe bağlı: bilgi notlarında anlamsal arama için çok dilli bir gömme modeli indirin. Varsa otomatik kullanılır, yoksa TF-IDF araması yeterlidir:

```bash
ollama pull bge-m3            # ~1.2 GB; alternatif: nomic-embed-text
```

LM Studio, llama.cpp veya vLLM gibi OpenAI uyumlu bir sunucu kullanıyorsanız:

```bash
# Linux/macOS
export FLA_LLM_BACKEND=openai FLA_LLM_URL=http://localhost:1234/v1
# Windows PowerShell
$env:FLA_LLM_BACKEND="openai"; $env:FLA_LLM_URL="http://localhost:1234/v1"
```

## 5. Ortam değişkenleri

| Değişken | Açıklama |
|---|---|
| `FLA_CONFIG` | Varsayılan eşik dosyası yolu |
| `FLA_CACHE_DIR` | Parquet önbellek klasörü (varsayılan: Windows `%LOCALAPPDATA%\fla\cache`, Linux `~/.cache/fla`) |
| `FLA_MODEL_DIR` | ML model klasörü |
| `FLA_LLM_BACKEND`, `FLA_LLM_URL`, `FLA_LLM_MODEL`, `FLA_LLM_TIMEOUT` | LLM ayarları |
| `FLA_RAG_DIR` | LLM'e verilecek ek bilgi notları (`.md`) klasörü |
| `FLA_RAG_EMBED_MODEL` | RAG gömme modeli (varsayılan: sunucuda varsa bge-m3, nomic-embed-text...; boş = kapalı) |
| `FLA_RAG_EMBED` | `0` verilirse gömme kullanılmaz, yalnızca TF-IDF |
| `FLA_API_MAX_MB` | REST API yükleme sınırı (varsayılan 512 MB) |

## Sorun giderme

| Belirti | Çözüm |
|---|---|
| `fla` komutu bulunamadı | Sanal ortamı etkinleştirin veya `python -m fla` kullanın |
| Terminalde Türkçe karakterler bozuk (eski Windows konsolu) | Windows Terminal kullanın veya `chcp 65001` |
| "Bu bir telemetri (.tlog) dosyası gibi görünüyor" | SD karttaki DataFlash `.bin` dosyasını kullanın (Mission Planner → DataFlash Logs) |
| PDF'te Türkçe karakter yok | matplotlib kurulu olmalı (DejaVu yazı tipi onunla gelir) |
| İlk `--ml` çalıştırması yavaş | Varsayılan model ilk kullanımda eğitilip kaydedilir (birkaç saniye), sonra hızlıdır |
