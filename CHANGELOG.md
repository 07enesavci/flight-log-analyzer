# Değişiklik günlüğü

Biçim [Keep a Changelog](https://keepachangelog.com/tr/1.1.0/), sürümleme [SemVer](https://semver.org/lang/tr/).

## [0.4.0] - 2026-12-19

İlk kapsamlı sürüm: plandaki Faz 0–4 ve Faz 5'in bir kısmı.

### Eklendi
- **Ayrıştırıcılar:** ArduPilot `.bin` (hızlı numpy okuyucu, bozuk/yarım dosyada yeniden senkron), metin `.log`, PX4 `.ulg`; `.tlog` için bilgilendirici hata; Parquet önbellek.
- **Sağlık analizleri:** titreşim (+FFT: ArduPilot batch sampler, PX4 sensor_accel_fifo; RPM harmoniğine göre notch önerisi), batarya, motorlar, ESC telemetrisi (ArduPilot `ESC`, PX4 `esc_status`: sıcaklık, RPM dengesizliği, desync, hata oranı), GPS, pusula, tutum/PID, EKF, güç, olaylar.
- **Güvenlik analizleri:** GPS aldatma belirtileri, komut denetimi, mod değişikliği analizi; ayrı risk seviyesi.
- **ML:** pencere tabanlı öznitelikler; simülatör değişince kendiliğinden yeniden eğitilen varsayılan model; Isolation Forest, One-Class SVM, autoencoder (sklearn) ve isteğe bağlı LSTM autoencoder (PyTorch); kural/ML/hibrit değerlendirmesi (`fla ml evaluate`).
- **LLM:** Ollama ve OpenAI uyumlu yerel sunucular, hibrit RAG (TF-IDF + isteğe bağlı bge-m3/nomic gömme), uydurma sayı kontrolü, `fla ask`.
- **Sürü analizi:** GPS zamanıyla senkronizasyon, mesafe matrisi, ayrılma ihlali, formasyon hatası, filo raporu.
- **Raporlar:** tek dosyalık çevrimdışı HTML (bulguya tıkla → grafik yakınlaştır), PDF, JSON, folium haritası, 3B uçuş yolu; sürü raporunda animasyonlu tekrar.
- **Arayüzler:** typer/rich CLI, Streamlit web arayüzü, FastAPI REST servisi, Docker, Python gerektirmeyen Windows/Linux paketi (PyInstaller, `packaging/build_exe.py`).
- **Öncesi/sonrası karşılaştırma** (`fla compare`).
- **Uçuş simülatörü:** 25 etiketli arıza senaryosu (ArduPilot batch sampler dahil), DataFlash ve ULog yazıcıları, `fla demo`, `fla dataset`.
- Araç profilleri (`small`, `large`, `liion`), YAML eşik dosyası.
- 170+ test, %89 kapsam, Windows + Linux CI; 25 senaryo × 4 tohum × 2 format (192 log) yanlış alarmsız.
