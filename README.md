# ✈️ flight-log-analyzer (fla)

**İHA uçuş loglarını (ArduPilot `.bin/.log`, PX4 `.ulg`) otomatik analiz eden, sorunları Türkçe açıklayan ve ne yapmanız gerektiğini söyleyen açık kaynak araç.**

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![Lisans](https://img.shields.io/badge/lisans-MIT-green) ![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey) ![Testler](https://img.shields.io/badge/testler-142%20ge%C3%A7ti-brightgreen) ![Kapsam](https://img.shields.io/badge/kapsam-%2588-brightgreen)

Mission Planner veya Flight Review ile log incelemek, hangi grafiğe neden bakılacağını bilmeyi gerektirir. `fla` bu bilgiyi koda döker. Logu verirsiniz, size bir **sağlık skoru**, **önem sırasına dizilmiş bulgular**, her bulgu için **ne yapmalı** önerisi, grafikler, harita ve **siber güvenlik değerlendirmesi** verir.

![Demo: log yükle → skor ve bulgular → grafikler → harita → güvenlik → rapor](docs/img/demo.gif)

## Özellikler

| | |
|---|---|
| 🔍 **Kural tabanlı teşhis** | Titreşim (+FFT, notch önerisi), batarya, motor dengesi, ESC telemetrisi (sıcaklık, RPM, desync), GPS, pusula, tutum/PID, EKF, güç, failsafe/crash olayları. Toplam 50+ bulgu kodu. |
| 🛡️ **Güvenlik analizi** | GPS aldatma (spoofing) belirtileri (GPS–IMU, GPS–baro tutarsızlığı, sistematik kayma, uydu/zaman sıçraması), uçuşta parametre/görev değişikliği, kumandasız mod değişikliği. |
| 🤖 **ML anomali tespiti** | Isolation Forest, One-Class SVM, autoencoder, LSTM autoencoder (PyTorch, isteğe bağlı). Kuralların kaçırabileceği durumları işaretler ve en çok sapan sinyalleri açıklar. |
| 💬 **Yerel LLM özeti** | Ollama veya LM Studio ile Türkçe özet ve "log hakkında soru sor". Yalnızca bulgulara dayanır; uydurma sayıları otomatik işaretler. İsteğe bağlıdır. |
| 🛸 **Sürü analizi** | GPS zamanıyla senkronizasyon, araçlar arası mesafe, minimum ayrılma ihlali, formasyon hatası, filo sağlık tablosu, animasyonlu kuşbakışı tekrar. |
| 📊 **Raporlar** | Tek dosyalık etkileşimli HTML (çevrimdışı çalışır), PDF, JSON. Bulguya tıklayınca grafik o anı yakınlaştırır. 3B uçuş yolu, FFT spektrumu (ArduPilot batch sampler dahil). |
| 🖥️ **Arayüzler** | Renkli CLI, Streamlit web arayüzü, FastAPI REST servisi. |
| ⚖️ **Öncesi / sonrası** | İki uçuşu karşılaştırır (ör. PID ayarı öncesi/sonrası): metrik değişimleri, giderilen/yeni bulgular, parametre farkları. |
| 🧪 **Simülatör** | 25 etiketli arıza senaryosu üreten dahili uçuş simülatörü. SITL olmadan deneme ve test yapılabilir. |

## Hızlı başlangıç

```bash
git clone https://github.com/07enesavci/flight-log-analyzer.git
cd flight-log-analyzer
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -e ".[all]"
fla demo                                    # örnek loglar üretir ve analiz eder
fla analyze ucus.bin --open                 # kendi logunuz: terminal özeti + HTML rapor
```

Paket henüz PyPI'da yayımlanmadı; kaynak koddan kurulur. Python kurmak istemiyorsanız
[Releases](https://github.com/07enesavci/flight-log-analyzer/releases) sayfasındaki Windows/Linux zip
paketini indirip `fla\fla.exe demo` ile başlayabilirsiniz.

Web arayüzü için `fla web` yazın, tarayıcıda http://localhost:8501 açılır.

Ayrıntılı kurulum (Windows/Linux, Docker, Ollama): [docs/kurulum.md](docs/kurulum.md)

## Örnek çıktı

```text
$ fla analyze 03_high_vibration.bin
┌─────────────────────────────────────────────────────────┐
│ 03_high_vibration.bin                                   │
│ ardupilot copter · ArduCopter V4.5.7 (2a3dc4b7)         │
│ Sağlık skoru: 39/100 (Kötü)   kritik 2 · uyarı 3 · bilgi 2
└─────────────────────────────────────────────────────────┘
 Seviye   Kod             Bulgu                                        Zaman
 KRİTİK   VIB_HIGH_Z      Z (dikey) ekseninde yüksek titreşim           00:19.6
 KRİTİK   VIB_CLIPPING    İvmeölçer doyuma ulaştı (clipping)            00:21.3
 UYARI    VIB_HIGH_Y      Y (sağ-sol) ekseninde yüksek titreşim         00:21.3
 UYARI    VIB_FFT_PEAK    Titreşim spektrumunda 62 Hz baskın tepe       00:21.5
 ...
Önerilen adımlar:
  1. Pervaneleri balans cihazıyla dengeleyin ...
```

| HTML rapor | Filo (sürü) raporu | PDF |
|---|---|---|
| ![HTML](docs/img/html_rapor.png) | ![Filo](docs/img/filo_raporu.png) | ![PDF](docs/img/pdf_rapor.png) |

## Komutlar

| Komut | Ne yapar |
|---|---|
| `fla analyze LOG... [--pdf] [--json] [--ml] [--llm] [--open]` | Analiz + rapor. Klasör verilirse içindeki tüm loglar. `--fail-on critical` CI için çıkış kodu döndürür. |
| `fla info LOG` | Sürüm, kart, süre, mesaj tipleri, modlar |
| `fla params LOG [--grep ATC] [--changes]` | Parametreler ve uçuşta değişenler |
| `fla compare ONCE.bin SONRA.bin` | Öncesi/sonrası karşılaştırma |
| `fla swarm iha1.bin iha2.bin ... --min-sep 3` | Sürü analizi + filo raporu |
| `fla live udpin:0.0.0.0:14550 [--record ucus.tlog]` | Canlı telemetri izleme: titreşim, batarya, GPS, EKF, ESC, motor doyumu, bağlantı kaybı için anlık uyarı (UDP/TCP/seri port veya `.tlog` yeniden oynatma) |
| `fla tlog UCUS.tlog [--commands]` | Telemetri bağlantısı güvenlik denetimi: MAVLink imzalama, MAVLink1, komut kaynakları, bilinmeyen GCS |
| `fla ask LOG "Neden irtifa tutmadı?"` | Yerel LLM'e soru (Ollama) |
| `fla ml train NORMAL_LOGLAR/` · `fla ml evaluate` | Kendi normal uçuşlarınızla model eğitimi; kural/ML/hibrit karşılaştırması |
| `fla demo [--px4] [--swarm]` · `fla scenarios` | Örnek log üretimi, senaryo listesi |
| `fla dataset KLASOR --seeds 5` | Etiketli arıza veri seti dışa aktarımı (loglar + `labels.json`) |
| `fla config init` · `fla config show vibration` | Eşik dosyası oluşturma/görüntüleme |
| `fla web` · `fla api` | Web arayüzü / REST API |
| `fla cache info` · `fla cache clear` | Parquet önbellek |

Tüm seçenekler: `fla KOMUT --help`. Ayrıntılar: [docs/kullanim.md](docs/kullanim.md). ArduPilot SITL, canlı
izleme ve Ollama ile adım adım doğrulama: [docs/ubuntu_dogrulama.md](docs/ubuntu_dogrulama.md)

## Desteklenen formatlar

| Format | Durum | Not |
|---|---|---|
| ArduPilot DataFlash `.bin` | ✅ | Hızlı numpy okuyucu (pymavlink'ten ~15–20× hızlı), bozuk/yarım dosyada yeniden senkron |
| ArduPilot metin `.log` | ✅ | pymavlink ile |
| PX4 ULog `.ulg` | ✅ | pyulog ile; farklı PX4 sürümlerindeki konu/alan adları |
| Telemetri `.tlog` | 🛡️ | Uçuş analizi yok (SD karttaki `.bin`/`.ulg` kullanılmalı); `fla tlog` ile bağlantı güvenliği denetimi |

## Analizler

Her kontrolün ne yaptığı, eşikleri ve neden önemli olduğu [docs/analizler.md](docs/analizler.md) dosyasında anlatılır. Eşikler `thresholds.yaml` ile değiştirilebilir. Hazır araç profilleri: `small`, `large`, `liion`.

## Doğruluk

Simülatörün 25 senaryosu (normal uçuşlar, titreşim (batch sampler FFT dahil), GPS kaybı/glitch, motor zayıflığı, düşük batarya, kötü PID, rüzgâr, GPS aldatma, çarpışma, brownout, pusula paraziti, ağır araç, ağırlık merkezi kayması, uçuşta parametre/görev değişikliği, GCS kaynaklı RTL, akım sensörü yok, güç gürültüsü, yaşlı batarya, ESC aşırı ısınması ve desync, pervane dengesizliği) hem `.bin` hem `.ulg` formatında her CI çalıştırmasında doğrulanır. Beklenen bulgular bulunur, yasaklı (yanlış alarm) bulgular çıkmaz.

Kural / ML / hibrit karşılaştırması (`fla ml evaluate`, pencere düzeyinde, sentetik veri):

| Yöntem | Precision | Recall | F1 | Normal uçuşta yanlış alarm |
|---|---|---|---|---|
| Kural tabanlı | 0.79 | 0.73 | 0.76 | %2.8 |
| ML (Isolation Forest) | 0.82 | 0.90 | 0.86 | %0 |
| ML (autoencoder) | 0.81 | 0.90 | 0.85 | %0.4 |
| ML (LSTM autoencoder, PyTorch) | 0.78 | 0.90 | 0.84 | %1.2 |
| Hibrit (kural + IF) | 0.73 | 1.00 | 0.85 | %2.8 |

### Gerçek uçuş loglarıyla doğrulama

Eşikler ve varsayılan ML modeli herkese açık gerçek loglarla ayarlandı ve test edildi:

- **PX4:** [PX4 Flight Review](https://review.px4.io) üzerinden 60 etiketli quadrotor uçuşu. 30'u pilotun "good/great" diye puanladığı normal uçuş; diğerleri titreşim, sensör hatası ve çarpma etiketli. Seçim ve indirme `scripts/fetch_px4_logs.py` ile tekrarlanabilir.
- **ArduPilot:** 106 log (copter, plane, rover; ArduCopter 3.1–4.x). Hepsi çökmeden ayrıştırıldı ve analiz edildi.

| Ölçüm (PX4, `scripts/real_log_benchmark.py`) | Sonuç |
|---|---|
| Kural motoru: normal uçuşlarda medyan sağlık skoru | 93 (problemli gruplarda 30–56) |
| Kural motoru: normal ↔ problemli ayrımı (ROC AUC) | 0.83 |
| ML, gerçek normal uçuşlarla eğitilmiş (Isolation Forest, 5 katlı çapraz doğrulama) | AUC 0.90, normal uçuşta alarm %7 |
| ML, gerçek normal uçuşlarla eğitilmiş (autoencoder) | AUC 0.91–0.93 |
| ML, yalnızca sentetik verilerle eğitilmiş (eski varsayılan) | AUC 0.50, normal uçuşta alarm %100 |

Bu yüzden varsayılan ML modeli artık gerçek normal PX4 uçuşları ve sentetik uçuşların karışımıyla eğitilir. Pakette bu uçuşların pencere öznitelikleri gelir (`src/fla/data/models/normal_windows_v2.npz`, `scripts/build_default_model.py`); model ilk kullanımda bir saniyede eğitilip önbelleğe alınır. Kendi aracınızın normal uçuşlarıyla `fla ml train` kullanmak sonucu daha da iyileştirir.

Doğrulama, gerçek loglarda çıkan yanlış alarmları da giderdi:
- araç tipine göre modül seçimi (rover'da tutum, uçakta motor kontrolü yapılmaz);
- yinelenen zaman damgalarında sahte "ani tutum sıçraması";
- 1/f spektrumunda bant kenarındaki sahte salınım tepesi;
- PX4'e özgü titreşim ölçeği;
- hedefe göre tepki gecikmesi düşülmüş takip hatası;
- PX4'te ayrı RTL anahtarıyla yapılan mod değişikliği.

## Mimari

```
Log (.bin/.ulg) → Parser → FlightLog (ortak format, Parquet önbellek)
                                 ↓
        Analiz modülleri (eklenti: yeni dosya = yeni kontrol) + güvenlik + ML
                                 ↓
                Finding listesi → sağlık skoru / risk seviyesi
                                 ↓
        CLI tablo · HTML · PDF · JSON · Web · API · (opsiyonel) LLM özeti
```

Yeni bir kontrol eklemek için `src/fla/analyzers/` altına `BaseAnalyzer` alt sınıfı içeren bir dosya koymak yeterlidir; otomatik keşfedilir. Bkz. [docs/katki.md](docs/katki.md).

## Yol haritası

- [x] ArduPilot + PX4 ayrıştırıcılar, Parquet önbellek
- [x] 11 sağlık modülü (ESC telemetrisi, sabit kanat dahil) + 4 güvenlik modülü, FFT tabanlı titreşim/salınım
- [x] HTML / PDF / JSON rapor, harita, CLI, Streamlit, FastAPI, Docker
- [x] ML anomali tespiti ve kural/ML/hibrit değerlendirmesi
- [x] Yerel LLM özeti + RAG
- [x] Sürü analizi, öncesi/sonrası karşılaştırma
- [x] Gerçek uçuş logları ile eşik kalibrasyonu ve doğrulama (PX4 Flight Review, ArduPilot)
- [x] 3B uçuş yolu, sürü için animasyonlu tekrar
- [x] Sabit kanat (plane) için hava hızı / stall / TECS kontrolleri, araç tipine göre modül seçimi
- [x] Canlı MAVLink telemetri izleme (`fla live`), telemetri güvenlik denetimi (`fla tlog`)
- [ ] Harita üzerinde 3B tekrar (CesiumJS)
- [x] MkDocs dokümantasyon sitesi (`mkdocs serve`)
- [ ] PyPI yayını

## Katkı ve lisans

Katkılar memnuniyetle karşılanır: [docs/katki.md](docs/katki.md). Lisans: [MIT](LICENSE).

> Bu araç bir **karar destek** aracıdır. Bulgular uçuş güvenliği için bir uzmanın değerlendirmesinin yerini tutmaz. Güvenlik bulguları saldırı **kanıtı değil**, inceleme gerektiren belirtilerdir.
