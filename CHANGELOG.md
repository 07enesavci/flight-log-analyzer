# Değişiklik günlüğü

Biçim [Keep a Changelog](https://keepachangelog.com/tr/1.1.0/), sürümleme [SemVer](https://semver.org/lang/tr/).

## [Yayınlanmadı]

### Eklendi
- **Gerçek log doğrulaması:** `scripts/fetch_px4_logs.py` (PX4 Flight Review'dan etiketli log seçimi ve
  kaldığı yerden devam eden indirme), `scripts/real_log_benchmark.py` (sağlık skoru ve ML için AUC, yanlış alarm
  oranı; ML için çapraz doğrulama), `scripts/build_default_model.py`.
- **Hazır ML modeli:** varsayılan model gerçek normal PX4 uçuşları ve sentetik uçuşlarla eğitilir. Pakette
  model dosyası değil pencere öznitelikleri gelir (`normal_windows_v2.npz`): her sklearn sürümünde çalışır, ilk
  kullanımda ~1 sn'de eğitilip önbelleğe alınır. Sentetik model gerçek loglarda işe yaramıyordu (AUC 0.50);
  yenisi AUC 0.90. Raporda modelin eğitim verisi gösterilir.
- Modüller araç tipini bildirir; uçak ve rover loglarında multikopter kontrolleri çalışmaz.
- **Sabit kanat modülü (`plane`):** düşük hava hızı / stall riski, tıkalı pitot, sağlıksız sensör, hava hızı
  kalibrasyonu, TECS irtifa ve hız takibi, gaz doyumu. ArduPilot `ARSP`/`TECS`, PX4 `airspeed_validated`/
  `tecs_status` okunur; raporda hava hızı ve TECS grafikleri (önbellek sürümü 6).
- **`fla live`:** canlı MAVLink telemetri izleme (UDP, TCP, seri port; `.tlog` yeniden oynatma). Titreşim,
  clipping, hücre voltajı, GPS, EKF, ESC sıcaklığı/durması, motor doyumu, eğim, Vcc, bağlantı kaybı, imzasız
  paketler ve araç hata mesajları için anlık uyarılar; canlı panel, `--json` satır çıktısı, `--record` ile
  `.tlog` kaydı.
- **`fla tlog`:** telemetri logu (.tlog) güvenlik denetimi. MAVLink imzalama (imzasız / karışık akış), MAVLink1,
  bilinmeyen kaynaktan komut, birden fazla GCS, kritik komutlar ve telemetri üzerinden parametre değişiklikleri.
- Düzeltme: paketlenmiş `.exe` içinde `fla tlog` ve `fla live` pymavlink dialect'i bulamayıp çöküyordu; dialect
  modülleri pakete eklendi ve sürüm iş akışının duman testine bu komutlar eklendi.
- Web arayüzü ve REST API (`POST /tlog`) `.tlog` dosyalarını kabul eder ve telemetri denetimini gösterir.
- **`link_security` modülü:** uçuş logu parametrelerinden imzalama ve MAVLink sürümü yapılandırması
  (PX4 `MAV_SIGN_CFG`, `MAV_PROTO_VER`; ArduPilot `SERIALn_PROTOCOL`).

### Düzeltildi (gerçek loglarda bulunan yanlış alarmlar)
- Yinelenen zaman damgaları sahte "ani tutum sıçraması" üretiyordu. Açı farkı artık ±180° sarmalı hesaplanıyor;
  zaman farkının alt sınırı 20 ms.
- Spektral tepe arama 1/f spektrumunda bant kenarını tepe sayıyordu; artık yalnızca yerel maksimumlara bakıyor.
- Tutum takip hatasından aracın doğal tepki gecikmesi düşülüyor; yaw takibi yalnızca sabit hedefte ölçülüyor.
- PX4 titreşimi kendi ölçeğinde değerlendiriliyor (uyarı 10, kritik 20 m/s²); ML özniteliği birimsizleştirildi
  (öznitelik sürümü 2).
- CW/CCW yaw grup eşiği %6'dan %15'e çıktı; düşük hücre voltajı 2 sn'lik kayan medyanla değerlendiriliyor.
- Log sonu kontrolü: logun son anındaki disarm sayılıyor; gaz boştayken barometre kayması "havada" sayılmıyor.
- PX4 v1.14+: motorları gerçekten süren `actuator_outputs` örneği seçiliyor. Mod denetimi tüm `RC_MAP_*_SW`
  anahtarlarına bakıyor.
- Eski ArduPilot logları (TimeMS, zaman alanı olmayan mesajlar, eski RCOU/CTUN/EKF4 alan adları) okunuyor.
- Failsafe yerde tetiklendiyse kritik değil, uyarı.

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
