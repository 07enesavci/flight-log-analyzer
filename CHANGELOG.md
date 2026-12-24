# Değişiklik günlüğü

Biçim [Keep a Changelog](https://keepachangelog.com/tr/1.1.0/), sürümleme [SemVer](https://semver.org/lang/tr/).

## [Yayınlanmadı]

### Eklendi
- **Sabit log listeleri** (`scripts/px4_log_sets.json`, `fetch_px4_logs.py --set`): eşikler ve hazır model `ayar`
  setiyle belirlenir, sonuç ayarda kullanılmayan `dogrulama` ve `dogrulama2` setleriyle ölçülür. README'deki eski
  sayılar eşiklerin ayarlandığı logların kendisinde ölçülmüştü; yenileri görülmemiş 111 uçuştandır.
- `scripts/real_log_benchmark.py` AUC değerlerini %95 güven aralığıyla veriyor.
- `SEC_GPS_POS_VEL_DRIFT`: GPS konumunun GPS'in kendi hızıyla çelişerek yavaşça sürüklenmesi (yumuşak aldatma).
- `ATT_WIND_LIMIT`: araç konumunu korumak için yatış sınırına yakın uçuyor.
- `BAT_SENSOR_NOISE`: voltaj girişi boşta; böyle bir loga artık düşük hücre voltajı teşhisi konmaz.
- `BAT_VOLTAGE_INVALID`: voltaj ölçülmüyor veya kalibre edilmemiş (uçuşta hücre başına 2 V'un altında). Önceden kritik
  düşük batarya sayılıyordu.
- **Sensör sağlığı modülü (`sensors`):** uçuşta otopilotun sağlıksız işaretlediği ivmeölçer, jiroskop, barometre ve
  pusula ile değeri donan IMU (`SENSOR_ACCEL_FAIL`, `SENSOR_GYRO_FAIL`, `SENSOR_BARO_FAIL`, `SENSOR_MAG_FAIL`).
  ArduPilot'un eski ve yeni alan adları ile PX4 `sensors_status_*` konuları okunur.
- `fla live --cells`: hücre sayısı araçtan öğrenilemiyorsa elle verilir. Belirsizse `LIVE_BAT_CELLS_UNSURE`, voltaj
  ölçülmüyorsa `LIVE_BAT_INVALID` yazılır.

### Değişti
- **Önbellek sınırı:** önbellek 2 GB'ı aşınca en uzun süredir açılmayan logların kaydı silinir (`FLA_CACHE_MAX_MB`;
  0 = sınırsız). Önceden eski sürümlerden kalanlar dahil hiçbir kayıt kendiliğinden silinmiyordu.
- **ML öznitelik sürümü 3.** `fla ml train` ile daha önce eğitilmiş modeller kullanılamaz; yeniden eğitin. Eski
  model bulunduğunda bir kez uyarı yazılır ve hazır modelle devam edilir. Hazır modelin verisi de yenilendi
  (`normal_windows_v3.npz`).
- **ML skoru:** 0.5 artık modelin *görmediği* normal uçuşların en uç %1'idir (uçuşlar beş gruba ayrılıp dışarıda
  bırakılarak ölçülür). Önceden eğitim verisinin kendi puanları kullanılıyordu ve yeni normal uçuşlar kolayca
  alarm veriyordu. Görülmemiş 111 PX4 uçuşunda, uçuş puanı 0.6'yı aşan normal uçuşlar `iforest`te %18'den %3'e,
  `autoencoder`da %33'ten %3'e indi; AUC 0.82 → 0.86 ve 0.79 → 0.87.
- **Kural motoru:** aynı 111 uçuşta AUC 0.77 → 0.83, normal uçuşların medyan skoru 86 → 93.
- Motor bulguları nedene göre ayrıldı: tek motor (`MOT_IMBALANCE`), ağırlık merkezi (`MOT_COG_OFFSET`), dönüş yönü
  grupları (`MOT_YAW_IMBALANCE`). Öneriler de buna göre değişir.
- En düşük bağımlılık sürümleri yükseltildi: `typer` 0.16 (öncekilerle CLI hiç açılmıyordu), `streamlit` 1.34. CI,
  bildirilen en düşük sürümlerle de çalışır.
- pre-commit kancaları CI ile aynı sürüm ve kapsamda; eskileri değişmemiş kodda bile hata veriyordu.

### Düzeltildi (kod incelemesi, SITL ve gerçek loglar)
- `GPS_NO_FIX` bulgusu eklendi; `GPS_FIX_LOST` 2 sn'den kısa kayıplarda kritik değil, uyarı.
- Hücre sayısı failsafe voltajından da belirleniyor; ML öznitelikleri aynı tahmini kullanıyor.
- Uçuşta otopilotun kendi yazdığı parametreler `SEC_PARAM_CHANGE_INFLIGHT` üretmiyor.
- PX4 1.17 ve sonrasında `MAV_PROTO_VER=1` bulgu sayılmıyor.
- Ortak zamanı olmayan sürü logları `SWARM_NO_OVERLAP` ile bildiriliyor.
- LLM istemcisi: şemasız adres, boş veya beklenmeyen yanıt, yanlış `FLA_LLM_*` ayarı ve `<think>` metni ele
  alınıyor. Bozuk vektör önbelleği ve UTF-8 olmayan notlar soruyu engellemiyor.
- SITL betikleri: araç GUIDED'a geçmeden kalkış denenmiyor, LOITER'da gaz ortada tutuluyor (önceden araç hemen
  iniyordu), uygulanamayan arıza parametresi hata veriyor, ArduPilot 4.7 parametre adları destekleniyor.
- PX4 log indirme betiği kopan bağlantıda yeniden deniyor.
- Her bulgu kodunun belgede ve LLM notlarında yer aldığı testle denetleniyor.

### Düzeltildi (ikinci inceleme: SITL, 179 gerçek PX4 logu, bozuk dosya denemeleri)
- **Tutum:** eğim hedefi aracın yönüne göre hesaplanıyor; PX4'te dönen araçta sahte takip hatası oluşmuyor. Kayıt hızından
  daha hızlı salınımlar da (ArduPilot'un varsayılan log ayarı) jiroskop ve tutum genliklerinin oranından bulunuyor.
  Yaw takibinde dönüşü yakalama süresi hata sayılmıyor.
- **Motor ve ESC:** PX4 motor çıkışı `actuator_motors` konusundan da okunuyor. Hover ölçümü 15°'den fazla yatık
  anları almıyor. ESC durması yalnızca motora komut verilirken aranıyor; RPM dengesizliği tek aykırı motoru gösteriyor.
- **Batarya:** `BAT1_N_CELLS` ölçülen voltajla bağdaşmıyorsa kullanılmıyor (6S pakette 3 yazılı bir logda hücre
  voltajı 6.4 V görünüyor, düşük batarya hiç bulunamıyordu).
- **Uçuş süresi:** rüzgâr, eğimli zemin veya barometre kayması yüzünden yerde geçen süre uçuş sayılmıyor (gaz sıfır).
- **GPS ve güç:** PX4 yer hızı bileşenlerden hesaplanıyor; GPS saatindeki basamaklar aldatma sayılmıyor; Vcc sınırları
  uçuş kontrolcüsünün gerçek çalışma aralığına çekildi.
- **Olaylar:** yerdeki hata mesajları bilgi seviyesinde; PX4 mesajları doğru olaya bağlanıyor; PX4 mod değişikliğinin
  kaynağı `vehicle_command`dan bulunuyor.
- **Bozuk loglar:** tek bir `.ulg` tanımının bozulması bütün logu okunamaz yapmıyor; yalnızca o konu atlanıyor. Metin
  `.log` dosyaları kendi okuyucumuzla okunuyor ve aynı uçuşun `.bin` kaydıyla aynı sonucu veriyor.
- **`fla live`:** kopan TCP ve seri bağlantı yeniden açılıyor; veri gelmiyorsa `LIVE_NO_DATA`; `--request-hz` ile
  araçtan veri istenebiliyor; PX4 ESC mesajları okunuyor.
- **`fla compare`:** ölçümler yalnızca havadaki süreden ve verilen eşik ayarlarıyla hesaplanıyor. Yaw hatası emredilen
  dönüşleri içermiyor; inişten sonra sökülen batarya hücre voltajını düşürmüyor.
- **Ayarlar:** eşik dosyasındaki bilinmeyen adlar en yakın doğru adla birlikte bildiriliyor, sayı yerine yazılan metin
  anlaşılır hata veriyor. Bozuk `FLA_CONFIG` web arayüzünü çökertmiyor; API'de yanlış profil 400 döndürüyor.
- **Sunucular:** bağlantı noktası doluysa `fla web` artık 1 çıkış koduyla bitiyor; geçersiz bağlantı noktası reddediliyor.
- **SITL betiği:** titreşim, rüzgâr ve GPS aldatma senaryoları gerçekten arıza üretiyor (parametreler tek başına etkisizdi);
  arıza uçuş sırasında zamanla büyütülebiliyor; `INSTANCE` ile senaryolar aynı anda uçurulabiliyor.
- Simülatör sensör gürültüsü gerçek uçuşlardaki gibi zamanla ilişkili; önbellek biçimi değişti (sürüm 10, eski önbellek
  kendiliğinden yenilenir).

### Düzeltildi (üçüncü inceleme: canlı izleme, uçak modları, bozuk alan adları)
- **`fla live` hücre sayısı:** araç parametrelerinden, tek tek ölçülen hücrelerden veya voltajdan bulunuyor. Uçuş
  ortasında bağlanılan boşalmış bir paket artık daha küçük ve dolu bir paket sayılmıyor.
- **Hiç dönmeyen motor:** kalkıştan beri 0 RPM bildiren motor hem canlı izlemede hem log analizinde bulunuyor. Önceden
  yalnızca dönerken duran motor aranıyordu.
- **Tutum takibi** yalnızca otopilotun açı izlediği modlarda ölçülüyor: `ACRO` ile uçakta `MANUAL`, `STABILIZE` ve
  `TRAINING` modları sahte `ATT_TRACKING_ERROR` ve `ATT_YAW_TRACKING` üretiyordu. ArduPlane'in yaw hedefi olarak yazdığı
  sabit 0 yok sayılıyor.
- **Hücre sayısı:** ArduPilot'un ayarlanmamış `BATT_LOW_VOLT` varsayılanı (10.5 V) 3S batarya anlamına gelmiyor.
- **PX4 mesajları:** parametre, telemetri, log ve görev planı modüllerinin hata kayıtları skoru düşürmüyor.
- **Bozuk loglar:** alan adı bozulmuş tek bir mesaj bütün logu okunamaz yapmıyor; imkânsız GPS saati yok sayılıyor.
  Ayrıştırıcının öngörmediği bir bozulma her arayüzde açıklamalı hata veriyor (API'de 500 yerine 422).
- **Windows:** çok uzun adlı bir dosya yüklemek ve `fla live` ile zaman damgası bozuk bir kaydı oynatmak artık hata
  vermiyor.

### Düzeltildi (raporların ve web arayüzünün gözle incelenmesi)
- **Bulgu zamanı** olayın kendi anıdır. Önceden çarpma, failsafe, ani tutum değişimi, GPS sıçraması ve güvenlik
  bulgularında olaydan saniyeler öncesi yazıyordu. İncelenecek önceki süre ayrı alandadır (`context_s`); grafik ve
  haritada ikisi birlikte vurgulanır. Yuvarlanan süreler "00:60.0" yerine "01:00.0" yazılıyor.
- **Ölçülmeyen değerler ölçüm sayılmıyor:** PX4'ün "bilinmiyor" anlamında yazdığı −1 akım, tüketim ve kalan kapasite,
  iki otopilotun bilinmeyen HDOP değerleri ve sonsuz değerler boş bırakılıyor. Önceden pusula verisi gerçek akım yerine
  sabit −1 A ile karşılaştırılıyordu. Yalnızca voltaj ölçen güç modülü `BAT_NO_CURRENT` ile bildiriliyor.
- **Özet metni:** sağlık, güvenlik ve ML bulguları ayrı sayılıyor; metindeki sayılar skor kartıyla tutuyor.
- **`SEC_SAT_JUMP`:** bir uydu sıçraması bir kez sayılıyor; HDOP iyileşmesi sıçramanın olduğu anda aranıyor.
- **Grafikler:** iki farklı ölçek aynı grafiğe çizilmiyor; irtifa/hız, voltaj/akım, uydu/fix/HDOP ve pusula/akım ortak
  zaman eksenli ayrı alanlarda. Çarpma öncesi bütün zaman grafiklerinde vurgulanıyor. Aynı andaki olaylar tek etikette,
  aynı aralığı paylaşan bulgular tek bantta toplanıyor.
- **HTML rapor:** telefonda yana taşmıyor; internet yokken harita boş kalmak yerine nedenini yazıyor; "grafikte göster"
  yalnızca ilgili grafik varsa görünüyor; ML bulguları PDF'teki gibi ayrı bölümde ve eğitim verisi bir kez yazılıyor.
- **PDF rapor:** bulgular sayfa sonunda bölünmüyor, uzun dosya adları taşmıyor, grafiklerin zaman eksenleri hizalı; uzun
  zaman çizelgesi 80 olayla sınırlı (kalan sayısı yazılır).
- **Titreşim metni** uyarı ve kritik sınırı ve her birinin aşıldığı süreyi ayrı yazıyor.
- **`fla compare` ve web karşılaştırması:** bulgular adlarıyla, ölçümler okunur basamakla yazılıyor; tablo kesilmiyor.
- **Sürü raporu:** en yakın an, ihlalin başladığı an değil gerçekten en yakın olunan an; ihlalin toplam süresi de yazılıyor.
- Web arayüzü harita görüntülerinin internetten alındığını belirtiyor (loglar bilgisayardan çıkmaz).
- **`fla web` (Linux, macOS):** `docker stop` veya systemd ile durdurulunca Streamlit de kapanıyor; önceden yetim kalıp
  portu tutuyordu.
- **Python gerektirmeyen paket:** `fla api` artık `pip install` önermek yerine (`fla web` gibi) sunucunun pakette
  bulunmadığını söylüyor.
- **PDF uçuş profili:** etiketi yazılan her olayın çizgisi de çiziliyor (arm ve disarm çizgileri eksikti); etiketler
  çizgilerin üstüne binmiyor.

## [1.0.0] - 2026-12-22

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
