# Kullanım

## Tek log analizi

```bash
fla analyze ucus.bin
```

Terminalde sağlık skoru, bulgu tablosu ve önerilen adımlar görünür. Logun yanına `ucus_rapor.html` yazılır.

| Seçenek | Açıklama |
|---|---|
| `-o, --out YOL` | Rapor dosyası veya klasörü |
| `--pdf` | PDF rapor da üret |
| `--json` | Sonucu JSON olarak stdout'a yaz (başka araçlara aktarmak için) |
| `--no-report` | HTML üretme |
| `--open` | Raporu tarayıcıda aç |
| `--cdn` | Plotly'yi internetten yükle (HTML ~5 MB yerine ~1 MB, ama internet gerekir) |
| `-c, --config DOSYA` | Kendi eşik dosyanız |
| `-p, --profile AD` | Hazır profil: `small`, `large`, `liion` |
| `--ml` | ML anomali tespitini de çalıştır |
| `--llm [--model AD]` | Yerel LLM ile Türkçe özet |
| `--only MODÜL` / `--exclude MODÜL` | Yalnızca belirli modüller / modül atla (`fla analyzers` ile liste) |
| `--hide-info` | Bilgi seviyesindeki bulguları terminalde gizle |
| `--fail-on warning/critical` | Bu seviyede bulgu varsa çıkış kodu 2 (CI/otomasyon için) |
| `--no-cache` | Önbelleği atla |

### Toplu analiz

```bash
fla analyze loglar/ -o raporlar/          # klasördeki tüm .bin/.ulg/.log dosyaları
fla analyze loglar/ --json > sonuc.json   # tümü tek JSON dizisi
```

## Raporu okuma

* **Sağlık skoru**: 100'den başlar. Her kritik bulgu −20, her uyarı −7 puandır. Kritik bulgu varsa skor yüksek olsa bile etiket en iyi "Dikkat" olur.
* **Bulgular** önem ve zaman sırasına dizilir. HTML raporda bir bulguya tıklarsanız tüm grafikler o anı yakınlaştırır.
* **Güvenlik değerlendirmesi** sağlık skorundan ayrıdır (Düşük/Orta/Yüksek). Bulgular saldırı kanıtı değil, inceleme gerektiren belirtilerdir.
* **ML anomali** bulguları skora dahil edilmez. Kuralların açıklayamadığı bölgeleri işaret eder.
* **Harita**: rota, sorunlu bölümler (kırmızı), olaylar (mod, failsafe, crash) ve görev noktaları. Sağ üstten uydu görüntüsüne geçebilirsiniz.

## Web arayüzü

```bash
fla web            # http://localhost:8501
```

Logu sürükleyip bırakın. Sekmeler: Özet, Grafikler (zaman aralığı seçimi), Harita, Güvenlik, Ham veri (tablo, sütun grafiği, CSV), Parametreler, Rapor indirme. Birden fazla log yüklerseniz sürü analizi veya öncesi/sonrası karşılaştırma yapılabilir.

## Öncesi / sonrası karşılaştırma

```bash
fla compare pid_once.bin pid_sonra.bin
```

Skor değişimi, giderilen ve yeni bulgular, 14 metrik (titreşim, takip hatası, motor farkı, hücre voltajı, tüketim, GPS, EKF...) ve parametre farkları gösterilir.

## Sürü analizi

```bash
fla swarm iha1.bin iha2.bin iha3.bin --min-sep 3 --out filo_raporu.html
fla swarm loglar/ --formation formasyon.json
```

Loglar GPS zamanıyla senkronize edilir. GPS yoksa ilk arm anına göre yaklaşık hizalanır. Formasyon dosyası örneği (ortalama merkeze göre kuzey/doğu ofsetleri, metre):

```json
{"offsets": {"iha1": [0, -10], "iha2": [0, 0], "iha3": [0, 10]}}
```

## Canlı izleme (fla live)

Uçuş sırasında telemetri akışını izler ve log analizindeki kuralların canlı sürümleriyle anında uyarır.

```bash
fla live udpin:0.0.0.0:14550                  # SITL veya MAVProxy/Mission Planner'ın UDP çıkışı
fla live tcp:127.0.0.1:5760                   # SITL TCP portu
fla live COM5 --baud 57600                    # telemetri telsizi (Linux: /dev/ttyUSB0)
fla live udpin:0.0.0.0:14550 --record u.tlog  # akışı .tlog olarak kaydet (sonra: fla tlog u.tlog)
fla live ucus.tlog                            # kayıtlı akışı aynı kurallarla yeniden oynat
fla live udpin:0.0.0.0:14550 --json           # her uyarı bir JSON satırı (başka programlara aktarmak için)
```

Telsiz tek bir programa bağlanabilir. Mission Planner/QGC açıkken onların MAVLink yönlendirme (forwarding)
özelliğiyle bir UDP portuna kopya gönderin ve `fla live` ile o portu dinleyin.

| Uyarı | Koşul |
|---|---|
| `LIVE_VIB_HIGH` / `LIVE_VIB_CRITICAL` | Arm'lıyken 3 sn titreşim medyanı uyarı / kritik eşiğin üstünde (PX4 ölçeği ayrı) |
| `LIVE_VIB_CLIPPING` | İvmeölçer clipping sayacı arttı |
| `LIVE_BAT_LOW` / `LIVE_BAT_CRITICAL` | 2 sn hücre voltajı medyanı < 3.5 V / < 3.3 V |
| `LIVE_GPS_BAD` | 2 sn boyunca fix < 3D veya < 6 uydu |
| `LIVE_EKF` / `LIVE_EKF_ELEVATED` | EKF varyans oranı > 1 / > 0.8 |
| `LIVE_ESC_TEMP_n`, `LIVE_ESC_DROPOUT` | ESC sıcaklığı yüksek; bir motor dururken diğerleri dönüyor |
| `LIVE_MOT_SATURATION` | Son 10 sn'nin %20'sinden fazlasında motor çıkışı maksimuma yakın |
| `LIVE_ATT_TILT` | Eğim > 70° |
| `LIVE_VCC` | Uçuş kontrolcüsü beslemesi 4.8–5.3 V dışında |
| `LIVE_LINK_LOST` | 3 sn heartbeat yok (arm'lıyken kritik) |
| `LIVE_UNSIGNED` | Paketler imzasız |
| `LIVE_STATUSTEXT` | Aracın hata/kritik seviyeli mesajları |

Aynı uyarı 30 sn içinde tekrarlanmaz. Kritik uyarı olduysa komut 2 çıkış koduyla biter.

## Telemetri bağlantısı denetimi (.tlog)

```bash
fla tlog ucus.tlog              # imzalama, MAVLink1, komut kaynakları, bilinmeyen GCS
fla tlog ucus.tlog --commands   # araca gönderilen tüm komutlar (zaman, kaynak, imza)
fla tlog ucus.tlog --json       # makine okunur çıktı
```

`.tlog` dosyaları Mission Planner'da `Belgeler/Mission Planner/logs`, QGroundControl'de
`Belgeler/QGroundControl/Telemetry` klasöründedir.

## ML

```bash
fla analyze ucus.bin --ml                         # hazır model (gerçek PX4 + sentetik normal uçuşlarla eğitilmiş)
fla ml train normal_ucuslarim/ --model iforest    # kendi aracınızın NORMAL uçuşlarıyla eğitin (önerilir)
fla ml evaluate --seeds 3 -o degerlendirme.json   # kural / ML / hibrit karşılaştırması
```

Model tipleri: `iforest` (varsayılan, hızlı), `ocsvm`, `autoencoder`, `lstm` (PyTorch kuruluysa).

Model seçim sırası: `--model-path` ile verilen dosya → `fla ml train` ile eğittiğiniz model → paketteki normal
uçuş verisiyle (gerçek PX4 + sentetik) eğitilen hazır model → (veri yoksa) sentetik uçuşlarla eğitilen model.

### Gerçek loglarla doğrulama

PX4 Flight Review'daki herkese açık, etiketli loglarla kural motorunu ve ML'i kendiniz ölçebilirsiniz:

```bash
python scripts/fetch_px4_logs.py --out real_logs/px4          # 60 log (~530 MB): normal / titreşim / sensör / çarpma
python scripts/real_log_benchmark.py real_logs/px4            # sağlık skoru ve ML için AUC, yanlış alarm oranı
python scripts/build_default_model.py real_logs/px4           # paketteki hazır model verisini yeniden üret
```

Loglar onları yükleyen kişilere aittir. Yerel doğrulama için kullanın, depoya eklemeyin
(`real_logs/` klasörü `.gitignore` içindedir).

## Örnek veri ve veri seti

```bash
fla scenarios                      # 25 senaryo ve beklenen bulgular
fla demo demo_logs/ --px4 --swarm  # örnek loglar (+ PX4 + sürü) ve analiz
fla dataset veri/ --seeds 5 --px4  # etiketli veri seti: loglar + labels.json (arıza zaman aralıkları)
```

## Eşikleri ayarlama

```bash
fla config init benim.yaml          # varsayılanları kopyala
# benim.yaml'ı düzenleyin; yalnızca değiştirdiğiniz anahtarları bırakmanız yeterli
fla analyze ucus.bin -c benim.yaml
fla config show battery -p liion    # geçerli değerleri gör
```

## Python API

```python
from fla import analyze_file, load_log

result = analyze_file("ucus.bin")
print(result.score, result.score_label)
for f in result.findings:
    print(f.severity.label_tr, f.code, f.title, f.t_start)

log = load_log("ucus.bin")      # FlightLog: log.vibration, log.battery, log.gps ... (pandas DataFrame)
print(log.vibration.describe())
```

## REST API

```bash
fla api        # http://127.0.0.1:8000/docs
curl -F "file=@ucus.bin" "http://127.0.0.1:8000/analyze?ml=false"
curl -F "file=@ucus.bin" "http://127.0.0.1:8000/report?format=pdf" -o rapor.pdf
curl -F "file=@ucus.tlog" "http://127.0.0.1:8000/tlog"          # telemetri güvenlik denetimi
```

Web arayüzüne (`fla web`) `.tlog` yüklerseniz aynı denetim bir sayfada gösterilir.
