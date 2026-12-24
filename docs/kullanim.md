# Kullanım

## Tek log analizi

```bash
fla analyze ucus.bin
```

Terminalde sağlık skoru, bulgu tablosu ve önerilen adımlar görünür. Logun yanına `ucus_rapor.html` yazılır.

| Seçenek | Açıklama |
|---|---|
| `-o, --out YOL` | Rapor dosyası (tek log) veya klasörü. `.pdf` ile biten ad PDF de üretir (HTML yanına yazılır) |
| `--pdf` | PDF rapor da üret |
| `--json` | Sonucu JSON olarak stdout'a yaz (başka araçlara aktarmak için). Klasör veya birden fazla log verilirse liste, tek log verilirse tek nesne |
| `--no-report` | HTML üretme |
| `--open` | Raporu tarayıcıda aç |
| `--cdn` | Plotly'yi internetten yükle (HTML ~6.5 MB yerine ~1.3 MB, ama internet gerekir) |
| `-c, --config DOSYA` | Kendi eşik dosyanız |
| `-p, --profile AD` | Hazır profil: `small`, `large`, `liion` |
| `--ml` | ML anomali tespitini de çalıştır |
| `--llm [--model AD]` | Yerel LLM ile Türkçe özet |
| `--only MODÜL` / `--exclude MODÜL` | Yalnızca belirli modüller / modül atla (`fla analyzers` ile liste). Yanlış yazılan modül adı hatadır |
| `--hide-info` | Bilgi seviyesindeki bulguları terminalde gizle |
| `--fail-on warning/critical` | Güvenlik ve ML dahil herhangi bir bulgu bu seviyede veya üstündeyse çıkış kodu 2, okunamayan log varsa 1 (CI/otomasyon için) |
| `--no-cache` | Önbelleği atla |

### Toplu analiz

```bash
fla analyze loglar/ -o raporlar/          # klasördeki tüm .bin/.ulg/.log dosyaları
fla analyze loglar/ --json > sonuc.json   # tümü tek JSON dizisi
```

Okunamayan bir log diğerlerini durdurmaz; sonunda kaç logun okunamadığı yazılır. Aynı rapor adına düşen loglar
birbirinin üzerine yazılmaz: ada klasör adı (`a_ucus_rapor.html`, `b_ucus_rapor.html`), aynı klasördeyse uzantı
(`ucus_bin_rapor.html`, `ucus_ulg_rapor.html`) eklenir.

| Çıkış kodu | Anlamı |
|---|---|
| 0 | Analiz tamamlandı |
| 1 | Hiçbir log okunamadı, rapor yazılamadı, modül adı veya eşik dosyası hatalı ya da `--fail-on` verilmişken okunamayan log var |
| 2 | `--fail-on` seviyesinde bulgu var (ya da seçenek yanlış yazılmış) |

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

Yüklenen loglar sunucuda kalıcı olarak saklanmaz: geçici bir klasöre yazılır ve web sunucusu kapanınca silinir.
REST API ise yüklenen dosyayı yanıt verildikten hemen sonra siler.

## Öncesi / sonrası karşılaştırma

```bash
fla compare pid_once.bin pid_sonra.bin
fla compare pid_once.bin pid_sonra.bin --profile large   # iki uçuş da aynı eşiklerle değerlendirilir
```

Skor değişimi, giderilen ve yeni bulgular, 14 metrik (titreşim, takip hatası, motor farkı, hücre voltajı, tüketim, GPS, EKF...) ve parametre farkları gösterilir.

## Sürü analizi

```bash
fla swarm iha1.bin iha2.bin iha3.bin --min-sep 3 --out filo_raporu.html
fla swarm loglar/ --formation formasyon.json
fla swarm loglar/ --profile small -c benim.yaml   # profil ve kendi eşikleriniz burada da geçerli
```

Loglar GPS zamanıyla senkronize edilir. GPS yoksa ilk arm anına göre yaklaşık hizalanır. Formasyon dosyası örneği (ortalama merkeze göre kuzey/doğu ofsetleri, metre):

```json
{"offsets": {"iha1": [0, -10], "iha2": [0, 0], "iha3": [0, 10]}}
```

Araç, log dosyasının adıyla (`iha1`), sistem kimliğiyle (`1`) veya raporda görünen adla (`iha1 (#1)`) yazılabilir.
Hiçbir logla eşleşmeyen ad hatadır ve kullanılabilecek adlar listelenir.

## Canlı izleme (fla live)

Uçuş sırasında telemetri akışını izler ve log analizindeki kuralların canlı sürümleriyle anında uyarır.

```bash
fla live udpin:0.0.0.0:14550                  # MAVProxy, Mission Planner veya QGC'nin UDP çıkışı
fla live tcp:127.0.0.1:5760 --request-hz 4    # SITL'e doğrudan bağlantı
fla live COM5 --baud 57600 --request-hz 4     # telemetri telsizi (Linux: /dev/ttyUSB0)
fla live udpin:0.0.0.0:14550 --record u.tlog  # akışı .tlog olarak kaydet (sonra: fla tlog u.tlog)
fla live ucus.tlog                            # kayıtlı akışı aynı kurallarla yeniden oynat
fla live udpin:0.0.0.0:14550 --json           # her uyarı bir JSON satırı (başka programlara aktarmak için)
fla live udpin:0.0.0.0:14550 --cells 6        # hücre sayısını elle ver (araçtan öğrenilemiyorsa)
```

Telsiz tek bir programa bağlanabilir. Mission Planner/QGC açıkken onların MAVLink yönlendirme (forwarding)
özelliğiyle bir UDP portuna kopya gönderin ve `fla live` ile o portu dinleyin.

**Yalnızca dinler.** `fla live` araca kendiliğinden hiçbir paket göndermez. ArduPilot ise veriyi ancak bir yer istasyonu
isterse gönderir. Araca doğrudan bağlanıyorsanız ve başka bir yer istasyonu yoksa `--request-hz 4` ekleyin: araçtan
veriyi bu hızda ister (`REQUEST_DATA_STREAM`), başka komut göndermez. Yer istasyonunun yönlendirdiği akışta gerekmez.
ArduPlane istenen hızı parametrelerine (`SRn_*`, ArduPilot 4.7 ve sonrasında `MAVn_*`) kaydeder; bu, sonraki uçuşlarda da
geçerli kalır. PX4 veriyi
kendiliğinden gönderir; içerik ilgili bağlantının `MAV_n_MODE` ayarına bağlıdır.

Kopan TCP veya seri bağlantı kendiliğinden yeniden açılır.

| Uyarı | Koşul |
|---|---|
| `LIVE_NO_DATA` | Heartbeat geliyor ama 10 sn'dir uçuş verisi gelmiyor: kurallar çalışamaz. Yalnızca bir kısmı (titreşim, batarya, GPS ...) eksikse hangisi olduğu bir kez bilgi olarak yazılır |
| `LIVE_VIB_HIGH` / `LIVE_VIB_CRITICAL` | Arm'lıyken 3 sn titreşim medyanı uyarı / kritik eşiğin üstünde (PX4 ölçeği ayrı) |
| `LIVE_VIB_CLIPPING` | İvmeölçer clipping sayacı arttı |
| `LIVE_BAT_LOW` / `LIVE_BAT_CRITICAL` | 2 sn hücre voltajı medyanı < 3.5 V / < 3.3 V |
| `LIVE_BAT_CELLS_UNSURE` | Hücre sayısı araçtan öğrenilemedi ve voltaj iki pakete de uyuyor (uçuş ortasında bağlanınca 19.5 V, dolu 5S de boşalmış 6S de olabilir). `--cells` ile verin |
| `LIVE_BAT_INVALID` | Voltaj bir bataryadan gelemeyecek kadar düşük (hücre başı < 2.0 V, `cell_impossible_v`): giriş bağlı veya kalibre değil, batarya uyarıları üretilemez |
| `LIVE_GPS_BAD` | 2 sn boyunca fix < 3D veya < 6 uydu |
| `LIVE_EKF` / `LIVE_EKF_ELEVATED` | EKF varyans oranı > 1 / > 0.8 |
| `LIVE_ESC_TEMP_n`, `LIVE_ESC_DROPOUT` | ESC sıcaklığı yüksek; bir motor en az 0.3 sn dururken diğerleri dönüyor veya diğerleri döndükten 3 sn sonra (`motor_start_s`) hâlâ hiç dönmedi (ArduPilot `ESC_TELEMETRY`, PX4 `ESC_STATUS`/`ESC_INFO`) |
| `LIVE_MOT_SATURATION` | Son 10 sn'nin %20'sinden fazlasında motor çıkışı maksimuma yakın |
| `LIVE_ATT_TILT` | Eğim > 70° |
| `LIVE_VCC` | Uçuş kontrolcüsü beslemesi 4.8–5.5 V dışında (`vcc_min`, `vcc_max`) |
| `LIVE_LINK_LOST` / `LIVE_LINK_RESTORED` | 3 sn heartbeat yok (arm'lıyken kritik) / bağlantı geri geldi (bilgi) |
| `LIVE_ARMED` / `LIVE_DISARMED` | Araç arm / disarm edildi (bilgi) |
| `LIVE_UNSIGNED` | Paketler imzasız |
| `LIVE_STATUSTEXT` | Aracın hata/kritik seviyeli mesajları. Araç arm'lı değilken uyarı seviyesindedir |

Aynı uyarı 30 sn içinde tekrarlanmaz. Kritik uyarı olduysa komut 2 çıkış koduyla biter.

Motor zayıflığı, PID salınımı, rüzgâr sınırı ve GPS aldatma için canlı kural yoktur; bunları uçuştan sonra
`fla analyze` bulur.

Sınırlar log analiziyle aynı eşik dosyasından gelir (`-c benim.yaml`, `--profile`). Yalnızca canlı izlemeye ait olanlar
`live:` bölümündedir: bağlantı kaybı süresi (`heartbeat_timeout_s`), veri bekleme süresi (`no_data_timeout_s`), titreşim
penceresi (`vibration_window_s`) ve eğim sınırı (`tilt_critical_deg`).

## Telemetri bağlantısı denetimi (.tlog)

```bash
fla tlog ucus.tlog              # imzalama, MAVLink1, komut kaynakları, bilinmeyen GCS
fla tlog ucus.tlog --commands   # araca gönderilen tüm komutlar (zaman, kaynak, imza)
fla tlog ucus.tlog --json       # makine okunur çıktı
fla tlog ucus.tlog --config benim.yaml   # kendi eşikleriniz (security: bölümü)
```

`.tlog` dosyaları Mission Planner'da `Belgeler/Mission Planner/logs`, QGroundControl'de
`Belgeler/QGroundControl/Telemetry` klasöründedir.

## ML

```bash
fla analyze ucus.bin --ml                         # hazır model (gerçek PX4 + sentetik normal uçuşlarla eğitilmiş)
fla ml train normal_ucuslarim/ --model iforest    # kendi aracınızın NORMAL uçuşlarıyla eğitin (önerilir)
fla ml evaluate --seeds 3 -o degerlendirme.json   # kural / ML / hibrit karşılaştırması
```

Model tipleri: `iforest` (varsayılan, hızlı), `ocsvm`, `autoencoder`, `lstm` (PyTorch kuruluysa). `iforest` ve `ocsvm`
bir iki saniyede, `autoencoder` ve `lstm` paketteki veriyle yaklaşık bir dakikada eğitilir; sonuç önbelleğe alınır.

Kendi modelinizi en az 5, tercihen 10 ve üstü farklı uçuşla eğitin. Skorun ölçeği, eğitim dışında bırakılan uçuşlarla
belirlenir; az uçuşla bu ölçek kabadır. Öznitelikler değişen bir sürüme geçerseniz eski modeliniz kullanılmaz ve
yeniden eğitmeniz istenir.

Model seçim sırası: `--model-path` ile verilen dosya → `fla ml train` ile eğittiğiniz model → paketteki normal
uçuş verisiyle (gerçek PX4 + sentetik) eğitilen hazır model → (veri yoksa) sentetik uçuşlarla eğitilen model.

### Gerçek loglarla doğrulama

PX4 Flight Review'daki herkese açık, etiketli loglarla kural motorunu ve ML'i kendiniz ölçebilirsiniz:

```bash
python scripts/fetch_px4_logs.py --set dogrulama --out real_logs/dogrulama   # 59 log (~840 MB)
python scripts/fetch_px4_logs.py --set dogrulama2 --out real_logs/dogrulama2 # 60 log (~810 MB)
python scripts/real_log_benchmark.py real_logs/dogrulama       # sağlık skoru ve ML için AUC, yanlış alarm oranı
python scripts/fetch_px4_logs.py --set ayar --out real_logs/ayar             # 60 log (~670 MB)
python scripts/build_default_model.py real_logs/ayar           # paketteki hazır model verisini yeniden üret
```

Üç sabit log listesi vardır (`scripts/px4_log_sets.json`). Eşikler ve hazır model `ayar` setiyle hazırlandı;
`dogrulama` ve `dogrulama2` setlerindeki uçuşlar bunun için kullanılmadı. Değişikliği `ayar` setine bakarak yapın,
gerçekten işe yarayıp yaramadığını diğer ikisiyle ölçün. `--set rastgele --seed 7` Flight Review'dan yeni bir örnek
seçer.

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

Tanınmayan bölüm veya anahtar (yazım hatası) en yakın geçerli adla birlikte uyarı olarak gösterilir. Yanlış türde
değer (ör. `3,6` yerine `3.6`) hatadır. `FLA_CONFIG` ortam değişkeni aynı dosyayı her komutta kullanır; `fla web` ve
`fla api` de onu okur.

Uçuşta bilerek değiştirdiğiniz parametreler güvenlik bulgusu üretmesin istiyorsanız adlarını veya kalıplarını yazın:

```yaml
security:
  param_change_whitelist: ["ATC_RAT_*", "PSC_POSXY_P"]
```

## Yerel LLM ile özet ve soru

```bash
fla analyze ucus.bin --llm                                # Türkçe özet (Ollama)
fla ask ucus.bin "Bataryam neden erken bitti?"
FLA_LLM_URL=192.168.1.20:11434 fla ask ucus.bin "..."     # başka bir makinedeki sunucu; http:// yazmak şart değil
```

Sunucu yoksa ya da bir `FLA_LLM_*` ayarı hatalıysa neyin yanlış olduğu yazılır; `fla analyze` bu durumda da şablon
özetle tamamlanır. Kurulum ve ayarlar: [Kurulum](kurulum.md).

## Python API

```python
from fla import analyze_file, load_log

result = analyze_file("ucus.bin")
print(result.score, result.score_label)
for f in result.findings:
    print(f.severity.label_tr, f.code, f.title, f.t_start)

log = load_log("ucus.bin")  # FlightLog: log.vibration, log.battery, log.gps ... (pandas DataFrame)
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
