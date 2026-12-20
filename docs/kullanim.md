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
```
