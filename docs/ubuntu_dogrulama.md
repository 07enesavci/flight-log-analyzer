# SITL ve Ollama ile doğrulama (Ubuntu)

Bu sayfa dört doğrulamayı adım adım anlatır: ArduPilot SITL ile gerçek otopilot logları, `fla live` ile canlı izleme,
yerel LLM (Ollama) ile Türkçe özet ve gerçek PX4 loglarıyla ölçüm. Ubuntu 22.04/24.04 veya WSL2 içindir.

## 0. Kurulum

```bash
git clone https://github.com/07enesavci/flight-log-analyzer.git
cd flight-log-analyzer
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[all,dev]"
pytest -q                     # tüm testler geçmeli
```

Ubuntu 22.04'ün Python sürümü 3.10'dur, `fla` ise 3.11 veya üstünü ister. Sanal ortamı
[uv](https://docs.astral.sh/uv/) ile kurun; gereken Python'u kendisi indirir:

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install -e ".[all,dev]"
```

## 1. SITL ile etiketli loglar

ArduPilot SITL kurulu değilse (bir kez, ~20 dk):

```bash
git clone --recurse-submodules https://github.com/ArduPilot/ardupilot.git ~/ardupilot
cd ~/ardupilot && Tools/environment_install/install-prereqs-ubuntu.sh -y && . ~/.profile
./waf configure --board sitl && ./waf copter
cd -
```

Senaryoları üretip analiz edin. Bir uçuş yaklaşık 2,5 dakika sürer:

```bash
scripts/generate_sitl_logs.sh sitl_logs                          # dokuz senaryonun hepsi, sırayla
fla analyze sitl_logs/ --json --no-report > sitl_sonuc.json      # her log için bulgular
```

Aynı anda uçurmak için her birine farklı `INSTANCE` verin (bağlantı noktası 5760 + 10 × `INSTANCE`):

```bash
i=0
for s in normal_hover vibration gps_loss gps_glitch motor_weak low_battery bad_pid strong_wind spoofing; do
  INSTANCE=$((i++)) scripts/generate_sitl_logs.sh sitl_logs "$s" &
done
wait
```

Betik 1 çıkış koduyla biterse en az bir senaryo uçmamış ya da arızası uygulanamamıştır; ekrandaki satır hangisi
olduğunu söyler. Arızası uygulanamayan uçuşun logu kaydedilmez.

ArduPilot 4.7.0-dev ile ölçülen sonuç:

| Senaryo | Çıkması gereken bulgu |
|---|---|
| `normal_hover` | Sağlık skoru 100 |
| `vibration` | `VIB_HIGH_*`, `VIB_CLIPPING` |
| `gps_loss` | `GPS_FIX_LOST`, `EVT_FAILSAFE` |
| `gps_glitch` | `GPS_JUMP`, `EKF_INNOVATION_HIGH` |
| `motor_weak` | `MOT_IMBALANCE` |
| `low_battery` | `BAT_LOW_CELL`, `EVT_FAILSAFE` |
| `bad_pid` | `ATT_OSCILLATION` |
| `strong_wind` | `ATT_WIND_LIMIT` |
| `spoofing` | `SEC_GPS_POS_VEL_DRIFT` |

Bunlara ek olarak her senaryoda `SEC_MODE_NO_RC` çıkar: betik aracı kumandayla değil telemetriyle yönetir. Arızası
uçuşta açılan senaryolarda (`gps_loss`, `gps_glitch`, `spoofing`) `SEC_PARAM_CHANGE_INFLIGHT` da beklenir. Ağır arızalar
yan bulgular da üretir: `vibration` uçuşunda EKF bozulur, araç düşebilir ve skor 0'a iner.

Tablodakilerden çıkmayan bir bulguyu not edin; eşik ayarı için en değerli veri budur.

Gerçek SITL loglarıyla ML'i de deneyin:

```bash
fla ml train sitl_logs/normal_hover*.bin --model iforest   # yalnızca NORMAL uçuşlar
fla analyze sitl_logs/vibration*.bin --ml
```

Tek uçuşla eğitilen model yalnızca denemedir; kendi aracınız için en az beş normal uçuş verin. Eğittiğiniz model hazır
modelin yerine geçer. Geri dönmek için `fla ml train`in yazdığı dosyayı silin.

## 2. Canlı izleme (fla live)

Bir terminalde SITL'i çalıştırın. `--out`, MAVProxy'nin veriyi ayrıca 14551 numaralı UDP bağlantı noktasına
göndermesini sağlar:

```bash
cd ~/ardupilot && Tools/autotest/sim_vehicle.py -v ArduCopter --console --map --out=udp:127.0.0.1:14551
```

İkinci terminalde:

```bash
fla live udpin:127.0.0.1:14551 --record canli.tlog
```

MAVProxy kullanmadan SITL'e doğrudan bağlanıyorsanız veriyi istemek gerekir:
`fla live tcp:127.0.0.1:5760 --request-hz 4`.

MAVProxy konsolunda aracı uçurup arıza enjekte edin ve `fla live` panelinde uyarıların çıktığını görün:

```text
mode guided
arm throttle
takeoff 20

param set SIM_BATT_VOLTAGE 10.2   # SITL varsayılanı 3S (12.6 V): 3.4 V/hücre → LIVE_BAT_LOW
param set SIM_BATT_VOLTAGE 12.6

param set SIM_GPS1_ENABLE 0       # → LIVE_GPS_BAD (ArduPilot 4.6 ve öncesi: SIM_GPS_DISABLE 1)
param set SIM_GPS1_ENABLE 1

param set SIM_VIB_MOT_MAX 350     # titreşimin frekansı; tek başına titreşim üretmez
param set SIM_ACC1_RND 20         # titreşimin genliği → 10–20 sn sonra LIVE_VIB_HIGH, ardından LIVE_EKF
param set SIM_ACC2_RND 20
```

Titreşimi en sona bırakın: EKF bozulduğu için araç konumunu kaybedebilir.

`fla live` kritik bir uyarı verdiyse 2, vermediyse 0 çıkış koduyla biter.

Ardından kaydı denetleyin: `fla tlog canli.tlog --commands`. İmzalama kapalı olduğu için `SEC_TLOG_UNSIGNED`
beklenir; MAVProxy'den gönderdiğiniz komutlar kaynak `255/190` ile listelenmelidir.

## 3. Yerel LLM (Ollama)

```bash
ollama pull qwen2.5:7b            # sohbet modeli
ollama pull bge-m3                # RAG için gömme modeli (isteğe bağlı)
fla analyze sitl_logs/vibration*.bin --llm
fla ask sitl_logs/vibration*.bin "Titreşimin nedeni ne olabilir, ne yapmalıyım?"
```

Kontrol listesi:

- Özet Türkçe olmalı ve bulgulardaki sayılarla çelişmemeli. Uydurma sayı varsa çıktının altında
  "doğrulanamayan sayılar" uyarısı görünür.
- `bge-m3` kuruluyken "akü" gibi eş anlamlı sorular da ilgili bilgi notunu bulmalı.

## 4. Gerçek PX4 loglarıyla ölçüm (isteğe bağlı)

Log listeleri `scripts/px4_log_sets.json` dosyasında sabittir. Eşikler ve hazır ML modeli `ayar` setiyle belirlendi.
`dogrulama` ve `dogrulama2` setleri ayarda kullanılmadı; aracın bilmediği uçuşlardaki başarısını onlar gösterir.

```bash
python scripts/fetch_px4_logs.py --set dogrulama --out real_logs/dogrulama      # 59 log, ~840 MB
python scripts/fetch_px4_logs.py --set dogrulama2 --out real_logs/dogrulama2    # 60 log, ~810 MB
python scripts/real_log_benchmark.py real_logs/dogrulama
python scripts/real_log_benchmark.py real_logs/dogrulama2
```

Ölçülen (Aralık 2026; parantez içi %95 güven aralığı):

| | `dogrulama` | `dogrulama2` |
|---|---|---|
| Normal / problemli uçuş | 30 / 24 | 30 / 27 |
| Normal uçuşlarda medyan sağlık skoru | 93 | 93 |
| Kural motoru, AUC | 0.81 (0.68–0.92) | 0.86 (0.76–0.94) |
| Hazır ML modeli (`iforest`), AUC | 0.87 (0.76–0.95) | 0.86 (0.74–0.95) |
| Hazır ML modeli (`autoencoder`), AUC | 0.87 (0.76–0.95) | 0.88 (0.79–0.96) |

`dogrulama` setindeki ilk ölçüm, ML puanlamasında geliştirme sırasında yapılan bir hatayı ortaya çıkardı. Düzeltme `ayar`
setine bakılarak seçildi; yine de bu set ML modelleri için artık tamamen bağımsız sayılmaz.

Setteki bir log Flight Review'dan silinmişse indirilemez; sonuç biraz değişebilir.

Sonuçları (özellikle beklenmeyen bulguları) bir issue olarak ya da `sitl_sonuc.json` dosyasıyla paylaşın.
