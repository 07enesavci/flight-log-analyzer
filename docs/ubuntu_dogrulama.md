# SITL ve Ollama ile doğrulama (Ubuntu)

Bu sayfa, Windows'ta yapılamayan üç doğrulamayı adım adım anlatır: ArduPilot SITL ile gerçek otopilot logları,
`fla live` ile canlı izleme ve yerel LLM (Ollama) ile Türkçe özet. Ubuntu 22.04/24.04 veya WSL2 içindir.

## 0. Kurulum

```bash
git clone https://github.com/07enesavci/flight-log-analyzer.git
cd flight-log-analyzer
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[all]"
pytest -q                     # tüm testler geçmeli
```

## 1. SITL ile etiketli loglar

ArduPilot SITL kurulu değilse (bir kez, ~20 dk):

```bash
git clone --recurse-submodules https://github.com/ArduPilot/ardupilot.git ~/ardupilot
cd ~/ardupilot && Tools/environment_install/install-prereqs-ubuntu.sh -y && . ~/.profile
./waf configure --board sitl && ./waf copter
cd -
```

Senaryoları üretip analiz edin:

```bash
scripts/generate_sitl_logs.sh sitl_logs                # tüm senaryolar (normal, titreşim, GPS kaybı ...)
fla analyze sitl_logs/ --json > sitl_sonuc.json        # her log için bulgular
```

Kontrol listesi:

- `normal_hover` logunda kritik bulgu **olmamalı**.
- Her arıza senaryosunda beklenen kod çıkmalı (`vibration` → `VIB_HIGH_*`, `gps_loss` → `GPS_FIX_LOST`,
  `low_battery` → `BAT_LOW_CELL` / `EVT_FAILSAFE` ...). Beklenenler: `fla scenarios`.
- Çıkmayan ya da fazladan çıkan bulguları not edin; eşik ayarı için en değerli veri budur.

Gerçek SITL loglarıyla ML'i de deneyin:

```bash
fla ml train sitl_logs/normal_hover*.bin --model iforest   # yalnızca NORMAL uçuşlar
fla analyze sitl_logs/vibration*.bin --ml
```

## 2. Canlı izleme (fla live)

Bir terminalde SITL'i çalıştırın (MAVProxy UDP çıkışı 14550'ye gönderir):

```bash
cd ~/ardupilot && Tools/autotest/sim_vehicle.py -v ArduCopter --console --map --out=udp:127.0.0.1:14551
```

İkinci terminalde:

```bash
fla live udpin:127.0.0.1:14551 --record canli.tlog
```

MAVProxy konsolunda aracı uçurup arıza enjekte edin ve `fla live` panelinde uyarıların çıktığını görün:

```text
mode guided
arm throttle
takeoff 20
param set SIM_VIB_MOT_MAX 400     # → LIVE_VIB_HIGH
param set SIM_GPS_DISABLE 1       # → LIVE_GPS_BAD
param set SIM_BATT_VOLTAGE 10.2   # SITL varsayılanı 3S (12.6 V): 3.4 V/hücre → LIVE_BAT_LOW
```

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

## 4. Gerçek PX4 loglarıyla tekrar (isteğe bağlı)

```bash
python scripts/fetch_px4_logs.py --out real_logs/px4      # ~530 MB
python scripts/real_log_benchmark.py real_logs/px4
```

Beklenen (Windows'ta ölçülen): normal uçuşlarda medyan sağlık skoru 93, ML AUC ≈ 0.90.

Sonuçları (özellikle beklenmeyen bulguları) bir issue olarak ya da `sitl_sonuc.json` dosyasıyla paylaşın.
