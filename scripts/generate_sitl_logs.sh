#!/usr/bin/env bash
# ArduPilot SITL ile etiketli test logları üretir (Ubuntu / WSL / macOS).
#
# Önkoşul (bir kez):
#   git clone --recurse-submodules https://github.com/ArduPilot/ardupilot.git ~/ardupilot
#   cd ~/ardupilot && Tools/environment_install/install-prereqs-ubuntu.sh -y && . ~/.profile
#   ./waf configure --board sitl && ./waf copter
#
# Kullanım:
#   scripts/generate_sitl_logs.sh [çıktı_klasörü] [senaryo...]
#   scripts/generate_sitl_logs.sh sitl_logs                    # tüm senaryolar
#   scripts/generate_sitl_logs.sh sitl_logs vibration gps_loss
#
# Ortam değişkenleri: ARDUPILOT_DIR (varsayılan ~/ardupilot), HOVER_S (varsayılan 40), PYTHON,
#   INSTANCE (varsayılan 0): SITL örnek numarası. Başka bir SITL açıkken veya senaryoları aynı anda
#   çalıştırırken her birine farklı numara verin (bağlantı noktası 5760 + 10 × INSTANCE).
#
# SITL yoksa aynı türde senaryoları dahili simülatörle üretmek için:  fla dataset <klasör>
# Çıkış kodu: 0 = tüm senaryolar uçtu, 1 = en az biri uçmadı, bilinmiyor ya da arızası uygulanamadı.
set -euo pipefail
if (( BASH_VERSINFO[0] < 4 )); then
  echo "HATA: bash 4 veya üstü gerekli (macOS: brew install bash)." >&2; exit 1
fi

OUT="$(mkdir -p "${1:-sitl_logs}" && cd "${1:-sitl_logs}" && pwd)"; shift || true
ARDUPILOT="${ARDUPILOT_DIR:-$HOME/ardupilot}"
BIN="$ARDUPILOT/build/sitl/bin/arducopter"
DEFAULTS="$ARDUPILOT/Tools/autotest/default_params/copter.parm"
HOVER_S="${HOVER_S:-40}"
INSTANCE="${INSTANCE:-0}"
PY="${PYTHON:-python3}"
HERE="$(cd "$(dirname "$0")" && pwd)"

if [[ ! -x "$BIN" ]]; then
  echo "HATA: $BIN bulunamadı. ARDUPILOT_DIR'i ayarlayın ve './waf copter' ile derleyin." >&2
  echo "SITL olmadan sentetik veri için: fla dataset $OUT" >&2
  exit 1
fi

# senaryo → "ÖN_PARAM=değer ... @t:PARAM=değer". @t: kalkıştan t sn sonra.
# @t1-t2:PARAM=ilk..son: değer bu süre boyunca yavaşça değişir (GPS aldatması konumu sürükler, sıçratmaz).
# "ESKİ_AD=değer|YENİ_AD=değer": ArduPilot 4.7'de GPS simülasyon parametrelerinin adı değişti.
# Titreşimin genliği SIM_ACC*_RND ile verilir; frekans parametreleri tek başına titreşim üretmez.
# SIM_ENGINE_FAIL 4.6'ya kadar motor sırası (1 = ikinci motor), 4.7'den beri bit maskesidir (1 = birinci motor).
declare -A SCEN=(
  [normal_hover]=""
  [vibration]="SIM_VIB_MOT_MAX=350 SIM_VIB_FREQ_X=120 SIM_VIB_FREQ_Y=120 SIM_VIB_FREQ_Z=120 SIM_ACC1_RND=20|SIM_ACC_RND=20 SIM_ACC2_RND=20|SIM_ACC_RND=20"
  [gps_loss]="@20:SIM_GPS_DISABLE=1|SIM_GPS1_ENABLE=0"
  [gps_glitch]="@20:SIM_GPS_GLITCH_X=0.0005|SIM_GPS1_GLTCH_X=0.0005 @24:SIM_GPS_GLITCH_X=0|SIM_GPS1_GLTCH_X=0"
  [motor_weak]="SIM_ENGINE_FAIL=1 SIM_ENGINE_MUL=0.8"
  [low_battery]="SIM_BATT_CAP_AH=0.6 BATT_LOW_VOLT=10.8 BATT_FS_LOW_ACT=1"
  [bad_pid]="ATC_RAT_RLL_P=0.45 ATC_RAT_PIT_P=0.45 ATC_RAT_RLL_D=0.015 ATC_RAT_PIT_D=0.015"
  [strong_wind]="SIM_WIND_SPD=18 SIM_WIND_TURB=8"
  [spoofing]="@10-40:SIM_GPS_GLITCH_X=0..0.0003|SIM_GPS1_GLTCH_X=0..0.0003"
)
NAMES=("$@"); [[ ${#NAMES[@]} -eq 0 ]] && NAMES=("${!SCEN[@]}")

sitl=""
trap '[[ -z "$sitl" ]] || kill "$sitl" 2>/dev/null || true' EXIT  # Ctrl+C'de SITL açık kalmasın
failed=0
for name in "${NAMES[@]}"; do
  if [[ ! -v "SCEN[$name]" ]]; then echo "Bilinmeyen senaryo: $name (seçenekler: ${!SCEN[*]})" >&2; failed=1; continue; fi
  echo "==> $name"
  work="$(mktemp -d)"
  args=()
  for kv in ${SCEN[$name]}; do
    if [[ "$kv" == @* ]]; then args+=(--at "${kv#@}"); else args+=(--param "$kv"); fi
  done
  ( cd "$work" && exec "$BIN" --model + --speedup 1 --defaults "$DEFAULTS" "-I$INSTANCE" >sitl.out 2>&1 ) &
  sitl=$!
  sleep 3
  rc=0
  "$PY" "$HERE/sitl_flight.py" --connect "tcp:127.0.0.1:$((5760 + 10 * INSTANCE))" --hover "$HOVER_S" "${args[@]}" || rc=$?
  if [[ $rc -eq 0 ]]; then sleep 2; else failed=1; fi
  kill "$sitl" 2>/dev/null || true; wait "$sitl" 2>/dev/null || true; sitl=""
  if [[ $rc -eq 2 ]]; then  # arıza uygulanmadı: senaryo adıyla kaydedilen log yanlış etiketli olurdu
    echo "    arıza uygulanamadı, log kaydedilmedi" >&2; rm -rf "$work"; continue
  elif [[ $rc -ne 0 ]]; then
    echo "    uçuş tamamlanamadı (log yine de kopyalanır)" >&2
  fi
  log="$(ls -t "$work"/logs/*.BIN 2>/dev/null | head -1 || true)"
  if [[ -n "$log" ]]; then cp "$log" "$OUT/$name.bin"; echo "    $OUT/$name.bin"; else echo "    log bulunamadı" >&2; fi
  rm -rf "$work"
done
echo "Bitti. Analiz için: fla analyze $OUT"
exit "$failed"
