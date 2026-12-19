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
# Ortam değişkenleri: ARDUPILOT_DIR (varsayılan ~/ardupilot), HOVER_S (varsayılan 40), PYTHON
#
# SITL yoksa aynı türde senaryoları dahili simülatörle üretmek için:  fla dataset <klasör>
set -euo pipefail

OUT="$(mkdir -p "${1:-sitl_logs}" && cd "${1:-sitl_logs}" && pwd)"; shift || true
ARDUPILOT="${ARDUPILOT_DIR:-$HOME/ardupilot}"
BIN="$ARDUPILOT/build/sitl/bin/arducopter"
DEFAULTS="$ARDUPILOT/Tools/autotest/default_params/copter.parm"
HOVER_S="${HOVER_S:-40}"
PY="${PYTHON:-python3}"
HERE="$(cd "$(dirname "$0")" && pwd)"

if [[ ! -x "$BIN" ]]; then
  echo "HATA: $BIN bulunamadı. ARDUPILOT_DIR'i ayarlayın ve './waf copter' ile derleyin." >&2
  echo "SITL olmadan sentetik veri için: fla dataset $OUT" >&2
  exit 1
fi

# senaryo → "ÖN_PARAM=değer ... @t:PARAM=değer" (plan Bölüm 10.2). @t: kalkıştan t sn sonra
declare -A SCEN=(
  [normal_hover]=""
  [vibration]="SIM_VIB_MOT_MAX=350 SIM_VIB_FREQ_X=120 SIM_VIB_FREQ_Y=120 SIM_VIB_FREQ_Z=120"
  [gps_loss]="@20:SIM_GPS_DISABLE=1"
  [gps_glitch]="@20:SIM_GPS_GLITCH_X=0.0005 @24:SIM_GPS_GLITCH_X=0"
  [motor_weak]="SIM_ENGINE_FAIL=0 SIM_ENGINE_MUL=0.8"
  [low_battery]="SIM_BATT_CAP_AH=0.6 BATT_LOW_VOLT=10.8 BATT_FS_LOW_ACT=1"
  [bad_pid]="ATC_RAT_RLL_P=0.45 ATC_RAT_PIT_P=0.45 ATC_RAT_RLL_D=0.015 ATC_RAT_PIT_D=0.015"
  [strong_wind]="SIM_WIND_SPD=12 SIM_WIND_TURB=4"
  [spoofing]="@15:SIM_GPS_GLITCH_X=0.00002 @20:SIM_GPS_GLITCH_X=0.00005 @25:SIM_GPS_GLITCH_X=0.0001"
)
NAMES=("$@"); [[ ${#NAMES[@]} -eq 0 ]] && NAMES=("${!SCEN[@]}")

for name in "${NAMES[@]}"; do
  if [[ ! -v "SCEN[$name]" ]]; then echo "Bilinmeyen senaryo: $name (seçenekler: ${!SCEN[*]})" >&2; continue; fi
  echo "==> $name"
  work="$(mktemp -d)"
  args=()
  for kv in ${SCEN[$name]}; do
    if [[ "$kv" == @* ]]; then args+=(--at "${kv#@}"); else args+=(--param "$kv"); fi
  done
  ( cd "$work" && exec "$BIN" --model + --speedup 1 --defaults "$DEFAULTS" -I0 >sitl.out 2>&1 ) &
  sitl=$!
  sleep 3
  if "$PY" "$HERE/sitl_flight.py" --connect tcp:127.0.0.1:5760 --hover "$HOVER_S" "${args[@]}"; then
    sleep 2
  else
    echo "    uçuş tamamlanamadı (log yine de kopyalanır)" >&2
  fi
  kill "$sitl" 2>/dev/null || true; wait "$sitl" 2>/dev/null || true
  log="$(ls -t "$work"/logs/*.BIN 2>/dev/null | head -1 || true)"
  if [[ -n "$log" ]]; then cp "$log" "$OUT/$name.bin"; echo "    $OUT/$name.bin"; else echo "    log bulunamadı" >&2; fi
  rm -rf "$work"
done
echo "Bitti. Analiz için: fla analyze $OUT"
