#!/bin/bash
# Toggle the PS5 AI appliance between served models/modes safely (drains amdgpu TTM pool first).
# All modes launch the unified Strata dashboard (qwen4_dash_rs) on :8080 so model switching works everywhere.
# Usage:
#   bash scripts/console/model_switch.sh glm                # GLM-5.3-Flash (glm2rl2, served production config)  (GLM_PACK=glm205 for the public pack)
#   bash scripts/console/model_switch.sh qwen-flash-next    # Qwen3.8-Flash-Next 125B (EXL3 3.18bpw, S35 config)
#   bash scripts/console/model_switch.sh qwen4-resident     # Qwen4-35B-A3B 2.65bpw K6 trunk (100% GPU-resident + MTP)
#   bash scripts/console/model_switch.sh qwen4-resident-k4  # Qwen4-35B-A3B 2.65bpw K4 trunk (+346 MiB KV, faster decode)
#   bash scripts/console/model_switch.sh qwen4-hybrid       # Qwen4-35B-A3B 3.17bpw (resident + shared GDDR6 pool)
#   bash scripts/console/model_switch.sh qwen4-hybrid-k4    # Qwen4-35B-A3B 3.17bpw + K4 trunk (M4+M5)
#   bash scripts/console/model_switch.sh stop               # Stop everything and free the memory
#   bash scripts/console/model_switch.sh status             # Show active engine, port listeners, and free RAM/disk
set -euo pipefail

MODE="${1:-status}"

if [ "$MODE" != "status" ]; then
  exec 9>/tmp/ps5lm_switch.lock
  if ! flock -n 9; then
    echo "ERROR: another model switch is already in progress; refusing to race on GPU memory." >&2
    exit 1
  fi
fi

stop_all() {
  # Stop ps5lm_server.py first so it sends Q to flash_decode (saves residency & frees hugetlb slab cleanly)
  local qfn_srv
  qfn_srv=$(pgrep -f '^(/usr/bin/)?python3 [^ ]*tools/ps5lm_server\.py' || true)
  if [ -n "$qfn_srv" ]; then
    for p in $qfn_srv; do
      [ "$p" = "$$" ] && continue
      sudo kill -TERM "$p" 2>/dev/null || true
    done
    for _ in $(seq 15); do
      pgrep -f '^(sudo )?/[^ ]*/flash_decode( |$)' >/dev/null || break
      sleep 1
    done
  fi
  local pat='^(sudo )?/[^ ]*/((glm|qwen4)_)?(flash_)?decode( |$)'
  for p in $(pgrep -f "$pat" || true) \
           $(pgrep -f '^(/usr/bin/)?python3 [^ ]*tools/(glm|qwen4|ps5lm)_server\.py' || true) \
           $(pgrep -f '^(/usr/bin/)?python3 [^ ]*tools/(glm|qwen4|ps5lm)_dash\.py' || true) \
           $(pgrep -f '^/[^ ]*/(glm|qwen4)_dash_rs( |$)' || true); do
    [ "$p" = "$$" ] && continue
    sudo kill "$p" 2>/dev/null || true
  done
  for _ in $(seq 60); do
    pgrep -f "$pat" >/dev/null || break
    sleep 1
  done
  # Release any leftover hugetlb pages from flash_decode before draining TTM
  if [ -x /home/steam/ps5lm/src/scripts/console/preflight.sh ]; then
    bash /home/steam/ps5lm/src/scripts/console/preflight.sh --fix >/dev/null 2>&1 || true
  else
    sudo sysctl -w vm.nr_hugepages=0 >/dev/null 2>&1 || true
  fi
  # Drain amdgpu TTM page pool so MemAvailable reflects freed GTT pages
  for _ in $(seq 512); do
    v=$(sudo cat /sys/kernel/debug/ttm/page_pool_shrink 2>/dev/null | head -1 || true)
    case "$v" in ""|*": 0/"*|*"-2/"*) break;; esac
  done
}

start_unified_dash() {
  local model_dir="$1" engine_dir="$2" log_jsonl="$3" dash_log="$4" mtp_flag="${5:-0}"
  local extra=()
  [ "$mtp_flag" = "1" ] && extra=(--mtp 1)
  if [ -x /home/steam/ps5lm/bin/qwen4_dash_rs ]; then
    setsid -f /home/steam/ps5lm/bin/qwen4_dash_rs --listen-port 8080 --upstream http://127.0.0.1:8081 \
      --log "$log_jsonl" --model "$model_dir" --engine-dir "$engine_dir" "${extra[@]}" \
      >> "$dash_log" 2>&1 < /dev/null 9>&-
  else
    setsid -f python3 /home/steam/ps5lm/src/runtime-qwen4/tools/qwen4_dash.py --listen-port 8080 --upstream http://127.0.0.1:8081 \
      --log "$log_jsonl" --model "$model_dir" --engine-dir "$engine_dir" "${extra[@]}" \
      >> "$dash_log" 2>&1 < /dev/null 9>&-
  fi
}

case "$MODE" in
  status)
    echo "=== Active Processes ==="
    ps auxww | grep -E '((glm|qwen4|ps5lm)_(flash_decode|server|dash)|/flash_decode)' | grep -v grep || echo "(none)"
    echo "=== Memory ==="
    free -h
    echo "=== Disk ==="
    df -h /
    echo "=== Health (:8081) ==="
    curl -s -m 2 http://127.0.0.1:8081/metrics || echo "(not responding)"
    echo ""
    ;;

  stop)
    echo "Stopping every engine, server and dashboard..."
    stop_all
    echo "Stopped. If a systemd unit restarts it (ps5lm-server, ps5lm-glm, ps5lm-qwen4), also: sudo systemctl stop <unit>"
    ;;

  glm)
    echo "Switching to GLM-5.3-Flash (glm2rl2, unified Strata dash)..."
    stop_all
    G=/home/steam/ps5lm/glm
    cd /home/steam/ps5lm
    setsid -f python3 /home/steam/ps5lm/src/runtime-glm/tools/glm_server.py \
      --model /home/steam/ps5lm/glm-exl3 --pack-dir "$G" \
      --bin /home/steam/ps5lm/build-glm/glm_flash_decode \
      --shaders /home/steam/ps5lm/build-glm/shaders --port 8081 \
      --engine-args "--tier /dev/ps5lowmem --tier-min 0.5 --route-bias 0.4 --prefetch 6 --kv-store /home/steam/ps5lm/glm/sessions --kv-store-gb 16 --chunk 4096 --staged 1 --hcx2 --pk16 --pf-async --pool-true --vision /home/steam/ps5lm/glm-exl3" \
      --pack "${GLM_PACK:-glm2rl2}" \
      >> "$G/server.log" 2>&1 < /dev/null 9>&-
    sleep 2
    start_unified_dash /home/steam/ps5lm/glm-exl3 /home/steam/ps5lm/src/runtime-glm /home/steam/ps5lm/dash.jsonl "$G/dash.log" 0
    echo "Started glm on :8081 + unified dash on :8080 (log: $G/server.log)"
    ;;

  qwen4-resident|resident|qwen4-resident-k4|resident-k4)
    BIN="/home/steam/ps5lm/build-qwen4/qwen4_flash_decode"
    MODEL="/home/steam/ps5lm/qwen4"
    PACK="qwen4_265"
    TAG="2.65bpw_h4_ng8 (K6 trunk)"
    case "$MODE" in *k4) PACK="qwen4_265k4"; TAG="2.65bpw_h4_ng8 + K4 trunk (M5)";; esac
    [ -x "$BIN" ] || { echo "ERROR: $BIN not built yet. See docs/QWEN4-35B-PS5-PLAN.md (M1)." >&2; exit 1; }
    [ -f "$MODEL/${PACK}.pack" ] || { echo "ERROR: $MODEL/${PACK}.pack not packed yet." >&2; exit 1; }
    [ -f "$MODEL/${PACK}_trunk.safetensors" ] || { echo "ERROR: $MODEL/${PACK}_trunk.safetensors missing." >&2; exit 1; }
    echo "Switching to Qwen4-35B-A3B [resident mode, $TAG, M3: Q4 KV + sparse idx + 1M kv-store + GPU vision]..."
    stop_all
    sudo sysctl -w vm.nr_hugepages=0 >/dev/null 2>&1 || true
    mkdir -p /home/steam/ps5lm/qwen4/sessions
    setsid -f python3 /home/steam/ps5lm/src/runtime-qwen4/tools/qwen4_server.py \
      --model "$MODEL" --pack-dir "$MODEL" --pack "$PACK" --max-ctx 0 \
      --bin "$BIN" --shaders /home/steam/ps5lm/build-qwen4/shaders --port 8081 \
      --engine-args "--mode resident --mtp --mtp-k 3 --mtp-gate -1 --kv-bits 4 --kv-store /home/steam/ps5lm/qwen4/sessions --kv-store-gb 16 --vision auto" \
      >> /home/steam/ps5lm/qwen4/server.log 2>&1 < /dev/null 9>&-
    sleep 2
    start_unified_dash "$MODEL" /home/steam/ps5lm/src/runtime-qwen4 /home/steam/ps5lm/qwen4/dash.jsonl /home/steam/ps5lm/qwen4/dash.log 1
    echo "Started $MODE on :8081 + unified dash on :8080 (log: ~/ps5lm/qwen4/server.log)"
    ;;

  qwen4-hybrid|hybrid|qwen4-hybrid-k4|hybrid-k4)
    BIN="/home/steam/ps5lm/build-qwen4/qwen4_flash_decode"
    MODEL="/home/steam/ps5lm/qwen4"
    PACK="qwen4_317"
    TAG="3.17bpw_h4_ng8 (hybrid pool)"
    case "$MODE" in *k4) PACK="qwen4_317k4"; TAG="3.17bpw_h4_ng8 + K4 trunk (M4+M5)";; esac
    [ -x "$BIN" ] || { echo "ERROR: $BIN not built yet. See docs/QWEN4-35B-PS5-PLAN.md (M4)." >&2; exit 1; }
    [ -f "$MODEL/${PACK}.pack" ] || { echo "ERROR: $MODEL/${PACK}.pack not packed yet." >&2; exit 1; }
    [ -f "$MODEL/${PACK}_trunk.safetensors" ] || { echo "ERROR: $MODEL/${PACK}_trunk.safetensors missing." >&2; exit 1; }
    echo "Switching to Qwen4-35B-A3B [hybrid mode, $TAG, Q4 KV + sparse idx + 1M kv-store + GPU vision]..."
    stop_all
    sudo sysctl -w vm.nr_hugepages=0 >/dev/null 2>&1 || true
    mkdir -p /home/steam/ps5lm/qwen4/sessions
    setsid -f python3 /home/steam/ps5lm/src/runtime-qwen4/tools/qwen4_server.py \
      --model "$MODEL" --pack-dir "$MODEL" --pack "$PACK" --max-ctx 0 \
      --bin "$BIN" --shaders /home/steam/ps5lm/build-qwen4/shaders --port 8081 \
      --engine-args "--mode hybrid --kv-reserve-mb 550 --mtp --mtp-k 3 --mtp-gate -1 --kv-bits 4 --kv-store /home/steam/ps5lm/qwen4/sessions --kv-store-gb 16 --vision auto" \
      >> /home/steam/ps5lm/qwen4/server.log 2>&1 < /dev/null 9>&-
    sleep 2
    start_unified_dash "$MODEL" /home/steam/ps5lm/src/runtime-qwen4 /home/steam/ps5lm/qwen4/dash.jsonl /home/steam/ps5lm/qwen4/dash.log 1
    echo "Started $MODE on :8081 + unified dash on :8080 (log: ~/ps5lm/qwen4/server.log)"
    ;;

  qwen-flash-next|flash-next|qfn)
    BIN="/home/steam/ps5lm/build14/flash_decode"
    MODEL="/home/steam/ps5lm/model"
    [ -x "$BIN" ] || { echo "ERROR: $BIN missing." >&2; exit 1; }
    [ -f "$MODEL/experts_exl3.pack" ] || { echo "ERROR: $MODEL/experts_exl3.pack missing." >&2; exit 1; }
    [ -f "$MODEL/ngram_bf16.bin" ] || { echo "ERROR: $MODEL/ngram_bf16.bin missing." >&2; exit 1; }
    echo "Switching to Qwen3.8-Flash-Next 125B (EXL3 3.18bpw, S35 config, unified Strata dash)..."
    stop_all
    mkdir -p /home/steam/ps5lm/sessions
    setsid -f python3 /home/steam/ps5lm/src/runtime/tools/ps5lm_server.py \
      --model "$MODEL" --bin "$BIN" --shaders /home/steam/ps5lm/build14/shaders \
      --bits 3 --port 8081 --residency "$MODEL/residency_q3.txt" \
      --spec 3 --pld 4 --max-ctx 262144 --kv k4v4 --kv-base 8192 \
      --prefill-chunk 8192 --wide-slice 512 --route-mtp 1 --route-bias 1 \
      --prefetch-max 4 --route-pf --pool-reserve-mib 256 \
      --kv-store /home/steam/ps5lm/sessions --tier /dev/ps5lowmem \
      >> /home/steam/ps5lm/qfn_server.log 2>&1 < /dev/null 9>&-
    sleep 2
    start_unified_dash "$MODEL" /home/steam/ps5lm/src/runtime /home/steam/ps5lm/dash.jsonl /home/steam/ps5lm/qfn_dash.log 1
    echo "Started qwen-flash-next on :8081 + unified dash on :8080 (log: ~/ps5lm/qfn_server.log)"
    ;;

  *)
    echo "Usage: $0 {status|stop|glm|qwen-flash-next|qwen4-resident|qwen4-resident-k4|qwen4-hybrid|qwen4-hybrid-k4}" >&2
    exit 2
    ;;
esac
