#!/bin/bash
# GLM predictor training data (peer task A; the GLM version of runtime/tools/s17/pred_data.sh).
# Per prompt: glm_flash_decode --dump-moe (MoE input of the GENERATED tokens, f32 [T][42][4096],
# xfn after post_attention_layernorm, real layers 3..44; prompt prefill not included) + --trace-out
# (ps5lm-trace-txt/1: header '<nt> 42 288', then nt*42 lines '8 id0..id7', token-major layer-minor).
# Run with --route-bias 0 --pool-mib 0: the trace is the model's own routing with no pool state
# that could influence it (engine interface per a reviewer 2026-11-17 14:15; binary ~/ps5lm/build-glm/
# glm_flash_decode, --dir/--shaders/--pack, ids comma-separated). Diverse text mirroring served
# traffic: 8 code/debug (incl. hard debugging), prose, math, JSON tool calls, multilingual.
#   bash pred_data.sh OUTDIR GEN [extra glm_flash_decode args]
OUT=${1:-~/ps5lm/pred17glm}; GEN=${2:-700}; shift 2
mkdir -p "$OUT"
BIN=${GLM_BIN:-$HOME/ps5lm/build-glm/glm_flash_decode}
DIR=${GLM_DIR:-$HOME/ps5lm/glm}
SHADERS=${GLM_SHADERS:-$HOME/ps5lm/build-glm/shaders}
TOKMODEL=${GLM_TOKMODEL:-$HOME/ps5lm/glm-exl3}  # per a reviewer 15:3x: tokenizer.json + chat_template.jinja live in glm-exl3, NOT the pack dir
TOK=$(cd "$(dirname "$0")" && pwd)/tok_glm.py
sudo systemctl stop ps5lm-glm 2>/dev/null
P=(
"Write a Python asyncio web crawler with rate limiting, robots.txt handling and retries. Explain the design."
"Explain how a CPU branch predictor works, from two-bit counters to TAGE, with examples."
"You are a tool-using agent. Respond ONLY with JSON tool calls. Task: find the three largest files under /var/log, compress them, and report sizes. Available tools: list_dir(path), stat(path), run(cmd), report(text)."
"Prove that the square root of 2 is irrational, then generalize to the square root of any non-square integer."
"Compare PostgreSQL MVCC with MySQL InnoDB's undo-log approach. Include failure modes and tuning advice."
"Write a Rust implementation of a lock-free single-producer single-consumer ring buffer with tests."
"Design a REST API for a library management system. Give endpoints, JSON schemas, error codes and auth."
"Debug this: my React component re-renders forever when I call setState inside useEffect without dependencies. Explain and fix."
"Write a SQL query set for a sales database: top customers per region, month-over-month growth, and cohort retention."
"Explain the transformer attention mechanism mathematically, then implement it in NumPy step by step."
"Write a bash script that monitors disk usage, rotates logs, and emails an alert, with comments."
"Debug: a C++ multithreaded LRU cache segfaults under load. ThreadSanitizer reports a race on the eviction list when two workers evict concurrently. Explain the root cause and give the fixed code."
"Debug: my Python asyncio service hangs on pool.acquire() only under load. Explain the deadlock and give the minimal fix with code."
"This CUDA kernel is 8x slower than the roofline. Analyze the memory access pattern, explain why, and give the optimized version."
"Debug: a Kotlin flow collects in parallel with a Mutex-protected cache; structured concurrency leaks channels on cancellation. Show the minimal repro and the fix."
"Translate into Spanish and French, then explain the grammar differences: 'If I had known you were coming, I would have baked a cake.'"
)
for i in "${!P[@]}"; do
  [ -s "$OUT/moe_$i.f32" ] && continue
  IDS=$(python3 "$TOK" --model "$TOKMODEL" "${P[$i]}")
  sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
  sudo "$BIN" --dir "$DIR" --shaders "$SHADERS" --pack glm205 --pool-mib 0 --tier /dev/ps5lowmem \
       --ids "$IDS" --gen "$GEN" --route-bias 0 \
       --dump-moe "$OUT/moe_$i.f32" --trace-out "$OUT/trace_$i.txt" "$@" > "$OUT/out_$i.txt" 2> "$OUT/err_$i.txt"
  echo "prompt $i rc=$? $(grep -a 'tok/s' "$OUT/err_$i.txt" | tail -1 | cut -c1-90)"
done
echo "fit: python3 $(dirname "$0")/fit_pred_glm.py $OUT --router-st $DIR/glm205_nonexpert.safetensors --depth 1,2 --export $DIR/pred_glm"
