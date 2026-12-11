#!/bin/bash
# restart the GLM server + dash with the TTM page pool drained first (amdgpu keeps freed GTT pages in its pool, invisible
# to MemAvailable; ttm.page_pool_size on this cmdline lets it hold GBs, and the engine sizes its pool from MemAvailable).
#   bash ~/glm_restart.sh BIN [server args...]     log: ~/ps5lm/glm/restart.log
# 2026-11-20: every restart given a BIN records itself in ~/ps5lm/glm/serve.args; glm_boot.sh (ps5lm-glm.service) replays
# that at boot, so a reboot comes back in exactly the last served configuration.
NARGS=$#
BIN=${1:-/home/steam/ps5lm/build-glm/glm_decode}; shift
G=~/ps5lm/glm
LOG=$G/restart.log
# anchored on the process heads: a shell or script that only MENTIONS the binary path (ssh "bash -c ...", another
# glm_restart.sh) must never match, or restarts kill their own caller / each other
ENG='^(sudo )?/[^ ]*/glm_(flash_)?decode( |$)'
for p in $(pgrep -f "$ENG") $(pgrep -f '^python3 [^ ]*tools/glm_server\.py') $(pgrep -f '^python3 [^ ]*tools/glm_dash\.py') \
         $(pgrep -f '^/[^ ]*/glm_dash_rs( |$)'); do
  [ "$p" = "$$" ] && continue; sudo kill "$p" 2>/dev/null; done
for i in $(seq 60); do pgrep -f "$ENG" >/dev/null || break; sleep 1; done
echo "$(date) before: $(grep MemAvailable /proc/meminfo)" >> $LOG
n=0
for i in $(seq 8192); do
  v=$(sudo cat /sys/kernel/debug/ttm/page_pool_shrink 2>/dev/null | head -1)
  case "$v" in ""|*": 0/"*|*"-2/"*) break;; esac
  n=$((n+1))
done
echo "ttm shrink passes $n, after: $(grep MemAvailable /proc/meminfo)" >> $LOG
cd ~/ps5lm
nohup python3 ~/ps5lm/src/runtime-glm/tools/glm_server.py --model ~/ps5lm/glm-exl3 --pack-dir $G --bin "$BIN" --shaders ~/ps5lm/build-glm/shaders --port 8081 "$@" >> $G/server.log 2>&1 &
sleep 2
# the dash: glm_dash_rs (runtime-glm/tools/dash-rs, ~3 MB RSS) when installed, else glm_dash.py (~25 MB); same flags,
# same page, same dash.jsonl
DASH="python3 $HOME/ps5lm/src/runtime-glm/tools/glm_dash.py"
[ -x ~/ps5lm/bin/glm_dash_rs ] && DASH=$HOME/ps5lm/bin/glm_dash_rs
nohup $DASH --listen-port 8080 --upstream http://127.0.0.1:8081 --model ~/ps5lm/glm-exl3 --engine-dir ~/ps5lm/src/runtime-glm >> $G/dash.log 2>&1 &
echo "started $BIN $*" >> $LOG
[ $NARGS -gt 0 ] && printf '%q ' "$BIN" "$@" > $G/serve.args
