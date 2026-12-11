#!/bin/bash
# Boot (ps5lm-qwen4.service, AI mode only): bring Qwen4-35B-A3B (qwen4-resident-k4) + unified Strata dash (:8080) up
# on every boot in AI mode. Runs after ps5lm-min, ps5lowmem, ps5boost, and ps5fan. Log: ~/ps5lm/qwen4/boot.log
Q=/home/steam/ps5lm/qwen4
mkdir -p "$Q"
exec >> "$Q/boot.log" 2>&1
echo "$(date) boot: $(grep -o 'ps5lm\.ai=1\|amdgpu\.ps5_cu_unlock=[0-9]' /proc/cmdline | tr '\n' ' ')"
if pgrep -f '^python3 [^ ]*tools/qwen4_server\.py' > /dev/null; then
  echo "qwen4_server already running: left alone"
  exit 0
fi
for i in $(seq 60); do [ -e /dev/ps5lowmem ] && break; sleep 1; done
bash /home/steam/ps5lm/src/scripts/console/model_switch.sh qwen4-resident-k4
for i in $(seq 300); do curl -s -m 2 http://127.0.0.1:8081/health > /dev/null && break; sleep 2; done
echo "$(date) server: $(curl -s -m 5 http://127.0.0.1:8081/health)"
for i in $(seq 30); do curl -s -m 2 -o /dev/null http://127.0.0.1:8080/api/stats && break; sleep 1; done
echo "$(date) dash: $(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/api/stats)"
