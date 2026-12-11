#!/bin/bash
# Boot (ps5lm-glm.service, AI mode only): bring GLM up in the LAST SERVED configuration. glm_restart.sh records every
# restart's binary + arguments in ~/ps5lm/glm/serve.args; this replays it, so whatever was tuned and served last (pack,
# engine flags, vision, ...) is what a reboot serves. Runs after ps5lm-min (console stripped to the engine),
# ps5lowmem (the reserved-GB tier + swap), ps5boost and ps5fan. Log: ~/ps5lm/glm/boot.log
G=/home/steam/ps5lm/glm
exec >> $G/boot.log 2>&1
echo "$(date) boot: $(grep -o 'ps5lm\.ai=1\|amdgpu\.ps5_cu_unlock=[0-9]' /proc/cmdline | tr '\n' ' ')"
if [ ! -s $G/serve.args ]; then echo "no $G/serve.args: nothing to start"; exit 0; fi
if pgrep -f '^python3 [^ ]*tools/glm_server\.py' > /dev/null; then echo "glm_server already running: left alone"; exit 0; fi
for i in $(seq 60); do [ -e /dev/ps5lowmem ] && break; sleep 1; done     # the engine's --tier device
eval "set -- $(cat $G/serve.args)"
echo "starting: $*"
bash /home/steam/glm_restart.sh "$@"
for i in $(seq 300); do curl -s -m 2 http://127.0.0.1:8081/health > /dev/null && break; sleep 2; done
echo "$(date) server: $(curl -s -m 5 http://127.0.0.1:8081/health)"
for i in $(seq 30); do curl -s -m 2 -o /dev/null http://127.0.0.1:8080/api/stats && break; sleep 1; done
echo "$(date) dash: $(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/api/stats)"
