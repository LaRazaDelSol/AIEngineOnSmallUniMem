#!/bin/bash
# One-command setup for the three dashboard models. Run ON THE CONSOLE (as the steam user) from a checkout at ~/ps5lm/src.
#
#   bash scripts/setup.sh doctor                 # check kernel, boot parameters, tools, disk, memory (read-only)
#   bash scripts/setup.sh all   qwen4            # doctor -> build -> fetch+pack -> serve   (also: qwen38, glm)
#   bash scripts/setup.sh build|fetch|serve MODEL   # the individual steps; every step skips what is already done
#   bash scripts/setup.sh status
#
# Models:  qwen4  Qwen4-35B-A3B, 2.65 bpw, fully GPU-resident (~32 GiB download, ~49 GiB after packing)  [recommended]
#          qwen38 Qwen3.8-Flash-Next 125B, 3.18 bpw, streamed from the SSD (long: the n-gram table is 102 GB)
#          glm    GLM-5.3-Flash 321B, public EXL3 release repacked as "glm205" (~93 GB download + ~75 GB pack)
#
# Safety: never builds while an engine runs; never touches USB drives; refuses to download without disk headroom.
# The one step this script cannot do for you is the kernel/boot setup (README "Setup" 1): `doctor` tells you what is missing.
set -uo pipefail

R=${PS5LM_ROOT:-$HOME/ps5lm}
SRC=$(cd "$(dirname "$0")/.." && pwd)
CMD=${1:-help}; MODEL=${2:-}
say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok()   { printf '  ok    %s\n' "$*"; }
warn() { printf '  WARN  %s\n' "$*"; }
die()  { printf '  FAIL  %s\n' "$*" >&2; exit 1; }

need_model() { case "$MODEL" in qwen4|qwen38|glm) ;; *) die "usage: setup.sh $CMD qwen4|qwen38|glm";; esac; }
engine_running() { pgrep -f '(^|/)((glm|qwen4)_)?(flash_)?decode( |$)|(glm|qwen4|ps5lm)_server\.py' >/dev/null; }
free_gib() { df -P --block-size=1G "$R" 2>/dev/null | awk 'NR==2{print $4}'; }
need_disk() { local have; have=$(free_gib); [ "${have:-0}" -ge "$1" ] || die "need $1 GiB free under $R, have ${have:-0}. Free space (never on USB drives) and rerun."; ok "disk: ${have} GiB free (need $1)"; }

doctor() {
  say "layout"
  [ "$SRC" = "$R/src" ] && ok "sources at $SRC" || warn "sources are at $SRC but the scripts expect $R/src: ln -s $SRC $R/src (after mkdir -p $R)"
  [ "$(id -un)" = steam ] && ok "user steam" || warn "running as $(id -un); the service scripts assume steam and /home/steam"
  say "kernel and boot parameters"
  bash "$SRC/scripts/console/kconfig-check.sh" 2>&1 | sed 's/^/  /' | tail -15
  CL=$(cat /proc/cmdline)
  for p in kho=off udmabuf.size_limit_mb=16384 ttm.pages_limit=4194304 amdgpu.gttsize=14336 swiotlb=4096 init_on_alloc=0 ps5lm.ai=1; do
    case " $CL " in *" $p "*) ok "$p";; *) warn "$p missing: sudo bash ps5/appliance/ps5lm-min.sh install; sudo ps5lm-min cmdline; sudo ps5lm-min boot ai; then soft reboot (sudo systemctl reboot)";; esac
  done
  [ -e /dev/ps5lowmem ] && ok "/dev/ps5lowmem (second expert tier)" || warn "/dev/ps5lowmem missing: build and load scripts/console/s31 (see ps5/appliance/README.md); engines run without it, slower"
  say "tools"
  for t in cmake ninja glslc python3 pkg-config git curl; do command -v $t >/dev/null && ok $t || warn "$t missing (pacman -S base-devel cmake ninja shaderc ...; see README Requirements)"; done
  pkg-config --exists liburing && ok liburing || warn "liburing missing (pacman -S liburing)"
  pkg-config --exists vulkan && ok vulkan || warn "vulkan headers missing (pacman -S vulkan-headers vulkan-radeon)"
  command -v hf >/dev/null && ok "hf (huggingface-hub)" || warn "hf missing (pacman -S python-huggingface-hub)"
  say "memory and disk"
  awk '/MemTotal|MemAvailable/{printf "  %s %.1f GiB\n",$1,$2/1048576}' /proc/meminfo
  df -h "$HOME" | tail -1 | sed 's/^/  /'
  engine_running && warn "an engine is running: builds and downloads need it stopped (bash scripts/console/model_switch.sh status)"
  echo "  (the clock is not NTP-synced in AI mode; if builds misbehave: sudo date -s '<now>')"
}

build() {
  need_model
  engine_running && die "an engine is running; stop it first (it competes with the compiler for the same memory)"
  mkdir -p "$R"; [ -e "$R/src" ] || ln -s "$SRC" "$R/src"
  case $MODEL in
    qwen38) cmake -S "$SRC/runtime" -B "$R/build14" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPS5LM_BUILD_BENCH=OFF && \
            cmake --build "$R/build14" --target flash_decode ps5lm_shaders pack_convert ;;
    qwen4)  cmake -S "$SRC/runtime-qwen4" -B "$R/build-qwen4" -G Ninja -DCMAKE_BUILD_TYPE=Release && \
            cmake --build "$R/build-qwen4" --target qwen4_flash_decode qwen4_shaders ;;
    glm)    cmake -S "$SRC/runtime-glm" -B "$R/build-glm" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPS5LM_HIP=OFF && \
            cmake --build "$R/build-glm" --target glm_flash_decode ps5lm_shaders ;;
  esac || die "build failed (see the compiler output above)"
  ok "built $MODEL"
}

fetch() {
  need_model
  engine_running && die "an engine is running; heavy downloads next to a live engine have OOM'd the console: stop it first"
  mkdir -p "$R"
  case $MODEL in
    qwen4)
      [ -f "$R/qwen4/qwen4_265.pack" ] && { ok "qwen4 pack already present"; return; }
      need_disk 85
      bash "$SRC/scripts/console/qwen4_dl.sh" 2.65bpw_h4_ng8 "$R/qwen4-exl3-265" || die "download failed (rerun: it resumes)"
      python3 "$SRC/runtime-qwen4/tools/pack_qwen4.py" "$R/qwen4-exl3-265" "$R/qwen4" qwen4_265 || die "packing failed"
      # tokenizer/config for the server
      hf download Qwen/Qwen4-35B-A3B tokenizer.json tokenizer_config.json chat_template.jinja config.json --local-dir "$R/qwen4" || warn "tokenizer files not fetched; the server needs them in $R/qwen4"
      ;;
    qwen38)
      [ -f "$R/model/experts_exl3.pack" ] && [ -f "$R/model/ngram_bf16.bin" ] && { ok "qwen38 files already present"; return; }
      need_disk 330   # the converter writes ~110 GB of scalar packs next to the 102 GB n-gram table before you delete them
      M="$R/model"; mkdir -p "$M"; T="$SRC/runtime/tools"
      hf download Qwen/Qwen3.8-Flash-Next tokenizer.json tokenizer_config.json chat_template.jinja config.json --local-dir "$M" || die "tokenizer download failed"
      python3 "$T/convert_hf.py" --out "$M" --bin "$R/build14/pack_convert" || die "convert_hf failed (resumable: rerun)"
      rm -f "$M/experts_q4.pack" "$M/experts_q2.pack"      # scalar packs: only --bits 4/2 use them
      hf download turboderp/Qwen3.8-Flash-Next-exl3 --revision 3.18bpw_h6_ng8 --local-dir "$R/dl" || die "expert download failed"
      python3 "$T/s15/pack_exl3.py" "$R/dl" "$M" --delete-shards || die "pack_exl3 failed"
      python3 "$T/s15/pack_exl3_mtp.py" "$M" || die "MTP pack failed"
      ;;
    glm)
      [ -f "$R/glm/glm205.pack" ] && { ok "glm pack already present"; return; }
      need_disk 190
      hf download yamz-labs/GLM-5.3-Flash-EXL3-Yamz --local-dir "$R/glm-exl3" || die "download failed (rerun: it resumes)"
      mkdir -p "$R/glm"
      python3 "$SRC/runtime-glm/tools/glm/pack_glm.py" "$R/glm-exl3" "$R/glm" glm205 || die "packing failed (resumable: rerun)"
      ;;
  esac
  ok "model files for $MODEL ready"
}

serve() {
  need_model
  case $MODEL in qwen4) MODE=qwen4-resident;; qwen38) MODE=qwen-flash-next;; glm) MODE=glm;; esac
  [ "$MODEL" = glm ] && [ ! -f "$R/glm/glm2rl2.pack" ] && export GLM_PACK=glm205
  bash "$SRC/scripts/console/model_switch.sh" "$MODE" || die "could not start $MODE"
  printf '  waiting for the server'
  for _ in $(seq 180); do curl -s -m 2 http://127.0.0.1:8081/health >/dev/null 2>&1 && break; printf .; sleep 2; done; echo
  curl -s -m 5 http://127.0.0.1:8081/health | head -c 300; echo
  IP=$(hostname -I 2>/dev/null | awk '{print $1}')
  ok "dashboard: http://${IP:-<console-ip>}:8080   API: http://${IP:-<console-ip>}:8081 (OpenAI and Anthropic compatible)"
}

case $CMD in
  doctor) doctor ;;
  build) build ;;
  fetch) fetch ;;
  serve) serve ;;
  all) need_model; doctor; build; fetch; serve ;;
  status) bash "$SRC/scripts/console/model_switch.sh" status ;;
  *) sed -n 2,16p "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
