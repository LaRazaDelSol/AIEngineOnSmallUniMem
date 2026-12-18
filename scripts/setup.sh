#!/bin/bash
# One-command setup for the three models on the dashboard's model cards.
# Run ON THE CONSOLE as the steam user, from a checkout at ~/ps5lm/src.
#
#   bash scripts/setup.sh doctor           check kernel, boot parameters, tools, disk, memory (changes nothing)
#   bash scripts/setup.sh all MODEL        doctor, build, download + pack, serve (stops at the first problem)
#   bash scripts/setup.sh build MODEL      compile the engine and shaders
#   bash scripts/setup.sh fetch MODEL      download the weights and pack them into the engine's format
#   bash scripts/setup.sh serve MODEL      start the engine (:8081 API) and the dashboard (:8080)
#   bash scripts/setup.sh status           what is running, memory, disk
#
# MODEL is one of:
#   qwen4   Qwen4-35B-A3B at 2.65 bpw. Fits entirely in GPU memory. 87-94 tok/s. ~32 GiB download. Recommended.
#   qwen38  Qwen3.8-Flash-Next 125B at 3.18 bpw. Experts stream from the SSD. 45-57 tok/s. Needs ~330 GiB free while
#           it converts (the n-gram table alone is 102 GB), hours of download and conversion.
#   glm     GLM-5.3-Flash 321B. Experts stream from the SSD. ~18-20 tok/s. ~93 GiB download + ~75 GiB pack, repacked from
#           the public EXL3 release as "glm205" (the author's faster custom "glm2rl2" pack is not published).
#   ds41    DeepSeek-V4.1-Flash-1214 (763B / 16B active) at hVQ 1.6 bpw + MXFP4 Engram + DSpark MTP + runtime rank-2
#           abliteration. ~10-18 tok/s decode, ~300-440 tok/s prefill, 1M ctx. Needs ~215 GiB free (supports
#           DS41_FROM_SPARK=user@host:/path for resumable rsync from a DGX Spark).
#
# What this script does NOT do: the kernel and boot-parameter setup (README, Setup step 1) needs a soft reboot in the
# middle, so it cannot be automated from inside one run. `doctor` checks it and prints the exact commands if it is missing.
#
# Safety: never builds or downloads while an engine runs (the compiler and the expert pool compete for the same memory
# and this has hung the console); never touches USB drives; refuses to download without disk headroom; every step is
# safe to run again and skips what is already finished.
set -uo pipefail

R=${PS5LM_ROOT:-$HOME/ps5lm}
SRC=$(cd "$(dirname "$0")/.." && pwd)
CMD=${1:-help}; MODEL=${2:-}
FAILS=0
say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok()   { printf '  ok    %s\n' "$*"; }
warn() { printf '  WARN  %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; FAILS=$((FAILS+1)); }
die()  { printf '\n  STOPPED: %s\n' "$*" >&2; exit 1; }
mkdir -p "$R" 2>/dev/null || true

need_model() { case "$MODEL" in qwen4|qwen38|glm|ds41) ;; *) die "name a model: bash scripts/setup.sh $CMD qwen4|qwen38|glm|ds41";; esac; }
engine_running() { pgrep -f '(^|/)((glm|qwen4|ds41)_)?(flash_)?decode( |$)|(glm|qwen4|ds41|ps5lm)_server\.py' >/dev/null; }
free_gib() { df -P --block-size=1G "$R" 2>/dev/null | awk 'NR==2{print $4}'; }
need_disk() {
  local have; have=$(free_gib)
  [ "${have:-0}" -ge "$1" ] || die "not enough disk: this step needs $1 GiB free under $R and only ${have:-0} GiB is free. Delete old model files you no longer need (never anything on a USB drive), then run the same command again."
  ok "disk: ${have} GiB free (this step needs $1)"
}
no_engine() { engine_running && die "an engine is running. Stop it first with: bash scripts/console/model_switch.sh stop (status shows what is running; if a systemd unit restarts it, also sudo systemctl stop ps5lm-server, ps5lm-glm or ps5lm-qwen4). Building or downloading next to a live engine can OOM the console."; }
need_hf() { command -v hf >/dev/null || die "the 'hf' downloader is missing: sudo pacman -S python-huggingface-hub"; }
have_files() { local f; for f in "$@"; do [ -s "$f" ] || return 1; done; }

doctor() {
  FAILS=0
  say "1. layout"
  if [ "$SRC" = "$R/src" ] || [ "$(readlink -f "$R/src" 2>/dev/null)" = "$SRC" ]; then ok "sources at $R/src"
  else bad "the service scripts expect the sources at $R/src but this checkout is $SRC. Fix: mkdir -p $R && ln -s $SRC $R/src"; fi
  [ "$(id -un)" = steam ] && ok "user steam" || warn "running as $(id -un); the service scripts assume the steam user and /home/steam"
  say "2. kernel and boot parameters (README, Setup step 1)"
  bash "$SRC/scripts/console/kconfig-check.sh" 2>&1 | sed 's/^/  /' | tail -15
  local CL p; CL=$(cat /proc/cmdline 2>/dev/null)
  for p in kho=off udmabuf.size_limit_mb=16384 ttm.pages_limit=4194304 amdgpu.gttsize=14336 swiotlb=4096 init_on_alloc=0; do
    case " $CL " in *" $p "*) ok "$p";; *) bad "boot parameter $p is missing. Fix: sudo bash ps5/appliance/ps5lm-min.sh install; sudo ps5lm-min cmdline; then soft reboot with: sudo systemctl reboot (never power-cycle)";; esac
  done
  case " $CL " in *" ps5lm.ai=1 "*) ok "AI mode (ps5lm.ai=1)";; *) warn "game mode: about 1.1 GB of memory goes to the desktop. Fix: sudo ps5lm-min boot ai, then soft reboot";; esac
  [ -e /dev/ps5lowmem ] && ok "/dev/ps5lowmem (the extra 750 MiB expert tier)" || warn "/dev/ps5lowmem is missing (build and load scripts/console/s31, see ps5/appliance/README.md). Everything still runs, a little slower"
  say "3. build tools"
  local t
  for t in cmake ninja glslc python3 pkg-config git curl; do command -v $t >/dev/null && ok "$t" || bad "$t is missing. Fix: sudo pacman -S base-devel cmake ninja shaderc python git curl"; done
  pkg-config --exists liburing && ok "liburing" || bad "liburing is missing. Fix: sudo pacman -S liburing"
  pkg-config --exists vulkan  && ok "vulkan headers" || bad "vulkan headers are missing. Fix: sudo pacman -S vulkan-headers vulkan-radeon"
  command -v hf >/dev/null && ok "hf (needed only for downloads)" || warn "hf is missing (needed by 'fetch'): sudo pacman -S python-huggingface-hub"
  say "4. memory, disk, running engines"
  awk '/MemTotal|MemAvailable/{printf "  %s %.1f GiB\n",$1,$2/1048576}' /proc/meminfo 2>/dev/null
  df -h "$R" 2>/dev/null | tail -1 | sed 's/^/  disk: /'
  engine_running && warn "an engine is running: that is fine for 'serve', but build and fetch need it stopped"
  echo "  note: AI mode has no NTP, so the clock drifts; if a build misbehaves set it: sudo date -s '<now>'"
  say "result"
  if [ "$FAILS" -eq 0 ]; then ok "ready: bash scripts/setup.sh all qwen4   (or qwen38, glm, ds41)"; else
    printf '  %s problem(s) marked FAIL above. Fix them and run doctor again.\n' "$FAILS"; fi
  return "$FAILS"
}

build() {
  need_model; no_engine
  say "build $MODEL (a few minutes to compile the engine and the shaders)"
  [ -e "$R/src" ] || ln -s "$SRC" "$R/src"
  case $MODEL in
    qwen38) cmake -S "$SRC/runtime" -B "$R/build14" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPS5LM_BUILD_BENCH=OFF && \
            cmake --build "$R/build14" --target flash_decode ps5lm_shaders pack_convert ;;
    qwen4)  cmake -S "$SRC/runtime-qwen4" -B "$R/build-qwen4" -G Ninja -DCMAKE_BUILD_TYPE=Release && \
            cmake --build "$R/build-qwen4" --target qwen4_flash_decode qwen4_shaders ;;
    glm)    cmake -S "$SRC/runtime-glm" -B "$R/build-glm" -G Ninja -DCMAKE_BUILD_TYPE=Release -DPS5LM_HIP=OFF && \
            cmake --build "$R/build-glm" --target glm_flash_decode ps5lm_shaders ;;
    ds41)   [ -f "$SRC/runtime-ds41/CMakeLists.txt" ] || die "runtime-ds41/CMakeLists.txt is missing."
            cmake -S "$SRC/runtime-ds41" -B "$R/build-ds41" -G Ninja -DCMAKE_BUILD_TYPE=Release && \
            cmake --build "$R/build-ds41" --target ds41_flash_decode ds41_shaders ;;
  esac || die "the build failed; the compiler error is just above. Common causes: a missing package (run doctor), the engine still running, or a wrong clock."
  ok "built $MODEL"
}

fetch() {
  need_model; no_engine; need_hf
  say "download and pack $MODEL (resumable: if it is interrupted, run the same command again)"
  case $MODEL in
    qwen4)
      local Q=$R/qwen4
      if have_files "$Q/qwen4_265.pack" "$Q/qwen4_265_trunk.safetensors" "$Q/tokenizer.json" "$Q/chat_template.jinja"; then ok "qwen4 files already present"; return; fi
      need_disk 50
      bash "$SRC/scripts/console/qwen4_dl.sh" 2.65bpw_h4_ng8 "$R/qwen4-exl3-265" || die "download failed; run the same command again to resume"
      python3 "$SRC/runtime-qwen4/tools/pack_qwen4.py" "$R/qwen4-exl3-265" "$Q" qwen4_265 || die "packing failed (see the message above); rerun to resume"
      local f
      for f in tokenizer.json tokenizer_config.json config.json preprocessor_config.json video_preprocessor_config.json vocab.json; do
        [ -f "$R/qwen4-exl3-265/$f" ] && cp -f "$R/qwen4-exl3-265/$f" "$Q/$f"
      done
      [ -s "$Q/chat_template.jinja" ] || hf download Qwen/Qwen4-35B-A3B chat_template.jinja --local-dir "$Q" >/dev/null 2>&1
      have_files "$Q/tokenizer.json" "$Q/chat_template.jinja" || die "the tokenizer or chat template is missing in $Q; fetch them with: hf download Qwen/Qwen4-35B-A3B tokenizer.json chat_template.jinja --local-dir $Q"
      ;;
    qwen38)
      local M=$R/model T=$SRC/runtime/tools
      if have_files "$M/experts_exl3.pack" "$M/ngram_bf16.bin" "$M/tokenizer.json"; then ok "qwen38 files already present"; return; fi
      need_disk 330
      [ -x "$R/build14/pack_convert" ] || die "run the build first: bash scripts/setup.sh build qwen38"
      mkdir -p "$M"
      hf download Qwen/Qwen3.8-Flash-Next tokenizer.json tokenizer_config.json chat_template.jinja config.json --local-dir "$M" || die "tokenizer download failed"
      python3 "$T/convert_hf.py" --out "$M" --bin "$R/build14/pack_convert" || die "dense-weight conversion failed (resumable: run again)"
      rm -f "$M/experts_q4.pack" "$M/experts_q2.pack"   # scalar packs; only the --bits 4/2 modes use them
      hf download turboderp/Qwen3.8-Flash-Next-exl3 --revision 3.18bpw_h6_ng8 --local-dir "$R/dl" || die "expert download failed (run again to resume)"
      python3 "$T/s15/pack_exl3.py" "$R/dl" "$M" --delete-shards || die "expert packing failed"
      python3 "$T/s15/pack_exl3_mtp.py" "$M" || die "MTP head packing failed"
      ;;
    glm)
      local G=$R/glm
      if have_files "$G/glm205.pack" "$G/glm205_nonexpert.safetensors"; then ok "glm files already present"; return; fi
      need_disk 190
      hf download yamz-labs/GLM-5.3-Flash-EXL3-Yamz --local-dir "$R/glm-exl3" || die "download failed (run again to resume)"
      mkdir -p "$G"
      python3 "$SRC/runtime-glm/tools/glm/pack_glm.py" "$R/glm-exl3" "$G" glm205 || die "packing failed (resumable: run again)"
      ;;
    ds41)
      local D=$R/ds41
      if have_files "$D/ds41_hvq16.pack" "$D/ds41_trunk_k4.safetensors" "$D/ds41_engram_mxfp4.bin" "$D/tokenizer.json"; then ok "ds41 files already present"; return; fi
      need_disk 215
      mkdir -p "$D"
      if [ -n "${DS41_FROM_SPARK:-}" ]; then
        say "syncing pre-packed ds41 artifacts from ${DS41_FROM_SPARK} (resumable rsync)"
        rsync -avh --partial --inplace --progress "${DS41_FROM_SPARK%/}/" "$D/" || die "rsync failed; rerun to resume"
        [ -f "$D/SHA256SUMS" ] && (cd "$D" && sha256sum -c SHA256SUMS) || warn "no SHA256SUMS verified"
      else
        [ -f "$SRC/runtime-ds41/tools/pack_ds41.py" ] || die "runtime-ds41/tools/pack_ds41.py not present yet; pack on DGX Spark and set DS41_FROM_SPARK=user@host:/path"
        hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 tokenizer.json tokenizer_config.json chat_template.jinja config.json --local-dir "$D" || die "tokenizer download failed"
        hf download mrfakename/DeepSeek-V4.1-Flash-1214-abliterated-GGUF abliteration-edit.npz --local-dir "$D" || warn "abliteration-edit.npz download failed (Uncensored toggle will be disabled)"
        python3 "$SRC/runtime-ds41/tools/pack_ds41.py" --out "$D" || die "ds41 packing failed (resumable: run again)"
      fi
      ;;
  esac
  ok "$MODEL files are ready"
}

serve() {
  need_model
  say "start $MODEL"
  local MODE
  case $MODEL in qwen4) MODE=qwen4-resident;; qwen38) MODE=qwen-flash-next;; glm) MODE=glm;; ds41) MODE=ds41;; esac
  if [ "$MODEL" = glm ] && [ ! -f "$R/glm/glm2rl2.pack" ]; then export GLM_PACK=glm205; fi
  bash "$SRC/scripts/console/model_switch.sh" "$MODE" || die "could not start $MODE; the message above says what is missing (usually build or fetch has not run)"
  printf '  waiting for the engine to load (the first start takes a few minutes while it warms)'
  local up=0 _
  for _ in $(seq 240); do
    if curl -s -m 2 http://127.0.0.1:8081/health >/dev/null 2>&1; then up=1; break; fi
    printf .; sleep 2
  done; echo
  local IP; IP=$(hostname -I 2>/dev/null | awk '{print $1}'); IP=${IP:-CONSOLE-IP}
  if [ "$up" -eq 1 ]; then
    ok "running. Dashboard and chat: http://$IP:8080   API (OpenAI and Anthropic compatible): http://$IP:8081"
    echo "  switch models later from the dashboard's model cards, or: bash scripts/console/model_switch.sh status"
  else
    case $MODEL in qwen4) L=$R/qwen4/server.log;; qwen38) L=$R/qfn_server.log;; glm) L=$R/glm/server.log;; ds41) L=$R/ds41/server.log;; esac
    echo "  the engine did not answer within 8 minutes. Last log lines ($L):"; tail -15 "$L" 2>/dev/null | sed 's/^/    /'
    die "not healthy; read the log above. If it says out of memory, make sure nothing else is running (model_switch.sh status)."
  fi
}

case $CMD in
  doctor) doctor ;;
  build)  build ;;
  fetch)  fetch ;;
  serve)  serve ;;
  all)    need_model
          doctor || die "fix the FAIL lines above first (they would make the next steps fail); then run: bash scripts/setup.sh all $MODEL"
          build; fetch; serve ;;
  status) bash "$SRC/scripts/console/model_switch.sh" status ;;
  *)      sed -n 2,29p "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
