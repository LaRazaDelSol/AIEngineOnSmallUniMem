#!/bin/bash
# Low-RAM (~3 MiB RSS) resumable downloader for turboderp/Qwen4-35B-A3B-exl3 on PS5.
# Safe to run alongside a live GLM-5.3-Flash engine (unlike python huggingface_hub which OOMs at ~450 MiB).
# Usage: bash qwen4_dl.sh [2.65bpw_h4_ng8|3.17bpw_h4_ng8] [DEST_DIR]
set -euo pipefail

REV="${1:-2.65bpw_h4_ng8}"
DIR="${2:-/home/steam/ps5lm/qwen4-exl3-265}"
BASE="https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/resolve/${REV}"

mkdir -p "$DIR"
cd "$DIR"

FILES=(
  config.json
  configuration.json
  generation_config.json
  model.safetensors.index.json
  preprocessor_config.json
  processor_config.json
  quantization_config.json
  tokenizer.json
  tokenizer_config.json
  video_preprocessor_config.json
  vocab.json
  model-00001-of-00002.safetensors
  model-00002-of-00002.safetensors
  ngram_embedding.safetensors
)

for f in "${FILES[@]}"; do
  echo "[$(date '+%F %T')] fetching $f ..."
  curl -fL --retry 10 --retry-delay 5 --retry-connrefused -C - --no-progress-meter -o "$f" "${BASE}/${f}"
  ls -lh "$f"
done

echo "[$(date '+%F %T')] ALL DONE ($REV -> $DIR)"
touch "$DIR/.done"
