# Qwen4-35B-A3B on the PS5

A second engine, `runtime-qwen4/`, forked from the flash engine for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
(40 layers: 30 gated-delta-net + 10 sparse GQA, 256 experts top-8 plus a shared expert, 4-stream mHC, PLE, 8-bit n-gram
embedding, one multi-step MTP layer, a 27-layer vision/video tower, 1,048,576-token native context). Weights come from
[`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) and are decoded by the same EXL3
trellis kernels as the 125B engine.

## Why it is a different engine

At 2.65 bpw the whole model except the n-gram table fits in the console's GDDR6 (12.6 GiB of 14.45 GiB visible to
Linux, plus the 752 MiB CPU-only tier for the embedding table). There is **no expert streaming during decode**: the
bottleneck moves from the 6.4 GB/s SSD to GDDR6, and multi-token MTP verification becomes a large win because the dense
weights are read once per pass. Only the n-gram table (19.4 GiB, a few KiB per token) stays on the SSD.

## Modes

| mode | pack | experts on GPU | role |
|---|---|---|---|
| `resident` | 2.65 bpw, K4 trunk | 100% | default: fastest |
| `hybrid` | 3.17 bpw | 83-90% + a 320 MiB CPU-tier second-level cache | more quality, slot pool + io_uring for the misses |

## Measured on the console (December 2026)

| | |
|---|---|
| decode, one agent (MTP, real coding at T=1.0, top-k 20) | 87-94 tok/s (98.95 greedy on the micro-benchmark) |
| decode, 4 agents batched | 126 tok/s aggregate (78 / 107 / 119 / 126 at B = 1 / 2 / 3 / 4) |
| prefill | 700-820 tok/s |
| context | 1,048,576 tokens logical; the KV window in RAM is 185k-280k tokens (4-bit KV), the rest is paged to the SSD |
| agents | 4 slots of 262,144 tokens each, shared paged KV with batched SSD spill |
| quality vs the BF16 reference (5-token probe) | KL 0.009, cosine 0.9974, top-1 match (K4 trunk) |
| hybrid mode | 46-71 tok/s depending on the pack and how many experts are resident |

## What is in `runtime-qwen4/`

- `src/qwen4_flash_decode.cpp`, `include/ps5lm/qwen4_flash.hpp`: the engine (static command buffers, GPU-side expert
  dedup, 4-slot recurrent-state ring, adaptive MTP gate, continuous batching for B = 1..4).
- `include/ps5lm/qwen4_kv_store.hpp`: the paged KV and session store (4-token block records, logical-to-physical block
  map, LRU-clock eviction, recurrent-state checkpoints so a rewound or edited conversation resumes from the nearest
  earlier point, crash-safe metadata).
- `shaders/`: GLSL compute kernels (EXL3 K2-K7 matvec and matrix-matrix, split-KV sparse attention with 16/8/4-bit KV,
  the indexer, GDN, router, vision transformer).
- `tools/qwen4_server.py`: OpenAI- and Anthropic-compatible server (tool calls, thinking, image and video input,
  per-slot prefix reuse, round-robin interleaved prefill, client-disconnect handling), `qwen4_dash.py` and `dash-rs/`:
  the dashboard, `pack_qwen4.py`, `ref_qwen4.py`, `check_logits.py`: packing and the reference check.

Build and run follow the main engine (`docs/ARCHITECTURE.md`); start the engine with `--mode resident` or `--mode hybrid`.
Run one engine process at a time: two together exhaust the 16 GiB.

## Setup (on the console, after the base setup in the README)

Prerequisites are those of the main engine (Linux on the console, kernel parameters, `ps5lowmem` tier, Vulkan/RADV,
`liburing`, `shaderc`). Layout assumed by the scripts: sources in `~/ps5lm/src`, model files in `~/ps5lm/qwen4`.

```bash
# 1. weights (resumable, low-RAM downloader; ~32 GiB for the 2.65 bpw branch)
bash scripts/console/qwen4_dl.sh 2.65bpw_h4_ng8 ~/ps5lm/qwen4-exl3-265

# 2. repack into the engine layout (experts in 4 KiB slots, trunk, embedding, vision, n-gram symlink)
python3 runtime-qwen4/tools/pack_qwen4.py ~/ps5lm/qwen4-exl3-265 ~/ps5lm/qwen4 qwen4_265

# 3. build (never while an engine is running: it can OOM the console)
cmake -S runtime-qwen4 -B ~/ps5lm/build-qwen4 -G Ninja --preset ps5   # or: -DCMAKE_BUILD_TYPE=Release
cmake --build ~/ps5lm/build-qwen4 --target qwen4_flash_decode qwen4_shaders

# 4. serve: engine on :8081 (OpenAI/Anthropic API), dashboard on :8080
bash scripts/console/model_switch.sh qwen4-resident
```

Notes:

- `qwen4-resident` uses the pack from step 2 (K6 trunk). The faster `qwen4-resident-k4` mode needs a trunk requantized
  to 4 bits (`qwen4_265k4_trunk.safetensors`), which is not published; without it use `qwen4-resident`. `qwen4-hybrid`
  needs the `3.17bpw_h4_ng8` branch downloaded and packed the same way.
- The GPU driver is Mesa RADV patched for this console; see `runtime-glm/mesa/` (`build-radv.sh` and the patch). The
  server's `--vk-icd` defaults to `~/ps5lm/mesa-ps5lm/radeon_icd.json`.
- `model_switch.sh` also starts the dashboard; it expects `runtime-qwen4/tools/qwen4_dash.py` (or the Rust build in
  `runtime-qwen4/tools/dash-rs/`). `glm` and the Qwen3.8 modes switch the same way.
- This setup was written from the scripts and the working console configuration. It has not been replayed on a fresh
  machine, so expect to adjust paths.
