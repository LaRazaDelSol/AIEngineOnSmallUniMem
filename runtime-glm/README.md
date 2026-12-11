# runtime-glm — GLM-5.3-Flash engine on the Qwen flash engine

Fork of `runtime/` (Qwen3.8-Flash-Next, 53–58 tok/s served) specialized for GLM-5.3-Flash, per the owner
directive 2026-11-17 (an internal hand-off note (not published) §3): start from `flash_engine.hpp`, merge in
everything, fit GLM in, then iterate on the SSD- and GPU-latency walls. Port plan:
`docs/GLM53-FLASH-PORT-PLAN.md`. Model shape: `docs/GLM53-FLASH-ENGINE-SPEC.md`.

## tools/glm/

| tool | what |
|---|---|
| `ref_glm.py` | CPU reference forward (layer-major, streams HF shards) — the exact-routing anchor (`h_b0.f16`, `q_b0.f16`) |
| `pack_glm.py` | per-expert-allocated EXL3 packer (M3 own pack): `<prefix>.pack` + `.txt` geometry + `_nonexpert.safetensors` |
| `kl_glm.py` | KL / top-1 quality instrument (teacher-forced vs a reference dump) |
| `fit_pred_glm.py` | trained cross-layer expert predictor, S17-style primal ridge + S15-style export: fits `pred_d{d}_l{S}.bf16` [288][4096] (S = real source layer) from engine `--dump-moe`/`--trace-out` data (pairs `moe_<X>.f32\|.bin` with `trace_<X>.txt`; `--moe`/`--trace` for named runs; `--test 0` = in-file token split); selection reproduces the pinned transformers modeling (sigmoid + e_score bias + top-8). `--self-test` runs on synthetic data. See `pred_data.sh` for the 16-prompt capture set (8 code/debug, prose, math, tool calls, multilingual). |
| `idx_check.py` | DSA indexer selection checker (adversarial A3): recomputes the modeling top-512-pools + tail from the engine's `--dump-idx` data and reports exact / tie-flip / true-mismatch per position (f32, modeling op order; exit 0 iff zero true mismatches). |
| `eb_mass.py` | B3 input (adversarial §2): per-layer share of routed mass inside the eb-top-8/16/32 sets (count; `--moe` = exact sigmoid weights) — the pin-width decision for the eb-static core. |
| `pred_data.sh` | capture runner for `fit_pred_glm.py` on the console (PIN the build/pack/tokenizer paths for your layout) |

Routing policy (first served default + the one gate): `docs/GLM53-ROUTING-POLICY.md`.
