# GLM-5.3-Flash PS5 Engine — Comprehensive Audit, MFlashKV Analysis & Optimization Plan (2026-12-07)

## 1. Executive Summary

A full code, shader, log, and git-history audit of `runtime-glm/` and the live PS5 deployment (`glm2rl2` on `steam@ps5.local`) found **no intentional sabotage**, and confirmed that the core quantization and kernel work (`pk2rL` + 7.7x official-model calibration, `glm_attn_dq2`, `glm_hcx2`, `exl3_xmvb` K-split) is sound and oracle-verified.

However, the audit uncovered **seven concrete bugs / silent regressions / unfinished items** in the shipped engine and server, plus clear, ranked paths for **free speed**, **quality-costing speed**, and **selective adoption of MiniMax MFlashKV**.

---

## 2. Measured Decode Profile (`glmf_mtp58.log`, `--prof2`)

Served config (`scripts/console/model_switch.sh`): `glm2rl2`, `--route-bias 0.3`, `--prefetch 6`, `--tier /dev/ps5lowmem`, `--staged 1`, `--hcx2`, `--pk16`, `--pf-async`, `--pool-true`.

| Component | ms/tok | Share | Dispatches | Notes |
|---|---:|---:|---:|---|
| **`gate.spv` (exposed SSD wait)** | **23.52** | **43.7%** | 126 | ~30 misses x 6.33 MB (~192 MB/tok, ~32.5 ms SSD busy @ 5.9 GB/s) |
| `exl3_xmv_k2_pk2rl.spv` (experts) | 9.47 | 17.6% | 168 | 56.4 us each (2.12 GB read; BW floor 5.0 ms) |
| `exl3_xmv_k4` + `k4_ks` (trunk) | 11.01 | 20.4% | 45 + 204 | 4.52 GiB resident (BW floor 11.4 ms) |
| `ds_mv.spv` (small FP16 linears) | 2.82 | 5.2% | 309 | 9.1 us each |
| `exl3_xmv_k5.spv` (`lm_head`) | 1.12 | 2.1% | 1 | 1114.9 us |
| `glm_hcx2` + `glm_hc` (mHC) | 1.37 | 2.5% | 180 | |
| `ds_lin_in` + `ds_lin_out` + `ds_ops` | 1.38 | 2.6% | 719 | ~2 us each |
| `kda_step` + `gdn_conv` (34 KDA layers) | 0.95 | 1.8% | 68 | |
| **DSA Attention + Indexer (11 layers)** | **0.52** | **1.0%** | 66 | `glm_attn_dq2` 0.12 + `dqc` 0.29 + `idx_*` 0.09 |
| Other (`k3`, `combine`, `topk2`, `had`, `act`) | 1.70 | 3.1% | — | |
| **Total Pure GPU** | **30.34** | **56.3%** | **2,160** | + 1,779 barriers |
| **Total Wall / Token** | **53.86** | **100%** | — | **18.3–19.8 tok/s** |

**Critical constraint:** Decode is **exposed-SSD-wait bound** (`23.52 ms` in `gate.spv`). Pure-GPU savings alone are absorbed into `gate.spv` (as seen in window 53 when `pk2rL` cut GPU by `-2.4 ms` and `gate.spv` grew `24.4 -> 29.9 ms`). Real tok/s gains must reduce exposed SSD wait or amortize reads across >1 token.

---

## 3. Concrete Bugs & Silent Regressions Found

1. **`SlotCache::next_victims()` breaks `/dev/ps5lowmem` (752 MiB, 124 expert slots)** (`runtime-glm/include/ps5lm/slot_cache.hpp:255-272`):
   - `victim()` uses cycle-aware LFU (`skey_[s] - logd_[(ls + layers_ - cur_layer_ - 1) % layers_ + 1]`) and skips `guarded(s)`.
   - `next_victims()` (called by `ExpertStreamer::tier_admit()`) ignores `cyc_on_` and `guarded(s)`, sorting by raw `skey_`.
   - Worse, `demote()` sets unused wrong prefetches to `skey_ = -1e300`, and `--tier-min` defaults to `0` (unset in `model_switch.sh`). Thus `tier_admit()` pins and copies **dead wrong prefetches** into `/dev/ps5lowmem` using 4 CPU threads of shared GDDR6 bandwidth, while the real cycle-aware victims get evicted without being saved.
2. **252 unconditional `BOTTOM_OF_PIPE` GPU timestamp drains/token** (`runtime-glm/include/ps5lm/glm_flash.hpp:2800-2809`):
   - `GATE()` emits two `vkCmdWriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)` calls around all 126 gates/token even when `--prof`/`--prof2` are off.
3. **Wasted `SlotCache::set_key()` priority-queue churn** (`runtime-glm/include/ps5lm/slot_cache.hpp:372-381`):
   - When `cyc_on_` is true (all decode steps), `victim()` never reads `heap_[c]`, yet `set_key()` still pushes every hit/miss and periodically rebuilds a ~12k-entry heap on the hot path.
4. **`prefetch()` ignores `/dev/ps5lowmem` tier residency** (`runtime-glm/include/ps5lm/glm_flash.hpp:1248`):
   - `route_full()` adds `bias * tier_bias` for `tier_has(s, e)`, while `prefetch()` only checks `cache().find()`, causing prefetch ranking to disagree with routing.
5. **Empty Gate B1/B2 + empty `EX_GU`/`EX_D` dispatches on 0-miss layers** (`runtime-glm/include/ps5lm/glm_flash.hpp:2842-2858`):
   - Roughly half of the 42 MoE layers have 0 misses, yet `record_onecb()` unconditionally executes Gate B1, empty `EX_GU` + `pAct_`, Gate B2, and empty `EX_D`.
6. **Missing `--pld` (Prompt Lookup Decoding) & unconditional `mtp_draft()`** (`runtime-glm/src/glm_flash_decode.cpp:247-266`):
   - Planned as item 1f (`docs/GLM53-PLAN-2026-11-20.md`), never implemented. Unlike MTP (`3.5–4.1 ms` draft + layer-45 I/O), PLD has `0 ms` draft cost and high acceptance on copy/code/tool-call agent turns.
   - In the MTP loop, `mtp_draft()` runs on every token even when the adaptive gate is closed.
7. **`glm_server.py` missing HTTP hardening & prefill disconnect cancellation** (`runtime-glm/tools/glm_server.py:835-841, 1110-1125`):
   - Missing `MAX_BODY` cap, `OPTIONS`/`HEAD`, and `isinstance(body, dict)` validation.
   - `on_progress()` swallows `BrokenPipeError`/`ConnectionResetError` without setting `gone[0] = cancel[0] = True`, so disconnected clients do not cancel long prefills.

---

## 4. MiniMax MFlashKV + MSA2 Applicability Analysis

Reviewed `MiniMax-AI/MFlashKV` (`README.md`, `DESIGN.md`, `docs/MFlashKV-MiniMax.pdf`) and `arXiv:2612.07395` (*MiniMax Sparse Attention 2*, 2026-12-04).

**What MFlashKV does:** Co-designs sparse-attention models with NVMe storage via (1) trained 2-layer lookahead KV block selection, (2) learned compressed HBM index + 4 KiB page-aligned shared KV blocks, (3) cross-layer shared exact-LRU HBM cache planner warmed from prefill selections, and (4) GPU-driven NVMe queues (`mflashkv_target.ko` via RoCEv2 DOCA GPUNetIO / Ascend UDMA).

- **Not applicable to GLM-5.3-Flash on PS5:**
  1. **KV cache is not GLM's bottleneck at short/medium context:** MLA on 11 DSA layers uses only `12.67 KiB/tok` in BF16 (`99 MiB` @ 8k, `1.55 GiB` @ 128k), and attention + indexer is `0.52 ms/tok (1.0%)`. The NVMe bottleneck is 6.33 MB MoE expert weights.
  2. **2-layer lookahead requires training/adapting the model** so layer `l` consumes layer `l-2`'s selection as ground truth. Untrained depth-2 prefetch already regressed tok/s (`19.0 -> 17.3`).
  3. **`mflashkv_target.ko` GPU-driven NVMe** requires Hopper+/Ascend + RoCEv2/UDMA + dedicated unbound offline NVMe; PS5 `io_uring` SQPOLL overhead is already `<0.1%` for 6.33 MB reads.
- **Applicable ideas worth adopting:**
  1. **Section 6 Cache Planner (prefill warming + worst-layer miss bounding)** applied to the 1,480-slot MoE expert pool.
  2. **Long-context KV offload / fast quantized KV (>64k–256k):** At 128k–256k context, elastic BF16 MLA KV retires `250–500` expert slots (`1.55–3.1 GiB`). Either a fast Q4/Q8 `glm_attn_dq` kernel or MFlashKV-style 4 KiB-aligned sparse KV paging from NVMe would return those `250–500` slots to the MoE expert pool.

---

## 5. Phased Execution Plan

### Phase 1 — Free-Speed Bug Fixes & Server Hardening (COMPLETED & VERIFIED)
1. **Fixed `SlotCache::next_victims()` & `set_key()`** (`runtime-glm/include/ps5lm/slot_cache.hpp`):
   - `next_victims()` now uses cycle-aware `skey_[s] - logd_` when `cyc_on_` is true, skips `guarded(s)`, and skips demoted/invalidated slots (`skey_[s] <= -1e100`).
   - `set_key()` skips `heap_[c]` push/rebuild while `cyc_on_` is true; `decode_mode(false)` rebuilds `heap_[c]` cleanly on transition to prefill.
2. **Gated `tsq1_` timestamps behind `--prof`/`--prof2`** (`runtime-glm/include/ps5lm/glm_flash.hpp`):
   - Removed 252 unconditional `VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT` timestamp drains/token in serving mode.
   - Note: adding `tier_has()` bonus to `prefetch()` was A/B tested and **reverted** — once `/dev/ps5lowmem` held real cycle-aware victims, boosting tier entries in `prefetch()` caused +1,100 extra prefetches and 12x unused prefetches by speculatively pulling tier entries back into the GPU pool.
3. **Hardened `glm_server.py` & fixed prefill disconnect cancel** (`runtime-glm/tools/glm_server.py`):
   - Added `MAX_BODY = 64 << 20`, `do_OPTIONS`, `do_HEAD`, `Content-Length` bounds & JSON-object check; `on_progress()` now propagates broken-pipe errors to `gone[0] = cancel[0] = True`. `test_glm_server.py`: 20/20 `ALL PASS`.
4. **Added `--tier-min 0.5` in `scripts/console/model_switch.sh`** so only reused experts enter `/dev/ps5lowmem`.
5. **PS5 A/B Benchmark (`hard_ids.txt`, `--warm`, `--route-bias 0.3`, 3x256 alternating runs):**
   - Bias-0 exactness: **32/32 tokens bit-identical** (`pre1207` vs new).
   - OLD (`pre1207`): `18.37 / 19.44 / 17.82` -> mean **18.54 tok/s** (`83.06 GB` mean read).
   - NEW (Phase 1): `18.05 / 19.61 / 18.55` -> mean **18.74 tok/s (+1.1%)** (`82.68 GB` mean read, `28–35` unused prefetches).

### Phase 2 — Prompt Lookup Decoding (`--pld`) & Zero-Overhead Speculation (COMPLETED — OPT-IN ONLY)
1. **Decoupled `verify2` from layer-45 MTP** (`runtime-glm/include/ps5lm/glm_flash.hpp`):
   - Added `EngineOptions::verify_on`, `FlashEngine::verify_on()`, and split `verify_alloc()` from `mtp_alloc()` so 2-token `verify2` (`exl3_xmvb_glm_k*_2` + `_ks`, `ksnap_`/`csnap_`, `cb_vroll_`) works without loading layer-45 MTP weights or allocating `lat_[NDSA]`. Separated hugetlb footprint file (`m2`) for verify-only mode.
2. **Ported `struct Pld` & wired `--pld N`** (`runtime-glm/src/glm_flash_decode.cpp`):
   - Added zero-cost n-gram lookup over `FlashEngine` token history in both `--serve` (`serve_loop()`) and CLI `--ids` mode, with exact deterministic-draft acceptance for both greedy and stochastic sampling, `pld_cycles`/`pld_acc` reporting, and EMA rest threshold tuned to `0.65` (GLM T=2 `verify2` break-even).
3. **PS5 Verification & Alternating 3x256 A/B Results (`--route-bias 0.3 --warm --tier /dev/ps5lowmem --tier-mib 512 --tier-min 0.5`):**
   - **Bias-0 Exactness:** **64/64 tokens bit-identical** on code-edit prompt (`90.5%` PLD acceptance, 19/21); **32/32 tokens bit-identical** on `hard_ids.txt` (`66.7%` acceptance, 2/3).
   - **Copy-heavy code edit (`251` gen tok):** PLAIN `22.71 / 22.58 / 22.73` -> mean **22.67 tok/s** vs. `--pld 4` `22.72 / 22.77 / 22.75` -> mean **22.75 tok/s (+0.35%)** (`69.4%` acceptance, 43/62 cycles).
   - **Novel prose (`hard_ids.txt`, `256` gen tok):** PLAIN `18.13 / 16.92 / 18.87` -> mean **17.97 tok/s** vs. `--pld 4` `17.78 / 17.67 / 17.48` -> mean **17.64 tok/s (-1.8%)**.
   - **Decision:** **Do NOT enable `--pld 4` by default in `model_switch.sh`.** Because GLM's `verify2` is T=2 (1 draft token, break-even ~65%) and `ksnap_`/`csnap_` permanently reserves `152.6 MiB` (~17 expert slots: `1465` vs `1482` slots), always-on `--pld 4` slightly regresses novel prose (`-1.8%`) while only breaking even on partial code edits (`+0.35%`). Keeping `--pld N` as an **opt-in** flag gives zero memory/runtime overhead when off, while preserving the decoupled `verify2` + PLD foundation if T=4 multi-token verify is added later.

### Phase 3 — Route-Bias 0.4 (COMPLETED) & Long-Context Slot Recovery (Deferred)
1. **Raised served `--route-bias` from `0.3` to `0.4`** (`scripts/console/model_switch.sh`, owner-approved 2026-12-07):
   - **PS5 2x alternating A/B (`hard_ids.txt`, gen 256, full served flags):**
     - `0.3`: `18.08 / 18.17` -> mean **18.13 tok/s** (`13,399` misses, `11.35 s` io wait)
     - `0.4`: `20.63 / 21.17` -> mean **20.90 tok/s (+15.3%)** (`10,657` misses, `-20.5%` SSD reads, `8.80 s` io wait)
   - **Live served check:** `glm` target served at **`20.72 tok/s`** (`hit: 0.812`, `gpu_ms: 24.0`, `io_ms: 22.8`); restored cleanly to `qwen4-resident-k4`.
2. **Skipped:** DraftExpert-style draft-only MTP bias & F1 KDA `qkv` 3-bit (poor ROI on PS5 given T=2 verify break-even and KDA state sensitivity).
3. **Deferred (next up when requested):** Fast Q4/Q8 `glm_attn_dq` kernel to reclaim 250–500 retired expert slots at 128k–256k context.
