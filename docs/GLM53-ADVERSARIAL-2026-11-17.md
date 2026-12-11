# GLM-5.3-Flash adversarial review (2026-11-17, GLM agent)

Scope: `glm_flash` fork + `docs/GLM53-FLASH-PORT-PLAN.md` §6–§8 (lever tables S1–S9, G1–G5, C1–C10,
P1–P6, D1–D6, H1–H7) + test windows 1–2 (81b32fe/271e3db) + the routing policy v2. Method per house
rules: primary sources first (pinned modeling `glm5_next_modeling.py @59cbf794`, config, engine code,
committed measurements), then current external research (arXiv 2025–26, vendor blogs, community
benchmarks — sources [5]–[13] below, verified 2026-11-17). Every item: verdict + evidence + action.
Nothing here is a silent edit; the plan doc is untouched (owner: a reviewer is paused; this is input to
his next window).

## 0. Verdict in one table

| class | items |
|---|---|
| **solid — keep** | bit-identical verification discipline (R0 sound, T1/T2 239/239, needle 7.5k); eb discovery + `--route-budget(-sym)` + `disp`/`disp_add`; negative-score select fix; C1–C5 context ladder (all QFN-verified analogs, modeling-faithful indexer: k_norm with bias, [k\|gate] 128+128 row, softmax-4-token pool, top-2048//4 + tail ≤ 3, no window [1][2]); +23% at bit-identical; H3 reserve/carve; O1–O3 server fixes; C8 session store |
| **bad assumption — fix** | A1 G2 "0.3 ms ALU bound"; A2 16-cand window (permanent fix = full-288 GPU); A3 indexer path unverified bit-exact; A10 pf_ahead Qwen constants; A7 H5 CPU routing |
| **missing levers** | B1 IndexShare + MLI (GLM-5.2 ships IndexShare; MLI = Nov-2026 paper on GLM-5); B2 wide-expert grouped GEMM (the prefill 2–3×); ~~B3 eb-core pinning~~ (retired 19:5x — no core on either axis, §2-B3); B4 pre-gating (S1 refinement); B5/B6/C7/C9 as ranked |
| **owner calls** | §6: iopoll reboot, mirrors, IndexShare/MLI, eb-pin, budget default |

## 1. Bad assumptions (evidence, in order of cost)

**A1 — G2's target, redone with the trellis decode counted (reviewer correction, accepted).
G2's '0.3 ms ALU bound' was impossible even as FMA-only (16.9 GFLOP / 8.6–10.7 TF = 1.6–2.0 ms),
but the *honest* floor for EXL3 is not the FMA floor: the measured wall is the trellis **decode ALU**
(~8 cyc/weight: 16-bit-half mul pair + sdwa/mad + dot4 + funnel, 41637aa-class; `isa_dump` S40), and
the 8 experts are **already one dispatch per matrix** (EX_ALL grid (FFN/32, 2, 8) = 1,024 waves
≈ 25/CU) — the occupancy-batching lever I proposed is a no-op. With decode counted: experts =
8.5 G weights × ~8 ops / 5.7 Tops = **~12 ms at 100% ALU** vs 19.8 measured (≈ 60%); KDA 13.6 ms is
the *same* wall (4.7 G weights @ 0.35 Tw/s = 106 GB/s of 448 = ALU-bound, not coalescing-bound:
**G3 merges into G-a**). So the EXL3-matvec sections (experts 19.8 + KDA 13.6 + trunk share) are
**one lever: decode-ALU efficiency 60% → 80–90% = −9–10 ms/token** (19.8 → 11, 13.6 → 8).
Phase 2 (custom, per the S13 'the format is our yardstick, not our runtime' rule): **pack-time
precompute of the trellis code → fp16 pair LUT + `v_pk_f32_f16`** (2 weights/op, full rate on
gfx1013) = 8 → ~2–3 ops/weight: 19.8 → 5–7, 13.6 → 4–5, **GPU 50.9 → ~30** — the 2.05 bpw signal
(4–6 effective bits) fits the fp16 11-bit mantissa; gate = KL vs the trellis-exact reference
(expect ≈ 0, measure it). The earlier '≈ 5 ms' line is superseded by 12 ms (floor) / 5–7 ms (LUT).
**A2 — the 16-candidate window is a Qwen artifact that starves GLM; the stopgap (host-288) has a
permanent home in `topk_glm`.** Window 1 measured 5.16 vs 10.5 tok/s (0b238d8). With eb 5.0–14.5
(mean 10.6, std 2.46) [15:3x] dominating selection, the resident experts that deserve the bonus are
**scattered across the eb rank** (mid-eb experts with high s), not clustered in the true top-16 by
s+eb — a top-16 mailbox can't see most of them. Qwen (softmax-top-10 of 512, token-dominant) had its
near-ties clustered, so 16 worked there. GLM's full set is 288 = **5.5/lane in one wave32-group —
smaller than Qwen's 512**: scoring all 288 on the GPU (topk_glm, already written: main + predictor in
two workgroups) is *cheaper* than Qwen's router dispatch. Action: budget/keep/tier selection over the
full-288 mailbox (the `lost`/`top`/`disp` accounting moves to the 288 set); host-288 stays as the
exact-bit fallback (`--idx-dense`-style flag), not the served path. This kills the host scan on the
critical path, which also resolves **A7** (H5 "6 idle Zen2 cores for host routing": don't parallelize
it, remove it).

**A3 — the indexer path is functionally verified but never bit-exact.** T1/T2 (239 positions) run
dense (glm_idx SELECT takes everything below 513 pools [3]); the needles (2.7k/7.5k) prove the
selection finds the target but a needle in a sea of wrong keys is not a bit-exact test. The modeling
has **no 128-recent window** (0 hits for "window" [1]) — C5 is confirmed as a *quantization* window
(latest 128 rows bf16, older q8/q4 [3]) and is sound. One teacher-forced run ≥ 4k positions (q8 KV,
vs `ref_glm`, which executes the pinned modeling DSA) is owed before the 262144 served default is
trusted — the founder rule: an unpriced claim is not a claim.

**A10 — Qwen-tuned constants carried verbatim.** `kPfAheadMin = 1024` + the "200 of 512 / 8.4 s"
rationale (glm_flash:783, from flash_engine:5070) is Qwen geometry. Under eb-near-static routing a
1024-token chunk routes to ~12–20 unique experts/layer and successive chunks route to almost the
same set, so the S25-style lookahead is a near-no-op (harmless: `pf_cnt_`/`pf_seen_` handle topic
switches). Add `kPfAheadMin`/`pf_ahead` to D4's re-tune list; fix the comment.

**A6 (minor) — D6 multi-stream is downstream of C7.** QFN S33: wavefront dead at 118 MB GDN state
per stream [3-mem]; GLM KDA = 136 MB/stream measured [3] → 8 streams = 1.1 GB the pool can't give.
C7 (KDA state 142→36 MB, bf16/int8-rotated, Kimi-Linear-anchored [10]) must land before D6 is even
a candidate; expect the QFN verdict (dead) unless C7 + elastic do both.

**A5 (watch) — served `--max-ctx 262144`.** RAM fits (C2/C5 ≈ 1–1.5 KB/pos → ≈ 0.4 GB at 262k +
33 MB/layer pooled keys), but at 262k the per-token indexer scan = 11 layers × (65.5k pools × 512 B)
≈ 370 MB/token ≈ 0.8 ms/token — fine now, and exactly the wall B1 removes at 1M. Gate the *served*
default against the hit(c) curve when the pool shrinks for KV (ROUTING-REPLAY), not RAM alone.

## 2. Missing levers (grounded; each with source + expected + cost)

**B1 — IndexShare + MLI for the DSA layers (biggest long-context win on the board; zero retraining).**
GLM-5.2 ships **IndexShare** (IndexCache, r=4: 1/r of the DSA layers keep an indexer, the rest copy
the nearest selection [7]). **MLI** (arXiv 2611.03768, Writer, Nov 2026 — tested on GLM-5 at 10K–195K):
a layer attends the *previous* full layer's selection while its own indexer runs on a deferred
stream (selection-identical; no kernel change): +14.4–16.8% decode all-retained, up to +25.8% at
retention 1/32; quality ≤ ~1–3 pts on LongBench/RULER/LBv2; GLM-5 adjacent-selection Jaccard 0.26
(less overlap than DSv3.2's 0.42 → use r=2–4, not the aggressive retentions) [7]. For us: 11 DSA
layers → 2–3 full indexers; our one-cb engine realizes "deferred stream" as a second CB/queue in the
same record — ~50 lines, schedule-only. Rank: after S2/G1 (at served 8–32k the scan is 0.1–0.3 ms;
it grows with ctx — B1 is the 64k–1M lever). The paper's distillation recipe (indexers only, 0.5%
of params) is the owner's-call version if r=4 looks lossy.

**B2 — wide-expert grouped GEMM (the prefill 2–3× that S4 alone doesn't deliver).** S4 cuts prefill
SSD bytes 4–8× (93 → 11–22 MB/token at 8192-chunk — correct math: 78 GB/8192 = 9.5 MB K2-mix).
But the wide expert *compute* stays a matvec loop (exl3_xmvl, QFN-era): 36 GFLOP/token active ÷
1.5 TF matvec-class = **24 ms/token** vs 8.6–10.7 TF peak = 3.5–4.2 ms. The 2024–26 standard wide-
MoE kernel is **expert-sorted permutation + per-expert grouped GEMM** (vLLM `fused_moe`; FlashInfer
grouped-GEMM/MoE-EP: "expert-sorted permutation, GEMM1, activation, GEMM2, finalize" [9]) — his
expert-major batch list *is* that permutation; the missing piece is a GEMM-class EXL3 batch matmul
(QFN precedent: `gemm_q4` measured ~68% of fp32-FMA peak on the trunk [3-P6] — same kernel shape,
EXL3 dequant side custom for gfx1013). Expect prefill 38–58 → **~110–140 tok/s** (S4 bytes + B2
compute) = the QFN-class 320–340 is *not* transferable (5× expert FLOPs) but 2–3× is. This is the
"rip apart and reassemble" item: vLLM dispatch + our slab + our EXL3 + our chunk buffers.

**B3 — eb-static core pinning. RETIRED (19:5x, 46f9f8f + GLM 3b): the real eb is a near-constant
per-layer offset (within-layer std 0.048–0.095; the 15:3x "5–14.5 / std 2.46" was the pooled
cross-layer gradient — rank-invariant), and the frequency axis is flat (top-32 = 8.7% of selection
mass; 192 distinct/layer over 128 tokens, 90% coverage ≈ 122/layer ≈ 5,100 slots vs ~1,213 pool).
No static core exists to pin; the pool is a policy number. The bytes ladder (u2 done; mirrors,
iopoll, prefetch-waste kill, eviction re-fit) replaces it as the hit-side lever. Kept below only as
the kill-list record (MoE-Infinity/REAP/Edge0 lineage [5][14] is valid for *token-stationary* workloads;
GLM hard-code generation is not one).**

**B4 — pre-gating (S1 refinement, not a new lever).** Pre-Gated MoE [6a] / Read-ME [6b] /
pre-attention prediction & prefetch (arXiv 2511.10676, Nov 2025 [6c]) / cross-layer gate hashes
(>90% hit, arXiv 2502.12224 [6d]): the routing decision can be made *before* the layer's own
attention/KDA compute. On one-cb the depth-1 predictor already issues the next-layer reads at the
router; moving that dispatch to the ffn-norm output (the `moe_in` point my `--dump-moe` uses)
starts the SSD clock ~1 GPU-section earlier per layer. Cheap: reorder two dispatches, same
predictor. Gate: one md5 + one `--prof` line.

**B5 — session-store entropy/cluster stage (C6 companion).** Mooncake (FAST'25: SSD/DRAM KV
disaggregation [11]), Chelsea (80% KV reduction via clustering [11]), KVComp [11], xKV (cross-layer
aligned SVD [11]), CacheGen (4–5×): the S25 pattern (raw KV → SSD, 1 s resume) gains 2–5× smaller
stores / faster resume with a compress stage. Honest caveat: the rotated-int4 latent is near-
uniform (low entropy); compress the bf16/q8 stages + pooled keys, not the q4. Rank: moonshot
(after the decode wall moves) — same class as C9.

**B6 — DeepSeek-V4.1-Flash (arXiv 2609.19969, Sep 2026 [12]) is C9's anchor.** "256× context growth
(4k→1M) costs only 1/4 decode FLOPs" — the DS4.1-Flash the repo already ported (runtime-ds, S36/S37,
2.98 tok/s exact) is the *model* whose KV/attention compression regime C9 grafts. Its KV paper is
the "890 B/pos at 1M" line in MODEL-GRAFTS. Keep C9 = long-ctx ceiling item, not a decode lever.

## 3. Public anchors for GLM-5.3-Flash, small-memory class (verified today, for the T8 ledger)

| who | machine / config | number | source |
|---|---|---|---|
| community | RTX 2080 Ti 11 GB, Q4_K llama.cpp | **7.0 tok/s** decode | [13a] |
| yamz | their ROCm rig, UD-IQ1_S 1.56 bpw (coarser than ours), `-fa 1 -ub 2048`, **no MTP** | pp 198/158, **tg128 16.74**, tg@64k 7.19 | [13b] |
| **us** | PS5 16 GB, EXL3 2.05, glm_flash, no MTP, one-cb | **13.5–14.4 served** (owner checkpoint), 12.87 hard | dash.jsonl, today |
| PixelML 170HX | 4-partition TP, AWQ W4A16 + MTP k=3, vLLM sm80 | 87.6 tok/s c=1 (not 16 GB class) | [13c] |

Read: we are within ~15–25% of the best *public* small-memory GLM-5.3-Flash decode number, on a
finer quant, no MTP, one drive — and the 64k row (7.19 there) is where B1/our long-ctx work opens
the gap. The MTP public row [8] is the G5 expectation: **acceptance 0.745, per-position decay
(0.924/0.813/0.600/0.441/0.348), 15–30%** on a CPU-offloaded rig — our 58–66% measured acceptance
has a published target to close (exact-routing draft + budget on the draft + the index-share
`index_share_for_mtp_iteration` his step 8 must honor [8]).

## 4. Re-ordered forward plan (proposal — a reviewer resumes here, owner arbitrates)

1. **Window 3 (next console window, S2-built):** the routing-policy sweep exactly as
   GLM53-ROUTING-POLICY v2 §4 (B 0.03/0.06/0.10/0.15 + easy 0.10 + keep A/B, `disp`/`disp_add` on
   the D line) + **A3 bit-exact long-ctx run** (≥ 4k positions, q8, vs ref_glm) + ~~B3 mass-share
   check~~ (retired: the flat 192-distinct / 122@90% curve is the number) + G1 gate-split read of the served window.
2. **Window 4:** ~~B3 eb-core pin~~ (retired 19:5x — no core) + A2 full-288 GPU topk/budget + S7 iopoll (owner
   reboot) + B4 pre-gate reorder. Expected: 13.5–14.4 → ~17–20 tok/s served at gated quality.
3. **Window 5:** S4 wide 8192 + **B2 grouped-GEMM wide experts** + S8 mirrors/stripe (owner drives;
   wide sequential spans want the striped pair, decode wants per-device routing [9]).
   Expected prefill 38–58 → ~110–140; ttft to QFN-class.
4. **Window 6:** G5 MTP (budgeted draft, exact verify, index-share per [8]) + **B1 IndexShare r=2/4
   + MLI deferred** (owner call, §6) + G-a decode-ALU efficiency (the merged G2/G3: 18 + 13.6 → ~11 + 8 at 80–90%, then the fp16-LUT phase 2 → GPU ≈ 30) — the remaining decode-GPU wall.
5. **Late:** C6 tiering (+B5 compress stage), C7 → D6, C9/B6 (1M ceiling), S9 (low expected value on
   static routing), S6 (one A/B: QFN S14 measured split-reads null [4]; GLM's latency-bound 3.3 GB/s
   flips the balance — test after S2).

## 5. Open owner calls

1. **iopoll**: `nvme.poll_queues=4` cmdline + soft reboot (H1/S7) — bundle with any reboot.
2. **Mirrors/stripe**: H2 placement (SanDisk Type-C etc.) + the stripe question for S4.
3. **IndexShare/MLI** (B1): zero-retraining, ~1–3 pt quality risk per [7] — approve as ≥64k default?
4. ~~**eb-core pin** (B3)~~ — retired 19:5x (no core on either axis; the pool is a policy number).
5. **Served budget default**: per policy v2 — the window-3 sweep decides (I recommend the largest
   B passing; the 0.6-sledgehammer 16.8 is not on the menu anymore).

## 7. Measured status, windows 4–5 (2026-11-17 evening, from `glmf_test4.log`)

- S4 (built, 4096-chunk + 512-slice attention + expert-major over the whole chunk): prefill 7,527 tok
  = **86.6 tok/s** (was ~54 at 1024), io 2.9 s of 86.9 s → **prefill is GPU-bound ~11.5 ms/token**.
  P4 exactness initially FAILED (1024 vs 4096: KL 0.08, 8/128 top-1) — root cause: glm_moe_b OP2
  summed batch pairs into a zero accumulator (f32 grouping = chunk boundary); fixed to accumulate
  from `out` in expert order (chunk-invariant). Re-gate in window 5.
- Decode exact: pure GPU **≈ 50 ms/token** (5.4 s / 111 tok) — with the routing lever at its endpoint
  (ROUTING-POLICY v3 §1: budget ≤ 9% disp ≈ 5 pos/s cold; score-bias 0.3 = 38.6% disp = KL 0.17
  dead), the 50 ms GPU is now the whole decode wall. The §8 lever table re-orders accordingly:
  S1 (predictor, non-lossy) + G-a decode-ALU (the merged GPU wall, A1-redone) + B2 (prefill GEMM) before further SSD work.
- NoPE sink: positions 0–1 route exactly via `--route-sink 16` (ROUTING-POLICY v3 §1.2) — the
  structural amplifier behind the "code degrades hardest" curve.
- G2's target stands as A1 corrected it: **≈ 5 ms** (1.6–2.0 ms ALU floor + 4.8 ms expert-weight
  I/O floor at 448 GB/s, experts resident), not 0.3.

## 8. Sources

[1] `glm5_next_modeling.py` (pinned transformers copy, `@59cbf794`): DSA indexer — `k = k_norm(wk x)`
(k_norm **with** bias, eps 1e-6), `gate_scores = x @ compress_gateᵀ` (128-d), pool key =
softmax(gate + ape)[4]·keys summed per 128 channel, `select_k = min(2048//4, P)` top-pools +
`append_visible_tail` (≤ 3) + pad −1; **no recency window**; config [2] `max_position_embeddings
1048576`, `first_k_dense_replace 3`, `swiglu_limit 10`, `num_nextn_predict_layers 1`,
`index_share_for_mtp_iteration true`.
[2] `zai_glm53flash_config.json` (text_config): eb context, n_group 1, topk_method noaux_tc,
routed_scaling_factor 2.5, kv_lora_rank 512, qk_rope_head_dim 0 (NoPE).
[3] `glm_flash.hpp` / `glm_flash_decode.cpp` (6dbf080…HEAD): IDX_LIST 2052, C5 = quantization window
ring (:1480/:2518), route_select (:889–916) with `lost`/`top`/`disp_add`, pf_lookahead (:777–801,
Qwen `kPfAheadMin 1024`), Lin struct (iwq/igate/ikn/iape), `--kv q8/q4`, `--max-ctx 262144` server
default; MAXPERF §4-T8 chip peaks; S14/S24/S33/S37 repo registers (QFN analogs: gemm_q4 68% peak,
split-reads null, wavefront dead 118 MB, S30 indexer 35→14 ms @194k); [15:3x] eb measurement.
[4] commits 0b238d8 (16-cand starvation 5.16 vs 10.5), 4b04a5d (negative-score select), 1a59833
(budget-sym, disp/disp_add, tier-class fix), 81b32fe + 271e3db (windows 1–2, §8 lever tables),
97ca7ab (served checks: thinking-off, splice 61/76, 14.1–14.8), an internal hand-off note (3.3 GB/s
latency-bound; 16.8 = 0.6 sledgehammer).
[5] MoE-Infinity, arXiv 2401.14361 (activation-trace sparsity-aware expert cache; 3.1–16.7×/token
on personal machines).
[6] a: Pre-Gated MoE, arXiv 2308.12066 (ICML'24). b: Read-ME, arXiv 2410.19123 (router decoupling;
5.08 unique experts/batch). c: Pre-Attention Expert Prediction & Prefetching, arXiv 2511.10676
(Nov 2025). d: Cross-Layer Gate, arXiv 2502.12224 (>90% hash hit).
[7] **Multi-layer Indexer**, arXiv 2611.03768 (Writer, Nov 2 2026; code github.com/ArjunKrishnak/
dsa-multi-layer-indexer): IndexCache = **GLM-5.2's IndexShare** (r=4 uniform); MLI deferred stream
on GLM-5 +14.4–16.8% (all retention) up to +25.8% (1/32) at 128K–195K; Jaccard GLM-5 0.26 vs
DSv3.2 0.42; quality ≤ ~1–3 pts; distillation recipe (indexers only, 0.5% params); fused kernel
helps DSv3.2 but **loses on GLM-5** (half the index heads/rank) — use the stream realization.
[8] llama.cpp **PR #27917** (timkhronos; merged per am17an blog, May 2026; neuralll
GLM-5.3-Flash-MTP-GGUF): `--spec-type draft-mtp` for glm5-next; `index_share_for_mtp_iteration`;
draft acceptance **0.745** (Q4 draft layer), per-position (0.924/0.813/0.600/0.441/0.348); 15–30%
speedup (CPU-offloaded rig).
[9] FlashInfer grouped GEMM / MoE-EP + vLLM `fused_moe` (2025–26 current: expert-sorted permutation,
per-expert GEMM1/act/GEMM2/finalize); repo QFN `gemm_q4` ~68% peak (S33).
[10] Kimi Linear, arXiv 2510.26692: KDA (gated delta recurrent attention) = the 3:1 hybrid family;
>2× decode @1M vs full attention; MLA KV −75%.
[11] Mooncake, FAST'25 (Qin et al., SSD/DRAM/NIC-disaggregated KV); Chelsea arXiv 2506.11418 (80%
KV reduction, 3.19×); KVComp arXiv 2509.00579; xKV arXiv 2503.18893; FastKV arXiv 2502.01068.
[12] DeepSeek-V4.1-Flash, arXiv 2609.19969 (Sep 2026): 4k→1M context = +1/4 decode FLOPs (the
MODEL-GRAFTS DS4.1 regime; the runtime-ds port target).
[13] a: llamaperf.com/model/glm-5-3 (2080 Ti Q4 7.0 t/s). b: yamz-labs HF README (ROCm rig, 1.56 bpw
IQ1_S, no MTP: pp 198/158, tg128 16.74, tg@64k 7.19). c: PixelML club-170hx (TP4 + MTP 87.6).
d: DeepSeek-V3.2-Exp (2025-09-29: DSA announcement; vLLM blog: separate indexer K cache + new
quantization scheme).
[14] REAP + Edge0 (repo research corpus; Flash-Next 288→192 −2.4 pp analog; trained prerouter +59%).
[15] S24 `docs/CACHE-AWARE-ROUTING.md` (the displacement law this whole review prices against).
