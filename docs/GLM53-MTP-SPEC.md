# GLM-5.3-Flash MTP contract (M2) — pinned sources + engine integration (2026-11-16, GLM agent)

F7 of the spec review, resolved. Pinned sources (both read in full this session):

1. **kyojin** `Yamz-Labs/kyojin` @ `4dd6fef3b98aee3839cc28a9cd9df229a13abd77` (main, 2026-11-16):
   - `exllamav3/architecture/glm5_next_mtp.py` — the MTP module (308 lines, read)
   - `exllamav3/modules/arch_specific/qwen3_5_mtp.py` — the input layer (133 lines, read)
   - `exllamav3/generator/{generator,draft_depth,draft_confidence,spec_sample}.py` — the draft/verify loop
   - `tools/glm/{mtp_eh_sidecar,depth_mtp_table,bench_mtp,depth_curve_mtp}.py` — acceptance tooling
   - llama.cpp #27917 head `5b8593b5451ec45fd4a81fb844efb6be9b45fd36` (open DRAFT; builds on merged
     #27773) — `src/models/glm5-next.cpp` MTP build at L841–883 (cited by kyojin as the reference formula),
     `--spec-type draft-mtp`, `index_share_for_mtp_iteration` implemented. Measured there (Q4 draft head,
     CPU-offloaded box): **acceptance 0.745 overall, mean 4.13, per-position (0.924, 0.813, 0.600, 0.441,
     0.348)**; 15–30% speedup.
   - zai config: `num_nextn_predict_layers = 1`; `index_share_for_mtp_iteration = true` (live in llama.cpp,
     ignored by kyojin — see §3.3; our spec review called it "vestigial in the HF forward" — amend: it is a
     *draft* design parameter, never read by the 45-layer forward).

## 1. The MTP module (layer 45) — shape

A **plain-residual** decoder block (carries **no mHC tensors** — kyojin docstring + yamz layer-45 unquantized
list confirm: enorm, hnorm, input_layernorm, post_attention_layernorm, shared_head.norm, DSA self_attn(19
entries incl. indexer), MoE mlp(1736 entries)). It is DSA-typed (own indexer, MLA latent) — our engine's
`dsa()` path with `lw_[45]` (a 12th latent+indexer cache slice; **no KDA state** — no conv/recurrent in the
MTP block).

Forward (kyojin input layer, exact):
```
e  = target_embed(t)                     # the shared embedding (borrowed, NOT a second copy)
e  = enorm(e)                            # RMSNorm eps 1e-5, fp16, no bias
h  = hnorm(H_t)                          # RMSNorm eps 1e-5, fp16, no bias   (tap: §3.1)
x  = eh_proj( cat(e | h) )               # [4096, 8192]: EMBED FIRST, hidden second; out fp32
x  = block(x)                            # input_layernorm → DSA attn (own indexer, latent) →
                                         # post_attention_layernorm → MoE (288, top-8, sigmoid+bias,
                                         # ×2.5, + shared) → PLAIN RESIDUALS (attn+in, mlp+·)
out = shared_head.norm( x )               # RMSNorm 1e-5, fp16 out (kyojin `final_norm`)
logits = target_lm_head( out )            # the shared (trunk) lm_head — no second head exists
d  = argmax(logits)                       # greedy draft (kyojin default; draft2s two-stage = kyojin-only, skip)
```

## 2. Engine integration (glm_engine, M2)

- **Load**: `lw_[45]` = {enorm, hnorm, shared_head.norm (f32of'd), DSA set (qa/qb/kva EXL3 K? + norms +
  kv_b F16 + absorbed wkbT/wvb), indexer set, gate F16 + bias F32, shared expert K?}; MTP experts = the 43rd
  streamer layer (the slab geometry already counts 43 — `K2_[42]` from the pack .txt). `eh_proj`: **load F16
  from `mtp_eh_proj.st` via a one-time repack step** (kyojin's measured rationale: the quantized eh_proj
  costs ~0.1 acceptance; the F16 copy is 67 MB — have `pack_glm` emit it into `glm205_nonexpert.safetensors`
  as `…layers.45.eh_proj_f16`, engine reads fp16 matvec; no `.st` parsing in the engine).
- **Draft step** (decode, one token): input layer (2 mv16 norms + 1 fp16 GEMM 8192→4096) → `dsa()` → MoE
  (recB) → shared_head.norm (rms) → `head_` GEMM → argmax. Reuses every M1 path; new = input layer + the
  12th latent/indexer slice + plain residual (an `ops` variant without hc).
- **Verify/accept** (the machinery that costs): a **multi-token forward window** of the trunk over the draft
  rows — this is the *wide-prefill* path and MTP share one implementation: KDA **chunk-64** (modeling
  L518–615, the spec's prefill form), DSA wide attention over the window (the hg-style kernel with the
  absorbed or expanded form), batched expert GEMM (the S36 per-token stride `xs/ys` the kernels already
  carry). Target samples the window with card params; accept = longest draft prefix (greedy draft ⇒ exact
  equality; keep the standard bonus-token rule). **All cache advancement (KDA conv+recurrent, 11+1 latent/
  indexer slices) happens only for accepted rows** — rejected drafts advance nothing.
- **Catch-up** (kyojin `EXL3_MTP_FUSE_CATCHUP`): after accepting k>1, the MTP block's own latent/indexer
  slices must be run through the accepted rows (they only saw the draft path) — v1: one extra MTP forward
  over the window (mode 0, "old path"); mode 1/2 fusions are M3 micro-opts.
- **Pool**: MTP draft steps fetch layer-45 experts through the same streamer (the 43rd layer's 288);
  include layer 45 in the `--trace` hit/miss accounting (ROUTING-REPLAY §6.1) so the draft I/O share is
  priced, not assumed.

## 3. The forks — decisions

1. **h-tap**: kyojin default taps `H` *after* `model.norm` (hnorm ≈ weight-only scale); llama.cpp L841–883
   (kyojin's cited "reference formula") taps *before* (hnorm does the real normalization, matching
   DeepSeek-V3). **Decision: use the pre-norm tap** — in `glm_engine` that is the `xa_` buffer (the
   mean-collapsed 4 streams, computed at the head before `rms`): the MTP input layer reads `xa_`, not `xn_`.
   It is a one-buffer difference; expect the llama.cpp acceptance band (0.7–0.75 overall) to be the right
   target, not kyojin's default-tap numbers.
2. **Draft depth**: kyojin caps `default_draft_size 3`; llama.cpp measured per-position acceptance decays
   0.92/0.81/0.60/0.44/0.35. **Decision: D=3 fixed for M2** (mean ≈ 2.3/round in their data); dynamic
   confidence truncation (kyojin `draft_confidence`, online-calibrated) = M3.
3. **MTP indexer**: kyojin runs the layer's **own** indexer (self-consistent); llama.cpp implements
   `index_share_for_mtp_iteration` (reuse the trunk layer-43 selection). **Decision: own indexer** (the
   yamz layer-45 ships one; ≤2048 ctx it's dense anyway; the share flag stays a no-op in M2, M3 knob).
4. **Sampling**: draft = argmax; verify = card sampling (t 1.0, top_p 0.95) with the standard speculative
   resample on the bonus position (kyojin `spec_sample`). M2 gate = greedy-on-both for the acceptance
   number, card-sampling for the served tps number.

## 4. Gate (M2, one number + one number)

- **acceptance/round** (greedy, ≥1k drafted tokens, 3 prompt kinds) — expect 0.6–0.75 overall given the
  K2 EXL3 MTP experts + F16 eh_proj; the llama.cpp per-position curve is the cross-check.
- **served tps MTP-on vs MTP-off** (same prompts, warm pool, dash) — the I/O-bound expectation is
  **×1.15–1.35** (draft I/O overlaps verify GPU; yamz got +18% on a machine where I/O is *not* the wall —
  ours should do better in relative terms, less in absolute). If measured < ×1.1, the draft I/O isn't
  overlapping — that is the M3 prefetch-design trigger, and the --trace layer-45 hit data says why.

## 5. What MTP is *not* on this machine

Not a 2×: the verify window is a full trunk forward (42 MoE layers × window rows), and on a 5.6 GB/s drive
with hit ≈ 0.47 the window I/O is real. The win is (a) accepted drafts amortize it, (b) the draft router
feeds the **route-pf prefetch** of the *next* verify window (the only signal available on an I/O-bound
machine — GLM53-ROUTING-REPLAY §6). Budget the M2 expectation accordingly: 3.7 → **~4.5–5.5 tps**, not 8.
