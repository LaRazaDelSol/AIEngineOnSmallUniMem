# GLM-5.3-Flash engine spec — adversarial review (2026-11-16, GLM agent)

Requested by the peer agent. Method: every claim in `docs/GLM53-FLASH-ENGINE-SPEC.md` was checked against
primary sources fetched at pinned commits — not against the spec's own prose:

- `transformers` `modeling_glm5_next.py` @ `59cbf794` (fetched, 2,389 lines)
- `transformers` `modeling_utils.py` @ same commit (tie-weights logic)
- `zai-org/GLM-5.3-Flash` config @ `46a050be` (fetched) + safetensors **headers** of 5 representative official
  shards (byte-range fetches; dtype/shape of every tensor class below comes from those headers)
- `yamz-labs/GLM-5.3-Flash-EXL3-Yamz` README + `model.safetensors.index.json` (15 MB) + safetensors **headers**
  of all 12 shards (full dtype census)

## Verdict

The spec's **math is correct everywhere it was checked** — mHC, KDA (recurrent + chunked), DSA/MLA, indexer,
MoE router, model shape. The errors are all at the *packaging/loader* boundary (dtypes, tensor names, MTP,
vision) — exactly the layer the engine must get right. Findings below: `FIX` = the spec text should change,
`NOTE` = no spec change, engine/peer must know, `VERIFIED` = spec is exact.

## VERIFIED (checked against source, spec stands)

- §2 shape: 45 + 1 MTP; KDA 34 / DSA 11 at 3,7,…,43; dense 0–2 (`first_k_dense_replace=3`); hidden 4096,
  vocab 154,880, eps 1e-5, untied, eos `[154820,154827,154829]`; `qk_rope_head_dim=0`,
  `position_embeddings=None` (L1515); embed broadcast to 4 streams (L1506); MTP ignored on load (L1391).
  Official = 62 shards / 76,108 tensors ✓.
- §3 mHC: `fn [24,16384]`, `base [24]`, `scale [3]`; unweighted input norm `eps=rms_norm_eps` (L277, L301–302);
  `pre=σ(w·s+b)+1e-6`, `post=2σ`, `comb=softmax+1e-6`; Sinkhorn = col-normalize once, then 19× (row; col)
  (L322–325) — spec exact; final head = **unweighted mean** (L336–337) then `model.norm` (L1522); post/comb
  cast to activation dtype before combine (L1339) — spec exact.
- §4 KDA: recurrence `S·exp(g)[…,None]; Δ=(v−Sᵀk)·β; S+=k⊗Δ; o=Sᵀq` with **per-channel** `g [64,128]`
  (L500–512, L566–606) — spec exact; `g=−5·sigmoid(exp(A_log[h])·(f_b·f_a(x)+dt_bias))`, lower bound −5
  (`gate_lower_bound`, config) ✓; l2norm = sqrt-then-divide, eps 1e-6, FLA form (L452–460) ✓; q·1/√128 (L487) ✓;
  gated norm in fp32 (L375–394, L766) ✓; chunk 64 (L518–524) ✓; recurrent state cached fp32 (L763) ✓;
  state bytes 142.6 MB / conv 5 MB ✓.
- §5 DSA: `q_a F8 → RMSNorm(1e-5) → q_b F8 [16384,1536]`; `kv_a F8 [512,4096] → RMSNorm(1e-5)`; `kv_b BF16
  [32768,512]`; `o_proj F8 [4096,16384]`; scale 1/16 (L1149); zero-width `k_rot` split (L1193); cache = 512-d
  normalized latent (L1192–1199) ✓. Indexer: `wq_b[4096,1536]`, `wk[128,4096]`, `k_norm=LayerNorm(128,
  eps 1e-6, bias)` (L800), `weights_proj[32,4096]`, `softmax_scale=1/√128` (L802), `relu(·)` (L864), per-head
  weights ×1/√32 (L867), fp32 scoring (L863), pool = softmax(gate+ape[4,128])·k over 4 tokens, first real token
  anchor (L978–1005), select `min(512, #pools)` (L885), tail ≤3 (L905–907), pad to 2048+3 with −1 (L910–912),
  every layer own indexer (L1151–1152) — all exact.
- §6 MoE: fp32 router (L160), `sigmoid`, choice by `s+bias` (L162), n_group 1 ⇒ no grouping (L163–176), top-8
  (L177), weights = pre-correction `s` (L178), normalize (+1e-20) **then** ×2.5 (L179–182), shared expert added
  unweighted (L206), swiglu clamp ±10 (L102–103/138–140/1541–1542) — exact.

## FIX (spec text is wrong or misleading)

**F1. §4 "Weights (all bf16, no FP8)"** — false for two of the listed weights. Official header audit:
`q/k/v_proj`, `f_a/f_b/g_a/g_b`, `o_proj`, `conv1d` = **BF16**; but `A_log` and `dt_bias` = **F32**.
In the yamz pack (what we actually load) the KDA set is: `qkv_proj` EXL3-quantized; `conv1d` single fused
BF16 `[24576,1,4]`; `b_proj/f_a/f_b/g_a/g_b` **F16**; `A_log/dt_bias` F32; `o_norm` BF16 `[128]`.

**F2. §4 conv** — "checkpoint stores 3 separate convs; HF fuses them" is true of the **official** checkpoint
(`q/k/v_conv1d [8192,1,4]` each) but the **yamz pack ships one fused `conv1d [24576,1,4]`** and one fused
`qkv_proj [24576,4096]` (module defines 3 separate `q/k/v_proj`). The engine loader must either split or
treat as one fused GEMM/conv — math is identical. Spec should pin yamz names as the bring-up contract.

**F3. §3 hc dtypes** — "(fp32)" is only true of `base`/`scale`. Official `hc_fn` = BF16 (computed fp32 in
code); **yamz stores all six hc tensors F32** (turboderp/kyojin upcast). Loader: expect F32.

**F4. §4 o_norm eps** — spec omits it; it is `rms_norm_eps = 1e-5` (L638), **not** the class default 1e-6.

**F5. §5 indexer cache** — the packed per-position state is **257 elements** (k 128 + gate 128 + valid 1,
L841), not the 256 implied by the byte math. Spec's "512 B/pos" should read "514 B/pos bf16" (negligible,
but the layout must carry the valid channel; decode-time pools for a static ring will need it too).

**F6. §2/§5 vestigial config keys** — `indexer_rope_interleave: true` and `index_share_for_mtp_iteration:
true` exist in config but have **zero uses** in the pinned forward (grep-verified). The text path is truly
NoPE; document the keys so a config-parsing loader doesn't branch on them.

**F7. MTP (spec §1/§2) — the big gap.** The spec places "MTP on" in M2 but defines no MTP forward. The
pinned transformers file contains **no MTP computation at all** (layer-45 weights are load-ignored, L1391).
What the pack *does* contain: layer 45 = a full DSA-type layer (own indexer, 288-expert MoE) + `eh_proj
[4096,8192]` (proj over cat(e, h), bf16 official / EXL3 in shard) + `enorm/hnorm [4096]` + `shared_head
(= norm only)`. The draft/accept/verify semantics must be sourced from a pinned implementation —
llama.cpp #27917/#25980 (status unverified) or Yamz-Labs/kyojin (open source, `tools/glm`). **M2 is blocked
on obtaining + pinning that forward.** Also: kyojin's `mtp_eh_proj.st` (F16 unquantized eh_proj, 67 MB) and
`draft2s.st` (308 MB, two-stage draft head, kyojin-specific) are *auxiliary .st containers* — our safetensors
loader must skip them, and if MTP draft acceptance is low, promoting eh_proj to F16 (the .st copy) is a
free-quality knob for M3.

**F8. Vision tower in the bring-up pack.** Official and yamz both include `model.visual` (24-block ViT,
hidden 1024, patch 14; all unquantized bf16/f16 in yamz, ≈0.35 GB). Spec §1 "vision after M2" stands, but
the loader contract must say **skip `model.visual`** for text serving (and note the yamz pack is the current
source of vision weights if M2+ wants it).

## NOTE (no spec change; engine must know)

- **N1. Tie map is inert.** The modeling class declares `_tied_weights_keys = {lm_head.weight:
  embed_tokens.weight}` (L2155) but `tie_word_embeddings=false` at both config levels ⇒
  `get_expanded_tied_weights_keys` returns `{}` (modeling_utils L2488–2494). Both official and yamz ship a
  *separate* lm_head. `ref_glm` and the engine must use the separate lm_head (yamz's is EXL3-quantized).
  If a future zai config flip sets tie=true, HF silently re-ties — pin the config (spec already does ✓).
- **N2. Official FP8 layout** (for the D4 reference / any official load): F8_E4M3 + `weight_scale_inv`
  F32 at 128×128 blocks (e.g. `q_a_proj [1536,4096]` + `scale_inv [12,32]`); `activation_scheme: dynamic`;
  `modules_to_not_convert`: `attn_mha, attn_mqa, dt_bias, hyper_connection, lm_head, mapping_proj,
  embed, hc_*` — so in official: all KDA + all mHC + embed + lm_head are non-FP8; FP8 = dense-MLP
  projections, MLA (q_a/q_b/kv_a/o), routed experts, shared expert.
- **N3. yamz quantization policy (README):** expert layers 29–44 from turboderp's **3.05 bpw** pack, the
  rest **2.05 bpw** (per-layer mix ✓ spec §0); one short scale-vector tuning stage against official FP8 on
  526 rows; quality vs FP8: KLD 0.151, top-1 89.31% (30,720 held-out tokens, greedy). Below our M3 bar
  (top-1 ≥ 0.93) ⇒ the per-expert-allocated own pack remains the plan; yamz = bring-up only.
- **N4. Sampling card (yamz README):** temp 1.0 / top-p 0.95, no rep-penalty; "greedy not recommended" for
  serving. Gates (md5, KLD, top-1) should use **greedy** for determinism (yamz's own numbers do); the
  "Q4-class intelligence" bar should be measured at card sampling.
- **N5. yamz unquantized set (full, from headers):** embed BF16; model.norm BF16; per layer: input/post
  layernorm BF16, hc ×6 F32, MoE `gate.weight` **F16** + bias F32 (43 = 42 MoE + MTP), KDA: A_log/dt_bias
  F32, b/f_a/f_b/g_a/g_b F16, conv1d BF16, o_norm BF16; DSA: q/kv_a_layernorm BF16, **kv_b_proj F16
  [32768,512]**, indexer: wk/weights_proj/gate F16, k_norm F16, **ape F32**; MTP: enorm/hnorm/shared_head
  BF16. (wq_b, q_a/q_b/o_proj, qkv_proj, all experts, lm_head, eh_proj = EXL3.) 1,186 unquantized logical
  tensors total; ≈1.38 B unquantized params (HF metadata: 713M BF16 + 632M F16 + 36M F32).
- **N6. MTP layer is DSA-type** (19 unquantized self_attn tensors = the DSA template) ⇒ M2's "MTP on" also
  needs the DSA indexer running for layer 45 (or a deliberate simplification — the kyojin/llama.cpp source
  will say; capture it in the pinned MTP forward, F7).
- **N7. yamz tensor naming** carries the `model.language_model.*` prefix (HF multimodal wrapper) — the
  engine's name map must include `model.language_model.layers.N...` → engine layer N.
- **N8. Kyojin reference numbers** (Ryzen AI Max+ 395, 128 GB — *not* our PS5): decode 26–37 tok/s with
  MTP-2-drafts, flat to 500K ctx; prefill ~570–650. Useful sanity anchors only; our PS5 paper number stays
  ~23 (I/O-bound, PIVOT §4.3).

## Spec edits to apply (for the peer / spec owner)

1. §4: replace "(all bf16, no FP8)" with the F1 dtype table; pin yamz fused `qkv_proj`/`conv1d` names (F2).
2. §3: fn BF16(official)/F32(yamz); base/scale F32 (F3). Add o_norm eps 1e-5 (F4).
3. §5: 514 B/pos indexer cache incl. valid channel (F5); note vestigial keys (F6).
4. New §8 "MTP": source-pin the forward (F7); eh_proj promotion knob; skip `.st` files (F7).
5. New §9 "Loader contract": skip `model.visual` (F8); `model.language_model` prefix (N7); separate lm_head (N1).
6. New §10 "Sampling/gates": greedy for gates, card values for serving (N4).
