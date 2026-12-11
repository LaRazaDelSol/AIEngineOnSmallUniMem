# GLM-5.3-Flash kernel specs — implementation contract (2026-11-16, GLM agent)

For the peer's `runtime-glm/` implementation. Everything here is source-verified (pinned transformers
`59cbf794` modeling file, pinned zai config `46a050be`, yamz pack headers) — line refs are to the
modeling file; dtypes in §5 are the **yamz bring-up pack** values. Correctness reference = `ref_glm`
(CPU, exact forward); kernels must match it (bit-exact in fp32 regions, ≤ bf16-noise in bf16 GEMMs per
the project's existing S33/S37 bar).

## 1. Forward skeleton (per token; 45 layers + optional MTP 45)

```
x = embed(ids)                      # bf16 [4096]
streams = broadcast(x, 4)           # [4, 4096] bf16
for L in 0..44:
    streams, topk = decoder_layer(L, streams)     # §2 (mHC around attn+mlp)
h = mean(streams, dim=0)            # unweighted, spec §3
h = RMSNorm(h, eps 1e-5, weight)    # model.norm
logits = lm_head(h)                 # separate (untied) EXL3 GEMM, [154880]
```

decoder_layer (source L1302–1352):
```
residual = streams                                   # [4,4096] bf16
post, comb, h1 = hc_unit(attn_hc, streams)           # §2: fp32 inside, collapse
h1 = RMSNorm(h1, eps 1e-5, input_layernorm.w)
h2 = self_attn(L, h1, residual?)  →                  # KDA §3 or DSA §4 (residual is NOT added here;
out = h2                                            # the hc combine below plays the residual role)
streams = post⊗out  +  combᵀ·residual               # post/comb cast to bf16 FIRST (L1339)
   (repeat for mlp with ffn_hc, L1343–1350)
```
Note vs DS-V4: there is **no plain residual** — the mHC combine *is* the residual path. The `residual`
tensor is the pre-block stream state; blocks see only the collapsed `h1`.

## 2. mHC unit (attn_hc / ffn_hc; source L272–330)

Per unit, per token:
```
y_in = streams.view(16384)                  # fp32
y_in = y_in * rsqrt(mean(y_in²) + 1e-5)     # unweighted RMSNorm (eps = rms_norm_eps), fp32
w = fn(y_in)                                # [24] = pre 4 | post 4 | comb 16 ; fn F32 [24,16384]
pre  = sigmoid(w[0:4]   · scale[0] + base[0:4])   + 1e-6
post = 2·sigmoid(w[4:8]  · scale[1] + base[4:8])
comb = softmax(w[8:24].view(4,4) · scale[2] + base[8:24].view(4,4), dim=-1) + 1e-6
comb = comb / (colsum + 1e-6)               # dim -2
repeat 19×: comb /= (rowsum + 1e-6); comb /= (colsum + 1e-6)   # sinkhorn 20 = 1 + 19, col-first
collapse = Σ_i pre[i]·stream_i               # fp32 sum, then → bf16
```
All 28 hc params per unit computed in **fp32** (source L301–304, L329); `post`/`comb` cast to bf16 before
the combine (L1339). 2 units × 46 layers (incl. MTP). Params: fn [24,16384] F32, base [24] F32, scale [3]
F32 (yamz keeps all F32; official fn was BF16 — irrelevant, engine computes fp32).
Vulkan: per token this is a 16384→24 GEMM + 20 small 4×4 iterations — a single small dispatch per unit is
fine; the sinkhorn is 20 iterations of row/col reductions over 16 values (warp-level).

## 3. KDA (34 layers; source L633–770)

Weights (yamz): `qkv_proj` EXL3 [24576,4096] (split into q/k/v [8192,4096] or run fused — engine's
choice, math identical); `conv1d` BF16 [24576,1,4] **single fused depthwise** (official had 3 separate —
loader map, spec review F2); `f_a` F16 [128,4096] → `f_b` F16 [8192,128]; `g_a` F16 → `g_b` F16; `b_proj`
F16 [64,4096]; `dt_bias` F32 [8192]; `A_log` F32 [64]; `o_norm` BF16 [128] (eps **1e-5**); `o_proj` EXL3
[4096,8192].

Per token (decode), all in fp32 unless noted:
```
q,k,v = silu( depthwise_conv4(x, conv1d, state=conv_buf[24576,3], causal) )   # bf16 out, 3 slices
g = -5 · sigmoid( exp(A_log.view(64,1)) · ( f_b(f_a(x)) + dt_bias ).view(64,128) )  # [64,128], in (−5,0)
β = sigmoid(b_proj(x))                        # [64] per-head scalar
q,k = l2norm(q,k, eps 1e-6)                   # x/√(Σx²+1e-6), sqrt-then-divide, FLA form
q = q · (128^-0.5)
S  = S · exp(g)[…,None]                       # S [64,128k,128v] fp32; per-channel decay on k axis
Δ  = (v − (S·k[...,None]).sum(-2)) · β[...,None]
S += k.unsqueeze(-1) · Δ.unsqueeze(-2)
o  = (S · q[...,None]).sum(-2)                # [64,128]
out = o_proj( RMSNorm(o, eps 1e-5, o_norm.w).to(fp32) · sigmoid(g_b(g_a(x))) )  # fp32 gate+norm (L386–394)
```
State per sequence: recurrent S fp32 [64,128,128] = 4 MB/layer × 34 = **142.6 MB**; conv buf [24576,3]
bf16 = 147 KB/layer × 34 ≈ 5 MB. (GPU-resident; the S37 race fixes for the DS GDN analogue apply.)
Prefill: chunk-64 form (source L518–615) — `g.cumsum` intra-chunk, `decay_mask=exp(g_j−g_i)` upper-tri,
state carry `S·exp(g_last) + (k·exp(g_last−g))ᵀ v_new` (L603–606). `ref_glm` uses the HF chunk path as
oracle (spec §4); kernels must match it.

## 4. DSA (11 layers @ 3,7,…,43 + MTP layer 45; source L773–1278)

Weights (yamz): `q_a_proj` EXL3 [1536,4096] → `q_a_layernorm` BF16 [1536] (eps 1e-5) → `q_b_proj` EXL3
[16384,1536]; `kv_a_proj_with_mqa` EXL3 [512,4096] → `kv_a_layernorm` BF16 [512] (eps 1e-5);
`kv_b_proj` **F16 [32768,512]** (k 16384 rows | v 16384 rows — NoPE, zero rope width); `o_proj` EXL3
[4096,16384]; indexer: `wq_b` **EXL3** [4096,1536], `wk` F16 [128,4096], `k_norm` F16 [128]+bias,
`weights_proj` F16 [32,4096], `ape` **F32** [4,128], `gate` F16 [128,4096].

Per token (decode):
```
latent = kv_a_layernorm( kv_a(x) )            # [512] — THIS is the KV cache entry (bf16)
k, v   = kv_b( latent ).split(16384)          # [64,256] each   (or absorbed, below)
q  = q_b( q_a_layernorm( q_a(x) ) )            # [64,256]
# attention over INDEXER-SELECTED keys, scale 1/16:
idx = indexer(x, q, latent-cache…)             # §5  → [≤2048+3] token positions, −1 padded
attn = softmax( q · K(idx)ᵀ / 16 ) · V(idx)    # K,V gathered via kv_b (or absorbed)
out = o_proj( attn.view(16384) )
```
**Decode absorption** (as in DS, spec §5): precompute `q̄ = q_b·Wk_nopeᵀ` [512,1536] per layer (Wk_nope =
kv_b rows 0:16384, i.e. [16384,512]ᵀ) and `Ō = Wv_nopeᵀ·o_proj`? — **NO**: attention output is
`Σ softmax(q·Kᵀ/16)·V`; absorb V-side into o: `o' = o_proj·Wv` [4096,512]ᵀ… do the standard DS pair:
q-side absorbs the K half, o-side absorbs the V half; both absorbed matrices are F16-resident
(kv_b is unquantized F16 — absorption is cheap and keeps the per-token path off the latent-decode GEMM).
Then per token: `s = q̄·latent /16` [512→ per selected… ] — i.e. **one [512]-dot per selected key** instead
of 16384: 32× less FLOPs than unabsorbed gather-attention; the indexer-selected set (≤2051 keys) is fed as
a gather list. Prefill (no absorption benefit): full kv_b decode of the chunk + standard MLA attention.
Cache: latent [512] bf16 = 1 KB/pos (int8 option per PIVOT §4.4 for M3).

## 5. Indexer contract (source L775–1010; per DSA layer, own copy — no sharing)

Per token, appended to a packed ring [**257**] (spec review F5): `k = k_norm(wk(x))` F16 [128] ·
`gate = gate_proj(x)` F16 [128] · `valid` 1 (bf16 bit). Cache read for scoring:
```
pools = pool(tokens since first real token, 4 at a time)        # [P,4] indices; first_key = argmax(valid)
logits = gate[pool] + ape                                       # fp32 [P,4,128], ape [4,128] F32
pool_key = Σ_t softmax_t(logits) · k[pool_t]                    # probs cast bf16 before Σ (L1002), [P,128]
score = relu( (q_i·1/√128) ⊗ pool_keyᵀ )  [32,P] fp32          # q_i = wq_b(q_resid), q_resid = q_a_layernorm(q_a(x))
idx_score = Σ_h weights_proj(x)[h]·(1/√32)·score[h]             # [P] fp32
select = top- min(512, P) pools, masked by (pool complete ∧ last-token visible)
out = selected pools → 4 tokens each (= min(2048, …)) ; then append visible tail (≤3) ; pad −1 to 2051
```
Visibility/causality: `visible = causal(kv_pos ≤ q_pos) & valid` (L931–935); a pool is candidate only if
its **last** token is visible (L877). **< 2048 visible tokens ⇒ dense**: skip selection, attend to all
visible (exact; spec §5). Static/padding edge cases (L868–882, L988–997) must be reproduced for the
session-store ring (pad slots exist): `first_key` anchor, `pool_valid.any(0)` pruning, −1 conventions.

## 6. MoE router + experts (42 layers + MTP; source L155–207)

```
s = sigmoid( (x·W_gateᵀ) f32 )              # [288]; W F16 [288,4096]
choice = top8( s + e_score )                 # e_score F32 [288], static per layer
w = s[choice] ; w /= Σw + 1e-20 ; w *= 2.5
y = Σ w_i · expert_i(x)  +  shared(x)        # experts EXL3 (2.05, or 3.05 for layers 29–44 in yamz)
```
Expert = SwiGLU [2048 intermediate], EXL3 GEMM per (x → 3 mats), clamp ±10 **inside** each expert
(source L102–103 — the engine's existing EXL3 expert path already clamps per S33; verify the clamp
location matches: gate≤10, −10≤up≤10, before silu·up? source: `gate.clamp(max=10); up.clamp(min=-10,max=10)`
then `act(gate)·up` ✓). Shared expert (1, [2048]) = EXL3, added unweighted, **pinned in pool** (PIVOT §4.2).
Routed experts go through the slot cache / streamer (existing runtime-ds machinery; geometry 4096×2048×3,
288/layer, 42 layers + MTP 288 — pool sizing per GLM53-ROUTING-REPLAY §4).

## 7. MTP layer 45 (M2; forward source = pending pin — spec review F7)

Layer 45 = DSA-type (own indexer, §4/§5 apply) + MoE (§6) + MTP head: `enorm`/`hnorm` RMSNorm [4096]
over (e_t, h_t) pair → `eh_proj` [4096,8192] (EXL3 in shard; F16 copy in `mtp_eh_proj.st` if acceptance
is low) → draft logits. The draft/verify/accept loop semantics come from the pinned source (llama.cpp
#27917 / kyojin `tools/glm`) — **do not invent**: the acceptance accounting (speculative `spec=3, pld=4`
S24-style) must match that source exactly. MTP experts (288) are *additional* pool residents — decide
pin-vs-pool with the routing replay (trace the layer-45 router too, GLM53-ROUTING-REPLAY §1).

## 8. Per-sequence memory budget (PS5, served)

| item | bytes/seq | notes |
|---|---|---|
| KDA recurrent S | 142.6 MB | fp32, GPU-resident, fixed |
| KDA conv buf | 5 MB | bf16 [24576,3]×34 |
| DSA latent KV | 1 KB/pos × 11 | bf16 (5.6 KB/pos all 11… = 11×1024 B) |
| DSA indexer packed | 514 B/pos × 11 | k+gate+valid, bf16 |
| mHC streams | 32 KB | [4,4096] bf16, per active position |
| MTP (if on) | +1 layer of DSA+indexer+expert pin | ≈ +1.6 KB/pos + eh_proj F16 67 MB |

11×(1024+514) ≈ 17 KB/pos ⇒ 262K ctx ≈ 4.5 GB, 1M ctx ≈ 17.6 GB — **over the 16 GiB card**; the
context/pool/KV-quant trade-off knob is M3 (int8 latent halves the KV term; PIVOT §4.4/§9-9). At M1:
262K int8-latent + reduced pool is the expected first usable config.

## 9. Naming/dtype map for the loader (yamz bring-up pack)

| engine | yamz safetensors | dtype | official (reference) |
|---|---|---|---|
| embed | `model.language_model.embed_tokens.weight` | BF16 | BF16 |
| lm_head | `lm_head` (+EXL3 companions) | EXL3 | BF16 (separate, untied N1) |
| kda.{q,k,v} | `…self_attn.qkv_proj` [24576,4096] | EXL3 | 3× BF16 |
| kda.conv | `…self_attn.conv1d.weight` [24576,1,4] | BF16 | 3× BF16 |
| kda.{fa,fb,ga,gb,b} | … | F16 | BF16 |
| kda.{A_log,dt_bias} | … | F32 | F32 |
| kda.o_norm | … | BF16 (eps 1e-5) | BF16 |
| kda.o_proj | … | EXL3 | BF16 |
| mla.q_a / q_b | … | EXL3 | F8 + scale_inv |
| mla.q_a_ln / kv_a_ln | … | BF16 (eps 1e-5) | BF16 |
| mla.kv_a | … | EXL3 | F8 + scale_inv |
| mla.kv_b | … | **F16** | BF16 |
| mla.o_proj | … | EXL3 | F8 + scale_inv |
| idx.{wk,weights_proj,compress_gate} | … | F16 | BF16 |
| idx.k_norm {w,b} | … | F16 (LayerNorm 1e-6) | BF16 |
| idx.wq_b | … | **EXL3** | BF16 |
| idx.ape | … | **F32** | BF16 |
| hc.{fn,base,scale} ×2 | … | F32 | fn BF16, b/s F32 |
| mlp.gate.weight / e_score | … | F16 / F32 | BF16 / F32 |
| experts.* / shared.* | … | EXL3 (2.05; 3.05 layers 29–44) | F8 + scale_inv |
| MTP eh_proj / enorm / hnorm / shared_head | `layers.45.…` | EXL3 / BF16 | BF16 |
| visual.\* | `model.visual.…` (663 tensors) | bf16/f16 | — | **SKIP (F8)** |
| — | `mtp_eh_proj.st`, `draft2s.st`, `zai/` | — | — | ignore .st (F7) |

Prefix map: `model.language_model.layers.N.…` → layer N (N7). EXL3 companions per tensor: base(I16) +
I32 + F16 scale(s) + `.mul1` + `.trellis` — the engine's existing EXL3 reader (runtime-ds) handles this;
per-expert slot geometry = 4096×2048×3.

## 10. Existing-kernel fit (reviewed 2026-11-16 against the spec + modeling source)

Kernels of the runtime-ds fork checked; diffs are small and bounded. Correctness ref for all of them is
`ref_glm` (modeling math), not mutual bit-matching.

- **`ds_hc.comp` (mHC coefficients) — GLM-ready with constants only.** Sinkhorn order verified identical:
  col-normalize once, then (row; col) × (iters−1) (kernel L48–63 ↔ modeling L322–325) — spec §7's
  "check col first" = confirmed, no change. Diff: 20480→16384 (hidden 5120→4096; `fn [24,16384]` is F32
  in yamz ✓ kernel already reads F32); host push eps 1e-5 / hc_eps 1e-6 / iters 20. GLM final head =
  plain unweighted mean (DS-V4's weighted head changes in the combine/head step, not here).
- **`gdn_step.comp` → `kda_step` — one math change + layout.** (a) per-head scalar decay → **per-channel
  `decay[kk] = exp(g[h*128+kk])`** applied in both the S·k pass and the update (L40/51); `g[8192]` is
  precomputed by a small pass (`-5·sigmoid(exp(A_log[h])·(f_b(f_a(x))+dt_bias))`). (b) 48 v-heads GQA 3:1
  → **64 heads, GQA 1:1** (`kh = h`). (c) conv/proj layout 10240 → **24576** (q|k|v each 64×128); g comes
  from f_a/f_b, not the in_proj tail; `o_norm` eps 1e-5. l2norm (sqrt-then-divide, eps 1e-6) and the
  4-way k-split reduction carry over unchanged. `gdn_conv/convb/stepb`: channel counts only.
- **`ds_attn.comp` / `ds_attn_hg.comp` → GLM DSA.** DS assumes K==V (one 512-d latent row, MQA). GLM has
  K≠V (latent 512 → k 256 | v 256/head), **but with decode absorption the shape is DS's again**: score
  `q̄[512]·latent[512]`, accumulate `Σp·latent[512]`, one output GEMM `o_proj·Wv [4096,512]` — so the
  absorbed decode reuses the existing 512-d accumulator/softmax structure with a different `q̄` and final
  GEMM. Prefill prefers the same absorbed form (one latent row read per key); the expanded K≠V path (stage
  k+v separately, q 256/d, scale 1/16, no sink — NoPE) is the cross-check variant.
- **`ds_iscore.comp` → GLM pool scorer — numerics change.** (a) **drop the bf16 roundings** (modeling
  L863–868 is all fp32; DS's model was bf16 — the FP4/`bf16r` staging in the kernel is a DS-specific
  match, not a GLM one). (b) add `× 1/√128` before the relu (L864) and `× 1/√32` on the head weights
  (L867). (c) input rows = **pool_keys [P,128]** from a new pool-reduce kernel (softmax(gate+ape[4,128])·k
  over 4-token groups anchored at the first real token, off the packed [k|gate|valid] ring §5), so
  P = ceil(n/4) — the S33 radix `idx_select` then picks min(512, P) pools; host expands 4×, appends the
  ≤3-token tail, pads −1 to 2051 (§5).
- **GEMM families (`ds_moe_b`, `exl3_*`)**: format-identical; geometry pushed by host (4096×2048×3
  experts, 288/layer, yamz slot 6.45 MB). `ds_exl3.glsl` I16/I32/F16 companions = the pack layout §9.
