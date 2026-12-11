# GLM-5.3-Flash: exact forward spec + product-first build plan (2026-11-16)

Source of truth (pinned):
- weights/config: `zai-org/GLM-5.3-Flash` @ `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` (FP8 block-scaled, 62 shards, 76,108 tensors)
- forward: `transformers` `src/transformers/models/glm5_next/modeling_glm5_next.py` @ `59cbf794d21998903bf693809e1a98481d4a7283`
- bring-up pack: `yamz-labs/GLM-5.3-Flash-EXL3-Yamz` (EXL3 2.05/3.05 mix, 12 shards, 93.3 GiB)

Line numbers below refer to that modeling file. Everything here is read from source, not inferred.

## 1. Product-first order (owner directive 2026-11-16: "start at the product")

| milestone | done when | where |
|---|---|---|
| **M0 foundation** | `ref_glm.py` reproduces HF logits on a short prompt (CPU, layer-major, shards streamed into RAM); `runtime-glm/` forked from `runtime-ds/` builds | PC |
| **M1 first served chat** | GLM-5.3-Flash answers a chat through `ps5lm_server.py` on the PS5, correct text, any speed; logits md5 + KL vs `ref_glm` recorded once | PS5 |
| **M2 usable** | MTP on, cache-aware routing on, pool sized; one served tok/s number from `dash.jsonl` | PS5 |
| **M3 iterate** | speed/quality levers one at a time (per-expert alloc pack, mirrors, REAP), each = one md5 + one speed number | PS5 |

No probes or extra test runs between milestones (owner rule). Vision input is after M2.

## 2. Model shape (config.json `text_config`)

- 45 decoder layers + 1 MTP layer (index 45, ignored by HF forward: `_keys_to_ignore_on_load_unexpected`, L1391)
- `layer_types`: KDA (`linear_attention`) at 34 layers, DSA (`deepseek_sparse_attention`) at 11: **3, 7, 11, ..., 43** (every 4th)
- `mlp_layer_types`: dense at layers 0-2 (`intermediate_size` 12288), MoE at 3-44
- hidden 4096, vocab 154,880, `rms_norm_eps` 1e-5, untied `lm_head`, eos `[154820, 154827, 154829]`
- **No RoPE anywhere** (`qk_rope_head_dim` 0, `position_embeddings=None` "Key change using NoPE", L1515)

## 3. mHC residual (L219-338, L1303-1352) — 4 streams

State per token is `[4, 4096]` (bf16). Embedding is broadcast to all 4 streams (L1506).
Each layer has two HC units (`hc_attn_*`, `hc_ffn_*`), each: `fn [24, 16384]`, `base [24]`, `scale [3]` (fp32).

```
x = flatten(streams)                      # [16384], fp32
x = x * rsqrt(mean(x^2) + 1e-5)           # UNWEIGHTED rmsnorm (eps = rms_norm_eps)
y = fn @ x                                # [24] = pre 4 | post 4 | comb 16
pre  = sigmoid(y_pre  * s0 + b_pre) + 1e-6
post = 2 * sigmoid(y_post * s1 + b_post)
comb = softmax(y_comb.view(4,4) * s2 + b_comb, dim=-1) + 1e-6
comb = comb / (colsum(comb) + 1e-6)                     # once
repeat 19x: comb /= rowsum+1e-6 ; comb /= colsum+1e-6   # hc_sinkhorn_iters 20 => 1 + 19
block_in  = sum_i pre[i] * streams[i]                   # -> RMSNorm(weighted) -> attn or mlp
streams'  = post[:,None] * block_out[None,:] + comb^T @ streams
```
Final head: **unweighted mean of the 4 streams** (unlike DS-V4's weighted head, L333-337), then `model.norm`, `lm_head`.

Dtype note: `post`/`comb` are cast to the activation dtype (bf16) before the combine (L1339).

## 4. KDA layers (L340-770) — 64 heads x 128

Weights (all bf16, no FP8): `q_proj,k_proj,v_proj [8192,4096]`, `q/k/v_conv1d [8192,1,4]` (checkpoint stores 3
separate convs; HF fuses them into one depthwise conv over `cat(q,k,v)`), `f_a_proj [128,4096]`, `f_b_proj [8192,128]`,
`dt_bias [8192]`, `A_log [64]`, `b_proj [64,4096]`, `g_a_proj [128,4096]`, `g_b_proj [8192,128]`, `o_norm [128]`,
`o_proj [4096,8192]`.

```
q,k,v = silu(causal_depthwise_conv4(proj(x)))     # conv state: 3 x 8192 x 3 per layer
g    = -5 * sigmoid( exp(A_log[h]) * (f_b(f_a(x)) + dt_bias) )   # per head AND per channel: [64,128], in (-5, 0)
beta = sigmoid(b_proj(x))                          # [64]
q,k  = l2norm(q), l2norm(k)   # x / sqrt(sum x^2 + 1e-6)  (sqrt-then-divide, FLA form, L452-460)
q   *= 1/sqrt(128)
# recurrent (decode), fp32 state S [64,128(k),128(v)]:
S = S * exp(g)[..., None]            # channel-wise decay on the k axis  <- the only difference from GDN
delta = (v - S^T k) * beta
S = S + k ⊗ delta
o = S^T q
out = o_proj( rmsnorm_w(o, o_norm) * sigmoid(g_b(g_a(x))) )      # gated norm in fp32 (L375-394)
```
State per sequence: 34 x 64 x 128 x 128 x 4 B = **142.6 MB fp32** (+ conv 34 x 3 x 8192 x 3 x 2 B = 5 MB).
Prefill: chunked form (L518-615, chunk 64) must match the recurrent form; the oracle uses the HF chunk path.

GDN mapping: Qwen GDN's decay is one scalar per head; KDA's is a 128-vector per head applied along the key axis.
`runtime/` GDN kernels become KDA by replacing `S *= exp(g_h)` with a per-row scale `S[i,:] *= exp(g[h,i])`.

## 5. DSA layers (L773-1278) — MLA without RoPE + pooled indexer

MLA weights: `q_a_proj [1536,4096]` (FP8) -> `q_a_layernorm` -> `q_b_proj [64*256,1536]` (FP8);
`kv_a_proj_with_mqa [512,4096]` (FP8) -> `kv_a_layernorm`; `kv_b_proj [64*(256+256),512]` (bf16); `o_proj [4096,64*256]` (FP8).
Attention: 64 heads, qk dim 256 (all "nope"), v dim 256, scale 1/16, softmax over the indexer-selected keys only.
**KV cache per position = the 512-wide normalized latent** (absorb `kv_b_proj` into q and o for decode, as in DS).

Indexer (`index_n_heads` 32, `index_head_dim` 128, `index_topk` 2048, `index_kpool` 4, all layers `full`, no sharing):
```
q_i   = wq_b(q_resid)                       # [32,128], q_resid = q_a_layernorm(q_a_proj(x))
k_i   = LayerNorm(wk(x))                    # [128], LayerNorm with bias, eps 1e-6
gate  = index_kpool_compress_gate @ x       # [128]   (cached per token with k_i)
pool p = 4 consecutive tokens from the first real token; only COMPLETE pools are candidates
pool_key = sum_t softmax_t(gate_t + ape[t]) (per channel) * k_t      # ape [4,128]
score = sum_h (weights_proj(x)[h] / sqrt(32)) * relu(q_i[h] . pool_key / sqrt(128))
select top min(512, #pools) pools -> their 4 tokens each, + always the incomplete tail (<= 3 tokens)
```
Indexer cache per position: k 128 + gate 128 (bf16) = 512 B. Per position over 11 DSA layers:
latent 1 KB + indexer 0.5 KB = **~16.5 KB bf16** (~8 KB at int8 latent), before any engine quantization.
Below 2,048 visible tokens everything is selected (dense attention): M1 can skip the indexer for short prompts and
still be exact; the indexer becomes load-bearing above 2k context.

## 6. MoE (L86-207)

288 routed experts, top-8, + 1 shared expert (`moe_intermediate_size` 2048). Router fp32:
`s = sigmoid(W x)`; choose top-8 by `s + e_score_correction_bias` (n_group 1 = no grouping); weights = `s` of the chosen,
normalized to sum 1, then x 2.5. SwiGLU with clamps: `gate <= 10`, `-10 <= up <= 10` (dense MLP and experts alike).

## 7. What exists already (reuse map)

| need | existing code | change |
|---|---|---|
| mHC | `runtime-ds/shaders/ds_hc.comp` (branch `ds/v41-flash`) | head = plain mean; check Sinkhorn order (col first) |
| MLA decode/prefill attention | `ds_attn.comp`, `ds_attn_hg.comp` (S37 race-fixed) | DS-V4.1 dims -> 64 x 256 nope, latent 512, no rope |
| indexer scoring + top-k | `ds_iscore.comp`, `runtime/shaders/idx_select.comp` (radix select, S33) | add 4-token pool compression + tail |
| EXL3 experts, slot cache, streamer, session store, lowmem | `runtime-ds/` + `runtime/` | geometry 4096 x 2048, 288 experts |
| gated delta rule | `runtime/` GDN kernels | per-channel decay (section 4) |
| server, dash | `runtime/tools/ps5lm_server.py`, `ps5lm_dash.py` | GLM chat template (`chat_template.jinja`), XML tool calls |
| CPU oracle | `runtime-ds/tools/s36/ref/ref_ds41.py` (layer-major, HTTP-streamed shards) | `ref_glm.py`: same harness, HF module code |

## 8. The yamz EXL3 pack (read from its `quantization_config.json` + index, repo sha `e1c5c975`)

- exllamav3 1.4.4, codebook **`mul1`** (multiplier 0x83DCD12D = the engine's existing decoder, `exl3_common.glsl`)
- K per tensor (trellis last dim / 16): routed experts **K=2 at layers 3-28, K=3 at layers 29-44** (splice: td205 + td305
  experts for L29-44), MTP layer 45 experts K=2; trunk (q_a, q_b, kv_a, KDA `qkv_proj` fused, `o_proj`, indexer `wq_b`,
  shared experts) **K=4**; dense MLP layers 0-2 K=3; `lm_head` **K=5**
- unquantized (bf16/fp32, stored as-is): embed, all norms, hc fn/base/scale, router `mlp.gate` + bias, `kv_b_proj`,
  KDA `b_proj`, `f_a/f_b_proj`, `g_a/g_b_proj`, `dt_bias`, `A_log`, convs, indexer `wk`, `k_norm`, `weights_proj`,
  `index_kpool_compress_*`
- KDA q/k/v are ONE fused EXL3 `qkv_proj` (in 4096, out 3 x 8192) in this pack (official checkpoint: separate)
- integer-K decode (KH = 2K = 4, 6, 8, 10) is the existing generic path of `exl3_common.glsl` (valid for K <= 7:
  8 windows span 7K+16 bits <= the 96-bit word triple); only the GLM expert slot offsets are new (a `glm_exl3.glsl`)
- expert slot: 12 tensors {down,gate,up}.{suh,svh,mul1,trellis}; K=2 ~6.0 MiB, K=3 ~9.0 MiB (+ headers, 4 KiB aligned)
- repack: `runtime-glm/tools/glm/pack_glm.py SRC OUT PREFIX` (local shards -> `.pack` + `.txt` + `.json` +
  `_nonexpert.safetensors`; slot order taken from the files and asserted)
- names/dtypes in the yamz pack (shard headers): it uses the **transformers names**, not the release's: KDA has ONE
  `conv1d.weight` [24576,1,4] bf16 (q|k|v) and ONE `qkv_proj`; `f_a/f_b/g_a/g_b/b_proj`, router `mlp.gate.weight`,
  `kv_b_proj` [32768,512], indexer `wk`/`weights_proj`/`k_norm`/`compress_gate` are **float16** (not bf16);
  `A_log`, `dt_bias`, `hc_*`, `e_score_correction_bias`, `compress_ape` fp32; norms + embed bf16; suh/svh fp16

## 9. M1 engine (runtime-glm, uncommitted, not yet compiled)

`include/ps5lm/glm_engine.hpp` + `src/glm_decode.cpp`: decode path only, host routing, dense attention over all cached
latents (exact <= 2051 tokens), absorbed MLA (`W_kb^T q` and `W_v o` per head, fp16 matvecs) through `ds_attn` with a
-inf sink, KDA = `gdn_conv` (24576 ch) + `kda_step`, mHC = `glm_hc` + `ds_ops` 2/3, experts = `glm_{had_in,act,combine}`
+ `exl3_xmv_k2/k3`. New/forked shaders: `kda_step`, `glm_hc`, `glm_had_in`, `glm_act`, `glm_combine`, `glm_exl3.glsl`,
`ds_mv` FMT 2 (fp16). Validation = `glm_decode --ids-file --dump` logits vs `tools/glm/ref_glm.py` (KL + top-1).

## 10. Review fixes (peer review `docs/GLM53-SPEC-REVIEW.md` F1-F8, N1-N8; all accepted)

- dtypes: official KDA projections bf16, `A_log`/`dt_bias` F32; official `hc_fn` bf16 (fp32 math) but yamz stores all six
  hc tensors F32 (section 3's "fp32" holds for what we load). `o_norm` eps = `rms_norm_eps` 1e-5 (not the class default).
  The M1 loader asserts these at load time (`glm_engine.hpp` `raw(..., dtype)` / `linq(..., K)`).
- indexer cache = 257 elements per position (k 128 + gate 128 + valid 1): **514 B/pos bf16**, not 512.
- `indexer_rope_interleave` and `index_share_for_mtp_iteration` are vestigial in the pinned forward: never branch on them.
- **MTP is not in the pinned transformers forward** (layer 45 load-ignored). Layer 45 = a DSA-type layer (own indexer,
  288-expert MoE) + `eh_proj [4096, 8192]` over cat(e, h) + enorm/hnorm + shared_head norm. M2 MTP needs a pinned source
  (llama.cpp or Yamz-Labs/kyojin `tools/glm`); `mtp_eh_proj.st` (F16 eh_proj) is a free quality knob.
- loader contract: skip `model.visual` and the `.st` side files for text serving; `model.language_model.` prefix; use
  the separate (EXL3) `lm_head` (the declared tie map is inert with `tie_word_embeddings=false`).
- gates use greedy (md5 / KL / top-1); serving uses the yamz card sampling (temperature 1.0, top_p 0.95).
