# GLM-5.3-Flash on the Qwen flash engine — step-by-step port plan (2026-11-17)

Owner directive: fork the Qwen flash engine (`runtime-glm/include/ps5lm/flash_engine.hpp`, 53-58 tok/s served), bring every
mechanism over, fit GLM in, specialize everything to GLM, use all of the machine. Implement first, test after.
Both engines were read in full for this plan (flash_engine.hpp 5,157 lines, glm_engine.hpp 1,856 lines).

## 0. Baseline (from the served dash.jsonl, no downtime)

Served now: `glm_decode --serve --route-bias 0.3 --prefetch 6 --chunk 256 --max-ctx 2051 --tier /dev/ps5lowmem`.
Last served requests: gen 11.7-13.2 tok/s, hit 0.975, GPU+gate 71.7-77.7 ms/token, host I/O wait 15.4-23.6 ms/token,
prefill 8.3-34 tok/s. **Every long answer is cut at prompt + completion = 2,048 tokens** (21 + 2,027, 1,027 + 1,021):
the dense-only DSA path caps the context at 2,051.

Memory now (console, MemTotal 14.15 GiB + 0.5 GiB VRAM carve + 1,008 MiB lowmem):
trunk 4.55 GiB, pool 7.41 GiB (1,061 slots), KDA state 136 MiB, **MemAvailable 1.0 GiB idle**, VRAM carve 162 MiB idle.
Qwen ran a 11.25 GiB pool with 256 MiB reserve on the same console.

## 1. What the Qwen engine has that the GLM engine does not (verified in code)

| mechanism (flash_engine) | GLM engine today | effect |
|---|---|---|
| gate A / gate B per layer: resident experts' gate/up/act/down run (HITS) while misses stream (S15/S17 `hits_down`) | one gate after ALL 8 experts are ready | the miss latency is not overlapped with the resident experts' compute (routed experts = 18 ms GPU/token) |
| router + top-k on the GPU, mailbox = ids[16] + weights[16] (topk.comp, router2 fused with the depth-1 predictor) | GPU writes 288 logits x 2-3 rows to uncached memory, host does sigmoid + 8 x 288 selections | host time + uncached reads on the critical path every layer |
| argmax on the GPU (argmax.comp) | host scans 154,880 logits every token | ~0.2 ms/token |
| trained depth-d predictors (pred_d{d}_l{l}.bf16, S15/S17: precision@10 0.63 -> 0.76), prefetch_max / prefetch_min_w, pref_expire, deferred deep prefetch (defer_from) | plain top-6 of the next router | wasted reads + missed prefetches |
| route_select: route_cand 16 candidates, log-domain bias, route_keep, S35 shadow LFU use + shadow_fetch, tier_bias | additive bias on the sigmoid score, nothing else | quality loss per tok/s (KL 0.087 at 0.3, 0.50 at 0.6) |
| 2 MiB hugetlb slab + early reserve + footprint file + guard_early + ttm_drain | 4 KiB udmabuf (hugetlb disabled) | ~100 MiB memmap + page tables, fragmentation |
| pool reserve 256 MiB, VRAM margin 48 MiB | reserve 768, margin 160 | ~620 MiB of pool idle |
| elastic carry / elastic KV: big transient buffers borrow retired expert slots (sparse binding) | 256-token batch buffers (~330 MiB) + MTP snapshots (147 MiB) + layer-45 weights resident always | ~0.6 GiB of pool lost |
| QSA indexer (pooled 4-token block keys, score over the GPU, radix select) + quantized elastic KV, 262k context | dense attention only, fp32 latent rows, max 2,051 | **answers cut at 2,048 tokens** |
| wide prefill: GDN T tokens in ONE dispatch (w_gdn_step), GEMMs, expert-major MoE (xmvl), chunk lookahead (pf_ahead), layer-major 1,024-token chunks | KDA: one conv + one step dispatch PER TOKEN (17k dispatches per 256-chunk), per-head DSA matvec loops | prefill 34-54 vs Qwen 320-340 |
| verify T <= 4 with batched dense kernels (MVB) + unique-expert decode (exmb) + gdn_stepb | T = 2 only, MTP off (2-token pass = 2x SSD bytes at bias 0.3) | MTP cannot pay |
| expert pool persistence (save_residency / warm), session store (S25: 120k back in 1 s) | none | cold pool after every restart; no resume |
| iopoll | **off in BOTH engines** (`cfg.iopoll = false`; needs `nvme.poll_queues=N` on the cmdline + reboot) | owner's call (kernel cmdline) |

## 2. Layer mapping (Qwen -> GLM), what changes in the fork

| Qwen block | GLM block | kernels |
|---|---|---|
| L 48, E 512, K 10, HID 2560, HC 4 (HCH 10240) | L 45 (+ MTP 45), E 288, K 8, HID 4096, HC 4 (16384) | constants |
| PLE layer 1 + n-gram table | none | delete |
| HC pre: norm + low-rank down/up + inject (hc_norm, matvec_ldsx, hc_upmix4) | mHC: fn [24,16384] f32, Sinkhorn 20 (glm_hc pass 0 + glm_hcx) | existing GLM kernels |
| HC post: H += y x inj | streams = post (x) out + comb^T streams (ds_ops op 3) | existing |
| GDN at (l+1) % 4 != 0: inproj Q4, gdn_conv 10240, gdn_step | KDA at the same indices: qkv EXL3 K4, f_a/f_b/g_a/g_b/b_proj f16, gdn_conv 24576, kda_step | existing (fused barriers kept) |
| gated attention at (l+1) % 4 == 0 + QSA indexer | DSA absorbed MLA (latent 512/pos) + GLM indexer (pool 4, top 512 pools + tail) at the same indices | ds_attn, ds_mv FMT 2; indexer = QSA structure with GLM math (softmax(gate + ape) pool keys, relu scores x weights_proj) |
| router softmax top-10 (router2 fused + topk2) | sigmoid, top-8 by s + e_score_bias, w = s / sum x 2.5 | new topk_glm (candidates sorted by selection score) |
| EXL3 experts 2560 x 640, K 2.5/3/3.5 | 4096 x 2048, K2 (L3-28) / K3 (L29-44) | glm_had_in / exl3_xmv_k2,k3 / glm_act / glm_combine |
| shared expert PS5Q4 + sigmoid gate | shared EXL3 K4, unweighted | lin() |
| no dense layers | dense MLP L0-2 (EXL3 K3) | lin() |
| head: mixer HC + lm_head + argmax | mean of 4 streams + norm + lm_head K5 + argmax | argmax.comp |
| MTP layer 48 (fusion + attention + MoE + mixer) | layer 45: enorm/hnorm + BF16 eh_proj + DSA + MoE + plain residual + shared_head norm | existing GLM MTP path |

## 3. Implementation steps (in order; no tests between them)

1. **Fork**: `runtime-glm/include/ps5lm/glm_flash.hpp` from flash_engine.hpp (namespace `ps5lm::glmf`), GLM constants,
   PLE/n-gram removed, GLM loader (yamz pack: `glm205_nonexpert.safetensors` + `glm205.pack` + `.txt` geometry) into the
   Qwen `Dev` allocator (VRAM carve first, 48 MiB margin; pick_type honours `avoid`).
2. **Memory = all of it**: hugetlb slab + early reserve + footprint + guard_early + ttm_drain; reserve 256; layer 45 +
   verify snapshots only with `--mtp`; batch/carry buffers elastic (borrowed from the pool while a prefill runs).
3. **Decode one-cb with gate A / gate B**: PRE(l) = mHC + KDA/DSA + mHC + router + depth-1 predictor + GPU top-k into the
   mailbox; gate A releases the resident experts (HITS: shared + resident gate/up/act/down) while the misses stream;
   gate B releases the streamed ones + combine + post. Argmax on the GPU.
4. **Routing (GLM-specialized route_select)**: candidates = top-16 by s + e_score_bias, bias on resident/in-flight/tier
   experts, keep ranks, S35 shadow LFU + shadow fetch; weights renormalised s / sum x 2.5 over the kept set. Numbers set
   by the GLM peer (task B, `docs/GLM53-ROUTING-POLICY.md`); the served bias stays the owner's choice.
5. **Prediction**: fused router + predictor dispatch, trained predictors `pred_d{1,2}_l{l}.bf16` [288][4096] (fit by the
   GLM peer, task A: `tools/glm/fit_pred_glm.py`), prefetch_max / min_w, pref_expire, deferred depth-2 prefetch on the
   idle SSD; `--dump-moe` + `--trace-out` to produce the training data.
6. **Long context**: GLM indexer (per DSA layer: k_norm(wk x) + gate rows, 4-token pool keys, scores on the whole GPU,
   radix select of 512 pools + tail), bf16 latent rows (the reference latent is bf16: exact), elastic sparse KV from
   retired slots, max_ctx up to 1,048,576 (config `max_position_embeddings`; served size set by the elastic KV). Removes the 2,048 cut.
7. **Prefill**: KDA over T tokens in one dispatch (w_kda_step, state in registers across tokens), absorbed-MLA batch
   kernels (all heads per dispatch), expert-major MoE (xmvl), chunk lookahead (pf_ahead), 1,024-token layer-major chunks.
8. **MTP + verify T <= 4**: batched EXL3 (xmvb NB 4), kda_stepb (state read once, checkpoints per token), unique-expert
   decode, D = 3, draft confidence.
9. **Persistence**: save_residency / warm on exit/start, session store (kv_io / rstate_io) for resume.
10. **Server**: glm_server.py defaults to the new binary; dash unchanged.

## 4. Test phase (after step 10)

One build; exactness = same greedy tokens (md5) as today's engine at route-bias 0 on ids0 and hard_ids; one speed number
each (served dash); hard-prompt KL vs h_b0.f16 for the routing step; 8k / 32k context smoke on a real request. Then
deploy, present the bias trade (speed vs KL) to the owner with the new numbers.

## 5. Division of work

- a reviewer Code: steps 1-10 (engine, kernels, server), the test phase.
- GLM peer (rate-limited, owns two bounded deliverables): task A predictor fitting script, task B routing parameters.

## 6. Status after the fork (2026-11-17, commits 6dbf080 / 73a85a3 / 79fb6d9) and the full remaining list

Built so far = written + compile-checked only (WSL g++ -fsyntax-only, glslc on the console); NOTHING has run on the
console. Done: steps 1-7 (step 7 partly), 9 (pool warm/save), 10. Fixed in review: the copied Qwen loop never set the
slot cache's current layer (S37 cycle-aware eviction + decode guard read it).

### 6.1 Context (KV per position today 11 x (1 KB latent + 512 B indexer row + 128 B pooled key) = 18.3 KB/pos)
| # | item | effect | status |
|---|---|---|---|
| C1 | raw indexer rows as a ring until pooled (Qwen S30) | -5.6 KB/pos | done (compile-checked) |
| C2 | int8 latent rows + per-row step (S32 rung B analog) | latent 1 KB -> 516 B | done `--kv q8` (compile-checked) |
| C3 | Hadamard-rotated int4 latent (k4v4 analog, NoPE latent rotates cleanly) | -> ~260 B | done `--kv q4` (compile-checked) |
| C4 | int8 / int4 pooled indexer keys | 128 B -> 32-16 B/pos | done int8 with --kv q8/q4 (compile-checked) |
| C5 | fp8/bf16 window of the newest 128 positions | exact recent context | done bf16 window with --kv q8/q4 (compile-checked) |
| C6 | tiered residency: newest + selected + hot pools in RAM, the rest in the session store on the SSD | ~1-1.5 KB/pos resident | todo (needs churn measurement on GLM selections) |
| C7 | KDA state bf16 / int8-rotated (142 -> 71 -> 36 MB) | snapshots, multi-stream, resume | todo (needs drift gate) |
| C8 | session store (kv_io / rstate_io) wired into the GLM server (S25 resume) | 120k resume in ~1 s | done, server default --kv-store (compile-checked) |
| C9 | moonshots: cross-layer latent reuse, 2:1 latent pooling (DS4.1-style compressed attention, training-free) | DS4.1 890 B regime | research |
| C10 | measure GLM DSA selection churn (C6 input) | — | todo at test phase |

### 6.2 Prefill
| # | item | status |
|---|---|---|
| P1 | 1,024-token chunks with the batch buffers elastic (borrowed from retired pool slots, Qwen S21) | done (compile-checked); rows 0.86 MB/token, 128 backed |
| P2 | chunk lookahead active (S25 pf_ahead triggers at >= 1,024-token chunks) | done with P1 |
| P3 | overlap: next layer's GPU work submitted while the host routes / reads (Qwen wide_pre ping-pong) | mostly covered by P2 (next layer's experts stream under this MoE); rest open |
| P4 | tiled indexer scores (each pooled key read once per 32 queries, S33) | done (compile-checked) |
| P5 | prefill attention rows read once per 8 heads (S37 ds_attn_hg) | done bf16/q8 (compile-checked) |
| P6 | measure the batched EXL3 trunk GEMM vs peak (Qwen gemm_q4 ~68% of fp32 FMA peak) | test phase |

### 6.3 Decode
| # | item | status |
|---|---|---|
| D1 | MTP + verify T <= 4 (step 8) | todo |
| D2 | trained GLM predictors (`--dump-moe` data -> GLM peer task A fit script) | data needs a console run |
| D3 | routing parameters for GLM (peer task B) | waiting on the peer |
| D4 | re-tune Qwen/DS-derived values on GLM: prefetch_max, lfu/cyc, VRAM margin 48, reserve 256 | test phase |
| D5 | GPU fusion: mHC pass 0 + hcx + post, KDA projections, router + topk; routed expert kernel vs the chip floor | todo |
| D6 | multi-stream batching (wavefront, exl3_xmvl exists) | later |

### 6.4 Hardware headroom (technically possible)
| # | component | lever | status |
|---|---|---|---|
| H1 | SN810 | polled completions (`nvme.poll_queues=N` on the cmdline + reboot, then `iopoll`) | engine `--iopoll` done (guarded: on only with poll queues); owner: add `nvme.poll_queues=4` to /boot/efi/cmdline.txt (+ the loader USB cmdline for cold boots), reboot |
| H2 | 3 high-speed USB ports | `--pack-mirror` with the SanDisk 229 GB + spares (byte-identical copies), PNY partial | owner placement + copy script |
| H3 | RAM / carve | fork: reserve 256, carve margin 48 | done in code |
| H4 | lowmem tier 752 MiB | unmeasured on GLM | test phase |
| H5 | CPU (8 Zen 2 cores, ~6 idle) | host routing / selection / staging in parallel; tokenizer | todo |
| H6 | other machines (GPU workstation / PC) | — | **rejected by the owner 2026-11-17: no splitting the model across computers on a network.** The PS5 runs the whole model itself; other machines only for offline work (packing, training, references) |
| H7 | GPU clock (SMU cap 2.23 GHz vs 2.1 sustained) | power loop | research |

### 6.5 Other
- O1 server: `enable_thinking=false` ignored -> **done** (prompt ends with the template's empty `<think></think>`).
- O1b (found): system-block snapshot marker was Qwen's `<|im_start|>user` -> **fixed** to `<|user|>`.
- O1c (found): multi-turn splice was OFF for GLM -> **ported** (the stop token is the next turn's first token).
- O2 systemd: **done** `ps5lm-glm.service` / `ps5lm-glm-dash.service` / `/etc/ps5lm/glm.env` (Conflicts with the Qwen units).
- O3 dash rework. O4 own per-expert-bpw pack (yamz top-1 89.3% < the 0.93 bar). O5 GLM peer: task A script written
  (fit_pred_glm.py, pred_data.sh; engine side --dump-moe/--trace-out/tok_glm.py done), task B pending.
- H2 mirrors: engine `--pack-mirror` exists (Qwen S23); the copies need the owner's drives on the 10G/Type-C ports.

## 7. Test windows 2026-11-17 (console, measured)

Method: teacher-forced fp16 logits over h_ids (hard prompt + 128 tokens = 239 positions, route-bias 0) compared per position
(tools/glm/kl_pair.py: KL, top-1, max dlogit, bit-identical rows); reference h_b0.f16 re-made by today's old binary (R0:
239/239 rows bit-identical = the reference is sound); comparator self-check: old engine bias 0.05 vs exact = KL 0.030.
- Window 1 found: (a) GPU sigmoid + attention pair-add order -> KL 3.5e-3 (not bit-exact); (b) the Qwen 16-candidate routing
  window starves GLM's flat routing: 5.16 vs 10.5 tok/s at bias 0.3; (c) needles past 2,051 tokens fail; (d) amdgpu's TTM
  page pool held 7.5 GB after engine exits (MemAvailable 6.3 -> 13.8 GB after a drain): the old engine sized a 4.8 GiB pool.
- Fixes: host routing over all 288 (old GLM semantics) + Qwen keep/shadow/tier; prefetch ranked over 288 with the bonus;
  ds_attn's sequential add order; TTM drain in glm_restart.sh; indexer select on order-preserving keys (scores < 0 exist).
- Window 2: **T1 (decode, ctx 2051) and T2 (indexer path, ctx 262144) bit-identical to the old engine, 239/239 rows.**
  Pool 8.6-8.8 GiB hugetlb (old 7.4 udmabuf). **Hard prompt, bias 0.3: 12.87 tok/s vs old 10.50 (+23%).**
  Needles: 1,248 tok PASS; 2,730 / 7,527 FAIL with the indexer, 7,527 PASS with --idx-dense -> the selection bug (fixed).
  Prefill 38-58 tok/s = SSD-bound: a 1,024-token chunk reads ~all 288 experts per layer (93 GB / chunk) -> next prefill
  lever = Qwen's chunk/slice split (64 KB residual carry per token, 8,192-token chunks, slices of 512) = ~8x fewer bytes.
- KV formats (239 positions, mostly inside the 128 exact window): q8 KL +0.00004, q4 +0.0003 over bf16's noise.

## 8. Next levers: SSD + GPU wait (2026-11-17 evening, from the served benchmark)

Owner's checkpoint benchmark on glm_flash (dash.jsonl): 6,714 + 6,686 generated tokens (no 2,048 cut any more; the
follow-up reused 6,736 of 6,759 prompt tokens), **13.5-14.4 tok/s = ~70 ms/token: GPU-side wait ~52 ms, expert-read wait
15-19 ms, hit 0.935-0.944 (~20 of 336 lookups miss = ~150 MB/token)**. The GPU number includes the GPU stalling in its
gates for the host; `pure_ms` / `gateA_ms` / `gateB_ms` (D line, dash.jsonl) now split it.

SSD (expert misses / prefill reads):
| # | lever | expected | status |
|---|---|---|---|
| S1 | trained depth-1/2 predictors (peer fit_pred_glm.py; data via --dump-moe/--trace-out) | Qwen S15/S17: -26% reads at equal routing | needs one data run |
| S2 | displacement-budget routing `--route-budget` (+ `-sym`) | the bias-0.6 speed class at bounded displaced weight | built; sweep 0.03/0.06/0.10/0.15 + easy 0.10 + keep on/off (peer) |
| S3 | lowmem tier entries per class (was 83 x 9.48 MB, now ~104) | +25% tier entries | **fixed** |
| S4 | prefill chunk/slice split (Qwen S20/S21): 64 KB carry + persistent MoE rows per token over a 4,096-8,192 chunk, attention in 512 slices | prefill SSD bytes / token 4-8x lower (today ~93 GB per 1,024-token chunk) | **built** (4,096 chunk, 512 slices, ~176 KB chunk rows/token); gate = window 4 P4 |
| S5 | depth-2 prediction (`--predict 2`, built) | more lead time per read | run |
| S6 | staged expert reads (gate/up first, down streams while they compute) | shorter miss critical path | design |
| S7 | polled NVMe completions | lower per-read latency | owner cmdline |
| S8 | pack mirrors on the 10G / Type-C ports (`--pack-mirror`, built) | + bandwidth | owner drives |
| S9 | LFU / cycle-aware eviction re-fit on GLM traces (cache_sim offline, PC/GPU workstation) | Qwen/DS: +3-9% | needs the trace |
GPU:
| # | lever | expected | status |
|---|---|---|---|
| G1 | split pure compute vs gate stalls (`pure_ms`, `gateA_ms`, `gateB_ms`) | tells which wall | **built** |
| G2 | routed-expert matvecs: K-split / more waves (8 experts x 3 matvecs, long serial K chains; ~18 ms vs a ~0.3 ms ALU bound) | largest GPU section | after G1 |
| G3 | KDA qkv EXL3 trunk at ~50% of the bandwidth bound (1.7 GB/token at 448 GB/s = 3.8 ms vs 7.5 measured) | -3 ms | after G1 |
| G4 | fuse the small serial kernels (mHC pass 0 + single-workgroup hcx, router + top-k, KDA projections) | barrier / latency savings | after G1 |
| G5 | MTP + verify T <= 4 (Qwen 53-58 came with it) | amortizes GPU + misses per accepted token | after S2 |

### 8.1 Peer review verdicts (docs/GLM53-ADVERSARIAL-2026-11-17.md, read 18:30)
- A1 accepted: G2 target = the ~5 ms floor (1.6-2.0 ms ALU + 4.8 ms expert I/O), not 0.3 ms (above chip peak).
- A2 accepted: GPU full-288 topk_glm + in-shader budget after the sweep picks B; host route_full stays the exact fallback; H5 retired.
- A3 accepted as an indexer *selection* checker (`--dump-idx L` + peer tools/glm/idx_check.py) instead of a 4k ref_glm run.
- A10: kPfAheadMin / pf_ahead + the "200 of 512" comment -> D4 retune list.
- B1 IndexShare/MLI = output-changing -> owner decision. B2 grouped-GEMM prefill after S4 numbers. B3 eb-core pin: window 4
  trace_hard gives the mass share.
- Window 4 = scripts/console/glmf_test4.sh (P4 + needles at 4096 + trace + the section-4 budget sweep on h_ids and hard_ids).
