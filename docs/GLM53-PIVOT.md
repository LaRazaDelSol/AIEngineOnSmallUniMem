# GLM-5.3 pivot — research and proven design (S36, 2026-11-16)

Owner directive (2026-11-16): hard pivot to GLM-5.3 at Q4-class quality ("the rough intelligence of the 4-bit
quant"), 30-50 tok/s target, PS5 down. The S39 brain track and the DeepSeek-class research are scrapped
(kept as history where they bear on the numbers below). Every number is tagged **paper** (derived from primary
sources + this repo's measured constants) or **measured** (this console, or a published independent measurement).
"Outside in" order: what we serve → which model fits → what the engine changes → what the kernels do → what we buy.

> **Status 2026-11-17 (tagged, not rewritten):** this doc is the 11-16 research record (paper rows). Where it
> says "no path" / terminal / "~23 paper," it is superseded by measurement: GLM is 18.3–19.9 bench / 12–16.8
> served on this console and climbing (HANDOFF-GLM53-2026-11-17 §2), and the current work order is the owner
> directive — fork the Qwen flash engine, fit GLM in, iterate on SSD + GPU latency
> (`docs/GLM53-FLASH-PORT-PLAN.md`). Re-read §0, §4.1–4.3, §6.3, §8 before relying on any number here.

## 0. Verdict in one table

| model | geometry | quality at the bar | interactive on this PS5 | storage | verdict |
|---|---|---|---|---|---|
| **GLM-5.3-Flash** (321.3B / 18B active, MIT) | 3:1 KDA+DSA hybrid, 288 experts top-8, 25.2M params/expert, MTP, mHC, 1M ctx | Q4-class = EXL3 trellis ~2.0-2.5 bpw (KLD ≤ 0.16, the S18 bar; yamz's public 2.05 pack: KLD 0.151 vs FP8) | paper, MTP + cache-aware (SN810 theoretical 6.4, 5.6 while busy): **~23** current drive · **~26-29** + 2 TB drive or Type-C mirror · **~32-40** with REAP-192 — I/O-bound; GPU ceiling 55-65 | ~94 GB pack (yamz 93.3 GiB; the 11-16 download **restarted 19:25** after the first start was found to be a
0-byte no-op script — ~31 MB/s observed) | **the pivot — locked** (owner 2026-11-16: "Flash is sufficient"). 30-50 via REAP-192 (any drive) or 2 TB + Type-C mirror — D1 |
| **GLM-5.3** (753B / 40B active, MIT + $10B-MaaS clause) | DeepSeek-V3.2 class: all-MLA+DSA, 256 experts top-8, 37.75M params/expert, 78 layers | Q4-class = ~226-420 GB pack | **no path on this machine: 1.6-3.5 tok/s** paper (§4.5 — the pool starves to c ≈ 2%: every lever has nothing to grip; KV 45 KB/pos kills context) | 226-420 GB → 2 TB drive | **parked** (owner-locked 2026-11-16: Flash is sufficient). Only path = the 3-GPU workstation cluster (~10-15 tok/s, 1 GbE wiring + GPU workstation permission — a different project, D5) |
| Qwen3.8-Flash-Next (125B / 6B active) | the proven baseline: 512 experts top-10, 4.9M params/expert, GDN+QSA+MTP | 2.68 bpw: GPQA-D 91.4, KLD 0.153 **measured** | **53-58 served, 30 @123k, 13 @194k** **measured** | 40.5 GB + 102 GB n-gram | weights already off the console (owner emptied it); unique data archived to the PC; re-downloadable from HF if a dual endpoint is wanted (D1) |

The 30-50 tok/s target is a property of the *geometry* (fine experts, ≤6B active, skewed routing), not of the
brand. No GLM has Flash-Next's geometry, so the honest answer is: **GLM-5.3-Flash lands at ~23 tok/s on the
current drive at the Q4-class bar, and reaches ~30-45 with REAP-192 and/or the 2 TB drive + Type-C mirror**
(§4.3). The flagship has no path on this machine at any creative setting (§4.5) and is parked. The
context-to-nothing graft program for Flash (the DS4.1-Flash 890 B regime, training-free) is in
[`MODEL-GRAFTS.md`](MODEL-GRAFTS.md).

### Known/checked on the console today (S36, 2026-11-16, `scripts/console/s36-*.sh`)

| item | state |
|---|---|
| internal M.2 | WD SN810 (`SDCPNRY-512G`, 0% wear); repo history runs it at 6.4-6.6 GB/s. **Owner rule (2026-11-16): plan against the theoretical max, no synthetic re-tests; the engine's SSD-busy GB/s in served runs is the record.** (A morning 4-GB-chase probe read 4.2 — discarded as unrepresentative of the pack's access pattern.) |
| drive free | **420 GB** (owner emptied the console; Qwen weights already gone; 17 GB of unique Qwen data archived to the PC's G:) |
| USB map | front Type-A #1 = the owner's PS5-**games** NVMe enclosure (JMS583, 238.5 GB) — **off limits, never touched, verified intact**; front Type-A #2 = the PNY Gen1 boot stick (32 G `/boot/efi` in use, 136 MB/s — archive / session-overflow only, not a mirror); **front Type-C (bus 004, independent 10 Gbps xHCI) = free = the one mirror slot**; the two Type-A ports share one uplink |
| network | wired 192.0.2.10 (~110 MB/s to the PC), wifi 192.0.2.10, **a VPN 100.64.0.1** (GPU workstation coordination reachable); console internet 61.6 MB/s → the yamz pack downloads on the console, running now |

---

## 1. Scope: what is scrapped, what survives

| track | status | disposition |
|---|---|---|
| S39 breathing brain (Qwen3.5-9B organism: `docs/S39-BREATHING-BRAIN-SPEC.md`, both `reports/*brain*`, `research_notes/*brain*`) | **scrapped** (owner, 2026-11-16) | nothing was built (design only) → move to `archive/brain/`; the spec's *service-swap* pattern (two engines, one pool, `ps5lm-server` ↔ `ps5lm-X`) is reused in §6.3 |
| DeepSeek-class scaling (`docs/SCALING-500B-1T.md` mechanisms for 671B-1T coarse experts, DSpine verdicts, the 890 B KV comparison) | **scrapped as a goal; kept as evidence** | the expert-granularity law and the per-expert byte math are exactly the tool that prices GLM-5.3 in §4.5; banner: "read for the physics, not the goal" |
| RESEARCH-TRACK R1-R5 (llama.cpp-era research agenda) | dead: superseded by the custom engine | kill-list entry; the surviving ideas are already built in the engine (R1→S20-S22 wide prefill, R2/R5→S24 cache-aware routing) |
| The engine (`runtime/`), appliance (`ps5/appliance/`), physics ledger (`engine/`), probes (`tools/ps5probe/`), class gate (`tools/class_gate/`) | **survives — the pivot's foundation** | generalized per §5; model-agnostic layers untouched |
| Qwen3.8-Flash-Next model + packs + sessions on the console | the proven baseline | kept until GLM-5.3-Flash passes its gate, then evicted per §6.3 (D2) |

---

## 2. Why Qwen3.8-Flash-Next succeeded (the decomposition)

The success is three stacks multiplied together. Measured state at S35 (README, 2026-11-13): 53-58 tok/s
served reference/prose, 30.3 @123k context, 320-340 tok/s prefill, 262k context, GPQA-D 91.4, 1 s session
resume, OpenAI+Anthropic+tools on :8081. Each factor is listed with its measured contribution and, in the
right column, what the GLM-5.3-Flash analog does — that table *is* the proven-design transfer.

| # | factor (measured on Flash-Next) | type | contribution | GLM-5.3-Flash analog | carries? |
|---|---|---|---|---|---|
| 1 | fine-grained MoE: 512 experts × 48 layers, top-10, 4.9M params/expert; 6B active | model | G = 1.24 GiB/token at Q4; a 12 GiB pool holds 28% of experts → hit ≈ 89-92% | 288 experts × 42 layers, top-8, **25.2M params/expert** (5.1× coarser); 18B active; ~8 GiB pool holds ~11% → hit ≈ 75-79% | **partially — the binding difference, §4** |
| 2 | skewed expert routing (agent/JSON traffic) | model | makes the pool's 28% coverage catch ~90% of draws | same routing style (sigmoid, noaux_tc); 8/288 = 2.8% active fraction per layer (vs 1.9%) → skew similar, coverage lower | paper; gated on a real GLM trace replay (§7 P0) |
| 3 | 3:1 hybrid: 36 GDN (fixed recurrent state, 113 MiB/stream) + 12 QSA | model | only 12 layers grow a KV cache; recurrent state is length-independent | 3:1: 34 KDA + 11 DSA; KDA state ≈ 136 MiB/stream fp32 (64 heads × 128² × 4B × 34) — same class | **yes** (kernel reshaped, §5) |
| 4 | QSA indexer: top-2048 of context per query | model | attention/KV *read* per token ≈ context-independent → 262k serves flat; k4v4 Hadamard KV 7.7 KB/position | DSA indexer top-2048 + **IndexPool** (4 keys pooled to 1, tail always kept) + **NoPE MLA** (512-d latent) | **yes, and cheaper**: 11 layers × (512 + 128/4-pooled) at int8 ≈ **6 KB/position** → 1M ctx ≈ 6 GB paper (§4.4) |
| 5 | MTP: 1 layer, own 512 experts | model | 1.89 tokens/pass, acceptance 0.80; dense weights amortized 1.89×, removes the GPU bound (S18: 35.7→41-43) | MTP: 1 layer, own 288 experts, ~7.25B routed; acceptance unmeasured | **yes** (same subsystem; new expert count; acceptance is a P1 measurement) |
| 6 | PLE n-gram table (51B, 102 GB file, 16 rows/token) | model | <10 KB/token, deterministically prefetchable — free | **none** — no n-gram/engram module in the model | **simplification**: −102 GB disk, −ple_* kernels, −host hashing |
| 7 | hyper-connections: 4 streams × 2560, low-rank 320 | model | hc_* kernels ~31 µs/layer, bit-exact family | **mHC**: 4 streams × 4096, Sinkhorn-20 (the DeepSeek-V4 formulation; llama.cpp maps `Glm5NextTextHyperConnection` onto `DeepseekV4HyperConnection` with an unweighted-mean collapse) | **reshaped**: their hc_* kernels implement Qwen's low-rank form; the DSV4-mHC form is a kernel re-derivation (§5) |
| 8 | EXL3 trellis codes (2.68 bpw experts = Q4-class: GPQA 91.4, KLD 0.153 vs 4.5-bit ref) | format/engine | fewer bytes per miss *and* ~60% more experts resident vs a 4.5 bpw scalar pack | same trellis machinery; public packs exist (turboderp 2.05 bpw 85.2 GB; yamz 99.7 GB: KLD 0.151 / top-1 0.893 vs FP8 — the same KLD this engine already serves) | **yes** (their s15/s17 pack pipeline, re-run per §6.1) |
| 9 | cache-aware routing (bias 0.5-1: prefer resident experts on near-ties) | engine | **45.5 → 57.6 tok/s** (+27%) at ≤2.4% displaced weight, quality inside instrument noise (S24) | same `route_select` host mechanism; bias responsiveness to GLM's router **unverified** | paper; gated on trace (§7) |
| 10 | udmabuf zero-copy slab + io_uring READ_FIXED + one command buffer/token | engine | GPU reads NVMe-landed bytes directly; host 0.1 ms/token | model-independent | **yes, unchanged** |
| 11 | elastic quantized KV from retired expert slots (k4v4 7.7 KB/pos, S32) | engine | 262k context served; pages return to the pool on shrink | latent int8/int4-rotated variant (their k4v4 Hadamard rotation generalizes to the 512-d latent) | **yes** (§5) |
| 12 | session store on SSD (S25): every row + state snapshots | engine | 120k resume in 1 s, kill -9 safe, prefix reuse | unchanged; the format fingerprint covers the new KV layout | **yes** |
| 13 | two-tier experts: pool + CPU-only lowmem tier (`/dev/ps5lowmem`, S31) | engine/hardware | +4.7% at 123k; front-end off the pool | unchanged (model-independent) | **yes** |
| 14 | hardware: 40 CUs @ ~2.1 GHz, 448 GB/s GDDR6, 16 GiB, SN810 6.4 GB/s (5.6 while busy) | hardware | the constants in every formula below | unchanged — the board is the same | **yes** |

Two meta-lessons, both transfer directly:

- **The model was chosen for the engine as much as the engine for the model.** Flash-Next's design (fine
  experts, hybrid attention, MTP, skewed routing) is the same design Z.ai published for GLM-5.3-Flash:
  "3.01× less attention compute and 4.44× less KV than GLM-5.3, first hybrid in the GLM series, built for
  ultra-low-cost inference." Z.ai then *validated the class on constrained hardware* themselves: on a
  memory/bandwidth-limited Chinese-chip cluster they serve it with **Layer Split** (stream the weights),
  **ReplaySSM** (replay recurrent states instead of holding one per stream), and **hybrid INT8/FP8/BF16
  cache quantization** — the same three mechanisms this engine already uses (expert pool tiers, recurrent
  state snapshots, k4v4). The architecture was *designed to be streamed*; the engine is *designed to stream
  architectures like it*. That the vendor's production stack and this engine converged on the same three
  levers is the strongest "proven design" signal the pivot has.
- **Quality at low bits is a format result, not a sacrifice.** Trellis coding bought Q4-class distribution
  (KLD 0.153) at 2.68 bpw on Flash-Next; the public GLM packs show the same KLD (0.151) at 2.05 bpw. The
  Q4-class bar survives the pivot because the *bar* (KLD ≤ 0.16 vs the 4-bit reference) moves with the
  model, not with the bits.

---

## 3. The GLM-5.3 family (primary sources)

### 3.1 GLM-5.3-Flash — `zai-org/GLM-5.3-Flash`, `glm5_next` / `Glm5NextForConditionalGeneration`

Released 2026-08-25/26; **MIT**; 6.37 M downloads last month; 243 quantized derivatives; tested anonymously
as "ox-alpha" and became the most popular model of the week on OpenRouter (z.ai blog).

| property | value | source |
|---|---|---|
| total / active | **321.3B / 18B** (vendor); safetensors index 321.32B incl. vision + 1 MTP layer | HF card |
| layers | 45: 3 dense MLP + 42 MoE; **34 KDA + 11 DSA** (3:1 pattern from layer 3) | config.json (fetched 2026-11-16) |
| hidden | 4096; dense MLP intermediate 12288 | config |
| experts | 288 routed + 1 shared, **top-8**, intermediate 2048 → **25.17M params/expert** (3×4096×2048); routed total 42×288×25.17M = **304.8B (94.9%)** | config; computed |
| KDA | 64 heads × 128 dim (q/k/v), conv kernel 4, **per-channel decay gate, lower bound −5.0** | config `linear_attn_config`; llama.cpp #27752 maps onto `kimi-linear` ssm tensors (conv1d_q/k/v, f_a/f_b, g_a/g_b, beta, a, dt) |
| DSA | **NoPE MLA** (qk_rope_head_dim = 0): 64 heads, q rank 1536, **kv latent 512**, v 256; indexer 32 × 128, top-2048, **IndexPool kpool = 4** (compress + tail-always); all 11 DSA layers run their own indexer (`indexer_types` all "full" — the flagship's shared-indexer plumbing is *not* needed) | config |
| mHC | 4 streams, Sinkhorn 20 iters, eps 1e-6; tensor names = DeepSeek-V4's `hc_{attn,ffn}_{fn,base,scale}` + unweighted-mean collapse | config; llama.cpp #27752 |
| SwiGLU | **clamped at 10** (`swiglu_limit`) | config |
| router | sigmoid scoring, `noaux_tc` top-k, `routed_scaling_factor` 2.5, `e_score_correction_bias` per expert, fp32 | config |
| MTP | 1 `nextn` layer (own 288 experts ≈ 7.25B routed; `index_share_for_mtp_iteration`); **not in transformers** | config; llama.cpp PR #27917 (status to verify in P0) |
| context / vocab | **1,048,576 native** (θ = 8e6, no YaRN) / 154,880 | config |
| multimodal | vision encoder 24L (1024 → 1536 mapping), image/video/file tokens | config — **deferred** (§5: text endpoint first) |
| official checkpoints | FP8 E4M3 306-328 GB (block 128×128), BF16 642 GB; NVFP4 204 GB (nvidia/RedHat); MXFP4 185-196 GB (amd/OneNexus) | HF tree |
| community (measured files) | unsloth GGUF: UD-IQ1_S 93.1 GB (top-1 70.9%) → UD-Q4_K_XL 199.7 GB (92.2%, KLD 0.049); antirez Q2 96.5 / Q4 190.9; **turboderp EXL3 2.05 bpw 85.2 GB**; **yamz EXL3 99.7 GB** (KLD 0.151, top-1 89.3% vs FP8; MTP included; **27.4-36.8 tok/s on a Strix Halo 395**, prefill 567-652 — the 256 GB/s analog of this board); E256/E224 expert-pruned NVFP4 170.5/151.5 GB | HF |
| benchmarks (vendor, a reviewer Code harness, effort max) | **Terminal-Bench 2.1: 84.3** (GLM-5.2: 81.0, Opus 4.8: 85.0); DeepSWE v1.1: **63.4** (GLM-5.2: 46.2); AutomationBench 48.8; ALE (CLI) 26.3; **AA Intelligence Index v4.1.1: 57** at $0.045/task ("intelligence previously only at ~10× the cost") | z.ai blog/docs; independent: tbench.ai TB 4.0 rank 22 (37.0%) *above* Opus 4.8 (23.6%) |
| llama.cpp | **merged 2026-09-30** (#27773, +2377 lines: KDA via `kimi-linear`, NoPE-MLA, DSV4-mHC, k-pool DSA indexer on `llama_memory_hybrid_idx`, glm5v vision; logits match transformers across prefill/ubatch/decode with sparse selection active; ~1 GB of precision-sensitive tensors — indexers, mHC mixers, KDA gates, MLA low-rank — kept unquantized); MTP in separate PR #27917 | PR text |

**Intelligence bar ("the rough intelligence of the 4-bit quant").** GLM-5.3-Flash at full precision is the
model; at Q4-class it retains ~92% top-1 / KLD 0.049 (UD-Q4_K_XL) or KLD 0.151 at 2.05 bpw trellis — the
same distribution shift this engine already serves on Flash-Next (KLD 0.153). Versus the incumbent:
Flash-Next ≈ 54-57 (AA index class), SWE-Pro 62.5, GPQA 91.7, TB2.1 unpublished; GLM-5.3-Flash ≈ 57 (AA
v4.1.1), TB2.1 84.3, DeepSWE 63.4, "approaching Opus 4.8". **It is at or above the incumbent's 4-bit
intelligence at every published overlap, and it is the only open model of its class under plain MIT.**

### 3.2 GLM-5.3 (flagship) — `zai-org/GLM-5.3`, `glm_moe_dsa`

743B main + 9.95B MTP = **753B, 40B active** (vendor 39-41B), 78 layers **all** MLA+DSA (no linear layers —
"every layer caches every token; sparse attention saves the *work*, not the *memory*"), 256 experts top-8
(37.75M each), 21 indexers + 57 shared (IndexShare), 1M ctx, FP8 default 756 GB (141 shards), license = MIT
text + one clause (Model-as-a-Service businesses with >$10B/12mo revenue need a Z.ai security review — inert
for a local endpoint; note in the compliance register, D6). Benchmarks: AA Index 45 (beats Opus 4.8's 42,
Sep 2026), TB2.1 88.2, TB3.0 28.3 (open SOTA), HLE-tools 62.5, ALE 28.5, emergent cyber SOTA. This is the
DeepSeek-V3.2 geometry the SCALING doc already prices: **not an interactive endpoint on 16 GB** (§4.5).
It is the "GLM 5.3" of the directive's name; the only family member the PS5 can *serve* is the Flash.

---

## 4. Fit analysis, outside in

Board constants (all measured, S8-S25): 14.45 GiB visible + 0.5 GiB VRAM carve; pool today 12.07 GiB;
SN810 6.4 GB/s (5.6 while busy; PCIe payload cap 7.1); USB 10 Gbps × 3 = +0.88 GB/s each additive (R6);
GPU 40 CUs @ ~2.1 GHz, trellis decode-matvec 386 G weights/s, dense 4.5-bit matvec ~600 G/s.
Decode formula (SCALING §1, re-derived from the S23-S35 operating point):

```
tok/s = 1000 / max( MB_per_committed_token / (0.875 × GB/s) + 2.5 , GPU_ms_per_committed_token )
MB_per_token = reads_per_token × miss(c) × slot_MB × 1.15
miss(c) = 0.0414 × c^−0.8      (fit to Flash-Next routing: c 0.10 → 0.26, 0.233 → 0.14, 0.283 → 0.11)
```

`reads_per_token` is MTP-normalized (per *committed* token: 336 trunk reads ÷ 1.89 + the MTP layer's own
draws) and carries the cache-aware factor (S24 measured 0.675 on Flash-Next).

### 4.1 Storage

| pack | routed store | slot | full pack | fits? |
|---|---|---|---|---|
| EXL3 2.05 bpw (turboderp, public) | 78.0 GB (paper: 304.8B × 0.256 B/p) | 6.45 MB | **85.2 GB** (measured file) | needs the Qwen packs evicted (frees ~142 GB) **or** a 2 TB drive |
| EXL3 ~2.5 (our pipeline, per-expert alloc) | ~95 GB | 7.87 MB | ~103 GB | ditto |
| UD-Q4_K_XL (unsloth, public) | ~131 GB | — | 199.7 GB (measured) | 2 TB drive only |

Decision D2: **evict the Qwen expert pack (40.5 GB) + n-gram table (102 GB) — the hard pivot frees 142 GB;
the 85-103 GB GLM pack + sessions + a ~2 GB margin fits the existing 1 TB SN810.** A 2 TB upgrade
(SN810 2 TB ≈ $200, or a 7.3 GB/s-class drive for +8-15%) is the option that keeps *both* models resident;
it is not required.

### 4.2 Pool, hit rate, I/O

The pool is what 14.95 GiB leaves after resident weights. GLM-Flash resident budget (paper, §6.2): KDA
projections ~5B (2.9 GB Q4), MLA ~1.2B (low-rank fp16 0.9 GB per the llama.cpp precision note), shared
experts 1.06B (in the pool, pinned, 0.34 GB), dense 0.45B, embed+lm_head 1.27B (0.72 GB Q4), MTP
non-expert 0.15B, mHC/indexers/KDA-gates fp16 ~1 GB → **~7.5-8.5 GB** → **pool ≈ 6.5-8 GiB**
(vs 12.07 today: the 18B-active model outranks the 6B-active one for the resident gigabytes).

| pool | slots (2.05) | c = slots/experts | miss (fit) | hit | slots (2.5) | c | miss |
|---|---|---|---|---|---|---|---|
| 8.0 GiB | 1,271 | **10.5%** | 0.251 | 0.75 | 1,093 | 9.0% | 0.284 |

The fit is Flash-Next's routing (512 experts/layer); GLM's is 288/layer. Direction of the error: slightly
worse hit at equal c (more active fraction per layer, 2.8% vs 1.9%). **This is the single most uncertain
number in this document; P0 replaces it with a measured GLM routing replay before any kernel work ships —
the engine's own acceptance gate (`python -m engine gate`, G from the pack manifest, `--bw` from the drive)
is the instrument that returns PASS/FAIL, per the project's founding rule.**

I/O per committed token (182 reads exact / 123 cache-aware; slot 6.45 MB × 1.15 = 7.42 MB per miss):

| pack | I/O per committed | SN810 (5.6) | +3 USB mirrors (7.96) |
|---|---|---|---|
| 2.05, exact routing | 182 × 0.251 × 7.42 = **339 MB** | 1000/(60.6+2.5) = **15.9** | 1000/(42.6+2.5) = **22.2** |
| 2.05, cache-aware | **229 MB** | 1000/(40.9+2.5) = **23.1** | 1000/(28.8+2.5) = **32.0** |
| 2.5, exact / cache-aware | 514 / 348 MB | **11.4** / **16.9** | **16.3** / **23.7** |

GPU per committed token (paper): MoE 8.46B active × 0.26 B/p ≈ 2.2 GB at 386 G/s ≈ 5.7 ms + KDA 5B /
MLA 1.2B / shared / dense ≈ 4-5 GB at 270-600 G/s ≈ 8-12 ms + mHC/indexer/attention ≈ 3-5 ms, per *row*;
verify pass T=2 ≈ 28-35 ms → **15-18 ms/committed → ceiling 55-65 tok/s**. **The GPU is not the wall;
I/O is** (the inverse of Flash-Next's S24 state, where the GPU was the bound) — which is why the mirrors
and pruning do the work.

### 4.3 The 30-50 question, answered

| lever | status | effect (paper, 2.05 bpw + cache-aware) |
|---|---|---|
| **3 × USB 10 Gbps, `--pack-mirror`** | mechanism built; +881 MB/s per port measured (R6, one enclosure = 70% of the 1.25 GB/s port); **aggregate 8.0-8.9 GB/s** (the 2 Type-A may share a 5 Gbps uplink — "per-controller sharing unmeasured", HARDWARE-DECONSTRUCTION; P1 experiment 0 settles it). *Saturating a 10 Gbps port needs only ≥ ~0.9 GB/s of device — a $60-90 USB 3.2 flash stick works, no NVMe required* | 23.1 → **28-32** — *meets the floor of 30-50* |
| **REAP-class prune 288→192** (−33% experts: store 78→52 GB; c → 16.5%, miss → 0.175) | not done for GLM; Flash-Next precedent: −2.4 pp (91.5 vs 93.9 HumanEval, sh0wie); public E256/E224 expert-pruned builds of *this exact model* exist (autotrust NVFP4) — the community has validated the direction | single: → **33-36**; + mirrors: → **40-46** — *meets 30-50 without the hardware*, at a quality cost the owner must accept (D4) |
| cache-aware bias re-tuned for GLM | mechanism built; GLM sensitivity unmeasured | the S24 lesson (quality follows displaced share: ≤6% free, 10% costs ~1% ppl) expected to hold |
| MTP | mechanism built; GLM acceptance unmeasured | 1.8-1.9× on the GPU/dense terms; ~1.1-1.3× on the I/O-bound total |
| drive class 6.4 → 7.3 GB/s (2 TB SN850X/SN910) | purchase | +12-15% (link caps at 7.1 payload) |
| K=2 trellis decode (`-DKH=4`) | known small task (SCALING §6.2) | enables 2.0 bpw cold experts: −15-20% I/O bytes |

**Proven target: ~28-32 tok/s (2.05 bpw + 3 USB mirrors, Q4-class bar) · ~40-46 with REAP-192 + mirrors.**
Single-drive honest number: **~20-25** — about 60-80% of the floor, with the *smarter* model
(TB2.1 84.3 vs the incumbent's unpublished ~70-class; approaching Opus 4.8). If the owner will not buy the
mirrors and will not accept REAP's ~2 pp, the deliverable is ~20-25 tok/s of GLM-5.3-Flash — that is the
physics, stated once, in §0. The mirrors are cheap (§6.3): any device pushing ≥ ~0.9 GB/s saturates a port.

### 4.4 Long context (a free win)

KV/position (paper): 11 DSA layers × (512 latent + 128 pooled-indexer-key/4) at int8 ≈ **6.0 KB**; at
int4-rotated (the k4v4 Hadamard generalizes to the latent) ≈ 3.2 KB. KDA state: 136 MiB/stream, fixed.
→ **262k ctx ≈ 1.6 GB, 1M ctx ≈ 6.0 GB int8** — versus Flash-Next's 7.7 KB/pos (4.1 GB at 262k) and the
QSA tiering work S32-S33 had to do to get there. The IndexPool 4:1 compression is the same trick
DeepSeek-V4.1 uses for its 890 B/position, shipped trained-in, so no QAT is needed for int8. Context is
*not* a pivot risk; it is a gain. (The Z.ai cluster serves 1M with hybrid INT8/FP8/BF16 cache quant —
the same ladder, independently arrived at.)

### 4.5 GLM-5.3 flagship — no path on this machine (locked 2026-11-16, parked)

The full reasoning, so nobody re-derives it:

1. **The pool starves.** Non-routed resident: MLA 78 × 165M ≈ 12.9B, indexers ~1B, shared 75 × 37.75M =
   2.83B (pooled, not resident), dense 0.2B, embed+head 1.9B, mHC/MTP/other ≈ 1-2B → **~18.5B at Q4-class
   ≈ 10-11 GB + ~1.5 GB fp16 precision-critical** (indexers, mHC mixers, MLA low-rank — the llama.cpp
   ~1 GB unquantized note, scaled). Out of 14.95 GiB that leaves a **2-4 GiB expert pool → c ≈ 1.4-2.4%**
   of 19,200 experts → **miss ≈ 0.95-1.0**: the hit-rate fit bottoms out; there is nothing to hit.
2. **I/O floor**: 600 expert reads/token ÷ 1.89 (MTP) ≈ 322 × ~1.0 miss × 11.8 MB (2.5 bpw) × 1.15 =
   **2.6-3.5 GB per committed token** → **1.6-2.7 tok/s** (SN810). REAP-192 + all mirrors + K=2 cold
   experts + Edge0-class prefetch + cache-aware: ~3-4 tok/s. Every lever in §4.3 and MODEL-GRAFTS is sized
   for a pool holding a *meaningful* expert fraction; at c ≈ 2% the levers have no purchase.
3. **KV kills the context**: all 78 layers cache every token (no linear layers — "sparse attention saves the
   work, not the memory"), 45 KB/position int8 → 1M = 47 GB (does not fit), 128k = 5.9 GB (starves the
   pool → back to ~1 tok/s). Context ceiling ≈ 32-64k.
4. **The only path is off-machine**: the 3-GPU workstation cluster (SCALING §4 mechanism B: PS5 = trunk + KV +
   attention, GPU workstation = the 226 GB expert pack as remote compute over 1 GbE; ~1.9 MB/token wire, pipelined
   across 3 GPU workstation) ≈ **10-15 tok/s** — a *different project* (wired 1 GbE LAN, the reference workstation/02 permission per
   the S39 rule, the never-built ExpertCall protocol, multi-device orchestration) delivering ~90-95% of
   Flash's agentic numbers. Wavefront batch on a 2 TB drive (~7-12 aggregate tok/s, SCALING §3) remains
   for overnight eval sets only.

**Verdict: parked.** Flash is the model (owner: "Flash is good enough"). The flagship re-opens as its own
doc *if* the owner wants a frontier-intelligence endpoint and funds the cluster infrastructure.

---

## 5. Engine delta (the inside)

`flash_engine.hpp` is specialized to Flash-Next at compile time (L=48, E=512, K=10, HID=2560, GDN/QSA/HC/PLE
shapes across 73 shader files → 191 modules). SCALING step 1 (generalize into a model descriptor read from
config.json; the 125B md5 must survive) is the prerequisite; the GLM-5.3-Flash descriptor is:

```
L=45  E=288  K=8  SHARED=1  HID=4096  MOE_INT=2048  DENSE_LAYERS=3
ATTN: 34× KDA(64h×128, conv4, gate≥−5) + 11× DSA-MLA(64h, q1536, latent512, NoPE, v256)
INDEXER: 11 full (kpool4, tail-always), 32h×128, top2048        HC: mHC 4×4096 Sinkhorn20 (DSV4 names)
MTP: 1 layer, 288 experts      ROUTER: sigmoid, noaux_tc, scale2.5, e_score_correction_bias, fp32
ACT: SwiGLU clamp10      VOCAB 154880      CTX 1048576 (θ 8e6, no YaRN)
NO PLE/n-gram.   Vision: deferred (glm5v; text endpoint first).
```

| kernel family | Flash-Next (built, bit-exact) | GLM-5.3-Flash | work |
|---|---|---|---|
| `exl3_*` (xmv, xmvb, xmvl, had_in, combine, act) | 512 experts, K=2.5/3/3.5, HID 2560 | 288 experts, K=2/2.5/3/3.5, HID 4096, swiglu clamp | **adaptation**: shapes + the `mul1` trellis decode are size-agnostic; add `-DKH=4` (K=2, SCALING §6.2); topk cap 512→288 is a relaxation; re-gate with `exl3_moe_test` |
| `kda_*` (new, from `gdn_*`) | GDN: 16 QK / 48 V heads × 128, per-head scalar gates | KDA: 64 heads × 128 (q=k=v), **per-channel** decay gate (≥ −5.0), conv 4, beta | **new math**: same delta-rule recurrence; gating is a 128-wide vector per head instead of a scalar (Kimi-Linear formulation). llama.cpp's merged `kimi-linear` and z.ai's ReplaySSM are two independent references to diff against |
| `mla_attn_*` (new, from `attn_*` + `idx_*`) | QSA: GQA 2kv × 256, partial RoPE, k4v4 KV, block indexer r=4 | DSA: **NoPE** MLA 64h, latent 512 (q_b over the latent), int8/int4-rotated latent KV, **IndexPool** kpool 4 + tail, 11 all-full indexers | **the biggest new kernel**: (a) MLA attention = gather latent rows, `q_b`-side projection inside the attention, no RoPE (their rope path deleted, not flagged), LSE combine as-is; (b) indexer: their S33 `idx_*` family already does pooled-block top-512 radix selection — the kpool-4 geometry × 32 heads is a reshape of `idx_score_w`/`idx_select`; (c) the flagship's IndexShare is *not* needed |
| `hc_*` (16 files) | Qwen HC: 4×2560, low-rank 320, per-branch norms | mHC: 4×4096, **Sinkhorn-20** normalization (DSV4 form), unweighted-mean collapse | **re-derive** hc_norm/hc_down/hc_upmix/hc_mix/hc_post against the Sinkhorn math (llama.cpp's `dsv4_hc_*` is the reference); batched variants for T |
| `router*` | softmax top-10, bf16 | **sigmoid** + `e_score_correction_bias` + scale 2.5 + noaux_tc, fp32 | small: one bias add + sigmoid in the argmax/topk path; the mailbox row keeps 16 ids (top-8 + prefetch 8) |
| `mtp_*` | 512 experts, QSA-replaced dense attn | 288 experts, dense NoPE-MLA, shared_head | reshape of the same subsystem; **acceptance is a P1 measurement** (the 1.89× amortization is a paper number until then) |
| `ple_*` (conv, gate) | 51B n-gram table, 16 rows/token, 102 GB file | **none** | **delete** (the model has no such module) |
| `matvec*`, `rmsnorm`, `argmax`, `carry`, `topk`, `gemm_q4`, wide `w_*` family | HID 2560 | HID 4096, vocab 154880, q1536/latent512 shapes | scale-only; the one-cb / verify / wide-prefill *machinery* is model-agnostic |
| slot_cache, expert_streamer, arena, vk, platform, lowmem_tier, session_store | — | — | **unchanged** (formats carry via the pack manifest) |
| tokenizer / server / dash | Qwen 248,320, reasoning-format templates | GLM 154,880; `reasoning_effort` low/high/max (thinking always on); tool parser `glm47`; `clear_thinking=true` for chat | ps5lm_server.py gains the template + parser; the S14+ serving semantics (prefix reuse, snapshots, incremental tokenisation) unchanged |

**Validation path (the proven one, S13):** HF transformers `glm5_next` (v5.16+, text path; MTP is not in
transformers — use llama.cpp #27773/#27917 or vLLM/SGLang for the MTP reference) as the bit-level reference
(`ref_glm5next.py`, their `ref_qwen4.py` pattern): layers 0-2 (KDA + mHC + DSA + MoE) to ≤1e-6, then the
300-token md5 gate (new smoke reference), then the S18 quality instrument (top-1 / KL20 / ppl vs the 4-bit
reference), then the acceptance gate on real traces. The merged llama.cpp build is the **independent
cross-reference** — engine GPU output, HF CPU reference, and llama.cpp all agreeing is the S13 standard of
proven; it is how Flash-Next's layers 0-3 were validated to 5.5e-6.

---

## 6. The proven design (what we build)

### 6.1 Pack (on the reference workstation, no console)

Their s15/s17 EXL3 pipeline, per SCALING §6.2: calibrate layer-by-layer from the **FP8** checkpoint
(dequant FP8→BF16; the FP8 source itself carries ~0.5-1% KLD vs BF16 — the quality *reference* is chosen in
D4: W4A16-on-GPU workstation like the Qwen precedent, or FP8-kept), per-expert bit allocation under the two budgets
(quality loss × use-frequency; SSD bytes/token; pool bytes): K=2 for cold experts, 2.5-3.5 for hot.
Target: **~85-103 GB, KLD ≤ 0.16 vs the 4-bit reference** (the S18 bar). The public packs are the floor
check: ours must beat or equal yamz's KLD 0.151 at ≤ its 99.7 GB. Shared experts (1.06B) are pooled as
expert slots (per-layer geometry, one size class).

### 6.2 Memory map (served, GLM-Flash)

| region | size (paper) | where |
|---|---|---|
| KDA projections (34L, ~5B) | 2.9 GB | GPU pool (Q4-class) |
| MLA low-rank paths (fp16, precision-critical) | ~0.9 GB | pool / VRAM carve |
| mHC + indexers + KDA gates (fp16) | ~1.0 GB | pool / VRAM carve |
| shared experts (42 × 6.45 MB) | 270 MB | pool, pinned |
| embed + lm_head (154,880 × 4096 × 2) | 0.72 GB | pool (Q4) |
| dense MLPs (3) + MTP non-expert | 0.35 GB | pool |
| **resident total** | **~7.5-8.5 GB** | |
| expert pool (2.05 bpw slots, 6.45 MB) | **~6.5-8 GiB ≈ 1,050-1,300 slots** | udmabuf slab |
| KV (int8 latent + IndexPool keys, elastic) | 6 KB/position: 1.6 GB at 262k, 3.1 GB at 512k, 6.0 GB at 1M | pages from retired slots |
| KDA recurrent state (fp32) | ~136 MiB/stream | dense alloc |
| lowmem tier + swap | 1,008 MiB (CPU-only, S31/S34) | unchanged |

### 6.3 Storage & appliance

Console storage is **empty** (owner: current state is clean) → the GLM-Flash pack (85-103 GB) + resident
(~8 GB streamed at load; the S25 direct-udmabuf path, 2.3-5 GB/s) + sessions dir installs directly; the
Qwen model is retired, not evicted. `server.env` model swap (the S39 service-swap pattern, repurposed:
`ps5lm-server` ↔ `ps5lm-glm`, same preflight, same :8081, class_gate works unchanged). `--kv-store`
cap: 16 → 32 GB (the int8 latent is cheaper per position; MODEL-GRAFTS §3).

**USB mirrors — saturating the 10 Gbps ports, cheaply.** The ports (deconstruction: `20:00.4/.5` xHCI,
2 Type-A + 1 Type-C; R6 measured one NVMe enclosure at 0.88 GB/s = 70% of a 1.25 GB/s port) need *any*
device pushing ≥ ~0.9 GB/s to saturate — a high-speed USB 3.2 **flash stick** (~$60-90, 1-1.1 GB/s
reads, no enclosure, no power) works, and NVMe-in-enclosure works. USB is **additive to the SN810, never
a substitute** (1.25 < 6.4 GB/s per port): the SN810 holds the primary pack, mirrors hold byte-identical
copies (`--pack-mirror`, built; `cmp`-verified per the OPEN-ITEMS 2.1 probe pattern; the rear PS5 SSD is
still never touched). **P1 experiment 0 (30 min, first console session):** fio per port alone, then all
three together — the Type-A pair may share a 5 Gbps uplink ("per-controller sharing unmeasured"), which
sets the aggregate at ~8.0 instead of ~8.9 GB/s; the measured per-port number replaces the projection in
§4.3 the same day.

### 6.4 Serving config (from the proven S24/S31/S35 settings, re-tuned in P2)

`--route-mtp 1 --route-bias 1 --route-pf --spec 3 --pld 4 --tier /dev/ps5lowmem --pool-gib 8 --kv lat8`
(exact values re-tuned against the GLM trace; the S35 lesson: displacement ≤6% is free, 10% costs ~1%
ppl). Thinking: `reasoning_effort` maps onto the existing thinking-budget plumbing; `clear_thinking` on for
chat, off for agent turns.

---

## 7. Execution plan, kill gates (PS5 down: all of P0 is executable today)

| phase | work | where | gate (one number) |
|---|---|---|---|
| **P0** (no console) | (1) pull the reference (yamz 99.7 GB pack and/or the 306 GB FP8, streamed through per the GPU workstation rules — never disk-piled); (2) **GLM routing replay**: 300-3000 tokens of agent + prose + code traces through the real routers (vLLM/SGLang or llama.cpp on the GPU workstation) → `engine/trace.py` → `engine gate --bw 5600` → the miss(c) fit is replaced by a measured GLM curve; (3) pack build per §6.1; (4) `ref_glm5next.py` (HF CPU) + llama.cpp cross-reference, layers 0-2 to 1e-6; (5) KDA + mHC + IndexPool math written up against the Kimi-Linear / DSV4 / llama.cpp references → kernel designs on the `host` preset (portable C++ builds anywhere, ENGINE-SPEC §9) | PC + the reference workstation | **the gate's tok/s verdict + KLD ≤ 0.16**. Kill the pivot if the gate says < 12 at 5.6 GB/s *and* the owner will not buy mirrors (D1) |
| **P1** (console back) | **experiment 0 (30 min): the 3-port USB matrix** (per port, then simultaneous — sets the mirror bandwidth constant, §6.3); then kda_*/mla_attn_*/hc-Sinkhorn kernels vs the `host` reference → bit-exact; full 300-token run vs the HF reference; new smoke md5; pool sized per §6.2; **one number: measured decode tok/s** vs the P0 gate | PS5 | measured within ±20% of the gate; md5 PASS; mirror constant measured |
| **P2** | serving: bias/prefetch/`spec`/`pld` re-tune on GLM traces (the S24 matrix, ~1 h console); mirrors plugged in; latent-KV quality run (the S18 instrument, long documents); session store + 262k/1M context; **task eval: TB2.1 subset + DeepSWE subset + the S18 7-doc set, vs the 4-bit reference *and* vs Flash-Next@Q4** — the "rough intelligence of the 4-bit quant" bar, now with a second model in the ring | PS5 | 30-50 tok/s sustained with mirrors; task scores ≥ 90% of the Q4-class bar |
| **P3** (owner options) | REAP-192 pack (the 40-50 no-hardware path, D4); K=2 trellis; 2 TB drive (keeps both models, D2); vision tower (glm5v) | PS5 | per-item gates as before |

Ordering rule (inherited): every phase starts with the cheapest falsification — P0(2) is a day of GPU workstation
time that prices the *entire* pivot before a single shader is written.

---

## 8. Decisions required from the owner

| # | decision | options | recommendation |
|---|---|---|---|
| D1 | the 30-50 tok/s bar | (a) renegotiate to **~20-25** (single drive); (b) keep 30-50 → buy the 3 USB mirrors (~$300-450); (c) **dual endpoints**: Flash-Next stays the 30-50 model, GLM-Flash the ~30-35 "smarter" model, service-swapped (needs D2-(b) for both to stay resident) | **(c)** if the owner wants both; **(b)** if one model must do both bars |
| D2 | storage | (a) evict Qwen packs (142 GB freed; hard pivot, one model); (b) 2 TB Gen4 drive (≈$200-260; both models, +8-15% bandwidth, link-capped at 7.1) | (a) for a true hard pivot; (b) with D1-(c) |
| D3 | scrapping | confirm: S39 brain + DeepSeek-class + DSpine + RESEARCH-TRACK R-items → `archive/` | (this doc assumes yes; the git-tracked S31 EOL diffs are noise — restore or commit, either is harmless) |
| D4 | quality reference + REAP | (a) W4A16 on the reference workstation (the Qwen precedent; the FP8 source's ~1% inherent shift is excluded); (b) official FP8 (yamz's 0.151 is vs FP8). Separately: accept REAP-192's ~2 pp for the no-hardware 40-50 path? | (a) for the bar; REAP only if the owner prefers speed over the last 2 pp |
| D5 | flagship 753B | **resolved: parked** (owner 2026-11-16: Flash is sufficient). No path on this machine (§4.5: 1.6-3.5 tok/s — pool starves at c ≈ 2%); the only path is the 3-GPU workstation cluster (~10-15 tok/s, a different project: 1 GbE wiring + GPU workstation permission + the unbuilt ExpertCall protocol) | parked — nothing to build; re-open = its own doc |
| D6 | license register | flagship: record the $10B-MaaS-review clause in the appliance docs; Flash: MIT, nothing to record | yes |

---

## 9. Risks and open unknowns (ranked)

1. **Hit-rate fit is another model's routing** — the only load-bearing paper number. Mitigated: P0(2)
   replaces it with a measured GLM curve before kernels ship; the gate's verdict is the decision.
2. **KDA ≠ GDN** (per-channel gates, different conv layout). Bounded: llama.cpp's merged `kimi-linear`
   mapping + z.ai's ReplaySSM engine are two independent references to diff against; the recurrence is the
   same delta-rule family.
3. **NoPE-MLA attention is a new kernel shape** (latent gather, q_b inside attention, no rope). Bounded:
   the DSA/MLA machinery exists in llama.cpp (`glm-dsa`, `deepseek2`) and their own idx/flash-decode family
   covers gather/combine; expect a week or two of kernel work, gated on host-reference bit-exactness.
4. **mHC Sinkhorn vs Qwen low-rank HC** — the hc_* family (16 files, bit-exact for Qwen) needs a
   formulation re-derivation; DSV4's is the reference.
5. **MTP acceptance unmeasured** — and the pinned transformers file contains **no MTP forward at all**
    (layer-45 weights load-ignored; see GLM53-SPEC-REVIEW F7). llama.cpp #27917 status unverified.
   If acceptance < 0.6 the 1.89× amortization dies — speed re-prices toward the I/O-only number (still
   ≥ 16 single-drive).
6. **FP8-source floor**: calibrating from FP8 inherits its ~0.5-1% KLD; the reference choice (D4) decides
   whether that sits on our pack or cancels in the instrument.
7. **420 GB free today** (owner emptied the console 2026-11-16; the old 54 GiB figure is stale): the P1
   install order must evict-before-download or the fill OOMs the page cache (their S14 lesson, inverted).
8. **Pool shrink 12.07 → ~8 GiB**: the Qwen-tuned lowmem-tier / pool-reserve numbers (S31/S34) re-tune;
   the reserved-gigabyte fence (S26-S34) is unchanged and still CPU-only.
9. **1M-context serving at int8 latent ≈ 6 GB**: fits only with a reduced pool — expect a context/pool
   trade-off knob (their S20 elastic KV is already the mechanism).

## 10. What this document does not claim

- No GLM-5.3-Flash weight has been loaded on this console. Every tok/s here is the SCALING §1 formula with
  Flash-Next-measured constants and GLM-Flash config-derived bytes; P0(2) and P1 replace the two paper
  numbers (hit curve, MTP acceptance) with measurements.
- Vendor benchmarks (TB2.1 84.3, DeepSWE 63.4, AA 57, "approaches Opus 4.8") are z.ai-reported on their
  harness; independent confirmations exist for TB (tbench.ai: 37.0-37.4 on TB 4.0) and AutomationBench,
  none for ALE. The P2 task eval is the in-house confirmation.
- The 30-50 tok/s outcome is conditional on D1/D2 hardware (mirrors) or D4 (REAP). Unconditionally, the
  proven single-drive number is ~20-25.
- The flagship's 1M-context KV, IndexShare and 78-layer DSA are priced in §4.5 and left there: scrapped
  with the DeepSeek-class track.

## Sources

- configs fetched 2026-11-16: `zai-org/GLM-5.3/raw/main/config.json`, `zai-org/GLM-5.3-Flash/raw/main/config.json` (HF)
- z.ai: `blog/glm-5.3` (2026-08-14), `blog/glm-5.3-flash` (2026-08-26), `docs.z.ai/guides/llm/glm-5.3-flash`; GLM-5 technical report arXiv 2602.15763
- HF: `zai-org/GLM-5.3` (756 GB FP8), `zai-org/GLM-5.3-Flash` (6.37 M dl, MIT), `unsloth/GLM-5.3-Flash-GGUF` (KLD ladder), `turboderp/GLM-5.3-Flash-exl3` (2.05 bpw 85.2 GB), `yamz-labs/GLM-5.3-Flash-EXL3-Yamz` (99.7 GB, Strix-Halo numbers), `antirez/glm-5.3-flash-gguf`
- llama.cpp: #27752, #27773 (merged 2026-09-30), #27917 (MTP, verify in P0), #25980/#25407 (glm_moe_dsa MTP/indexer), #29010 (CPU `@` bug — GPU path unaffected)
- license text: HF `zai-org/GLM-5.3/raw/main/LICENSE` (MIT + $10B-MaaS clause, per noze 2026-09-02)
- benchmarks: tbench.ai TB 4.0 leaderboard; vals.ai; benchlm.ai; morphllm GLM-5 series table; datacamp Qwen3.8-Flash-Next (SWE-Pro 62.5, GPQA 91.7, LCB 91.9)
- this repo: README; ARCHITECTURE; ENGINE-SPEC rev 4; SCALING-500B-1T §1/§6; CACHE-AWARE-ROUTING §2/§4; KV-FOOTPRINT-RESEARCH; OPEN-ITEMS-100B; HARDWARE-DECONSTRUCTION; S31/S33/S34/PERSISTENT-CONTEXT; S25 handoff; `engine/ledger.py`; S18 quality instrument; `research_notes/…/flash_next_model.md`
