# S36: DeepSeek-V4.1-Flash-1017 on the PS5 (2026-11-14)

Research record and engineering plan for replacing Qwen3.8-Flash-Next (QFN) with DeepSeek-V4.1-Flash-1017 (DS) on the
console. Owner's framework: **high speed, perfect efficiency, near-native intelligence**; compromise only where a
measured trade buys the most. Hardware is what we have (no purchases). QFN's engine is left as it is; DS gets a
specialized fork (`runtime-ds/`), never a generalized engine.

Tags: **[M]** measured this session (method given), **[P]** published (source linked), **[D]** derived from [M]/[P] with
the formula shown, **[A]** assumption with the measurement that settles it. Adversarial review of this document:
`docs/S36-DSV41-ADVERSARIAL.md` (read it before acting on any number here).

## 1. Decisions taken in this session

| decision | by | basis |
|---|---|---|
| Target model: DeepSeek-V4.1-Flash-1017 (763B: 552B backbone + 196.6B Engram) | owner | after a Qwen3.8-2.4T-A95B physics study (section 9) |
| DS replaces QFN; QFN data that can be re-downloaded or rebuilt is deleted, irreplaceable files are kept | owner | section 4 |
| Quality floor: never below a 4-bit quant; ideal near-native | owner | section 3 |
| No hardware purchases; no engine generalization; fork + specialize | owner | `feedback-metal-engineering` memory |
| Internal PS5 storage: allowed in principle if packaged through PS OS, never wiped, never at risk of corruption or being overwritten | owner | analysed in section 6.4: gain is bounded by the shared uplink |

## 2. The model, from its own files

### 2.1 Architecture [P: config.json, inference/model.py, engram.py, tech report]

Technical report: `DeepSeek_V41_Tech_Report.pdf` in the HF repo (read in full this session).

| part | value |
|---|---|
| backbone | 40 layers, hidden 5120, 20-layer causal encoder + 20-layer decoder (CED); decoder global KV is projected from the encoder's final hidden state |
| attention | q low-rank 1280 -> 64 heads x 512; **one** 512-dim KV head (64 rope dims); per-head attention sink (F32[64]); grouped output 8 x (4096 -> 1024) then 8192 -> 5120 |
| sliding window | 128 tokens in every layer, FP8 KV; layers 0-1 SWA only |
| CSA2 | encoder layers 2-19 compression ratio 2 in 3 groups of 6 (`Full + 5 Reuse`); decoder ratio 1 in 5 groups of 4 (group 1 `Full + 3 Reuse`, groups 2-5 `Reindex + 3 Reuse`); indexer 32 heads x 128, top-512; hierarchical candidate pool in the decoder: 2,048 blocks x 8 positions = 16,384 |
| main KV | FP4 E2M1 + E4M3 scale per 16 channels, quantized after RoPE, trained with QAT: **890 B/token** global KV |
| MoE | 384 routed (top-6) + 1 shared, inter 2304; selection = `sqrt(softplus(xW)) + bias` (text: `gate.bias`, image: `gate.bias_vl`), weights from unbiased scores, normalized, x1.5; SwiGLU clamp 10 |
| mHC | 4 residual streams, Sinkhorn 20 iterations, **Single-Pass** (block l uses mixing coefficients produced by block l-1) |
| Engram | layers 1 and 14; n-gram orders 2,3,4 x 8 hash heads (24 rows/layer, 48/token), 256 dims per row, ~16M-row prime-sized tables per head, FP8 rows; compressed vocabulary (NFKC/lowercase normalisation) |
| DSpark | 3 drafter blocks, SWA 128, 5 draft positions per pass, Markov head (rank 256), confidence head; trained after pretraining with the backbone frozen |
| reasoning effort | scalar 1-100 in the prompt; API low/high/max = 50/75/100; 25 -> 100 costs 2.0-3.1x output tokens; 60-80 recovers most accuracy at < half the max budget |
| 1017 vs base | same architecture and config [M: config diff empty]; new weights; shorter outputs (model card) |
| sampling | temperature 1.0, top_p 1.0 (model card) |

### 2.2 Byte ledger of the release [M: all 48 safetensors headers, 96,085 tensors]

| tensor class | GiB | stored as |
|---|---|---|
| routed experts (40 x 384) | 268.95 | MXFP4: I8-packed E2M1 pairs + E8M0 scale per 32 = 4.25 bpw, **18,800,640 B per expert** |
| Engram tables (2 x 384,006,168 rows x 256) | 188.83 | FP8 E4M3 + E8M0 scale per 32 (264 B/row) |
| DSpark routed experts | 6.72 | MXFP4 |
| attention | 4.97 | FP8 E4M3, 128x128 block scales |
| shared experts | 1.32 | FP8 |
| embedding, head (129,280 x 5120) | 1.23 each | BF16 |
| drafter non-expert | 0.66 | mixed |
| vision tower + aligner | 0.65 | BF16 |
| Engram projections | 0.29 | FP8 |
| mHC (`hc_*_fn` 24 x 20480 per sublayer) | 0.15 | F32 |
| routers | 0.15 | BF16 + F32 biases |
| indexer, compressor | 0.07 | FP8/BF16 |
| **total** | **475.2 GiB (510 GB)** | |

### 2.3 Measurements on the weights [M]

| what | method | result |
|---|---|---|
| entropy of MXFP4 expert codes | 12 tensors (layers 3/10/25/37, w1/w2/w3), byte-range downloads | 3.90 bits per 4-bit code; scales 0.97 bits per 8 -> **3.91 bpw vs 4.25: lossless coding saves 8%** (QAT spreads the codes over the grid) |
| entropy of Engram FP8 values | 48 random 16-row blocks of layer 1's table | **6.55 bits per 8**; 3 distinct scale values (0.93 bits) -> **lossless rANS saves ~18-20%** (188.8 -> ~151 GiB) |
| router selection-bias spread | `gate.bias` of layers 0/10/20/39 | std 0.036-0.050 per layer; absolute offsets 9.6-57.6 (selection-only, softmax-free) |

## 3. Quality: the floor and the yardstick

- **The release is the 4-bit floor.** Its experts are MXFP4 already. Anything we re-quantize below that is measured
  against the release.
- **Third-party KL numbers are not comparable across cards** [P, read in full]: each uses its own text set, its own
  scoring tokens, its own unofficial ExLlamaV3 port as the "original" (Mia's card: parity with DeepSeek's code verified
  for layers 0-3 only), no BF16 reference exists. Reported: EXL3 2.9 (Mia, routed 3-bit) KL 0.0137 on assistant tokens;
  EXL3 4.0 / 2.5 (bertholomus) 0.033 / 0.13 on mixed text; GSQ IQ2_XXS 0.170 (Strata); T16 ~1.9 bpw 0.196 (lxe).
- **Our own anchor** [M, S18/S24 records]: QFN 3.18 pack KL20 0.135 (exact routing), served config 0.149, against its
  unmodified W4A16 reference on the 7 S18 documents (3,532 positions). The "GPQA-D 91.4 vs 91.7" in older docs is the
  pack publisher's number, not ours.
- **Yardstick for DS:** the same S18 instrument (top-1, KL20, ppl) against the MXFP4 release's top-20, on the S18 docs
  plus a sample of served traffic, plus one cheap task check (GPQA-D subset, full generation). The numeric KL budget is
  open (adversarial review R9).

## 4. Console inventory and disk plan [M: read-only ssh, 2026-11-14]

- SN810 **512 GB**: 469 GiB filesystem, 415 used, 30 free. Model dir 234 GiB. `/var/tmp/ps5probe-scratch` 124 GiB.
- Other storage: PNY boot stick (85.5 GiB unpartitioned, 43-135 MB/s: archive only), USB SK hynix 256 GB = owner's PS
  storage (never written).
- RAM: 14.9 GiB GPU-usable today (2.85 dense + 12.07 pool); 752 MiB CPU-only tier (S31); engine RSS 392 MB, Python front
  end 65 MB, a VPN 26 MB.

**Keep** (irreplaceable, < 10 GiB, back up to the PNY stick first): `model/pred_s15`, `pred_s17`, `residency_*.txt`, `qual/`,
`traces/`, `dash.jsonl`, `convs/`, `sessions/turns/` (conversation text), `pred17/`, `s33/`, `bench/`, OS, src, builds, `kbuild`.

**Delete** (re-downloadable or rebuildable): `ngram_bf16.bin` 95.4, `experts_exl3.pack` 44.7, `experts_exl3_268.pack`
37.7, `experts_q2.pack` 36.4, `dense*` + `exl3_nonexpert` 18.6, probe scratch 124, QFN session KV + `sess-tier` +
`Downloads` ~26 GiB. Every deletion is confirmed with the owner first.

| DS layout | experts | Engram | trunk/head/drafter/embed/vision | total |
|---|---|---|---|---|
| exact as released | MXFP4 269 GiB | FP8 + lossless rANS ~151 | ~17 | **~437 GiB** (does not fit with margin: review R1) |
| compact | own EXL3 ~3 bits 190 | lossless ~151 | ~14 | ~355 GiB |

Session store cap 16 -> 2 GiB (890 B/token: 2 GiB ~ 2.4M tokens).

Staging so the console serves until cutover: (1) delete scratch + the two unused packs (~228 GiB free; review R12); (2) DS data and
kernel work while QFN serves; (3) at cutover delete the served QFN set, copy the rest of DS, run the gates.

## 5. Physics of decode and prefill

### 5.1 Bandwidth and the miss budget [D]

```
misses per second  = SSD_rate / expert_bytes          6.4e9 / 13.3e6 = 481 (EXL3 3-bit);  6.4e9 / 18.8e6 = 340 (MXFP4)
tok/s              = min( misses_per_second / (240 x miss_rate) , GPU ceiling )
```

| miss rate | 0 cache benefit (100%) | 50% | 25% | 10% | 5% |
|---|---|---|---|---|---|
| tok/s, 13.3 MB experts | 2.0 | 4.0 | 8.0 | 20 | ~25 (GPU-bound) |

The SSD rate during QFN decode measured 5.2 GB/s busy and ~0.5 ms per 2 MB demand miss (R56): see R3 in the review for
why these figures are an upper bound.

### 5.2 Memory [D]

| item | exact FP8 trunk | 4.5-bit trunk |
|---|---|---|
| trunk (attention, shared, head, Engram proj, indexer/compressor, hc f32, router) | 8.2 GiB | **4.4 GiB** |
| KV 128k + SWA rings | 0.11 + 0.003 | same |
| pool | ~5.6 GiB, ~430 slots | **~9.6 GiB, ~775 slots** (5.0% of 15,360) + 752 MiB CPU tier (~57 slots) |

No recurrent state (QFN carries 113 MiB per stream).

### 5.3 GPU ceiling [D]

Trunk 4.4 GiB at ~270 GB/s = ~17 ms; routed 240 x 35.4M = 8.5B weights at 386 Gw/s (trellis) = ~22 ms -> ~40 ms,
**~25 tok/s**. Attention is constant in context: 64 heads x (128 + 512) keys x 512 dims = 42M MAC per layer.

### 5.4 Prefill with CED [D]

Encoder only (8B active/token): an 8k chunk reads 20 x 384 x 13.3 MB = 102 GB (~16 s at 6.4 GB/s) and needs 65.5T FMA
(~20 s at 3.3 TFMA/s) -> GPU-bound, ~400 tok/s. Each turn also replays the last 128 tokens through the decoder (Bounded
Replay), which touches ~87% of decoder experts (1-(1-6/384)^128).

## 6. Levers, ranked, with evidence

### 6.1 The quality ledger principle

Four places to spend the KL budget: **bits** (quantization), **neurons** (intra-expert sparsity), **routing**
(substitution, locality), **experts** (pruning). Measure each curve (KL vs bytes saved) on the same instrument and
spend greedily where the marginal KL per GB saved is lowest. That is the "perfect efficiency" rule.

### 6.2 Levers

| # | lever | evidence | KL cost | experiment |
|---|---|---|---|---|
| L1 | non-uniform per-layer residency + profile from our traffic | [P] MoE-CORE 2610.01950 on DeepSeek-V4-Flash (84/256 resident): per-layer hit range 7.64-12.07 points with equal quotas, same weak layers in every workload; top-6 Jaccard across workloads mean 0.116 | 0 | trace replay |
| L2 | learned recency+frequency replacement | [P] FlashMoE 2601.17063: +51% hit vs LRU/LFU; Who Should Own the Expert Cache 2608.12103: recency ~ oracle frequency | 0 | `policy_sim` on DS traces |
| L3 | cross-layer prefetch (router predictor) | [M] QFN precision 0.80 (S17); [P] MoE-CORE | 0 (latency) | refit on DS traces |
| L4 | deterministic substitution at near-tied scores | [P] MoE-CORE: top-6/7 gap 0.05 percentage points on DS-V4-Flash; availability 92.43% -> 99.97%, +4.7% TPOT; BuddyMoE 2511.10054; PSR 2610.34721 (deterministic logical cache, 2.2-2.3x on OLMoE) | measured | score-gap histogram + KL |
| L5 | residency bias within the trained selection-bias range | [M] bias std 0.036-0.05; [M] QFN S24: -36% reads at no measurable quality cost | measured | displaced weight + KL |
| L6 | router-only locality fine-tune with a trust-KL anchor | [P] ReMoE 2605.27081: +26% reuse on DeepSeek/Qwen, downstream held, 1.77-1.99x decode on Jetson; counter-evidence Cacheable-by-Design 2608.18261 (locality tax real at 137M-340M; rerouting + trained locality ~80% fewer misses at <= 3.4% ppl) | measured | the reference workstation router training |
| L7 | **partial expert reads (intra-expert activation sparsity)** | [P] 2605.08575: gate first, then sparse up/down; up to 90% intra-expert sparsity at 95% benchmark retention; large models with a full shared expert need ~2% of routed neurons at that level | measured | gate-activation statistics from the reference pass |
| L8 | adaptive top-k | [P] ASET (ACL Findings 2026), BEAM 2605.14438 | measured | weight histogram + KL |
| L9 | per-expert bit allocation | [D] SCALING-500B-1T 6.2 optimizer | measured | requant on the reference workstation |
| L10 | DSpark block drafting | [P] PSR: block drafter 2.1-2.9x once compute dominates; [M] QFN S16: speculation loses while I/O-bound | 0 | union-of-experts growth from traces |
| L11 | reasoning effort ~65 by default | [P] tech report | small, by design | served A/B |

**L7 in detail (the format synergy).** The release's MXFP4 experts are not Hadamard-rotated, so neurons stay separable.
MX scale groups are 32 values: each expert repacks **losslessly** into 72 blocks of 32 neurons, up rows and down
columns stored together (down's column scales group along the 2304 dimension, i.e. exactly per 32 neurons). Neuron order
inside an expert is a free permutation (gate rows, up rows, down columns together), so offline co-activation clustering
can pack neurons that fire together into the same block. A miss reads the gate (1/3) and then the active blocks:
`bytes/miss = 1/3 + 2/3 x rho_block`. This keeps the native weights and moves the loss from bits to skipped neurons.
A gate predictor (SmallThinker 2507.20984 / PowerInfer style) could later skip the gate read.

### 6.3 Metal-level items

- GPU fence on the reserved GiB (S26 apertures; plan `docs/S34-LOWMEM-GPU.md`): +~75 slots if it can be lifted safely.
- Userspace trim (a VPN, NetworkManager, journald) + C++ front end linking `deepseek-recipe`: ~100 MB, ~8 slots.
- NVMe: IOPOLL with `nvme.poll_queues` (K1, never run), command size vs MDTS (`max_sectors_kb` 512 today: a 13.3 MB read
  is 26 commands), queue depth.
- Split reads: gate/up first, down second, compute starts before the whole expert lands.
- Engram never on the critical path: addresses depend only on token ids; issue at token arrival (and for drafts/prompts).
- Pool partition encoder/decoder (CED: prefill touches only encoder experts).
- Session-warm residency: save per-conversation hot sets, restore on resume.

### 6.4 Storage bandwidth options [M, S25 + this session]

| source | path | ceiling | verdict |
|---|---|---|---|
| SN810 | Gen4 x4 via the Sony bridge (function 40:02.5) | drive 6.4-6.6 GB/s; link 7.1 GB/s payload | in use |
| internal 825 GB flash (CXD90062GG) | **is the bridge the M.2 hangs off**: same uplink [I, S25] | +0.5-0.7 GB/s at most, plus PS OS encryption and no driver | not worth the risk to the owner's system storage |
| USB SK hynix 256 GB (owner's PS storage) | main-chip USB (additive) | ~+0.9 GB/s (+14%) | PS-OS-encrypted; not readable from Linux without the storage key |
| MaxPayload 512 | link only | link 7.1 -> 7.4 | drive-bound: ~+3% at most |

## 7. Engine fork `runtime-ds/` (specialized, compile-time shapes)

Constants: `L=40, E=384, K=6, HID=5120, HC=4, VOCAB=129280, KVD=512, WIN=128, TOPK=512`.

| op | specialization | cloned from |
|---|---|---|
| q path `wq_a 5120->1280`, `q_norm`, `wq_b 1280->32768`, rope 64 | fused | `matvec_*` |
| SWA KV `wkv 5120->512`, `kv_norm`, FP8 ring | fused with q path | `attn_prep` |
| attention over 128 SWA (FP8) + 512 selected (FP4) keys, 64 heads, one KV head, sinks | key tiles in LDS reused by all heads; split-K combine adds the sink | `attn_split/combine` |
| `wo_a` grouped 8 x (4096->1024), `wo_b` 8192->5120 | one dispatch | `matvec_lds` |
| compressor (Full layers 2/8/14: wkv+wgate ratio 2; layer 20: wkv ratio 1) | only on Full layers | new |
| indexer Full / Reindex (16,384 candidates) / Reuse (none) | static schedule | `idx_*` |
| mHC Single-Pass + Sinkhorn 4x4 x 20 | fused with pre-norm | `hc_*` |
| router `sqrt(softplus)` + text bias, top-6, x1.5 | one workgroup | `router2`, `topk` |
| routed experts: MXFP4 native (block-sparse up/down per L7) or EXL3 3-bit (5120 = 40x128, 2304 = 18x128) | chosen by the ledger | `exl3_*` + new MXFP4 |
| Engram rows: CPU hash at token arrival, io_uring, `wkv 6144->25600`, q/k gating per stream | | PLE `ng_*` path |
| head 5120->129280 | | existing |

## 8. Experimental program

One instrumented pass of our own reference, `ref_ds41.py` (written from DeepSeek's `model.py`/`engram.py`, layer-major,
on the reference workstation), over served traffic records: (1) routing traces, (2) full router scores, (3) per-expert gate activations,
(4) golden per-layer dumps + top-20 reference logits. From it:

1. Belady bound at 430/775/830 slots (decides whether exact routing can reach 5% misses at all).
2. Per-layer working-set curves and L1/L2 replay.
3. Score-gap histogram (L4, L8) and displaced-weight accounting for L5.
4. Intra-expert sparsity curve and block-level activity after co-activation clustering (L7).
5. Requant curves (L9) and router fine-tune (L6).
6. Greedy allocation of the KL budget across the measured curves; pick the operating point.
7. Kernels one by one against the golden dumps; end-to-end greedy match; cutover gates (smoke, quality, soak).

the reference workstation status [M]: 916 GB disk, 350 GB free (the release is 475 GiB: the pass streams one layer's shards at a time and
deletes them); 111 GB RAM held by the owner's vLLM (abliterated QFN), stopped with the "off" script before long jobs;
no torch in system Python (needs a venv).

## 9. The Qwen3.8-2.4T-A95B study (rejected)

[M: HF config] 92 layers (69 GatedDeltaNet + 23 gated attention), hidden 8192, 512 experts top-10 + shared, inter 2048
(50.3M per expert), ~47B parameters used by every token (attention+GDN 40B). [D] At 3.2 bpw the always-used part is 18.8
GB (> RAM) and routed experts 18.5 GB/token: ~24.5 GB streamed per token, 0.26-0.39 tok/s PS5-only, prefill floor
~100-150 s per turn. [P] NVIDIA NVFP4 cards, same harness family: V4.1-1017 vs 2.4T: GPQA-D 92.77 vs 92.55, AA-LCR 80.41
vs 71.5, SciCode 57.58 vs 54.44, IFBench 76.33 vs 79.93, Terminal-Bench 2.1 81.81 vs 76.03.

## 10. Thoughts (author's judgement, not measured)

- The decisive unknown is the per-conversation working set per layer. Everything else is secondary to it; that is why
  the first experiment is the trace pass and the Belady bound, not kernels.
- At 5% residency the substitution and bias levers lose much of their published effect (published at 25-50%
  residency): the resident pool rarely contains the near-tied alternative. L7 (fewer bytes per miss) and L6 (router
  learns to reuse) are the levers whose effect does not shrink with the residency share. I would bet on L7 first.
- DS's architecture is unusually kind to this console everywhere except expert size: tiny KV, no recurrent state,
  encoder-only prefill, deterministic Engram addresses. The whole problem is concentrated in one number.
- A 2.0 tok/s floor and a ~25 tok/s GPU ceiling bracket the outcome; any single number in between is a guess until the
  traces exist. QFN's history (estimated 2 tok/s, serves ~50) says the levers compound more than paper models predict.

## Sources

DeepSeek: [V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017),
[tech report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf).
Quants: [nvidia NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4),
[Mia EXL3 2.9](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw),
[bertholomus EXL3 2.5](https://huggingface.co/bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw),
[ISTA GSQ](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF),
[lxe T16](https://huggingface.co/lxe/DeepSeek-V4.1-Flash-1017-dsx-t16),
[Jundot oQ4e](https://huggingface.co/Jundot/DeepSeek-V4.1-Flash-oQ4e-mtp).
Papers: [MoE-CORE](https://arxiv.org/abs/2610.01950), [ReMoE](https://arxiv.org/abs/2605.27081),
[Cacheable by Design?](https://arxiv.org/abs/2608.18261), [StickyMoE](https://arxiv.org/abs/2607.08780),
[Cache-Aware Joint Router Adaptation](https://arxiv.org/abs/2609.04895), [PSR](https://arxiv.org/abs/2610.34721),
[FlashMoE](https://arxiv.org/abs/2601.17063), [BuddyMoE](https://arxiv.org/abs/2511.10054),
[Intra-expert sparsity](https://arxiv.org/abs/2605.08575), [SmallThinker](https://arxiv.org/abs/2507.20984),
[ASET](https://aclanthology.org/2026.findings-acl.2140.pdf), [BEAM](https://arxiv.org/abs/2605.14438),
[MoBE](https://arxiv.org/abs/2508.05257), [SSD-LLaMA](https://arxiv.org/abs/2609.18110),
[Who Should Own the Expert Cache](https://arxiv.org/abs/2608.12103).
Qwen3.8-2.4T: [config](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B), [NVFP4 card](https://huggingface.co/nvidia/Qwen3.8-2.4T-A95B-NVFP4).
