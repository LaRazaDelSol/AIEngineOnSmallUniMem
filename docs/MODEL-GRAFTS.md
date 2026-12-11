# Model grafts: context-to-nothing and the best of every architecture (S36, 2026-11-16)

Closes the question `KV-FOOTPRINT-RESEARCH.md` opened for Flash-Next ("DeepSeek-V4.1-Flash keeps 890 B per
token; we keep 15,808 — how far down can we go without retraining?") and generalizes it: **how do we graft
the great parts of every model family onto the GLM-5.3-Flash chassis, all custom, all gated?**

Owner rule applied throughout: benchmarks mean nothing; the gates are **real long-horizon usage** (the stored
123k/194k agent conversations, tool loops, multi-agent) plus the two standard instruments (S18 quality:
top-1/KL20/ppl vs the 4-bit reference; the ledger: tok/s from bytes).

## 0. TL;DR

| layer | what | verdict |
|---|---|---|
| **Native (free by choosing GLM-5.3-Flash)** | MLA shared K/V latent (512), IndexPool 4:1 *trained* key merge, 34/45 linear-attention layers (76% of layers keep **zero** per-token cache), NoPE, 1M RoPE, mHC, 3.01× less attention compute / 4.44× less KV than the flagship (vendor) | the model *is* the chassis for grafts; ~half of the "great parts" come with the weights |
| **Training-free ladder (we build)** | int8 → Hadamard-rotated int4 latent KV, int4 indexer keys, **tiered residency** (S32 step-D mechanics), 128-position FP8 window, session-store persistence | **~1–1.5 KB/position effective at 1M context ≈ 1.5–2.2 GB resident = the DS4.1-Flash 890 B regime, without retraining** |
| **State grafts** | KDA recurrent state fp32→bf16→int8-rotated (142 MB→71→36 MB/stream), ReplaySSM-style checkpoint/replay for branch/draft streams | 8 concurrent agents: 1.14 GB → 0.29 GB of states |
| **Moonshots (research-grade, explicit risk)** | cross-layer latent delta (training-free "Reuse"), 2:1 position pooling of the latent (approx "token merging"), E2M1 non-uniform indexer codebook | each is a bounded experiment; each has a kill gate; none is promised |
| **Grafts from other models (registry, §6)** | Gemma K=V (free via MLA), Kimi KDA (inherited), Qwen PLE (lost; optional cerebellar), Edge0 prerouter (speed), Flint sinks (1 line), DSpine (stays rejected) | one row each, status honest |

---

## 1. What DS4.1-Flash's 890 B actually is (recap from `KV-FOOTPRINT-RESEARCH.md` §2)

arXiv 2609.19969, decomposed there: (a) **layer roles** — only 4/40 layers own main KV ("Full"), 4
"Reindex" rescore, 30 "Reuse" borrow another layer's KV *and* its top-k indices — trained in; (b) **shared
K=V latent** (MLA 512) — trained in; (c) **token merging** (encoder m=2, two tokens per entry) — trained in;
(d) **FP4 E2M1 cache with QAT** — trained in; (e) **128-token sliding window stays FP8, not counted in the
890** — inference-time; (f) **persistent tier**: SSD keeps only the global KV, window is replayed from the
last 128 tokens — inference-time.

So of the six mechanisms, **four are trained-in and two are inference-time**. The inference-time pair
(window tiering + persistent tier) is exactly what S32 step-D and the session store already are. The
trained-in four are what the owner asked to "bring in" — §2 shows three of them arrive with the GLM-Flash
weights, and §3–§5 show the training-free stand-ins for the rest.

## 2. What GLM-5.3-Flash gives for free (the native grafts)

| DS4.1 mechanism | GLM-5.3-Flash equivalent | in the weights? |
|---|---|---|
| shared K=V latent (MLA) | **MLA, kv_lora 512, NoPE** (qk_rope_head_dim = 0), 11/45 layers | yes — and NoPE means the *whole* 512 latent rotates cleanly for our Hadamard int4 (rope-free rows are the rotation-friendly case) |
| token merging m=2 | **IndexPool, kpool = 4, weighted (trained `index_kpool_compress_ape/gate`), tail-always** — a 4:1 merge of *indexer keys* with a learned compressor, in-graph (llama.cpp #27773 does the pooling in the graph) | yes — stronger than QSA's inference pooling (r=4, no learned gate) |
| layer roles (Full/Reindex/Reuse 4/4/30 of 40) | **3:1 hybrid: 34 KDA (fixed state, no per-token KV) + 11 DSA** — 76% of layers carry zero per-position bytes; vendor: 3.01× less attention compute, 4.44× less KV vs GLM-5.3 | yes — the *ratio* is worse than DS4.1's 10% Full (24% DSA) but KDA state is 142 MB fixed vs DS4.1's Reuse trick; see §3 |
| FP4 QAT cache | — (no QAT in the release; official cache quant in production is hybrid INT8/FP8/BF16 per the z.ai serving writeup) | **no — this is our k4v4 rung, §3** |
| 128-window FP8 | — | no — trivial to add, §3 |
| persistent tier (SSD global KV) | — | no — **we have it already** (S25 session store, 1 s resume) |

Plus two non-context benefits that are also native: **mHC** (the scaling-efficiency mechanism, DeepSeek-V4's
formulation with tensor names — llama.cpp inherits it by `pass`), and **MTP** (the speed graft, §7 of the
pivot doc). The reason the model selection doc's shortlist never picked GLM-Flash is now the pivot: it is the
only 2026 release that ships *all four* context mechanisms a 16 GB machine needs.

## 3. The training-free ladder: GLM-Flash to the 890 B regime

Per-position bytes, 11 DSA layers, 1M context. [C] computed from config.json; [R] rung = repo mechanism;
quality gates = needle + S18 KL + long-horizon task eval.

| rung | latent (per DSA layer) | indexer keys | **bytes/pos** | stored @1M | **resident (tiered)** | quality gate | engine work |
|---|---|---|---|---|---|---|---|
| bf16 (today's format, no quant) | 1,024 B | 256 B (128/4) | 13.3 KB | 13.3 GB ✗ | 13.3 GB ✗ | — | — |
| int8 latent + int8 keys (S32 rung B analog) | 512 B | 256 B | 7.7 KB | 7.7 GB | 7.7 GB | KL ≈ +0.002–0.005 (R85 precedent on QSA k8v4) | `lat8` kernel: int8 latent + per-512 step |
| **rot-int4 latent + int8 keys** (k4v4 rung C, generalized to the 512 latent; Hadamard 256→512, MSE-optimal step, query rotated alike) | 256 B | 256 B | **5.1 KB** | 5.1 GB | 5.1 GB | S32 measured k4v4: KL +0.0016 vs q8, needle 70/70 precedent (vLLM nvfp4 KV, Flash-Next) | row geometry 132 B → 128 B; `*_kq4*` kernels exist |
| **+ int4 indexer keys** (S32 rung A': one scale per 4-token pool) | 256 B | 128 B | **4.2 KB** | 4.2 GB | 4.2 GB | selection near-ties only (S32 A' design) | idx_score int4 |
| **+ tiered residency** (S32 step D: newest-4096 + selected-2048 + hot-256 in pool; everything else in the session store on SSD; block→slot attention + page defrag + slot return = the S33 "what is left" list) | — | 128 B | **~1–1.5 KB effective** | 4.2 GB on SSD | **1.5–2.2 GB in RAM** | S32 churn measured on Flash-Next: 95.7% of selections in newest-4096 or ≤256 tokens old → a 256-hot-set misses 4.3% = 262 block reads/token ≈ 0.55–1 MB ≈ 9 MB/s at 17 tok/s — "the drive can do that without trouble"; re-measure on GLM DSA selections (P1) | the one real build: slot-table attention over evicted pages + defrag + return (S33 estimated +6–8% decode at 197k, ~+11% at 262k, ~0 below 16k — on *Flash-Next*; on GLM the pool saved is 4.2 GB → 1.5 GB = +30% pool at 1M) |
| **+ 128-position FP8/bf16 window** (DS4.1's uncounted window; the newest 128 positions never quantized) | mixed | mixed | ≈ 4.2 KB stored | 4.2 GB | +0.7 MB | exact-by-construction for the window | one format switch per position (the per-page format flag S25 item 3 already has) |

**Headline: tiered rot-int4 on GLM-Flash ≈ 1–1.5 KB/position effective ≈ 1.0–1.5 GB at 1M context — the
DS4.1-Flash 890 B regime, training-free.** The stored (SSD) cost is 4.2 GB at 1M — the session store's
existing 16 → 32 GB cap (`--kv-store-gb`) covers it; the S25 1 s-resume and S30 8192-tick resume points work
unchanged (the row size is a manifest field).

The honest gap vs DS4.1 *stored* bytes (4.2 vs 0.9 KB): DS4.1 wins on a 128 GB box where everything is
resident; on a 16 GB box **resident-effective is the number that matters**, and tiering closes it. If the
owner wants the stored-bytes win too, that is moonshot (a) below.

**Indexer scan cost (the new bound at 1M):** scoring reads every pooled key: 1M/4 pools × 128 × 11 layers
× 1 B (int8) = 3.4 GB/token ≈ 39 ms at the S33-measured ~87 GB/s page bandwidth — **int4 keys halve it to
~19 ms**, and kpool-4 + radix selection (S33: 115 → 64 µs/layer) keeps the compute side flat. At 262k the
scan is 0.9 GB ≈ 10 ms (int8) / 5 ms (int4) — same order as the S33-measured 1.7 ms/cycle Flash-Next number
scaled. This, not the latent, is what a 1M-context decode costs; budget it in the ledger as its own term.

## 4. State grafts (the KDA side of "context is nothing")

| item | fp32 (today) | graft | after |
|---|---|---|---|
| KDA recurrent state, 1 stream | 142 MB (34 × 64 × 128² × 4 B) [C] | bf16 with per-channel scale | 71 MB |
| | | **int8 + Hadamard rotation** (the state is a running outer-product sum; rotated rows are near-Gaussian → the TurboQuant argument applies; decay gate keeps entries bounded, `gate_lower_bound` −5.0 is the stability anchor) | **36 MB** — gate: state drift over 50k tokens + KL |
| session-store resume snapshot (S25: 118 MB point on Flash-Next) | 142 MB | int8 | 36 MB → 120k resume 1 s → ~0.5 s |
| 8 concurrent agent streams | 1.14 GB | int8 + **ReplaySSM-style checkpoint/replay** (z.ai's production lever on this exact model: don't hold 8 live states, hold 1 + checkpoints, replay the stragglers — the S39 branch cost that killed that design: 8 × 150 MB → 8 × 36 MB = 288 MB, which *resurrects* multi-stream serving) | 0.29 GB |

ReplaySSM on PS5 = their existing snapshot/restore machinery (`gdn_stepb` already takes separate
state_in/state_out for verify checkpoints) pointed at int8 states. No new primitive.

## 5. Moonshots (research-grade; each one experiment, each with a kill gate)

**(a) Cross-layer latent delta — training-free "Reuse".** DS4.1's 30/40 Reuse layers are trained; but the 11
GLM-Flash DSA layers all read the *same hidden stream* into the *same 512-d shape* (NoPE, same kv_a/kv_b
family). P0 experiment (one afternoon, GPU workstation, no console): run 2–3 long prompts, cache the 11 per-layer
latents, measure the off-diagonal correlation and the best-rank-128 approximation error of each layer's latent
against a shared layer-0 basis. **Gate:** if per-layer residual at int8+rot beats per-layer full int4 in
KL/needle, store `shared 512 (int4) + 11 × residual (int4, 256 B)` = 3.9 → **~2.3 KB/pos stored** — the
stored-bytes gap of §3 closes without retraining. Kill: correlation < 0.6 (independent layers) or KL +> 0.03.
(Their KV doc flagged the same trick for Flash-Next as "research-grade, not recommended first" because K was
RMS-normed-per-head and non-linear; the MLA latent is a linear projection of the hidden state — the premise
is *better* here.)

**(b) Training-free 2:1 position pooling of the latent — approx "token merging".** DS4.1's m=2 is trained.
Inference approximation: store the latent per 2 positions (a learned 2:1 merge is `index_kpool`-style but for
the latent); attention at a query position reads both entries of its pair. Exact if both kept (2× the read,
half the store — a bytes/traffic trade, gated by the indexer-scan budget of §3); lossy if merged (gate:
needle + KL). Cheap to try because the k4v4 row layout already groups positions.

**(c) E2M1 non-uniform codebook for indexer keys.** Their k4v4 deliberately used the uniform MSE-optimal step
("TurboQuant's argument, *without* its non-uniform codebook, so the decode is one FMA per element"). DS4.1's
QAT'd E2M1 is a 4-value codebook {±1, ±2}. One experiment: E2M1 keys + the one extra FMA for the ±2 class —
if the indexer selection flips < 1% vs int4-uniform at 262k (measure with `PS5LM_SELSTAT`), take it; it halves
the indexer's 3.4 GB 1M scan.

**Not moonshots (kept out of scope):** exact m=2 trained merge, trained Reuse roles, KDA-ification of the 11
DSA layers, PLE re-addition — all require retraining; the owner's "custom" is engine-side custom.

## 6. Other-model graft registry (one row each)

| benefit | from | graft into GLM-Flash | mechanism | status |
|---|---|---|---|---|
| K=V shared latent | Gemma 4 (K-as-V), DS, Qwen | **native (MLA)** | — | done by model choice |
| 5:1 sliding/global window | Gemma 4, Flint | **covered by 3:1 KDA/DSA** | KDA = local state; DSA top-2048 = global retrieve | native |
| delta-rule linear attention | Kimi K3 (KDA source) | **native** | llama.cpp `kimi-linear` = reference impl to diff | inherited |
| n-gram engram drafts (free speed) | Qwen Flash-Next PLE | lost in pivot | if MTP+PLD acceptance underdelivers on GLM: a small **cerebellar n-gram/pattern net** (~100 MB, trained on GLM traces, S39 §9.4 design) reading the trunk — the custom stand-in | optional, P3 |
| trained pre-router (+59% decode) | Edge0 (arXiv 2609.18063) | router predictor | their S15/S17 pipeline (ridge + refit on 11.7k tokens) re-run on GLM traces; Edge0's trained-MLP variant as the stretch | speed graft, P2 |
| attention sinks (pinned tokens) | Flint / streaming-LLM | 1–4 pinned positions per DSA layer in the hot tier | one config line in the tiering | free |
| 5-tap drafter | DSpine | — | **stays rejected** (S18: slower than native MTP; 16-draft state cost 1.8 GB) | kill-list |
| EPD prefill offload (TTFT) | z.ai production (SGLang, Chinese chips) | prefill on a GPU workstation, KV+state ship over 1 GbE (~0.25 s for 10k tokens), decode on console | their SCALING §4 wire protocol + the S25 store as the transport | long-horizon lever, P3 |
| per-layer expert union prefill | Cohere/Strata (R1) | their S20–S22 wide prefill, already built | each expert read once per 4096 chunk | native to engine |
| wavefront batch | their SCALING §3 | B=256 decode of independent streams (eval sets, agent swarms) | kernels exist (`exl3_xmvl`); step driver new | P3, if multi-agent usage grows |

## 7. Why grafting is cheap in *this* engine

The pivot generalizes `flash_engine.hpp` to a **model descriptor** (SCALING step 1: L, E, K, HID, mixer
type, KV shape, state shape read from config.json; the 125B md5 must survive). A "benefit" is then exactly:
**one kernel family + one descriptor field + one quant ladder rung + two gates** (quality instrument,
ledger number). Nothing about grafting requires touching the one-cb pipeline, the slot cache, the streamer,
the session store, or the server. Validation stays the S13 pattern: HF `glm5_next` CPU reference + merged
llama.cpp as independent cross-reference + md5 + S18 instrument + **the long-horizon task set** (stored
agent conversations: tokens, resume time, tool-loop completion — the owner's actual usage bar).

Build order (each = one bounded experiment): ① ladder rungs 2–4 (rot-int4 latent, int4 keys, window,
tiering — the S33 leftover list, now load-bearing); ② state int8 + replay; ③ moonshot (a) — the P0
correlation study is Spark-only and decides whether it is real; ④ registry rows as their levers come due.

## 8. What this doc does not claim

- The tiered-residency numbers reuse S32's Flash-Next churn measurements; GLM's DSA selection churn is
  **unmeasured** (P1: `PS5LM_SELSTAT` on a stored GLM conversation). If GLM's indexer is less sticky than
  QSA's, the effective-bytes floor rises toward the stored 4.2 KB.
- Int8-rotated KDA **states** are unmeasured anywhere in public; the gate is state-drift + KL, and the kill
  is "revert to bf16 (71 MB), which already fits."
- Moonshot (a) is 50/50 a priori: MLA latents are linear-projection-correlated (in favor) but 11 DSA layers
  over 45 depth with diverging roles (against). The study decides; nothing downstream assumes it.
- "Context is basically nothing" is stated as **resident-effective** bytes at 16 GB. On a 128 GB box DS4.1
  still stores 4× fewer bytes; we do not claim the stored-bytes crown.

## Sources

- `KV-FOOTPRINT-RESEARCH.md` (890 B decomposition, R85 k4v4 rung, S32 churn, step-D design, DSpine verdict); arXiv 2609.19969 (DS4.1)
- `zai-org/GLM-5.3-Flash/config.json` (kv_lora 512, qk_rope 0, IndexPool kpool 4 + trained compressor, 34 KDA / 11 DSA, hc_mult 4); z.ai blog/docs (3.01×/4.44×, IndexPool, production hybrid INT8/FP8/BF16 cache + ReplaySSM + Layer Split on bandwidth-constrained chips)
- llama.cpp #27773 (k-pool pooling in-graph; ~1 GB precision-sensitive tensors unquantized; `kimi-linear` KDA mapping; DSV4-mHC inheritance); `dsv4`/deepseek4 sources for the indexer cache layout
- `SCALING-500B-1T.md` §4 (EPD/cluster wire), §6 (quant pipeline); S33 `idx_*` measurements; S25 session store; S18 DSpine rejection; S15/S17 predictor pipeline; arXiv 2609.18063 (Edge0); arXiv 2609.36173 (DSpine)
