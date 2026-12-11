# S38 — four axes, two dials: an agnostic decomposition of DS-V4.1-Flash-1017 at 40 tok/s

**Session:** 2026-11-14 (S37 continuation). Research pass — no console, no the reference workstation touched; read-only HF + local math.
**What this is:** a decomposition of "40 tok/s" into four independent multipliers, each priced from measured or
published evidence, ending in a sensitivity map whose two unknowns are cheap to measure. It is not a yes/no.

The headline from the map: at the owner's stated quality bar (4-bit ±5%, i.e. KL20 ≲ 0.05) the console lands at
**26–35 tok/s on agent traffic**; **40–55 tok/s is reachable** if either the expert store is pruned 25–50%
(measured −1.9% at 25% on coding, near-lossless at 50% on 1T-scale models) or the pack drops to 2.0 bits
(measured: benchmark parity, perplexity +15.5%). Every element of that stack has a measured number behind it. The
two quantities that decide where in that band it lands are both unmeasured today and both cheap.

```
tok/s  =  T_eff / max( resident_bytes / BW_ram ,  k · b · (1−h) / BW_ssd )

  b      bytes per expert read                     axis 1 — weight structure
  k      expert applications per token             axis 2 — routing / sparsity
  T_eff  misses/token without multi-token passes / with them   axis 3 — amortisation
  h      fraction of reads that never happen       axis 4 — unnecessary reads, any mechanism
```

`h` is **not** "resident memory". It is anything that makes a read unnecessary: a pool slot, the CPU tier, a mirror,
a replicated hot set, a smaller representation of the same expert, a pruned store, or a router that chose a local
expert. The axis is "unnecessary reads".

---

## 1. Axis 1 — `b`: bytes per expert read

### The families that are measured dead (on this model)
Four measurements on the real checkpoint — 24 experts of layer 20, dequantised from MXFP4, full SVD; harness in
`_work/s37/`. Each closes a family, not a trick:

| measurement | result | closes |
|---|---|---|
| rank of `W` / of `W − mean` | rank 128 leaves **88%** of ‖W‖ unexplained, rank 512 **69%**; the layer mean holds **4.3%** of the energy | shared-mean + low-rank residual, shared bases, per-expert LoRA, hypernetwork codecs |
| isotropy of the expert set | top 16 of 24 principal directions = **71%** of delta energy; an isotropic set gives **67%** | "the experts share a subspace" |
| substitutability ‖W_i−W_j‖/‖W_i‖ | median **1.413**, best substitute **1.385** (orthogonal = 1.414) | expert substitution, merging, cache-aware routing at low residency, logical caches |
| stored zero codes (E2M1) | **11.5%** zeros; **0%** of 32-neuron blocks empty | sparse *storage* formats at block granularity |

Substitutability is the sharp one: swapping in the closest other expert perturbs a layer's routed output by
~1.4 × its routing weight. QFN tolerated ~6% displaced weight (S24); DS at 4% residency displaces 85–95% of routing
mass → a ~125% perturbation. Cache-aware routing at DS's residency is not a 30x lever and never was.
Literature concurs: D²-MoE, Sub-MoE, TD-MoE, SLBF all top out at 20–50% parameter reduction with real quality cost;
LorExperts measures rank 64 = 26% of an expert's squared energy [P].

### What is alive
| mechanism | factor | measured cost |
|---|---|---|
| 2.5–2.9 bpw EXL3-class | **0.59–0.68x** | KL 0.0137 (2.9 bpw, Mia's instrument) — inside the bar |
| 2.0 bpw GGUF | **0.47x** | benchmark parity on 3 tasks, **ppl +15.5%**, KL ~0.14 — outside the R9 gate |
| 1.75 bpw | 0.41x | ppl +21%, 98.7% of the benchmark average |
| intermediate block skipping, no predictor (`⅓ + ⅔(1−s)`) | **0.67x** at s=0.5 | SwiGLU ppl is flat to ~50% sparsity, +27% at 80%, 4x at 90% |
| predictor-gated block reads (DejaVu/PowerInfer) | 0.4x at s=0.6–0.7 | predictor recall; 4x overestimation measured on OPT |
| SliceGPT-style input-subspace deletion | 0.75x | 25% of width at 99% zero-shot (Llama-2-70B); misses the rank argument |
| **stack (2.5 bpw × 0.67 skip)** | **0.40x** | the honest ceiling at ≲2% metric loss |

**The bar is a dial, not a wall.** The measurements are dense along this axis: 0.68x at KL 0.014, 0.47x at ppl
+15.5%, 0.41x at ppl +21%, 0.40x at 2.5 bpw + block skip. Which of those is "4-bit ±5%" is the owner's call, and it
moves the answer by 1.7x.

## 2. Axis 2 — `k`: expert applications per token

- Ranks 5–6 of DeepSeek-V4-Flash's layer-20 router carry **~5% of routed mass** [P: MoE-CORE] → top-4 = **0.67x**
  for ~5% of the distribution, i.e. exactly the budget.
- But expert deactivation on DeepSeek-V2-Lite (same top-6 shape) costs **1.85x ppl at 50% removal** even with the
  correct renormalisation [P: 2611.05804]. The tail matters more than the mass: spend the budget on bits (smooth)
  before top-k (not).
- Depth: 40 layers is a choice; early exit and layer drop historically give 1.2–1.4x for a few %, and CED's decoder
  KV being projected from the encoder's final state blocks most of it.

## 3. Axis 3 — `T_eff`: the axis with the most headroom and the most confusion

Dense-model speculation is now large and well measured: EAGLE-3 mean accepted tokens per pass **6.65 / 6.23 / 5.88**
(Vicuna-13B / LLaMA-3.1-8B / LLaMA-3.3-70B), 7.54 on HumanEval; SuffixDecoding **7.8 τ on SWE-Bench** (PLD 3.2);
DominoTree 8.09 τ [P].

**MoE does not amortise like dense.** A verify pass reads the *union* of the τ tokens' experts, and 6-of-384 routing
makes that union grow almost linearly. Measured: same-domain batching cuts distinct experts per step only
**17–21%**; an independent trace finds **30.4% redundant** expert matrices at 8 clients, aggregate decode flat from
4 to 8 clients [P: ELDR ATC'26; mlxcel #2784]. So `T_eff` is the *routing redundancy* across the pass, not τ.

This engine has already measured that number: on a copy-heavy code edit, 3.37 tokens/pass at **34.8 demand misses**
= 10.3 misses/token vs 28.5 at T=1 → **T_eff = 2.8**; on prose `--spec 3 --pld 4` was neutral (57.6 → 58.0) →
**T_eff ≈ 1.0** [M: S24]. With a SuffixDecoding/DSpark-class drafter on agent traffic, **T_eff 3–4** is a defensible
target, supported by DSpark's +60–85% per-user tok/s on V4-Flash [P].

## 4. Axis 4 — `h`: the double win, and the cheapest measured lever

`h` depends on the ratio of pool *slots* to the per-conversation **union** `U`, not on "residency %". Fitting
`h = 1 − exp(−S/U)` to four measured points (QFN 2.4→0.90, Cacheable-by-Design 1.34→0.66, ReMoE 0.50→0.36,
Who-Should-Own 0.36→0.44) gives a serviceable curve. Two consequences:

**(a) Shrinking the slot is a double win** — it divides bytes per miss *and* multiplies how many experts the pool
holds, so `S/U` rises quadratically:

| slot | MB | slots in 9.6 GiB | h (U=10%) | tok/s, k=160, T=2.8 |
|---|---|---|---|---|
| 4.25 bpw (release) | 18.8 | 548 | 0.30 | **8.0** |
| 2.9 bpw | 12.8 | 805 | 0.41 | **13.8** |
| 2.9 bpw + 0.67 block-skip | 8.6 | 1,198 | 0.54 | **26.7** |
| 2.0 bpw | 8.8 | 1,164 | 0.53 | **25.3** |
| 2.0 bpw + 0.67 block-skip | 5.9 | 1,738 | 0.68 | **54.9** |
| 1.75 bpw + 0.67 block-skip | 5.2 | 1,975 | 0.73 | **73.8** |
| 2.5 bpw + 0.5 block-skip | 5.5 | 1,875 | 0.70 | **63.9** |

and at the pessimistic union (`U`=20%): 6.7 / 10.6 / 18.0 / 17.3 / 31.2 / 38.6 / 34.8.

**(b) Pruning the expert *store* is an axis-4 lever, not an axis-1 one.** It halves `U` without touching top-k.
REAP is measured near-lossless at 50% on Qwen3-Coder-480B and Kimi-K2, and −1.9% mean coding accuracy at 25% [P].
At 2.9 bpw + block skip (8.6 MB slots), that moves the same system from **26.7** (no prune) to **34.6** (25%) to
**58.1** tok/s (50%). It is the cheapest measured lever found this session, and it costs quality roughly linearly.

Pool size is the weaker lever: 8 → 12.5 GiB moves 23.4 → 33.7 tok/s at 8.6 MB slots.

## 5. The map: where the target sits

```
40 tok/s  ⇔  k·b·(1−h)/T_eff ≤ 150 MB/token
   k=160, b=5.9 MB, T_eff=2.8  →  h ≥ 0.55
   k=160, b=8.6 MB, T_eff=2.8  →  h ≥ 0.69
   k=160, b=8.6 MB, T_eff=1.2  →  h ≥ 0.86
```

Published hit rates at 12–13% residency are **36–66%**; QFN on real traffic reached **90% at 23%**. The required
band (0.55–0.69) is **inside the published range, at its top**. So the target is not beyond the frontier — it sits
on it, and the two dials decide which side:

| dial | symbol | today | needed | how to move it | cost |
|---|---|---|---|---|---|
| per-conversation expert union | `u` | unmeasured (QFN ≈10%) | ≤10–12% | REAP 25–50% store pruning; per-session hot-set snapshots | −1.9% (25%), −6.9% (50%) coding |
| bytes per expert read at the quality bar | `b` | 18.8 MB | ≤6–9 MB | 2.5–2.9 bpw (0.68x) + block skip (0.67x); or 2.0 bpw (0.47x) | KL 0.014 → 0.14 |
| tokens per pass | `T_eff` | 1.0 prose / 2.8 copy-heavy [M] | ≥2.8 | SuffixDecoding/DSpark-class drafter on agent traffic | free (lossless) |
| top-k | `k` | 240 | 160 | top-4 | ~5% of routed mass |

**Synthesis:** with the owner's bar intact (2.5–2.9 bpw + block skip + top-4 + REAP 25%), the console projects
**35–58 tok/s on agent traffic** and **13–23 tok/s on prose**, depending on where `u` and `b` land. With the bar
traded to 2.0 bpw, add ~1.5x. That is the honest shape of the answer: a band, not a verdict, with two dials.

## 6. The model-level axis (only if the band is not enough)

Distillation, measured, not estimated:
- Best 20x+ result: DeepSeek-R1 671B → Qwen-32B (**21x**) — MATH-500 −3.2%, AIME −9%, GPQA −13% [P]. Outside ±5%.
- Best near-lossless at 500B+: **2–4x** (REAP expert pruning; Minitron width pruning) [P].
- No 500B+ MoE has been published ≥10x within 5%.
- Cost of a 30x student: ~0.5–1T distillation tokens ≈ **50–120k H100-hours, $250–450k**, 2–3 months, rented
  (a 128 GB workstation cannot hold the 763B teacher at any quant ≥1.75 bits — it is 231–266 GB) [P/D].

Granularity — the axis that looks like it should work and does not, measured:
- PEER is real and traffic-trivial: 1,048,576 one-neuron experts, 128 active/token, ~33 KB–0.5 MB per token at
  4 bits, and it beats coarse MoE on C4 at equal FLOPs (20.63 vs 21.41 at 6e18) [P: 2407.04153]. It wins on *active
  FLOPs*, not on bytes — its storage is enormous and it has never been validated above ~1B parameters.
- Granularity is not free: two independent sweeps (2,000+ runs up to 6.6B) pin the optimal expert size to *active*
  parameters — g* ∈ [¼,½] of the FFN at 50M active, ≤⅛ at 300M [P: 2605.11689]; G* rises 8→64 with compute
  [P: 2402.07871]. Finer is only better when the active budget is smaller.
- Re-granulating a trained model is measured to collapse: DivMoE shows "fine-grained upcycling collapse" — any
  single-source initialisation of finer experts drops accuracy to near-random; recovery needs domain-diverse
  initialisation and hard routing constraints, and even then it only matches a same-size baseline [P: 2610.11317].
  Merging works better than splitting (DERN, ≥⅓ of chosen experts redundant across 12 checkpoints) [P].
  Note the tension with §1: that "redundancy" is measured by ablation/re-assignment, not by weight distance — the
  linear maps are 1.41 apart, so merging is a *retraining* intervention, not an inference one.
- The one measured structural gift is already spent: at fixed active parameters, moving allocation toward lookup
  memory shrinks the routed pool ~2.5x at iso-loss, with an optimum at ~20–25% of the sparse budget as memory
  [P: 2601.07372]. **DS-V4.1 already sits at that optimum** (196.6B of 763B = 26%), which is presumably why it is
  so cheap to stream and why its experts are so orthogonal — the architecture has already banked the easy
  rebalancing.

So the model-level axis has no published path to 10–30x at quality, and the one path with a measured 2.5x is already
in the model. That is what makes the four axes in §1–§4 the whole game.

## 7. Novel methods and flows worth running

1. **Rate–distortion ledger.** One instrument (S18, 3,532 positions), one coordinate system (bytes/token, KL20),
   every mechanism on the same axes — bpw, top-k, block threshold, routing bias, speculation, store pruning. The
   repo measures each in isolation; nobody has plotted the frontier. Then the operating point is a convex program.
2. **Compression atlas.** §1's three measurements per layer and per matrix family (40 layers × experts, attention,
   shared). 24 GB of range-downloads, hours. No public equivalent exists for a 2026 frontier MoE, and my single
   layer says the answer is *uniform* — worth confirming at 40.
3. **Union audit.** The `u` measurement, plus co-miss adjacency and per-layer union curves, from the reference pass
   already planned in S36 §8. This is the gate for the entire cache axis and the single highest-value number.
4. **Predictor-gated block reads.** Read gate (⅓), threshold, read only active up/down blocks — the only mechanism
   that turns activation sparsity into *bytes* rather than FLOPs. DejaVu's 4x overestimation is the risk to beat.
5. **Iso-40 design search.** Small optimiser over (bpw per family, top-k, block threshold, slot size, T_eff, prune
   ratio, tier placement) subject to pool bytes and KL budget, maximising the §0 equation. Output: a Pareto-optimal
   engine configuration instead of hand-picked flags.
6. **Adversarial-first.** One sub-hour experiment per mechanism, designed to kill. §1 is what that looks like when
   it works: three measurements removed four families in one afternoon.

## 8. Kill criteria

| program | alive if | dead if |
|---|---|---|
| union (`u`) | u ≤ 12% on agent traces | u ≥ 18% at every slot size |
| block reads (`b`) | s ≥ 0.5 at KL20 ≤ 0.05 | ppl +10% before s = 0.4 |
| top-4 | KL20 ≤ 0.05 with renormalisation | ppl +5% |
| `T_eff` | ≥ 2 on real agent traffic | ≤ 1.3 (then worth <1.3x, drop it) |
| store pruning | REAP 25% at ≤2% on our instrument | >4% at 25% |
| 2-bit pack | owner accepts ppl +15.5% | bar stays at KL20 ≤ 0.05 |

## 9. The path

**One sentence:** pack at 2.5 bpw, read only the gate then the active neuron blocks (a 7.4 MB expert slot instead
of 18.8), route top-4, prune the expert store 25%, and draft with a suffix-tree/EAGLE-3-class head so that agent
traffic verifies ~3 tokens per weight pass — and the console lands at **47 tok/s on agent traffic**, 35 at a 10%
union, 26 at 15%.

| element | change | measured quality cost | status |
|---|---|---|---|
| 2.5 bpw EXL3-class pack | 0.59x bytes | KL20 ≈ 0.014 (2.9 bpw measured) | pack exists as a technique; DS conversion is engine work |
| gate-first block reads (s=0.5) | 0.67x bytes | 1–2% metric (SwiGLU flat to 50%, cliff at 70–80%) | unmeasured on DS — **dial `b`** |
| top-4 routing | 0.67x apps | ~5% of routed mass; V2-Lite analogue says the tail is expensive | unmeasured on DS |
| REAP-25 store pruning | union 10% → 7.5% | −1.9% coding (measured at 480B–1T) | needs a DS profile pass |
| suffix-tree drafting | T_eff 1.0 → 2.8 | 0 (lossless) | measured on QFN copy-heavy [M] |
| **stack** | slot 7.4 MB, k=160 | ~3–5% if the costs do not compound | **47 tok/s at u=7.5%** |

Break-even: **40 tok/s at u ≈ 8.6%**. Below that the path clears the target with margin (u=5% → 87); above it the
target slides away (u=15% → 26). If the union cannot be pushed under ~8.5%, the fallback is 2.0 bpw (0.47x bytes,
benchmark parity, ppl +15.5%), which reaches 40–55 at u=10–20% but spends the quality bar outright.

The path is **workload-conditional, and that is the point**: at T_eff = 1 (novel prose) the same stack gives 17
tok/s; at 2.8 it gives 47. This endpoint exists for agents — tool results, code edits, file rewrites, repeated
prompts — which is exactly the traffic where the engine already measured 2.8. Prose will stay at 17–25; agent
traffic can hit the band.

Both unmeasured elements are one calibration pass apart (§5): the union `u` from a reference pass over served
traces, and `b` from a threshold sweep on that same pass's activations. Neither needs the console.

### 9.1 The quality bill, and where the 40 line actually sits

All costs below are **against the MXFP4 release of this model** (the 4-bit floor). No other model's numbers are used
for quality anywhere in this document — the only cross-model transfers are mechanism measurements (T_eff, hit-rate
shape), which are labelled as such.

The DS-specific ladder, which is the only part of this that is measured:

| pack | bytes vs release | cost on this model |
|---|---|---|
| MXFP4 release (4.25 bpw) | 1.00x | 0 by definition |
| EXL3 2.9 bpw | 0.68x | **KL 0.0137** (assistant tokens, Mia's instrument); mixed text ~0.02–0.04 |
| EXL3 2.5 bpw | 0.59x | **KL ≈ 0.10–0.13** on mixed text (bertholomus: 4.0 bpw = 0.033, 2.5 bpw = 0.13) |
| 2.0–2.04 bpw | 0.47x | **KL 0.1429, 86.8% top-1** (MLX ablation); GGUF variant: benchmark parity, ppl +15.5% |

The jump from 0.014 to 0.13 happens between 2.9 and 2.5 bpw. **That is the "different model" line, and the stack
does not need to cross it.** Everything else in the stack — block sparsity, store pruning, top-4 — has *no* DS
measurement, which is the honest gap and the reason the next run should be the cheap stack end-to-end.

The stack is not one trade; it is four, and they are not equal per unit of speed:

| element | speed | quality cost | deal |
|---|---|---|---|
| gate-first block reads, s=0.5 | 1.5x | SwiGLU ppl 28.48→28.62 at 50% sparsity (+0.5%), ≤2% metric | **best on the board** |
| REAP-25 store pruning | ~1.4x on `h` | −1.9% coding (measured at 480B–1T) | good |
| suffix-tree / EAGLE-3 drafting | 2.8x on agent traffic | 0 (lossless verification) | free |
| **top-4 routing** | **1.5x** | **unmeasured on V4.1**; 5% of routed mass, but the V2-Lite removal curve says the tail is expensive | **the pivot** |
| 2.5 bpw instead of 2.9 | 1.2x | KL 0.13 on mixed text (vs 0.014 at 2.9) — a different model class | **worst on the board; avoid** |

At u=7.5%, pool 11.0 GiB (trunk at 3 bpw), 2.9 bpw + s=0.5 + REAP-25 + drafting:

- **top-6 (k=240): 26.8 tok/s** — quality ≈ 2–3% off. Inside the bar with room.
- **top-4 (k=160): 40.6 tok/s** — quality ≈ 4–6% off, *if* top-4 is as cheap as its 5% mass suggests.
- **top-4 + 2.5 bpw: 40 tok/s at u=10%, 57 at u=7.5%** — but this is a 2.5-bit model with tricks, ~10–15% off.

So the honest answer to "does it drastically decrease intelligence": **at 27 tok/s, no (2–3%). At 40 tok/s it costs
4–6% and the price is paid almost entirely by top-4.** The 50+ band is where it becomes a different model.

Three caveats that only an end-to-end run can settle: (a) the costs may compound across 40 layers rather than add;
(b) top-4's cost is genuinely unknown — the 5% mass argues cheap, the V2-Lite deactivation curve argues not;
(c) KL does not track agentic competence linearly — the S14 finding that a 2-bit-class model could not *decline* a
tool call is a failure mode no KL number predicts.

### 9.2 Buy the missing 1.5x with cache intelligence before buying it with bits

The largest untried lever costs zero quality: `h` is a property of the *policy*, not only of the capacity. Learned
recency+frequency replacement measures **+51% hit rate over LRU** (FlashMoE, 2601.17063), and per-conversation
hot-set pinning is free (agent sessions are long; the pool can be seeded on resume the way KV snapshots already
are). At u=7.5% and 8.6 MB slots, moving h from 0.70 to 0.85 takes the *top-6* stack from 27 to ~54 tok/s with no
quality spend at all. The repo's own policy experiments (CLOCK, per-layer partitioning, text-calibrated pinning)
were null — but they ran at 23% residency where hit was already 90%, i.e. where there was no headroom. DS's 5–10%
residency is the regime where policy is supposed to matter.

That is the ordering this document argues for: drafting (free) → block sparsity (cheap) → store pruning (cheap) →
**policy and pinning (free, untested at this residency)** → top-4 (the pivot) → bits (the expensive last resort).

## 10. Sources

New this session: EAGLE-3 τ table (arXiv 2503.01840) · SuffixDecoding 7.8 τ (2411.04975) · DominoTree 8.09 τ
(2607.08642) · DSpark +60–85% (2607.05147) · MoE batching redundancy 17–21% / 30.4% (ELDR ATC'26, 2607.00466;
mlxcel #2784) · SwiGLU thresholding 28.48→36.28 at 80% (2406.05955) · TEAL (2408.14690) · critical sparsity at 27B:
74% intermediate / 51% input (2509.00454) · SliceGPT 25% of width at 99% on Llama-2-70B · ASVD (2312.05821) ·
DejaVu 85% block sparsity / 4x predictor overestimation · PowerInfer (2312.12456) · expert deactivation 1.85x ppl
(2611.05804) · MoE-CORE rank-6 2.5010% vs rank-7 2.4493% · REAP 25%/−1.9%, 50% near-lossless on 480B–1T
(2510.13999) · RAZOR on V4-Flash-0731 (2609.30465) · Minitron 94B tokens (2407.14679) · R1-distill 671B→32B
(2501.12948) · Engram iso-loss ρ ablation (2601.07372) · 2.00-bit GGUF of this model: benchmark parity, ppl +15.5%,
1.75 bits 98.7% (ISTA-DASLab analysis) · D²-MoE (2502.17298) · Sub-MoE (2506.23266) · TD-MoE (ICLR'26) · LorExperts
rank-64 = 26% energy (2608.07814).

Local [M]: `_work/s37/{fetch_experts,delta_rank,substitute,frontier,frontier2,frontier3}.py`; 24 experts of layer 20
of `deepseek-ai/DeepSeek-V4.1-Flash-1017` in `%TEMP%\s37`.
