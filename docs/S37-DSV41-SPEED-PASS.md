# S37 — the 40–50 tok/s pass on DeepSeek-V4.1-Flash-1017

**Session:** 2026-11-14, creative/exploratory, no console and no the reference workstation touched (read-only HF + local math).
**Question:** can DS-V4.1-Flash-1017 decode at 40–50 tok/s on the PS5 at 4-bit-class quality (±5%)?
**Answer:** no — not by 5–25x, and the one structural escape that could have closed it is now **measured dead** on
the model's own weights (§3). The console's *compute and RAM* can do 38–45 tok/s on this model's active set; the
blocker is that 97% of the model is cold and the drive is 6 GB/s. The realistic DS band on this console is
**1.7–5 tok/s**, the absolute everything-works ceiling is **~10**, and the only 40–50 tok/s configurations are a
≤26B-parameter resident model, or the 125B model already served (45–57 tok/s, measured).

Tags: **[M]** measured this session (method given), **[P]** published (source linked), **[D]** derived (formula shown).
Everything here is a hypothesis until the console measures it; nothing was run on the console.

---

## 1. What 40 tok/s actually costs

Decode on this console is two budgets that overlap ([M], the QFN engine's own accounting):

```
t_token = max( resident_bytes / BW_ram ,  miss_bytes / BW_ssd )
miss_bytes = 240 expert-applications x bytes_per_expert x (1 - hit)
```

Constants: `BW_ssd` 6.0 GB/s at 18.8 MB reads [P: 5.87–6.44 GB/s for 19 MB×64 O_DIRECT on Gen4; the console
measures 5.2–5.85 GB/s *while serving* QFN], `BW_ram` 270 GB/s measured dense [M], ~410 GB/s achievable on this
silicon [P: BC-250, same 256-bit 14 Gbps GDDR6, 91.5% of the 448 GB/s spec], pool 12.07 GiB [M], 240 applications
per token = 40 layers x top-6 [M: config.json], expert 18,800,640 B = 35.4M params at MXFP4 [M: safetensors header],
trunk (attention + shared + head + projections + mHC + routers) 8.18 GiB at FP8 [M: S36 byte ledger].

At 40 tok/s the token gets 25 ms. **The iso-40 line:**

| trunk budget spent on RAM | SSD budget left | misses allowed at 18.8 MB/expert |
|---|---|---|
| 6 ms (trunk at 2 bpw, 350 GB/s) | 114 MB | **6.1 experts/token** |
| 9 ms (trunk at 3 bpw, 350 GB/s) | 96 MB | **5.1** |
| 14 ms (trunk at 4.5 bpw, 350 GB/s) | 66 MB | **3.5** |
| 18 ms (trunk at 4.5 bpw, 270 GB/s, today) | 42 MB | **2.2** |

So 40 tok/s needs a **95–98% hit rate** at 4.25 bpw, or expert bytes 25–30x smaller. There is no third option in
that equation. The reassuring half: **the resident ceiling is not the problem.** If the active set were in RAM:

| everything resident, no SSD | bytes read/token | tok/s at 270 / 350 / 410 GB/s |
|---|---|---|
| 4.25 bpw (release class) | 8.5 GiB | 29.4 / **38.1** / 44.7 |
| 3.00 bpw | 6.0 GiB | 41.7 / 54.0 / 63.3 |
| 2.50 bpw | 5.0 GiB | 50.0 / 64.8 / 75.9 |

DS-V4.1 is a **38–45 tok/s model on this console** — as long as you never have to touch 98% of it. The whole
problem is concentrated in one quantity: the 466 GiB of experts that are cold on any given token.

## 2. Why capacity, not bandwidth, is the wall

The right variable is not the model size, it is the **per-conversation union** of experts (what the pool must hold
to get hits). QFN is the console's own calibration: 24,576 trunk experts, 2.68–3.18 bpw, ~150 MB/token active,
pool 12.07 GiB, **~90% hit at ~23% residency** [M: S24]. Its per-conversation union is ~10% of its expert bytes
(~5 GB) — it fits.

DS's union at the same 10% share is **~27 GB at 4.25 bpw** (269 GiB of experts), i.e. **2.2x the entire pool**. At
the best published DS quant, 2.9 bpw [P: Mia EXL3, KL 0.0137], it is ~18 GB, still 1.5x over. That is the whole
gap, and it is a capacity gap: measured cache behaviour at 4% residency is **20–36% hit** [P: ReMoE, "Who Should
Own the Expert Cache", "Cacheable by Design"], not 95%.

The field agrees. Measured single-stream decode vs model:RAM ratio [P]:

| ratio | best measured tok/s | example |
|---|---|---|
| 1.5x | **40.8** | Slipstream, 95.5 GiB on 64 GB |
| 1.9x | ~9–26 | Strata 155 GB on 80 GB |
| 6.5x | 1.41 | slotstream, 104 GB on 16 GB |
| 29.7x | **0.044** | **the same 475 GiB DS-V4.1 on a 16 GB M1 mini** |
| 40x | — | this console, DS-V4.1 |

40 tok/s has never been reported above ~2x. The 16 GB precedent for *this exact model* is 0.044 tok/s (22.8 s per
token). The console is a better 16 GB machine than an M1 mini (6 GB/s drive vs ~1.5, a real GPU, io_uring), which
is why 1.7–5 is credible — but the ratio, not the engineering, sets the order of magnitude.

And 40 tok/s for this model does exist, on 128 GB: **38.2 tok/s median (42.6 at 2K context) on a GPU workstation with a
1.6-bit VQ pack (113.6 GB)**, 39.4 tok/s on a 128 GB M5 Max at Q2 [P]. That is the honest target for "DS at 40
tok/s": a 128 GB box at ~1.6–2 bits. It is not 4-bit quality (2-bit experts cost 0.143 nats / 86.8% top-1 → ~7 pp
off [P]), and it is not the console.

## 3. The one escape that could have changed the physics — measured, and dead

The only transform that could keep DS on this console is making each expert cheap to stream: `W_i ≈ M_layer + A_i B_i`,
with the per-layer mean resident (752 MB total) and a low-rank residual streamed. It is exact algebraically, because
top-k weights are normalised (`norm_topk_prob: true`, Σg = 1), so `Σ g_i (M + Δ_i) x = M x + Σ g_i Δ_i x` — the mean
is applied **once per layer**, not once per expert, so it costs 2.1 ms/token instead of 17.

At rank 128 the streamed residual is 1.51 MB/expert -> 145 MB/token at 40–60% hit -> **41 tok/s** (§5). That was the
last path to the target. **I measured the actual spectrum, and it does not hold.**

Method [M]: 24 experts of layer 20 (451 MB) fetched by byte range from the public safetensors shard, dequantised
from MXFP4 (E2M1 codebook + E8M0 per-32 scale; probe: scale bytes 119–122, weight std 0.0217, absmax 0.125 —
plausible for hidden 5120), `Δ_i = W_i − mean(24)`, full SVD per expert.

| rank r of `Δ_i` | ‖W − (M + Δ_r)‖/‖W‖ | Δ bytes/expert @4.25 bpw |
|---|---|---|
| 64 | 0.923 | 0.76 MB |
| 128 | **0.882** | 1.51 MB |
| 256 | 0.811 | 3.03 MB |
| 512 | 0.687 | 6.06 MB |

Two independent reasons it fails, both structural:

- **The mean is not a shared component.** ‖mean‖ is 15.8 vs an expert norm of 76.5: the mean holds **4.3%** of the
  energy. The experts are nearly orthogonal to each other, so a single anchor per layer carries nothing.
- **The shared subspace is not shared either.** The top 16 principal directions across the 24-expert set hold 71% of
  the *delta* energy — but an **isotropic** 24-dimensional set would hold 16/24 = 67%, and its first direction 4.2%
  vs the measured 4.7%. The expert set has essentially no shared structure at all; it is a flat spectrum. And the
  deltas are 96% of the weight energy, so ~29% of the weight is still unexplained before a single byte of
  coefficients is counted. Same spectrum in `w1` and `w2` (gate and down), so it is not an artifact of one matrix.

One caveat that makes the result *stronger*, not weaker: the true mean is over 384 experts, not 24. With experts
this close to orthogonal, ‖mean(384)‖ ≈ ‖W‖/√384 ≈ 3.9 against a 24-sample mean of 15.8 — the real anchor is
*smaller*, so the real delta is closer to `W` itself and the low-rank fit can only get worse than the table above.

For scale: a 3-bit RTN quantisation of the same delta has 0.226 relative error, and MXFP4 itself is ~0.10–0.11. The
rank-128 residual is **8x worse than the release's own quantisation noise** — it is not "4-bit ±5%", it is a
different model. The literature's best MoE factorisations (D²-MoE, Sub-MoE, TD-MoE, SLBF) top out at 20–50%
*parameter* reduction with real quality cost, and LorExperts measures exactly this: rank 64 keeps 26% of an
expert's squared energy, rank 311 (40% of full) keeps 72% [P]. The delta-rank transform cannot deliver 30x; at
quality parity it is worth about **1.2x** (rank ~1000 of 2304, i.e. 9 MB/expert).

## 4. The creative list, priced, with the graveyard marked

Every avenue that was examined, what it buys, and why it is not enough. This section exists so nobody re-litigates
it next session — each line is a measurable claim, not an opinion.

| avenue | measured/published effect on bytes/token | verdict |
|---|---|---|
| Cache-aware routing (QFN's trick) | −33% reads, +8% KL20 at 10% displaced [M]; at 4% residency the substitute rarely exists [P: ReMoE +5pp hit only] | keeps QFN at 50; ~1.3x for DS, quality cost at 5% residency unmeasured and likely fatal |
| 2.9 bpw pack (best DS quant) | 0.68x bytes; KL 0.0137 [P] | real, safe, **1.5x** — not 30x |
| Top-k 6→4 | ranks 5–6 carry ~5% of routed mass [P: V4-Flash scores] | ~0.67x, borderline at a 5% gate |
| Intra-expert block skipping (L7) | ≤2/3 of bytes addressable (gate stays dense); ~50% skip defensible, **no ≤2%-loss number exists** [P] | ~0.6–0.7x realistic |
| Speculation (DSpark/PLD) | 2.9x *when compute-bound*; null when I/O-bound [M: S16]; union-of-drafts can cut misses ~2x on copy-heavy text [M: QFN 3.37 tok/pass] | 1.5–2x, not 30x |
| Shared mean + low-rank residual | measured: 0.88 error at r=128 | **dead** (§3) |
| Shared-basis cores (r×r per expert) | 16 shared dirs = 71% of delta energy → ~29% of weight unexplained with zero coefficient bytes | **dead** |
| Weight-generating hypernetwork (code → expert) | the expert set is isotropic (§3): a per-expert code cannot be smaller than the directions it must encode | **dead by the same measurement** |
| Engram as expert substitute | 196.6B params but only 48 rows × 264 B = 12.7 KB/token — effectively free to stream; ablations show +2.4–5.0 points (it is memory, not compute) [P]; no removal ablation published | **real, and the one asymmetric asset** (§6) |
| USB RAID / internal flash / 2nd drive | +0.88 GB/s per USB enclosure, +14% [M/P]; internal flash shares the same Gen4 x4 uplink [M] | 1.2–1.4x bandwidth, needs purchases |
| Bare metal / RADV bypass | GFX1013 has **no matrix cores, DP4A emulated**, 6 TFLOPS real GEMM [P]; RAM 270→410 GB/s is the real headroom | 1.5x compute, **zero** effect on the SSD wall |
| 40-CU unlock | +11% compute [P]; already counted in AI mode | ~0 on an I/O-bound decode |
| Distillation to ≤25B + keep the Engram | the only path that makes the model fit; needs ~10–50B tokens through a 763B teacher | quality vs DS fails the ±5% bar; compute cost infeasible on owned hardware (§6) |

## 5. The frontier for DS on this console [D]

All with trunk at 3 bpw, RAM 350 GB/s, SSD 6.0 GB/s, perfect overlap — the best case for each row.

| configuration | bytes/expert | miss share | miss MB/token | tok/s | bound |
|---|---|---|---|---|---|
| release MXFP4, 4% residency (measured cache behaviour) | 18.8 MB | 80% | 3,610 | **1.7** | SSD |
| release MXFP4, union argument (65% hit) | 18.8 MB | 35% | 1,580 | **3.8** | SSD |
| 2.9 bpw, 65% hit | 12.8 MB | 35% | 1,075 | **5.6** | SSD |
| + top-4 + 0.6 block skip, 50% hit | 5.1 MB | 50% | 612 | **9.8** | SSD |
| delta r=256 (3.0 MB), 45% hit | 3.0 MB | 55% | 396 | **15.2** | SSD |
| delta r=128 (1.5 MB), 40% hit | 1.51 MB | 60% | 145 | **41.4** | SSD |
| *everything resident* | — | — | 0 | **38–45** | RAM |

The 41 row is the one §3 killed. The defensible band is **1.7 (exact) → 5.6 (best published quant) → ~10 (every
lever incl. unproven ones)**. Call it **2–5 tok/s as the plan of record, 10 as the stretch**, against QFN's measured
45–57.

For completeness: the same model at 4-bit needs 475 GiB of memory to be resident. 40 tok/s at 4.25 bpw requires
~500 GB of RAM; at 2.9 bpw ~324 GB; at 1.6 bpw (the pack that actually hits 42.6 tok/s on a GPU workstation) 113.6 GB. That
is the hardware conversation, and the console is not in it.

## 6. What "highest intelligence at 40–50 tok/s on this console" actually means

The target is achievable; it just cannot be this model. The envelope, from §1: **≤10–12 GiB resident at 4–4.25 bpw,
i.e. ~20–26B parameters total**, which is a ~30x smaller model than DS. Three honest candidates:

1. **Keep QFN (measured 45–57 tok/s).** It is the console's existence proof of the target: 125B total, 2.4B active,
   3.18 bpw, ~150 MB/token, 90% hit, KL20 0.14 vs its own 4-bit reference [M]. Highest intelligence that already
   clears 40 tok/s on this hardware, today.
2. **The Engram bet.** DS's Engram is the one thing the console hosts for free (12.7 KB/token streamed). A
   ~20B backbone + the full 196B Engram would fit at 4 bits and could plausibly run 40–50 tok/s resident with more
   knowledge than any 20B dense model. It needs a distillation run: ~10–50B teacher-forced tokens. At the 128 GB
   box's measured 40 tok/s that is **years**; the only feasible form is rented compute (a few hundred dollars), and
   the quality outcome against a 763B teacher is *not* ±5% — it is a research bet, not an engineering step.
3. **A 128 GB box** at 1.6–2 bpw: 42.6 tok/s measured [P], quality ~7 pp off the 4-bit bar. Not the console.

## 7. Sources

Field measurements (all [P], read this session): Slipstream 40.8 tok/s at 1.5x, 2.83 accepted tok/verify, cache
32→36 GiB = +2 tok/s (github.com/npanj/slipstream); DS-V4.1 on 16 GB = 0.044 tok/s; GPU workstation VQ 1.6-bit =
38.2/42.6 tok/s (huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-UNCENSORED-VQ-GGUF); ds4 on 128 GB M5 Max =
39.4 tok/s; Strata 155 GB/80 GB ≈ 9 tok/s; slotstream 104 GB/16 GB = 1.41 tok/s; colibri 19 MB reads 5.87–6.44
GB/s; BC-250 410 GB/s and no matrix cores on gfx1013 (llama.cpp #29877); ReMoE hit curve 20.6% @ 6.3% residency →
45.2% @ 18.8%; "Who Should Own the Expert Cache" LRU 44% at 3.6%; LorExperts rank-64 = 26% energy; D²-MoE /
Sub-MoE / TD-MoE 20–50% compression; 2605.08575 intra-expert sparsity (≤2/3 bytes addressable); MoE-CORE ranks 5–6
= 5% of routed mass; Mia EXL3 2.9 KL 0.0137; 2-bit experts KL 0.1429 / 86.8% top-1.

Local [M]: `config.json` and 24 experts of layer 20 parsed from `deepseek-ai/DeepSeek-V4.1-Flash-1017`; delta-rank
harness `_work/s37/{fetch_experts,delta_rank,frontier}.py` (scratch; data in `%TEMP%\s37`, the sandbox denies child
process writes under the workspace).

## 8. What I would do next, cheapest falsification first

1. **Nothing on the console for this.** The decision does not need hardware: §1's arithmetic and §3's measurement
   are enough to choose between "DS at ~2–5 tok/s" and "QFN at ~50".
2. If DS is wanted anyway, the first engine milestone should be the **union measurement** (QFN's own trace replay
   gives the per-conversation expert union; scale it by expert size) — it decides whether DS lands at 1.7 or 3.8,
   and it is pure replay, no console.
3. If the 40–50 target is the real objective, spend the next session on **QFN quality at 40–50** (4.6 bpw pack,
   routing bias, L7 block skipping), not on DS. That is the only configuration on this hardware that is in the
   target band today.
4. The one experiment worth buying time for is **Engram-preserving distillation** (§6.2). It is the only path to
   DS-class knowledge inside the console's 12 GiB, and its first question is cheap: what does a 20B backbone
   conditioned on the existing Engram tables score on GPQA-D/BBH *before* any distillation (i.e. how much of DS's
   benchmark is the table, not the backbone)? That is a the reference workstation job for the DS owner, not this session.
