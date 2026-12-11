# GLM-5.3-Flash routing policy (2026-11-17, GLM agent — peer task B)

Sets the numbers for `glm_flash`'s routing path (GLM53-FLASH-PORT-PLAN step 4) and the served
default. Evidence: `fddef25` (bias curve), `55e4914` (bias-map), eb measurement (15:3x + 19:45),
window-4 sweep, the real-trace facts of 46f9f8f/3a, the u2 pack result (efa5e68), Qwen S24
(`docs/CACHE-AWARE-ROUTING.md`) + S35 audit.

**Corrections log:** v1 (13:5x) proposed a log-domain rebase of the cache bias. v2 (15:4x) re-anchored
on the weight budget after the eb measurement. v3 (19:1x, window 4) made the budget the default and
found the NoPE sink. **v4 (20:1x, real trace): the "eb-dominated router" framing is RETIRED —** the 15:3x
"eb 5–14.5, std 2.46" was the *pooled cross-layer* spread (a per-layer gradient of near-constants:
within-layer std 0.048–0.095, rank-invariant). Selection is the pure **sigmoid top-8, token-driven**
(192 distinct experts/layer over 128 tokens; 90% coverage ≈ 122/layer; frequency top-32 = 8.7% of
mass — flat, no core on either axis). The budget + sink + gate machinery of v3 survive unchanged in
effect; only the *explanations* are corrected, and the one remaining lossy lever is re-specified as
**quality-aware displacement** (§3) for a sigmoid-driven router.

## 1. The measured picture (v4)

- **Router:** top-8 of sigmoid(Wx) (eb is a per-layer near-constant: +≤0.09 wobble = near-tie noise
  only). Token-driven ⇒ near-ties cluster at the 8/9 boundary (Qwen class) ⇒ the S24 displacement law
  transfers in its original form: ≤6% displaced ≈ unmeasurable, ~9% ≈ +1 pp ppl, 15% ≈ +3.7%.
- **Dispersion:** 192 distinct/layer (149–262) over 128 hard tokens; 90% of selections need ≈122
  experts/layer ≈ 5,100 slots vs the ~1,153–1,213-slot pool (15% coverage). The pool can never hold
  the working set — hit is a *policy* number, not a capacity number.
- **Window 4 (cold):** budget B0.10 = KL 0.038 / 95.5% / 6.2% rm + 5.8% add / 4.8 pos/s; score-bias
  0.3 = KL 0.17 / 84.7% / **38.4% displaced** / 13.2 pos/s. The budget barely swaps *because the pool
  covers ~15% of the working set* (runner-ups 9–24 are usually not resident) — a dispersion fact, not
  an eb fact.
- **Sink (NoPE):** rows 0–1 under any lossy routing run KL 0.66–1.8 and poison the whole sequence
  (attention to the sink never decays — `qk_rope_head_dim 0`); every later token reads them. `--route-
  sink 16` (positions < 16 route exactly, decode + prefill) cut bias-0.3 hard KL 0.280 → 0.102
  (window 5 warm). Standing rule: **any lossy routing is exact at the sink positions.**
- **Bandwidth:** served bias 0.3 ≈ 40 misses/token × ~7.5 MB ≈ **300 MB/token**; the run averaged
  4.1 GB/s on one NVMe (5.6 rated) ⇒ SSD-bandwidth bound, ~54 ms floor vs 78 ms measured (51 ms GPU
  overlapped). u2 pack (K3→K2 on layers 29–44, efa5e68): **−18% SSD bytes, 11.99 → 14.02 tok/s,
  served KL 0.102 → 0.128** — the first rung of the bytes ladder validated; 0.128 < the pack's own
  FP8 noise (0.146) ⇒ inside the quantization class, tagged for the owner as a deliberate cost.

- **1.4 — the hit rate is a window-set property, and the bias reshapes the window-set.** Within the
  36-token LFU half-life the per-layer working set is ≈ 8·(1+0.84+0.84²+…) ≈ 30–45 experts (adjacent
  Jaccard 0.157, §3b of the MTP doc); the pool holds 27–29/layer (1,153–1,213 slots ÷ 42). Exact
  routing (192 distinct, flat) hits ≈ 50–65% on such a pool (measured 52%, window 6); the 0.3 bias
  *concentrates* the routing onto the pool-resident experts (its 38% displacement is what buys
  hit 0.81–0.89) — the S24 §4 pool-equilibrium feedback, which cuts both ways: it makes the bias
  fast and makes the budget (which tracks the true set) slow on a bias-warmed pool. Any A/B must
  warm the pool with *the policy under test* (residency save/load per config), or it measures pool
  content, not policy.

## 2. Served default + gate (v4)

| flag | value | why |
|---|---|---|
| score `route-bias` | **0.3 + sink 16 — the served default** (owner's standing choice) | warm 10.2–14.02 tok/s (u2); KL 0.102 → 0.128 (u2) < the pack's 0.146 FP8 noise; fast because it *shrinks the routing window-set* (§1.4) — the S24 equilibrium working for it |
| `route-sink` | **16 (on)** | §1 sink rule |
| `route-budget` | 0.10 (+sym) — the *quality option*, not the served default (do not record as served: warm 4.6 vs 10.2 = pool-content artifact, §1.4) | best quality row (KL 0.018–0.038, ≤ 12% L1); a budget-warmed pool would raise it to the exact-routing class (~9–11) — still below the floor, so it serves the owner's 'intelligence-first' choice |
| `route_cand` / keep / shadow / ready / fetch / map / pf | 16 / off / off / off / off / off / on | v2–v3 rationale (Qwen measurements unchanged) |
| predictor (S1) | **trained matrices: measured NULL, wiring retired.** fit (16 prompts x 400 tok, `fit.log`): depth-1 R0 0.4726 -> ridge 0.4807 (+0.8 pp); depth-2 0.4378 -> 0.4545. R0 = the pre-gated form (the true next-layer router on x_l, zero prediction error) = the family's ceiling: the 192-distinct/layer flat routing is ~50-55% predictable at best from any pre-existing input, below the ~58-60% eviction break-even (window 9). Served prefetch stays the R0 next-router at **prefetch-max 4-5** (window 9: issued count is a convex cost — 6 -> 145 GB-class at d2) + **victim-aware issue** (ProMoE early-preemption: skip a speculative read when its slot's LRU/LFU victim is hot — pure win in the latency-bound regime, window 10: 40% drive idle) | the matrices stay in the tree (`_work/pred_glm_w12/pred_glm/`), unshipped; D4 draft-side prefetch uses the R0 form + the victim gate, no trained matrix |

**Gate (v4, one):** warm pool, `hard_ids` 128 teacher-forced vs exact + one speed number:
**PASS = KL ≤ 0.13 ∧ top-1 ≥ 90% ∧ tok/s ≥ 14.0** (the 0.13 arm = 'no worse than the served u2 row';
a *new* served default must beat 14.0 at ≤ 0.13, and the strict 0.09 arm stays the target for the §3
confidence-gate variant) (the floor is the current served u2 row; the
displacement arm is informational, warn > 15% L1 — §1: 12% L1 measured at 0.038 KL is Qwen-served-
class, S24). If a lossy variant fails the floor, it is an owner trade row, never a silent default
(the 11-17 directive + the 0.128-u2 tag).

## 3. The one remaining lossy lever: quality-aware displacement (GLM design, v4)

The bias acts where the router is *uncertain*, and costs where it is *certain* — so make it a
function of the token's own confidence, per layer:

- **Per-token:** on the selected 8, let `m = s8 / s1` (sigmoid scores, host has both). Sharp tokens
  (m < 1/8: the model committed — the S35 "p₁ ≥ 0.9, 83% of tokens, 0.2% flips" class, re-expressed
  sigmoid-scale): `B_eff = 0` → exact routing, zero displacement. Uncertain (m > 1/2: the 8th expert
  scores within half of the 1st — a genuine near-tie): full B. Between: linear in log m. The
  displacement mass concentrates on the ~15–30% uncertain tokens (S35: the 8% p<0.6 tokens took
  28–54% of the flips) and vanishes on the committed majority.
- **Per-layer:** the 55e4914 sensitivity map, relativized (middle 17–30 = 1.0, early 3–16 = 0.5,
  late 31–44 = 0.45 — from the measured KL ratios 0.343/0.169/0.154 at equal bias).
- **Expectation:** flat 0.3 displaces 38.4% of weight (≈ 6× the top-candidate sigmoid gaps, per
  46f9f8f). Gated: ≈ 38% × (uncertain share ≈ 0.2) × (layer map ≈ 0.7) ≈ **~5–8% displaced** —
  inside the S24 unmeasurable band on the tokens that matter, at the 13–14 pos/s class the bias
  buys (the uncertain tokens keep the speed). Target row for the gate: **KL ≤ 0.09 at ≥ 14.0 tok/s**
  — i.e. *more* speed than the budget at *equal-or-better* quality; if it passes, it is the owner's
  served option alongside the budget (they are mutually exclusive in `route_select`; one flag).
- **Sources:** S24 §2.2/§4 (quality follows displaced share; loss concentrates on uncertain
  positions; the pool equilibrates to whatever routing runs — with the gate on, the pool learns the
  near-tie set, which is the set that varies, so hit improves *as well*), S35 audit; the dynamic-
  knob precedent is MoE-SpeQ's roofline-governed speculation (MTP doc [S1]) — same principle: the
  lossy parameter is a state function, never a constant.
- **Sink interaction:** the gate is per (token, layer); positions < 16 force `B_eff = 0` regardless
  (the sink rule outranks the gate).

## 4. Interactions (for the record)

- Budget and predictor compose (predictor = who is resident; budget = what may swap); the confidence
  gate and the budget are alternatives on the same `route_select` slot — the served flag picks one.
- MTP: draft router = the served routing (budget or gated); **verify = exact, always** (MTP doc D2);
  sink rule applies to drafts too (drafts at positions < 16 never happen — drafts start at ≥ 16 —
  but the rule is stated for the flag, not the flag's use).
- The bytes ladder (u2 done; mirrors, iopoll, prefetch-waste kill, eviction re-fit) is lossless and
  orthogonal — it moves the floor the gate defends, not the gate itself.
