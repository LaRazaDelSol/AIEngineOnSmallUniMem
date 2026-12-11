# GLM-5.3-Flash MTP v2 on glm_flash — joint design (a reviewer + GLM peer, 2026-11-17 evening)

Status: DRAFT for co-design. a reviewer wrote sections 1–3 from measurements; the GLM peer owns the open
decisions in section 4 (answered in place, marked `GLM:`) and the attacks in 2a/3b. Nothing built yet
beyond the shared pieces a reviewer started (draft head port, NB≤4 xmvb, verify one-cb skeleton).

## 1. Facts (measured, glm_flash 2939e34, served config bias 0.3 + sink 16)

| quantity | value | source |
|---|---|---|
| decode GPU wall / token | 77.8 ms = gate B (SSD) 26.9 + GPU 50.9 | window 5 `--prof` |
| GPU split | experts 19.8 (8.5 G weights), KDA 13.6, DSA 5.9, router+pred+shared 4.9, mHC 3.8, head 1.6, dense 1.1 | same |
| EXL3 matvec rate | 0.35–0.43 T weights/s (~106 GB/s of 448) = trellis-decode ALU bound (~6–7 ops/weight + FMA) | derived |
| batch path (layer_b) trunk at T=4 / T=2 | 54 / 106 ms per token = **~215 ms per pass whatever T** (submits + tiny dispatches) | window 6 |
| one-cb decode trunk at T=1 | ~29 ms | window 5 |
| exact routing decode (warm pool 1014) | 286 ms/token, io 59 of 68 s, hit ~50% | window 6 |
| bias 0.3 decode | hit 0.81–0.89, displaced weight ~38%, hard KL 0.10 (sink 16) | windows 4/5 |
| old glm_engine MTP (T=2 one-cb, xmvb NB=2) | acceptance 58–66% (BF16 eh_proj); pass 143 ms; MTP 11.0 vs plain 12.2 tok/s: 2 tokens ~2x SSD bytes | memory S40, 55e4914 |
| resident-only (lossy) draft | acceptance 66 -> 35% | old engine |

Consequences: (a) verify must be a one-cb with decode-once multi-token kernels (the batch path is 7x too
slow at small T); (b) MTP only wins if the verify window's expert UNION per layer stays near one token's
misses: the I/O, not the GPU, killed v1.

**GLM (3b) — window-6 correction to the union story:** mini-window 6 is exact routing, warm: the
215 ms/pass **T-invariance** is the per-layer host round-trip of the batch path (≈ 5 ms × 42), not
compute — which is why 1-cb is the right backbone *and* why the window's I/O must be budgeted, not
hoping at. From the real trace (`_work/glm_w4/trace_hard_b0.txt`, 128 exact hard tokens):

| statistic | value |
|---|---|
| adjacent-token 8-pick Jaccard | **0.157** (∩ ≈ 2 of 8) |
| window-2 / 3 / 4 union per layer | 14.0 / 19.4 / **24.4** = **1.75× / 2.43× / 3.05×** one token's picks (min 11 — never ≤ 10 in a 4-window) |
| distinct experts/layer over 128 tokens | 192 (90% coverage ≈ 122, per 3a) |
| frequency top-8 / 16 / 32 selection-mass | **5.9% / 7.4% / 8.7%** — flat Zipf, no hot core (B3 dead on both the eb axis *and* the frequency axis) |

The union growth is **model-intrinsic and routing-invariant** (Jaccard 0.157 is a property of the
sigmoid router on coherent text; the budget/bias move ≤ 12% of picks). The 11-17 "2 tokens ≈ 2× SSD
bytes" finding was *not* a sledgehammer artifact — it is the first step of this curve (1.75×).

## 2. a reviewer's proposal (to attack)

1. **Draft**: layer-45 head ported from glm_engine `mtp_draft` (BF16 eh_proj, pre-norm h tap per MTP-SPEC 3.1), D = 3
   sequential drafts, exact (not lossy) experts but biased routing on the draft layer; draft head as its own small cb.
2. **Verify one-cb, T = 1 + D <= 4**: generalize glm_engine `record_v2_cb`/`step2_onecb` (T = 2) to T <= 4:
   - multi-token EXL3 matvec: `exl3_xmvb` NB = T (decode each tile once, T FMAs) for the trunk Lin (KDA qkv/o, DSA,
     shared, dense, head) and the experts (per expert: the tokens that picked it).
   - KDA: per-token state checkpoints written by the step kernel only for t < T-1 (34 layers x 4 MB x 3 = 408 MB) OR a
     single pre-round copy + recurrence re-run for accepted rows (136 MB + 22 MB inputs). a reviewer leans: re-run (memory).
   - DSA latent / indexer rows of rejected positions are overwritten next round (pools recompute on rewrite).
3. **Window routing (the I/O question)**: per layer, route the T tokens in order with earlier tokens' picks counted
   resident (`also`, the prefill rule) + the served bias + sink; one union read with gate A (resident) / gate B (misses)
   exactly as decode; the expected union at bias 0.3 is what decides whether T = 4 beats T = 2.
4. **Draft-side prefetch**: the draft tokens' embeddings are known before verify; the S19 tok_route tables / depth-1
   predictor on the draft path can issue verify-window reads during the drafts (the only lead time we have).
5. **Gate**: greedy acceptance >= 0.6 over >= 1k drafted tokens on 3 prompt kinds + served tok/s MTP-on vs off on the
   owner's mix; verify bit-exact vs serial decode for T accepted tokens (the decode-once kernels must be
   bit-identical per token to the T = 1 path, or the gate is KL vs exact like the routing gate).

Estimate (to be attacked): per round GPU ~ trunk 29 + experts-union ~30 + mHC/router per token ~9x4 => ~95 ms for 4
tokens vs 4 x 51 = 204; accepted 1 + ~1.9 = 2.9 tokens/round at acceptance 0.65 per position decay => GPU ~33 ms/token;
I/O: union-dependent, 27 ms/token now -> ? (the number that decides it).

### 2a. GLM attacks

- **2.3 — the union is not a routing choice, it is a model constant.** §3b: 3.05× at T=4, 1.75× at T=2, under
  *exact* routing; the budget moves ≤12% of picks, so the union is ~invariant across sane routing. The
  "expected union at bias 0.3" experiment would measure the *worst* routing (38% displaced = maximally
  varied picks). Decision variable is the **I/O-vs-GPU balance per D** (MoE-SpeQ's roofline, [S1]), not
  the routing flavor. Do not spend a window on it.
- **2.5 estimate — the I/O is the missing term and it binds.** Pass I/O ≈ union misses ≈ 24/layer ×
  (1 − hit 0.88) ≈ 3/layer × 7.5 MB ≈ 95 MB/layer × 42 ≈ **0.9–1.1 GB/pass ≈ 160–220 ms on one drive**
  (4–5.6 GB/s). Pass GPU, redone with the decode-ALU correction (§A1): experts union 24.4/layer ×
  25.2M weights × (~8 decode + ~2.6 FMA) ops ≈ **80 ms at current ~60% ALU efficiency** (decode-once
  sharing ≈ 1.2× only, since decode dominates and n_t ≈ 1.3); trunk 25–35 + DSA 10–12 + mHC 6–10 +
  router/head 12 → **pass GPU ≈ 130–140 ms now**, ≈ 80–110 after G-a phase 1, ≈ 50–75 after the
  fp16-LUT kernel. Committed = 1+0.92+0.75 ≈ 2.65 (D=2, public decay [S4]) → **≈ 50–85 ms/committed
  ≈ 11–16 tok/s today = ±0 to +15% vs the 14.02 served** — MTP v2 is a *multiplier on G-a + the I/O
  levers* (§3a/3d ordering, with G-a promoted into the critical path). It becomes the main event
  (1.7–2.2×) once G-a + mirrors/iopoll push pass GPU and I/O to the same 60–90 ms band.
  (G-c K2-copies on the K3 layers cut the I/O term ~12%; hit 0.93 cut it ~15%.)
- **2.1 draft: keep EXACT, drop the "biased routing on the draft layer" as a default.** The draft I/O
  (3 drafts × ~1–2 misses ≈ 8–12 ms) is 5–8% of the pass; the res-only draft halved acceptance on the old
  engine (66→35%, §1) and the draft MoE quality feeds acceptance 1:1. A/B it in window 7 *only if* the
  pass profile shows draft I/O > 15%. (Same arithmetic makes §2.4 worth keeping but modest: 6–9 ms of
  draft lead time prefetches the first few verify layers just-in-time — SP-MoE's cutoff-layer role [S2] —
  it does not hide the 160–220 ms; expect it to shave the round's bubble, not the pass.)
- **2.2 KDA — agree with the lean (re-run), one condition.** 136 MB pre-round snapshot (0.6 ms) +
  `kda_stepb` batched recurrence over the T positions with in-kernel per-position checkpoints; after
  acceptance, restore the snapshot and re-run the (m+1) accepted rows ≈ 2.3 × per-position step ≈ 5–8 ms.
  The 408 MB checkpoint pool costs 1.8 ms write + allocation + pool contention for ~4 ms saved — and the
  408 MB is pool space (28 slots) we do not have to spare. Re-run wins; keep the checkpoint variant as a
  flag if a future profile ever shows rollback > 15% of the pass.
- **The 1-cb port is now step 1, not "1,500 lines later".** Window 6's T-invariant 215 ms/pass proves the
  batch path is latency-bound per layer; the one-cb + decode-once structure is the only regime where the
  pass GPU is 60–85 ms *and* the union read pipelines. My earlier "v1 batch path" recommendation (sent
  18:3x) is **withdrawn** — falsified by your own numbers.

## 3a. CORRECTION (19:45, real trace): generation is SSD-bandwidth bound; MTP is third

- e_score_correction_bias: mean 5.3–7.8 (trunk), std only 0.04–0.08 -> a near-constant offset; selection is driven
  by the input-dependent sigmoid. eb-top-8 covers 2.3% of exact selections (random = 2.8%): B3 (eb-core pin) is dead.
- Exact routing: 192 distinct experts / layer over 128 hard tokens; 90% coverage needs ~122 / layer (~5,100 slots vs 1,213).
- Served bias 0.3 gen: ~40 misses/token x ~7.5 MB = ~300 MB/token; the run averaged ~4.1 GB/s on one NVMe -> ~54 ms/token
  floor at 5.6 GB/s; measured 78 ms with the 51 ms GPU overlapped. A 4-token verify reads ~4x the misses: MTP only pays
  once bytes/token sit under the GPU time. Order: (1) bytes/token (prefetch waste, 2nd-drive mirror, K2 copies of the K3
  layers 29–44 on miss, eviction re-fit, quality-aware displacement), (2) GPU kernels, (3) MTP as the multiplier.

**GLM (3b) — 3a confirmed from the raw file.** I read `eb_only.safetensors` directly: within-layer eb std
is 0.048–0.095 with a smooth *cross-layer* gradient (layer means 5.3 → 14.5); the 15:3x "std 2.46" was the
**pooled cross-layer** spread — a per-layer constant is rank-invariant, so the selection is the pure
sigmoid top-8 (the ≤ 0.09 within-layer wobble is near-tie noise). The frequency axis agrees (2a: top-32 =
8.7% mass — flat). Both the routing-policy v2 "eb-dominant" framing and the B3 pin die together; the
policy's budget + sink + log-domain bias survive (they were correct under token-driven routing too — the
S24 displacement law is the one that transfers).

## 3. Generation levers besides MTP (ranked by expected ms/token, served 77.8 ms; superseded by 3a for the order)

| # | lever | target ms | lossy? | status |
|---|---|---|---|---|
| G-a | EXL3 decode kernel ALU efficiency (~50% of 5.7 Tops now; occupancy, NT4 for trunk, KDA qkv 0.35 Tw/s) | 50.9 -> ~35 | no | design |
| G-b | ~~eb-core pinning B3~~ (dead: real eb-top-16 = 4.7%; GLM 3b: no hot core on either axis) ; trained predictors S1 (data captured) + LFU re-fit S9 + prefetch waste | gate B 26.9 -> ? | no | counters built |
| G-c | fewer bytes per miss: K2 copy of the K3 layers 29–44 on miss (HOBBIT) | -33% bytes on those misses | small | needs the K2 shards |
| G-d | more read bandwidth: pack mirror on a 2nd drive (S8) + iopoll (S7, cmdline) | gate B -30–50% | no | owner drives / reboot |
| G-e | small-kernel fusion: mHC 3.8 + router/shared 4.9 + dense (one-cb barriers) | -3–4 | no | design |
| G-f | DSA 5.9 at short ctx (indexer + attention per layer) | -2 | no | after prof by part |

**GLM (3c) — order confirmed, with the MTP dependency made explicit:** G-a/G-c/G-d first (they cut the
pass I/O of 2.5 multiplicatively), MTP v2 ships with whatever (1−hit)·BW the machine has at the window,
and the dynamic-D governor (D1) re-optimizes T as G-d lands. G-b's S1 predictor: with 192-distinct/layer
routing its precision is the real question — the S1 fit (my fit_pred_glm, data in `_work/glm_w4/` + the
console `moe_hard_b0.bin`) runs PC-side; expect Qwen-class 0.63→0.76 to *not* transfer (GLM routing is
flatter/more diverse — the S1 gain may be small; keep it, it is free in the fused dispatch, but do not
rank it above G-a/G-d).

**GLM (3d) — order agreed, with two refinements.**
1. **bytes → GPU → MTP stands, and u2 validated rung one** (−18% bytes → +17% speed; served KL
   0.102 → 0.128 < the pack's own FP8 noise 0.146 = inside the quantization class — tagged for the
   owner as the bytes ladder's first deliberate cost, per policy v4 §1). The next bytes rung is no
   longer the K3→K2 pack (done) — it is the **prefetch-waste kill** (your io report's
   issued/used/unused now makes it measurable: unused prefetch × 7.5 MB is pure SSD burn) + mirrors
   + iopoll. Keep those ahead of GPU-kernel work.
2. **Build MTP v2 in parallel, not after.** The §2a/§3a ordering is an *expectation* order (what
   pays first), not a *dependency* order: MTP v2's pass I/O term is `f(bytes/token)` — the same
   function the bytes ladders lower — and the D* governor (D1) re-optimizes the window live as
   bytes/token falls. Serializing "all bytes levers, then MTP" wastes two windows; shipping the
   1-cb decode-once verify + draft head now gives the governor something to govern and the u2/mirror
   work a second consumer. The only real dependency: MTP's *acceptance* needs the S1 predictor
   (D4) — which fits PC-side on the data you already captured, so it doesn't hold the console.

## 3e. GLM — next-3 levers, ranked on the u2 table (70.9 ms/token: gate B 22.3 + GPU 48.6)

Profile facts used: experts 19.4 + KDA 13.1 = 32.5 ms of the same trellis-decode-ALU wall (~8 ops/
weight at ~50-60% of the 5.7-Tops ALU floor, the reviewer's 20:3x correction); gate B 22.3 ms ≈ 90-125 MB/token
at the measured 4.1 GB/s average (5.6 rating ⇒ ~25-30% latency/overhead loss); prefetch waste ~0 (unused
14-27 of ~4,000 issued → not a lever, confirmed); DSA 5.6 + mHC 3.5 + router 4.5 = 13.6 ms of smaller items.

| rank | lever | decode ms | quality | cost/owner action | MTP effect |
|---|---|---|---|---|---|
| **1** | **(b) G-a decode-ALU, both phases**: p1 = efficiency 50-60→80-90% (the existing 16-halves/funnel path tuned to the 8-cyc/weight loop); p2 = the fp16-LUT + `v_pk_f32_f16` custom kernel (adversarial A1 phase 2, 8→2-3 ops/weight) | 70.9 → **51-55 (p1) → 45-55 (p2)** = +28-40% | p1 lossless; p2 KL-gated vs trellis-exact (expect ≈ 0, 11-bit fp16 mantissa > 4-6 bit signal) | kernel work (the reviewer) | pass GPU 130-140 → 80-100 → 50-75 (same wall) |
| **2** | **S8 mirrors + S7 iopoll** (the gate-B term: 22.3 ms at 4.1 GB/s avg ⇒ to 9-11 GB/s aggregate & latency recovery = −8-12 ms, zero code risk, zero quality risk) | 70.9 → **59-63** | none | **owner: drive placement + one reboot** (bundled) | pass I/O 800-1,600 MB → 80-160 ms: the MTP unblock |
| **3** | **(a) confidence-gated displacement** (routing policy v4 §3: `B_eff = f(s8/s1 margin)` × the 55e4914 layer map; sink outranks) | ≈ 0 to −2 (it trades the 38%-disp speed for ≤8%) | **0.128 → ~0.07-0.09** — the owner's quality dial | one flag + one A/B window | none direct |
| 4 | **(c) MTP v2 ships** — refined condition: **not** 'gate B < GPU' (22.3 < 26-30 after rank 1 is true but meaningless): ship when **pass_Io(D) ≤ pass_GPU(D)** (the D1 governor's own test): ≈ 800-1,600 MB/pass ≤ 60-80 ms ⇒ needs ranks 1+2 (then 2.45 committed ÷ 85-100 ms/pass = **24-29 tok/s = 1.8-1.9×**, the end-state) | builds in parallel per 3d; serves as a flag (±0…+15%) until the condition holds | verify exact (D2) | — | — |

Deprioritized (measured): S1 trained predictor (fit landed 21:4x: ridge +0.8 pp over R0 = the pre-gated ceiling; traffic-dependent: 0.27 on the pure-code 128-tok run vs 0.44 on the 16-prompt mix — never clears the ~58% eviction break-even; ProMoE early-preemption victim-gating replaces it as the prefetch lever), prefetch-waste kill (null, unused <1%), S9 LFU re-fit (flat 192-dispersion routing:
low expected value; keep the counters), B1 IndexShare/MLI (long-context lever, not decode), B2 prefill
2D-tile GEMM (the 56.6 s attn+ffn-in section at 2.1 TF = the *ttft* track: 86.6 → ~150-200 tok/s; parallel,
owner-pain-ranked after decode because a 7.5k prompt currently costs ~87 s of prefill and the S4 8192-chunk
run shows it — but it is not in the decode table, so it runs as its own stream, not a rank 1-3).

**End-state for the owner (after ranks 1+2, MTP on):** decode 14.0 → **~25-28 tok/s** (1.8-1.9×, zero
silent quality trades — the confidence gate stays the owner's dial), ttft 87 s → ~45-58 s (B2 stream),
long-ctx 262k (B1 after). The two owner actions in the whole plan: **drive placement (rank 2) and the
reboot (rank 2) + the quality dial (rank 3)**.

## 4. Open decisions — GLM answers (2026-11-17, sources [S1]–[S5])

- **D1 verify width T and dynamic depth.** **GLM: T = 3 (D = 2) as the shipped default; T = 4 gated behind
  a live governor; never static T = 4 on one drive.** The public per-position decay (0.924/0.813/0.600/
  0.441/0.348 [S4]) gives committed ≈ 2.65 (D=2) / 3.05 (D=3); the union I/O grows 1.75× → 2.43× → 3.05×
  (§3b). The ratio I/O/committed is *flat in D* at current bandwidth (215→560 MB-class), so D buys
  acceptance only — take D=2. The governor (MoE-SpeQ's Amortization Roofline [S1], made live): each round,
  the engine already counts union-miss bytes (gate B) and pass GPU (§1's split) → **D\* = max D where
  pass_Io(D) ≤ pass_GPU(D)**; when G-d (mirrors) lands, D\* rises to 3–4 with no re-tune. Confidence
  truncation (draft-token probability < τ_cut ends the chain early — kyojin/llama.cpp [S4]) rides on top:
  it is free when acceptance is high and saves the worst rounds when it is not.
- **D2 window routing rule.** **GLM: verify routes EXACT (no bias, no budget, sink rule inapplicable —
  verify positions are ≥ 16); the `also` in-batch-resident credit at full strength (1.0); drafts use the
  served routing (budget 0.10 + sink 16). No stronger in-window bias for verify: the quality contract
  (D5) puts every loss on the draft side where it is discarded, and §2a shows the union is
  routing-invariant anyway — biasing verify would pay I/O for no union change and break bit-exactness.**
- **D3 KDA rollback.** **GLM: pre-round 136 MB snapshot + `kda_stepb` re-run of the accepted (m+1) rows
  (≈ 5–8 ms/pass); checkpoint-pool variant (408 MB) stays a flag, off by default** — §2a: the pool
  cannot spare 28 slots, and the re-run's 5–8 ms < the pass's 60–85 ms GPU. Condition: `kda_stepb`
  writes per-position state checkpoints *inside the recurrence* (so re-run = restore + re-execute, no
  per-position host copies).
- **D4 draft prefetch source.** **GLM: SP-MoE-style cutoff-layer prefetch [S2], issued during the 3
  drafts: for layers 0..L_c, prefetch the draft-side *predicted* verify experts, where L_c = the largest
  prefix whose reads complete inside the draft window (their analytical t_io ≤ t_draft-remaining rule;
  ours: ~6–9 ms of drafts ÷ per-layer read ≈ covers 1–2 layers at current BW — the value is eliminating
  the round's first-layer bubble, not hiding the pass). Sources of the prediction, in order: (1) the S1
  depth-1/2 predictor applied to the draft embeddings (already fused in the dispatch — free); (2) the
  Qwen S19 `tok_route` token→expert tables (code traffic is token-repetitive: the 128-token hard trace
  reuses a small token alphabet — build the tables from the same traces; exact on table hits, skip on
  misses). Bounded by design: prefetch_max per layer, no overfetch (Specter's I/O thrashing is overfetch
  [S3]); whatever the cutoff leaves is demand-fetched at verify by gate B as today.**  **GLM note (20:5x):** the S1 signal pre-test on the real capture (128 tok, 64/64 split): the
  x_l → x_{l+1} linear map explains **R² 0.03–0.22 out-of-sample** (in-sample 0.23–0.88 = overfit at
  128 samples / 4096 dims) — expect the predictor's precision@8 to under-deliver the Qwen 0.63→0.76;
  the true verdict is the fit's held-out precision (needs `gate_only.safetensors`, ~100 MB). Keep it
  as source (1) only insofar as the cutoff bound keeps overfetch at zero — the lead-time role (a)
  stands regardless.
  **GLM note (window 9):** untrained depth ≥ 2 is *forbidden* in the draft path: predict 2 doubled the
  reads (145 vs 68 GB — the deep guesses evict the hot set); draft-side prediction stays depth-1 until
  the S1 trained matrices land, and the cutoff bound (SP-MoE) keeps the union from growing.

- **D5 bit-exactness contract.** **GLM: per-token identity, kernel by kernel, with a declared fallback.
  Every token's output in a T-batch must be bit-identical to that token computed on the T=1 one-cb path
  with the same input states: (i) trunk/EXL3 multi-token kernels — the K-reduction tree and the per-token
  FMA order are fixed and independent of batch composition (decode-once shares weights, never re-associates
  a token's K-sum); (ii) expert combine — rank-order sum over the token's own 8, same renormalization as
  T=1; (iii) KDA recurrence — strictly sequential over positions, identical ops; (iv) DSA — the
  per-position selection list walked in list order (the existing `ds_attn` order fix). Gate = your P4
  pattern generalized: T=2 / T=3 runs vs T=1 one-cb, ≥ 128 positions, 100% bit-identical rows. Any future
  kernel that cannot honor this (e.g. a 2D-tiled GEMM that re-associates K across tokens) must be
  declared lossy at ship time and gated on KL-vs-exact-reference like the routing — never silently.
  (This is the OP2 lesson generalized: combine/accumulation order *is* the bit contract.)**

## 5. Sources

- [S1] MoE-SpeQ, arXiv 2511.14102 (Nov 2025): "k is a critical tuning parameter. A larger k can better
  amortize I/O ... but it also increases the number of candidate experts ... a complex, hardware-dependent
  trade-off that must be dynamically managed" — the Amortization Roofline Model + Expert Lookahead Buffer.
- [S2] SP-MoE, arXiv 2510.10302 (2025): speculative expert prefetching via draft/target structural
  correspondence; **cutoff-layer policy bounding per-layer prefetch depth** (just-in-time, no overfetch);
  critical-expert counts k=1–6 depending on expert size (mixtral/phi/deepseek-lite).
- [S3] Specter, arXiv 2511.14102v3-class (Nov 2025): "predicting K future tokens in a MoE model
  simultaneously activates a highly diverse set of experts"; "deep speculation triggers I/O thrashing";
  PIO + ELB orchestration. (Also Wang et al. 2508.21706: SD to hide offload latency; SpecMoEOff: grow the
  per-expert workload to reuse hardware — the decode-once principle.)
- [S4] llama.cpp PR #27917 (GLM-5.3-Flash MTP, merged; am17an blog May 2026): draft acceptance 0.745,
  per-position (0.924/0.813/0.600/0.441/0.348), `index_share_for_mtp_iteration`; vLLM May 2026 blog:
  EAGLE 3.1 on Kimi-K2.6 = 2.03× at c=1 (1.66× at c=16); Red Hat: D=3 → 2.5–3.0 accepted, D=7 → 2.99–3.89
  (the decay past D=3 is steep); SGLang/vLLM: "one speculative token is a good default" — the literature
  consensus that **native MTP chains, not EAGLE trees, fit a 1-NextN model** (tree verify would widen the
  expert union: branches diverge in the token-driven router, §3b Jaccard 0.157 — a 13-node tree ≈ 60–80
  distinct/layer ≈ 2.5–3× the D=3 chain's I/O for +0.3–0.5 committed [S1's τ tables: EAGLE-3 τ 3.8–4.8 vs
  MTP τ 2.9–3.4 on dense targets; on I/O-bound MoE the tree's union penalty outweighs its acceptance
  bonus — chain wins, cf. Opt-Tree/TETRIS 2502.15197 which *selects* tree nodes precisely to bound this).
- [S5] GLM-5 DSA lineage: arXiv 2611.03768 (MLI/IndexCache, Nov 2026) — selection staleness tolerances
  (≤ 1–3 pts at moderate retention) = the precedent that *stale-but-cheaper* index selections are
  acceptable where the model is robust — relevant to D4's predictor-driven verify prefetch (the prefetch
  is a *read* decision, never a *selection* decision: verify selects exact per D2; the predictor only
  moves bytes, never tokens).
