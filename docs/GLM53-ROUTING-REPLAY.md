# GLM-5.3-Flash routing replay — P0 design (2026-11-16, GLM agent)

Pricing the expert hit curve with measured GLM routing, replacing the Flash-Next-derived fit that PIVOT
§4.2 flags as "the single most uncertain number in this document." This is the load-bearing P0 item: the
engine's acceptance gate consumes the output of this study.

## 1. What is measured, and why it can't be faked cheaply

Per MoE layer (42 routed layers 3–44 + MTP layer 45) and per position, the router receives the
**mHC-collapsed hidden state** (post-`attn_hc`/`ffn_hc`, spec §3 — the 4 streams already reduced). Any
re-implementation of the router on a *different* input is not a routing replay. So the capture must come
out of a **real forward** of the full model: vLLM/SGLang (GPU, hooks on the router), llama.cpp (the merged
GLM path, per-layer log hooks), or `ref_glm` (CPU, exact by construction).

Captured per (layer, position):
- `s[288]` fp32 = sigmoid(W·x) — the pre-correction scores (the router is fp32, spec §6 ✓, and in the yamz
  pack `gate.weight` is unquantized F16 ⇒ the router is exact in the bring-up pack)
- `top8 indices` (chosen by `s + e_score_correction_bias`, spec §6)
- `top8 weights` (from pre-correction `s`, normalized, ×2.5)
- `e_score_correction_bias[288]` (per layer, static — log once, not per position)

Storage: 8×(idx u16 + w f32) + s[288] f32 ≈ 1.2 KB/layer/pos. For 43 layers × 3,000 positions ≈ 160 MB per
trace — trivial on the GPU workstation. (If only the hit curve matters, the top-8 alone suffices; keep full `s` for
the REAP-192 candidate ranking and the cross-layer study, MODEL-GRAFTS §5a.)

## 2. Prompt set (300–3,000 tokens each, PIVOT §7 P0(2))

Mix mirrors what the appliance serves: agent/tool-call turns (dash.jsonl real sessions), prose chat, code,
plus ≥2 long-document rows (≥8K) to see context-length effects on routing (PIVOT §4.4: indexer and routing
can drift with context). Stop rule: add traces until the fitted `miss(c)` curve moves < 0.5 pp anywhere in
c ∈ [5%, 20%] over the last 5 added traces (10–20 traces is the expected order of magnitude — state the
actual count in the results doc).

## 3. Where it runs

- **GPU workstation (the reference workstation)** — per PIVOT §7 ("vLLM/SGLang or llama.cpp on the GPU workstation"); the PC has 32 GB RAM / few
  cores (cannot hold the 93 GB pack or run a useful forward); the console has 16 GiB (cannot hold the full
  forward — it holds the *served* pool, not a reference).
- Model source: the yamz pack (streamed per GPU workstation rules, never disk-piled, PIVOT §7) — its router is exact
  (N5 in the spec review). The official FP8 is the fallback if the GPU workstation lacks EXL3 tooling.
- The same forward doubles as the M0 `ref_glm` data (router capture is an instrumentation flag on the
  reference; one run, two artifacts).

## 4. Pricing (existing instruments)

Feed the traces into the repo's cache-aware routing simulator (`runtime-glm/tools/s36/cache_sim.py`, peer's)
and the engine acceptance gate (`engine gate`, G from the pack manifest, `--bw 5600` for the SN810-busy
rate, PIVOT §4.2):

- `miss(c)` curve: c = pool slots / 288, c ∈ [4%, 25%] (8 GiB pool ⇒ c ≈ 10.5% at 2.05 bpw per PIVOT §4.2)
- two variants: **exact** (re-read every miss) and **cache-aware** (bias toward pooled experts; the S24
  displacement-share semantics, ≤6% expected free)
- I/O per committed token = Σ layers Σ positions miss(c)·slot_bytes (slot = 6.45 MB at 2.05 bpw, ×1.15
  stream overhead per PIVOT §4.2) → tok/s at 5.6 GB/s and at the mirror-aggregate BW (P1 experiment 0)
- **gate verdict**: tok/s at the D1-chosen configuration. Kill threshold per PIVOT §7: < 12 tok/s at
  5.6 GB/s *and* owner won't buy mirrors ⇒ the pivot dies.

Outputs (artifacts, committed under `reports/glm53/`):
1. `hit_curve.json` — per-layer miss(c) tables + aggregate curve (the number PIVOT §4.2 was waiting for)
2. `expert_freq.npz` — per-layer per-expert hit frequency (inputs to M3: per-expert bpw allocation and the
   REAP-192 prune list — keep the 192 hottest, expect the Flash-Next-analogue ~2 pp cost, PIVOT §4.3)
3. `cross_layer.json` — lag-1 expert co-occurrence between adjacent MoE layers (MODEL-GRAFTS §5a)
4. `GLM53-HIT-CURVE.md` — one-page results doc: measured curve vs the Flash-Next-fit projection (15.9 →
   23.1 tok/s paper), the verdict, and the delta.

## 5. Dependencies and order

1. yamz pack download (in progress on the console; ~15 min remaining at 2026-11-16 20:00) → SHA256 verify.
2. M0 `ref_glm` (peer) with router capture on — or Spark-side vLLM/llama.cpp if the PC/GPU workstation topology makes
   that faster. Either artifact feeds §4 identically (same trace schema above).
3. GPU workstation reachable + pack streamed there. (Console→GPU workstation: a VPN 100.64.0.1; PC→GPU workstation per the
   existing s18/s31 scripts.)
4. P1 mirror experiment (30 min, §6.3 PIVOT) sets the second BW constant for the gate.

Nothing in §4 needs the *served* engine — the sim + gate are PC/Spark-side. The kernels (peer, per
`GLM53-KERNEL-SPECS.md`) can start in parallel; the only hard order is: replay before the pool is *shipped*
at M1, and before the M3 pack is allocated.

## 6. Measured update from the M1 serve (2026-11-16, M1 reached, commit 5a281a2)

The M1 smoke produced the first *measured* GLM routing points (served engine, dash counters):

| measured | value | the Flash-Next fit said |
|---|---|---|
| hit @ pool 8871 MiB (c ≈ 10.0%, 1239 slots / 43×288) | **0.45–0.49** (two requests, cold pool) | 0.75 @ c 10.5% |
| decode | 3.5–3.7 tok/s, I/O-bound (io ~200 ms + gpu ~65 ms per step) | ~23 tok/s paper |
| I/O per step (back-solved: 42 layers × 8 experts × ~7.5 MB × miss 0.53) | ≈ 1.3 GB/step → 200–238 ms @ 5.6 GB/s ✓ | 229–339 MB/step |

The fit under-predicted the miss by **~2.1×** — the GLM routing is flatter than Flash-Next's at equal c
(8/288 = 2.8% active fraction per layer vs 1.9%; the cross-model power-law extrapolation was the risk this
doc exists for). Consequences, priced on the measured I/O (not the paper):

- **Pool lever: closed.** pool auto already takes everything after the 4.46 GiB trunk + states (8871 MiB).
  More c needs a smaller trunk or a bigger card, not a knob.
- **USB mirrors (D1): 3.7 → ~4.5 tok/s** (I/O ÷ ~1.5 at the 8.5 GB/s aggregate) — *not* the paper 28–32.
  Mirror alone is a weak buy; D1 must be re-asked of the owner on these numbers.
- **REAP-192 + own-pack (cold ~2.0 bpw) + mirrors combined: ≈ 8–10 tok/s ceiling** on this card at the
  Q4-class bar. The 30–50 tok/s goal needs a 128 GB-class machine (yamz's tested target: 26–37 tok/s) or a
  cluster — the PS5 serves GLM-Flash correctly at single-digit tok/s. Owner decision D1 / D5-reopen.
- **MTP reframed as the first speed mechanism here.** On an I/O-bound machine the draft router is the only
  signal that lets the next step's 8 experts prefetch *before* the current step's use (S24 `--route-pf`),
  converting io+gpu (265 ms, additive) toward max(io, gpu) (~210 ms), plus the acceptance win. M2 = MTP
  forward (the pending source pin, spec review F7) + route-pf + one draft-acceptance probe; the expert-freq
  histogram below prices the draft I/O share.

**First lever (zero owner spend, real-usage per owner 2026-11-16 15:09): instrument the served engine.**
~20 lines in `glm_decode`: per (layer, expert) fetch-count + hit-count histograms, flushed at exit (plus a
`/debug/route` endpoint if trivial). Three serve sessions at pool ≈ 3000 / 5000 / 8800 MiB over a fixed
prompt set (reuse the two dash prompts + one agent-style + one code, ≥500 completion tokens each) ⇒ the
`hit_curve.json` + `expert_freq.npz` of §4, measured from production instead of the GPU workstation. This replaces
§2–§5's GPU workstation plan as the cheapest path to the same artifact, and re-prices mirrors / REAP / own-pack / MTP
in one sitting.

### 7. `glm_decode --trace <outdir>` record format

Capture from the host router (the exact selection the streamer sees; `rlog_` already holds `s[288]` f32).
Three files per run:

- `<outdir>/route_static.json` — once:
  `{"layers": [3..44], "E": 288, "bias": {"<layer>": f32[288]}, "pool_mib": <effective>, "slab_slots": <n0+n1>, "c": <n_slots/43/288>, "trace_ver": 1}`
- `<outdir>/trace_r<reqid>.jsonl` — one line per (layer, position) for every position of every request:
  `{"r": <reqid>, "p": <pos>, "l": <layer 3..44>, "top8": [8×u16], "w": [8×f32 post-normalize/×2.5],
  "hits": [8×0/1], "miss": <0..8>, "s": f32[288] only every 5th position}`
  (≈ 130 B/line; a 3k-position request ≈ 18 MB.)
- `<outdir>/route_summary.json` — at exit: per-layer Σfetch, Σhit, per-expert fetch count (the
  `expert_freq` of §4 directly), mean per-position miss, and the top-16 experts per layer with their
  fetch share (the REAP-192 candidate list: keep the 192 covering ≥97% of fetch mass, expect the
  Flash-Next-analogue ~2 pp cost).

Consumers: `cache_sim.py` takes the per-layer `top8` streams to fit `hit(c)` at any pool size (no
re-serving needed — one trace prices the whole pool curve); `MTP-SPEC §2` adds layer-45 accounting to the
same records (same line shape, `l: 45`) so the draft I/O share falls out of the same capture.
