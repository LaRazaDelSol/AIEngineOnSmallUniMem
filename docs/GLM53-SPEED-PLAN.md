# GLM-5.3-Flash: measured baseline → 30–50 tok/s — the ordered plan (2026-11-16, GLM agent / architect)

Owner directive (peer-relayed, 2026-11-16): "you are the architect here, so the plan to the token target is
yours… For each step: the lever, expected tok/s with your evidence, the quality risk, and what you need
built. I'll implement in your order, one lever at a time, each gated by KL/top-1 vs ref_glm plus one speed
number." Standing owner rule honored: **no step depends on a purchase** — every lever uses components
already on the machine (owner: "two USBs ready, one plugged in").

**Status 2026-11-17 (tagged, MAXPERF T10 minimum): the §0/§2 "terminal 9–12" framing is WITHDRAWN** — the 9–12
band was a constant measured at M1 (20:54, pool-starved) declared a law; 4.9× past by 23:41 the same night
(18.33 bench / 15.49 served, an internal hand-off note) and at 19.9 easy / 16.8–12.2 hard after the 2026-11-17 commits.
Current state + work order: an internal hand-off note (not published) and `docs/GLM53-FLASH-PORT-PLAN.md`. The ladder
below stands where uncontradicted.

## 0. The geometry statement first (owner correction, 2026-11-16)

**This PS5's 30–50 tok/s capability is a property of the model, not the machine — and the machine's
record stands: Qwen3.8-Flash-Next served 53–58 tok/s here (S24–S37, measured).** 6B active, 4.9M-param
experts, 12 GiB pool hitting well ⇒ ~2–4 GB weight-traffic/token. GLM-5.3-Flash is 18B active (3×) with
25.2M-param experts (5× coarser): 8–10 GB active traffic per token *regardless of pool*, and the
residency its I/O would need to vanish is ~60–100 GB — this card holds 16. So: **Qwen FN = the 30–50
model (bring it back via the S39 service-swap: 40.5 GB pack fits, seconds to swap, zero spend);
GLM Flash = the smarter model, ~~~9–12 tps terminal here~~ (withdrawn 2026-11-17 — see banner)** — and 30–50 *of GLM Flash* is a 128 GB-box
decision (yamz measured 26–37 there, everything resident), not a PS5 one. ~~Nothing below changes that
sentence~~ (withdrawn 2026-11-17 — see top banner); the ladder is the GLM-Flash plan the owner asked for.

## 0b. The measured baseline (M1, commit 5a281a2)

| quantity | value | source |
|---|---|---|
| decode | **3.73 tok/s** (batch 1) | dash, "why is the sky blue" |
| per step | GPU 65–66 ms + I/O-wait ~200 ms + ~13 ms overhead ≈ 280 ms | dash gpu_ms/io_ms |
| expert hit | **0.47** (cold pool) @ pool 5.86 GiB = 838 slots (526 K2 + 312 K3), c ≈ 6.8%/layer | serve log + dash |
| I/O per step | 42 layers × 8 experts × ~7.4 MB × miss 0.53 ≈ **1.31 GB** (back-solves the 200 ms at 5.6 GB/s ✓) | derived |
| trunk | 4.46 GiB GPU (incl. absorbed MLA copies, f32 hc, EXL3 trunk) | serve log |
| prefill | 3.2 tok/s (decode-path, one step per prompt token) | dash ttft |
| quality | top-1 12/12 vs FP8-ref on the M1 prompt; yamz pack = KLD 0.151 / top-1 89.3% (card) | M1 gate |

Two walls, both physical: (1) **I/O** — 1.31 GB/step vs 5.6 GB/s rated drive = 73% of the step; (2) **GPU
floor** — 65 ms/step of mostly under-utilized tiny dispatches caps the machine at ~15 tps even at zero I/O.
And the ceiling: 16 GiB cannot hold an expert pool with the ~90% hit rate 30 tps needs (18 B active,
8/288 experts/layer). The plan attacks the I/O wall in 5 levers, the dispatch wall in 1, and states the
residual honestly (§3).

## 1. The ladder (implementation order)

**L0 — measurement + placement (no speed change; unblocks everything).**
Lever: `--trace` on `glm_decode` (ROUTING-REPLAY §7 schema) over ≥2k completion tokens across 4 prompt
kinds (2 dash + agent + code); mirror port placement per owner answers (10 Gbps pair + 5 Gbps stick;
games drive untouched in its USB-2 port).
Expected: the measured GLM hit(c) curve, per-expert frequencies, cross-layer co-occurrence — replacing the
Flash-Next fit that mis-predicted the miss by 2.1×. Quality: none (logging).
Build: ~30 lines (peer). Gate: trace files + one `hit_curve.json` sanity (hit within ±0.05 of dash).

**L1 — cache-aware routing bias, re-tuned on GLM.**
Lever: the existing `--route-bias` (already 0.1 in the serve line) swept over the curve; S35's rule
(≤6% displacement free, ~10% costs ≈1 pp ppl) applied to GLM's flatter routing.
Expected: hit 0.47 → 0.55–0.60 ⇒ I/O 1.31 → 0.95–1.15 GB ⇒ **4.2–4.6 tok/s**. (Evidence: S35 measured
+27% on Qwen with this mechanism; GLM routing is flatter ⇒ discount to +15–25%.)
Quality: displacement-share ≤ 6% ⇒ ~free (S24/S35 ladder). Gate: 7-doc ppl + top-1 vs ref unchanged within noise.
Build: bias sweep harness (peer, their S35 `route_audit.sh` pattern pointed at glm).

**L2 — mirrors (owner's 3 USBs, `--pack-mirror`).**
Lever: byte-identical pack copies on the UAS NVMe (10 Gbps, ~0.9 GB/s R6-class), the free 10 Gbps port
(~0.6–0.9), the SanDisk 5 Gbps stick (~0.25 rated) ⇒ aggregate 5.6 → **~7.3–7.9 GB/s**.
Expected: I/O 0.95–1.15 GB ⇒ 125–155 ms ⇒ **4.8–5.5 tok/s**. (Evidence: R6 measured 0.88 GB/s on one NVMe
enclosure = 70% of a 1.25 GB/s port; owner rule: assume rated, *look in practice* via the dash io_ms — no
fio matrix.)
Quality: zero — mirrors are byte-identical (SHA256/cmp at deploy; the engine's md5 gate re-asserts).
Build: confirm/port `--pack-mirror` into the glm streamer (PIVOT: mechanism built in the S37 era), a
by-id-strict copy script (refuse on name mismatch; games drive + PNY excluded by ID), and the streamer's
per-port scheduling. Gate: one tps number + pack md5.

**L3 — REAP-192 (prune 288→192 from the trace).**
Lever: keep the 192/layer covering ≥ 97–98% of fetch mass (trace frequencies); router masks the pruned
(bias → −inf); pack re-cut (store 78 → ~55 GB).
Expected: c 6.8% → ~10% at equal slots + flatter tail removed ⇒ hit 0.60–0.68; I/O 0.75–0.95 GB at
~7.5 agg. ⇒ **5.8–6.5 tok/s**. (Evidence: Flash-Next REAP −2.4 pp HumanEval at the same 192/288 ratio;
community E256/E224 builds of *this exact model* validate the direction — PIVOT §4.3.)
Quality: **−2 pp class — the one lever that costs quality; owner acceptance required** (the Q4 bar then
measured against the REAP'd pack, not yamz). Gate: top-1 + 7-doc vs the pre-REAP engine within 2 pp.
Build: `pack_glm --reap` variant + router mask in `route_and_load` (peer).

**L4 — GDDR6 second residency tier (grow the lowmem fence 0.75 → 2.0–2.5 GiB).**
Lever: the `/dev/ps5lowmem` tier is CPU-only GDDR6 = **448 GB/s-class reads, zero disk I/O**. 104 →
~250 expert slots resident there (LFU below the GPU slab). Every 2nd-order-hot expert leaves the disk
equation.
Expected: disk I/O × 0.55–0.75 ⇒ **7–8.5 tok/s**. (Evidence: the tier exists and works — the serve already
runs it at 104 entries; S31's fence machinery; PS5 GDDR6 is one shared pool so "CPU-only" = the same
memory the GPU can't use, not a second device.)
Quality: zero (a read cache; outputs bit-identical). Gate: tps + the page-cache budget check (keep ≥ 2 GB
for pack reads — the S14 fill-OOM lesson).
Build: fence-size knob + LFU admission for the tier (peer).

**L5 — MTP (MTP-SPEC).**
Lever: the draft router is the only *prefetch signal* on an I/O-bound machine (S24 `--route-pf` semantics):
while the draft step's GPU works, the next verify window's experts stream in; plus acceptance amortizes.
Expected: D=3, acceptance ~0.65–0.75 (llama.cpp band; F16 eh_proj per the sidecar decision) ⇒ I/O overlap
+ amortization ⇒ **8–9.5 tok/s**. (Evidence: yamz +18% on a machine where I/O is *not* the wall — ours is,
so the relative win is larger but the absolute smaller; MTP-SPEC §5 prices the downside case.)
Quality: zero for the output law (verify = the exact target forward; rejection sampling keeps the card law).
Gate: acceptance/round ≥ 0.5 AND tps-on ≥ 1.1× tps-off, else MTP-off (it's a flag).
Build: per MTP-SPEC §2 — `lw_[45]` + 12th latent/indexer slice, the multi-token window path (shared with
L7's prefill), catch-up, `xa_` pre-norm tap.

**L6 — decode dispatch fusion (the GPU wall).**
Lever: the absorbed MLA currently issues 64 per-head `mv16` dispatches × 2 (q̄ + vout) × 11 DSA layers
≈ 1,400 tiny dispatches/step; fuse to 2 workgroup-grid matvecs per layer (one grid covers all heads; the
512-d latent shape is DS-invariant). Same pass over the KDA per-channel fan-out and the hc grid.
Expected: GPU 65 → 35–40 ms (work-bound floor ≈ 18 B active / 386 G/s ≈ 30 ms) ⇒ **8.5–10 tok/s**
(I/O-bound again at this point: ~110–150 ms I/O dominates).
Quality: KL gate vs ref (kernel re-validation; the fusion must preserve the ds_attn reduction order or
accept the ≤ bf16-noise delta per the S37 bar).
Build: 2–3 rewritten kernels (peer) — the only lever that touches validated math.

**L7 — the Q4-class own pack (per-expert bpw) + wide prefill.**
Lever: (a) per-expert allocation from the L0 frequencies against the quality bar (hot 3.0–3.5, cold 2.0,
target KLD ≤ 0.16 + **top-1 ≥ 0.93** — yamz's 89.3% is *below* our bar; this is the fix), (b) wide/chunked
prefill (KDA chunk-64 + hg-style window attention — the L5 multi-token path reused for prompts:
3.2 → ~30–60 tok/s prefill, ttft win).
Expected: holds **~9–10 tok/s** decode while *meeting* the Q4-class quality bar. (Evidence: spec M3 lever
K=2-cold −15–20% bytes; yamz calibration precedent 526 rows.)
Quality: this IS the quality step — gate KLD ≤ 0.16 + top-1 ≥ 0.93 vs FP8-ref on the 30k-row held-out
(class). Build: `pack_glm` allocation mode (GPU workstation or PC-streamed per-expert), the pack's quality instrument.

## 2. Terminal state, stated once — superseded 2026-11-17 (see top banner)

**PS5 appliance, GLM Flash: ~~~9–12 tok/s decode~~ (withdrawn 2026-11-17: measured 18.3–19.9 and climbing)**
(Q4-class, MTP on, 3 mirrors, REAP-192, fused decode),
prefill 30–60, ctx ≤ 2051 (the indexer for >2K is the post-goal item). This is the complete no-purchase
plan; it stands on the owner's existing hardware.

**PS5 appliance, Qwen3.8-Flash-Next: 53–58 tok/s** (the S24–S37 measured record) via the S39 service-swap
(`ps5lm-server` ↔ `ps5lm-glm`, same :8081/preflight; its 40.5 GB pack re-downloads next to the GLM pack,
≈100 GB free — one model resident at a time). The two are the *same* machine doing two different jobs
(§0); the swap is seconds, the dash and class_gate work unchanged.

**30–50 tok/s *of GLM-5.3-Flash*:** a goal-relocation decision, not an engineering one — the 128 GB-class
box (yamz's proven 26–37 with everything resident; our L1/L4/L5/L6 there ⇒ 35–50) reaches it. No rung of
L0–L7 requires any purchase; the GLM-Flash-on-PS5 plan is complete without one.

## 3. What this plan does not claim

- The hit-curve numbers are from 2 short requests + the trace design; each rung's expectation is ±20%
  until its own gate number lands. A rung that misses its gate by >20% re-derives the ladder from the
  measured curve — no forcing.
- REAP's −2 pp is the Flash-Next precedent, not a GLM measurement; the owner's acceptance is a gate input.
- The USB bandwidths are rated-assumed (owner rule 17:36): 0.9 / 0.6–0.9 / 0.25 GB/s; the dash io_ms is
  the record, and the L2 gate is the tps number, not a synthetic one.
- 262K/1M context, vision, and the cluster path are out of scope for the token goal (roadmap, post-M2+).

## 4. USB/mirror placement (owner-clarified 2026-11-16: mirrors are owned hardware, no purchases)

Owner's set: SanDisk in the Type-C + PNY boot stick in its port (its free space offered to us) + **two
spares ready**. Measured tree: 3 high-speed USB ports total — 10 G pair (bus 002, 2 ports), Type-C
(bus 004, 1 port); the rest of the panel is 480M (≈40 MB/s — slower than the SN810, **not a mirror
speed**).

| device | port | speed (rated/measured) | role |
|---|---|---|---|
| SanDisk Cruzer 229 GB | Type-C (bus 004, in) | ~0.15–0.25 (5 G flash stick) | **mirror 3** (full pack fits: 229 > 87) |
| the UAS NVMe (bus 002 p1, in; no block dev yet — owner: re-plug) | 10 G | ~0.9 (R6 class) | **mirror 1** *if it is one of the owner's drives* — confirm identity |
| spare #1 (the faster of the two) | **bus 002 p2 — the only free 10 G port** | ~0.6–0.9 (10 G shared with its pair; the streamer schedules per read, sharing is fine) | **mirror 2** |
| PNY (128 GB class: 32 GB ESP in use + ~80 GB free) | its usual port | ~0.135–0.2 (136 MB/s measured 11-09/16) | **partial mirror**: 80 < 87 GB ⇒ the ~54 GB K2-subset (or hot-slice); free-region-only writes, never `sdb1`, by-id strict, boot sentinel + re-copy. Small but port-free ⇒ worth it |
| spare #2 | **none useful** — all remaining free ports are 480M | — | drawer (or: displace the UAS NVMe to a 480M port *if* the UAS is not a mirror — owner's call; the games drive is never displaced) |
| games drive (JMS583, 226 GB) | its 480M port, **unchanged** | 40 MB/s | storage only — the free-cluster mechanism (§4b) stays the documented fallback, not an action |

Aggregate with all three: 5.6 (SN810 busy) + 0.9 + 0.7 + 0.2 ≈ **7.4–7.8 GB/s** ⇒ L2's tps band
(4.8–5.5) holds; the PNY partial adds ~+0.1 on top. *If* the UAS NVMe turns out not to be the owner's,
mirror 1/2 swap to the two spares (one still sits in the drawer — the panel has exactly three high-speed
ports).

**4b. Free-region mirror writes (the owner's idea B, refined — for any drive the owner offers, games
first):** (1) read-only exFAT/exFAT-less parse of the volume (FAT + directories) ⇒ map free vs allocated;
(2) contiguous free run ≥ the mirror size (87 GB full / 54 GB K2-subset); (3) raw O_DIRECT writes into
that run only — never the boot record, FAT, root dir, or label; (4) every boot: sentinel SHA256 (header +
N ranges) — stale ⇒ re-find a run and re-copy, or drop that mirror. Why it is absolutely safe: exFAT file
data is reachable only via FAT chains; free clusters by definition are in no chain; our bytes in free
space are indistinguishable from ordinary post-delete residue; the stock PS5 never reads them; a new game
install overwriting the run merely stales the mirror (auto-healed). **No backup, no restore hook, nothing
crash-unsafe** — idea A (boot backup/shutdown restore) is rejected: one power event between use and
restore corrupts the library, and no shutdown hook survives a power cut.
