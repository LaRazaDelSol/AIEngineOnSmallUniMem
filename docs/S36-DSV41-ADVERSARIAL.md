# S36 adversarial review of `S36-DSV41-PORT.md` (2026-11-14)

Method: every number in the plan was re-derived or re-checked against its source (shard headers, model.py, the console,
the papers' full text); every claim was attacked for scope (does the evidence transfer to this model, this residency,
this hardware?). Findings are ranked by how much they can change a decision. Status: **open** unless marked.

## Critical

**R13. Short agent turns are I/O-heavy: a per-turn cost the plan underplays.** Each new turn runs the encoder over the
new tokens and the decoder over up to the last 128 (Bounded Replay). Expert coverage of N tokens is `1-(1-6/384)^N`:
50 tokens touch 54% of a layer's experts, 128 touch 87%, 300 touch 99%. With 13.3 MB experts, a 2k-token tool result
costs the whole encoder (102 GB, ~16 s) plus the decoder replay (~89 GB, ~14 s): **~30 s per tool call**, against ~7 s for
QFN today; a 50-token user message still moves ~110 GB (~17 s). Residency at 5% barely changes this. Mitigations to
measure: keep the decoder SWA ring of the live session in RAM so only the suffix (not 128 tokens) runs the decoder;
compact experts (fewer bytes per sweep); encoder/decoder pool partition. This is the owner's top pain (prefill) and must
be a first-class gate, not a footnote. [D, verified arithmetic]

**R3. The miss cost is overstated by up to ~1.6x.** The table uses 6.4 GB/s (drive rating at expert-sized reads). During
QFN decode the drive measured 5.2 GB/s while busy and ~0.5 ms per 2 MB demand miss (~4 GB/s effective, R56). At 4-5.2
GB/s, 13.3 MB experts give 300-390 misses/s, so the zero-hit floor is **1.25-1.6 tok/s**, not 2.0, and every row of the
miss table shifts by the same factor. Larger reads may recover part of it (13 MB vs 2 MB requests): measure with
`stream_bench` at 13.3 MB and 18.8 MB slot sizes before quoting either. [M sources re-read: ENGINE-SPEC section 2]

**R1. "Exact as released" does not fit with margin.** After every planned deletion (383 GiB) the filesystem holds ~32
GiB; the ext4 root reserve is 6,250,700 blocks = **23.8 GiB** [M: tune2fs]. Free space is 437 GiB as root, 413 GiB as a
normal user, against a 437 GiB layout: zero headroom for sessions, logs or a build. Options: reduce the reserve
(`tune2fs -m 1`, frees ~19 GiB; a filesystem setting, owner's call); store only the resident-format trunk (FP8 8.2 ->
4.4 GiB); defer the DSpark experts (6.7 GiB) and vision (0.65 GiB) until measured useful. With all of these the exact
layout has ~10-15 GiB headroom; otherwise the compact layout is the only one that fits.

**R12. Development cannot hold the exact experts while QFN still serves.** Pre-cutover free space is ~228 GiB (the plan
said ~207: corrected); MXFP4 experts alone are 269 GiB. Either develop on the compact layout (190 GiB) or accept that QFN
stops serving earlier than cutover. Owner decision.

**R9. The KL budget is undefined, and the obvious anchor is too loose for "near-native".** QFN's served point is KL20
0.149 against its own 4-bit reference; reusing that number as DS's budget would admit losses the size of bertholomus'
2.5 bpw build (0.13 on their set). Proposal: hard ceiling = QFN served level (never worse than today), target KL20 <= 0.05
against the MXFP4 release on the S18 docs, plus the GPQA-D subset within noise. Needs the owner's sign-off.

## Major

**R7. L7 (partial expert reads) is the best-grounded new lever, but the published number is at a quality level we
would reject.** The 90% / 2% figures are at 95% benchmark retention (a 5% loss). At <=1% loss the paper's curves imply
far lower sparsity; for DS it is unmeasured. Block granularity (32 neurons, exact MX scale groups) lowers the usable
sparsity further unless co-activation clustering works. Verified in favour: `w2` is stored `[5120, 1152]` packed with
scales `[5120, 72]`, i.e. scale groups run along the 2304 neuron axis, so 32-neuron blocks of gate, up and down are a
lossless repack (87,040 B each) [M: headers]; model.py applies no rotation or permutation to experts [M]. Added cost:
a second dependent read per miss (gate first): ~0.1 ms of extra latency per layer, small next to 2-3 ms transfers.
Realistic bytes/miss until measured: 0.6-0.85 of today, not 0.4.

**R5/R6. Residency bias and substitution evidence comes from 23-50% residency; DS runs at ~5%.** MoE-CORE's 92.4% ->
99.97% availability was at 84/256 resident (33%); QFN's -36% reads at 23%; PSR at 25-50%. With ~21 resident experts per
layer out of 384, a near-tied resident alternative exists far less often. Also, the "in-distribution" argument for L5
is weak: the bias std (0.036-0.05) is the end state of load balancing, not evidence that the model tolerates a
systematic preference for a fixed resident set. Only displaced weight + KL on the instrument count.

**R10. Our reference must reproduce DeepSeek's dynamic activation quantization.** model.py runs FP8/FP4 activation
quantization inside its kernels (the SwiGLU comment: clamps "keep fp8/fp4 activations in range"); the community ports
(Mia's card) do not model it. Golden dumps from a reference without it are not the release's behaviour; decide whether
our "exact" is with or without activation quantization and keep it consistent between `ref_ds41.py` and the engine.

**R14. Traces from QFN-served text are not DS decode traces.** `dash.jsonl` holds QFN's outputs. Teacher-forcing DS on
them measures prompt-side routing; decode locality needs DS's own generations. A layer-major reference cannot generate
efficiently; the reference workstation (128 GB RAM, 350 GB free, 289 GB of MXFP4 experts) can only generate slowly by streaming. Options:
generate a small DS corpus on the reference workstation at whatever speed it manages; or generate text with any engine (text source does
not affect trace correctness, only representativeness), then teacher-force our reference on it.

**R4. The GPU ceiling (~25 tok/s) is a derivation from QFN kernel rates on different shapes.** The 270 GB/s dense and
386 Gw/s trellis figures were measured on 2560-wide matrices and 2560x640 tiles. DS's 5120x2304 experts and 32768-wide
q projection change occupancy; no MXFP4 kernel exists yet. Attention design note: 64 heads x 512 dims of q in fp16 is
64 KiB, all of the LDS of one workgroup, so the key-tile-in-LDS plan must also split heads across workgroups.

## Minor

**R2.** The 9.6 GiB pool assumes QFN's 14.9 GiB budget and decode-time buffers. DS prefill holds 4 x 5120 floats per token
in the residual streams: an 8k chunk is 671 MB before attention and expert intermediates. The pool must lend memory to
prefill (QFN does this with elastic KV slots) or the chunk shrinks.

**R8.** ReMoE's +26% is on DeepSeek-V2-Lite / Qwen-class small MoEs; Cacheable-by-Design finds the locality tax does not
shrink with scale (340M rung). Transfer to a 384-expert model is untested.

**R11.** "The internal flash controller is the bridge the M.2 hangs off" is inferred from the PCI topology (ARI
functions, S25), not from a concurrent-bandwidth test. The conclusion (one shared Gen4 x4 uplink) is strongly supported;
the internal drive was never enabled, so it stays inferred.

**R15.** MoE-CORE ran DeepSeek-**V4**-Flash (256 experts, no CED), not V4.1; its per-layer and boundary statistics are
indicative, not transferable numbers.

**R16.** Engram lossless saving (~18-20%) is an order-0 estimate from 48 blocks of one table; rANS block overhead and
the second table are unmeasured.

## Verified (no change)

- Expert bytes: 3 x (2304 x 2560 + 2304 x 160) = 18,800,640 B; routed total 268.95 GiB [M].
- Engram: 2 x 384,006,168 x 264 B = 188.8 GiB [M].
- KV 890 B/token, 128k = 109 MiB; SWA ring 40 x 128 x 512 B = 2.6 MB [P/D].
- Trunk at 4.5 bpw ~4.4 GiB; exact FP8 trunk 8.2 GiB [D from ledger].
- Front end replacement ~65 MB ~ 5 slots [M].
- Prefill 8k chunk: 102 GB encoder sweep, 65.5T FMA [D].

## What changes in the plan

1. Add R13 (per-turn I/O) as a gate next to decode tok/s; measure short-turn latency in the first engine milestone.
2. Re-quote every speed with the measured decode-time SSD rate band (R3) after `stream_bench` at DS slot sizes.
3. Owner decisions needed: KL budget (R9), filesystem reserve + layout (R1), dev-time layout vs early QFN stop (R12).
4. `ref_ds41.py` must model activation quantization (R10) and the trace corpus must include DS generations (R14).
5. Rank L7 and L6 above L4/L5 for the 5% residency regime (R5/R6), with L7's expected gain cut to 0.6-0.85 bytes/miss
   until the sparsity curve at <=1% loss is measured (R7).
