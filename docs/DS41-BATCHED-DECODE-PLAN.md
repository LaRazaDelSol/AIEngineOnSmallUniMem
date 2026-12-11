# DeepSeek-V4.1-Flash on the reference workstation: batched decode across sessions (plan, 2026-11-19)

## Why
Decode is bandwidth-bound on the GB10 (273 GB/s). Byte split from the GGUF header
(`DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf`, 1000 tensors):

| part | bytes | read per decode step |
|---|---|---|
| routed experts (40 layers x 384, top-6) | 107.75 GB = 7.01 MB / expert | 240 picks = 1.68 GB per session |
| trunk (attention, shared expert, hc, head) | 5.09 GB | once per step, whatever the batch |
| MTP / DSpark | 0.71 GB | once per step |

One session is ~7.1 GB/step x 40 tok/s, i.e. at the roofline. A batch of B sessions reads the trunk once and the
UNION of experts: D(B) = 384 (1 - (1 - 6/384)^B) per layer. Per-session speed ~ 40 x S(1) / S(B), where
S(B) = 5.4 + 0.2804 D(B) GB:

| sessions | tok/s each | total |
|---|---|---|
| 1 | 40 | 40 |
| 2 | ~33 | ~65 |
| 4 | ~24 | ~95 |
| 8 | ~16 | ~125 |

KV memory is not the limit (DSV4 compressed attention: a 208k-token prompt ran inside the ~3.7 GB "engine_other").

## What exists in ds4-dfm-rs
- v41 lane is `BankLane::Serial` (`crates/ds4-core/src/serving.rs:688-692`). `--max-seqs > 1` is refused by name.
- The other families' "banks" (`ds4_*_batch.inc`) keep per-session KV but the scheduler forwards ONE bank at a time
  under the generation lock. No family has a cross-session batched forward. Banks for v41 would give concurrency
  without re-prefill, NOT throughput.
- The v41 forward (`ds4_ds41_forward.inc`) already runs n rows of ONE session (prefill chunks, MTP verify batches):
  the hc ops, projections, MoE (experts gathered once per batch) and head are row-wise.

## Design (keeps the attention kernels untouched)
1. `ds4_v41_bstate`: B per-session `ds4_v41_state` (each owns its KV: comp_kv, win rings, index_k, cpre, engram
   history, pos) plus one shared row block [sum n_b rows] for hc / x / xn / y / mix / comb / post / logits.
2. Batched layer `v41_layer_batch`:
   - engram: per session (row slice of hc copied into st_b, `v41_engram`, copied back);
   - `v41_hc_half(attn)`: all rows;
   - attention: per session (xn slice -> st_b->xn, `v41_attention(e, st_b, il)`, st_b->attn_out -> slice);
   - `hc_post`, `v41_hc_half(ffn)`, **`v41_moe` on all rows** (union of experts, the bandwidth win), `hc_post`.
   The slice copies are ~80 KB per row per layer (device to device), negligible next to 7 GB of weights.
3. Head: all rows at once; per-session sampling as today (`ds4_ds41_sample.inc`).
4. Speculation: v1 runs B > 1 without MTP drafts (one row per session per step); B = 1 keeps the current serial
   path with DSpark, byte for byte. v2 batches verify rows (1 + k per session).
5. Scheduler (Rust): a v41 continuous lane on `serve_cont.rs`'s admit / step / emit machinery. Prefill stays per
   request (chunked, interleaved between decode steps); each decode step forwards every active session together.
   Planner: `BankLane::Persistent` for v41 with `banks_fitted` from the per-session KV quote.

## Gates (on the reference workstation, once the overnight requant finishes)
- B = 1 through the new lane: byte-identical tokens to the serial lane (56- and 1,100-token runs, as the existing gate).
- B = 2..4: each session's greedy tokens identical to running it alone with speculation off. Rows are independent
  except through the MoE gather, which must not change row results; check the logits bitwise.
- Speed: per-session and total tok/s at B = 1, 2, 4, 8 against the table above.
- Builds and tests need the GPU workstation's RAM: never compile while ds4-server is loaded (4 GB free; the box freezes, no OOM
  killer). Window: after `~/rq/STATUS2` says "takeover done" (~10:00 2026-11-20), before DeepSeek is restarted, or
  with it stopped.

Source copy for offline work: `_work/ds4b/ds4-dfm-rs` (origin Baekpica/ds4-dfm-rs @ 0374fed + local v41_run.rs edit).

## IMPLEMENTED 2026-11-19 (patch `scripts/ds4b-batched-decode.patch`, 7 files, +367 lines)
Research corrections to the design above, from the code:
- Attention is NOT one per-session unit: `v41_attn_in` (q_a / q_b / kv) and `v41_attn_out` (wo_a / wo_b) are big
  weight reads. Run per session, they would be read B times. They run batched (rope uses each row's own position);
  only `v41_attn_cache` (window ring, compressor, indexer, sparse attention) runs per session. The compressor /
  indexer projections inside it are ~10-15 MB per source layer; engram `wkv` is ~105 MB per engram layer per session.
  Under 5% of the step.
- q4_K GEMV stages each weight block in shared memory once for up to 8 rows (template NT, `n <= 8`); the routed-MoE
  decode kernel takes up to 8 rows (the MTP verify path). So a batch of <= 8 rows uses existing kernels unchanged.
- No token-id hash routing in this model's router (biased top-6 only), so concatenated rows are safe.
- `g_decode_sampling` (temperature / top-p / the tool-syntax greedy hook) and the progress hook were process globals:
  now `_Thread_local` (set and read on the request's own thread by the bridge).
- The Rust server ran every request on ONE owner thread with `&mut dyn DecodeIo`; NativeDecode holds RefCells.

What the patch does:
- `ds4_ds41_coop.inc` (new):
  - GPU mutex; rendezvous (the last arrival or a 4 ms deadline leads);
  - `v41_bstep`: embed / hc / attn_in / attn_out / MoE / head over B rows of a shared batch state; engram and
    `v41_attn_cache` per request with row copies.
- `ds4_ds41_draft.inc`:
  - the generate holds the GPU lock and yields between prefill chunks (512-token chunks while others decode) and
    between decode steps;
  - while more than one request is decoding, a step goes through `v41_coop_step`, and emit runs outside the lock;
  - after a batched step that request runs without DSpark (a gap in the draft's hidden ring) and continues on the
    pure decode graph when alone.
- `serve.rs` / `generate.rs`: with `DS4_V41_BATCH = N > 1` on a V4.1 engine, N owner threads share the job queue. Each
  holds a global gate for its job except inside `v41_generate`.
- `DS4_V41_BATCH` unset or 1: all of the above is a no-op (default = today's binary behaviour).

Checks done (no GPU, as asked): gcc `-fsyntax-only -Wall -Wextra` on ds4.c clean; `cargo check -p ds4-server` with
and without `--features native` clean.

Deploy: the reference workstation takeover (2026-11-20) runs `~/ds4b/deploy.sh` (= `scripts/spark_ds4b_deploy.sh`) after the requant,
with DeepSeek stopped:
1. build the patched copy (`~/ds4b/ds4-dfm-rs`).
2. Light test on :8002 with DS4_V41_BATCH=4:
   - one greedy completion byte-identical to the live binary's (reference taken before the stop);
   - two concurrent greedy completions answer "Paris" / "4" and share a step (`first batched step` in the log).
3. Pass: swap the binary (backup `ds4-server.serial-<date>`) and add `DS4_V41_BATCH=${DS4_V41_BATCH:-4}` to
   start.sh's engine and dash commands. Fail: the old binary restarts unchanged.

Outcome: `~/ds4b/DEPLOY`. Rollback: copy `ds4-server.serial-*` back, restore `start.sh.serial-*`, `./stop.sh && ./start.sh`.
Not done yet:
- batched MTP verify rows (v2);
- batched engram wkv;
- a CUDA graph for the batched step (it is eager: ~25 kernels per row per layer for the per-request part).
