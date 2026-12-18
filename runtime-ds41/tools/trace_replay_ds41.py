#!/usr/bin/env python3
"""M0 PS5 cache-hit, --route-bias, and DSpark block-5 amortization simulator for DeepSeek-V4.1-Flash-1214.

Simulates the PS5 GDDR6 expert pool (default 1,183 slots @ 7.01 MB/slot for hVQ 1.6 bpw across
40 layers x 384 routed experts = 15,360 total experts, c = 7.7%) plus optional /dev/ps5lowmem L2
(57 warm slots), over either:
  1. Real router-logit traces dumped from a reference host (.npz with `logits` shape [T, 40, 384]), or
  2. A Zipfian synthetic trace (--synthetic) for sanity-checking the simulator itself.

Usage:
  python3 runtime-ds41/tools/trace_replay_ds41.py --trace ds41_router_logits.npz --bias 0.0 0.2 0.3 0.35 0.4
  python3 runtime-ds41/tools/trace_replay_ds41.py --synthetic --tokens 2000
"""

from __future__ import annotations
import argparse
from collections import OrderedDict
import math
import numpy as np


NUM_LAYERS = 40
NUM_EXPERTS = 384
TOP_K = 6
SLOT_MB_HVQ16 = 7.01
SSD_BUSY_GBS = 5.6
SSD_OVERHEAD = 1.15


class TwoTierLRU:
    """L1 GDDR6 slot pool + optional L2 /dev/ps5lowmem warm eviction ring."""

    def __init__(self, l1_slots: int, l2_slots: int = 57):
        self.l1_cap = l1_slots
        self.l2_cap = l2_slots
        self.l1: OrderedDict[tuple[int, int], None] = OrderedDict()
        self.l2: OrderedDict[tuple[int, int], None] = OrderedDict()

    def in_l1(self, key: tuple[int, int]) -> bool:
        return key in self.l1

    def touch(self, key: tuple[int, int]) -> str:
        """Returns 'l1', 'l2', or 'ssd'."""
        if key in self.l1:
            self.l1.move_to_end(key)
            return "l1"
        if key in self.l2:
            del self.l2[key]
            self._insert_l1(key)
            return "l2"
        self._insert_l1(key)
        return "ssd"

    def _insert_l1(self, key: tuple[int, int]) -> None:
        self.l1[key] = None
        if len(self.l1) > self.l1_cap:
            evicted, _ = self.l1.popitem(last=False)
            if self.l2_cap > 0:
                self.l2[evicted] = None
                if len(self.l2) > self.l2_cap:
                    self.l2.popitem(last=False)


def select_topk(scores: np.ndarray, layer: int, cache: TwoTierLRU, bias: float, k: int = TOP_K) -> list[int]:
    if bias == 0.0:
        idx = np.argpartition(scores, -k)[-k:]
        return idx.tolist()
    adj = scores.copy()
    for e in range(len(adj)):
        if cache.in_l1((layer, e)):
            adj[e] += bias
    idx = np.argpartition(adj, -k)[-k:]
    return idx.tolist()


def simulate(
    logits: np.ndarray,
    l1_slots: int,
    l2_slots: int,
    bias: float,
    warmup: int,
    slot_mb: float,
    dspark_block: int,
    dspark_accept: float,
) -> dict:
    """Run single-token and DSpark block-verify replay on [T, L, E] logits."""
    T, L, _ = logits.shape
    cache = TwoTierLRU(l1_slots=l1_slots, l2_slots=l2_slots)
    l1_hits = l2_hits = ssd_misses = 0
    total_picks = 0

    # Single-token stream
    for t in range(T):
        for layer in range(L):
            picks = select_topk(logits[t, layer], layer, cache, bias)
            for e in picks:
                tier = cache.touch((layer, e))
                if t >= warmup:
                    total_picks += 1
                    if tier == "l1":
                        l1_hits += 1
                    elif tier == "l2":
                        l2_hits += 1
                    else:
                        ssd_misses += 1

    # DSpark block-verify union-of-experts replay
    b_cache = TwoTierLRU(l1_slots=l1_slots, l2_slots=l2_slots)
    b_ssd_misses = 0
    b_steps = 0
    for t0 in range(0, T - dspark_block + 1, dspark_block):
        for layer in range(L):
            union_e: set[int] = set()
            for dt in range(dspark_block):
                for e in select_topk(logits[t0 + dt, layer], layer, b_cache, bias):
                    union_e.add(e)
            for e in union_e:
                tier = b_cache.touch((layer, e))
                if t0 >= warmup and tier == "ssd":
                    b_ssd_misses += 1
        if t0 >= warmup:
            b_steps += 1

    eff_tokens = max(1, T - warmup)
    hit_rate = (l1_hits + l2_hits) / max(1, total_picks)
    l1_rate = l1_hits / max(1, total_picks)
    ssd_mb_per_tok = (ssd_misses / eff_tokens) * slot_mb * SSD_OVERHEAD
    tps_single = (SSD_BUSY_GBS * 1024.0) / max(1e-6, ssd_mb_per_tok)

    # Expected accepted tokens per DSpark verify step (1 bonus + accepted drafts)
    accepted_per_step = 1.0 + sum(dspark_accept ** i for i in range(1, dspark_block))
    ssd_mb_per_bstep = (b_ssd_misses / max(1, b_steps)) * slot_mb * SSD_OVERHEAD
    tps_dspark = ((SSD_BUSY_GBS * 1024.0) / max(1e-6, ssd_mb_per_bstep)) * accepted_per_step

    return {
        "bias": bias,
        "l1_hit_pct": 100.0 * l1_rate,
        "total_hit_pct": 100.0 * hit_rate,
        "ssd_mb_tok": ssd_mb_per_tok,
        "tps_single": tps_single,
        "dspark_accept_toks": accepted_per_step,
        "ssd_mb_bstep": ssd_mb_per_bstep,
        "tps_dspark": tps_dspark,
    }


def make_synthetic_logits(tokens: int, zipf_s: float = 1.12, seed: int = 42) -> np.ndarray:
    """Generate Zipf-skewed per-layer router logits with local temporal correlation."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, NUM_EXPERTS + 1, dtype=np.float32)
    base = -zipf_s * np.log(ranks)
    out = np.empty((tokens, NUM_LAYERS, NUM_EXPERTS), dtype=np.float32)
    for layer in range(NUM_LAYERS):
        perm = rng.permutation(NUM_EXPERTS)
        layer_base = base[perm]
        drift = np.zeros(NUM_EXPERTS, dtype=np.float32)
        for t in range(tokens):
            drift = 0.85 * drift + 0.15 * rng.normal(0.0, 1.2, size=NUM_EXPERTS).astype(np.float32)
            out[t, layer] = layer_base + drift + rng.normal(0.0, 0.9, size=NUM_EXPERTS).astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="PS5 DS4.1-1214 M0 expert-cache & DSpark trace simulator")
    ap.add_argument("--trace", help="Path to .npz file containing router logits [T, 40, 384]")
    ap.add_argument("--synthetic", action="store_true", help="Run synthetic Zipfian trace sanity check")
    ap.add_argument("--tokens", type=int, default=1200, help="Synthetic token count (default: 1200)")
    ap.add_argument("--warmup", type=int, default=200, help="Warmup tokens excluded from stats")
    ap.add_argument("--l1-slots", type=int, default=1183, help="GDDR6 L1 pool slots (default: 1183 @ 8.1 GiB hVQ 1.6bpw)")
    ap.add_argument("--l2-slots", type=int, default=57, help="/dev/ps5lowmem L2 slots (default: 57 @ 400 MiB)")
    ap.add_argument("--slot-mb", type=float, default=SLOT_MB_HVQ16, help="Expert slot size in MB (default: 7.01)")
    ap.add_argument("--dspark-block", type=int, default=5, help="DSpark verify block size (default: 5)")
    ap.add_argument("--dspark-accept", type=float, default=0.72, help="Per-draft-token acceptance prob (default: 0.72)")
    ap.add_argument("--bias", type=float, nargs="+", default=[0.0, 0.2, 0.3, 0.35, 0.4], help="--route-bias values to sweep")
    args = ap.parse_args()

    if args.trace:
        data = np.load(args.trace)
        logits = data["logits"] if "logits" in data else data[data.files[0]]
    elif args.synthetic:
        logits = make_synthetic_logits(args.tokens)
    else:
        ap.error("Provide --trace <file.npz> or --synthetic")

    cov = 100.0 * args.l1_slots / (NUM_LAYERS * NUM_EXPERTS)
    print(f"DS4.1-1214 PS5 Cache Sim | shape={logits.shape} | L1={args.l1_slots} slots (c={cov:.2f}%) + L2={args.l2_slots} | slot={args.slot_mb:.2f} MB")
    print(f"{'bias':>6} | {'L1 hit':>7} | {'L1+L2':>7} | {'SSD MB/t':>9} | {'1-tok t/s':>9} | {'DSpark(b=' + str(args.dspark_block) + ')':>12}")
    print("-" * 66)
    for b in args.bias:
        r = simulate(logits, args.l1_slots, args.l2_slots, b, args.warmup, args.slot_mb, args.dspark_block, args.dspark_accept)
        print(
            f"{r['bias']:>6.2f} | {r['l1_hit_pct']:>6.1f}% | {r['total_hit_pct']:>6.1f}% | "
            f"{r['ssd_mb_tok']:>8.1f}  | {r['tps_single']:>7.2f}   | {r['tps_dspark']:>10.2f} t/s"
        )


if __name__ == "__main__":
    main()
