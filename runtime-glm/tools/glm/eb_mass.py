"""GLM eb-static-core mass share (peer task, 2026-11-17 — feeds B3 of docs/GLM53-ADVERSARIAL-2026-11-17).

The pack's e_score_correction_bias (F32 [288] per MoE layer, in <pack>_nonexpert.safetensors) is a
static, checkpoint-born expert valuation (measured 5.0-14.5, mean 10.6). B3 = pinning the eb-top-8
per layer (42 x 8 = 336 slots, ~2.5-3 GB) as the never-evictable pool core. This table says what
fraction of the *routed* mass that core actually covers:

  per MoE layer, over all tokens of the trace:
    count share (default): 8 selected ids, 1/8 each: |selected ∩ eb-top-N| / 8, for N = 8, 16, 32
    weight share (--moe):  s = sigmoid(x @ W.T) (the modeling router, f32), renormalised over the
                           selected 8:  sum(s over selected ∩ eb-top-N) / sum(s over selected)

Trace: ps5lm-trace-txt/1 of the exact-routing run (the engine's own selection, <nt> 42 288,
"<8> <ids>" lines, token-major layer-minor). moe: <T> 42 4096 f32 (the --dump-moe file; same stem).

  python eb_mass.py TRACE --router-st ST [--moe FILE] [--ns 8,16,32]
"""
import argparse
import os
import re

import numpy as np

from fit_pred_glm import load_st


def load_trace(path, lmin, lmax):
    with open(path) as fh:
        hdr = fh.readline().split()
        nt = int(hdr[1])
        nl, E = int(hdr[2]), int(hdr[3])
        tr = np.zeros((nt, nl, 8), dtype=np.int32)
        for t in range(nt):
            for l in range(nl):
                toks = fh.readline().split()
                assert len(toks) == 9, f"{path}: bad row {t} {l}: {toks[:4]}"
                tr[t, l] = list(map(int, toks[1:]))
    assert nl == lmax - lmin, f"{path}: {nl} layers, expected {lmax - lmin}"
    return tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--router-st", required=True, help="<pack>_nonexpert.safetensors")
    ap.add_argument("--moe", help="the --dump-moe file, same stem: <T> 42 4096 f32 (exact-weight mode)")
    ap.add_argument("--ns", default="8,16,32")
    ap.add_argument("--lmin", type=int, default=3)
    ap.add_argument("--lmax", type=int, default=45)
    a = ap.parse_args()

    ns = [int(x) for x in a.ns.split(",")]
    tr = load_trace(a.trace, a.lmin, a.lmax)
    T = tr.shape[0]
    W, B = load_st(a.router_st, set(range(a.lmin, a.lmax)))
    if a.moe:
        nl = tr.shape[1]
        x = np.fromfile(a.moe, dtype=np.float32)
        Tm = x.size // (nl * 4096)
        x = x[: Tm * nl * 4096].reshape(Tm, nl, 4096)
        T = min(T, Tm)
    tr = tr[:T]
    mode = "weight" if a.moe else "count"
    print(f"# {a.trace} ({T} tokens) x {a.router_st}: {mode} share of routed mass in eb-top-N, per layer")
    print(f"# {'layer':>5} " + " ".join(f"eb-top{n}".rjust(9) for n in ns) + ("   (weight)" if a.moe else "   (count)"))
    agg = {n: [] for n in ns}
    for l in range(a.lmax - a.lmin):
        rl = l + a.lmin
        eb = B[rl] if rl in B else np.zeros(288)
        tops = {n: set(np.argsort(-eb)[:n].tolist()) for n in ns}
        row = []
        for n in ns:
            if a.moe:
                s = 1.0 / (1.0 + np.exp(-(x[:T, l] @ W[rl].T)))  # f32-class sigmoid
                cov = np.zeros(T)
                for t in range(T):
                    sel = tr[t, l]
                    sw = s[t, sel].sum()
                    cov[t] = s[t, np.intersect1d(sel, list(tops[n])).astype(int)].sum() / (sw + 1e-20)
                row.append(cov.mean())
            else:
                cov = np.array([len(set(tr[t, l].tolist()) & tops[n]) / 8 for t in range(T)])
                row.append(cov.mean())
            agg[n].append(row[-1])
        print(f"{rl:5d} " + " ".join(f"{v:9.4f}" for v in row))
    print(f"# {'mean':>5} " + " ".join(f"{np.mean(v):9.4f}" for v in agg.values()))
    for n in ns:
        print(f"# eb-top{n}: min layer {min(agg[n]):.4f} (layer {a.lmin + int(np.argmin(agg[n]))}), "
              f"share < 0.95 in {sum(1 for v in agg[n] if v < 0.95)} layers")


if __name__ == "__main__":
    main()
