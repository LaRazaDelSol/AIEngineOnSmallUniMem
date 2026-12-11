"""S37 T6b: cycle-aware eviction on a DS decode routing trace (v2).

Every token visits layers 0..39 in order, so an expert of layer l' is next usable d = steps until layer l' comes round
again (1 = the next layer, 40 = the layer just run). LFU ranks only by decayed frequency p; the expected hits per slot-step
of keeping an expert is ~ p / d. Key = log(p) - beta * log(d), evict the minimum (scan of the class, as the engine can:
~500 slots x ~130 misses/token is microseconds). beta = 0 reproduces LFU (with current-layer pins).

  python cache_sim_cyc.py trace2.bin [--slots0 363 --slots1 138]
"""
import math, struct, sys
import numpy as np

path = sys.argv[1]
arg = lambda k, d, f=int: f(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
S = {0: arg("--slots0", 363), 1: arg("--slots1", 138)}
K3 = set(range(0, 6)) | set(range(35, 40))
L, E = 40, 384
CLS = np.array([1 if l in K3 else 0 for l in range(L)])

data = open(path, "rb").read()
rec = np.dtype([("l", "<u2"), ("n", "u1"), ("e", "<u2", 6), ("w", "<f4", 6), ("c", [("e", "<u2"), ("v", "<f4")], 16)])
a = np.frombuffer(data, rec)
assert (a["n"] == 6).all()
T = len(a) // L
assert (a["l"].reshape(T, L) == np.arange(L)).all()
SEL = a["e"].reshape(T, L, 6).astype(np.int64)
CAND = a["c"]["e"].reshape(T, L, 16).astype(np.int64)
draws = T * L * 6
print(f"{T} tokens, {draws} draws, slots {S[0]}+{S[1]}")


def reuse_table(t0, t1):
    num = np.zeros((L, 16)); den = np.zeros((L, 16))
    for t in range(t0, t1 - 1):
        nx = SEL[t + 1]
        hit = (CAND[t][:, :, None] == nx[:, None, :]).any(-1)
        num += hit; den += 1
    return num / np.maximum(den, 1)


def sim(t0, t1, h, beta, tab=None, gamma=1.0, nr=16, dmode="cyc"):
    """miss count over tokens [t0, t1). tab: per-(layer, rank) credit (None = LFU: selected +1)."""
    lam = math.log(2) / h
    ks = np.full((L, E), -np.inf)          # time-invariant log key
    res = {c: np.full(S[c], -1, np.int64) for c in (0, 1)}   # slot -> l*E+e
    used = {0: 0, 1: 0}
    where = np.full(L * E, -1, np.int64)
    W = None if tab is None else np.where(np.arange(16)[None, :] < nr, tab ** gamma, 0.0)
    miss = 0
    for t in range(t0, t1):
        lt = lam * t
        for l in range(L):
            c = CLS[l]
            # credit this token's routing at layer l (same as the engine bumping on lookup)
            if W is None:
                idx = SEL[t, l]; w = np.ones(6)
            else:
                idx = CAND[t, l]; w = W[l]
            old = ks[l, idx]
            cur = np.where(np.isfinite(old), np.exp(np.clip(old - lt, -700, 50)), 0.0)
            ks[l, idx] = np.log(cur + w + 1e-300) + lt
            pinned = set((l * E + SEL[t, l]).tolist())      # engine: used this token by layer l or l-1 = never a victim
            if l > 0:
                pinned |= set(((l - 1) * E + SEL[t, l - 1]).tolist())
            for e in SEL[t, l]:
                k = l * E + e
                if where[k] >= 0:
                    continue
                miss += 1
                r = res[c]
                if used[c] < S[c]:
                    s = used[c]; used[c] += 1
                else:
                    rl = r // E; re = r % E
                    key = ks[rl, re] - lt
                    if beta:
                        if dmode == "cyc":
                            d = (rl - l - 1) % L + 1          # steps until layer rl comes round (40 = this layer)
                        else:
                            d = np.where(rl > l, rl - l, L + rl - l)
                        key = key - beta * np.log(d)
                    pm = np.isin(r, list(pinned))
                    key = np.where(pm, np.inf, key)
                    s = int(np.argmin(key))
                    where[r[s]] = -1
                r[s] = k; where[k] = s
    return miss


half = T // 2
n2 = (T - half) * L * 6
if "--grid" in sys.argv:   # one config per process: --grid h beta [table gamma]
    j = sys.argv.index("--grid")
    h, beta = float(sys.argv[j + 1]), float(sys.argv[j + 2])
    tab = reuse_table(0, half) if "--table" in sys.argv else None
    g = arg("--gamma", 1.0, float)
    m = sim(half, T, h, beta, tab, g)
    print(f"h={h:<4} beta={beta:<5} table={int(tab is not None)} g={g}  held-out miss {m / n2:.4f}", flush=True)
    sys.exit(0)
tmax = T
half = T // 2
n2 = (T - half) * L * 6
print(f"held-out second half: {n2} draws")
print(f"LFU h=8 (pins)                 miss {sim(half, T, 8, 0) / n2:.4f}", flush=True)
# warm start: run whole trace but count second half only = more faithful; keep it simple: cold start on each half
for beta in (0.5, 1.0, 1.5, 2.0, 3.0):
    for h in (4, 8, 16):
        print(f"cyc beta={beta} h={h:<3}            miss {sim(half, T, h, beta) / n2:.4f}", flush=True)
P = reuse_table(0, half)
for beta in (1.0, 2.0):
    for h in (2, 4, 8):
        for g in (0.5, 1.0):
            print(f"cyc beta={beta} h={h} table g={g}    miss {sim(half, T, h, beta, P, g) / n2:.4f}", flush=True)
