"""S36 T6: offline expert-cache simulation on a DS decode routing trace (ds_decode --trace).

  python cache_sim.py trace.bin [--v2] [--slots0 363 --slots1 138] [--quick]
Trace records: u16 layer, u8 n, u16 expert[n], f32 weight[n] (+ v2: 16 x (u16 expert, f32 router score)).
Two size classes as the engine's slab: class 1 = the K=3 layers (0-5, 35-39), class 0 = the K=2.5 layers.
Miss rate = misses / routed draws. All LFU-family policies use the engine's SlotCache arithmetic (slot_cache.hpp):
time-invariant key log(sum_j w_j e^{lam t_j}), history kept after eviction, lazy min-heap eviction (O(log n), the old
min()-scan version took 10-30 min).

Policies:
  LRU, LFU h (engine), Belady (ceiling, always admits), Belady+bypass (true OPT ceiling),
  soft credit (v2): unselected router candidates add alpha * f(score/rank) to their LFU count = SlotCache::shadow_use,
  admission (TinyLFU-style): a miss whose score is below the victim's is read into one of B bypass slots per class
  instead of displacing the victim (pool capacity S - B).
"""
import heapq, math, struct, sys
from collections import OrderedDict

path = sys.argv[1]
arg = lambda k, d, f=int: f(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
S = {0: arg("--slots0", 363), 1: arg("--slots1", 138)}
K3 = set(range(0, 6)) | set(range(35, 40))
CLS = [1 if l in K3 else 0 for l in range(64)]
V2 = "--v2" in sys.argv

data = open(path, "rb").read()
o, recs = 0, []          # (token, layer, [experts], [(cand, score)])
tok, last_l = 0, -1
while o < len(data):
    l, n = struct.unpack_from("<HB", data, o); o += 3
    es = list(struct.unpack_from(f"<{n}H", data, o)); o += 2 * n
    o += 4 * n
    cands = []
    if V2:
        for _ in range(16):
            e, v = struct.unpack_from("<Hf", data, o); o += 6
            cands.append((e, v))
    if l <= last_l:
        tok += 1
    last_l = l
    recs.append((tok, l, es, cands))
draws = sum(len(r[2]) for r in recs)
print(f"{len(recs)} (token, layer) records, {tok + 1} tokens, {draws} routed draws, slots {S[0]}+{S[1]}")


def lru(seq):
    caches = {0: OrderedDict(), 1: OrderedDict()}
    miss = 0
    for t, l, es, _ in seq:
        c = caches[CLS[l]]
        for e in es:
            k = (l, e)
            if k in c:
                c.move_to_end(k)
            else:
                miss += 1
                c[k] = 1
                if len(c) > S[CLS[l]]:
                    c.popitem(last=False)
    return miss


def lfu_family(seq, h, credit=None, alpha=0.0, bypass=0, sel_w=1.0):
    """credit: None | 'score' | 'rank' | 'prob' - weight given to UNSELECTED top-16 candidates (x alpha).
    bypass: B scratch slots per class for TinyLFU admission (0 = always admit, engine today)."""
    lam = math.log(2) / h
    key = {}                               # (l,e) -> log(sum w e^{lam t})
    slot = {0: {}, 1: {}}                  # resident (l,e) -> heap key at insert/update
    heap = {0: [], 1: []}
    cap = {c: S[c] - bypass for c in (0, 1)}
    miss = 0

    def add(k, w, t):
        old = key.get(k)
        lt = lam * t
        if old is None:
            key[k] = math.log(w) + lt
        else:
            d = old - lt  # log of current decayed count
            key[k] = (math.log(math.exp(d) + w) if d > -700 else math.log(w)) + lt

    for t, l, es, cands in seq:
        c = CLS[l]
        sl, hp = slot[c], heap[c]
        if credit == "table":  # every top-16 candidate (selected or not) adds alpha[l][rank] (rank-calibrated reuse)
            for r, (e, v) in enumerate(cands):
                w = alpha[l][r]
                if w <= 0:
                    continue
                k = (l, e)
                add(k, w, t)
                if k in sl:
                    sl[k] = key[k]; heapq.heappush(hp, (key[k], k))
            sel_w = 0.0
        elif credit and alpha > 0:
            sel = es
            if credit == "prob":
                z = sum(v for _, v in cands) or 1.0
            for r, (e, v) in enumerate(cands):
                if e in sel:
                    continue
                if credit == "score": w = max(v, 1e-6)
                elif credit == "rank": w = 1.0 / (1 + r)
                else: w = max(v, 1e-9) / z
                k = (l, e)
                add(k, alpha * w, t)
                if k in sl:
                    sl[k] = key[k]; heapq.heappush(hp, (key[k], k))
        for e in es:
            k = (l, e)
            if sel_w > 0:
                add(k, sel_w, t)
            elif k not in key:
                add(k, 1e-3, t)
            if k in sl:
                sl[k] = key[k]; heapq.heappush(hp, (key[k], k))
                continue
            miss += 1
            if len(sl) < cap[c]:
                sl[k] = key[k]; heapq.heappush(hp, (key[k], k))
                continue
            while True:  # lazy min
                kv, v = hp[0]
                if sl.get(v) != kv:
                    heapq.heappop(hp); continue
                break
            if bypass and key[k] <= kv:
                continue  # read into a bypass slot, victim stays
            heapq.heappop(hp)
            del sl[v]
            sl[k] = key[k]; heapq.heappush(hp, (key[k], k))
        if len(hp) > 8 * cap[c] + 1024:
            hp[:] = [(kv, v) for v, kv in sl.items()]; heapq.heapify(hp)
    return miss


def belady(seq, bypass=False):
    acc = [(CLS[l], (l, e)) for t, l, es, _ in seq for e in es]
    nxt, last = [0] * len(acc), {}
    for i in range(len(acc) - 1, -1, -1):
        k = acc[i][1]
        nxt[i] = last.get(k, 1 << 60)
        last[k] = i
    miss = 0
    for c0 in (0, 1):
        cache, heap = {}, []
        for i, (c, k) in enumerate(acc):
            if c != c0:
                continue
            if k in cache:
                cache[k] = nxt[i]
                heapq.heappush(heap, (-nxt[i], k))
                continue
            miss += 1
            if len(cache) >= S[c0]:
                while True:
                    nu, v = heap[0]
                    if cache.get(v) != -nu:
                        heapq.heappop(heap); continue
                    break
                if bypass and nxt[i] >= -nu:
                    continue
                heapq.heappop(heap)
                del cache[v]
            cache[k] = nxt[i]
            heapq.heappush(heap, (-nxt[i], k))
    return miss


def rep(name, m):
    print(f"{name:<40} miss {m / draws:.4f}", flush=True)


if "--table" not in sys.argv:
    rep("LRU", lru(recs))
    rep("Belady (always admit)", belady(recs))
    rep("Belady + bypass (OPT)", belady(recs, True))
    for h in (4, 6, 8, 12, 16):
        rep(f"LFU h={h}", lfu_family(recs, h))
    for b in (6, 12, 24):
        for h in (8, 16, 36):
            rep(f"LFU h={h} + admission B={b}", lfu_family(recs, h, bypass=b))
def reuse_table(seq, per_layer):
    """P(selected at t+1 | candidate rank r at t), per layer or pooled, from seq"""
    nxt = {}
    for t, l, es, cands in seq:
        nxt[(t, l)] = set(es)
    num = [[0.0] * 16 for _ in range(64)]; den = [[0.0] * 16 for _ in range(64)]
    for t, l, es, cands in seq:
        ns = nxt.get((t + 1, l))
        if ns is None:
            continue
        ll = l if per_layer else 0
        for r, (e, v) in enumerate(cands):
            den[ll][r] += 1; num[ll][r] += e in ns
    p = [[num[l][r] / den[l][r] if den[l][r] else 0.0 for r in range(16)] for l in range(64)]
    return p if per_layer else [p[0]] * 64


if V2 and "--table" in sys.argv:
    tmax = recs[-1][0]
    train = [r for r in recs if r[0] <= tmax // 2]
    test = [r for r in recs if r[0] > tmax // 2]
    dt = sum(len(r[2]) for r in test)
    print(f"--- rank-calibrated credit: table learned on tokens <= {tmax // 2}, miss on the second half ({dt} draws)")
    print(f"{'LFU h=8 (second half)':<40} miss {lfu_family(test, 8) / dt:.4f}")
    print(f"{'Belady (second half)':<40} miss {belady(test) / dt:.4f}")
    for per_layer in (False, True):
        P = reuse_table(train, per_layer)
        for gamma in (0.5, 1.0, 2.0):
            for nr in (6, 8, 16):
                for h in (4, 8, 16):
                    tab = [[(P[l][r] ** gamma if r < nr else 0.0) for r in range(16)] for l in range(64)]
                    print(f"table pl={int(per_layer)} g={gamma} ranks<{nr} h={h:<3} miss {lfu_family(test, h, 'table', tab) / dt:.4f}", flush=True)
    sys.exit(0)

if V2:
    for credit in ("score", "rank", "prob"):
        for alpha in (0.05, 0.15, 0.4, 1.0):
            for h in (8, 16):
                rep(f"soft-{credit} a={alpha} h={h}", lfu_family(recs, h, credit, alpha))
