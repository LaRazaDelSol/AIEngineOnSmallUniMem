"""S36: DeepSeek-V4.1-Flash-1017 EXL3 (turboderp/DeepSeek-V4.1-Flash-1017-exl3, any branch) straight onto the console by
HTTP range requests. Fork of tools/s17/fetch_pack_exl3.py, specialized to DS (L=40, E=384, w1/w2/w3); no shard staging.

Outputs in OUT_DIR:
  <prefix>.pack  routed experts, one 4 KiB-aligned slot per expert, slot = the expert's contiguous 12-tensor span
                 w1.{suh,svh,mul1,trellis} w2.{...} w3.{...}  (w1 = gate 5120->2304, w2 = down 2304->5120, w3 = up)
                 copied verbatim to base[l] + e * slot[l]
  <prefix>.txt   "layer K2 slot base span" per layer (K2 = 2K: 4 = K2, 5 = K2.5, 6 = K3)
  <prefix>.json  per-layer template (tensor, offset in span, bytes, shape, dtype)
  <prefix>_nonexpert.safetensors  every other tensor of the branch (trunk, shared, router, head, embed, DSpark, vision)
                 except the Engram tables (ngram_embedding.safetensors is a plain file: fetch it whole)
Resumable (<prefix>.done). Integrity: TLS + exact Content-Range per request.

  python3 fetch_pack_ds.py BRANCH OUT_DIR PREFIX [--workers 8] [--chunk-mb 64]
  e.g. python3 fetch_pack_ds.py 2.68bpw ~/ps5lm/ds ds268
"""
import json, os, re, struct, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BRANCH, OUT, PREFIX = sys.argv[1], sys.argv[2], sys.argv[3]
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
CHUNK = (int(sys.argv[sys.argv.index("--chunk-mb") + 1]) if "--chunk-mb" in sys.argv else 64) << 20
REPO = "https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/resolve/" + BRANCH + "/"
L, E, PAGE = 40, 384, 4096
RX = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.(trellis|suh|svh|mul1)$")
ORDER = [(p, t) for p in ("w1", "w2", "w3") for t in ("suh", "svh", "mul1", "trellis")]
UA = {"User-Agent": "ps5lm-research"}


def get(url, a=None, b=None, tries=8):
    """range GET; HTTP 429 (HF rate limit) waits Retry-After (or 30 s) and does not count as a failed try"""
    import urllib.error
    i = 0
    while True:
        try:
            h = dict(UA)
            if a is not None:
                h["Range"] = f"bytes={a}-{b - 1}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=300) as r:
                d = r.read()
            if a is not None:
                assert len(d) == b - a, (len(d), b - a)
            return d
        except urllib.error.HTTPError as ex:
            if ex.code == 429:
                time.sleep(float(ex.headers.get("Retry-After") or 30))
                continue
            i += 1
            if i >= tries:
                raise
            time.sleep(2 + 3 * i)
        except Exception:  # noqa: BLE001 - network: retry with backoff
            i += 1
            if i >= tries:
                raise
            time.sleep(2 + 3 * i)


os.makedirs(OUT, exist_ok=True)
idx = json.loads(get(REPO + "model.safetensors.index.json"))["weight_map"]
shards = sorted(set(idx.values()))
heads = {}
for s in shards:
    n = struct.unpack("<Q", get(REPO + s, 0, 8))[0]
    heads[s] = (8 + n, json.loads(get(REPO + s, 8, 8 + n)))
print(f"{BRANCH}: {len(shards)} shards", flush=True)

spans, tmpl_of, other = {}, {}, []
for s, (base0, h) in heads.items():
    per = {}
    for k, v in h.items():
        if k == "__metadata__":
            continue
        m = RX.match(k)
        a, b = base0 + v["data_offsets"][0], base0 + v["data_offsets"][1]
        if m and int(m.group(1)) < L:
            per.setdefault((int(m.group(1)), int(m.group(2))), []).append((a, b, m.group(3), m.group(4), v["shape"], v["dtype"]))
        else:
            other.append((k, s, a, b, v["shape"], v["dtype"]))
    for key, ts in per.items():
        ts.sort()
        assert len(ts) == 12, key
        st, en = ts[0][0], ts[-1][1]
        assert sum(b - a for a, b, *_ in ts) == en - st, f"{key}: span has foreign bytes"
        assert [(p, t) for _, _, p, t, _, _ in ts] == ORDER, f"{key}: unexpected tensor order"
        tmpl = [(p, t, a - st, b - a, shape, dt) for a, b, p, t, shape, dt in ts]
        assert tmpl_of.setdefault(en - st, tmpl) == tmpl, f"{key}: layout differs"
        spans[key] = (s, st, en - st)
assert len(spans) == L * E, f"found {len(spans)} experts"

span_len = []
for l in range(L):
    lens = {spans[(l, e)][2] for e in range(E)}
    assert len(lens) == 1, f"layer {l}: mixed expert sizes {lens}"
    span_len.append(lens.pop())
slot = [((n + PAGE - 1) // PAGE) * PAGE for n in span_len]
base, acc = [], 0
for l in range(L):
    base.append(acc)
    acc += slot[l] * E
total = acc
# w1 trellis [5120/16, 2304/16, 16K] int16 -> K = last dim / 16
K2 = [int(round(2 * next(x for x in tmpl_of[n] if x[0] == "w1" and x[1] == "trellis")[4][2] / 16)) for n in span_len]
print(f"pack {total / 1e9:.2f} GB; K per layer: " + ",".join(f"{k / 2:g}" for k in K2), flush=True)
with open(os.path.join(OUT, PREFIX + ".txt"), "w") as f:
    for l in range(L):
        f.write(f"{l} {K2[l]} {slot[l]} {base[l]} {span_len[l]}\n")
with open(os.path.join(OUT, PREFIX + ".json"), "w") as f:
    json.dump({"branch": BRANCH, "L": L, "E": E, "slot": slot, "base": base, "span": span_len, "K2": K2,
               "template": {str(n): tmpl_of[n] for n in tmpl_of}}, f)

# fetch plan: per shard, runs of adjacent experts cut into ~CHUNK ranges
jobs = []
for s in shards:
    ex = sorted((st, n, key) for key, (sh, st, n) in spans.items() if sh == s)
    cur, cur_a, cur_b = [], None, None
    for st, n, key in ex:
        if cur and (st != cur_b or cur_b + n - cur_a > CHUNK):
            jobs.append((s, cur_a, cur_b, cur))
            cur = []
        if not cur:
            cur_a = st
        cur.append((key, st, n))
        cur_b = st + n
    if cur:
        jobs.append((s, cur_a, cur_b, cur))
print(f"{len(jobs)} range requests, {sum(b - a for _, a, b, _ in jobs) / 1e9:.2f} GB experts; "
      f"{len(other)} other tensors, {sum(b - a for _, _, a, b, _, _ in other) / 1e9:.2f} GB", flush=True)

pack_path = os.path.join(OUT, PREFIX + ".pack")
fd = os.open(pack_path, os.O_RDWR | os.O_CREAT, 0o644)
if os.fstat(fd).st_size < total:
    os.ftruncate(fd, total)  # sparse until written
done_path = os.path.join(OUT, PREFIX + ".done")
done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
lock = threading.Lock()
stats = {"bytes": 0, "jobs": 0}
t0 = time.time()


def run(job):
    s, a, b, items = job
    tag = f"{s}:{a}"
    if tag in done:
        return
    d = get(REPO + s, a, b)
    for key, st, n in items:
        buf = d[st - a:st - a + n]
        l, e = key
        os.pwrite(fd, buf + b"\0" * (slot[l] - n), base[l] + e * slot[l])
    with lock:
        with open(done_path, "a") as f:
            f.write(tag + "\n")
        stats["bytes"] += b - a
        stats["jobs"] += 1
        if stats["jobs"] % 25 == 0:
            dt = time.time() - t0
            print(f"  {stats['jobs']}/{len(jobs)} jobs, {stats['bytes'] / 1e9:.1f} GB, {stats['bytes'] / dt / 1e6:.0f} MB/s",
                  flush=True)


# non-expert tensors: one safetensors file, its coalesced ranges fetched in parallel with the experts (pwrite at the
# precomputed offset); renamed from .part when all its ranges landed
ne_path = os.path.join(OUT, PREFIX + "_nonexpert.safetensors")
ne_jobs = []
if not os.path.exists(ne_path):
    other.sort(key=lambda x: (x[1], x[2]))
    hdr, off = {}, 0
    for k, s, a, b, shape, dt in other:
        hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + b - a]}
        off += b - a
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    data0 = 8 + len(hb)
    tmp = ne_path + ".part"
    nfd = os.open(tmp, os.O_RDWR | os.O_CREAT, 0o644)
    os.pwrite(nfd, struct.pack("<Q", len(hb)) + hb, 0)
    i, off = 0, 0
    while i < len(other):
        s, a = other[i][1], other[i][2]
        j = i + 1
        while j < len(other) and other[j][1] == s and other[j][2] == other[j - 1][3] and other[j][3] - a < CHUNK:
            j += 1
        b = other[j - 1][3]
        ne_jobs.append((s, a, b, data0 + off))
        off += b - a
        i = j
    ne_done = set(open(tmp + ".done").read().split()) if os.path.exists(tmp + ".done") else set()


def run_ne(job):
    s, a, b, dst = job
    tag = f"{s}:{a}"
    if tag in ne_done:
        return
    os.pwrite(nfd, get(REPO + s, a, b), dst)
    with lock:
        with open(tmp + ".done", "a") as f:
            f.write(tag + "\n")


with ThreadPoolExecutor(WORKERS) as ex:
    list(ex.map(run_ne, ne_jobs))
    if ne_jobs:
        os.fsync(nfd)
        os.close(nfd)
        os.rename(tmp, ne_path)
        print(f"non-expert file written ({len(ne_jobs)} ranges)", flush=True)
    list(ex.map(run, jobs))
os.fsync(fd)

print(f"done: {(time.time() - t0) / 60:.1f} min", flush=True)
