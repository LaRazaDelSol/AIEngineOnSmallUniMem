"""GLM-5.3-Flash: a second expert pack with the K3 layers replaced by their K2 (2.05 bpw) versions = fewer SSD bytes per
miss and more experts per pool GB (generation is SSD-bandwidth bound: docs/GLM53-MTP-V2-DESIGN.md section 3a).

The served pack (yamz) = turboderp's 2.05 bpw EXL3 pack with the expert layers 29..44 taken from the 3.05 bpw pack. This
tool builds <NEW> = every layer of the local <SRC_PREFIX>.pack whose K matches the target, plus the expert layers listed
in --layers fetched by HTTP range requests from turboderp/GLM-5.3-Flash-exl3 branch --branch (default 2.05bpw). Same
slot format as pack_glm.py (one 4 KiB-aligned slot per expert = the expert's 12-tensor span, verbatim); the fetched
layers' span layout is asserted identical to the local K2 layers' template, so the engine's shader offsets hold.
<NEW>_nonexpert.safetensors = a symlink to the source pack's (the trunk is the same 2.05 bpw base).

  python3 pack_glm_u2.py DIR SRC_PREFIX NEW_PREFIX [--layers 29-44] [--branch 2.05bpw] [--workers 6] [--chunk-mb 64]
  e.g. python3 pack_glm_u2.py ~/ps5lm/glm glm205 glm205u2
Resumable (<NEW>.done: "L<l>" for copied layers, "<shard>:<offset>" for fetched ranges).
"""
import json, os, re, struct, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

DIR, SRC, NEW = sys.argv[1], sys.argv[2], sys.argv[3]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
lo, hi = map(int, arg("--layers", "29-44").split("-"))
ALT = set(range(lo, hi + 1))
BRANCH = arg("--branch", "2.05bpw")
WORKERS = int(arg("--workers", "6"))
CHUNK = int(arg("--chunk-mb", "64")) << 20
REPO = "https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/resolve/" + BRANCH + "/"
E, PAGE = 288, 4096
RX = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(down|gate|up)_proj\.(trellis|suh|svh|mul1)$")
UA = {"User-Agent": "ps5lm-research"}


def get(url, a=None, b=None, tries=8):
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


# the source pack geometry + templates
src = json.load(open(os.path.join(DIR, SRC + ".json")))
LAYERS = [int(l) for l in src["layers"]]
s_slot = {int(k): v for k, v in src["slot"].items()}
s_base = {int(k): v for k, v in src["base"].items()}
s_span = {int(k): v for k, v in src["span"].items()}
s_K2 = {int(k): v for k, v in src["K2"].items()}
k2_layers = [l for l in LAYERS if s_K2[l] == 4 and l not in ALT]
assert k2_layers, "no local K2 layer to take the template from"
K2_SPAN = s_span[k2_layers[0]]
K2_TMPL = src["template"][str(K2_SPAN)]

# the branch: headers of the shards that hold the ALT layers' experts
idx = json.loads(get(REPO + "model.safetensors.index.json"))["weight_map"]
need = sorted({s for k, s in idx.items() if (m := RX.match(k)) and int(m.group(1)) in ALT})
spans, per = {}, {}
for s in need:
    n = struct.unpack("<Q", get(REPO + s, 0, 8))[0]
    h = json.loads(get(REPO + s, 8, 8 + n))
    for k, v in h.items():
        m = RX.match(k) if k != "__metadata__" else None
        if not m or int(m.group(1)) not in ALT:
            continue
        a, b = 8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1]
        per.setdefault((int(m.group(1)), int(m.group(2))), []).append((a, b, m.group(3), m.group(4), v["shape"], v["dtype"], s))
for key, ts in per.items():
    ts.sort()
    assert len(ts) == 12, (key, len(ts))
    st, en = ts[0][0], ts[-1][1]
    assert sum(b - a for a, b, *_ in ts) == en - st, f"{key}: span has foreign bytes"
    tmpl = [[p, t, a - st, b - a, shape, dt] for a, b, p, t, shape, dt, _ in ts]
    assert en - st == K2_SPAN and tmpl == K2_TMPL, f"{key}: {BRANCH} span {en - st} / layout differs from the local K2 template"
    spans[key] = (ts[0][6], st, en - st)
missing = [(l, e) for l in sorted(ALT) for e in range(E) if (l, e) not in spans]
assert not missing, f"{len(missing)} experts missing in {BRANCH}, first {missing[:3]}"
print(f"{BRANCH}: {len(need)} shards hold layers {lo}-{hi}; span {K2_SPAN} = the local K2 template", flush=True)

# new geometry
slot = {l: (((K2_SPAN + PAGE - 1) // PAGE) * PAGE if l in ALT else s_slot[l]) for l in LAYERS}
span = {l: (K2_SPAN if l in ALT else s_span[l]) for l in LAYERS}
K2 = {l: (4 if l in ALT else s_K2[l]) for l in LAYERS}
base, acc = {}, 0
for l in LAYERS:
    base[l] = acc
    acc += slot[l] * E
total = acc
print(f"new pack {total / 1e9:.2f} GB (source {sum(s_slot[l] * E for l in LAYERS) / 1e9:.2f})", flush=True)
with open(os.path.join(DIR, NEW + ".txt"), "w") as f:
    for l in LAYERS:
        f.write(f"{l} {K2[l]} {slot[l]} {base[l]} {span[l]}\n")
tm = {str(n): src["template"][str(n)] for n in set(span.values())}
with open(os.path.join(DIR, NEW + ".json"), "w") as f:
    json.dump({"src": f"{SRC} + turboderp/GLM-5.3-Flash-exl3@{BRANCH} layers {lo}-{hi}", "layers": LAYERS, "E": E,
               "slot": slot, "base": base, "span": span, "K2": K2, "template": tm}, f)
ne = os.path.join(DIR, NEW + "_nonexpert.safetensors")
if not os.path.lexists(ne):
    os.symlink(SRC + "_nonexpert.safetensors", ne)

fd = os.open(os.path.join(DIR, NEW + ".pack"), os.O_RDWR | os.O_CREAT, 0o644)
if os.fstat(fd).st_size < total:
    os.ftruncate(fd, total)
done_path = os.path.join(DIR, NEW + ".done")
done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
lock = threading.Lock()


def mark(tag):
    with lock:
        with open(done_path, "a") as f:
            f.write(tag + "\n")


# 1. copy the kept layers from the local pack (whole layer = slot * E contiguous bytes, same slot size)
sfd = os.open(os.path.join(DIR, SRC + ".pack"), os.O_RDONLY)
t0 = time.time()
for l in LAYERS:
    if l in ALT or f"L{l}" in done:
        continue
    n, a, b = slot[l] * E, s_base[l], base[l]
    o = 0
    while o < n:
        o += os.copy_file_range(sfd, fd, n - o, a + o, b + o)
    os.fsync(fd)
    mark(f"L{l}")
    print(f"  copied layer {l} ({n / 1e9:.2f} GB, {time.time() - t0:.0f} s)", flush=True)

# 2. fetch the ALT layers: runs of adjacent experts per shard, ~CHUNK per request
jobs = []
for s in need:
    ex = sorted((st, n, key) for key, (sh, st, n) in spans.items() if sh == s)
    cur, ca, cb = [], None, None
    for st, n, key in ex:
        if cur and (st != cb or cb + n - ca > CHUNK):
            jobs.append((s, ca, cb, cur)); cur = []
        if not cur:
            ca = st
        cur.append((key, st, n)); cb = st + n
    if cur:
        jobs.append((s, ca, cb, cur))
todo = [j for j in jobs if f"{j[0]}:{j[1]}" not in done]
print(f"{len(jobs)} range requests ({len(todo)} left), {sum(b - a for _, a, b, _ in todo) / 1e9:.2f} GB", flush=True)
st_ = {"bytes": 0, "jobs": 0}
t1 = time.time()


def run(job):
    s, a, b, items = job
    d = get(REPO + s, a, b)
    for (l, e), st, n in items:
        os.pwrite(fd, d[st - a:st - a + n] + b"\0" * (slot[l] - n), base[l] + e * slot[l])
    mark(f"{s}:{a}")
    with lock:
        st_["bytes"] += b - a; st_["jobs"] += 1
        if st_["jobs"] % 20 == 0:
            print(f"  {st_['jobs']}/{len(todo)} jobs, {st_['bytes'] / 1e9:.1f} GB, {st_['bytes'] / (time.time() - t1) / 1e6:.0f} MB/s", flush=True)


with ThreadPoolExecutor(WORKERS) as ex:
    list(ex.map(run, todo))
os.fsync(fd)
os.close(fd)
open(os.path.join(DIR, NEW + ".ready"), "w").write(f"{time.ctime()}\n")
print(f"done: {(time.time() - t0) / 60:.1f} min", flush=True)
