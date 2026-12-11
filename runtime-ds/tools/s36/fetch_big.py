"""S36: one large HF file into a sparse local file by parallel range requests (resumable, <out>.done), plus an optional
priority pass that fills only the Engram rows a token sequence hashes to (so a teacher-forced check can run before the
189 GiB table has landed).

  python3 fetch_big.py URL OUT [--workers 12] [--chunk-mb 64]                      whole file
  python3 fetch_big.py URL OUT --engram-ids ids.txt --tables ds_engram_tables.bin   only the rows of those ids
"""
import json, os, struct, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL, OUT = sys.argv[1], sys.argv[2]
arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
WORKERS, CHUNK = int(arg("--workers", 12)), int(arg("--chunk-mb", 64)) << 20
UA = {"User-Agent": "ps5lm-research"}


def get(a, b, tries=8):
    for i in range(tries):
        try:
            h = dict(UA, Range=f"bytes={a}-{b - 1}")
            with urllib.request.urlopen(urllib.request.Request(URL, headers=h), timeout=300) as r:
                d = r.read()
                cr = r.headers.get("Content-Range", "")
            assert len(d) == b - a and cr.startswith(f"bytes {a}-{b - 1}/"), (len(d), cr)
            return d, int(cr.split("/")[-1])
        except Exception as ex:  # noqa: BLE001
            if i == tries - 1:
                raise
            print(f"  retry {i + 1} [{a},{b}): {ex}", flush=True)
            time.sleep(2 + 3 * i)


_, total = get(0, 8)
fd = os.open(OUT, os.O_RDWR | os.O_CREAT, 0o644)
if os.fstat(fd).st_size < total:
    os.ftruncate(fd, total)
hn = struct.unpack("<Q", get(0, 8)[0])[0]
hdr_bytes = get(0, 8 + hn)[0]
os.pwrite(fd, hdr_bytes, 0)
hdr = json.loads(hdr_bytes[8:])
lock = threading.Lock()

if "--engram-ids" in sys.argv:
    tb = open(arg("--tables"), "rb").read()
    V = struct.unpack_from("<I", tb, 4)[0]
    pad = struct.unpack_from("<i", tb, 20)[0]
    o = 24
    tmap = struct.unpack_from(f"<{V}i", tb, o); o += 4 * V
    mult = struct.unpack_from("<8q", tb, o); o += 64
    primes = struct.unpack_from("<48q", tb, o); o += 384
    offs = struct.unpack_from("<48q", tb, o)
    ids = [int(x) for x in open(arg("--engram-ids")).read().split(",") if x.strip()]
    c = [tmap[t] for t in ids]
    jobs = []
    for li, layer in enumerate((1, 14)):
        rows = set()
        for p in range(len(c)):
            t = [pad if p - s < 0 else c[p - s] for s in range(4)]
            roll = t[0] * mult[li * 4]
            col = 0
            for i in range(1, 4):
                roll ^= t[i] * mult[li * 4 + i]
                for hh in range(8):
                    # int64 wrap like torch (products stay < 2^63 by construction of the multipliers)
                    rows.add(roll % primes[li * 24 + (i - 1) * 8 + hh] + offs[li * 24 + col])
                    col += 1
        for name, rb in ((f"layers.{layer}.engram.embed.weight", 256), (f"layers.{layer}.engram.embed.scale", 8)):
            base = 8 + hn + hdr[name]["data_offsets"][0]
            jobs += [(base + r * rb, base + r * rb + rb) for r in sorted(rows)]
    def run(j):
        d, _ = get(*j)
        os.pwrite(fd, d, j[0])
    list(ThreadPoolExecutor(WORKERS).map(run, jobs))
    print(f"filled {len(jobs) // 2} engram rows", flush=True)
    sys.exit(0)

done_p = OUT + ".done"
done = set(open(done_p).read().split()) if os.path.exists(done_p) else set()
jobs = [(a, min(a + CHUNK, total)) for a in range(0, total, CHUNK)]
st = {"n": 0, "b": 0}
t0 = time.time()


def run(j):
    if str(j[0]) in done:
        return
    d, _ = get(*j)
    os.pwrite(fd, d, j[0])
    with lock:
        with open(done_p, "a") as f:
            f.write(f"{j[0]}\n")
        st["n"] += 1
        st["b"] += len(d)
        if st["n"] % 50 == 0:
            print(f"  {st['n']}/{len(jobs)} chunks, {st['b'] / 1e9:.1f} GB, {st['b'] / (time.time() - t0) / 1e6:.0f} MB/s", flush=True)


list(ThreadPoolExecutor(WORKERS).map(run, jobs))
os.fsync(fd)
print(f"complete: {total / 1e9:.2f} GB in {(time.time() - t0) / 60:.1f} min", flush=True)
