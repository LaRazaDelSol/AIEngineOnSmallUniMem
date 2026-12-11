"""S36: the small DS tensors whose 2.68bpw versions are lossy conversions, fetched byte-exact from DeepSeek's release
(revision 1bae0e10) by HTTP range requests into one safetensors file. The engine prefers these over the 2.68 ones.

  router      layers.N.ffn.gate.weight (bf16), .bias (f32)          2.68 stores fp16 weight + fp16 bias (bias rounding
                                                                      changes expert selection: Mia's EAQ card)
  compressor  layers.N.attn.compressor.wkv/.wgate (bf16)            2.68: EXL3 6-bit
  indexer     layers.N.attn.indexer.wk, .weights_proj (bf16)        2.68: fp16
  engram      layers.{1,14}.engram.wkv.weight/.scale (FP8 + E8M0)   2.68: fp16
              layers.{1,14}.engram.q_weight/.k_weight
  mHC/sink    layers.N.hc_*  (f32), attn.attn_sink (f32)            kept exact either way; taken from the source

  python3 fetch_src_exact.py OUT.safetensors [--workers 8]
"""
import json, os, re, struct, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

OUT = sys.argv[1]
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
REPO = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/1bae0e1088993b9b82de08f59de5be5a34e42170/"
UA = {"User-Agent": "ps5lm-research"}
KEEP = re.compile(r"layers\.\d+\.(ffn\.gate\.(weight|bias)|attn\.compressor\.(wkv|wgate)\.weight|"
                  r"attn\.indexer\.(wk|weights_proj)\.weight|engram\.(wkv\.(weight|scale)|q_weight|k_weight)|"
                  r"hc_(attn|ffn)_(fn|base|scale)|attn\.attn_sink)$")


def get(url, a=None, b=None, tries=8):
    import time
    for i in range(tries):
        try:
            h = dict(UA)
            if a is not None:
                h["Range"] = f"bytes={a}-{b - 1}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=180) as r:
                d = r.read()
            if a is not None:
                assert len(d) == b - a, (len(d), b - a)
            return d
        except Exception as ex:  # noqa: BLE001
            if i == tries - 1:
                raise
            print(f"  retry {i + 1}: {ex}", flush=True)
            time.sleep(2 + 3 * i)


idx = json.loads(get(REPO + "model.safetensors.index.json"))["weight_map"]
want = sorted(k for k in idx if KEEP.match(k))
shards = sorted({idx[k] for k in want})


def head(s):
    n = struct.unpack("<Q", get(REPO + s, 0, 8))[0]
    return s, 8 + n, json.loads(get(REPO + s, 8, 8 + n))


heads = {s: (b, h) for s, b, h in ThreadPoolExecutor(WORKERS).map(head, shards)}
items = []
for k in want:
    b0, h = heads[idx[k]]
    v = h[k]
    items.append((k, idx[k], b0 + v["data_offsets"][0], b0 + v["data_offsets"][1], v["dtype"], v["shape"]))
hdr, off = {}, 0
for k, s, a, b, dt, shape in items:
    hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + b - a]}
    off += b - a
hb = json.dumps(hdr, separators=(",", ":")).encode()
hb += b" " * ((-len(hb)) % 8)
data0 = 8 + len(hb)
fd = os.open(OUT + ".part", os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
os.pwrite(fd, struct.pack("<Q", len(hb)) + hb, 0)
dst = {}
o = 0
for k, s, a, b, *_ in items:
    dst[k] = data0 + o
    o += b - a


def run(it):
    k, s, a, b, *_ = it
    os.pwrite(fd, get(REPO + s, a, b), dst[k])


list(ThreadPoolExecutor(WORKERS).map(run, items))
os.fsync(fd)
os.close(fd)
os.rename(OUT + ".part", OUT)
print(f"{len(items)} tensors, {off / 1e6:.1f} MB -> {OUT}", flush=True)
