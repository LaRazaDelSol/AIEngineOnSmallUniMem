"""S36: DeepSeek-V4.1-Flash-1017 reference forward, layer-major, from the release weights streamed over HTTP straight
into memory (nothing written to disk). Runs DeepSeek's own inference/model.py with tools/s36/ref/kernel.py standing in
for the tilelang kernels (same numerics: FP8/FP4 activation rounding, sparse_attn's online softmax).

  python ref_ds41.py --infer DS_INFERENCE_DIR --tokenizer tokenizer.json --ids ids.txt --out logits.npy [--workers 16]
ids.txt: comma-separated token ids (one teacher-forced sequence, prefill path start_pos=0).
Writes fp16 logits [S, 129280] (full vocab, for KL against the PS5 engine's dump) and prints top-1 per position.
"""
import argparse, json, os, struct, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--infer", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--ids", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--engram-rows", required=True)
a = ap.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # our kernel.py first
sys.path.insert(1, a.infer)
import numpy as np
import torch
import kernel as K
import model as M
from transformers import PreTrainedTokenizerFast

REPO = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/1bae0e1088993b9b82de08f59de5be5a34e42170/"
UA = {"User-Agent": "ps5lm-research"}
DT = {"F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu, "I8": torch.int8, "BF16": torch.bfloat16,
      "F32": torch.float32, "F16": torch.float16, "U8": torch.uint8}


def get(url, lo=None, hi=None, tries=8):
    """range GET; HTTP 429 (HF rate limit) waits Retry-After (or 30 s) and does not count as a failed try"""
    import urllib.error
    i = 0
    while True:
        try:
            h = dict(UA)
            if lo is not None:
                h["Range"] = f"bytes={lo}-{hi - 1}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=300) as r:
                d = r.read()
            if lo is not None:
                assert len(d) == hi - lo, (len(d), hi - lo)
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


widx = json.loads(get(REPO + "model.safetensors.index.json"))["weight_map"]
_heads, _hl = {}, threading.Lock()


def head(shard):
    with _hl:
        if shard in _heads:
            return _heads[shard]
    n = struct.unpack("<Q", get(REPO + shard, 0, 8))[0]
    h = (8 + n, json.loads(get(REPO + shard, 8, 8 + n)))
    with _hl:
        _heads[shard] = h
    return h


CH = 256 << 20


def span(shard, lo, hi):
    """bytes [lo, hi) of one shard, fetched in 256 MB ranges in parallel (few requests: HF rate-limits by count)"""
    out = bytearray(hi - lo)
    def run(o):
        e = min(o + CH, hi)
        out[o - lo:e - lo] = get(REPO + shard, o, e)
    list(ThreadPoolExecutor(a_workers).map(run, range(lo, hi, CH)))
    return out


def tensors(keys):
    """{key: tensor} for keys, one coalesced span per shard"""
    by = {}
    for k in keys:
        by.setdefault(widx[k], []).append(k)
    res = {}
    for s, ks in by.items():
        b0, h = head(s)
        lo = min(b0 + h[k]["data_offsets"][0] for k in ks)
        hi = max(b0 + h[k]["data_offsets"][1] for k in ks)
        buf = span(s, lo, hi)
        for k in ks:
            v = h[k]
            x0, x1 = b0 + v["data_offsets"][0] - lo, b0 + v["data_offsets"][1] - lo
            res[k] = torch.frombuffer(buf[x0:x1], dtype=DT[v["dtype"]]).reshape(v["shape"])
    return res


def tensor(key):
    return tensors([key])[key]


a_workers = a.workers
torch.set_default_dtype(torch.bfloat16)
dev = "cuda"
ids = [int(x) for x in open(a.ids).read().replace("\n", "").split(",") if x.strip()]
S = len(ids)
cfg = json.load(open(os.path.join(a.infer, "config.json")))
args = M.ModelArgs(**cfg)
args.max_batch_size, args.max_seq_len = 1, ((S + 255) // 256) * 256
M.world_size, M.rank, M.default_dtype = 1, 0, torch.float8_e4m3fn
tok = PreTrainedTokenizerFast(tokenizer_file=a.tokenizer)

# Engram: rows only for this sequence's hash ids (read on the console from the local table), searchsorted lookup
ENG = {}


class RowEmbed(torch.nn.Module):
    def __init__(self, num_embeddings, dim):
        super().__init__()
        self.layer = None

    def forward(self, indices):
        ids_sorted, vals = ENG[self.layer]
        pos = torch.searchsorted(ids_sorted, indices.flatten())
        return vals[pos].reshape(*indices.shape, -1)


M.ParallelEngramEmbedding = RowEmbed
layout = M.EngramLayout.from_args(args)
torch.set_default_device(dev)
hasher = M.NgramHashState(args, layout, tok)
x_ids = torch.tensor([ids], device=dev)
hashes = hasher(x_ids, 0)            # [1, S, 2, 24]

def load_engram_rows():
    """the console extracts these from its local table (engram_rows.py); wait for the file at first use"""
    while not os.path.exists(a.engram_rows):
        time.sleep(20)
    time.sleep(5)
    er = np.load(a.engram_rows)
    for li, l in enumerate(args.engram_layer_ids):
        u = torch.unique(hashes[0, :, li, :]).cpu()
        rid = torch.from_numpy(er[f"ids{l}"])
        assert torch.equal(rid, u), f"engram rows file does not match this sequence (layer {l})"
        w = torch.from_numpy(er[f"w{l}"]).view(torch.float8_e4m3fn).to(dev)
        sc = torch.from_numpy(er[f"s{l}"]).view(torch.float8_e8m0fnu).to(dev)
        vals = (w.float().unflatten(-1, (-1, 32)) * sc.float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        ENG[l] = (u.to(dev), vals)
    print(f"engram rows: {[len(ENG[l][0]) for l in ENG]}", flush=True)


emb = tensor("embed.weight").to(dev)
h = emb[x_ids].unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
del emb
pre_mix = M.make_identity_pre_mix(h, args.hc_mult)


def load_block(l):
    blk = M.Block(l, args, layout)
    pref = f"layers.{l}."
    keys = [k for k in widx if k.startswith(pref) and ".engram.embed." not in k]
    data = tensors(keys)
    params = dict(blk.named_parameters())
    for k, t in data.items():
        n = k[len(pref):]
        if n.endswith("wo_a.weight"):
            sc = data[k.replace("weight", "scale")]
            ob, ib = t.shape[0] // sc.shape[0], t.shape[1] // sc.shape[1]
            t = (t.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * sc[:, None, :, None].float()).flatten(2, 3).flatten(0, 1)
            params[n].data = t.to(torch.bfloat16).to(dev)
            continue
        if n.endswith("wo_a.scale"):
            continue
        p = params[n]
        if p.dtype == torch.float4_e2m1fn_x2:
            p.data = t.view(torch.float4_e2m1fn_x2).to(dev)
        elif t.dtype == p.dtype:
            p.data = t.to(dev)
        else:
            p.data = t.to(dev).to(p.dtype)
    for m in blk.modules():
        if isinstance(m, M.Linear) and m.scale is not None:
            m.weight.scale = m.scale
    if blk.engram is not None:
        blk.engram.embed.layer = l
    return blk


t0 = time.time()
for l in range(args.n_layers):
    blk = load_block(l)
    with torch.inference_mode():
        if blk.engram is not None:
            if not ENG:
                load_engram_rows()
            h = blk.engram(h, hashes[:, :, layout.layer_ids.index(l), :])
        h, pre_mix = blk(h, 0, pre_mix, None)
    del blk
    K.clear_weight_cache()
    torch.cuda.empty_cache()
    print(f"layer {l} done ({time.time() - t0:.0f} s)", flush=True)

norm = M.RMSNorm(args.dim, args.norm_eps)
norm.weight.data = tensor("norm.weight").to(dev)
hw = tensor("head.weight").to(dev).float()
with torch.inference_mode():
    hh = M.Block.hc_pre(None, h, pre_mix)
    logits = torch.nn.functional.linear(norm(hh).float(), hw)[0]
np.save(a.out, logits.half().cpu().numpy())
print("top1:", ",".join(str(int(x)) for x in logits.argmax(-1).tolist()), flush=True)
