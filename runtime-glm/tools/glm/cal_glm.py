"""cal_glm.py (2026-11-19): ref_glm.py turned into a CALIBRATION capture for the requant: the official model's MoE inputs
(post_attention_layernorm output = what the router and experts see; the console's --dump-moe point) for every MoE layer,
over many equal-length windows run as ONE batch per layer (experts fetched once per layer, not once per sequence), on
the GPU. Writes CAL_OUT/L<layer>.f16 [n_windows * T, 4096] float16 for layers 3..44 (+ L<layer>.done markers).
  python cal_glm.py --ids windows.txt --cal-out DIR [--device cuda] [--workers 16]
Everything below the run section is ref_glm.py unchanged except the device moves.

GLM-5.3-Flash reference forward (the M0 oracle), layer-major, from the official FP8 release streamed over HTTP
straight into RAM (nothing written to disk). Runs transformers' own Glm5NextTextDecoderLayer for every layer; the one
substitution is the routed-expert container, which range-fetches only the experts the router picked (same arithmetic
as Glm5NextTextExperts.forward: per expert silu(clamp(gate)) * clamp(up) -> down, times the routing weight, index_add).

  python ref_glm.py --ids ids.txt --out logits.npy [--workers 16] [--layers 45]
ids.txt: one sequence per line, comma-separated token ids (teacher-forced, prefill from position 0, no padding).
Writes float16 logits [n_seq][T][154880] as .npy (sequences padded to the longest with NaN rows) and prints top-1.

Pinned: zai-org/GLM-5.3-Flash @ 46a050be, transformers @ 59cbf794 (see docs/GLM53-FLASH-ENGINE-SPEC.md).
"""
import argparse, json, struct, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.glm5_next import modeling_glm5_next as G
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig

ap = argparse.ArgumentParser()
ap.add_argument("--ids", required=True)
ap.add_argument("--cal-out", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--layers", type=int, default=45, help="run only the first N decoder layers (debug)")
ap.add_argument("--mb", type=int, default=8, help="windows per forward call (2026-11-20: the torch KDA fallback needs ~3.2 GB "
                "per 512-token window; 96 in one call = ~310 GB -> the 00:00 run OOMed in layer 0)")
a = ap.parse_args()

REPO = "https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/"
UA = {"User-Agent": "ps5lm-research"}
P = "model.language_model."
DT = {"F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16,
      "I64": torch.int64, "I32": torch.int32}
torch.set_grad_enabled(False)
DEV = torch.device(a.device)


def get(url, lo=None, hi=None, tries=8):
    """range GET; HTTP 429 waits Retry-After (or 30 s) without counting as a failed try"""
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
                w = float(ex.headers.get("Retry-After") or 30)
                print(f"[429] HF rate limit, waiting {w:.0f} s", file=sys.stderr, flush=True)
                time.sleep(w)
                continue
            i += 1
            if i >= tries:
                raise
            time.sleep(2 + 3 * i)
        except Exception as ex:  # noqa: BLE001 - network: retry with backoff
            print(f"[net] {type(ex).__name__}: {ex} (try {i + 1})", file=sys.stderr, flush=True)
            i += 1
            if i >= tries:
                raise
            time.sleep(2 + 3 * i)


cfg_all = json.loads(get(REPO + "config.json"))
widx = json.loads(get(REPO + "model.safetensors.index.json"))["weight_map"]
_heads, _hl = {}, threading.Lock()
NET = {"bytes": 0}


def head(shard):
    with _hl:
        if shard in _heads:
            return _heads[shard]
    n = struct.unpack("<Q", get(REPO + shard, 0, 8))[0]
    h = (8 + n, json.loads(get(REPO + shard, 8, 8 + n)))
    with _hl:
        _heads[shard] = h
    return h


def fetch(name):
    """one tensor of the release, as a torch tensor of its stored dtype"""
    shard = widx[name]
    base, h = head(shard)
    m = h[name]
    lo, hi = base + m["data_offsets"][0], base + m["data_offsets"][1]
    d = get(REPO + shard, lo, hi)
    with _hl:
        NET["bytes"] += hi - lo
    t = torch.frombuffer(bytearray(d), dtype=DT[m["dtype"]])
    return t.reshape(m["shape"]) if m["shape"] else t.reshape(())


GAP, RMAX = 4 << 20, 128 << 20   # merge tensors <= 4 MiB apart into ranges of <= 128 MiB


def fetch_many(names):
    """many tensors in few HTTP requests: per shard, sort by offset, coalesce neighbours into large ranges (HF rate-limits
    request COUNT: one GET per tensor = ~20k requests per full run and 77 s 429 waits)"""
    loc = []
    for n in names:
        shard = widx[n]
        base, h = head(shard)
        m = h[n]
        loc.append((shard, base + m["data_offsets"][0], base + m["data_offsets"][1], n, m))
    loc.sort()
    runs = []
    for s, lo, hi, n, m in loc:
        r = runs[-1] if runs else None
        if r and r[0] == s and lo - r[2] <= GAP and hi - r[1] <= RMAX:
            r[2] = max(r[2], hi)
            r[3].append((lo, hi, n, m))
        else:
            runs.append([s, lo, hi, [(lo, hi, n, m)]])

    def run(r):
        s, lo, hi, items = r
        d = get(REPO + s, lo, hi)
        with _hl:
            NET["bytes"] += hi - lo
        out = {}
        for a_, b_, n, m in items:
            t = torch.frombuffer(bytearray(d[a_ - lo:b_ - lo]), dtype=DT[m["dtype"]])
            out[n] = t.reshape(m["shape"]) if m["shape"] else t.reshape(())
        return out

    res = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for part in ex.map(run, runs):
            res.update(part)
    return res


def deq(w, s):
    """FP8 e4m3 weight with 128x128 block scales (weight_scale_inv) -> bf16"""
    n, k = w.shape
    sf = s.float().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    return (w.float() * sf).to(torch.bfloat16)


def weight(t, name):
    """name without '.weight': dequantize if the release stores it FP8"""
    w = t[name + ".weight"]
    return deq(w, t[name + ".weight_scale_inv"]) if w.dtype == torch.float8_e4m3fn else w


# ---------------------------------------------------------------- config + module surgery
tcfg = cfg_all.get("text_config", cfg_all)
config = Glm5NextConfig(**cfg_all).text_config
config._attn_implementation = "eager"


class StreamedExperts(torch.nn.Module):
    """Glm5NextTextExperts with weights fetched per routed expert (FP8 -> bf16 per expert, then freed)"""

    def __init__(self, layer):
        super().__init__()
        self.layer, self.limit, self.num_experts = layer, config.swiglu_limit, config.num_local_experts
        self.cache = {}   # expert -> (gate, up, down) bf16 on DEV, kept for the layer's micro-batches (fetched once per layer)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        hit = sorted(set(top_k_index.flatten().tolist()))
        pre = f"{P}layers.{self.layer}.mlp.experts."
        new = [e for e in hit if e not in self.cache]
        if new:
            t = fetch_many([f"{pre}{e}.{p}_proj.{s}" for e in new for p in ("gate", "up", "down") for s in ("weight", "weight_scale_inv")])
            for e in new:
                self.cache[e] = tuple(weight(t, f"{pre}{e}.{p}_proj").to(DEV) for p in ("gate", "up", "down"))
                for p in ("gate", "up", "down"):
                    for s in ("weight", "weight_scale_inv"):
                        del t[f"{pre}{e}.{p}_proj.{s}"]
        for e in hit:
            wg, wu, wd = self.cache[e]
            token_idx, top_k_pos = torch.where(top_k_index == e)   # top_k_index is [tokens, top-k]
            x = hidden_states[token_idx]
            gate = F.linear(x, wg)
            up = F.linear(x, wu)
            gate = gate.clamp(min=None, max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
            cur = F.linear(F.silu(gate) * up, wd) * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, cur.to(final.dtype))
        return final


def build_layer(i):
    """one decoder layer, transformers' module, weights from the release (official names -> HF names)"""
    pre = f"{P}layers.{i}."
    names = [k for k in widx if k.startswith(pre) and ".mlp.experts." not in k]
    t = fetch_many(names)
    with torch.device("meta"):
        layer = G.Glm5NextTextDecoderLayer(config, i)
    if isinstance(layer.mlp, G.Glm5NextTextMoE):
        layer.mlp.experts = StreamedExperts(i)
    sd = {}
    for k in names:
        if k.endswith(".weight_scale_inv"):
            continue
        hf = k[len(pre):]
        v = t[k]
        if k.endswith(".weight") and v.dtype == torch.float8_e4m3fn:
            v = deq(v, t[k[:-len(".weight")] + ".weight_scale_inv"])
        for src, dst in (("hc_attn_", "attn_hc."), ("hc_ffn_", "ffn_hc.")):
            if hf.startswith(src):
                hf = dst + hf[len(src):]
        sd[hf] = v
    if layer.block_type == "linear_attention":   # release: separate q/k/v convs; HF: one depthwise conv over cat(q,k,v)
        sd["self_attn.conv1d.weight"] = torch.cat([sd.pop(f"self_attn.{c}_conv1d.weight") for c in "qkv"], 0)
        for n_ in ("f_a_proj", "f_b_proj", "dt_bias", "A_log"):   # HF nests these under forget_gate
            for suf in (".weight", ""):
                if f"self_attn.{n_}{suf}" in sd:
                    sd[f"self_attn.forget_gate.{n_}{suf}"] = sd.pop(f"self_attn.{n_}{suf}")
    want = {k for k, _ in layer.named_parameters()} | {k for k, _ in layer.named_buffers()}
    missing, extra = want - set(sd), set(sd) - want
    if missing or extra:
        raise SystemExit(f"layer {i}: missing {sorted(missing)[:8]} extra {sorted(extra)[:8]}")
    # dtypes: fp32 for _keep_in_fp32_modules_strict; the release's other fp32 tensors (hc fn, indexer ape) stay fp32
    # where the consuming code upcasts anyway (`.float()`); everything else bf16 (= from_pretrained(dtype=bf16))
    keep32 = list(G.Glm5NextPreTrainedModel._keep_in_fp32_modules_strict) + ["_hc.fn", "index_kpool_compress_ape"]
    for k in sd:
        sd[k] = sd[k].to(torch.float32 if any(s in k for s in keep32) else torch.bfloat16)
    layer.load_state_dict(sd, strict=True, assign=True)
    return layer.eval()


# ---------------------------------------------------------------- run (batched calibration capture)
import os
os.makedirs(a.cal_out, exist_ok=True)
seqs = [[int(x) for x in ln.split(",") if x.strip()] for ln in open(a.ids) if ln.strip()]
T = len(seqs[0])
assert all(len(s_) == T for s_ in seqs), "windows must have equal length (one batch, no padding)"
B = len(seqs)
print(f"{B} windows x {T} tokens = {B * T} tokens; layers {a.layers}; device {DEV}", flush=True)
t0 = time.time()
emb = fetch(P + "embed_tokens.weight")
x = emb[torch.tensor(seqs)].to(torch.bfloat16)                                   # [B, T, D]
del emb
hs = x.unsqueeze(2).expand(-1, -1, config.hc_mult, -1).contiguous().to(DEV)      # [B, T, 4, D]
del x
mask = torch.ones(B, T, dtype=torch.bool, device=DEV)
pos = torch.arange(T, device=DEV)[None].expand(B, -1)
CAP = {}
pre_ex = ThreadPoolExecutor(1)                       # layer i+1's non-expert weights download while layer i computes
nxt = pre_ex.submit(build_layer, 0)
for i in range(a.layers):
    tl = time.time()
    layer = nxt.result().to(DEV)
    if i + 1 < a.layers:
        nxt = pre_ex.submit(build_layer, i + 1)
    done = os.path.join(a.cal_out, f"L{i}.done")
    hook = None
    if isinstance(layer.mlp, G.Glm5NextTextMoE):
        def cap(mod, inp):
            CAP["x"] = inp[0].detach()
        hook = layer.mlp.register_forward_pre_hook(cap)
    xcs = []
    for b0 in range(0, B, a.mb):   # micro-batches of windows (rows stay window-major, same order as one batch)
        b1 = min(B, b0 + a.mb)
        out, _ = layer(hs[b0:b1], attention_mask=mask[b0:b1], position_ids=pos[b0:b1], cache=None, position_embeddings=None,
                       prev_topk_indices=None)
        hs[b0:b1] = out
        del out
        if hook is not None:
            xb = CAP.pop("x").reshape((b1 - b0) * T, -1)
            assert xb.shape[1] == 4096 and torch.isfinite(xb).all(), (i, b0, xb.shape)
            xcs.append(xb.to(torch.float16).cpu())
            del xb
    if hook is not None:
        hook.remove()
        xc = torch.cat(xcs)
        assert xc.shape == (B * T, 4096), (i, xc.shape)
        xc.numpy().tofile(os.path.join(a.cal_out, f"L{i}.f16"))
        open(done, "w").write(f"{B * T} {time.ctime()}" + chr(10))
        rms = float(xc.float().pow(2).mean().sqrt())
        del xc, xcs
    else:
        rms = float("nan")
    del layer
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    print(f"layer {i:2d} ({config.layer_types[i][:6]}) {time.time() - tl:6.1f} s, net {NET['bytes'] / 1e9:6.1f} GB, moe-in rms {rms:.4f}", flush=True)
print(f"done {(time.time() - t0) / 60:.1f} min, {NET['bytes'] / 1e9:.1f} GB fetched", flush=True)
