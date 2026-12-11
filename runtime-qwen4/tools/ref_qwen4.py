"""Qwen4-35B-A3B pure-NumPy CPU reference oracle (M0) for PS5 Vulkan engine validation.
Loads directly from the repacked PS5 layout (qwen4_265.pack + _trunk/_embed + ngram_embedding.safetensors).
Matches modeling_qwen4_moe.py, exllamav3 ngram_codec.py, and runtime/tools/s15/exl3_verify.py.

Usage:
  python3 ref_qwen4.py --dir /home/steam/ps5lm/qwen4 --prefix qwen4_265 --ids 9707,11,1265 --out /home/steam/ps5lm/qwen4/ref_logits.npz
"""
import argparse, json, math, os, struct, time
import numpy as np

MUL1 = 0x83DCD12D
MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
PRIME_1 = 10007

# Exact EXL3 tile coordinate mapping (from runtime/tools/s15/exl3_verify.py)
_POS = np.arange(256)
_T = _POS // 8
_J = _POS % 8
_ROW = (_T % 4) * 2 + np.array([0, 1, 8, 9, 0, 1, 8, 9])[_J]
_COL = _T // 4 + np.where(_J >= 4, 8, 0)
_GEOM_CACHE = {}


def _build_mul1_cb():
    s = np.arange(65536, dtype=np.uint64)
    p = (s * np.uint64(MUL1)) & np.uint64(0xFFFFFFFF)
    bs = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + ((p >> 24) & 255)
    k_inv = np.frombuffer(struct.pack("<H", 0x1EEE), dtype=np.float16)[0]
    k_bias = np.frombuffer(struct.pack("<H", 0xC931), dtype=np.float16)[0]
    return ((np.float16(1024.0) + bs.astype(np.float16)) * k_inv + k_bias).astype(np.float32)


CB = _build_mul1_cb()


def _geom(K2):
    if K2 not in _GEOM_CACHE:
        bits = K2 * 128
        if K2 % 2 == 0:
            end = (K2 // 2) * (_POS + 1)
        else:
            KA = K2 // 2
            end = np.where(_POS % 2 == 1, (2 * KA + 1) * (_POS + 1) // 2, (2 * KA + 1) * _POS // 2 + KA)
        end = end + bits
        words = bits // 32
        hi = (end - 1) // 32
        lo = (end - 16) // 32
        sh = ((hi + 1) * 32 - end).astype(np.uint64)
        _GEOM_CACHE[K2] = (lo % words, hi % words, sh, words)
    return _GEOM_CACHE[K2]


def fwht(x):
    orig = x.shape
    n = orig[-1]
    a = x.reshape(-1, n).astype(np.float32, copy=True)
    h = 1
    while h < n:
        b = a.reshape(-1, n // (2 * h), 2, h)
        u, v = b[:, :, 0, :].copy(), b[:, :, 1, :].copy()
        b[:, :, 0, :] = u + v
        b[:, :, 1, :] = u - v
        h *= 2
    return a.reshape(orig) * (n ** -0.5)


def h128(x):
    orig = x.shape
    return fwht(x.reshape(-1, 128)).reshape(orig)


def decode_ring_rows(packed_i16, K):
    N, W = packed_i16.shape
    words = W - 1
    dim = words * 16 // K
    scales = packed_i16[:, 0].view(np.float16).astype(np.float32)
    stream = packed_i16[:, 1:].view(np.uint16).astype(np.uint64)
    bit = np.arange(dim, dtype=np.int64) * K
    w0 = bit >> 4
    w1 = (w0 + 1) % words
    sh = (bit & 15).astype(np.uint64)
    win = stream[:, w0] | (stream[:, w1] << np.uint64(16))
    sym = (win >> sh) & np.uint64((1 << K) - 1)
    states = np.zeros((N, dim), dtype=np.uint64)
    for j in range((15 + K) // K):
        states |= np.roll(sym, j, axis=1) << np.uint64(j * K)
    return CB[(states & np.uint64(0xFFFF)).astype(np.int32)] * scales[:, None]


def decode_exl3_inner(trellis_i16):
    kt, nt, w16 = trellis_i16.shape
    lo, hi, sh, words = _geom(w16 // 8)
    wd = trellis_i16.view(np.uint16).view(np.uint32).reshape(kt, nt, w16 // 2).astype(np.uint64)
    merged = (wd[:, :, lo] << np.uint64(32)) | wd[:, :, hi]
    idx = ((merged >> sh) & np.uint64(0xFFFF)).astype(np.int32)
    v = CB[idx]  # (kt, nt, 256)
    out = np.empty((kt * 16, nt * 16), dtype=np.float32)
    for q in range(256):
        out[_ROW[q]::16, _COL[q]::16] = v[:, :, q]
    return out


def exl3_linear(x, trellis_i16, suh, svh):
    """y = H128(H128(x * suh) @ W_inner) * svh. x: (T, in) -> (T, out)."""
    W_in = decode_exl3_inner(trellis_i16)  # (in, out)
    xh = h128(x.astype(np.float32) * suh.astype(np.float32))
    yh = xh @ W_in
    return h128(yh) * svh.astype(np.float32)


class STReader:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY)
        n = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.base = 8 + n
        self.hdr = json.loads(os.pread(self.fd, n, 8))

    def get(self, name):
        info = self.hdr[name]
        a, b = info["data_offsets"]
        raw = os.pread(self.fd, b - a, self.base + a)
        dt, shape = info["dtype"], info["shape"]
        if dt == "F16": return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        if dt == "BF16": return (np.frombuffer(raw, dtype=np.uint16).reshape(shape).astype(np.uint32) << 16).view(np.float32)
        if dt == "F32": return np.frombuffer(raw, dtype=np.float32).reshape(shape)
        if dt == "I16": return np.frombuffer(raw, dtype=np.int16).reshape(shape)
        if dt == "I32": return np.frombuffer(raw, dtype=np.int32).reshape(shape)
        if dt == "I64": return np.frombuffer(raw, dtype=np.int64).reshape(shape)
        raise ValueError(dt)

    def lin(self, prefix, x):
        return exl3_linear(x, self.get(prefix + ".trellis"), self.get(prefix + ".suh"), self.get(prefix + ".svh"))


class PackReader:
    def __init__(self, pack_path, json_path):
        self.fd = os.open(pack_path, os.O_RDONLY)
        meta = json.load(open(json_path))
        self.slot = {int(k): v for k, v in meta["slot"].items()}
        self.base = {int(k): v for k, v in meta["base"].items()}
        self.span = {int(k): v for k, v in meta["span"].items()}
        self.tmpl = {int(k): v for k, v in meta["template"].items()}

    def expert_tensors(self, layer, eid):
        off0 = self.base[layer] + eid * self.slot[layer]
        sp = self.span[layer]
        buf = os.pread(self.fd, sp, off0)
        out = {}
        for proj, kind, rel, sz, shape, dt in self.tmpl[sp]:
            sl = buf[rel : rel + sz]
            if dt == "F16": arr = np.frombuffer(sl, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dt == "I16": arr = np.frombuffer(sl, dtype=np.int16).reshape(shape)
            elif dt == "I32": arr = np.frombuffer(sl, dtype=np.int32).reshape(shape)
            else: raise ValueError(dt)
            out[(proj, kind)] = arr
        return out


def rmsnorm_1p(x, w, eps=1e-6, group_size=None):
    x = x.astype(np.float32)
    if group_size is not None:
        orig = x.shape
        g = x.reshape(*orig[:-1], -1, group_size)
        out = (g / np.sqrt(np.mean(g * g, axis=-1, keepdims=True) + eps)).reshape(orig)
    else:
        out = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return out * (1.0 + w.astype(np.float32))


def silu(x): return x / (1.0 + np.exp(-x))
def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def softplus(x): return np.log1p(np.exp(np.clip(x, -40, 40))) + np.maximum(x - 40, 0.0)


def splitmix64(v):
    v = (v + SPLITMIX_GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * SPLITMIX_M1) & MASK64
    v = ((v ^ (v >> 27)) * SPLITMIX_M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def is_prime(n):
    if n < 2: return False
    if n % 2 == 0: return n == 2
    for d in range(3, math.isqrt(n) + 1, 2):
        if n % d == 0: return False
    return True


def nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p): p += 1
    return p


def gated_residual(st, prefix, hyper_in, use_combine=True):
    xn = rmsnorm_1p(hyper_in, st.get(prefix + ".hc_norm.weight"), group_size=2048)
    wd = st.get(prefix + ".input_mix_weight_down.weight")
    wu = st.get(prefix + ".input_mix_weight_up.weight")
    wm = sigmoid((silu((xn @ wd.T) / 4.0)) @ wu.T).reshape(-1, 4, 2048)
    mixed = np.mean(wm * xn.reshape(-1, 4, 2048), axis=1)
    if not use_combine:
        return mixed
    wi = st.get(prefix + ".block_inject_weight.weight")
    inj = 2.0 * sigmoid((xn @ wi.T) / 4.0)  # (T, 4)
    return mixed, inj


def apply_rope_partial(q, k, pos, theta=1e7, rotary_dim=64):
    inv = 1.0 / (theta ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim))
    freqs = np.outer(pos.astype(np.float32), inv)  # (T, 32)
    emb = np.concatenate([freqs, freqs], axis=-1)   # (T, 64)
    c = np.cos(emb)[:, None, :]
    s = np.sin(emb)[:, None, :]
    def rot(x):
        xr, xn = x[..., :rotary_dim], x[..., rotary_dim:]
        h = rotary_dim // 2
        rh = np.concatenate([-xr[..., h:], xr[..., :h]], axis=-1)
        return np.concatenate([xr * c + rh * s, xn], axis=-1)
    return rot(q), rot(k)


def run_ple(st, ng_st, hyper_in, ids, eos=248044):
    T = len(ids)
    ng_p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    mults = [int(x) for x in ng_st.get(ng_p + ".layer_multipliers")]
    head_sizes = [int(x) for x in ng_st.get(ng_p + ".head_vocab_sizes")]
    head_offs = [int(x) for x in ng_st.get(ng_p + ".head_offsets")]
    head_bias = ng_st.get(ng_p + ".head_bias")  # (16, 128) f32
    # Prepend 2 EOS tokens as initial context
    hist = [eos, eos] + list(ids)
    def shift_tok(sh):
        out = []
        seg_start = 0
        for i in range(len(hist)):
            if i > 0 and hist[i - 1] == eos:
                seg_start = i
            if i - seg_start >= sh and i - sh >= 0:
                out.append(hist[i - sh])
            else:
                out.append(eos)
        return out
    s0, s1, s2 = shift_tok(0), shift_tok(1), shift_tok(2)
    rows_per_shard = 1250028
    embs = np.zeros((T, 2048), dtype=np.float32)
    for t in range(T):
        idx_h = t + 2
        vec = []
        for ngram in (2, 3):
            mixed = s0[idx_h] * mults[0]
            mixed ^= s1[idx_h] * mults[1]
            if ngram == 3:
                mixed ^= s2[idx_h] * mults[2]
            base_h = (ngram - 2) * 8
            for h in range(8):
                hidx = base_h + h
                gid = (mixed % head_sizes[hidx]) + head_offs[hidx]
                sh_id = gid // rows_per_shard
                loc_id = gid % rows_per_shard
                tname = f"{ng_p}.shard_{sh_id}.trellis"
                info = ng_st.hdr[tname]
                raw = os.pread(ng_st.fd, 65 * 2, ng_st.base + info["data_offsets"][0] + loc_id * 130)
                dec = decode_ring_rows(np.frombuffer(raw, dtype=np.int16).reshape(1, 65), K=8)[0] + head_bias[hidx]
                vec.append(dec)
        embs[t] = np.concatenate(vec, axis=0)
    p = "model.language_model.layers.1.ple"
    k = rmsnorm_1p(embs @ st.get(p + ".key_proj.weight").T, st.get(p + ".norm_key.weight"), group_size=2048).reshape(T, 4, 2048)
    v = embs @ st.get(p + ".value_proj.weight").T
    q = rmsnorm_1p(hyper_in, st.get(p + ".norm_query.weight"), group_size=2048).reshape(T, 4, 2048)
    g = np.sum(k * q, axis=-1, keepdims=True) / math.sqrt(2048.0)
    g = np.sqrt(np.maximum(np.abs(g), 1e-6)) * np.sign(g)
    gv = (sigmoid(g) * v[:, None, :]).reshape(T, 8192)
    gvn = rmsnorm_1p(gv, st.get(p + ".norm_conv.weight"), group_size=2048)
    wconv = st.get(p + ".conv1d.weight")[:, 0, :]  # (8192, 4), dilation=3
    conv_out = np.zeros_like(gvn)
    for t in range(T):
        acc = np.zeros(8192, dtype=np.float32)
        for j in range(4):
            src = t - (3 - j) * 3
            if src >= 0:
                acc += gvn[src] * wconv[:, j]
        conv_out[t] = silu(acc)
    return hyper_in + gv + conv_out


def run_gdn(st, l, x):
    T = x.shape[0]
    p = f"model.language_model.layers.{l}.linear_attn"
    qkv = st.lin(p + ".in_proj_qkv", x)  # (T, 8192)
    z = st.lin(p + ".in_proj_z", x)      # (T, 4096)
    a = x @ st.get(p + ".in_proj_a.weight").T  # (T, 32)
    b = x @ st.get(p + ".in_proj_b.weight").T  # (T, 32)
    wconv = st.get(p + ".conv1d.weight")[:, 0, :]  # (8192, 4)
    qkv_c = np.zeros_like(qkv)
    for t in range(T):
        acc = np.zeros(8192, dtype=np.float32)
        for j in range(4):
            src = t - (3 - j)
            if src >= 0:
                acc += qkv[src] * wconv[:, j]
        qkv_c[t] = silu(acc)
    q = qkv_c[:, :2048].reshape(T, 16, 128)
    k = qkv_c[:, 2048:4096].reshape(T, 16, 128)
    v = qkv_c[:, 4096:].reshape(T, 32, 128)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (128.0 ** -0.5)
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q = np.repeat(q, 2, axis=1)  # (T, 32, 128)
    k = np.repeat(k, 2, axis=1)
    A_log = st.get(p + ".A_log")
    dt_bias = st.get(p + ".dt_bias")
    g = -np.exp(A_log)[None, :] * softplus(a + dt_bias[None, :])  # (T, 32)
    beta = sigmoid(b)  # (T, 32)
    S = np.zeros((32, 128, 128), dtype=np.float32)
    out = np.zeros((T, 32, 128), dtype=np.float32)
    for t in range(T):
        S *= np.exp(g[t])[:, None, None]
        kv_mem = np.einsum("hkv,hk->hv", S, k[t])
        delta = (v[t] - kv_mem) * beta[t][:, None]
        S += k[t][:, :, None] * delta[:, None, :]
        out[t] = np.einsum("hkv,hk->hv", S, q[t])
    # Qwen4MoeTextRMSNormGated: plain weight (NOT 1+w) * norm(out) * sigmoid(z) (config.output_gate_type='sigmoid')
    nw = st.get(p + ".norm.weight")
    normed = out / np.sqrt(np.mean(out * out, axis=-1, keepdims=True) + 1e-6)
    normed = normed * nw[None, None, :] * sigmoid(z.reshape(T, 32, 128))
    return st.lin(p + ".out_proj", normed.reshape(T, 4096))


def run_qsa(st, l, x):
    T = x.shape[0]
    p = f"model.language_model.layers.{l}.self_attn"
    qg = st.lin(p + ".q_proj", x).reshape(T, 16, 512)
    q, gate = qg[:, :, :256], qg[:, :, 256:].reshape(T, 4096)
    k = st.lin(p + ".k_proj", x).reshape(T, 2, 256)
    v = st.lin(p + ".v_proj", x).reshape(T, 2, 256)
    q = rmsnorm_1p(q, st.get(p + ".q_norm.weight"))
    k = rmsnorm_1p(k, st.get(p + ".k_norm.weight"))
    q, k = apply_rope_partial(q, k, np.arange(T))
    k_rep = np.repeat(k, 8, axis=1)  # (T, 16, 256)
    v_rep = np.repeat(v, 8, axis=1)
    # Exact causal attention (T <= 2048 -> indexer budget covers all tokens)
    scores = np.einsum("thd,shd->hts", q, k_rep) * (256.0 ** -0.5)
    mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    scores += mask[None, :, :]
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    out = np.einsum("hts,shd->thd", probs, v_rep).reshape(T, 4096)
    out = out * sigmoid(gate)
    return st.lin(p + ".o_proj", out)


def run_moe(st, pk, l, x):
    T = x.shape[0]
    p = f"model.language_model.layers.{l}.mlp"
    # Shared expert
    sg = st.lin(p + ".shared_expert.gate_proj", x)
    su = st.lin(p + ".shared_expert.up_proj", x)
    so = st.lin(p + ".shared_expert.down_proj", silu(sg) * su)
    s_gate = sigmoid(x @ st.get(p + ".shared_expert_gate.weight").T)
    out = so * s_gate
    # Router (softmax top-8, renormalized)
    logits = x @ st.get(p + ".gate.weight").T  # (T, 256)
    logits -= np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    topk_idx = np.argpartition(-probs, 8, axis=-1)[:, :8]
    # Decode each unique needed expert once
    need = sorted(set(int(e) for row in topk_idx for e in row))
    ecache = {e: pk.expert_tensors(l, e) for e in need}
    for t in range(T):
        eids = topk_idx[t]
        w = probs[t, eids]
        w = w / np.sum(w)
        xt = x[t : t + 1]
        for eid, wt in zip(eids, w):
            et = ecache[int(eid)]
            g = exl3_linear(xt, et[("gate", "trellis")], et[("gate", "suh")], et[("gate", "svh")])
            u = exl3_linear(xt, et[("up", "trellis")], et[("up", "suh")], et[("up", "svh")])
            d = exl3_linear(silu(g) * u, et[("down", "trellis")], et[("down", "suh")], et[("down", "svh")])
            out[t] += wt * d[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prefix", default="qwen4_265")
    ap.add_argument("--ids", default="9707,11,1265")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t0 = time.time()
    ids = [int(x) for x in args.ids.split(",") if x.strip()]
    emb_st = STReader(os.path.join(args.dir, args.prefix + "_embed.safetensors"))
    trunk_st = STReader(os.path.join(args.dir, args.prefix + "_trunk.safetensors"))
    ng_st = STReader(os.path.join(args.dir, "ngram_embedding.safetensors"))
    pk = PackReader(os.path.join(args.dir, args.prefix + ".pack"), os.path.join(args.dir, args.prefix + ".json"))

    # Embed + broadcast to 4 streams [T, 8192]
    signs = emb_st.get("model.language_model.embed_tokens.signs")
    info = emb_st.hdr["model.language_model.embed_tokens.trellis"]
    a0 = emb_st.base + info["data_offsets"][0]
    embs = []
    for tid in ids:
        raw = os.pread(emb_st.fd, 776 * 2, a0 + tid * 776 * 2)
        dec = fwht(decode_ring_rows(np.frombuffer(raw, dtype=np.int16).reshape(8, 97), K=6)) * signs
        embs.append(dec.reshape(-1))
    h = np.tile(np.stack(embs, axis=0), (1, 4))  # (T, 8192)
    print(f"Embed {ids}: l2={np.linalg.norm(h[-1]):.4f}", flush=True)

    layer_norms = []
    for l in range(40):
        tl = time.time()
        if l == 1:
            h = run_ple(trunk_st, ng_st, h, ids)
        x_in, inj = gated_residual(trunk_st, f"model.language_model.layers.{l}.attn_hyper_connection", h, True)
        if l % 4 == 3:
            bo = run_qsa(trunk_st, l, x_in)
        else:
            bo = run_gdn(trunk_st, l, x_in)
        h = h + (bo[:, None, :] * inj[:, :, None]).reshape(-1, 8192)
        x_in, inj = gated_residual(trunk_st, f"model.language_model.layers.{l}.mlp_hyper_connection", h, True)
        bo = run_moe(trunk_st, pk, l, x_in)
        h = h + (bo[:, None, :] * inj[:, :, None]).reshape(-1, 8192)
        ln = float(np.linalg.norm(h[-1]))
        layer_norms.append(ln)
        if l in (0, 1, 3, 19, 39) or l % 10 == 9:
            print(f"  L{l:02d} ({'QSA' if l%4==3 else 'GDN'}): last_l2={ln:.4f} ({time.time()-tl:.1f}s)", flush=True)

    final_x = gated_residual(trunk_st, "model.language_model.hyper_connection_mixer", h, False)
    # Chunked lm_head (4096 rows = 256 tiles at a time -> <35 MiB peak RAM)
    lm_suh = trunk_st.get("lm_head.suh")
    lm_svh = trunk_st.get("lm_head.svh")
    xh = h128(final_x[-1:].astype(np.float32) * lm_suh)  # (1, 2048)
    tr_info = trunk_st.hdr["lm_head.trellis"]
    kt, nt, w16 = tr_info["shape"]  # [128, 15520, 64]
    tr_base = trunk_st.base + tr_info["data_offsets"][0]
    # Read chunk of output tiles (256 tiles = 4096 rows; note trellis is [kt, nt, w16])
    # To stay <40 MiB, process in chunks of 16 input tiles? Better: read full row slice of kt x chunk_nt
    # Even simpler: stream over kt (128) in chunks of 8 kt-blocks -> 8*15520*64*2 = 15.9 MB raw!
    yh = np.zeros((1, nt * 16), dtype=np.float32)
    row_stride_bytes = nt * w16 * 2
    for k0 in range(0, kt, 1):
        raw = os.pread(trunk_st.fd, row_stride_bytes, tr_base + k0 * row_stride_bytes)
        sub = np.frombuffer(raw, dtype=np.int16).reshape(1, nt, w16)
        W_sub = decode_exl3_inner(sub)  # (16, nt*16), ~15 MiB
        yh += xh[:, k0 * 16 : (k0 + 1) * 16] @ W_sub
    logits = (h128(yh) * lm_svh)[0]
    top10 = np.argsort(-logits)[:10]
    tok_path = os.path.join(args.dir, "tokenizer.json")
    rv = {}
    if os.path.exists(tok_path):
        rv = {i: s for s, i in json.load(open(tok_path))["model"]["vocab"].items()}
    print(f"DONE in {time.time()-t0:.1f}s | top10: {[(int(i), rv.get(int(i)), round(float(logits[i]), 3)) for i in top10]}", flush=True)
    if args.out:
        np.savez(args.out, ids=np.array(ids), logits=logits, final_x=final_x, layer_norms=np.array(layer_norms))
        print(f"Saved reference to {args.out}", flush=True)


if __name__ == "__main__":
    main()
