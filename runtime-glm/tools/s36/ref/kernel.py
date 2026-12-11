"""S36: pure-torch stand-in for DeepSeek's inference/kernel.py (tilelang), same names and signatures, so DeepSeek's own
model.py runs unchanged on top of it. Every function reproduces the numerics of the tilelang kernel it replaces:

  act_quant       FP8 E4M3 per 32 (model.py's fp8_block_size), amax floor 1e-4, scale = 2^ceil(log2(amax/448)) when
                  scale_fmt is set (ue8m0: always, in model.py), x/s clamped to +-448, cast RNE. inplace = quant+dequant.
  fp4_act_quant   E2M1 per block; E8M0 scale 2^ceil(log2(amax/6)) with amax floor 6*2^-126, or E4M3 scale
                  e4m3(amax/6) with floor 6*2^-9 (compressed KV). Cast RNE (cvt.rn.satfinite.e2m1).
  fp8_gemm        C = sum_k (A_k . B_k) * sa * sb in fp32, output default dtype. A and B dequantized values are exact
                  in bf16 (fp8/fp4 code x power-of-two scale), so a bf16 GEMM with fp32 accumulation and no reduced-
                  precision reduction computes the same sum (only the summation order differs).
  fp4_gemm        same, B = E2M1 (low nibble first) x E8M0 per 32 along K.
  sparse_attn     gather by index, 64-key blocks in index order, online softmax in fp32 with the exp values cast to
                  bf16 before P.V (acc_s_cast), running sum over the fp32 values, sink added to the denominator only.
  hc_split_sinkhorn  verbatim in fp32.

The emulation is the definition of "exact" for this project: the PS5 engine must match it (docs/S36-DSV41-PORT.md).
"""
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

FP8_MAX = 448.0
FP4_MAX = 6.0
# E2M1 magnitudes by code (sign is bit 3)
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def pow2_ceil(v: torch.Tensor) -> torch.Tensor:
    """2^ceil(log2(v)) for positive normal fp32 v, by the IEEE bit test used in kernel.py (fast_log2_ceil/fast_pow2)."""
    bits = v.float().contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()
    return ((e + 127) << 23).view(torch.float32)


def fp4_round(v: torch.Tensor) -> torch.Tensor:
    """Round fp32 values already clamped to [-6, 6] to the nearest E2M1 value, ties to the even code."""
    a = v.abs()
    g = FP4_GRID.to(v.device)
    hi = torch.searchsorted(g, a.contiguous(), right=False).clamp(1, 7)  # g[hi-1] < a <= g[hi] (a > 0)
    lo = hi - 1
    dlo, dhi = a - g[lo], g[hi] - a
    pick_hi = (dhi < dlo) | ((dhi == dlo) & (hi % 2 == 0))
    r = torch.where(pick_hi, g[hi], g[lo])
    r = torch.where(a == 0, torch.zeros_like(r), r)
    return torch.copysign(r, v)


def _blocks(x: torch.Tensor, bs: int) -> torch.Tensor:
    return x.float().unflatten(-1, (-1, bs))


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    xb = _blocks(x, block_size)
    amax = xb.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = pow2_ceil(amax * (1.0 / FP8_MAX)) if scale_fmt is not None else amax * (1.0 / FP8_MAX)
    q = (xb / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((q.float() * s).flatten(-2).to(x.dtype))
        return x
    return q.flatten(-2), s.squeeze(-1).to(scale_dtype)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    xb = _blocks(x, block_size)
    amax = xb.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        s = (amax.clamp_min(6 * 2.0 ** -9) / FP4_MAX).to(torch.float8_e4m3fn).float()
    else:
        s = pow2_ceil(amax.clamp_min(6 * 2.0 ** -126) * (1.0 / FP4_MAX))
    q = fp4_round((xb / s).clamp(-FP4_MAX, FP4_MAX))
    if inplace:
        x.copy_((q * s).flatten(-2).to(x.dtype))
        return x
    # packed output is never consumed by model.py (only the inplace form is used); return dequantized codes
    return q.flatten(-2), s.squeeze(-1).to(scale_dtype)


def dequant_fp8_weight(b: torch.Tensor, b_s: torch.Tensor, block_size: int) -> torch.Tensor:
    """E4M3 weight [N, K] with a [ceil(N/bs), ceil(K/bs)] scale grid -> exact bf16."""
    n, k = b.shape
    s = b_s.float().repeat_interleave(block_size, 0)[:n].repeat_interleave(block_size, 1)[:, :k]
    return (b.float() * s).to(torch.bfloat16)


def dequant_fp4_weight(b: torch.Tensor, b_s: torch.Tensor) -> torch.Tensor:
    """E2M1 x2 packed [N, K/2] (low nibble = even element) with E8M0 [N, K/32] -> exact bf16 [N, K]."""
    u = b.view(torch.uint8)
    t = FP4_TABLE.to(u.device)
    w = torch.stack([t[(u & 0x0F).long()], t[(u >> 4).long()]], dim=-1).flatten(-2)
    return (w * b_s.float().repeat_interleave(32, 1)).to(torch.bfloat16)


def _gemm(a_q, a_s, a_bs, w_bf16):
    a = (a_q.float() * a_s.float().repeat_interleave(a_bs, -1)).to(torch.bfloat16)  # exact
    return torch.matmul(a, w_bf16.t())  # bf16 in, fp32 accumulate, rounded once to bf16 = kernel's C cast


# dequantized weights are cached per weight tensor (keyed by storage pointer) while a layer is resident
_wcache: dict = {}


def clear_weight_cache():
    _wcache.clear()


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    key = (b.data_ptr(), "fp8")
    w = _wcache.get(key)
    if w is None:
        w = _wcache[key] = dequant_fp8_weight(b, b_s, block_size)
    return _gemm(a, a_s, block_size, w).to(torch.get_default_dtype())


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    # routed experts: not cached (384 x 71 MB per layer); the caller dequantizes one expert at a time
    w = dequant_fp4_weight(b, b_s)
    return _gemm(a, a_s, act_block_size, w).to(torch.get_default_dtype())


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, qchunk=256):
    """q [b,m,h,d] bf16, kv [b,n,d] bf16, attn_sink [h] fp32, topk_idxs [b,m,topk] int32 (-1 = empty)."""
    b, m, h, d = q.shape
    topk = topk_idxs.size(-1)
    out = torch.empty_like(q)
    BLK = 64
    for bi in range(b):
        for m0 in range(0, m, qchunk):
            m1 = min(m, m0 + qchunk)
            qq = q[bi, m0:m1]                                    # [mq, h, d]
            idx = topk_idxs[bi, m0:m1].long()                    # [mq, topk]
            mq = m1 - m0
            acc_o = torch.zeros(mq, h, d, dtype=torch.float32, device=q.device)
            sum_exp = torch.zeros(mq, h, dtype=torch.float32, device=q.device)
            smax = torch.full((mq, h), -1e30, dtype=torch.float32, device=q.device)
            for t0 in range(0, topk, BLK):
                ii = idx[:, t0:t0 + BLK]
                valid = ii >= 0
                kvb = kv[bi][ii.clamp_min(0)] * valid.unsqueeze(-1).to(kv.dtype)   # [mq, blk, d] bf16
                s = torch.einsum("qhd,qkd->qhk", qq.float(), kvb.float())          # fp32 acc of bf16 products
                s = s.masked_fill(~valid.unsqueeze(1), float("-inf")) * softmax_scale
                prev = smax
                smax = torch.maximum(prev, s.amax(-1))
                scale = torch.exp(prev - smax)
                p = torch.exp(s - smax.unsqueeze(-1))
                sum_exp = sum_exp * scale + p.sum(-1)
                acc_o = acc_o * scale.unsqueeze(-1) + torch.einsum(
                    "qhk,qkd->qhd", p.to(torch.bfloat16).float(), kvb.float())
            sum_exp = sum_exp + torch.exp(attn_sink.float().unsqueeze(0) - smax)
            out[bi, m0:m1] = (acc_o / sum_exp.unsqueeze(-1)).to(q.dtype)
    return out


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
