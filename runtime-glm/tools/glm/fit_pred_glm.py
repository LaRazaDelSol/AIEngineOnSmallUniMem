"""GLM-5.3-Flash cross-layer expert predictor: S17-style fit + S15-style export (peer task A, 2026-11-17).

GLM generalization of runtime/tools/s17/fit_pred.py (primal ridge, prompt-level held-out) with the
export format of runtime/tools/s15/export_pred.py (router-shaped bf16). S15's dual ridge (T x T Gram)
is superseded: calibration is ~10k tokens >> HID, so the HID x HID primal solve is the right regime.

Why: glm_flash (the flash_engine fork, GLM53-FLASH-PORT-PLAN step 5) fuses a trained depth-d predictor
with the router dispatch and prefetches with it (Qwen S15/S17: precision@10 0.63 -> 0.76, +26% fewer
reads at prefetch 5; GLM today uses a plain top-6 of the next router = wasted reads + missed prefetches,
the measured SSD-latency wall). The predictor must compute router_{l+d}(x_l): a router-shaped matrix
P = W_{l+d} + M^T that the engine multiplies exactly like a gate, then runs the identical
sigmoid + e_score_correction_bias + group-topk + top-8 selection. The ridge fits M on the *logits*
(sigmoid is applied downstream, in the engine, in both paths).

Shapes (docs/GLM53-FLASH-ENGINE-SPEC.md; config text_config): L = 42 MoE layers (real 3..44),
HID = 4096, E = 288, K = 8, n_group = 1, topk_group = 1 (group step degenerates),
routed_scaling_factor = 2.5, scoring_func = sigmoid.

Data (engine --dump-moe / --trace-out via tools/glm/pred_data.sh, >= 16 prompts x ~700 tokens):
  moe_{i}.f32    [T][42][4096] f32, token-major then layer-major; x_l = the MoE input of MoE layer l
                 (engine-local index; real layer = l + 3), after the ffn norm (mHC-collapsed).
  trace_{i}.txt  Qwen format (ps5lm-trace-txt/1): line 1 "ps5lm-trace-txt/1 <nt> <nl> <E>", then
                 nt*42 lines "<K> <id0> .. <id7>" token-major, layer-minor; <K> = 8

Router source (one of), for real layers 3..44:
  --router-st FILE   safetensors (e.g. glm205_nonexpert.safetensors): tensors matched by suffix
                     ".mlp.gate.weight" and ".mlp.e_score_correction_bias" (with or without a
                     ".gate." segment); F16 / BF16 / F32 all handled, read-only single pass.
  --router-dir DIR   pre-exported gate_{l}.f16 / .bf16 / .f32 ([288][4096] row-major) +
                     bias_{l}.f32 ([288]), l = REAL layer 3..44; Qwen-style names
                     model.language_model.layers.{l}.mlp.gate.weight.bin (fp16) are accepted too.
                     A missing bias file warns and uses zeros (the modeling default).

Metric: precision@8 of the predicted selection vs the true selection (trace), with the selection
reproduced exactly from the pinned transformers modeling (sigmoid -> +bias -> group top-2-sum ->
topk_group -> top-8). Reported per layer for R0 = W only and each lambda; export uses the global
best lambda refitted on ALL prompts (S17 convention).

  python fit_pred_glm.py DATA_DIR --router-st ~/ps5lm/glm/glm205_nonexpert.safetensors \
         [--depth 1,2] [--test 3] [--lams 0.003,0.01,0.03,0.1,0.3] [--export OUT_DIR]
  python fit_pred_glm.py --self-test     # synthetic random data; no console, no pack

Export naming matches the engine's --pred-dir loader (glm_flash, 17989a3): pred_d{d}_l{S}.bf16 with
S = REAL source layer (3..43 for d=1, 3..42 for d=2); the matrix is applied to layer S's MoE input and
the engine runs layer S+d's e_score bias + top-8 on the result (the bias is NOT folded into the matrix).
"""
import argparse
import glob
import json
import os
import re
import struct
import sys
import tempfile

import numpy as np

L, HID, E, K = 42, 4096, 288, 8
FIRST_REAL_LAYER = 3  # MoE layers are real 3..44; engine-local index 0..41
N_GROUP, TOPK_GROUP, RSC = 1, 1, 2.5  # config text_config (group step degenerates at n_group=1)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def select(W, b, X):
    """Transformers-faithful expert selection. W [E,HID] f64, b [E] f64 or None, X [N,HID] f64.
    Returns the K selected ids [N,K] (unsorted, as torch.topk(sorted=False))."""
    s = sigmoid(X @ W.T)                 # pre-correction scores (fp32 in the model; f64 here)
    fc = s + b if b is not None else s   # scores_for_choice
    grp = fc.reshape(-1, N_GROUP, E // N_GROUP)
    g = np.partition(grp, grp.shape[-1] - 2, axis=-1)[..., -2:].sum(-1)  # topk(2).sum per group
    gsel = np.argsort(-g, axis=1)[:, :TOPK_GROUP]
    mask = np.zeros((fc.shape[0], N_GROUP), dtype=bool)
    mask[np.arange(fc.shape[0])[:, None], gsel] = True
    mask = np.repeat(mask, E // N_GROUP, axis=1).reshape(fc.shape)
    fc2 = np.where(mask, fc, -np.inf)
    return np.argpartition(-fc2, K, axis=1)[:, :K]


def prec(P, b, Xte, Rte):
    pred = select(P, b, Xte)
    n = len(Rte)
    if n == 0:
        return float("nan")
    hit = np.array([len(set(pred[i].tolist()) & set(Rte[i].tolist())) / K for i in range(n)])
    return float(hit.mean())


def to_bf16(a):  # round to nearest even (S15/S17 convention)
    u = a.astype(np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------- routers


def load_st(path, layers):
    """Minimal safetensors reader (8-byte LE header length + JSON + raw tensor bytes)."""
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        dt = {"F16": np.float16, "F32": np.float32,
              "I8": np.int8, "I32": np.int32, "I64": np.int64, "U8": np.uint8}
        W, B, seen_w, seen_b = {}, {}, set(), set()
        for name, m in hdr.items():
            if name == "__metadata__":
                continue
            mw = re.search(r"layers\.(\d+)\.mlp\.gate\.weight$", name)
            mb = re.search(r"layers\.(\d+)\.mlp\..*?e_score_correction_bias$", name)
            if mw is None and mb is None:
                continue
            l = int((mw or mb).group(1))
            if l not in layers:
                continue
            # standard safetensors: data_offsets [begin, end) (the self-test writer's data_offset/data_len accepted too)
            b0, b1 = (m["data_offsets"] if "data_offsets" in m else (m["data_offset"], m["data_offset"] + m["data_len"]))
            f.seek(8 + hlen + b0)
            raw = f.read(b1 - b0)
            if m["dtype"] == "BF16":
                arr = from_bf16(np.frombuffer(raw, dtype=np.uint16))
            else:
                arr = np.frombuffer(raw, dtype=dt[m["dtype"]])
            arr = arr.astype(np.float64)
            if mb is not None:
                if l not in seen_b and arr.size == E:
                    B[l] = arr.reshape(E)
                    seen_b.add(l)
            elif l not in seen_w and arr.size == E * HID:
                W[l] = arr.reshape(E, HID)
                seen_w.add(l)
        miss_w = sorted(layers - seen_w)
        miss_b = sorted(layers - seen_b)
        if miss_w:
            sys.exit(f"router-st: gate.weight missing for layers {miss_w[:8]}{'...' if len(miss_w) > 8 else ''}")
        if miss_b:
            print(f"note: e_score_correction_bias missing for {len(miss_b)} layers -> zeros (modeling default)",
                  file=sys.stderr)
    return W, B


def load_dir(path, layers):
    W, B = {}, {}
    for l in layers:
        cands = [os.path.join(path, f"gate_{l}.f16"), os.path.join(path, f"gate_{l}.bf16"),
                 os.path.join(path, f"gate_{l}.f32"),
                 os.path.join(path, f"model.language_model.layers.{l}.mlp.gate.weight.bin")]
        g = next((c for c in cands if os.path.exists(c)), None)
        if g is None:
            sys.exit(f"router-dir: no gate file for layer {l} in {path}")
        dt = np.float16 if ".f16" in g or ".bin" in g else (np.float32 if ".f32" in g else np.bfloat16)
        W[l] = np.fromfile(g, dtype=dt).astype(np.float64).reshape(E, HID)
        cb = os.path.join(path, f"bias_{l}.f32")
        if os.path.exists(cb):
            B[l] = np.fromfile(cb, dtype=np.float32).astype(np.float64)
        else:
            B[l] = np.zeros(E)
            print(f"note: no bias file for layer {l} -> zeros (modeling default)", file=sys.stderr)
    return W, B


# ---------------------------------------------------------------- data


def load_data(data, max_prompts=0, moe_files=None, trace_files=None):
    """Explicit --moe/--trace pairs, or a directory of moe_<stem>.f32|.bin + trace_<stem>.txt."""
    if moe_files:
        files = [(m, t) for m, t in zip(moe_files, trace_files or [None] * len(moe_files))]
    else:
        g = glob.glob(os.path.join(data, "moe_*.f32")) + glob.glob(os.path.join(data, "moe_*.bin"))
        # moe_<X>.<ext> pairs with trace_<X>.txt (pred_data.sh: moe_0/trace_0; window 4: moe_hard_b0/trace_hard_b0)
        files = []
        for f in sorted(g, key=os.path.basename):
            x = os.path.basename(f)[len("moe_"):-len(os.path.splitext(f)[1])]
            files.append((f, os.path.join(data, f"trace_{x}.txt")))
        if max_prompts:
            files = files[:max_prompts]
    ids = []
    for f, trf in files:
        if not trf:
            x = os.path.basename(f)[len("moe_"):-len(os.path.splitext(f)[1])]
            trf = os.path.join(os.path.dirname(f) or ".", f"trace_{x}.txt")
        if not os.path.exists(f) or not os.path.exists(trf):
            print(f"skip {os.path.basename(f)}: missing moe/trace pair ({trf})", file=sys.stderr)
            continue
        m = np.memmap(f, dtype=np.float32, mode="r")
        with open(trf) as fh:
            hdr = fh.readline().split()
            nt = int(hdr[1])
            nl = int(hdr[2]) if len(hdr) > 2 else L
            rows = []
            for _ in range(nt * nl):
                toks = fh.readline().split()
                if len(toks) != K + 1:  # "<K> <id0..idK-1>" (Qwen ps5lm-trace-txt/1)
                    raise ValueError(f"bad trace row in {trf}: {toks[:4]}...")
                rows.append(list(map(int, toks[1:])))
            tr = np.array(rows, dtype=np.int32).reshape(nt, nl, K)
        T = min(m.size // (nl * HID), nt)
        if T <= 0:
            print(f"skip {os.path.basename(f)}: empty", file=sys.stderr)
            continue
        X = np.array(m[: T * nl * HID]).reshape(T, nl, HID)
        stem = os.path.splitext(os.path.basename(f))[0]
        ids.append((stem, X, tr[:T], nl))
        print(f"{stem}: {T} tokens x {nl} layers ({X.nbytes / 2**20:.0f} MiB f32)", flush=True)
    if not ids:
        sys.exit("no usable moe/trace pairs")
    # a single capture file: token-level held-out (first half trains, last half scores)
    if len(ids) == 1 and ids[0][1].shape[0] >= 16:
        stem, X, tr, nl = ids[0]
        h = X.shape[0] // 2
        ids = [(stem + ":train", X[:h], tr[:h], nl), (stem + ":test", X[h:], tr[h:], nl)]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", help="dir with moe_*.f32/.bin + trace_*.txt")
    ap.add_argument("--moe", action="append", help="explicit moe dump file (pair with --trace, same order)")
    ap.add_argument("--trace", action="append", help="explicit trace file")
    ap.add_argument("--router-st", help="safetensors with gate.weight + e_score_correction_bias")
    ap.add_argument("--router-dir", help="dir with gate_{l}.* + bias_{l}.f32")
    ap.add_argument("--test", type=int, default=3, help="prompts held out (the last N by index)")
    ap.add_argument("--lams", default="0.003,0.01,0.03,0.1,0.3")
    ap.add_argument("--depth", default="1,2")
    ap.add_argument("--export")
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if not a.data and not a.moe:
        ap.error("data dir or --moe required (or --self-test)")
    if a.moe and not a.trace:
        ap.error("--moe files need matching --trace files (same order)")
    if not a.router_st and not a.router_dir:
        ap.error("one of --router-st / --router-dir required")

    ids = load_data(a.data, a.max_prompts, a.moe, a.trace)
    if not ids:
        sys.exit("no usable moe/trace pairs")
    if len({i[3] for i in ids}) > 1:
        sys.exit(f"inconsistent layer counts {sorted({i[3] for i in ids})} across the moe files")
    nl0 = ids[0][3]
    layers = set(range(FIRST_REAL_LAYER, FIRST_REAL_LAYER + nl0))
    Wd, Bd = load_st(a.router_st, layers) if a.router_st else load_dir(a.router_dir, layers)
    # re-key real layers (3..44) -> engine-local index 0..41 (matches the moe/trace dumps)
    W, B = {}, {}
    for l in range(nl0):
        rl = l + FIRST_REAL_LAYER
        W[l] = Wd.get(rl, np.zeros((E, HID)))
        B[l] = Bd.get(rl, np.zeros(E))
        if rl not in Wd:
            print(f"note: no router for real layer {rl} -> zeros", file=sys.stderr)

    n = len(ids)
    if any(str(ids[j][0]).endswith(":test") for j in range(n)):
        # single-capture in-file split: first half trains, second half is the held-out
        train = [j for j in range(n) if str(ids[j][0]).endswith(":train")]
        test = [j for j in range(n) if str(ids[j][0]).endswith(":test")]
    else:
        train = list(range(max(0, n - a.test)))
        test = list(range(max(0, n - a.test), n))
    ntr = sum(ids[j][1].shape[0] for j in train)
    nte = sum(ids[j][1].shape[0] for j in test)
    ram = n * ids[0][1].shape[0] * nl0 * HID * 4 / 2**30
    print(f"train {ntr} tokens, test {nte} tokens, ~{ram:.1f} GiB f32 in RAM "
          f"(engine must be stopped)", flush=True)

    lams = [float(x) for x in a.lams.split(",")]
    depths = [int(x) for x in a.depth.split(",")]
    I = np.eye(HID)
    for D in depths:
        tot = {"R0": [], **{lam: [] for lam in lams}}
        best_count = {lam: 0 for lam in lams}
        print(f"\n=== depth {D} (precision@{K}) ===")
        for l in range(nl0 - D):
            Wt = W[l + D]
            bt = B[l + D]
            Xtr = (np.concatenate([ids[j][1][:, l] for j in train]).astype(np.float64) if train
                   else np.zeros((0, HID), np.float64))
            Ztr = (np.concatenate([ids[j][1][:, l + D] for j in train]).astype(np.float64) @ Wt.T + bt) if train \
                else np.zeros((0, E), np.float64)
            Xte = (np.concatenate([ids[j][1][:, l] for j in test]).astype(np.float64) if test
                   else np.zeros((0, HID), np.float64))
            Rte = (np.concatenate([ids[j][2][:, l + D] for j in test]) if test
                   else np.zeros((0, K), np.int32))
            G = Xtr.T @ Xtr
            Bm = Xtr.T @ (Ztr - Xtr @ Wt.T - bt)
            tr_ = np.trace(G) / HID
            res = {"R0": prec(Wt, bt, Xte, Rte)}
            Ms = {}
            for lam in lams:
                M = (np.linalg.solve(G + lam * tr_ * I, Bm) if Xtr.shape[0]
                     else np.zeros((HID, E)))
                Ms[lam] = M
                res[lam] = prec(Wt + M.T, bt, Xte, Rte)
            for k, v in res.items():
                tot[k].append(v)
            bl = max(lams, key=lambda x: res[x])
            best_count[bl] += 1
            print(f"layer {l:2d} -> {l + D:2d} (real {l + 3 + D:2d}): R0 {res['R0']:.3f} " +
                  " ".join(f"{lam:g}:{res[lam]:.3f}" for lam in lams), flush=True)
        print(f"depth {D} mean precision@{K}: " +
              " ".join(f"{k}: {np.nanmean(v):.4f}" for k, v in tot.items()), flush=True)
        print(f"depth {D} best lambda per layer: {best_count}", flush=True)
        if a.export:
            lam = max(lams, key=lambda x: np.nanmean(tot[x]))
            print(f"export: depth {D} lambda {lam} refit on ALL prompts -> {a.export}", flush=True)
            os.makedirs(a.export, exist_ok=True)
            for l in range(nl0 - D):
                Wt = W[l + D]
                bt = B[l + D]
                Xa = np.concatenate([ids[j][1][:, l] for j in range(n)]).astype(np.float64)
                Za = np.concatenate([ids[j][1][:, l + D] for j in range(n)]).astype(np.float64) @ Wt.T + bt
                G = Xa.T @ Xa
                M = np.linalg.solve(G + lam * np.trace(G) / HID * I, Xa.T @ (Za - Xa @ Wt.T - bt))
                P = (Wt + M.T).astype(np.float32)
                to_bf16(P).tofile(os.path.join(a.export, f"pred_d{D}_l{l + FIRST_REAL_LAYER}.bf16"))
            print(f"depth {D} exported {nl0 - D} matrices [E={E}][HID={HID}] bf16, "
                  f"l{FIRST_REAL_LAYER}..l{FIRST_REAL_LAYER + nl0 - 1 - D} (real source layers)", flush=True)
    print("done")


# ---------------------------------------------------------------- self-test


def _write_st(path, W, B, dt_name):
    dt = {"F16": np.float16, "F32": np.float32, "BF16": np.float16 if not hasattr(np, "bfloat16") else np.bfloat16}[dt_name]
    hdr = {}
    body = b""
    for l in range(len(W)):
        for nm, arr in ((f"model.language_model.layers.{l}.mlp.gate.weight", W[l]),
                        (f"model.language_model.layers.{l}.mlp.e_score_correction_bias", B[l])):
            raw = arr.astype(dt).tobytes()
            hdr[nm] = {"dtype": dt_name, "shape": list(arr.shape),
                        "data_offset": len(body), "data_len": len(raw)}
            body += raw
    js = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        f.write(body)


def self_test():
    """Synthetic random data (owner rule: this tool may only be unit-tested without the console)."""
    np.random.seed(7)
    Lt, HId, Et, Kt = 6, 32, 16, 4
    global L, HID, E, K, N_GROUP, TOPK_GROUP
    L, HID, E, K = Lt, HId, Et, Kt
    W = [np.random.randn(E, HID) * 0.2 for _ in range(L)]
    B = [np.random.randn(E) * 0.3 for _ in range(L)]
    # smooth cross-layer signal so the ridge can learn: x_{l+1} = tanh(x_l A + eps)
    A = np.random.randn(HID, HID) * 0.1
    Ts = 8
    Xs, traces = [], []
    for p in range(4):
        x = np.random.randn(Ts, HID).astype(np.float32)
        Xl = np.zeros((Ts, L, HID), dtype=np.float32)
        tr = np.zeros((Ts, L, Kt), dtype=np.int32)
        for l in range(L):
            Xl[:, l] = x
            tr[:, l] = select(W[l], B[l], x)
            x = np.tanh(x.astype(np.float64) @ A + np.random.randn(Ts, HID) * 0.05).astype(np.float32)
        Xs.append(Xl)
        traces.append(tr)
    d = tempfile.mkdtemp(prefix="fitpred_glm_")
    for p, (X, tr) in enumerate(zip(Xs, traces)):
        X.tofile(os.path.join(d, f"moe_{p}.f32"))
        with open(os.path.join(d, f"trace_{p}.txt"), "w") as f:
            f.write(f"ps5lm-trace-txt/1 {len(X)} {L} {E}\n")
            for t in range(len(X)):
                for l in range(L):
                    f.write(f"{K} " + " ".join(map(str, tr[t, l])) + "\n")
    st = os.path.join(d, "routers.safetensors")
    _write_st(st, W, B, "F16")
    Wl, Bl = load_st(st, set(range(L)))
    assert all(l in Wl for l in range(L)) and all(l in Bl for l in range(L)), "safetensors reader"
    assert np.allclose(Wl[0], W[0], atol=1e-3), "fp16 round trip"
    ids = load_data(d)
    assert len(ids) == 4 and ids[0][1].shape == (Ts, L, HID)
    # tiny fit: one depth, two lambdas, small eye
    I = np.eye(HID)
    lams = [0.1, 0.3]
    Xtr = np.concatenate([ids[j][1][:, 0] for j in range(2)]).astype(np.float64)
    Ztr = np.concatenate([ids[j][1][:, 1] for j in range(2)]).astype(np.float64) @ W[1].T + B[1]
    Xte = np.concatenate([ids[j][1][:, 0] for j in range(2, 4)]).astype(np.float64)
    Rte = np.concatenate([ids[j][2][:, 1] for j in range(2, 4)])
    G = Xtr.T @ Xtr
    p0 = prec(W[1], B[1], Xte, Rte)
    out = os.path.join(d, "out")
    os.makedirs(out, exist_ok=True)
    ls = 0  # source layer of this fit (the export names it by real layer ls + FIRST_REAL_LAYER)
    for lam in lams:
        M = np.linalg.solve(G + lam * np.trace(G) / HID * I, Xtr.T @ (Ztr - Xtr @ W[1].T - B[1]))
        P = W[1] + M.T
        pn = prec(P, B[1], Xte, Rte)
        assert np.isfinite(pn), "precision finite"
        to_bf16(P.astype(np.float32)).tofile(os.path.join(out, f"pred_d1_l{ls + FIRST_REAL_LAYER}.bf16"))
    assert os.path.getsize(os.path.join(out, f"pred_d1_l{FIRST_REAL_LAYER}.bf16")) == E * HID * 2, "export size [E][HID] bf16"
    rd = from_bf16(np.fromfile(os.path.join(out, f"pred_d1_l{FIRST_REAL_LAYER}.bf16"), dtype=np.uint16)).reshape(E, HID)
    rel = np.max(np.abs(rd.astype(np.float64) - P)) / max(1e-9, np.max(np.abs(P)))
    assert rel < 0.01, f"bf16 round trip (rel {rel:.4f})"
    print(f"self-test OK (R0 precision {p0:.3f}; export [E][HID] bf16 checked, rel {rel:.4f})")


if __name__ == "__main__":
    main()
