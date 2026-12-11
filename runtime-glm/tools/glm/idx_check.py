"""GLM DSA indexer selection checker (peer task, 2026-11-17 — closes GLM53-ADVERSARIAL-2026-11-17 A3).

Recomputes the pinned-modeling indexer selection (glm5_next_modeling.py @59cbf794) from the engine's
own --dump-idx data and reports exact set equality per position:

  q [32,128]   = wq_b(q_resid)                       (pre 1/sqrt(128) scale)
  w [32]       = weights_proj(x)                     (pre 1/sqrt(32) scale)
  keys [P,128] = the completed pooled keys exactly as the SCORE shader reads them (f32; the
                 C4 int8 path dequantized) — pool p = positions 4p..4p+3 (engine: no padding)
  sel [cnt]    = the engine's final selection list (expanded pools + appended tail) = what
                 glm_attn consumes

  pool_score[p] = sum_h  w[h]*32**-0.5 * relu( (q @ keys[p]) * 128**-0.5 )      (f32, modeling)
  select_k  = min(index_topk // index_kpool, P) = min(512, P)
  expected  = { 4p+j : p in topk(pool_score, select_k), j in 0..3 }  ∪  { 4*floor(pos/4) .. pos } (tail)

Ties: the engine's tiled f32 score sum can flip two pools within roundoff of each other; a differing
pool is a TRUE mismatch only if its score gap to the selection boundary exceeds --eps (relative).
Exit 0 iff zero true mismatches.

  python idx_check.py DUMP_FILE [--eps 1e-4] [--topk-pools 512] [--max-report 10]
"""
import argparse
import struct

import numpy as np


def load_dump(path):
    with open(path, "rb") as f:
        magic = f.readline()
        if magic != b"ps5lm-idx-dump/1\n":
            raise SystemExit(f"bad magic: {magic!r}")
        L, n = map(int, f.readline().split())
        recs = []
        for _ in range(n):
            pos, P, cnt = struct.unpack("<III", f.read(12))
            q = np.frombuffer(f.read(32 * 128 * 4), dtype=np.float32).reshape(32, 128)
            w = np.frombuffer(f.read(32 * 4), dtype=np.float32)
            keys = np.frombuffer(f.read(P * 128 * 4), dtype=np.float32).reshape(P, 128)
            sel = np.frombuffer(f.read(cnt * 4), dtype=np.int32)
            recs.append((pos, q, w, keys, sel))
    return L, recs


def expected_set(pos, keys, q, w, topk_pools=512):
    P = keys.shape[0]
    # modeling: scores = relu( (q.float() @ keys.float().T) * 1/sqrt(128) );  pool score = sum_h w_h/sqrt(32) * that
    sc = np.maximum((q @ keys.T) * (128 ** -0.5), 0.0).astype(np.float32)  # [32, P]
    pool_sc = (sc * (w * 32 ** -0.5).astype(np.float32)[:, None]).sum(0)   # [P]
    k = min(topk_pools, P)
    sel_pools = np.argsort(-pool_sc, kind="stable")[:k]
    pos_set = {4 * p + j for p in sel_pools for j in range(4)}
    pos_set.update(range(4 * (pos // 4), pos + 1))            # the current incomplete pool (tail <= 3)
    return pos_set, pool_sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--eps", type=float, default=1e-4, help="relative score gap below which a boundary flip counts as a tie")
    ap.add_argument("--topk-pools", type=int, default=512, help="index_topk // index_kpool (2048 // 4)")
    ap.add_argument("--max-report", type=int, default=10)
    a = ap.parse_args()

    L, recs = load_dump(a.dump)
    n_exact = n_tie = n_mis = 0
    worst_gap = 0.0
    reported = 0
    for pos, q, w, keys, sel in recs:
        pos_set, pool_sc = expected_set(pos, keys, q, w, a.topk_pools)
        eng = set(int(x) for x in sel)
        if eng == pos_set:
            n_exact += 1
            continue
        diff = eng ^ pos_set
        # tie test: every differing pool must sit within eps of the selection boundary
        if len(pool_sc) and len(eng) or len(pos_set):
            k = min(a.topk_pools, len(pool_sc))
            if k < len(pool_sc):
                boundary = float(np.partition(pool_sc, len(pool_sc) - k)[len(pool_sc) - k - 1])  # the k-th largest
            else:
                boundary = float(min(pool_sc)) if len(pool_sc) else 0.0
            gaps = []
            for x in diff:
                p = x // 4
                if p < len(pool_sc):
                    gaps.append(abs(pool_sc[p] - boundary))
            rel = max(gaps) / max(1e-30, abs(boundary)) if gaps else 1.0
            if rel <= a.eps:
                n_tie += 1
                worst_gap = max(worst_gap, rel)
            else:
                n_mis += 1
                if reported < a.max_report:
                    reported += 1
                    both = sorted(eng & pos_set)
                    print(f"MISMATCH pos {pos}: |diff|={len(diff)} max_rel_gap={rel:.2e} "
                          f"engine-only={sorted(eng - pos_set)[:8]} model-only={sorted(pos_set - eng)[:8]}")
    n = len(recs)
    print(f"layer {L}: {n} positions — exact {n_exact}, tie-flips {n_tie} (max rel gap {worst_gap:.2e}), "
          f"TRUE MISMATCHES {n_mis}")
    raise SystemExit(1 if n_mis else 0)


def self_test():
    """Synthetic dump: the checker must find zero true mismatches; a tampered pool must be caught."""
    import os
    import tempfile
    np.random.seed(3)
    d = tempfile.mkdtemp(prefix="idx_check_")
    path = os.path.join(d, "idx.bin")
    f = open(path, "wb")
    f.write(b"ps5lm-idx-dump/1\n")
    N = 5
    f.write(b"3 " + str(N).encode() + b"\n")
    rec_off, key_off = [], []
    for i in range(N):
        pos = 2100 + i * 7   # P = 525..526 > 512 so the topk boundary is exercised
        P = (pos + 1) // 4 if (pos + 1) % 4 == 0 else pos // 4
        q = np.random.randn(32, 128).astype(np.float32) * 0.3
        w = np.random.randn(32).astype(np.float32)
        keys = np.random.randn(P, 128).astype(np.float32)
        _, pool_sc = expected_set(pos, keys, q, w)
        k = min(512, P)
        sel_pools = np.argsort(-pool_sc, kind="stable")[:k]
        sel = sorted({4 * p + j for p in sel_pools for j in range(4)}
                     | {4 * (pos // 4) + j for j in range(pos % 4 + 1)})
        rec_off.append(f.tell())
        f.write(struct.pack("<III", pos, P, len(sel)))
        f.write(q.tobytes()); f.write(w.tobytes())
        key_off.append(f.tell())
        f.write(keys.tobytes())
        f.write(np.array(sel, dtype=np.int32).tobytes())
    f.close()
    assert main_argv([path, "--max-report", "5"]) == 0, "synthetic dump must be all-exact"
    # tamper: amplify a pool OUT of the selection so the checker selects it but the dumped sel lacks it
    f = open(path, "r+b")
    f.seek(rec_off[0])
    pos0, P0, cnt0 = struct.unpack("<III", f.read(12))
    q0 = np.frombuffer(f.read(32 * 128 * 4), dtype=np.float32).reshape(32, 128).copy()
    w0 = np.frombuffer(f.read(32 * 4), dtype=np.float32).copy()
    key0 = np.frombuffer(f.read(P0 * 128 * 4), dtype=np.float32).reshape(P0, 128).copy()
    sel0 = set(np.frombuffer(f.read(cnt0 * 4), dtype=np.int32).tolist())
    f.close()
    pstar = next(p for p in range(P0) if 4 * p not in sel0)
    # make the tampered pool's score unambiguously dominant, whatever the random weight signs are:
    # scale its keys so the checker's pool score for it becomes a large positive value
    sc = np.maximum((q0 @ key0[pstar]) * (128 ** -0.5), 0.0)
    s_orig = float((sc * (w0 * 32 ** -0.5)).sum())
    if abs(s_orig) < 1e-4:
        key0[pstar] = 5.0  # constant key: score = sum_h w_h relu(5 q_h) — positive for any sign pattern with relu mass
    else:
        key0[pstar] *= 50.0 if s_orig > 0 else -50.0
    f = open(path, "r+b")
    f.seek(key_off[0] + pstar * 512)
    key0[pstar].tofile(f)
    f.close()
    assert main_argv([path, "--max-report", "5"]) == 1, "tampered pool must be a true mismatch"
    print("idx_check self-test OK (all-exact + tamper caught)")


def main_argv(argv):
    import sys as _s
    old = _s.argv
    _s.argv = ["idx_check.py"] + argv
    try:
        main()
    except SystemExit as e:
        return int(e.code or 0)
    finally:
        _s.argv = old
    return 0


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        self_test()
        sys.exit(0)
    main()
