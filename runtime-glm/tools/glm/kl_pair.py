"""Compare two fp16 logit dumps ([N][154880], glm_*decode --ids-file --dump): per-position KL(ref || test) on the full
softmax, top-1 agreement, max |logit diff|. A test dump made with --prefill N holds rows N-1.. of the reference:
--offset N-1 aligns it. Gate (optional): exit 1 when mean KL > --max-kl or top-1 < --min-top1.

  python3 kl_pair.py REF.f16 TEST.f16 [--offset K] [--max-kl 1e-3] [--min-top1 0.99]
"""
import argparse, sys
import numpy as np

V = 154880
ap = argparse.ArgumentParser()
ap.add_argument("ref"); ap.add_argument("test")
ap.add_argument("--offset", type=int, default=0, help="test row 0 = reference row OFFSET")
ap.add_argument("--max-kl", type=float, default=None); ap.add_argument("--min-top1", type=float, default=None)
a = ap.parse_args()
r = np.memmap(a.ref, dtype=np.float16, mode="r").reshape(-1, V)
t = np.memmap(a.test, dtype=np.float16, mode="r").reshape(-1, V)
n = min(len(t), len(r) - a.offset)
if n <= 0: sys.exit(f"no overlapping rows (ref {len(r)}, test {len(t)}, offset {a.offset})")
kl, agree, mdiff = np.zeros(n), np.zeros(n, bool), np.zeros(n)
for i in range(n):
    x = r[a.offset + i].astype(np.float64); y = t[i].astype(np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        kl[i] = np.inf; continue
    lp = x - x.max(); lp -= np.log(np.exp(lp).sum())
    lq = y - y.max(); lq -= np.log(np.exp(lq).sum())
    kl[i] = float((np.exp(lp) * (lp - lq)).sum())
    agree[i] = x.argmax() == y.argmax()
    mdiff[i] = float(np.abs(x - y).max())
w = int(np.argmax(kl))
print(f"rows {n} (ref offset {a.offset}): mean KL {kl.mean():.3e}  max KL {kl.max():.3e} @ {a.offset + w}  "
      f"top-1 {agree.mean() * 100:.2f}% ({int((~agree).sum())} differ)  max |dlogit| {mdiff.max():.4f}  "
      f"rows bit-identical {int((mdiff == 0).sum())}/{n}")
bad = (a.max_kl is not None and not kl.mean() <= a.max_kl) or (a.min_top1 is not None and agree.mean() < a.min_top1)
print("GATE", "FAIL" if bad else "PASS" if (a.max_kl is not None or a.min_top1 is not None) else "-")
sys.exit(1 if bad else 0)
