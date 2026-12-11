"""S36: PS5 engine logits vs the reference (ref_ds41.py), teacher-forced on the same ids.

  python kl_compare.py ref_logits.npy ps5_logits.f16 [--from N]
ref: npy fp16 [S, V]; ps5: raw fp16 [S, V] (ds_decode --dump). Reports per-position KL(ref || ps5) in nats (full vocab),
top-1 agreement, and the reference's top-1 rank in the PS5 distribution; --from skips the first N positions.
"""
import sys

import numpy as np

ref = np.load(sys.argv[1]).astype(np.float64)
V = ref.shape[1]
ps5 = np.fromfile(sys.argv[2], dtype=np.float16).astype(np.float64).reshape(-1, V)
n0 = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 0
S = min(len(ref), len(ps5))
kl, agree = [], 0
for i in range(n0, S):
    a, b = ref[i], ps5[i]
    la = a - a.max(); la -= np.log(np.exp(la).sum())
    lb = b - b.max(); lb -= np.log(np.exp(lb).sum())
    pa = np.exp(la)
    k = float((pa * (la - lb)).sum())
    kl.append(k)
    agree += int(a.argmax() == b.argmax())
    print(f"pos {i:4d}  KL {k:.4f}  top1 ref {int(a.argmax()):6d} ps5 {int(b.argmax()):6d}")
kl = np.array(kl)
print(f"positions {len(kl)}: mean KL {kl.mean():.4f}  median {np.median(kl):.4f}  max {kl.max():.4f}  "
      f"top-1 agreement {agree / len(kl):.3f}")
