"""Compare the engine's logits (glm_decode --ids-file F --dump X.f16: raw fp16 [T][154880]) with the reference
(ref_glm.py --out R.npy: fp16 [n_seq][T][154880], sequence 0). Prints per-position KL(ref || engine), top-1 of both,
and the means. The M1 bar: same top-1 on (nearly) every position and mean KL in the quantized pack's range
(yamz reports KLD 0.151 vs FP8 for this pack).

  python kl_glm.py ENGINE.f16 REF.npy [--tokenizer tokenizer.json]
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("engine")
ap.add_argument("ref")
ap.add_argument("--tokenizer", default=None)
a = ap.parse_args()
V = 154880
eng = np.fromfile(a.engine, dtype=np.float16).astype(np.float32)
assert eng.size % V == 0, eng.size
eng = eng.reshape(-1, V)
ref = np.load(a.ref)[0].astype(np.float32)
ref = ref[~np.isnan(ref).any(-1)]
T = min(len(eng), len(ref))
tok = None
if a.tokenizer:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)


def logsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


lr, le = logsm(ref[:T]), logsm(eng[:T])
kl = (np.exp(lr) * (lr - le)).sum(-1)
tr, te = ref[:T].argmax(-1), eng[:T].argmax(-1)
for t in range(T):
    d = lambda i: repr(tok.decode([int(i)])) if tok else str(int(i))
    print(f"pos {t:3d}  KL {kl[t]:8.4f}  ref {d(tr[t]):>14}  eng {d(te[t]):>14}  {'' if tr[t] == te[t] else '<-- differs'}")
print(f"positions {T}: mean KL {kl.mean():.4f}, max {kl.max():.4f}, top-1 agreement {np.mean(tr == te):.3f}")
