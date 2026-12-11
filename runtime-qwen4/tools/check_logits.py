"""Compare GPU engine dumped logits (.f32) against CPU oracle (.npz) for Qwen4-35B-A3B."""
import json, os, sys
import numpy as np

if len(sys.argv) < 3:
    sys.exit("usage: check_logits.py REF_NPZ GPU_F32 [TOKENIZER_JSON]")

ref = np.load(sys.argv[1])["logits"].astype(np.float64)
gpu = np.fromfile(sys.argv[2], dtype=np.float32).astype(np.float64)
assert ref.shape == gpu.shape, f"shape mismatch: {ref.shape} vs {gpu.shape}"

def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)

p = softmax(ref)
q = softmax(gpu)
kl = float(np.sum(p * (np.log(np.clip(p, 1e-30, 1.0)) - np.log(np.clip(q, 1e-30, 1.0)))))
cos = float(np.dot(ref, gpu) / (np.linalg.norm(ref) * np.linalg.norm(gpu) + 1e-12))
max_diff = float(np.max(np.abs(ref - gpu)))
mae = float(np.mean(np.abs(ref - gpu)))

rv = {}
if len(sys.argv) > 3 and os.path.exists(sys.argv[3]):
    rv = {i: s for s, i in json.load(open(sys.argv[3]))["model"]["vocab"].items()}

r_top = np.argsort(-ref)[:5]
g_top = np.argsort(-gpu)[:5]
print(f"KL(ref||gpu)={kl:.6f}  cos={cos:.6f}  MAE={mae:.5f}  max_abs={max_diff:.5f}  top1_match={int(r_top[0] == g_top[0])}")
print("REF top5:", [(int(i), rv.get(int(i), ""), round(float(ref[i]), 3)) for i in r_top])
print("GPU top5:", [(int(i), rv.get(int(i), ""), round(float(gpu[i]), 3)) for i in g_top])
