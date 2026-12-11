"""S36: the Engram rows one token sequence hashes to, read from the local table (ngram_embedding.safetensors), saved as
npz for the the reference workstation reference (ref_ds41.py --engram-rows). Same hashing as engram.py / ds_engine.hpp.

  python3 engram_rows.py ids.txt ds_engram_tables.bin ngram_embedding.safetensors out.npz
"""
import json, struct, sys

import numpy as np

ids_p, tab_p, eng_p, out_p = sys.argv[1:5]
tb = open(tab_p, "rb").read()
V = struct.unpack_from("<I", tb, 4)[0]
pad = struct.unpack_from("<i", tb, 20)[0]
o = 24
tmap = np.frombuffer(tb, "<i4", V, o); o += 4 * V
mult = np.frombuffer(tb, "<i8", 8, o).reshape(2, 4); o += 64
primes = np.frombuffer(tb, "<i8", 48, o).reshape(2, 3, 8); o += 384
offs = np.frombuffer(tb, "<i8", 48, o).reshape(2, 24)
ids = [int(x) for x in open(ids_p).read().split(",") if x.strip()]
c = [int(tmap[t]) for t in ids]

f = open(eng_p, "rb")
hn = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(hn))
out = {}
for li, layer in enumerate((1, 14)):
    rows = set()
    for p in range(len(c)):
        t = [pad if p - s < 0 else c[p - s] for s in range(4)]
        roll = t[0] * int(mult[li, 0])
        col = 0
        for i in range(1, 4):
            roll ^= t[i] * int(mult[li, i])
            for hh in range(8):
                rows.add(roll % int(primes[li, i - 1, hh]) + int(offs[li, col]))
                col += 1
    rows = sorted(rows)
    w = np.empty((len(rows), 256), np.uint8)
    s = np.empty((len(rows), 8), np.uint8)
    wb = 8 + hn + hdr[f"layers.{layer}.engram.embed.weight"]["data_offsets"][0]
    sb = 8 + hn + hdr[f"layers.{layer}.engram.embed.scale"]["data_offsets"][0]
    for j, r in enumerate(rows):
        f.seek(wb + r * 256); w[j] = np.frombuffer(f.read(256), np.uint8)
        f.seek(sb + r * 8); s[j] = np.frombuffer(f.read(8), np.uint8)
    out[f"ids{layer}"] = np.asarray(rows, np.int64)
    out[f"w{layer}"] = w
    out[f"s{layer}"] = s
np.savez(out_p, **out)
print({k: v.shape for k, v in out.items()})
