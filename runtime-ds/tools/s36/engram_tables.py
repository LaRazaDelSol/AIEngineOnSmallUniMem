"""S36: export DeepSeek's Engram n-gram hash tables (inference/engram.py) for the C++ engine.

  python3 engram_tables.py TOKENIZER_JSON OUT.bin
Writes little-endian: u32 magic 'ENG1', u32 vocab, u32 n_layers(2), u32 max_ngram(4), u32 n_heads(8), i32 pad_id,
  i32 token_map[vocab], i64 multipliers[2][4], i64 primes[2][3][8], i64 offsets[2][24]
Same construction as engram.py (build_compressed_token_map, compute_hash_multipliers, EngramLayout.from_args) with
config.json values; asserts the compressed vocab size 99092 like NgramHashState does.
"""
import struct, sys

import numpy as np
from tokenizers import Regex, Tokenizer, normalizers

LAYERS, MAXN, HEADS, ENG_VOCAB, CVOCAB, PAD = (1, 14), 4, 8, 16000000, 99092, 2


def isprime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):  # deterministic for n < 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


tok = Tokenizer.from_file(sys.argv[1])
sentinel = ""
norm = normalizers.Sequence([
    normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
    normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
    normalizers.Strip(), normalizers.Replace(sentinel, " "),
])
V = tok.get_vocab_size(with_added_tokens=True)
key_to_new, lookup = {}, [0] * V
for t in range(V):
    text = tok.decode([t], skip_special_tokens=False)
    if "�" in text:
        key = tok.id_to_token(t)
    else:
        n = norm.normalize_str(text)
        key = n if n else text
    nid = key_to_new.get(key)
    if nid is None:
        nid = key_to_new[key] = len(key_to_new)
    lookup[t] = nid
assert len(key_to_new) == CVOCAB, (len(key_to_new), CVOCAB)

bound = max(1, (np.iinfo(np.int64).max // CVOCAB) // 2)
mult = [np.random.default_rng(10007 * l).integers(0, bound, size=(MAXN,), dtype=np.int64) * 2 + 1 for l in LAYERS]
primes, seen = [], set()
for _ in LAYERS:
    per = []
    for _ in range(MAXN - 1):
        cur, sizes = ENG_VOCAB - 1, []
        for _ in range(HEADS):
            c = cur + 1
            while not isprime(c) or c in seen:
                c += 1
            seen.add(c)
            sizes.append(c)
            cur = c
        per.append(sizes)
    primes.append(per)
offs = [np.cumsum([0] + [p for pn in layer for p in pn][:-1]) for layer in primes]

with open(sys.argv[2], "wb") as f:
    f.write(struct.pack("<4sIIIIi", b"ENG1", V, len(LAYERS), MAXN, HEADS, lookup[PAD]))
    f.write(np.asarray(lookup, dtype="<i4").tobytes())
    f.write(np.asarray(mult, dtype="<i8").tobytes())
    f.write(np.asarray(primes, dtype="<i8").tobytes())
    f.write(np.asarray(offs, dtype="<i8").tobytes())
print(f"vocab {V}, compressed {len(key_to_new)}, pad {lookup[PAD]}, primes[0][0][:3] {primes[0][0][:3]}, "
      f"table rows {[int(o[-1]) + p[-1][-1] for o, p in zip(offs, primes)]}")
