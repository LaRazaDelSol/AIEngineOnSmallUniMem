#!/usr/bin/env python3
"""Build ds41_engram_meta.bin (~518 KiB) for runtime-ds41 EngramStreamer.

Matches deepseek-ai/DeepSeek-V4.1-Flash-1214 inference/engram.py bit-for-bit.
"""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import re
import struct
import unicodedata
import numpy as np
from tokenizers import Regex, Tokenizer, normalizers


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    r = math.isqrt(n)
    i = 5
    while i <= r:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def find_next_prime(start: int, seen: set[int]) -> int:
    c = start + 1
    while not is_prime(c) or c in seen:
        c += 1
    return c


def build_engram_meta(meta_dir: Path, out_path: Path) -> None:
    cfg = json.loads((meta_dir / "config.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(meta_dir / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()

    vocab_size = int(cfg.get("vocab_size", 129280))
    tok_vocab = tok.get_vocab_size(with_added_tokens=True)
    n_tok = min(vocab_size, tok_vocab)
    layer_ids = tuple(int(x) for x in cfg.get("engram_layer_ids", [1, 14]))
    max_ngram = int(cfg.get("engram_max_ngram_size", 4))
    n_heads = int(cfg.get("engram_n_heads", 8))
    engram_vocab = int(cfg.get("engram_vocab_size", 16000000))
    pad_tok_id = int(cfg.get("engram_pad_token_id", cfg.get("engram_pad_id", 2)))
    expected_comp = int(cfg.get("engram_compressed_vocab_size", 99092))

    sentinel = "\ue000"
    rust_norm = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    ws_re = re.compile(r"[ \t\r\n]+")
    def _normalize(s: str) -> str:
        if hasattr(rust_norm, "normalize_str"):
            return rust_norm.normalize_str(s)
        s = unicodedata.normalize("NFKC", s)
        s = unicodedata.normalize("NFD", s)
        s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
        s = s.lower()
        s = ws_re.sub(" ", s)
        return " " if s == " " else s.strip()

    key_to_new: dict[str, int] = {}
    lookup = np.zeros(vocab_size, dtype=np.int32)
    for tid in range(n_tok):
        text = tok.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(tid) or f"<unk:{tid}>"
        else:
            normalized = _normalize(text)
            key = normalized if normalized else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid

    comp_vocab = len(key_to_new)
    pad_id = int(lookup[pad_tok_id])
    if comp_vocab != expected_comp:
        print(f"[warn] compressed vocab={comp_vocab}, config expected={expected_comp} (tok_vocab={tok_vocab})")
    lookup[n_tok:] = pad_id

    max_long = np.iinfo(np.int64).max
    mult_bound = max(1, (max_long // comp_vocab) // 2)
    multipliers = np.zeros((2, 4), dtype=np.int64)
    for li, lid in enumerate(layer_ids):
        gen = np.random.default_rng(10007 * lid)
        vals = gen.integers(low=0, high=mult_bound, size=(max_ngram,), dtype=np.int64)
        multipliers[li] = vals * 2 + 1

    primes = np.zeros((2, 3, 8), dtype=np.uint64)
    offsets = np.zeros((2, 24), dtype=np.uint64)
    seen: set[int] = set()
    for li in range(len(layer_ids)):
        flat = []
        for ng in range(max_ngram - 1):
            cur = engram_vocab - 1
            for h in range(n_heads):
                cur = find_next_prime(cur, seen)
                seen.add(cur)
                primes[li, ng, h] = cur
                flat.append(cur)
        offsets[li] = np.cumsum([0, *flat[:-1]], dtype=np.uint64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sIIII", b"DS41EMET", vocab_size, comp_vocab, pad_id, 0))
        f.write(multipliers.tobytes())
        f.write(primes.tobytes())
        f.write(offsets.tobytes())
        f.write(lookup.tobytes())
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} B, comp_vocab={comp_vocab}, pad_id={pad_id})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    build_engram_meta(Path(args.meta_dir), Path(args.out))


if __name__ == "__main__":
    main()
