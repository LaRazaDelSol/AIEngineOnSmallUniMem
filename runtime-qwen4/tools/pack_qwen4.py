"""Qwen4-35B-A3B: repack EXL3 local shards into PS5 engine layout:
  <prefix>.pack                 routed experts of layers 0..39 + layer 40 (MTP), 4 KiB-aligned slots
  <prefix>.txt                  'layer K2 slot base span' per expert layer (K2 = 2*K, or K2_gu:K2_dn)
  <prefix>.json                 metadata + exact per-size-class slot tensor layout (offsets asserted)
  <prefix>_trunk.safetensors    GPU-resident non-expert weights (trunk, shared experts, HC, PLE, lm_head, MTP)
  <prefix>_embed.safetensors    embed_tokens.{signs,trellis} (for /dev/ps5lowmem CPU-only tier, ~368 MiB)
  <prefix>_vision.safetensors   model.visual.* (streamed on demand into GPU scratch on image/video, ~534 MiB)
  ngram_embedding.safetensors   symlinked to SRC/ngram_embedding.safetensors (NVMe pread, ~2 KiB/token)

Supports both uniform and mixed per-layer / per-projection (gate/up != down) EXL3 checkpoints,
and assembles experts into canonical slot order (down | gate | up) even across shards.

Usage:
  python3 pack_qwen4.py SRC_DIR OUT_DIR PREFIX
"""
import json, os, re, struct, sys, time

EXPERTS_ONLY = "--experts-only" in sys.argv[1:]
ARGV = [a for a in sys.argv[1:] if a != "--experts-only"]
if len(ARGV) != 3:
    sys.exit("usage: pack_qwen4.py [--experts-only] SRC_DIR OUT_DIR PREFIX")

SRC, OUT, PREFIX = ARGV[0], ARGV[1], ARGV[2]
E, PAGE = 256, 4096
NUM_LAYERS = 40
MTP_LAYER = 40
LAYERS = list(range(NUM_LAYERS)) + [MTP_LAYER]

CANON_ORDER = [
    ("down", "suh"), ("down", "svh"), ("down", "mul1"), ("down", "trellis"),
    ("gate", "suh"), ("gate", "svh"), ("gate", "mul1"), ("gate", "trellis"),
    ("up", "suh"),   ("up", "svh"),   ("up", "mul1"),   ("up", "trellis"),
]
EXP_SIZES = {
    ("down", "suh"): 1024, ("down", "svh"): 4096, ("down", "mul1"): 4,
    ("gate", "suh"): 4096, ("gate", "svh"): 1024, ("gate", "mul1"): 4,
    ("up", "suh"):   4096, ("up", "svh"):   1024, ("up", "mul1"):   4,
}

RX_EXPERT = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(down|gate|up)_proj\.(trellis|suh|svh|mul1)$"
)
RX_MTP_EXPERT = re.compile(
    r"mtp\.layers\.0\.mlp\.experts\.(\d+)\.(down|gate|up)_proj\.(trellis|suh|svh|mul1)$"
)

idx_path = os.path.join(SRC, "model.safetensors.index.json")
idx = json.load(open(idx_path))["weight_map"]
shards = sorted({v for v in idx.values() if v != "ngram_embedding.safetensors"})
heads = {}
for s in shards:
    p = os.path.join(SRC, s)
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        heads[s] = (8 + n, json.loads(f.read(n)))
print(f"Loaded headers for {len(shards)} non-ngram shards: {shards}", flush=True)

exp_parts = {}
trunk_list, embed_list, vision_list = [], [], []

for s, (base0, h) in heads.items():
    for k, v in h.items():
        if k == "__metadata__" or idx.get(k) != s:
            continue
        a, b = base0 + v["data_offsets"][0], base0 + v["data_offsets"][1]
        m = RX_EXPERT.match(k)
        mm = RX_MTP_EXPERT.match(k) if not m else None
        if m:
            l, e, proj, kind = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
            exp_parts.setdefault((l, e), {})[(proj, kind)] = (s, a, b, v["shape"], v["dtype"])
        elif mm:
            l, e, proj, kind = MTP_LAYER, int(mm.group(1)), mm.group(2), mm.group(3)
            exp_parts.setdefault((l, e), {})[(proj, kind)] = (s, a, b, v["shape"], v["dtype"])
        elif k.startswith("model.visual."):
            if ".attn.qkv." not in k:
                vision_list.append((k, s, a, b, v["shape"], v["dtype"]))
        elif k.startswith("model.language_model.embed_tokens."):
            embed_list.append((k, s, a, b, v["shape"], v["dtype"]))
        else:
            trunk_list.append((k, s, a, b, v["shape"], v["dtype"]))

missing = [(l, e) for l in LAYERS for e in range(E) if (l, e) not in exp_parts]
assert not missing, f"{len(missing)} experts missing, first {missing[:5]}"

spans, tmpl_of = {}, {}
K2_gu, K2_dn, span_len = {}, {}, {}

for l in LAYERS:
    l_lens, l_kgu, l_kdn = set(), set(), set()
    for e in range(E):
        parts = exp_parts[(l, e)]
        assert len(parts) == 12, f"({l},{e}): expected 12 tensors, got {len(parts)}"
        ordered = []
        off = 0
        tmpl = []
        for pk in CANON_ORDER:
            s, a, b, shape, dt = parts[pk]
            sz = b - a
            if pk in EXP_SIZES:
                assert sz == EXP_SIZES[pk], f"({l},{e}) {pk}: expected {EXP_SIZES[pk]}B, got {sz}B"
            ordered.append((s, a, sz))
            tmpl.append((pk[0], pk[1], off, sz, shape, dt))
            off += sz
        kd = int(round(2 * parts[("down", "trellis")][3][2] / 16))
        kg = int(round(2 * parts[("gate", "trellis")][3][2] / 16))
        ku = int(round(2 * parts[("up", "trellis")][3][2] / 16))
        assert kg == ku, f"({l},{e}): gate K2={kg} != up K2={ku}"
        assert parts[("down", "trellis")][2] - parts[("down", "trellis")][1] == 65536 * kd
        assert parts[("gate", "trellis")][2] - parts[("gate", "trellis")][1] == 65536 * kg
        assert parts[("up", "trellis")][2] - parts[("up", "trellis")][1] == 65536 * ku
        assert off == 15372 + 65536 * (kd + 2 * kg)
        s0, a0, _ = ordered[0]
        contig = all(s == s0 and a == a0 + t[2] for (s, a, _), t in zip(ordered, tmpl))
        spans[(l, e)] = (s0, a0, off) if contig else ordered
        key_cls = f"{kg}:{kd}"
        assert tmpl_of.setdefault(key_cls, tmpl) == tmpl, f"({l},{e}): template mismatch for {key_cls}"
        l_lens.add(off)
        l_kgu.add(kg)
        l_kdn.add(kd)
    assert len(l_lens) == 1 and len(l_kgu) == 1 and len(l_kdn) == 1, f"layer {l}: mixed expert sizes"
    span_len[l] = l_lens.pop()
    K2_gu[l] = l_kgu.pop()
    K2_dn[l] = l_kdn.pop()

slot = {l: ((span_len[l] + PAGE - 1) // PAGE) * PAGE for l in LAYERS}
base, acc = {}, 0
for l in LAYERS:
    base[l] = acc
    acc += slot[l] * E
total_pack = acc

cls_hist = {}
for l in range(NUM_LAYERS):
    ck = f"gu={K2_gu[l]/2:g},dn={K2_dn[l]/2:g}"
    cls_hist[ck] = cls_hist.get(ck, 0) + 1
print(
    f"Expert pack: {total_pack / 1e9:.3f} GB ({total_pack / (1024**3):.3f} GiB) | "
    f"L0..39 classes={cls_hist} | MTP L40 gu={K2_gu[MTP_LAYER]/2:g},dn={K2_dn[MTP_LAYER]/2:g} ({slot[MTP_LAYER]//1024} KiB/slot)",
    flush=True,
)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, PREFIX + ".txt"), "w", newline="\n") as f:
    for l in LAYERS:
        k2_str = str(K2_gu[l]) if K2_gu[l] == K2_dn[l] else f"{K2_gu[l]}:{K2_dn[l]}"
        f.write(f"{l} {k2_str} {slot[l]} {base[l]} {span_len[l]}\n")
with open(os.path.join(OUT, PREFIX + ".json"), "w", newline="\n") as f:
    json.dump(
        {
            "src": SRC,
            "layers": LAYERS,
            "num_layers": NUM_LAYERS,
            "mtp_layer": MTP_LAYER,
            "E": E,
            "slot": slot,
            "base": base,
            "span": span_len,
            "K2": K2_gu,
            "K2_dn": K2_dn,
            "template": tmpl_of,
        },
        f,
        indent=2,
    )

src_fd = {s: os.open(os.path.join(SRC, s), os.O_RDONLY) for s in shards}

def write_safetensors(out_path, items):
    if os.path.exists(out_path + ".done"):
        print(f"Skipping {out_path} (already .done)", flush=True)
        return
    if not items:
        print(f"Skipping {out_path} (0 tensors)", flush=True)
        return
    items = sorted(items, key=lambda x: x[0])
    hdr = {}
    off = 0
    for k, s, a, b, shape, dt in items:
        sz = b - a
        hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + sz]}
        off += sz
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    t0 = time.time()
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k, s, a, b, shape, dt in items:
            rem = b - a
            pos = a
            while rem > 0:
                chunk = min(rem, 4 * 1024 * 1024)
                buf = os.pread(src_fd[s], chunk, pos)
                f.write(buf)
                pos += len(buf)
                rem -= len(buf)
    open(out_path + ".done", "w").close()
    print(f"Wrote {out_path}: {len(items)} tensors, {off / (1024**2):.1f} MiB in {time.time()-t0:.1f}s", flush=True)

# 1. Write split safetensors (trunk, embed, vision)
if not EXPERTS_ONLY:
    write_safetensors(os.path.join(OUT, PREFIX + "_trunk.safetensors"), trunk_list)
    write_safetensors(os.path.join(OUT, PREFIX + "_embed.safetensors"), embed_list)
    write_safetensors(os.path.join(OUT, PREFIX + "_vision.safetensors"), vision_list)

# 2. Write 4 KiB-aligned expert pack (resumable per layer)
pack_path = os.path.join(OUT, PREFIX + ".pack")
fd = os.open(pack_path, os.O_RDWR | os.O_CREAT, 0o644)
if os.fstat(fd).st_size < total_pack:
    os.ftruncate(fd, total_pack)
done_path = os.path.join(OUT, PREFIX + ".done")
done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
t0, moved = time.time(), 0
for l in LAYERS:
    if str(l) in done:
        continue
    sl = slot[l]
    b0 = base[l]
    for e in range(E):
        sp = spans[(l, e)]
        if isinstance(sp, tuple):
            s, st, ln = sp
            buf = os.pread(src_fd[s], ln, st)
        else:
            buf = b"".join(os.pread(src_fd[s], sz, a) for s, a, sz in sp)
        os.pwrite(fd, buf, b0 + e * sl)
        moved += len(buf)
    with open(done_path, "a") as df:
        df.write(f"{l}\n")
    if l % 10 == 9 or l == MTP_LAYER:
        dt = max(time.time() - t0, 1e-3)
        print(f"  packed layer {l:2d}/{MTP_LAYER} ({moved/1e9:.2f} GB @ {moved/1e6/dt:.0f} MB/s)", flush=True)
os.close(fd)
for f in src_fd.values():
    os.close(f)

# 3. Symlink ngram_embedding.safetensors + tokenizer/config files
for fn in ["ngram_embedding.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json"]:
    src_f = os.path.join(SRC, fn)
    dst_f = os.path.join(OUT, fn)
    if os.path.exists(src_f) and not os.path.exists(dst_f):
        os.symlink(src_f, dst_f)

print("PACK COMPLETE.", flush=True)