"""Qwen4-35B-A3B: repack turboderp/Qwen4-35B-A3B-exl3 local shards into PS5 engine layout:
  <prefix>.pack                 routed experts of layers 0..39 + layer 40 (MTP), 4 KiB-aligned slots
  <prefix>.txt                  'layer K2 slot base span' per expert layer (K2 = 2*K: 5=K2.5, 4=K2, 6=K3)
  <prefix>.json                 metadata + exact per-size-class slot tensor layout (offsets asserted)
  <prefix>_trunk.safetensors    GPU-resident non-expert weights (trunk, shared experts, HC, PLE, lm_head, MTP)
  <prefix>_embed.safetensors    embed_tokens.{signs,trellis} (for /dev/ps5lowmem CPU-only tier, ~368 MiB)
  <prefix>_vision.safetensors   model.visual.* (streamed on demand into GPU scratch on image/video, ~534 MiB)
  ngram_embedding.safetensors   symlinked to SRC/ngram_embedding.safetensors (NVMe pread, ~2 KiB/token)

Low-RAM streaming (4 MiB copy buffer): safe to run on the PS5 while GLM-5.3-Flash is serving.

Usage:
  python3 pack_qwen4.py SRC_DIR OUT_DIR PREFIX
  e.g. python3 pack_qwen4.py ~/ps5lm/qwen4-exl3-265 ~/ps5lm/qwen4 qwen4_265
"""
import json, os, re, struct, sys, time

if len(sys.argv) != 4:
    sys.exit("usage: pack_qwen4.py SRC_DIR OUT_DIR PREFIX")

SRC, OUT, PREFIX = sys.argv[1], sys.argv[2], sys.argv[3]
E, PAGE = 256, 4096
NUM_LAYERS = 40
MTP_LAYER = 40
LAYERS = list(range(NUM_LAYERS)) + [MTP_LAYER]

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

spans, tmpl_of = {}, {}
trunk_list, embed_list, vision_list = [], [], []

for s, (base0, h) in heads.items():
    per = {}
    for k, v in h.items():
        if k == "__metadata__":
            continue
        a, b = base0 + v["data_offsets"][0], base0 + v["data_offsets"][1]
        m = RX_EXPERT.match(k)
        mm = RX_MTP_EXPERT.match(k) if not m else None
        if m:
            l, e, proj, kind = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
            per.setdefault((l, e), []).append((a, b, proj, kind, v["shape"], v["dtype"]))
        elif mm:
            l, e, proj, kind = MTP_LAYER, int(mm.group(1)), mm.group(2), mm.group(3)
            per.setdefault((l, e), []).append((a, b, proj, kind, v["shape"], v["dtype"]))
        elif k.startswith("model.visual."):
            if ".attn.qkv." not in k:
                vision_list.append((k, s, a, b, v["shape"], v["dtype"]))
        elif k.startswith("model.language_model.embed_tokens."):
            embed_list.append((k, s, a, b, v["shape"], v["dtype"]))
        else:
            trunk_list.append((k, s, a, b, v["shape"], v["dtype"]))
    for key, ts in per.items():
        ts.sort()
        assert len(ts) == 12, f"{key}: expected 12 tensors, got {len(ts)}"
        st, en = ts[0][0], ts[-1][1]
        assert sum(b - a for a, b, *_ in ts) == en - st, f"{key}: non-contiguous expert span"
        tmpl = [(proj, kind, a - st, b - a, shape, dt) for a, b, proj, kind, shape, dt in ts]
        assert tmpl_of.setdefault(en - st, tmpl) == tmpl, f"{key}: layout differs within size class"
        spans[key] = (s, st, en - st)

missing = [(l, e) for l in LAYERS for e in range(E) if (l, e) not in spans]
assert not missing, f"{len(missing)} experts missing, first {missing[:5]}"

span_len, K2 = {}, {}
for l in LAYERS:
    lens = {spans[(l, e)][2] for e in range(E)}
    assert len(lens) == 1, f"layer {l}: mixed expert sizes {lens}"
    span_len[l] = lens.pop()
    gt = next(x for x in tmpl_of[span_len[l]] if x[0] == "gate" and x[1] == "trellis")
    K2[l] = int(round(2 * gt[4][2] / 16))

slot = {l: ((span_len[l] + PAGE - 1) // PAGE) * PAGE for l in LAYERS}
base, acc = {}, 0
for l in LAYERS:
    base[l] = acc
    acc += slot[l] * E
total_pack = acc

print(
    f"Expert pack: {total_pack / 1e9:.3f} GB ({total_pack / (1024**3):.3f} GiB) | "
    f"L0..39 K={K2[0]/2:g} ({slot[0]//1024} KiB/slot) | MTP L40 K={K2[MTP_LAYER]/2:g} ({slot[MTP_LAYER]//1024} KiB/slot)",
    flush=True,
)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, PREFIX + ".txt"), "w") as f:
    for l in LAYERS:
        f.write(f"{l} {K2[l]} {slot[l]} {base[l]} {span_len[l]}\n")
with open(os.path.join(OUT, PREFIX + ".json"), "w") as f:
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
            "K2": K2,
            "template": {str(n): tmpl_of[n] for n in tmpl_of},
        },
        f,
        indent=2,
    )

src_fd = {s: os.open(os.path.join(SRC, s), os.O_RDONLY) for s in shards}

def write_safetensors(out_path, items):
    if os.path.exists(out_path + ".done"):
        print(f"Skipping {out_path} (already .done)", flush=True)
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
        s, st, ln = spans[(l, e)]
        buf = os.pread(src_fd[s], ln, st)
        os.pwrite(fd, buf, b0 + e * sl)
        moved += ln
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
