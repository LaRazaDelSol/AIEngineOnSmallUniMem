"""GLM-5.3-Flash: repack the yamz EXL3 release (yamz-labs/GLM-5.3-Flash-EXL3-Yamz, local shards) into the engine's
expert pack + one non-expert safetensors file. Fork of tools/s36/fetch_pack_ds.py, specialized: local files, no HTTP.

Inputs: SRC_DIR with model-000NN-of-00012.safetensors + model.safetensors.index.json (as written by ~/s36/dl.sh).
Outputs in OUT_DIR:
  <prefix>.pack   routed experts of layers 3..45 (45 = MTP), one 4 KiB-aligned slot per expert; slot = the expert's
                  contiguous 12-tensor span {down,gate,up}_proj.{suh,svh,mul1,trellis} copied verbatim, in file order
  <prefix>.txt    "layer K2 slot base span" per expert layer (K2 = 2K: 4 = K2, 6 = K3)
  <prefix>.json   layers, slot/base/span/K2 and the per-size template (tensor, offset in span, bytes, shape, dtype)
  <prefix>_nonexpert.safetensors  every other tensor (trunk, shared experts, routers, norms, hc, head, embed, vision)
Resumable per layer (<prefix>.done). The tensor order inside a slot is taken from the files and asserted identical
for every expert of a size class (the engine's slot offsets come from <prefix>.json, never assumed).

  python3 pack_glm.py SRC_DIR OUT_DIR PREFIX
  e.g. python3 pack_glm.py ~/ps5lm/glm-exl3 ~/ps5lm/glm glm205
"""
import json, os, re, struct, sys, time

SRC, OUT, PREFIX = sys.argv[1], sys.argv[2], sys.argv[3]
E, PAGE = 288, 4096
LAYERS = list(range(3, 46))   # MoE layers 3..44 + MTP layer 45
RX = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(down|gate|up)_proj\.(trellis|suh|svh|mul1)$")

idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
shards = sorted(set(idx.values()))
heads = {}
for s in shards:
    with open(os.path.join(SRC, s), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        heads[s] = (8 + n, json.loads(f.read(n)))
print(f"{len(shards)} shards", flush=True)

spans, tmpl_of, other = {}, {}, []
for s, (base0, h) in heads.items():
    per = {}
    for k, v in h.items():
        if k == "__metadata__":
            continue
        m = RX.match(k)
        a, b = base0 + v["data_offsets"][0], base0 + v["data_offsets"][1]
        if m and int(m.group(1)) in LAYERS:
            per.setdefault((int(m.group(1)), int(m.group(2))), []).append((a, b, m.group(3), m.group(4), v["shape"], v["dtype"]))
        else:
            other.append((k, s, a, b, v["shape"], v["dtype"]))
    for key, ts in per.items():
        ts.sort()
        assert len(ts) == 12, (key, len(ts))
        st, en = ts[0][0], ts[-1][1]
        assert sum(b - a for a, b, *_ in ts) == en - st, f"{key}: span has foreign bytes"
        tmpl = [(p, t, a - st, b - a, shape, dt) for a, b, p, t, shape, dt in ts]
        assert tmpl_of.setdefault(en - st, tmpl) == tmpl, f"{key}: layout differs within a size class"
        spans[key] = (s, st, en - st)
missing = [(l, e) for l in LAYERS for e in range(E) if (l, e) not in spans]
assert not missing, f"{len(missing)} experts missing, first {missing[:3]}"

span_len, K2 = {}, {}
for l in LAYERS:
    lens = {spans[(l, e)][2] for e in range(E)}
    assert len(lens) == 1, f"layer {l}: mixed expert sizes {lens}"
    span_len[l] = lens.pop()
    gt = next(x for x in tmpl_of[span_len[l]] if x[0] == "gate" and x[1] == "trellis")
    K2[l] = int(round(2 * gt[4][2] / 16))   # gate trellis [4096/16, 2048/16, 16K] int16
slot = {l: ((span_len[l] + PAGE - 1) // PAGE) * PAGE for l in LAYERS}
base, acc = {}, 0
for l in LAYERS:
    base[l] = acc
    acc += slot[l] * E
total = acc
print(f"pack {total / 1e9:.2f} GB; K per layer: " + ",".join(f"{l}:{K2[l] / 2:g}" for l in LAYERS), flush=True)
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, PREFIX + ".txt"), "w") as f:
    for l in LAYERS:
        f.write(f"{l} {K2[l]} {slot[l]} {base[l]} {span_len[l]}\n")
with open(os.path.join(OUT, PREFIX + ".json"), "w") as f:
    json.dump({"src": "yamz-labs/GLM-5.3-Flash-EXL3-Yamz", "layers": LAYERS, "E": E,
               "slot": slot, "base": base, "span": span_len, "K2": K2,
               "template": {str(n): tmpl_of[n] for n in tmpl_of}}, f)

# experts: per layer, read each expert's span and pwrite it to its slot (layer granularity for resume)
pack_path = os.path.join(OUT, PREFIX + ".pack")
fd = os.open(pack_path, os.O_RDWR | os.O_CREAT, 0o644)
if os.fstat(fd).st_size < total:
    os.ftruncate(fd, total)
done_path = os.path.join(OUT, PREFIX + ".done")
done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
src_fd = {s: os.open(os.path.join(SRC, s), os.O_RDONLY) for s in shards}
t0, moved = time.time(), 0
for l in LAYERS:
    if str(l) in done:
        continue
    pad = b"\0" * (slot[l] - span_len[l])
    for e in range(E):
        s, st, n = spans[(l, e)]
        buf = os.pread(src_fd[s], n, st)
        assert len(buf) == n, (l, e)
        os.pwrite(fd, buf + pad, base[l] + e * slot[l])
        moved += n
    os.fsync(fd)
    with open(done_path, "a") as f:
        f.write(f"{l}\n")
    dt = time.time() - t0
    print(f"  layer {l} done, {moved / 1e9:.1f} GB, {moved / max(dt, 1e-9) / 1e6:.0f} MB/s", flush=True)
os.close(fd)

# non-expert tensors: one safetensors file, tensors in (shard, offset) order
ne_path = os.path.join(OUT, PREFIX + "_nonexpert.safetensors")
if not os.path.exists(ne_path):
    other.sort(key=lambda x: (x[1], x[2]))
    hdr, off = {}, 0
    for k, s, a, b, shape, dt in other:
        hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + b - a]}
        off += b - a
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    tmp = ne_path + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb)
        for k, s, a, b, shape, dt in other:
            f.write(os.pread(src_fd[s], b - a, a))
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, ne_path)
    print(f"non-expert file: {len(other)} tensors, {off / 1e9:.2f} GB", flush=True)
print(f"done: {(time.time() - t0) / 60:.1f} min", flush=True)
