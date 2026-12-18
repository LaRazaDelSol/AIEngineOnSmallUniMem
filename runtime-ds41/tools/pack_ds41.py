#!/usr/bin/env python3
r"""Pack DeepSeek-V4.1-Flash-1214 (Baekpica hVQ 1.6bpw GGUF + mrfakename rank-2 abliteration + MXFP4 Engram)
into PS5-native 4096-byte-aligned streaming files for runtime-ds41.

Outputs in --out DIR:
  ds41_hvq16.pack             4096-byte aligned expert slots (40 layers x 384 experts, w1+w3+w2 DQV3 payloads)
  ds41_codebooks_f16.bin      Pre-expanded FP16 shared codebooks (40 backbone + 3 MTP layers, ~3.5 MiB)
  ds41_trunk_k4.safetensors   All non-expert trunk, shared experts, mHC, routers, indexers, embed, lm_head
  ds41_dspark.pack            3-stage DSpark MTP drafter (mtp.0..2 experts + dense weights)
  ds41_ablit_r2.safetensors   Runtime-toggleable rank-2 abliteration (Q [5120,2] + scales [40,2], 42 KiB)
  ds41_engram_mxfp4.bin       Optional (--engram-shard) MXFP4 E2M1+UE8M0 Engram tables (97.3 GiB total)
  ds41_manifest.json          Exact offsets, slot sizes, layer metadata, and SHA-256 checksums

Usage:
  python3 runtime-ds41/tools/pack_ds41.py --vq-dir C:\ps5lm-ds41-tmp\raw-vq --ablit C:\ps5lm-ds41-tmp\meta\abliteration-edit.npz --out C:\ps5lm-ds41-tmp\packed
  python3 runtime-ds41/tools/pack_ds41.py --engram-shard model-00047.safetensors --engram-layer 1 --out C:\ps5lm-ds41-tmp\packed
"""

from __future__ import annotations
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import numpy as np

ALIGN = 4096
PACK_MAGIC = b"DS41HVQ1"
DSPARK_MAGIC = b"DS41MTP1"
ENGRAM_MAGIC = b"DS41ENG4"
DQVL_MAGIC = 0x4C565144
DQV3_MAGIC = 0x33565144

# Exact IEEE-style FP8 E4M3FN -> FP16 LUT (256 entries, uint16)
def _build_e4m3_to_f16_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 0:
            val = s * (m / 8.0) * (2.0 ** -6)
        elif e == 15 and m == 7:
            val = 0.0  # NaN -> 0.0 safe guard
        else:
            val = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[b] = val
    return lut.astype(np.float16)

E4M3_F16_LUT = _build_e4m3_to_f16_lut()


class MultiPartReader:
    """Virtual contiguous seekable reader over sorted .gguf.partXX-of-YY files."""

    def __init__(self, paths: list[str]):
        self.paths = sorted(paths)
        if not self.paths:
            raise FileNotFoundError("No GGUF part files found")
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self.cum = [0]
        for sz in self.sizes:
            self.cum.append(self.cum[-1] + sz)
        self.total = self.cum[-1]
        self._fhs = [open(p, "rb") for p in self.paths]

    def close(self) -> None:
        for fh in self._fhs:
            fh.close()

    def read_at(self, offset: int, size: int) -> bytes:
        if offset < 0 or offset + size > self.total:
            raise IOError(f"Read out of bounds: off={offset} size={size} total={self.total}")
        out = bytearray(size)
        view = memoryview(out)
        done = 0
        pos = offset
        # Binary search part index
        lo, hi = 0, len(self.paths) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.cum[mid + 1] <= pos:
                lo = mid + 1
            else:
                hi = mid
        idx = lo
        while done < size:
            part_off = pos - self.cum[idx]
            avail = self.sizes[idx] - part_off
            take = min(avail, size - done)
            fh = self._fhs[idx]
            fh.seek(part_off)
            chunk = fh.read(take)
            if len(chunk) != take:
                raise IOError(f"Short read in {self.paths[idx]} at {part_off}")
            view[done:done + take] = chunk
            done += take
            pos += take
            idx += 1
        return bytes(out)


GGML_TYPE_BLOCK = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    12: (256, 144), # Q4_K
    26: (1, 2),     # IQ / misc 16-bit
    27: (1, 1),     # misc 8-bit
    30: (1, 2),     # BF16
    42: (1, 1),     # VQBLOB (raw bytes)
    44: (1, 1),     # FP8 E4M3
}


def tensor_nbytes(dims: tuple[int, ...], ttype: int) -> int:
    ne = 1
    for d in dims:
        ne *= d
    blk, bsz = GGML_TYPE_BLOCK.get(ttype, (1, 1))
    return (ne // blk) * bsz


def parse_gguf_directory(reader: MultiPartReader) -> tuple[int, list[dict]]:
    hdr = reader.read_at(0, 12 * 1024 * 1024)
    magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", hdr, 0)
    if magic != b"GGUF":
        raise ValueError(f"Bad GGUF magic: {magic!r}")
    off = 24

    def rstr(b: bytes, o: int) -> tuple[str, int]:
        n = struct.unpack_from("<Q", b, o)[0]
        o += 8
        return b[o:o + n].decode("utf-8", "replace"), o + n

    def skip_val(b: bytes, o: int, t: int) -> int:
        if t in (0, 1, 7): return o + 1
        if t in (2, 3): return o + 2
        if t in (4, 5, 6): return o + 4
        if t in (10, 11, 12): return o + 8
        if t == 8: _, o = rstr(b, o); return o
        if t == 9:
            et, ln = struct.unpack_from("<IQ", b, o); o += 12
            for _ in range(ln): o = skip_val(b, o, et)
            return o
        raise ValueError(f"Unknown GGUF KV type {t}")

    align = 32
    for _ in range(n_kv):
        k, off = rstr(hdr, off)
        vt = struct.unpack_from("<I", hdr, off)[0]; off += 4
        if k == "general.alignment" and vt == 4:
            align = struct.unpack_from("<I", hdr, off)[0]; off += 4
        else:
            off = skip_val(hdr, off, vt)

    tensors = []
    for _ in range(n_tensors):
        name, off = rstr(hdr, off)
        nd = struct.unpack_from("<I", hdr, off)[0]; off += 4
        dims = struct.unpack_from(f"<{nd}Q", hdr, off); off += 8 * nd
        tt, toff = struct.unpack_from("<IQ", hdr, off); off += 12
        tensors.append({"name": name, "dims": dims, "type": tt, "rel_off": toff})

    data_start = (off + align - 1) & ~(align - 1)
    # Compute exact byte sizes from sorted relative offsets (exact even for custom GGML types)
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["rel_off"])
    for idx_pos, ti in enumerate(order):
        if idx_pos + 1 < len(order):
            nxt = tensors[order[idx_pos + 1]]["rel_off"]
            tensors[ti]["nbytes"] = nxt - tensors[ti]["rel_off"]
        else:
            tensors[ti]["nbytes"] = reader.total - (data_start + tensors[ti]["rel_off"])
    return data_start, tensors


def pack_abliteration(npz_path: str, out_dir: Path) -> dict:
    """Convert mrfakename abliteration-edit.npz into runtime-toggleable ds41_ablit_r2.safetensors."""
    from safetensors.numpy import save_file
    z = np.load(npz_path)
    Q = np.ascontiguousarray(z["Q"].astype(np.float32))
    scales = np.ascontiguousarray(z["scales"].astype(np.float32))
    dst = out_dir / "ds41_ablit_r2.safetensors"
    save_file({"Q": Q, "scales": scales}, str(dst), metadata={
        "source": "mrfakename/DeepSeek-V4.1-Flash-1214-abliterated-GGUF",
        "rank": str(Q.shape[1]),
        "layers": str(scales.shape[0]),
        "comps": "attn,mlp",
    })
    print(f"  [ablit] wrote {dst.name} ({dst.stat().st_size} B, Q={Q.shape}, scales={scales.shape})")
    return {"file": dst.name, "bytes": dst.stat().st_size, "rank": int(Q.shape[1]), "layers": int(scales.shape[0])}


def pad_to(buf: bytearray, align: int = ALIGN) -> None:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))


def pack_vq_gguf(vq_dir: Path, out_dir: Path) -> dict:
    parts = sorted(glob.glob(str(vq_dir / "*vq8sh14*.gguf.part*")))
    if not parts:
        parts = sorted(glob.glob(str(vq_dir / "*.gguf")))
    reader = MultiPartReader(parts)
    t0 = time.monotonic()
    try:
        data_start, tensors = parse_gguf_directory(reader)
        print(f"Parsed GGUF: {len(tensors)} tensors across {len(parts)} parts ({reader.total/1e9:.2f} GB)")

        hvq_path = out_dir / "ds41_hvq16.pack"
        cb_path = out_dir / "ds41_codebooks_f16.bin"
        dspark_path = out_dir / "ds41_dspark.pack"
        trunk_path = out_dir / "ds41_trunk_k4.safetensors"

        # Separate backbone VQ blobs, MTP VQ blobs, and dense trunk tensors
        backbone_vq = sorted([t for t in tensors if t["name"].startswith("blk.") and t["name"].endswith(".ffn_exps_vq.blob")],
                             key=lambda t: int(t["name"].split(".")[1]))
        mtp_vq = sorted([t for t in tensors if t["name"].startswith("mtp.") and t["name"].endswith(".ffn_exps_vq.blob")],
                        key=lambda t: int(t["name"].split(".")[1]))
        trunk_tensors = [t for t in tensors if not t["name"].endswith(".ffn_exps_vq.blob")]

        # 1. Pack backbone experts (40 layers x 384 experts) into 4096-byte aligned slots
        #    and hoist each layer's E4M3 codebook -> FP16 into ds41_codebooks_f16.bin
        slot_meta = []  # (layer, expert, file_offset, byte_len, w1_off, w3_off, w2_off)
        cb_meta = []
        with open(hvq_path, "wb") as f_pack, open(cb_path, "wb") as f_cb:
            # Reserve 1 MiB header at start of ds41_hvq16.pack (written at end)
            HEADER_BYTES = 1024 * 1024
            f_pack.write(b"\x00" * HEADER_BYTES)
            cur_off = HEADER_BYTES
            cb_off_out = 0

            for t in backbone_vq:
                layer = int(t["name"].split(".")[1])
                abs_off = data_start + t["rel_off"]
                blob_len = t["nbytes"]
                hdr_bytes = reader.read_at(abs_off, 16)
                mg, ver, l_id, nexp = struct.unpack_from("<IIII", hdr_bytes, 0)
                if mg != DQVL_MAGIC or ver != 3:
                    raise ValueError(f"Unexpected DQVL blob in {t['name']}: magic={mg:#x} ver={ver}")
                tbl_bytes = reader.read_at(abs_off + 16, nexp * 3 * 8)
                offs = struct.unpack(f"<{nexp * 3}Q", tbl_bytes)

                # Inspect first valid DQV3 header to locate shared E4M3 codebook
                first_pay_off = next(o for o in offs if o > 0)
                dqv3_hdr = reader.read_at(abs_off + first_pay_off, 32)
                pmg, dim, nc, rows, cols, flags, mnb, cb_rel = struct.unpack_from("<IHHIIIIQ", dqv3_hdr, 0)
                if pmg != DQV3_MAGIC or dim != 8 or mnb != 12:
                    raise ValueError(f"Unexpected DQV3 payload in L{layer}: mg={pmg:#x} dim={dim} mnb={mnb}")
                cb_raw = np.frombuffer(reader.read_at(abs_off + cb_rel, nc * 8), dtype=np.uint8)
                cb_f16 = E4M3_F16_LUT[cb_raw]
                f_cb.write(cb_f16.tobytes())
                cb_meta.append({"kind": "blk", "layer": layer, "nc": nc, "flags": flags, "offset": cb_off_out, "bytes": cb_f16.nbytes})
                cb_off_out += cb_f16.nbytes

                # Sort all payload offsets to compute exact byte lengths of each (e, which)
                valid_offs = sorted(set(o for o in offs if o > 0))
                end_map = {valid_offs[i]: (valid_offs[i + 1] if i + 1 < len(valid_offs) else blob_len)
                           for i in range(len(valid_offs))}

                for e in range(nexp):
                    slot_buf = bytearray()
                    rel_w = [0, 0, 0]
                    for which in range(3):
                        po = offs[e * 3 + which]
                        if po == 0:
                            continue
                        plen = end_map[po] - po
                        rel_w[which] = len(slot_buf)
                        slot_buf.extend(reader.read_at(abs_off + po, plen))
                        pad_to(slot_buf, 64)
                    pad_to(slot_buf, ALIGN)
                    f_pack.write(slot_buf)
                    slot_meta.append((layer, e, cur_off, len(slot_buf), rel_w[0], rel_w[1], rel_w[2]))
                    cur_off += len(slot_buf)
                print(f"  [hvq] L{layer:02d}: nexp={nexp} nc={nc} slot~{len(slot_buf)/1e6:.2f} MB elapsed={time.monotonic()-t0:.1f}s", flush=True)

            # Write binary header + slot directory at offset 0 of ds41_hvq16.pack
            # Header: [8B magic][u32 ver=1][u32 n_layers][u32 n_experts][u32 n_slots] + n_slots * (u64 off, u32 len, u32 w1, u32 w3, u32 w2)
            f_pack.seek(0)
            f_pack.write(struct.pack("<8sIIII", PACK_MAGIC, 1, len(backbone_vq), 384, len(slot_meta)))
            for (layer, e, soff, slen, w1, w3, w2) in slot_meta:
                f_pack.write(struct.pack("<QIIII", soff, slen, w1, w3, w2))

        # 2. Pack DSpark MTP VQ blobs into ds41_dspark.pack
        mtp_meta = []
        with open(dspark_path, "wb") as f_mtp, open(cb_path, "ab") as f_cb:
            f_mtp.write(struct.pack("<8sII", DSPARK_MAGIC, 1, len(mtp_vq)))
            for t in mtp_vq:
                m_idx = int(t["name"].split(".")[1])
                raw = reader.read_at(data_start + t["rel_off"], t["nbytes"])
                off_m = f_mtp.tell()
                f_mtp.write(raw)
                mtp_meta.append({"mtp_layer": m_idx, "offset": off_m, "bytes": len(raw)})
                print(f"  [dspark] mtp.{m_idx}: {len(raw)/1e6:.1f} MB")

        # 3. Pack dense trunk tensors as raw uint8 byte arrays in ds41_trunk_k4.safetensors
        from safetensors.numpy import save_file
        trunk_dict = {}
        trunk_meta = {}
        for t in trunk_tensors:
            raw = reader.read_at(data_start + t["rel_off"], t["nbytes"])
            trunk_dict[t["name"]] = np.frombuffer(raw, dtype=np.uint8).copy()
            trunk_meta[t["name"]] = json.dumps({"dims": list(t["dims"]), "ggml_type": t["type"]})
        save_file(trunk_dict, str(trunk_path), metadata=trunk_meta)
        print(f"  [trunk] wrote {trunk_path.name} ({trunk_path.stat().st_size/1e9:.2f} GB, {len(trunk_dict)} tensors)")

        return {
            "hvq_pack_bytes": hvq_path.stat().st_size,
            "codebooks_bytes": cb_path.stat().st_size,
            "dspark_bytes": dspark_path.stat().st_size,
            "trunk_bytes": trunk_path.stat().st_size,
            "num_slots": len(slot_meta),
            "codebooks": cb_meta,
            "mtp": mtp_meta,
        }
    finally:
        reader.close()


def quantize_engram_fp8_to_mxfp4(shard_path: Path, out_bin: Path, append: bool = False, chunk_rows: int = 262144) -> dict:
    """Stream-quantize a 101.5 GB FP8+UE8M0 Engram safetensors shard into 48.6 GiB MXFP4 (E2M1 + UE8M0).

    Each 256-dim row becomes 128 bytes E2M1 (2 nibbles/byte) + 8 bytes UE8M0 scales (1 per 32 dims) = 136 B/row.
    """
    with open(shard_path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        w_key = next(k for k in hdr if k.endswith(".embed.weight"))
        s_key = next(k for k in hdr if k.endswith(".embed.scale"))
        rows, cols = hdr[w_key]["shape"]
        w_off = base + hdr[w_key]["data_offsets"][0]
        s_off = base + hdr[s_key]["data_offsets"][0]
        if cols != 256:
            raise ValueError(f"Expected 256-dim Engram rows, got {cols}")

        # Precompute E4M3 -> float32 LUT and E2M1 quantization levels
        e4m3_f32 = E4M3_F16_LUT.astype(np.float32)
        e2m1_pos = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
        e2m1_mid = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

        mode = "r+b" if (append and out_bin.exists()) else "wb"
        t0 = time.monotonic()
        with open(out_bin, mode) as fout:
            if not append:
                # Write 4096-byte aligned DS41ENG4 header matching EngramTableHeader in ds41_engram.hpp
                off_l1 = ALIGN
                hdr_bytes = struct.pack("<8sIIQQQQ", ENGRAM_MAGIC, 1, 136, int(rows), 0, off_l1, 0)
                fout.write(hdr_bytes + b"\x00" * (ALIGN - len(hdr_bytes)))
            else:
                fout.seek(0, os.SEEK_END)
                cur = fout.tell()
                pad = (-cur) % ALIGN
                if pad:
                    fout.write(b"\x00" * pad)
                off_l14 = fout.tell()
            for r0 in range(0, rows, chunk_rows):
                n = min(chunk_rows, rows - r0)
                fh.seek(w_off + r0 * 256)
                w_u8 = np.frombuffer(fh.read(n * 256), dtype=np.uint8).reshape(n, 8, 32)
                fh.seek(s_off + r0 * 8)
                s_u8 = np.frombuffer(fh.read(n * 8), dtype=np.uint8).reshape(n, 8)

                # Dequant FP8 -> float32 (scaled by UE8M0: 2^(e - 127))
                exp_scale = np.ldexp(np.ones_like(s_u8, dtype=np.float32), s_u8.astype(np.int32) - 127)[..., None]
                vals = e4m3_f32[w_u8] * exp_scale  # [n, 8, 32]

                # Per-32-block MXFP4 UE8M0 scale so max(|v|) / scale <= 6.0
                amax = np.max(np.abs(vals), axis=-1)  # [n, 8]
                safe = np.maximum(amax, 1e-30)
                new_exp = np.clip(np.ceil(np.log2(safe / 6.0)).astype(np.int32) + 127, 1, 254).astype(np.uint8)
                new_scale = np.ldexp(np.ones_like(new_exp, dtype=np.float32), new_exp.astype(np.int32) - 127)[..., None]
                norm = vals / new_scale
                signs = (norm < 0).astype(np.uint8) << 3
                mag = np.searchsorted(e2m1_mid, np.abs(norm)).astype(np.uint8)
                nib = (signs | mag).reshape(n, 128, 2)
                packed = (nib[:, :, 0] | (nib[:, :, 1] << 4)).astype(np.uint8)  # [n, 128]

                # Interleave [128B E2M1 | 8B UE8M0] = 136B/row for single pread per row!
                row_out = np.empty((n, 136), dtype=np.uint8)
                row_out[:, :128] = packed
                row_out[:, 128:] = new_exp
                fout.write(row_out.tobytes())

                if (r0 // chunk_rows) % 64 == 0:
                    pct = 100.0 * (r0 + n) / rows
                    print(f"  [engram-mxfp4] {shard_path.name}: {pct:5.1f}% ({time.monotonic()-t0:.1f}s)", flush=True)
            if append:
                fout.seek(0)
                old = struct.unpack("<8sIIQQQQ", fout.read(48))
                fout.seek(0)
                fout.write(struct.pack("<8sIIQQQQ", ENGRAM_MAGIC, 1, 136, old[3], int(rows), old[5], off_l14))

    return {"shard": shard_path.name, "rows": int(rows), "row_bytes": 136, "bytes": int(rows * 136)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack DeepSeek-V4.1-Flash-1214 for PS5 runtime-ds41")
    ap.add_argument("--vq-dir", help="Directory with Baekpica vq8sh14 GGUF part files")
    ap.add_argument("--ablit", help="Path to mrfakename abliteration-edit.npz")
    ap.add_argument("--engram-shard", help="Path to model-00047/00048 safetensors shard to quantize to MXFP4")
    ap.add_argument("--engram-append", action="store_true", help="Append shard (for layer 14 / shard 48)")
    ap.add_argument("--out", required=True, help="Output directory")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "ds41_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"version": 1}

    if args.ablit:
        manifest["ablit"] = pack_abliteration(args.ablit, out_dir)
    if args.vq_dir:
        manifest["vq"] = pack_vq_gguf(Path(args.vq_dir), out_dir)
    if args.engram_shard:
        res = quantize_engram_fp8_to_mxfp4(Path(args.engram_shard), out_dir / "ds41_engram_mxfp4.bin", append=args.engram_append)
        manifest.setdefault("engram", []).append(res)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Updated manifest:", manifest_path)


if __name__ == "__main__":
    main()
