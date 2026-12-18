"""qwen4_vision.py -- Image (PIL) and chunked video (ffmpeg) preprocessing for Qwen4-35B-A3B GPU ViT."""
import base64
import io
import math
import os
import struct
import subprocess
import tempfile
import urllib.request
import uuid

import numpy as np
from PIL import Image

VISION_START_ID = 248053
VISION_END_ID = 248054
IMAGE_PAD_ID = 248056
VIDEO_PAD_ID = 248057
VIS_MAGIC = 0x51345649  # 'Q4VI'


def smart_resize(height, width, factor=32, min_pixels=65536, max_pixels=1048576):
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


MAX_MEDIA_BYTES = 32 << 20  # 32 MiB cap to protect PS5 RAM


def _fetch_bytes(ref):
    if isinstance(ref, bytes):
        if len(ref) > MAX_MEDIA_BYTES:
            raise ValueError(f"media exceeds {MAX_MEDIA_BYTES >> 20} MiB limit")
        return ref
    s = str(ref).strip()
    if s.startswith("data:"):
        _, b64 = s.split(",", 1)
        raw = base64.b64decode(b64)
        if len(raw) > MAX_MEDIA_BYTES:
            raise ValueError(f"inline media exceeds {MAX_MEDIA_BYTES >> 20} MiB limit")
        return raw
    if s.startswith("http://") or s.startswith("https://"):
        req = urllib.request.Request(s, headers={"User-Agent": "qwen4-ps5lm/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read(MAX_MEDIA_BYTES + 1)
        if len(raw) > MAX_MEDIA_BYTES:
            raise ValueError(f"remote media exceeds {MAX_MEDIA_BYTES >> 20} MiB limit")
        return raw
    # Bare base64 fallback (never read arbitrary local PS5 filesystem paths)
    raw = base64.b64decode(s)
    if len(raw) > MAX_MEDIA_BYTES:
        raise ValueError(f"media exceeds {MAX_MEDIA_BYTES >> 20} MiB limit")
    return raw


def _frames_to_patches(frames_rgb):
    """Convert (T, H, W, 3) uint8 RGB array (T even, H/W multiples of 32) into (N, 1536) float32."""
    arr = frames_rgb.astype(np.float32) * (2.0 / 255.0) - 1.0  # (x/255 - 0.5) / 0.5
    arr = np.transpose(arr, (0, 3, 1, 2))  # (T, C, H, W)
    T, C, H, W = arr.shape
    gt, gh, gw = T // 2, H // 16, W // 16
    # Exact Qwen2VL/Qwen4VL 2x2 spatial-merge patch ordering:
    # (gt, 2, C, gh//2, 2, 16, gw//2, 2, 16) -> (gt, gh//2, gw//2, 2, 2, C, 2, 16, 16)
    x = arr.reshape(gt, 2, C, gh // 2, 2, 16, gw // 2, 2, 16)
    x = np.transpose(x, (0, 3, 6, 4, 7, 2, 1, 5, 8))
    patches = np.ascontiguousarray(x.reshape(gt * gh * gw, C * 2 * 16 * 16), dtype=np.float32)
    return gt, gh, gw, patches


def load_image_patches(ref, max_pixels=1048576):
    raw = _fetch_bytes(ref)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    nh, nw = smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=max_pixels)
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.Resampling.BICUBIC)
    frame = np.asarray(img, dtype=np.uint8)
    frames = np.stack([frame, frame], axis=0)  # temporal_patch_size = 2
    return _frames_to_patches(frames)


def _probe_video(path):
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,duration,r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ]
    out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip().splitlines()
    w = int(out[0]) if len(out) > 0 and out[0].isdigit() else 640
    h = int(out[1]) if len(out) > 1 and out[1].isdigit() else 360
    dur = 0.0
    if len(out) > 3:
        try:
            dur = float(out[3])
        except Exception:
            dur = 0.0
    return w, h, dur


def load_video_patches(ref, target_fps=2.0, max_frames=64, max_pixels=151200):
    tmp_in = None
    s = str(ref).strip()
    if s.startswith("data:") or (not s.startswith("http://") and not s.startswith("https://") and not os.path.exists(s)):
        raw = _fetch_bytes(ref)
        fd, tmp_in = tempfile.mkstemp(prefix="qwen4_vid_", suffix=".mp4")
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        src_path = tmp_in
    else:
        src_path = s
    try:
        w, h, dur = _probe_video(src_path)
        fps = target_fps
        if dur > 0 and dur * fps > max_frames:
            fps = max(0.1, max_frames / dur)
        nh, nw = smart_resize(h, w, factor=32, min_pixels=4096, max_pixels=max_pixels)
        cmd = [
            "ffmpeg", "-v", "error", "-i", src_path,
            "-vf", f"fps={fps:.4f},scale={nw}:{nh}:flags=bicubic",
            "-frames:v", str(max_frames),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        raw_rgb = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        frame_bytes = nw * nh * 3
        n_frames = len(raw_rgb) // frame_bytes
        if n_frames == 0:
            raise ValueError("ffmpeg extracted 0 video frames")
        frames = np.frombuffer(raw_rgb[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, nh, nw, 3)
        indices = list(range(n_frames))
        if n_frames % 2 != 0:
            frames = np.concatenate([frames, frames[-1:]], axis=0)
            indices.append(indices[-1])
        gt, gh, gw, patches = _frames_to_patches(frames)
        ts = [((indices[i] + indices[i + 1]) * 0.5) / fps for i in range(0, len(indices), 2)]
        return gt, gh, gw, ts, patches
    finally:
        if tmp_in and os.path.exists(tmp_in):
            try:
                os.unlink(tmp_in)
            except OSError:
                pass


def collect_visual_refs(messages):
    """Collect (kind, ref) pairs in reading order matching chat_template.jinja."""
    images, videos = [], []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for p in c:
            if not isinstance(p, dict):
                continue
            t = p.get("type")
            if t in ("image", "image_url", "input_image"):
                info = p.get("image_url") if t in ("image_url", "input_image") else p
                ref = info.get("url") if isinstance(info, dict) and "url" in info else (
                    next((p[k] for k in ("image", "url", "path", "base64") if k in p), info)
                )
                if ref is not None:
                    images.append(ref)
            elif t in ("video", "video_url"):
                info = p.get("video_url") if t == "video_url" else p
                ref = info.get("url") if isinstance(info, dict) and "url" in info else (
                    next((p[k] for k in ("video", "url", "path") if k in p), info)
                )
                if ref is not None:
                    videos.append(ref)
    return images, videos


def prepare_multimodal_inputs(messages, tok, base_ids, max_image_pixels=1048576, video_fps=2.0, max_video_frames=64, vis_dir=None):
    """Preprocess images/videos, stream binary Q4VI file to disk, and expand vision pad tokens in base_ids."""
    img_refs, vid_refs = collect_visual_refs(messages)
    if not img_refs and not vid_refs:
        return base_ids, None

    if vis_dir:
        os.makedirs(vis_dir, exist_ok=True)
        tmp_dir = vis_dir
    elif os.path.isdir("/var/tmp"):
        tmp_dir = "/var/tmp"
    else:
        tmp_dir = tempfile.gettempdir()

    vpath = os.path.join(tmp_dir, f"qwen4_vis_{uuid.uuid4().hex[:12]}.bin")
    n_items = 0
    img_iter = iter(img_refs)
    vid_iter = iter(vid_refs)
    out_ids = []
    i = 0
    n = len(base_ids)
    try:
        with open(vpath, "wb") as f:
            f.write(struct.pack("<II", VIS_MAGIC, 0))
            while i < n:
                tid = base_ids[i]
                if tid == IMAGE_PAD_ID:
                    ref = next(img_iter)
                    gt, gh, gw, patches = load_image_patches(ref, max_pixels=max_image_pixels)
                    n_toks = (gt * gh * gw) // 4
                    f.write(struct.pack("<IIII", 1, gt, gh, gw))
                    f.write(patches.tobytes())
                    del patches
                    n_items += 1
                    out_ids.extend([IMAGE_PAD_ID] * n_toks)
                    i += 1
                elif tid == VIDEO_PAD_ID:
                    ref = next(vid_iter)
                    gt, gh, gw, ts, patches = load_video_patches(ref, target_fps=video_fps, max_frames=max_video_frames)
                    frame_toks = (gh * gw) // 4
                    f.write(struct.pack("<IIII", 2, gt, gh, gw))
                    f.write(patches.tobytes())
                    del patches
                    n_items += 1
                    # Replace surrounding <|vision_start|><|video_pad|><|vision_end|> with per-frame timestamped blocks
                    if out_ids and out_ids[-1] == VISION_START_ID:
                        out_ids.pop()
                    if i + 1 < n and base_ids[i + 1] == VISION_END_ID:
                        i += 1
                    for fidx in range(gt):
                        ts_ids = tok.encode(f"<{ts[fidx]:.1f} seconds>", add_special_tokens=False).ids
                        out_ids.extend(ts_ids)
                        out_ids.append(VISION_START_ID)
                        out_ids.extend([VIDEO_PAD_ID] * frame_toks)
                        out_ids.append(VISION_END_ID)
                    i += 1
                else:
                    out_ids.append(tid)
                    i += 1
            if n_items > 0:
                f.seek(0)
                f.write(struct.pack("<II", VIS_MAGIC, n_items))
    except Exception:
        try:
            os.unlink(vpath)
        except OSError:
            pass
        raise

    if n_items == 0:
        try:
            os.unlink(vpath)
        except OSError:
            pass
        return out_ids, None
    return out_ids, vpath
