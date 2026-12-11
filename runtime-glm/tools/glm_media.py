"""glm_media -- image / video / PDF / text-document inputs for glm_server (GLM-5.3-Flash, glm5_next vision).

Preprocessing is the reference processor's (transformers glm5_next, Glm5NextImageProcessorPil / Glm5NextVideoProcessor /
Glm5NextProcessor), re-implemented on numpy + PIL so the console needs no torch:
  - smart_resize: aligned canvas (factor 28 = patch 14 x merge 2) inside a token budget; content resized (bicubic, never up
    unless below min tokens) and zero-padded at the bottom/right; rescale 1/255, CLIP mean/std;
  - patchify: (C, H, W) -> [gh * gw, 1176] in the merge-block-major order, the frame duplicated over the temporal patch (2);
  - an image is "<|begin_of_image|>" + "<|image|>" x (gh * gw / 4) + "<|end_of_image|>";
  - a video: frames sampled at 2 fps (sample_frames), even count, resized together; one "<|begin_of_image|>..<|end_of_image|>"
    + "{t:.1f} seconds" group per frame PAIR inside "<|begin_of_video|>..<|end_of_video|>".
Prefix-cache safety: an image's placeholder tokens are VIRTUAL ids 2^30 + (h + j) mod 2^30 (h = 30 bits of the image's
sha256, j = row), so the engine's id-prefix matching (live state, snapshots, the session store) can never resume across two
different images; the engine maps a virtual id to its vision embedding row (glm_flash `V` command).
"""
import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import tempfile
import urllib.request

import numpy as np
from PIL import Image

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
PATCH, MERGE, TPATCH = 14, 2, 2
FACTOR = PATCH * MERGE
IMAGE_TOKEN, IMG_ID = "<|image|>", 154854
BOI, EOI, BOV, EOV = "<|begin_of_image|>", "<|end_of_image|>", "<|begin_of_video|>", "<|end_of_video|>"
VBASE = 1 << 30
MARK_RE = re.compile("⟦m(\\d+)⟧")   # a media group's marker in the rendered text, replaced by its tokens

# PS5 budgets (the reference allows 8000 tokens per image / 240000 per video): the vision encoder runs on the console CPU
LIMITS = {"image_min_tokens": 16, "image_max_tokens": 1024, "video_max_tokens": 4096, "video_fps": 2.0,
          "video_max_frames": 64, "pdf_page_tokens": 576, "pdf_max_pages_images": 20, "pdf_dpi": 110, "max_bytes": 64 << 20, "url_timeout": 20}


class MediaError(ValueError):
    pass


# ----------------------------------------------------------------------------- reference geometry
def smart_resize(num_frames, height, width, temporal_factor=2, factor=28, min_pixels=16, max_pixels=8000):
    """transformers glm5_next smart_resize (token budgets in, aligned canvas out)."""
    pixels_per_token = temporal_factor * factor ** 2
    min_pixels *= pixels_per_token
    max_pixels *= pixels_per_token

    def align(v, f):
        return math.ceil(v / f) * f

    def fit_within_budget(aligned_frames):
        if max_pixels < aligned_frames * factor ** 2:
            raise MediaError(f"max_pixels={max_pixels} is too small for one aligned patch")
        low, high = 1, height
        best = (factor, factor)
        while low <= high:
            ch = (low + high) // 2
            cw = max(1, math.floor(width * ch / height))
            ah, aw = align(ch, factor), align(cw, factor)
            if aligned_frames * ah * aw <= max_pixels:
                best = (ah, aw)
                low = ch + 1
            else:
                high = ch - 1
        return best

    aligned_frames = max(temporal_factor, round(num_frames / temporal_factor) * temporal_factor)
    ah, aw = align(height, factor), align(width, factor)
    budget = aligned_frames * ah * aw
    if budget < min_pixels:
        scale = math.sqrt(min_pixels / (num_frames * height * width))
        ah = align(max(1, math.ceil(height * scale)), factor)
        aw = align(max(1, math.ceil(width * scale)), factor)
        budget = aligned_frames * ah * aw
    if budget > max_pixels:
        ah, aw = fit_within_budget(aligned_frames)
    return ah, aw


def _content_size(h, w, th, tw, frames, min_tokens):
    """the processors' resize(): content scale inside the (th, tw) canvas, never upscaled above the min-token floor"""
    ppt = TPATCH * FACTOR ** 2
    scale = min(th / h, tw / w)
    if frames * h * w >= ppt * min_tokens:
        scale = min(1.0, scale)
    return max(1, min(th, math.floor(h * scale))), max(1, min(tw, math.floor(w * scale)))


def _normalize(rgb_u8_hwc, th, tw):
    """uint8 HWC (already content-resized) -> float32 CHW on the (th, tw) canvas: zero pad, /255, CLIP mean/std"""
    h, w = rgb_u8_hwc.shape[:2]
    canvas = np.zeros((th, tw, 3), np.float32)
    canvas[:h, :w] = rgb_u8_hwc
    canvas = (canvas / 255.0 - MEAN) / STD
    return np.ascontiguousarray(canvas.transpose(2, 0, 1))


def patchify_image(chw):
    """(C, H, W) -> [gh*gw, C*T*14*14] (Glm5NextImageProcessorPil.patchify: the frame repeated over T = 2)"""
    c, H, W = chw.shape
    gh, gw = H // PATCH, W // PATCH
    p = chw.reshape(c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH).transpose(1, 4, 2, 5, 0, 3, 6)
    p = np.broadcast_to(p[:, :, :, :, :, None], (*p.shape[:5], TPATCH, *p.shape[5:]))
    return np.ascontiguousarray(p.reshape(gh * gw, c * TPATCH * PATCH * PATCH)), gh, gw


def patchify_video(tchw):
    """(T, C, H, W), T even -> [T/2 * gh*gw, 1176] (Glm5NextVideoProcessor.patchify, batch 1)"""
    T, c, H, W = tchw.shape
    gt, gh, gw = T // TPATCH, H // PATCH, W // PATCH
    p = tchw.reshape(gt, TPATCH, c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    p = p.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(p.reshape(gt * gh * gw, c * TPATCH * PATCH * PATCH)), gt, gh, gw


# ----------------------------------------------------------------------------- sources
def _fetch(url):
    if url.startswith("data:"):
        head, _, data = url.partition(",")
        mime = head[5:].split(";")[0] or "application/octet-stream"
        raw = base64.b64decode(data) if ";base64" in head else urllib.request.unquote(data).encode()
        return raw, mime
    if not url.startswith(("http://", "https://")):
        raise MediaError(f"unsupported media URL scheme: {url[:32]!r}")
    req = urllib.request.Request(url, headers={"User-Agent": "ps5lm-server/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=LIMITS["url_timeout"]) as r:
            raw = r.read(LIMITS["max_bytes"] + 1)
            mime = (r.headers.get_content_type() or "application/octet-stream")
    except Exception as e:
        raise MediaError(f"could not fetch {url[:120]}: {e}")
    if len(raw) > LIMITS["max_bytes"]:
        raise MediaError(f"media at {url[:120]} is larger than {LIMITS['max_bytes'] >> 20} MiB")
    return raw, mime


def load_source(src):
    """Anthropic `source` ({type: base64|url|text|file}) or an OpenAI url string -> (bytes, mime)"""
    if isinstance(src, str):
        return _fetch(src)
    ty = src.get("type")
    if ty == "base64":
        try:
            raw = base64.b64decode(src.get("data", ""), validate=False)
        except Exception as e:
            raise MediaError(f"bad base64 media: {e}")
        return raw, src.get("media_type") or "application/octet-stream"
    if ty == "url":
        return _fetch(src.get("url", ""))
    if ty == "text":
        return src.get("data", "").encode(), src.get("media_type") or "text/plain"
    if ty == "file":
        raise MediaError("file_id sources need the Files API, which this server does not have; send the data inline")
    raise MediaError(f"unsupported media source type {ty!r}")


# ----------------------------------------------------------------------------- media groups
class Group:
    """One vision encoder call: an image, or one video's frames. tokens = the LLM token text that replaces its marker
    (with `<|image|>` runs), runs = the number of placeholder tokens of each run in order, patches = [N, 1176] float32
    in the reference order, grid = [(t, gh, gw)] per run (the engine encodes each (gh, gw) frame pair separately)."""

    def __init__(self, kind, key, text, runs, patches, grids):
        self.kind, self.key, self.text, self.runs, self.patches, self.grids = kind, key, text, runs, patches, grids
        self.h = int.from_bytes(hashlib.sha256(key).digest()[:4], "little") & (VBASE - 1)


def image_group(raw, max_tokens=None):
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception as e:
        raise MediaError(f"unreadable image ({e})")
    if getattr(im, "n_frames", 1) > 1 and im.format == "GIF":   # an animated GIF is a video
        frames = []
        try:
            for i in range(im.n_frames):
                im.seek(i)
                frames.append(np.asarray(im.convert("RGB")))
        except EOFError:
            pass
        dur = (im.info.get("duration") or 100) / 1000.0
        return video_group_frames(frames, 1.0 / max(dur, 1e-3), raw)
    rgb = im.convert("RGB")
    w, h = rgb.size
    th, tw = smart_resize(TPATCH, h, w, TPATCH, FACTOR, LIMITS["image_min_tokens"], max_tokens or LIMITS["image_max_tokens"])
    ch, cw = _content_size(h, w, th, tw, TPATCH, LIMITS["image_min_tokens"])
    if (ch, cw) != (h, w):
        rgb = rgb.resize((cw, ch), Image.BICUBIC)
    patches, gh, gw = patchify_image(_normalize(np.asarray(rgb), th, tw))
    n = gh * gw // (MERGE * MERGE)
    return Group("image", b"img:" + hashlib.sha256(raw).digest(), BOI + IMAGE_TOKEN * n + EOI, [n], patches, [(1, gh, gw)])


def _probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=avg_frame_rate,r_frame_rate,nb_read_packets,nb_frames,duration,width,height:format=duration",
                          "-of", "json", path], capture_output=True, text=True, timeout=60)
    if out.returncode:
        raise MediaError(f"unreadable video: {out.stderr.strip()[:200]}")
    j = json.loads(out.stdout)
    s = (j.get("streams") or [{}])[0]

    def rate(v):
        try:
            a, b = v.split("/")
            return float(a) / float(b) if float(b) else 0.0
        except Exception:
            return 0.0
    fps = rate(s.get("avg_frame_rate", "0/0")) or rate(s.get("r_frame_rate", "0/0")) or 24.0
    n = int(s.get("nb_read_packets") or s.get("nb_frames") or 0)
    dur = float(s.get("duration") or j.get("format", {}).get("duration") or (n / fps if n else 0))
    if not n:
        n = max(1, int(round(dur * fps)))
    return fps, n, dur


def sample_frames(fps, total, duration, target_fps, max_frames):
    """Glm5NextVideoProcessor.sample_frames (+ a frame cap: the PS5 encodes every frame pair on its own GPU)"""
    max_frame_idx = total - 1
    duration = duration or round(max_frame_idx / fps) + 1
    max_seconds = int(duration)
    extract_t = min(int(duration * target_fps), max_frames)
    extract_t = max(extract_t, 1)
    ts = [i / fps for i in range(total)]
    if total < extract_t:
        idx = np.linspace(0, total - 1, extract_t, dtype=int).tolist()
    else:
        idx, cur, inv = [], 0, 1 / target_fps
        for i in range(total):
            if ts[i] >= cur:
                cur += inv
                idx.append(i)
                if cur >= max_seconds:
                    break
    if len(idx) < extract_t:
        a, b = (idx[0], idx[-1]) if idx else (0, max(total - 1, 0))
        idx = np.linspace(a, b, extract_t, dtype=int).tolist()
    elif len(idx) > extract_t:
        idx = np.linspace(0, total - 1, extract_t, dtype=int).tolist()
    seen, uniq = set(), []
    for i in idx:
        if i not in seen:
            seen.add(i)
            uniq.append(i)
    if len(uniq) & 1:
        uniq.append(uniq[-1])
    return uniq, [i / fps for i in uniq]


def video_group(raw):
    with tempfile.NamedTemporaryFile(suffix=".vid", dir="/tmp", delete=True) as f:
        f.write(raw)
        f.flush()
        fps, total, dur = _probe(f.name)
        idx, ts = sample_frames(fps, total, dur, LIMITS["video_fps"], LIMITS["video_max_frames"])
        uniq = sorted(set(idx))
        sel = "+".join(f"eq(n\\,{i})" for i in uniq)
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-vf", f"select='{sel}'", "-fps_mode", "passthrough",
                              "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, timeout=300)
        if out.returncode:
            raise MediaError(f"video decode failed: {out.stderr.decode(errors='replace')[:200]}")
    pngs, b = [], out.stdout
    sig = b"\x89PNG\r\n\x1a\n"
    starts = [m.start() for m in re.finditer(re.escape(sig), b)]
    for a, e in zip(starts, starts[1:] + [len(b)]):
        pngs.append(np.asarray(Image.open(io.BytesIO(b[a:e])).convert("RGB")))
    if not pngs:
        raise MediaError("no frames decoded from the video")
    by = dict(zip(uniq, pngs))
    frames = [by.get(i, pngs[-1]) for i in idx]
    return video_group_frames(frames, None, raw, ts)


def video_group_frames(frames, fps, raw, ts=None):
    if ts is None:   # pre-sampled frames (animated GIF): sample them at the processor rate
        total = len(frames)
        idx, ts = sample_frames(fps, total, total / fps, LIMITS["video_fps"], LIMITS["video_max_frames"])
        frames = [frames[i] for i in idx]
    if len(frames) & 1:
        frames.append(frames[-1])
        ts = list(ts) + [ts[-1]]
    T = len(frames)
    h, w = frames[0].shape[:2]
    th, tw = smart_resize(T, h, w, TPATCH, FACTOR, LIMITS["image_min_tokens"], LIMITS["video_max_tokens"])
    ch, cw = _content_size(h, w, th, tw, T, LIMITS["image_min_tokens"])
    out = []
    for fr in frames:
        im = Image.fromarray(fr)
        if im.size != (w, h):
            im = im.resize((w, h), Image.BICUBIC)
        if (ch, cw) != (h, w):
            im = im.resize((cw, ch), Image.BICUBIC)
        out.append(_normalize(np.asarray(im), th, tw))
    patches, gt, gh, gw = patchify_video(np.stack(out))
    n = gh * gw // (MERGE * MERGE)
    stamps = list(ts)[::2][:gt]
    while len(stamps) < gt:
        stamps.append(stamps[-1] if stamps else 0.0)
    text = BOV + "".join(f"{BOI}{IMAGE_TOKEN * n}{EOI}{t:.1f} seconds" for t in stamps) + EOV
    return Group("video", b"vid:" + hashlib.sha256(raw).digest(), text, [n] * gt, patches, [(1, gh, gw)] * gt)


def pdf_pages(raw, with_images):
    """-> [(page_text, png_bytes | None)] via poppler (pdftotext / pdftoppm)"""
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        p = os.path.join(d, "in.pdf")
        with open(p, "wb") as f:
            f.write(raw)
        info = subprocess.run(["pdfinfo", p], capture_output=True, text=True, timeout=60)
        m = re.search(r"^Pages:\s+(\d+)", info.stdout, re.M)
        if info.returncode or not m:
            raise MediaError(f"unreadable PDF: {info.stderr.strip()[:200]}")
        n = int(m.group(1))
        pages = []
        for i in range(1, n + 1):
            t = subprocess.run(["pdftotext", "-layout", "-f", str(i), "-l", str(i), p, "-"], capture_output=True,
                               text=True, timeout=60).stdout
            png = None
            if with_images and i <= LIMITS["pdf_max_pages_images"]:
                subprocess.run(["pdftoppm", "-f", str(i), "-l", str(i), "-r", str(LIMITS["pdf_dpi"]), "-png", "-singlefile",
                                p, os.path.join(d, "pg")], capture_output=True, timeout=120)
                fp = os.path.join(d, "pg.png")
                if os.path.exists(fp):
                    png = open(fp, "rb").read()
                    os.unlink(fp)
            pages.append((t.rstrip(), png))
        return pages


# ----------------------------------------------------------------------------- request-level bookkeeping
class Media:
    """Collects the media of one request. add(group) -> the marker text that goes into the message content; after the
    template rendered, expand(text) gives (text with every marker replaced by its placeholder tokens, the groups in text
    order); ids() maps the `<|image|>` placeholders of the encoded prompt to virtual ids."""

    def __init__(self, vision):
        self.vision = vision
        self.groups = []

    def add(self, g):
        self.groups.append(g)
        return f"⟦m{len(self.groups) - 1}⟧"

    def add_image(self, raw, max_tokens=None):
        if not self.vision:
            raise MediaError("image input needs the vision encoder, which this engine build does not have yet")
        return self.add(image_group(raw, max_tokens))

    def add_video(self, raw):
        if not self.vision:
            raise MediaError("video input needs the vision encoder, which this engine build does not have yet")
        return self.add(video_group(raw))

    def key_text(self, text):
        """the rendered prompt with each marker replaced by a content hash (the splice / turn-memory key)"""
        return MARK_RE.sub(lambda m: f"⟦{self.groups[int(m.group(1))].key.hex()[:32]}⟧", text)

    def token_text(self, text):
        """the rendered prompt with each marker replaced by its tokens; -> (text, groups in text order)"""
        order = []

        def rep(m):
            g = self.groups[int(m.group(1))]
            order.append(g)
            return g.text
        return MARK_RE.sub(rep, text), order

    @staticmethod
    def virtualize(ids, order):
        """`<|image|>` ids -> virtual ids, run by run in text order (each group may hold several runs: video frames)"""
        runs = [(g, j, n) for g in order for j, n in enumerate(g.runs)]
        out, k, row, ri = [], 0, 0, 0
        # rows are numbered over the whole group: run j of a group starts after its earlier runs
        base_of = {}
        for g in order:
            acc = 0
            for j, n in enumerate(g.runs):
                base_of[(id(g), j)] = acc
                acc += n
        i = 0
        while i < len(ids):
            t = ids[i]
            if t != IMG_ID:
                out.append(t)
                i += 1
                continue
            if ri >= len(runs):
                raise MediaError("the prompt contains a literal <|image|> token that is not an attached image")
            g, j, n = runs[ri]
            if ids[i:i + n] != [IMG_ID] * n:
                raise MediaError("image placeholder tokens do not line up with the attached media")
            b = base_of[(id(g), j)]
            out.extend(VBASE + (g.h + b + r) % VBASE for r in range(n))
            i += n
            ri += 1
        if ri != len(runs):
            raise MediaError("not every attached image found its placeholder in the prompt")
        return out
