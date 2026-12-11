"""glm_server — GLM-5.3-Flash fork of runtime/tools/ps5lm_server.py (HTTP front end for `glm_decode --serve`).
Changes vs the Qwen server: GLM stop ids and chat template (always thinks; Reasoning Effort low | high | max), GLM
tool-call XML (<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>), the engine command line,
<|user|> as the incremental-tokeniser boundary.

Original header (Qwen server):

    sudo python3 ps5lm_server.py --model ~/ps5lm/model --bin ~/ps5lm/build14/flash_decode \
        --shaders ~/ps5lm/build14/shaders [--bits 2] [--pool-gib 8.5] [--port 8081] [--thinking]

The C++ engine owns the GPU, the expert pool and the recurrent/KV state; this process only does HTTP, the
chat template (the model's own chat_template.jinja), tokenisation and output parsing (<think>, qwen3-coder
<tool_call> XML). Requests are served one at a time (batch-1 engine); the engine keeps its state between
requests, so a follow-up turn only prefills its new tokens.

Endpoints: GET /health /v1/models /metrics; POST /v1/chat/completions, /v1/completions, /v1/messages.
"""
import argparse
import array
import ctypes
import bisect
import json
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
from tokenizers import Tokenizer

import glm_media
from glm_media import Media, MediaError

STOP_IDS = [154820, 154827, 154829]   # GLM-5.3-Flash config.json eos_token_id
MODEL_NAME = "glm-5.3-flash-ps5"


# ----------------------------------------------------------------------------- engine process
class Engine:
    def __init__(self, a):
        icd = [] if not a.vk_icd or not os.path.exists(a.vk_icd) else ["VK_ICD_FILENAMES=" + a.vk_icd]   # window 19: patched RADV
        cmd = ["sudo", *icd, a.bin, "--serve", "--dir", a.pack_dir, "--shaders", a.shaders, "--pack", a.pack,
               "--pool-mib", str(a.pool_mib), "--max-ctx", str(a.max_ctx)]
        if a.engine_args:  # S20: e.g. "--kv k8v4 --kv-base 16384" (quantized / elastic KV)
            cmd += a.engine_args.split()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        ready = self.p.stdout.readline().split()
        if not ready or ready[0] != "READY":
            raise RuntimeError(f"engine failed to start: {ready}")
        self.info = dict(kv.split("=") for kv in ready[1:])
        self.last_info = ""
        self.args = {"pack": a.pack, "pool_mib": a.pool_mib, "max_ctx": a.max_ctx}
        self.lock = threading.Lock()
        self.last = {}
        self.totals = {"requests": 0, "prompt_tokens": 0, "reused_tokens": 0, "gen_tokens": 0, "gen_s": 0.0, "prefill_s": 0.0}

    def _send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def generate(self, ids, max_new, sp, snaps, cancelled, on_progress=None):
        """Yields token ids; the final stats dict is stored in self.last. Caller must hold self.lock.
        S20: `P <done> <total>` lines (prefill progress, one per batched chunk group) go to on_progress(done, total)."""
        f = lambda k, d: sp.get(k) if sp.get(k) is not None else d
        # GLM: the yamz pack's sampling card is temperature 1.0 / top_p 0.95 (no greedy); requests can override
        req = (f"G n={max_new} t={f('temperature', 1.0)} p={f('top_p', 0.95)} k={f('top_k', 0)} m={f('min_p', 0)} "
               f"r={f('repetition_penalty', 1)} pp={f('presence_penalty', 0)} fp={f('frequency_penalty', 0)} "
               f"s={f('seed', 0)} snap={','.join(str(s) for s in snaps if 0 < s <= len(ids))} "
               f"stop={','.join(map(str, STOP_IDS))} ids={','.join(map(str, ids))}")
        self._send(req)
        sent_cancel = False
        while True:
            parts = self.p.stdout.readline().split()
            if not parts:
                raise RuntimeError("engine exited")
            if parts[0] == "T":
                if cancelled() and not sent_cancel:
                    self._send("X")
                    sent_cancel = True
                yield int(parts[1])
            elif parts[0] == "P":
                if cancelled() and not sent_cancel:  # a client that left during a long prefill stops it
                    self._send("X")
                    sent_cancel = True
                if on_progress and len(parts) >= 3:
                    on_progress(int(parts[1]), int(parts[2]))
            elif parts[0] == "D":
                st = dict(kv.split("=", 1) for kv in parts[1:])
                self.last = st
                t = self.totals
                t["requests"] += 1
                t["prompt_tokens"] += int(st.get("prompt", 0))
                t["reused_tokens"] += int(st.get("reused", 0))
                t["gen_tokens"] += int(st.get("gen", 0))
                t["gen_s"] += float(st.get("gen_s", 0))
                t["prefill_s"] += float(st.get("prefill_s", 0))
                return

    def command(self, line):
        with self.lock:
            self._send(line)
            return self.p.stdout.readline().strip()

    def command_nowait(self, line):
        """S18: the engine's answer, or the previous one while a generation holds the engine."""
        if not self.lock.acquire(blocking=False):
            return self.last_info
        try:
            self._send(line)
            self.last_info = self.p.stdout.readline().strip()
            return self.last_info
        finally:
            self.lock.release()


# ----------------------------------------------------------------------------- template + parsing
def make_template(model_dir):
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise ValueError(msg)

    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)  # HF semantics: no HTML escaping
    path = os.path.join(model_dir, "zai", "chat_template.jinja")   # 2026-11-18: the official template (images / video)
    if not os.path.exists(path):
        path = os.path.join(model_dir, "chat_template.jinja")
    with open(path, encoding="utf-8") as fh:
        return env.from_string(fh.read())


TOOL_RE = re.compile(r"<tool_call>\s*([^<\n]+?)\s*((?:<arg_key>.*?</arg_value>\s*)*)</tool_call>", re.S)   # GLM template L50/L162
PARAM_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)


def coerce(v, schema):
    """GLM <arg_value>s are raw text for strings, JSON otherwise (template L163); convert by the schema type."""
    t = (schema or {}).get("type")
    if t == "string":
        return v
    try:
        return json.loads(v)
    except Exception:
        return v


def parse_output(text, tools, thinking, forced=False):
    """-> (reasoning, content, [ {name, arguments(dict)} ]). forced = the thinking budget closed the think block."""
    reasoning = ""
    if thinking:
        if "</think>" in text:
            reasoning, text = text.split("</think>", 1)
            reasoning = reasoning.replace("<think>", "").strip()
            extra, text = split_stray(text, forced or not reasoning)
            if extra.strip():
                reasoning = (reasoning + "\n\n" + extra.strip()).strip()
        else:
            return text.strip(), "", []
    calls = []
    schemas = {}
    for t in tools or []:
        fn = t.get("function", t)
        schemas[fn.get("name")] = (fn.get("parameters") or fn.get("input_schema") or {}).get("properties", {})
    for m in TOOL_RE.finditer(text):
        name = m.group(1).strip()
        args = {k.strip(): coerce(v, schemas.get(name, {}).get(k.strip())) for k, v in PARAM_RE.findall(m.group(2))}
        calls.append({"name": name, "arguments": args})
    if calls:
        text = text[: text.find("<tool_call>")]
    return reasoning, text.strip(), calls


def tool_schemas(tools):
    out = {}
    for t in tools or []:
        fn = t.get("function", t)
        out[fn.get("name")] = (fn.get("parameters") or fn.get("input_schema") or {}).get("properties", {})
    return out


def _held(s, tag):
    """length of the longest suffix of s that is a proper prefix of tag (text to hold back)"""
    for k in range(min(len(tag) - 1, len(s)), 0, -1):
        if s.endswith(tag[:k]):
            return k
    return 0


class ToolStream:
    """2026-11-19: incremental GLM tool-call XML -> streamed tool calls (the TUI showed nothing while a 10 kB run_code was
    written). feed(t) takes the whole tool text so far (from the first <tool_call>) and returns events
    ("start", i, name) / ("json", i, fragment) / ("stop", i). The fragments of one call concatenate to the JSON of the
    arguments parse_output() returns: string arguments stream as escaped chunks, others are sent whole once closed."""

    def __init__(self, schemas):
        self.schemas, self.pos, self.state, self.calls = schemas, 0, "idle", []
        self.vstart = 0

    def feed(self, t):
        ev = []
        while True:
            rest = t[self.pos:]
            if self.state == "idle":
                i = rest.find("<tool_call>")
                if i < 0:
                    return ev
                self.pos += i + len("<tool_call>")
                self.state = "name"
            elif self.state == "name":
                i = rest.find("<")
                if i < 0:
                    return ev
                name = rest[:i].strip()
                if not name or "\n" in name:
                    self.state = "bad"
                    return ev
                self.calls.append({"name": name, "arguments": {}, "done": False})
                ev.append(("start", len(self.calls) - 1, name))
                self.pos += i
                self.state = "args"
            elif self.state == "args":
                s = rest.lstrip()
                skip = len(rest) - len(s)
                c = self.calls[-1]
                if s.startswith("</tool_call>"):
                    ev.append(("json", len(self.calls) - 1, "}" if c.get("opened") else "{}"))
                    ev.append(("stop", len(self.calls) - 1))
                    c["done"] = True
                    self.pos += skip + len("</tool_call>")
                    self.state = "idle"
                    continue
                m = re.match(r"<arg_key>(.*?)</arg_key>\s*<arg_value>", s, re.S)
                if not m:
                    if "<arg_key>".startswith(s) or "</tool_call>".startswith(s) or s.startswith("<arg_key>"):
                        return ev   # incomplete: wait
                    self.state = "bad"
                    return ev
                key = m.group(1).strip()
                c["key"] = key
                c["string"] = (self.schemas.get(c["name"], {}).get(key) or {}).get("type") == "string"
                frag = ("{" if not c.get("opened") else ", ") + json.dumps(key, ensure_ascii=False) + ": "
                c["opened"] = True
                if c["string"]:
                    frag += '"'
                ev.append(("json", len(self.calls) - 1, frag))
                self.pos += skip + m.end()
                self.vstart = self.pos
                self.state = "value"
            elif self.state == "value":
                c = self.calls[-1]
                j = rest.find("</arg_value>")
                if j < 0:
                    if c["string"]:
                        n = len(rest) - _held(rest, "</arg_value>")
                        if n > 0:
                            ev.append(("json", len(self.calls) - 1, json.dumps(rest[:n], ensure_ascii=False)[1:-1]))
                            self.pos += n
                    return ev
                v = t[self.vstart: self.pos + j]
                if c["string"]:
                    ev.append(("json", len(self.calls) - 1, json.dumps(rest[:j], ensure_ascii=False)[1:-1] + '"'))
                    c["arguments"][c["key"]] = v
                else:
                    val = coerce(v, {})
                    c["arguments"][c["key"]] = val
                    ev.append(("json", len(self.calls) - 1, json.dumps(val, ensure_ascii=False)))
                self.pos += j + len("</arg_value>")
                self.state = "args"
            else:   # "bad": malformed XML; the final parse decides
                return ev


def _media_items(media, ty, src):
    """one image / video block -> template content items (text items carrying media markers)"""
    raw, mime = glm_media.load_source(src)
    if ty == "video" or mime.startswith("video/"):
        return [{"type": "text", "text": media.add_video(raw)}]
    return [{"type": "text", "text": media.add_image(raw)}]


def _document_items(media, b):
    """Anthropic document block (PDF / plain text / content blocks) -> items: page text (+ page images with vision)"""
    src = b.get("source") or {}
    title = b.get("title")
    head = [{"type": "text", "text": f"<document title={json.dumps(title, ensure_ascii=False)}>\n" if title else "<document>\n"}]
    tail = [{"type": "text", "text": "\n</document>"}]
    if b.get("context"):
        head.append({"type": "text", "text": str(b["context"]) + "\n"})
    if src.get("type") == "content":
        return head + _blocks_to_items(media, src.get("content") or []) + tail
    raw, mime = glm_media.load_source(src)
    if mime == "application/pdf" or raw[:5] == b"%PDF-":
        items = []
        for i, (txt, png) in enumerate(glm_media.pdf_pages(raw, media.vision)):
            items.append({"type": "text", "text": f"\n--- page {i + 1} ---\n"})
            if png is not None:
                items.append({"type": "text", "text": media.add_image(png, glm_media.LIMITS["pdf_page_tokens"])})
            if txt.strip():
                items.append({"type": "text", "text": "\n" + txt})
        return head + items + tail
    if mime.startswith("image/"):
        return head + _media_items(media, "image", src) + tail
    return head + [{"type": "text", "text": raw.decode("utf-8", errors="replace")}] + tail


def _blocks_to_items(media, blocks):
    items = []
    for b in blocks if isinstance(blocks, list) else [{"type": "text", "text": str(blocks)}]:
        if isinstance(b, str):
            items.append({"type": "text", "text": b})
            continue
        ty = b.get("type")
        if ty in ("text", "input_text", "output_text"):
            items.append({"type": "text", "text": b.get("text", "")})
        elif ty in ("image", "video"):
            items += _media_items(media, ty, b.get("source") or b.get("url") or {})
        elif ty == "document":
            items += _document_items(media, b)
        elif ty == "search_result":
            items.append({"type": "text", "text": f"<search_result source={json.dumps(b.get('source', ''))} title={json.dumps(b.get('title', ''))}>\n"})
            items += _blocks_to_items(media, b.get("content") or [])
            items.append({"type": "text", "text": "\n</search_result>"})
        elif ty in ("image_url", "video_url", "input_image"):   # OpenAI parts
            u = b.get(ty) if ty != "input_image" else b.get("image_url")
            url = u.get("url", "") if isinstance(u, dict) else (u or "")
            items += _media_items(media, "video" if ty == "video_url" else "image", url)
        elif ty in ("input_audio", "audio", "audio_url"):
            raise MediaError("audio input is not supported: GLM-5.3-Flash has no audio encoder")
        # cache_control-only / unknown server blocks carry no prompt content
    return items


def _collapse(items):
    """the content as one string (markers stand in for media; the prompt is byte-identical to the text-only path)"""
    return "".join(i["text"] for i in items)


def anthropic_to_messages(body, media):
    msgs = []
    if body.get("system"):
        s = body["system"]
        msgs.append({"role": "system", "content": s if isinstance(s, str) else _collapse(_blocks_to_items(media, s))})
    for m in body.get("messages", []):
        c = m.get("content")
        if isinstance(c, str):
            msgs.append({"role": m["role"], "content": c})
            continue
        text, calls, thought = [], [], []
        for b in c or []:
            ty = b.get("type")
            if ty == "thinking":  # S20: a returned thinking block = the turn's reasoning_content
                thought.append(b.get("thinking", ""))
            elif ty == "redacted_thinking":
                continue
            elif ty in ("tool_use", "server_tool_use"):
                calls.append({"id": b.get("id", ""), "function": {"name": b["name"], "arguments": b.get("input", {})}})
            elif ty == "tool_result":
                rc = b.get("content", "")
                items = [{"type": "text", "text": rc}] if isinstance(rc, str) else _blocks_to_items(media, rc)
                if b.get("is_error"):
                    items = [{"type": "text", "text": "Error: "}] + items
                msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""), "content": _collapse(items)})
            else:
                text += _blocks_to_items(media, [b])
        if text or calls or m["role"] == "assistant":
            mm = {"role": m["role"], "content": _collapse(text)}
            if thought and m["role"] == "assistant":
                mm["reasoning_content"] = "".join(thought)
            if calls:
                mm["tool_calls"] = calls
            msgs.append(mm)
    tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                               "parameters": t.get("input_schema", {})}}
             for t in body.get("tools", []) if t.get("name") and (t.get("type") in (None, "custom") or "input_schema" in t)]
    return msgs, tools


def openai_messages(msgs, media):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            tc = []
            for c in m["tool_calls"]:
                fn = dict(c.get("function", c))
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except Exception:
                        fn["arguments"] = {}
                tc.append({"id": c.get("id", ""), "function": fn})
            m["tool_calls"] = tc
        if m.get("content") is None:
            m["content"] = ""
        elif isinstance(m["content"], list):
            m["content"] = _collapse(_blocks_to_items(media, m["content"]))
        out.append(m)
    return out


def tool_choice_note(tc):
    """Anthropic / OpenAI tool_choice -> (tools on?, an instruction for the model or None)"""
    if tc is None:
        return True, None
    ty = tc if isinstance(tc, str) else tc.get("type")
    if ty == "none":
        return False, None
    if ty in ("any", "required"):
        return True, "In this turn you must call one of the provided tools."
    if ty in ("tool", "function"):
        name = tc.get("name") or (tc.get("function") or {}).get("name")
        return True, f"In this turn you must call the tool `{name}`."
    return True, None


# ----------------------------------------------------------------------------- server
def model_card():
    return {"id": MODEL_NAME, "object": "model", "type": "model", "owned_by": "ps5lm", "display_name": "GLM-5.3-Flash (PS5)",
            "created_at": "2026-11-17T00:00:00Z", "created": 1794873600,
            "capabilities": {"input": ["text"] + (["image", "video", "pdf"] if State.vision else ["pdf"]), "output": ["text", "tool_use"]}}


def vision_prepare(media):
    """hand every media group to the engine (V command): it encodes a group only when one of its rows is prefilled, and
    keeps the embeddings by content hash, so an image already in the live state / a resumed session costs nothing"""
    os.makedirs(State.vis_dir, exist_ok=True)
    for g in media.groups:
        path = os.path.join(State.vis_dir, f"{g.h:08x}.f16")
        if not os.path.exists(path):
            g.patches.astype("float16").tofile(path + ".tmp")
            os.replace(path + ".tmp", path)
        grids = ",".join(f"{t}x{h}x{w}" for t, h, w in g.grids)
        r = State.engine.command(f"V h={g.h} rows={sum(g.runs)} grids={grids} path={path}")
        if not r.startswith("VOK"):
            raise RuntimeError(f"vision encoder: {r}")
    try:   # keep the patch / embedding cache under 4 GB (oldest first)
        fs = sorted((os.path.join(State.vis_dir, f) for f in os.listdir(State.vis_dir)), key=os.path.getmtime)
        tot = sum(os.path.getsize(f) for f in fs)
        for f in fs:
            if tot <= 4 << 30:
                break
            tot -= os.path.getsize(f)
            os.unlink(f)
    except OSError:
        pass


class State:
    engine: Engine
    tok: Tokenizer
    tmpl: jinja2.Template
    thinking_default: bool
    effort_default: str = None             # None = the template's own default (max)
    budgets = {"low": 1024, "high": 4096, "max": None}  # GLM thinking budgets (tokens) per effort
    default_max = 65536                     # S20: max_tokens when the request gives none (capped by the context left)
    turns = []                              # S20: recent finished turns (prompt text/ids + the raw generated ids)
    turns_lock = threading.Lock()
    turns_dir = None                        # S25: the turns on disk, next to the engine's session store (--kv-store)
    im_start = None                         # S33: id of <|im_start|>; enc: the incremental tokeniser (EncCache)
    enc = None
    vision = False                          # the engine has the vision encoder (READY vision=1)
    vis_dir = "/home/steam/ps5lm/glm/vis"   # patch files for the engine's V command (SSD, not tmpfs: RAM is full)


# reasoning effort: the GLM template accepts low / high (anything else = max); map every API's spelling onto it
EFFORTS = {"max": "max", "maximum": "max", "xhigh": "max", "high": "high", "medium": "high", "default": "high",
           "normal": "high", "low": "low", "minimal": "low", "min": "low"}   # GLM template: low | high | max
EFFORT_OFF = {"none", "off", "disabled", "false", "no"}
# Budget forcing (Qwen3 / s1 style): when the thinking budget runs out the server waits for the end of a sentence or line
# (at most LANDING more tokens) and appends a closing phrase + </think>. 2026-11-19: the bare "\n</think>" cut GLM
# mid-sentence (5 of 20 thinking steps in a dsh-tui session) and the model then kept reasoning in the visible answer.
FORCE_END = "\n\nI have thought enough; now I act on what I have.\n</think>\n\n"
LANDING = 96
# GLM sometimes closes an EMPTY think block (or one the budget forced shut), reasons in the answer anyway and closes a
# second </think> (32 of 366 steps in that session). Text before such a stray tag, within PROBATION characters and before
# any tool call, is reasoning; a stray tag further on is dropped. parse_output and the stream apply the same rule.
PROBATION = 1500


def split_stray(c, probation):
    """c = the text after the first </think> -> (extra reasoning, answer text)"""
    if not probation:
        return "", c
    j, k = c.find("</think>"), c.find("<tool_call>")
    if j < 0 or 0 <= k < j:
        return "", c
    if j <= PROBATION:
        return c[:j], c[j + len("</think>"):]
    return "", c[:j] + c[j + len("</think>"):]


def thinking_options(body, anthropic):
    """-> (template kwargs with enable_thinking/reasoning_effort resolved, thinking budget in tokens or None)."""
    kw = dict(body.get("chat_template_kwargs") or {})
    eff = kw.pop("reasoning_effort", None)
    budget = body.get("thinking_budget", body.get("max_thinking_tokens"))
    r = body.get("reasoning")  # OpenRouter style: {"effort": ..., "max_tokens": ..., "enabled": ...}
    if isinstance(r, dict):
        eff = r.get("effort", eff)
        budget = r.get("max_tokens", budget)
        if r.get("enabled") is False:
            kw["enable_thinking"] = False
    if body.get("reasoning_effort") is not None:
        eff = body["reasoning_effort"]
    oc = body.get("output_config")  # Anthropic effort parameter
    if isinstance(oc, dict) and oc.get("effort") is not None:
        eff = oc["effort"]
    th = body.get("thinking")
    if isinstance(th, dict):
        ty = th.get("type")
        if ty == "disabled":
            kw["enable_thinking"] = False
        elif ty in ("enabled", "adaptive"):
            kw["enable_thinking"] = True
            b = th.get("budget_tokens")
            if b:
                budget = b
                if eff is None:
                    # 2026-11-19: pi-ai's budget mode sends 1024/2048/8192/16384 for minimal/low/medium/high; "< 2048" turned
                    # a client's LOW into the template's High (a dsh-tui session thought at High, cut at 2048 tokens)
                    eff = "low" if b <= 2048 else "medium" if b <= 8192 else "xhigh"
    elif isinstance(th, bool):
        kw["enable_thinking"] = th
    if isinstance(eff, str):
        e = eff.strip().lower()
        if e in EFFORT_OFF:   # GLM always thinks: "off" = the shortest effort
            kw["reasoning_effort"] = "low"
        elif e in EFFORTS:
            kw.setdefault("enable_thinking", True)
            kw["reasoning_effort"] = EFFORTS[e]
        else:
            raise ValueError(f"unknown reasoning effort {eff!r} (use low, high, max or none)")
    # 2026-11-17 O1: enable_thinking=false used to become "low effort" (the reasoning still landed in the answer).
    # GLM's template has no off switch, but it renders an earlier answer without reasoning as <think></think>: the
    # generation prompt ends with "<think>", so thinking off = close that block in the prompt (see render).
    think = kw.pop("enable_thinking", True) is not False
    kw["_think_off"] = not think
    if think:
        if "reasoning_effort" not in kw and State.effort_default:
            kw["reasoning_effort"] = State.effort_default
        if budget is None:
            budget = State.budgets.get(kw.get("reasoning_effort", "max"))
    else:
        kw.pop("reasoning_effort", None)
    return kw, (int(budget) if think and budget else None)


IM_START = "<|user|>"   # GLM: each user turn starts with this special token (EncCache boundary)

# S34: glibc gives each concurrently running request thread its own malloc arena and keeps every arena's high-water mark
# after the request: the same 145k-token conversation replayed with the dashboard polling grew this process 151 -> 181
# MiB and still climbing (208 MiB at the 2026-11-10 OOM kill; 134 at start). malloc_trim(0) after each request returns
# the free pages of all arenas (120-130 MiB flat in the same test). A few ms per request.
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:
    _LIBC = None


def trim_heap():
    if _LIBC is not None:
        _LIBC.malloc_trim(0)


class EncCache:
    """S33: incremental tokenisation. Encoding a 194k-token conversation costs 0.4 s of every request's TTFT, and an agent
    turn only appends to the previous prompt. The tokeniser splits added special tokens out before any pre-tokenising, so
    encode(A + B) == encode(A) + encode(B) whenever B starts with <|im_start|>: the ids of the longest shared prefix up to
    such a boundary are reused and only the rest is encoded. Each entry keeps the char offset and the token index of
    every <|im_start|>; an entry whose counts disagree (the literal never tokenised as the special token) is not kept."""

    def __init__(self, n=4):
        self.n, self.items, self.lock = n, [], threading.Lock()
        self.memo = {}

    def _bounds(self, text, ids):
        cs = [m.start() for m in re.finditer(re.escape(IM_START), text)]
        ts = [i for i, t in enumerate(ids) if t == State.im_start]
        return (cs, ts) if len(cs) == len(ts) else None

    @staticmethod
    def _common(a, b):
        lo, hi = 0, min(len(a), len(b))  # longest m with a[:m] == b[:m] (bisection on C-speed slice compares)
        while lo < hi:
            m = (lo + hi + 1) // 2
            if a[:m] == b[:m]:
                lo = m
            else:
                hi = m - 1
        return lo

    def encode(self, text):
        with self.lock:
            items = list(self.items)
        best = None
        for it in items:
            c = self._common(text, it[0])
            cs, ts = it[2]
            j = bisect.bisect_right(cs, c) - 1  # the last boundary inside the shared prefix: text[cs[j]:] starts with IM_START
            while j >= 0 and not text.startswith(IM_START, cs[j]):
                j -= 1
            if j >= 0 and (best is None or cs[j] > best[0]):
                best = (cs[j], it[1][: ts[j]])
        if best and best[0] > 0:
            ids = list(best[1]) + State.tok.encode(text[best[0]:], add_special_tokens=False).ids
        else:
            ids = State.tok.encode(text, add_special_tokens=False).ids
        bd = self._bounds(text, ids)
        if bd:
            with self.lock:
                self.items = [x for x in self.items if not text.startswith(x[0])][-(self.n - 1):] + [(text, array.array("i", ids), bd)]
        return ids

    def encode_memo(self, text):  # the system/tools block: identical across requests
        ids = self.memo.get(text)
        if ids is None:
            ids = State.tok.encode(text, add_special_tokens=False).ids
            if len(self.memo) > 16:
                self.memo.clear()
            self.memo[text] = ids
        return ids


def render(msgs, tools, kw, media=None, prefill=None):
    """-> (ids, snaps, key text, how). Media: the template output carries one marker per image / video; the KEY text (splice
    and turn memory) has a content hash per marker, the TOKEN text the placeholder tokens, and the placeholder ids become
    per-image virtual ids (glm_media). prefill = an Anthropic assistant prefill: the generation continues that text."""
    kw = dict(kw)
    off = kw.pop("_think_off", False)
    text = State.tmpl.render(messages=msgs, tools=tools or None, add_generation_prompt=True, **kw)
    if (off or prefill is not None) and text.endswith("<think>"):
        text += "</think>"   # O1: answer directly (the template's own no-reasoning form)
    if prefill:
        text += prefill
    media = media or Media(False)
    key = media.key_text(text)
    ids, how = splice(msgs, tools, kw, text, key, media)  # S33: before any full encode (a spliced prompt never needed it)
    if ids is None:
        tt, order = media.token_text(text)
        ids, how = Media.virtualize(State.enc.encode(tt), order) if order else State.enc.encode(tt), "render"
    # Snapshot positions: the end of the system/tools block (shared across conversations) + the whole prompt.
    snaps = [len(ids)]
    cut = text.find(IM_START)
    if cut > 0 and not glm_media.MARK_RE.search(text, 0, cut):
        pre = State.enc.encode_memo(text[:cut])
        if len(pre) < len(ids) and ids[: len(pre)] == pre:
            snaps.insert(0, len(pre))
    return ids, snaps, key, how


def splice(msgs, tools, kw, text, key, media):
    """S20 follow-up turns: put back the engine's OWN tokens for the previous assistant turn (its raw reasoning + answer,
    exactly as generated), so the engine continues its live state (only the new user turn is prefilled) instead of
    re-prefilling a re-tokenised, reasoning-stripped copy. The template preserves past reasoning by default
    (preserve_thinking), so this is also the format the model expects. Turns are matched on the KEY text (media hashed)."""
    with State.turns_lock:
        turns = list(State.turns)
    for c in reversed(turns):
        n = c["n"]
        if len(msgs) <= n + 1 or not key.startswith(c["text"]):
            continue
        m = msgs[n]
        if m.get("role") != "assistant" or (m.get("content") or "").strip() != c["content"]:
            continue
        if [((tc.get("function") or tc).get("name")) for tc in (m.get("tool_calls") or [])] != c["calls"]:
            continue
        try:
            upto = State.tmpl.render(messages=msgs[: n + 1], tools=tools or None, add_generation_prompt=False, **kw)
        except Exception:
            continue
        if not text.startswith(upto):
            continue
        # GLM (2026-11-17): a turn is "<|assistant|><think>..</think>answer" and the next turn starts with its special token
        # (<|user|> / <|observation|>), which is exactly the token generation stopped on (gen ends with it). The engine's
        # own tokens replace the re-rendered (reasoning-stripped) turn; the stop token IS the next turn's first token.
        tail = text[len(upto):]
        gen = list(c["gen"])
        nxt = next((m for m in ("<|user|>", "<|observation|>") if tail.startswith(m)), None)
        if nxt is None:
            continue
        if gen and gen[-1] == State.tok.token_to_id(nxt):
            tail = tail[len(nxt):]
        elif gen and gen[-1] in STOP_IDS:
            continue   # stopped on another end token (<|endoftext|>): the history differs, re-render
        tt, order = media.token_text(tail)
        rest = State.tok.encode(tt, add_special_tokens=False).ids
        if order:
            rest = Media.virtualize(rest, order)
        return list(c["ids"]) + gen + rest, "splice"
    return None, "render"


def remember_turn(text, ids, gen, n_msgs, content, calls, cut=False):
    # cut (S25): the turn ended at max_tokens. The template closes it with <|im_end|> when it comes back as history,
    # so that is what follows the engine's own tokens; without this the next turn re-tokenised the cut answer and
    # the engine fell back to the snapshot before the whole previous prompt.
    # GLM: ported 2026-11-17 (splice above): follow-up turns continue the engine's live state instead of re-prefilling
    # the previous answer (and its reasoning) re-rendered.
    # ids as 4-byte arrays (a list of 120k Python ints is 4 MB; eight turns of a long conversation were 70 MB)
    turn = {"text": text, "ids": array.array("i", ids), "gen": array.array("i", gen), "n": n_msgs, "content": content.strip(),
            "calls": [c["name"] for c in calls]}
    with State.turns_lock:
        State.turns.append(turn)
        del State.turns[:-8]
    save_turn(turn)


# S25: the turns survive a restart. The engine keeps conversations on the SSD (--kv-store); they are found again only
# if the next request carries the same token ids, and for an assistant turn those are the ids the engine generated
# (raw reasoning included), which only this table knows. One JSON file per turn, the newest 8 kept.
def save_turn(turn):
    d = State.turns_dir
    if not d:
        return
    try:
        os.makedirs(d, exist_ok=True)
        name = os.path.join(d, f"{time.time_ns()}.json")
        with open(name + ".tmp", "w") as f:
            json.dump({**turn, "ids": turn["ids"].tolist(), "gen": turn["gen"].tolist()}, f)
        os.replace(name + ".tmp", name)
        for old in sorted(x for x in os.listdir(d) if x.endswith(".json"))[:-8]:
            os.unlink(os.path.join(d, old))
    except OSError as e:
        print(f"turns: not saved ({e})", flush=True)


def load_turns():
    d = State.turns_dir
    if not d or not os.path.isdir(d):
        return
    for x in sorted(x for x in os.listdir(d) if x.endswith(".json"))[-8:]:
        try:
            t = json.load(open(os.path.join(d, x)))
            t["ids"], t["gen"] = array.array("i", t["ids"]), array.array("i", t["gen"])
            State.turns.append(t)
        except (OSError, ValueError, KeyError):
            pass
    print(f"turns: {len(State.turns)} restored from {d}", flush=True)


class Decoder:
    """Incremental detokeniser that never emits a partial UTF-8 character. S20: O(1) per token (prefix/read offsets,
    vLLM-style) instead of decoding the whole output every token (16k-token thinking made that quadratic)."""

    def __init__(self):
        self.ids, self.text, self.p, self.r = [], "", 0, 0

    def add(self, t):
        self.ids.append(t)
        prefix = State.tok.decode(self.ids[self.p:self.r], skip_special_tokens=False) if self.r > self.p else ""
        new = State.tok.decode(self.ids[self.p:], skip_special_tokens=False)
        if len(new) <= len(prefix) or new.endswith("�"):
            return ""
        d = new[len(prefix):]
        self.p, self.r = self.r, len(self.ids)
        self.text += d
        return d


def sampling(body):
    sp = {k: body.get(k) for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
                                     "frequency_penalty", "seed")}
    return sp


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _err(self, code, msg, kind=None):
        """Anthropic error shape on /v1/messages*, OpenAI's elsewhere"""
        kind = kind or {400: "invalid_request_error", 404: "not_found_error", 413: "request_too_large", 500: "api_error"}.get(code, "api_error")
        if self.path.startswith("/v1/messages"):
            return self._json(code, {"type": "error", "error": {"type": kind, "message": msg}})
        return self._json(code, {"error": {"message": msg, "type": kind, "code": code}})

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _sse_start(self):
        self.started = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _sse(self, data, event=None):
        try:
            if event:
                self.wfile.write(f"event: {event}\n".encode())
            self.wfile.write(f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n".encode())
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False

    MAX_BODY = 64 << 20  # 64 MiB cap (supports large base64 images/PDFs while preventing OOM)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version")
        self.end_headers()

    def do_HEAD(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/chat", "/index.html"):  # S17: browser chat page (same origin as the API)
            try:
                page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ps5lm_chat.html"), "rb").read()
            except OSError:
                return self._json(404, {"error": "ps5lm_chat.html missing next to the server"})
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        if self.path == "/health":
            return self._json(200, {"status": "ok", **State.engine.info})
        if self.path == "/v1/models" or self.path.startswith("/v1/models?"):
            return self._json(200, {"object": "list", "data": [model_card()], "has_more": False, "first_id": MODEL_NAME, "last_id": MODEL_NAME})
        if self.path.startswith("/v1/models/"):
            return self._json(200, model_card())
        if self.path == "/metrics":
            t = dict(State.engine.totals)
            t["gen_tps"] = t["gen_tokens"] / t["gen_s"] if t["gen_s"] else 0
            return self._json(200, {"totals": t, "last": State.engine.last, "engine": State.engine.command_nowait("I"),
                                    "info": State.engine.info, "args": State.engine.args})
        self._err(404, f"no route {self.path}")

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            clen = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self._err(400, "invalid Content-Length")
        if clen < 0 or clen > self.MAX_BODY:
            return self._err(413, f"request body too large (max {self.MAX_BODY >> 20} MiB)")
        try:
            body = json.loads(self.rfile.read(clen) or b"{}")
        except Exception:
            return self._err(400, "request body is not valid JSON")
        if not isinstance(body, dict):
            return self._err(400, "request body must be a JSON object")
        self.started = False
        try:
            if path == "/v1/chat/completions":
                return self.chat(body, anthropic=False)
            if path == "/v1/messages":
                return self.chat(body, anthropic=True)
            if path == "/v1/messages/count_tokens":
                return self.count_tokens(body)
            if path == "/v1/completions":
                return self.completion(body)
            return self._err(404, f"no route {self.path}")
        except (ValueError, KeyError, TypeError) as e:   # MediaError is a ValueError
            if self.started:
                return self._sse({"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}}, "error")
            return self._err(400, str(e))
        except Exception as e:
            import traceback
            traceback.print_exc()
            if self.started:
                return self._sse({"type": "error", "error": {"type": "api_error", "message": f"{type(e).__name__}: {e}"}}, "error")
            return self._err(500, f"{type(e).__name__}: {e}")
        finally:
            del body
            trim_heap()

    # ---- core generation loop shared by every endpoint ----
    def run(self, ids, snaps, max_new, sp, stops, on_delta, think=False, budget=None, on_progress=None, on_force=None):
        """Streams text deltas to on_delta(str) -> bool (False = client gone). Returns (text, finish, stats, gen_ids).
        S20: think = the prompt opened a <think> block; budget = max thinking tokens: when it runs out the engine is
        stopped and FORCE_END is appended (the engine continues its live state, so the forced tokens are just a short
        batched prefill), then the answer is generated with the rest of max_new. gen_ids = every token the engine printed
        (+ the forced ones), for the follow-up splice."""
        dec = Decoder()
        text, finish = "", "length"
        gone, cancel = [False], [False]  # client left / stop the engine (stop string, budget, client)
        held = ""
        gen_ids, n_think, budget_hit = [], 0, False
        stop_hit = [None]
        keep = max((len(s) - 1 for s in stops if s), default=0)
        tot = {"gen": 0, "gen_s": 0.0, "prefill_s": 0.0}
        first = None  # stats of the first engine request: where the prompt resumed (a forced end of thinking adds a second one)

        def push(d):
            nonlocal text, held, finish
            text += d
            hit = next((s for s in stops if s and s in text), None)
            if hit:
                text = text[: text.find(hit)]
                finish = "stop"
                stop_hit[0] = hit
                cancel[0] = True  # cancels the engine at the next token
                return False
            emit = held + d  # hold back a possible partial stop string
            held = emit[-keep:] if keep else ""
            emit = emit[: len(emit) - len(held)] if keep else emit
            if emit and not on_delta(emit):
                gone[0] = cancel[0] = True
            return True

        def _on_prog(done, total):
            if on_progress and on_progress(done, total) is False:
                gone[0] = cancel[0] = True

        with State.engine.lock:
            cur, cur_snaps, left, in_think = ids, snaps, max_new, think
            while True:
                done, forced, seg = False, False, []
                # Always drain the generator to the engine's "D" line (keeps the stdin/stdout protocol in sync).
                for t in State.engine.generate(cur, left, sp, cur_snaps, lambda: cancel[0], _on_prog):
                    seg.append(t)
                    if done:
                        continue
                    if t in STOP_IDS:
                        finish = "stop"
                        done = True
                        continue
                    if in_think:
                        n_think += 1
                    d = dec.add(t)
                    if d and not push(d):
                        done = True
                        continue
                    if in_think and "</think>" in dec.text:
                        in_think = False
                    if in_think and budget and n_think >= budget and not cancel[0]:
                        # thinking budget spent: stop at the end of a line / sentence (at most LANDING more tokens),
                        # then force the end of thinking
                        tail = dec.text[-2:]
                        if (n_think >= budget + LANDING or tail.endswith("\n")
                                or (tail[-1:] in ".!?" and not tail[:1].isdigit())):
                            forced = cancel[0] = True
                            done = True
                st = dict(State.engine.last)
                first = first or st
                gen_ids += seg
                for k in tot:
                    tot[k] += float(st.get(k, 0) or 0)
                left -= len(seg)
                if not (forced and in_think and not gone[0] and left > 8):
                    break
                f_ids = State.tok.encode(FORCE_END, add_special_tokens=False).ids
                if on_force:
                    on_force()
                for t in f_ids:
                    d = dec.add(t)
                    if d:
                        push(d)
                in_think, cancel[0] = False, False
                cur = cur + seg + f_ids
                gen_ids += f_ids
                left -= len(f_ids)
                cur_snaps = []
                budget_hit = True
        if held and finish != "stop":
            on_delta(held)
        if st.get("reason") == "cancel" and finish != "stop":
            finish = "cancelled"
        for k in ("resume", "reused", "load_s"):
            if k in first:
                st[k] = first[k]
        st["gen"] = int(tot["gen"])
        st["gen_s"] = f"{tot['gen_s']:.3f}"
        st["prefill_s"] = f"{tot['prefill_s']:.3f}"
        st["think_tokens"] = n_think
        st["stop_seq"] = stop_hit[0]
        if budget_hit:
            st["think_budget_hit"] = 1
        return text, finish, st, gen_ids

    def prepare(self, body, anthropic):
        """request -> (msgs, tools, kw, budget, think, prefill, ids, snaps, key, how, media)"""
        media = Media(State.vision)
        if anthropic:
            if not isinstance(body.get("messages"), list) or not body["messages"]:
                raise ValueError("messages: at least one message is required")
            msgs, tools = anthropic_to_messages(body, media)
        else:
            msgs, tools = openai_messages(body.get("messages", []), media), body.get("tools")
        kw, budget = thinking_options(body, anthropic)
        use_tools, note = tool_choice_note(body.get("tool_choice"))
        if not use_tools:
            tools = None
        if note and tools:
            msgs = msgs + [{"role": "system", "content": note}]
        prefill = None   # Anthropic prefill: a final assistant message is continued, not answered
        if msgs and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls"):
            prefill = (msgs[-1].get("content") or "").rstrip()
            msgs = msgs[:-1]
            kw["_think_off"] = True
            budget = None
        think = not kw.get("_think_off", False)   # GLM's template opens a <think> block unless thinking is off (O1)
        ids, snaps, ptext, how = render(msgs, tools, kw, media, prefill)
        return msgs, tools, kw, budget, think, prefill, ids, snaps, ptext, how, media

    def count_tokens(self, body):
        *_, ids, snaps, ptext, how, media = self.prepare(body, True)
        return self._json(200, {"input_tokens": len(ids)})

    def chat(self, body, anthropic):
        max_new = body.get("max_tokens") if anthropic else (body.get("max_completion_tokens") or body.get("max_tokens"))
        if anthropic and max_new is None:
            max_new = State.default_max
        msgs, tools, kw, budget, think, prefill, ids, snaps, ptext, how, media = self.prepare(body, anthropic)
        model_out = body.get("model") or MODEL_NAME
        room = int(State.engine.info.get("max_ctx", 2048)) - len(ids) - 1
        if room < 1:
            raise ValueError(f"prompt is {len(ids)} tokens; the context is {State.engine.info.get('max_ctx')}")
        max_new = min(int(max_new or State.default_max), room)  # S20: thinking needs room (the old default was 1024)
        if budget:
            reserve = min(256, max_new // 2)
            budget = min(budget, max(max_new - reserve, 1))  # leave room for the answer after a forced end of thinking
        stops = body.get("stop") or body.get("stop_sequences") or []
        stops = [stops] if isinstance(stops, str) else stops
        stream = bool(body.get("stream"))
        rid = ("msg_" if anthropic else "chatcmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        sp = sampling(body)
        # Streaming split: reasoning (before </think>) / content / tool calls. Every part advances a cursor, and a partial
        # tag at the end of the buffer is held back (S20: reasoning used to be re-sent from the start each delta).
        # 2026-11-19: tool calls stream as they are written (ToolStream), and an empty or budget-forced think block puts
        # the answer on probation (split_stray: text before a stray </think> is reasoning) -- the same rules parse_output
        # applies, so the streamed answer is the remembered one (follow-up splice).
        state = {"buf": "", "sent": 0, "tool_at": -1, "think_done": not think, "lead": True, "rtext": "",
                 "probation": False, "c0": 0, "watch": False, "forced": False}
        tstream = ToolStream(tool_schemas(tools))

        def visible(delta, final=False):
            """-> (content, reasoning, tool events) of the stream not yet forwarded. final = the generation ended."""
            state["buf"] += delta
            b = state["buf"]
            r = ""
            if not state["think_done"]:
                i = b.find("</think>", state["sent"])
                if i < 0:
                    e = len(b) if final else len(b) - _held(b, "</think>")
                    r = b[state["sent"]: e]
                    state["sent"] = max(state["sent"], e)
                    state["rtext"] += r
                    return "", r, []
                r = b[state["sent"]: i]
                state["rtext"] += r
                state["sent"] = state["c0"] = i + len("</think>")
                state["think_done"] = True
                state["probation"] = state["forced"] or not state["rtext"].replace("<think>", "").strip()
                state["watch"] = state["probation"]
            if state["probation"]:
                c = b[state["c0"]:]
                j, k = c.find("</think>"), c.find("<tool_call>")
                if j >= 0 and (k < 0 or j < k) and j <= PROBATION:   # it was still thinking
                    r += c[:j]
                    state["sent"] = state["c0"] + j + len("</think>")
                    state["probation"] = state["watch"] = False
                elif k >= 0 or j >= 0 or len(c) > PROBATION + len("</think>") or final:
                    state["probation"] = False   # an answer; a stray </think> before a tool call is still dropped
                else:
                    return "", r, []
            if state["tool_at"] >= 0:
                return "", r, tstream.feed(b[state["tool_at"]:])
            if state["lead"]:  # the answer starts after "\n\n": drop the leading whitespace
                while state["sent"] < len(b) and b[state["sent"]] in " \n\r\t":
                    state["sent"] += 1
                if state["sent"] < len(b):
                    state["lead"] = False
            out = ""
            i = b.find("<tool_call>", state["sent"])
            if state["watch"]:
                j = b.find("</think>", state["sent"])
                if j >= 0 and (i < 0 or j < i):
                    out = b[state["sent"]: j]
                    state["sent"] = j + len("</think>")
                    state["watch"] = False
                    i = b.find("<tool_call>", state["sent"])
                elif i >= 0:
                    state["watch"] = False
            if i >= 0:
                state["tool_at"] = i
                out += b[state["sent"]: i]
                state["sent"] = len(b)
                return out.rstrip(), r, tstream.feed(b[i:])
            hold = 0 if final else max(_held(b, "<tool_call>"), _held(b, "</think>") if state["watch"] else 0)
            e = max(len(b) - hold, state["sent"])
            out += b[state["sent"]: e]
            state["sent"] = e
            return out, r, []

        ab = {"idx": -1, "kind": None}  # Anthropic streaming: the open content block
        tids = []                       # streamed tool calls: their ids

        def a_open(kind, block=None):
            if ab["kind"] == "thinking":
                self._sse({"type": "content_block_delta", "index": ab["idx"], "delta": {"type": "signature_delta", "signature": "ps5lm"}},
                          "content_block_delta")
            if ab["kind"]:
                self._sse({"type": "content_block_stop", "index": ab["idx"]}, "content_block_stop")
            ab["idx"] += 1
            ab["kind"] = kind
            if kind:
                blk = block or ({"type": "thinking", "thinking": "", "signature": ""} if kind == "thinking" else {"type": "text", "text": ""})
                self._sse({"type": "content_block_start", "index": ab["idx"], "content_block": blk}, "content_block_start")

        if stream:
            self._sse_start()
            if anthropic:
                self._sse({"type": "message_start", "message": {"id": rid, "type": "message", "role": "assistant", "model": model_out,
                                                                  "content": [], "stop_reason": None, "stop_sequence": None,
                                                                  "usage": {"input_tokens": len(ids), "output_tokens": 0,
                                                                            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}},
                          "message_start")
            else:
                self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                           "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})

        progress = {"t": 0.0}

        def on_progress(done, total):  # S20: long prefills keep the stream alive and show progress
            if not stream or time.time() - progress["t"] < 0.5:
                return True
            progress["t"] = time.time()
            if anthropic:
                return self._sse({"type": "ping"}, "ping")
            elif body.get("ps5lm_progress"):
                return self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                           "choices": [{"index": 0, "delta": {}, "finish_reason": None}], "ps5lm_prefill": {"done": done, "total": total}})
            else:
                try:
                    self.wfile.write(f": prefill {done}/{total}\n\n".encode())
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError):
                    return False

        def chunk(delta):
            return self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                              "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})

        def emit(c, r, tev):
            ok = True
            if anthropic:
                if r:
                    if ab["kind"] != "thinking":
                        a_open("thinking")
                    ok = self._sse({"type": "content_block_delta", "index": ab["idx"], "delta": {"type": "thinking_delta", "thinking": r}},
                                   "content_block_delta")
                if c:
                    if ab["kind"] != "text":
                        a_open("text")
                    ok = self._sse({"type": "content_block_delta", "index": ab["idx"], "delta": {"type": "text_delta", "text": c}},
                                   "content_block_delta")
                for e in tev:
                    if e[0] == "start":
                        tids.append("toolu_" + uuid.uuid4().hex[:20])
                        a_open("tool_use", {"type": "tool_use", "id": tids[e[1]], "name": e[2], "input": {}})
                    elif e[0] == "json":
                        ok = self._sse({"type": "content_block_delta", "index": ab["idx"],
                                        "delta": {"type": "input_json_delta", "partial_json": e[2]}}, "content_block_delta")
                    else:
                        a_open(None)
            else:
                delta = {}
                if r:
                    delta["reasoning_content"] = r
                if c:
                    delta["content"] = c
                if delta:
                    ok = chunk(delta)
                for e in tev:
                    if e[0] == "start":
                        tids.append("call_" + uuid.uuid4().hex[:20])
                        ok = chunk({"tool_calls": [{"index": e[1], "id": tids[e[1]], "type": "function",
                                                    "function": {"name": e[2], "arguments": ""}}]})
                    elif e[0] == "json":
                        ok = chunk({"tool_calls": [{"index": e[1], "function": {"arguments": e[2]}}]})
            return ok

        def on_delta(d):
            if not stream:
                return True
            return emit(*visible(d))

        def on_force():
            state["forced"] = True

        if media.groups:
            vision_prepare(media)   # the engine encodes what it will prefill (cached by content hash)
        text, finish, st, gen_ids = self.run(ids, snaps, max_new, sp, stops, on_delta, think, budget, on_progress, on_force)
        if stream:
            emit(*visible("", final=True))   # whatever the stream still held back
        if think and not text.startswith("<think>"):
            text = "<think>\n" + text
        reasoning, content, calls = parse_output(text, tools, think, forced=bool(st.get("think_budget_hit")))
        if stream and tstream.calls:   # the streamed calls are what the client saw (finished ones only)
            calls = [{"name": c["name"], "arguments": c["arguments"]} for c in tstream.calls if c["done"]]
        if finish in ("stop", "length") and not stops and prefill is None:
            remember_turn(ptext, ids, gen_ids, len(msgs), content, calls, cut=finish == "length")
        ntok = int(st.get("gen", 0))
        nthink = int(st.get("think_tokens", 0))
        usage = {"prompt_tokens": len(ids), "completion_tokens": ntok, "total_tokens": len(ids) + ntok,
                 "completion_tokens_details": {"reasoning_tokens": nthink},
                 "ps5lm": {k: st.get(k) for k in ("reused", "resume", "load_s", "prefill_s", "tps", "hit", "reads_per_tok", "gpu_ms", "io_ms", "pure_ms", "gateA_ms", "gateB_ms", "disp", "disp_add",
                                                  "spec_cycles", "spec_acc", "think_tokens", "think_budget_hit", "prefill_tps")}}
        usage["ps5lm"].update({"prompt_from": how, "effort": kw.get("reasoning_effort", "max") if think else "off",
                               "think_budget": budget})
        if anthropic:
            hit = st.get("stop_seq")
            stop_reason = "tool_use" if calls else ("stop_sequence" if hit else "end_turn" if finish == "stop" else "max_tokens")
            reused = int(st.get("reused", 0) or 0)
            # 2026-11-19: thinking tokens + the engine's numbers ride on the usage (pi-ai reads thinking_tokens; the dash
            # logs effort / budget / reasoning from it -- the Anthropic stream used to carry none of them)
            au = {"input_tokens": len(ids) - reused, "output_tokens": ntok, "cache_read_input_tokens": reused,
                  "cache_creation_input_tokens": 0, "output_tokens_details": {"thinking_tokens": nthink, "reasoning_tokens": nthink},
                  "ps5lm": usage["ps5lm"]}
            if stream:
                if ab["idx"] < 0:
                    a_open("text")
                a_open(None)  # closes the open block
                self._sse({"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": hit}, "usage": au}, "message_delta")
                self._sse({"type": "message_stop"}, "message_stop")
                return
            blocks = ([{"type": "thinking", "thinking": reasoning, "signature": "ps5lm"}] if reasoning else [])
            blocks += ([{"type": "text", "text": content}] if content else [])
            blocks += [{"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:20], "name": c["name"], "input": c["arguments"]} for c in calls]
            return self._json(200, {"id": rid, "type": "message", "role": "assistant", "model": model_out, "content": blocks,
                                    "stop_reason": stop_reason, "stop_sequence": hit, "usage": au, "ps5lm": usage["ps5lm"]})
        fr = "tool_calls" if calls else finish
        if stream:
            self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                       "choices": [{"index": 0, "delta": {}, "finish_reason": fr}], "usage": usage})
            self._sse("[DONE]")
            return
        tool_calls = [{"id": "call_" + uuid.uuid4().hex[:20], "type": "function",
                       "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in calls]
        msg = {"role": "assistant", "content": content or (None if tool_calls else "")}
        if reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                         "choices": [{"index": 0, "message": msg, "finish_reason": fr}], "usage": usage})

    def completion(self, body):
        prompt = body.get("prompt", "")
        ids = State.tok.encode(prompt if isinstance(prompt, str) else prompt[0], add_special_tokens=False).ids
        stops = body.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        stream = bool(body.get("stream"))
        rid = "cmpl-" + uuid.uuid4().hex[:24]
        if stream:
            self._sse_start()
        on_delta = (lambda d: self._sse({"id": rid, "object": "text_completion", "model": MODEL_NAME,
                                         "choices": [{"index": 0, "text": d, "finish_reason": None}]})) if stream else (lambda d: True)
        room = int(State.engine.info.get("max_ctx", 2048)) - len(ids) - 1
        if room < 1:
            raise ValueError(f"prompt is {len(ids)} tokens; the context is {State.engine.info.get('max_ctx')}")
        max_new = min(int(body.get("max_tokens") or State.default_max), room)
        text, finish, st, _ = self.run(ids, [len(ids)], max_new, sampling(body), stops, on_delta)
        usage = {"prompt_tokens": len(ids), "completion_tokens": int(st.get("gen", 0))}
        if stream:
            self._sse({"id": rid, "object": "text_completion", "model": MODEL_NAME,
                       "choices": [{"index": 0, "text": "", "finish_reason": finish}], "usage": usage})
            self._sse("[DONE]")
            return
        self._json(200, {"id": rid, "object": "text_completion", "model": MODEL_NAME,
                         "choices": [{"index": 0, "text": text, "finish_reason": finish}], "usage": usage})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/ps5lm/glm-exl3"), help="dir with tokenizer.json + chat_template.jinja")
    ap.add_argument("--pack-dir", default=os.path.expanduser("~/ps5lm/glm"), help="dir with <pack>.pack / .txt / _nonexpert")
    ap.add_argument("--vk-icd", default="/home/steam/ps5lm/mesa-ps5lm/radeon_icd.json",
                    help="Vulkan ICD for the engine: Mesa 26.2.7 RADV + msad_4x8 byte-sum rule (window 19: bit-identical, +11%%); '' = system")
    ap.add_argument("--pack", default="glm205u2")   # window 7: layers 29-44 at K2 = +17% gen, +0.026 KL hard (glm205 = the K3 mix)
    ap.add_argument("--bin", default=os.path.expanduser("~/ps5lm/build-glm/glm_flash_decode"), help="2026-11-17: the flash-engine fork (glm_flash.hpp); glm_decode = the old engine")
    ap.add_argument("--shaders", default=os.path.expanduser("~/ps5lm/build-glm/shaders"))
    ap.add_argument("--pool-mib", type=int, default=0, help="0 = auto: everything free after the trunk (MemAvailable - CmaFree - 256 MiB)")
    ap.add_argument("--max-ctx", type=int, default=262144, help="glm_flash: DSA indexer above 2051, elastic KV (8192 backed, growth from the expert pool)")
    ap.add_argument("--engine-args", default="--tier /dev/ps5lowmem --route-bias 0.3 --prefetch 6 --chunk 4096 --kv-store /home/steam/ps5lm/glm/sessions --kv-store-gb 16 --staged 1 --hcx2 --pk16 --pf-async --pool-true --vision /home/steam/ps5lm/glm-exl3", help="extra glm_decode arguments (default: lowmem tier + cache-aware routing 0.1 (exact on the 64-token A/B) + next-layer prefetch 6)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--thinking", action="store_true", help="enable_thinking default (S20: on; --no-thinking = answers start immediately)")
    ap.add_argument("--no-thinking", dest="thinking", action="store_false")
    ap.set_defaults(thinking=True)  # S20: thinking on by default (context is no longer the constraint)
    ap.add_argument("--effort", default=None, help="default reasoning effort: low | high | max (default: the template's, max)")
    ap.add_argument("--think-budgets", default="1024,4096,0", help="thinking budgets (tokens) for low,high,max; 0 = none")
    ap.add_argument("--default-max-tokens", type=int, default=65536, help="max_tokens when a request gives none (capped by the context)")
    a, extra = ap.parse_known_args()  # S20: unknown arguments go to the engine (PS5LM_ARGS=... --kv k8v4 --kv-base 16384)
    if extra:
        a.engine_args = (a.engine_args + " " + " ".join(extra)).strip()
    a.model = os.path.expanduser(a.model)
    a.pack_dir = os.path.expanduser(a.pack_dir)
    State.tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    State.im_start = State.tok.token_to_id(IM_START)
    State.enc = EncCache()
    State.tmpl = make_template(a.model)
    State.thinking_default = a.thinking
    if a.effort:
        State.effort_default = EFFORTS[a.effort.lower()]
    State.budgets = dict(zip(("low", "high", "max"), (int(x) or None for x in a.think_budgets.split(","))))
    State.default_max = a.default_max_tokens
    ea = a.engine_args.split()
    if "--kv-store" in ea[:-1]:  # S25
        State.turns_dir = os.path.join(ea[ea.index("--kv-store") + 1], "turns")
        try:   # the server (not the root engine) creates the store + turns dirs: the turns must be writable by this user
            os.makedirs(State.turns_dir, exist_ok=True)
        except OSError as e:
            print(f"turns: {State.turns_dir}: {e}", flush=True)
        load_turns()
    os.makedirs(State.vis_dir, exist_ok=True)   # before the (root) engine, so this user can write patch files there
    State.engine = Engine(a)
    State.vision = State.engine.info.get("vision") == "1"
    print(f"ps5lm server on {a.host}:{a.port}  engine {State.engine.info}", flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)

    def _term(signum, frame):  # SIGTERM (systemd stop, kill) -> clean shutdown; background jobs ignore SIGINT
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            State.engine._send("Q")
            State.engine.p.wait(timeout=30)
        except Exception:
            pass


if __name__ == "__main__":
    main()
