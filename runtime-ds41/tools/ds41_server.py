#!/usr/bin/env python3
"""OpenAI + Anthropic compatible HTTP server for DeepSeek-V4.1-Flash-1214 (runtime-ds41).

Matches qwen4_server.py / glm_server.py endpoints for Strata dashboard compatibility:
  GET  /health, /metrics, /api/ablit, /v1/models, /v1/models/<id>
  POST /v1/chat/completions, /v1/completions, /v1/messages, /api/ablit
"""

from __future__ import annotations
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid


def load_tokenizer(model_dir: Path):
    tok_json = model_dir / "tokenizer.json"
    try:
        from tokenizers import Tokenizer
        if tok_json.is_file():
            tok = Tokenizer.from_file(str(tok_json))
            if hasattr(tok, "compile"):
                tok = tok.compile()
            return ("tokenizers", tok)
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        return ("transformers", tok)
    except Exception as e:
        raise RuntimeError(f"Could not load tokenizer from {model_dir}: {e}")


def encode_text(tok_pair, text: str) -> list[int]:
    kind, tok = tok_pair
    if kind == "tokenizers":
        return list(tok.encode(text, add_special_tokens=False).ids)
    return list(tok.encode(text, add_special_tokens=False))


def decode_ids(tok_pair, ids: list[int]) -> str:
    if not ids:
        return ""
    kind, tok = tok_pair
    if kind == "tokenizers":
        return tok.decode(ids, skip_special_tokens=False)
    return tok.decode(ids, skip_special_tokens=False)


BOS, SYS, USER, ASST, EOS = "<｜begin▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>"
EFFORT = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}


def _text(content) -> str:
    if isinstance(content, list):
        return "\n\n".join(c.get("text", "") or "" for c in content if isinstance(c, dict) and c.get("type") == "text")
    return content or ""


def format_chat_prompt(messages: list[dict], enable_thinking: bool = True, effort="high") -> str:
    """Text-only port of the model's chat_template.jinja (DeepSeek encoding.py), drop_thinking=true:
    BOS, then on the first message <｜System｜> (+ "Reasoning Effort: N ..." when thinking); user turns
    <｜User｜>text; earlier assistant turns <｜Assistant｜></think>content<｜end▁of▁sentence｜>; generation prompt
    <｜Assistant｜><think> (thinking) or <｜Assistant｜></think> (chat)."""
    budget = effort if isinstance(effort, int) and 1 <= effort <= 100 else EFFORT.get(str(effort), 75)
    msgs = []
    for m in messages:   # consecutive user turns merge, as the template does
        role = m.get("role", "user")
        if role == "tool":
            role, txt = "user", "<tool_result>" + _text(m.get("content")) + "</tool_result>"
        else:
            txt = _text(m.get("content"))
        if role == "user" and msgs and msgs[-1][0] == "user":
            msgs[-1] = ("user", msgs[-1][1] + "\n\n" + txt)
        else:
            msgs.append((role, txt))
    out = [BOS]
    for i, (role, txt) in enumerate(msgs):
        if i == 0:
            if enable_thinking or role == "system":
                out.append(SYS)
            if enable_thinking:
                out.append(f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
        if role == "system":
            out.append((SYS if i > 0 else "") + txt)
        elif role == "user":
            out.append(USER + txt)
        elif role == "assistant":
            out.append(txt + EOS)
        last = i == len(msgs) - 1
        if role == "user" or (role == "system" and i > 0):
            if last:
                out.append(ASST + ("<think>" if enable_thinking else "</think>"))
            elif msgs[i + 1][0] == "assistant":
                out.append(ASST + "</think>")
    return "".join(out)


class DS41EngineProc:
    def __init__(self, bin_path: str, model_dir: str, shader_dir: str, extra_args: list[str], vk_icd: str = "/home/steam/ps5lm/mesa-ps5lm/radeon_icd.json"):
        icd = [f"VK_ICD_FILENAMES={vk_icd}"] if vk_icd and os.path.exists(vk_icd) else []
        if os.environ.get("DS41_PROF"):   # sudo drops the environment: pass the GPU profile switch explicitly
            icd.append(f"DS41_PROF={os.environ['DS41_PROF']}")
        self.args = ["sudo", *icd, bin_path, "--model", model_dir, "--shaders", shader_dir, "--serve", *extra_args]
        self.p = subprocess.Popen(
            self.args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.p.stdout is not None and self.p.stdin is not None
        ready_line = self.p.stdout.readline().strip()
        parts = ready_line.split()
        if not parts or parts[0] != "READY":
            raise RuntimeError(f"ds41_flash_decode failed to start: {ready_line!r}")
        self.info: dict[str, str] = {}
        for kv in parts[1:]:
            if "=" in kv:
                k, v = kv.split("=", 1)
                self.info[k] = v
        self.lock = threading.Lock()
        self.ablit_avail = bool(int(self.info.get("ablit_avail", "0") or 0))
        self.ablit_enabled = bool(int(self.info.get("ablit", "0") or 0))
        self.ablit_scale = float(self.info.get("ablit_scale", "0") or 0.0)
        self.ablit_layers = int(self.info.get("ablit_layers", "40") or 40)
        self.max_ctx = int(self.info.get("max_ctx", "65536") or 65536)
        self.totals = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "gen_s": 0.0,
            "prefill_s": 0.0,
            "spec_rounds": 0,
            "spec_acc": 0,
            "spec_off": 0,
        }
        self.last: dict = {}
        self.last_info: dict = {}

    def ablit_status(self) -> dict:
        return {
            "available": self.ablit_avail,
            "enabled": self.ablit_enabled,
            "scale": round(self.ablit_scale, 3),
            "layers": self.ablit_layers,
        }

    def set_ablit(self, enabled: bool, scale: float | None = None):
        if not self.ablit_avail:
            return False, "Uncensored abliteration weights are not loaded on this engine.", 404
        with self.lock:
            if scale is None:
                sc = 1.0 if enabled else 0.0
            else:
                sc = max(0.0, min(2.0, float(scale)))
            assert self.p.stdin and self.p.stdout
            self.p.stdin.write(f"A scale={sc:.3f}\n")
            self.p.stdin.flush()
            resp = self.p.stdout.readline().strip().split()
            kv = dict(x.split("=", 1) for x in resp[1:] if "=" in x)
            if kv.get("ok") == "1":
                self.ablit_enabled = bool(int(kv.get("enabled", "0") or 0))
                self.ablit_scale = float(kv.get("scale", "0") or 0.0)
                self.ablit_layers = int(kv.get("layers", self.ablit_layers) or self.ablit_layers)
                self.info["ablit"] = "1" if self.ablit_enabled else "0"
                self.info["ablit_scale"] = f"{self.ablit_scale:.2f}"
                return True, self.ablit_status(), 200
            return False, kv.get("err", "failed"), 409

    def query_info_nowait(self) -> dict:
        if not self.lock.acquire(blocking=False):
            return dict(self.last_info)
        try:
            assert self.p.stdin and self.p.stdout
            self.p.stdin.write("I\n")
            self.p.stdin.flush()
            resp = self.p.stdout.readline().strip().split()
            if resp and resp[0] == "I":
                self.last_info = dict(x.split("=", 1) for x in resp[1:] if "=" in x)
            return dict(self.last_info)
        finally:
            self.lock.release()

    def generate_stream(self, ids: list[int], n_max: int, temp: float, top_p: float,
                        top_k: int, min_p: float, rep_p: float, seed: int, stops: list[int]):
        with self.lock:
            assert self.p.stdin and self.p.stdout
            stop_s = ",".join(str(s) for s in stops)
            cmd = (f"P n_max={n_max} temp={temp:.4f} top_p={top_p:.4f} top_k={top_k} "
                   f"min_p={min_p:.4f} rep_p={rep_p:.4f} seed={seed} stops={stop_s} | "
                   + " ".join(str(i) for i in ids) + "\n")
            self.p.stdin.write(cmd)
            self.p.stdin.flush()
            while True:
                line = self.p.stdout.readline()
                if not line:
                    break
                line = line.strip()
                if line.startswith("T "):
                    yield ("tok", int(line[2:]))
                elif line.startswith("DONE"):
                    kv = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)
                    self.totals["requests"] += 1
                    self.totals["prompt_tokens"] += int(kv.get("prompt", "0") or 0)
                    self.totals["completion_tokens"] += int(kv.get("gen", "0") or 0)
                    self.totals["prefill_s"] += float(kv.get("prefill_s", "0") or 0.0)
                    self.totals["gen_s"] += float(kv.get("gen_s", "0") or 0.0)
                    self.totals["spec_rounds"] += int(kv.get("spec_rounds", "0") or 0)
                    self.totals["spec_acc"] += int(kv.get("spec_acc", "0") or 0)
                    self.totals["spec_off"] += int(kv.get("spec_off", "0") or 0)
                    self.last = kv
                    yield ("done", kv)
                    break


def make_handler(eng: DS41EngineProc, tok_pair, model_id: str, stop_ids: list[int]):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version")
            self.end_headers()

        def do_GET(self):
            p = self.path.split("?", 1)[0]
            if p == "/health":
                return self._json(200, {
                    "status": "ok",
                    "model": model_id,
                    "max_ctx": eng.max_ctx,
                    "ablit": eng.ablit_status(),
                })
            if p == "/v1/models":
                return self._json(200, {
                    "object": "list",
                    "data": [{"id": model_id, "object": "model", "owned_by": "deepseek"}],
                })
            if p.startswith("/v1/models/"):
                return self._json(200, {"id": model_id, "object": "model", "owned_by": "deepseek"})
            if p == "/metrics":
                return self._json(200, {
                    "totals": eng.totals,
                    "last": eng.last,
                    "batch": {"active": 0, "max": 1},
                    "ablit": eng.ablit_status(),
                    "engine": eng.query_info_nowait(),
                    "info": eng.info,
                    "args": eng.args,
                })
            if p == "/api/ablit":
                return self._json(200, {"ok": True, **eng.ablit_status()})
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            p = self.path.split("?", 1)[0]
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception:
                return self._json(400, {"error": "invalid json"})

            if p == "/api/ablit":
                enabled = req.get("enabled")
                scale = req.get("scale")
                if enabled is None and scale is None:
                    enabled = not eng.ablit_enabled
                elif enabled is None:
                    enabled = float(scale) > 0.0
                ok, res, code = eng.set_ablit(bool(enabled), scale)
                if ok:
                    return self._json(200, {"ok": True, **res})
                return self._json(code, {"ok": False, "error": res, **eng.ablit_status()})

            if p in ("/v1/chat/completions", "/v1/completions", "/v1/messages"):
                return self._handle_generate(p, req)
            return self._json(404, {"error": "not found"})

        def _handle_generate(self, route: str, req: dict):
            is_chat = (route == "/v1/chat/completions")
            is_anth = (route == "/v1/messages")
            stream = bool(req.get("stream", False))
            n_max = int(req.get("max_tokens") or req.get("max_completion_tokens") or 1024)
            temp = float(req.get("temperature", 0.6))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 40))
            min_p = float(req.get("min_p", 0.0))
            rep_p = float(req.get("repetition_penalty", 1.0))
            seed = int(req.get("seed", int(time.time() * 1000) & 0x7FFFFFFF))
            ctk = req.get("chat_template_kwargs") or {}
            effort = req.get("reasoning_effort", ctk.get("reasoning_effort", "high"))
            think = req.get("enable_thinking", ctk.get("enable_thinking", ctk.get("thinking")))
            if ctk.get("thinking_mode") in ("chat", "thinking"):
                think = ctk["thinking_mode"] == "thinking"
            enable_thinking = (effort != "none") if think is None else bool(think)

            if is_chat or is_anth:
                msgs = list(req.get("messages", []))
                if is_anth and req.get("system"):
                    msgs.insert(0, {"role": "system", "content": req["system"]})
                prompt = format_chat_prompt(msgs, enable_thinking=enable_thinking, effort=effort)
            else:
                prompt = str(req.get("prompt", ""))

            ids = encode_text(tok_pair, prompt)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if stream and not is_anth:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                gen_ids: list[int] = []
                prev_txt = ""
                in_think = enable_thinking and is_chat
                for kind, val in eng.generate_stream(ids, n_max, temp, top_p, top_k, min_p, rep_p, seed, stop_ids):
                    if kind == "tok":
                        if val in stop_ids:
                            continue
                        gen_ids.append(val)
                        txt = decode_ids(tok_pair, gen_ids)
                        delta_txt = txt[len(prev_txt):]
                        prev_txt = txt
                        if not delta_txt:
                            continue
                        delta = {}
                        if in_think:
                            if "</think>" in delta_txt:
                                pre, post = delta_txt.split("</think>", 1)
                                in_think = False
                                if pre:
                                    delta["reasoning_content"] = pre
                                if post:
                                    delta["content"] = post
                            else:
                                delta["reasoning_content"] = delta_txt
                        else:
                            delta["content"] = delta_txt
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk" if is_chat else "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}] if is_chat
                                       else [{"index": 0, "text": delta_txt, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    elif kind == "done":
                        fin = val.get("reason", "stop")
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk" if is_chat else "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": fin}] if is_chat
                                       else [{"index": 0, "text": "", "finish_reason": fin}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        self.wfile.flush()
                return

            gen_ids = []
            done_meta = {}
            for kind, val in eng.generate_stream(ids, n_max, temp, top_p, top_k, min_p, rep_p, seed, stop_ids):
                if kind == "tok" and val not in stop_ids:
                    gen_ids.append(val)
                elif kind == "done":
                    done_meta = val
            full_txt = decode_ids(tok_pair, gen_ids)
            reasoning = ""
            content = full_txt
            if enable_thinking and "</think>" in full_txt:
                reasoning, content = full_txt.split("</think>", 1)
                content = content.lstrip("\n")
            usage = {
                "prompt_tokens": len(ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(ids) + len(gen_ids),
            }
            if is_anth:
                return self._json(200, {
                    "id": cid,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": [{"type": "text", "text": content}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": len(ids), "output_tokens": len(gen_ids)},
                })
            if is_chat:
                msg = {"role": "assistant", "content": content}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                return self._json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "message": msg, "finish_reason": done_meta.get("reason", "stop")}],
                    "usage": usage,
                })
            return self._json(200, {
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "text": full_txt, "finish_reason": done_meta.get("reason", "stop")}],
                "usage": usage,
            })

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--shaders", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--model-id", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--ctx", type=int, default=1048576)
    ap.add_argument("--pool-gib", type=float, default=0.0)  # 0 = every byte MemAvailable leaves after the reserve
    ap.add_argument("--route-bias", type=float, default=0.35)
    ap.add_argument("--ablit", default="auto")
    ap.add_argument("--dspark", default="auto")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    tok_pair = load_tokenizer(model_dir)
    stop_ids = [1]  # <|end_of_sentence|>
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        eos = cfg.get("eos_token_id")
        if isinstance(eos, int):
            stop_ids = [eos]
        elif isinstance(eos, list):
            stop_ids = [int(x) for x in eos]

    extra = [
        "--ctx", str(args.ctx),
        "--pool-gib", str(args.pool_gib),
        "--route-bias", str(args.route_bias),
        "--ablit", args.ablit,
        "--dspark", args.dspark,
    ]
    eng = DS41EngineProc(args.bin, str(model_dir), args.shaders, extra)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(eng, tok_pair, args.model_id, stop_ids))
    print(f"[ds41_server] Listening on http://{args.host}:{args.port} (model={args.model_id}, ablit_avail={eng.ablit_avail})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
