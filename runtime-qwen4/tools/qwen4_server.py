"""qwen4_server.py -- OpenAI-compatible HTTP front end for qwen4_flash_decode --serve.
Matches glm_server.py's /health, /metrics, /v1/models, /v1/chat/completions, /v1/completions
so glm_dash_rs (:8080) and tools/class_gate work out of the box.
"""
import argparse
import array
import bisect
import ctypes
import gc
import hashlib
import json
import math
import os
import queue
import re
import signal
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
from tokenizers import Tokenizer

from qwen4_vision import IMAGE_PAD_ID, VIDEO_PAD_ID, collect_visual_refs, prepare_multimodal_inputs

STOP_IDS = [248046, 248044]   # Qwen4-35B-A3B eos_token_id
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
MODEL_NAME = "qwen4-35b-a3b-ps5"
MAX_BODY = 64 << 20           # 64 MiB cap to protect PS5 RAM

try:
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:
    _LIBC = None


def _unlink_quiet(path):
    if path:
        try:
            os.unlink(path)
        except OSError:
            pass


def _trim_heap():
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


class Engine:
    def __init__(self, a):
        icd = [] if not a.vk_icd or not os.path.exists(a.vk_icd) else ["VK_ICD_FILENAMES=" + a.vk_icd]
        cmd = ["sudo", *icd, a.bin, "--serve", "--dir", a.pack_dir, "--shaders", a.shaders,
               "--prefix", a.pack, "--max-ctx", str(a.max_ctx)]
        if a.engine_args:
            cmd += a.engine_args.split()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, start_new_session=True)
        ready = self.p.stdout.readline().split()
        if not ready or ready[0] != "READY":
            raise RuntimeError(f"engine failed to start: {ready}")
        self.info = dict(kv.split("=", 1) for kv in ready[1:])
        self.last_info = ""
        self.args = {
            "pack": a.pack,
            "max_ctx": a.max_ctx,
            "slot_ctx": int(self.info.get("slot_ctx", "0") or 0),
            "max_batch": int(self.info.get("max_batch", "1") or 1),
            "mode": self.info.get("mode", "resident"),
            "spec": int(self.info.get("mtp", "0") or 0),
            "mtp_gate": float(self.info.get("mtp_gate", "0") or 0),
            "resident_gib": float(self.info.get("resident_gib", "0") or 0),
            "bits": 3.17 if "317" in a.pack else 2.65,
        }
        self.slot_ctx = self.args["slot_ctx"]
        self.max_batch = self.args["max_batch"]
        self.lock = threading.Lock()
        self.last = {}
        self.totals = {"requests": 0, "prompt_tokens": 0, "reused_tokens": 0, "gen_tokens": 0, "gen_s": 0.0, "prefill_s": 0.0}
        self._slot_seq = [[] for _ in range(max(1, self.max_batch))]
        self._live_prompt_ids = None
        self._slot_meta = [{"slot": i, "active": False, "pos": 0, "prompt": 0, "gen": 0, "reused": 0, "tps": 0.0, "last_used": 0.0} for i in range(max(1, self.max_batch))]
        self.ablit_avail = bool(int(self.info.get("ablit_avail", "0") or 0))
        self.ablit_enabled = bool(int(self.info.get("ablit", "0") or 0))
        self.ablit_scale = float(self.info.get("ablit_scale", "0") or 0.0)
        self.ablit_layers = int(self.info.get("ablit_layers", "0") or 0)
        self._active_batch = 0
        self._l2_hits = 0
        self._cond = threading.Condition()
        self._pending = []
        self._closing = False
        self._busy = False
        self._sched = threading.Thread(target=self._sched_loop, daemon=True)
        self._sched.start()

    def _send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def _record_done(self, st):
        self.last = st
        t = self.totals
        t["requests"] += 1
        t["prompt_tokens"] += int(st.get("prompt", 0))
        t["reused_tokens"] += int(st.get("reused", 0))
        t["gen_tokens"] += int(st.get("gen", 0))
        t["gen_s"] += float(st.get("gen_s", 0))
        t["prefill_s"] += float(st.get("prefill_s", 0))
        if "l2_hits" in st:
            try:
                self._l2_hits = int(st["l2_hits"])
            except ValueError:
                pass

    def ablit_status(self):
        return {
            "available": self.ablit_avail,
            "enabled": self.ablit_enabled,
            "scale": round(self.ablit_scale, 3),
            "layers": self.ablit_layers,
        }

    def set_ablit(self, enabled, scale=None):
        if not self.ablit_avail:
            return False, "Uncensored abliteration weights are not loaded on this engine.", 404
        sc = (1.0 if enabled else 0.0) if scale is None else max(0.0, min(2.0, float(scale)))
        with self._cond:
            if self._busy or self._pending:
                return False, "Cannot toggle uncensored mode while a request is active or queued.", 409
            self._busy = True
        try:
            with self.lock:
                self._send(f"A scale={sc:.4f}")
                resp = self.p.stdout.readline().strip()
                parts = resp.split()
                if not parts or parts[0] != "A":
                    return False, f"Unexpected engine response: {resp}", 500
                kv = dict(x.split("=", 1) for x in parts[1:] if "=" in x)
                if kv.get("ok") != "1":
                    err = kv.get("err", "failed")
                    return False, f"Engine rejected toggle ({err})", 409 if err == "busy" else 400
                self.ablit_enabled = bool(int(kv.get("enabled", "0") or 0))
                self.ablit_scale = float(kv.get("scale", "0") or 0.0)
                self.ablit_layers = int(kv.get("layers", self.ablit_layers) or self.ablit_layers)
                self.info["ablit"] = "1" if self.ablit_enabled else "0"
                self.info["ablit_scale"] = f"{self.ablit_scale:.2f}"
                self._slot_seq = [[] for _ in range(max(1, self.max_batch))]
                self._live_prompt_ids = None
                for m in self._slot_meta:
                    m.update({"active": False, "pos": 0, "prompt": 0, "gen": 0, "reused": 0, "tps": 0.0})
                return True, self.ablit_status(), 200
        finally:
            with self._cond:
                self._busy = False
                self._cond.notify_all()

    def batch_status(self):
        return {
            "active": self._active_batch,
            "max_batch": self.max_batch,
            "slot_ctx": self.slot_ctx,
            "l2_hits": self._l2_hits,
            "slots": [dict(m) for m in self._slot_meta],
        }

    def _fmt_params(self, ids, max_new, sp):
        f = lambda k, d: sp.get(k) if sp.get(k) is not None else d
        return (f"n={max_new} t={f('temperature', 1.0)} p={f('top_p', 0.95)} k={f('top_k', 20)} m={f('min_p', 0)} "
                f"r={f('repetition_penalty', 1.0)} pp={f('presence_penalty', 0.0)} fp={f('frequency_penalty', 0.0)} "
                f"s={f('seed', 0)} stop={','.join(map(str, STOP_IDS))} ids={','.join(map(str, ids))}")

    def has_live_prompt(self, ids):
        live = self._live_prompt_ids
        return live is not None and len(live) == len(ids) and live == ids

    def _run_single(self, req):
        if req["vis_path"]:
            try:
                self._send(f"V path={req['vis_path']}")
                vresp = self.p.stdout.readline().strip()
                if not vresp.startswith("V "):
                    req["q"].put(("E", f"vision encode failed: {vresp}"))
                    return
            finally:
                try:
                    os.unlink(req["vis_path"])
                except OSError:
                    pass

        self._slot_seq = [[] for _ in range(max(1, self.max_batch))]
        self._active_batch = 1
        m0 = self._slot_meta[0]
        m0.update({
            "active": True,
            "pos": len(req["ids"]),
            "prompt": len(req["ids"]),
            "gen": 0,
            "last_used": time.time()
        })
        self._live_prompt_ids = None

        cancel_sent = threading.Event()
        reader_done = threading.Event()
        cancel_lock = threading.Lock()

        def watch_cancel():
            while not reader_done.wait(0.02):
                if not req["cancelled"]():
                    continue

                with cancel_lock:
                    if reader_done.is_set():
                        return
                    if not cancel_sent.is_set():
                        try:
                            self._send("X")
                            cancel_sent.set()
                        except (BrokenPipeError, OSError):
                            return
                return

        self._send("G " + self._fmt_params(
            req["ids"], req["max_new"], req["sp"]
        ))

        cancel_thread = threading.Thread(
            target=watch_cancel,
            name="qwen4-single-cancel",
            daemon=True
        )
        cancel_thread.start()

        try:
            while True:
                parts = self.p.stdout.readline().split()

                if not parts:
                    req["q"].put(("E", "engine exited"))
                    return

                if parts[0] == "T":
                    m0["gen"] += 1
                    m0["pos"] += 1
                    req["q"].put(("T", int(parts[1])))

                elif parts[0] == "P":
                    if len(parts) >= 3:
                        req["q"].put(("P", int(parts[1]), int(parts[2])))

                elif parts[0] == "D":
                    with cancel_lock:
                        reader_done.set()

                    st = dict(kv.split("=", 1) for kv in parts[1:])
                    self._record_done(st)

                    if not cancel_sent.is_set() and st.get("reason") in ("stop", "length"):
                        self._live_prompt_ids = array.array("i", req["ids"])

                    m0["reused"] = int(st.get("reused", 0))
                    m0["tps"] = float(st.get("tps", 0))
                    req["q"].put(("D", st))
                    return

        finally:
            reader_done.set()
            cancel_thread.join(timeout=0.2)

            m0["active"] = False
            m0["last_used"] = time.time()
            self._active_batch = 0

            for i in range(self.max_batch):
                self._slot_seq[i] = []

    def _drain_batch(self, active, free_q=None):
        while True:
            parts = self.p.stdout.readline().split()
            if not parts:
                for s, r in list(active.items()):
                    r["q"].put(("E", "engine exited"))
                active.clear()
                return
            tag = parts[0]
            if tag == "BK":
                return
            if tag == "BT" and len(parts) >= 3:
                s = int(parts[1])
                tok = int(parts[2])
                if s in active:
                    r = active[s]
                    if r["_pending_tok"] is not None:
                        r["_seq"].append(r["_pending_tok"])
                    r["_pending_tok"] = tok
                    r["_gen"] += 1
                    self._slot_meta[s]["gen"] = r["_gen"]
                    self._slot_meta[s]["pos"] = len(r["_seq"])
                    r["q"].put(("T", tok))
            elif tag == "BP" and len(parts) >= 4:
                s, done, total = int(parts[1]), int(parts[2]), int(parts[3])
                if s in active:
                    self._slot_meta[s]["pos"] = done
                    active[s]["q"].put(("P", done, total))
            elif tag == "BD" and len(parts) >= 2:
                s = int(parts[1])
                st = dict(kv.split("=", 1) for kv in parts[2:])
                self._record_done(st)
                r = active.pop(s, None)
                self._active_batch = len(active)
                if r is not None:
                    cancelled_early = (st.get("reason") == "cancel" and r["_gen"] == 0)
                    tiny_oneshot = (len(r["_seq"]) < 2048 and any(
                        len(self._slot_seq[j]) >= 4096 or (j in active and len(active[j]["_seq"]) >= 4096)
                        for j in range(self.max_batch) if j != s
                    ))
                    if cancelled_early or tiny_oneshot:
                        self._slot_seq[s] = []
                        if free_q is not None:
                            free_q.append(s)
                    else:
                        self._slot_seq[s] = r["_seq"]
                    self._slot_meta[s].update({
                        "active": False,
                        "pos": 0 if (cancelled_early or tiny_oneshot) else len(r["_seq"]),
                        "reused": int(st.get("reused", 0)),
                        "tps": float(st.get("tps", 0)),
                        "last_used": time.time(),
                    })
                    r["q"].put(("D", st))

    def _pick_slot(self, active, ids):
        free = [i for i in range(self.max_batch) if i not in active]
        best_s, best_len = -1, 0
        for i in free:
            seq = self._slot_seq[i]
            if seq and len(seq) < len(ids) and ids[:len(seq)] == seq and len(seq) > best_len:
                best_s, best_len = i, len(seq)
        if best_s >= 0:
            return best_s
        for i in free:
            if not self._slot_seq[i]:
                return i
        now = time.time()
        def evict_cost(i):
            age = max(0.0, now - self._slot_meta[i]["last_used"])
            return len(self._slot_seq[i]) / (1.0 + age / 600.0)
        return min(free, key=evict_cost)

    def _sticky_batch(self, req):
        if not self._batch_eligible(req):
            return False
        now = time.time()
        ids = req["ids"]
        warm = [i for i in range(self.max_batch)
                if len(self._slot_seq[i]) >= 4096 and (now - self._slot_meta[i]["last_used"]) < 300.0]
        if len(warm) >= 2:
            return True
        if len(warm) == 1 and (now - self._slot_meta[warm[0]]["last_used"]) < 180.0:
            seq = self._slot_seq[warm[0]]
            matches = len(seq) < len(ids) and ids[:len(seq)] == seq
            return not matches
        return False

    def _batch_eligible(self, req):
        return (self.max_batch >= 2 and self.slot_ctx > 0 and not req["vis_path"]
                and len(req["ids"]) < self.slot_ctx
                and IMAGE_PAD_ID not in req["ids"] and VIDEO_PAD_ID not in req["ids"])

    def _sched_loop(self):
        active = {}
        while True:
            with self._cond:
                while not self._closing and not self._pending and not active:
                    self._cond.wait()
                if self._closing:
                    return
                if not active:
                    # Drop any queued requests whose client already disconnected
                    i = 0
                    while i < len(self._pending):
                        if self._pending[i]["cancelled"]():
                            dead = self._pending.pop(i)
                            if dead.get("vis_path"):
                                try:
                                    os.unlink(dead["vis_path"])
                                except OSError:
                                    pass
                            dead["q"].put(("D", {"reason": "cancel"}))
                            continue
                        i += 1
                    if not self._pending:
                        continue
                    # Brief coalesce window so simultaneous multi-agent requests enter batched decode together
                    if len(self._pending) == 1 and self._batch_eligible(self._pending[0]):
                        self._cond.wait(timeout=0.008)
                    if (len(self._pending) == 1 and not self._sticky_batch(self._pending[0])) or not self._batch_eligible(self._pending[0]):
                        req = self._pending.pop(0)
                        self._busy = True
                        run_single = True
                    else:
                        run_single = False
                        self._busy = True
                else:
                    run_single = False
                    self._busy = True
            if run_single:
                with self.lock:
                    self._run_single(req)
                with self._cond:
                    self._busy = False
                continue

            with self.lock:
                self._live_prompt_ids = None
                free_q = []
                # Cancel any dropped active slots
                for s in list(active.keys()):
                    if active[s]["cancelled"]():
                        self._send(f"BX slot={s}")
                        self._drain_batch(active, free_q)
                # Admit pending batch-eligible requests into free slots 0..3
                while len(active) < self.max_batch:
                    admit = None
                    with self._cond:
                        i = 0
                        while i < len(self._pending):
                            if self._pending[i]["cancelled"]():
                                dead = self._pending.pop(i)
                                if dead.get("vis_path"):
                                    try:
                                        os.unlink(dead["vis_path"])
                                    except OSError:
                                        pass
                                dead["q"].put(("D", {"reason": "cancel"}))
                                continue
                            if self._batch_eligible(self._pending[i]):
                                admit = self._pending.pop(i)
                                break
                            i += 1
                    if admit is None:
                        break
                    s = self._pick_slot(active, admit["ids"])
                    admit["_seq"] = list(admit["ids"])
                    admit["_pending_tok"] = None
                    admit["_gen"] = 0
                    active[s] = admit
                    self._active_batch = len(active)
                    self._slot_meta[s].update({
                        "active": True,
                        "pos": 0,
                        "prompt": len(admit["ids"]),
                        "gen": 0,
                        "last_used": time.time(),
                    })
                    self._send(f"B+ slot={s} " + self._fmt_params(admit["ids"], admit["max_new"], admit["sp"]))
                    self._drain_batch(active, free_q)
                # Advance all active slots together in one GPU pass
                if active:
                    self._send("BS")
                    self._drain_batch(active, free_q)
                for fs in free_q:
                    if fs not in active:
                        self._send(f"BF slot={fs}")
                        self._drain_batch(active)
            if not active:
                with self._cond:
                    self._busy = False

    def generate(self, ids, max_new, sp, cancelled, on_progress=None, vis_path=None, out_stats=None):
        q = queue.Queue()
        req = {"ids": ids, "max_new": max_new, "sp": sp, "cancelled": cancelled, "vis_path": vis_path, "q": q}
        with self._cond:
            self._pending.append(req)
            self._cond.notify_all()
        last_done = 0
        while True:
            try:
                item = q.get(timeout=5.0)
            except queue.Empty:
                if on_progress and not cancelled():
                    on_progress(last_done, len(ids))
                continue
            tag = item[0]
            if tag == "T":
                yield item[1]
            elif tag == "P":
                last_done = item[1]
                if on_progress and not cancelled():
                    on_progress(item[1], item[2])
            elif tag == "D":
                if out_stats is not None:
                    out_stats.update(item[1])
                return
            elif tag == "E":
                raise RuntimeError(item[1])

    def info_nowait(self):
        if self._busy or not self.lock.acquire(blocking=False):
            return self.last_info
        try:
            self._send("I")
            self.last_info = self.p.stdout.readline().strip()
            return self.last_info
        finally:
            self.lock.release()

    def close(self):
        """Request a graceful engine shutdown, then clean up only its isolated process group."""
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        try:
            self._send("Q")
        except (BrokenPipeError, OSError, ValueError):
            pass
        try:
            self.p.wait(timeout=8)
            return
        except subprocess.TimeoutExpired:
            pass
        # Engine was launched with start_new_session=True, so this process group
        # contains only sudo + this Qwen4 engine, never the dashboard or shell.
        try:
            os.killpg(self.p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            # The engine itself is started through sudo and may have root credentials.
            subprocess.run(["sudo", "-n", "/bin/kill", "-TERM", "--", f"-{self.p.pid}"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4)
        try:
            self.p.wait(timeout=3)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(self.p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            subprocess.run(["sudo", "-n", "/bin/kill", "-KILL", "--", f"-{self.p.pid}"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4)
        try:
            self.p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


class ChatTemplate:
    def __init__(self, model_dir):
        tpl_path = os.path.join(model_dir, "chat_template.jinja")
        env = jinja2.Environment(extensions=["jinja2.ext.do"])
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        if os.path.exists(tpl_path):
            src = open(tpl_path, encoding="utf-8").read()
            src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", src)
            self.tpl = env.from_string(src)
        else:
            self.tpl = None

    def _normalize_messages(self, messages):
        out = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            m2 = dict(m)
            if m2.get("role") == "developer":
                m2["role"] = "system"
            if m2.get("content") is None:
                m2["content"] = ""
            elif isinstance(m2.get("content"), list):
                nparts = []
                for part in m2["content"]:
                    if isinstance(part, str):
                        nparts.append({"type": "text", "text": part})
                    elif isinstance(part, dict):
                        pt = part.get("type")
                        if pt in ("input_text", "output_text"):
                            nparts.append({"type": "text", "text": part.get("text", "")})
                        elif pt == "input_image":
                            u = part.get("image_url")
                            nparts.append({"type": "image_url", "image_url": u if isinstance(u, dict) else {"url": str(u or "")}})
                        else:
                            nparts.append(part)
                m2["content"] = nparts
            tcs = m2.get("tool_calls")
            if isinstance(tcs, list):
                ntcs = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    tc2 = dict(tc)
                    fn = tc2.get("function")
                    if isinstance(fn, dict):
                        fn2 = dict(fn)
                        args = fn2.get("arguments")
                        if isinstance(args, str):
                            try:
                                parsed = json.loads(args) if args.strip() else {}
                                fn2["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                fn2["arguments"] = {"raw": args}
                        elif args is None:
                            fn2["arguments"] = {}
                        tc2["function"] = fn2
                    ntcs.append(tc2)
                m2["tool_calls"] = ntcs
            out.append(m2)
        return out

    def render(self, messages, tools=None, reasoning_effort="low", add_generation_prompt=True):
        eff = (reasoning_effort or "low").lower()
        if eff in ("none", "off", "false", "0"):
            eff = "off"
        elif eff in ("max", "maximum", "xhigh"):
            eff = "xhigh"
        elif eff in ("high", "medium"):
            eff = "high"
        else:
            eff = "low"
        norm_msgs = self._normalize_messages(messages)
        if self.tpl is not None:
            try:
                return self.tpl.render(
                    messages=norm_msgs,
                    tools=tools or [],
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=(eff != "off"),
                    reasoning_effort=eff,
                    preserve_thinking=True,
                )
            except Exception as e:
                print(f"[qwen4_server] chat_template render error: {e}", flush=True)
        # Fallback ChatML format
        out = [f"<|im_start|>system\nReasoning effort is set to {eff}.<|im_end|>\n"]
        for m in norm_msgs:
            c = m.get("content", "")
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            out.append(f"<|im_start|>{m.get('role','user')}\n{c}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n<think>")
            if eff == "off":
                out.append("</think>")
        return "".join(out)


def parse_tool_call_body(body):
    """Parse Qwen4 XML (<function=name><parameter=k>v</parameter></function>) or JSON tool call body."""
    s = body.strip()
    if not s:
        return None
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            name = obj.get("name") or (obj.get("function") or {}).get("name")
            args = obj.get("arguments", (obj.get("function") or {}).get("arguments", {}))
            if name:
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                return (str(name), args)
        except Exception:
            pass
    fm = re.search(r"<function=([^>]+)>([\s\S]*?)(?:</function>|$)", s)
    if not fm:
        return None
    name = fm.group(1).strip()
    inner = fm.group(2)
    args = {}
    for pm in re.finditer(r"<parameter=([^>]+)>([\s\S]*?)</parameter>", inner):
        k = pm.group(1).strip()
        v = pm.group(2)
        if v.startswith("\n"):
            v = v[1:]
        if v.endswith("\n"):
            v = v[:-1]
        if v in ("true", "false", "null") or (v and (v[0] in "{[0123456789-")):
            try:
                v = json.loads(v)
            except Exception:
                pass
        args[k] = v
    return (name, json.dumps(args, ensure_ascii=False))


class OutputParser:
    """Splits streamed text into reasoning_content (<think>...</think>), content, and tool_calls (<tool_call>...</tool_call>)."""
    def __init__(self, start_in_think=False, parse_tools=False):
        self.mode = "think" if start_in_think else "content"
        self.parse_tools = parse_tools
        self.buf = ""
        self.tc_buf = ""
        self.tc_idx = 0
        self.tc_announced = False
        self.tc_id = ""
        self.tc_name = ""

    def feed(self, chunk):
        self.buf += chunk
        out = []
        while self.buf:
            if self.mode == "think":
                idx = self.buf.find("</think>")
                if idx != -1:
                    if idx > 0:
                        out.append(("reasoning_content", self.buf[:idx]))
                    self.buf = self.buf[idx + 8:].lstrip("\n")
                    self.mode = "content"
                else:
                    keep = 7
                    if len(self.buf) > keep:
                        out.append(("reasoning_content", self.buf[:-keep]))
                        self.buf = self.buf[-keep:]
                    break
            elif self.mode == "tool":
                idx = self.buf.find("</tool_call>")
                if idx != -1:
                    self.tc_buf += self.buf[:idx]
                    self.buf = self.buf[idx + 12:].lstrip("\n")
                    parsed = parse_tool_call_body(self.tc_buf)
                    if parsed:
                        name, args_json = parsed
                        if not self.tc_announced:
                            self.tc_id = f"call_{uuid.uuid4().hex[:8]}"
                            out.append(("tool_call", {"index": self.tc_idx, "id": self.tc_id, "type": "function", "function": {"name": name, "arguments": args_json}}))
                        else:
                            out.append(("tool_call", {"index": self.tc_idx, "function": {"arguments": args_json}}))
                        self.tc_idx += 1
                    self.tc_buf = ""
                    self.tc_announced = False
                    self.tc_name = ""
                    self.mode = "content"
                else:
                    keep = 11
                    if len(self.buf) > keep:
                        self.tc_buf += self.buf[:-keep]
                        self.buf = self.buf[-keep:]
                    if not self.tc_announced:
                        fm = re.search(r"<function=([^>]+)>", self.tc_buf)
                        if fm:
                            self.tc_announced = True
                            self.tc_id = f"call_{uuid.uuid4().hex[:8]}"
                            self.tc_name = fm.group(1).strip()
                            out.append(("tool_call", {"index": self.tc_idx, "id": self.tc_id, "type": "function", "function": {"name": self.tc_name, "arguments": ""}}))
                    break
            else:
                it = self.buf.find("<think>")
                ic = self.buf.find("<tool_call>") if self.parse_tools else -1
                if it != -1 and (ic == -1 or it < ic):
                    if it > 0:
                        out.append(("content", self.buf[:it]))
                    self.buf = self.buf[it + 7:]
                    self.mode = "think"
                elif ic != -1:
                    if ic > 0:
                        out.append(("content", self.buf[:ic]))
                    self.buf = self.buf[ic + 11:]
                    self.tc_buf = ""
                    self.tc_announced = False
                    self.mode = "tool"
                else:
                    keep = 10 if self.parse_tools else 6
                    if len(self.buf) > keep:
                        out.append(("content", self.buf[:-keep]))
                        self.buf = self.buf[-keep:]
                    break
        return out

    def flush(self):
        out = []
        if self.mode == "tool":
            self.tc_buf += self.buf
            self.buf = ""
            parsed = parse_tool_call_body(self.tc_buf)
            if parsed:
                name, args_json = parsed
                if not self.tc_announced:
                    self.tc_id = f"call_{uuid.uuid4().hex[:8]}"
                    out.append(("tool_call", {"index": self.tc_idx, "id": self.tc_id, "type": "function", "function": {"name": name, "arguments": args_json}}))
                else:
                    out.append(("tool_call", {"index": self.tc_idx, "function": {"arguments": args_json}}))
                self.tc_idx += 1
            self.tc_buf = ""
            return out
        if not self.buf:
            return out
        k = "reasoning_content" if self.mode == "think" else "content"
        s = self.buf
        self.buf = ""
        return [(k, s)]


def _resolve_effort(body):
    ctk = body.get("chat_template_kwargs") or {}
    if not isinstance(ctk, dict):
        ctk = {}
    if ctk.get("enable_thinking") is False:
        return "off"
    th = body.get("thinking")
    eff = None
    if isinstance(th, dict):
        ty = th.get("type")
        if ty == "disabled":
            return "off"
        if ty in ("enabled", "adaptive"):
            b = th.get("budget_tokens")
            if isinstance(b, (int, float)) and b > 0:
                eff = "low" if b <= 2048 else "high" if b <= 8192 else "xhigh"
    elif th is False:
        return "off"
    r = body.get("reasoning")
    if isinstance(r, dict):
        if r.get("enabled") is False:
            return "off"
        if r.get("effort") is not None:
            eff = r.get("effort")
    oc = body.get("output_config")
    if isinstance(oc, dict) and oc.get("effort") is not None:
        eff = oc.get("effort")
    if body.get("reasoning_effort") is not None:
        eff = body.get("reasoning_effort")
    elif ctk.get("reasoning_effort") is not None:
        eff = ctk.get("reasoning_effort")
    s = str(eff or "low").strip().lower()
    if s in ("none", "off", "disabled", "false", "0", "no"):
        return "off"
    if s in ("max", "maximum", "xhigh"):
        return "xhigh"
    if s in ("high", "medium"):
        return "high"
    return "low"


def _sanitize_sampling(body):
    def _flt(k, lo, hi):
        v = body.get(k)
        if v is None:
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"invalid {k}: {v!r}")
        if not math.isfinite(fv):
            raise ValueError(f"{k} must be finite")
        return max(lo, min(hi, fv))

    def _int(k, lo, hi):
        v = body.get(k)
        if v is None:
            return None
        try:
            iv = int(v)
        except (TypeError, ValueError):
            raise ValueError(f"invalid {k}: {v!r}")
        return max(lo, min(hi, iv))

    return {
        "temperature": _flt("temperature", 0.0, 4.0),
        "top_p": _flt("top_p", 1e-4, 1.0),
        "top_k": _int("top_k", 0, 1000),
        "min_p": _flt("min_p", 0.0, 1.0),
        "repetition_penalty": _flt("repetition_penalty", 0.1, 4.0),
        "presence_penalty": _flt("presence_penalty", -2.0, 2.0),
        "frequency_penalty": _flt("frequency_penalty", -2.0, 2.0),
        "seed": _int("seed", 0, 2**31 - 1),
    }


def _tool_choice_note(tc):
    if tc is None:
        return True, None
    ty = tc if isinstance(tc, str) else (tc.get("type") if isinstance(tc, dict) else None)
    if ty == "none":
        return False, None
    if ty in ("any", "required"):
        return True, "In this turn you must call one of the provided tools."
    if ty in ("tool", "function") and isinstance(tc, dict):
        name = tc.get("name") or (tc.get("function") or {}).get("name")
        if name:
            return True, f"In this turn you must call the tool `{name}`."
    return True, None


def _anthropic_block_to_parts(b):
    if isinstance(b, str):
        return [{"type": "text", "text": b}]
    if not isinstance(b, dict):
        return []
    ty = b.get("type")
    if ty in ("text", "input_text", "output_text"):
        return [{"type": "text", "text": str(b.get("text", ""))}]
    if ty == "image":
        src = b.get("source") or {}
        if src.get("type") == "base64" and src.get("data"):
            mt = src.get("media_type") or "image/png"
            return [{"type": "image_url", "image_url": {"url": f"data:{mt};base64,{src['data']}"}}]
        if src.get("type") == "url" and src.get("url"):
            return [{"type": "image_url", "image_url": {"url": src["url"]}}]
    if ty == "document":
        src = b.get("source") or {}
        title = b.get("title")
        head = f"<document title={json.dumps(title, ensure_ascii=False)}>\n" if title else "<document>\n"
        if src.get("type") == "text":
            return [{"type": "text", "text": head + str(src.get("data", "")) + "\n</document>"}]
        if src.get("type") == "content":
            inner = []
            for sub in src.get("content") or []:
                inner.extend(_anthropic_block_to_parts(sub))
            return [{"type": "text", "text": head}] + inner + [{"type": "text", "text": "\n</document>"}]
        raise ValueError("Unsupported document source type (use plain text or content blocks)")
    return []


def _anthropic_to_messages(body):
    msgs = []
    sys_val = body.get("system")
    if sys_val:
        if isinstance(sys_val, str):
            msgs.append({"role": "system", "content": sys_val})
        elif isinstance(sys_val, list):
            parts = []
            for b in sys_val:
                parts.extend(_anthropic_block_to_parts(b))
            msgs.append({"role": "system", "content": "".join(x.get("text", "") for x in parts if x.get("type") == "text")})
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("messages: at least one message is required")
    for m in raw_msgs:
        if not isinstance(m, dict) or "role" not in m:
            raise ValueError("each message must be an object with a 'role' field")
        role = m["role"]
        c = m.get("content")
        if isinstance(c, str):
            msgs.append({"role": role, "content": c})
            continue
        parts, calls, thought = [], [], []
        for b in c or []:
            if isinstance(b, str):
                parts.append({"type": "text", "text": b})
                continue
            if not isinstance(b, dict):
                continue
            ty = b.get("type")
            if ty == "thinking":
                thought.append(str(b.get("thinking", "")))
            elif ty == "redacted_thinking":
                continue
            elif ty in ("tool_use", "server_tool_use"):
                calls.append({
                    "id": b.get("id", ""),
                    "type": "function",
                    "function": {"name": b.get("name", ""), "arguments": b.get("input", {})},
                })
            elif ty == "tool_result":
                rc = b.get("content", "")
                if isinstance(rc, str):
                    txt = rc
                else:
                    rparts = []
                    for sub in rc or []:
                        rparts.extend(_anthropic_block_to_parts(sub))
                    txt = "".join(x.get("text", "") for x in rparts if x.get("type") == "text")
                if b.get("is_error"):
                    txt = "Error: " + txt
                msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""), "content": txt})
            else:
                parts.extend(_anthropic_block_to_parts(b))
        if parts or calls or role == "assistant":
            has_media = any(x.get("type") != "text" for x in parts)
            content_val = parts if has_media else "".join(x.get("text", "") for x in parts)
            mm = {"role": role, "content": content_val}
            if thought and role == "assistant":
                mm["reasoning_content"] = "".join(thought)
            if calls:
                mm["tool_calls"] = calls
            msgs.append(mm)
    tools = []
    for t in body.get("tools") or []:
        if isinstance(t, dict) and t.get("name") and (t.get("type") in (None, "custom") or "input_schema" in t):
            tools.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            })
    return msgs, tools


def _responses_to_messages(body):
    msgs = []
    if body.get("instructions"):
        msgs.append({"role": "system", "content": str(body["instructions"])})
    inp = body.get("input")
    if inp is None:
        raise ValueError("input is required")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                msgs.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            ity = item.get("type")
            if ity == "function_call":
                msgs.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": item.get("call_id") or item.get("id", ""),
                        "type": "function",
                        "function": {"name": item.get("name", ""), "arguments": item.get("arguments", "{}")},
                    }],
                })
            elif ity == "function_call_output":
                msgs.append({
                    "role": "tool",
                    "tool_call_id": item.get("call_id", ""),
                    "content": str(item.get("output", "")),
                })
            else:
                role = item.get("role", "user")
                if role == "developer":
                    role = "system"
                c = item.get("content", "")
                msgs.append({"role": role, "content": c})
    else:
        raise ValueError("input must be a string or list of items")
    tools = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function":
            if "function" in t and isinstance(t["function"], dict):
                tools.append(t)
            elif t.get("name"):
                tools.append({
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {}),
                    },
                })
    return msgs, tools


def _extract_stops(body):
    raw = body.get("stop") if body.get("stop") is not None else body.get("stop_sequences")
    if not raw:
        return []
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, list):
        return [str(s) for s in raw if isinstance(s, str) and s][:16]
    return []


class EncCache:
    """Incremental tokenization: reuse cached token IDs up to the longest shared <|im_start|> boundary."""
    def __init__(self, tok, n=2):
        self.tok = tok
        self.im_start_id = tok.token_to_id(IM_START)
        self.n = n
        self.items = []
        self.lock = threading.Lock()

    def _bounds(self, text, ids):
        if self.im_start_id is None:
            return None
        cs = [m.start() for m in re.finditer(re.escape(IM_START), text)]
        ts = [i for i, t in enumerate(ids) if t == self.im_start_id]
        return (cs, ts) if len(cs) == len(ts) else None

    @staticmethod
    def _common(a, b):
        lo, hi = 0, min(len(a), len(b))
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
            j = bisect.bisect_right(cs, c) - 1
            while j >= 0 and not text.startswith(IM_START, cs[j]):
                j -= 1
            if j >= 0 and (best is None or cs[j] > best[0]):
                best = (cs[j], it[1][:ts[j]])
        if best and best[0] > 0:
            ids = list(best[1]) + self.tok.encode(text[best[0]:], add_special_tokens=False).ids
        else:
            ids = self.tok.encode(text, add_special_tokens=False).ids
        bd = self._bounds(text, ids)
        if bd:
            with self.lock:
                self.items = [x for x in self.items if not text.startswith(x[0])][-(self.n - 1):] + [(text, array.array("i", ids), bd)]
        return ids


class TurnStore:
    """Remember recent generated assistant turns so follow-ups that strip reasoning_content still splice onto live KV."""
    def __init__(self, tok, tpl, turns_dir=None):
        self.tok = tok
        self.tpl = tpl
        self.turns_dir = turns_dir
        self.im_end_id = tok.token_to_id(IM_END) or 248046
        self.nl_ids = tok.encode("\n", add_special_tokens=False).ids
        self.turns = []
        self.lock = threading.Lock()
        self.load()

    @staticmethod
    def _msg_text(m):
        c = m.get("content")
        if isinstance(c, str):
            return c.strip()
        if isinstance(c, list):
            return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text")).strip()
        return ""

    @staticmethod
    def _media_sig(msgs):
        imgs, vids = collect_visual_refs(msgs)
        if not imgs and not vids:
            return []
        def _h(r):
            b = (r if isinstance(r, str) else json.dumps(r, sort_keys=True, ensure_ascii=False)).encode("utf-8", "replace")
            return hashlib.sha256(b).hexdigest()[:16]
        return [f"i:{_h(r)}" for r in imgs] + [f"v:{_h(r)}" for r in vids]

    def splice(self, msgs, tools, effort, text, has_vis=False, live_match=None):
        with self.lock:
            turns = list(self.turns)
        for c in reversed(turns):
            n = c["n"]
            if len(msgs) <= n + 1 or not text.startswith(c["text"]):
                continue
            m = msgs[n]
            if not isinstance(m, dict) or m.get("role") != "assistant" or self._msg_text(m) != c["content"]:
                continue
            if [((tc.get("function") or tc).get("name")) for tc in (m.get("tool_calls") or [])] != c["calls"]:
                continue
            c_sig = c.get("media_sig") or []
            if self._media_sig(msgs[:n + 1]) != c_sig:
                continue
            if c_sig and (live_match is None or not live_match(c["ids"])):
                continue
            try:
                upto = self.tpl.render(msgs[:n + 1], tools=tools, reasoning_effort=effort, add_generation_prompt=False)
            except Exception:
                continue
            if not text.startswith(upto):
                continue
            tail = text[len(upto):]
            if not tail.startswith(IM_START):
                continue
            gen = list(c["gen"])
            if gen and gen[-1] == self.im_end_id:
                close = self.nl_ids
            elif gen and gen[-1] in STOP_IDS:
                continue
            else:
                close = [self.im_end_id] + self.nl_ids
            rest = self.tok.encode(tail, add_special_tokens=False).ids
            vis_path = None
            if has_vis and self._media_sig(msgs[n + 1:]):
                rest, vis_path = prepare_multimodal_inputs(msgs[n + 1:], self.tok, rest)
            return list(c["ids"]) + gen + close + rest, vis_path, "splice"
        return None, None, "render"

    def remember(self, text, ids, gen_ids, n_msgs, content, calls, msgs=None, media_sig=None):
        sig = list(media_sig) if media_sig is not None else (self._media_sig(msgs) if msgs is not None else [])
        turn = {
            "text": text,
            "ids": array.array("i", ids),
            "gen": array.array("i", gen_ids),
            "n": n_msgs,
            "content": (content or "").strip(),
            "calls": list(calls),
            "media_sig": sig,
        }
        with self.lock:
            self.turns.append(turn)
            del self.turns[:-4]
        self._save(turn)

    def _save(self, turn):
        d = self.turns_dir
        if not d:
            return
        try:
            os.makedirs(d, exist_ok=True)
            name = os.path.join(d, f"{time.time_ns()}.json")
            with open(name + ".tmp", "w", encoding="utf-8") as f:
                json.dump({**turn, "ids": turn["ids"].tolist(), "gen": turn["gen"].tolist()}, f)
            os.replace(name + ".tmp", name)
            for old in sorted(x for x in os.listdir(d) if x.endswith(".json"))[:-8]:
                os.unlink(os.path.join(d, old))
        except OSError as e:
            print(f"[qwen4_server] turns not saved ({e})", flush=True)

    def load(self):
        d = self.turns_dir
        if not d or not os.path.isdir(d):
            return
        for x in sorted(x for x in os.listdir(d) if x.endswith(".json"))[-4:]:
            try:
                with open(os.path.join(d, x), encoding="utf-8") as f:
                    t = json.load(f)
                t["ids"], t["gen"] = array.array("i", t["ids"]), array.array("i", t["gen"])
                self.turns.append(t)
            except (OSError, ValueError, KeyError):
                pass
        if self.turns:
            print(f"[qwen4_server] turns: {len(self.turns)} restored from {d}", flush=True)


def make_handler(eng, tok, tpl, enc, turns):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, fmt, *args): pass

        def _route(self):
            return self.path.split("?", 1)[0]

        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                self.wfile.write(b)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _err(self, code, msg, kind=None, err_code=None):
            kind = kind or {400: "invalid_request_error", 404: "not_found_error", 413: "request_too_large", 500: "api_error"}.get(code, "api_error")
            if self._route().startswith("/v1/messages"):
                return self._json(code, {"type": "error", "error": {"type": kind, "message": msg}})
            return self._json(code, {"error": {"message": msg, "type": kind, "param": None, "code": err_code or kind}})

        def _model_card(self):
            has_vis = bool(int(eng.info.get("vision", 0) or 0))
            return {
                "id": MODEL_NAME,
                "object": "model",
                "type": "model",
                "owned_by": "ps5lm",
                "display_name": "Qwen4-35B-A3B (PS5)",
                "created": 1796342400,
                "max_context_length": int(eng.info.get("max_ctx", eng.args["max_ctx"])),
                "capabilities": {
                    "input": ["text", "image", "video"] if has_vis else ["text"],
                    "output": ["text", "tool_use"],
                },
            }

        def _sse_start(self):
            self._started = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _sse(self, data, event=None):
            try:
                if event:
                    self.wfile.write(f"event: {event}\n".encode("utf-8"))
                payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
            self.end_headers()

        def do_GET(self):
            p = self._route()
            if p == "/health":
                return self._json(200, {
                    "status": "ok",
                    "model": MODEL_NAME,
                    "max_ctx": int(eng.info.get("max_ctx", eng.args["max_ctx"])),
                    "slot_ctx": eng.slot_ctx,
                    "max_batch": eng.max_batch,
                    "resident_gib": float(eng.info.get("resident_gib", 0) or 0),
                    "mode": eng.info.get("mode", "resident"),
                    "mtp": int(eng.info.get("mtp", 0) or 0),
                    "vision": int(eng.info.get("vision", 0) or 0),
                    "ablit": eng.ablit_status(),
                    "batch": eng.batch_status(),
                    "engine": eng.info,
                })
            if p == "/v1/models":
                card = self._model_card()
                return self._json(200, {"object": "list", "data": [card], "has_more": False, "first_id": MODEL_NAME, "last_id": MODEL_NAME})
            if p.startswith("/v1/models/"):
                return self._json(200, self._model_card())
            if p == "/metrics":
                t = dict(eng.totals)
                t["gen_tps"] = round(t["gen_tokens"] / t["gen_s"], 2) if t["gen_s"] > 0 else 0
                return self._json(200, {"totals": t, "last": eng.last, "batch": eng.batch_status(), "ablit": eng.ablit_status(), "engine": eng.info_nowait(), "info": eng.info, "args": eng.args})
            if p == "/api/ablit":
                return self._json(200, {"ok": True, **eng.ablit_status()})
            return self._err(404, f"no route {p}", "not_found_error", "not_found")

        def do_HEAD(self):
            p = self._route()
            if p in ("/health", "/v1/models", "/metrics") or p.startswith("/v1/models/"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def _stream_text(self, ids, max_toks, sp, stops, dropped, on_progress, vis_path, req_stats):
            """Yield decoded text chunks while honoring stop strings and cancelling on hit or disconnect."""
            stop_hit = [None]
            gen_count = [0]
            stop_cancel = [False]
            raw_gen_ids = []
            keep = max((len(s) - 1 for s in stops), default=0)
            held = ""
            full = ""
            pending_ids = []

            def is_cancelled():
                return dropped[0] or stop_cancel[0]

            def _gen():
                nonlocal held, full
                for tid in eng.generate(ids, max_toks, sp, is_cancelled, on_progress=on_progress, vis_path=vis_path, out_stats=req_stats):
                    if not stop_cancel[0]:
                        raw_gen_ids.append(tid)
                    if tid in STOP_IDS:
                        continue
                    gen_count[0] += 1
                    if stop_cancel[0]:
                        continue
                    pending_ids.append(tid)
                    delta = tok.decode(pending_ids, skip_special_tokens=False)
                    if "\ufffd" in delta and len(pending_ids) < 8:
                        continue
                    pending_ids.clear()
                    if not delta:
                        continue
                    if stops:
                        full += delta
                        hit = next((s for s in stops if s in full), None)
                        if hit:
                            # emit any un-emitted prefix before the stop sequence
                            pre_end = full.find(hit)
                            emitted_len = len(full) - len(delta) - len(held)
                            if pre_end > emitted_len:
                                yield full[emitted_len:pre_end]
                            held = ""
                            stop_hit[0] = hit
                            stop_cancel[0] = True
                            continue
                        comb = held + delta
                        held = comb[-keep:] if keep else ""
                        emit = comb[:len(comb) - len(held)] if keep else comb
                        if emit:
                            yield emit
                    else:
                        yield delta
                if not stop_cancel[0]:
                    tail = tok.decode(pending_ids, skip_special_tokens=False) if pending_ids else ""
                    rem = held + tail
                    if rem:
                        if stops:
                            hit = next((s for s in stops if s in rem), None)
                            if hit:
                                stop_hit[0] = hit
                                rem = rem[:rem.find(hit)]
                        if rem:
                            yield rem
            return _gen(), gen_count, stop_hit, raw_gen_ids

        def _prepare_chat_prompt(self, msgs, tools, effort, tool_choice=None, prefill=None):
            has_vis = bool(int(eng.info.get("vision", 0) or 0))
            has_media = False
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                c = m.get("content")
                if isinstance(c, list):
                    for part in c:
                        if isinstance(part, dict):
                            pt = part.get("type")
                            if pt in ("audio", "audio_url", "input_audio"):
                                raise ValueError(f"Unsupported content type: {pt} (Qwen4 has no audio encoder)")
                            if pt in ("image", "image_url", "input_image", "video", "video_url"):
                                if not has_vis:
                                    raise ValueError("Active engine has no vision encoder loaded.")
                                has_media = True
            use_tools, note = _tool_choice_note(tool_choice)
            if not use_tools:
                tools = None
            if note and tools:
                msgs = list(msgs) + [{"role": "system", "content": note}]
            eff = "off" if prefill is not None else effort
            prompt = tpl.render(msgs, tools=tools, reasoning_effort=eff)
            if prefill:
                prompt += prefill
            vis_path = None
            ids = None
            prompt_from = "render"
            if prefill is None:
                ids, vis_path, prompt_from = turns.splice(msgs, tools, eff, prompt, has_vis=has_vis, live_match=eng.has_live_prompt)
            if ids is None:
                ids = enc.encode(prompt)
                if has_vis and has_media:
                    ids, vis_path = prepare_multimodal_inputs(msgs, tok, ids)
            return prompt, ids, vis_path, tools, eff, prompt_from

        def _check_ctx_and_max(self, ids, raw_max, default_max=131072):
            if not ids:
                raise ValueError("empty prompt")
            max_ctx = int(eng.info.get("max_ctx", eng.args["max_ctx"]) or 8192)
            room = max_ctx - len(ids) - 1
            if room < 1:
                raise ValueError(f"prompt is {len(ids)} tokens, exceeding context length {max_ctx}")
            try:
                req_max = int(raw_max) if raw_max is not None else default_max
            except (TypeError, ValueError):
                raise ValueError(f"invalid max_tokens: {raw_max!r}")
            return max(1, min(req_max, room))

        def _build_usage(self, n_prompt, gen_n, reas_n, effort, req_stats, prompt_from="render"):
            st = dict(req_stats or eng.last)
            reused = int(st.get("reused", 0) or 0)
            ps5 = dict(st)
            ps5["effort"] = effort
            ps5["prompt_from"] = prompt_from
            ps5["hit"] = 1.0
            return {
                "prompt_tokens": n_prompt,
                "completion_tokens": gen_n,
                "total_tokens": n_prompt + gen_n,
                "prompt_tokens_details": {"cached_tokens": reused},
                "completion_tokens_details": {"reasoning_tokens": reas_n},
                "ps5lm": ps5,
            }

        def do_POST(self):
            self._started = False
            p = self._route()
            body = None
            try:
                try:
                    ln = int(self.headers.get("Content-Length", "0") or 0)
                except ValueError:
                    return self._err(400, "Invalid Content-Length header", "invalid_request_error", "invalid_header")
                if ln < 0 or ln > MAX_BODY:
                    return self._err(413, f"Request body exceeds {MAX_BODY >> 20} MiB limit", "request_too_large", "request_too_large")
                try:
                    body = json.loads(self.rfile.read(ln) or b"{}")
                except (json.JSONDecodeError, ValueError) as e:
                    return self._err(400, f"Invalid JSON body: {e}", "invalid_request_error", "invalid_json")
                if not isinstance(body, dict):
                    return self._err(400, "Request body must be a JSON object", "invalid_request_error", "invalid_request")
                if p == "/v1/chat/completions":
                    return self._handle_chat(body)
                if p == "/v1/completions":
                    return self._handle_completions(body)
                if p == "/v1/messages":
                    return self._handle_anthropic(body)
                if p == "/v1/messages/count_tokens":
                    return self._handle_count_tokens(body)
                if p == "/v1/responses":
                    return self._handle_responses(body)
                if p == "/api/ablit":
                    scale = body.get("scale", None)
                    if "enabled" in body:
                        enabled = bool(body.get("enabled"))
                    elif scale is not None:
                        enabled = float(scale) != 0.0
                    else:
                        enabled = not eng.ablit_enabled
                    ok, res, code = eng.set_ablit(enabled, scale)
                    if ok:
                        return self._json(200, {"ok": True, **res})
                    return self._json(code, {"ok": False, "error": res, **eng.ablit_status()})
                return self._err(404, f"no route {p}", "not_found_error", "not_found")
            except (ValueError, KeyError, TypeError) as e:
                if self._started:
                    self._sse({"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}}, "error")
                    return
                return self._err(400, str(e), "invalid_request_error")
            except Exception as e:
                import traceback
                traceback.print_exc()
                if self._started:
                    self._sse({"type": "error", "error": {"type": "api_error", "message": f"{type(e).__name__}: {e}"}}, "error")
                    return
                return self._err(500, f"{type(e).__name__}: {e}", "api_error")
            finally:
                body = None
                _trim_heap()

        def _handle_completions(self, body):
            raw_prompt = body.get("prompt", "")
            if isinstance(raw_prompt, list):
                raw_prompt = raw_prompt[0] if raw_prompt else ""
            if not isinstance(raw_prompt, str):
                raise ValueError("prompt must be a string")
            ids = tok.encode(raw_prompt, add_special_tokens=False).ids
            max_toks = self._check_ctx_and_max(ids, body.get("max_tokens"), default_max=131072)
            sp = _sanitize_sampling(body)
            stops = _extract_stops(body)
            stream = bool(body.get("stream", False))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
            cid = "cmpl-" + uuid.uuid4().hex[:16]
            created = int(time.time())
            dropped = [False]
            req_stats = {}

            def on_prog(done, total):
                if stream and not dropped[0]:
                    try:
                        self.wfile.write(f": prefill {done}/{total}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        dropped[0] = True

            text_iter, gen_count, stop_hit, _ = self._stream_text(ids, max_toks, sp, stops, dropped, on_prog, None, req_stats)
            if stream:
                self._sse_start()
                for delta in text_iter:
                    if not self._sse({"id": cid, "object": "text_completion", "created": created, "model": MODEL_NAME,
                                      "choices": [{"index": 0, "text": delta, "finish_reason": None}]}):
                        dropped[0] = True
                fin = "stop" if stop_hit[0] else req_stats.get("reason", "stop")
                self._sse({"id": cid, "object": "text_completion", "created": created, "model": MODEL_NAME,
                           "choices": [{"index": 0, "text": "", "finish_reason": fin}]})
                if include_usage:
                    self._sse({"id": cid, "object": "text_completion", "created": created, "model": MODEL_NAME,
                               "choices": [], "usage": self._build_usage(len(ids), gen_count[0], 0, "off", req_stats)})
                self._sse("[DONE]")
                return
            full_txt = "".join(text_iter)
            fin = "stop" if stop_hit[0] else req_stats.get("reason", "stop")
            return self._json(200, {
                "id": cid, "object": "text_completion", "created": created, "model": MODEL_NAME,
                "choices": [{"index": 0, "text": full_txt, "finish_reason": fin}],
                "usage": self._build_usage(len(ids), gen_count[0], 0, "off", req_stats),
                "ps5lm": req_stats,
            })

        def _handle_chat(self, body):
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                raise ValueError("messages: at least one message is required")
            effort = _resolve_effort(body)
            prompt, ids, vis_path, tools, effort, prompt_from = self._prepare_chat_prompt(msgs, body.get("tools"), effort, body.get("tool_choice"))
            n_msgs, media_sig = len(msgs), turns._media_sig(msgs)
            try:
                max_toks = self._check_ctx_and_max(ids, body.get("max_completion_tokens") or body.get("max_tokens"), default_max=131072)
                sp, stops = _sanitize_sampling(body), _extract_stops(body)
                stream = bool(body.get("stream", False))
                include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
            except Exception:
                _unlink_quiet(vis_path)
                raise
            msgs = None
            body.clear()
            if media_sig:
                _trim_heap()
            cid = "chatcmpl-" + uuid.uuid4().hex[:12]
            created = int(time.time())
            dropped = [False]
            req_stats = {}
            start_think = prompt.rstrip().endswith("<think>")
            splitter = OutputParser(start_in_think=start_think, parse_tools=bool(tools))

            def on_prog(done, total):
                if stream and not dropped[0]:
                    try:
                        self.wfile.write(f": prefill {done}/{total}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        dropped[0] = True

            text_iter, gen_count, stop_hit, raw_gen_ids = self._stream_text(ids, max_toks, sp, stops, dropped, on_prog, vis_path, req_stats)
            if stream:
                self._sse_start()
                reas_chars = 0
                content_parts, tc_names = [], []
                for delta in text_iter:
                    for field, val in splitter.feed(delta):
                        if field == "reasoning_content":
                            reas_chars += len(val)
                        elif field == "content":
                            content_parts.append(val)
                        elif field == "tool_call" and "id" in val:
                            tc_names.append(val["function"]["name"])
                        d_obj = {"tool_calls": [val]} if field == "tool_call" else {field: val}
                        if not self._sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                                          "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}]}):
                            dropped[0] = True
                for field, val in splitter.flush():
                    if field == "reasoning_content":
                        reas_chars += len(val)
                    elif field == "content":
                        content_parts.append(val)
                    elif field == "tool_call" and "id" in val:
                        tc_names.append(val["function"]["name"])
                    d_obj = {"tool_calls": [val]} if field == "tool_call" else {field: val}
                    self._sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                               "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}]})
                if not dropped[0] and not stop_hit[0] and raw_gen_ids:
                    turns.remember(prompt, ids, raw_gen_ids, n_msgs, "".join(content_parts), tc_names, media_sig=media_sig)
                fin = "tool_calls" if splitter.tc_idx > 0 else ("stop" if stop_hit[0] else req_stats.get("reason", "stop"))
                self._sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                           "choices": [{"index": 0, "delta": {}, "finish_reason": fin}]})
                if include_usage:
                    self._sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                               "choices": [], "usage": self._build_usage(len(ids), gen_count[0], reas_chars // 4, effort, req_stats, prompt_from)})
                self._sse("[DONE]")
                return

            full_txt = "".join(text_iter)
            reasoning, content, tcalls = [], [], []
            for field, val in splitter.feed(full_txt) + splitter.flush():
                if field == "reasoning_content":
                    reasoning.append(val)
                elif field == "tool_call":
                    if "id" in val:
                        tcalls.append({"id": val["id"], "type": "function", "function": {"name": val["function"]["name"], "arguments": val["function"].get("arguments", "")}})
                    elif tcalls:
                        tcalls[-1]["function"]["arguments"] += val["function"].get("arguments", "")
                else:
                    content.append(val)
            if not dropped[0] and not stop_hit[0] and raw_gen_ids:
                turns.remember(prompt, ids, raw_gen_ids, n_msgs, "".join(content), [tc["function"]["name"] for tc in tcalls], media_sig=media_sig)
            reas_toks = len(tok.encode("".join(reasoning), add_special_tokens=False).ids) if reasoning else 0
            msg = {"role": "assistant", "content": "".join(content) or (None if tcalls else "")}
            if reasoning:
                msg["reasoning_content"] = "".join(reasoning)
            if tcalls:
                msg["tool_calls"] = tcalls
            fin = "tool_calls" if tcalls else ("stop" if stop_hit[0] else req_stats.get("reason", "stop"))
            return self._json(200, {
                "id": cid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                "usage": self._build_usage(len(ids), gen_count[0], reas_toks, effort, req_stats, prompt_from),
                "ps5lm": req_stats,
            })

        def _handle_count_tokens(self, body):
            msgs, tools = _anthropic_to_messages(body)
            effort = _resolve_effort(body)
            _, ids, vis_path, _, _, _ = self._prepare_chat_prompt(msgs, tools, effort, body.get("tool_choice"))
            if vis_path:
                try:
                    os.unlink(vis_path)
                except OSError:
                    pass
            return self._json(200, {"input_tokens": len(ids)})

        def _handle_anthropic(self, body):
            msgs, tools = _anthropic_to_messages(body)
            prefill = None
            if msgs and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls"):
                c_last = msgs[-1].get("content")
                if isinstance(c_last, str):
                    prefill = c_last.rstrip()
                    msgs = msgs[:-1]
            effort = _resolve_effort(body)
            prompt, ids, vis_path, tools, effort, prompt_from = self._prepare_chat_prompt(msgs, tools, effort, body.get("tool_choice"), prefill=prefill)
            n_msgs, media_sig = len(msgs), turns._media_sig(msgs)
            try:
                max_toks = self._check_ctx_and_max(ids, body.get("max_tokens"), default_max=131072)
                sp, stops = _sanitize_sampling(body), _extract_stops(body)
                stream = bool(body.get("stream", False))
                model_out = body.get("model") or MODEL_NAME
            except Exception:
                _unlink_quiet(vis_path)
                raise
            msgs = None
            body.clear()
            if media_sig:
                _trim_heap()
            rid = "msg_" + uuid.uuid4().hex[:20]
            dropped = [False]
            req_stats = {}
            start_think = prompt.rstrip().endswith("<think>")
            splitter = OutputParser(start_in_think=start_think, parse_tools=bool(tools))

            def on_prog(done, total):
                if stream and not dropped[0]:
                    if not self._sse({"type": "ping"}, "ping"):
                        dropped[0] = True

            text_iter, gen_count, stop_hit, raw_gen_ids = self._stream_text(ids, max_toks, sp, stops, dropped, on_prog, vis_path, req_stats)
            if stream:
                self._sse_start()
                self._sse({"type": "message_start", "message": {
                    "id": rid, "type": "message", "role": "assistant", "model": model_out,
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": len(ids), "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
                }}, "message_start")
                ab = {"idx": -1, "kind": None}
                reas_chars = 0
                content_parts, tc_names = [], []

                def a_open(kind, blk=None):
                    if ab["kind"] == "thinking":
                        self._sse({"type": "content_block_delta", "index": ab["idx"], "delta": {"type": "signature_delta", "signature": "ps5lm"}}, "content_block_delta")
                    if ab["kind"]:
                        self._sse({"type": "content_block_stop", "index": ab["idx"]}, "content_block_stop")
                    ab["idx"] += 1
                    ab["kind"] = kind
                    if kind:
                        cb = blk or ({"type": "thinking", "thinking": "", "signature": ""} if kind == "thinking" else {"type": "text", "text": ""})
                        return self._sse({"type": "content_block_start", "index": ab["idx"], "content_block": cb}, "content_block_start")
                    return True

                def emit_ev(field, val):
                    nonlocal reas_chars
                    if field == "reasoning_content" and val:
                        reas_chars += len(val)
                        if ab["kind"] != "thinking":
                            a_open("thinking")
                        return self._sse({"type": "content_block_delta", "index": ab["idx"], "delta": {"type": "thinking_delta", "thinking": val}}, "content_block_delta")
                    if field == "content" and val:
                        content_parts.append(val)
                        if ab["kind"] != "text":
                            a_open("text")
                        return self._sse({"type": "content_block_delta", "index": ab["idx"], "delta": {"type": "text_delta", "text": val}}, "content_block_delta")
                    if field == "tool_call":
                        if "id" in val:
                            tc_names.append(val["function"]["name"])
                            tid = "toolu_" + uuid.uuid4().hex[:16]
                            ok = a_open("tool_use", {"type": "tool_use", "id": tid, "name": val["function"]["name"], "input": {}})
                            args_s = val["function"].get("arguments", "")
                            if args_s:
                                ok = self._sse({"type": "content_block_delta", "index": ab["idx"], "delta": {"type": "input_json_delta", "partial_json": args_s}}, "content_block_delta") and ok
                            return ok
                        args_s = val["function"].get("arguments", "")
                        if args_s and ab["kind"] == "tool_use":
                            return self._sse({"type": "content_block_delta", "index": ab["idx"], "delta": {"type": "input_json_delta", "partial_json": args_s}}, "content_block_delta")
                    return True

                for delta in text_iter:
                    for field, val in splitter.feed(delta):
                        if not emit_ev(field, val):
                            dropped[0] = True
                for field, val in splitter.flush():
                    emit_ev(field, val)
                if prefill is None and not dropped[0] and not stop_hit[0] and raw_gen_ids:
                    turns.remember(prompt, ids, raw_gen_ids, n_msgs, "".join(content_parts), tc_names, media_sig=media_sig)
                if ab["idx"] < 0:
                    a_open("text")
                a_open(None)
                usage = self._build_usage(len(ids), gen_count[0], reas_chars // 4, effort, req_stats, prompt_from)
                reused = int(req_stats.get("reused", 0) or 0)
                stop_reason = "tool_use" if splitter.tc_idx > 0 else ("stop_sequence" if stop_hit[0] else ("end_turn" if req_stats.get("reason", "stop") == "stop" else "max_tokens"))
                au = {
                    "input_tokens": max(0, len(ids) - reused),
                    "output_tokens": gen_count[0],
                    "cache_read_input_tokens": reused,
                    "cache_creation_input_tokens": 0,
                    "output_tokens_details": {"thinking_tokens": reas_chars // 4, "reasoning_tokens": reas_chars // 4},
                    "ps5lm": usage["ps5lm"],
                }
                self._sse({"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": stop_hit[0]}, "usage": au}, "message_delta")
                self._sse({"type": "message_stop"}, "message_stop")
                return

            full_txt = "".join(text_iter)
            reasoning, content, tcalls = [], [], []
            for field, val in splitter.feed(full_txt) + splitter.flush():
                if field == "reasoning_content":
                    reasoning.append(val)
                elif field == "tool_call":
                    if "id" in val:
                        tcalls.append({"id": "toolu_" + uuid.uuid4().hex[:16], "name": val["function"]["name"], "args": val["function"].get("arguments", "")})
                    elif tcalls:
                        tcalls[-1]["args"] += val["function"].get("arguments", "")
                else:
                    content.append(val)
            reas_str = "".join(reasoning)
            cont_str = "".join(content)
            if prefill is None and not dropped[0] and not stop_hit[0] and raw_gen_ids:
                turns.remember(prompt, ids, raw_gen_ids, n_msgs, cont_str, [tc["name"] for tc in tcalls], media_sig=media_sig)
            reas_toks = len(tok.encode(reas_str, add_special_tokens=False).ids) if reas_str else 0
            blocks = []
            if reas_str:
                blocks.append({"type": "thinking", "thinking": reas_str, "signature": "ps5lm"})
            if cont_str or not tcalls:
                blocks.append({"type": "text", "text": cont_str})
            for tc in tcalls:
                try:
                    inp_obj = json.loads(tc["args"]) if tc["args"] else {}
                except Exception:
                    inp_obj = {"raw": tc["args"]}
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": inp_obj if isinstance(inp_obj, dict) else {"value": inp_obj}})
            usage = self._build_usage(len(ids), gen_count[0], reas_toks, effort, req_stats, prompt_from)
            reused = int(req_stats.get("reused", 0) or 0)
            stop_reason = "tool_use" if tcalls else ("stop_sequence" if stop_hit[0] else ("end_turn" if req_stats.get("reason", "stop") == "stop" else "max_tokens"))
            au = {
                "input_tokens": max(0, len(ids) - reused),
                "output_tokens": gen_count[0],
                "cache_read_input_tokens": reused,
                "cache_creation_input_tokens": 0,
                "output_tokens_details": {"thinking_tokens": reas_toks, "reasoning_tokens": reas_toks},
                "ps5lm": usage["ps5lm"],
            }
            return self._json(200, {
                "id": rid, "type": "message", "role": "assistant", "model": model_out, "content": blocks,
                "stop_reason": stop_reason, "stop_sequence": stop_hit[0], "usage": au, "ps5lm": usage["ps5lm"],
            })

        def _handle_responses(self, body):
            msgs, tools = _responses_to_messages(body)
            effort = _resolve_effort(body)
            prompt, ids, vis_path, tools, effort, prompt_from = self._prepare_chat_prompt(msgs, tools, effort, body.get("tool_choice"))
            n_msgs, media_sig = len(msgs), turns._media_sig(msgs)
            try:
                max_toks = self._check_ctx_and_max(ids, body.get("max_output_tokens") or body.get("max_tokens"), default_max=131072)
                sp, stops = _sanitize_sampling(body), _extract_stops(body)
                stream = bool(body.get("stream", False))
            except Exception:
                _unlink_quiet(vis_path)
                raise
            msgs = None
            body.clear()
            if media_sig:
                _trim_heap()
            rid = "resp_" + uuid.uuid4().hex[:20]
            mid = "msg_" + uuid.uuid4().hex[:16]
            created = int(time.time())
            dropped = [False]
            req_stats = {}
            start_think = prompt.rstrip().endswith("<think>")
            splitter = OutputParser(start_in_think=start_think, parse_tools=bool(tools))

            def on_prog(done, total):
                if stream and not dropped[0]:
                    try:
                        self.wfile.write(f": prefill {done}/{total}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        dropped[0] = True

            text_iter, gen_count, stop_hit, raw_gen_ids = self._stream_text(ids, max_toks, sp, stops, dropped, on_prog, vis_path, req_stats)
            if stream:
                self._sse_start()
                self._sse({"type": "response.created", "response": {"id": rid, "object": "response", "created_at": created, "status": "in_progress", "model": MODEL_NAME, "output": []}}, "response.created")
                reasoning, content, tcalls = [], [], []
                for delta in text_iter:
                    for field, val in splitter.feed(delta):
                        if field == "reasoning_content":
                            reasoning.append(val)
                        elif field == "content":
                            content.append(val)
                            if not self._sse({"type": "response.output_text.delta", "item_id": mid, "output_index": 0, "content_index": 0, "delta": val}, "response.output_text.delta"):
                                dropped[0] = True
                        elif field == "tool_call":
                            if "id" in val:
                                tcalls.append({"id": val["id"], "name": val["function"]["name"], "args": val["function"].get("arguments", "")})
                            elif tcalls:
                                tcalls[-1]["args"] += val["function"].get("arguments", "")
                for field, val in splitter.flush():
                    if field == "reasoning_content":
                        reasoning.append(val)
                    elif field == "content":
                        content.append(val)
                        self._sse({"type": "response.output_text.delta", "item_id": mid, "output_index": 0, "content_index": 0, "delta": val}, "response.output_text.delta")
                    elif field == "tool_call":
                        if "id" in val:
                            tcalls.append({"id": val["id"], "name": val["function"]["name"], "args": val["function"].get("arguments", "")})
                        elif tcalls:
                            tcalls[-1]["args"] += val["function"].get("arguments", "")
                cont_str = "".join(content)
                if not dropped[0] and not stop_hit[0] and raw_gen_ids:
                    turns.remember(prompt, ids, raw_gen_ids, n_msgs, cont_str, [tc["name"] for tc in tcalls], media_sig=media_sig)
                out_items = []
                if cont_str or not tcalls:
                    self._sse({"type": "response.output_text.done", "item_id": mid, "output_index": 0, "content_index": 0, "text": cont_str}, "response.output_text.done")
                    out_items.append({"id": mid, "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": cont_str, "annotations": []}]})
                for tc in tcalls:
                    out_items.append({"id": "fc_" + uuid.uuid4().hex[:12], "type": "function_call", "status": "completed", "call_id": tc["id"], "name": tc["name"], "arguments": tc["args"]})
                usage = self._build_usage(len(ids), gen_count[0], len("".join(reasoning)) // 4, effort, req_stats, prompt_from)
                resp_obj = {
                    "id": rid, "object": "response", "created_at": created, "status": "completed", "model": MODEL_NAME,
                    "output": out_items, "output_text": cont_str,
                    "usage": {"input_tokens": len(ids), "output_tokens": gen_count[0], "total_tokens": len(ids) + gen_count[0], "ps5lm": usage["ps5lm"]},
                }
                self._sse({"type": "response.completed", "response": resp_obj}, "response.completed")
                return

            full_txt = "".join(text_iter)
            reasoning, content, tcalls = [], [], []
            for field, val in splitter.feed(full_txt) + splitter.flush():
                if field == "reasoning_content":
                    reasoning.append(val)
                elif field == "tool_call":
                    if "id" in val:
                        tcalls.append({"id": val["id"], "name": val["function"]["name"], "args": val["function"].get("arguments", "")})
                    elif tcalls:
                        tcalls[-1]["args"] += val["function"].get("arguments", "")
                else:
                    content.append(val)
            cont_str = "".join(content)
            if not dropped[0] and not stop_hit[0] and raw_gen_ids:
                turns.remember(prompt, ids, raw_gen_ids, n_msgs, cont_str, [tc["name"] for tc in tcalls], media_sig=media_sig)
            reas_toks = len(tok.encode("".join(reasoning), add_special_tokens=False).ids) if reasoning else 0
            out_items = []
            if cont_str or not tcalls:
                out_items.append({"id": mid, "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": cont_str, "annotations": []}]})
            for tc in tcalls:
                out_items.append({"id": "fc_" + uuid.uuid4().hex[:12], "type": "function_call", "status": "completed", "call_id": tc["id"], "name": tc["name"], "arguments": tc["args"]})
            usage = self._build_usage(len(ids), gen_count[0], reas_toks, effort, req_stats, prompt_from)
            return self._json(200, {
                "id": rid, "object": "response", "created_at": created, "status": "completed", "model": MODEL_NAME,
                "output": out_items, "output_text": cont_str,
                "usage": {"input_tokens": len(ids), "output_tokens": gen_count[0], "total_tokens": len(ids) + gen_count[0], "ps5lm": usage["ps5lm"]},
            })
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--shaders", required=True)
    ap.add_argument("--pack", default="qwen4_265")
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--vk-icd", default="/home/steam/ps5lm/mesa-ps5lm/radeon_icd.json")
    ap.add_argument("--engine-args", default="")
    a = ap.parse_args()

    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    tpl = ChatTemplate(a.model)
    enc = EncCache(tok)
    turns_dir = None
    eargs = a.engine_args.split()
    if "--kv-store" in eargs:
        ki = eargs.index("--kv-store")
        if ki + 1 < len(eargs):
            turns_dir = os.path.join(eargs[ki + 1], "turns")
    turns = TurnStore(tok, tpl, turns_dir)
    eng = Engine(a)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(eng, tok, tpl, enc, turns))
    print(f"qwen4 server on 0.0.0.0:{a.port}  engine {eng.info}", flush=True)

    def _sig(*_):
        eng.close()
        os._exit(0)
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    srv.serve_forever()


if __name__ == "__main__":
    main()
