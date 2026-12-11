"""Mock glm_server: the endpoints glm_dash uses, deterministic bodies. Logs each POST body it received to recv.jsonl."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = sys.argv[2]
PX = {"reused": 900, "hit": 0.913, "reads_per_tok": 3.2, "gpu_ms": 21.5, "io_ms": 4.1, "spec_acc": 0.61, "tps": 11.8,
      "effort": "low", "think_budget": 1024, "think_budget_hit": True, "prompt_from": "splice"}


ART = """Here is a spinning cube:

```html
<!doctype html>
<html><head><style>body{margin:0;background:#111}</style></head><body>
<script type="module">
import * as THREE from 'three';
const r = new THREE.WebGLRenderer({antialias: true});
r.setSize(innerWidth, innerHeight); document.body.appendChild(r.domElement);
const s = new THREE.Scene();
const c = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.1, 100); c.position.z = 3;
const m = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshNormalMaterial()); s.add(m);
let probe = 'blocked'; try { probe = parent.document.title; } catch (e) {}
let store = 'blocked'; try { store = String(localStorage.length); } catch (e) {}
document.body.dataset.result = 'three r' + THREE.REVISION + ' parent=' + probe + ' storage=' + store;
r.setAnimationLoop(t => { m.rotation.x = m.rotation.y = t / 1000; r.render(s, c); });
</script>
</body></html>
```

Press Preview."""


CUBE = """<!doctype html>
<html><head><style>body{margin:0;background:#111}</style></head><body>
<script type="module">
import * as THREE from 'three';
const r = new THREE.WebGLRenderer(); r.setSize(innerWidth, innerHeight); document.body.appendChild(r.domElement);
const s = new THREE.Scene(), c = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.1, 100); c.position.z = 3;
const m = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial({color: 0x44aa88})); s.add(m);
document.body.dataset.result = 'cube r' + THREE.REVISION + ' color ' + m.material.color.getHexString();
r.setAnimationLoop(t => { m.rotation.y = t / 1000; r.render(s, c); });
</script>
</body></html>
"""
# tool-calling GLM, scripted: per user keyword, the calls of each step; then a final answer
PLANS = {
    "build a cube": [
        [("artifact_create", {"name": "cube.html", "content": CUBE})],
        [("artifact_edit", {"name": "cube.html", "old": "color: 0x44aa88", "new": "color: 0xff5533"})],
        [("artifact_edit", {"name": "cube.html", "old": "no such text", "new": "x"}), ("artifact_view", {"name": "cube.html"})],
        [("artifact_look", {"name": "cube.html"})],
    ],
    "broken page": [
        [("artifact_create", {"name": "broken.html", "content": "<!doctype html><body><h1>hi</h1><script>console.warn('careful');nope();</script>"})],
    ],
    "fetch": [
        [("web_fetch", {"url": "http://127.0.0.1:19181/v1/models"})],
        [("web_fetch", {"url": "https://example.com/", "grep": "domain"})],
    ],
}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._json({"data": [{"id": "glm-5.3-flash", "capabilities": {"input": ["text", "image", "video", "pdf"]}}]})
        if self.path == "/health":
            return self._json({"max_ctx": 262144, "slots": 5673, "pool_gib": 11.5, "resident_gib": 2.1})
        if self.path == "/metrics":
            return self._json({"engine": "I ctx=1 requests=3 hits=900 misses=100 slots=5673 reads=55",
                               "args": {"spec": 1, "pack": "glm2rl", "bits": 4, "spec_gate": 0.5},
                               "totals": {"gen_tps": 12.345}, "last": {"gpu_ms": 20, "tps": 12, "spec_acc": 0.61}})
        if self.path == "/chunked":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for part in (b"hello ", b"chunked ", b"world"):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
            self.wfile.write(b"0\r\n\r\n")
            return
        return self._json({"error": "nope"}, 404)

    def _sse(self, events, delay=0.02):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            time.sleep(0.15)  # "prefill"
            for e in events:
                self.wfile.write(e.encode())
                self.wfile.flush()
                time.sleep(delay)
        except (BrokenPipeError, ConnectionResetError):
            with open(LOG + ".aborts", "a") as f:
                f.write(self.path + "\n")

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0)
        req = json.loads(body or b"{}")
        with open(LOG, "a") as f:
            f.write(json.dumps({"path": self.path, "body": req, "auth": self.headers.get("Authorization"),
                                "xkey": self.headers.get("x-api-key")}, sort_keys=True) + "\n")
        if self.path.startswith("/v1/chat/completions"):
            if not req.get("stream"):
                return self._json({"id": "c1", "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                   "usage": {"prompt_tokens": 1200, "completion_tokens": 2, "ps5lm": PX}})
            if req.get("tools"):
                msgs = req["messages"]
                lu = max(i for i, m in enumerate(msgs) if m["role"] == "user")
                u = msgs[lu]["content"]
                u = u if isinstance(u, str) else " ".join(p.get("text", "") for p in u if isinstance(p, dict))
                done = sum(1 for m in msgs[lu:] if m["role"] == "assistant" and m.get("tool_calls"))
                plan = next((p for k, p in PLANS.items() if k in u), [])
                ev = ['data: {"choices":[{"delta":{"reasoning_content":"step %d "}}]}\n\n' % done]
                if done < len(plan):
                    for i, (name, args) in enumerate(plan[done]):
                        ev.append("data: %s\n\n" % json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": i, "id": f"call_{done}_{i}",
                                  "type": "function", "function": {"name": name, "arguments": ""}}]}}]}))
                        a = json.dumps(args)
                        for k in range(0, len(a), 50):   # argument chunks, as glm_server streams them
                            ev.append("data: %s\n\n" % json.dumps({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": i, "function": {"arguments": a[k:k + 50]}}]}}]}))
                    fin = "tool_calls"
                else:
                    ev.append('data: {"choices":[{"delta":{"content":"Done."}}]}\n\n')
                    fin = "stop"
                ev.append("data: %s\n\n" % json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
                                                        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "ps5lm": PX}}))
                ev.append("data: [DONE]\n\n")
                return self._sse(ev, 0.005)
            if req.get("bench"):  # overhead bench: N tokens back-to-back, then usage
                n = int(req["bench"])
                ev = ['data: {"choices":[{"delta":{"content":"tok "}}]}\n\n'] * n
                ev += ['data: {"choices":[],"usage":{"prompt_tokens":%d,"completion_tokens":%d,"ps5lm":%s}}\n\n'
                       % (len(body) // 4, n, json.dumps(PX)), "data: [DONE]\n\n"]
                return self._sse(ev, 0.0)
            last = req["messages"][-1].get("content") if req.get("messages") else ""
            last = last if isinstance(last, str) else json.dumps(last)
            if "slow essay" in last:   # 2026-11-20 UI test: prefill progress comments, then a slow answer to select text in
                ev = [": prefill %d/4096\n\n" % d for d in (1024, 2048, 3072)]
                ev += ['data: {"choices":[{"delta":{"reasoning_content":"thinking "}}]}\n\n'] * 10
                ev += ["data: %s\n\n" % json.dumps({"choices": [{"delta": {"content": "First paragraph stays put. " if i < 6 else ("\n\n" if i == 6 else "more words ")}}]}) for i in range(90)]
                ev += ['data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":4096,"completion_tokens":100,"ps5lm":%s}}\n\n' % json.dumps(PX), "data: [DONE]\n\n"]
                return self._sse(ev, 0.06)
            if "endless" in last:      # thinks until max_tokens: finish_reason length, no answer
                ev = ['data: {"choices":[{"delta":{"reasoning_content":"plan more "}}]}\n\n'] * 20
                ev += ['data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":40,"completion_tokens":32768,"ps5lm":%s}}\n\n' % json.dumps(PX), "data: [DONE]\n\n"]
                return self._sse(ev, 0.01)
            if "artifact" in json.dumps(req.get("messages")):
                ev = ['data: {"choices":[{"delta":{"reasoning_content":"plan "}}]}\n\n']
                ev += ["data: %s\n\n" % json.dumps({"choices": [{"delta": {"content": ART[i:i+40]}}]}) for i in range(0, len(ART), 40)]
                ev += ['data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":60,"ps5lm":%s}}\n\n' % json.dumps(PX), "data: [DONE]\n\n"]
                return self._sse(ev, 0.01)
            n = int(req.get("max_tokens") or 20)
            if n > 4096:   # the chat page now always sends its output limit (131,072): answer briefly
                n = 20
            ev = ['data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n\n'] * 3
            ev += ['data: {"choices":[{"delta":{"content":"tok "}}]}\n\n'] * n
            ev += ['data: {"choices":[],"usage":{"prompt_tokens":1200,"completion_tokens":%d,"completion_tokens_details":'
                   '{"reasoning_tokens":3},"ps5lm":%s}}\n\n' % (n + 3, json.dumps(PX)), "data: [DONE]\n\n"]
            return self._sse(ev, 0.05 if n > 100 else 0.02)
        if self.path.startswith("/v1/messages"):
            ev = ['event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":900,"output_tokens":1}}}\n\n']
            ev += ['event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"x"}}\n\n'] * 15
            ev += ['event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":30,'
                   '"cache_read_input_tokens":900,"output_tokens":15,"ps5lm":%s}}\n\n' % json.dumps(PX), 'event: message_stop\ndata: {"type":"message_stop"}\n\n']
            return self._sse(ev)
        return self._json({"error": "nope"}, 404)


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
