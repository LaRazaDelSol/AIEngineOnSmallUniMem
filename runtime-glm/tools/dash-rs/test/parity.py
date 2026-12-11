"""Parity: glm_dash.py vs glm_dash_rs, each in front of its own mock glm_server, same seeded dash.jsonl, same requests.
Usage: python3 parity.py <glm_dash.py> <glm_dash_rs binary> <console dash.jsonl>"""
import gzip, http.client, json, os, shutil, signal, socket, subprocess, sys, tempfile, threading, time

PY, RS, SEED = sys.argv[1:4]
HERE = os.path.dirname(os.path.abspath(__file__))
W = tempfile.mkdtemp(prefix="parity-")
fails = []


def check(cond, what):
    print(("PASS " if cond else "FAIL ") + what)
    if not cond:
        fails.append(what)


procs = []
def start(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(os.path.join(W, "err.%d" % len(procs)), "w"))
    procs.append(p)
    return p

for name in ("py", "rs"):
    shutil.copy(SEED, os.path.join(W, f"{name}.jsonl"))
start([sys.executable, os.path.join(HERE, "mock_up.py"), "19081", os.path.join(W, "recv_py.jsonl")])
start([sys.executable, os.path.join(HERE, "mock_up.py"), "19082", os.path.join(W, "recv_rs.jsonl")])
time.sleep(0.5)
common = ["--listen-host", "127.0.0.1", "--sample", "0.5", "--model", HERE, "--mtp", "2"]
pp = start([sys.executable, PY, "--listen-port", "19080", "--upstream", "http://127.0.0.1:19081", "--log", os.path.join(W, "py.jsonl")] + common)
rp = start([RS, "--listen-port", "19090", "--upstream", "http://127.0.0.1:19082", "--log", os.path.join(W, "rs.jsonl")] + common)
PORTS = {"py": 19080, "rs": 19090}


def req(port, method, path, body=None, headers=None, timeout=60):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    b = json.dumps(body).encode() if body is not None else None
    h = {"Content-Type": "application/json"} if b else {}
    h.update(headers or {})
    c.request(method, path, body=b, headers=h)
    r = c.getresponse()
    data = r.read()
    return r.status, dict((k.lower(), v) for k, v in r.getheaders()), data


for _ in range(100):
    try:
        req(19080, "GET", "/api/stats"); req(19090, "GET", "/api/stats"); break
    except OSError:
        time.sleep(0.1)
time.sleep(2.0)

# 1. the page: Rust serves glm_dash.py's PAGE with only the artifact script added
_, hp, gp = req(19080, "GET", "/", headers={"Accept-Encoding": "gzip"})
_, hr, gr = req(19090, "GET", "/", headers={"Accept-Encoding": "gzip"})
pp_page, rp_page = gzip.decompress(gp), gzip.decompress(gr)
check(rp_page == pp_page, f"page identical to glm_dash.py's ({len(pp_page)} B, gz {len(gr)} B)")
s, h, _ = req(19090, "GET", "/", headers={"If-None-Match": hr.get("etag", "")})
check(s == 304, "page ETag -> 304")
_, _, lp = req(19080, "GET", "/licenses"); _, _, lr = req(19090, "GET", "/licenses")
check(lp == lr, "/licenses identical")

# 2-6. identical requests, compare what the client got
cases = [
    ("stream chat, effort medium, auth", "POST", "/v1/chat/completions",
     {"model": "m", "stream": True, "max_tokens": 20, "reasoning_effort": "medium", "messages": [{"role": "user", "content": "hi"}]},
     {"Authorization": "Bearer abc"}),
    ("non-stream chat, effort none", "POST", "/v1/chat/completions",
     {"model": "m", "reasoning_effort": "none", "messages": [{"role": "user", "content": "hi"}]}, {}),
    ("anthropic messages stream, x-api-key", "POST", "/v1/messages",
     {"model": "m", "stream": True, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
     {"x-api-key": "k", "anthropic-version": "2023-06-01"}),
    ("chunked GET passthrough", "GET", "/chunked", None, {}),
    ("models passthrough", "GET", "/v1/models", None, {}),
    ("upstream 404", "POST", "/v1/embeddings", {"input": "x"}, {}),
]
for what, m, p, b, h in cases:
    out = {}
    for name, port in PORTS.items():
        out[name] = req(port, m, p, b, h)
    (sp, hp, bp), (sr, hr, br) = out["py"], out["rs"]
    check(sp == sr and bp == br and hp.get("content-type") == hr.get("content-type"),
          f"{what}: status {sp}/{sr}, body {len(bp)}/{len(br)} B identical={bp == br}")

# 7. live state while generating, then a client abort
def abort_run(port, res):
    s = socket.create_connection(("127.0.0.1", port))
    b = json.dumps({"model": "m", "stream": True, "max_tokens": 400, "messages": [{"role": "user", "content": "long"}]}).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
    time.sleep(2.0)
    res[port] = json.loads(req(port, "GET", "/api/stats")[2])["live"]
    s.close()

res = {}
ts = [threading.Thread(target=abort_run, args=(p, res)) for p in PORTS.values()]
[t.start() for t in ts]; [t.join() for t in ts]
lp, lr = res[19080], res[19090]
check(lp["state"] == lr["state"] == "generating" and abs(lp["generated"] - lr["generated"]) <= 3 and lp["max_tokens"] == lr["max_tokens"],
      f"live while generating: py {lp}  rs {lr}")
time.sleep(2.0)

# upstream saw the same requests (effort normalized, stream_options added, auth headers forwarded)
recv = {n: [json.loads(l) for l in open(os.path.join(W, f"recv_{n}.jsonl"))] for n in ("py", "rs")}
check(recv["py"] == recv["rs"], f"upstream received identical bodies + auth headers ({len(recv['py'])} POSTs)")
ab = {n: open(os.path.join(W, f"recv_{n}.jsonl.aborts")).read() if os.path.exists(os.path.join(W, f"recv_{n}.jsonl.aborts")) else "" for n in ("py", "rs")}
check(ab["py"] == ab["rs"] and ab["rs"], f"client abort reached the upstream (py {ab['py'].strip()!r}, rs {ab['rs'].strip()!r})")

# new dash.jsonl records (timing fields excluded; numbers compared as floats)
TIMING = {"ts", "ttft", "gen_time", "total", "gen_tps", "e2e_tps", "prefill_tps"}
def norm(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, list):
        return [norm(v) for v in x]
    return {k: norm(v) for k, v in x.items()}
seed_n = sum(1 for _ in open(SEED))
new = {n: [json.loads(l) for l in open(os.path.join(W, f"{n}.jsonl"))][seed_n:] for n in ("py", "rs")}
strip = lambda r: norm({k: v for k, v in r.items() if k not in TIMING})
check(len(new["py"]) == len(new["rs"]) == 4 and [strip(r) for r in new["py"]] == [strip(r) for r in new["rs"]],
      f"dash.jsonl records: {len(new['py'])}/{len(new['rs'])} appended, equal")
if [strip(r) for r in new["py"]] != [strip(r) for r in new["rs"]]:
    for a, b in zip(new["py"], new["rs"]):
        print("   py", strip(a)); print("   rs", strip(b))
for a, b in zip(new["py"], new["rs"]):
    check(set(a) == set(b), f"record keys equal ({a.get('path')}): {sorted(set(a) ^ set(b))}")
ab_ = [(a, b) for a, b in zip(new["py"], new["rs"]) if a.get("aborted")]
check(ab_ and all(a.get("prefill_tps") is None and b.get("prefill_tps") is None for a, b in ab_),
      "aborted request (no final usage): no prefill rate in either")

# /api/stats: same shape everywhere; same values where timing / machine noise can't enter
sp_, sr_ = (json.loads(req(p, "GET", "/api/stats")[2]) for p in (19080, 19090))
def shape(x, path=""):
    if isinstance(x, dict):
        return {k: shape(v, path + "." + k) for k, v in x.items()}
    if isinstance(x, list):
        return "list"
    return "val"
def diff_keys(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b:
                out.append(f"{path}.{k} only in {'py' if k in a else 'rs'}")
            else:
                out += diff_keys(a[k], b[k], f"{path}.{k}")
    return out
dk = [d for d in diff_keys(shape(sp_), shape(sr_)) if not d.startswith((".hw.", ".static."))]
check(not dk, f"/api/stats shape identical {dk}")
check(set(sp_["hw"]) == set(sr_["hw"]), f"hw keys {sorted(set(sp_['hw']) ^ set(sr_['hw']))}")
check(set(sp_["static"]) == set(sr_["static"]), f"static keys {sorted(set(sp_['static']) ^ set(sr_['static']))}")
for k in ("upstream", "engine"):
    check(norm(sp_[k]) == norm(sr_[k]), f"{k} equal: py {sp_[k]}  rs {sr_[k]}")
tp, tr = sp_["totals"], sr_["totals"]
for k in ("requests", "read", "reused", "reused_pct", "output", "since"):
    check(norm(tp[k]) == norm(tr[k]), f"totals.{k}: {tp[k]} / {tr[k]}")
check([strip(r) for r in sp_["requests"]] == [strip(r) for r in sr_["requests"]], "requests[] (newest 50) equal")
for k in ("hit_pct", "accept_pct", "reuse_pct"):
    check(norm(sp_["per_request"][k]) == norm(sr_["per_request"][k]), f"per_request.{k} equal")
sp_s, sr_s = sp_["static"], sr_["static"]
for k in ("gpu_name", "cus", "kernel", "ai_mode", "cpu_name", "model_file", "model_bytes", "mtp", "cpu_count"):
    check(sp_s.get(k) == sr_s.get(k), f"static.{k}: {sp_s.get(k)!r} / {sr_s.get(k)!r}")
time.sleep(11)  # both samplers sleep 10 s until a browser has polled
sp_, sr_ = (json.loads(req(p, "GET", "/api/stats")[2]) for p in (19080, 19090))
hl = lambda d: {k: len(v) for k, v in d["history"].items()}
check(set(sp_["history"]) == set(sr_["history"]) and all(abs(hl(sp_)[k] - hl(sr_)[k]) <= 2 and hl(sr_)[k] > 0 for k in hl(sr_)), f"history series sampled py {hl(sp_)} rs {hl(sr_)}")
check(sr_["hw"].get("mem_total") == sp_["hw"].get("mem_total"), f"hw.mem_total {sp_['hw'].get('mem_total')} / {sr_['hw'].get('mem_total')}")

for k in ("engine", "upstream"):
    check(norm(sp_[k]) == norm(sr_[k]) and sr_[k], f"{k} after sampling equal: py {sp_[k]}  rs {sr_[k]}")
check(abs((sp_["hw"].get("power_w") or 0) - (sr_["hw"].get("power_w") or 0)) < 15 and sr_["hw"].get("power_w"), f"power estimate py {sp_['hw'].get('power_w')} rs {sr_['hw'].get('power_w')}")
# history load from a real console log: Python shows the newest 500 too
seed = [json.loads(l) for l in open(SEED)][-500:]
check(norm([strip(r) for r in sr_["requests"]][4:]) == norm([strip(r) for r in reversed(seed)][:46]), "loaded history = newest seed records")

def mem(p):
    d = {}
    for l in open(f"/proc/{p.pid}/status"):
        k, v = l.split(":", 1)
        d[k] = v.strip()
    return d["VmRSS"], d["VmHWM"]
print("MEM py RSS %s (peak %s) | rs RSS %s (peak %s)" % (mem(pp) + mem(rp)))
for p in procs:
    p.send_signal(signal.SIGTERM)
print("RESULT", "PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
