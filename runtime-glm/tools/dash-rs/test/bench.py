"""Proxy overhead: direct to the mock vs through glm_dash.py vs through glm_dash_rs (all on one machine, WSL).
Per request: time to first token byte, total, worst gap between tokens; per dash: CPU seconds used, RSS after.
Usage: python3 -I bench.py <glm_dash.py> <glm_dash_rs> ; ports 19281 (mock), 19280 (py), 19290 (rs)."""
import json, os, socket, statistics as st, subprocess, sys, tempfile, time

PY, RS = sys.argv[1:3]
HERE = os.path.dirname(os.path.abspath(__file__))
W = tempfile.mkdtemp(prefix="bench-")
procs = [subprocess.Popen([sys.executable, os.path.join(HERE, "mock_up.py"), "19281", os.path.join(W, "recv.jsonl")])]
time.sleep(0.5)
common = ["--listen-host", "127.0.0.1", "--upstream", "http://127.0.0.1:19281", "--sample", "2"]
py = subprocess.Popen([sys.executable, PY, "--listen-port", "19280", "--log", os.path.join(W, "py.jsonl")] + common, stderr=subprocess.DEVNULL)
rs = subprocess.Popen([RS, "--listen-port", "19290", "--log", os.path.join(W, "rs.jsonl")] + common, stdout=subprocess.DEVNULL)
procs += [py, rs]
time.sleep(1.5)
TCK = os.sysconf("SC_CLK_TCK")


def cpu(p):
    f = open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / TCK


def rss(p):
    return next(l.split()[1] for l in open(f"/proc/{p.pid}/status") if l.startswith("VmRSS")) + " kB"


def one(port, ntok, prompt_bytes):
    body = json.dumps({"model": "m", "stream": True, "bench": ntok, "reasoning_effort": "low",
                       "messages": [{"role": "user", "content": "x" * prompt_bytes}]}).encode()
    t0 = time.perf_counter()
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nConnection: close\r\n"
              b"Content-Length: %d\r\n\r\n" % len(body) + body)
    first, last, gap, buf = None, None, 0.0, b""
    while True:
        d = s.recv(65536)
        if not d:
            break
        now = time.perf_counter()
        if first is None and b"data:" in d:
            first = now
        elif first is not None:
            gap = max(gap, now - last)
        last = now
    s.close()
    return (first - t0) * 1000, (last - t0) * 1000, gap * 1000


targets = {"direct": (19281, None), "py": (19280, py), "rs": (19290, rs)}
for ntok, pb, reps in ((2000, 2000, 5), (200, 1_000_000, 5)):
    print(f"--- {ntok} tokens back-to-back, {pb // 1000} KB prompt, {reps} runs (medians)")
    for name, (port, p) in targets.items():
        c0 = cpu(p) if p else 0
        r = [one(port, ntok, pb) for _ in range(reps)]
        c1 = cpu(p) if p else 0
        ttfb, tot, gap = (st.median(x[i] for x in r) for i in range(3))
        extra = f" | dash CPU {1000 * (c1 - c0) / reps:6.1f} ms/request, RSS {rss(p)}" if p else ""
        print(f"{name:7s} first token {ttfb:7.1f} ms  total {tot:7.1f} ms  worst gap {gap:5.1f} ms{extra}")
for p in procs:
    p.terminate()
