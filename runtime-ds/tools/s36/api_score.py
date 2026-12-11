"""S36: DeepSeek's own API as the quality reference (S18 instrument: top-1, KL20, NLL) for the PS5 engine.

  gen:   python api_score.py gen   --encoding DIR --tokenizer tokenizer.json --out set.jsonl [--max-tokens 256]
         DEEPSEEK_API_KEY in the environment (never stored). Thinking off (chat mode), temperature 1.0 (the model's own
         sampling distribution), logprobs top-20 per generated token. Each record: prompt ids (official encoding.py,
         checked against the API's prompt_tokens), generated ids, the reference top-20 (ids, logprobs) per position.
  ids:   python api_score.py ids   set.jsonl > seqs.txt      one comma-separated sequence per line, for ds_decode
  score: python api_score.py score set.jsonl ps5_dump.f16     ds_decode --ids-file dump (all positions of all lines)

KL20 = sum over the reference's top-20 of p_ref * (log p_ref - log p_eng), p_ref renormalised on its top-20, p_eng the
engine's full softmax (runtime/tools/s18/score_report.py definition). Scored positions: the generated tokens.
"""
import json, os, sys, urllib.request

import numpy as np

PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "What is the derivative of x^3 * ln(x)? Show the steps briefly.",
    "Summarize the causes of the French Revolution in one short paragraph.",
    "Translate into French: 'The meeting has been moved to Thursday afternoon because the room was double-booked.'",
    "A train leaves at 14:35 and arrives at 18:10. How long is the trip? Answer in hours and minutes.",
    "Write a SQL query that returns the top 5 customers by total order value from tables customers(id, name) and orders(id, customer_id, amount).",
    "Give three practical tips for improving sleep quality.",
    "Explain what a hash map is to a beginner programmer.",
    "Write a haiku about autumn rain.",
    "What are the main differences between TCP and UDP?",
    "Fix the bug: def avg(xs): return sum(xs) / len(xs) - it crashes on an empty list. Provide the corrected code.",
    "Explain the difference between weather and climate in plain language.",
    "List the planets of the solar system in order from the Sun, with one fact each.",
    "Write a short, polite email declining a meeting invitation due to a schedule conflict.",
    "In Rust, explain ownership and borrowing in a few sentences with a tiny example.",
]


def byte_table(tok):
    """token id -> raw bytes (byte-level BPE: GPT-2 bytes_to_unicode inverse)"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    inv = {chr(c): b for b, c in zip(bs, cs)}
    out = {}
    for i in range(tok.get_vocab_size(with_added_tokens=True)):
        s = tok.id_to_token(i)
        if s is None:
            continue
        try:
            out[bytes(inv[ch] for ch in s)] = i
        except KeyError:
            out[s.encode("utf-8")] = i   # special / added tokens
    return out


def gen(a):
    from tokenizers import Tokenizer
    sys.path.insert(0, a["--encoding"])
    import encoding as E
    tok = Tokenizer.from_file(a["--tokenizer"])
    b2i = byte_table(tok)
    # the API spells EOS with doubled bars; map its bytes to the tokenizer's EOS id
    b2i["<｜｜end▁of▁sentence｜｜>".encode("utf-8")] = tok.token_to_id("<｜end▁of▁sentence｜>")
    key = os.environ["DEEPSEEK_API_KEY"]
    maxt = int(a.get("--max-tokens", 256))
    tot_in = tot_out = 0
    with open(a["--out"], "w", encoding="utf-8") as f:
        for q in PROMPTS[:int(a.get("--n", len(PROMPTS)))]:
            msgs = [{"role": "user", "content": q}]
            pids = tok.encode(E.encode_messages(msgs, thinking_mode="chat"), add_special_tokens=False).ids
            body = {"model": "deepseek-flash", "messages": msgs, "max_tokens": maxt, "temperature": 1.0,
                    "logprobs": True, "top_logprobs": 20, "thinking": {"type": "disabled"}}
            req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            raw = urllib.request.urlopen(req, timeout=300).read()
            with open(a["--out"] + f".raw{PROMPTS.index(q)}.json", "wb") as rf:   # keep every paid response
                rf.write(raw)
            d = json.loads(raw)
            u = d["usage"]
            tot_in += u["prompt_tokens"]; tot_out += u["completion_tokens"]
            if u["prompt_tokens"] != len(pids):
                print(f"WARN prompt tokens api {u['prompt_tokens']} vs ours {len(pids)}: {q[:40]}", flush=True)
            gids, top, ok, bad = [], [], True, set()
            for t in d["choices"][0]["logprobs"]["content"]:
                tid = b2i.get(bytes(t["bytes"] or []))
                if tid is None:
                    ok = False
                    bad.add(repr(t["token"]))
                    break
                tt = []
                for x in t["top_logprobs"]:
                    i = b2i.get(bytes(x["bytes"] or []))
                    if i is None:
                        bad.add(repr(x["token"]))
                    else:
                        tt.append((i, x["logprob"]))
                gids.append(tid); top.append(tt)
            if bad:
                print("  unmapped:", sorted(bad)[:8], flush=True)
            f.write(json.dumps({"prompt": q, "pids": pids, "gids": gids, "top": top, "ok": ok,
                                "finish": d["choices"][0]["finish_reason"]}) + "\n")
            print(f"{len(gids):4d} tok  ok={ok}  {q[:50]}", flush=True)
    print(f"usage: {tot_in} prompt + {tot_out} completion tokens", flush=True)


def ids(path):
    for ln in open(path, encoding="utf-8"):
        r = json.loads(ln)
        if r["ok"]:
            print(",".join(map(str, r["pids"] + r["gids"])))


def score(path, dump):
    V = 129280
    eng = np.memmap(dump, dtype=np.float16, mode="r")
    off, rows = 0, []
    agree = n = 0
    kls, nlls, rnlls = [], [], []
    for ln in open(path, encoding="utf-8"):
        r = json.loads(ln)
        if not r["ok"]:
            continue
        P, G = len(r["pids"]), len(r["gids"])
        S = P + G
        lg = np.asarray(eng[off * V:(off + S) * V], dtype=np.float64).reshape(S, V)
        off += S
        for j in range(G):
            x = lg[P - 1 + j]                       # engine prediction for generated token j
            x = x - x.max(); ls = x - np.log(np.exp(x).sum())
            ids_ = [i for i, _ in r["top"][j]]; lp = np.array([v for _, v in r["top"][j]])
            pr = np.exp(lp - lp.max()); pr /= pr.sum()
            kls.append(float((pr * (np.log(pr) - ls[ids_])).sum()))
            agree += int(int(np.argmax(x)) == ids_[int(np.argmax(lp))])
            nlls.append(-ls[r["gids"][j]])
            rnlls.append(-dict(r["top"][j]).get(r["gids"][j], np.nan))
            n += 1
    kls = np.array(kls)
    print(f"positions {n}: top-1 {agree / n:.4f}  KL20 mean {kls.mean():.4f} median {np.median(kls):.4f} p95 "
          f"{np.percentile(kls, 95):.4f}  ppl engine {np.exp(np.mean(nlls)):.3f}  ppl api {np.exp(np.nanmean(rnlls)):.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        a = dict(zip(sys.argv[2::2], sys.argv[3::2]))
        gen(a)
    elif cmd == "ids":
        ids(sys.argv[2])
    else:
        score(sys.argv[2], sys.argv[3])
