"""Offline tests of glm_server's HTTP layer (Anthropic /v1/messages + count_tokens, OpenAI chat, media) against a fake
engine that speaks the glm_flash --serve protocol. Runs on the PC; needs tokenizer.json + the templates in --model.
  python test_glm_server.py --model <dir with tokenizer.json, chat_template.jinja, zai/chat_template.jinja>
"""
import argparse
import base64
import io
import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glm_server as S  # noqa: E402
import glm_media  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

FAILS = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


class FakeEngine:
    """generate() yields the token ids of `reply` (then a stop id); records every request"""

    def __init__(self, vision):
        self.info = {"max_ctx": "262144", "vision": "1" if vision else "0"}
        self.lock = threading.Lock()
        self.last, self.last_info = {}, ""
        self.totals = {"requests": 0, "prompt_tokens": 0, "reused_tokens": 0, "gen_tokens": 0, "gen_s": 0.0, "prefill_s": 0.0}
        self.args = {}
        self.reply = "thinking...</think>Hello there."
        self.replies = []   # one reply per generate() call when set (a forced end of thinking makes a second call)
        self.reused = 0
        self.gens, self.cmds = [], []

    def generate(self, ids, max_new, sp, snaps, cancelled, on_progress=None):
        self.gens.append(list(ids))
        reply = self.replies.pop(0) if self.replies else self.reply
        out = S.State.tok.encode(reply, add_special_tokens=False).ids + [S.STOP_IDS[1]]
        n = 0
        for t in out[:max_new]:
            n += 1
            yield t
            if cancelled():
                break
        self.last = {"prompt": str(len(ids)), "reused": str(self.reused), "gen": str(n), "gen_s": "0.1", "prefill_s": "0.1",
                     "reason": "stop"}

    def command(self, line):
        self.cmds.append(line)
        if line.startswith("V "):
            return "VOK rows=1"
        return "I ctx=0"

    def command_nowait(self, line):
        return "I ctx=0"


def post(port, path, body, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def sse(text):
    ev = []
    for chunk in text.split("\n\n"):
        name, data = None, None
        for line in chunk.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
        if data is not None:
            ev.append((name, json.loads(data) if data.startswith("{") else data))
    return ev


def png_bytes(w=300, h=200, color=(200, 30, 30)):
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, "PNG")
    return b.getvalue()


def gif_bytes(n=5):
    from PIL import Image
    fr = [Image.new("RGB", (120, 90), (40 * i, 100, 200)) for i in range(n)]
    b = io.BytesIO()
    fr[0].save(b, "GIF", save_all=True, append_images=fr[1:], duration=250, loop=0)
    return b.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    S.State.tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    S.State.im_start = S.State.tok.token_to_id(S.IM_START)
    S.State.enc = S.EncCache()
    S.State.tmpl = S.make_template(a.model)
    S.State.thinking_default = True
    S.State.vis_dir = tempfile.mkdtemp()
    eng = FakeEngine(True)
    S.State.engine = eng
    S.State.vision = True
    srv = S.ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    tok = S.State.tok

    print("1. basic /v1/messages")
    st, r = post(port, "/v1/messages", {"model": "a reviewer-x", "max_tokens": 100, "messages": [{"role": "user", "content": "Hi"}]})
    j = json.loads(r)
    check(st == 200 and j["type"] == "message" and j["role"] == "assistant", "200 message")
    check([b["type"] for b in j["content"]] == ["thinking", "text"], f"blocks thinking+text: {[b['type'] for b in j['content']]}")
    check(j["content"][1]["text"] == "Hello there.", f"text {j['content'][1].get('text')!r}")
    check(j["stop_reason"] == "end_turn" and "stop_sequence" in j and j["stop_sequence"] is None, "end_turn + stop_sequence null")
    check(set(j["usage"]) >= {"input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"}, "usage fields")
    check(j["model"] == "a reviewer-x", "model echoed")
    p = tok.decode(eng.gens[-1], skip_special_tokens=False)
    check(p.endswith("<|user|>Hi<|assistant|><think>"), f"prompt tail {p[-60:]!r}")

    print("2. streaming events")
    st, r = post(port, "/v1/messages", {"max_tokens": 100, "stream": True, "messages": [{"role": "user", "content": "Hi"}]})
    ev = sse(r)
    names = [e[0] for e in ev]
    check(names[0] == "message_start" and names[-1] == "message_stop" and names[-2] == "message_delta", f"framing {names[:2]}..{names[-2:]}")
    starts = [e[1] for e in ev if e[0] == "content_block_start"]
    stops = [e[1]["index"] for e in ev if e[0] == "content_block_stop"]
    check([s["content_block"]["type"] for s in starts] == ["thinking", "text"], "stream blocks thinking, text")
    check(stops == [s["index"] for s in starts] == [0, 1], f"indices {stops}")
    deltas = [e[1]["delta"] for e in ev if e[0] == "content_block_delta"]
    check(any(d["type"] == "signature_delta" for d in deltas), "signature_delta")
    txt = "".join(d.get("text", "") for d in deltas if d["type"] == "text_delta")
    check(txt == "Hello there.", f"streamed text {txt!r}")
    md = [e[1] for e in ev if e[0] == "message_delta"][0]
    check(md["delta"]["stop_reason"] == "end_turn" and "output_tokens" in md["usage"], "message_delta stop_reason + usage")

    print("3. tool use (non-stream + stream)")
    eng.reply = "plan</think>Let me check.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"
    tools = [{"name": "get_weather", "description": "w", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}]
    st, r = post(port, "/v1/messages", {"max_tokens": 200, "tools": tools, "messages": [{"role": "user", "content": "weather?"}]})
    j = json.loads(r)
    tu = [b for b in j["content"] if b["type"] == "tool_use"]
    check(j["stop_reason"] == "tool_use" and tu and tu[0]["input"] == {"city": "Paris", "days": 3}, f"tool_use {tu}")
    check(tu and tu[0]["id"].startswith("toolu_"), "toolu_ id")
    st, r = post(port, "/v1/messages", {"max_tokens": 200, "stream": True, "tools": tools, "messages": [{"role": "user", "content": "weather?"}]})
    ev = sse(r)
    tstart = [e[1] for e in ev if e[0] == "content_block_start" and e[1]["content_block"]["type"] == "tool_use"]
    pj = "".join(e[1]["delta"].get("partial_json", "") for e in ev if e[0] == "content_block_delta" and e[1]["delta"]["type"] == "input_json_delta")
    check(tstart and json.loads(pj) == {"city": "Paris", "days": 3}, "stream tool_use + input_json_delta")
    idx = [e[1]["index"] for e in ev if e[0] == "content_block_start"]
    check(idx == sorted(set(idx)) and idx[0] == 0, f"stream block indices unique/increasing {idx}")

    print("4. tool_result round trip (ids, is_error, images inside)")
    eng.reply = "ok</think>Done."
    tid = tu[0]["id"]
    body = {"max_tokens": 100, "tools": tools, "messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "plan", "signature": "x"}, {"type": "text", "text": "Let me check."},
                                          {"type": "tool_use", "id": tid, "name": "get_weather", "input": {"city": "Paris", "days": 3}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "is_error": True, "content": [{"type": "text", "text": "timeout"}]},
                                     {"type": "text", "text": "try again"}]}]}
    st, r = post(port, "/v1/messages", body)
    p = tok.decode(eng.gens[-1], skip_special_tokens=False)
    check(st == 200 and "<|observation|><tool_response>Error: timeout</tool_response>" in p, "tool_result rendered with Error:")
    check("<|user|>try again<|assistant|><think>" in p, "text after tool_result is a user turn")
    check("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>" in p, "previous tool call rendered")

    print("5. count_tokens")
    st, r = post(port, "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "Hi"}]})
    check(st == 200 and json.loads(r)["input_tokens"] == len(tok.encode("[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Hi<|assistant|><think>", add_special_tokens=False).ids),
          f"count_tokens {r}")

    print("6. image (vision engine)")
    img = base64.b64encode(png_bytes()).decode()
    n_before = len(eng.cmds)
    st, r = post(port, "/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}}, {"type": "text", "text": "What is this?"}]}]})
    check(st == 200, f"200 ({r[:120]})")
    ids = eng.gens[-1]
    v = [t for t in ids if t >= glm_media.VBASE]
    g = glm_media.image_group(base64.b64decode(img))
    check(len(v) == g.runs[0] and len(set(v)) == len(v), f"{len(v)} distinct virtual ids for {g.runs[0]} image tokens (grid {g.grids})")
    vc = [c for c in eng.cmds[n_before:] if c.startswith("V ")]
    check(len(vc) == 1 and f"rows={g.runs[0]}" in vc[0], f"V command {vc}")
    i0 = ids.index(v[0])
    check(ids[i0 - 1] == tok.token_to_id("<|begin_of_image|>") and ids[i0 + len(v)] == tok.token_to_id("<|end_of_image|>"), "image framed by begin/end")
    # a different image -> different virtual ids; the same image -> the same ids (prefix cache safe)
    img2 = base64.b64encode(png_bytes(color=(10, 200, 10))).decode()
    post(port, "/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img2}}, {"type": "text", "text": "What is this?"}]}]})
    v2 = [t for t in eng.gens[-1] if t >= glm_media.VBASE]
    check(len(v2) == len(v) and not set(v2) & set(v), "different image -> disjoint virtual ids")
    post(port, "/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}}, {"type": "text", "text": "What is this?"}]}]})
    check([t for t in eng.gens[-1] if t >= glm_media.VBASE] == v, "same image -> same virtual ids")
    st, r = post(port, "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}}, {"type": "text", "text": "What is this?"}]}]})
    check(json.loads(r)["input_tokens"] == len(ids), "count_tokens counts image tokens")

    print("7. OpenAI image_url + animated GIF as video")
    st, r = post(port, "/v1/chat/completions", {"max_tokens": 50, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "describe"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}]}]})
    check(st == 200 and len([t for t in eng.gens[-1] if t >= glm_media.VBASE]) == len(v), "OpenAI image_url")
    gif = base64.b64encode(gif_bytes()).decode()
    st, r = post(port, "/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/gif", "data": gif}}, {"type": "text", "text": "what happens?"}]}]})
    p = tok.decode([t for t in eng.gens[-1] if t < glm_media.VBASE], skip_special_tokens=False)
    check(st == 200 and "<|begin_of_video|>" in p and "seconds" in p and "<|end_of_video|>" in p, f"GIF -> video frames ({r[:100]})")

    print("8. documents")
    st, r = post(port, "/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": [
        {"type": "document", "title": "notes", "source": {"type": "text", "media_type": "text/plain", "data": "alpha beta"}},
        {"type": "text", "text": "summarize"}]}]})
    p = tok.decode(eng.gens[-1], skip_special_tokens=False)
    check(st == 200 and '<document title="notes">\nalpha beta\n</document>summarize' in p, "text document")

    print("9. assistant prefill")
    eng.reply = '"a": 1}'
    st, r = post(port, "/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": "json"}, {"role": "assistant", "content": "{"}]})
    j = json.loads(r)
    p = tok.decode(eng.gens[-1], skip_special_tokens=False)
    check(p.endswith("<|assistant|><think></think>{"), f"prefill prompt tail {p[-40:]!r}")
    check(j["content"] and j["content"][0]["type"] == "text" and j["content"][0]["text"] == '"a": 1}', f"prefill continuation {j['content']}")

    print("10. stop_sequences")
    eng.reply = "x</think>one two STOP three"
    st, r = post(port, "/v1/messages", {"max_tokens": 50, "stop_sequences": ["STOP"], "messages": [{"role": "user", "content": "go"}]})
    j = json.loads(r)
    check(j["stop_reason"] == "stop_sequence" and j["stop_sequence"] == "STOP" and j["content"][-1]["text"] == "one two", f"stop_sequence {j['stop_reason']} {j['content']}")

    print("11. tool_choice")
    eng.reply = "x</think>ok"
    post(port, "/v1/messages", {"max_tokens": 50, "tools": tools, "tool_choice": {"type": "tool", "name": "get_weather"},
                                "messages": [{"role": "user", "content": "go"}]})
    p = tok.decode(eng.gens[-1], skip_special_tokens=False)
    check("must call the tool `get_weather`" in p, "tool_choice tool -> instruction")
    post(port, "/v1/messages", {"max_tokens": 50, "tools": tools, "tool_choice": {"type": "none"}, "messages": [{"role": "user", "content": "go"}]})
    p = tok.decode(eng.gens[-1], skip_special_tokens=False)
    check("get_weather" not in p, "tool_choice none -> no tools")

    print("12. errors")
    st, r = post(port, "/v1/messages", None, raw=b"{bad")
    check(st == 400 and json.loads(r)["type"] == "error", f"bad json -> anthropic error {r}")
    st, r = post(port, "/v1/messages", {"max_tokens": 10, "messages": []})
    check(st == 400 and json.loads(r)["error"]["type"] == "invalid_request_error", "empty messages -> 400")
    st, r = post(port, "/v1/nope", {})
    check(st == 404, "unknown route 404")
    st, r = post(port, "/v1/messages", {"max_tokens": 10, "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]})
    check(st == 400 and "audio" in json.loads(r)["error"]["message"], "audio -> clear 400")
    S.State.vision = False
    st, r = post(port, "/v1/messages", {"max_tokens": 10, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}}]}]})
    check(st == 400 and "vision" in json.loads(r)["error"]["message"], "image without vision engine -> clear 400")
    S.State.vision = True

    print("13. models")
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as rr:
        j = json.loads(rr.read())
    check(j["data"][0]["type"] == "model" and "display_name" in j["data"][0] and j["has_more"] is False, "Anthropic model list fields")

    print("14. follow-up turn splices the engine's own tokens (text + image conversations)")
    eng.reply = "r1</think>First."
    m1 = [{"role": "user", "content": "hello"}]
    post(port, "/v1/messages", {"max_tokens": 50, "messages": m1})
    g1 = eng.gens[-1]
    eng.reply = "r2</think>Second."
    st, r = post(port, "/v1/messages", {"max_tokens": 50, "messages": m1 + [{"role": "assistant", "content": [{"type": "thinking", "thinking": "r1", "signature": "s"}, {"type": "text", "text": "First."}]},
                                                                              {"role": "user", "content": "more"}]})
    g2 = eng.gens[-1]
    own = tok.encode("r1</think>First.", add_special_tokens=False).ids
    check(g2[:len(g1)] == g1 and g2[len(g1):len(g1) + len(own)] == own, "follow-up = previous prompt + engine tokens")

    print("15. effort mapping (pi-ai budget mode + adaptive effort)")
    S.State.budgets = {"low": 1024, "high": 4096, "max": None}
    for b, eff in ((1024, "low"), (2048, "low"), (4096, "high"), (8192, "high"), (16384, "max"), (32000, "max")):
        kw, bud = S.thinking_options({"thinking": {"type": "enabled", "budget_tokens": b}}, True)
        check(kw.get("reasoning_effort") == eff and bud == b, f"budget_tokens {b} -> {kw.get('reasoning_effort')} / {bud} (want {eff})")
    for e, eff, bud_want in (("low", "low", 1024), ("high", "high", 4096), ("max", "max", None)):
        kw, bud = S.thinking_options({"thinking": {"type": "adaptive"}, "output_config": {"effort": e}}, True)
        check(kw.get("reasoning_effort") == eff and bud == bud_want, f"adaptive {e} -> {kw.get('reasoning_effort')} / {bud}")
    eng.reply = "x</think>ok"
    st, r = post(port, "/v1/messages", {"max_tokens": 4000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
                                        "messages": [{"role": "user", "content": "q"}]})
    j = json.loads(r)
    p = tok.decode(eng.gens[-1], skip_special_tokens=False)
    check("Reasoning Effort: Low" in p and j["ps5lm"]["effort"] == "low" and j["ps5lm"]["think_budget"] == 1024,
          f"served low: template line + budget ({j['ps5lm'].get('effort')}, {j['ps5lm'].get('think_budget')})")
    check(j["usage"].get("output_tokens_details", {}).get("thinking_tokens") == 2,   # "x" + the </think> token
f"anthropic usage thinking_tokens {j['usage'].get('output_tokens_details')}")

    print("16. budget landing: waits for a sentence end, closes with the phrase")
    long_think = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon."
    eng.replies = [long_think + " more words keep coming here", "Answer now."]
    st, r = post(port, "/v1/messages", {"max_tokens": 400, "thinking": {"type": "enabled", "budget_tokens": 8}, "output_config": {"effort": "low"},
                                        "messages": [{"role": "user", "content": "q"}]})
    j = json.loads(r)
    th = [b["thinking"] for b in j["content"] if b["type"] == "thinking"]
    tx = [b["text"] for b in j["content"] if b["type"] == "text"]
    check(th and th[0].startswith(long_think) and "now I act on what I have." in th[0] and "more words" not in th[0],
          f"landed at the sentence end: {th[0][-90:] if th else None!r}")
    check(tx == ["Answer now."] and j["ps5lm"]["think_budget_hit"] == 1, f"answer after the forced end {tx}")
    eng.replies = []

    print("17. empty think + stray </think>: the text before it is reasoning (stream == final == remembered)")
    eng.reply = "</think>I should check X first. Then Y.</think>The answer is 42."
    st, r = post(port, "/v1/messages", {"max_tokens": 300, "messages": [{"role": "user", "content": "q"}]})
    j = json.loads(r)
    check([b.get("thinking", b.get("text")) for b in j["content"]] == ["I should check X first. Then Y.", "The answer is 42."], f"final blocks {j['content']}")
    st, r = post(port, "/v1/messages", {"max_tokens": 300, "stream": True, "messages": [{"role": "user", "content": "q"}]})
    ev = sse(r)
    deltas = [e[1]["delta"] for e in ev if e[0] == "content_block_delta"]
    sth = "".join(d.get("thinking", "") for d in deltas if d["type"] == "thinking_delta")
    stx = "".join(d.get("text", "") for d in deltas if d["type"] == "text_delta")
    check(sth == "I should check X first. Then Y." and stx == "The answer is 42.", f"stream thinking {sth!r} text {stx!r}")
    check(S.State.turns[-1]["content"] == stx, "remembered content == streamed text (splice keeps working)")
    eng.reply = "</think>Short answer."
    st, r = post(port, "/v1/messages", {"max_tokens": 300, "stream": True, "messages": [{"role": "user", "content": "q"}]})
    stx = "".join(d.get("text", "") for d in (e[1]["delta"] for e in sse(r) if e[0] == "content_block_delta") if d["type"] == "text_delta")
    check(stx == "Short answer.", f"empty think, normal answer streams as text {stx!r}")
    far = "word " * 400
    eng.reply = "</think>" + far + "</think>tail."
    st, r = post(port, "/v1/messages", {"max_tokens": 3000, "stream": True, "messages": [{"role": "user", "content": "q"}]})
    stx = "".join(d.get("text", "") for d in (e[1]["delta"] for e in sse(r) if e[0] == "content_block_delta") if d["type"] == "text_delta")
    st, r2 = post(port, "/v1/messages", {"max_tokens": 3000, "messages": [{"role": "user", "content": "q"}]})
    ftx = [b["text"] for b in json.loads(r2)["content"] if b["type"] == "text"]
    check("</think>" not in stx and stx.strip() == (far + "tail.").strip() and ftx == [stx.strip()], "stray tag past probation dropped (stream == final)")
    eng.reply = "plan</think>Use the tag `</think>` in code."
    st, r = post(port, "/v1/messages", {"max_tokens": 300, "messages": [{"role": "user", "content": "q"}]})
    check([b["text"] for b in json.loads(r)["content"] if b["type"] == "text"] == ["Use the tag `</think>` in code."], "after real thinking a </think> in the answer is kept")

    print("18. streamed tool calls (Anthropic): arguments arrive while written; equal to the final parse")
    code = 'const p = "C:\\\\Users\\\\x"; // a "quote" </arg\nconsole.log(`${p}\\n`); {"json": [1, 2]}'
    tools2 = [{"name": "run_code", "description": "r", "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "description": {"type": "string"}}}},
              {"name": "get_weather", "description": "w", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "opts": {"type": "object"}}}},
              {"name": "ping", "description": "p", "input_schema": {"type": "object", "properties": {}}}]
    eng.reply = ("plan</think>Running it.\n<tool_call>run_code\n<arg_key>code</arg_key>\n<arg_value>" + code + "</arg_value>\n"
                 "<arg_key>description</arg_key><arg_value>List files</arg_value>\n</tool_call>\n"
                 "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>3</arg_value>"
                 "<arg_key>opts</arg_key><arg_value>{\"u\": \"C\"}</arg_value></tool_call><tool_call>ping</tool_call>")
    st, r = post(port, "/v1/messages", {"max_tokens": 2000, "tools": tools2, "messages": [{"role": "user", "content": "go"}]})
    final = [b["input"] for b in json.loads(r)["content"] if b["type"] == "tool_use"]
    st, r = post(port, "/v1/messages", {"max_tokens": 2000, "stream": True, "tools": tools2, "messages": [{"role": "user", "content": "go"}]})
    ev = sse(r)
    blocks, order = {}, []
    for name, e in ev:
        if name == "content_block_start" and e["content_block"]["type"] == "tool_use":
            blocks[e["index"]] = [e["content_block"]["name"], ""]
            order.append(e["index"])
        if name == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
            blocks[e["index"]][1] += e["delta"]["partial_json"]
    streamed = [json.loads(blocks[i][1]) for i in order]
    nfrag = sum(1 for n, e in ev if n == "content_block_delta" and e["delta"]["type"] == "input_json_delta")
    check([blocks[i][0] for i in order] == ["run_code", "get_weather", "ping"], f"tool names {[blocks[i][0] for i in order]}")
    check(streamed == final and streamed[0]["code"] == code and streamed[1] == {"city": "Paris", "days": 3, "opts": {"u": "C"}} and streamed[2] == {},
          f"streamed inputs == final parse {streamed}")
    check(nfrag > 20, f"code streamed in pieces ({nfrag} fragments)")
    md = [e for n, e in ev if n == "message_delta"][0]
    check(md["delta"]["stop_reason"] == "tool_use" and md["usage"].get("ps5lm", {}).get("effort"), "stop_reason tool_use + ps5lm usage on the stream")
    stx = "".join(e["delta"].get("text", "") for n, e in ev if n == "content_block_delta" and e["delta"]["type"] == "text_delta")
    check(stx.strip() == "Running it.", f"text before the calls {stx!r}")
    starts = [e["index"] for n, e in ev if n == "content_block_start"]
    stops = [e["index"] for n, e in ev if n == "content_block_stop"]
    check(starts == stops == sorted(set(starts)), f"every block opened and closed once, in order {starts} / {stops}")

    print("19. streamed tool calls (OpenAI)")
    oa_tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in tools2]
    st, r = post(port, "/v1/chat/completions", {"stream": True, "tools": oa_tools, "messages": [{"role": "user", "content": "go"}]})
    acc = {}
    fr = None
    for _, e in sse(r):
        if not isinstance(e, dict):
            continue
        for c in e.get("choices", []):
            fr = c.get("finish_reason") or fr
            for tc in c.get("delta", {}).get("tool_calls", []) or []:
                a = acc.setdefault(tc["index"], {"name": "", "args": ""})
                a["name"] += (tc.get("function") or {}).get("name", "")
                a["args"] += (tc.get("function") or {}).get("arguments", "")
    got = [json.loads(acc[i]["args"]) for i in sorted(acc)]
    check([acc[i]["name"] for i in sorted(acc)] == ["run_code", "get_weather", "ping"] and got == final and fr == "tool_calls", f"openai streamed calls {got} {fr}")

    print("20. follow-up after a repaired turn still splices")
    eng.reply = "</think>Thinking in the open.</think>Done."
    m1 = [{"role": "user", "content": "first"}]
    st, r = post(port, "/v1/messages", {"max_tokens": 100, "stream": True, "messages": m1})
    ev = sse(r)
    deltas = [e[1]["delta"] for e in ev if e[0] == "content_block_delta"]
    sth = "".join(d.get("thinking", "") for d in deltas if d["type"] == "thinking_delta")
    stx = "".join(d.get("text", "") for d in deltas if d["type"] == "text_delta")
    g1 = eng.gens[-1]
    eng.reply = "y</think>Next."
    post(port, "/v1/messages", {"max_tokens": 100, "messages": m1 + [{"role": "assistant", "content": [{"type": "thinking", "thinking": sth, "signature": "ps5lm"},
                                                                                                       {"type": "text", "text": stx}]},
                                                                      {"role": "user", "content": "more"}]})
    g2 = eng.gens[-1]
    own = tok.encode("</think>Thinking in the open.</think>Done.", add_special_tokens=False).ids
    check(g2[:len(g1)] == g1 and g2[len(g1):len(g1) + len(own)] == own, "repaired turn: follow-up = previous prompt + engine tokens")

    print(f"\n{'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAILED: ' + '; '.join(FAILS)}")
    srv.shutdown()
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
