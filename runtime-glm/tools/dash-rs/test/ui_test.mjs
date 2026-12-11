// Headless Edge over CDP: open the Rust dash, chat (the mock streams a Three.js page in ```html), press Preview,
// then look INSIDE the sandboxed iframe: did three.js load via the injected import map, can it reach the parent?
import { spawn } from "node:child_process";
import { writeFileSync, mkdirSync } from "node:fs";

const DIR = process.argv[2], URL_ = process.argv[3] || "http://127.0.0.1:19190/";
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
mkdirSync(DIR + "/edgeprof", { recursive: true });
const edge = spawn(EDGE, ["--headless=new", "--remote-debugging-port=19222", `--user-data-dir=${DIR}/edgeprof`,
  "--window-size=1400,900", "--no-first-run", "--disable-extensions", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 50; i++) {
  try { targets = await (await fetch("http://127.0.0.1:19222/json/list")).json(); if (targets.find((t) => t.type === "page")) break; } catch {}
  await sleep(200);
}
const page = targets.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0; const pend = new Map(); const events = [];
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pend.has(d.id)) { pend.get(d.id)(d); pend.delete(d.id); } else events.push(d); };
const cdp = (method, params = {}, sessionId) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params, ...(sessionId ? { sessionId } : {}) })); });
const ev = async (expr, ctx, sess) => {
  const r = await cdp("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true, ...(ctx ? { contextId: ctx } : {}) }, sess);
  return r.result?.result?.value ?? r.result?.exceptionDetails?.exception?.description ?? r;
};
const out = {}; const fails = [];
const check = (c, what) => { console.log((c ? "PASS " : "FAIL ") + what); if (!c) fails.push(what); };

await cdp("Page.enable"); await cdp("Runtime.enable");
await cdp("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: false, flatten: true });
await cdp("Page.navigate", { url: URL_ });
await sleep(2500);
check(await ev(`typeof codeBlock === "function" && codeBlock.toString().includes("data-art-preview")`), "codeBlock wrapped by artifacts.js");
check(await ev(`markdown("\`\`\`js\\nconsole.log(1)\\n\`\`\`").includes("data-art-preview") === false`), "plain JS block gets no Preview button");
check(await ev(`markdown("\`\`\`svg\\n<svg></svg>\\n\`\`\`").includes("data-art-preview")`), "svg block gets Preview");
await ev(`document.getElementById("input").value = "make an artifact"; send(); true`);
for (let i = 0; i < 40 && !(await ev(`!!document.querySelector("[data-art-preview]") && !document.querySelector(".cursor")`)); i++) await sleep(250);
check(await ev(`!!document.querySelector("[data-art-preview]")`), "streamed answer shows a Preview button");
check(await ev(`!!document.querySelector(".st-code [data-code-copy]")`), "Copy button still there");
await ev(`document.querySelector("[data-art-preview]").click(); true`);
await sleep(6000); // three.js from jsDelivr
const att = events.filter((e) => e.method === "Target.attachedToTarget" && e.params.targetInfo.type === "iframe");
const tree = await cdp("Page.getFrameTree");
const inproc = (tree.result.frameTree.childFrames || []).length;
check(att.length + inproc === 1, `one artifact iframe (out-of-process ${att.length}, in-process ${inproc})`);
if (att.length) {
  const sess = att[0].params.sessionId;
  out.frame = { url: att[0].params.targetInfo.url };
  const res = await ev(`document.body.dataset.result || "(no result)"`, null, sess);
  const canvas = await ev(`(() => { const c = document.querySelector("canvas"); return c ? c.width + "x" + c.height : null })()`, null, sess);
  const origin = await ev(`self.origin`, null, sess);
  const sb = await ev(`(() => { try { return String(window.frameElement) } catch (e) { return "frameElement blocked" } })()`, null, sess);
  Object.assign(out, { result: res, canvas, origin, sb });
  check(/^three r170 parent=blocked storage=blocked$/.test(res), `inside the sandbox: ${res}`);
  check(!!canvas, `WebGL canvas rendered (${canvas})`);
  check(origin === "null", `iframe origin is opaque (${origin})`);
}
const shot = await cdp("Page.captureScreenshot", { format: "png" });
writeFileSync(DIR + "/artifact_preview.png", Buffer.from(shot.result.data, "base64"));
const before = (await cdp("Target.getTargets")).result.targetInfos.filter((t) => t.type === "page").length;
const pos = await ev(`(() => { const r = document.querySelector('[data-a="tab"]').getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2] })()`);
for (const type of ["mousePressed", "mouseReleased"])
  await cdp("Input.dispatchMouseEvent", { type, x: pos[0], y: pos[1], button: "left", clickCount: 1 });
await sleep(2500);
const t2 = (await cdp("Target.getTargets")).result.targetInfos.filter((t) => t.type === "page");
check(t2.length === before + 1, `Open in tab (real click) opened one new page (${before} -> ${t2.length})`);
const pl = (await (await fetch("http://127.0.0.1:19222/json/list")).json()).find((t) => t.type === "page" && t.id !== page.id);
if (pl) {
  const w2 = new WebSocket(pl.webSocketDebuggerUrl); await new Promise((r) => (w2.onopen = r));
  const got = await new Promise((r) => { w2.onmessage = (m) => r(JSON.parse(m.data)); w2.send(JSON.stringify({ id: 1, method: "Runtime.evaluate", params: { returnByValue: true,
    expression: `(() => { const f = document.querySelector("iframe"); return f ? f.getAttribute("sandbox") + " | srcdoc " + f.srcdoc.length : "no iframe" })()` } })); });
  const v = got.result?.result?.value; w2.close();
  check(/^allow-scripts .* \| srcdoc [1-9]/.test(v || ""), `new tab = sandboxed iframe (${v})`);
} else check(false, "popup page not listed");
await ev(`document.dispatchEvent(new KeyboardEvent("keydown", {key: "Escape"})); true`);
check(await ev(`document.getElementById("art-panel").hidden`), "Escape closes the artifact panel");
await cdp("Page.bringToFront");   // "Open in tab" left the dashboard in the background
await sleep(500);
// what the page SENDS on the next turns: preserved thinking + an image part
await ev(`window.__bodies = []; const __f = window.fetch; window.fetch = (u, o) => { if (String(u).includes("/v1/chat")) __bodies.push(o.body); return __f(u, o); }; true`);
for (let i = 0; i < 20 && (await ev(`String(visionOK)`)) === "null"; i++) await sleep(200);
check((await ev(`String(visionOK)`)) === "true", "vision detected from /v1/models capabilities");
await ev(`(async () => { const c = document.createElement("canvas"); c.width = 3000; c.height = 1000; c.getContext("2d").fillRect(0, 0, 50, 50);
  const b = await new Promise((r) => c.toBlob(r, "image/png")); addFiles([new File([b], "shot.png", {type: "image/png"})]); return true })()`);
for (let i = 0; i < 20 && !(await ev(`attachments.length > 0`)); i++) await sleep(200);
await ev(`document.getElementById("input").value = "what is in this picture"; send(); true`);
for (let i = 0; i < 40 && (await ev(`__bodies.length`)) < 1; i++) await sleep(200);
const sent = JSON.parse(await ev(`__bodies[0] || "{}"`));
const asst = (sent.messages || []).filter((m) => m.role === "assistant");
check(asst.length >= 1 && asst.every((m) => typeof m.reasoning_content === "string" && m.reasoning_content.length > 0),
      `past turns carry reasoning_content (${asst.map((m) => JSON.stringify(m.reasoning_content)).join(", ")})`);
const last = (sent.messages || []).slice(-1)[0] || {};
const part = Array.isArray(last.content) ? last.content.find((p) => p.type === "image_url") : null;
check(!!part && part.image_url.url.startsWith("data:image/jpeg"), "image sent as an image_url part (jpeg)");
const dims = part ? await ev(`new Promise((r) => { const i = new Image(); i.onload = () => r(i.width + "x" + i.height); i.src = ${JSON.stringify(part.image_url.url)}; })`) : "";
check(dims === "1568x523", `image downscaled to the long side 1568 (${dims})`);
check(!("top_k" in sent), "no top_k in the request (GLM card)");
check(sent.reasoning_effort === "low" && !("thinking_budget" in sent), `default effort Low (playtest fix), server budget (${sent.reasoning_effort}, ${sent.thinking_budget})`);
await sleep(1500);
check(await ev(`!JSON.stringify(JSON.parse(localStorage.getItem("ps5dash.chat"))).includes("data:image")`), "saved chat holds no image data");
// ---- tools: create -> edit -> (failed edit + view) -> answer, streamed as OpenAI tool-call deltas
const idle = async () => { for (let i = 0; i < 150 && !(await ev(`busy === null`)); i++) await sleep(200); };
await idle();
await ev(`__bodies.length = 0; document.getElementById("tools-on").click(); true`);
check(await ev(`toolsOn === true && JSON.parse(localStorage.getItem("ps5dash.tools")) === true`), "Tools toggle on (saved)");
await ev(`document.getElementById("input").value = "build a cube"; send(); true`);
await sleep(500); await idle();
const tb = JSON.parse(await ev(`JSON.stringify(__bodies)`)).map((b) => JSON.parse(b));
check(tb.length === 5, `tool loop: 4 tool steps + the answer = 5 requests (${tb.length})`);
const names = ((tb[0] || {}).tools || []).map((t) => t.function.name);
check(["artifact_create", "artifact_edit", "artifact_view", "artifact_look", "web_search", "web_fetch"].every((n) => names.includes(n)), `tools offered: ${names}`);
check(!JSON.stringify((tb[0] || {}).tools || []).includes("three"), "tool descriptions name no library (no steering)");
const m1 = (tb[1] || {}).messages || [];
const a1 = m1.find((m) => m.role === "assistant" && m.tool_calls);
const t1 = m1.find((m) => m.role === "tool");
check(!!a1 && a1.tool_calls[0].function.name === "artifact_create" && a1.reasoning_content === "step 0 " && JSON.parse(a1.tool_calls[0].function.arguments).name === "cube.html",
      "step 1 goes back as assistant tool_calls + its reasoning_content");
check(!!t1 && t1.tool_call_id === "call_0_0" && t1.content.startsWith("created cube.html") && t1.content.includes("console: no errors or warnings"),
      `create result + console check: ${t1 && JSON.stringify(t1.content)}`);
const tl = ((tb[4] || {}).messages || []).filter((m) => m.role === "tool");
const tx = tl.map((m) => (typeof m.content === "string" ? m.content : m.content[0].text).split("\n")[0]);
check(tl.length === 5 && tx[1].startsWith("edited cube.html (") && tx[2].startsWith("error: old text not found") && tx[3].startsWith("1\t<!doctype html>"),
      `edit ok, bad edit refused, view numbered: ${JSON.stringify(tx)}`);
const look = tl[4] || {};
const lookImg = Array.isArray(look.content) && look.content.find((p) => p.type === "image_url");
check(!!lookImg && lookImg.image_url.url.startsWith("data:image/jpeg") && look.content[0].text.startsWith("cube.html rendered at 1024x640"),
      `artifact_look sends the screenshot back as an image part (${lookImg ? lookImg.image_url.url.length + " chars: " + lookImg.image_url.url.slice(0, 30) : "none"}; ${JSON.stringify(Array.isArray(look.content) ? look.content[0].text : look.content)})`);
if (lookImg) {   // what the model saw: the cube must be there, in the edited colour (ff5533), not a blank frame
  const px = await ev(`new Promise((r) => { const i = new Image(); i.onload = () => { const c = document.createElement("canvas"); c.width = i.width; c.height = i.height;
    const g = c.getContext("2d"); g.drawImage(i, 0, 0); const d = g.getImageData(0, 0, c.width, c.height).data; let hit = 0;
    for (let k = 0; k < d.length; k += 16) if (d[k] > 200 && d[k + 1] > 50 && d[k + 1] < 120 && d[k + 2] < 90) hit++;
    const h = {}; for (let k = 0; k < d.length; k += 64) { const q = (d[k] >> 5) + "," + (d[k + 1] >> 5) + "," + (d[k + 2] >> 5); h[q] = (h[q] || 0) + 1; }
    r(c.width + "x" + c.height + " orange px " + hit + " top " + JSON.stringify(Object.entries(h).sort((a, b) => b[1] - a[1]).slice(0, 3)) + " hidden " + document.hidden); }; i.onerror = () => r("undecodable"); i.src = ${JSON.stringify(lookImg.image_url.url)}; })`);
  check(/^1024x640 orange px [1-9]\d{2,}/.test(px), `the screenshot shows the edited cube: ${px}`);
}
check(await ev(`arts.get("cube.html").includes("0xff5533") && !arts.get("cube.html").includes("0x44aa88")`), "artifact holds the edit (not a rewrite)");
check(await ev(`document.querySelectorAll(".tool-row").length === 5 && document.querySelectorAll(".tool-row.err").length === 1 && !!document.querySelector(".tool-shot")`),
      "5 tool rows, 1 error row, the screenshot shown in the chat");
// 2026-11-20: the panel opened by itself on create, holds both versions, and the edit shows as a diff in the chat
check(await ev(`!document.getElementById("art-panel").hidden && document.getElementById("art-file").value === "cube.html" && artHist.get("cube.html").length === 2`),
      "artifact panel opened on create, cube.html has 2 versions");
check(await ev(`(() => { const r = [...document.querySelectorAll(".tool-row")].find((x) => x.textContent.includes("Edited cube.html"));
  return !!r && /0x44aa88/.test(r.querySelector(".diff tr.d").textContent) && /0xff5533/.test(r.querySelector(".diff tr.a").textContent) })()`),
      "the edit row shows a diff (old line red, new line green)");
await ev(`document.querySelector('#art-panel [data-view="diff"]').click(); true`);
check(await ev(`!!document.querySelector("#art-body .diff tr.a") && /version 2 of 2/.test(document.getElementById("art-status").textContent)`),
      `Changes view: the diff of version 2 (${await ev(`document.getElementById("art-status").textContent`)})`);
await ev(`document.getElementById("art-prev").click(); true`);
check(await ev(`/v1 of 2/.test(document.getElementById("art-ver").textContent)`), "version stepper goes back to v1");
await ev(`document.querySelector('#art-panel [data-view="code"]').click(); true`);
check(await ev(`document.querySelector("#art-body pre.t").textContent.includes("0x44aa88")`), "Code view of v1 holds the original text");
await ev(`document.querySelector('#art-panel [data-view="preview"]').click(); document.getElementById("art-next").click(); true`);
// export: steps, every call, the edit as a diff
await ev(`window.__blob = null; const __c = URL.createObjectURL; URL.createObjectURL = (b) => { window.__blob = b; return __c(b); }; document.getElementById("export-btn").click(); true`);
await sleep(300);
const md = await ev(`window.__blob ? window.__blob.text() : ""`);
writeFileSync(DIR + "/export.md", md);
check(/### Step 1/.test(md) && /\*\*artifact_edit\*\* cube\.html \(\+1 -1\)/.test(md) && /```diff\n[\s\S]*- [^\n]*0x44aa88[\s\S]*\+ [^\n]*0xff5533/.test(md) && /\*\*artifact_create\*\* cube\.html \(\d+ lines\)/.test(md),
      `export holds steps, the create and the edit diff (${md.length} chars)`);
// a page that throws: create reports it, so the model can fix it without asking for a screenshot
await ev(`__bodies.length = 0; document.getElementById("input").value = "broken page"; send(); true`);
await sleep(500); await idle();
const bb = JSON.parse(await ev(`JSON.stringify(__bodies)`)).map((b) => JSON.parse(b));
const bt = (((bb[1] || {}).messages || []).filter((m) => m.role === "tool").slice(-1)[0] || {}).content || "";
check(/warn: careful/.test(bt) && /error: .*nope is not defined \(line 1\)/.test(bt), `console errors reported on create: ${JSON.stringify(bt)}`);
const nAtt = events.filter((e) => e.method === "Target.attachedToTarget" && e.params.targetInfo.type === "iframe").length;
await ev(`[...document.querySelectorAll('[data-art-open="cube.html"]')].pop().click(); true`);
await sleep(6000);
const att2 = events.filter((e) => e.method === "Target.attachedToTarget" && e.params.targetInfo.type === "iframe").slice(nAtt);
const cube = att2.length ? await ev(`document.body.dataset.result || "(none)"`, null, att2[att2.length - 1].params.sessionId) : "(no frame)";
check(cube === "cube r170 color ff5533", `Preview renders the edited artifact: ${cube}`);
await ev(`document.dispatchEvent(new KeyboardEvent("keydown", {key: "Escape"})); true`);

// ---- web tools through the Rust dash: private addresses refused, a public page read with grep
await ev(`__bodies.length = 0; document.getElementById("input").value = "fetch"; send(); true`);
await sleep(500); await idle();
const wb = JSON.parse(await ev(`JSON.stringify(__bodies)`)).map((b) => JSON.parse(b));
const wt = ((wb[2] || {}).messages || []).filter((m) => m.role === "tool").slice(-2).map((m) => m.content);
check(wt.length === 2 && wt[0].includes("private address"), `web_fetch of the console's own server refused: ${(wt[0] || "").slice(0, 90)}`);
check(wt.length === 2 && /Example Domain/.test(wt[1]) && /matching lines/.test(wt[1]), `web_fetch + grep on a public page: ${(wt[1] || "").replace(/\n/g, " | ").slice(0, 140)}`);

// ---- rewind: Edit on "build a cube" drops it and everything after; artifacts rebuilt; text back in the composer
const ci = await ev(`messages.findIndex((m) => m.role === "user" && m.text === "build a cube")`);
await ev(`document.querySelector('.st-msg[data-i="${ci}"] [data-msg-edit]').click(); true`);
check(await ev(`messages.length === ${ci} && arts.size === 0 && document.getElementById("input").value === "build a cube"`),
      "Edit rewinds to the message (history cut, artifacts gone, text back in the composer)");
const before2 = await ev(`messages.length`);
await ev(`document.querySelector('.st-msg[data-i="${before2 - 1}"] [data-msg-retry]').click(); true`);
await sleep(500); await idle();
check(await ev(`messages.length === ${before2} && messages[${before2 - 1}].role === "assistant" && !messages[${before2 - 1}].error`), "Retry regenerates the last answer in place");

// ---- Tools off: the request carries no tool definitions (byte-identical to before)
await ev(`__bodies.length = 0; document.getElementById("tools-on").click(); document.getElementById("input").value = "hello"; send(); true`);
await sleep(500); await idle();
const ob = JSON.parse(await ev(`__bodies[0] || "{}"`));
check(!("tools" in ob) && ob.messages, "Tools off: no tools in the request");
// ---- 2026-11-20: live speeds while it reads / writes, a selection survives streaming, the export holds the tool steps
await ev(`window.__live = []; document.getElementById("input").value = "slow essay"; send();
  window.__lt = setInterval(() => { const l = document.querySelector(".st-msg:last-child .live"); if (l && !l.hidden) __live.push(l.textContent); }, 100); true`);
for (let i = 0; i < 60 && !(await ev(`(() => { const b = document.querySelector(".st-msg:last-child .st-bubble p"); return !!b && b.textContent.includes("stays put") && messages[messages.length - 1].text.length > 220 })()`)); i++) await sleep(100);
await ev(`(() => { const p = document.querySelector(".st-msg:last-child .st-bubble p"); const r = document.createRange(); r.selectNodeContents(p);
  getSelection().removeAllRanges(); getSelection().addRange(r); return true })()`);
await sleep(1500);   // ~25 more tokens stream in
check(await ev(`busy !== null && getSelection().toString().includes("First paragraph stays put")`), `selection kept while it streams (${await ev(`JSON.stringify(getSelection().toString().slice(0, 40))`)})`);
await idle();
await ev(`clearInterval(__lt); getSelection().removeAllRanges(); true`);
const lv = JSON.parse(await ev(`JSON.stringify(__live)`));
check(lv.some((t) => /Reading prompt.*\/ 4,096 tokens.*tok\/s/.test(t)), `live prefill progress shown (${lv.find((t) => /Reading/.test(t))})`);
check(lv.some((t) => /Thinking.*\/ (1,024|4,096) tokens/.test(t)) && lv.some((t) => /Writing.*tok\/s/.test(t)), `live decode speed shown (${lv.find((t) => /Writing/.test(t))})`);
check(await ev(`document.querySelector(".st-msg:last-child .live").hidden && /tokens at .* tok\\/s/.test(messages[messages.length - 1].meta)`), `finished: live line gone, meta ${await ev(`messages[messages.length - 1].meta`)}`);
// ---- thinking that never ends: Max sends a budget; a cut turn is flagged and not sent back
await ev(`__bodies.length = 0; document.querySelector('#c-think [data-v="max"]').click(); document.getElementById("input").value = "endless"; send(); true`);
await sleep(300); await idle();
const xb = JSON.parse(await ev(`__bodies[0] || "{}"`));
check(xb.reasoning_effort === "max" && xb.thinking_budget === 122880 && xb.max_tokens === 131072, `Max: thinking_budget ${xb.thinking_budget} of max_tokens ${xb.max_tokens} (8,192 kept for the answer)`);
check(await ev(`!!messages[messages.length - 1].cut && !document.querySelector(".st-msg:last-child .cut-note").hidden`), "cut at the limit: flagged with Retry with High");
await ev(`__bodies.length = 0; document.querySelector('#c-think [data-v="high"]').click(); document.getElementById("input").value = "hello again"; send(); true`);
await sleep(300); await idle();
const nb = JSON.parse(await ev(`__bodies[0] || "{}"`));
check(!JSON.stringify(nb.messages || []).includes("plan more"), "the cut turn's thinking is not sent back");
check(await ev(`JSON.parse(localStorage.getItem("ps5dash.sampling")).thinking === "high"`), "effort switch saved without any Apply");

// ---- video + PDF uploads become video_url / document parts
await ev(`__bodies.length = 0; addFiles([new File([new Uint8Array([0, 0, 0, 24, 102, 116, 121, 112])], "clip.mp4", {type: "video/mp4"}),
                             new File(["%PDF-1.4 fake"], "spec.pdf", {type: "application/pdf"})]); true`);
for (let i = 0; i < 20 && (await ev(`attachments.length`)) < 2; i++) await sleep(150);
await ev(`document.getElementById("input").value = "look at these"; send(); true`);
await sleep(500); await idle();
const ub = JSON.parse(await ev(`__bodies[0] || "{}"`));
const up = ((ub.messages || []).slice(-1)[0] || {}).content || [];
check(Array.isArray(up) && up.some((p) => p.type === "video_url" && p.video_url.url.startsWith("data:video/mp4;base64,")) &&
      up.some((p) => p.type === "document" && p.title === "spec.pdf" && p.source.media_type === "application/pdf" && atob(p.source.data).startsWith("%PDF")),
      `video + PDF sent as parts: ${JSON.stringify(up.map((p) => p.type))}`);
// ---- reload: attachments and screenshots come back from IndexedDB, so the history the model sees is unchanged
const beforeReload = await ev(`JSON.stringify(apiMessages()).length`);
await cdp("Page.reload");
await sleep(3000);
const afterReload = await ev(`JSON.stringify(apiMessages()).length`);
check(afterReload === beforeReload && await ev(`messages.some((m) => (m.files || []).some((f) => f.video && f.pdf === undefined) ) || messages.some((m) => (m.files || []).some((f) => f.image))`),
      `after a reload the history is byte-identical (${beforeReload} -> ${afterReload} chars, media restored)`);
const errs = events.filter((e) => e.method === "Runtime.exceptionThrown").map((e) => e.params.exceptionDetails.exception?.description || e.params.exceptionDetails.text);
check(errs.length === 0, `no page exceptions ${JSON.stringify(errs).slice(0, 300)}`);
console.log(JSON.stringify(out));
console.log("RESULT", fails.length ? `FAIL (${fails.length})` : "PASS");
ws.close(); edge.kill(); process.exit(fails.length ? 1 : 0);
