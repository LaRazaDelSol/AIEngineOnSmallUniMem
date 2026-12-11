# glm_dash_rs: the GLM dashboard in Rust

`glm_dash.py` (the Strata monitor + chat + stats proxy on :8080) rebuilt for the console's memory budget, plus
artifact previews. Same flags, same page, same `/api/stats` JSON, same `dash.jsonl` records.

| | glm_dash.py | glm_dash_rs |
|---|---|---|
| RSS, same workload (parity run, WSL) | 25.3 MB | 3.0-3.3 MB (peak 3.5) |
| on the console 2026-11-20 | 10.4 MB RSS + 11.8 MB swapped | n/a (not deployed yet) |
| binary | python3 + source | 865 KB ELF (glibc) |

Why it is small: no interpreter; request records are fixed structs (500 × ~0.5 KB); one malloc arena
(`mallopt(M_ARENA_MAX, 1)`) and `malloc_trim(0)` after every proxied request, so a 1 MB prompt does not stay resident
(the S34 "leak" was exactly per-thread glibc arenas in the Python front-end); the page is compiled in (file-backed,
pre-gzipped, ETag); upstream polling and `/proc` reads happen outside the state lock; deps = `serde_json` only (the HTTP
server and the upstream client are ~200 lines on `std::net`).

## The page is not a copy
`build.rs` cuts `PAGE` and `LICENSES` out of `../glm_dash.py` at compile time (CRLF-normalized, as Python reads it).
Change the UI in `glm_dash.py`; rebuild the binary. Both dashes serve the same page; only glm_dash_rs runs the web tools.

## Chat: tools, artifacts, rewind
- **Tools toggle** (composer, saved, default off). Off: the request is unchanged, no tool definitions in the prompt.
  On: GLM gets its tools the native way (OpenAI `tools`, rendered by GLM's own chat template); no system prompt of
  ours. A tool-definition block cannot be "proven to have no effect" (it is prompt text the model reads), so it is
  opt-in and minimal: 6 short definitions (about 600 tokens), cached with the system block after the first request (splice / KV store).
- **Tool loop** in the page: a step that ends in tool calls runs them and asks again (max 16 steps). Steps go back
  to GLM as it made them: assistant + `tool_calls` + `reasoning_content` (interleaved / preserved thinking), then one
  `tool` result each. Results are short ("edited cube.html (212 lines)") to keep the prompt small.
- **Artifacts** (`artifact_create`, `artifact_edit`, `artifact_view`, `artifact_look`): the page holds the files.
  `artifact_edit` is an exact search/replace: `old` must occur exactly once or nothing changes (the error tells the
  model why), so an edit costs the changed text, not the whole page. Several edits = several calls in one step.
  Create and edit run the file once, hidden, and append its console (errors, warnings, line numbers as in the file):
  cheap text feedback on every change. `artifact_look` renders it at 1024x640 and returns a screenshot (a JPEG image
  part GLM sees; html-to-image, WebGL kept readable) plus the console: the model checks its own work visually. A
  background tab gets no animation frames, so look waits up to 8 s for the tab to be visible and otherwise says so.
  Rendering: `<iframe sandbox="allow-scripts …" srcdoc>` (opaque origin: no access to the dashboard, `/v1`, `/api`
  or its storage); an import map for three@0.170.0 is added when the code imports `three`. All of it runs in the
  viewer's browser. ```` ```html ```` / ```` ```svg ```` blocks in plain answers get a Preview button too.
- **Inputs**: text and code files (fenced into the message), images (downscaled in the browser to 1568 px, JPEG),
  video (`video_url`, glm_server samples 2 fps, up to 64 frames) and PDFs (`document`: text, plus page images with
  vision), as GLM-5.3-Flash takes them; images / video need the engine's `--vision`. No audio (the model has no audio
  encoder). Caps: video 12 MB, PDF 16 MB, 24 MB of media per chat, because every request carries the whole history
  through a console with ~300 MB free (the dash answers 413 over 64 MB). Media and screenshots live in IndexedDB, the
  chat in localStorage keeps references, so a reload restores everything and the history stays byte-identical.
- **Chat rework (2026-11-20, after the first real sessions)**:
  - *Artifact panel* right of the chat (full screen on narrow windows, drag to resize): every file, every version
    (create / edit / rewrite), Preview / Code / Changes (diff against the previous version), Copy, Download, Open in tab.
    It opens on a new file, and a file being written streams into Code as the tool call arrives.
  - *Edits are visible*: each `artifact_edit` row shows its diff in the chat; a rewrite shows +/- counts. (The
    "it rewrites instead of editing" report was the UI hiding the work: that session made 1 create + 24 small edits.)
  - *Live status* in the streaming message: prompt reading progress (glm_server's `: prefill done/total` comments) with
    tok/s and time left; thinking tokens / budget and tok/s; writing tok/s; the tool call being written; the tool running.
  - *Selectable while it streams*: thinking is appended to its text node, the answer patched block by block
    (`patchBlocks`), finished tool rows kept; no autoscroll while text is selected.
  - *Thinking effort*: Low / High / Max switch next to the message box, saved on click (the drawer's Apply button used
    to drop a choice closed any other way). Default High. Max sends `thinking_budget` = output limit - 8,192, so the
    answer always fits (Max used to think all 32,768 tokens and never answer). A turn cut while still thinking (or
    stopped) is marked with Retry / Retry with High and is not sent back as history.
  - *Export* has every step: thinking, text, each tool call (new files in full, edits as diffs, results).
  - The hidden capture frame runs without `allow-modals` (an `alert()` there would block the dashboard tab).
- **Rewind**: Edit on any of your messages cuts the chat there and puts the text (and files) back in the composer;
  Retry on an answer regenerates it. Artifacts are rebuilt by replaying the successful tool calls up to that point, so
  a rewind also rewinds the files. The engine keeps the shared prefix, so only the changed tail is prefilled.
- **Web** (`web_search`, `web_fetch`; glm_dash_rs only, `src/tools.rs`): keyless, run by `curl` as a subprocess
  (nothing resident). `web_fetch` returns the page as text (scripts/styles/markup out, one line per block), 6,000
  characters by default (`offset` pages on), or with `grep` only the matching lines (+-1 line, numbered): the cheap way
  to read docs. Every hop, redirects included, must resolve to public addresses and is pinned with `--resolve`: no
  console services, LAN or tailnet. `web_search`: DuckDuckGo html, then lite; on a bot check it backs off 10 minutes
  (never works around it) and falls back to Wikipedia + Stack Overflow, keeping only hits whose title shares a query
  word, else it says search is unavailable. Rate-limited (1.5 s) and cached (10 min).

## Build (WSL, never on the console while it serves)
```
cd runtime-glm/tools/dash-rs
CARGO_TARGET_DIR=~/dashrs-target cargo test --offline --release
CARGO_TARGET_DIR=~/dashrs-target cargo build --offline --release     # -> ~/dashrs-target/release/glm_dash_rs
```
WSL Ubuntu's glibc (2.39) is older than the console's (2.44), so the binary runs there as is.

## Tests
- `cargo test`: effort mapping (all of glm_dash.py's cases), usage merging (OpenAI / Anthropic cache reads / ps5lm),
  token-event detection, dash.jsonl record round trip; web tools: URL parsing + private-address refusal (loopback,
  10/8, 192.168/16, the 100.64/10 tailnet, link-local, IPv6 local, v4-mapped), HTML to text (no `</head>`, `>` in
  quoted attributes), grep, DuckDuckGo html + lite parsing, bot-check detection, search relevance filter.
- `test/parity.py` (WSL): Python and Rust dashes side by side, each in front of `test/mock_up.py` (a mock
  glm_server), both seeded with a copy of the console's dash.jsonl. Checks the page, `/licenses`, every proxied body
  byte-for-byte (stream chat, non-stream, Anthropic messages, chunked, 404), auth headers, effort normalization and
  `stream_options` reaching the upstream, live state mid-generation, client abort reaching the upstream, appended
  records, and `/api/stats` (shape everywhere, values wherever timing can't enter).
  `python3 -I test/parity.py ../glm_dash.py ~/dashrs-target/release/glm_dash_rs <dash.jsonl copy>`
- `test/ui_test.mjs` (Windows, headless Edge over CDP; dash + mock running in WSL on :19190 / :19181): streams a
  Three.js answer, presses Preview, checks inside the sandboxed frame that three r170 loaded and rendered and that
  `parent` and storage are blocked, then Open in tab and Escape; then what the page sends next: past turns carry
  `reasoning_content` (preserved thinking), an image goes as a downscaled JPEG `image_url` part, no `top_k`, and the
  saved chat holds no image data; then the tool loop against a scripted tool-calling mock: create -> edit -> (bad
  edit + view) -> answer = 4 requests, steps sent back with tool_calls + reasoning_content + tool results, the edit
  is a replace not a rewrite, the Preview renders the edited cube inside the sandbox; web_fetch of the console's own
  server refused, a public page read with grep; Edit rewinds (history, artifacts, composer), Retry regenerates;
  Tools off = no tools in the request. `node test/ui_test.mjs <scratch dir>`

- `test/bench.py` (WSL): proxy overhead, direct vs each dash, on the mock.

Last run 2026-11-20 (chat rework): cargo test 8/8, UI 54/54 (parity not rerun: no Rust change). Before: parity 48/48, UI 39/39. RSS after the UI run (tool traffic, a 500 KB
Wikipedia fetch, searches): 3.3 MB. (Rebuild the release binary before parity:
`cargo test` does not.)

Bench (2026-11-20, WSL on the Ryzen 5 5500; medians of 5):

| | first token | 2,000 tokens back-to-back | worst token gap | dash CPU / request |
|---|---|---|---|---|
| direct to mock | 151.1 ms | 391.7 ms | 0.5 ms | n/a |
| glm_dash.py | 151.5 ms | 393.0 ms | 0.4 ms | 160 ms (80 us/token) |
| glm_dash_rs | 151.2 ms | 404.0 ms | 0.4 ms | 108 ms (54 us/token) |
| 1 MB prompt, py / rs | +7.0 / +3.7 ms | | | 22 / 16 ms |

Neither dash slows GLM down: at the console's ~20 tok/s the proxy costs ~0.1% of one core either way. The win is
memory, not latency.

## Deploy
```
scp ~/dashrs-target/release/glm_dash_rs steam@ps5.local:ps5lm/bin/glm_dash_rs
scp scripts/console/glm_restart.sh steam@ps5.local:glm_restart.sh
```
`glm_restart.sh` starts `~/ps5lm/bin/glm_dash_rs` when it exists (else glm_dash.py) and kills either. To swap
without touching the engine: stop the Python dash (`pkill -f '^python3 [^ ]*tools/glm_dash\.py'`) and start the
binary with the same flags (the line in glm_restart.sh). Rollback: delete the binary; the next restart runs Python.
