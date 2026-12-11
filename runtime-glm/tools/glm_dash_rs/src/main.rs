// glm_dash_rs — GLM-5.3-Flash dashboard in Rust: the strata dashboard, rebuilt for the lowest footprint.
//
// Same product as runtime-glm/tools/glm_dash.py (monitor + chat + stats proxy in front of glm_server.py):
//   GET  /            the page (monitor, chat, artifacts, about)
//   GET  /api/stats   raw JSON      (the monitor's source)
//   GET  /api/engine  the engine's `/metrics` block, already parsed
//   POST /api/artifact renders an artifact (Markdown -> HTML page; scene JSON -> Three.js viewer)
//   GET  /artifact/<n> a previously rendered page, served as file data (3-viewer included)
//   POST /v1/*        proxied, streamed, tracked (usage, ttft, decode/prefill, engine numbers)
//
// Footprint choices, against glm_dash.py (a 171 KB template string + json dict trees + deque of dicts):
//   - fixed-size records: VecDeque<Req>, no per-request dicts; stats stream a compact JSON writer
//   - artifacts render server-side, so a big answer page never becomes a browser-side blob
//   - Outfit is dropped: the system font stack replaces the embedded WOFF2 (~200 KB base64 of the template)
//   - no embedded font, no base64: the page is one compile-time &str, about 1/3 the Python page
//
// The design tokens/components are Strata's (MIT, (c) 2026 Niko1221); licenses served at /licenses.
//
// Console usage (ps5lm-glm-dash.service runs it):
//   glm_dash_rs --listen-host 0.0.0.0 --listen-port 8080 --upstream http://127.0.0.1:8081 \
//       --model ~/ps5lm/glm-exl3 --engine-dir ~/ps5lm/src/runtime-glm

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

mod assets;
mod opts;
mod proxy;
mod render;
mod stats;
mod upstream;

fn main() {
    let opts = opts::parse();
    assets::serve(&opts);
}
