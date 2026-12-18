//! glm_dash_rs: runtime-glm/tools/glm_dash.py in Rust. Same product, same flags, same /api/stats JSON, same
//! dash.jsonl records (the page is cut out of glm_dash.py at build time, see build.rs), at a fraction of the memory:
//! no interpreter, fixed request records, one malloc arena, trimmed after each request. Adds sandboxed artifact
//! previews (HTML / SVG / Three.js answers) in the page; that runs in the browser, not on the console.
//!
//! Each function below names the glm_dash.py function it ports; behaviour differences are called out inline.
//! Linux + glibc only (it reads /proc and /sys, and calls mallopt / malloc_trim / localtime_r).
//!
//!   glm_dash_rs --listen-port 8080 --upstream http://127.0.0.1:8081 --model ~/ps5lm/glm-exl3 \
//!       --engine-dir ~/ps5lm/src/runtime-glm            (--log defaults to ~/ps5lm/glm/dash.jsonl, as in Python)

mod tools;

use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static PAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/page.html"));
static PAGE_GZ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/page.html.gz"));
static PAGE_ETAG: &str = include_str!(concat!(env!("OUT_DIR"), "/page.etag"));
static LICENSES: &str = include_str!(concat!(env!("OUT_DIR"), "/licenses.txt"));

const MAX_REQS: usize = 500; // REQS = deque(maxlen=500)
const HIST_LEN: usize = 90; // HIST deque(maxlen=90)
const HIST_KEYS: [&str; 7] = ["soc_temp", "nvme_temp", "mem_used", "cpu", "disk_read", "tok_s", "power"];
const HOP: [&str; 10] = [
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
    "transfer-encoding", "upgrade", "content-length", "host",
];
const TRACKED: [&str; 4] = ["/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"];
// power estimate anchors (W), as in glm_dash.py: PS5 home menu ~45 W, games ~210-217 W at the wall
const P_BASE: f64 = 45.0;
const P_GPU: f64 = 130.0;
const P_CPU: f64 = 25.0;
const P_NVME: f64 = 6.0;
const NVME_FULL_MBS: f64 = 4000.0;
// ps5lm per-request numbers copied into the record: (record key, ps5lm key)
const PX: [(&str, &str); 11] = [
    ("hit", "hit"), ("reads_per_tok", "reads_per_tok"), ("gpu_ms", "gpu_ms"), ("io_ms", "io_ms"),
    ("spec_acc", "spec_acc"), ("engine_tps", "tps"), ("pure_ms", "pure_ms"), ("gateA_ms", "gateA_ms"),
    ("gateB_ms", "gateB_ms"), ("disp", "disp"), ("disp_add", "disp_add"),
];

// ---------------------------------------------------------------- glibc
#[repr(C)]
struct Tm {
    sec: i32, min: i32, hour: i32, mday: i32, mon: i32, year: i32, wday: i32, yday: i32, isdst: i32,
    gmtoff: i64,
    zone: *const u8,
}
extern "C" {
    fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
    fn mallopt(param: i32, value: i32) -> i32;
    fn malloc_trim(pad: usize) -> i32;
}
const M_ARENA_MAX: i32 = -8;

/// datetime.now().isoformat(timespec="seconds"): local time, no offset (what dash.jsonl has always held).
fn now_iso() -> String {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let mut tm = Tm { sec: 0, min: 0, hour: 0, mday: 0, mon: 0, year: 0, wday: 0, yday: 0, isdst: 0, gmtoff: 0, zone: std::ptr::null() };
    unsafe { localtime_r(&t, &mut tm) };
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}", tm.year + 1900, tm.mon + 1, tm.mday, tm.hour, tm.min, tm.sec)
}

fn epoch_s() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

// ---------------------------------------------------------------- options (main() argparse)
struct Opts {
    listen_host: String,
    listen_port: u16,
    upstream_host: String,
    upstream_port: u16,
    log: String,
    timeout: u64,
    sample: f64,
    engine_dir: Option<String>,
    model: Option<String>,
    table: Option<String>,
    mtp: Option<i64>,
}

fn home(p: &str) -> String {
    match (p.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(h)) => format!("{h}/{rest}"),
        _ => p.to_string(),
    }
}

fn parse_opts() -> Opts {
    let mut o = Opts {
        listen_host: "0.0.0.0".into(), listen_port: 8080, upstream_host: "127.0.0.1".into(), upstream_port: 8081,
        log: home("~/ps5lm/qwen4/dash.jsonl"), timeout: 3600, sample: 2.0, engine_dir: None, model: None, table: None, mtp: None,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let (k, inline) = match args[i].split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k.to_string(), Some(v.to_string())),
            _ => (args[i].clone(), None),
        };
        if k == "-h" || k == "--help" {
            println!("qwen4_dash_rs [--listen-host H] [--listen-port P] [--upstream URL] [--log FILE] [--timeout S] \
                      [--sample S] [--engine-dir D] [--model D] [--table D] [--mtp N]");
            std::process::exit(0);
        }
        let v = match inline {
            Some(v) => v,
            None => {
                i += 1;
                args.get(i).cloned().unwrap_or_else(|| die(&format!("{k} needs a value")))
            }
        };
        match k.as_str() {
            "--listen-host" => o.listen_host = v,
            "--listen-port" => o.listen_port = v.parse().unwrap_or_else(|_| die("--listen-port")),
            "--upstream" => {
                let u = v.trim_start_matches("http://").split('/').next().unwrap_or("").to_string();
                let (h, p) = u.rsplit_once(':').map(|(h, p)| (h.to_string(), p.parse().unwrap_or(80))).unwrap_or((u, 80));
                o.upstream_host = h;
                o.upstream_port = p;
            }
            "--log" => o.log = home(&v),
            "--timeout" => o.timeout = v.parse().unwrap_or_else(|_| die("--timeout")),
            "--sample" => o.sample = v.parse().unwrap_or_else(|_| die("--sample")),
            "--engine-dir" => o.engine_dir = Some(home(&v)),
            "--model" => o.model = Some(home(&v)),
            "--table" => o.table = Some(home(&v)),
            "--mtp" => o.mtp = Some(v.parse().unwrap_or_else(|_| die("--mtp"))),
            _ => die(&format!("unknown option {k}")),
        }
        i += 1;
    }
    o
}

fn die(msg: &str) -> ! {
    eprintln!("qwen4_dash_rs: {msg}");
    std::process::exit(2)
}

// ---------------------------------------------------------------- records
/// One finished request: the dash.jsonl record as a fixed struct (Python keeps a dict per record).
#[derive(Default, Clone)]
struct Rec {
    ts: Box<str>,
    path: Box<str>,
    stream: bool,
    status: Option<f64>,
    aborted: bool,
    prompt: Option<f64>,
    cached: Option<f64>,
    completion: Option<f64>,
    reasoning: Option<f64>,
    ttft: Option<f64>,
    gen_time: Option<f64>,
    total: Option<f64>,
    gen_tps: Option<f64>,
    e2e_tps: Option<f64>,
    prefill_tps: Option<f64>,
    px: [Option<f64>; 11],
    effort: Option<Box<str>>,
    think_budget: Option<f64>,
    think_hit: bool,
    prompt_from: Option<Box<str>>, // glm_server: "splice" (engine's own tokens) or "render" (re-tokenised history)
}

/// A JSON number the way Python wrote it: integers stay integers.
fn jn(x: Option<f64>) -> Value {
    match x {
        Some(v) if v.is_finite() && v.fract() == 0.0 && v.abs() < 9e15 => Value::from(v as i64),
        Some(v) if v.is_finite() => Value::from(v),
        _ => Value::Null,
    }
}

fn round(x: f64, d: i32) -> f64 {
    let m = 10f64.powi(d);
    (x * m).round() / m
}

fn num(v: Option<&Value>) -> Option<f64> {
    // _num(): float(str(x)), so numbers and numeric strings both count
    match v? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

impl Rec {
    fn to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("ts".into(), Value::from(&*self.ts));
        m.insert("path".into(), Value::from(&*self.path));
        m.insert("stream".into(), Value::from(self.stream));
        m.insert("status".into(), jn(self.status));
        m.insert("aborted".into(), Value::from(self.aborted));
        for (k, v) in [("prompt", self.prompt), ("cached", self.cached), ("completion", self.completion),
                       ("reasoning", self.reasoning), ("ttft", self.ttft), ("gen_time", self.gen_time), ("total", self.total),
                       ("gen_tps", self.gen_tps), ("e2e_tps", self.e2e_tps), ("prefill_tps", self.prefill_tps)] {
            m.insert(k.into(), jn(v));
        }
        for (i, (k, _)) in PX.iter().enumerate() {
            if self.px[i].is_some() {
                m.insert((*k).into(), jn(self.px[i]));
            }
        }
        if let Some(e) = &self.effort {
            m.insert("effort".into(), Value::from(&**e));
        }
        if self.think_budget.is_some() {
            m.insert("think_budget".into(), jn(self.think_budget));
        }
        if self.think_hit {
            m.insert("think_hit".into(), Value::from(1));
        }
        if let Some(p) = &self.prompt_from {
            m.insert("prompt_from".into(), Value::from(&**p));
        }
        Value::Object(m)
    }

    /// load_history(): one dash.jsonl line (any era of the format; unknown keys are dropped).
    fn from_json(j: &Value) -> Option<Rec> {
        let o = j.as_object()?;
        let s = |k: &str| o.get(k).and_then(|v| v.as_str()).unwrap_or("").into();
        let f = |k: &str| num(o.get(k));
        let mut px = [None; 11];
        for (i, (k, _)) in PX.iter().enumerate() {
            px[i] = f(k);
        }
        Some(Rec {
            ts: s("ts"), path: s("path"),
            stream: o.get("stream").and_then(|v| v.as_bool()).unwrap_or(false),
            status: f("status"),
            aborted: o.get("aborted").and_then(|v| v.as_bool()).unwrap_or(false),
            prompt: f("prompt"), cached: f("cached"), completion: f("completion"), reasoning: f("reasoning"),
            ttft: f("ttft"), gen_time: f("gen_time"), total: f("total"),
            gen_tps: f("gen_tps"), e2e_tps: f("e2e_tps"), prefill_tps: f("prefill_tps"), px,
            effort: o.get("effort").and_then(|v| v.as_str()).map(Into::into),
            think_budget: f("think_budget"),
            think_hit: o.get("think_hit").map(truthy).unwrap_or(false),
            prompt_from: o.get("prompt_from").and_then(|v| v.as_str()).map(Into::into),
        })
    }

    fn ok(&self) -> bool {
        self.status == Some(200.0) && !self.aborted
    }
}

/// Python truthiness of a JSON value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

// ---------------------------------------------------------------- shared state
struct Live {
    t0: Instant,
    first: Option<Instant>,
    events: u64,
    max_tokens: Value,
}

struct State {
    reqs: VecDeque<Rec>,
    inflight: HashMap<u64, Live>,
    hist: [VecDeque<Value>; 7],
    hw: Map<String, Value>,
    upstream: Map<String, Value>,
    engine: Map<String, Value>,
    static_: Value,
}

struct Shared {
    st: Mutex<State>,
    opts: Opts,
    ids: AtomicU64,
    last_view_ms: AtomicU64,
    switching_until: AtomicU64,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }
}

// ---------------------------------------------------------------- upstream client (http.client)
struct UpResp {
    status: u16,
    reason: String,
    headers: Vec<(String, String)>,
    body: BufReader<TcpStream>,
    chunked: bool,
    left: Option<u64>, // Content-Length remaining (None: read to EOF)
}

fn up_connect_to(host: &str, port: u16, timeout: Duration) -> std::io::Result<TcpStream> {
    let addr = (host, port).to_socket_addrs()?.next()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "upstream address"))?;
    let s = TcpStream::connect_timeout(&addr, timeout.min(Duration::from_secs(10)))?;
    s.set_read_timeout(Some(timeout))?;
    s.set_write_timeout(Some(timeout))?;
    s.set_nodelay(true)?;
    Ok(s)
}

fn up_request(o: &Opts, method: &str, path: &str, headers: &[(String, String)], body: &[u8], timeout: Duration)
              -> std::io::Result<UpResp> {
    up_request_to(&o.upstream_host, o.upstream_port, method, path, headers, body, timeout)
}

fn up_request_to(host: &str, port: u16, method: &str, path: &str, headers: &[(String, String)], body: &[u8], timeout: Duration)
                 -> std::io::Result<UpResp> {
    let mut s = up_connect_to(host, port, timeout)?;
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\n");
    for (k, v) in headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()));
    s.write_all(head.as_bytes())?;
    if !body.is_empty() {
        s.write_all(body)?;
    }
    let mut r = BufReader::with_capacity(16384, s);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.trim_end().splitn(3, ' ');
    let _ver = parts.next();
    let status: u16 = parts.next().and_then(|x| x.parse().ok())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad upstream status line"))?;
    let reason = parts.next().unwrap_or("").to_string();
    let mut hs = Vec::new();
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 { break; }
        let l = line.trim_end();
        if l.is_empty() { break; }
        if let Some((k, v)) = l.split_once(':') {
            hs.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let get = |n: &str| hs.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| v.clone());
    let chunked = get("transfer-encoding").map(|v| v.to_ascii_lowercase().contains("chunked")).unwrap_or(false);
    let left = if chunked || method == "HEAD" || status == 204 || status == 304 {
        if chunked { None } else { Some(0) }
    } else {
        get("content-length").and_then(|v| v.parse().ok())
    };
    Ok(UpResp { status, reason, headers: hs, body: r, chunked, left })
}

impl UpResp {
    /// Next piece of the decoded body (chunked framing removed), or empty at the end.
    fn read_piece(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.chunked {
            if self.left == Some(0) || self.left.is_none() {
                if self.left == Some(0) {
                    let mut crlf = String::new();
                    self.body.read_line(&mut crlf)?; // the CRLF after a chunk
                }
                let mut sz = String::new();
                if self.body.read_line(&mut sz)? == 0 { return Ok(0); }
                let n = u64::from_str_radix(sz.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
                if n == 0 {
                    self.chunked = false;
                    self.left = Some(0);
                    return Ok(0);
                }
                self.left = Some(n);
            }
            let want = (self.left.unwrap() as usize).min(buf.len());
            let n = self.body.read(&mut buf[..want])?;
            if n == 0 { return Ok(0); }
            self.left = Some(self.left.unwrap() - n as u64);
            return Ok(n);
        }
        match self.left {
            Some(0) => Ok(0),
            Some(l) => {
                let want = (l as usize).min(buf.len());
                let n = self.body.read(&mut buf[..want])?;
                self.left = Some(l - n as u64);
                Ok(n)
            }
            None => self.body.read(buf),
        }
    }

    fn header(&self, n: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| v.as_str())
    }
}

/// _get_json(): GET a JSON document from the upstream (short timeout).
fn get_json(o: &Opts, path: &str, timeout: Duration) -> Option<(u16, Value)> {
    let mut r = up_request(o, "GET", path, &[], b"", timeout).ok()?;
    let mut body = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = r.read_piece(&mut buf).ok()?;
        if n == 0 { break; }
        body.extend_from_slice(&buf[..n]);
        if body.len() > 4 << 20 { return None; }
    }
    let v = if body.is_empty() { json!({}) } else { serde_json::from_slice(&body).ok()? };
    Some((r.status, v))
}

// ---------------------------------------------------------------- stream parsing
#[derive(Default)]
struct Info {
    prompt: Option<f64>,
    completion: Option<f64>,
    cached: Option<f64>,
    reasoning: Option<f64>,
    ps5lm: Option<Map<String, Value>>,
}

/// merge_usage(): token usage out of OpenAI chat, Responses or Anthropic events.
fn merge_usage(t: &mut Info, obj: &Value) {
    let Some(o) = obj.as_object() else { return };
    let mut cands: Vec<&Value> = Vec::with_capacity(3);
    if let Some(u) = o.get("usage") { cands.push(u); }
    if let Some(u) = o.get("response").and_then(|r| r.as_object()).and_then(|r| r.get("usage")) { cands.push(u); }
    if let Some(u) = o.get("message").and_then(|r| r.as_object()).and_then(|r| r.get("usage")) { cands.push(u); }
    for u in cands {
        let Some(u) = u.as_object() else { continue };
        let nz = |k: &str| u.get(k).filter(|v| !v.is_null());
        if let Some(p) = nz("prompt_tokens").or_else(|| nz("input_tokens")) { t.prompt = num(Some(p)); }
        if let Some(c) = nz("completion_tokens").or_else(|| nz("output_tokens")) { t.completion = num(Some(c)); }
        let det = u.get("prompt_tokens_details").filter(|v| truthy(v))
            .or_else(|| u.get("input_tokens_details").filter(|v| truthy(v)));
        if let Some(c) = det.and_then(|d| d.as_object()).and_then(|d| d.get("cached_tokens")).filter(|v| !v.is_null()) {
            t.cached = num(Some(c));
        }
        if let Some(cr) = nz("cache_read_input_tokens") {
            t.cached = num(Some(cr));
            // Anthropic: input_tokens EXCLUDES the cache reads
            if let Some(it) = nz("input_tokens") {
                let cc = u.get("cache_creation_input_tokens").and_then(|v| num(Some(v))).unwrap_or(0.0);
                t.prompt = Some(num(Some(it)).unwrap_or(0.0) + num(Some(cr)).unwrap_or(0.0) + cc);
            }
        }
        let px = u.get("ps5lm").and_then(|v| v.as_object()).or_else(|| o.get("ps5lm").and_then(|v| v.as_object()));
        if let Some(px) = px.filter(|p| !p.is_empty()) {
            if let Some(r) = px.get("reused").filter(|v| !v.is_null()) {
                t.cached = num(Some(r)).map(|x| x.trunc());
            }
            t.ps5lm = Some(px.clone());
        }
        let cdet = u.get("completion_tokens_details").filter(|v| truthy(v))
            .or_else(|| u.get("output_tokens_details").filter(|v| truthy(v)));
        if let Some(r) = cdet.and_then(|d| d.as_object()).and_then(|d| d.get("reasoning_tokens")).filter(|v| !v.is_null()) {
            t.reasoning = num(Some(r));
        }
    }
}

/// is_token_event(): an SSE event that carries generated text, thinking or a tool call.
fn is_token_event(obj: &Value, raw: &[u8]) -> bool {
    if let Some(cs) = obj.get("choices").and_then(|c| c.as_array()) {
        for c in cs {
            if let Some(d) = c.get("delta") {
                for k in ["content", "reasoning_content", "reasoning", "tool_calls"] {
                    if d.get(k).map(truthy).unwrap_or(false) { return true; }
                }
            }
            if c.get("text").map(truthy).unwrap_or(false) { return true; }
        }
    }
    let ty = match obj.get("type") { Some(Value::String(s)) => s.as_str(), _ => "" };
    contains(raw, b"\"delta\"") && ty.ends_with("delta")
}

fn contains(h: &[u8], n: &[u8]) -> bool {
    h.windows(n.len()).any(|w| w == n)
}

/// normalize_effort(): Qwen4-35B-A3B's template accepts off | low | high | xhigh. Returns true if the request changed.
fn normalize_effort(req: &mut Map<String, Value>) -> bool {
    let Some(Value::String(effort)) = req.get("reasoning_effort") else { return false };
    let e = effort.to_lowercase();
    let out = match e.as_str() {
        "off" | "low" | "high" | "xhigh" => {
            if &e == effort { return false; }
            match e.as_str() { "off" => "off", "low" => "low", "high" => "high", _ => "xhigh" }
        }
        "none" | "false" | "0" => "off",
        "max" | "maximum" => "xhigh",
        "medium" => "high",
        "minimal" | "min" => "low",
        _ => "low",
    };
    req.insert("reasoning_effort".into(), Value::from(out));
    true
}

// ---------------------------------------------------------------- machine sampling
fn read(path: &str) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn readn(path: &str) -> Option<f64> {
    read(path)?.parse().ok()
}

/// gpu_sample(): k10temp = the Oberon APU die, nvme = the expert SSD, amdgpu GTT / VRAM-carve use.
fn gpu_sample(hw: &mut Map<String, Value>) {
    if let Ok(it) = fs::read_dir("/sys/class/hwmon") {
        for e in it.flatten() {
            let p = e.path();
            let name = read(&format!("{}/name", p.display())).unwrap_or_default();
            let Some(t) = readn(&format!("{}/temp1_input", p.display())) else { continue };
            match name.as_str() {
                "k10temp" => { hw.insert("soc_temp".into(), jn(Some(round(t / 1000.0, 1)))); }
                "nvme" => { hw.insert("nvme_temp".into(), jn(Some(round(t / 1000.0, 1)))); }
                _ => {}
            }
        }
    }
    let d = "/sys/class/drm/card0/device";
    for (k, f) in [("gtt_used", "mem_info_gtt_used"), ("gtt_total", "mem_info_gtt_total"),
                   ("vram_used", "mem_info_vram_used"), ("vram_total", "mem_info_vram_total")] {
        if let Some(v) = readn(&format!("{d}/{f}")) { hw.insert(k.into(), jn(Some(v))); }
    }
}

/// mem_sample(): the whole 16 GiB as the engine uses it (RAM + VRAM carve + ps5lowmem tier/swap).
fn mem_sample(hw: &mut Map<String, Value>) -> Option<()> {
    let mi = fs::read_to_string("/proc/meminfo").ok()?;
    let g = |k: &str| -> f64 {
        mi.lines().find_map(|l| {
            let (a, b) = l.split_once(':')?;
            (a == k).then(|| b.split_whitespace().next()?.parse::<f64>().ok()).flatten()
        }).map(|v| v * 1024.0).unwrap_or(0.0)
    };
    let d = "/sys/class/drm/card0/device";
    let vt = readn(&format!("{d}/mem_info_vram_total")).unwrap_or(0.0);
    let vu = readn(&format!("{d}/mem_info_vram_used")).unwrap_or(0.0);
    let lm = "/sys/module/ps5lowmem/parameters";
    let lt = readn(&format!("{lm}/size")).unwrap_or(0.0);
    let ltier = readn(&format!("{lm}/tier_bytes")).unwrap_or(0.0);
    let lswap = readn(&format!("{lm}/swap_mib")).unwrap_or(0.0) * 1048576.0;
    let (total, avail) = (g("MemTotal"), g("MemAvailable"));
    if total == 0.0 { return None; }
    let ram_used = total - avail;
    let hug = g("Hugetlb");
    for (k, v) in [("mem_total", total + vt + lt), ("mem_used", ram_used + vu + lt.min(ltier + lswap)),
                   ("ram_total", total), ("ram_used", ram_used), ("carve_total", vt), ("carve_used", vu),
                   ("lowmem_total", lt), ("lowmem_tier", ltier), ("lowmem_swap", lswap),
                   ("swap_used", g("SwapTotal") - g("SwapFree")), ("hugetlb", if hug != 0.0 { hug } else { g("Shmem") })] {
        hw.insert(k.into(), jn(Some(v)));
    }
    Some(())
}

/// read_cpu(): (idle + iowait, total) jiffies.
fn read_cpu() -> Option<(u64, u64)> {
    let s = fs::read_to_string("/proc/stat").ok()?;
    let v: Vec<u64> = s.lines().next()?.split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
    Some((v.get(3).copied().unwrap_or(0) + v.get(4).copied().unwrap_or(0), v.iter().sum()))
}

/// read_disk(): bytes read / written on whole disks (nvme*, sd* without partitions).
fn read_disk() -> Option<(u64, u64)> {
    let s = fs::read_to_string("/proc/diskstats").ok()?;
    let (mut rd, mut wr) = (0u64, 0u64);
    for l in s.lines() {
        let p: Vec<&str> = l.split_whitespace().collect();
        if p.len() < 10 { continue; }
        let n = p[2];
        let whole_nvme = n.starts_with("nvme") && !n[4..].contains('p');
        let whole_sd = n.starts_with("sd") && !n.ends_with(|c: char| c.is_ascii_digit());
        if whole_nvme || whole_sd {
            rd += p[5].parse::<u64>().unwrap_or(0);
            wr += p[9].parse::<u64>().unwrap_or(0);
        }
    }
    Some((rd * 512, wr * 512))
}

fn dir_size(path: &str) -> u64 {
    let mut total = 0;
    let mut stack = vec![std::path::PathBuf::from(path)];
    while let Some(p) = stack.pop() {
        let Ok(it) = fs::read_dir(&p) else { continue };
        for e in it.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() { stack.push(e.path()); } else if ft.is_file() {
                total += e.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    total
}

/// check_upstream(): /v1/models + /health (the engine's READY line).
fn check_upstream(o: &Opts) -> Map<String, Value> {
    let mut u = Map::new();
    let t = Duration::from_secs(2);
    match get_json(o, "/v1/models", t) {
        Some((status, body)) => {
            u.insert("ok".into(), Value::from(status == 200));
            let id = body.get("data").and_then(|d| d.get(0)).and_then(|d| d.get("id")).cloned().unwrap_or(Value::Null);
            u.insert("model".into(), id);
            u.insert("ctx".into(), Value::Null);
            if let Some((_, h)) = get_json(o, "/health", t) {
                let ctx = h.get("max_ctx").filter(|v| truthy(v)).and_then(|v| num(Some(v))).map(|x| x.trunc());
                u.insert("ctx".into(), jn(ctx));
                for k in ["slots", "pool_gib", "resident_gib", "mode", "mtp", "vision", "slot_ctx", "max_batch", "batch", "ablit"] {
                    u.insert(k.into(), h.get(k).cloned().unwrap_or(Value::Null));
                }
            } else {
                u.insert("ok".into(), Value::from(false));
            }
        }
        None => {
            u.insert("ok".into(), Value::from(false));
            u.insert("model".into(), Value::Null);
            u.insert("ctx".into(), Value::Null);
        }
    }
    u
}

/// check_metrics(): ps5lm /metrics (server totals, the engine's last request, its 'I' line).
fn check_metrics(o: &Opts) -> Map<String, Value> {
    let mut e = Map::new();
    let Some((_, m)) = get_json(o, "/metrics", Duration::from_secs(2)) else { return e };
    let line = m.get("engine").and_then(|v| v.as_str()).unwrap_or("");
    let eng: HashMap<&str, &str> = line.split_whitespace().skip(1).filter_map(|kv| kv.split_once('=')).collect();
    let empty = json!({});
    let args = m.get("args").filter(|v| truthy(v)).unwrap_or(&empty);
    let tot = m.get("totals").filter(|v| truthy(v)).unwrap_or(&empty);
    let last = m.get("last").filter(|v| truthy(v)).unwrap_or(&empty);
    let f = |s: Option<&&str>| s.and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
    let (hits, miss) = (f(eng.get("hits")), f(eng.get("misses")));
    let gpu_frac = match (num(last.get("gpu_ms")).or(Some(0.0)), num(last.get("tps")).or(Some(0.0))) {
        (Some(g), Some(t)) => Some((g * t / 1000.0).min(1.0)),
        _ => None,
    };
    let s = |k: &str| eng.get(k).map(|v| Value::from(*v)).unwrap_or(Value::Null);
    let a = |k: &str| args.get(k).cloned().unwrap_or(Value::Null);
    e.insert("pool_hit_pct".into(), if hits + miss > 0.0 { jn(Some(round(100.0 * hits / (hits + miss), 1))) } else { Value::Null });
    e.insert("gpu_frac".into(), jn(gpu_frac));
    e.insert("slots".into(), s("slots"));
    e.insert("reads".into(), s("reads"));
    e.insert("engine_requests".into(), s("requests"));
    for k in ["spec", "spec_gate", "pack", "bits", "predict", "mode", "resident_gib", "slot_ctx", "max_batch", "mtp_gate"] { e.insert(k.into(), a(k)); }
    if let Some(b) = m.get("batch") { e.insert("batch".into(), b.clone()); }
    if let Some(a) = m.get("ablit") { e.insert("ablit".into(), a.clone()); }
    let pack_str = args.get("pack").and_then(|v| v.as_str()).unwrap_or("");
    let active_target = detect_active_target(pack_str, "");
    if !active_target.is_empty() {
        e.insert("active_target".into(), Value::from(active_target));
    }
    let gt = tot.get("gen_tps").filter(|v| truthy(v)).and_then(|v| num(Some(v)));
    e.insert("gen_tps".into(), jn(gt.map(|x| round(x, 1))));
    let sa = last.get("spec_acc").filter(|v| truthy(v)).and_then(|v| num(Some(v)));
    e.insert("mtp_accept_pct".into(), jn(sa.map(|x| round(100.0 * x, 1))));
    e
}

/// live_state(): what the engine is doing right now, from the in-flight requests.
fn live_state(st: &State) -> Value {
    if st.inflight.is_empty() {
        return json!({"state": "idle", "queued": 0});
    }
    let now = Instant::now();
    let mut items: Vec<&Live> = st.inflight.values().collect();
    items.sort_by_key(|v| v.t0);
    let cur = items.iter().find(|v| v.first.is_some()).unwrap_or(&items[0]);
    let queued = items.len() - 1;
    let el = round((now - cur.t0).as_secs_f64(), 1);
    let Some(first) = cur.first else {
        return json!({"state": "reading", "queued": queued, "elapsed": el});
    };
    let gen_t = (now - first).as_secs_f64();
    let n = cur.events;
    let tps = if n > 1 && gen_t > 0.0 { jn(Some(round((n - 1) as f64 / gen_t, 1))) } else { Value::Null };
    json!({"state": "generating", "queued": queued, "generated": n, "max_tokens": cur.max_tokens, "tok_s": tps,
           "wait": round((first - cur.t0).as_secs_f64(), 2), "elapsed": el})
}

/// sampler(): one machine sample every --sample seconds while someone watches (10 s otherwise).
/// Unlike Python, all upstream HTTP and /proc reads happen with the lock released.
fn sampler(sh: Arc<Shared>) {
    let o = &sh.opts;
    let (mut last_cpu, mut last_disk, mut last_t) = (read_cpu(), read_disk(), epoch_s());
    let up = check_upstream(o);
    sh.lock().upstream = up;
    let mut tick: u64 = 0;
    loop {
        let watched = epoch_s() * 1000.0 - (sh.last_view_ms.load(Ordering::Relaxed) as f64) < 30_000.0
            || !sh.lock().inflight.is_empty();
        std::thread::sleep(Duration::from_secs_f64(if watched { o.sample } else { 10.0 }));
        let now = epoch_s();
        let dt = (now - last_t).max(1e-3);
        last_t = now;
        let mut hw = Map::new();
        gpu_sample(&mut hw);
        mem_sample(&mut hw);
        if let (Some(c), Some(l)) = (read_cpu(), last_cpu) {
            let dtot = c.1 as f64 - l.1 as f64;
            hw.insert("cpu".into(), if dtot > 0.0 { jn(Some(round(100.0 * (1.0 - (c.0 as f64 - l.0 as f64) / dtot), 1))) } else { Value::Null });
            last_cpu = Some(c);
        }
        if let (Some(d), Some(l)) = (read_disk(), last_disk) {
            hw.insert("disk_read_mb".into(), jn(Some(round((d.0 as f64 - l.0 as f64) / dt / 1e6, 1))));
            hw.insert("disk_write_mb".into(), jn(Some(round((d.1 as f64 - l.1 as f64) / dt / 1e6, 1))));
            last_disk = Some(d);
        }
        if let Some(l) = read("/proc/loadavg").and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok()) {
            hw.insert("load".into(), jn(Some(round(l, 2))));
        }
        let up = if tick % 3 == 0 { Some(check_upstream(o)) } else { None };
        let mut eng = check_metrics(o);
        tick += 1;

        let mut st = sh.lock();
        if let Some(u) = up { st.upstream = u; }
        if !eng.contains_key("active_target") {
            let up_model = st.upstream.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let detected = detect_active_target("", up_model);
            if !detected.is_empty() {
                eng.insert("active_target".into(), Value::from(detected));
            }
        }
        st.engine = eng;
        let busy = !st.inflight.is_empty();
        let gf = if busy { st.engine.get("gpu_frac").and_then(|v| v.as_f64()).unwrap_or(0.3) } else { 0.0 };
        hw.insert("gpu_frac".into(), jn(Some(round(gf, 2))));
        let cpu = hw.get("cpu").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let drd = hw.get("disk_read_mb").and_then(|v| v.as_f64()).unwrap_or(0.0);
        hw.insert("power_w".into(), jn(Some(round(P_BASE + P_GPU * gf + P_CPU * cpu / 100.0 + P_NVME * (drd / NVME_FULL_MBS).min(1.0), 1))));
        let live_tps = live_state(&st).get("tok_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
        for (i, src) in ["soc_temp", "nvme_temp", "mem_used", "cpu", "disk_read_mb", "", "power_w"].iter().enumerate() {
            let v = if i == 5 { jn(Some(live_tps)) } else { hw.get(*src).cloned().unwrap_or(Value::Null) };
            let q = &mut st.hist[i];
            q.push_back(v);
            if q.len() > HIST_LEN { q.pop_front(); }
        }
        st.hw = hw;
    }
}

/// load_static(): the About facts, read once.
fn load_static(o: &Opts) -> Value {
    let cmdline = read("/proc/cmdline").unwrap_or_default();
    let mut s = Map::new();
    s.insert("host".into(), Value::from(read("/proc/sys/kernel/hostname").unwrap_or_default()));
    s.insert("cpu_count".into(), Value::from(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)));
    s.insert("listen".into(), Value::from(format!("http://{}:{}", o.listen_host, o.listen_port)));
    s.insert("mtp".into(), o.mtp.map(Value::from).unwrap_or(Value::Null));
    s.insert("started".into(), Value::from(now_iso()));
    s.insert("gpu_name".into(), Value::from("AMD Oberon · GFX1013 (RDNA 2)"));
    s.insert("cus".into(), Value::from(if cmdline.contains("amdgpu.ps5_cu_unlock=3") { 40 } else { 36 }));
    s.insert("kernel".into(), Value::from(read("/proc/sys/kernel/osrelease").unwrap_or_default()));
    s.insert("ai_mode".into(), Value::from(!cmdline.contains("ps5lm.ai=0")));
    if let Some(c) = read("/proc/cpuinfo").and_then(|c| c.lines().find(|l| l.starts_with("model name"))
        .and_then(|l| l.split_once(':')).map(|(_, v)| v.trim().to_string())) {
        s.insert("cpu_name".into(), Value::from(c));
    }
    if let Some(m) = &o.model {
        let base = m.trim_end_matches('/').rsplit('/').next().unwrap_or("").to_string();
        s.insert("model_file".into(), Value::from(base));
        s.insert("model_bytes".into(), Value::from(dir_size(m)));
    }
    if let Some(t) = &o.table {
        s.insert("table_bytes".into(), Value::from(dir_size(t)));
    }
    if let Some(d) = &o.engine_dir {
        let out = std::process::Command::new("git").args(["log", "-1", "--format=%h · %cd", "--date=short"])
            .current_dir(d).output().ok().map(|x| String::from_utf8_lossy(&x.stdout).trim().to_string()).unwrap_or_default();
        s.insert("engine_commit".into(), Value::from(out));
    }
    Value::Object(s)
}

// ---------------------------------------------------------------- request records
/// record(): keep it (500 newest) and append it to dash.jsonl.
fn record(sh: &Shared, r: Rec) {
    let line = r.to_json().to_string();
    {
        let mut st = sh.lock();
        st.reqs.push_back(r);
        while st.reqs.len() > MAX_REQS { st.reqs.pop_front(); }
    }
    if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&sh.opts.log) {
        let _ = f.write_all(format!("{line}\n").as_bytes());
    }
}

/// load_history(): the newest 500 records of dash.jsonl, streamed (the file is never held whole).
fn load_history(o: &Opts) -> VecDeque<Rec> {
    let mut q = VecDeque::with_capacity(MAX_REQS + 1);
    let Ok(f) = fs::File::open(&o.log) else { return q };
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if let Some(r) = serde_json::from_str::<Value>(&line).ok().as_ref().and_then(Rec::from_json) {
            q.push_back(r);
            if q.len() > MAX_REQS { q.pop_front(); }
        }
    }
    q
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() { return None; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
}

const DEFAULT_MODELS_JSON: &str = include_str!("../../../../scripts/console/models.json");

fn valid_target_id(id: &str) -> bool {
    let mut cs = id.chars();
    let Some(first) = cs.next() else { return false };
    (first.is_ascii_lowercase() || first.is_ascii_digit())
        && id.len() <= 64
        && cs.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}

type ModelEntry = Map<String, Value>;

fn load_model_registry() -> (String, Vec<ModelEntry>) {
    let parse = |raw: &str| -> Option<(String, Vec<ModelEntry>)> {
        let v: Value = serde_json::from_str(raw).ok()?;
        let def = v.get("default_target").and_then(|x| x.as_str()).unwrap_or("qwen4-resident-k4").to_string();
        let list = v.get("models").and_then(|x| x.as_array())?.iter()
            .filter_map(|m| m.as_object().cloned()).collect();
        Some((def, list))
    };
    let manifest_path = home("~/ps5lm/src/scripts/console/models.json");
    let (mut def_target, mut models) = fs::read_to_string(&manifest_path).ok()
        .and_then(|s| parse(&s))
        .or_else(|| parse(DEFAULT_MODELS_JSON))
        .unwrap_or_else(|| ("qwen4-resident-k4".into(), Vec::new()));
    // Optional local-only override (gitignored, never committed to public repo)
    let local_path = home("~/.config/ps5lm/models.local.json");
    if let Ok(local_raw) = fs::read_to_string(&local_path) {
        if let Some((ldef, lmodels)) = parse(&local_raw) {
            if !ldef.is_empty() { def_target = ldef; }
            for lm in lmodels {
                let Some(lid) = lm.get("id").and_then(|x| x.as_str()) else { continue };
                if !valid_target_id(lid) { continue; }
                if let Some(slot) = models.iter_mut().find(|m| m.get("id").and_then(|x| x.as_str()) == Some(lid)) {
                    *slot = lm;
                } else {
                    models.push(lm);
                }
            }
        }
    }
    (def_target, models)
}

fn detect_active_target(pack_str: &str, model_str: &str) -> String {
    let (_, models) = load_model_registry();
    let m_low = model_str.to_ascii_lowercase();
    for m in &models {
        let Some(id) = m.get("id").and_then(|v| v.as_str()) else { continue };
        let Some(det) = m.get("detect").and_then(|v| v.as_object()) else { continue };
        if !pack_str.is_empty() {
            if let Some(ex) = det.get("pack_exact").and_then(|v| v.as_str()) {
                if pack_str == ex { return id.to_string(); }
            }
            if let Some(pre) = det.get("pack_prefix").and_then(|v| v.as_str()) {
                if pack_str.starts_with(pre) { return id.to_string(); }
            }
        }
        if !m_low.is_empty() {
            if let Some(sub) = det.get("model_contains").and_then(|v| v.as_str()) {
                if m_low.contains(&sub.to_ascii_lowercase()) { return id.to_string(); }
            }
        }
        if pack_str.is_empty() && m_low.is_empty() {
            if let Some(port) = det.get("tcp_port").and_then(|v| v.as_u64()).and_then(|p| u16::try_from(p).ok()) {
                let host = det.get("tcp_host").and_then(|v| v.as_str()).unwrap_or("127.0.0.1");
                if let Ok(mut addrs) = (host, port).to_socket_addrs() {
                    if let Some(addr) = addrs.next() {
                        if TcpStream::connect_timeout(&addr, Duration::from_millis(80)).is_ok() {
                            return id.to_string();
                        }
                    }
                }
            }
        }
    }
    String::new()
}

fn available_models() -> Value {
    let h = std::env::var("HOME").unwrap_or_else(|_| "/home/steam".into());
    let has = |rel: &str| {
        if rel.starts_with('/') { std::path::Path::new(rel).exists() }
        else { std::path::Path::new(&format!("{h}/{rel}")).exists() }
    };
    let (_, models) = load_model_registry();
    let out: Vec<Value> = models.into_iter().map(|mut m| {
        let mut missing: Vec<String> = Vec::new();
        if let Some(reqs) = m.get("requires").and_then(|v| v.as_array()) {
            for r in reqs {
                if let Some(p) = r.as_str() {
                    if !has(p) { missing.push(p.to_string()); }
                }
            }
        }
        if let Some(any_reqs) = m.get("requires_any").and_then(|v| v.as_array()) {
            if !any_reqs.is_empty() {
                let ok_any = any_reqs.iter().filter_map(|v| v.as_str()).any(has);
                if !ok_any {
                    let joined: Vec<&str> = any_reqs.iter().filter_map(|v| v.as_str()).collect();
                    missing.push(format!("one of: {}", joined.join(" | ")));
                }
            }
        }
        let avail = missing.is_empty();
        m.insert("available".into(), Value::from(avail));
        if !missing.is_empty() {
            m.insert("missing_files".into(), Value::Array(missing.into_iter().map(Value::from).collect()));
        }
        m.remove("requires");
        m.remove("requires_any");
        m.remove("detect");
        Value::Object(m)
    }).collect();
    Value::Array(out)
}

fn handle_switch(sh: &Shared, body: &[u8]) -> (u16, Vec<u8>) {
    let Ok(j) = serde_json::from_slice::<Value>(body) else {
        return (400, json!({"ok": false, "error": "request is not JSON"}).to_string().into_bytes());
    };
    let now_s = epoch_s() as u64;
    let until = sh.switching_until.load(Ordering::Relaxed);
    if until > now_s {
        return (409, json!({"ok": false, "error": format!("A model switch is already in progress ({}s remaining) — wait before switching again.", until - now_s)}).to_string().into_bytes());
    }
    let (def_target, _) = load_model_registry();
    let raw = j.get("target").and_then(|v| v.as_str()).unwrap_or("").trim();
    let target = if raw == "restart" {
        let st = sh.lock();
        st.engine.get("active_target").and_then(|v| v.as_str()).unwrap_or(&def_target).to_string()
    } else if valid_target_id(raw) {
        raw.to_string()
    } else {
        return (400, json!({"ok": false, "error": format!("invalid target: {raw}")}).to_string().into_bytes());
    };
    let models = available_models();
    let entry = models.as_array().and_then(|arr| {
        arr.iter().find(|m| m.get("id").and_then(|v| v.as_str()) == Some(target.as_str()))
    });
    let Some(entry) = entry else {
        return (400, json!({"ok": false, "error": format!("unknown target: {target}")}).to_string().into_bytes());
    };
    let avail = entry.get("available").and_then(|v| v.as_bool()).unwrap_or(false);
    if !avail {
        return (400, json!({"ok": false, "error": format!("target '{target}' is not installed on this PS5 (refusing to stop active engine)")}).to_string().into_bytes());
    }
    let timeout_s = entry.get("switch_timeout_s").and_then(|v| v.as_u64()).unwrap_or(35).clamp(15, 180);
    let script = home("~/ps5lm/src/scripts/console/model_switch.sh");
    if !std::path::Path::new(&script).exists() {
        return (500, json!({"ok": false, "error": format!("switch script not found: {script}")}).to_string().into_bytes());
    }
    let log = home("~/ps5lm/qwen4/switch.log");
    let cmd = format!("nohup bash '{script}' '{target}' >> '{log}' 2>&1 < /dev/null &");
    match std::process::Command::new("setsid")
        .args(["-f", "bash", "-c", &cmd])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        Ok(_) => {
            sh.switching_until.store(epoch_s() as u64 + timeout_s, Ordering::Relaxed);
            (202, json!({"ok": true, "target": target, "timeout_s": timeout_s}).to_string().into_bytes())
        }
        Err(e) => (500, json!({"ok": false, "error": format!("failed to launch switch: {e}")}).to_string().into_bytes()),
    }
}

/// stats(): the /api/stats document (the page's only data source; same shape as glm_dash.py).
fn stats(st: &State) -> Value {
    let recent = &st.reqs;
    let good: Vec<&Rec> = recent.iter().filter(|r| r.ok()).collect();
    let nz = |x: Option<f64>| x.unwrap_or(0.0);
    let read: f64 = good.iter().map(|r| (nz(r.prompt) - nz(r.cached)).max(0.0)).sum();
    let out: f64 = good.iter().map(|r| nz(r.completion)).sum();
    let p_time: f64 = good.iter().filter(|r| r.ttft.map(|t| t != 0.0).unwrap_or(false) && nz(r.prompt) - nz(r.cached) > 0.0)
        .map(|r| nz(r.ttft)).sum();
    let g_time: f64 = good.iter().filter(|r| r.completion.map(|c| c != 0.0).unwrap_or(false)).map(|r| nz(r.gen_time)).sum();
    let last50 = &good[good.len().saturating_sub(50)..];
    let last20 = &good[good.len().saturating_sub(20)..];
    let med = |f: fn(&Rec) -> Option<f64>| jn(median(last20.iter().filter_map(|r| f(r)).collect()).map(|x| round(x, 2)));
    let col = |f: &dyn Fn(&Rec) -> Value| Value::Array(last50.iter().map(|r| f(r)).collect());
    let pct = |x: Option<f64>| jn(x.map(|v| round(100.0 * v, 1)));
    let prompt_all: f64 = good.iter().map(|r| nz(r.prompt)).sum();
    let reused_all: f64 = good.iter().map(|r| nz(r.cached)).sum();
    let hist: Map<String, Value> = HIST_KEYS.iter().enumerate()
        .map(|(i, k)| ((*k).to_string(), Value::Array(st.hist[i].iter().cloned().collect()))).collect();
    let n = recent.len();
    json!({
        "now": now_iso(),
        "live": live_state(st),
        "upstream": st.upstream,
        "engine": st.engine,
        "hw": st.hw,
        "history": hist,
        "static": st.static_,
        "models": available_models(),
        "per_request": {
            "gen_tps": col(&|r| jn(r.gen_tps)), "prefill_tps": col(&|r| jn(r.prefill_tps)), "ttft": col(&|r| jn(r.ttft)),
            "hit_pct": col(&|r| pct(r.px[0])), "accept_pct": col(&|r| pct(r.px[4])),
            "reuse_pct": col(&|r| match r.prompt { Some(p) if p != 0.0 => jn(Some((100.0 * nz(r.cached) / p).round())), _ => Value::from(0) }),
        },
        "median_last20": {"gen_tps": med(|r| r.gen_tps), "ttft": med(|r| r.ttft), "prefill_tps": med(|r| r.prefill_tps)},
        "totals": {
            "requests": n, "read": jn(Some(read)), "reused": jn(Some(reused_all)),
            "reused_pct": if prompt_all != 0.0 { jn(Some((100.0 * reused_all / prompt_all).round())) } else { Value::Null },
            "output": jn(Some(out)), "since": recent.front().map(|r| Value::from(&*r.ts)).unwrap_or(Value::Null),
            "prefill_tps": if p_time > 0.0 { jn(Some(round(read / p_time, 1))) } else { Value::Null },
            "decode_tps": if g_time > 0.0 { jn(Some(round(out / g_time, 1))) } else { Value::Null },
        },
        "requests": Value::Array(recent.iter().rev().take(50).map(Rec::to_json).collect()),
    })
}

// ---------------------------------------------------------------- HTTP server (Handler)
struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, n: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| v.as_str())
    }
}

const MAX_BODY: usize = 64 << 20; // a 262k-token prompt with images stays far below this

fn api_error(path: &str, err_type: &str, code: &str, msg: &str) -> Vec<u8> {
    let body = if path.starts_with("/v1/messages") {
        json!({"type": "error", "error": {"type": err_type, "message": msg}})
    } else {
        json!({"error": {"message": msg, "type": err_type, "param": Value::Null, "code": code}})
    };
    body.to_string().into_bytes()
}

fn read_request(c: &mut TcpStream) -> Option<Request> {
    let mut r = BufReader::with_capacity(8192, c.try_clone().ok()?);
    let mut line = String::new();
    if r.read_line(&mut line).ok()? == 0 { return None; }
    let mut p = line.split_whitespace();
    let method = p.next()?.to_string();
    let path = p.next()?.to_string();
    let mut headers = Vec::new();
    let mut total = 0;
    loop {
        line.clear();
        let n = r.read_line(&mut line).ok()?;
        total += n;
        if n == 0 || total > 256 << 10 { return None; }
        let l = line.trim_end();
        if l.is_empty() { break; }
        if let Some((k, v)) = l.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    if headers.iter().any(|(k, v)| k.eq_ignore_ascii_case("expect") && v.to_ascii_lowercase().contains("100-continue")) {
        let _ = c.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    let is_chunked = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
    });
    let body = if is_chunked {
        let mut out = Vec::new();
        loop {
            let mut sz = String::new();
            if r.read_line(&mut sz).ok()? == 0 { break; }
            let Ok(n) = usize::from_str_radix(sz.trim().split(';').next().unwrap_or("0"), 16) else {
                let msg = api_error(&path, "invalid_request_error", "invalid_chunk", "Malformed chunked request body");
                send(c, 400, &msg, "application/json", "no-store", "");
                return None;
            };
            if n == 0 {
                let mut tr = String::new();
                loop {
                    tr.clear();
                    if r.read_line(&mut tr).unwrap_or(0) == 0 || tr.trim().is_empty() { break; }
                }
                break;
            }
            if out.len().saturating_add(n) > MAX_BODY {
                let msg = api_error(&path, "invalid_request_error", "request_too_large",
                    &format!("dash: request body exceeds the {} MB limit", MAX_BODY >> 20));
                send(c, 413, &msg, "application/json", "no-store", "");
                return None;
            }
            let old = out.len();
            out.resize(old + n, 0);
            if r.read_exact(&mut out[old..]).is_err() { return None; }
            let mut crlf = String::new();
            let _ = r.read_line(&mut crlf);
        }
        out
    } else {
        let len: usize = headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .and_then(|(_, v)| v.parse().ok()).unwrap_or(0);
        if len > MAX_BODY {
            let msg = api_error(&path, "invalid_request_error", "request_too_large",
                &format!("dash: request body of {} MB is over the {} MB limit (media in the chat history is re-sent with every request: rewind or start a new chat)", len >> 20, MAX_BODY >> 20));
            send(c, 413, &msg, "application/json", "no-store", "");
            return None;
        }
        let mut b = vec![0u8; len];
        r.read_exact(&mut b).ok()?;
        b
    };
    Some(Request { method, path, headers, body })
}

fn reason(code: u16) -> &'static str {
    match code {
        200 => "OK", 202 => "Accepted", 204 => "No Content", 304 => "Not Modified", 400 => "Bad Request",
        404 => "Not Found", 409 => "Conflict", 413 => "Payload Too Large", 500 => "Internal Server Error", 502 => "Bad Gateway",
        503 => "Service Unavailable", 504 => "Gateway Timeout", _ => "",
    }
}

/// _send(): one complete response, gzip only for the prebuilt page (Python also gzips /api/stats at level 5 per
/// poll; on the console that is CPU for nothing, the stats travel over the LAN).
fn send(c: &mut TcpStream, code: u16, body: &[u8], ctype: &str, cache: &str, extra: &str) {
    let head = format!("HTTP/1.1 {code} {}\r\nServer: qwen4_dash_rs\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: {cache}\r\n{extra}Connection: close\r\n\r\n", reason(code), body.len());
    let _ = c.write_all(head.as_bytes());
    let _ = c.write_all(body);
}

/// Optional local-only UI overlay (~/.config/ps5lm/ui_overlay.local.json) applied dynamically to PAGE.
/// Allows local customizations to survive public dashboard rebuilds without patching source files.
fn load_page_overlay() -> Option<(Vec<u8>, String)> {
    let cfg_dir = home("~/.config/ps5lm");
    let raw = fs::read_to_string(format!("{cfg_dir}/ui_overlay.local.json")).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    let patches = v.get("patches").and_then(|p| p.as_array())?;
    if patches.is_empty() { return None; }
    let mut html = String::from_utf8_lossy(PAGE).into_owned();
    let mut applied = 0usize;
    for p in patches {
        let Some(anchor) = p.get("anchor").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) else { continue };
        let content = if let Some(s) = p.get("content").and_then(|x| x.as_str()) {
            s.to_string()
        } else if let Some(rel) = p.get("file").and_then(|x| x.as_str()) {
            let fp = if rel.starts_with('/') { rel.to_string() } else { format!("{cfg_dir}/{rel}") };
            let Ok(s) = fs::read_to_string(&fp) else { continue };
            s
        } else {
            continue;
        };
        let Some(pos) = html.find(anchor) else { continue };
        let mode = p.get("mode").and_then(|x| x.as_str()).unwrap_or("before");
        match mode {
            "after" => html.insert_str(pos + anchor.len(), &content),
            "replace" => html.replace_range(pos..pos + anchor.len(), &content),
            _ => html.insert_str(pos, &content),
        }
        applied += 1;
    }
    if applied == 0 { return None; }
    let bytes = html.into_bytes();
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in &bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    Some((bytes, format!("\"local-{h:016x}\"")))
}

struct LocalProxy {
    prefix: String,
    host: String,
    port: u16,
    strip_prefix: bool,
    timeout_s: u64,
    offline_status: u16,
    offline_body: Vec<u8>,
}

/// Optional local-only reverse proxy routes (~/.config/ps5lm/proxies.local.json).
fn load_local_proxies() -> Vec<LocalProxy> {
    let raw = match fs::read_to_string(home("~/.config/ps5lm/proxies.local.json")) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else { return Vec::new() };
    let Some(arr) = v.get("proxies").and_then(|x| x.as_array()) else { return Vec::new() };
    let mut out = Vec::new();
    for item in arr {
        let Some(prefix) = item.get("prefix").and_then(|x| x.as_str()).filter(|s| s.starts_with('/')) else { continue };
        let Some(port) = item.get("port").and_then(|x| x.as_u64()).and_then(|p| u16::try_from(p).ok()) else { continue };
        let host = item.get("host").and_then(|x| x.as_str()).unwrap_or("127.0.0.1").to_string();
        let strip_prefix = item.get("strip_prefix").and_then(|x| x.as_bool()).unwrap_or(false);
        let timeout_s = item.get("timeout_s").and_then(|x| x.as_u64()).unwrap_or(600).clamp(5, 3600);
        let offline_status = item.get("offline_status").and_then(|x| x.as_u64()).and_then(|c| u16::try_from(c).ok()).unwrap_or(503);
        let offline_body = match item.get("offline_body") {
            Some(Value::String(s)) => s.as_bytes().to_vec(),
            Some(other) => other.to_string().into_bytes(),
            None => json!({"ok": false, "status": "offline", "error": "Local service is not running"}).to_string().into_bytes(),
        };
        out.push(LocalProxy { prefix: prefix.to_string(), host, port, strip_prefix, timeout_s, offline_status, offline_body });
    }
    out
}

fn proxy_local(c: &mut TcpStream, req: &Request, path: &str) -> bool {
    let proxies = load_local_proxies();
    let Some(route) = proxies.iter().find(|r| {
        path.starts_with(&r.prefix) || path == r.prefix.trim_end_matches('/')
    }) else { return false };
    let up_path = if route.strip_prefix {
        let base = route.prefix.trim_end_matches('/');
        let rest = req.path.strip_prefix(base).unwrap_or(&req.path);
        if rest.is_empty() || rest.starts_with('?') { format!("/{rest}") } else { rest.to_string() }
    } else {
        req.path.clone()
    };
    let headers: Vec<(String, String)> = req.headers.iter()
        .filter(|(k, _)| !HOP.iter().any(|h| k.eq_ignore_ascii_case(h))).cloned().collect();
    match up_request_to(&route.host, route.port, &req.method, &up_path, &headers, &req.body, Duration::from_secs(route.timeout_s)) {
        Err(e) => {
            match e.kind() {
                std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotConnected => {
                    send(c, route.offline_status, &route.offline_body, "application/json", "no-store", "");
                }
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => {
                    let msg = json!({"ok": false, "error": format!("Local service timed out: {e}")}).to_string();
                    send(c, 504, msg.as_bytes(), "application/json", "no-store", "");
                }
                _ => {
                    let msg = json!({"ok": false, "error": format!("Local service unreachable: {e}")}).to_string();
                    send(c, 502, msg.as_bytes(), "application/json", "no-store", "");
                }
            }
        }
        Ok(mut r) => {
            let mut head = format!("HTTP/1.1 {} {}\r\n", r.status, r.reason);
            let mut has_cors = false;
            for (k, v) in &r.headers {
                if k.eq_ignore_ascii_case("access-control-allow-origin") { has_cors = true; }
                if !HOP.iter().any(|h| k.eq_ignore_ascii_case(h)) {
                    head.push_str(&format!("{k}: {v}\r\n"));
                }
            }
            if !has_cors {
                head.push_str("Access-Control-Allow-Origin: *\r\n");
            }
            head.push_str("Connection: close\r\n\r\n");
            if c.write_all(head.as_bytes()).is_ok() {
                let mut buf = vec![0u8; 16384];
                loop {
                    let n = match r.read_piece(&mut buf) { Ok(0) | Err(_) => break, Ok(n) => n };
                    if c.write_all(&buf[..n]).is_err() { break; }
                }
            }
        }
    }
    let _ = c.shutdown(Shutdown::Both);
    unsafe { malloc_trim(0) };
    true
}

fn handle(sh: Arc<Shared>, mut c: TcpStream) {
    let _ = c.set_read_timeout(Some(Duration::from_secs(300)));
    let _ = c.set_write_timeout(Some(Duration::from_secs(120)));
    let _ = c.set_nodelay(true);
    let Some(req) = read_request(&mut c) else { return };
    let path = req.path.split('?').next().unwrap_or("").to_string();
    if req.method == "OPTIONS" {
        send(&mut c, 204, b"", "text/plain", "max-age=86400", "");
        return;
    }
    if req.method == "GET" {
        match path.as_str() {
            "/" | "/dashboard" => {
                if let Some((body, etag)) = load_page_overlay() {
                    if req.header("if-none-match") == Some(etag.as_str()) {
                        let h = format!("HTTP/1.0 304 Not Modified\r\nETag: {etag}\r\nConnection: close\r\n\r\n");
                        let _ = c.write_all(h.as_bytes());
                    } else {
                        send(&mut c, 200, &body, "text/html; charset=utf-8", "no-cache", &format!("ETag: {etag}\r\n"));
                    }
                } else if req.header("if-none-match") == Some(PAGE_ETAG) {
                    let h = format!("HTTP/1.0 304 Not Modified\r\nETag: {PAGE_ETAG}\r\nConnection: close\r\n\r\n");
                    let _ = c.write_all(h.as_bytes());
                } else if req.header("accept-encoding").map(|v| v.contains("gzip")).unwrap_or(false) {
                    send(&mut c, 200, PAGE_GZ, "text/html; charset=utf-8", "no-cache",
                         &format!("ETag: {PAGE_ETAG}\r\nContent-Encoding: gzip\r\n"));
                } else {
                    send(&mut c, 200, PAGE, "text/html; charset=utf-8", "no-cache", &format!("ETag: {PAGE_ETAG}\r\n"));
                }
                return;
            }
            "/api/stats" => {
                sh.last_view_ms.store((epoch_s() * 1000.0) as u64, Ordering::Relaxed);
                let body = { let st = sh.lock(); serde_json::to_vec(&stats(&st)).unwrap_or_default() };
                send(&mut c, 200, &body, "application/json", "no-store", "");
                return;
            }
            "/licenses" => { send(&mut c, 200, LICENSES.as_bytes(), "text/plain; charset=utf-8", "max-age=86400", ""); return; }
            "/favicon.ico" => { send(&mut c, 204, b"", "image/x-icon", "max-age=86400", ""); return; }
            // the page offers the web tools only when this dash runs them (glm_dash.py: proxied -> 404)
            "/api/models" => {
                let (def_target, _) = load_model_registry();
                let body = json!({"default_target": def_target, "models": available_models()}).to_string();
                send(&mut c, 200, body.as_bytes(), "application/json", "no-store", "");
                return;
            }
            "/api/tools" => { send(&mut c, 200, json!({"tools": tools::NAMES}).to_string().as_bytes(), "application/json", "no-store", ""); return; }
            _ => {}
        }
    }
    if req.method == "POST" && path == "/api/tool" {
        let (code, body) = tools::handle(&req.body);
        send(&mut c, code, &body, "application/json", "no-store", "");
        drop(req);
        unsafe { malloc_trim(0) }; // a fetched page is up to 4 MB transiently
        return;
    }
    if req.method == "POST" && path == "/api/switch" {
        let (code, body) = handle_switch(&sh, &req.body);
        send(&mut c, code, &body, "application/json", "no-store", "");
        return;
    }
    if proxy_local(&mut c, &req, &path) {
        return;
    }
    proxy(&sh, c, req);
}

/// Handler.proxy(): forward everything else to glm_server, stream it back, record tracked requests.
fn proxy(sh: &Shared, mut c: TcpStream, mut req: Request) {
    let o = &sh.opts;
    let (mut stream, mut max_tokens) = (false, Value::Null);
    let is_post = req.method == "POST";
    if !req.body.is_empty() && is_post {
        if let Ok(Value::Object(mut j)) = serde_json::from_slice::<Value>(&req.body) {
            stream = j.get("stream").map(truthy).unwrap_or(false);
            max_tokens = ["max_tokens", "max_completion_tokens", "max_output_tokens"].iter()
                .find_map(|k| j.get(*k).filter(|v| truthy(v)).cloned()).unwrap_or(Value::Null);
            let p = req.path.as_str();
            let mut changed = (p.starts_with("/v1/chat/completions") || p.starts_with("/v1/responses") || p.starts_with("/v1/messages"))
                && normalize_effort(&mut j);
            // ask for token usage in streams so stats work; harmless to clients
            if stream && p.starts_with("/v1/chat/completions") && !j.contains_key("stream_options") {
                j.insert("stream_options".into(), json!({"include_usage": true}));
                changed = true;
            }
            if changed {
                req.body = serde_json::to_vec(&Value::Object(j)).unwrap_or(req.body);
            }
        }
    }
    let headers: Vec<(String, String)> = req.headers.iter()
        .filter(|(k, _)| !HOP.iter().any(|h| k.eq_ignore_ascii_case(h))).cloned().collect();
    let tracked = is_post && TRACKED.iter().any(|t| req.path.starts_with(t));
    let rid = sh.ids.fetch_add(1, Ordering::Relaxed);
    let t0 = Instant::now();
    if tracked {
        sh.lock().inflight.insert(rid, Live { t0, first: None, events: 0, max_tokens: max_tokens.clone() });
    }
    let status: u16;
    let (mut info, mut aborted) = (Info::default(), false);
    let mut first: Option<Instant> = None;
    match up_request(o, &req.method, &req.path, &headers, &req.body, Duration::from_secs(o.timeout)) {
        Err(e) => {
            let switching = sh.switching_until.load(Ordering::Relaxed) > epoch_s() as u64;
            let (code, etype, ecode, msg, extra) = match e.kind() {
                std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotConnected => {
                    let m = if switching {
                        "PS5 engine is switching models — retry in a few seconds.".to_string()
                    } else {
                        "PS5 engine is starting or temporarily offline — retry in a few seconds.".to_string()
                    };
                    (503u16, "overloaded_error", "service_unavailable", m, "Retry-After: 5\r\n")
                }
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => {
                    (504u16, "timeout_error", "gateway_timeout", format!("PS5 engine timed out waiting for response: {e}"), "")
                }
                _ => {
                    (502u16, "api_error", "bad_gateway", format!("PS5 engine server unreachable: {e}"), "")
                }
            };
            status = code;
            let body = api_error(&req.path, etype, ecode, &msg);
            send(&mut c, code, &body, "application/json", "no-store", extra);
        }
        Ok(mut r) => {
            status = r.status;
            req.body = Vec::new(); // the prompt is sent; free it before a long generation
            let mut head = format!("HTTP/1.1 {} {}\r\n", r.status, r.reason);
            let mut has_cors = false;
            for (k, v) in &r.headers {
                if k.eq_ignore_ascii_case("access-control-allow-origin") { has_cors = true; }
                if !HOP.iter().any(|h| k.eq_ignore_ascii_case(h)) {
                    head.push_str(&format!("{k}: {v}\r\n"));
                }
            }
            if !has_cors {
                head.push_str("Access-Control-Allow-Origin: *\r\n");
            }
            head.push_str("Connection: close\r\n\r\n");
            let is_sse = r.header("content-type").map(|v| v.contains("text/event-stream")).unwrap_or(false);
            if c.write_all(head.as_bytes()).is_err() { aborted = true; }
            let mut buf = vec![0u8; 16384];
            let mut line: Vec<u8> = Vec::new();
            let mut whole: Vec<u8> = Vec::new();
            while !aborted {
                let n = match r.read_piece(&mut buf) { Ok(0) | Err(_) => break, Ok(n) => n };
                if c.write_all(&buf[..n]).is_err() {
                    aborted = true; // client hung up; dropping the upstream socket stops generation
                    break;
                }
                if !tracked { continue; }
                if !is_sse {
                    if whole.len() < 32 << 20 { whole.extend_from_slice(&buf[..n]); }
                    continue;
                }
                line.extend_from_slice(&buf[..n]);
                let mut start = 0;
                while let Some(nl) = line[start..].iter().position(|&b| b == b'\n') {
                    let l = trim(&line[start..start + nl]);
                    start += nl + 1;
                    let Some(data) = l.strip_prefix(b"data:") else { continue };
                    let data = trim(data);
                    if data == b"[DONE]" { continue; }
                    let Ok(obj) = serde_json::from_slice::<Value>(data) else { continue };
                    merge_usage(&mut info, &obj);
                    if is_token_event(&obj, data) {
                        let mut st = sh.lock();
                        if let Some(lv) = st.inflight.get_mut(&rid) {
                            lv.events += 1;
                            if lv.first.is_none() { lv.first = Some(Instant::now()); first = lv.first; }
                        }
                    }
                }
                line.drain(..start);
            }
            if tracked && !whole.is_empty() {
                if let Ok(v) = serde_json::from_slice::<Value>(&whole) { merge_usage(&mut info, &v); }
            }
        }
    }
    let _ = c.shutdown(Shutdown::Both);
    if tracked { sh.lock().inflight.remove(&rid); }
    if tracked {
        let t_end = Instant::now();
        let total = (t_end - t0).as_secs_f64();
        let (completion, prompt) = (info.completion, info.prompt);
        let cached = info.cached.filter(|&c| c != 0.0).unwrap_or(0.0);
        let ttft = first.map(|f| (f - t0).as_secs_f64());
        let gen_time = first.map(|f| (t_end - f).as_secs_f64());
        let px = info.ps5lm.as_ref();
        let pxv = |k: &str| px.and_then(|p| p.get(k)).filter(|v| !v.is_null() && v.as_str() != Some(""));
        let mut pxa = [None; 11];
        for (i, (_, src)) in PX.iter().enumerate() {
            pxa[i] = pxv(src).and_then(|v| num(Some(v)));
        }
        let c1 = completion.unwrap_or(0.0);
        let p1 = prompt.unwrap_or(0.0);
        let rec = Rec {
            ts: now_iso().into(), path: req.path.into(), stream, status: Some(status as f64), aborted,
            prompt, cached: Some(cached), completion, reasoning: info.reasoning,
            ttft: ttft.map(|t| round(t, 2)),
            gen_time: gen_time.filter(|&g| g != 0.0).map(|g| round(g, 2)),
            total: Some(round(total, 2)),
            gen_tps: match gen_time { Some(g) if c1 > 1.0 && g > 0.0 => Some(round((c1 - 1.0) / g, 1)), _ => None },
            e2e_tps: if c1 != 0.0 && total > 0.0 { Some(round(c1 / total, 1)) } else { None },
            // only with the final usage (it carries ps5lm): an aborted Anthropic stream has just message_start's
            // input_tokens with the reuse still unknown (logged 183,096 tok/s "prefill" rates)
            prefill_tps: match ttft {
                Some(t) if p1 != 0.0 && t > 0.0 && p1 - cached > 0.0 && px.is_some() => Some(round((p1 - cached) / t, 1)),
                _ => None,
            },
            px: pxa,
            effort: pxv("effort").map(|v| match v { Value::String(s) => s.as_str().into(), x => x.to_string().into() }),
            think_budget: pxv("think_budget").and_then(|v| num(Some(v))),
            think_hit: px.and_then(|p| p.get("think_budget_hit")).map(truthy).unwrap_or(false),
            prompt_from: pxv("prompt_from").map(|v| match v { Value::String(s) => s.as_str().into(), x => x.to_string().into() }),
        };
        record(sh, rec);
    }
    drop(info);
    unsafe { malloc_trim(0) }; // give a long prompt's buffers back to the console (S34: front-end arenas)
}

fn trim(b: &[u8]) -> &[u8] {
    let s = b.iter().position(|c| !c.is_ascii_whitespace()).unwrap_or(b.len());
    let e = b.iter().rposition(|c| !c.is_ascii_whitespace()).map(|i| i + 1).unwrap_or(s);
    &b[s..e.max(s)]
}

fn main() {
    unsafe { mallopt(M_ARENA_MAX, 1) }; // one arena: connection threads must not each keep freed memory
    let opts = parse_opts();
    let listener = TcpListener::bind((opts.listen_host.as_str(), opts.listen_port))
        .unwrap_or_else(|e| die(&format!("cannot listen on {}:{}: {e}", opts.listen_host, opts.listen_port)));
    let st = State {
        reqs: load_history(&opts),
        inflight: HashMap::new(),
        hist: std::array::from_fn(|_| VecDeque::with_capacity(HIST_LEN + 1)),
        hw: Map::new(),
        upstream: Map::from_iter([("ok".to_string(), Value::from(false)), ("model".to_string(), Value::Null), ("ctx".to_string(), Value::Null)]),
        engine: Map::new(),
        static_: load_static(&opts),
    };
    println!("qwen4_dash_rs: monitor + chat on http://{}:{} -> http://{}:{} (history {}: {} requests)",
             opts.listen_host, opts.listen_port, opts.upstream_host, opts.upstream_port, opts.log, st.reqs.len());
    let sh = Arc::new(Shared { st: Mutex::new(st), opts, ids: AtomicU64::new(1), last_view_ms: AtomicU64::new(0), switching_until: AtomicU64::new(0) });
    {
        let sh = sh.clone();
        std::thread::Builder::new().name("sampler".into()).stack_size(256 << 10).spawn(move || sampler(sh)).unwrap();
    }
    for c in listener.incoming() {
        let Ok(c) = c else { continue };
        let sh = sh.clone();
        // one thread per connection, as ThreadingHTTPServer; 256 KiB stacks (serde_json caps nesting at 128)
        if std::thread::Builder::new().stack_size(256 << 10).spawn(move || handle(sh, c)).is_err() {
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_matches_python() {
        let cases = [("none", Some("off")), ("off", None), ("low", None), ("high", None), ("xhigh", None), ("HIGH", Some("high")),
                     ("max", Some("xhigh")), ("maximum", Some("xhigh")), ("medium", Some("high")), ("minimal", Some("low")),
                     ("min", Some("low")), ("default", Some("low")), ("weird", Some("low"))];
        for (e, want) in cases {
            let mut m = Map::new();
            m.insert("reasoning_effort".into(), Value::from(e));
            let changed = normalize_effort(&mut m);
            assert_eq!(changed, want.is_some(), "{e}");
            assert_eq!(m["reasoning_effort"].as_str().unwrap(), want.unwrap_or(e), "{e}");
        }
        let mut m = Map::new();
        m.insert("reasoning_effort".into(), Value::from(3));
        assert!(!normalize_effort(&mut m));
    }

    #[test]
    fn usage_anthropic_and_ps5lm() {
        let mut t = Info::default();
        merge_usage(&mut t, &json!({"type": "message_delta", "usage": {"input_tokens": 10, "cache_read_input_tokens": 90,
            "output_tokens": 7, "ps5lm": {"reused": 88, "hit": 0.9, "effort": "low", "think_budget": 1024, "think_budget_hit": true}}}));
        assert_eq!(t.prompt, Some(100.0));
        assert_eq!(t.cached, Some(88.0));
        assert_eq!(t.completion, Some(7.0));
        assert!(t.ps5lm.is_some());
        let mut t = Info::default();
        merge_usage(&mut t, &json!({"usage": {"prompt_tokens": 5, "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 2}, "completion_tokens_details": {"reasoning_tokens": 1}}}));
        assert_eq!((t.prompt, t.completion, t.cached, t.reasoning), (Some(5.0), Some(3.0), Some(2.0), Some(1.0)));
    }

    #[test]
    fn token_events() {
        assert!(is_token_event(&json!({"choices": [{"delta": {"content": "hi"}}]}), b""));
        assert!(!is_token_event(&json!({"choices": [{"delta": {"content": ""}}]}), b""));
        assert!(is_token_event(&json!({"choices": [{"delta": {"reasoning_content": "x"}}]}), b""));
        let raw = br#"{"type":"content_block_delta","delta":{"text":"a"}}"#;
        assert!(is_token_event(&serde_json::from_slice(raw).unwrap(), raw));
        assert!(!is_token_event(&json!({"type": "message_start"}), b"{}"));
    }

    #[test]
    fn record_roundtrip() {
        let line = r#"{"ts":"2026-11-20T13:31:12","path":"/v1/messages","stream":true,"status":200,"aborted":false,"prompt":1200,"cached":1000,"completion":50,"reasoning":null,"ttft":2.5,"gen_time":4.1,"total":6.6,"gen_tps":12.2,"e2e_tps":7.6,"prefill_tps":80.5,"hit":0.91,"spec_acc":0.6,"effort":"low","think_budget":1024,"think_hit":1,"prompt_from":"splice"}"#;
        let v: Value = serde_json::from_str(line).unwrap();
        let r = Rec::from_json(&v).unwrap();
        assert!(r.think_hit && r.ok());
        assert_eq!(r.to_json(), v);
    }
}
