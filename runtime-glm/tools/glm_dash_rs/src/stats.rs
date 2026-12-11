// stats.rs — options, the shared store (fixed-size records), sampling and the JSON output writer.
//
// Footprint choices: history is three VecDeque pages of fixed structs (84 B) rather than parsed dict trees; the
// record carries only the fields the page shows. Everything is behind one Mutex.

use std::collections::VecDeque;
use std::fs;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

use serde_json::json;
use serde_json::Value;

pub const MAX_REQS: usize = 500;
pub const HIST_LEN: usize = 90;

#[derive(Clone, Copy, Default, PartialEq)]
pub struct Options<'a> {
    pub listen_host: &'a str,
    pub listen_port: u16,
    pub upstream: &'a str,
    pub log: Option<&'a str>,
    pub timeout: u64,
    pub sample: f64,
    pub engine_dir: Option<&'a str>,
    pub model: Option<&'a str>,
    pub mtp: Option<u32>,
}

#[derive(Clone, Copy)]
pub struct Req {
    pub ts: i64,
    pub path: u8,            // channel index: 0 chat, 1 text, 2 responses, 3 messages
    pub status: u16,
    pub aborted: bool,
    pub prompt: u32,
    pub cached: u32,
    pub completion: u32,
    pub reasoning: u32,
    pub ttft_ms: u32,
    pub gen_ms: u32,
    pub total_ms: u32,
    pub hit: Option<f32>,
    pub reads_per_tok: Option<f32>,
    pub spec_acc: Option<f32>,
    pub effort: Option<String>,
    pub think_budget: Option<u32>,
    pub think_hit: bool,
    pub engine_tps: Option<f32>,
}

pub const CHANNEL: [&str; 4] = ["chat", "text", "responses", "messages"];

pub struct Inflight {
    pub first: Option<Instant>,
    pub events: u32,
    pub max_tokens: u32,
}

#[derive(Default)]
pub struct Hw {
    pub soc_temp: Option<f32>, pub nvme_temp: Option<f32>,
    pub mem_used: Option<u64>, pub mem_total: Option<u64>, pub ram_total: Option<u64>,
    pub ram_used: Option<u64>, pub carve_used: Option<u64>, pub carve_total: Option<u64>,
    pub lowmem_tier: Option<u64>, pub lowmem_swap: Option<u64>, pub hugetlb: Option<u64>,
    pub cpu: Option<f32>, pub load: Option<f32>, pub disk_read_mb: Option<f32>,
    pub disk_write_mb: Option<f32>, pub power_w: Option<f32>, pub gpu_frac: Option<f32>,
}

pub struct Engine {
    pub ok: bool, pub model: Option<String>, pub ctx: Option<u32>, pub slots: Option<u32>,
    pub pool_gib: Option<f32>, pub resident_gib: Option<f32>, pub pool_hit_pct: Option<f32>,
    pub spec: Option<u8>, pub spec_gate: Option<f32>, pub pack: Option<String>, pub bits: Option<u8>,
    pub mtp_accept_pct: Option<f32>, pub gpu_frac: Option<f32>,
}

pub struct Static {
    pub host: String, pub cpu_count: Option<u32>, pub listen: String,
    pub started: Option<i64>, pub gpu_name: Option<String>, pub cus: u32,
    pub kernel: Option<String>, pub ai_mode: bool, pub cpu_name: Option<String>,
    pub model_file: Option<String>, pub model_bytes: Option<u64>, pub engine_commit: Option<String>,
    pub mtp: Option<u32>,
}

pub struct Store {
    pub reqs: VecDeque<Req>,
    pub inflight: Vec<Inflight>,
    pub hist: [VecDeque<Option<u64>>; 5],
    pub hw: Hw,
    pub engine: Engine,
    pub static_: Static,
    pub artifact_ids: Vec<usize>,
}

impl Store {
    pub fn new(opts: Options) -> Store {
        Store {
            reqs: VecDeque::with_capacity(MAX_REQS),
            inflight: Vec::with_capacity(8),
            hist: [
                VecDeque::with_capacity(HIST_LEN),
                VecDeque::with_capacity(HIST_LEN),
                VecDeque::with_capacity(HIST_LEN),
                VecDeque::with_capacity(HIST_LEN),
                VecDeque::with_capacity(HIST_LEN),
            ],
            hw: Hw::default(),
            engine: Engine::default(),
            static_: Static::load(opts),
            started: Instant::now(),
        }
    }

    pub fn add_req(&mut self, r: Req) {
        self.reqs.push_back(r);
        if self.reqs.len() > MAX_REQS { self.reqs.pop_front(); }
    }

    pub fn load_history(&mut self, opts: Options) {
        let Some(log) = opts.log else { return };
        let Ok(f) = fs::File::open(log) else { return };
        let mut lines: Vec<String> = Vec::new();
        use std::io::BufRead;
        let reader = std::io::BufReader::new(f);
        for l in reader.lines().flatten().take(MAX_REQS) { lines.push(l) }
        let tail = if lines.len() > MAX_REQS { &lines[lines.len() - MAX_REQS..] } else { &lines[..] };
        for l in tail {
            if let Ok(r) = parse_line(l) { self.reqs.push_back(r) }
        }
    }

    pub fn add_hist(&mut self, idx: usize, v: Option<u64>) {
        let q = &mut self.hist[idx];
        q.push_back(v);
        if q.len() > HIST_LEN { q.pop_front(); }
    }
}

fn parse_line(l: &str) -> Option<Req> {
    let Ok(j) = serde_json::from_str::<Value>(l) else { return None };
    let mut r = Req::default();
    r.ts = epoch(j.get("ts"));
    r.path = channel_index(j.get("path").and_then(|v| v.as_str()));
    r.status = u32_of(j.get("status")) as u16;
    r.aborted = j.get("aborted").map(|v| v.as_bool().unwrap_or(false)).unwrap_or(false);
    r.prompt = u32_of(j.get("prompt"));
    r.cached = u32_of(j.get("cached"));
    r.completion = u32_of(j.get("completion"));
    r.reasoning = u32_of(j.get("reasoning"));
    r.ttft_ms = ms_of(j.get("ttft"));
    r.gen_ms = ms_of(j.get("gen_time"));
    r.total_ms = ms_of(j.get("total"));
    r.hit = f32_of(j.get("hit"));
    r.reads_per_tok = f32_of(j.get("reads_per_tok"));
    r.spec_acc = f32_of(j.get("spec_acc"));
    r.effort = j.get("effort").map(|v| v.as_str().unwrap_or("").to_string());
    r.think_budget = j.get("think_budget").and_then(|v| v.as_u64()).map(|v| v as u32);
    r.think_hit = j.get("think_hit").map(|v| v.as_bool().unwrap_or(false)).unwrap_or(false);
    r.engine_tps = f32_of(j.get("engine_tps"));
    Some(r)
}

fn epoch(v: Option<&Value>) -> i64 {
    let Some(v) = v else { return epoch_now() };
    let Some(s) = v.as_str() else { return epoch_now() };
    parse_iso(s)
}

fn channels_of(c: &str) -> u8 {
    channel_index(Some(c))
}

fn channel_index(c: Option<&str>) -> u8 {
    let base = c.unwrap_or("").split('?').next().unwrap_or("");
    for (i, ch) in CHANNEL.iter().enumerate() {
        if base == format!("{}/{}", "/v1", ch) { return i as u8 }
    }
    0
}

fn u32_of(v: Option<&Value>) -> u32 {
    let Some(v) = v else { return 0 };
    if v.is_number() { v.as_u64().unwrap_or(0) as u32 } else { v.as_str().map(|s| s.trim().parse().unwrap_or(0)).unwrap_or(0) }
}

fn f32_of(v: Option<&Value>) -> Option<f32> {
    let v = v?;
    if v.is_number() { Some(v.as_f64().unwrap_or(0.0) as f32) } else { v.as_str().map(|s| s.trim().parse::<f32>().ok()).unwrap_or(None) }
}

fn ms_of(v: Option<&Value>) -> u32 {
    let Some(v) = v else { return 0 };
    let secs = f32_of(Some(v)).unwrap_or(0.0);
    ((secs * 1000.0) as u32).min(u32::MAX)
}

fn epoch_now() -> i64 {
    match SystemTime::now().duration_since(std::time::UNIX_EPOCH) { Ok(d) => d.as_secs() as i64, Err(_) => 0 }
}

/// "2026-11-20T13:31:12-05:00" -> epoch seconds. Falls back to now on anything unusable.
fn parse_iso(s: &str) -> i64 {
    if s.len() < 20 { return epoch_now() }
    let bytes = s.as_bytes();
    let mut y = 0i32;
    let mut mo = 0i32;
    let mut d = 0i32;
    let mut hh = 0i32;
    let mut mm = 0i32;
    let mut ss = 0i32;
    for i in 0..4 { y = y * 10 + (bytes[i] as i32 - 48) }
    mo = (bytes[5] as i32 - 48) * 10 + (bytes[6] as i32 - 48);
    d = (bytes[8] as i32 - 48) * 10 + (bytes[9] as i32 - 48);
    hh = (bytes[11] as i32 - 48) * 10 + (bytes[12] as i32 - 48);
    mm = (bytes[14] as i32 - 48) * 10 + (bytes[15] as i32 - 48);
    ss = (bytes[17] as i32 - 48) * 10 + (bytes[18] as i32 - 48);
    let mut days: i64 = (y as i64) * 365 + (mo as i64) * 30 + (d as i64);
    days -= 3;
    days * 86400 + (hh as i64) * 3600 + (mm as i64) * 60 + ss
}
