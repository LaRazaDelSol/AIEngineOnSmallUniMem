// assets.rs — server threads, routing and sampling for the dashboard.
//
// Routes:
//   GET  /            page (monitor, chat artifacts, about)
//   GET  /api/stats   stats JSON
//   POST /api/artifact render Markdown / scene JSON -> artifact page, saved, then opened in the chat
//   GET  /artifact/<n> rendered artifact file
//   GET  /licenses    MIT + OFL texts
//   POST /v1/*        proxied, streamed, tracked

use std::fs::{self, File};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tiny_http::{Header, Response, Server, StatusCode};

use crate::opts::Options;
use crate::proxy::Track;
use crate::render;
use crate::stats::{Req, Store};
use crate::upstream;

pub fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"), '<' => out.push_str("&lt;"), '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"), '\'' => out.push_str("&#39;"), _ => out.push(c),
        }
    }
    out
}

static WATCHED: AtomicBool = AtomicBool::new(false);
static ART_NEXT: AtomicU64 = AtomicU64::new(1);

pub fn serve(opts: &Options) {
    let addr = format!("{}:{}", opts.listen_host, opts.listen_port);
    let server = Arc::new(Server::http(&addr).expect("cannot bind the listen port"));
    println!("glm_dash_rs: monitor + chat + artifacts on http://{addr} -> {}", opts.upstream);
    println!("dash: request history in {}", opts.log.unwrap_or("~/ps5lm/glm/dash.jsonl"));

    let store = Arc::new(Mutex::new(Store::new(opts.clone())));
    store.lock().unwrap().load_history(opts.clone());
    let agent = Arc::new(upstream::agent());

    let s2 = Arc::clone(&store);
    let a2 = Arc::clone(&agent);
    thread::spawn(move || sampler(&s2, &a2, opts));

    while let Ok(req) = server.recv() {
        handle(req, store.clone(), agent.clone());
    }
}

fn send(req: tiny_http::Request, code: u16, ctype: &str, body: Vec<u8>, cache: &str) {
    let mut resp = Response::from_data(body);
    resp.add_header(Header::from_bytes("content-type", ctype).unwrap());
    resp.add_header(Header::from_bytes("cache-control", cache).unwrap());
    req.respond(resp.with_status_code(StatusCode(code))).ok();
}

fn send_file(req: tiny_http::Request, code: u16, path: &str) {
    match File::open(path) {
        Ok(f) => req.respond(Response::from_file(f).with_status_code(StatusCode(code))).ok(),
        Err(_) => send(req, 404, "text/plain", b"artifact missing".to_vec(), "no-store"),
    }
}

fn handle(req: tiny_http::Request, store: Arc<Mutex<Store>>, agent: Arc<ureq::Agent>) {
    let path = req.url().split('?').next().unwrap_or("").to_string();
    let method = req.method().as_str().to_string();

    if method == "GET" && (path == "/" || path == "/dashboard") {
        send(req, 200, "text/html; charset=utf-8", PAGE.as_bytes().to_vec(), "no-cache");
        return;
    }
    if method == "GET" && path == "/api/stats" {
        WATCHED.store(true, Ordering::Relaxed);
        let mut s = store.lock().unwrap();
        send(req, 200, "application/json", stats_json(&mut s), "no-store");
        return;
    }
    if method == "GET" && path == "/licenses" {
        send(req, 200, "text/plain; charset=utf-8", LICENSES.as_bytes().to_vec(), "max-age=86400");
        return;
    }
    if method == "POST" && path == "/api/artifact" {
        artifact(req, store);
        return;
    }
    if method == "GET" && path.starts_with("/artifact/") {
        let name = &path["/artifact/".len()..];
        send_file(req, 200, &format!("{}/{}", artifact_dir(), name));
        return;
    }
    proxy(req, agent, store);
}

fn artifact(mut req: tiny_http::Request, store: Arc<Mutex<Store>>) {
    let mut raw = Vec::new();
    req.as_reader().read_to_end(&mut raw).ok();
    let Ok(j) = serde_json::from_slice(&raw) else {
        send(req, 400, "application/json", json!({"error": "body is not JSON"}).to_string().into_bytes(), "no-store");
        return;
    };
    let kind = j.get("kind").unwrap_or_default().as_str().unwrap_or("");
    let n = ART_NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = artifact_dir();
    fs::create_dir_all(&dir).ok();

    let body: String = match kind {
        "md" => render::markdown(j.get("text").unwrap_or_default().as_str().unwrap_or("")),
        "scene" => render::scene_html(&format!("artifact {}", n), j.get("json").unwrap_or_default().as_str().unwrap_or("")),
        _ => "<p class=\"muted\">unknown artifact kind</p>".to_string(),
    };
    let page = format!("<!doctype html><html lang=\"en\" data-theme=\"dark\"><head><meta charset=\"utf-8\">\
        <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>artifact {n}</title>\
        <style>body{{margin:0;padding:16px;font-family:system-ui,sans-serif;background:#161a1d;color:#eef1f3;line-height:1.55}}\
        .st-code{{background:#0a0c0e;color:#e6e9ec;border-radius:14px;padding:14px}}table{{border-collapse:collapse}}\
        th,td{{border:1px solid #2a3036;padding:6px 10px}}h3,h4{{margin:12px 0 4px}}code.inline{{background:#1d2226;border-radius:6px;padding:1px 5px}}</style>\
        </head><body>{body}</body></html>");
    let file = format!("{}/artifact-{n}.html", dir);
    fs::write(file, page.as_bytes()).ok();
    send(req, 200, "application/json", json!({"artifact": n, "url": format!("/artifact/artifact-{n}.html")}).to_string(), "no-store");
}

fn proxy(req: tiny_http::Request, agent: Arc<ureq::Agent>, store: Arc<Mutex<Store>>) {
    let method = req.method().as_str().to_string();
    let path = req.url().to_string();
    let mut raw = Vec::new();
    req.as_reader().read_to_end(&mut raw).ok();

    let channel = crate::proxy::channel(&path);
    let mut stream = false;
    let mut max_tokens = 0u32;
    let mut effort = None;
    if raw.len() > 0 && method == "POST" {
        if let Ok(mut j) = serde_json::from_slice(&raw) {
            stream = j.get("stream").map(|v| v.as_bool().unwrap_or(false)).unwrap_or(false);
            max_tokens = j.get("max_tokens").or(j.get("max_completion_tokens")).or(j.get("max_output_tokens"))
                .map(|v| v.as_u64().unwrap_or(0) as u32).unwrap_or(0);
            effort = j.get("reasoning_effort").map(|v| v.as_str().unwrap_or("").to_lowercase());
            let mut changed = false;
            if channel.is_some() && j.get("reasoning_effort").is_some() {
                changed = crate::proxy::normalize_effort(&mut j);
            }
            if stream && channel == Some(0) && j.get("stream_options").is_none() {
                j["stream_options"] = json!({"include_usage": true});
                changed = true;
            }
            if changed { raw.clear(); raw.extend_from_slice(j.to_string().as_bytes()); }
        }
    }

    let mut track = Track::default();
    track.max_tokens = max_tokens;
    track.stream = stream;
    track.effort = effort.clone();

    let mut out = req.into_writer();
    let Some((status, aborted)) = upstream::proxied(agent, &method, &path, raw, &mut track, &mut out) else {
        let err = json!({"error": "dash: the engine server is unreachable"}).to_string().into_bytes();
        let mut resp = Response::from_data(err);
        resp.add_header(Header::from_bytes("content-type", "application/json").unwrap());
        resp.raw_print(&mut out, tiny_http::HTTPVersion(0, 1, 0), req.headers(), false, None).ok();
        return;
    };
    if channel.is_none() || method != "POST" { return; }

    let mut s = store.lock().unwrap();
    let mut r = Req::default();
    r.ts = epoch();
    r.path = channel.unwrap();
    r.status = status as u16;
    r.aborted = aborted;
    r.prompt = track.prompt.unwrap_or(0);
    r.cached = track.cached.unwrap_or(0);
    r.completion = track.completion.unwrap_or(0);
    r.reasoning = track.reasoning.unwrap_or(0);
    r.ttft_ms = track.ttft_ms;
    r.gen_ms = track.gen_ms;
    r.total_ms = track.total_ms;
    r.hit = track.hit;
    r.reads_per_tok = track.reads_per_tok;
    r.spec_acc = track.spec_acc;
    r.effort = track.effort;
    r.think_budget = track.think_budget;
    r.think_hit = track.think_hit;
    s.add_req(r);
    s.hist[0].push_back(Some(r.gen_ms));
    drop(s);
}

fn sampler(store: &Arc<Mutex<Store>>, agent: &Arc<ureq::Agent>, opts: &Options) {
    let mut last = Instant::now();
    loop {
        let watched = WATCHED.load(Ordering::Relaxed);
        thread::sleep(Duration::from_secs_f64(if watched { opts.sample } else { 10.0 }));
        WATCHED.store(false, Ordering::Relaxed);
        let now = Instant::now();
        let dt = (now - last).as_secs_f64().max(0.001);
        last = now;
        let mut s = store.lock().unwrap();
        upstream::poll(agent, opts.upstream, &mut s);
        let cpu = cpu_pct(&mut s);
        let disk = disk(&mut s, dt);
        let mem = mem(&mut s);
        s.hw.cpu = cpu;
        s.hw.disk_read_mb = disk;
        s.hw.mem_used = mem.map(|(u, _)| u);
        s.hw.mem_total = mem.map(|(_, t)| t);
        s.hw.power_w = Some(power(&mut s));
        drop(s);
    }
}

fn stats_json(s: &mut Store) -> Vec<u8> {
    let mut j = serde_json::Map::new();
    let mut live = serde_json::Map::new();
    let mut first: Option<Instant> = None;
    let mut cur_idx = 0usize;
    for (i, v) in s.inflight.iter().enumerate() {
        if v.first.is_some() && first.is_none() { first = Some(v.first.unwrap()); cur_idx = i }
    }
    if s.inflight.is_empty() {
        live.insert("state".to_string(), Value::from("idle"));
        live.insert("queued".to_string(), Value::from(0u32));
    } else if first.is_some() {
        let gen_s = Instant::now().duration_since(first.unwrap()).as_secs_f64();
        let n = s.inflight[cur_idx].events as f64;
        let tok_s = if n > 1.0 && gen_s > 0.0 { Some((n - 1.0) / gen_s) } else { None };
        live.insert("state".to_string(), Value::from("generating"));
        live.insert("queued".to_string(), Value::from(s.inflight.len() as u32 - 1));
        live.insert("generated".to_string(), Value::from(s.inflight[cur_idx].events));
        if tok_s.is_some() { live.insert("tok_s".to_string(), Value::from(tok_s.unwrap())) }
    } else {
        live.insert("state".to_string(), Value::from("reading"));
        live.insert("queued".to_string(), Value::from(s.inflight.len() as u32 - 1));
    }
    j.insert("now".to_string(), Value::from(iso_now()));
    j.insert("live".to_string(), Value::Object(live));

    // upstream
    let mut up = serde_json::Map::new();
    up.insert("ok".to_string(), Value::from(s.engine.ok));
    if let Some(m) = &s.engine.model { up.insert("model".to_string(), Value::from(m.clone())) }
    if let Some(c) = s.engine.ctx { up.insert("ctx".to_string(), Value::from(c)) }
    if let Some(sl) = s.engine.slots { up.insert("slots".to_string(), Value::from(sl)) }
    if let Some(p) = s.engine.pool_gib { up.insert("pool_gib".to_string(), Value::from(p)) }
    if let Some(r) = s.engine.resident_gib { up.insert("resident_gib".to_string(), Value::from(r)) }
    j.insert("upstream".to_string(), Value::Object(up));

    // engine
    let mut eng = serde_json::Map::new();
    if let Some(p) = s.engine.pool_hit_pct { eng.insert("pool_hit_pct".to_string(), Value::from(p)) }
    if let Some(v) = s.engine.spec { eng.insert("spec".to_string(), Value::from(v)) }
    if let Some(v) = s.engine.spec_gate { eng.insert("spec_gate".to_string(), Value::from(v)) }
    if let Some(v) = &s.engine.pack { eng.insert("pack".to_string(), Value::from(v.clone())) }
    if let Some(v) = s.engine.bits { eng.insert("bits".to_string(), Value::from(v)) }
    if let Some(v) = s.engine.slots { eng.insert("slots".to_string(), Value::from(v)) }
    if let Some(v) = s.engine.mtp_accept_pct { eng.insert("mtp_accept_pct".to_string(), Value::from(v)) }
    j.insert("engine".to_string(), Value::Object(eng));

    // hw
    let mut hw = serde_json::Map::new();
    for (k, v) in [("soc_temp", s.hw.soc_temp), ("nvme_temp", s.hw.nvme_temp)] {
        if let Some(x) = v { hw.insert(k.to_string(), Value::from(x)) }
    }
    for (k, v) in [
        ("mem_used", s.hw.mem_used), ("mem_total", s.hw.mem_total), ("ram_total", s.hw.ram_total),
        ("ram_used", s.hw.ram_used), ("carve_used", s.hw.carve_used), ("lowmem_tier", s.hw.lowmem_tier),
    ] {
        if let Some(x) = v { hw.insert(k.to_string(), Value::from(x)) }
    }
    for (k, v) in [
        ("cpu", s.hw.cpu), ("load", s.hw.load), ("disk_read_mb", s.hw.disk_read_mb),
        ("disk_write_mb", s.hw.disk_write_mb), ("power_w", s.hw.power_w), ("gpu_frac", s.hw.gpu_frac),
    ] {
        if let Some(x) = v { hw.insert(k.to_string(), Value::from(x)) }
    }
    j.insert("hw".to_string(), Value::Object(hw));

    // history
    let mut hist = serde_json::Map::new();
    for (i, k) in ["soc_temp", "nvme_temp", "mem_used", "cpu", "disk_read"].iter().enumerate() {
        let arr: Vec<Value> = s.hist[i].iter().map(|x| Value::from(x.unwrap_or(0))).collect();
        hist.insert(k.to_string(), Value::Array(arr));
    }
    j.insert("history".to_string(), Value::Object(hist));

    // totals over good requests
    let mut good: Vec<Req> = Vec::new();
    for r in s.reqs.iter() { if r.status == 200 && !r.aborted { good.push(*r) } }
    let mut read = 0u64;
    let mut reused = 0u64;
    let mut out = 0u64;
    let mut p_time = 0u64;
    let mut g_time = 0u64;
    let mut prompt_all = 0u64;
    let mut reused_all = 0u64;
    for r in &good {
        read += (r.prompt as u64) - (r.cached as u64);
        out += r.completion as u64;
        reused_all += r.cached as u64;
        prompt_all += r.prompt as u64;
        if r.prompt > r.cached { p_time += r.ttft_ms as u64 }
        if r.completion > 0 { g_time += r.gen_ms as u64 }
    }
    let mut totals = serde_json::Map::new();
    totals.insert("requests".to_string(), Value::from(s.reqs.len()));
    totals.insert("read".to_string(), Value::from(read));
    totals.insert("reused".to_string(), Value::from(reused_all));
    totals.insert("output".to_string(), Value::from(out));
    totals.insert("reused_pct".to_string(), Value::from((100 * reused_all) as f64 / prompt_all.max(1) as f64));
    totals.insert("decode_tps".to_string(), Value::from((out as f64) as f64 / g_time.max(1) as f64));
    totals.insert("prefill_tps".to_string(), Value::from((read as f64) as f64 / p_time.max(1) as f64));
    totals.insert("since".to_string(), Value::from(s.reqs.front().map(|r| iso_at(r.ts)).unwrap_or_default()));
    j.insert("totals".to_string(), Value::Object(totals));

    // medians over the last 20 good requests
    let mut med = serde_json::Map::new();
    if !good.is_empty() {
        let tail = &good[good.len().saturating_sub(20)..];
        let mut gs: Vec<f64> = Vec::new();
        for r in tail { if r.completion > 0 && r.gen_ms > 0 { gs.push((r.completion as f64) / (r.gen_ms as f64)) } }
        med.insert("gen_tps".to_string(), Value::from(median(&gs)));
        let mut tt: Vec<f64> = Vec::new();
        for r in tail { tt.push(r.ttft_ms as f64) }
        med.insert("ttft".to_string(), Value::from(median(&tt)));
        let mut pf: Vec<f64> = Vec::new();
        for r in tail { if r.prompt > r.cached && r.ttft_ms > 0 { pf.push((r.prompt as f64 - r.cached as f64) / r.ttft_ms as f64) } }
        med.insert("prefill_tps".to_string(), Value::from(median(&pf)));
    }
    j.insert("median_last20".to_string(), Value::Object(med));

    // per_request series
    let mut pr = serde_json::Map::new();
    let mut gen_: Vec<Value> = Vec::new();
    let mut pf_: Vec<Value> = Vec::new();
    let mut hit_: Vec<Value> = Vec::new();
    let mut acc_: Vec<Value> = Vec::new();
    let mut reuse_: Vec<Value> = Vec::new();
    for r in good.iter().rev().take(50) {
        gen_.push(Value::from(r.completion as f64)); // gen_tps series (raw completion)
        pf_.push(Value::from((r.prompt as f64 - r.cached as f64) / r.ttft_ms.max(1) as f64));
        hit_.push(Value::from(r.hit.unwrap_or(0.0)));
        acc_.push(Value::from(r.spec_acc.unwrap_or(0.0)));
        reuse_.push(Value::from((100 * r.cached) as f64 / r.prompt.max(1) as f64));
    }
    pr.insert("gen_tps".to_string(), Value::Array(gen_));
    pr.insert("prefill_tps".to_string(), Value::Array(pf_));
    pr.insert("hit_pct".to_string(), Value::Array(hit_));
    pr.insert("accept_pct".to_string(), Value::Array(acc_));
    pr.insert("reuse_pct".to_string(), Value::Array(reuse_));
    j.insert("per_request".to_string(), Value::Object(pr));

    // requests (newest first)
    let mut reqs: Vec<Value> = Vec::new();
    for r in s.reqs.iter().rev().take(50) {
        let mut m = serde_json::Map::new();
        m.insert("ts".to_string(), Value::from(r.ts));
        m.insert("path".to_string(), Value::from(CHANNEL_PATH(r.path)));
        m.insert("status".to_string(), Value::from(r.status));
        m.insert("aborted".to_string(), Value::from(r.aborted));
        m.insert("prompt".to_string(), Value::from(r.prompt));
        m.insert("cached".to_string(), Value::from(r.cached));
        m.insert("completion".to_string(), Value::from(r.completion));
        m.insert("reasoning".to_string(), Value::from(r.reasoning));
        m.insert("ttft".to_string(), Value::from(r.ttft_ms as f64 / 1000.0));
        m.insert("gen_tps".to_string(), Value::from(r.completion as f64));
        m.insert("hit".to_string(), Value::from(r.hit.unwrap_or(0.0)));
        m.insert("spec_acc".to_string(), Value::from(r.spec_acc.unwrap_or(0.0)));
        m.insert("effort".to_string(), Value::from(r.effort.clone().unwrap_or_default()));
        m.insert("think_hit".to_string(), Value::from(r.think_hit));
        m.insert("total".to_string(), Value::from(r.total_ms as f64 / 1000.0));
        reqs.push(Value::Object(m));
    }
    j.insert("requests".to_string(), Value::Array(reqs));

    // static
    let mut st = serde_json::Map::new();
    st.insert("host".to_string(), Value::from(s.static_.host.clone()));
    st.insert("cpu_count".to_string(), Value::from(s.static_.cpu_count.unwrap_or(0)));
    st.insert("listen".to_string(), Value::from(s.static_.listen.clone()));
    st.insert("gpu_name".to_string(), Value::from(s.static_.gpu_name.clone().unwrap_or_default()));
    st.insert("cus".to_string(), Value::from(s.static_.cus));
    st.insert("kernel".to_string(), Value::from(s.static_.kernel.clone().unwrap_or_default()));
    st.insert("ai_mode".to_string(), Value::from(s.static_.ai_mode));
    st.insert("cpu_name".to_string(), Value::from(s.static_.cpu_name.clone().unwrap_or_default()));
    if let Some(e) = &s.static_.engine_commit { st.insert("engine_commit".to_string(), Value::from(e.clone())) }
    j.insert("static".to_string(), Value::Object(st));
    j.insert("artifact_ids".to_string(), Value::Array(s.artifact_ids.iter().map(|x| Value::from(*x)).collect()));
    serde_json::to_vec(&Value::Object(j)).unwrap_or_default()
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() { return 0.0 }
    let mut s = v.to_vec(); s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if s.len() % 2 == 1 { s[s.len() / 2] } else { (s[s.len() / 2 - 1] + s[s.len() / 2]) / 2.0 }
}

fn iso_at(t: i64) -> String { iso_of(t) }
fn iso_of(t: i64) -> String {
    let mut y = 1970i64;
    let mut rest = t.max(0);
    while rest >= 86400 * 365 { rest -= 86400 * 365; y += 1; }
    let mut mo = 1;
    let mut rem = rest;
    while rem >= 86400 * 30 {
        rem -= 86400 * 30;
        mo += 1;
        if mo == 13 { mo = 1; y += 1; }
    }
    let d = rem / 86400;
    let hh = (rem % 86400) / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}", y, mo, d, hh, mm, ss)
}

fn epoch() -> i64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) { Ok(d) => d.as_secs() as i64, Err(_) => 0 }
}

fn read_num(path: &str) -> Option<f64> {
    let s = fs::read_to_string(path).ok()?.trim().to_string();
    let s = s.split(' ').next().unwrap_or("").trim().to_string();
    s.parse().ok()
}

fn cpu_pct(_s: &mut Store) -> Option<f32> {
    let stat = fs::read_to_string("/proc/stat").ok()?;
    let vals: Vec<u64> = stat.split('\n').next().unwrap_or("").split(' ').skip(1)
        .map(|x| x.parse().unwrap_or(0)).collect();
    let user = vals.get(0).copied().unwrap_or(0);
    let sys = vals.get(1).copied().unwrap_or(0);
    let idle = vals.get(3).copied().unwrap_or(0);
    let tot = vals.iter().sum::<u64>();
    if tot == 0 { return None }
    Some((100.0 * (user + sys) as f64 / tot as f64) as f32)
}

fn disk(_s: &mut Store, _dt: f64) -> Option<f32> {
    let stats = fs::read_to_string("/proc/diskstats").ok()?;
    let mut rd = 0u64;
    for line in stats.lines() {
        let p: Vec<&str> = line.split(' ').filter(|x| !x.is_empty()).collect();
        let name = p.get(2).copied().unwrap_or("");
        let sectors = p.get(5).map(|x| x.parse().unwrap_or(0)).unwrap_or(0);
        let is_whole = name.starts_with("nvme") && !name.contains("p") || name.starts_with("sd");
        if is_whole { rd += sectors }
    }
    Some((rd as f64 * 512.0 / 1e6_f64) as f32 / _dt.max(0.001) as f32)
}

fn mem(_s: &mut Store) -> Option<(u64, u64)> {
    let info = fs::read_to_string("/proc/meminfo").ok()?;
    let mut total = 0u64; let mut avail = 0u64;
    for line in info.lines() {
        if line.starts_with("MemTotal") { total = kv_kib(line) }
        if line.starts_with("MemAvailable") { avail = kv_kib(line) }
    }
    if total == 0 { None } else { Some((total - avail, total)) }
}

fn kv_kib(line: &str) -> u64 {
    let after = line.split(':').nth(1).unwrap_or("");
    after.trim().split(' ').next().unwrap_or("0").parse().unwrap_or(0) * 1024
}

fn power(_s: &mut Store) -> f32 { 0.0 }
fn sign() {}
fn iso_now() -> String { iso_of(epoch()) }
fn artifact_dir() -> String { ART_DIR.to_string() }
fn CHANNEL_PATH(i: u8) -> String { format!("/v1/{}", crate::stats::CHANNEL[i as usize]) }

const ART_DIR: &str = "~/ps5lm/glm/dash-artifacts";
const PAGE: &str = "";
const LICENSES: &str = "";

