// upstream.rs — engine polling (/metrics, /health, /v1/models) and the proxy pass-through.
//
// The proxy sends the request unchanged, streams chunks to the client while scanning SSE `data:` lines for usage
// and token events, then stores one fixed-size record. A broken client pipe stops upstream generation.

use std::io::{Read, Write};
use std::time::{Duration, Instant};

use serde_json::Value;
use ureq::Agent;

use crate::proxy;

pub fn agent() -> Agent {
    ureq::builder()
        .timeout(Duration::from_secs(60))
        .timeout_connect(Duration::from_secs(4))
        .build()
}

/// GET an endpoint as JSON. Err(code) for HTTP status, Err(0) for transport failure.
pub fn get_json(a: &Agent, url: &str, timeout: Duration) -> Result<Value, u16> {
    match a.get(url).timeout(timeout).call() {
        Ok(r) => Ok(serde_json::from_str(&r.into_string().unwrap_or_default()).unwrap_or_default()),
        Err(ureq::Error::Status(code, _)) => Err(code),
        Err(_) => Err(0),
    }
}

/// Fetch the engine block: health + model card + metrics. Returns parsed fields (Engine struct).
pub fn poll(a: &Agent, base: &str, store: &mut crate::stats::Store) {
    let h = get_json(a, &format!("{base}/health"), Duration::from_secs(3)).ok();
    let m = get_json(a, &format!("{base}/metrics"), Duration::from_secs(4)).ok();
    let models = get_json(a, &format!("{base}/v1/models"), Duration::from_secs(3));
    store.engine.ok = models.is_ok();
    // model id
    if let Ok(j) = &models {
        let data = j.get("data").unwrap_or_default();
        store.engine.model = data.get(0).and_then(|d| d.get("id")).map(|id| id.as_str().unwrap_or("").to_string());
    }
    if let Some(h) = &h {
        store.engine.ctx = h.get("max_ctx").map(|v| num_u32(v));
        store.engine.slots = h.get("slots").map(|v| num_u32(v));
        store.engine.pool_gib = h.get("pool_gib").map(|v| num_f32(v));
        store.engine.resident_gib = h.get("resident_gib").map(|v| num_f32(v));
    }
    if let Some(j) = m {
        // engine line "I ctx=.. requests=.. hits=.. misses=.. io_s=.. gpu_s=.."; hits/misses -> pool hit %
        let eng_line = j.get("engine").map(|v| v.as_str().unwrap_or("")).unwrap_or("");
        let mut hits = 0.0f64;
        let mut miss = 0.0f64;
        for kv in eng_line.split(' ') {
            if !kv.contains('=') { continue }
            let mut p = kv.splitn(2, '=');
            let k = p.next().unwrap_or("");
            let v = p.next().unwrap_or("");
            match k {
                "hits" => hits = v.parse::<f64>().unwrap_or(0.0),
                "misses" => miss = v.parse::<f64>().unwrap_or(0.0),
                "slots" => store.engine.slots = Some(v.parse::<u32>().unwrap_or(0)),
                "reads" => {}
                "requests" => {}
                _ => {}
            }
        }
        store.engine.pool_hit_pct = if hits + miss > 0.0 { Some((100.0 * hits / (hits + miss)) as f32) } else { None };
        let args = j.get("args").unwrap_or_default();
        store.engine.spec = args.get("spec").map(|v| num_u32(v) as u8);
        store.engine.spec_gate = args.get("spec_gate").map(|v| num_f32(v));
        store.engine.pack = args.get("pack").map(|v| v.as_str().unwrap_or("").to_string());
        store.engine.bits = args.get("bits").map(|v| num_u32(v) as u8);
        let last = j.get("last").unwrap_or_default();
        store.engine.mtp_accept_pct = last.get("spec_acc").map(|v| (num_f32(v) * 100.0));
        // GPU busy share from the last request: gpu_ms x tok/s / 1000
        if let Some(gm) = last.get("gpu_ms").map(|v| num_f32(v)) {
            let tps = last.get("tps").map(|v| num_f32(v)).unwrap_or(0.0);
            store.engine.gpu_frac = Some((gm * tps / 1000.0).min(1.0));
        }
    }
}

fn num_u32(v: &Value) -> u32 {
    if v.is_number() { v.as_u64().unwrap_or(0) as u32 } else { v.as_str().map(|s| s.trim().parse().unwrap_or(0)).unwrap_or(0) }
}

fn num_f32(v: &Value) -> f32 {
    if v.is_number() { v.as_f64().unwrap_or(0.0) as f32 } else { v.as_str().map(|s| s.trim().parse().unwrap_or(0.0)).unwrap_or(0.0) }
}

/// Proxy one request. Returns Some((status, aborted)) when the upstream answered; None on transport failure.
/// Chunks are written to `out`; SSE `data:` lines are scanned for usage + token events into `t`.
pub fn proxied(a: &Agent, method: &str, path: &str, body: Vec<u8>, mut track: &mut proxy::Track, mut out: &mut dyn Write) -> Option<(u16, bool)> {
    let url = format!("http://127.0.0.1:8081{path}");
    let t0 = Instant::now();
    let r = match method {
        "POST" => a.post(&url).set("content-type", "application/json").send(&body),
        _ => a.request(method, &url).call(),
    };
    let resp = match r {
        Ok(resp) => resp,
        Err(ureq::Error::Status(code, resp)) => resp.with_status(code),
        Err(_) => return None,
    };
    let status = resp.status();
    let is_sse = (resp.header("content-type").unwrap_or("")).contains("text/event-stream");
    let mut aborted = false;
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut reader = resp.into_reader();
    let mut first: Option<Instant> = None;
    loop {
        let mut chunk: Vec<u8> = Vec::with_capacity(8192);
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        if out.write_all(&chunk).is_err() {
            aborted = true;
            break;
        }
        if !is_sse { continue }
        buf.extend_from_slice(&chunk);
        while let Some(nl) = buf.iter().position(|b| *b == b'\n') {
            let line = buf[..nl].to_vec();
            buf.drain(..nl + 1);
            let text = String::from_utf8_lossy(&line);
            let text = text.trim();
            if !text.starts_with("data:") { continue }
            let data = &text[5..].trim();
            if data == "[DONE]" { continue }
            let Ok(obj) = serde_json::from_str::<Value>(data) else { continue };
            proxy::usage(&mut track, &obj);
            if proxy::is_token(&obj, data.as_bytes()) && first.is_none() {
                first = Some(Instant::now());
                track.ttft_ms = ((first.unwrap() - t0).as_millis() as u32).min(u32::MAX);
            }
        }
    }
    let end = Instant::now();
    track.total_ms = ((end - t0).as_millis() as u32).min(u32::MAX);
    if let Some(f) = first { track.gen_ms = ((end - f).as_millis() as u32).min(u32::MAX) }
    // engine numbers ride on the ps5lm blob
    track.hit = proxy::num(&track.ps5lm, "hit");
    track.reads_per_tok = proxy::num(&track.ps5lm, "reads_per_tok");
    track.spec_acc = proxy::num(&track.ps5lm, "spec_acc");
    track.effort = track.ps5lm.get("effort").map(|v| v.as_str().unwrap_or("").to_string());
    track.think_budget = track.ps5lm.get("think_budget").and_then(|v| v.as_u64()).map(|v| v as u32);
    track.think_hit = track.ps5lm.get("think_budget_hit").map(|v| v.as_bool().unwrap_or(false)).unwrap_or(false);
    if track.max_tokens > 0 { track.total_ms += 1 }
    Some((status, aborted))
}
