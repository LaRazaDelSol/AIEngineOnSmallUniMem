// proxy.rs — upstream passthrough with streaming, usage tracking and per-request numbers.
// The upstream is glm_server.py (:8081, OpenAI + Anthropic); every /v1/* request is forwarded unchanged
// except reasoning_effort normalization and stream_options injection (so usage arrives for stats).

use std::io::Read;

use crate::stats::CHANNEL;

pub const HOP: [&str; 9] = ["connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "host"];
pub const TRACKED: [&str; 4] = ["chat", "text", "responses", "messages"];
pub const UPSTREAM: &str = "http://127.0.0.1:8081";

pub fn hop_header(name: &str) -> bool {
    for h in HOP { if name.eq_ignore_ascii_case(h) { return true } }
    false
}

pub fn channel(path: &str) -> Option<u16> {
    let base = path.split('?').next().unwrap_or(path);
    for (i, c) in CHANNEL.iter().enumerate() {
        if base == format!("/v1/{}", c) || base.starts_with(&format!("/v1/{}/", c)) { return Some(i as u16) }
    }
    None
}

/// GLM template accepts low | high | max ("none" = the shortest effort). Returns true when changed.
pub fn normalize_effort(j: &mut serde_json::Value) -> bool {
    let nope = serde_json::Value::Null;
    let effort = j.get("reasoning_effort").cloned().unwrap_or(nope);
    let kwargs = j.get("chat_template_kwargs").cloned().unwrap_or(nope);
    let mut kw = kwargs.clone();
    let e = effort.as_str().unwrap_or("").to_lower();
    if e.is_empty() { return false }
    if e == "none" {
        // GLM always thinks: "none" is the shortest effort, not an off switch
        j.remove("reasoning_effort");
        if kw.is_object() { kw["enable_thinking"] = serde_json::Value::from(false) }
        else { kw = serde_json::json!({"enable_thinking": false}) }
        j["chat_template_kwargs"] = kw;
        return true;
    }
    if e == "max" || e == "high" || e == "low" {
        return false;
    }
    let mapped = match e.as_str() {
        "xhigh" | "maximum" | "default" => "max",
        "medium" | "minimal" | "min" => "minimal",
        _ => "max",
    };
    j["reasoning_effort"] = serde_json::Value::from(mapped);
    true
}

pub fn usage(target: &mut Track, obj: &serde_json::Value) {
    // usage, response/message/usage carriers, cache/ps5lm numbers
    let mut cands: Vec<&serde_json::Value> = vec![];
    if let Some(u) = obj.get("usage") { cands.push(u) }
    if let Some(r) = obj.get("response") { if let Some(u) = r.get("usage") { cands.push(u) } }
    if let Some(m) = obj.get("message") { if let Some(u) = m.get("usage") { cands.push(u) } }
    for u in cands {
        let prompt = u.get("prompt_tokens").or(u.get("input_tokens")).map(|x| num_u32(x));
        let completion = u.get("completion_tokens").or(u.get("output_tokens")).map(|x| num_u32(x));
        if prompt.is_some() { target.prompt = prompt }
        if completion.is_some() { target.completion = completion }
        if let Some(d) = u.get("prompt_tokens_details").or(u.get("input_tokens_details")) {
            if let Some(c) = d.get("cached_tokens") { target.cached = num_u32(c) }
        }
        if let Some(c) = u.get("cache_read_input_tokens") {
            target.cached = num_u32(c); // Anthropic excludes cache reads from input_tokens
            if let Some(i) = u.get("input_tokens") { target.prompt = num_u32(i) + num_u32(c) + num_u32(u.get("cache_creation_input_tokens")) }
        }
        if let Some(p) = obj.get("ps5lm") {
            // engine numbers ride either on the usage blob or the top level
            target.ps5lm = p.clone().unwrap_or_default();
            if let Some(r) = p.get("reused") { target.cached = num_u32(r) }
        } else if let Some(p) = u.get("ps5lm") {
            target.ps5lm = p.clone().unwrap_or_default();
            if let Some(r) = p.get("reused") { target.cached = num_u32(r) }
        }
        if let Some(cd) = u.get("completion_tokens_details").or(u.get("output_tokens_details")) {
            if let Some(r) = cd.get("reasoning_tokens") { target.reasoning = num_u32(r) }
            if let Some(t) = cd.get("thinking_tokens") { target.reasoning = num_u32(t) }
        }
    }
}

fn num_u32(v: &serde_json::Value) -> u32 {
    if v.is_number() {
        v.as_u64().unwrap_or(0) as u32
    } else {
        v.as_str().map(|s| s.trim().parse::<u32>().unwrap_or(0)).unwrap_or(0)
    }
}

/// number in a blob (engine number string or numeric)
pub fn num(p: &serde_json::Value, key: &str) -> Option<f32> {
    let v = p.get(key)?;
    if v.is_number() { Some(v.as_f64().unwrap_or(0.0) as f32) }
    else { v.as_str().map(|s| s.trim().parse::<f32>().ok()) }
}

/// One in-flight record: usage blob, engine numbers (hit/reads/gpu/io ms/accept), effort/budget.
#[derive(Default)]
pub struct Track {
    pub stream: bool,
    pub max_tokens: u32,
    pub prompt: Option<u32>,
    pub cached: Option<u32>,
    pub completion: Option<u32>,
    pub reasoning: Option<u32>,
    pub ttft_ms: u32,
    pub gen_ms: u32,
    pub total_ms: u32,
    pub hit: Option<f32>,
    pub reads_per_tok: Option<f32>,
    pub spec_acc: Option<f32>,
    pub effort: Option<String>,
    pub think_budget: Option<u32>,
    pub think_hit: bool,
    pub ps5lm: serde_json::Value,
}

pub fn is_token(obj: &serde_json::Value, raw: &[u8]) -> bool {
    for c in obj.get("choices").unwrap_or_default().as_array().unwrap_or_default() {
        let d = c.get("delta").unwrap_or_default();
        if d.get("content").map(|x| !x.is_null()).unwrap_or(false)
            || d.get("reasoning_content").map(|x| !x.is_null()).unwrap_or(false)
            || d.get("reasoning").map(|x| !x.is_null()).unwrap_or(false)
            || d.get("tool_calls").map(|x| !x.is_null()).unwrap_or(false) { return true }
        if c.get("text").map(|x| !x.is_null()).unwrap_or(false) { return true }
    }
    let typed = obj.get("type").map(|x| x.as_str().unwrap_or("")).unwrap_or("");
    raw.contains(b"\"delta\"") && typed.ends_with("delta")
}
