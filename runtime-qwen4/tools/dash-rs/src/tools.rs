//! Web tools for the chat's tool loop: web_search + web_fetch, keyless, run by curl as a subprocess (nothing resident;
//! curl is on the console). The page runs the loop and the artifact tools itself; it POSTs these two to /api/tool.
//!
//! Safety: http(s) only; every hop (redirects are followed here, one by one) must resolve to PUBLIC addresses and is
//! pinned to the checked address with --resolve, so the model cannot reach the console's own services, the LAN or the
//! tailnet. Search engines that answer with a bot check are skipped, never worked around: DuckDuckGo html -> lite ->
//! keyless public JSON search (Wikipedia + Stack Overflow). Searches are rate-limited and cached.

use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::Read;
use std::net::{IpAddr, ToSocketAddrs};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const UA: &str = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0";
const MAX_BODY: usize = 4 << 20;
const FETCH_DEFAULT: usize = 10000;
const FETCH_MAX: usize = 30000;
const SEARCH_GAP: Duration = Duration::from_millis(800);

pub const NAMES: [&str; 2] = ["web_search", "web_fetch"];

/// POST /api/tool {"name": .., "args": {..}} -> (status, {"ok": bool, "content": text})
pub fn handle(body: &[u8]) -> (u16, Vec<u8>) {
    let out = match serde_json::from_slice::<Value>(body) {
        Err(_) => Err("the request is not JSON".to_string()),
        Ok(j) => {
            let args = j.get("args").cloned().unwrap_or(json!({}));
            match j.get("name").and_then(|v| v.as_str()).unwrap_or("") {
                "web_search" => web_search(&args),
                "web_fetch" => web_fetch(&args),
                n => Err(format!("unknown tool {n:?}")),
            }
        }
    };
    let v = match out {
        Ok(t) => json!({"ok": true, "content": t}),
        Err(e) => json!({"ok": false, "content": format!("error: {e}")}),
    };
    (200, v.to_string().into_bytes())
}

// ---------------------------------------------------------------- curl
struct Got {
    status: u16,
    ctype: String,
    body: Vec<u8>,
    url: String,
}

fn split_url(u: &str) -> Result<(String, String, u16), String> {
    let (scheme, rest) = u.split_once("://").ok_or("not an absolute URL")?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(format!("only http and https URLs ({scheme}:// refused)"));
    }
    let auth = rest.split(['/', '?', '#']).next().unwrap_or("");
    let auth = auth.rsplit('@').next().unwrap_or(auth); // never forward userinfo
    let (host, port) = if let Some(h) = auth.strip_prefix('[') {
        let (h, p) = h.split_once(']').ok_or("bad IPv6 host")?;
        (h.to_string(), p.strip_prefix(':').and_then(|p| p.parse().ok()))
    } else {
        match auth.rsplit_once(':') {
            Some((h, p)) if p.chars().all(|c| c.is_ascii_digit()) && !p.is_empty() => (h.to_string(), p.parse().ok()),
            _ => (auth.to_string(), None),
        }
    };
    if host.is_empty() {
        return Err("no host in the URL".into());
    }
    let port = port.unwrap_or(if scheme == "https" { 443 } else { 80 });
    Ok((scheme, host.to_ascii_lowercase(), port))
}

fn public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => {
            let o = a.octets();
            !(a.is_private() || a.is_loopback() || a.is_link_local() || a.is_unspecified() || a.is_broadcast()
                || a.is_multicast() || a.is_documentation() || o[0] == 0 || o[0] >= 240
                || (o[0] == 100 && (64..128).contains(&o[1])))  // CGNAT, incl. the tailnet
        }
        IpAddr::V6(a) => {
            if let Some(v4) = a.to_ipv4_mapped() {
                return public(IpAddr::V4(v4));
            }
            let s = a.segments();
            !(a.is_loopback() || a.is_unspecified() || a.is_multicast() || (s[0] & 0xfe00) == 0xfc00 || (s[0] & 0xffc0) == 0xfe80)
        }
    }
}

/// One hop: resolve, refuse non-public, pin, fetch (no redirect following inside curl).
fn hop(url: &str, post: Option<&[(&str, &str)]>, timeout: u64) -> Result<(Got, Option<String>), String> {
    let (_, host, port) = split_url(url)?;
    let addrs: Vec<IpAddr> = (host.as_str(), port).to_socket_addrs().map_err(|e| format!("cannot resolve {host}: {e}"))?
        .map(|a| a.ip()).collect();
    let ip = *addrs.first().ok_or(format!("{host} has no address"))?;
    if let Some(bad) = addrs.iter().find(|a| !public(**a)) {
        return Err(format!("{host} resolves to a private address ({bad}); only public sites can be fetched"));
    }
    let pin = match ip { IpAddr::V6(a) => format!("{host}:{port}:[{a}]"), IpAddr::V4(a) => format!("{host}:{port}:{a}") };
    let mut cmd = Command::new("curl");
    cmd.args(["-sS", "--compressed", "--proto", "=http,https", "--max-time", &timeout.to_string(),
              "--max-filesize", &MAX_BODY.to_string(), "-A", UA, "-H", "Accept-Language: en-US,en;q=0.8",
              "--resolve", &pin, "-w", "%{stderr}\n\x1f%{http_code}\x1f%{content_type}\x1f%{redirect_url}"]);
    if let Some(form) = post {
        for (k, v) in form {
            cmd.args(["--data-urlencode", &format!("{k}={v}")]);
        }
    }
    cmd.arg("--").arg(url).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("curl: {e}"))?;
    let mut body = Vec::new();
    child.stdout.take().unwrap().take(MAX_BODY as u64 + 1).read_to_end(&mut body).ok();
    if body.len() > MAX_BODY {
        let _ = child.kill();
        body.truncate(MAX_BODY);
    }
    let mut err = String::new();
    child.stderr.take().unwrap().read_to_string(&mut err).ok();
    let _ = child.wait();
    let meta = err.rsplit_once("\n\x1f").map(|(_, m)| m.to_string()).unwrap_or_default();
    let mut f = meta.split('\x1f');
    let status: u16 = f.next().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    let ctype = f.next().unwrap_or("").to_ascii_lowercase();
    let loc = f.next().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    if status == 0 {
        let msg = err.split("\n\x1f").next().unwrap_or("").trim().trim_start_matches("curl: ").to_string();
        return Err(if msg.is_empty() { "the site did not answer".into() } else { msg });
    }
    Ok((Got { status, ctype, body, url: url.to_string() }, loc))
}

fn fetch(url: &str, post: Option<&[(&str, &str)]>, timeout: u64) -> Result<Got, String> {
    let mut u = url.to_string();
    let mut form = post;
    for _ in 0..6 {
        let (g, loc) = hop(&u, form, timeout)?;
        match (g.status, loc) {
            (301 | 302 | 303 | 307 | 308, Some(next)) => { u = next; form = None; }
            _ => return Ok(g),
        }
    }
    Err("too many redirects".into())
}

// ---------------------------------------------------------------- html -> text
fn find_ci(h: &[u8], n: &[u8], from: usize) -> Option<usize> {
    if n.is_empty() || from >= h.len() { return None; }
    h[from..].windows(n.len()).position(|w| w.eq_ignore_ascii_case(n)).map(|p| p + from)
}

fn entity(s: &str) -> Option<char> {
    Some(match s {
        "amp" => '&', "lt" => '<', "gt" => '>', "quot" => '"', "apos" | "#39" => '\'', "nbsp" => ' ', "mdash" => '—',
        "ndash" => '–', "hellip" => '…', "rsquo" | "lsquo" => '\'', "rdquo" | "ldquo" => '"', "copy" => '©', "middot" => '·',
        _ => {
            let n = s.strip_prefix('#')?;
            let v = if let Some(h) = n.strip_prefix(['x', 'X']) { u32::from_str_radix(h, 16).ok()? } else { n.parse().ok()? };
            char::from_u32(v)?
        }
    })
}

pub fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        match tail.find(';').filter(|&j| j <= 10).and_then(|j| entity(&tail[..j]).map(|c| (j, c))) {
            Some((j, c)) => { out.push(c); rest = &tail[j + 1..]; }
            None => { out.push('&'); rest = tail; }
        }
    }
    out.push_str(rest);
    out
}

const BLOCK: [&str; 24] = ["p", "div", "br", "li", "ul", "ol", "tr", "table", "h1", "h2", "h3", "h4", "h5", "h6", "section",
                           "article", "header", "footer", "pre", "blockquote", "dt", "dd", "hr", "td"];
// skipped with their content (not <head>: pages that omit or misplace </head> lost their whole body)
const SKIP: [&str; 7] = ["script", "style", "noscript", "svg", "template", "iframe", "title"];

/// End of a tag starting at `i` ('<'): the first '>' outside quoted attribute values (Wikipedia puts JSON holding
/// '>' in data-mw attributes).
fn tag_end(b: &[u8], i: usize) -> usize {
    let mut q = 0u8;
    for (k, &c) in b[i..].iter().enumerate() {
        match (q, c) {
            (0, b'"' | b'\'') => q = c,
            (0, b'>') => return i + k,
            (x, c) if x != 0 && c == x => q = 0,
            _ => {}
        }
    }
    b.len()
}

/// Extract <article> or <main> slice if it contains substantial content (avoids nav/sidebar boilerplate).
fn main_slice(b: &[u8]) -> &[u8] {
    for tag in [b"<article" as &[u8], b"<main"] {
        if let Some(i) = find_ci(b, tag, 0) {
            let close = if tag == b"<article" { b"</article" as &[u8] } else { b"</main" };
            if let Some(e) = find_ci(b, close, i + tag.len()) {
                if e - i >= 600 {
                    return &b[i..e];
                }
            }
        }
    }
    b
}

/// (title, text): tags out, scripts/styles out, block tags -> line breaks, entities decoded, whitespace collapsed.
pub fn html_text(b: &[u8]) -> (String, String) {
    let title = find_ci(b, b"<title", 0).and_then(|i| {
        let s = b[i..].iter().position(|&c| c == b'>')? + i + 1;
        let e = find_ci(b, b"</title", s)?;
        Some(decode_entities(String::from_utf8_lossy(&b[s..e]).trim()))
    }).unwrap_or_default();
    let b = main_slice(b);
    let mut raw = String::with_capacity(b.len() / 3);
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'<' {
            let j = b[i..].iter().position(|&c| c == b'<').map(|p| p + i).unwrap_or(b.len());
            raw.push_str(&String::from_utf8_lossy(&b[i..j]));
            i = j;
            continue;
        }
        if b[i..].starts_with(b"<!--") {
            i = find_ci(b, b"-->", i + 4).map(|p| p + 3).unwrap_or(b.len());
            continue;
        }
        let end = tag_end(b, i);
        let tag = &b[i + 1..end.min(b.len())];
        let closing = tag.first() == Some(&b'/');
        let name: String = tag.iter().skip(closing as usize).take_while(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase() as char).collect();
        i = end + 1;
        if !closing && SKIP.contains(&name.as_str()) {
            let close = format!("</{name}");
            i = find_ci(b, close.as_bytes(), i).map(|p| b[p..].iter().position(|&c| c == b'>').map(|q| p + q + 1).unwrap_or(b.len()))
                .unwrap_or(b.len());
            continue;
        }
        if BLOCK.contains(&name.as_str()) { raw.push('\n'); } else if name == "td" || name == "th" { raw.push('\t'); }
    }
    let text = decode_entities(&raw);
    // one line per block, no blank lines: every character here is a prompt token the model has to prefill
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        let l: String = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !l.is_empty() {
            out.push_str(&l);
            out.push('\n');
        }
    }
    (title, out.trim().to_string())
}

fn strip_tags(s: &str) -> String {
    html_text(s.as_bytes()).1.replace('\n', " ")
}

// ---------------------------------------------------------------- web_fetch
fn arg_str<'a>(a: &'a Value, k: &str) -> Option<&'a str> {
    a.get(k).and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty())
}

fn char_floor(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while !s.is_char_boundary(i) { i -= 1; }
    i
}

/// grep: lines containing any of the |-separated terms (case-insensitive), +-1 line of context, numbered.
pub fn grep(text: &str, pat: &str, max: usize) -> String {
    let terms: Vec<String> = pat.split('|').map(|t| t.trim().to_lowercase()).filter(|t| !t.is_empty()).collect();
    let lines: Vec<&str> = text.lines().collect();
    let hits: Vec<usize> = lines.iter().enumerate()
        .filter(|(_, l)| { let l = l.to_lowercase(); terms.iter().any(|t| l.contains(t.as_str())) }).map(|(i, _)| i).collect();
    if hits.is_empty() {
        return format!("no line matches {pat:?} ({} lines on the page)", lines.len());
    }
    let mut keep = vec![false; lines.len()];
    for &h in &hits {
        for k in h.saturating_sub(1)..=(h + 1).min(lines.len() - 1) { keep[k] = true; }
    }
    let mut out = format!("{} matching lines of {}:\n", hits.len(), lines.len());
    let mut last = usize::MAX;
    for (i, l) in lines.iter().enumerate().filter(|(i, _)| keep[*i]) {
        if last != usize::MAX && i > last + 1 { out.push_str("…\n"); }
        let line = format!("L{}: {}\n", i + 1, l);
        if out.len() + line.len() > max {
            out.push_str("[more matches cut: narrow the grep]\n");
            break;
        }
        out.push_str(&line);
        last = i;
    }
    out
}

fn web_fetch(a: &Value) -> Result<String, String> {
    let url = arg_str(a, "url").ok_or("url is required")?;
    let g = fetch(url, None, 20)?;
    if g.status >= 400 {
        return Err(format!("HTTP {} from {}", g.status, g.url));
    }
    let (title, text) = if g.ctype.contains("html") || g.ctype.is_empty() && g.body.windows(5).take(4096).any(|w| w.eq_ignore_ascii_case(b"<html")) {
        html_text(&g.body)
    } else if g.ctype.contains("json") {
        let pretty = serde_json::from_slice::<Value>(&g.body)
            .and_then(|v| serde_json::to_string_pretty(&v))
            .unwrap_or_else(|_| String::from_utf8_lossy(&g.body).into_owned());
        (String::new(), pretty)
    } else if g.ctype.starts_with("text/") || g.ctype.contains("xml") || g.ctype.contains("javascript") {
        (String::new(), String::from_utf8_lossy(&g.body).into_owned())
    } else {
        return Err(format!("{} is {} (not text; only web pages and text can be read)", g.url, g.ctype));
    };
    let max = a.get("max_chars").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(FETCH_DEFAULT).clamp(500, FETCH_MAX);
    let head = format!("{}{}\n", if title.is_empty() { String::new() } else { format!("# {title}\n") }, g.url);
    if let Some(p) = arg_str(a, "grep") {
        return Ok(head + &grep(&text, p, max));
    }
    let off = char_floor(&text, a.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize);
    let end = char_floor(&text, off + max);
    let mut out = head + &text[off..end];
    if end < text.len() {
        out.push_str(&format!("\n[{} more characters: call again with offset {end}, or use grep]", text.len() - end));
    }
    Ok(out)
}

// ---------------------------------------------------------------- web_search
static SEARCH: Mutex<(Option<Instant>, VecDeque<(String, Instant, String)>)> = Mutex::new((None, VecDeque::new()));
/// after a bot check / rate-limit, leave that engine alone for 10 minutes
static BRAVE_BLOCKED: Mutex<Option<Instant>> = Mutex::new(None);
static DDG_BLOCKED: Mutex<Option<Instant>> = Mutex::new(None);

/// query words worth matching on (>= 3 chars, not stop words), lowercased
fn words(q: &str) -> Vec<String> {
    const STOP: [&str; 12] = ["the", "and", "for", "with", "how", "what", "why", "does", "from", "into", "use", "using"];
    q.split(|c: char| !c.is_alphanumeric()).map(str::to_lowercase).filter(|w| w.len() >= 3 && !STOP.contains(&w.as_str())).collect()
}

/// a fallback hit counts only if its title shares a query word (Wikipedia full-text search otherwise returns
/// articles that merely cite something similar: "Dengue virus" for a three.js question)
fn relevant(title: &str, q: &[String]) -> bool {
    let t = title.to_lowercase();
    q.iter().any(|w| t.contains(w.as_str()))
}

fn pct(s: &str) -> String {
    s.bytes().map(|b| match b {
        b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => (b as char).to_string(),
        b' ' => "+".into(),
        _ => format!("%{b:02X}"),
    }).collect()
}

fn unpct(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) { out.push(v); i += 3; continue; }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn bot_check(b: &[u8]) -> bool {
    find_ci(b, b"anomaly-modal", 0).is_some() || find_ci(b, b"<title>captcha", 0).is_some() || find_ci(b, b"challenge-form", 0).is_some()
}

fn brave_bot_check(status: u16, b: &[u8]) -> bool {
    status == 429 || status == 403 || find_ci(b, b"<title>captcha", 0).is_some() || find_ci(b, b"verify you are human", 0).is_some()
}

fn strip_comments_and_tags(s: &str) -> String {
    let mut clean = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("<!--") {
        clean.push_str(&rest[..i]);
        if let Some(e) = rest[i + 4..].find("-->") {
            rest = &rest[i + 4 + e + 3..];
        } else {
            rest = "";
            break;
        }
    }
    clean.push_str(rest);
    strip_tags(&clean)
}

/// Reconstruct a clean http(s) URL from Brave's <cite> breadcrumb (e.g. "https://vkguide.dev › docs › compute").
fn url_from_cite(cite_raw: &str, block: &str) -> Option<String> {
    let text = strip_comments_and_tags(cite_raw);
    let text = text.trim();
    if !text.starts_with("http://") && !text.starts_with("https://") {
        return None;
    }
    let mut parts = text.split('›').map(str::trim).filter(|p| !p.is_empty());
    let base = parts.next()?.trim_end_matches('/');
    let mut segs: Vec<&str> = Vec::new();
    let mut bad_breadcrumb = false;
    for p in parts {
        if p.contains("...") || p.contains('…') || p.contains(' ') || p.contains('?') {
            bad_breadcrumb = true;
            break;
        }
        segs.push(p.trim_matches('/'));
    }
    if bad_breadcrumb {
        // If the block contains a direct https:// href matching the same host (e.g. Reddit), prefer it
        if let Ok((_, host, _)) = split_url(base) {
            let needle = format!("https://{host}/");
            let needle_www = format!("https://www.{host}/");
            for pat in [&needle, &needle_www] {
                if let Some(idx) = block.find(pat.as_str()) {
                    let tail = &block[idx..];
                    let end = tail.find(['"', '\'', '<', ' ', '>']).unwrap_or(tail.len());
                    let candidate = decode_entities(&tail[..end]);
                    if candidate.starts_with("http") && !candidate.contains("search.brave.com") {
                        return Some(candidate);
                    }
                }
            }
        }
    }
    if segs.is_empty() {
        Some(base.to_string())
    } else {
        Some(format!("{base}/{}", segs.join("/")))
    }
}

/// Parse Brave Search HTML organic web results (data-type="web").
pub fn parse_brave(b: &[u8], limit: usize) -> Vec<(String, String, String)> {
    let s = String::from_utf8_lossy(b);
    let mut out = Vec::new();
    let marker = "data-type=\"web\"";
    let mut pos = 0;
    while out.len() < limit {
        let Some(k) = s[pos..].find(marker).map(|p| p + pos) else { break };
        let next_k = s[k + marker.len()..].find(marker).map(|p| p + k + marker.len()).unwrap_or(s.len());
        let block = &s[k..next_k];
        pos = next_k;

        // Title: class="...title..." ... > ... </div>
        let title = block.find("title ").or_else(|| block.find("title\"")).and_then(|tp| {
            let gt = block[tp..].find('>')? + tp + 1;
            let end = block[gt..].find("</div>")? + gt;
            Some(strip_comments_and_tags(&block[gt..end]))
        }).unwrap_or_default();

        // URL from <cite>...</cite>
        let url = block.find("<cite").and_then(|cp| {
            let gt = block[cp..].find('>')? + cp + 1;
            let end = block[gt..].find("</cite>")? + gt;
            url_from_cite(&block[gt..end], block)
        });
        let Some(url) = url else { continue };
        if title.is_empty() { continue; }

        // Snippet: class="content ..." or class="snippet-description ..."
        let snip = ["class=\"content ", "class=\"content\"", "snippet-description"]
            .iter()
            .filter_map(|m| block.find(m))
            .min()
            .and_then(|sp| {
                let gt = block[sp..].find('>')? + sp + 1;
                let end = ["</div>", "</p>"].iter().filter_map(|m| block[gt..].find(m)).min()? + gt;
                Some(strip_comments_and_tags(&block[gt..end]))
            })
            .unwrap_or_default();

        if !out.iter().any(|(_, u, _)| *u == url) {
            out.push((title, url, snip));
        }
    }
    out
}

/// DuckDuckGo html (class="result__a" / "result__snippet") and lite (class='result-link' / 'result-snippet').
pub fn parse_ddg(b: &[u8]) -> Vec<(String, String, String)> {
    let s = String::from_utf8_lossy(b);
    let mut out = Vec::new();
    let mut pos = 0;
    while out.len() < 8 {
        let Some(k) = ["result__a", "result-link"].iter().filter_map(|m| s[pos..].find(m).map(|p| p + pos)).min() else { break };
        pos = k + 9;
        let Some(a0) = s[..k].rfind("<a ") else { continue };
        let Some(gt) = s[k..].find('>').map(|p| p + k) else { break };
        let tag = &s[a0..gt];
        let Some(h) = tag.find("href=").map(|p| p + 5) else { continue };
        let q = tag.as_bytes().get(h).copied().unwrap_or(b'"') as char;
        let href = tag[h + 1..].split(q).next().unwrap_or("");
        let Some(close) = s[gt..].find("</a>").map(|p| p + gt) else { break };
        let title = strip_tags(&s[gt + 1..close]);
        let mut url = decode_entities(href);
        if let Some(u) = url.split("uddg=").nth(1) { url = unpct(u.split('&').next().unwrap_or(u)); }
        if url.starts_with("//") { url = format!("https:{url}"); }
        if url.contains("duckduckgo.com/y.js") || !url.starts_with("http") { continue; } // ads, internal links
        let next = ["result__a", "result-link"].iter().filter_map(|m| s[close..].find(m).map(|p| p + close)).min().unwrap_or(s.len());
        let snip = ["result__snippet", "result-snippet"].iter().filter_map(|m| s[close..next].find(m).map(|p| p + close)).min()
            .and_then(|p| {
                let a = s[p..].find('>')? + p + 1;
                let e = ["</a>", "</td>", "</div>"].iter().filter_map(|m| s[a..].find(m)).min()? + a;
                Some(strip_tags(&s[a..e]))
            })
            .unwrap_or_default();
        if !out.iter().any(|(_, u, _)| *u == url) { out.push((title, url, snip)); }
        pos = close;
    }
    out
}

fn fmt_results(r: &[(String, String, String)]) -> String {
    r.iter().enumerate().map(|(i, (t, u, s))| format!("{}. {t}\n   {u}\n   {s}\n", i + 1)).collect()
}

fn fallback(q: &str, source: Option<&str>) -> Result<String, String> {
    let qw = words(q);
    let mut out = String::new();
    let want_wiki = source.is_none() || source == Some("wiki") || source == Some("wikipedia");
    let want_so = source.is_none() || source == Some("so") || source == Some("stackoverflow");
    let want_gh = source.is_none() || source == Some("github") || source == Some("gh");

    if want_wiki {
        if let Ok(g) = fetch(&format!("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=4&srsearch={}", pct(q)), None, 10) {
            if let Ok(j) = serde_json::from_slice::<Value>(&g.body) {
                for h in j.pointer("/query/search").and_then(|v| v.as_array()).into_iter().flatten() {
                    let t = h["title"].as_str().unwrap_or("");
                    if source.is_none() && !relevant(t, &qw) { continue; }
                    out.push_str(&format!("- {t} (Wikipedia)\n   https://en.wikipedia.org/wiki/{}\n   {}\n", t.replace(' ', "_"),
                                          strip_tags(h["snippet"].as_str().unwrap_or(""))));
                }
            }
        }
    }
    if want_so {
        if let Ok(g) = fetch(&format!("https://api.stackexchange.com/2.3/search/excerpts?order=desc&sort=relevance&site=stackoverflow&pagesize=4&q={}", pct(q)), None, 10) {
            if let Ok(j) = serde_json::from_slice::<Value>(&g.body) {
                for h in j["items"].as_array().into_iter().flatten() {
                    let id = h["question_id"].as_u64().unwrap_or(0);
                    let title = decode_entities(h["title"].as_str().unwrap_or(""));
                    if source.is_none() && !relevant(&title, &qw) { continue; }
                    out.push_str(&format!("- {title} (Stack Overflow)\n   https://stackoverflow.com/q/{id}\n   {}\n",
                                          strip_tags(h["excerpt"].as_str().unwrap_or(""))));
                }
            }
        }
    }
    if want_gh {
        if let Ok(g) = fetch(&format!("https://api.github.com/search/repositories?q={}&per_page=4&sort=stars", pct(q)), None, 10) {
            if let Ok(j) = serde_json::from_slice::<Value>(&g.body) {
                for h in j["items"].as_array().into_iter().flatten() {
                    let name = h["full_name"].as_str().unwrap_or("");
                    let url = h["html_url"].as_str().unwrap_or("");
                    let desc = h["description"].as_str().unwrap_or("");
                    let stars = h["stargazers_count"].as_u64().unwrap_or(0);
                    if !name.is_empty() && url.starts_with("http") {
                        out.push_str(&format!("- {name} (GitHub, {stars}★)\n   {url}\n   {desc}\n"));
                    }
                }
            }
        }
    }
    if out.is_empty() { Err("web search returned no results for this query; try rephrasing or use web_fetch on a known URL".into()) }
    else if source.is_some() { Ok(out) }
    else { Ok(format!("(general web search rate-limited; results from Wikipedia, Stack Overflow, and GitHub)\n{out}")) }
}

fn web_search(a: &Value) -> Result<String, String> {
    let q = arg_str(a, "query").ok_or("query is required")?.to_string();
    let limit = a.get("max_results").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(8).clamp(1, 12);
    let source = arg_str(a, "source").map(|s| s.to_ascii_lowercase());
    let cache_key = format!("{}|{}|{}", q, limit, source.as_deref().unwrap_or("web"));
    {
        let mut st = SEARCH.lock().unwrap_or_else(|e| e.into_inner());
        st.1.retain(|(_, t, _)| t.elapsed() < Duration::from_secs(600));
        if let Some((_, _, r)) = st.1.iter().find(|(k, _, _)| *k == cache_key) { return Ok(r.clone()); }
        if let Some(w) = st.0.and_then(|t| SEARCH_GAP.checked_sub(t.elapsed())) { std::thread::sleep(w); }
        st.0 = Some(Instant::now());
    }
    if let Some(src) = source.as_deref() {
        if src != "web" {
            let out = fallback(&q, Some(src))?;
            let mut st = SEARCH.lock().unwrap_or_else(|e| e.into_inner());
            st.1.push_back((cache_key, Instant::now(), out.clone()));
            if st.1.len() > 32 { st.1.pop_front(); }
            return Ok(out);
        }
    }
    let mut res = Vec::new();
    // 1. Primary: Brave Search (fast, high-signal organic results, reliable on PS5)
    let brave_blocked = BRAVE_BLOCKED.lock().unwrap_or_else(|e| e.into_inner()).map(|t| t.elapsed() < Duration::from_secs(600)).unwrap_or(false);
    if !brave_blocked {
        if let Ok(g) = fetch(&format!("https://search.brave.com/search?q={}&source=web", pct(&q)), None, 12) {
            if brave_bot_check(g.status, &g.body) {
                *BRAVE_BLOCKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
            } else {
                res = parse_brave(&g.body, limit);
            }
        }
    }
    // 2. Secondary: DuckDuckGo html -> lite
    if res.is_empty() {
        let blocked = DDG_BLOCKED.lock().unwrap_or_else(|e| e.into_inner()).map(|t| t.elapsed() < Duration::from_secs(600)).unwrap_or(false);
        if !blocked {
            let mut bot = false;
            if let Ok(g) = fetch(&format!("https://html.duckduckgo.com/html/?q={}", pct(&q)), None, 10) {
                if bot_check(&g.body) { bot = true; } else { res = parse_ddg(&g.body); }
            }
            if res.is_empty() {
                if let Ok(g) = fetch("https://lite.duckduckgo.com/lite/", Some(&[("q", q.as_str())]), 10) {
                    if bot_check(&g.body) { bot = true; } else { res = parse_ddg(&g.body); }
                }
            }
            if bot && res.is_empty() { *DDG_BLOCKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now()); }
            res.truncate(limit);
        }
    }
    // 3. Tertiary: Wikipedia + Stack Overflow + GitHub APIs
    let out = if res.is_empty() { fallback(&q, None)? } else { fmt_results(&res) };
    let mut st = SEARCH.lock().unwrap_or_else(|e| e.into_inner());
    st.1.push_back((cache_key, Instant::now(), out.clone()));
    if st.1.len() > 32 { st.1.pop_front(); }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_and_addresses() {
        assert_eq!(split_url("https://Example.com:8443/x?y").unwrap(), ("https".into(), "example.com".into(), 8443));
        assert_eq!(split_url("http://u:p@[::1]:81/").unwrap().1, "::1");
        assert!(split_url("file:///etc/passwd").is_err());
        for bad in ["127.0.0.1", "10.0.0.5", "192.168.1.1", "100.64.0.1", "169.254.1.1", "::1", "fe80::1", "fd00::1", "::ffff:127.0.0.1", "0.0.0.0"] {
            assert!(!public(bad.parse().unwrap()), "{bad}");
        }
        for ok in ["93.184.216.34", "2606:4700::6810:84e5"] { assert!(public(ok.parse().unwrap()), "{ok}"); }
        assert!(hop("http://127.0.0.1:8081/health", None, 2).err().unwrap().contains("private"));
        assert!(hop("http://localhost:8080/", None, 2).err().unwrap().contains("private"));
    }

    #[test]
    fn html_to_text() {
        let (t, x) = html_text(b"<html><head><title>T &amp; U</title><style>p{}</style></head><body><script>var a='<p>';</script>\
            <h1>Head</h1><p>One&nbsp;two <b>three</b></p><!-- c --><ul><li>a</li><li>b &#x263A;</li></ul></body></html>");
        assert_eq!(t, "T & U");
        assert_eq!(x, "Head\nOne two three\na\nb \u{263A}");
        // no </head>, and a quoted attribute holding '>' (Wikipedia data-mw)
        let (_, y) = html_text(b"<html><head><title>X</title><style>a{}</style><body><div data-mw='{\"a\":\"</ref>x\"}'><h1>Example</h1>\
            <p>Body text</p></div>");
        assert_eq!(y, "Example\nBody text");
    }

    #[test]
    fn grep_lines() {
        let t = "alpha\nbeta OrbitControls\ngamma\ndelta\nepsilon damping\nzeta";
        let g = grep(t, "orbitcontrols|DAMPING", 1000);
        assert!(g.starts_with("2 matching lines of 6"), "{g}");
        assert!(g.contains("L2: beta OrbitControls") && g.contains("L5: epsilon damping") && g.contains("L1: alpha"));
        assert!(grep(t, "nothing", 100).starts_with("no line matches"));
    }

    #[test]
    fn ddg_parse() {
        let html = r#"<div class="result results_links"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fthreejs.org%2Fdocs%2F&amp;rut=x">three.js <b>docs</b></a>
            <a class="result__snippet" href="x">The <b>OrbitControls</b> class</a></div>
            <a rel="nofollow" class="result__a" href="https://duckduckgo.com/y.js?ad=1">Ad</a>
            <tr><td><a rel="nofollow" href="https://example.org/a" class='result-link'>Lite &amp; one</a></td></tr><tr><td class='result-snippet'>lite snip</td></tr>"#;
        let r = parse_ddg(html.as_bytes());
        assert_eq!(r.len(), 2, "{r:?}");
        assert_eq!(r[0], ("three.js docs".into(), "https://threejs.org/docs/".into(), "The OrbitControls class".into()));
        assert_eq!(r[1], ("Lite & one".into(), "https://example.org/a".into(), "lite snip".into()));
        assert!(bot_check(b"<div class=\"anomaly-modal__box\">"));
        let q = words("three.js OrbitControls enableDamping");
        assert_eq!(q, vec!["three", "orbitcontrols", "enabledamping"]);
        assert!(relevant("Three.js", &q) && !relevant("Dengue virus", &q));
    }

    #[test]
    fn brave_parse() {
        let html = r#"<div class="snippet" data-pos="0" data-type="web"><cite><!--[0-->https://<!--]-->vkguide.dev <span class="text-ellipsis">› docs › gpudriven › compute_shaders</span></cite><div class="title svelte-1">Compute Shaders - Vulkan Guide</div><div class="content svelte-2">Compute shaders run on <strong>RDNA2</strong>.</div></div>
        <div class="snippet" data-pos="1" data-type="web"><a href="https://www.reddit.com/r/vulkan/comments/abc/test/">link</a><cite>https://reddit.com › r/vulkan › some title with spaces</cite><div class="title svelte-1">r/vulkan thread</div><div class="content svelte-2">Great tips.</div></div>"#;
        let r = parse_brave(html.as_bytes(), 8);
        assert_eq!(r.len(), 2, "{r:?}");
        assert_eq!(r[0], ("Compute Shaders - Vulkan Guide".into(), "https://vkguide.dev/docs/gpudriven/compute_shaders".into(), "Compute shaders run on RDNA2.".into()));
        assert_eq!(r[1].1, "https://www.reddit.com/r/vulkan/comments/abc/test/");
    }
}
