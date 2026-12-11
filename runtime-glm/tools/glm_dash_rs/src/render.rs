// render.rs — artifact rendering, server side: Markdown -> HTML fragment and scene JSON -> Three.js page.
//
// Markdown rules mirror glm_dash.py's renderer (fenced code blocks, h3/h4 headings, hr, blockquote, tables,
// ul/ol lists, inline code / bold / italic / links). The text is escaped first, so a raw `<` in the answer is
// always safe. Rendering on the server keeps artifact answers finished HTML: the chat DOM stays cheap and a
// long answer never becomes a browser-side blob.

use crate::assets::esc;

pub fn inline(s: &str) -> String {
    let mut codes: Vec<String> = Vec::new();
    let mut stage: Vec<u8> = Vec::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] != b'`' && bytes[j] != b'\n' { j += 1 }
            if j < bytes.len() && bytes[j] == b'`' {
                codes.push(s[i + 1..j].to_string());
                stage.push(0);
                stage.push((codes.len() - 1) as u8);
                i = j + 1;
                continue;
            }
        }
        stage.push(bytes[i]);
        i += 1;
    }
    let mut text = bold(&italic(&esc(&String::from_utf8_lossy(&stage))));
    let mut res = String::with_capacity(text.len());
    let tb = text.as_bytes();
    let mut k = 0usize;
    while k < tb.len() {
        if tb[k] == 0 {
            let idx = tb[k + 1] as usize;
            res.push_str("<code class=\"inline\">");
            res.push_str(&esc(&codes[idx]));
            res.push_str("</code>");
            k += 2;
        } else {
            res.push(tb[k] as char);
            k += 1;
        }
    }
    link(&res)
}

fn bold(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 2 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'*' {
            let mut j = i + 2;
            while j < bytes.len() && bytes[j] != b'*' && bytes[j] != b'\n' { j += 1 }
            if j + 1 < bytes.len() && bytes[j] == b'*' && bytes[j + 1] == b'*' {
                out.push_str("<strong>"); out.push_str(&s[i + 2..j]); out.push_str("</strong>");
                i = j + 2; continue;
            }
        }
        out.push(s[i]);
        i += 1;
    }
    out
}

fn italic(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'*' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] != b'*' && bytes[j] != b'\n' { j += 1 }
            if j < bytes.len() && bytes[j] == b'*' {
                out.push_str("<em>"); out.push_str(&s[i + 1..j]); out.push_str("</em>");
                i = j + 1; continue;
            }
        }
        out.push(s[i]); i += 1;
    }
    out
}

fn link(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' && i + 1 < bytes.len() && bytes[i + 1] != b'\n' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] != b']' && bytes[j] != b'\n' { j += 1 }
            if j < bytes.len() && bytes[j] == b']' && j + 2 < bytes.len() && bytes[j + 1] == b'(' {
                let mut u = j + 2;
                while u < bytes.len() && bytes[u] != b')' && bytes[u] != b'\n' && bytes[u] != b' ' { u += 1 }
                if u < bytes.len() && bytes[u] == b')' && ok_url(&s[j + 2..u]) {
                    out.push_str("<a href=\""); out.push_str(&s[j + 2..u]);
                    out.push_str("\" target=\"_blank\" rel=\"noopener noreferrer\">");
                    out.push_str(&s[i + 1..j]); out.push_str("</a>");
                    i = u + 1; continue;
                }
            }
        }
        out.push(s[i]); i += 1;
    }
    out
}

fn ok_url(u: &str) -> bool { let l = u.to_lowercase(); l.starts_with("http://") || l.starts_with("https://") }

fn code_block(lang: &str, code: &str) -> String {
    format!("<div class=\"st-code\"><div class=\"st-code__head\"><span>{}</span>\
        <button class=\"st-btn st-btn--icon st-btn--ghost\" data-code-copy aria-label=\"Copy code\">&#9993</button></div>\
        <pre><code>{}</code></pre></div>", esc(lang), esc(code))
}

fn flush(para: &mut Vec<String>, list: &mut Option<(char, Vec<String>)>, out: &mut Vec<String>) {
    if !para.is_empty() {
        let mut p = String::new();
        for l in para.drain(..) {
            if !p.is_empty() { p.push('<'); p.push('b'); p.push('r'); p.push('>') }
            p.push_str(&inline(&l));
        }
        out.push(format!("<p>{}</p>", p));
    }
    if let Some((tag, items)) = list.take() {
        let mut h = format!("<{}>", tag);
        for item in items {
            h.push_str("<li>"); h.push_str(&inline(&item)); h.push_str("</li>");
        }
        h.push_str(&format!("</{}>", tag));
        out.push(h);
    }
}

fn delim(l: &str) -> bool {
    let body = l.trim().trim_matches('|');
    for part in body.split('|') {
        let p = part.trim();
        let p = p.trim_matches(':').trim();
        if !p.is_empty() && !p.chars().all(|c| c == '-') { return false }
    }
    true
}

fn hr(l: &str) -> bool {
    let t = l.trim();
    t.len() >= 3 && (t.chars().all(|c| c == '-') || t.chars().all(|c| c == '*') || t.chars().all(|c| c == '_'))
}

pub fn blocks(text: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut para: Vec<String> = Vec::new();
    let mut list: Option<(char, Vec<String>)> = None;
    let lines: Vec<&str> = text.split('\n').collect();
    let mut i = 0usize;
    while i < lines.len() {
        let l = lines[i];
        let t = l.trim();
        if t.is_empty() { flush(&mut para, &mut list, &mut out); i += 1; continue }
        // heading
        let bytes = l.as_bytes();
        let mut level = 0usize;
        while level < bytes.len() && bytes[level] == b'#' { level += 1 }
        if level >= 1 && level <= 6 && level < bytes.len() && bytes[level] == b' ' {
            flush(&mut para, &mut list, &mut out);
            let tag = if level <= 2 { "h3" } else { "h4" };
            out.push(format!("<{}>{}</{}>", tag, inline(&l[level + 1..]), tag));
            i += 1;
            continue;
        }
        if hr(t) { flush(&mut para, &mut list, &mut out); out.push("<hr>"); i += 1; continue }
        if l.starts_with('>') {
            flush(&mut para, &mut list, &mut out);
            let q = if l.len() > 1 { &l[1..] } else { "" };
            let q = q.trim_start();
            out.push(format!("<blockquote>{}</blockquote>", inline(q)));
            i += 1;
            continue;
        }
        // table: header row + delimiter row + body rows
        if l.starts_with('|') && i + 1 < lines.len() && delim(lines[i + 1]) {
            flush(&mut para, &mut list, &mut out);
            let cells = l.trim().trim_matches('|').split('|');
            let mut h = String::from("<table><thead><tr>");
            for c in cells.clone().collect::<Vec<_>>() {
                h.push_str("<th>"); h.push_str(&inline(c.trim())); h.push_str("</th>");
            }
            h.push_str("</tr></thead><tbody>");
            i += 2;
            while i < lines.len() && lines[i].trim().starts_with('|') {
                let row = lines[i].trim().trim_matches('|');
                h.push_str("<tr>");
                for c in row.split('|') { h.push_str("<td>"); h.push_str(&inline(c.trim())); h.push_str("</td>"); }
                h.push_str("</tr>");
                i += 1;
            }
            h.push_str("</tbody></table>");
            out.push(h);
            continue;
        }
        // list item
        let mut tag: Option<char> = None;
        let mut item: String = String::new();
        if t.starts_with('-') || t.starts_with('*') || t.starts_with('+') {
            tag = Some('u');
            item = t[1..].trim().to_string();
        } else {
            let bytes = l.as_bytes();
            let mut k = 0usize;
            while k < bytes.len() && bytes[k].is_ascii_digit() { k += 1 }
            if k > 0 && k < bytes.len() && (bytes[k] == b'.' || bytes[k] == b')') {
                tag = Some('o');
                item = l[k + 1..].trim().to_string();
            }
        }
        if let Some(tg) = tag {
            flush(&mut para, &mut list, &mut out);
            if list.is_none() { list = Some((tg, Vec::new())) }
            if list.as_ref().unwrap().0 != tg { list = Some((tg, Vec::new())) }
            list.as_mut().unwrap().1.push(item);
            i += 1;
            continue;
        }
        // continuation under a list item
        if list.is_some() && l.starts_with(' ') && !t.is_empty() {
            list.as_mut().unwrap().1.last_mut().unwrap().push_str(t);
            i += 1;
            continue;
        }
        flush(&mut para, &mut list, &mut out);
        para.push(l.to_string());
        i += 1;
    }
    flush(&mut para, &mut list, &mut out);
    out.join("")
}

fn fence_at(s: &str) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if bytes[i] == b'`' && bytes[i + 1] == b'`' && bytes[i + 2] == b'`' && (i == 0 || bytes[i - 1] == b'\n') {
            let mut nl = i + 3;
            while nl < bytes.len() && bytes[nl] != b'\n' { nl += 1 }
            if nl < bytes.len() { nl += 1 }
            return Some((i, nl));
        }
        i += 1;
    }
    None
}

fn closing_fence(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if bytes[i] == b'`' && bytes[i + 1] == b'`' && bytes[i + 2] == b'`' && (i == 0 || bytes[i - 1] == b'\n') {
            let mut nl = i + 3;
            while nl < bytes.len() && bytes[nl] != b'\n' { nl += 1 }
            let mut end = nl;
            if end < bytes.len() { end += 1 }
            return Some(end);
        }
        i += 1;
    }
    None
}

pub fn markdown(text: &str) -> String {
    let mut html: String = String::new();
    let mut rest: &str = text;
    loop {
        let open = fence_at(rest);
        let Some((start, after)) = open else {
            html.push_str(&blocks(rest));
            break;
        };
        html.push_str(&blocks(&rest[..start]));
        let lang = rest[start + 3..after].trim().to_string();
        let Some(end) = closing_fence(&rest[after..]) else {
            html.push_str(&blocks(&rest[after..]));
            break;
        };
        html.push_str(&code_block(&lang, &rest[after..after + end]));
        rest = &rest[after + end..];
    }
    html
}

// ---------------------------------------------------------------- scene viewer

/// Render a scene JSON blob into a self-contained Three.js page. JSON is a bare object:
///   {"items":[{"mesh":"cube","color":"#10b981","at":[0,2,0],"size":[1,1,1],"spin":0.4}]}
/// orbit camera + lights are fixed; no external assets (three served from /three.js, cached once).
pub fn scene_html(name: &str, json: &str) -> String {
    let escaped_name = esc(name);
    format!("<!doctype html><html><head><meta charset=\"utf-8\">\
        <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\
        <title>{escaped_name}</title><style>\
        :root{{background:#0e1113}}body{{margin:0}}canvas{{display:block}}\
        </style></head><body>\
        <script src=\"/three.js\"></script><script>\
        ()();</script>\
        <script>window.SceneData = {json};</script>\
        </body></html>", escaped_name)
}

