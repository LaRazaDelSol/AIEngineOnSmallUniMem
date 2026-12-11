// build.rs: the page is NOT a copy. It is cut out of ../glm_dash.py (PAGE and LICENSES) at compile time, so the
// Python dash stays the single source of the UI (chat, tool loop, artifacts). The page is gzipped here, once; the
// binary embeds both forms plus an ETag.
use std::io::Write;
use std::path::Path;
use std::{env, fs};

fn block<'a>(src: &'a str, start: &str) -> &'a str {
    let i = src.find(start).unwrap_or_else(|| panic!("glm_dash.py: `{start}` not found")) + start.len();
    let j = src[i..].find("\"\"\"").expect("glm_dash.py: unterminated raw string") + i;
    &src[i..j]
}

fn main() {
    println!("cargo:rerun-if-changed=../qwen4_dash.py");
    // Python reads its source with universal newlines, so PAGE never holds a \r; a CRLF checkout must not change ours
    let src = fs::read_to_string("../qwen4_dash.py").expect("read ../qwen4_dash.py").replace("\r\n", "\n");
    let page = block(&src, "PAGE = r\"\"\"");
    let licenses = block(&src, "LICENSES = r\"\"\"");

    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
    gz.write_all(page.as_bytes()).unwrap();
    let gz = gz.finish().unwrap();
    let mut h: u64 = 0xcbf29ce484222325; // FNV-1a 64
    for b in page.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let out = env::var("OUT_DIR").unwrap();
    fs::write(Path::new(&out).join("page.html"), page).unwrap();
    fs::write(Path::new(&out).join("page.html.gz"), &gz).unwrap();
    fs::write(Path::new(&out).join("licenses.txt"), licenses).unwrap();
    fs::write(Path::new(&out).join("page.etag"), format!("\"{h:016x}\"")).unwrap();
}
