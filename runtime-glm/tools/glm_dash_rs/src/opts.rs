// opts.rs — command line parsing (same flags as glm_dash.py).
//   --listen-host --listen-port --upstream --log --timeout --sample --engine-dir --model --mtp

use std::env;

#[derive(Clone)]
pub struct Options {
    pub listen_host: String,
    pub listen_port: u16,
    pub upstream: String,
    pub log: Option<String>,
    pub timeout: u64,
    pub sample: f64,
    pub engine_dir: Option<String>,
    pub model: Option<String>,
    pub mtp: Option<u32>,
}

pub fn parse() -> Options {
    let mut o = Options {
        listen_host: "0.0.0.0".into(),
        listen_port: 8080,
        upstream: "http://127.0.0.1:8081".into(),
        log: None,
        timeout: 3600,
        sample: 2.0,
        engine_dir: None,
        model: None,
        mtp: None,
    };
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        let mut v = None;
        if a.starts_with("--") && i + 1 < args.len() { v = Some(args[i + 1].clone()); i += 1 }
        match a.as_str() {
            "--listen-host" => o.listen_host = v.unwrap_or_default(),
            "--listen-port" => o.listen_port = v.unwrap_or("8080".into()).parse().unwrap_or(8080),
            "--upstream" => o.upstream = v.unwrap_or_default(),
            "--log" => o.log = Some(v.unwrap_or_default()),
            "--timeout" => o.timeout = v.unwrap_or("3600".into()).parse().unwrap_or(3600),
            "--sample" => o.sample = v.unwrap_or("2".into()).parse().unwrap_or(2.0),
            "--engine-dir" => o.engine_dir = v,
            "--model" => o.model = v,
            "--mtp" => o.mtp = v.map(|x| x.parse().unwrap_or(0)),
            "--help" => {
                println!("glm_dash_rs --listen-host --listen-port --upstream --log --timeout --sample --engine-dir --model --mtp");
                std::process::exit(0);
            }
            _ => {}
        }
        i += 1;
    }
    o
}
