//! The gateway end to end against the fake engine (src/bin/fake_engine.rs): no GPU. Ported from
//! radiance-manager's router_ported.rs and e2e.rs (the behaviours llama-swap's tests checked, and
//! the manager's own), minus everything about per-model workers and memory.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const KEY: &str = "ported-key-456";

/// Two free loopback ports: the gateway's and the engine's. Kept clear of the production ports
/// (8000, 8001) and of the kernel's ephemeral range.
fn ports() -> (u16, u16) {
    use std::sync::atomic::{AtomicU16, Ordering};
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 23000 + (std::process::id() % 400) as u16 * 16;
    loop {
        let p = 23000 + (base - 23000 + NEXT.fetch_add(2, Ordering::SeqCst)) % 8000;
        if std::net::TcpListener::bind(("127.0.0.1", p)).is_ok() && std::net::TcpListener::bind(("127.0.0.1", p + 1)).is_ok() {
            return (p, p + 1);
        }
    }
}

struct Resp {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|_| panic!("not JSON ({}): {}", self.status, String::from_utf8_lossy(&self.body)))
    }
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).to_string()
    }
}

fn dechunk(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < b.len() {
        let Some(nl) = b[at..].windows(2).position(|w| w == b"\r\n") else { break };
        let n = usize::from_str_radix(std::str::from_utf8(&b[at..at + nl]).unwrap().trim(), 16).unwrap_or(0);
        at += nl + 2;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&b[at..at + n]);
        at += n + 2;
    }
    out
}

fn request(port: u16, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Resp {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap_or_else(|e| panic!("connect {path}: {e}"));
    let host = if headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("host")) { String::new() } else { "Host: x\r\n".into() };
    let mut req = format!("{method} {path} HTTP/1.1\r\n{host}Connection: close\r\nContent-Length: {}\r\n", body.len());
    for (k, v) in headers {
        req += &format!("{k}: {v}\r\n");
    }
    req += "\r\n";
    s.write_all(req.as_bytes()).unwrap();
    // The gateway may answer (413) and close before the whole body is sent.
    let _ = s.write_all(body);
    let mut out = Vec::new();
    s.read_to_end(&mut out).unwrap();
    let split = out.windows(4).position(|w| w == b"\r\n\r\n").expect("a response head");
    let head = String::from_utf8_lossy(&out[..split]).to_string();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let mut h = HashMap::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            h.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let raw = out[split + 4..].to_vec();
    let body = if h.get("transfer-encoding").is_some_and(|v| v.contains("chunked")) { dechunk(&raw) } else { raw };
    Resp { status, headers: h, body }
}

fn auth() -> String {
    format!("Bearer {KEY}")
}

/// The deployed shape in small: two text models (one with an adapter), three image models.
fn engine_models() -> Value {
    json!([
        {"id": "textgen", "max_model_len": 8192, "state": "resident"},
        {"id": "textgen:tools", "parent": "textgen", "state": "resident"},
        {"id": "scribe", "max_model_len": 4096},
        {"id": "krea2", "state": "parked"},
        {"id": "krea2-hq"},
        {"id": "qwen-image"},
        {"id": "moss"},
        {"id": "kroma-031"},
        {"id": "pinned"},
    ])
}

const ROUTES: &str = "  \"krea2-{profile}\":\n    model: krea2\n    for-each: lora-profile\n    skip: [default, base, edit]\n\
                      \x20   name: \"Krea 2 · {profile}\"\n    defaults: {lora_profile: \"{profile}\"}\n\
                      \x20 krea2-edit:\n    model: krea2\n    set: {mode: identity_edit}\n\
                      \x20 krea2-dual:\n    model: krea2\n    refuse: no dual sampler here\n\
                      \x20 kroma-mid:\n    model: kroma\n    set: {size: \"1024x1024\"}\n\
                      \x20 qwen-image-mid:\n    model: qwen-image\n    set: {size: \"1024x1024\"}\n\
                      \x20 textgen-fixed:\n    model: textgen\n    set: {temperature: 0.7, chat_template_kwargs: {enable_thinking: false}}\n\
                      \x20 textgen-tools:\n    model: textgen\n    set: {model: \"textgen:tools\"}\n\
                      \x20 qwen-edit:\n    model: qwen-image\n\
                      \x20 ghost-alias:\n    model: ghost\n";

const LORAS: &str = "krea2:\n  loras:\n    detail: example_detail_v1.0.safetensors\n    aster: example-aster.safetensors\n\
                     \x20   edit: example_edit_v2.safetensors\n\
                     \x20 profiles:\n    default: {detail: 0.9}\n    aster: {detail: 1.0, aster: 0.8}\n    base: {}\n    edit: {detail: 0.8, edit: 1}\n";

const MODELS: &str = "models:\n\
                      \x20 scribe:\n    reasoning-efforts: [xhigh]\n\
                      \x20 textgen:\n    display-name: Textgen\n    capabilities-in: [text, image]\n    capabilities-out: [text]\n    supports-function-calling: true\n\
                      \x20 krea2:\n    default-image-size: 768x768\n    capabilities-in: [text, image]\n    capabilities-out: [image]\n    high-quality: krea2-hq\n    lora-profile: default\n\
                      \x20   edit-lora: edit\n    edit-lora-profile: edit\n    edit-ref-boost: 2\n\
                      \x20 krea2-hq:\n    listed: false\n    lora-section: krea2\n    lora-profile: default\n    edit-lora: \"edit:1\"\n    edit-lora-profile: edit\n\
                      \x20 kroma:\n    capabilities-in: [text]\n    capabilities-out: [image]\n\
                      \x20 kroma-031:\n    capabilities-in: [text]\n    capabilities-out: [image]\n    enhance: true\n    enhance-steps: 12\n\
                      \x20 moss:\n    capabilities-in: [text]\n    capabilities-out: [image]\n\
                      \x20 pinned:\n    listed: false\n\
                      \x20 qwen-image:\n    capabilities-in: [text, image]\n    capabilities-out: [image]\n    description: Qwen\n\
                      \x20 hidden:\n    listed: false\n";

/// A gateway's directory: gateway.yaml (its routes `routes`, ROUTES unless changed), keys, LoRA
/// profiles and the fake engine's file. `extra` and `engine_section` are YAML lines, the latter
/// without their indentation.
struct Setup {
    dir: PathBuf,
    port: u16,
    engine_port: u16,
    engine: Value,
    extra: String,
    engine_section: String,
    routes: String,
    loras: String,
    models: String,
    mcp_default_image: String,
    mcp_default_edit: String,
}

impl Setup {
    fn new(tag: &str) -> Setup {
        let (port, engine_port) = ports();
        let dir = std::env::temp_dir().join(format!("gw-e2e-{tag}-{}-{port}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("loras")).unwrap();
        for f in ["example_detail_v1.0", "example_tone_e10", "example-aster", "example_edit_v2"] {
            std::fs::write(dir.join("loras").join(format!("{f}.safetensors")), "x").unwrap();
        }
        std::fs::write(dir.join("keys"), format!("{KEY}\n")).unwrap();
        Setup {
            dir,
            port,
            engine_port,
            engine: json!({"models": engine_models()}),
            extra: String::new(),
            engine_section: String::new(),
            routes: ROUTES.into(),
            loras: LORAS.into(),
            models: MODELS.into(),
            mcp_default_image: "krea2".into(),
            mcp_default_edit: "krea2".into(),
        }
    }

    fn write(&self) {
        let mut e = self.engine.clone();
        e["port"] = json!(self.engine_port);
        std::fs::write(self.dir.join("engine.json"), e.to_string()).unwrap();
        std::fs::write(self.dir.join("loras.yaml"), &self.loras).unwrap();
        let es: String = self.engine_section.lines().map(|l| format!("  {l}\n")).collect();
        let conf = format!(
            "listen: \"127.0.0.1:{port}\"\nkeys-file: keys\nlora-profiles: loras.yaml\n\
             lora-dir: loras\n{extra}\nengine:\n  binary: {fake}\n  config: engine.json\n  url: \"http://127.0.0.1:{ep}\"\n\
             \x20 health-poll-ms: 50\n  stop-timeout-s: 5\n  restart-backoff-s: 1\n{es}mcp:\n  store: mcp\n  public-url: \"http://localhost:8000\"\n\
             \x20 default-image: {def_img}\n  default-edit: {def_edit}\n{models}routes:\n{routes}",
            port = self.port,
            ep = self.engine_port,
            extra = self.extra,
            def_img = self.mcp_default_image,
            def_edit = self.mcp_default_edit,
            models = self.models,
            routes = self.routes,
            fake = env!("CARGO_BIN_EXE_radman-fake-engine"),
        );
        std::fs::write(self.dir.join("gateway.yaml"), conf).unwrap();
    }

    fn start(&self) -> Gw {
        self.write();
        let log = self.dir.join(format!("gateway-{}.log", tag()));
        let child = Command::new(env!("CARGO_BIN_EXE_radman-gateway"))
            .arg("--config")
            .arg(self.dir.join("gateway.yaml"))
            .stdout(Stdio::from(std::fs::File::create(&log).unwrap()))
            .stderr(Stdio::from(std::fs::File::create(log.with_extension("err")).unwrap()))
            .spawn()
            .unwrap();
        let g = Gw { child: Some(child), port: self.port, log };
        let t0 = Instant::now();
        while !g.logs().contains("listening on") {
            assert!(t0.elapsed() < Duration::from_secs(10), "the gateway did not listen: {}", g.logs());
            std::thread::sleep(Duration::from_millis(20));
        }
        g
    }
}

fn tag() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(1);
    N.fetch_add(1, Ordering::SeqCst)
}

impl Drop for Setup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

struct Gw {
    child: Option<Child>,
    port: u16,
    log: PathBuf,
}

impl Gw {
    fn logs(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default() + &std::fs::read_to_string(self.log.with_extension("err")).unwrap_or_default()
    }
    fn req(&self, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Resp {
        request(self.port, method, path, headers, body)
    }
    fn post(&self, path: &str, v: Value) -> Resp {
        self.req("POST", path, &[("Authorization", &auth()), ("Content-Type", "application/json")], v.to_string().as_bytes())
    }
    fn get(&self, path: &str) -> Resp {
        self.req("GET", path, &[("Authorization", &auth())], b"")
    }
    fn control(&self, path: &str) -> Resp {
        self.req("POST", path, &[], b"")
    }
    fn engine(&self) -> Value {
        self.get("/manager/status").json()["engine"].clone()
    }
    fn fake(&self) -> Value {
        self.get("/upstream/engine/fake/state").json()
    }
    fn cards(&self) -> Vec<Value> {
        self.get("/v1/models").json()["data"].as_array().unwrap().clone()
    }
    fn card(&self, id: &str) -> Option<Value> {
        self.cards().into_iter().find(|c| c["id"] == id)
    }
    fn mcp(&self, v: Value) -> Resp {
        self.req("POST", "/mcp", &[("Authorization", &auth()), ("Content-Type", "application/json"), ("Accept", "application/json, text/event-stream")],
                 v.to_string().as_bytes())
    }
    fn wait_for(&self, what: &str, f: impl Fn(&Gw) -> bool) {
        let t0 = Instant::now();
        while !f(self) {
            assert!(t0.elapsed() < Duration::from_secs(15), "timed out waiting for {what}\n{}", self.logs());
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    fn ready(&self) {
        self.wait_for("the engine to be ready", |g| g.engine()["state"] == "ready");
    }
    fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            unsafe { libc::kill(c.id() as i32, libc::SIGTERM) };
            let t0 = Instant::now();
            while c.try_wait().unwrap().is_none() {
                if t0.elapsed() > Duration::from_secs(20) {
                    let _ = c.kill();
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

impl Drop for Gw {
    fn drop(&mut self) {
        self.stop();
    }
}

fn alive(pid: i64) -> bool {
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

#[test]
fn auth_models_aliases_presets_and_health() {
    let s = Setup::new("auth");
    let g = s.start();
    let h = g.req("GET", "/health", &[], b"");
    assert_eq!((h.status, h.body.as_slice()), (200, b"OK".as_slice()));
    assert_eq!(g.req("GET", "/v1/models", &[], b"").status, 401);
    assert_eq!(g.req("GET", "/v1/models", &[("Authorization", "Bearer nope")], b"").status, 401);
    assert_eq!(g.req("GET", "/v1/models", &[("x-api-key", KEY)], b"").status, 200);
    g.ready();
    let ids: Vec<String> = g.cards().iter().map(|c| c["id"].as_str().unwrap().to_string()).collect();
    // The engine's models in its order (krea2-hq unlisted), then the routes whose model it serves.
    // textgen:tools is what the textgen-tools route sends: listed as the route only. krea2-dual is refused,
    // kroma-mid's model is not served: neither is listed.
    assert_eq!(ids, ["textgen", "scribe", "krea2", "qwen-image", "moss", "kroma-031", "krea2-aster", "krea2-edit", "qwen-image-mid", "textgen-fixed", "textgen-tools",
                     "qwen-edit"]);
    let card = g.get("/v1/models/qwen-edit").json();
    assert_eq!(card["parent"], "qwen-image");
    assert_eq!(card["capabilities"], json!({"in": ["text", "image"], "out": ["image"]}));
    assert_eq!(card["architecture"], json!({ "input_modalities": ["text", "image"], "output_modalities": ["image"] }));
    let textgen = g.card("textgen").unwrap();
    assert_eq!((textgen["name"].as_str(), textgen["state"].as_str(), textgen["context_length"].as_i64()), (Some("Textgen"), Some("resident"), Some(8192)));
    assert!(textgen.get("root").is_none(), "the engine's local path is not shown: {textgen}");
    assert!(g.card("textgen:tools").is_none());
    assert_eq!(g.get("/v1/models/textgen:tools").status, 404);
    assert_eq!(g.card("textgen-tools").unwrap()["parent"], "textgen");
    // The raw id still passes when a client names it.
    let r = g.post("/v1/chat/completions", json!({"model": "textgen:tools"}));
    assert_eq!((r.status, r.json()["received"]["model"].as_str()), (200, Some("textgen:tools")));
    assert_eq!(g.card("krea2-aster").unwrap()["name"], "Krea 2 · aster");
    assert_eq!(g.get("/v1/models/nope").status, 404);
    assert_eq!(g.get("/v1/models/krea2-hq").status, 404);
    // An id the gateway does not know goes to the engine as it is, which judges it.
    let r = g.post("/v1/chat/completions", json!({"model": "nope"}));
    assert_eq!((r.status, r.json()["received"]["model"].as_str()), (200, Some("nope")));
}

/// The listing answers before the engine ever did (gateway.yaml's models), and context_length,
/// which the engine reports only for a loaded model, is kept from its last report, in
/// model-meta-file across gateway restarts.
#[test]
fn context_length_is_the_engines_and_survives_a_restart() {
    let mut s = Setup::new("ctx");
    s.extra = "model-meta-file: meta.json\n".into();
    {
        let g = s.start();
        g.ready();
        let c = g.card("textgen-fixed").unwrap();
        assert_eq!(c["context_length"], 8192);
        assert_eq!(g.card("scribe").unwrap()["context_length"], 4096);
        assert!(g.card("krea2").unwrap().get("context_length").is_none());
    }
    // The engine now reports no lengths (nothing loaded) and is slow to start.
    s.engine = json!({"models": [{"id": "textgen"}, {"id": "scribe"}, {"id": "krea2"}], "start_ms": 3000});
    let g = s.start();
    let ids: Vec<String> = g.cards().iter().map(|c| c["id"].as_str().unwrap().to_string()).collect();
    assert!(ids.contains(&"textgen".to_string()) && ids.contains(&"krea2".to_string()) && !ids.contains(&"hidden".to_string()), "{ids:?}");
    assert_eq!(g.card("textgen").unwrap()["context_length"], 8192, "{}", g.logs());
    g.ready();
    assert_eq!(g.card("textgen").unwrap()["context_length"], 8192);
    assert_eq!(g.card("scribe").unwrap()["context_length"], 4096);
}

#[test]
fn reasoning_discovery_is_model_specific_and_inherited_by_routes() {
    let mut s = Setup::new("effort");
    s.routes.push_str("  scribe-alias:\n    model: scribe\n");
    let g = s.start();
    g.ready();
    let info = g.get("/model/info").json();
    let entries = info["data"].as_array().unwrap();
    for id in ["scribe", "scribe-alias"] {
        let card = g.card(id).unwrap();
        assert_eq!(card["reasoning_efforts"], json!(["xhigh"]));
        assert_eq!(card["default_reasoning_effort"], "xhigh");
        let model = &entries.iter().find(|e| e["model_name"] == id).unwrap()["model_info"];
        assert_eq!(model["supports_reasoning"], true);
        assert_eq!(model["supported_reasoning_efforts"], json!(["xhigh"]));
        assert_eq!(model["default_reasoning_effort"], "xhigh");
    }
    assert!(g.card("textgen").unwrap().get("reasoning_efforts").is_none());
}

#[test]
fn model_info_advertises_vision_and_dedicated_image_generation() {
    let s = Setup::new("info");
    let g = s.start();
    g.ready();
    assert_eq!(g.req("GET", "/v1/model/info", &[], b"").status, 401);
    let list = g.get("/v1/model/info").json();
    assert_eq!(list, g.get("/model/info").json());
    let entries = list["data"].as_array().unwrap();
    let info = |name: &str| entries.iter().find(|e| e["model_name"] == name).unwrap_or_else(|| panic!("{name}: {list}"))["model_info"].clone();
    assert_eq!(info("textgen-fixed"), json!({"mode": "chat", "supports_vision": true, "supported_output_modalities": ["text"], "supports_function_calling": true}));
    for name in ["krea2", "krea2-aster", "qwen-image", "qwen-edit"] {
        assert_eq!(info(name), json!({"mode": "image_generation", "supports_vision": true, "supported_output_modalities": ["image"]}));
    }
    // A refused route is not listed.
    assert!(entries.iter().all(|e| e["model_name"] != "krea2-dual"), "{list}");
    assert_eq!(info("krea2-edit")["supported_endpoints"], json!(["/v1/images/edits"]));
    assert!(!entries.iter().any(|e| e["model_name"] == "krea2-hq" || e["model_name"] == "hidden"));
}

#[test]
fn presets_and_aliases_rewrite_the_body_and_the_engine_sees_the_client() {
    let s = Setup::new("presets");
    let g = s.start();
    let r = g.post("/v1/chat/completions", json!({"model": "textgen-fixed", "temperature": 1.5, "chat_template_kwargs": {"x": 1}, "seed": 3}));
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    assert_eq!(v["received"], json!({"model": "textgen", "temperature": 0.7, "chat_template_kwargs": {"enable_thinking": false}, "seed": 3}));
    assert_eq!(r.headers["x-radiance-model"], "textgen");
    assert_eq!(v["xff"], "127.0.0.1");
    // The client's Host, never a loopback one (the engine's local-operator test), and never the
    // client's key.
    assert_eq!(v["host"], "x");
    let r = g.req("POST", "/v1/chat/completions", &[("Authorization", &auth()), ("Host", "localhost:8000")], br#"{"model":"textgen"}"#);
    assert_eq!(r.json()["host"], "radman-gateway");
    assert_eq!(r.json()["keyed"], false);
    // A text adapter through set.model.
    assert_eq!(g.post("/v1/chat/completions", json!({"model": "textgen-tools"})).json()["received"]["model"], "textgen:tools");
    // An alias: the body unchanged but the name.
    let body = json!({"model": "qwen-edit", "prompt": "a cup", "size": "512x512", "n": 1, "seed": 9, "extra": {"nested": [1, 2, {"k": "v"}]}});
    let mut want = body.clone();
    want["model"] = json!("qwen-image");
    assert_eq!(g.post("/v1/images/generations", body).json()["received"], want);
    // A body that is not JSON, or names no model, goes as it is.
    let r = g.req("POST", "/v1/completions", &[("Authorization", &auth()), ("Content-Type", "text/plain")], b"hello");
    assert_eq!((r.status, r.json()["received"].clone()), (200, Value::Null));
    assert_eq!(g.post("/v1/embeddings", json!({"input": "x"})).json()["received"], json!({"input": "x"}));
    // Other methods and paths go through too (upstream's video jobs, tokenizer).
    assert_eq!(g.get("/v1/videos/abc").json()["path"], "/v1/videos/abc");
}

/// LoRA profiles: `lora_profile` (the request's, or a route's defaults) becomes the engine's
/// `loras`, each LoRA named by its file under lora-dir; a model's default profile when none and no
/// LoRAs are named; never a profile with explicit LoRAs.
#[test]
fn lora_profiles_become_the_engines_loras() {
    let s = Setup::new("loras");
    let g = s.start();
    let gen = |v: Value| {
        let r = g.post("/v1/images/generations", v);
        (r.status, if r.status == 200 { r.json()["received"].clone() } else { r.json() })
    };
    let aster = json!([{"name": "example_detail_v1.0", "weight": 1.0}, {"name": "example-aster", "weight": 0.8}]);
    assert_eq!(gen(json!({"model": "krea2-aster", "prompt": "p"})), (200, json!({"model": "krea2", "size": "768x768", "prompt": "p", "loras": aster})));
    assert_eq!(gen(json!({"model": "krea2", "prompt": "p", "lora_profile": "aster"})).1["loras"], aster);
    // The model's default; an empty profile sends none; explicit LoRAs win over a route default.
    assert_eq!(gen(json!({"model": "krea2", "prompt": "p"})).1["loras"], json!([{"name": "example_detail_v1.0", "weight": 0.9}]));
    assert_eq!(gen(json!({"model": "krea2", "prompt": "p", "lora_profile": "base"})).1, json!({"model": "krea2", "size": "768x768", "prompt": "p"}));
    assert_eq!(gen(json!({"model": "krea2-aster", "prompt": "p", "loras": ["mine:0.5"]})).1, json!({"model": "krea2", "size": "768x768", "prompt": "p", "loras": ["mine:0.5"]}));
    assert_eq!(gen(json!({"model": "krea2", "prompt": "a <lora:mine>"})).1, json!({"model": "krea2", "size": "768x768", "prompt": "a <lora:mine>"}));
    let (st, e) = gen(json!({"model": "krea2", "prompt": "p", "lora_profile": "aster", "loras": ["x"]}));
    assert!(st == 400 && e["error"]["message"].as_str().unwrap().contains("not both"), "{e}");
    let (st, e) = gen(json!({"model": "krea2", "prompt": "p", "lora_profile": "nope"}));
    assert!(st == 400 && e["error"]["message"].as_str().unwrap().contains("unknown LoRA profile: nope"), "{e}");
    let (st, _) = gen(json!({"model": "qwen-image", "prompt": "p", "lora_profile": "aster"}));
    assert_eq!(st, 400);
    // The edit route: an identity edit (edits endpoint, its LoRA first, its default stack, no
    // `mode`); the old `steps` is upstream's num_inference_steps.
    let r = g.post("/v1/images/generations", json!({"model": "krea2-edit", "prompt": "p", "steps": 6})).json();
    assert_eq!(r["path"], "/v1/images/edits");
    let r = &r["received"];
    assert_eq!(r["loras"], json!([{"name": "example_edit_v2", "weight": 1.0}, {"name": "example_detail_v1.0", "weight": 0.8}]));
    assert_eq!((r["num_inference_steps"].as_i64(), r.get("steps"), r.get("mode")), (Some(6), None, None));
    // A text request is left alone: no default profile, `steps` untouched.
    assert_eq!(g.post("/v1/chat/completions", json!({"model": "textgen", "steps": 2})).json()["received"], json!({"model": "textgen", "steps": 2}));

    // A form: the same, `loras` as JSON text, the picture byte for byte.
    let bnd = "----radloras";
    let img: Vec<u8> = (0..300_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    let form = |fields: &[(&str, &str)]| {
        let mut b = Vec::new();
        for (k, v) in fields {
            b.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
        }
        b.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
        b.extend_from_slice(&img);
        b.extend_from_slice(format!("\r\n--{bnd}--\r\n").as_bytes());
        b
    };
    let ct = format!("multipart/form-data; boundary={bnd}");
    let edit = |fields: &[(&str, &str)]| g.req("POST", "/v1/images/edits", &[("Authorization", &auth()), ("Content-Type", &ct)], &form(fields));
    let r = edit(&[("model", "krea2-aster"), ("prompt", "x"), ("steps", "4")]);
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    let f = &v["fields"];
    assert_eq!(f["model"], "krea2");
    assert!(f.get("lora_profile").is_none() && f.get("steps").is_none(), "{f}");
    assert_eq!(serde_json::from_str::<Value>(f["loras"].as_str().unwrap()).unwrap(), aster);
    assert_eq!(f["num_inference_steps"], "4");
    assert_eq!(v["files"][0]["bytes"], img.len());
    let r = edit(&[("model", "krea2-aster"), ("prompt", "x"), ("loras", "[\"mine\"]")]);
    assert_eq!(r.json()["fields"]["loras"], "[\"mine\"]");
    assert_eq!(edit(&[("model", "krea2"), ("prompt", "x"), ("lora_profile", "aster"), ("lora", "x")]).status, 400);
}

#[test]
fn multipart_edit_passes_the_image_through_byte_for_byte_and_the_body_cap_holds() {
    let mut s = Setup::new("multipart");
    let g = s.start();
    let bnd = "----radtest7MA4YWxk";
    let img: Vec<u8> = (0..3_000_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen-edit\r\n").as_bytes());
    body.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
    body.extend_from_slice(&img);
    body.extend_from_slice(format!("\r\n--{bnd}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nred\r\n--{bnd}--\r\n").as_bytes());
    let ct = format!("multipart/form-data; boundary={bnd}");
    let r = g.req("POST", "/v1/images/edits", &[("Authorization", &auth()), ("Content-Type", &ct)], &body);
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    assert_eq!((v["fields"]["model"].as_str(), v["fields"]["prompt"].as_str()), (Some("qwen-image"), Some("red")));
    assert_eq!(v["files"][0]["bytes"], img.len());
    let sum = img.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ *x as u64).wrapping_mul(0x100000001b3));
    assert_eq!(v["files"][0]["sum"], sum.to_string());
    drop(g);
    s.extra = "max-body-mib: 1\n".into();
    let g = s.start();
    assert_eq!(g.req("POST", "/v1/images/edits", &[("Authorization", &auth()), ("Content-Type", &ct)], &body).status, 413);
}

#[test]
fn sse_streams_through_and_a_client_disconnect_cancels_the_engine_request() {
    let s = Setup::new("sse");
    let g = s.start();
    let r = g.post("/v1/chat/completions", json!({"model": "textgen", "stream": true, "fake_chunks": 4}));
    assert_eq!(r.status, 200);
    assert_eq!(r.headers["content-type"], "text/event-stream");
    let text = r.text();
    assert_eq!(text.matches("data: ").count(), 5);
    assert!(text.ends_with("data: [DONE]\n\n"));

    // Chunks arrive as they are made, not at the end.
    let mut c = TcpStream::connect(("127.0.0.1", g.port)).unwrap();
    let body = json!({"model": "textgen", "stream": true, "fake_chunks": 1000, "fake_delay_ms": 100}).to_string();
    write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", auth(), body.len()).unwrap();
    let mut rd = BufReader::new(c.try_clone().unwrap());
    let t0 = Instant::now();
    let mut line = String::new();
    loop {
        line.clear();
        rd.read_line(&mut line).unwrap();
        if line.starts_with("data: ") {
            break;
        }
    }
    assert!(t0.elapsed() < Duration::from_secs(2));
    drop(rd);
    c.shutdown(std::net::Shutdown::Both).unwrap();
    drop(c);
    g.wait_for("the engine to see the stream cancelled", |g| g.fake()["cancelled"] == 1);
    g.wait_for("in_flight 0", |g| g.engine()["in_flight"] == 0);

    // A non-streaming request whose client leaves before the reply.
    let mut c = TcpStream::connect(("127.0.0.1", g.port)).unwrap();
    let body = json!({"model": "textgen", "fake_delay_ms": 10000}).to_string();
    write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: {}\r\nContent-Length: {}\r\n\r\n{body}", auth(), body.len()).unwrap();
    g.wait_for("the request to reach the engine", |g| g.fake()["in_flight"] == 1);
    drop(c);
    g.wait_for("the engine to see the request cancelled", |g| g.fake()["cancelled"] == 2);
}

#[test]
fn requests_hold_while_the_engine_starts_and_time_out_with_503() {
    let mut s = Setup::new("hold");
    s.engine["start_ms"] = json!(1500);
    let g = s.start();
    let t0 = Instant::now();
    let hs: Vec<_> = (0..4)
        .map(|i| {
            let port = g.port;
            std::thread::spawn(move || {
                request(port, "POST", "/v1/chat/completions", &[("Authorization", &auth())], json!({"model": "textgen", "n": i}).to_string().as_bytes()).status
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(400));
    let st = g.engine();
    assert_eq!((st["state"].as_str(), st["held"].as_i64()), (Some("starting"), Some(4)), "{st}");
    for h in hs {
        assert_eq!(h.join().unwrap(), 200);
    }
    assert!(t0.elapsed() >= Duration::from_millis(1300));
    assert_eq!(g.engine()["starts"], 1);
    drop(g);

    // A start that outlasts hold-timeout-s: 503 with Retry-After, not a hang.
    s.engine["start_ms"] = json!(60000);
    s.extra = "hold-timeout-s: 2\nretry-after-s: 7\n".into();
    let g = s.start();
    let t0 = Instant::now();
    let r = g.post("/v1/chat/completions", json!({"model": "textgen"}));
    assert_eq!(r.status, 503);
    assert_eq!(r.headers["retry-after"], "7");
    assert!(r.text().contains("the engine is starting"), "{}", r.text());
    assert!(t0.elapsed() >= Duration::from_secs(2) && t0.elapsed() < Duration::from_secs(5));
}

#[test]
fn a_crashed_engine_is_restarted_and_a_failing_one_is_reported() {
    let mut s = Setup::new("crash");
    let g = s.start();
    g.ready();
    let pid1 = g.engine()["pid"].as_i64().unwrap();
    assert_eq!(g.req("POST", "/upstream/engine/fake/crash", &[("Authorization", &auth())], b"").status, 502);
    g.wait_for("the restart", |g| g.engine()["starts"] == 2 && g.engine()["state"] == "ready");
    let st = g.engine();
    assert_eq!(st["last_exit"]["code"], 3);
    assert_ne!(st["pid"].as_i64().unwrap(), pid1);
    assert!(!alive(pid1));
    assert_eq!(g.post("/v1/chat/completions", json!({"model": "textgen"})).status, 200);
    drop(g);

    s.engine["fail_start"] = json!("startup failed on purpose");
    s.extra = "hold-timeout-s: 1\n".into();
    let g = s.start();
    g.wait_for("a failed start", |g| !g.engine()["last_failure"].is_null());
    let r = g.post("/v1/chat/completions", json!({"model": "textgen"}));
    assert_eq!(r.status, 503);
    assert!(r.text().contains("startup failed on purpose"), "{}", r.text());
}

/// The engine is the binary gateway.yaml names, run directly with --config and RADIANCE_HOME;
/// it is stopped with the gateway; POST /manager/stop holds it down until /manager/start, and
/// /manager/restart starts a new one.
#[test]
fn the_engine_is_the_named_binary_and_follows_the_gateways_control() {
    let mut s = Setup::new("supervise");
    s.engine_section = "radiance-home: home\n".into();
    let mut g = s.start();
    g.ready();
    let st = g.fake();
    let pid = st["pid"].as_i64().unwrap();
    assert_eq!(g.engine()["pid"], pid, "the pid the gateway reports is the process serving");
    assert_eq!(PathBuf::from(st["exe"].as_str().unwrap()), PathBuf::from(env!("CARGO_BIN_EXE_radman-fake-engine")).canonicalize().unwrap());
    let args: Vec<&str> = st["args"].as_array().unwrap().iter().map(|a| a.as_str().unwrap()).collect();
    assert_eq!(&args[1..], ["--config", s.dir.join("engine.json").to_str().unwrap()]);
    assert_eq!(st["radiance_home"], json!(s.dir.join("home").to_string_lossy()));
    assert_eq!(g.req("POST", "/manager/restart", &[("Authorization", &auth())], b"").status, 202);
    g.wait_for("a new engine", |g| g.engine()["starts"] == 2 && g.engine()["state"] == "ready");
    assert!(!alive(pid));
    assert_eq!(g.control("/manager/stop").status, 200);
    assert_eq!(g.engine()["state"], "stopped");
    let r = g.post("/v1/chat/completions", json!({"model": "textgen"}));
    assert!(r.status == 503 && r.text().contains("POST /manager/start"), "{}", r.text());
    assert_eq!(g.control("/manager/start").status, 200);
    assert_eq!(g.post("/v1/chat/completions", json!({"model": "textgen"})).status, 200);
    let pid = g.engine()["pid"].as_i64().unwrap();
    g.stop();
    assert!(!alive(pid), "the engine outlived the gateway");
    assert!(g.logs().contains("SIGTERM"), "{}", g.logs());
}

/// /admin and the engine's other operator routes are refused by the gateway itself, in every
/// spelling: through the gateway every caller is loopback (and keyed) to the engine.
#[test]
fn operator_paths_are_refused_in_every_spelling_and_never_reach_the_engine() {
    let s = Setup::new("refused");
    let g = s.start();
    g.ready();
    let a = [("Authorization", auth()), ("Content-Type", "application/json".to_string())];
    let a: Vec<(&str, &str)> = a.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let body = br#"{"model":"textgen","messages":[]}"#;
    let variants = [
        "/admin/fleet", "/admin/reload", "/admin/models/textgen/unload", "//admin/fleet", "/%61dmin/fleet", "/%2561dmin/fleet",
        "/admin%2Ffleet", "/./admin/fleet", "/v1/../admin/reload", "/v1/%2e%2e/admin/reload", "/v1//../admin/fleet", "/Admin/fleet",
        "/admin%5Cfleet", "/admin?x=1", "/diagnostics", "/reset_prefix_cache", "/sessions", "/sessions/x", "/v1/load_lora_adapter",
        "/load_lora_adapter", "/v1/unload_lora_adapter", "/v1/%73essions", "/upstream/engine/admin/fleet", "/upstream/textgen//admin/reload",
        "/upstream/engine/%61dmin/fleet", "/upstream/engine/x/../admin/fleet", "/upstream/engine/diagnostics",
        "/upstream/engine/v1/load_lora_adapter",
    ];
    let mut bad = Vec::new();
    for v in variants {
        for method in ["GET", "POST", "DELETE"] {
            let r = g.req(method, v, &a, if method == "POST" { body } else { b"" });
            if r.status != 403 || r.text().contains("reached") || !r.text().contains("permission_error") {
                bad.push(format!("{method} {v}: {} {}", r.status, r.text().trim()));
            }
        }
    }
    assert!(bad.is_empty(), "not refused by the gateway:\n  {}\n", bad.join("\n  "));
    assert_eq!(g.fake()["requests"], 0);
    // Ordinary paths still go through, and a path that only looks alike is not refused.
    assert_eq!(g.req("GET", "/upstream/engine/health", &a, b"").status, 200);
    assert_ne!(g.req("GET", "/upstream/engine/administrator", &a, b"").status, 403);
    assert_ne!(g.req("GET", "/upstream/engine/v1/admin/x", &a, b"").status, 403);
    // /running is the gateway's view of /admin/fleet (it reaches it as the engine's operator).
    let run = g.get("/running").json();
    let models: Vec<(&str, &str)> = run["running"].as_array().unwrap().iter().map(|r| (r["model"].as_str().unwrap(), r["state"].as_str().unwrap())).collect();
    assert_eq!(models, [("textgen", "ready"), ("textgen:tools", "ready"), ("krea2", "parked")]);
    // Gateway control is loopback only; from loopback no key is needed.
    assert_eq!(g.control("/manager/nope").status, 404);
}

/// `high-quality`: the variant is reached by the MCP tools' quality "high" through every route of
/// its model, with the route's fields; never listed (nor in the MCP tools); an HTTP client's
/// OpenAI `quality` stays on the model and passes on as sent.
#[test]
fn only_the_mcp_tools_reach_the_unlisted_high_quality_variant() {
    let s = Setup::new("hq");
    let g = s.start();
    g.ready();
    let tools = g.mcp(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})).json();
    let generate = &tools["result"]["tools"][0]["inputSchema"]["properties"];
    let ids: Vec<&str> = generate["model"]["enum"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    // The edit preset is in generate_image's list too (the MCP crate lists every image ID there).
    assert_eq!(ids, ["krea2", "qwen-image", "moss", "kroma-031", "krea2-aster", "krea2-edit", "qwen-image-mid", "qwen-edit"], "{tools}");
    let q = generate["quality"]["description"].as_str().unwrap();
    assert!(q.contains("krea2, krea2-aster") && !q.contains("qwen"), "{q}");
    for body in [
        json!({"model": "krea2-aster", "prompt": "x", "quality": "high"}),
        json!({"model": "krea2-aster", "prompt": "x", "quality": "high", "_high_quality": true}),
    ] {
        let r = g.post("/v1/images/generations", body.clone());
        assert_eq!(r.headers["x-radiance-model"], "krea2");
        assert_eq!(r.json()["received"]["quality"], "high");
        assert_eq!(r.json()["received"]["model"], "krea2");
    }
    let call = |id: u32, model: &str, quality: &str| {
        g.mcp(json!({"jsonrpc": "2.0", "id": id, "method": "tools/call",
                     "params": {"name": "generate_image", "arguments": {"prompt": "x", "model": model, "quality": quality, "request_id": format!("r{id}")}}}))
    };
    call(2, "krea2-aster", "standard");
    assert_eq!(g.fake()["last"]["model"], "krea2");
    call(3, "krea2-aster", "high");
    let last = g.fake()["last"].clone();
    assert_eq!(last["model"], "krea2-hq", "{}", g.logs());
    assert!(last.get("quality").is_none() && last.get("_high_quality").is_none(), "{last}");
    assert_eq!(last["loras"][1]["name"], "example-aster");
    call(4, "qwen-image", "high");
    assert_eq!(g.fake()["last"]["model"], "qwen-image");
}

#[test]
fn mcp_transport_auth_catalog_and_direct_call_errors() {
    let s = Setup::new("mcp");
    let g = s.start();
    g.ready();
    assert_eq!(g.req("POST", "/mcp", &[], b"{}").status, 401);
    assert_eq!(g.get("/mcp").status, 405);
    assert_eq!(g.req("POST", "/mcp", &[("Origin", "http://evil.test")], b"{}").status, 403);
    let init = g.mcp(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                            "params": {"protocolVersion": "2025-11-25", "clientInfo": {"name": "test", "version": "1"}, "capabilities": {}}}));
    assert_eq!(init.status, 200);
    assert_eq!(g.mcp(json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).status, 202);
    let wrong = g.mcp(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                             "params": {"name": "generate_image", "arguments": {"prompt": "a cat", "model": "old-comfy-name"}}})).json();
    assert_eq!(wrong["result"]["isError"], true);
    assert_eq!(g.mcp(json!({"jsonrpc": "2.0", "id": 3, "method": "bogus"})).json()["error"]["code"], -32601);
    assert_eq!(g.mcp(json!([])).status, 400);
    assert_eq!(g.fake()["requests"], 0);
}

#[test]
fn litellm_mcp_rest_discovers_and_calls_the_native_tools() {
    let mut s = Setup::new("rest");
    let g = s.start();
    g.ready();
    assert_eq!(g.req("GET", "/v1/mcp/server", &[], b"").status, 401);
    let servers = g.get("/v1/v1/mcp/server").json();
    assert_eq!(servers, g.get("/v1/mcp/server").json());
    assert_eq!(servers[0]["server_id"], "radiance-image");
    let tools = g.get("/v1/mcp-rest/tools/list?server_id=radiance-image").json();
    let native = g.mcp(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})).json();
    assert_eq!(tools, native["result"]);
    assert_eq!(g.get("/mcp-rest/tools/list?server_id=unknown").status, 404);
    let ticket = g.post("/v1/mcp-rest/tools/call", json!({"server_id": "radiance-image", "name": "upload_image", "arguments": {}})).json();
    assert!(ticket["structuredContent"]["upload_url"].as_str().unwrap().contains("/mcp/uploads/"));
    drop(g);
    s.engine_section.clear();
    std::fs::write(s.dir.join("extra-mcp"), "").unwrap();
    let conf_off = |s: &Setup| {
        s.write();
        let t = std::fs::read_to_string(s.dir.join("gateway.yaml")).unwrap().replace("mcp:\n", "mcp:\n  enabled: false\n");
        std::fs::write(s.dir.join("gateway.yaml"), t).unwrap();
    };
    conf_off(&s);
    let log = s.dir.join("off.log");
    let child = Command::new(env!("CARGO_BIN_EXE_radman-gateway")).arg("--config").arg(s.dir.join("gateway.yaml"))
        .stdout(Stdio::from(std::fs::File::create(&log).unwrap())).stderr(Stdio::null()).spawn().unwrap();
    let g = Gw { child: Some(child), port: s.port, log };
    g.wait_for("listening", |g| g.logs().contains("listening on"));
    assert_eq!(g.get("/v1/mcp/server").json(), json!([]));
    assert_eq!(g.get("/mcp-rest/tools/list").status, 404);
}

#[test]
fn chat_attachments_reach_mcp_without_a_put() {
    let mut s = Setup::new("mcpchat");
    s.routes = format!("{ROUTES}  revise:\n    model: krea2\n    set: {{fake_mcp_image: true, mode: identity_edit}}\n");
    let g = s.start();
    g.ready();
    let listing = g.mcp(json!({"jsonrpc":"2.0","id":1,"method":"tools/list"})).json();
    let edit = listing["result"]["tools"].as_array().unwrap().iter().find(|t| t["name"] == "edit_image").unwrap();
    let a = "data:image/png;base64,iVBORw0KGgpmaXh0dXJl";
    let b = "data:image/png;base64,iVBORw0KGgpzZWNvbmQ=";
    let mut chat = json!({"model":"textgen","messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":a}},{"type":"image_url","image_url":{"url":b}},
        {"type":"text","text":"Combine them"}]}]});
    let send = |body: &Value| g.post("/v1/chat/completions", body.clone()).json()["received"]["messages"][0]["content"].clone();
    assert_eq!(send(&chat), chat["messages"][0]["content"]);
    chat["tools"] = json!([{"type":"function","function":{"name":"mcp__images__editImage_123","description":edit["description"],"parameters":edit["inputSchema"]}}]);
    let content = send(&chat);
    assert_eq!(content, send(&chat));
    let refs: Vec<_> = content[3]["text"].as_str().unwrap().split_whitespace().filter(|w| w.starts_with("attach_")).collect();
    assert_eq!(refs.len(), 2);
    assert_ne!(refs[0], refs[1]);
    let call = |images: Value| g.mcp(json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
        "params":{"name":"edit_image","arguments":{"model":"revise","image":images,"prompt":"combine"}}})).json();
    let edited = call(json!([refs[1],refs[0]]));
    let result = &edited["result"]["structuredContent"];
    assert_eq!(result["status"], "completed", "{edited}");
    assert_eq!(result["result"]["request"]["images"], json!([{"image_url":b},{"image_url":a}]));
    assert_eq!(call(json!("attach_00000000000000000000000000000000"))["result"]["isError"], true);
}

/// An MCP generation, upload and edit go through the routes, profiles and proxy like any request;
/// a reload changes the next tools/list.
#[test]
fn mcp_upload_generation_edit_and_presets_use_the_normal_dispatch() {
    let mut s = Setup::new("mcpjobs");
    s.routes = format!(
        "{ROUTES}  render:\n    model: krea2\n    set: {{fake_mcp_image: true}}\n  revise:\n    model: krea2\n    set: {{fake_mcp_image: true, mode: identity_edit}}\n"
    );
    let g = s.start();
    g.ready();
    let generated = g.mcp(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": "generate_image", "arguments": {"prompt": "a cat", "seed": 0, "steps": 7, "model": "render", "request_id": "direct"}}})).json();
    let result = &generated["result"]["structuredContent"];
    assert_eq!(result["status"], "completed", "{generated}");
    let req = &result["result"]["request"];
    assert_eq!((req["model"].as_str(), req["num_inference_steps"].as_i64(), req["seed"].as_i64()), (Some("krea2"), Some(7), Some(0)), "{req}");
    assert_eq!(req["loras"][0]["name"], "example_detail_v1.0");
    let image = result["result"]["images"][0]["image"].as_str().unwrap();
    let download = g.req("GET", &format!("/mcp/media/{image}"), &[], b"");
    assert_eq!(download.status, 200);
    let ticket = g.mcp(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "upload_image", "arguments": {}}})).json();
    let url = ticket["result"]["structuredContent"]["upload_url"].as_str().unwrap();
    let path = url.strip_prefix("http://localhost:8000").unwrap();
    let upload = g.req("PUT", path, &[], b"\x89PNG\r\n\x1a\ninput");
    assert_eq!(upload.status, 200);
    let reference = upload.json()["image"].clone();
    let edited = g.mcp(json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                              "params": {"name": "edit_image", "arguments": {"prompt": "combine", "model": "revise", "image": [image, reference]}}})).json();
    let result = &edited["result"]["structuredContent"];
    assert_eq!(result["status"], "completed", "{edited}");
    assert!(result["result"]["request"].get("mode").is_none(), "{result}");
    assert_eq!(result["result"]["request"]["loras"][0], json!({"name": "example_edit_v2", "weight": 1.0}));
    assert_eq!(result["result"]["request"]["images"].as_array().unwrap().len(), 2);
    // The PUT ticket also works as an edit source without exposing a GET endpoint.
    assert_eq!(g.req("GET", path, &[], b"").status, 401);
    let via_ticket = g.mcp(json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call",
        "params": {"name": "edit_image", "arguments": {"prompt": "combine", "model": "revise", "image": [image, url]}}})).json();
    let replay = &via_ticket["result"]["structuredContent"];
    assert_eq!(replay["status"], "completed", "{via_ticket}");
    assert_eq!(replay["result"]["request"]["images"], result["result"]["request"]["images"]);
    // Reload: gateway.yaml (its routes) re-read, the engine told to re-read its own (SIGHUP).
    s.routes = s.routes.replace("  qwen-edit:", "  renamed-edit:");
    s.write();
    let r = g.control("/manager/reload");
    assert_eq!(r.status, 200, "{}", r.text());
    let tools = g.mcp(json!({"jsonrpc": "2.0", "id": 4, "method": "tools/list"})).json().to_string();
    assert!(tools.contains("renamed-edit") && !tools.contains("qwen-edit"));
    g.wait_for("the engine's SIGHUP", |g| g.fake()["hups"] == 1);
    // A reload that does not load is refused whole.
    s.routes = "  x:\n    model: 3\n".into();
    s.write();
    assert_eq!(g.control("/manager/reload").status, 422);
    assert!(g.card("renamed-edit").is_some());
}

#[test]
fn logs_carry_the_engine_prefix_and_stream() {
    let s = Setup::new("logs");
    let g = s.start();
    g.ready();
    assert!(g.logs().contains("[engine] I fake engine"), "{}", g.logs());
    let t = g.get("/logs?source=engine&lines=50").text();
    assert!(t.contains("[engine] [gateway] ready after"), "{t}");
    let mut c = TcpStream::connect(("127.0.0.1", g.port)).unwrap();
    write!(c, "GET /logs/stream/upstream HTTP/1.1\r\nHost: x\r\nAuthorization: {}\r\n\r\n", auth()).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut rd = BufReader::new(c);
    let mut seen = String::new();
    let t0 = Instant::now();
    g.control("/manager/reload");
    while !seen.contains("reloaded") && t0.elapsed() < Duration::from_secs(5) {
        let mut l = String::new();
        if rd.read_line(&mut l).unwrap_or(0) == 0 {
            break;
        }
        seen += &l;
    }
    assert!(seen.contains("I fake engine") && seen.contains("reloaded"), "{seen}");
    let m = g.get("/metrics").text();
    assert!(m.contains("radman_gateway_engine_state{state=\"ready\"} 1") && m.contains("radman_gateway_engine_starts_total 1"), "{m}");
}

/// `supervise = false`: someone else runs the engine; the gateway follows its /health, holds
/// requests while it is down, and sends the engine's key when it has one.
#[test]
fn an_engine_run_by_someone_else_is_followed_and_keyed() {
    let mut s = Setup::new("unsup");
    s.engine["api_key"] = json!("engine-secret");
    s.engine_section = "supervise: false\napi-key-env: GW_TEST_ENGINE_KEY\n".into();
    s.write();
    let log = s.dir.join("g.log");
    let child = Command::new(env!("CARGO_BIN_EXE_radman-gateway"))
        .arg("--config")
        .arg(s.dir.join("gateway.yaml"))
        .env("GW_TEST_ENGINE_KEY", "engine-secret")
        .stdout(Stdio::from(std::fs::File::create(&log).unwrap()))
        .stderr(Stdio::from(std::fs::File::create(log.with_extension("err")).unwrap()))
        .spawn()
        .unwrap();
    let g = Gw { child: Some(child), port: s.port, log };
    g.wait_for("listening", |g| g.logs().contains("listening on"));
    assert_eq!(g.engine()["state"], "starting");
    let port = g.port;
    let held = std::thread::spawn(move || request(port, "POST", "/v1/chat/completions", &[("Authorization", &auth())], br#"{"model":"textgen"}"#));
    std::thread::sleep(Duration::from_millis(300));
    let mut engine = Command::new(env!("CARGO_BIN_EXE_radman-fake-engine")).arg("--config").arg(s.dir.join("engine.json")).stdout(Stdio::null()).spawn().unwrap();
    let r = held.join().unwrap();
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["keyed"], true);
    g.ready();
    assert_eq!(g.get("/running").json()["running"].as_array().unwrap().len(), 3);
    assert_eq!(g.control("/manager/restart").status, 409);
    let _ = engine.kill();
    let _ = engine.wait();
    g.wait_for("the engine noticed gone", |g| g.engine()["state"] == "starting");
}

/// `--check` loads everything and names what is missing; a typo refuses the file.
#[test]
fn check_and_print_config() {
    let s = Setup::new("check");
    s.write();
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_radman-gateway")).arg("--config").arg(s.dir.join("gateway.yaml")).args(args).output().unwrap();
    let ok = run(&["--check"]);
    assert!(ok.status.success(), "{}{}", String::from_utf8_lossy(&ok.stdout), String::from_utf8_lossy(&ok.stderr));
    let p = String::from_utf8_lossy(&run(&["--print-config"]).stdout).to_string();
    assert!(p.contains("(1 keys)") && !p.contains(KEY) && p.contains("route krea2-aster"), "{p}");
    // Each refused with the file, the place and the line, and a non-zero exit.
    let good = std::fs::read_to_string(s.dir.join("gateway.yaml")).unwrap();
    let refused = |text: String, want: &str| {
        std::fs::write(s.dir.join("gateway.yaml"), text).unwrap();
        let r = run(&["--check"]);
        let err = String::from_utf8_lossy(&r.stderr).to_string();
        assert!(!r.status.success(), "{want}: {err}");
        assert!(err.contains("gateway.yaml: ") && err.contains(want) && err.contains("line"), "{want}: {err}");
    };
    refused(good.clone() + "max-in-flite: 3\n", "unknown field `max-in-flite`");
    refused(good.clone() + "  qwen-edit:\n    model: qwen-image\n", "duplicate key `qwen-edit`");
    refused(good.replace("lora-dir: loras", "lora-dir: loras\nretry-after-s: \"5\""), "retry-after-s: invalid type");
    refused(good.replace("default-image: krea2", "default-image: 1.0"), "a string");
    refused(good.replace("health-poll-ms: 50", "health-poll-ms: 50\n  health-poll-ms: 60"), "duplicate field `health-poll-ms`");
    // A bad loras.yaml: refused too, naming loras.yaml.
    std::fs::write(s.dir.join("gateway.yaml"), &good).unwrap();
    std::fs::write(s.dir.join("loras.yaml"), format!("{LORAS}krea2: {{}}\n")).unwrap();
    let r = run(&["--check"]);
    let err = String::from_utf8_lossy(&r.stderr).to_string();
    assert!(!r.status.success() && err.contains("loras.yaml: duplicate key `krea2`") && err.contains("line"), "{err}");
}

/// Radium's image fields: `mode` translated (generate, identity_edit) or refused (enhance, 501);
/// `variations`, `branch_at_percent` and `stages` refused (400) unless neutral; `reference_position`
/// passed on; a refused route (krea2-dual) and a route or model the engine does not serve
/// (kroma) answered by the gateway, never reaching the engine. JSON and forms alike.
#[test]
fn image_modes_are_translated_and_radium_only_fields_refused() {
    let s = Setup::new("modes");
    let g = s.start();
    g.ready();
    let post = |path: &str, v: Value| {
        let r = g.post(path, v);
        (r.status, r.json())
    };
    let requests = || g.fake()["requests"].as_i64().unwrap();
    // generate: upstream's plain request; a generation unless it carries pictures.
    let (st, v) = post("/v1/images/edits", json!({"model": "krea2", "prompt": "p", "mode": "generate", "lora_profile": "base"}));
    assert_eq!((st, v["path"].as_str(), &v["received"]), (200, Some("/v1/images/generations"), &json!({"model": "krea2", "size": "768x768", "prompt": "p"})));
    let pic = json!([{"image_url": "data:image/png;base64,AAAA"}]);
    let (_, v) = post("/v1/images/edits", json!({"model": "krea2", "prompt": "p", "mode": "generate", "images": pic, "lora_profile": "base",
                                                 "reference_position": "beside"}));
    assert_eq!(v["path"], "/v1/images/edits");
    assert_eq!(v["received"], json!({"model": "krea2", "size": "768x768", "prompt": "p", "images": pic, "reference_position": "beside"}));
    // identity_edit by field: the edit LoRA ahead of the request's own stack (or profile).
    let (_, v) = post("/v1/images/generations?trace=1", json!({"model": "krea2", "prompt": "p", "mode": "identity_edit", "lora_profile": "aster"}));
    assert_eq!((v["path"].as_str(), v["received"]["ref_boost"].as_f64()), (Some("/v1/images/edits"), Some(2.0)));
    assert_eq!(v["received"]["loras"], json!([{"name": "example_edit_v2", "weight": 1.0}, {"name": "example_detail_v1.0", "weight": 1.0},
                                              {"name": "example-aster", "weight": 0.8}]));
    let (_, v) = post("/v1/images/edits", json!({"model": "krea2-edit", "prompt": "p", "loras": [{"name": "mine", "weight": 0.5}], "ref_boost": 1.5}));
    assert_eq!(v["received"]["ref_boost"], 1.5);
    assert_eq!(v["received"]["loras"], json!([{"name": "example_edit_v2", "weight": 1.0}, {"name": "mine", "weight": 0.5}]));
    // ... and with quality "high" from the MCP tools the variant's own edit-lora (same LoRA).
    let before = requests();
    // Refused here, never reaching the engine.
    let refused: &[(&str, Value, u16, &str)] = &[
        ("/v1/images/edits", json!({"model": "qwen-image", "prompt": "p", "mode": "identity_edit"}), 400, "has no identity edit"),
        ("/v1/images/edits", json!({"model": "krea2", "prompt": "p", "mode": "enhance", "images": pic}), 400, "model 'krea2' does not serve it"),
        ("/v1/images/edits", json!({"model": "kroma-031", "prompt": "p", "mode": "enhance", "images": pic, "steps": 60}), 400, "at most 50 steps"),
        ("/v1/images/edits", json!({"model": "krea2", "prompt": "p", "mode": "sketch"}), 400, "\"sketch\" is not one"),
        ("/v1/images/generations", json!({"model": "krea2", "prompt": "p", "variations": 3}), 400, "`variations` is not served"),
        ("/v1/images/generations", json!({"model": "krea2", "prompt": "p", "variations": 2, "branch_at_percent": 75}), 400, "`variations` is not served"),
        ("/v1/images/generations", json!({"model": "krea2-aster", "prompt": "p", "stages": [{"scale": 0.5, "steps": 2}]}), 400, "`stages` is not served"),
        ("/v1/images/generations", json!({"model": "krea2-dual", "prompt": "p"}), 501, "krea2-dual: no dual sampler here"),
        ("/v1/images/generations", json!({"model": "kroma-mid", "prompt": "p"}), 404, "kroma-mid: model 'kroma' is not served yet"),
        ("/v1/images/generations", json!({"model": "kroma", "prompt": "p"}), 404, "model 'kroma' is not served yet"),
    ];
    for (path, body, status, word) in refused {
        let (st, v) = post(path, body.clone());
        let msg = v["error"]["message"].as_str().unwrap_or("");
        assert!(st == *status && msg.contains(word), "{body}: {st} {v}");
    }
    assert_eq!(requests(), before, "a refused request reached the engine");
    assert!(g.card("krea2-dual").is_none() && g.card("kroma-mid").is_none());
    // Neutral values ask for nothing and are dropped; an id nobody configured is the engine's.
    let (st, v) = post("/v1/images/generations", json!({"model": "qwen-image", "prompt": "p", "variations": 1, "stages": []}));
    assert_eq!((st, &v["received"]), (200, &json!({"model": "qwen-image", "prompt": "p"})));
    assert_eq!(post("/v1/images/generations", json!({"model": "nope", "prompt": "p"})).1["received"]["model"], "nope");
    let generate = |body| post("/v1/images/generations", body).1["received"].clone();
    assert_eq!(generate(json!({"model":"krea2-aster","prompt":"p"}))["size"], "768x768");
    assert_eq!(generate(json!({"model":"krea2","size":"auto"}))["size"], "auto");
    let custom = generate(json!({"model":"krea2","width":512,"height":768}));
    assert!(custom.get("size").is_none() && custom["width"] == 512 && custom["height"] == 768);
    let forced = generate(json!({"model":"qwen-image-mid","width":512,"height":768}));
    assert!(forced["size"] == "1024x1024" && forced.get("width").is_none() && forced.get("height").is_none());
    // steps, size and profiles for each served image model.
    for (id, model, size) in [("krea2", "krea2", None), ("moss", "moss", None), ("qwen-image-mid", "qwen-image", Some("1024x1024"))] {
        let (st, v) = post("/v1/images/generations", json!({"model": id, "prompt": "p", "steps": 5, "size": "640x640"}));
        let r = &v["received"];
        assert_eq!((st, r["model"].as_str(), r["num_inference_steps"].as_i64(), r.get("steps")), (200, Some(model), Some(5), None), "{v}");
        assert_eq!(r["size"].as_str(), Some(size.unwrap_or("640x640")));
        assert_eq!(r.get("loras").is_some(), model == "krea2", "{v}");
    }

    // A form: the same translation, `loras` as JSON text, the picture byte for byte.
    let bnd = "----radmodes";
    let form = |fields: &[(&str, &str)]| {
        let mut b = Vec::new();
        for (k, v) in fields {
            b.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
        }
        b.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
        b.extend_from_slice(b"\x89PNG\r\n--not-a-boundary\r\n");
        b.extend_from_slice(format!("\r\n--{bnd}--\r\n").as_bytes());
        b
    };
    let ct = format!("multipart/form-data; boundary={bnd}");
    let edit = |path: &str, fields: &[(&str, &str)]| g.req("POST", path, &[("Authorization", &auth()), ("Content-Type", &ct)], &form(fields));
    let forced = edit("/v1/images/edits", &[("model", "qwen-image-mid"), ("width", "512"), ("height", "768")]).json();
    let fields = &forced["fields"];
    assert!(fields["size"] == "1024x1024" && fields.get("width").is_none() && fields.get("height").is_none(), "{forced}");
    let r = edit("/v1/images/generations", &[("model", "krea2-edit"), ("prompt", "x"), ("steps", "4"), ("variations", "1"), ("reference_position", "aligned")]);
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    let f = &v["fields"];
    assert_eq!(v["path"], "/v1/images/edits");
    assert_eq!(f["size"], "768x768");
    assert!(f.get("mode").is_none() && f.get("variations").is_none() && f.get("steps").is_none(), "{f}");
    assert_eq!((f["num_inference_steps"].as_str(), f["reference_position"].as_str(), f["ref_boost"].as_str()), (Some("4"), Some("aligned"), Some("2.0")));
    assert_eq!(serde_json::from_str::<Value>(f["loras"].as_str().unwrap()).unwrap(),
               json!([{"name": "example_edit_v2", "weight": 1.0}, {"name": "example_detail_v1.0", "weight": 0.8}]));
    assert_eq!(v["files"][0]["bytes"], 24);
    let r = edit("/v1/images/edits", &[("model", "krea2"), ("prompt", "x"), ("mode", "identity_edit"), ("loras", "[\"mine:0.5\"]")]);
    assert_eq!(serde_json::from_str::<Value>(r.json()["fields"]["loras"].as_str().unwrap()).unwrap(),
               json!([{"name": "example_edit_v2", "weight": 1.0}, "mine:0.5"]));
    let before = requests();
    for (fields, status) in [
        (&[("model", "krea2"), ("prompt", "x"), ("variations", "2")][..], 400),
        (&[("model", "krea2"), ("prompt", "x"), ("mode", "enhance")][..], 400),
        (&[("model", "kroma-mid"), ("prompt", "x")][..], 404),
    ] {
        assert_eq!(edit("/v1/images/edits", fields).status, status, "{fields:?}");
    }
    assert_eq!(requests(), before);
}

/// quality "high" is offered by the MCP tools only while the engine serves the high-quality
/// model; asked for anyway (the HTTP body cannot) it would be "not served yet".
#[test]
fn mcp_quality_high_is_offered_only_while_the_engine_serves_the_variant() {
    let mut s = Setup::new("hqgone");
    let models: Vec<Value> = engine_models().as_array().unwrap().iter().filter(|m| m["id"] != "krea2-hq").cloned().collect();
    s.engine = json!({"models": models});
    let g = s.start();
    g.ready();
    let tools = g.mcp(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})).json();
    assert!(tools["result"]["tools"][0]["inputSchema"]["properties"].get("quality").is_none(), "{tools}");
    let r = g.mcp(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                         "params": {"name": "generate_image", "arguments": {"prompt": "x", "model": "krea2", "quality": "high"}}})).json();
    // The catalogue no longer marks krea2 as having one: served as standard.
    assert_eq!(g.fake()["last"]["model"], "krea2", "{r}");
}

/// Radium's /unload, /api/models/unload[/ID] and the gateway's /manager/unload[/ID],
/// /manager/park/ID become the engine's POST /admin/models/NAME/unload|park, from loopback
/// without a key; a route stands for its model; the engine's refusals pass on.
#[test]
fn unload_and_park_map_to_the_fleets_admin_routes() {
    let s = Setup::new("unload");
    let g = s.start();
    g.ready();
    let admin = || g.fake()["admin"].clone();
    let r = g.control("/api/models/unload/krea2-aster");
    assert_eq!((r.status, &r.json()["stopped"]), (200, &json!(["krea2"])), "{}", r.text());
    let r = g.control("/manager/park/textgen-tools");
    assert_eq!((r.status, &r.json()["parked"]), (200, &json!(["textgen"])), "{}", r.text());
    assert_eq!(g.control("/manager/unload/qwen-image").json()["results"][0]["state"], "cold");
    assert_eq!(admin(), json!(["unload krea2", "park textgen", "unload qwen-image"]));
    // Every model the fleet has loaded or parked (the fake's fleet: textgen, textgen:tools, krea2).
    let r = g.req("GET", "/unload", &[], b"");
    assert_eq!((r.status, &r.json()["stopped"]), (200, &json!(["textgen", "textgen:tools", "krea2"])), "{}", r.text());
    assert_eq!(g.control("/api/models/unload").json()["stopped"].as_array().unwrap().len(), 3);
    // The engine's refusals, with its message.
    let r = g.control("/manager/unload/ghost");
    assert!(r.status == 404 && r.text().contains("no model 'ghost' is configured"), "{} {}", r.status, r.text());
    let r = g.control("/api/models/unload/pinned");
    assert!(r.status == 409 && r.text().contains("pinned; unpin it first"), "{} {}", r.status, r.text());
    // The engine's own /admin stays refused through the proxy.
    assert_eq!(g.req("POST", "/admin/models/krea2/unload", &[("Authorization", &auth())], b"").status, 403);
    assert!(g.logs().contains("unload krea2-aster: 1 done"), "{}", g.logs());
}

/// mode "enhance" on a model that declares it: an edit with strength 0.25 and four times the
/// request's steps (or the model's enhance-steps), written once; the client's strength keeps its
/// steps. JSON and forms.
#[test]
fn enhance_is_an_edit_with_strength_over_four_times_the_steps() {
    let s = Setup::new("enhance");
    let g = s.start();
    g.ready();
    let pic = json!([{"image_url": "data:image/png;base64,AAAA"}]);
    let post = |v: Value| g.post("/v1/images/generations", v).json();
    let v = post(json!({"model": "kroma-031", "prompt": "p", "mode": "enhance", "images": pic, "steps": 6}));
    assert_eq!(v["path"], "/v1/images/edits");
    assert_eq!(v["received"], json!({"model": "kroma-031", "prompt": "p", "images": pic, "strength": 0.25, "num_inference_steps": 24}));
    let v = post(json!({"model": "kroma-031", "prompt": "p", "mode": "enhance", "images": pic}));
    assert_eq!(v["received"]["num_inference_steps"], 48);
    let v = post(json!({"model": "kroma-031", "prompt": "p", "mode": "enhance", "images": pic, "num_inference_steps": 5}));
    assert_eq!(v["received"]["num_inference_steps"], 20);
    let v = post(json!({"model": "kroma-031", "prompt": "p", "mode": "enhance", "images": pic, "strength": 0.5, "steps": 6}));
    assert_eq!(v["received"], json!({"model": "kroma-031", "prompt": "p", "images": pic, "strength": 0.5, "num_inference_steps": 6}));
    // A form: the same, one num_inference_steps field.
    let bnd = "----radenh";
    let form = |fields: &[(&str, &str)]| {
        let mut b = Vec::new();
        for (k, v) in fields {
            b.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
        }
        b.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--{bnd}--\r\n").as_bytes());
        b
    };
    let ct = format!("multipart/form-data; boundary={bnd}");
    let edit = |fields: &[(&str, &str)]| {
        let body = form(fields);
        let r = g.req("POST", "/v1/images/edits", &[("Authorization", &auth()), ("Content-Type", &ct)], &body);
        assert_eq!(r.status, 200, "{}", r.text());
        r.json()
    };
    for (fields, steps) in [
        (&[("model", "kroma-031"), ("prompt", "x"), ("mode", "enhance"), ("steps", "3")][..], "12"),
        (&[("model", "kroma-031"), ("prompt", "x"), ("mode", "enhance"), ("num_inference_steps", "5")][..], "20"),
    ] {
        let v = edit(fields);
        let f = &v["fields"];
        assert!((f["num_inference_steps"].as_str(), f["strength"].as_str()) == (Some(steps), Some("0.25")), "{v}");
        assert!(f.get("mode").is_none() && f.get("steps").is_none(), "{f}");
    }
}

/// Top-level `base:` stack in loras.yaml marks base entries with `"base": true` for every profile,
/// allows profile overrides without duplication, works with standalone `edit-lora-profile` (no
/// `edit-lora` special case), and leaves sibling models without a default profile (`kroma`) clean.
#[test]
fn loras_base_stack_and_edit_profile_without_edit_lora() {
    let mut s = Setup::new("lorabase");
    s.loras = r#"krea2:
  loras:
    detail: example_detail_v1.0.safetensors
    tone: example_tone_e10.safetensors
    edit: example_edit_v2.safetensors
    aster: example-aster.safetensors
  base:
    detail: 1.0
    tone: 0.8
  profiles:
    default: {}
    edit:
      edit: 1.0
    aster:
      aster: 0.8
    custom:
      tone: 0.5
      aster: 0.9
"#
    .into();
    s.models = r#"models:
  krea2:
    default-image-size: 768x768
    capabilities-in: [text, image]
    capabilities-out: [image]
    lora-profile: default
    edit-lora-profile: edit
    edit-ref-boost: 2
  kroma-031:
    capabilities-in: [text]
    capabilities-out: [image]
    enhance: true
    enhance-steps: 12
    lora-section: krea2
"#
    .into();
    s.routes = r#"  "krea2-{profile}":
    model: krea2
    for-each: lora-profile
    skip: [default, edit]
    defaults: {lora_profile: "{profile}"}
  krea2-edit:
    model: krea2
    set: {mode: identity_edit}
"#
    .into();
    let g = s.start();
    g.ready();

    let default_base = json!([
        {"name": "example_detail_v1.0", "weight": 1.0, "base": true},
        {"name": "example_tone_e10", "weight": 0.8, "base": true}
    ]);
    let aster_stack = json!([
        {"name": "example_detail_v1.0", "weight": 1.0, "base": true},
        {"name": "example_tone_e10", "weight": 0.8, "base": true},
        {"name": "example-aster", "weight": 0.8}
    ]);
    let edit_stack = json!([
        {"name": "example_detail_v1.0", "weight": 1.0, "base": true},
        {"name": "example_tone_e10", "weight": 0.8, "base": true},
        {"name": "example_edit_v2", "weight": 1.0}
    ]);
    let custom_stack = json!([
        {"name": "example_detail_v1.0", "weight": 1.0, "base": true},
        {"name": "example_tone_e10", "weight": 0.5, "base": true},
        {"name": "example-aster", "weight": 0.9}
    ]);

    assert_eq!(g.post("/v1/images/generations", json!({"model": "krea2", "prompt": "p"})).json()["received"]["loras"], default_base);
    assert_eq!(g.post("/v1/images/generations", json!({"model": "krea2-aster", "prompt": "p"})).json()["received"]["loras"], aster_stack);
    assert_eq!(g.post("/v1/images/generations", json!({"model": "krea2", "prompt": "p", "lora_profile": "custom"})).json()["received"]["loras"], custom_stack);
    let r = g.post("/v1/images/generations", json!({"model": "krea2-edit", "prompt": "p"})).json();
    assert_eq!(r["path"], "/v1/images/edits");
    assert_eq!(r["received"]["loras"], edit_stack);
    assert_eq!(r["received"]["ref_boost"], 2.0);
    // Standalone edit-lora-profile allows switching profile on krea2-edit explicitly.
    let r_aster_edit = g.post("/v1/images/generations", json!({"model": "krea2-edit", "prompt": "p", "lora_profile": "aster"})).json();
    assert_eq!(r_aster_edit["received"]["loras"], aster_stack);
    // Sibling model with lora-section: krea2 and no default lora-profile sends no LoRAs.
    let k = g.post("/v1/images/generations", json!({"model": "kroma-031", "prompt": "p"})).json()["received"].clone();
    assert!(k.get("loras").is_none(), "{k}");

    // Multipart form edit with krea2-edit carries `"base": true` in serialized JSON.
    let bnd = "----radlorabase";
    let mut form = Vec::new();
    for (k, v) in [("model", "krea2-edit"), ("prompt", "x"), ("steps", "4")] {
        form.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
    }
    form.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
    form.extend_from_slice(b"\x89PNG");
    form.extend_from_slice(format!("\r\n--{bnd}--\r\n").as_bytes());
    let ct = format!("multipart/form-data; boundary={bnd}");
    let mp = g.req("POST", "/v1/images/edits", &[("Authorization", &auth()), ("Content-Type", &ct)], &form);
    assert_eq!(mp.status, 200, "{}", mp.text());
    let mv = mp.json();
    assert_eq!(serde_json::from_str::<Value>(mv["fields"]["loras"].as_str().unwrap()).unwrap(), edit_stack);
    assert_eq!(mv["fields"]["ref_boost"], "2.0");
}

#[test]
fn mcp_krea2_editing_requires_krea2_edit_and_rejects_text_only_presets() {
    let mut s = Setup::new("krea-mcp-edit");
    s.mcp_default_image = "krea2-default".into();
    s.mcp_default_edit = "qwen-image".into();
    s.engine = json!({"models": [
        {"id": "krea2", "state": "resident"},
        {"id": "krea2-hq"},
        {"id": "qwen-image"},
        {"id": "esrgan-4x"},
    ]});
    s.models = "\
models:
  krea2:
    default-image-size: 768x768
    image-reference-layout: true
    capabilities-in: [text, image]
    capabilities-out: [image]
    high-quality: krea2-hq
    lora-profile: default
    edit-lora-profile: edit
    edit-ref-boost: 2
  krea2-hq:
    listed: false
    lora-section: krea2
    lora-profile: default
    edit-lora-profile: edit
    edit-ref-boost: 2
  qwen-image:
    capabilities-in: [text, image]
    capabilities-out: [image]
  esrgan-4x:
    capabilities-in: [image]
    capabilities-out: [image]
".into();
    s.loras = "\
krea2:
  loras:
    detail: example_detail_v1.0.safetensors
    tone: example_tone_e10.safetensors
    edit: example_edit_v2.safetensors
    aster: example-aster.safetensors
  base:
    detail: 1.0
    tone: 0.8
  profiles:
    default: {}
    edit:
      edit: 1.0
    aster:
      aster: 0.8
".into();
    s.routes = "  krea2-default:
    model: krea2
    set: {model: krea2}
  \"krea2-{profile}\":
    model: krea2
    for-each: lora-profile
    skip: [default, edit]
    defaults: {lora_profile: \"{profile}\"}
  krea2-edit:
    model: krea2
    set: {fake_mcp_image: true, mode: identity_edit}
  qwen-edit:
    model: qwen-image
  qwen-image-mid:
    model: qwen-image
    set: {size: \"1024x1024\"}
  upscale-1.25x:
    model: esrgan-4x
    set: {fake_mcp_image: true, size: \"1.25x\"}
".into();
    let g = s.start();
    g.ready();

    let init = g.mcp(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                            "params": {"protocolVersion": "2025-11-25", "clientInfo": {"name": "test", "version": "1"}, "capabilities": {}}})).json();
    let instr = init["result"]["instructions"].as_str().unwrap();
    assert!(instr.contains("krea2-edit") && instr.contains("krea2-default"), "{instr}");

    let tools = g.mcp(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})).json();
    let arr = tools["result"]["tools"].as_array().unwrap();
    let gen = &arr[0];
    let edit = &arr[1];
    assert_eq!(gen["name"], "generate_image");
    assert_eq!(edit["name"], "edit_image");

    let edit_ids: Vec<&str> = edit["inputSchema"]["properties"]["model"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(
        edit_ids,
        ["qwen-image", "esrgan-4x", "krea2-edit", "qwen-edit", "qwen-image-mid", "upscale-1.25x"]
    );
    for forbidden in ["krea2", "krea2-default", "krea2-aster"] {
        assert!(!edit_ids.contains(&forbidden), "{forbidden} in {edit_ids:?}");
    }

    let gen_ids: Vec<&str> = gen["inputSchema"]["properties"]["model"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(gen_ids.contains(&"krea2-default") && gen_ids.contains(&"krea2-edit"));

    let pic = "data:image/png;base64,iVBORw0KGgpmaXh0dXJl";
    let before = g.fake()["requests"].as_i64().unwrap();
    for (tool, model) in [
        ("edit_image", "krea2-default"),
        ("edit_image", "krea2"),
        ("edit_image", "krea2-aster"),
        ("generate_image", "krea2-default"),
        ("generate_image", "krea2"),
    ] {
        let r = g.mcp(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": tool, "arguments": {"model": model, "prompt": "edit this", "image": pic}}
        })).json();
        assert_eq!(r["result"]["isError"], true, "{tool} {model}: {r}");
        let err = r["result"]["structuredContent"]["error"].as_str().unwrap();
        assert!(err.contains("krea2-edit"), "{tool} {model}: {err}");
    }
    for upscale_id in ["esrgan-4x", "upscale-1.25x"] {
        let r = g.mcp(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "generate_image", "arguments": {"model": upscale_id, "prompt": "upscale"}}
        })).json();
        assert_eq!(r["result"]["isError"], true, "{upscale_id}: {r}");
        let err = r["result"]["structuredContent"]["error"].as_str().unwrap();
        assert!(err.contains("requires image input"), "{upscale_id}: {err}");
    }
    assert_eq!(g.fake()["requests"].as_i64().unwrap(), before, "rejected calls reached engine");

    let edit_stack = json!([
        {"name": "example_detail_v1.0", "weight": 1.0, "base": true},
        {"name": "example_tone_e10", "weight": 0.8, "base": true},
        {"name": "example_edit_v2", "weight": 1.0}
    ]);

    let gen_ref = g.mcp(json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {"name": "generate_image", "arguments": {"model": "krea2-edit", "prompt": "put her in Paris", "image": pic}}
    })).json();
    let req_beside = &gen_ref["result"]["structuredContent"]["result"]["request"];
    assert_eq!(gen_ref["result"]["structuredContent"]["status"], "completed", "{gen_ref}");
    assert_eq!(req_beside["reference_position"], "beside");
    assert_eq!(req_beside["ref_boost"], 2.0);
    assert_eq!(req_beside["loras"], edit_stack);

    let edit_ref = g.mcp(json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": {"name": "edit_image", "arguments": {"model": "krea2-edit", "prompt": "change jacket to blue", "image": pic}}
    })).json();
    let req_aligned = &edit_ref["result"]["structuredContent"]["result"]["request"];
    assert_eq!(edit_ref["result"]["structuredContent"]["status"], "completed", "{edit_ref}");
    assert_eq!(req_aligned["reference_position"], "aligned");
    assert_eq!(req_aligned["ref_boost"], 2.0);
    assert_eq!(req_aligned["loras"], edit_stack);

    let up = g.mcp(json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": "edit_image", "arguments": {"model": "upscale-1.25x", "prompt": "upscale", "image": pic}}
    })).json();
    assert_eq!(up["result"]["structuredContent"]["status"], "completed", "{up}");
    assert_eq!(up["result"]["structuredContent"]["result"]["request"]["model"], "esrgan-4x");
    assert_eq!(up["result"]["structuredContent"]["result"]["request"]["size"], "1.25x");
}

#[test]
fn https_shares_auth_and_reloads_certificates_atomically() {
    let mut setup = Setup::new("https");
    let (port, _) = ports();
    setup.extra = format!("tls:\n  listen: 127.0.0.1:{port}\n  cert: cert.pem\n  key: key.pem");
    let generate = || {
        let out = Command::new("openssl").current_dir(&setup.dir)
            .args(["req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes",
                   "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1",
                   "-days", "1", "-keyout", "key.pem", "-out", "cert.pem"])
            .output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    };
    let https = |ca: &str, authenticated: bool| {
        let mut cmd = Command::new("curl");
        cmd.current_dir(&setup.dir)
            .args(["-q", "--noproxy", "*", "-sS", "--max-time", "5", "--cacert", ca, "-o", "/dev/null", "-w", "%{http_code}"]);
        if authenticated {
            cmd.arg("-H").arg(format!("Authorization: {}", auth()));
        }
        let out = cmd.arg(format!("https://127.0.0.1:{port}/v1/models")).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    generate();
    let g = setup.start();
    g.ready();
    assert_eq!(g.get("/v1/models").status, 200);
    assert_eq!(https("cert.pem", false), "401");
    assert_eq!(https("cert.pem", true), "200");
    std::fs::rename(setup.dir.join("cert.pem"), setup.dir.join("old.pem")).unwrap();
    generate();
    std::fs::rename(setup.dir.join("cert.pem"), setup.dir.join("new.pem")).unwrap();
    std::fs::copy(setup.dir.join("old.pem"), setup.dir.join("cert.pem")).unwrap();
    assert_eq!(g.control("/manager/reload").status, 422);
    assert_eq!(https("old.pem", true), "200");
    std::fs::rename(setup.dir.join("new.pem"), setup.dir.join("cert.pem")).unwrap();
    assert_eq!(g.control("/manager/reload").status, 200);
    assert_eq!(https("cert.pem", true), "200");
}

#[test]
fn decision_alias_shares_fleet_target_without_inheriting_chat() {
    let mut s = Setup::new("decision");
    s.models = s.models.replace("scribe:\n", "scribe:\n    capabilities-in: [text, image]\n");
    s.routes.push_str("  judge:\n    model: scribe\n    decision-only: true\n    set: {decision_weights: true}\n");
    let g = s.start();
    g.ready();
    let card = g.card("judge").unwrap();
    assert_eq!(card["parent"], "scribe");
    assert_eq!(card["supported_endpoints"], json!(["/v1/decide"]));
    assert!(card.get("reasoning_efforts").is_none());
    let list = g.get("/model/info").json();
    let info = &list["data"].as_array().unwrap().iter().find(|e| e["model_name"] == "judge").unwrap()["model_info"];
    assert_eq!(info["mode"], "decision");
    assert_eq!(info["supports_vision"], true);
    assert_eq!(info["supported_endpoints"], card["supported_endpoints"]);
    let body = json!({"model":"judge", "decision_weights":false, "prompt":"literal <lora:example:1>"});
    assert_eq!(g.post("/v1/chat/completions", body.clone()).status, 400);
    for path in ["/v1/decide", "/decide", "/v1/decisions", "/v1/systemone"] {
        for wrong in [json!({}), json!({"model":"scribe"}), json!({"model":"unknown"})] {
            assert_eq!(g.post(path, wrong).status, 400);
        }
        let reply = g.post(path, body.clone()).json();
        assert_eq!(reply["path"], "/v1/decisions");
        assert_eq!(reply["received"],
            json!({"model":"scribe", "decision_weights":true, "prompt":"literal <lora:example:1>"}));
    }
    assert_eq!(g.post("/upstream/scribe/v1/decisions", body).status, 400);
}
