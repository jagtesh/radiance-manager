//! Pure request logic: what a public ID resolves to, a preset's rewrite of a JSON or multipart
//! body, the API key check, and which paths are never passed to the engine.

use crate::config::{Config, Route};
use base64::Engine as _;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// What a public ID resolves to.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    /// The engine model it goes to.
    pub model: String,
    /// A preset's params.
    pub params: Option<Map<String, Value>>,
    pub kind: IdKind,
    /// A route's own /v1/models name and description (empty: none) and whether it is listed.
    pub name: String,
    pub description: String,
    pub listed: bool,
    pub decision_only: bool,
    /// The model an MCP call asking quality "high" goes to instead (gateway.yaml `high-quality`).
    pub high_quality: Option<String>,
    /// gateway.yaml routes: `refuse`: nonempty, every request to the ID is refused with it.
    pub refuse: String,
}

impl Target {
    /// A model id of the engine's, which the gateway passes on as it is.
    pub fn model(cfg: &Config, id: &str) -> Target {
        Target {
            model: id.to_string(),
            params: None,
            kind: IdKind::Model,
            name: String::new(),
            description: String::new(),
            listed: true,
            high_quality: cfg.high_quality(id).map(String::from),
            decision_only: false,
            refuse: String::new(),
        }
    }

    /// The target of a request the MCP tools sent with quality "high": the model's high-quality
    /// model if it has one. Nothing in a request body selects it.
    pub fn for_quality(mut self, high: bool) -> Target {
        if high {
            if let Some(hq) = self.high_quality.take() {
                self.model = hq;
            }
        }
        self
    }

    pub fn is_image_edit_preset(&self) -> bool {
        self.params.as_ref().is_some_and(|p| {
            matches!(p.get("mode").and_then(Value::as_str), Some("identity_edit" | "enhance"))
                || p.get("size").and_then(Value::as_str) == Some("1.25x")
        })
    }

    /// The model name a route's `set.model` sends instead of its model (a text adapter as
    /// `BASE:ADAPTER`).
    pub fn set_model(&self) -> Option<&str> {
        self.params.as_ref().and_then(|p| p.get("model")).and_then(Value::as_str)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum IdKind {
    Model,
    Alias,
    Preset,
}

/// gateway.yaml's `routes:`. Any other ID is the engine's to judge.
#[derive(Debug, Clone, Default)]
pub struct Routes {
    pub ids: BTreeMap<String, Target>,
    /// The IDs in the routes file's order.
    pub order: Vec<String>,
}

impl Routes {
    pub fn new(cfg: &Config) -> Routes {
        let mut r = Routes::default();
        for (id, Route { model, params, name, description, listed, decision_only, refuse }) in &cfg.routes {
            let (params, kind) = if params.is_empty() { (None, IdKind::Alias) } else { (Some(params.clone()), IdKind::Preset) };
            let t = Target {
                model: model.clone(),
                params,
                kind,
                name: name.clone(),
                description: description.clone(),
                listed: *listed,
                high_quality: cfg.high_quality(model).map(String::from),
                decision_only: *decision_only,
                refuse: refuse.clone(),
            };
            r.ids.insert(id.clone(), t);
            r.order.push(id.clone());
        }
        r
    }
    pub fn in_order(&self) -> impl Iterator<Item = (&String, &Target)> {
        self.order.iter().filter_map(|id| self.ids.get_key_value(id))
    }
    pub fn resolve(&self, id: &str) -> Option<&Target> {
        self.ids.get(id)
    }
    /// A route, or the engine's model of that id.
    pub fn target(&self, cfg: &Config, id: &str) -> Target {
        self.resolve(id).cloned().unwrap_or_else(|| Target::model(cfg, id))
    }
}

/// A preset on a JSON object: a key is set, replacing what the client sent (objects whole);
/// `key?` is set only when the request has no `key`. A default `lora_profile` is not applied to a
/// request that names its LoRAs itself.
pub fn apply_params(body: &mut Map<String, Value>, params: &Map<String, Value>) {
    for (k, v) in params {
        if let Some(name) = k.strip_suffix('?') {
            if name == "lora_profile" && crate::loras::explicit_json(body) {
                continue;
            }
            if !body.contains_key(name) {
                body.insert(name.to_string(), v.clone());
            }
        } else {
            body.insert(k.clone(), v.clone());
        }
    }
}

#[derive(Debug)]
pub enum JsonRoute {
    NotJson,
    NoModel,
    Routed { id: String, target: Target, body: Map<String, Value> },
}

/// The target from the public ID, the engine model as the request's `model`, then the preset
/// (whose `set.model` may name something else the same engine serves, a text adapter as
/// `base:adapter`). `high` (the MCP tools' quality "high", never a body field) then moves the
/// request to the model's high-quality model.
pub fn route_json(body: &[u8], target_of: impl Fn(&str) -> Target, high: bool) -> JsonRoute {
    let Ok(Value::Object(mut obj)) = serde_json::from_slice::<Value>(body) else {
        return JsonRoute::NotJson;
    };
    let Some(id) = obj.get("model").and_then(Value::as_str).map(str::to_string) else {
        return JsonRoute::NoModel;
    };
    let t = target_of(&id);
    obj.insert("model".into(), Value::String(t.model.clone()));
    if let Some(p) = &t.params {
        apply_params(&mut obj, p);
    }
    let base = t.model.clone();
    let t = t.for_quality(high);
    if t.model != base && obj.get("model").and_then(Value::as_str) == Some(base.as_str()) {
        obj.insert("model".into(), Value::String(t.model.clone()));
    }
    JsonRoute::Routed { id, target: t, body: obj }
}

/// The boundary of a `multipart/form-data` content type.
pub fn multipart_boundary(content_type: &str) -> Option<String> {
    let mut it = content_type.split(';');
    if !it.next()?.trim().eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    for p in it {
        if let Some((k, v)) = p.trim().split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let v = v.trim().trim_matches('"');
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}

/// One part of a multipart body, as byte ranges into it.
#[derive(Debug, Clone)]
pub struct Part {
    pub name: String,
    pub filename: Option<String>,
    /// Where its delimiter line starts.
    pub begin: usize,
    /// The whole part from its first header byte to the end of its content.
    pub start: usize,
    pub content: std::ops::Range<usize>,
}

fn find(h: &[u8], n: &[u8], from: usize) -> Option<usize> {
    if n.is_empty() || h.len() < n.len() || from > h.len() - n.len() {
        return None;
    }
    (from..=h.len() - n.len()).find(|&i| &h[i..i + n.len()] == n)
}

fn disposition_param(headers: &str, key: &str) -> Option<String> {
    for line in headers.split("\r\n") {
        let Some((k, v)) = line.split_once(':') else { continue };
        if !k.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        for p in v.split(';').skip(1) {
            if let Some((pk, pv)) = p.trim().split_once('=') {
                if pk.trim().eq_ignore_ascii_case(key) {
                    return Some(pv.trim().trim_matches('"').to_string());
                }
            }
        }
    }
    None
}

/// The parts of a multipart body, and where its closing delimiter starts. None when malformed.
pub fn multipart_parts(body: &[u8], boundary: &str) -> Option<(Vec<Part>, usize)> {
    let delim = format!("--{boundary}");
    let d = delim.as_bytes();
    let mut at = find(body, d, 0)?;
    let mut parts = Vec::new();
    loop {
        let after = at + d.len();
        if body.get(after..after + 2) == Some(b"--") {
            return Some((parts, at));
        }
        let hstart = after + 2; // "\r\n"
        let hend = find(body, b"\r\n\r\n", hstart)?;
        let headers = std::str::from_utf8(&body[hstart..hend]).ok()?;
        let cstart = hend + 4;
        let next_delim = format!("\r\n--{boundary}");
        let cend = find(body, next_delim.as_bytes(), cstart)?;
        parts.push(Part {
            name: disposition_param(headers, "name").unwrap_or_default(),
            filename: disposition_param(headers, "filename"),
            begin: at,
            start: hstart,
            content: cstart..cend,
        });
        at = cend + 2;
    }
}

/// A form field's value (not a file). Uses last-wins to match the engine's multipart parser.
pub fn multipart_field(body: &[u8], boundary: &str, name: &str) -> Option<String> {
    let (parts, _) = multipart_parts(body, boundary)?;
    let p = parts.iter().rfind(|p| p.name == name && p.filename.is_none())?;
    String::from_utf8(body[p.content.clone()].to_vec()).ok()
}

/// The body with fields removed, then set: duplicate client fields for a key being set collapse to
/// one value (matching the engine's last-wins semantics; a forced set replaces the last copy and
/// removes earlier copies, while an only-if-absent set keeps the last copy and removes earlier
/// copies). Missing fields are appended before the closing delimiter. Everything else is kept byte
/// for byte.
pub fn multipart_edit(body: &[u8], boundary: &str, sets: &[(String, String, bool)], remove: &[&str]) -> Option<Vec<u8>> {
    let (parts, close) = multipart_parts(body, boundary)?;
    let mut edits: Vec<(std::ops::Range<usize>, Vec<u8>)> = Vec::new();
    for p in parts.iter().filter(|p| p.filename.is_none() && remove.contains(&p.name.as_str())) {
        edits.push((p.begin..p.content.end + 2, Vec::new()));
    }
    let mut coalesced: Vec<(&str, &str, bool)> = Vec::with_capacity(sets.len());
    for (name, value, only_absent) in sets {
        if let Some(pos) = coalesced.iter().position(|(n, _, _)| *n == name.as_str()) {
            if !only_absent {
                coalesced[pos] = (name.as_str(), value.as_str(), false);
            }
        } else {
            coalesced.push((name.as_str(), value.as_str(), *only_absent));
        }
    }
    let mut append = Vec::new();
    for (name, value, only_absent) in coalesced {
        let matching: Vec<_> = parts
            .iter()
            .filter(|p| p.name == name && p.filename.is_none() && !remove.contains(&p.name.as_str()))
            .collect();
        if let Some((last, earlier)) = matching.split_last() {
            for p in earlier {
                edits.push((p.begin..p.content.end + 2, Vec::new()));
            }
            if !only_absent {
                edits.push((last.content.clone(), value.as_bytes().to_vec()));
            }
        } else {
            append.extend_from_slice(
                format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes(),
            );
        }
    }
    edits.sort_by_key(|r| r.0.start);
    let mut out = Vec::with_capacity(body.len() + append.len() + 64);
    let mut at = 0;
    for (r, v) in edits {
        debug_assert!(r.start >= at);
        if r.start < at {
            continue;
        }
        out.extend_from_slice(&body[at..r.start]);
        out.extend_from_slice(&v);
        at = r.end;
    }
    out.extend_from_slice(&body[at..close]);
    out.extend_from_slice(&append);
    out.extend_from_slice(&body[close..]);
    Some(out)
}

/// A preset's params as multipart field sets: scalars only (a form carries strings).
pub fn params_as_fields(params: &Map<String, Value>) -> Vec<(String, String, bool)> {
    let mut out = Vec::new();
    for (k, v) in params {
        let (name, only_absent) = match k.strip_suffix('?') {
            Some(n) => (n.to_string(), true),
            None => (k.clone(), false),
        };
        let s = match v {
            Value::String(s) => s.clone(),
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => n.to_string(),
            _ => continue,
        };
        out.push((name, s, only_absent));
    }
    out
}

/// The API key check: `Authorization: Bearer K`, `x-api-key: K`, or `Authorization: Basic` with K
/// as the password (or as the user when there is no password). No keys configured: open.
pub fn authorized(keys: &[String], authorization: Option<&str>, x_api_key: Option<&str>) -> bool {
    if keys.is_empty() {
        return true;
    }
    let ok = |k: &str| keys.iter().any(|x| ct_eq(x.as_bytes(), k.as_bytes()));
    if let Some(k) = x_api_key {
        if ok(k.trim()) {
            return true;
        }
    }
    let Some(a) = authorization else { return false };
    let a = a.trim();
    let (scheme, rest) = a.split_once(' ').unwrap_or((a, ""));
    let rest = rest.trim();
    if scheme.eq_ignore_ascii_case("bearer") {
        return ok(rest);
    }
    if scheme.eq_ignore_ascii_case("basic") {
        let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(rest) else { return false };
        let Ok(s) = String::from_utf8(raw) else { return false };
        let (user, pass) = s.split_once(':').unwrap_or((&s, ""));
        return ok(if pass.is_empty() { user } else { pass });
    }
    false
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// `/upstream/{id}/{rest}`: the ID and the engine path (always starting with '/'). The ID is
/// kept for the old clients' URLs; with one engine it only has to be there.
pub fn split_upstream(path: &str) -> Option<(String, String)> {
    let rest = path.strip_prefix("/upstream/")?;
    let (id, tail) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    if id.is_empty() {
        return None;
    }
    Some((percent_decode(id), tail.to_string()))
}

pub(crate) fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A path as the most lenient reader behind the gateway could understand it: percent-decoded
/// until nothing changes (so `%2561` is `a`), `\` read as `/`, repeated slashes joined, `.` and
/// `..` resolved (never above the root). Used to decide, not to forward. `None`: an encoding
/// nested deeper than any honest client sends.
pub fn canonical_path(path: &str) -> Option<String> {
    let mut cur = path.to_string();
    let mut settled = false;
    for _ in 0..8 {
        let next = percent_decode(&cur);
        if next == cur {
            settled = true;
            break;
        }
        cur = next;
    }
    if !settled {
        return None;
    }
    let mut segs: Vec<&str> = Vec::new();
    for seg in cur.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                segs.pop();
            }
            s => segs.push(s),
        }
    }
    Some(format!("/{}", segs.join("/")))
}

/// The engine's operator routes besides /admin: they answer a loopback or authenticated caller,
/// and every request through the gateway is both to the engine (docs/GUIDE.md §5).
const OPERATOR_ROUTES: &[&str] = &["diagnostics", "reset_prefix_cache", "sessions", "load_lora_adapter", "unload_lora_adapter"];

/// A canonical path's first segment, without case and cut at anything a reader could take as
/// the end of the path.
fn first_segment(c: &str) -> String {
    let first = c[1..].split('/').next().unwrap_or("");
    let first = first.split(['?', '#', ';']).next().unwrap_or("");
    first.trim_matches(|ch: char| ch.is_whitespace() || ch.is_control()).to_ascii_lowercase()
}

/// Paths never passed to the engine, in any spelling (`//admin`, `/%61dmin`, `/admin%2Fmem`,
/// `/x/../admin`): /admin/... (the gateway reaches /admin/fleet itself), and the engine's other
/// operator routes, with or without /v1.
pub fn is_refused(path: &str) -> bool {
    let Some(c) = canonical_path(path) else { return true };
    let first = first_segment(&c);
    if first == "admin" {
        return true;
    }
    let rest = if first == "v1" { c[3..].to_string() } else { c.clone() };
    let rest = if rest.is_empty() { "/".to_string() } else { rest };
    OPERATOR_ROUTES.contains(&first_segment(&rest).as_str())
}

/// The image endpoints, whose bodies the gateway rewrites for upstream's field names.
pub fn is_image_path(path: &str) -> bool {
    canonical_path(path).is_some_and(|c| {
        let c = c.strip_prefix("/v1").unwrap_or(&c);
        c == "/images/generations" || c == "/images/edits"
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::load_text;
    use serde_json::json;

    fn cfg() -> Config {
        let d = std::env::temp_dir().join(format!("gw-routing-{}-{:?}", std::process::id(), std::thread::current().id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("loras.yaml"), "krea2:\n  loras: {a: a.safetensors}\n  profiles:\n    aster: {a: 1}\n").unwrap();
        let c = load_text(
            &d.join("gateway.yaml"),
            "lora-profiles: loras.yaml\nlora-dir: /x\nengine:\n  supervise: false\n\
             models:\n  krea2:\n    high-quality: krea2-hq\n  krea2-hq:\n    listed: false\n    lora-section: krea2\n\
             routes:\n\
             \x20 krea2-aster:\n    model: krea2\n    defaults: {lora_profile: aster}\n\
             \x20 krea2-mid:\n    model: krea2\n    set: {size: \"1024x1024\"}\n\
             \x20 krea2-best:\n    model: krea2\n    set: {quality: high}\n\
             \x20 textgen-nothink:\n    model: textgen\n\
             \x20   set: {temperature: 0.7, chat_template_kwargs: {enable_thinking: false}, reasoning_effort: none}\n\
             \x20 textgen-tools:\n    model: textgen\n    defaults: {temperature: 0.8}\n    set: {model: \"textgen:tools\"}\n\
             \x20 qwen-edit:\n    model: qwen-image\n",
        )
        .unwrap();
        std::fs::remove_dir_all(&d).unwrap();
        c
    }

    fn route(c: &Config, body: Value, high: bool) -> (Target, Value) {
        let r = Routes::new(c);
        let JsonRoute::Routed { target, body, .. } = route_json(body.to_string().as_bytes(), |id| r.target(c, id), high) else { panic!() };
        (target, Value::Object(body))
    }

    #[test]
    fn routing_presets_aliases_and_plain_models() {
        let c = cfg();
        let r = Routes::new(&c);
        assert_eq!(r.resolve("qwen-edit").unwrap().kind, IdKind::Alias);
        assert_eq!(r.resolve("krea2-aster").unwrap().kind, IdKind::Preset);
        assert_eq!(r.target(&c, "textgen").kind, IdKind::Model);
        let (t, v) = route(&c, json!({"model": "textgen-nothink", "temperature": 1.3, "chat_template_kwargs": {"x": 1}, "seed": 4}), false);
        assert_eq!(t.model, "textgen");
        assert_eq!(v, json!({"model": "textgen", "temperature": 0.7, "chat_template_kwargs": {"enable_thinking": false}, "seed": 4, "reasoning_effort": "none"}));
        // `key?`: set only when absent; a default profile never joins explicit LoRAs.
        assert_eq!(route(&c, json!({"model": "krea2-aster"}), false).1, json!({"model": "krea2", "lora_profile": "aster"}));
        assert_eq!(route(&c, json!({"model": "krea2-aster", "lora_profile": "x"}), false).1["lora_profile"], "x");
        assert_eq!(route(&c, json!({"model": "krea2-aster", "loras": ["a"]}), false).1, json!({"model": "krea2", "loras": ["a"]}));
        // An adapter of the same engine through set.model, the target still its base model.
        let (t, v) = route(&c, json!({"model": "textgen-tools"}), false);
        assert_eq!((t.model.as_str(), v["model"].as_str(), v["temperature"].as_f64()), ("textgen", Some("textgen:tools"), Some(0.8)));
        // An alias: the name only; an unknown id goes to the engine as it is.
        assert_eq!(route(&c, json!({"model": "qwen-edit", "n": 1}), false).1, json!({"model": "qwen-image", "n": 1}));
        assert_eq!(route(&c, json!({"model": "nope"}), false).1, json!({"model": "nope"}));
        let look = |id: &str| r.target(&c, id);
        assert!(matches!(route_json(br#"{"prompt":"x"}"#, look, false), JsonRoute::NoModel));
        assert!(matches!(route_json(b"[1]", look, false), JsonRoute::NotJson));
        assert!(matches!(route_json(b"", look, false), JsonRoute::NotJson));
    }

    /// The MCP flag moves a request to the model's high-quality model after the route's fields,
    /// which it keeps; a body's OpenAI `quality` never does.
    #[test]
    fn routing_only_the_flag_picks_the_high_quality_model() {
        let c = cfg();
        let (t, v) = route(&c, json!({"model": "krea2", "prompt": "p"}), true);
        assert_eq!((t.model.as_str(), v["model"].as_str()), ("krea2-hq", Some("krea2-hq")));
        let (t, v) = route(&c, json!({"model": "krea2-aster", "prompt": "p"}), true);
        assert_eq!((t.model.as_str(), v["lora_profile"].as_str()), ("krea2-hq", Some("aster")));
        let (t, v) = route(&c, json!({"model": "krea2-mid", "prompt": "p", "size": "64x64"}), true);
        assert_eq!((t.model.as_str(), v["size"].as_str()), ("krea2-hq", Some("1024x1024")));
        for q in ["high", "hd", "standard"] {
            let (t, v) = route(&c, json!({"model": "krea2-aster", "prompt": "p", "quality": q}), false);
            assert_eq!((t.model.as_str(), v["quality"].as_str()), ("krea2", Some(q)));
        }
        assert_eq!(route(&c, json!({"model": "krea2-best"}), false).0.model, "krea2");
        assert_eq!(route(&c, json!({"model": "qwen-edit"}), true).0.model, "qwen-image");
        assert_eq!(route(&c, json!({"model": "krea2-hq"}), false).0.model, "krea2-hq");
    }

    fn form(boundary: &str) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen-edit\r\n").as_bytes());
        b.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes(),
        );
        b.extend_from_slice(&[0u8, 1, 2, 13, 10, 45, 45, 255]); // binary, with CRLF and "--" inside
        b.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nmake it red\r\n--{boundary}--\r\n").as_bytes());
        b
    }

    #[test]
    fn routing_multipart_fields_are_set_and_removed_byte_for_byte_elsewhere() {
        let bnd = multipart_boundary("multipart/form-data; boundary=\"XyZ123\"").unwrap();
        assert_eq!(bnd, "XyZ123");
        assert!(multipart_boundary("application/json").is_none());
        let body = form(&bnd);
        assert_eq!(multipart_field(&body, &bnd, "model").as_deref(), Some("qwen-edit"));
        assert!(multipart_field(&body, &bnd, "image[]").is_none()); // a file, not a field
        let out = multipart_edit(
            &body,
            &bnd,
            &[("model".into(), "qwen-image".into(), false), ("lora_profile".into(), "aster".into(), true), ("prompt".into(), "ignored".into(), true)],
            &[],
        )
        .unwrap();
        assert_eq!(multipart_field(&out, &bnd, "model").as_deref(), Some("qwen-image"));
        assert_eq!(multipart_field(&out, &bnd, "lora_profile").as_deref(), Some("aster"));
        assert_eq!(multipart_field(&out, &bnd, "prompt").as_deref(), Some("make it red"));
        // Removed: the field is gone, a set of the same name is appended anew, the rest intact.
        let out2 = multipart_edit(&out, &bnd, &[("loras".into(), "[1]".into(), false)], &["lora_profile", "model"]).unwrap();
        assert!(multipart_field(&out2, &bnd, "lora_profile").is_none() && multipart_field(&out2, &bnd, "model").is_none());
        assert_eq!(multipart_field(&out2, &bnd, "loras").as_deref(), Some("[1]"));
        assert_eq!(multipart_field(&out2, &bnd, "prompt").as_deref(), Some("make it red"));
        for b in [&out, &out2] {
            let (parts, _) = multipart_parts(b, &bnd).unwrap();
            let img = parts.iter().find(|p| p.name == "image[]").unwrap();
            assert_eq!(&b[img.content.clone()], &[0u8, 1, 2, 13, 10, 45, 45, 255]);
            assert!(b.ends_with(b"--XyZ123--\r\n"));
        }
        assert!(multipart_parts(b"garbage", &bnd).is_none());
    }

    #[test]
    fn routing_multipart_duplicate_fields_use_last_wins_and_duplicate_sets_do_not_panic() {
        let bnd = "DupBnd";
        let mut body = Vec::new();
        for (k, v) in [("model", "first-model"), ("size", "512x512"), ("size", "256x256"), ("model", "krea2-mid"), ("loras", "[]")] {
            body.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
        }
        body.extend_from_slice(format!("--{bnd}--\r\n").as_bytes());

        // multipart_field matches the engine's last-wins behavior.
        assert_eq!(multipart_field(&body, bnd, "model").as_deref(), Some("krea2-mid"));
        assert_eq!(multipart_field(&body, bnd, "size").as_deref(), Some("256x256"));

        // Forced override removes earlier duplicates and replaces the winning copy; duplicate keys
        // in `sets` coalesce without panicking.
        let out = multipart_edit(
            &body,
            bnd,
            &[
                ("size".into(), "768x768".into(), false),
                ("size".into(), "1024x1024".into(), false),
                ("size".into(), "999x999".into(), true),
                ("model".into(), "krea2".into(), false),
                ("loras".into(), "[\"ignored\"]".into(), true),
            ],
            &[],
        )
        .unwrap();
        let (parts, _) = multipart_parts(&out, bnd).unwrap();
        let sizes: Vec<_> = parts.iter().filter(|p| p.name == "size").map(|p| std::str::from_utf8(&out[p.content.clone()]).unwrap()).collect();
        let models: Vec<_> = parts.iter().filter(|p| p.name == "model").map(|p| std::str::from_utf8(&out[p.content.clone()]).unwrap()).collect();
        assert_eq!(sizes, vec!["1024x1024"]);
        assert_eq!(models, vec!["krea2"]);
        assert_eq!(multipart_field(&out, bnd, "loras").as_deref(), Some("[]"));

        // only_absent keeps the last duplicate and drops earlier duplicates.
        let out_abs = multipart_edit(&body, bnd, &[("size".into(), "768x768".into(), true)], &[]).unwrap();
        let (parts_abs, _) = multipart_parts(&out_abs, bnd).unwrap();
        let sizes_abs: Vec<_> = parts_abs.iter().filter(|p| p.name == "size").map(|p| std::str::from_utf8(&out_abs[p.content.clone()]).unwrap()).collect();
        assert_eq!(sizes_abs, vec!["256x256"]);
    }

    #[test]
    fn routing_preset_scalars_become_form_fields() {
        let p: Map<String, Value> = serde_json::from_str(r#"{"lora_profile?":"aster","steps":8,"hd":true,"obj":{"a":1}}"#).unwrap();
        let f = params_as_fields(&p);
        assert!(f.contains(&("lora_profile".into(), "aster".into(), true)));
        assert!(f.contains(&("steps".into(), "8".into(), false)));
        assert!(f.contains(&("hd".into(), "true".into(), false)));
        assert_eq!(f.len(), 3);
    }

    #[test]
    fn auth_bearer_x_api_key_and_basic() {
        let keys = vec!["sekrit".to_string()];
        assert!(authorized(&[], None, None));
        assert!(authorized(&keys, Some("Bearer sekrit"), None));
        assert!(authorized(&keys, Some("bearer  sekrit "), None));
        assert!(!authorized(&keys, Some("Bearer sekri"), None));
        assert!(!authorized(&keys, None, None));
        assert!(authorized(&keys, None, Some("sekrit")));
        let b = base64::engine::general_purpose::STANDARD.encode("user:sekrit");
        assert!(authorized(&keys, Some(&format!("Basic {b}")), None));
        let b = base64::engine::general_purpose::STANDARD.encode("sekrit");
        assert!(authorized(&keys, Some(&format!("Basic {b}")), None));
        assert!(!authorized(&keys, Some("Basic !!!"), None));
        assert!(!authorized(&keys, Some("Token sekrit"), None));
    }

    #[test]
    fn routing_upstream_paths_and_refused_paths_in_every_spelling() {
        assert_eq!(split_upstream("/upstream/qwen-edit/v1/images/edits"), Some(("qwen-edit".into(), "/v1/images/edits".into())));
        assert_eq!(split_upstream("/upstream/textgen"), Some(("textgen".into(), "/".into())));
        assert_eq!(split_upstream("/upstream/a%2Fb/health"), Some(("a/b".into(), "/health".into())));
        assert_eq!(split_upstream("/upstream//x"), None);
        assert_eq!(split_upstream("/v1/models"), None);
        for p in ["/admin/fleet", "//admin/mem", "/%61dmin/mem", "/admin%2Fmem", "/%2561dmin", "/x/../admin", "/./admin/", "/ADMIN/mem",
                  "/admin%3Fx", "/admin%00/mem", "/a\\..\\admin\\mem", "/admin", "/%252561dmin/mem",
                  "/diagnostics", "/reset_prefix_cache", "/sessions/x", "/v1/load_lora_adapter", "/load_lora_adapter",
                  "/v1/unload_lora_adapter", "/V1/%73essions", "/v1/x/../diagnostics"] {
            assert!(is_refused(p), "{p}");
        }
        for p in ["/v1/admin/mem", "/administrator", "/health", "/v1/chat/completions", "/admin-ui", "/", "/v1", "/v1/loras",
                  "/v1/sessionsx", "/v1/images/edits"] {
            assert!(!is_refused(p), "{p}");
        }
        assert_eq!(canonical_path("/v1//../admin/./mem").as_deref(), Some("/admin/mem"));
        assert_eq!(canonical_path("/../../x").as_deref(), Some("/x"));
        assert!(is_image_path("/v1/images/edits") && is_image_path("/images/generations") && is_image_path("/v1//images/edits"));
        assert!(!is_image_path("/v1/chat/completions") && !is_image_path("/v1/images"));
    }
}
