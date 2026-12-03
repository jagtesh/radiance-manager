//! LoRA profiles (conf/lora.conf): named stacks of an image model's LoRAs, expanded by the gateway
//! into the `loras` field upstream's image routes take (core/server/loras.h).
//!
//! The file, in the format radiance.conf had (`[section]`, `name = value`, a comment after `#` or
//! `;` at a line's start or after whitespace):
//!
//!   [MODEL]              the model's LoRAs: NAME = FILE. A file name alone is in lora-dir; a path
//!   NAME = FILE          with a '/' is relative to this file, and must still be under lora-dir.
//!
//!   [MODEL:PROFILE]      a stack: LORA = STRENGTH, each LORA one of [MODEL]'s, strengths nonzero
//!   LORA = STRENGTH      within [-16, 16], at most 16 a stack (the engine's limits)
//!
//! The engine opens an adapter by name: NAME.safetensors under its lora-dir (Engine::
//! resolve_gen_adapter, discovered_path), so the name the gateway sends is the file's path under
//! lora-dir without `.safetensors`, not the NAME of [MODEL]. The gateway's lora-dir must be the
//! engine's.

use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Line {
    pub key: String,
    pub value: String,
    pub line: usize,
}

/// Sections in file order, each with its lines. A repeated header appends to its first section.
pub fn parse_ini(text: &str, path: &str) -> Result<Vec<(String, Vec<Line>)>, String> {
    let mut out: Vec<(String, Vec<Line>)> = Vec::new();
    let mut current: Option<String> = None;
    for (i, raw) in text.lines().enumerate() {
        let n = i + 1;
        let b = raw.as_bytes();
        let cut = (0..b.len()).find(|&k| (b[k] == b'#' || b[k] == b';') && (k == 0 || b[k - 1] == b' ' || b[k - 1] == b'\t'));
        let s = raw[..cut.unwrap_or(raw.len())].trim();
        if s.is_empty() {
            continue;
        }
        if s.starts_with('[') {
            if !s.ends_with(']') {
                return Err(format!("{path}:{n}: a section header ends with ']'"));
            }
            let name = s[1..s.len() - 1].trim().to_string();
            if !out.iter().any(|(x, _)| *x == name) {
                out.push((name.clone(), Vec::new()));
            }
            current = Some(name);
            continue;
        }
        let (Some(eq), Some(sec)) = (s.find('='), &current) else {
            return Err(format!("{path}:{n}: expected 'name = value' inside a [section]"));
        };
        let entry = out.iter_mut().find(|(x, _)| x == sec).unwrap();
        entry.1.push(Line { key: s[..eq].trim().to_string(), value: s[eq + 1..].trim().to_string(), line: n });
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Lora {
    /// Its NAME in [MODEL].
    pub key: String,
    pub file: PathBuf,
    /// What the engine opens it by: its path under lora-dir without `.safetensors`.
    pub engine_name: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Section {
    pub loras: Vec<Lora>,
    /// In file order: each profile's LoRAs (their NAMEs) and strengths.
    pub profiles: Vec<(String, Vec<(String, f64)>)>,
}

impl Section {
    pub fn lora(&self, key: &str) -> Option<&Lora> {
        self.loras.iter().find(|l| l.key == key)
    }
    pub fn profile(&self, name: &str) -> Option<&[(String, f64)]> {
        self.profiles.iter().find(|(n, _)| n == name).map(|(_, s)| s.as_slice())
    }
}

#[derive(Debug, Clone)]
pub struct Catalog {
    pub path: PathBuf,
    pub lora_dir: Option<PathBuf>,
    pub sections: BTreeMap<String, Section>,
}

/// The engine's rule for an adapter name (core/engine_lora.cpp valid_name).
fn valid_engine_name(n: &str) -> bool {
    !n.is_empty()
        && n.len() <= 200
        && !n.starts_with('/')
        && !n.starts_with('.')
        && !n.contains("..")
        && !n.contains("//")
        && !n.contains('|')
        && n.chars().all(|c| c.is_ascii_alphanumeric() || "_-./ ()+,".contains(c))
}

/// `p` with `.` and `..` resolved lexically.
fn normal(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

pub fn load(path: &Path, lora_dir: Option<&Path>) -> Result<Catalog, String> {
    let ps = path.display().to_string();
    let text = std::fs::read_to_string(path).map_err(|e| format!("lora-profiles {ps}: {e}"))?;
    load_text(path, &text, lora_dir)
}

pub fn load_text(path: &Path, text: &str, lora_dir: Option<&Path>) -> Result<Catalog, String> {
    let ps = path.display().to_string();
    let secs = parse_ini(text, &ps)?;
    let base = path.parent().unwrap_or(Path::new("."));
    let dir = lora_dir.map(normal);
    let mut sections: BTreeMap<String, Section> = BTreeMap::new();
    for (name, lines) in &secs {
        if name.contains(':') {
            continue;
        }
        let sec = sections.entry(name.clone()).or_default();
        for l in lines {
            let v = &l.value;
            let Some(stem) = v.strip_suffix(".safetensors") else {
                return Err(format!("{ps}:{}: [{name}] {} = {v}: the engine reads NAME.safetensors files only", l.line, l.key));
            };
            let Some(dir) = &dir else {
                return Err(format!("{ps}:{}: [{name}] {} needs lora-dir (the engine's) in gateway.toml", l.line, l.key));
            };
            let (file, engine_name) = if v.contains('/') {
                let file = normal(&if v.starts_with('/') { PathBuf::from(v) } else { base.join(v) });
                let rel = file.strip_prefix(dir).map_err(|_| {
                    format!("{ps}:{}: [{name}] {} = {v} is outside lora-dir {}: the engine opens adapters only there", l.line, l.key, dir.display())
                })?;
                let rel = rel.to_string_lossy().to_string();
                let n = rel.strip_suffix(".safetensors").unwrap_or(&rel).to_string();
                (file, n)
            } else {
                (dir.join(v), stem.to_string())
            };
            if !valid_engine_name(&engine_name) {
                return Err(format!("{ps}:{}: [{name}] {} = {v}: '{engine_name}' is not a name the engine accepts", l.line, l.key));
            }
            if sec.lora(&l.key).is_some() {
                return Err(format!("{ps}:{}: [{name}] {} twice", l.line, l.key));
            }
            sec.loras.push(Lora { key: l.key.clone(), file, engine_name });
        }
    }
    for (name, lines) in &secs {
        let Some((model, profile)) = name.split_once(':') else { continue };
        let sec = sections.entry(model.to_string()).or_default();
        let mut stack = Vec::new();
        for l in lines {
            if sec.lora(&l.key).is_none() {
                return Err(format!("{ps}:{}: [{name}] names {}, which is not one of [{model}]'s LoRAs", l.line, l.key));
            }
            let w: f64 = l.value.parse().map_err(|_| format!("{ps}:{}: [{name}] {} needs a numeric strength", l.line, l.key))?;
            if !w.is_finite() || w == 0.0 || w.abs() > 16.0 {
                return Err(format!("{ps}:{}: [{name}] {} strength must be nonzero and within [-16, 16]", l.line, l.key));
            }
            stack.push((l.key.clone(), w));
        }
        if stack.len() > 16 {
            return Err(format!("{ps}: [{name}] has {} LoRAs; the engine takes at most 16 in one request", stack.len()));
        }
        sec.profiles.push((profile.to_string(), stack));
    }
    Ok(Catalog { path: path.to_path_buf(), lora_dir: dir, sections })
}

impl Catalog {
    /// `[section:profile]`'s stack as the engine's `loras`: [{name, weight}, ...].
    pub fn loras_of(&self, section: &str, profile: &str) -> Result<Value, String> {
        let Some(sec) = self.sections.get(section).filter(|s| !s.profiles.is_empty()) else {
            return Err(format!("{section} has no LoRA profiles"));
        };
        let Some(stack) = sec.profile(profile) else {
            let names: Vec<&str> = sec.profiles.iter().map(|(n, _)| n.as_str()).collect();
            return Err(format!("unknown LoRA profile: {profile} ({section} has {})", names.join(", ")));
        };
        Ok(Value::Array(
            stack.iter().map(|(k, w)| json!({"name": sec.lora(k).unwrap().engine_name, "weight": w})).collect(),
        ))
    }
}

/// What a request asks of the profiles: the `lora_profile` it carries (after the route's
/// fields), whether it names LoRAs itself (`loras`, `lora`, or a <lora:...> tag in its prompt),
/// and the model's default profile. The `loras` to send, or None for none; an error is the
/// client's (400).
pub fn choose(cat: Option<&Catalog>, section: &str, profile: Option<&Value>, explicit: bool, default: &str) -> Result<Option<Value>, String> {
    let name = match profile {
        Some(Value::String(p)) => {
            if explicit {
                return Err("lora_profile: use a named profile or explicit LoRAs, not both".into());
            }
            p.as_str()
        }
        Some(_) => return Err("lora_profile: expected a string".into()),
        None if explicit || default.is_empty() => return Ok(None),
        None => default,
    };
    let Some(cat) = cat else {
        return Err("lora_profile: no LoRA profiles are configured here".into());
    };
    let v = cat.loras_of(section, name).map_err(|e| format!("lora_profile: {e}"))?;
    Ok(if v.as_array().is_some_and(|a| a.is_empty()) { None } else { Some(v) })
}

/// Whether a JSON request names LoRAs itself.
pub fn explicit_json(obj: &Map<String, Value>) -> bool {
    obj.contains_key("loras") || obj.contains_key("lora") || obj.get("prompt").and_then(Value::as_str).is_some_and(|p| p.contains("<lora:"))
}

/// The JSON request with `lora_profile` (or the model's default profile) replaced by `loras`.
pub fn expand_json(obj: &mut Map<String, Value>, cat: Option<&Catalog>, section: &str, default: &str) -> Result<(), String> {
    let explicit = explicit_json(obj);
    let profile = obj.remove("lora_profile");
    if let Some(v) = choose(cat, section, profile.as_ref(), explicit, default)? {
        obj.insert("loras".into(), v);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONF: &str = "[krea2]\nrealism = example_style_v1.safetensors\nskye = example-style-a.safetensors # trigger rlyskye\n\
                        sub = sub/deep.safetensors\n\
                        [krea2:default]\nrealism = 0.9\n[krea2:aster]\nrealism = 1.0\nskye = 0.8\n[krea2:base]\n";

    fn cat() -> Catalog {
        load_text(Path::new("/srv/conf/lora.conf"), CONF, Some(Path::new("/srv/conf/sub/.."))).unwrap()
    }

    #[test]
    fn loras_file_names_become_the_engines_names_under_lora_dir() {
        let c = cat();
        let s = &c.sections["krea2"];
        assert_eq!(s.lora("realism").unwrap().engine_name, "example_style_v1");
        assert_eq!(s.lora("realism").unwrap().file, PathBuf::from("/srv/conf/example_style_v1.safetensors"));
        assert_eq!(s.lora("aster").unwrap().engine_name, "example-style-a");
        // A path with '/' is relative to lora.conf and named by its place under lora-dir.
        assert_eq!(s.lora("sub").unwrap().engine_name, "sub/deep");
        assert_eq!(s.profiles.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["default", "aster", "base"]);
        assert_eq!(c.loras_of("krea2", "aster").unwrap(), json!([{"name": "example_style_v1", "weight": 1.0}, {"name": "example-style-a", "weight": 0.8}]));
        assert_eq!(c.loras_of("krea2", "base").unwrap(), json!([]));
        assert!(c.loras_of("krea2", "nope").unwrap_err().contains("default, aster, base"));
        assert!(c.loras_of("qwen", "x").unwrap_err().contains("no LoRA profiles"));
    }

    #[test]
    fn loras_file_errors_refuse_the_file() {
        let bad = |t: &str, dir: Option<&str>| load_text(Path::new("/srv/conf/lora.conf"), t, dir.map(Path::new)).unwrap_err();
        let d = Some("/srv/loras");
        assert!(bad("[m]\na = a.safetensors\n", None).contains("needs lora-dir"));
        assert!(bad("[m]\na = a.ckpt\n", d).contains("NAME.safetensors"));
        assert!(bad("[m]\na = /elsewhere/a.safetensors\n", d).contains("outside lora-dir"));
        assert!(bad("[m]\na = ../x/a.safetensors\n", d).contains("outside lora-dir"));
        assert!(bad("[m]\na = a|b.safetensors\n", d).contains("not a name the engine accepts"));
        assert!(bad("[m]\na = a.safetensors\n[m:p]\nb = 1\n", d).contains("not one of [m]'s LoRAs"));
        assert!(bad("[m]\na = a.safetensors\n[m:p]\na = 0\n", d).contains("nonzero"));
        assert!(bad("[m]\na = a.safetensors\n[m:p]\na = 17\n", d).contains("[-16, 16]"));
        assert!(bad("[m]\na = a.safetensors\n[m:p]\na = x\n", d).contains("numeric"));
        assert!(bad("[m]\na = a.safetensors\na = b.safetensors\n", d).contains("twice"));
    }

    #[test]
    fn loras_a_profile_a_default_and_explicit_loras() {
        let c = cat();
        let run = |body: Value, default: &str| {
            let mut o = body.as_object().unwrap().clone();
            expand_json(&mut o, Some(&c), "krea2", default).map(|_| Value::Object(o))
        };
        // A named profile becomes loras and leaves the body.
        let v = run(json!({"prompt": "p", "lora_profile": "aster"}), "default").unwrap();
        assert_eq!(v, json!({"prompt": "p", "loras": [{"name": "example_style_v1", "weight": 1.0}, {"name": "example-style-a", "weight": 0.8}]}));
        // None named: the model's default; an empty profile sends nothing.
        assert_eq!(run(json!({"prompt": "p"}), "default").unwrap()["loras"], json!([{"name": "example_style_v1", "weight": 0.9}]));
        assert_eq!(run(json!({"prompt": "p", "lora_profile": "base"}), "default").unwrap(), json!({"prompt": "p"}));
        assert_eq!(run(json!({"prompt": "p"}), "").unwrap(), json!({"prompt": "p"}));
        // Explicit LoRAs: no default, and never with a profile.
        assert_eq!(run(json!({"prompt": "p", "loras": ["x"]}), "default").unwrap(), json!({"prompt": "p", "loras": ["x"]}));
        assert_eq!(run(json!({"prompt": "a <lora:x:0.5>"}), "default").unwrap(), json!({"prompt": "a <lora:x:0.5>"}));
        assert!(run(json!({"prompt": "p", "lora": "x", "lora_profile": "aster"}), "").unwrap_err().contains("not both"));
        assert!(run(json!({"prompt": "p", "lora_profile": 3}), "").unwrap_err().contains("string"));
        assert!(run(json!({"prompt": "p", "lora_profile": "nope"}), "").unwrap_err().contains("unknown LoRA profile"));
        let mut o = json!({"lora_profile": "aster"}).as_object().unwrap().clone();
        assert!(expand_json(&mut o, None, "krea2", "").unwrap_err().contains("no LoRA profiles are configured"));
    }

    /// conf/lora.conf, as checked in, loads against the machine's LoRA directory when it is there,
    /// and every file it names is in it.
    #[test]
    fn loras_the_checked_in_lora_conf_loads() {
        let path = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../conf/lora.conf"));
        let dir = Path::new("/path/to/models/loras");
        let c = load(path, Some(dir)).unwrap();
        assert!(c.sections["krea2"].profile("aster").is_some());
        if dir.is_dir() {
            for l in &c.sections["krea2"].loras {
                assert!(l.file.is_file(), "{} is not there", l.file.display());
            }
        }
    }
}
