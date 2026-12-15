//! LoRA profiles (conf/loras.yaml): named stacks of an image model's LoRAs, expanded by the
//! gateway into the `loras` field upstream's image routes take (core/server/loras.h).
//!
//! The file, one entry a model (read strictly, crate::yaml):
//!
//! ```yaml
//! krea2:
//!   loras:                 # the model's LoRAs, NAME: FILE. A file name alone is in lora-dir; a path
//!     realism: realism.safetensors
//!     aster: example-style-a.safetensors   # with a '/' is relative to this file, and must still be under lora-dir
//!   base:                  # optional stack merged into every profile and marked `"base": true`
//!     realism: 1.0
//!   profiles:              # named stacks, LORA: STRENGTH, each LORA one of `loras`, strengths
//!     aster:                # nonzero within [-16, 16], at most 16 total (`base` + profile)
//!       aster: 0.8
//!     default: {}          # keeps `base` alone (or no LoRA when the model has no `base`)
//! ```
//!
//! The engine opens an adapter by name: NAME.safetensors under its lora-dir (Engine::
//! resolve_gen_adapter, discovered_path), so the name the gateway sends is the file's path under
//! lora-dir without `.safetensors`, not the NAME of `loras`. The gateway's lora-dir must be the
//! engine's.

use crate::yaml::{self, Str};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

/// One model's entry as loras.yaml writes it.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EntrySpec {
    #[serde(default)]
    loras: yaml::Map<Str>,
    #[serde(default)]
    base: yaml::Map<f64>,
    #[serde(default)]
    profiles: yaml::Map<yaml::Map<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Lora {
    /// Its NAME in `loras`.
    pub key: String,
    pub file: PathBuf,
    /// What the engine opens it by: its path under lora-dir without `.safetensors`.
    pub engine_name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StackEntry {
    pub key: String,
    pub weight: f64,
    pub base: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Section {
    pub loras: Vec<Lora>,
    /// In file order: LoRAs merged into every profile (their NAMEs and strengths).
    pub base: Vec<(String, f64)>,
    /// In file order: each profile's resolved LoRAs (`base` + profile).
    pub profiles: Vec<(String, Vec<StackEntry>)>,
}

impl Section {
    pub fn lora(&self, key: &str) -> Option<&Lora> {
        self.loras.iter().find(|l| l.key == key)
    }
    pub fn profile(&self, name: &str) -> Option<&[StackEntry]> {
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
    let file: yaml::Map<EntrySpec> = if text.trim().is_empty() { yaml::Map::default() } else { yaml::parse(&ps, text)? };
    let base = path.parent().unwrap_or(Path::new("."));
    let dir = lora_dir.map(normal);
    let mut sections: BTreeMap<String, Section> = BTreeMap::new();
    for (name, entry) in file.0 {
        let mut sec = Section::default();
        for (key, Str(v)) in entry.loras.0 {
            let at = format!("{ps}: {name}.loras.{key}");
            let Some(stem) = v.strip_suffix(".safetensors") else {
                return Err(format!("{at}: {v}: the engine reads NAME.safetensors files only"));
            };
            let Some(dir) = &dir else {
                return Err(format!("{at} needs lora-dir (the engine's) in gateway.yaml"));
            };
            let (file, engine_name) = if v.contains('/') {
                let file = normal(&if v.starts_with('/') { PathBuf::from(&v) } else { base.join(&v) });
                let rel = file
                    .strip_prefix(dir)
                    .map_err(|_| format!("{at}: {v} is outside lora-dir {}: the engine opens adapters only there", dir.display()))?;
                let rel = rel.to_string_lossy().to_string();
                let n = rel.strip_suffix(".safetensors").unwrap_or(&rel).to_string();
                (file, n)
            } else {
                (dir.join(&v), stem.to_string())
            };
            if !valid_engine_name(&engine_name) {
                return Err(format!("{at}: {v}: '{engine_name}' is not a name the engine accepts"));
            }
            sec.loras.push(Lora { key, file, engine_name });
        }
        let mut base_by_engine: BTreeMap<String, f64> = BTreeMap::new();
        for (key, w) in entry.base.0 {
            let at = format!("{ps}: {name}.base.{key}");
            let Some(lora) = sec.lora(&key) else {
                return Err(format!("{at}: not one of {name}'s LoRAs"));
            };
            if !w.is_finite() || w == 0.0 || w.abs() > 16.0 {
                return Err(format!("{at}: the strength must be nonzero and within [-16, 16]"));
            }
            *base_by_engine.entry(lora.engine_name.clone()).or_insert(0.0) += w;
            sec.base.push((key, w));
        }
        for (eng, sum) in base_by_engine {
            if !sum.is_finite() || sum.abs() > 16.0 {
                return Err(format!(
                    "{ps}: {name}.base: combined strength {sum} for '{eng}' is outside [-16, 16]"
                ));
            }
        }
        if sec.base.len() > 16 {
            return Err(format!("{ps}: {name}.base has {} LoRAs; the engine takes at most 16 in one request", sec.base.len()));
        }
        for (profile, stack) in entry.profiles.0 {
            let mut out: Vec<StackEntry> = sec
                .base
                .iter()
                .map(|(k, w)| StackEntry { key: k.clone(), weight: *w, base: true })
                .collect();
            for (key, w) in stack.0 {
                let at = format!("{ps}: {name}.profiles.{profile}.{key}");
                if sec.lora(&key).is_none() {
                    return Err(format!("{at}: not one of {name}'s LoRAs"));
                }
                if !w.is_finite() || w == 0.0 || w.abs() > 16.0 {
                    return Err(format!("{at}: the strength must be nonzero and within [-16, 16]"));
                }
                if let Some(existing) = out.iter_mut().find(|e| e.key == key) {
                    existing.weight = w;
                } else {
                    out.push(StackEntry { key, weight: w, base: false });
                }
            }
            let mut by_engine: BTreeMap<String, f64> = BTreeMap::new();
            for e in &out {
                let lora = sec.lora(&e.key).unwrap();
                *by_engine.entry(lora.engine_name.clone()).or_insert(0.0) += e.weight;
            }
            for (eng, sum) in by_engine {
                if !sum.is_finite() || sum.abs() > 16.0 {
                    return Err(format!(
                        "{ps}: {name}.profiles.{profile}: combined strength {sum} for '{eng}' is outside [-16, 16]"
                    ));
                }
            }
            if out.len() > 16 {
                return Err(format!("{ps}: {name}.profiles.{profile} has {} LoRAs; the engine takes at most 16 in one request", out.len()));
            }
            sec.profiles.push((profile, out));
        }
        sections.insert(name, sec);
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
            stack
                .iter()
                .map(|e| {
                    let name = &sec.lora(&e.key).unwrap().engine_name;
                    if e.base {
                        json!({"name": name, "weight": e.weight, "base": true})
                    } else {
                        json!({"name": name, "weight": e.weight})
                    }
                })
                .collect(),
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

    const CONF: &str = "krea2:\n  loras:\n    realism: example_style_v1.safetensors\n    aster: example-style-a.safetensors # trigger rlyskye\n\
                        \x20   sub: sub/deep.safetensors\n  profiles:\n    default: {realism: 0.9}\n    aster:\n      realism: 1.0\n      aster: 0.8\n    base: {}\n";

    fn cat() -> Catalog {
        load_text(Path::new("/srv/conf/loras.yaml"), CONF, Some(Path::new("/srv/conf/sub/.."))).unwrap()
    }

    #[test]
    fn loras_file_names_become_the_engines_names_under_lora_dir() {
        let c = cat();
        let s = &c.sections["krea2"];
        assert_eq!(s.lora("realism").unwrap().engine_name, "example_style_v1");
        assert_eq!(s.lora("realism").unwrap().file, PathBuf::from("/srv/conf/example_style_v1.safetensors"));
        assert_eq!(s.lora("aster").unwrap().engine_name, "example-style-a");
        // A path with '/' is relative to loras.yaml and named by its place under lora-dir.
        assert_eq!(s.lora("sub").unwrap().engine_name, "sub/deep");
        assert_eq!(s.profiles.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["default", "aster", "base"]);
        assert_eq!(c.loras_of("krea2", "aster").unwrap(), json!([{"name": "example_style_v1", "weight": 1.0}, {"name": "example-style-a", "weight": 0.8}]));
        assert_eq!(c.loras_of("krea2", "base").unwrap(), json!([]));
        assert!(c.loras_of("krea2", "nope").unwrap_err().contains("default, aster, base"));
        assert!(c.loras_of("qwen", "x").unwrap_err().contains("no LoRA profiles"));
    }

    #[test]
    fn loras_file_errors_refuse_the_file() {
        let bad = |t: &str, dir: Option<&str>| load_text(Path::new("/srv/conf/loras.yaml"), t, dir.map(Path::new)).unwrap_err();
        let d = Some("/srv/loras");
        let m = |loras: &str, profiles: &str| format!("m:\n  loras: {{{loras}}}\n  profiles: {{{profiles}}}\n");
        assert!(bad(&m("a: a.safetensors", ""), None).contains("needs lora-dir"));
        assert!(bad(&m("a: a.ckpt", ""), d).contains("NAME.safetensors"));
        assert!(bad(&m("a: /elsewhere/a.safetensors", ""), d).contains("outside lora-dir"));
        assert!(bad(&m("a: ../x/a.safetensors", ""), d).contains("outside lora-dir"));
        assert!(bad(&m("a: \"a|b.safetensors\"", ""), d).contains("not a name the engine accepts"));
        assert!(bad(&m("a: a.safetensors", "p: {b: 1}"), d).contains("m.profiles.p.b: not one of m's LoRAs"));
        assert!(bad(&m("a: a.safetensors", "p: {a: 0}"), d).contains("nonzero"));
        assert!(bad(&m("a: a.safetensors", "p: {a: 17}"), d).contains("[-16, 16]"));
        assert!(bad(&m("a: same.safetensors, b: same.safetensors", "p: {a: 10, b: 10}"), d).contains("combined strength"));
        assert!(bad(&m("a: same.safetensors, b: same.safetensors", "p: {a: -9, b: -9}"), d).contains("combined strength"));
        // YAML's pitfalls: a strength as text, a file name not a string, a key twice, an unknown key.
        assert!(bad(&m("a: a.safetensors", "p: {a: x}"), d).contains("invalid type"));
        assert!(bad(&m("a: a.safetensors", "p: {a: \"1\"}"), d).contains("invalid type"));
        assert!(bad(&m("a: 1.0", ""), d).contains("a string"));
        let e = bad("m:\n  loras:\n    a: a.safetensors\n    a: b.safetensors\n", d);
        assert!(e.contains("duplicate key `a`") && e.contains("line"), "{e}");
        assert!(bad("m:\n  lora: {}\n", d).contains("unknown field `lora`"));
        assert!(bad("m: {}\nm: {}\n", d).contains("duplicate key `m`"));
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

    #[test]
    fn loras_base_merges_into_every_profile_and_allows_overrides() {
        let yaml = "krea2:\n  loras:\n    r: realism.safetensors\n    o: openkrea2.safetensors\n    s: aster.safetensors\n    same: realism.safetensors\n\
                    \x20 base:\n    r: 1.0\n    o: 0.8\n\
                    \x20 profiles:\n    default: {}\n    aster:\n      s: 0.8\n    custom:\n      o: 0.5\n      s: 0.9\n";
        let c = load_text(Path::new("/srv/conf/loras.yaml"), yaml, Some(Path::new("/srv/loras"))).unwrap();
        assert_eq!(
            c.loras_of("krea2", "default").unwrap(),
            json!([{"name": "realism", "weight": 1.0, "base": true}, {"name": "openkrea2", "weight": 0.8, "base": true}])
        );
        assert_eq!(
            c.loras_of("krea2", "aster").unwrap(),
            json!([{"name": "realism", "weight": 1.0, "base": true}, {"name": "openkrea2", "weight": 0.8, "base": true}, {"name": "aster", "weight": 0.8}])
        );
        // Overriding a base LoRA in a profile updates its strength in-place and keeps `"base": true` without duplication.
        assert_eq!(
            c.loras_of("krea2", "custom").unwrap(),
            json!([{"name": "realism", "weight": 1.0, "base": true}, {"name": "openkrea2", "weight": 0.5, "base": true}, {"name": "aster", "weight": 0.9}])
        );

        let bad = |t: &str| load_text(Path::new("/srv/conf/loras.yaml"), t, Some(Path::new("/srv/loras"))).unwrap_err();
        assert!(bad("m:\n  loras: {a: a.safetensors}\n  base: {missing: 1}\n").contains("m.base.missing: not one of m's LoRAs"));
        assert!(bad("m:\n  loras: {a: a.safetensors}\n  base: {a: 0}\n").contains("nonzero"));
        assert!(bad("m:\n  loras: {a: same.safetensors, b: same.safetensors}\n  base: {a: 10, b: 10}\n").contains("m.base: combined strength"));
        assert!(bad("m:\n  loras: {a: same.safetensors, b: same.safetensors}\n  base: {a: 10}\n  profiles: {p: {b: 8}}\n")
            .contains("m.profiles.p: combined strength"));
    }

    /// conf/loras.yaml, as checked in, loads against the machine's LoRA directory when it is there,
    /// and every file it names is in it.
    #[test]
    fn loras_the_checked_in_loras_yaml_loads() {
        let path = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../conf/loras.yaml"));
        let dir = Path::new("/path/to/models/loras");
        let c = load(path, Some(dir)).unwrap();
        assert!(c.sections["krea2"].profile("aster").is_some());
        assert_eq!(
            c.loras_of("krea2", "default").unwrap(),
            json!([
                {"name": "example_style_v1", "weight": 1.0, "base": true},
                {"name": "example_style_v2", "weight": 0.8, "base": true}
            ])
        );
        assert_eq!(
            c.loras_of("krea2", "edit").unwrap(),
            json!([
                {"name": "example_style_v1", "weight": 1.0, "base": true},
                {"name": "example_style_v2", "weight": 0.8, "base": true},
                {"name": "example_edit_v2", "weight": 1.0}
            ])
        );
        assert_eq!(
            c.loras_of("krea2", "aster").unwrap(),
            json!([
                {"name": "example_style_v1", "weight": 1.0, "base": true},
                {"name": "example_style_v2", "weight": 0.8, "base": true},
                {"name": "example-style-a", "weight": 0.8}
            ])
        );
        if dir.is_dir() {
            for l in &c.sections["krea2"].loras {
                assert!(l.file.is_file(), "{} is not there", l.file.display());
            }
        }
    }
}
