//! routes.toml: the public IDs besides the engine's own model ids. One table an ID:
//!
//! ```toml
//! [krea2-mid]
//! model = "krea2"                         # the engine model it goes to
//! name = "Krea 2 · mid"                   # /v1/models `name` and `description`; listed = false hides it
//! description = "..."
//! set = { size = "1536x1536" }            # fields that replace what the client sent (objects whole)
//! defaults = { lora_profile = "aster" }    # fields set only when the request lacks them
//!
//! ["krea2-{profile}"]                     # one ID per LoRA profile of the model
//! model = "krea2"
//! for-each = "lora-profile"
//! skip = ["default", "base", "edit"]
//! defaults = { lora_profile = "{profile}" }
//!
//! [krea2-dual]
//! model = "krea2"
//! refuse = "..."                          # every request answered 501 with this message; never listed
//! ```
//!
//! An ID with neither `set` nor `defaults` is an alias: the name only. `{profile}` is replaced in
//! the ID, `name`, `description` and every string in `set` and `defaults`. The profiles are the
//! `[SECTION:PROFILE]` sections of the LoRA profiles file, SECTION the model's (gateway.toml
//! `lora-section`, else its name). A profile whose LoRA file is missing from lora-dir is left out
//! with a warning (the engine could not serve it), not an error.

use crate::config::{Config, Route};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::path::Path;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Spec {
    model: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default = "yes")]
    listed: bool,
    #[serde(default)]
    set: toml::Table,
    #[serde(default)]
    defaults: toml::Table,
    for_each: Option<String>,
    #[serde(default)]
    skip: Vec<String>,
    #[serde(default)]
    refuse: String,
}

fn yes() -> bool {
    true
}

/// The routes in `path`, in file order (an ID twice is an error), and the warnings.
pub fn load(cfg: &Config, path: &Path) -> Result<(Vec<(String, Route)>, Vec<String>), String> {
    let ps = path.display().to_string();
    let text = std::fs::read_to_string(path).map_err(|e| format!("routes-file {ps}: {e}"))?;
    let table: toml::Table = toml::from_str(&text).map_err(|e| format!("routes-file {ps}: {}", e.message()))?;
    let (mut out, mut warnings): (Vec<(String, Route)>, Vec<String>) = (Vec::new(), Vec::new());
    let mut ids: HashSet<String> = HashSet::new();
    for (id, v) in table {
        let spec: Spec = v.try_into().map_err(|e: toml::de::Error| format!("routes-file {ps}: [{id}]: {}", e.message()))?;
        let mut params = Map::new();
        for (k, v) in &spec.set {
            params.insert(k.clone(), json(v));
        }
        for (k, v) in &spec.defaults {
            if spec.set.contains_key(k) {
                return Err(format!("routes-file {ps}: [{id}]: {k} is in both set and defaults"));
            }
            params.insert(format!("{k}?"), json(v));
        }
        let route = Route {
            model: spec.model.clone(),
            params,
            name: spec.name,
            description: spec.description,
            listed: spec.listed && spec.refuse.is_empty(),
            refuse: spec.refuse,
        };
        let mut add = |id: String, route: Route| -> Result<(), String> {
            if !ids.insert(id.clone()) {
                return Err(format!("routes-file {ps}: {id} is already an ID"));
            }
            check_profile(cfg, &id, &route).map_err(|e| format!("routes-file {ps}: {e}"))?;
            out.push((id, route));
            Ok(())
        };
        match spec.for_each.as_deref() {
            None => {
                if id.contains("{profile}") {
                    return Err(format!("routes-file {ps}: [{id}] has {{profile}} but no for-each = \"lora-profile\""));
                }
                add(id, route)?;
            }
            Some("lora-profile") => {
                if !id.contains("{profile}") {
                    return Err(format!("routes-file {ps}: [{id}]: for-each needs {{profile}} in the ID"));
                }
                let section = cfg.lora_section(&spec.model);
                let Some(cat) = &cfg.loras else {
                    return Err(format!("routes-file {ps}: [{id}]: for-each = \"lora-profile\" needs lora-profiles in gateway.toml"));
                };
                let Some(sec) = cat.sections.get(section).filter(|s| !s.profiles.is_empty()) else {
                    return Err(format!("routes-file {ps}: [{id}]: {} has no [{section}:PROFILE] sections", cat.path.display()));
                };
                for s in &spec.skip {
                    if sec.profile(s).is_none() {
                        return Err(format!("routes-file {ps}: [{id}]: skip names '{s}', which {} does not have", cat.path.display()));
                    }
                }
                for (profile, stack) in &sec.profiles {
                    if spec.skip.contains(profile) {
                        continue;
                    }
                    let one = id.replace("{profile}", profile);
                    let missing = stack.iter().map(|(k, _)| sec.lora(k).unwrap()).find(|l| !l.file.is_file());
                    if let Some(l) = missing {
                        warnings.push(format!(
                            "routes-file {ps}: {one} left out: profile '{profile}' uses {}, whose file {} is not there",
                            l.key,
                            l.file.display()
                        ));
                        continue;
                    }
                    add(one, substitute(&route, profile))?;
                }
            }
            Some(other) => return Err(format!("routes-file {ps}: [{id}]: for-each = \"{other}\": only \"lora-profile\"")),
        }
    }
    Ok((out, warnings))
}

/// A route that names a profile by its literal name names one its model has.
fn check_profile(cfg: &Config, id: &str, r: &Route) -> Result<(), String> {
    for k in ["lora_profile", "lora_profile?"] {
        let Some(Value::String(p)) = r.params.get(k) else { continue };
        let section = cfg.lora_section(&r.model);
        let cat = cfg.loras.as_ref().ok_or_else(|| format!("[{id}] sets lora_profile, but gateway.toml has no lora-profiles"))?;
        cat.loras_of(section, p).map_err(|e| format!("[{id}]: {e}"))?;
    }
    Ok(())
}

fn json(v: &toml::Value) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}

fn substitute(r: &Route, profile: &str) -> Route {
    fn walk(v: &Value, p: &str) -> Value {
        match v {
            Value::String(s) => Value::String(s.replace("{profile}", p)),
            Value::Array(a) => Value::Array(a.iter().map(|x| walk(x, p)).collect()),
            Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), walk(x, p))).collect()),
            x => x.clone(),
        }
    }
    Route {
        model: r.model.clone(),
        params: r.params.iter().map(|(k, v)| (k.clone(), walk(v, profile))).collect(),
        name: r.name.replace("{profile}", profile),
        description: r.description.replace("{profile}", profile),
        listed: r.listed,
        refuse: r.refuse.replace("{profile}", profile),
    }
}

#[cfg(test)]
mod tests {
    use crate::config::load_text;

    fn dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("gw-routes-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("loras")).unwrap();
        d
    }

    const BASE: &str = "routes-file = \"routes.toml\"\nlora-profiles = \"lora.conf\"\nlora-dir = \"loras\"\n\
                        [engine]\nsupervise = false\n";

    #[test]
    fn routes_file_order_aliases_presets_and_errors() {
        let d = dir("basic");
        std::fs::write(d.join("lora.conf"), "[krea2]\na = a.safetensors\n[krea2:aster]\na = 1\n").unwrap();
        std::fs::write(
            d.join("routes.toml"),
            "# comment\n[krea2-aster]\nmodel = \"krea2\"\ndefaults = { lora_profile = \"aster\" }\n\
             [krea2-mid]\nmodel = \"krea2\"\nname = \"Mid\"\nset = { size = \"1536x1536\" }\n[k2]\nmodel = \"krea2\"\n",
        )
        .unwrap();
        let c = load_text(&d.join("gateway.toml"), BASE).unwrap();
        let ids: Vec<&str> = c.routes.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["krea2-aster", "krea2-mid", "k2"]);
        assert_eq!(c.routes[0].1.params, serde_json::json!({"lora_profile?": "aster"}).as_object().unwrap().clone());
        assert_eq!((c.routes[1].1.name.as_str(), c.routes[1].1.params["size"].as_str()), ("Mid", Some("1536x1536")));
        assert!(c.routes[2].1.params.is_empty());
        let bad = |routes: &str| {
            std::fs::write(d.join("routes.toml"), routes).unwrap();
            load_text(&d.join("gateway.toml"), BASE).unwrap_err()
        };
        assert!(bad("[x]\nmodel = \"krea2\"\nparams = {}\n").contains("unknown field"));
        assert!(bad("[x]\nmodel = \"krea2\"\nset = { a = 1 }\ndefaults = { a = 2 }\n").contains("both"));
        assert!(bad("[\"x-{profile}\"]\nmodel = \"krea2\"\n").contains("for-each"));
        assert!(bad("[x]\nmodel = \"krea2\"\nfor-each = \"lora-profile\"\n").contains("{profile}"));
        assert!(bad("[\"x-{profile}\"]\nmodel = \"qwen\"\nfor-each = \"lora-profile\"\n").contains("no [qwen:PROFILE]"));
        assert!(bad("[x]\nmodel = \"krea2\"\ndefaults = { lora_profile = \"nope\" }\n").contains("unknown LoRA profile: nope"));
        // `refuse`: never listed, the message kept.
        std::fs::write(d.join("routes.toml"), "[old]\nmodel = \"krea2\"\nrefuse = \"gone\"\n").unwrap();
        let c = load_text(&d.join("gateway.toml"), BASE).unwrap();
        assert_eq!((c.routes[0].1.listed, c.routes[0].1.refuse.as_str()), (false, "gone"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// `for-each = "lora-profile"`: one ID per profile, {profile} replaced, `skip` honoured, a
    /// profile whose LoRA file is missing left out with a warning, and a model reading another's
    /// sections (`lora-section`).
    #[test]
    fn routes_one_per_lora_profile() {
        let d = dir("prof");
        for f in ["a.safetensors", "b.safetensors"] {
            std::fs::write(d.join("loras").join(f), "").unwrap();
        }
        std::fs::write(
            d.join("lora.conf"),
            "[krea2]\na = a.safetensors\nb = b.safetensors\ngone = missing.safetensors\n\
             [krea2:zeta]\na = 1\n[krea2:base]\n[krea2:alpha]\nb = 0.5\n[krea2:gone]\ngone = 1\n",
        )
        .unwrap();
        std::fs::write(
            d.join("routes.toml"),
            "[\"k-{profile}\"]\nmodel = \"krea2\"\nfor-each = \"lora-profile\"\nskip = [\"base\"]\n\
             name = \"K {profile}\"\ndefaults = { lora_profile = \"{profile}\", nested = { tag = \"{profile}!\" } }\n\
             [\"hq-{profile}\"]\nmodel = \"krea2-hq\"\nfor-each = \"lora-profile\"\nskip = [\"base\", \"gone\", \"alpha\"]\n",
        )
        .unwrap();
        let c = load_text(&d.join("gateway.toml"), &format!("{BASE}[models.krea2-hq]\nlora-section = \"krea2\"\n")).unwrap();
        let ids: Vec<&str> = c.routes.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["k-zeta", "k-alpha", "hq-zeta"]);
        assert_eq!(c.routes[1].1.name, "K alpha");
        assert_eq!(c.routes[1].1.params["lora_profile?"], "alpha");
        assert_eq!(c.routes[1].1.params["nested?"], serde_json::json!({"tag": "alpha!"}));
        assert_eq!(c.warnings.len(), 1, "{:?}", c.warnings);
        assert!(c.warnings[0].contains("k-gone left out") && c.warnings[0].contains("missing.safetensors"));
        std::fs::write(d.join("routes.toml"), "[\"k-{profile}\"]\nmodel = \"krea2\"\nfor-each = \"lora-profile\"\nskip = [\"nope\"]\n").unwrap();
        assert!(load_text(&d.join("gateway.toml"), BASE).unwrap_err().contains("skip names 'nope'"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// conf/routes.toml, as checked in, loads with conf/lora.conf.
    #[test]
    fn routes_the_checked_in_routes_toml_loads() {
        let conf = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../conf"));
        let text = "routes-file = \"routes.toml\"\nlora-profiles = \"lora.conf\"\nlora-dir = \"/path/to/models/loras\"\n\
                    [engine]\nsupervise = false\n[models.krea2-hq]\nlora-section = \"krea2\"\n";
        let c = load_text(&conf.join("gateway.toml"), text).unwrap();
        assert!(c.routes.iter().any(|(id, _)| id == "krea2-mid"));
        assert!(!c.routes.iter().any(|(_, r)| r.model == "radiance-qwen-amd"));
        let route = |id: &str| &c.routes.iter().find(|(x, _)| x == id).unwrap().1;
        // krea2-edit: the identity edit, unlisted (the one switch); krea2-dual refused.
        assert_eq!((route("krea2-edit").listed, route("krea2-edit").params["mode"].as_str()), (false, Some("identity_edit")));
        assert!(!route("krea2-dual").listed && route("krea2-dual").refuse.contains("no such sampler"));
        // Every image route goes to a model gateway.toml or radiance.yaml knows.
        for (id, r) in &c.routes {
            assert!(["krea2", "krea2-hq", "qwen-image", "moss", "kroma", "kroma-031", "radiance-swift"].contains(&r.model.as_str()), "{id}: {}", r.model);
        }
    }
}
