//! gateway.yaml `routes:`: the public IDs besides the engine's own model ids, in file order (the
//! listing's order). One entry an ID:
//!
//! ```yaml
//! routes:
//!   krea2-mid:
//!     model: krea2                         # the engine model it goes to
//!     name: Krea 2 · mid                   # /v1/models `name` and `description`; listed: false hides it
//!     description: ...
//!     set: {size: "1024x1024"}             # fields that replace what the client sent (objects whole)
//!     defaults: {lora_profile: aster}       # fields set only when the request lacks them
//!
//!   "krea2-{profile}":                     # one ID per LoRA profile of the model
//!     model: krea2
//!     for-each: lora-profile
//!     skip: [default, base, edit]
//!     defaults: {lora_profile: "{profile}"}
//!
//!   krea2-dual:
//!     model: krea2
//!     refuse: ...                          # every request answered 501 with this message; never listed
//! ```
//!
//! An ID with neither `set` nor `defaults` is an alias: the name only. `{profile}` is replaced in
//! the ID, `name`, `description` and every string in `set` and `defaults`. The profiles are those of
//! the model's loras.yaml entry (gateway.yaml `lora-section`, else its name). A profile whose LoRA
//! file is missing from lora-dir is left out with a warning (the engine could not serve it), not an
//! error.

use crate::config::{Config, Route};
use crate::yaml::{self, Json};
use serde_json::{Map, Value};
use std::collections::HashSet;

/// One route as gateway.yaml writes it.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub struct Spec {
    #[serde(deserialize_with = "yaml::string")]
    model: String,
    #[serde(default, deserialize_with = "yaml::string")]
    name: String,
    #[serde(default, deserialize_with = "yaml::string")]
    description: String,
    #[serde(default = "yes")]
    listed: bool,
    #[serde(default)]
    set: yaml::Map<Json>,
    #[serde(default)]
    defaults: yaml::Map<Json>,
    #[serde(default, deserialize_with = "yaml::string")]
    for_each: String,
    #[serde(default, deserialize_with = "yaml::strings")]
    skip: Vec<String>,
    #[serde(default, deserialize_with = "yaml::string")]
    refuse: String,
}

fn yes() -> bool {
    true
}

/// The routes, in file order (an ID twice, also once expanded, is an error), and the warnings.
pub fn load(cfg: &Config, specs: yaml::Map<Spec>) -> Result<(Vec<(String, Route)>, Vec<String>), String> {
    let (mut out, mut warnings): (Vec<(String, Route)>, Vec<String>) = (Vec::new(), Vec::new());
    let mut ids: HashSet<String> = HashSet::new();
    for (id, spec) in specs.0 {
        let mut params = Map::new();
        for (k, Json(v)) in &spec.set.0 {
            params.insert(k.clone(), v.clone());
        }
        for (k, Json(v)) in &spec.defaults.0 {
            if spec.set.0.iter().any(|(x, _)| x == k) {
                return Err(format!("routes.{id}: {k} is in both set and defaults"));
            }
            params.insert(format!("{k}?"), v.clone());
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
                return Err(format!("routes: {id} is already an ID"));
            }
            check_profile(cfg, &id, &route).map_err(|e| format!("routes: {e}"))?;
            out.push((id, route));
            Ok(())
        };
        match spec.for_each.as_str() {
            "" => {
                if id.contains("{profile}") {
                    return Err(format!("routes.{id} has {{profile}} but no for-each: lora-profile"));
                }
                add(id, route)?;
            }
            "lora-profile" => {
                if !id.contains("{profile}") {
                    return Err(format!("routes.{id}: for-each needs {{profile}} in the ID"));
                }
                let section = cfg.lora_section(&spec.model);
                let Some(cat) = &cfg.loras else {
                    return Err(format!("routes.{id}: for-each: lora-profile needs lora-profiles in gateway.yaml"));
                };
                let Some(sec) = cat.sections.get(section).filter(|s| !s.profiles.is_empty()) else {
                    return Err(format!("routes.{id}: {} has no profiles for {section}", cat.path.display()));
                };
                for s in &spec.skip {
                    if sec.profile(s).is_none() {
                        return Err(format!("routes.{id}: skip names '{s}', which {} does not have", cat.path.display()));
                    }
                }
                for (profile, stack) in &sec.profiles {
                    if spec.skip.contains(profile) {
                        continue;
                    }
                    let one = id.replace("{profile}", profile);
                    let missing = stack.iter().map(|e| sec.lora(&e.key).unwrap()).find(|l| !l.file.is_file());
                    if let Some(l) = missing {
                        warnings.push(format!(
                            "routes: {one} left out: profile '{profile}' uses {}, whose file {} is not there",
                            l.key,
                            l.file.display()
                        ));
                        continue;
                    }
                    add(one, substitute(&route, profile))?;
                }
            }
            other => return Err(format!("routes.{id}: for-each: {other}: only lora-profile")),
        }
    }
    Ok((out, warnings))
}

/// A route that names a profile by its literal name names one its model has.
fn check_profile(cfg: &Config, id: &str, r: &Route) -> Result<(), String> {
    for k in ["lora_profile", "lora_profile?"] {
        let Some(Value::String(p)) = r.params.get(k) else { continue };
        let section = cfg.lora_section(&r.model);
        let cat = cfg.loras.as_ref().ok_or_else(|| format!("[{id}] sets lora_profile, but gateway.yaml has no lora-profiles"))?;
        cat.loras_of(section, p).map_err(|e| format!("[{id}]: {e}"))?;
    }
    Ok(())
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

    const BASE: &str = "lora-profiles: loras.yaml\nlora-dir: loras\nengine:\n  supervise: false\n";

    #[test]
    fn routes_file_order_aliases_presets_and_errors() {
        let d = dir("basic");
        std::fs::write(d.join("loras.yaml"), "krea2:\n  loras: {a: a.safetensors}\n  profiles:\n    aster: {a: 1}\n").unwrap();
        let load = |routes: &str| load_text(&d.join("gateway.yaml"), &format!("{BASE}routes:\n{routes}"));
        let c = load(
            "  # comment\n  krea2-aster:\n    model: krea2\n    defaults: {lora_profile: aster}\n\
             \x20 krea2-mid:\n    model: krea2\n    name: Mid\n    set: {size: \"1024x1024\"}\n  k2:\n    model: krea2\n",
        )
        .unwrap();
        let ids: Vec<&str> = c.routes.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["krea2-aster", "krea2-mid", "k2"]);
        assert_eq!(c.routes[0].1.params, serde_json::json!({"lora_profile?": "aster"}).as_object().unwrap().clone());
        assert_eq!((c.routes[1].1.name.as_str(), c.routes[1].1.params["size"].as_str()), ("Mid", Some("1024x1024")));
        assert!(c.routes[2].1.params.is_empty());
        let bad = |routes: &str| load(routes).unwrap_err();
        assert!(bad("  x:\n    model: krea2\n    params: {}\n").contains("unknown field `params`"));
        assert!(bad("  x:\n    model: krea2\n    set: {a: 1}\n    defaults: {a: 2}\n").contains("both"));
        assert!(bad("  \"x-{profile}\":\n    model: krea2\n").contains("for-each"));
        assert!(bad("  x:\n    model: krea2\n    for-each: lora-profile\n").contains("{profile}"));
        assert!(bad("  \"x-{profile}\":\n    model: qwen\n    for-each: lora-profile\n").contains("no profiles for qwen"));
        assert!(bad("  x:\n    model: krea2\n    defaults: {lora_profile: nope}\n").contains("unknown LoRA profile: nope"));
        // YAML's pitfalls: an ID twice, a field twice, a key twice inside set, a non-string name.
        let e = bad("  x:\n    model: krea2\n  y:\n    model: krea2\n  x:\n    model: krea2\n");
        assert!(e.contains("routes: duplicate key `x`") && e.contains("line"), "{e}");
        assert!(bad("  x:\n    model: krea2\n    model: qwen\n").contains("duplicate field `model`"));
        assert!(bad("  x:\n    model: krea2\n    set: {size: a, size: b}\n").contains("duplicate key `size`"));
        assert!(bad("  x:\n    model: krea2\n    name: 1.0\n").contains("a string"));
        assert!(bad("  x:\n    model: krea2\n    listed: no\n").contains("expected a boolean"));
        assert!(bad("  x:\n    name: X\n").contains("missing field `model`"));
        // An expanded ID colliding with a plain one.
        std::fs::write(d.join("loras").join("a.safetensors"), "").unwrap();
        assert!(bad("  k-aster:\n    model: krea2\n  \"k-{profile}\":\n    model: krea2\n    for-each: lora-profile\n").contains("already an ID"));
        // `refuse`: never listed, the message kept.
        let c = load("  old:\n    model: krea2\n    refuse: gone\n").unwrap();
        assert_eq!((c.routes[0].1.listed, c.routes[0].1.refuse.as_str()), (false, "gone"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// `for-each: lora-profile`: one ID per profile, {profile} replaced, `skip` honoured, a profile
    /// whose LoRA file is missing left out with a warning, and a model reading another's entry
    /// (`lora-section`).
    #[test]
    fn routes_one_per_lora_profile() {
        let d = dir("prof");
        for f in ["a.safetensors", "b.safetensors"] {
            std::fs::write(d.join("loras").join(f), "").unwrap();
        }
        std::fs::write(
            d.join("loras.yaml"),
            "krea2:\n  loras:\n    a: a.safetensors\n    b: b.safetensors\n    gone: missing.safetensors\n\
             \x20 profiles:\n    zeta: {a: 1}\n    base: {}\n    alpha: {b: 0.5}\n    gone: {gone: 1}\n",
        )
        .unwrap();
        let routes = "routes:\n  \"k-{profile}\":\n    model: krea2\n    for-each: lora-profile\n    skip: [base]\n\
                      \x20   name: \"K {profile}\"\n    defaults: {lora_profile: \"{profile}\", nested: {tag: \"{profile}!\"}}\n\
                      \x20 \"hq-{profile}\":\n    model: krea2-hq\n    for-each: lora-profile\n    skip: [base, gone, alpha]\n";
        let c = load_text(&d.join("gateway.yaml"), &format!("{BASE}models:\n  krea2-hq:\n    lora-section: krea2\n{routes}")).unwrap();
        let ids: Vec<&str> = c.routes.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["k-zeta", "k-alpha", "hq-zeta"]);
        assert_eq!(c.routes[1].1.name, "K alpha");
        assert_eq!(c.routes[1].1.params["lora_profile?"], "alpha");
        assert_eq!(c.routes[1].1.params["nested?"], serde_json::json!({"tag": "alpha!"}));
        assert_eq!(c.warnings.len(), 1, "{:?}", c.warnings);
        assert!(c.warnings[0].contains("k-gone left out") && c.warnings[0].contains("missing.safetensors"));
        let r = "routes:\n  \"k-{profile}\":\n    model: krea2\n    for-each: lora-profile\n    skip: [nope]\n";
        assert!(load_text(&d.join("gateway.yaml"), &format!("{BASE}{r}")).unwrap_err().contains("skip names 'nope'"));
        // A missing file in `base:` warns for every expanded profile because every profile carries `base`.
        std::fs::write(
            d.join("loras.yaml"),
            "krea2:\n  loras: {a: a.safetensors, basegone: missing_base.safetensors}\n  base: {basegone: 1}\n  profiles: {zeta: {a: 1}}\n",
        )
        .unwrap();
        let cb = load_text(
            &d.join("gateway.yaml"),
            &format!("{BASE}routes:\n  \"k-{{profile}}\":\n    model: krea2\n    for-each: lora-profile\n"),
        )
        .unwrap();
        assert!(cb.routes.is_empty());
        assert_eq!(cb.warnings.len(), 1, "{:?}", cb.warnings);
        assert!(cb.warnings[0].contains("k-zeta left out") && cb.warnings[0].contains("missing_base.safetensors"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// conf/gateway.yaml's routes, as checked in, load with conf/loras.yaml.
    #[test]
    fn routes_the_checked_in_routes_load() {
        let conf = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../conf"));
        let text = std::fs::read_to_string(conf.join("gateway.yaml")).unwrap();
        let text = text.replace("keys-file: ../runtime/api-keys", "keys-file: \"\"");
        let c = load_text(&conf.join("gateway.yaml"), &text).unwrap();
        assert!(c.routes.iter().any(|(id, _)| id == "krea2-mid"));
        assert!(!c.routes.iter().any(|(_, r)| r.model == "radiance-qwen-amd"));
        let route = |id: &str| &c.routes.iter().find(|(x, _)| x == id).unwrap().1;
        let upscale = crate::routing::Routes::new(&c).target(&c, "Esrgan1.25x");
        assert_eq!(upscale.model, "esrgan-4x");
        assert!(upscale.listed && upscale.is_image_edit_preset());
        assert_eq!(upscale.params.unwrap()["size"], "1.25x");
        for id in ["krea2", "krea2-hq", "kroma", "kroma-031", "qwen-image", "moss", "ideogram-4.6-dev"] {
            assert_eq!(c.model(id).default_image_size, "768x768", "{id}");
        }
        for (id, r) in &c.routes {
            for (suffix, size) in [("-mid", "1024x1024"), ("-hi", "1536x1536")] {
                if id.ends_with(suffix) {
                    assert_eq!(r.params["size"], size, "{id}");
                }
            }
        }
        // krea2-edit: the identity edit, listed; krea2-dual refused.
        assert_eq!((route("krea2-edit").listed, route("krea2-edit").params["mode"].as_str()), (true, Some("identity_edit")));
        assert!(!route("krea2-dual").listed && route("krea2-dual").refuse.contains("no such sampler"));
        for id in ["qwen4-35b-a3b-iq4r-df2", "qwen4-35b-a3b-alt-iq4r-df2"] {
            assert_eq!(c.model(id).reasoning_efforts, ["xhigh"]);
        }
        assert!(c.model("inkling-2-mini").reasoning_efforts.is_empty());
        // Keep the targets in sync with the actual model catalogue.
        for (id, r) in &c.routes {
            assert!(c.models.iter().any(|(model, _)| model == &r.model), "{id}: {}", r.model);
        }
    }
}
