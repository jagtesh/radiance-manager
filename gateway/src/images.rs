//! Radium's image fields on upstream's image routes: what the gateway translates, and what it
//! refuses because the engine (upstream Radiance plus patches/) has no such feature. The engine
//! refuses unknown fields, so nothing of radium's may reach it unread.
//!
//! - `mode`: `generate` is upstream's plain request (on /v1/images/generations unless the request
//!   carries pictures); `identity_edit` is an edit (/v1/images/edits) with the model's `edit-lora`
//!   put ahead of the request's stack, `edit-lora-profile` as its default stack and `ref_boost` the
//!   model's `edit-ref-boost` unless sent; `enhance` (models with `enhance = true`) is an edit with
//!   `strength` (see [`enhance`]).
//! - `variations`, `branch_at_percent` and `stages` are refused (400). Their neutral values
//!   (`variations: 1`, `stages: []`, null) ask for nothing the engine does not do and are dropped.
//! - Everything else (`reference_position` included) is the engine's to judge.

use serde_json::{json, Value};

pub const GENERATIONS: &str = "/v1/images/generations";
pub const EDITS: &str = "/v1/images/edits";

/// The strength an enhance request gets when it sends none: radium's Kroma enhancement denoised
/// the last quarter of the schedule (denoise 0.25).
pub const ENHANCE_STRENGTH: f64 = 0.25;
/// The engine's most denoising steps a request (num_inference_steps in 1..200).
const MAX_STEPS: u64 = 200;

/// What gateway.yaml says of a model's image modes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Modes {
    /// Whether the model serves mode "identity_edit" (via `edit-lora-profile` or `edit-lora`).
    pub identity_edit: bool,
    /// `edit-lora`: optional identity edit LoRA prepended to `loras` (engine name, strength).
    pub edit_lora: Option<(String, f64)>,
    /// `edit-ref-boost`: the identity edit's `ref_boost` unless the client sends one.
    pub edit_ref_boost: Option<f64>,
    /// `enhance = true`: the model serves mode "enhance".
    pub enhance: bool,
    /// `enhance-steps`: an enhance request's steps when it gives none.
    pub enhance_steps: Option<u64>,
}

/// A request the gateway will not pass on: the HTTP status, the error type and the message.
#[derive(Debug, Clone, PartialEq)]
pub struct Refusal {
    pub status: u16,
    pub kind: &'static str,
    pub message: String,
}

fn bad(message: String) -> Refusal {
    Refusal { status: 400, kind: "invalid_request_error", message }
}

/// What to do to an image request before it goes to the engine.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plan {
    /// The endpoint it goes to instead; None: the one it came to.
    pub path: Option<&'static str>,
    /// Fields taken out.
    pub remove: Vec<&'static str>,
    /// Fields set when the request has none.
    pub set: Vec<(&'static str, Value)>,
    /// Fields set whatever the request had (after `remove`).
    pub replace: Vec<(&'static str, Value)>,
    /// An identity edit: the optional `edit-lora` put first in `loras` (its engine name and strength).
    pub edit_lora: Option<(String, f64)>,
    pub identity_edit: bool,
}

impl Plan {
    pub fn identity_edit(&self) -> bool {
        self.identity_edit
    }
}

/// Radium's fields the engine has no counterpart for, and why.
const UNSERVED: &[(&str, &str)] = &[
    (
        "variations",
        "`variations` is not served: the new engine (upstream Radiance) has no shared-denoising variations. \
         Ask for `n` images (each its own seed), or send one request a seed.",
    ),
    (
        "branch_at_percent",
        "`branch_at_percent` is not served: it belongs to `variations`, which the new engine (upstream Radiance) does not have.",
    ),
    (
        "stages",
        "`stages` is not served: the new engine (upstream Radiance) has no staged-resolution sampling; every step runs at the \
         requested size. Omit `stages`.",
    ),
];

/// A field's value that asks for nothing: null, `variations: 1`, `stages: []`.
fn neutral(key: &str, v: &Value) -> bool {
    match (key, v) {
        (_, Value::Null) => true,
        ("variations", v) => v.as_u64() == Some(1),
        ("stages", Value::Array(a)) => a.is_empty(),
        _ => false,
    }
}

/// The plan for an image request. `field` reads a request field (a form field as JSON where it
/// parses as JSON), `has_pictures` says whether the request carries any, `modes` is what
/// gateway.yaml says of the model.
pub fn plan(field: &dyn Fn(&str) -> Option<Value>, has_pictures: bool, model: &str, modes: &Modes) -> Result<Plan, Refusal> {
    let mut p = Plan::default();
    for (key, why) in UNSERVED {
        if let Some(v) = field(key) {
            if !neutral(key, &v) {
                return Err(bad(why.to_string()));
            }
            p.remove.push(key);
        }
    }
    let Some(mode) = field("mode") else { return Ok(p) };
    p.remove.push("mode");
    match mode {
        Value::Null => {}
        Value::String(m) if m == "generate" => {
            // Upstream reads pictures on its edits route only: a reference-guided generation stays there.
            if !has_pictures {
                p.path = Some(GENERATIONS);
            }
        }
        Value::String(m) if m == "identity_edit" => {
            if !modes.identity_edit {
                return Err(bad(format!(
                    "mode \"identity_edit\": model '{model}' has no identity edit here (gateway.yaml models.{model}.edit-lora-profile)"
                )));
            }
            if let Some(lora) = modes.edit_lora.clone() {
                if field("lora").is_some() || field("prompt").and_then(|v| v.as_str().map(|s| s.contains("<lora:"))).unwrap_or(false) {
                    return Err(bad(format!(
                        "mode \"identity_edit\": name LoRAs with `loras` or `lora_profile`, not `lora` or a <lora:...> tag (the gateway puts {} first in `loras`)",
                        lora.0
                    )));
                }
                p.edit_lora = Some(lora);
            }
            p.identity_edit = true;
            p.path = Some(EDITS);
            if let Some(b) = modes.edit_ref_boost {
                p.set.push(("ref_boost", json!(b)));
            }
        }
        Value::String(m) if m == "enhance" => enhance(field, &mut p, model, modes)?,
        Value::String(m) => {
            return Err(bad(format!("mode \"{m}\" is not one the gateway serves (generate, identity_edit, enhance)")))
        }
        _ => return Err(bad("mode: expected a string".into())),
    }
    Ok(p)
}

/// `mode = "enhance"`: an image-to-image pass over the request's one picture, on
/// /v1/images/edits with `strength`. Unless the client sent its own `strength`, it gets
/// [`ENHANCE_STRENGTH`] and `num_inference_steps` four times the request's steps (`steps`, else
/// `num_inference_steps`, else the model's `enhance-steps`): the engine keeps the last
/// floor(steps x strength) steps, so the client's count is the last quarter, as radium's schedule
/// was. With the client's `strength`, its steps are left alone.
fn enhance(field: &dyn Fn(&str) -> Option<Value>, p: &mut Plan, model: &str, modes: &Modes) -> Result<(), Refusal> {
    if !modes.enhance {
        return Err(bad(format!("mode \"enhance\": model '{model}' does not serve it (gateway.yaml models.{model}.enhance)")));
    }
    p.path = Some(EDITS);
    if field("strength").is_some_and(|v| !v.is_null()) {
        return Ok(());
    }
    p.set.push(("strength", json!(ENHANCE_STRENGTH)));
    let asked = field("steps").filter(|v| !v.is_null()).or_else(|| field("num_inference_steps").filter(|v| !v.is_null()));
    let steps = match asked {
        Some(v) => Some(v.as_u64().filter(|n| *n > 0).ok_or_else(|| bad("steps: expected a positive integer".into()))?),
        None => modes.enhance_steps,
    };
    if let Some(n) = steps {
        if n * 4 > MAX_STEPS {
            return Err(bad(format!("mode \"enhance\": at most {} steps (the engine runs four times as many and keeps the last quarter)", MAX_STEPS / 4)));
        }
        p.remove.push("steps");
        p.replace.push(("num_inference_steps", json!(n * 4)));
    }
    Ok(())
}

/// `loras` with the identity edit's LoRA first at its strength, any other mention of it taken
/// out (a profile may list it too). `loras` is the request's or the expanded profile's.
pub fn with_edit_lora(loras: Option<&Value>, name: &str, weight: f64) -> Result<Value, String> {
    let first = json!({"name": name, "weight": weight});
    let rest = match loras {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.clone(),
        Some(_) => return Err("loras: expected an array".into()),
    };
    let same = |v: &Value| match v {
        Value::Object(o) => o.get("name").and_then(Value::as_str) == Some(name),
        Value::String(s) => s == name || s.strip_prefix(name).is_some_and(|r| r.starts_with(':')),
        _ => false,
    };
    let mut out = vec![first];
    out.extend(rest.into_iter().filter(|v| !same(v)));
    Ok(Value::Array(out))
}

/// A form field's text as the JSON value it spells (`1`, `[]`, `{"a":1}`), else as a string.
pub fn form_value(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Map;

    fn modes(lora: bool) -> Modes {
        Modes {
            identity_edit: lora,
            edit_lora: lora.then(|| ("example_edit_v2".to_string(), 1.0)),
            edit_ref_boost: lora.then_some(2.0),
            enhance: !lora,
            enhance_steps: (!lora).then_some(12),
        }
    }

    fn run(body: Value, pictures: bool, lora: bool) -> Result<Plan, Refusal> {
        let o: Map<String, Value> = body.as_object().unwrap().clone();
        plan(&|k| o.get(k).cloned(), pictures, "krea2", &modes(lora))
    }

    #[test]
    fn images_mode_generate_identity_edit_and_enhance() {
        // No mode: nothing to do.
        assert_eq!(run(json!({"prompt": "p"}), false, true).unwrap(), Plan::default());
        // generate: the field goes, the request is a generation unless it carries pictures.
        let p = run(json!({"mode": "generate"}), false, false).unwrap();
        assert_eq!((p.path, p.remove.as_slice(), p.identity_edit()), (Some(GENERATIONS), &["mode"][..], false));
        assert_eq!(run(json!({"mode": "generate"}), true, false).unwrap().path, None);
        // identity_edit: an edit with the model's LoRA and ref_boost.
        let p = run(json!({"mode": "identity_edit", "loras": []}), true, true).unwrap();
        assert_eq!((p.path, p.edit_lora.clone()), (Some(EDITS), Some(("example_edit_v2".to_string(), 1.0))));
        assert_eq!(p.set, vec![("ref_boost", json!(2.0))]);
        // identity_edit with edit-lora-profile only (no forced edit_lora).
        let profile_only = Modes { identity_edit: true, edit_ref_boost: Some(2.0), ..Default::default() };
        let o: Map<String, Value> = json!({"mode": "identity_edit"}).as_object().unwrap().clone();
        let po = plan(&|k| o.get(k).cloned(), false, "krea2", &profile_only).unwrap();
        assert_eq!((po.path, po.identity_edit(), po.edit_lora), (Some(EDITS), true, None));
        assert_eq!(po.set, vec![("ref_boost", json!(2.0))]);
        let e = run(json!({"mode": "identity_edit"}), true, false).unwrap_err();
        assert!(e.status == 400 && e.message.contains("edit-lora"), "{e:?}");
        assert!(run(json!({"mode": "identity_edit", "lora": "x"}), true, true).unwrap_err().message.contains("`loras`"));
        assert!(run(json!({"mode": "identity_edit", "prompt": "a <lora:x:1>"}), true, true).unwrap_err().message.contains("<lora"));
        // enhance: an edit with strength 0.25 and four times the steps (the request's or the model's).
        let p = run(json!({"mode": "enhance"}), true, false).unwrap();
        assert_eq!((p.path, p.set.clone(), p.replace.clone()), (Some(EDITS), vec![("strength", json!(0.25))], vec![("num_inference_steps", json!(48))]));
        assert_eq!(p.remove, ["mode", "steps"]);
        assert_eq!(run(json!({"mode": "enhance", "steps": 6}), true, false).unwrap().replace, vec![("num_inference_steps", json!(24))]);
        assert_eq!(run(json!({"mode": "enhance", "num_inference_steps": 5}), true, false).unwrap().replace, vec![("num_inference_steps", json!(20))]);
        // The client's strength: its steps left alone.
        let p = run(json!({"mode": "enhance", "strength": 0.4, "steps": 6}), true, false).unwrap();
        assert!(p.set.is_empty() && p.replace.is_empty() && p.remove == ["mode"], "{p:?}");
        assert!(run(json!({"mode": "enhance", "steps": 51}), true, false).unwrap_err().message.contains("at most 50"));
        assert!(run(json!({"mode": "enhance", "steps": "x"}), true, false).unwrap_err().message.contains("positive integer"));
        let e = run(json!({"mode": "enhance"}), true, true).unwrap_err();
        assert!(e.status == 400 && e.message.contains("does not serve it"), "{e:?}");
        // Anything else.
        assert!(run(json!({"mode": "dual"}), false, true).unwrap_err().message.contains("\"dual\""));
        assert!(run(json!({"mode": 3}), false, true).unwrap_err().message.contains("string"));
        assert_eq!(run(json!({"mode": null}), false, true).unwrap().remove, ["mode"]);
    }

    #[test]
    fn images_variations_and_stages_are_refused_unless_neutral() {
        for (body, word) in [
            (json!({"variations": 2}), "`variations` is not served"),
            (json!({"variations": 1, "branch_at_percent": 50}), "`branch_at_percent` is not served"),
            (json!({"stages": [{"scale": 0.5, "steps": 2}]}), "`stages` is not served"),
            (json!({"stages": "off"}), "`stages` is not served"),
        ] {
            let e = run(body, false, true).unwrap_err();
            assert!(e.status == 400 && e.message.contains(word), "{e:?}");
        }
        let p = run(json!({"variations": 1, "stages": [], "branch_at_percent": null}), false, true).unwrap();
        assert_eq!(p.remove, ["variations", "branch_at_percent", "stages"]);
        // A form's text reads as JSON.
        assert_eq!(form_value("1"), json!(1));
        assert_eq!(form_value("[]"), json!([]));
        assert_eq!(form_value("identity_edit"), json!("identity_edit"));
    }

    #[test]
    fn images_the_edit_lora_goes_first_once() {
        assert_eq!(with_edit_lora(None, "e", 1.0).unwrap(), json!([{"name": "e", "weight": 1.0}]));
        let stack = json!([{"name": "realism", "weight": 0.8}, {"name": "e", "weight": 0.5}, "e:0.3", "other"]);
        assert_eq!(
            with_edit_lora(Some(&stack), "e", 1.0).unwrap(),
            json!([{"name": "e", "weight": 1.0}, {"name": "realism", "weight": 0.8}, "other"])
        );
        assert!(with_edit_lora(Some(&json!("x")), "e", 1.0).is_err());
    }
}
