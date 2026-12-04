//! Radium's image fields on upstream's image routes: what the gateway translates, and what it
//! refuses because the engine (upstream Radiance plus patches/) has no such feature. The engine
//! refuses unknown fields, so nothing of radium's may reach it unread.
//!
//! - `mode`: `generate` is upstream's plain request (on /v1/images/generations unless the request
//!   carries pictures); `identity_edit` is an edit (/v1/images/edits) with the model's `edit-lora`
//!   put ahead of the request's stack and `edit-lora-profile` as its default stack; `enhance` is
//!   refused (501) until the engine takes `strength` (see [`enhance`]).
//! - `variations`, `branch_at_percent` and `stages` are refused (400). Their neutral values
//!   (`variations: 1`, `stages: []`, null) ask for nothing the engine does not do and are dropped.
//! - Everything else (`reference_position` included) is the engine's to judge.

use serde_json::{json, Value};

pub const GENERATIONS: &str = "/v1/images/generations";
pub const EDITS: &str = "/v1/images/edits";

/// Whether the engine serves `enhance` (an image-to-image request with `strength`). Turning this
/// on is the whole change once it does: [`enhance`] already builds the request.
pub const ENHANCE_SERVED: bool = false;
/// The strength an enhance request gets when it sends none: radium's Kroma enhancement denoised
/// the last quarter of the schedule (denoise 0.25).
pub const ENHANCE_STRENGTH: f64 = 0.25;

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
    /// An identity edit: the LoRA put first in `loras` (its engine name and strength).
    pub edit_lora: Option<(String, f64)>,
}

impl Plan {
    pub fn identity_edit(&self) -> bool {
        self.edit_lora.is_some()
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
/// parses as JSON), `has_pictures` says whether the request carries any, `edit_lora` is the
/// model's identity-edit LoRA (gateway.toml `edit-lora`).
pub fn plan(field: &dyn Fn(&str) -> Option<Value>, has_pictures: bool, model: &str, edit_lora: Option<(String, f64)>) -> Result<Plan, Refusal> {
    plan_with(field, has_pictures, model, edit_lora, ENHANCE_SERVED)
}

pub fn plan_with(
    field: &dyn Fn(&str) -> Option<Value>, has_pictures: bool, model: &str, edit_lora: Option<(String, f64)>, enhance_served: bool,
) -> Result<Plan, Refusal> {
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
            let Some(lora) = edit_lora else {
                return Err(bad(format!(
                    "mode \"identity_edit\": model '{model}' has no identity edit here (gateway.toml [models.{model}] edit-lora)"
                )));
            };
            if field("lora").is_some() || field("prompt").and_then(|v| v.as_str().map(|s| s.contains("<lora:"))).unwrap_or(false) {
                return Err(bad(format!(
                    "mode \"identity_edit\": name LoRAs with `loras` or `lora_profile`, not `lora` or a <lora:...> tag (the gateway puts {} first in `loras`)",
                    lora.0
                )));
            }
            p.path = Some(EDITS);
            p.edit_lora = Some(lora);
        }
        Value::String(m) if m == "enhance" => enhance(field, &mut p, enhance_served)?,
        Value::String(m) => {
            return Err(bad(format!("mode \"{m}\" is not one the gateway serves (generate, identity_edit; enhance is not served yet)")))
        }
        _ => return Err(bad("mode: expected a string".into())),
    }
    Ok(p)
}

/// `mode = "enhance"`: an image-to-image pass over the request's picture. Once the engine takes
/// `strength` this sends the request to /v1/images/edits, `mode` removed and `strength` set to
/// [`ENHANCE_STRENGTH`] unless the client gave one.
fn enhance(field: &dyn Fn(&str) -> Option<Value>, p: &mut Plan, served: bool) -> Result<(), Refusal> {
    if !served {
        return Err(Refusal {
            status: 501,
            kind: "not_implemented",
            message: "mode \"enhance\" is not served yet: the new engine has no image-to-image `strength` yet. \
                      It will be an edit (/v1/images/edits) with `strength` once it does."
                .into(),
        });
    }
    p.path = Some(EDITS);
    if field("strength").is_none() {
        p.set.push(("strength", json!(ENHANCE_STRENGTH)));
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

    fn run(body: Value, pictures: bool, lora: bool, served: bool) -> Result<Plan, Refusal> {
        let o: Map<String, Value> = body.as_object().unwrap().clone();
        let edit = lora.then(|| ("example_edit_v2".to_string(), 1.0));
        plan_with(&|k| o.get(k).cloned(), pictures, "krea2", edit, served)
    }

    #[test]
    fn images_mode_generate_identity_edit_and_enhance() {
        // No mode: nothing to do.
        assert_eq!(run(json!({"prompt": "p"}), false, true, false).unwrap(), Plan::default());
        // generate: the field goes, the request is a generation unless it carries pictures.
        let p = run(json!({"mode": "generate"}), false, false, false).unwrap();
        assert_eq!((p.path, p.remove.as_slice(), p.identity_edit()), (Some(GENERATIONS), &["mode"][..], false));
        assert_eq!(run(json!({"mode": "generate"}), true, false, false).unwrap().path, None);
        // identity_edit: an edit with the model's LoRA.
        let p = run(json!({"mode": "identity_edit", "loras": []}), true, true, false).unwrap();
        assert_eq!((p.path, p.edit_lora.clone()), (Some(EDITS), Some(("example_edit_v2".to_string(), 1.0))));
        let e = run(json!({"mode": "identity_edit"}), true, false, false).unwrap_err();
        assert!(e.status == 400 && e.message.contains("edit-lora"), "{e:?}");
        assert!(run(json!({"mode": "identity_edit", "lora": "x"}), true, true, false).unwrap_err().message.contains("`loras`"));
        assert!(run(json!({"mode": "identity_edit", "prompt": "a <lora:x:1>"}), true, true, false).unwrap_err().message.contains("<lora"));
        // enhance: 501 today; once served, an edit with strength.
        let e = run(json!({"mode": "enhance"}), true, false, false).unwrap_err();
        assert_eq!((e.status, e.kind), (501, "not_implemented"));
        assert!(e.message.contains("\"enhance\" is not served yet") && e.message.contains("strength"), "{}", e.message);
        let p = run(json!({"mode": "enhance"}), true, false, true).unwrap();
        assert_eq!((p.path, p.remove.as_slice(), p.set.clone()), (Some(EDITS), &["mode"][..], vec![("strength", json!(0.25))]));
        assert!(run(json!({"mode": "enhance", "strength": 0.4}), true, false, true).unwrap().set.is_empty());
        // Anything else.
        assert!(run(json!({"mode": "dual"}), false, true, false).unwrap_err().message.contains("\"dual\""));
        assert!(run(json!({"mode": 3}), false, true, false).unwrap_err().message.contains("string"));
        assert_eq!(run(json!({"mode": null}), false, true, false).unwrap().remove, ["mode"]);
    }

    #[test]
    fn images_variations_and_stages_are_refused_unless_neutral() {
        for (body, word) in [
            (json!({"variations": 2}), "`variations` is not served"),
            (json!({"variations": 1, "branch_at_percent": 50}), "`branch_at_percent` is not served"),
            (json!({"stages": [{"scale": 0.5, "steps": 2}]}), "`stages` is not served"),
            (json!({"stages": "off"}), "`stages` is not served"),
        ] {
            let e = run(body, false, true, false).unwrap_err();
            assert!(e.status == 400 && e.message.contains(word), "{e:?}");
        }
        let p = run(json!({"variations": 1, "stages": [], "branch_at_percent": null}), false, true, false).unwrap();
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
