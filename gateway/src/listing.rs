//! /v1/models: the engine's own cards (its GET /v1/models), with what gateway.yaml says of each
//! model, then its routes' listed IDs. The engine's list is kept from its last answer, so the
//! listing answers while the engine starts; before any answer it is gateway.yaml's models:.
//!
//! `context_length` is the engine's `max_model_len`, which it reports only for a model that is
//! loaded; the last one seen is kept (and in model-meta-file across restarts).

use crate::gateway::Gateway;
use crate::routing::Target;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Default)]
pub struct Listing {
    /// The engine's cards as it last listed them.
    pub cards: Option<Vec<Value>>,
    /// Per model: what the engine reported of it (`context_length`).
    pub meta: BTreeMap<String, Map<String, Value>>,
    meta_file: Option<PathBuf>,
}

impl Listing {
    pub fn load(meta_file: Option<&Path>) -> Listing {
        let meta = meta_file
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| serde_json::from_slice::<BTreeMap<String, Map<String, Value>>>(&b).ok())
            .unwrap_or_default();
        Listing { cards: None, meta, meta_file: meta_file.map(Path::to_path_buf) }
    }
}

/// Asks the engine for its cards and keeps them.
pub async fn refresh(gw: &Gateway) {
    let Some(v) = crate::engine::get_json(gw, "/v1/models").await else { return };
    let Some(data) = v["data"].as_array().cloned() else { return };
    let meta_file = gw.cfg().model_meta_file.clone();
    let snapshot = {
        let mut l = gw.listing.lock().unwrap();
        let mut changed = false;
        for c in &data {
            let (Some(id), Some(len)) = (c["id"].as_str(), c["max_model_len"].as_i64()) else { continue };
            if len <= 0 {
                continue;
            }
            let e = l.meta.entry(id.to_string()).or_default();
            if e.get("context_length").and_then(Value::as_i64) != Some(len) {
                e.insert("context_length".into(), len.into());
                changed = true;
            }
        }
        l.cards = Some(data);
        l.meta_file = meta_file.clone();
        changed.then(|| l.meta.clone())
    };
    if let (Some(meta), Some(p)) = (snapshot, meta_file) {
        let tmp = p.with_extension("tmp");
        let r = std::fs::write(&tmp, serde_json::to_vec_pretty(&meta).unwrap()).and_then(|_| std::fs::rename(&tmp, &p));
        if let Err(e) = r {
            gw.log(&format!("model-meta-file {}: {e}", p.display()));
        }
    }
}

/// The engine's model ids as last listed (adapters and aliases included), else gateway.yaml's.
pub fn known_models(gw: &Gateway) -> Vec<String> {
    let l = gw.listing.lock().unwrap();
    match &l.cards {
        Some(c) => c.iter().filter_map(|c| c["id"].as_str().map(String::from)).collect(),
        None => gw.cfg().models.iter().map(|(n, _)| n.clone()).collect(),
    }
}

/// The engine's model ids as it last listed them; None before it has ever answered.
pub fn served_ids(gw: &Gateway) -> Option<Vec<String>> {
    let l = gw.listing.lock().unwrap();
    l.cards.as_ref().map(|c| c.iter().filter_map(|c| c["id"].as_str().map(String::from)).collect())
}

/// The advertised `reasoning_effort` levels (gateway.yaml `reasoning-efforts`), the default first.
fn reasoning(card: &mut Value, efforts: &[String]) {
    if let Some(first) = efforts.first() {
        card["reasoning_efforts"] = json!(efforts);
        card["default_reasoning_effort"] = json!(first);
    }
}

fn capabilities(card: &mut Value, ci: &[String], co: &[String]) {
    if !ci.is_empty() || !co.is_empty() {
        card["capabilities"] = json!({ "in": ci, "out": co });
        card["architecture"] = json!({ "input_modalities": ci, "output_modalities": co });
    }
}

/// Every listed card, the engine's models first.
pub fn cards(gw: &Gateway) -> Vec<Value> {
    let cfg = gw.cfg();
    let l = gw.listing.lock().unwrap();
    let engine: Vec<Value> = match &l.cards {
        Some(c) => c.clone(),
        None => cfg.models.iter().map(|(n, _)| json!({"id": n})).collect(),
    };
    let ctx = |m: &str| l.meta.get(m).and_then(|x| x.get("context_length")).cloned();
    let mut out = Vec::new();
    let known: Vec<String> = engine.iter().filter_map(|c| c["id"].as_str().map(String::from)).collect();
    // A raw id a route sends (a text adapter as BASE:ADAPTER) is listed as the route's id only.
    let routes = gw.routes();
    let routed: Vec<&str> = routes.in_order().filter_map(|(_, t)| t.set_model()).collect();
    for c in &engine {
        let Some(id) = c["id"].as_str() else { continue };
        if routed.contains(&id) {
            continue;
        }
        let parent = c["parent"].as_str();
        let base = parent.unwrap_or(id);
        let named = cfg.models.iter().any(|(n, _)| n == id);
        let spec = if named { cfg.model(id) } else { cfg.model(base) };
        if !spec.listed || !cfg.model(base).listed {
            continue;
        }
        let mut card = json!({ "id": id, "object": "model", "created": gw.started_unix, "owned_by": "radiance" });
        if let Some(p) = parent {
            card["parent"] = json!(p);
        }
        if let Some(s) = c.get("state") {
            card["state"] = s.clone();
        }
        if !spec.display_name.is_empty() {
            card["name"] = json!(spec.display_name);
        }
        if !spec.description.is_empty() {
            card["description"] = json!(spec.description);
        }
        if let Some(len) = c.get("max_model_len").filter(|v| v.as_i64().is_some_and(|n| n > 0)).cloned().or_else(|| ctx(id)).or_else(|| ctx(base)) {
            card["context_length"] = len;
        }
        if spec.capabilities_in.is_empty() && spec.capabilities_out.is_empty() {
            if let Some(caps) = c.get("capabilities").filter(|v| v.is_object()) {
                card["capabilities"] = caps.clone();
            }
        } else {
            capabilities(&mut card, &spec.capabilities_in, &spec.capabilities_out);
        }
        reasoning(&mut card, &cfg.model(base).reasoning_efforts);
        out.push(card);
    }
    for (id, t) in routes.in_order() {
        if let Some(card) = route_card(gw, &known, l.cards.is_some(), id, t, &ctx) {
            out.push(card);
        }
    }
    out
}

/// `live`: `known` is the engine's own list (not gateway.yaml's, before it answered), so a route's
/// `set.model` must be in it too.
fn route_card(gw: &Gateway, known: &[String], live: bool, id: &str, t: &Target, ctx: &dyn Fn(&str) -> Option<Value>) -> Option<Value> {
    let cfg = gw.cfg();
    let spec = cfg.model(&t.model);
    let served = |m: &str| known.iter().any(|k| k == m);
    // The engine lists an adapter id (BASE:ADAPTER) only while its base is loaded, so a cold base
    // stands for its adapters: the route stays listed across parks and before the first load.
    let reachable = |m: &str| served(m) || m.split_once(':').is_some_and(|(base, _)| served(base));
    if !t.listed || !spec.listed || !served(&t.model) || (live && t.set_model().is_some_and(|m| !reachable(m))) {
        return None;
    }
    let mut card = json!({ "id": id, "object": "model", "created": gw.started_unix, "owned_by": "radiance", "parent": t.model });
    if !t.name.is_empty() {
        card["name"] = json!(t.name);
    }
    if !t.description.is_empty() {
        card["description"] = json!(t.description);
    }
    if let Some(len) = ctx(&t.model) {
        card["context_length"] = len;
    }
    if t.decision_only {
        capabilities(&mut card, &spec.capabilities_in, &["decision".into()]);
        card["supported_endpoints"] = json!(["/v1/decide"]);
    } else {
        capabilities(&mut card, &spec.capabilities_in, &spec.capabilities_out);
        reasoning(&mut card, &spec.reasoning_efforts);
    }
    Some(card)
}

/// The listed IDs in order: the engine's models, then the routes (what /v1/models lists).
pub fn listed_ids(gw: &Gateway) -> Vec<String> {
    cards(gw).iter().filter_map(|c| c["id"].as_str().map(String::from)).collect()
}
