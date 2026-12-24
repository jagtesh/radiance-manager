//! MCP tools and durable media jobs. A library of radman-gateway, never a daemon or router.
//! The host supplies its current model catalog and its normal inference dispatch.
mod attachments;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::future::Future;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, Semaphore};

const EDIT_DESCRIPTION: &str = "Edit supplied images (image required)";
const GENERATE_DESCRIPTION: &str = "Generate an image, optionally guided by reference images in image";

pub const PROTOCOL: &str = "2025-11-25";
pub const SUPPORTED_PROTOCOLS: &[&str] = &[PROTOCOL, "2025-06-18", "2025-03-26"];
pub const IMAGE_LIMIT: usize = 100 * 1024 * 1024;
/* A gateway response carries a picture as base64: a third more than the picture, plus its JSON. */
pub const RESPONSE_LIMIT: usize = 160 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct Model {
    pub id: String,
    pub description: String,
    pub generate: bool,
    pub edit: bool,
    pub reference_layout: bool,
    /// Its model has a high-quality model that `quality: "high"` selects (the gateway's
    /// `high-quality`).
    pub high_quality: bool,
}

/// Radium's tool arguments the new engine does not serve: refused by name, never in the schema.
const UNSERVED: &[&str] = &["variations", "branch_at_percent", "stages"];

pub struct Catalog {
    pub models: Vec<Model>,
    pub default_image: String,
    pub default_edit: String,
}

impl Catalog {
    fn ids(&self, edit: bool) -> Vec<&str> {
        self.models
            .iter()
            .filter(|m| if edit { m.edit } else { m.generate })
            .map(|m| m.id.as_str())
            .collect()
    }
    pub fn tools(&self) -> Value {
        let edit_ids = self.ids(true);
        let ref_edit_ids: Vec<&str> = self
            .models
            .iter()
            .filter(|m| m.edit && m.reference_layout)
            .map(|m| m.id.as_str())
            .collect();
        let ref_edit_list = ref_edit_ids.join(", ");
        let edit_list = if edit_ids.is_empty() {
            "none".to_string()
        } else {
            edit_ids.join(", ")
        };
        let mut tools = vec![];
        for edit in [false, true] {
            let ids = if edit {
                edit_ids.clone()
            } else {
                self.models
                    .iter()
                    .filter(|m| m.generate || m.edit)
                    .map(|m| m.id.as_str())
                    .collect()
            };
            if ids.is_empty() {
                continue;
            }
            let default = if edit {
                &self.default_edit
            } else {
                &self.default_image
            };
            let has_default = ids.contains(&default.as_str());
            let model_desc = if edit {
                if !ref_edit_ids.is_empty() {
                    let default_note = if has_default {
                        format!(" (default: {default})")
                    } else {
                        String::new()
                    };
                    let omit_note = if has_default {
                        format!("; omit model for the general edit default ({default})")
                    } else {
                        String::new()
                    };
                    format!(
                        "Choose one of these exact served edit-capable IDs{default_note}. For Krea 2 edits use {ref_edit_list} (never text-only krea2/krea2-default) and omit lora_profile{omit_note}. Aliases and parameter presets resolve in the gateway."
                    )
                } else if has_default {
                    format!(
                        "Choose one of these exact served IDs (default: {default}). Aliases and parameter presets resolve in the gateway."
                    )
                } else {
                    "Choose one of these exact served IDs. Aliases and parameter presets resolve in the gateway.".to_string()
                }
            } else {
                let text_only_warning =
                    if !self.default_image.is_empty() && !edit_ids.contains(&self.default_image.as_str()) {
                        format!(
                            " Do not pass text-only models such as {} when image is supplied.",
                            self.default_image
                        )
                    } else {
                        String::new()
                    };
                let ref_edit_hint = if !ref_edit_ids.is_empty() {
                    format!(" For Krea 2 with reference images use {ref_edit_list} and omit lora_profile.")
                } else {
                    String::new()
                };
                format!(
                    "Exact served ID. If image is omitted, default is {}; if image is supplied, default is {} and model must be an edit-capable ID ({edit_list}).{text_only_warning}{ref_edit_hint}",
                    self.default_image, self.default_edit
                )
            };
            let mut model = json!({"type":"string", "enum":ids, "description":model_desc});
            let mut required = vec!["prompt"];
            if has_default {
                if edit {
                    model["default"] = json!(default);
                }
            } else {
                required.push("model");
            }
            let lora_profile_desc = if !ref_edit_ids.is_empty() {
                format!(
                    "Optional named LoRA stack supported by the selected model; omit for its configured default. On {ref_edit_list}, omit lora_profile so its identity-edit LoRA stays active."
                )
            } else {
                "Optional named LoRA stack supported by the selected model; omit for its configured default.".to_string()
            };
            let mut properties = json!({
                "prompt":{"type":"string","minLength":1,"description":if edit {"Describe the changes and what should be preserved."} else {"Describe the new image. If image references are supplied, explain their intended roles (for example subject identity, style or composition) and what may change."}},
                "model":model,
                "seed":{"type":"integer","minimum":0,"maximum":9007199254740991u64,"description":"Omit for a random seed; the result reports the seed."},
                "steps":{"type":"integer","minimum":1,"description":"Omit to use the selected model's configured sampler count."},
                "resolution":{"type":"string","pattern":"^[1-9][0-9]*x[1-9][0-9]*$","description":"WIDTHxHEIGHT. Omit to use the model default; the engine validates supported sizes."},
                "lora_profile":{"type":"string","minLength":1,"description":lora_profile_desc},
                "request_id":{"type":"string","minLength":1,"maxLength":128,"description":"Optional retry key. Reuse only with exactly the same arguments; an existing job is recovered, never resubmitted."}
            });
            {
                let source = json!({"oneOf":[
                    {"type":"string","minLength":1,"description":"Returned image reference, HTTP(S) URL, or data:image/png|jpeg|webp;base64,..."},
                    {"type":"object","properties":{"base64":{"type":"string","minLength":1},"mime_type":{"type":"string","enum":["image/png","image/jpeg","image/webp"]}},"required":["base64","mime_type"],"additionalProperties":false}
                ]});
                properties["image"] = json!({"oneOf":[source.clone(),{"type":"array","minItems":1,"items":source}],
                    "description":"Use the exact attach_ reference shown beside a chat image directly, without upload_image. Image source, or ordered list of sources (order is preserved; forms may be mixed). Examples: \"https://example.org/photo.png\", \"data:image/png;base64,<BASE64_BYTES>\", {\"base64\":\"<BASE64_BYTES>\",\"mime_type\":\"image/png\"}, or a returned image reference copied exactly. Replace <BASE64_BYTES> with actual base64, not a filename. Call directly; no upload required for URLs or inline images. URLs are fetched by the server (no credentials forwarded). For files on the caller's machine use upload_image + binary PUT; filesystem paths are not accepted. PNG/JPEG/WebP, max 100 MiB each. Prefer URLs/references over putting large base64 in context. The engine validates image count."});
                if edit {
                    required.push("image");
                }
            }
            // Only where it does something: the IDs whose model has a high-quality worker.
            let hq: Vec<&str> = self
                .models
                .iter()
                .filter(|m| m.high_quality && ids.contains(&m.id.as_str()))
                .map(|m| m.id.as_str())
                .collect();
            if !hq.is_empty() {
                let which = if hq.len() == ids.len() {
                    "every model here".to_string()
                } else {
                    hq.join(", ")
                };
                properties["quality"] = json!({"type":"string","enum":["standard","high"],"default":"standard",
                    "description":format!("high: serve the request from the model's high-quality container (8-bit weights, closer to the unquantised model), with the same model ID, LoRA profile and preset settings. Slower to start (a separate, larger worker loads on first use) and needs more GPU memory, so it may displace other models. Applies to {which}; ignored by other models.")});
            }
            let descriptions: Vec<_> = self
                .models
                .iter()
                .filter(|m| ids.contains(&m.id.as_str()))
                .map(|m| format!("{}: {}", m.id, m.description))
                .collect();
            let krea_guidance = if !ref_edit_ids.is_empty() {
                format!(
                    "Krea 2 with image input: always use {ref_edit_list} (never krea2-default, plain krea2, or krea2-* generation presets) and omit lora_profile so the identity-edit LoRA stays active; with generate_image references allow freer composition, while with edit_image edits retain the reference layout. In two-image Krea calls put scene first and person second."
                )
            } else {
                "Krea V2: generation references allow freer composition; edits retain the reference layout. In two-image Krea calls put scene first and person second.".to_string()
            };
            let image_model_guidance = if edit {
                if edit_ids.contains(&self.default_edit.as_str()) {
                    format!("Omit model for the configured edit default ({}).", self.default_edit)
                } else {
                    "Choose one of the edit-capable model IDs advertised here.".to_string()
                }
            } else {
                let text_only_note =
                    if !self.default_image.is_empty() && !edit_ids.contains(&self.default_image.as_str()) {
                        format!(" such as {}", self.default_image)
                    } else {
                        String::new()
                    };
                format!(
                    "With image supplied, use an edit-capable model ({edit_list}) or omit model for {}; text-only models{text_only_note} are rejected when image is supplied.",
                    self.default_edit
                )
            };
            tools.push(json!({"name":if edit {"edit_image"} else {"generate_image"},
                "description":format!("{}. Call directly; no information/discovery call is needed. {}. Returns images and seeds, or a generation_id to recover with get_generation. Omit optional settings to keep model defaults. Supply image directly as a URL, data URL, {{base64,mime_type}}, returned reference, or mixed ordered list; see image examples. For generate_image omit image for text-only generation; supply it for reference-guided generation. For edit_image image is required. {krea_guidance} {image_model_guidance}",
                    if edit {EDIT_DESCRIPTION} else {GENERATE_DESCRIPTION}, descriptions.join("; ")),
                "inputSchema":{"type":"object","properties":properties,"required":required,"additionalProperties":false},
                "annotations":{"readOnlyHint":false,"destructiveHint":false,"openWorldHint":true}}));
        }
        tools.push(json!({"name":"upload_image","description":"Create an EMPTY upload ticket only. This cannot access chat attachments. If you have an image URL or reference, pass it straight to edit_image or generate_image. Only call this tool if you can separately PUT the original file using a file-transfer tool. Use the image field returned by that PUT.",
            "inputSchema":{"type":"object","properties":{},"additionalProperties":false},
            "annotations":{"readOnlyHint":false,"destructiveHint":false,"openWorldHint":false}}));
        tools.push(json!({"name":"get_generation","description":"Recover an existing generation after a pending result or disconnected call. Does not start a generation. Use the generation_id returned earlier.",
            "inputSchema":{"type":"object","properties":{"generation_id":{"type":"string"}},"required":["generation_id"],"additionalProperties":false},
            "annotations":{"readOnlyHint":true,"openWorldHint":false}}));
        json!({"tools":tools})
    }

    fn prepare(&self, edit: bool, args: &Value) -> Result<Value, String> {
        let a = args.as_object().ok_or("arguments must be an object")?;
        let generating = !edit;
        let edit = edit || a.contains_key("image");
        let allowed = [
            "prompt",
            "model",
            "seed",
            "steps",
            "resolution",
            "lora_profile",
            "quality",
            "request_id",
            "image",
        ];
        for k in a.keys() {
            if UNSERVED.contains(&k.as_str()) {
                return Err(format!("{k} is not served: the new engine (upstream Radiance) has no shared-denoising variations or staged sampling. Omit {k}."));
            }
            if !allowed.contains(&k.as_str()) {
                return Err(format!("Unknown argument: {k}"));
            }
        }
        let prompt = a
            .get("prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("prompt must be a nonempty string")?;
        let default = if edit {
            &self.default_edit
        } else {
            &self.default_image
        };
        let model = match a.get("model") {
            None => default.as_str(),
            Some(v) => v.as_str().ok_or("model must be a string")?,
        };
        let choices = self.ids(edit);
        if !choices.contains(&model) {
            if edit && self.models.iter().any(|m| m.id == model && m.generate && !m.edit) {
                let family = model.split('-').next().unwrap_or(model);
                let hint = (!family.is_empty())
                    .then(|| {
                        self.models
                            .iter()
                            .find(|m| {
                                m.edit
                                    && m.reference_layout
                                    && m.id.split('-').next() == Some(family)
                            })
                            .map(|m| m.id.as_str())
                    })
                    .flatten();
                return Err(if let Some(hint) = hint {
                    format!(
                        "Model '{model}' is text-to-image only and cannot be used with image input. Use '{hint}' (omit lora_profile) for edits/reference-guided generation in that family, or omit model for the default edit model '{default}'. Valid image-input models: {}",
                        choices.join(", ")
                    )
                } else {
                    format!(
                        "Model '{model}' is text-to-image only and cannot be used with image input. Omit model for the default edit model '{default}', or choose one of: {}",
                        choices.join(", ")
                    )
                });
            }
            if !edit && self.models.iter().any(|m| m.id == model && m.edit && !m.generate) {
                return Err(format!(
                    "Model '{model}' requires image input (supply image, or omit model for '{default}'). Valid text-to-image models: {}",
                    choices.join(", ")
                ));
            }
            return Err(format!(
                "Unavailable model '{model}'. Valid model values: {}",
                choices.join(", ")
            ));
        }
        let mut body = json!({"model":model,"prompt":prompt,"response_format":"b64_json"});
        if let Some(seed) = a.get("seed") {
            if seed.as_u64().is_none_or(|n| n > 9007199254740991) {
                return Err("seed must be an integer from 0 to 9007199254740991".into());
            }
            body["seed"] = seed.clone();
        }
        if let Some(steps) = a.get("steps") {
            if steps.as_u64().is_none_or(|n| n == 0) {
                return Err("steps must be a positive integer".into());
            }
            body["steps"] = steps.clone();
        }
        if let Some(res) = a.get("resolution") {
            let (w, h) = res
                .as_str()
                .and_then(|r| r.split_once('x'))
                .ok_or("resolution must be WIDTHxHEIGHT")?;
            let w: u32 = w.parse().map_err(|_| "invalid width")?;
            let h: u32 = h.parse().map_err(|_| "invalid height")?;
            if w == 0 || h == 0 {
                return Err("dimensions must be positive".into());
            }
            body["size"] = json!(format!("{w}x{h}"));
        }
        if let Some(profile) = a.get("lora_profile") {
            if profile.as_str().is_none_or(|s| s.is_empty()) {
                return Err("lora_profile must be a nonempty string".into());
            }
            body["lora_profile"] = profile.clone();
        }
        // quality "high" goes to the host as Inference::high_quality, never as the OpenAI field:
        // `_high_quality` is the job record's note of it (part of the retry key's arguments) and
        // is taken out before dispatch, as `_references` is. A model without a high-quality
        // worker is served as standard.
        match a.get("quality").map(|q| q.as_str()) {
            None | Some(Some("standard")) => {}
            Some(Some("high")) => {
                if self.models.iter().any(|m| m.id == model && m.high_quality) {
                    body["_high_quality"] = json!(true);
                }
            }
            _ => return Err("quality must be \"standard\" or \"high\"".into()),
        }
        if edit {
            let image = a.get("image").ok_or("image is required")?;
            let refs = if image.is_string() || image.is_object() {
                vec![image.clone()]
            } else {
                image
                    .as_array()
                    .cloned()
                    .ok_or("image must be a source string, {base64,mime_type} object, or a nonempty ordered list")?
            };
            if refs.is_empty() {
                return Err("image list must not be empty".into());
            }
            let refs: Vec<String> = refs
                .iter().enumerate()
                .map(|(i, value)| normalize_source(value).map_err(|e| format!("image[{}]: {e}. Use an HTTP(S) URL, data:image/png;base64,<actual base64>, {{base64,mime_type}}, or a returned image reference; upload caller-local files with upload_image + PUT", i + 1)))
                .collect::<Result<_, _>>()?;
            body["_references"] = json!(refs);
            if self
                .models
                .iter()
                .any(|m| m.id == model && m.reference_layout)
            {
                body["reference_position"] = json!(if generating { "beside" } else { "aligned" });
            }
        }
        Ok(body)
    }
}

pub fn rpc_result(id: &Value, result: Value) -> Value {
    json!({"jsonrpc":"2.0","id":id,"result":result})
}
pub fn rpc_error(id: &Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}
pub fn tool_result(v: Value, error: bool) -> Value {
    json!({"content":[{"type":"text","text":v.to_string()}],"structuredContent":v,"isError":error})
}
pub fn tool_error(message: impl AsRef<str>) -> Value {
    tool_result(json!({"error":message.as_ref()}), true)
}

/// No sessions or unsolicited messages. Each request uses the host's current catalog.
pub fn initialize(params: &Value) -> Value {
    let requested = params["protocolVersion"].as_str().unwrap_or(PROTOCOL);
    let version = if SUPPORTED_PROTOCOLS.contains(&requested) {
        requested
    } else {
        PROTOCOL
    };
    json!({"protocolVersion":version,"capabilities":{"tools":{"listChanged":false}},
        "serverInfo":{"name":"radiance","version":env!("CARGO_PKG_VERSION")},
        "instructions":"Call generate_image or edit_image directly using the model choices in their schemas. No information call is required. Omit optional settings for configured defaults. Whenever image is supplied (edit_image, or generate_image with reference images), use an edit-capable model from edit_image's schema—for Krea 2 always use krea2-edit (never krea2-default, plain krea2, or krea2-* generation presets) and omit lora_profile—or omit model to use the default edit model. Pass HTTP(S) URLs, base64 data URLs, {base64,mime_type} objects or returned references directly to generate_image (optional image) or edit_image (required image), including mixed ordered lists. Use upload_image and binary PUT for files on the caller machine; no filesystem paths. A pending or interrupted call is recovered with get_generation, never by starting another job. Report returned seeds and show returned image links."})
}

#[derive(Clone)]
pub struct Settings {
    pub store: PathBuf,
    pub public_url: String,
    pub wait: Duration,
    pub max_request_bytes: usize,
}

pub struct BackendResponse {
    pub status: u16,
    pub retry_after: Option<String>,
    pub body: Vec<u8>,
}
pub struct Inference {
    pub path: &'static str,
    pub body: Value,
    /// quality "high": the host sends the request to its model's high-quality worker. Not a body
    /// field, so the host's HTTP clients cannot ask for it.
    pub high_quality: bool,
}

struct Ticket {
    expires: Instant,
    result: Option<String>,
}
struct Job {
    record: Mutex<Record>,
    done: Notify,
}
#[derive(Clone, Serialize, Deserialize)]
struct Record {
    generation_id: String,
    /// The canonical submitted arguments, including the served alias/preset ID and image order.
    request: Value,
    request_id: Option<String>,
    status: String,
    result: Value,
}

pub struct Service {
    attachments: Arc<attachments::Attachments>,
    jobs: Mutex<HashMap<String, Arc<Job>>>,
    tickets: tokio::sync::Mutex<HashMap<String, Ticket>>,
    admission: Arc<Semaphore>,
    upload_slots: Arc<Semaphore>,
    /// Serializes key lookup + durable record creation. Never held during inference/waiting.
    submissions: tokio::sync::Mutex<()>,
}
impl Service {
    pub fn new(max_jobs: usize) -> Self {
        Self {
            attachments: Arc::default(),
            jobs: Mutex::new(HashMap::new()),
            tickets: tokio::sync::Mutex::new(HashMap::new()),
            admission: Arc::new(Semaphore::new(max_jobs)),
            upload_slots: Arc::new(Semaphore::new(2)),
            submissions: tokio::sync::Mutex::new(()),
        }
    }

    pub async fn call<F, Fut>(
        self: &Arc<Self>,
        name: &str,
        args: Value,
        catalog: Catalog,
        settings: Settings,
        dispatch: F,
    ) -> Value
    where
        F: FnOnce(Inference) -> Fut + Send + 'static,
        Fut: Future<Output = BackendResponse> + Send + 'static,
    {
        match name {
            "upload_image" => {
                if !args.as_object().is_some_and(|a| a.is_empty()) { return tool_error("upload_image takes no arguments"); }
                let mut tickets = self.tickets.lock().await;
                tickets.retain(|_, t| t.expires > Instant::now());
                if tickets.len() >= 128 { return tool_error("Too many upload tickets; reuse one or wait for expiry"); }
                let token = match random_id() { Ok(t) => t, Err(e) => return tool_error(e) };
                tickets.insert(token.clone(), Ticket { expires: Instant::now()+Duration::from_secs(600), result: None });
                tool_result(json!({"status":"awaiting_upload","upload_url":format!("{}/mcp/uploads/{token}",settings.public_url.trim_end_matches('/')),
                    "method":"PUT","expires_in_seconds":600,"max_bytes":IMAGE_LIMIT,
                    "instructions":"No image received yet. PUT the original PNG, JPEG or WebP bytes to upload_url without Authorization. Resolve relative URLs against the MCP server origin. Wait for success and use the returned image field. Without a file-transfer tool, use the original accessible image URL or ask for one. Do not create another ticket."}),false)
            }
            "get_generation" => {
                if args.as_object().is_none_or(|a| a.len()!=1) { return tool_error("get_generation takes only generation_id"); }
                let Some(id) = args["generation_id"].as_str().filter(|s| valid_id(s)) else { return tool_error("Invalid generation_id"); };
                match self.load_job(&settings.store,id).await {
                    Ok(j) => self.wait_result(j,&settings).await,
                    Err(e) => tool_error(e),
                }
            }
            "generate_image" | "edit_image" => {
                let edit = name == "edit_image" || args.get("image").is_some();
                let request = match catalog.prepare(name == "edit_image",&args) { Ok(v)=>v, Err(e)=>return tool_error(e) };
                let key = match args.get("request_id") {
                    None => None,
                    Some(v) => match v.as_str().filter(|s| !s.is_empty() && s.len()<=128) { Some(s)=>Some(s.to_owned()),None=>return tool_error("request_id must contain 1–128 bytes") }
                };
                let submit = self.submissions.lock().await;
                if let Some(k) = &key {
                    match find_key(&settings.store,k).await {
                        Ok(Some(id)) => {
                            let job = match self.load_job(&settings.store,&id).await { Ok(j)=>j,Err(e)=>return tool_error(e) };
                            if job.record.lock().unwrap().request != request { return tool_error("request_id already belongs to different arguments"); }
                            drop(submit);
                            return self.wait_result(job,&settings).await;
                        }
                        Ok(None)=>{}, Err(e)=>return tool_error(e),
                    }
                }
                // Keep original arguments for retries. Resolve tickets before saving a job
                // so a premature edit cannot permanently consume the caller's request_id.
                let mut body = request.clone();
                if let Err(e) = self.resolve_uploads(&settings, &mut body).await {
                    return tool_error(e);
                }
                let permit = match self.admission.clone().try_acquire_owned() { Ok(p)=>p,Err(_)=>return tool_result(json!({"error":"MCP active job limit reached; no job was submitted","retry_after":1}),true) };
                let id = match random_id() { Ok(id)=>id,Err(e)=>return tool_error(e) };
                let record = Record { generation_id:id.clone(), request,request_id:key,status:"pending".into(),result:Value::Null };
                if let Err(e) = save_record(&settings.store,&record).await { return tool_error(e); }
                let job = Arc::new(Job { record:Mutex::new(record),done:Notify::new() });
                self.jobs.lock().unwrap().insert(id,job.clone());
                drop(submit);
                let (job2, settings2, service) = (job.clone(),settings.clone(),self.clone());
                tokio::spawn(async move {
                    let _permit = permit;
                    let result = async {
                        if let Some(refs) = body.as_object_mut().unwrap().remove("_references") {
                            let mut images = vec![];
                            let mut encoded_bytes = body.to_string().len();
                            for r in refs.as_array().unwrap() {
                                let reference = r.as_str().unwrap();
                                let data = read_source(&settings2.store,reference).await?;
                                let mime = image_mime(&data)?;
                                encoded_bytes += data.len().div_ceil(3) * 4 + 128;
                                if encoded_bytes > settings2.max_request_bytes { return Err("Combined edit references exceed the gateway's max-body-mib".into()); }
                                images.push(json!({"image_url":format!("data:{mime};base64,{}",STANDARD.encode(data))}));
                            }
                            body["images"] = json!(images);
                        }
                        let high_quality = body.as_object_mut().unwrap().remove("_high_quality").is_some();
                        let response = dispatch(Inference { path:if edit {"/v1/images/edits"} else {"/v1/images/generations"},body,high_quality }).await;
                        if !(200..300).contains(&response.status) {
                            let detail: Value = serde_json::from_slice(&response.body).unwrap_or_else(|_|json!({"message":String::from_utf8_lossy(&response.body).chars().take(2048).collect::<String>()}));
                            return Ok(("failed",json!({"error":detail,"http_status":response.status,"retry_after":response.retry_after})));
                        }
                        let response: Value = serde_json::from_slice(&response.body).map_err(|e|format!("Invalid image response: {e}"))?;
                        let items = response["data"].as_array().filter(|a| !a.is_empty()).ok_or("Image response has no images")?;
                        let mut images = vec![];
                        for item in items {
                            let data = STANDARD.decode(item["b64_json"].as_str().ok_or("Image response has no b64_json")?).map_err(|e|e.to_string())?;
                            let mime = image_mime(&data)?;
                            let ext = match mime {"image/png"=>"png","image/jpeg"=>"jpg",_=>"webp"};
                            let reference = format!("{}.{ext}",random_id()?);
                            write_media(&settings2.store,&reference,&data).await?;
                            let mut meta = item.as_object().cloned().ok_or("Invalid image metadata")?;
                            meta.remove("b64_json");
                            meta.insert("image".into(),json!(reference));
                            meta.insert("url".into(),json!(format!("{}/mcp/media/{reference}",settings2.public_url.trim_end_matches('/'))));
                            images.push(Value::Object(meta));
                        }
                        let mut meta = response.as_object().cloned().unwrap();
                        meta.remove("data");
                        meta.insert("images".into(),json!(images));
                        Ok::<_,String>(("completed",Value::Object(meta)))
                    }.await;
                    let mut record = job2.record.lock().unwrap().clone();
                    match result { Ok((status,result))=>{record.status=status.into();record.result=result;},Err(e)=>{record.status="failed".into();record.result=json!({"error":e});} }
                    let persisted = match save_record(&settings2.store,&record).await {
                        Err(e) => {record.result["persistence_error"]=json!(e);false},
                        Ok(()) => true,
                    };
                    *job2.record.lock().unwrap()=record.clone();
                    if persisted {service.jobs.lock().unwrap().remove(&record.generation_id);}
                    job2.done.notify_waiters();
                });
                self.wait_result(job,&settings).await
            }
            _ => tool_error(format!("Unknown tool '{name}'. Available tools: generate_image, edit_image, upload_image, get_generation")),
        }
    }

    async fn load_job(&self, store: &Path, id: &str) -> Result<Arc<Job>, String> {
        if let Some(j) = self.jobs.lock().unwrap().get(id).cloned() {
            return Ok(j);
        }
        let data = tokio::fs::read(store.join("jobs").join(format!("{id}.json")))
            .await
            .map_err(|_| "Unknown generation_id")?;
        let mut record: Record = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        if record.status == "pending" {
            record.status = "submission_unknown".into();
            record.result = json!({"error":"Manager stopped before this job's outcome was saved. It will not be resubmitted automatically."});
        }
        Ok(Arc::new(Job {
            record: Mutex::new(record),
            done: Notify::new(),
        }))
    }
    async fn wait_result(&self, job: Arc<Job>, settings: &Settings) -> Value {
        let done = job.done.notified();
        tokio::pin!(done);
        done.as_mut().enable();
        let pending = job.record.lock().unwrap().status == "pending";
        if pending {
            let _ = tokio::time::timeout(settings.wait, done).await;
        }
        let r = job.record.lock().unwrap().clone();
        let mut result = tool_result(
            json!({"generation_id":r.generation_id,"model":r.request["model"],"status":r.status,"result":r.result}),
            r.status == "failed" || r.status == "submission_unknown",
        );
        // Inline previews use the same durable bytes as edit references and download links.
        let mut budget = 16 * 1024 * 1024;
        if let Some(images) = r.result["images"].as_array() {
            for image in images {
                if let Some(reference) = image["image"].as_str() {
                    if let Ok(data) = read_media(&settings.store, reference).await {
                        if data.len() > budget {
                            continue;
                        }
                        budget -= data.len();
                        if let Ok(mime) = image_mime(&data) {
                            result["content"].as_array_mut().unwrap().push(json!({"type":"image","mimeType":mime,"data":STANDARD.encode(data)}));
                        }
                    }
                }
            }
        }
        result
    }

    async fn resolve_uploads(&self, settings: &Settings, body: &mut Value) -> Result<(), String> {
        let Some(refs) = body.get_mut("_references").and_then(Value::as_array_mut) else {
            return Ok(());
        };
        let origin = settings.public_url.trim_end_matches('/');
        let mut remaining = settings.max_request_bytes;
        for (i, source) in refs.iter_mut().enumerate() {
            let url = source.as_str().unwrap();
            if attachments::valid_attachment(url) {
                let data = self.attachments.resolve(url).ok_or_else(|| format!(
                    "image[{}]: Unknown or expired attachment. Copy the exact attach_ reference from the chat or reattach the image.", i + 1
                ))?;
                remaining = remaining.checked_sub(data.len())
                    .ok_or("Combined chat attachments exceed the gateway max-body-mib")?;
                *source = Value::String(data);
                continue;
            }
            let path = url.strip_prefix(origin).unwrap_or(url);
            let Some(token) = path.strip_prefix("/mcp/uploads/") else {
                continue;
            };
            let tickets = self.tickets.lock().await;
            let ticket = tickets
                .get(token)
                .filter(|t| t.expires > Instant::now())
                .ok_or_else(|| format!("image[{}]: Unknown or expired upload ticket. Use the image reference from the PUT response or upload again.", i + 1))?;
            let reference = ticket.result.as_ref().ok_or_else(|| format!(
                "image[{}]: Empty upload ticket. No job submitted. PUT the file to this ticket first, then use the returned image field. If you cannot transfer files, use the original accessible image URL or ask for one. Do not retry an empty ticket or create more tickets.", i + 1
            ))?;
            *source = Value::String(reference.clone());
        }
        Ok(())
    }

    /// Authenticate a ticket before reading its body and bound concurrent binary transfers.
    pub async fn upload_permit(
        &self,
        token: &str,
    ) -> Result<tokio::sync::OwnedSemaphorePermit, String> {
        if self
            .tickets
            .lock()
            .await
            .get(token)
            .is_none_or(|t| t.expires <= Instant::now())
        {
            return Err("Unknown or expired upload ticket".into());
        }
        self.upload_slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| "Upload transfer slots busy; retry this ticket".into())
    }

    /// Ticket URLs are bearer capabilities. A retry must upload the same bytes.
    pub async fn upload(
        &self,
        settings: &Settings,
        token: &str,
        data: &[u8],
    ) -> Result<Value, String> {
        if !valid_id(token) {
            return Err("Invalid upload ticket".into());
        }
        let mime = image_mime(data)?;
        let mut tickets = self.tickets.lock().await;
        let ticket = tickets
            .get_mut(token)
            .filter(|t| t.expires > Instant::now())
            .ok_or("Unknown or expired upload ticket")?;
        if let Some(reference) = &ticket.result {
            if read_media(&settings.store, reference).await? != data {
                return Err("Upload retry contains different bytes; request a new ticket".into());
            }
            return Ok(json!({"image":reference,"bytes":data.len()}));
        }
        let ext = match mime {
            "image/png" => "png",
            "image/jpeg" => "jpg",
            _ => "webp",
        };
        let reference = format!("{}.{ext}", random_id()?);
        write_media(&settings.store, &reference, data).await?;
        ticket.result = Some(reference.clone());
        Ok(json!({"image":reference,"bytes":data.len()}))
    }
}

pub fn valid_id(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
pub fn valid_ref(s: &str) -> bool {
    s.rsplit_once('.')
        .is_some_and(|(id, ext)| valid_id(id) && ["png", "jpg", "webp"].contains(&ext))
}
fn random_id() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .map_err(|e| e.to_string())?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
pub fn image_mime(data: &[u8]) -> Result<&'static str, String> {
    if data.is_empty() || data.len() > IMAGE_LIMIT {
        return Err("Image must contain 1–100 MiB".into());
    }
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Ok("image/png")
    } else if data.starts_with(b"\xff\xd8\xff") {
        Ok("image/jpeg")
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        Ok("image/webp")
    } else {
        Err("Only PNG, JPEG and WebP images are supported".into())
    }
}
// A single source field avoids a separate selector and ambiguous mutually exclusive arguments.
fn checked_inline(mime: &str, encoded: &str) -> Result<Vec<u8>, String> {
    if !["image/png", "image/jpeg", "image/webp"].contains(&mime) {
        return Err("Inline image MIME type must be image/png, image/jpeg or image/webp".into());
    }
    if encoded.len() > IMAGE_LIMIT.div_ceil(3) * 4 {
        return Err("Inline image exceeds 100 MiB".into());
    }
    let data = STANDARD
        .decode(encoded)
        .map_err(|_| "Invalid image base64")?;
    if image_mime(&data)? != mime {
        return Err("Image bytes do not match the declared MIME type".into());
    }
    Ok(data)
}
fn source_url(s: &str) -> Result<reqwest::Url, String> {
    let url = reqwest::Url::parse(s).map_err(|_| "Invalid image URL")?;
    if !["http", "https"].contains(&url.scheme())
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err("Image URL must be HTTP(S), without embedded credentials".into());
    }
    Ok(url)
}
fn normalize_source(value: &Value) -> Result<String, String> {
    let source = if let Some(s) = value.as_str() {
        s.to_owned()
    } else if let Some(o) = value.as_object() {
        if o.len() != 2 || !o.contains_key("base64") || !o.contains_key("mime_type") {
            return Err("Inline image object requires exactly base64 and mime_type".into());
        }
        let mime = o["mime_type"]
            .as_str()
            .ok_or("mime_type must be a string")?;
        let b64 = o["base64"].as_str().ok_or("base64 must be a string")?;
        checked_inline(mime, b64)?;
        format!("data:{mime};base64,{b64}")
    } else {
        return Err(
            "Image source must be a reference, HTTP(S) URL, data URL or {base64,mime_type} object"
                .into(),
        );
    };
    if attachments::valid_attachment(&source) || valid_ref(&source) || source.strip_prefix("/mcp/uploads/").is_some_and(valid_id) {
        return Ok(source);
    }
    if let Some(inline) = source.strip_prefix("data:") {
        let (mime, b64) = inline
            .split_once(";base64,")
            .ok_or("Use data:<mime_type>;base64,<data>")?;
        checked_inline(mime, b64)?;
    } else {
        source_url(&source)?;
    }
    Ok(source)
}
async fn read_source(store: &Path, source: &str) -> Result<Vec<u8>, String> {
    if valid_ref(source) {
        return read_media(store, source).await;
    }
    if let Some(inline) = source.strip_prefix("data:") {
        let (mime, b64) = inline
            .split_once(";base64,")
            .ok_or("Invalid image data URL")?;
        return checked_inline(mime, b64);
    }
    // Direct requests only: do not inherit proxy credentials or send gateway authorization.
    // Redirect targets get the same scheme/credential validation as the original URL.
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(30))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|_| "Cannot create image HTTP client")?;
    let mut url = source_url(source)?;
    for redirects in 0..=3 {
        let mut response = client
            .get(url.clone())
            .send()
            .await
            .map_err(|_| "Image URL request failed or timed out")?;
        if response.status().is_redirection() {
            if redirects == 3 {
                return Err("Image URL has too many redirects".into());
            }
            let target = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or("Image redirect has no valid Location")?;
            let next = url.join(target).map_err(|_| "Invalid image redirect")?;
            url = source_url(next.as_str())?;
            continue;
        }
        if !response.status().is_success() {
            return Err(format!(
                "Image URL returned HTTP {}",
                response.status().as_u16()
            ));
        }
        if response
            .content_length()
            .is_some_and(|n| n > IMAGE_LIMIT as u64)
        {
            return Err("Image URL exceeds 100 MiB".into());
        }
        let mut data = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "Cannot read image URL body")?
        {
            if data.len() + chunk.len() > IMAGE_LIMIT {
                return Err("Image URL exceeds 100 MiB".into());
            }
            data.extend_from_slice(&chunk);
        }
        image_mime(&data)?;
        return Ok(data);
    }
    unreachable!()
}
async fn find_key(store: &Path, key: &str) -> Result<Option<String>, String> {
    let mut files = match tokio::fs::read_dir(store.join("jobs")).await {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    while let Some(entry) = files.next_entry().await.map_err(|e| e.to_string())? {
        if entry.path().extension().is_none_or(|x| x != "json") {
            continue;
        }
        let data = tokio::fs::read(entry.path())
            .await
            .map_err(|e| e.to_string())?;
        let record: Record =
            serde_json::from_slice(&data).map_err(|e| format!("Cannot read durable job: {e}"))?;
        if record.request_id.as_deref() == Some(key) {
            return Ok(Some(record.generation_id));
        }
    }
    Ok(None)
}

pub async fn read_media(store: &Path, reference: &str) -> Result<Vec<u8>, String> {
    if !valid_ref(reference) {
        return Err("Invalid image reference; use a returned image reference".into());
    }
    let path = store.join("media").join(reference);
    let meta = tokio::fs::symlink_metadata(&path)
        .await
        .map_err(|_| "Unknown image reference")?;
    if !meta.is_file() || meta.len() > IMAGE_LIMIT as u64 {
        return Err("Invalid image file".into());
    }
    tokio::fs::read(path).await.map_err(|e| e.to_string())
}
async fn write_media(store: &Path, reference: &str, data: &[u8]) -> Result<(), String> {
    if !valid_ref(reference) {
        return Err("Invalid image reference".into());
    }
    atomic_write(&store.join("media").join(reference), data).await
}
async fn save_record(store: &Path, record: &Record) -> Result<(), String> {
    if !valid_id(&record.generation_id) {
        return Err("Invalid job id".into());
    }
    let data = serde_json::to_vec(record).map_err(|e| e.to_string())?;
    atomic_write(
        &store
            .join("jobs")
            .join(format!("{}.json", record.generation_id)),
        &data,
    )
    .await
}
async fn atomic_write(path: &Path, data: &[u8]) -> Result<(), String> {
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
    // Private directories/files even when the host's umask is permissive. Run disk work on the
    // blocking pool, including fsync: a pending record must be durable before dispatch.
    let (path, data) = (path.to_owned(), data.to_vec());
    tokio::task::spawn_blocking(move || {
        use std::io::Write;
        let parent = path.parent().unwrap();
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700).create(parent)?;
        let tmp = path.with_extension(format!(
            "{}.tmp",
            random_id().map_err(std::io::Error::other)?
        ));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        let result = (|| {
            file.write_all(&data)?;
            file.sync_all()?;
            std::fs::rename(&tmp, &path)?;
            std::fs::File::open(parent)?.sync_all()
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(tmp);
        }
        result
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e: std::io::Error| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn catalog() -> Catalog {
        Catalog {
            models: vec![
                Model {
                    id: "image-native".into(),
                    description: "Native image model".into(),
                    generate: true,
                    edit: true,
                    reference_layout: false,
                    high_quality: false,
                },
                Model {
                    id: "image-style".into(),
                    description: "Style preset".into(),
                    generate: true,
                    edit: false,
                    reference_layout: false,
                    high_quality: false,
                },
            ],
            default_image: "image-native".into(),
            default_edit: "image-native".into(),
        }
    }
    struct Fixture {
        settings: Settings,
        service: Arc<Service>,
    }
    impl Fixture {
        fn new() -> Self {
            Self {
                settings: Settings {
                    store: std::env::temp_dir()
                        .join(format!("radman-mcp-test-{}", random_id().unwrap())),
                    public_url: "http://localhost:8000".into(),
                    wait: Duration::from_secs(2),
                    max_request_bytes: 64 * 1024 * 1024,
                },
                service: Arc::new(Service::new(2)),
            }
        }
        async fn call<F, Fut>(&self, name: &str, args: Value, f: F) -> Value
        where
            F: FnOnce(Inference) -> Fut + Send + 'static,
            Fut: Future<Output = BackendResponse> + Send + 'static,
        {
            self.service
                .call(name, args, catalog(), self.settings.clone(), f)
                .await
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.settings.store);
        }
    }
    fn image_response() -> BackendResponse {
        BackendResponse{status:200,retry_after:None,body:json!({"seed":42,"data":[{"b64_json":STANDARD.encode(b"\x89PNG\r\n\x1a\nfixture"),"seed":42}]}).to_string().into_bytes()}
    }
    async fn never(_: Inference) -> BackendResponse {
        panic!("must not submit inference")
    }
    fn state(v: &Value) -> &Value {
        &v["structuredContent"]
    }
    #[test]
    fn krea_generation_restages_and_edit_preserves_layout_while_qwen_is_unchanged() {
        let mut c = catalog();
        let args = json!({"prompt":"portrait","image":"https://example.org/person.png"});
        assert!(c
            .prepare(false, &args)
            .unwrap()
            .get("reference_position")
            .is_none());
        c.models[0].reference_layout = true;
        assert_eq!(
            c.prepare(false, &args).unwrap()["reference_position"],
            "beside"
        );
        assert_eq!(
            c.prepare(true, &args).unwrap()["reference_position"],
            "aligned"
        );
        assert!(c
            .prepare(false, &json!({"prompt":"no refs"}))
            .unwrap()
            .get("reference_position")
            .is_none());
    }
    /// quality is offered only where a model has a high-quality worker, and sent only there.
    #[test]
    fn quality_is_offered_and_sent_only_for_models_with_a_high_quality_worker() {
        let mut c = catalog();
        for tool in c.tools()["tools"].as_array().unwrap().iter().take(2) {
            assert!(tool["inputSchema"]["properties"].get("quality").is_none(), "{tool}");
        }
        c.models[1].high_quality = true;
        let tools = c.tools();
        let generate = &tools["tools"][0];
        let q = &generate["inputSchema"]["properties"]["quality"];
        assert_eq!(q["enum"], json!(["standard", "high"]));
        assert_eq!(q["default"], "standard");
        let text = q["description"].as_str().unwrap();
        assert!(text.contains("image-style") && !text.contains("image-native"), "{text}");
        assert!(text.contains("Slower to start") && text.contains("displace other models"), "{text}");
        // edit_image lists only image-native, which has none.
        assert!(tools["tools"][1]["inputSchema"]["properties"].get("quality").is_none());

        let high = c.prepare(false, &json!({"prompt":"p","model":"image-style","quality":"high","lora_profile":"aster"})).unwrap();
        // Never the OpenAI field: the record's private note, which dispatch turns into the flag.
        assert_eq!((high["_high_quality"].as_bool(), high["model"].as_str()), (Some(true), Some("image-style")));
        assert!(high.get("quality").is_none());
        assert_eq!(high["lora_profile"], "aster");
        let standard = c.prepare(false, &json!({"prompt":"p","model":"image-style","quality":"standard"})).unwrap();
        assert!(standard.get("quality").is_none() && standard.get("_high_quality").is_none());
        // A model without one serves the request as standard.
        let plain = c.prepare(false, &json!({"prompt":"p","model":"image-native","quality":"high"})).unwrap();
        assert!(plain.get("quality").is_none() && plain.get("_high_quality").is_none());
        for bad in [json!("hd"), json!(true), json!("")] {
            let e = c.prepare(false, &json!({"prompt":"p","model":"image-style","quality":bad})).unwrap_err();
            assert!(e.contains("standard") && e.contains("high"), "{e}");
        }
    }
    #[test]
    fn sources_are_unambiguous_and_guidance_is_in_both_tool_schemas() {
        let b64 = STANDARD.encode(b"\x89PNG\r\n\x1a\nfixture");
        let inline = format!("data:image/png;base64,{b64}");
        assert_eq!(
            normalize_source(&json!({"base64":b64,"mime_type":"image/png"})).unwrap(),
            inline
        );
        assert_eq!(normalize_source(&json!(inline)).unwrap(), inline);
        for bad in [
            json!("/tmp/image.png"),
            json!("file:///tmp/image.png"),
            json!("https://user:pass@example.org/image.png"),
            json!("data:image/png;base64,broken"),
            json!({"base64":b64,"mime_type":"image/jpeg"}),
            json!({"base64":b64}),
            json!({"base64":b64,"mime_type":"image/png","url":"https://example.org"}),
            json!("data:text/plain;base64,YQ=="),
            json!(""),
        ] {
            assert!(normalize_source(&bad).is_err(), "{bad}");
        }
        for tool in catalog().tools()["tools"]
            .as_array()
            .unwrap()
            .iter()
            .take(2)
        {
            let guidance = tool["inputSchema"]["properties"]["image"]["description"]
                .as_str()
                .unwrap();
            for example in [
                "https://example.org/photo.png",
                "data:image/png;base64,",
                "mime_type",
                "order is preserved",
                "caller's machine",
            ] {
                assert!(guidance.contains(example), "{guidance}");
            }
            assert_eq!(tool["annotations"]["openWorldHint"], true);
        }
    }
    /// quality "high" reaches the host as the dispatch flag, with no quality or private field in
    /// the body it forwards.
    #[tokio::test]
    async fn quality_high_reaches_the_host_as_a_flag_not_a_body_field() {
        let f = Fixture::new();
        for (quality, want) in [("high", true), ("standard", false)] {
            let mut c = catalog();
            c.models[1].high_quality = true;
            let args = json!({"prompt":"p","model":"image-style","quality":quality});
            let result = f.service.call("generate_image", args, c, f.settings.clone(), move |input| async move {
                assert_eq!(input.high_quality, want);
                assert!(input.body.get("quality").is_none() && input.body.get("_high_quality").is_none(), "{}", input.body);
                image_response()
            }).await;
            assert_eq!(result["isError"], false, "{result}");
        }
    }
    #[tokio::test]
    async fn generate_and_edit_accept_mixed_sources_and_retries_do_not_refetch() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/image", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = [0; 4096];
            let n = socket.read(&mut request).unwrap();
            assert!(!String::from_utf8_lossy(&request[..n])
                .to_lowercase()
                .contains("authorization:"));
            let bytes = b"\x89PNG\r\n\x1a\nremote";
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                bytes.len()
            )
            .unwrap();
            socket.write_all(bytes).unwrap();
        });
        let f = Fixture::new();
        let b64 = STANDARD.encode(b"\x89PNG\r\n\x1a\ninline");
        let args = json!({"prompt":"use references","image":[url,{"base64":b64,"mime_type":"image/png"}],"request_id":"mixed"});
        let result = f
            .call("generate_image", args.clone(), |input| async move {
                assert_eq!(input.path, "/v1/images/edits");
                let images = input.body["images"].as_array().unwrap();
                assert_eq!(images.len(), 2);
                for (image, suffix) in images.iter().zip(["remote", "inline"]) {
                    let data = STANDARD
                        .decode(
                            image["image_url"]
                                .as_str()
                                .unwrap()
                                .split_once(',')
                                .unwrap()
                                .1,
                        )
                        .unwrap();
                    assert!(data.ends_with(suffix.as_bytes()));
                }
                image_response()
            })
            .await;
        server.join().unwrap();
        assert_eq!(state(&result)["status"], "completed");
        // The one-shot HTTP server is gone. A retry must recover the existing job, not fetch again.
        let retry = f.call("generate_image", args, never).await;
        assert_eq!(
            state(&retry)["generation_id"],
            state(&result)["generation_id"]
        );
        let edit = f
            .call(
                "edit_image",
                json!({"prompt":"change","image":format!("data:image/png;base64,{b64}")}),
                |input| async move {
                    assert_eq!(input.path, "/v1/images/edits");
                    image_response()
                },
            )
            .await;
        assert_eq!(state(&edit)["status"], "completed");
    }
    #[tokio::test]
    async fn remote_fetch_follows_redirects_and_validates_image_bytes() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/first", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            for response in [b"HTTP/1.1 302 Found\r\nLocation: /second\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".as_slice(),
                b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nnot an image".as_slice()] {
                let (mut s,_) = listener.accept().unwrap(); let mut request=[0;4096]; s.read(&mut request).unwrap(); s.write_all(response).unwrap();
            }
        });
        assert!(read_source(Path::new("/unused"), &url)
            .await
            .unwrap_err()
            .contains("Only PNG"));
        server.join().unwrap();
        assert!(checked_inline("image/png", &"A".repeat(IMAGE_LIMIT.div_ceil(3) * 4 + 1)).is_err());
    }
    #[tokio::test]
    async fn remote_fetch_enforces_size_before_and_during_download() {
        use std::io::{Read, Write};
        for known_size in [true, false] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/image", listener.local_addr().unwrap());
            let server = std::thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                let mut request = [0; 4096];
                socket.read(&mut request).unwrap();
                if known_size {
                    write!(
                        socket,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        IMAGE_LIMIT + 1
                    )
                    .unwrap();
                } else {
                    socket
                        .write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
                        .unwrap();
                    let chunk = vec![0u8; 1024 * 1024];
                    for _ in 0..=IMAGE_LIMIT / chunk.len() {
                        if socket.write_all(&chunk).is_err() {
                            break;
                        }
                    }
                }
            });
            assert!(read_source(Path::new("/unused"), &url)
                .await
                .unwrap_err()
                .contains("exceeds 100 MiB"));
            server.join().unwrap();
        }
    }
    #[test]
    fn schemas_and_validation_share_served_names() {
        let c = catalog();
        let schema = c.tools();
        assert_eq!(
            schema["tools"][0]["inputSchema"]["properties"]["model"]["enum"],
            json!(["image-native", "image-style"])
        );
        assert!(c
            .prepare(false, &json!({"prompt":"cat","model":"bad-name"}))
            .unwrap_err()
            .contains("image-native, image-style"));
        assert!(c
            .prepare(false, &json!({"prompt":"cat","blueprint":"legacy"}))
            .is_err());
        assert!(c
            .prepare(true, &json!({"prompt":"cat","image":"/etc/passwd"}))
            .is_err());
        assert!(!valid_ref(&format!("../{}.png", "a".repeat(64))));
        for bad in [
            json!({"prompt":"cat","seed":-1}),
            json!({"prompt":"cat","steps":0}),
            json!({"prompt":"cat","resolution":"100x0"}),
            json!({"prompt":"cat","lora_profile":null}),
        ] {
            assert!(c.prepare(false, &bad).is_err());
        }
        // Radium's variations and stages: not in either schema, refused by name, whatever the value.
        for tool in &schema["tools"].as_array().unwrap()[..2] {
            for k in ["variations", "branch_at_percent", "stages"] {
                assert!(tool["inputSchema"]["properties"].get(k).is_none(), "{k} in {}", tool["name"]);
                assert!(!tool["description"].as_str().unwrap().contains(k));
            }
        }
        for bad in [
            json!({"prompt":"cat","variations":1}),
            json!({"prompt":"cat","variations":3,"branch_at_percent":75}),
            json!({"prompt":"cat","branch_at_percent":75}),
            json!({"prompt":"cat","stages":[]}),
            json!({"prompt":"cat","stages":[{"scale":0.5,"steps":2}]}),
        ] {
            let e = c.prepare(false, &bad).unwrap_err();
            assert!(e.contains("is not served") && e.contains("Omit"), "{e}");
        }
        assert_eq!(
            initialize(&json!({"protocolVersion":"2025-06-18"}))["protocolVersion"],
            "2025-06-18"
        );
        assert_eq!(
            initialize(&json!({"protocolVersion":"unsupported"}))["protocolVersion"],
            PROTOCOL
        );
    }
    #[tokio::test]
    async fn direct_generate_persists_result_and_retry_does_not_resubmit() {
        let f = Fixture::new();
        let args = json!({"prompt":"cat","model":"image-style","seed":0,"resolution":"512x768","steps":4,"request_id":"one"});
        let result = f
            .call("generate_image", args.clone(), |input| async move {
                assert_eq!(input.path, "/v1/images/generations");
                assert_eq!(input.body["model"], "image-style");
                assert_eq!(input.body["seed"], 0);
                assert_eq!(input.body["size"], "512x768");
                assert_eq!(input.body["steps"], 4);
                assert!(input.body.get("variations").is_none() && input.body.get("stages").is_none());
                image_response()
            })
            .await;
        assert_eq!(state(&result)["status"], "completed");
        assert_eq!(result["content"][1]["type"], "image");
        let reference = state(&result)["result"]["images"][0]["image"]
            .as_str()
            .unwrap();
        assert_eq!(
            read_media(&f.settings.store, reference).await.unwrap(),
            b"\x89PNG\r\n\x1a\nfixture"
        );
        assert_eq!(f.call("generate_image", args.clone(), never).await, result);
        let mut changed = args.clone();
        changed["prompt"] = json!("dog");
        assert_eq!(
            f.call("generate_image", changed, never).await["isError"],
            true
        );
        let restarted = Arc::new(Service::new(2));
        let recovered = restarted
            .call("generate_image", args, catalog(), f.settings.clone(), never)
            .await;
        assert_eq!(state(&recovered)["status"], "completed");
    }
    #[tokio::test]
    async fn upload_urls_require_a_completed_unexpired_ticket() {
        let mut f = Fixture::new();
        f.settings.public_url.clear();
        let ticket = f.call("upload_image", json!({}), never).await;
        let url = state(&ticket)["upload_url"].as_str().unwrap();
        let token = url.strip_prefix("/mcp/uploads/").unwrap();
        let args = json!({"prompt":"combine","image":url,"request_id":"before-put"});
        let early = f.call("edit_image", args.clone(), never).await;
        assert!(state(&early).get("generation_id").is_none());
        assert!(state(&early)["error"].as_str().unwrap().contains("PUT"));
        let data = b"\x89PNG\r\n\x1a\nfixture";
        let uploaded = f.service.upload(&f.settings, token, data).await.unwrap();
        let done = f.call("edit_image", args.clone(), |_| async { image_response() }).await;
        assert_eq!(state(&done)["status"], "completed", "{done}");
        f.service.tickets.lock().await.get_mut(token).unwrap().expires = Instant::now();
        let replay = f.call("edit_image", args, never).await;
        assert_eq!(state(&replay)["generation_id"], state(&done)["generation_id"]);
        let expired = f.call("generate_image", json!({"prompt":"combine","image":url}), never).await;
        assert!(state(&expired)["error"].as_str().unwrap().contains("expired"));
        assert_eq!(read_media(&f.settings.store, uploaded["image"].as_str().unwrap()).await.unwrap(), data);
    }

    #[tokio::test]
    async fn upload_retry_and_edit_keep_reference_order_without_context_bytes() {
        let f = Fixture::new();
        let mut refs = vec![];
        for suffix in [b"first".as_slice(), b"second".as_slice()] {
            let ticket = f.call("upload_image", json!({}), never).await;
            let token = state(&ticket)["upload_url"]
                .as_str()
                .unwrap()
                .rsplit('/')
                .next()
                .unwrap();
            let mut data = b"\x89PNG\r\n\x1a\n".to_vec();
            data.extend(suffix);
            let uploaded = f.service.upload(&f.settings, token, &data).await.unwrap();
            assert_eq!(
                f.service.upload(&f.settings, token, &data).await.unwrap(),
                uploaded
            );
            let mut other = data.clone();
            other.push(0);
            assert!(f.service.upload(&f.settings, token, &other).await.is_err());
            refs.push(uploaded["image"].clone());
        }
        let result = f
            .call(
                "edit_image",
                json!({"prompt":"combine","image":refs}),
                |input| async move {
                    assert_eq!(input.path, "/v1/images/edits");
                    assert_eq!(input.body["images"].as_array().unwrap().len(), 2);
                    let first = input.body["images"][0]["image_url"].as_str().unwrap();
                    let second = input.body["images"][1]["image_url"].as_str().unwrap();
                    assert!(STANDARD
                        .decode(first.split_once(',').unwrap().1)
                        .unwrap()
                        .ends_with(b"first"));
                    assert!(STANDARD
                        .decode(second.split_once(',').unwrap().1)
                        .unwrap()
                        .ends_with(b"second"));
                    image_response()
                },
            )
            .await;
        assert_eq!(state(&result)["status"], "completed");
    }
    #[tokio::test]
    async fn pending_recovery_survives_dropped_call_and_restart_never_replays_unknown() {
        let mut f = Fixture::new();
        f.settings.wait = Duration::ZERO;
        let result = f
            .call(
                "generate_image",
                json!({"prompt":"cat","request_id":"pending"}),
                |_| async {
                    tokio::time::sleep(Duration::from_millis(80)).await;
                    image_response()
                },
            )
            .await;
        assert_eq!(state(&result)["status"], "pending");
        let id = state(&result)["generation_id"].clone();
        let restarted = Arc::new(Service::new(2));
        let unknown = restarted
            .call(
                "get_generation",
                json!({"generation_id":id}),
                catalog(),
                f.settings.clone(),
                never,
            )
            .await;
        assert_eq!(state(&unknown)["status"], "submission_unknown");
        assert_eq!(unknown["isError"], true);
        f.settings.wait = Duration::from_secs(2);
        let completed = f
            .call("get_generation", json!({"generation_id":id}), never)
            .await;
        assert_eq!(state(&completed)["status"], "completed");
    }
    #[tokio::test]
    async fn transfer_admission_and_combined_edit_limit_are_enforced() {
        let mut f = Fixture::new();
        let result = f.call("upload_image", json!({}), never).await;
        let token = state(&result)["upload_url"]
            .as_str()
            .unwrap()
            .rsplit('/')
            .next()
            .unwrap();
        let one = f.service.upload_permit(token).await.unwrap();
        let two = f.service.upload_permit(token).await.unwrap();
        assert!(f.service.upload_permit(token).await.is_err());
        assert!(f.service.upload_permit(&"0".repeat(64)).await.is_err());
        drop((one, two));
        let uploaded = f
            .service
            .upload(&f.settings, token, b"\x89PNG\r\n\x1a\ninput")
            .await
            .unwrap();
        f.settings.max_request_bytes = 1;
        let result = f
            .call(
                "edit_image",
                json!({"prompt":"change","image":uploaded["image"]}),
                never,
            )
            .await;
        assert_eq!(state(&result)["status"], "failed");
        assert!(state(&result)["result"]["error"]
            .as_str()
            .unwrap()
            .contains("max-body-mib"));
    }
    #[tokio::test]
    async fn concurrent_retry_shares_one_submission_and_admission_is_bounded() {
        let mut f = Fixture::new();
        f.settings.wait = Duration::ZERO;
        let args = json!({"prompt":"cat","request_id":"concurrent"});
        let (a, b) = tokio::join!(
            f.call("generate_image", args.clone(), |_| async {
                tokio::time::sleep(Duration::from_millis(100)).await;
                image_response()
            }),
            f.call("generate_image", args, never)
        );
        assert_eq!(state(&a)["generation_id"], state(&b)["generation_id"]);
        let other = f
            .call("generate_image", json!({"prompt":"other"}), |_| async {
                tokio::time::sleep(Duration::from_millis(100)).await;
                image_response()
            })
            .await;
        assert_eq!(state(&other)["status"], "pending");
        let refused = f
            .call("generate_image", json!({"prompt":"third"}), never)
            .await;
        assert_eq!(refused["isError"], true);
        assert_eq!(state(&refused)["retry_after"], 1);
        f.settings.wait = Duration::from_secs(2);
        f.call(
            "get_generation",
            json!({"generation_id":state(&a)["generation_id"]}),
            never,
        )
        .await;
        f.call(
            "get_generation",
            json!({"generation_id":state(&other)["generation_id"]}),
            never,
        )
        .await;
    }
    #[tokio::test]
    async fn native_errors_preserve_capacity_retry_after() {
        let f = Fixture::new();
        let r = f
            .call("generate_image", json!({"prompt":"cat"}), |_| async {
                BackendResponse {
                    status: 429,
                    retry_after: Some("5".into()),
                    body: json!({"error":{"message":"GPU busy"}})
                        .to_string()
                        .into_bytes(),
                }
            })
            .await;
        assert_eq!(r["isError"], true);
        assert_eq!(state(&r)["result"]["http_status"], 429);
        assert_eq!(state(&r)["result"]["retry_after"], "5");
    }
    #[test]
    fn krea2_edit_is_advertised_for_image_input_while_krea2_default_is_rejected() {
        let catalog = Catalog {
            models: vec![
                Model {
                    id: "krea2-default".into(),
                    description: "Krea 2 Turbo default (text-to-image only)".into(),
                    generate: true,
                    edit: false,
                    reference_layout: false,
                    high_quality: true,
                },
                Model {
                    id: "krea2-edit".into(),
                    description: "Krea 2 Identity Edit V2".into(),
                    generate: false,
                    edit: true,
                    reference_layout: true,
                    high_quality: true,
                },
                Model {
                    id: "qwen-image".into(),
                    description: "Qwen Image 2.1".into(),
                    generate: true,
                    edit: true,
                    reference_layout: false,
                    high_quality: false,
                },
            ],
            default_image: "krea2-default".into(),
            default_edit: "qwen-image".into(),
        };
        let tools = catalog.tools();
        let arr = tools["tools"].as_array().unwrap();
        let gen = &arr[0];
        let edit = &arr[1];
        assert_eq!(gen["name"], "generate_image");
        assert_eq!(edit["name"], "edit_image");

        let edit_enum = edit["inputSchema"]["properties"]["model"]["enum"]
            .as_array()
            .unwrap();
        assert_eq!(edit_enum, &vec![json!("krea2-edit"), json!("qwen-image")]);

        let gen_model_desc = gen["inputSchema"]["properties"]["model"]["description"]
            .as_str()
            .unwrap();
        assert!(gen_model_desc.contains("krea2-edit"), "{gen_model_desc}");
        assert!(gen_model_desc.contains("krea2-default"), "{gen_model_desc}");

        let gen_desc = gen["description"].as_str().unwrap();
        assert!(gen_desc.contains("krea2-edit"), "{gen_desc}");
        assert!(gen_desc.contains("krea2-default"), "{gen_desc}");
        for forbidden in ["variations", "branch_at_percent", "stages"] {
            assert!(!gen_desc.contains(forbidden), "{forbidden} in {gen_desc}");
            assert!(
                !edit["description"].as_str().unwrap().contains(forbidden),
                "{forbidden} in {}",
                edit["description"]
            );
        }

        let img = "https://example.org/person.png";
        let err_edit = catalog
            .prepare(true, &json!({"prompt": "p", "model": "krea2-default", "image": img}))
            .unwrap_err();
        assert!(
            err_edit.contains("text-to-image only") && err_edit.contains("krea2-edit"),
            "{err_edit}"
        );

        let err_gen_img = catalog
            .prepare(false, &json!({"prompt": "p", "model": "krea2-default", "image": img}))
            .unwrap_err();
        assert!(
            err_gen_img.contains("text-to-image only") && err_gen_img.contains("krea2-edit"),
            "{err_gen_img}"
        );

        let err_no_img = catalog
            .prepare(false, &json!({"prompt": "p", "model": "krea2-edit"}))
            .unwrap_err();
        assert!(err_no_img.contains("requires image input"), "{err_no_img}");

        let gen_ref = catalog
            .prepare(false, &json!({"prompt": "p", "model": "krea2-edit", "image": img}))
            .unwrap();
        assert_eq!(gen_ref["reference_position"], "beside");

        let edit_ref = catalog
            .prepare(true, &json!({"prompt": "p", "model": "krea2-edit", "image": img}))
            .unwrap();
        assert_eq!(edit_ref["reference_position"], "aligned");
    }
}
