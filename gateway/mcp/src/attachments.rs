//! Chat and MCP are independent requests. A random bearer reference identifies
//! the exact image, even when clients share an API key or run concurrent chats.
use super::{random_id, Service};
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const TTL: Duration = Duration::from_secs(600);
const MAX_BYTES: usize = 128 * 1024 * 1024;

struct Attachment {
    reference: String,
    url: String,
    expires: Instant,
}

#[derive(Default)]
pub(super) struct Attachments(Mutex<VecDeque<Attachment>>);

impl Attachments {
    fn register(self: &Arc<Self>, url: &str) -> Option<String> {
        if url.len() > MAX_BYTES
            || ![
                "data:image/png;base64,",
                "data:image/jpeg;base64,",
                "data:image/webp;base64,",
            ]
            .iter()
            .any(|prefix| url.starts_with(prefix))
        {
            return None;
        }
        let mut entries = self.0.lock().unwrap();
        let now = Instant::now();
        entries.retain(|e| e.expires > now);
        let start_timer = entries.is_empty();
        // Keep references stable when the client resends chat history.
        let mut entry = match entries.iter().position(|e| e.url == url) {
            Some(i) => entries.remove(i)?,
            None => Attachment {
                reference: format!("attach_{}", &random_id().ok()?[..32]),
                url: url.to_owned(),
                expires: now + TTL,
            },
        };
        entry.expires = now + TTL;
        let reference = entry.reference.clone();
        let mut bytes = entries.iter().map(|e| e.url.len()).sum::<usize>() + url.len();
        while bytes > MAX_BYTES || entries.len() >= 256 {
            bytes -= entries.pop_front()?.url.len();
        }
        entries.push_back(entry);
        if start_timer {
            let weak = Arc::downgrade(self);
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    let Some(cache) = weak.upgrade() else { break };
                    let mut entries = cache.0.lock().unwrap();
                    entries.retain(|e| e.expires > Instant::now());
                    if entries.is_empty() {
                        break;
                    }
                }
            });
        }
        Some(reference)
    }

    pub(super) fn resolve(&self, reference: &str) -> Option<String> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .find(|e| e.expires > Instant::now() && e.reference == reference)
            .map(|e| e.url.clone())
    }
}

pub(super) fn valid_attachment(s: &str) -> bool {
    s.strip_prefix("attach_")
        .is_some_and(|id| id.len() == 32 && id.bytes().all(|c| c.is_ascii_hexdigit()))
}

impl Service {
    pub fn annotate_chat(&self, body: &mut Map<String, Value>) -> usize {
        // Cherry Studio may namespace, camel-case and hash the function name.
        // Match our published tool description independently of that wire name.
        let available = body
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|tools| {
                tools.iter().any(|tool| {
                    let f = &tool["function"];
                    f["description"].as_str().is_some_and(|s| {
                        s.contains(super::EDIT_DESCRIPTION)
                            || s.contains(super::GENERATE_DESCRIPTION)
                    })
                })
            });
        if !available {
            return 0;
        }
        let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
            return 0;
        };
        let mut count = 0;
        for msg in messages {
            if msg["role"] != "user" {
                continue;
            }
            let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) else {
                continue;
            };
            let mut refs = Vec::new();
            for (index, part) in parts
                .iter()
                .filter(|p| p["type"] == "image_url")
                .enumerate()
            {
                let image = &part["image_url"];
                if let Some(reference) = image["url"]
                    .as_str()
                    .or_else(|| image.as_str())
                    .and_then(|url| self.attachments.register(url))
                {
                    refs.push(format!("Image {} = {}", index + 1, reference));
                }
            }
            if !refs.is_empty() {
                count += refs.len();
                let text = format!("Attached images are already available to Radman. For image tools copy the exact reference into the image argument. Skip upload_image. {}", refs.join("\n"));
                parts.push(json!({"type":"text","text":text}));
            }
        }
        count
    }
}
