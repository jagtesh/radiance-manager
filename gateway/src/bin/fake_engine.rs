//! radman-fake-engine: a stand-in for the upstream engine in the gateway's integration tests (no
//! GPU). Started as the engine is, `radman-fake-engine --config FILE`; FILE is JSON here:
//!
//!   {"port": N, "models": [{"id": "textgen", "max_model_len": 8192, "parent": "...", "state": "resident"}],
//!    "start_ms": 0, "fail_start": "", "api_key": ""}
//!
//! It serves /health, /v1/models, /admin/fleet, an echo of every other request (what it received,
//! with the Host, X-Forwarded-For and whether it carried the engine key), the multipart echo of an
//! image edit, a streamed chat completion (`stream`, `fake_chunks`, `fake_delay_ms`), and
//! /fake/state, /fake/crash. Operator routes answer {"reached": ...}, so a test sees one get
//! through.

use bytes::Bytes;
use http_body_util::{combinators::UnsyncBoxBody, BodyExt, Full};
use hyper::body::{Body, Frame, Incoming};
use hyper::{Request, Response};
use radman_gateway::engine::Gone;
use radman_gateway::routing::{multipart_boundary, multipart_parts};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::os::fd::AsRawFd;
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

type RB = UnsyncBoxBody<Bytes, Infallible>;

struct St {
    conf: Value,
    args: Vec<String>,
    cancelled: AtomicI64,
    requests: AtomicI64,
    in_flight: AtomicI64,
    hups: AtomicI64,
    last: Mutex<Value>,
    /// The fleet admin calls received (`unload NAME`, `park NAME`).
    admin: Mutex<Vec<String>>,
}

fn full(v: Value) -> Response<RB> {
    let mut r = Response::new(Full::new(Bytes::from(v.to_string())).boxed_unsync());
    r.headers_mut().insert("content-type", "application/json".parse().unwrap());
    r
}

fn status(mut r: Response<RB>, s: u16) -> Response<RB> {
    *r.status_mut() = hyper::StatusCode::from_u16(s).unwrap();
    r
}

/// FNV-1a, to compare bytes received with bytes sent.
fn sum(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ *x as u64).wrapping_mul(0x100000001b3))
}

/// A stream that counts itself cancelled when dropped before its end.
struct Sse {
    st: Arc<St>,
    left: i64,
    delay: Duration,
    sleep: Option<Pin<Box<tokio::time::Sleep>>>,
    done: bool,
}

impl Drop for Sse {
    fn drop(&mut self) {
        if !self.done {
            self.st.cancelled.fetch_add(1, Ordering::SeqCst);
        }
        self.st.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Body for Sse {
    type Data = Bytes;
    type Error = Infallible;
    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        use std::future::Future;
        if self.done {
            return Poll::Ready(None);
        }
        if self.sleep.is_none() {
            let d = self.delay;
            self.sleep = Some(Box::pin(tokio::time::sleep(d)));
        }
        match self.sleep.as_mut().unwrap().as_mut().poll(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(()) => self.sleep = None,
        }
        if self.left == 0 {
            self.done = true;
            return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n")))));
        }
        self.left -= 1;
        let chunk = json!({"object": "chat.completion.chunk", "choices": [{"delta": {"content": format!("t{} ", self.left)}}]});
        Poll::Ready(Some(Ok(Frame::data(Bytes::from(format!("data: {chunk}\n\n"))))))
    }
}

async fn handle(st: Arc<St>, req: Request<Incoming>, gone: Arc<Gone>) -> Response<RB> {
    let path = req.uri().path().to_string();
    let h = |k: &str| req.headers().get(k).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let (ct, xff, host, auth) = (h("content-type"), h("x-forwarded-for"), h("host"), h("authorization"));
    let key = st.conf["api_key"].as_str().unwrap_or("").to_string();
    let keyed = !key.is_empty() && auth == format!("Bearer {key}");
    let body = req.into_body().collect().await.map(|b| b.to_bytes()).unwrap_or_default();
    match path.as_str() {
        "/health" => full(json!({"status": "ok"})),
        "/v1/models" => {
            let data: Vec<Value> = st.conf["models"].as_array().cloned().unwrap_or_default().into_iter().map(|m| {
                let mut c = json!({"id": m["id"], "object": "model", "owned_by": "radiance", "root": "/models/x.rad",
                                   "state": m.get("state").cloned().unwrap_or(json!("cold"))});
                for k in ["max_model_len", "parent", "capabilities"] {
                    if let Some(v) = m.get(k) {
                        c[k] = v.clone();
                    }
                }
                c
            }).collect();
            full(json!({"object": "list", "data": data}))
        }
        "/admin/fleet" => {
            // The fleet's guard: a local operator (loopback Host) or the key.
            if !keyed && !(host.starts_with("127.0.0.1") || host.starts_with("localhost")) {
                return status(full(json!({"error": {"message": "the fleet's admin routes answer the local operator only"}})), 403);
            }
            let models: Vec<Value> = st.conf["models"].as_array().cloned().unwrap_or_default().into_iter()
                .map(|m| json!({"id": m["id"], "state": m.get("state").cloned().unwrap_or(json!("cold")), "in_flight": 0}))
                .collect();
            full(json!({"version": "fake", "models": models}))
        }
        "/fake/state" => full(json!({
            "pid": std::process::id(),
            "exe": std::env::current_exe().unwrap(),
            "args": st.args,
            "radiance_home": std::env::var("RADIANCE_HOME").ok(),
            "cancelled": st.cancelled.load(Ordering::SeqCst),
            "requests": st.requests.load(Ordering::SeqCst),
            "in_flight": st.in_flight.load(Ordering::SeqCst),
            "hups": st.hups.load(Ordering::SeqCst),
            "last": *st.last.lock().unwrap(),
            "admin": *st.admin.lock().unwrap(),
        })),
        "/fake/crash" => std::process::exit(3),
        // The fleet's model actions (upstream core/fleet/fleet.cpp): the local operator only.
        p if p.starts_with("/admin/models/") && p.matches('/').count() == 4 => {
            if !keyed && !(host.starts_with("127.0.0.1") || host.starts_with("localhost")) {
                return status(full(json!({"error": {"message": "the fleet's admin routes answer the local operator only"}})), 403);
            }
            let rest = &p["/admin/models/".len()..];
            let (name, action) = rest.split_once('/').unwrap();
            let name = name.replace("%3A", ":");
            let known = st.conf["models"].as_array().into_iter().flatten().any(|m| m["id"] == name.as_str());
            if !known {
                return status(full(json!({"error": {"message": format!("no model '{name}' is configured")}})), 404);
            }
            if name == "pinned" {
                return status(full(json!({"error": {"message": format!("model '{name}' is pinned; unpin it first")}})), 409);
            }
            st.admin.lock().unwrap().push(format!("{action} {name}"));
            full(json!({"id": name, "state": if action == "park" { "parked" } else { "cold" }}))
        }
        p if p.starts_with("/admin") || ["/diagnostics", "/reset_prefix_cache", "/sessions"].iter().any(|x| p.starts_with(x)) || p.contains("load_lora_adapter") => {
            full(json!({"reached": p}))
        }
        "/v1/images/generations" | "/v1/images/edits" if serde_json::from_slice::<Value>(&body).ok().is_some_and(|v| v["fake_mcp_image"] == true) => {
            st.requests.fetch_add(1, Ordering::SeqCst);
            let request: Value = serde_json::from_slice(&body).unwrap();
            *st.last.lock().unwrap() = request.clone();
            full(json!({"seed": 42, "request": request, "data": [{"b64_json": "iVBORw0KGgpmaXh0dXJl", "seed": 42}]}))
        }
        _ if multipart_boundary(&ct).is_some() => {
            st.requests.fetch_add(1, Ordering::SeqCst);
            let bnd = multipart_boundary(&ct).unwrap();
            let (parts, _) = multipart_parts(&body, &bnd).unwrap_or_default();
            let mut fields = serde_json::Map::new();
            let mut files = Vec::new();
            for p in parts {
                let data = &body[p.content.clone()];
                match p.filename {
                    Some(f) => files.push(json!({"name": p.name, "filename": f, "bytes": data.len(), "sum": sum(data).to_string()})),
                    None => {
                        fields.insert(p.name, json!(String::from_utf8_lossy(data)));
                    }
                }
            }
            *st.last.lock().unwrap() = Value::Object(fields.clone());
            full(json!({"path": path, "fields": fields, "files": files, "bytes": body.len(), "host": host, "keyed": keyed}))
        }
        _ => {
            st.requests.fetch_add(1, Ordering::SeqCst);
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            *st.last.lock().unwrap() = v.clone();
            let delay = Duration::from_millis(v["fake_delay_ms"].as_u64().unwrap_or(0));
            if v["stream"].as_bool() == Some(true) {
                st.in_flight.fetch_add(1, Ordering::SeqCst);
                let sse = Sse { st: st.clone(), left: v["fake_chunks"].as_i64().unwrap_or(5),
                                delay: if delay.is_zero() { Duration::from_millis(20) } else { delay }, sleep: None, done: false };
                let mut r = Response::new(sse.boxed_unsync());
                r.headers_mut().insert("content-type", "text/event-stream".parse().unwrap());
                return r;
            }
            // Counted cancelled when the wait ends early or the server drops this future (a
            // closed connection), whichever comes first.
            struct Pending(Arc<St>, bool);
            impl Drop for Pending {
                fn drop(&mut self) {
                    self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
                    if !self.1 {
                        self.0.cancelled.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }
            st.in_flight.fetch_add(1, Ordering::SeqCst);
            let mut p = Pending(st.clone(), false);
            p.1 = tokio::select! {
                _ = tokio::time::sleep(delay) => true,
                _ = gone.wait() => false,
            };
            drop(p);
            full(json!({"path": path, "received": v, "xff": xff, "host": host, "keyed": keyed}))
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let conf_path = args.iter().position(|a| a == "--config").and_then(|i| args.get(i + 1)).cloned().unwrap_or_default();
    let conf: Value = std::fs::read(&conf_path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| {
        eprintln!("E fake engine: cannot read --config {conf_path}");
        std::process::exit(2)
    });
    let port = conf["port"].as_u64().unwrap_or(0) as u16;
    println!("I fake engine: pid {}, port {port}", std::process::id());
    if let Some(why) = conf["fail_start"].as_str().filter(|s| !s.is_empty()) {
        eprintln!("E {why}");
        std::process::exit(1);
    }
    std::thread::sleep(Duration::from_millis(conf["start_ms"].as_u64().unwrap_or(0)));
    let st = Arc::new(St {
        conf,
        args: args.clone(),
        cancelled: 0.into(),
        requests: 0.into(),
        in_flight: 0.into(),
        hups: 0.into(),
        last: Mutex::new(Value::Null),
        admin: Mutex::new(Vec::new()),
    });
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    rt.block_on(async move {
        let listener = match tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("E fake engine: cannot bind 127.0.0.1:{port}: {e}");
                std::process::exit(1)
            }
        };
        let s = st.clone();
        tokio::spawn(async move {
            let mut hup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()).unwrap();
            while hup.recv().await.is_some() {
                s.hups.fetch_add(1, Ordering::SeqCst);
                println!("I fake engine: SIGHUP, configuration re-read");
            }
        });
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        loop {
            let (stream, _) = tokio::select! {
                r = listener.accept() => match r { Ok(x) => x, Err(_) => continue },
                _ = term.recv() => {
                    println!("I fake engine: SIGTERM, exiting");
                    std::process::exit(0);
                }
            };
            let gone = Arc::new(Gone::default());
            let watch = radman_gateway::server::watch_hangup(stream.as_raw_fd(), gone.clone());
            let st = st.clone();
            tokio::spawn(async move {
                let _w = watch;
                let svc = hyper::service::service_fn(move |req| {
                    let (st, gone) = (st.clone(), gone.clone());
                    async move { Ok::<_, Infallible>(handle(st, req, gone).await) }
                });
                let _ = hyper::server::conn::http1::Builder::new().serve_connection(hyper_util::rt::TokioIo::new(stream), svc).await;
            });
        }
    });
}
