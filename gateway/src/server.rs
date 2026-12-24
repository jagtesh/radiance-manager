//! The public endpoint: keys, the gateway's own routes, the route presets and LoRA profiles, the
//! hold while the engine starts, and the proxy, with client disconnects propagated to the engine.

use crate::engine::{self, Engine, Gone, Lease, Refusal, State};
use crate::gateway::Gateway;
use crate::images;
use crate::routing::{self, JsonRoute};
use bytes::Bytes;
use http_body_util::{combinators::UnsyncBoxBody, BodyExt, Full, Limited};
use hyper::body::{Body, Frame, Incoming};
use hyper::header::{HeaderMap, HeaderName, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::unix::AsyncFd;
use tokio::io::Interest;

pub type RespBody = UnsyncBoxBody<Bytes, std::io::Error>;
pub type Resp = Response<RespBody>;

pub(crate) fn full(b: impl Into<Bytes>) -> RespBody {
    Full::new(b.into()).map_err(|e: Infallible| match e {}).boxed_unsync()
}

pub(crate) fn json_resp(status: StatusCode, v: &Value) -> Resp {
    let mut r = Response::new(full(serde_json::to_vec(v).unwrap()));
    *r.status_mut() = status;
    r.headers_mut().insert("content-type", HeaderValue::from_static("application/json; charset=utf-8"));
    r
}

/// OpenAI's error envelope, which the clients (the MCP tools among them) read.
pub(crate) fn error(status: StatusCode, kind: &str, msg: &str) -> Resp {
    json_resp(status, &json!({ "error": { "message": msg, "type": kind, "code": status.as_u16() } }))
}

fn retry_after(mut r: Resp, s: u64) -> Resp {
    r.headers_mut().insert("retry-after", HeaderValue::from_str(&s.to_string()).unwrap());
    r
}

fn text(status: StatusCode, t: &str) -> Resp {
    let mut r = Response::new(full(t.to_string()));
    *r.status_mut() = status;
    r.headers_mut().insert("content-type", HeaderValue::from_static("text/plain; charset=utf-8"));
    r
}

/// The duplicate must not outlive the HTTP connection: an errored or cancelled connection could
/// otherwise leave a live TCP socket with nobody reading requests from it.
pub struct HangupWatch(tokio::task::JoinHandle<()>);
impl Drop for HangupWatch {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Watches a client socket for hang-up (EPOLLRDHUP) while its requests are held or proxied.
pub fn watch_hangup(raw: std::os::fd::RawFd, gone: Arc<Gone>) -> Option<HangupWatch> {
    let dup = unsafe { libc::fcntl(raw, libc::F_DUPFD_CLOEXEC, 0) };
    if dup < 0 {
        return None;
    }
    let fd = unsafe { OwnedFd::from_raw_fd(dup) };
    Some(HangupWatch(tokio::spawn(async move {
        // Safe: `fd` is our own duplicate, owned by the AsyncFd until it is dropped.
        let Ok(afd) = (unsafe { AsyncFd::register_with_interest(fd, Interest::READABLE) }) else { return };
        loop {
            let Ok(mut g) = afd.readable().await else { return };
            if g.ready().is_read_closed() {
                gone.set();
                return;
            }
            // Data (a pipelined request, a body still arriving): not a hang-up.
            g.clear_ready();
            if gone.is_set() {
                return;
            }
        }
    })))
}

pub async fn serve(gw: Arc<Gateway>, listener: tokio::net::TcpListener, https: Option<tokio::net::TcpListener>) {
    let sem = Arc::new(tokio::sync::Semaphore::new(gw.cfg().max_connections as usize));
    loop {
        let Ok(permit) = sem.clone().acquire_owned().await else { return };
        let (accepted, encrypted) = match &https {
            Some(tls) => tokio::select! {
                conn = listener.accept() => (conn, false),
                conn = tls.accept() => (conn, true),
            },
            None => (listener.accept().await, false),
        };
        let (stream, peer) = match accepted {
            Ok(x) => x,
            Err(e) => {
                gw.log(&format!("accept: {e}"));
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let gone = Arc::new(Gone::default());
        let watch = watch_hangup(stream.as_raw_fd(), gone.clone());
        let g = gw.clone();
        let header_timeout = Duration::from_secs(g.cfg().client_header_timeout_s);
        tokio::spawn(async move {
            let _watch = watch; // Also aborted if this connection task is cancelled or panics.
            if encrypted {
                let acceptor = {
                    let cfg = g.cfg();
                    let Some(tls) = &cfg.tls else { return };
                    tokio_rustls::TlsAcceptor::from(tls.server.clone())
                };
                match tokio::time::timeout(header_timeout, acceptor.accept(stream)).await {
                    Ok(Ok(s)) => serve_http(s, g, peer, gone, header_timeout).await,
                    Ok(Err(e)) => g.log(&format!("TLS handshake {peer}: {e}")),
                    Err(_) => return,
                }
            } else {
                serve_http(stream, g, peer, gone, header_timeout).await;
            }
            drop(permit);
        });
    }
}

async fn serve_http(
    stream: impl tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
    g: Arc<Gateway>, peer: SocketAddr, gone: Arc<Gone>, header_timeout: Duration,
) {
    let log = g.clone();
    let svc = hyper::service::service_fn(move |req| {
        let (g, gone) = (g.clone(), gone.clone());
        async move { Ok::<_, Infallible>(handle(g, req, peer, gone).await) }
    });
    let conn = hyper::server::conn::http1::Builder::new()
        .timer(hyper_util::rt::TokioTimer::new())
        .header_read_timeout(header_timeout)
        .keep_alive(true)
        .serve_connection(hyper_util::rt::TokioIo::new(stream), svc);
    if let Err(e) = conn.await {
        log.log(&format!("HTTP connection {peer} ended: {e}"));
    }
}

fn header<'a>(h: &'a HeaderMap, k: &str) -> Option<&'a str> {
    h.get(k).and_then(|v| v.to_str().ok())
}

pub(crate) fn loopback(peer: &SocketAddr) -> bool {
    match peer.ip() {
        std::net::IpAddr::V4(a) => a.is_loopback(),
        std::net::IpAddr::V6(a) => a.is_loopback() || a.to_ipv4_mapped().is_some_and(|x| x.is_loopback()),
    }
}

async fn handle(gw: Arc<Gateway>, req: Request<Incoming>, peer: SocketAddr, gone: Arc<Gone>) -> Resp {
    let path = req.uri().path().to_string();
    let method = req.method().clone();
    if path == "/mcp" || path.starts_with("/mcp/") {
        return crate::mcp::handle(gw, req, peer).await;
    }
    if method == Method::OPTIONS {
        let mut r = Response::new(full(""));
        *r.status_mut() = StatusCode::NO_CONTENT;
        let h = r.headers_mut();
        h.insert("access-control-allow-origin", HeaderValue::from_static("*"));
        h.insert("access-control-allow-methods", HeaderValue::from_static("GET, POST, PUT, DELETE, OPTIONS"));
        h.insert("access-control-allow-headers", HeaderValue::from_static("*"));
        return r;
    }
    if path == "/health" {
        return text(StatusCode::OK, "OK");
    }
    let cfg = gw.cfg();
    // Gateway control is loopback only, and from there needs no key (scripts on this host).
    if method == Method::POST && path.starts_with("/manager/") {
        if cfg.admin_loopback_only && !loopback(&peer) {
            return error(StatusCode::FORBIDDEN, "permission_error", "gateway control is loopback only");
        }
        return control(&gw, &path).await;
    }
    let keyed = routing::authorized(&cfg.api_keys, header(req.headers(), "authorization"), header(req.headers(), "x-api-key"));
    // Radium's unload routes, now the engine's fleet admin: operator routes, loopback only.
    if let Some(id) = unload_path(&path) {
        if !loopback(&peer) {
            if cfg.admin_loopback_only {
                return error(StatusCode::FORBIDDEN, "permission_error", "unloading models is loopback only (an operator route)");
            }
            if !keyed {
                return error(StatusCode::UNAUTHORIZED, "authentication_error", "a valid API key is required");
            }
        }
        return fleet_action(&gw, "unload", id.as_deref()).await;
    }
    if !keyed {
        let mut r = error(StatusCode::UNAUTHORIZED, "authentication_error", "a valid API key is required");
        r.headers_mut().insert("www-authenticate", HeaderValue::from_static("Bearer"));
        return r;
    }
    // Decided on the canonical path (decoded, slashes joined, dot segments resolved): what the
    // engine could read the path as, not how it was spelled.
    if routing::is_refused(&path) {
        return error(StatusCode::FORBIDDEN, "permission_error", "the engine's operator routes are not proxied");
    }
    if let Some(route) = crate::litellm::Route::resolve(&method, &path) {
        return route.handle(gw, req, peer).await;
    }
    match (method.clone(), path.as_str()) {
        (Method::GET, "/v1/models") => return models(&gw, None).await,
        (Method::GET, p) if p.starts_with("/v1/models/") => return models(&gw, Some(&p["/v1/models/".len()..])).await,
        (Method::GET, "/running") => return running(&gw).await,
        (Method::GET, "/manager/status") => return json_resp(StatusCode::OK, &status(&gw)),
        (Method::GET, "/metrics") => {
            let mut r = Response::new(full(crate::metrics::render(&gw).into_bytes()));
            r.headers_mut().insert("content-type", HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"));
            return r;
        }
        (Method::GET, "/logs") => return logs_tail(&gw, req.uri().query()),
        (Method::GET, p) if p == "/logs/stream" || p.starts_with("/logs/stream/") => {
            let src = p.strip_prefix("/logs/stream/").filter(|x| *x != "upstream" && *x != "proxy");
            return logs_stream(&gw, src.map(|s| s.to_string()));
        }
        _ => {}
    }
    if let Some((_, epath)) = routing::split_upstream(&path) {
        if decision_path(&epath) {
            return bad("send decision requests through /v1/decide");
        }
        if routing::is_refused(&epath) {
            return error(StatusCode::FORBIDDEN, "permission_error", "the engine's operator routes are not proxied");
        }
        let q = req.uri().query().map(|q| format!("?{q}")).unwrap_or_default();
        let (parts, body) = match read_body(&gw, req).await {
            Ok(x) => x,
            Err(r) => return r,
        };
        return proxy(gw, None, parts, format!("{epath}{q}"), body, peer, gone).await;
    }
    let (parts, body) = match read_body(&gw, req).await {
        Ok(x) => x,
        Err(r) => return r,
    };
    if method == Method::POST {
        return inference_body(gw, parts, body, peer, gone, false).await;
    }
    let pq = parts.uri.path_and_query().map(|x| x.as_str().to_string()).unwrap_or_else(|| "/".into());
    proxy(gw, None, parts, pq, body, peer, gone).await
}

async fn models(gw: &Arc<Gateway>, one: Option<&str>) -> Resp {
    if gw.engine.state() == State::Ready {
        crate::listing::refresh(gw).await;
    }
    let cards = crate::listing::cards(gw);
    match one {
        Some(id) => match cards.into_iter().find(|c| c["id"] == id) {
            Some(c) => json_resp(StatusCode::OK, &c),
            None => error(StatusCode::NOT_FOUND, "not_found_error", &format!("no such model: {id}")),
        },
        None => json_resp(StatusCode::OK, &json!({ "object": "list", "data": cards })),
    }
}

/// llama-swap's /running shape, for existing scripts: the engine's loaded models, from its
/// /admin/fleet (cold models left out).
async fn running(gw: &Arc<Gateway>) -> Resp {
    let mut out = Vec::new();
    if gw.engine.state() == State::Ready {
        let cfg = gw.cfg();
        let pid = gw.engine.inner.lock().unwrap().pid;
        let fleet = engine::get_json(gw, "/admin/fleet").await.unwrap_or(Value::Null);
        for m in fleet["models"].as_array().into_iter().flatten() {
            let state = match m["state"].as_str().unwrap_or("") {
                "cold" | "" => continue,
                "resident" => "ready",
                "loading" | "waiting" => "starting",
                "closing" => "stopping",
                other => other,
            };
            out.push(json!({ "model": m["id"], "state": state, "proxy": format!("http://{}:{}", cfg.engine_host, cfg.engine_port),
                             "ttl": 0, "pid": pid, "in_flight": m["in_flight"] }));
        }
    }
    json_resp(StatusCode::OK, &json!({ "running": out }))
}

fn status(gw: &Gateway) -> Value {
    let cfg = gw.cfg();
    json!({
        "gateway": {
            "pid": std::process::id(),
            "version": env!("CARGO_PKG_VERSION"),
            "config": cfg.path,
            "listen": cfg.listen.to_string(),
            "routes": cfg.routes.len(),
            "started_unix": gw.started_unix,
        },
        "engine": gw.engine.status(gw),
    })
}

pub(crate) fn query_param(q: Option<&str>, k: &str) -> Option<String> {
    q?.split('&').find_map(|kv| {
        let (a, b) = kv.split_once('=').unwrap_or((kv, ""));
        (a == k).then(|| b.to_string())
    })
}

fn logs_tail(gw: &Gateway, q: Option<&str>) -> Resp {
    let src = query_param(q, "source").or_else(|| query_param(q, "model"));
    let n = query_param(q, "lines").and_then(|v| v.parse().ok()).unwrap_or(200usize);
    let mut s = String::new();
    for l in gw.logs.tail(src.as_deref(), n) {
        s += &format!("[{}] {}\n", l.model, l.text);
    }
    text(StatusCode::OK, &s)
}

fn logs_stream(gw: &Gateway, src: Option<String>) -> Resp {
    let mut initial = String::new();
    for l in gw.logs.tail(src.as_deref(), 100) {
        initial += &format!("[{}] {}\n", l.model, l.text);
    }
    let rx = gw.logs.subscribe();
    let first = Some(Bytes::from(initial));
    let stream = futures_util::stream::unfold((rx, first, src), |(mut rx, first, src)| async move {
        if let Some(b) = first {
            return Some((Ok(Frame::data(b)), (rx, None, src)));
        }
        loop {
            match rx.recv().await {
                Ok(l) if src.as_deref().is_none_or(|x| x == &*l.model) => {
                    let b = Bytes::from(format!("[{}] {}\n", l.model, l.text));
                    return Some((Ok(Frame::data(b)), (rx, None, src)));
                }
                Ok(_) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => return None,
            }
        }
    });
    let mut r = Response::new(http_body_util::StreamBody::new(stream).boxed_unsync());
    r.headers_mut().insert("content-type", HeaderValue::from_static("text/plain; charset=utf-8"));
    r.headers_mut().insert("cache-control", HeaderValue::from_static("no-cache"));
    r
}

async fn control(gw: &Arc<Gateway>, path: &str) -> Resp {
    let supervised = gw.cfg().engine.supervise;
    let unsupervised = || error(StatusCode::CONFLICT, "conflict_error", "the engine is not supervised by this gateway ([engine] supervise = false)");
    match path {
        "/manager/reload" => match gw.reload().await {
            Ok(msg) => json_resp(StatusCode::OK, &json!({ "ok": true, "msg": msg })),
            Err(e) => error(StatusCode::UNPROCESSABLE_ENTITY, "invalid_request_error", &format!("reload refused: {e}")),
        },
        "/manager/restart" if supervised => {
            let g = gw.clone();
            tokio::spawn(async move { Engine::stop(&g, "POST /manager/restart", false).await });
            json_resp(StatusCode::ACCEPTED, &json!({ "ok": true, "msg": "engine restart started" }))
        }
        "/manager/stop" if supervised => {
            Engine::stop(gw, "POST /manager/stop", true).await;
            json_resp(StatusCode::OK, &json!({ "ok": true }))
        }
        "/manager/start" if supervised => {
            gw.engine.start();
            let timeout = Duration::from_secs(gw.cfg().engine.start_timeout_s);
            let mut rx = gw.engine.changed.subscribe();
            let ok = tokio::time::timeout(timeout, async {
                loop {
                    match gw.engine.state() {
                        State::Ready => return true,
                        State::Stopped if gw.engine.inner.lock().unwrap().held_down => return false,
                        _ => {}
                    }
                    if rx.changed().await.is_err() {
                        return false;
                    }
                }
            })
            .await
            .unwrap_or(false);
            if ok {
                json_resp(StatusCode::OK, &json!({ "ok": true }))
            } else {
                let why = gw.engine.inner.lock().unwrap().failure.as_ref().map(|f| f.0.clone()).unwrap_or_else(|| "not ready".into());
                error(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", &why)
            }
        }
        "/manager/restart" | "/manager/stop" | "/manager/start" => unsupervised(),
        "/manager/unload" => fleet_action(gw, "unload", None).await,
        p if p.starts_with("/manager/unload/") => fleet_action(gw, "unload", Some(&routing::percent_decode(&p["/manager/unload/".len()..]))).await,
        p if p.starts_with("/manager/park/") => fleet_action(gw, "park", Some(&routing::percent_decode(&p["/manager/park/".len()..]))).await,
        _ => error(StatusCode::NOT_FOUND, "not_found_error", "no such gateway route"),
    }
}

/// Radium's unload routes (any method, as radium took them): `/unload` and `/api/models/unload`
/// (every loaded model), `/api/models/unload/ID` (one). Some(None): all; Some(Some(ID)): one.
fn unload_path(path: &str) -> Option<Option<String>> {
    match path {
        "/unload" | "/api/models/unload" | "/api/models/unload/" => Some(None),
        p => p.strip_prefix("/api/models/unload/").filter(|id| !id.is_empty() && !id.contains('/')).map(|id| Some(routing::percent_decode(id))),
    }
}

/// A model name as one path segment.
fn segment(name: &str) -> String {
    name.bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect()
}

/// Unload or park through the engine's fleet admin (`POST /admin/models/NAME/unload|park`,
/// upstream docs/MULTIMODEL.md). `id`: a public ID (a route stands for its model) or an engine
/// model; None (unload only): every model the fleet has loaded or parked.
async fn fleet_action(gw: &Arc<Gateway>, action: &str, id: Option<&str>) -> Resp {
    if gw.engine.state() != State::Ready {
        return error(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", "the engine is not running");
    }
    let names: Vec<String> = match id {
        Some(id) => vec![gw.routes().target(&gw.cfg(), id).model],
        None => {
            let Some(fleet) = engine::get_json(gw, "/admin/fleet").await else {
                return error(StatusCode::BAD_GATEWAY, "bad_gateway", "the engine's /admin/fleet did not answer");
            };
            fleet["models"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|m| !matches!(m["state"].as_str().unwrap_or(""), "" | "cold" | "failed"))
                .filter_map(|m| m["id"].as_str().map(String::from))
                .collect()
        }
    };
    let (mut done, mut failed) = (Vec::new(), Vec::new());
    for n in names {
        let path = format!("/admin/models/{}/{action}", segment(&n));
        match engine::post(gw, &path, Duration::from_secs(300)).await {
            Some((st @ (200 | 202), b)) => {
                let v: Value = serde_json::from_slice(&b).unwrap_or(Value::Null);
                done.push(json!({ "model": n, "state": v["state"], "pending": st == 202 }));
            }
            Some((st, b)) => {
                let v: Value = serde_json::from_slice(&b).unwrap_or(Value::Null);
                let msg = v["error"]["message"].as_str().or(v["error"].as_str()).map(String::from).unwrap_or_else(|| String::from_utf8_lossy(&b).into_owned());
                failed.push((st, json!({ "model": n, "status": st, "error": msg })));
            }
            None => failed.push((502, json!({ "model": n, "status": 502, "error": "the engine did not answer" }))),
        }
    }
    gw.log(&format!("{action} {}: {} done, {} refused", id.unwrap_or("(all)"), done.len(), failed.len()));
    if id.is_some() {
        if let Some((st, f)) = failed.pop() {
            let status = StatusCode::from_u16(st).unwrap_or(StatusCode::BAD_GATEWAY);
            return error(status, "fleet_error", &format!("{action} {}: {}", f["model"].as_str().unwrap_or(""), f["error"].as_str().unwrap_or("")));
        }
    }
    let key = if action == "park" { "parked" } else { "stopped" };
    let names: Vec<Value> = done.iter().map(|d| d["model"].clone()).collect();
    json_resp(StatusCode::OK, &json!({ "msg": "ok", key: names, "results": done, "failed": failed.into_iter().map(|(_, f)| f).collect::<Vec<_>>() }))
}

pub(crate) async fn read_body(gw: &Gateway, req: Request<Incoming>) -> Result<(hyper::http::request::Parts, Bytes), Resp> {
    let max = gw.cfg().max_body_bytes();
    let (parts, body) = req.into_parts();
    match Limited::new(body, max).collect().await {
        Ok(b) => Ok((parts, b.to_bytes())),
        Err(e) => {
            if e.downcast_ref::<http_body_util::LengthLimitError>().is_some() {
                Err(error(StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error", &format!("the body is over {} MiB (max-body-mib)", max >> 20)))
            } else {
                Err(error(StatusCode::BAD_REQUEST, "invalid_request_error", &format!("reading the body: {e}")))
            }
        }
    }
}

fn bad(msg: &str) -> Resp {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

fn decision_path(path: &str) -> bool {
    matches!(path, "/v1/decide" | "/decide" | "/v1/decisions" | "/v1/systemone")
}

/// A POST: the route preset, radium's image fields (crate::images) and the LoRA profile applied
/// to its JSON body or multipart form, then the proxy. A body that is neither, or names no model,
/// goes as it is. `high`: the MCP tools' quality "high", a parameter of this in-process call,
/// never anything in the body.
pub(crate) async fn inference_body(
    gw: Arc<Gateway>, parts: hyper::http::request::Parts, body: Bytes, peer: SocketAddr, gone: Arc<Gone>, high: bool,
) -> Resp {
    let cfg = gw.cfg();
    let routes = gw.routes();
    let mut pq = parts.uri.path_and_query().map(|x| x.as_str().to_string()).unwrap_or_else(|| "/".into());
    let decision = decision_path(parts.uri.path());
    let image = routing::is_image_path(parts.uri.path());
    let ct = header(&parts.headers, "content-type").unwrap_or("").to_string();
    if let Some(bnd) = routing::multipart_boundary(&ct) {
        if decision { return bad("decision requests require JSON"); }
        let Some(id) = routing::multipart_field(&body, &bnd, "model") else {
            if routing::multipart_parts(&body, &bnd).is_none() {
                return bad("a malformed multipart body");
            }
            return proxy(gw, None, parts, pq, body, peer, gone).await;
        };
        let t = routes.target(&cfg, &id);
        if let Some(r) = refused_route(&id, &t) {
            return r;
        }
        if t.decision_only {
            return bad("decision models require JSON on /v1/decide");
        }
        let field = |b: &[u8], k: &str| routing::multipart_field(b, &bnd, k);
        let explicit = |b: &[u8]| {
            field(b, "loras").is_some() || field(b, "lora").is_some() || field(b, "prompt").is_some_and(|p| p.contains("<lora:"))
        };
        let mut sets = t.params.as_ref().map(routing::params_as_fields).unwrap_or_default();
        if explicit(&body) {
            sets.retain(|(name, _, default)| !(name == "lora_profile" && *default));
        }
        let t = t.for_quality(high);
        if !sets.iter().any(|(name, _, default)| name == "model" && !default) {
            sets.retain(|(name, _, _)| name != "model");
            sets.insert(0, ("model".to_string(), t.model.clone(), false));
        }
        let Some(b) = routing::multipart_edit(&body, &bnd, &sets, &[]) else {
            return bad("a malformed multipart body");
        };
        let sent = field(&b, "model").unwrap_or_else(|| t.model.clone());
        if let Some(r) = not_served(&gw, &id, &t, &sent).await {
            return r;
        }
        let mut plan = images::Plan::default();
        if image {
            let pictures = routing::multipart_parts(&b, &bnd).is_some_and(|(ps, _)| ps.iter().any(|p| p.name == "image" || p.name == "image[]"));
            plan = match image_plan(&cfg, &t, &|k| field(&b, k).map(|v| images::form_value(&v)), pictures) {
                Ok(p) => p,
                Err(r) => return r,
            };
        }
        // The profile, now that the route's fields are in.
        let profile = field(&b, "lora_profile").map(Value::String);
        let default = if image { cfg.default_profile(&t.model, plan.identity_edit()) } else { "" };
        let mut loras = match crate::loras::choose(cfg.loras.as_ref(), cfg.lora_section(&t.model), profile.as_ref(), explicit(&b), default) {
            Ok(v) => v,
            Err(e) => return bad(&e),
        };
        if let Some((name, w)) = &plan.edit_lora {
            let current = loras.take().or_else(|| field(&b, "loras").map(|s| images::form_value(&s)));
            loras = match images::with_edit_lora(current.as_ref(), name, *w) {
                Ok(v) => Some(v),
                Err(e) => return bad(&e),
            };
        }
        let mut sets2 = Vec::new();
        let mut remove = vec!["lora_profile"];
        remove.extend(plan.remove.iter().copied());
        if let Some(v) = loras {
            sets2.push(("loras".to_string(), v.to_string(), false));
        }
        let text = |v: &Value| v.as_str().map(String::from).unwrap_or_else(|| v.to_string());
        for (k, v) in &plan.set {
            sets2.push((k.to_string(), text(v), true));
        }
        for (k, v) in &plan.replace {
            sets2.push((k.to_string(), text(v), false));
        }
        // The rename after the plan, which may have taken `steps` out already (enhance).
        if image && !plan.remove.contains(&"steps") {
            if let Some(steps) = field(&b, "steps") {
                remove.push("steps");
                sets2.push(("num_inference_steps".to_string(), steps, true));
            }
        }
        let Some(b) = routing::multipart_edit(&b, &bnd, &sets2, &remove) else {
            return bad("a malformed multipart body");
        };
        if let Some(p) = plan.path {
            pq = with_path(&pq, p);
        }
        return proxy(gw, Some(&t.model), parts, pq, Bytes::from(b), peer, gone).await;
    }
    match routing::route_json(&body, |id| routes.target(&cfg, id), high) {
        JsonRoute::Routed { id, target, body: mut obj } => {
            if let Some(r) = refused_route(&id, &target) {
                return r;
            }
            if decision && !target.decision_only {
                return bad("the requested model does not support /v1/decide");
            }
            if target.decision_only && !decision {
                return bad("decision models require /v1/decide");
            }
            let sent = obj.get("model").and_then(Value::as_str).unwrap_or(&target.model).to_string();
            if let Some(r) = not_served(&gw, &id, &target, &sent).await {
                return r;
            }
            if target.decision_only {
                // Decision prompts are data, including any literal LoRA tags.
                pq = with_path(&pq, "/v1/decisions");
                let b = Bytes::from(serde_json::to_vec(&obj).unwrap());
                return proxy(gw, Some(&target.model), parts, pq, b, peer, gone).await;
            }
            let mut plan = images::Plan::default();
            if image {
                let pictures = obj.contains_key("images") || obj.contains_key("image");
                plan = match image_plan(&cfg, &target, &|k| obj.get(k).cloned(), pictures) {
                    Ok(p) => p,
                    Err(r) => return r,
                };
                for k in &plan.remove {
                    obj.remove(*k);
                }
                for (k, v) in &plan.set {
                    obj.entry(k.to_string()).or_insert_with(|| v.clone());
                }
                for (k, v) in &plan.replace {
                    obj.insert(k.to_string(), v.clone());
                }
            }
            let default = if image { cfg.default_profile(&target.model, plan.identity_edit()) } else { "" };
            if let Err(e) = crate::loras::expand_json(&mut obj, cfg.loras.as_ref(), cfg.lora_section(&target.model), default) {
                return bad(&e);
            }
            if let Some((name, w)) = &plan.edit_lora {
                match images::with_edit_lora(obj.get("loras"), name, *w) {
                    Ok(v) => obj.insert("loras".into(), v),
                    Err(e) => return bad(&e),
                };
            }
            // The old engine's `steps` is upstream's num_inference_steps.
            if image {
                if let Some(s) = obj.remove("steps") {
                    obj.entry("num_inference_steps").or_insert(s);
                }
            }
            if let Some(p) = plan.path {
                pq = with_path(&pq, p);
            }
            if cfg.mcp.enabled && parts.uri.path() == "/v1/chat/completions" {
                let count = gw.mcp.annotate_chat(&mut obj);
                if count > 0 {
                    gw.log(&format!("MCP image references available for {count} chat attachment(s)"));
                }
            }
            let b = Bytes::from(serde_json::to_vec(&Value::Object(obj)).unwrap());
            proxy(gw, Some(&target.model), parts, pq, b, peer, gone).await
        }
        JsonRoute::NoModel | JsonRoute::NotJson if decision => bad("expected a JSON object naming a decision model"),
        JsonRoute::NoModel | JsonRoute::NotJson => proxy(gw, None, parts, pq, body, peer, gone).await,
    }
}

/// The image plan for a request to `model`, or the refusal as a response.
fn image_plan(cfg: &crate::config::Config, target: &routing::Target, field: &dyn Fn(&str) -> Option<Value>, pictures: bool) -> Result<images::Plan, Resp> {
    let model = &target.model;
    let modes = cfg.modes(model).map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, "configuration_error", &e))?;
    let mut plan = images::plan(field, pictures, model, &modes).map_err(|r| {
        error(StatusCode::from_u16(r.status).unwrap_or(StatusCode::BAD_REQUEST), r.kind, &r.message)
    })?;
    // The engine gives width/height precedence over size, including a preset's forced size.
    if target.params.as_ref().is_some_and(|p| p.contains_key("size")) {
        plan.remove.extend(["width", "height"]);
    } else {
        let size = &cfg.model(model).default_image_size;
        if !size.is_empty() && ["size", "width", "height"].iter().all(|k| field(k).is_none_or(|v| v.is_null())) {
            plan.set.push(("size", Value::String(size.clone())));
        }
    }
    Ok(plan)
}

/// `pq` with its path replaced, the query kept.
fn with_path(pq: &str, path: &str) -> String {
    match pq.split_once('?') {
        Some((_, q)) => format!("{path}?{q}"),
        None => path.to_string(),
    }
}

/// A route of gateway.yaml with `refuse`: answered here, never passed on.
fn refused_route(id: &str, t: &routing::Target) -> Option<Resp> {
    (!t.refuse.is_empty()).then(|| error(StatusCode::NOT_IMPLEMENTED, "not_implemented", &format!("{id}: {}", t.refuse)))
}

/// A route, or a model gateway.yaml names, whose model the engine does not list: "not served yet"
/// (404) instead of the engine's own refusal or a proxy failure. Decided only once the engine has
/// listed its models; the list is read again before refusing, so a model just added counts. Any
/// other ID is the engine's to judge.
async fn not_served(gw: &Arc<Gateway>, id: &str, t: &routing::Target, sent: &str) -> Option<Resp> {
    let cfg = gw.cfg();
    if t.kind == routing::IdKind::Model && !cfg.models.iter().any(|(n, _)| n == sent || *n == t.model) {
        return None;
    }
    // The engine only advertises an adapter after loading its base, but can cold-load
    // a configured base from a base:adapter request. Let the engine validate the adapter.
    let adapter_base = sent.split_once(':').and_then(|(base, adapter)| {
        (!adapter.is_empty() && base == t.model).then_some(base)
    });
    let listed = |ids: Option<Vec<String>>| {
        ids.map(|v| v.iter().any(|m| m == sent || adapter_base == Some(m.as_str())))
    };
    if listed(crate::listing::served_ids(gw)) != Some(false) {
        return None;
    }
    if gw.engine.state() == State::Ready {
        crate::listing::refresh(gw).await;
        if listed(crate::listing::served_ids(gw)) != Some(false) {
            return None;
        }
    }
    let via = if id == sent { String::new() } else { format!("{id}: ") };
    Some(error(StatusCode::NOT_FOUND, "not_found_error", &format!("{via}model '{sent}' is not served yet (the engine does not list it)")))
}

const HOP: &[&str] = &[
    "connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade",
    "proxy-authorization", "proxy-authenticate", "host", "content-length", "authorization", "x-api-key",
    "expect", "x-forwarded-for", "x-forwarded-host",
];

/// The Host the engine is sent: the client's, unless it names this machine's loopback, which the
/// engine would take for its local operator (core/server/http.cpp local_operator).
fn forward_host(h: Option<&str>) -> String {
    let Some(h) = h.map(str::trim).filter(|h| !h.is_empty()) else { return "radman-gateway".into() };
    let name = if h.parse::<std::net::IpAddr>().is_ok() {
        h
    } else if h.starts_with('[') { h.split(']').next().unwrap_or("").trim_start_matches('[') } else { h.rsplit_once(':').map_or(h, |(a, _)| a) };
    let name = name.to_ascii_lowercase();
    let local = name == "localhost"
        || name.ends_with(".localhost")
        || name == "ip6-localhost"
        || name == "ip6-loopback"
        || name.parse::<std::net::IpAddr>().is_ok_and(|ip| match ip {
            std::net::IpAddr::V4(a) => a.is_loopback() || a.is_unspecified(),
            std::net::IpAddr::V6(a) => a.is_loopback() || a.is_unspecified() || a.to_ipv4_mapped().is_some_and(|x| x.is_loopback()),
        });
    if local {
        "radman-gateway".into()
    } else {
        h.to_string()
    }
}

/// The body of a proxied response: the engine's, holding its lease and its connection. Dropped
/// when the client goes, which closes the engine's socket: the engine sees the cancellation.
struct Guarded {
    body: Incoming,
    _lease: Lease,
    _conn: HangupWatch,
}

impl Body for Guarded {
    type Data = Bytes;
    type Error = std::io::Error;
    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        Pin::new(&mut self.body).poll_frame(cx).map_err(std::io::Error::other)
    }
    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }
    fn size_hint(&self) -> hyper::body::SizeHint {
        self.body.size_hint()
    }
}

/// To the engine, once it answers /health. `model`: the model the request was routed to, for
/// the reply's x-radiance-model header.
pub(crate) async fn proxy(
    gw: Arc<Gateway>, model: Option<&str>, parts: hyper::http::request::Parts, path_and_query: String, body: Bytes, peer: SocketAddr,
    gone: Arc<Gone>,
) -> Resp {
    let cfg = gw.cfg();
    let lease = match Engine::acquire(&gw, &gone).await {
        Ok(l) => l,
        Err(Refusal::Unavailable(why)) => {
            gw.log(&format!("503: {why}"));
            return retry_after(error(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", &why), cfg.retry_after_s);
        }
        Err(Refusal::Gone) => return error(StatusCode::from_u16(499).unwrap(), "client_closed", "the client left"),
    };
    let stream = match tokio::net::TcpStream::connect((cfg.engine_host.as_str(), cfg.engine_port)).await {
        Ok(s) => s,
        Err(e) => return error(StatusCode::BAD_GATEWAY, "bad_gateway", &format!("connecting to the engine: {e}")),
    };
    let _ = stream.set_nodelay(true);
    let (mut tx, conn) = match hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream)).await {
        Ok(x) => x,
        Err(e) => return error(StatusCode::BAD_GATEWAY, "bad_gateway", &format!("the engine: {e}")),
    };
    let disconnected = gone.clone();
    let conn = HangupWatch(tokio::spawn(async move {
        tokio::select! { _ = conn => {}, _ = disconnected.wait() => {} }
    }));
    let mut b = Request::builder().method(parts.method.clone()).uri(&path_and_query);
    for (k, v) in parts.headers.iter() {
        if !HOP.contains(&k.as_str()) {
            b = b.header(k, v);
        }
    }
    let xff = match header(&parts.headers, "x-forwarded-for") {
        Some(prev) => format!("{prev}, {}", peer.ip()),
        None => peer.ip().to_string(),
    };
    if let Some(h) = header(&parts.headers, "host") {
        b = b.header("x-forwarded-host", h);
    }
    if let Some(k) = engine::api_key(&gw) {
        b = b.header("authorization", format!("Bearer {k}"));
    }
    let req = b
        .header("x-forwarded-for", xff)
        .header("host", forward_host(header(&parts.headers, "host")))
        .header("connection", "close")
        .body(Full::new(body))
        .unwrap();
    let resp = tokio::select! {
        r = tx.send_request(req) => r,
        _ = gone.wait() => {
            conn.0.abort();
            gw.log("the client left before the reply: connection to the engine closed");
            return error(StatusCode::from_u16(499).unwrap(), "client_closed", "the client left");
        }
    };
    let resp = match resp {
        Ok(r) => r,
        Err(e) => {
            conn.0.abort();
            return error(StatusCode::BAD_GATEWAY, "bad_gateway", &format!("the engine did not answer: {e}"));
        }
    };
    let (rparts, rbody) = resp.into_parts();
    let mut out = Response::new(Guarded { body: rbody, _lease: lease, _conn: conn }.boxed_unsync());
    *out.status_mut() = rparts.status;
    for (k, v) in rparts.headers.iter() {
        if !["connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade"].contains(&k.as_str()) {
            out.headers_mut().append(k, v.clone());
        }
    }
    if let Some(m) = model.and_then(|m| HeaderValue::from_str(m).ok()) {
        out.headers_mut().insert(HeaderName::from_static("x-radiance-model"), m);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;

    #[tokio::test]
    async fn cancelled_http_connection_closes_its_hangup_duplicate() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut client = tokio::net::TcpStream::connect(listener.local_addr().unwrap()).await.unwrap();
        let (server, _) = listener.accept().await.unwrap();
        let watch = watch_hangup(server.as_raw_fd(), Arc::new(Gone::default())).unwrap();
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let handler = tokio::spawn(async move {
            let (_server, _watch) = (server, watch);
            ready_tx.send(()).unwrap();
            std::future::pending::<()>().await;
        });
        ready_rx.await.unwrap();
        handler.abort();
        assert!(handler.await.unwrap_err().is_cancelled());
        let mut byte = [0];
        let n = tokio::time::timeout(Duration::from_secs(1), client.read(&mut byte))
            .await
            .expect("an orphaned hangup watcher kept the abandoned HTTP socket alive")
            .unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn the_engine_never_sees_a_loopback_host() {
        for h in [None, Some(""), Some("localhost"), Some("localhost:8000"), Some("127.0.0.1:8000"), Some("127.9.9.9"), Some("[::1]:8000"),
                  Some("::1"), Some("0.0.0.0:8000"), Some("x.localhost"), Some("LOCALHOST")] {
            assert_eq!(forward_host(h), "radman-gateway", "{h:?}");
        }
        for h in ["192.0.2.10:8000", "gpu.example", "[fe80::1]:8000"] {
            assert_eq!(forward_host(Some(h)), h);
        }
    }
}
