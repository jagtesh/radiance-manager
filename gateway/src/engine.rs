//! The one engine process: started as `radiance --config <yaml>`, restarted when it exits, sent
//! SIGTERM at a stop (SIGKILL after stop-timeout-s), and requests held while it is not answering
//! /health. With `[engine] supervise = false` someone else runs it, and the gateway only follows
//! its /health.

use crate::gateway::{now_unix, Gateway};
use crate::logs::Logs;
use std::io::{BufRead, BufReader};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, watch, Notify};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    /// Not running: before the first start, or stopped by POST /manager/stop.
    Stopped,
    /// Started (or restarting), /health not answering yet.
    Starting,
    Ready,
    Stopping,
}

impl State {
    pub fn name(self) -> &'static str {
        match self {
            State::Stopped => "stopped",
            State::Starting => "starting",
            State::Ready => "ready",
            State::Stopping => "stopping",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ExitInfo {
    pub code: Option<i32>,
    pub signal: Option<i32>,
    pub unix_s: u64,
    pub after_s: f64,
}

pub struct Inner {
    pub state: State,
    pub pid: Option<u32>,
    pub started: Option<Instant>,
    pub ready_s: Option<f64>,
    pub in_flight: usize,
    pub held: usize,
    pub starts: u64,
    pub last_exit: Option<ExitInfo>,
    pub failure: Option<(String, Instant)>,
    /// POST /manager/stop: not started again until POST /manager/start.
    pub held_down: bool,
    /// POST /manager/restart: the exit under way is followed by a start at once.
    pub restart: bool,
    pub stop_deadline: Option<tokio::time::Instant>,
}

struct SpawnReq {
    cmd: Command,
    reply: oneshot::Sender<std::io::Result<Child>>,
}

pub struct Engine {
    pub inner: Mutex<Inner>,
    pub changed: watch::Sender<u64>,
    wake: Notify,
    spawner: Mutex<mpsc::Sender<SpawnReq>>,
    logs: Arc<Logs>,
    src: Arc<str>,
}

/// Why a request was not passed to the engine.
#[derive(Debug)]
pub enum Refusal {
    /// 503 with Retry-After.
    Unavailable(String),
    /// The client left while it was held.
    Gone,
}

/// A request's place in the engine's count; released on drop.
pub struct Lease {
    gw: Arc<Gateway>,
    held: bool,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut i = self.gw.engine.inner.lock().unwrap();
        i.in_flight -= 1;
        if self.held {
            i.held -= 1;
        }
    }
}

/// Signals that a client connection is gone (disconnects propagate to the engine).
#[derive(Default)]
pub struct Gone {
    flag: std::sync::atomic::AtomicBool,
    notify: Notify,
}

impl Gone {
    pub fn set(&self) {
        self.flag.store(true, std::sync::atomic::Ordering::SeqCst);
        self.notify.notify_waiters();
    }
    pub fn is_set(&self) -> bool {
        self.flag.load(std::sync::atomic::Ordering::SeqCst)
    }
    pub async fn wait(&self) {
        loop {
            let n = self.notify.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.is_set() {
                return;
            }
            n.await;
        }
    }
}

fn describe(s: Option<ExitStatus>) -> String {
    match s.map(|s| (s.code(), s.signal())) {
        Some((Some(c), _)) => format!("code {c}"),
        Some((_, Some(g))) => format!("signal {g}"),
        _ => "unknown".into(),
    }
}

impl Engine {
    pub fn new(logs: Arc<Logs>) -> Engine {
        // Every fork happens on this one thread for the process's life: PR_SET_PDEATHSIG fires
        // when the thread that forked exits, not the process.
        let (tx, rx) = mpsc::channel::<SpawnReq>();
        std::thread::Builder::new()
            .name("spawner".into())
            .spawn(move || {
                for mut r in rx {
                    let _ = r.reply.send(r.cmd.spawn());
                }
            })
            .unwrap();
        Engine {
            inner: Mutex::new(Inner {
                state: State::Stopped,
                pid: None,
                started: None,
                ready_s: None,
                in_flight: 0,
                held: 0,
                starts: 0,
                last_exit: None,
                failure: None,
                held_down: false,
                restart: false,
                stop_deadline: None,
            }),
            changed: watch::channel(0).0,
            wake: Notify::new(),
            spawner: Mutex::new(tx),
            logs,
            src: "engine".into(),
        }
    }

    fn bump(&self) {
        self.changed.send_modify(|v| *v += 1);
    }
    pub fn state(&self) -> State {
        self.inner.lock().unwrap().state
    }
    fn set_state(&self, s: State) {
        let changed = {
            let mut i = self.inner.lock().unwrap();
            let c = i.state != s;
            i.state = s;
            c
        };
        if changed {
            self.bump();
        }
    }
    fn log(&self, text: &str) {
        self.logs.line(&self.src, &format!("[gateway] {text}"));
    }
    /// Sends `sig` to the running child; false when there is none.
    pub fn signal(&self, sig: i32) -> bool {
        match self.inner.lock().unwrap().pid {
            Some(pid) => unsafe { libc::kill(pid as i32, sig) == 0 },
            None => false,
        }
    }

    /// Spawns the engine and pipes its output into the logs; the receiver gets its exit.
    async fn spawn(&self, gw: &Gateway) -> Result<(u32, oneshot::Receiver<Option<ExitStatus>>), String> {
        let cfg = gw.cfg();
        let mut cmd = Command::new(&cfg.engine_binary);
        cmd.arg("--config").arg(&cfg.engine_config).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        if !cfg.engine.radiance_home.is_empty() {
            cmd.env("RADIANCE_HOME", crate::config::resolve_path(&cfg.path, &cfg.engine.radiance_home));
        }
        let parent = std::process::id() as i32;
        unsafe {
            cmd.pre_exec(move || {
                // Async-signal-safe only. Die with the gateway; if it is already gone, now.
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM, 0, 0, 0);
                if libc::getppid() != parent {
                    libc::_exit(1);
                }
                // An engine outlives a crashed gateway long enough to finish its exit; its output
                // pipe is broken then, and a log line must not kill it with SIGPIPE first.
                libc::signal(libc::SIGPIPE, libc::SIG_IGN);
                Ok(())
            });
        }
        let (tx, rx) = oneshot::channel();
        let sent = self.spawner.lock().unwrap().send(SpawnReq { cmd, reply: tx });
        let mut child = match (sent, rx.await) {
            (Ok(()), Ok(Ok(c))) => c,
            (_, Ok(Err(e))) => return Err(format!("{}: {e}", cfg.engine_binary.display())),
            _ => return Err("the spawner is gone".into()),
        };
        let pid = child.id();
        self.log(&format!("starting: pid {pid}: {} --config {}", cfg.engine_binary.display(), cfg.engine_config.display()));
        let mut readers = Vec::new();
        for pipe in [
            child.stdout.take().map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
            child.stderr.take().map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
        ]
        .into_iter()
        .flatten()
        {
            let (logs, src) = (self.logs.clone(), self.src.clone());
            let (done_tx, done_rx) = mpsc::channel::<()>();
            readers.push(done_rx);
            std::thread::spawn(move || {
                let _done = done_tx;
                let mut r = BufReader::new(pipe);
                let mut buf = Vec::new();
                loop {
                    buf.clear();
                    match r.read_until(b'\n', &mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => logs.line(&src, &String::from_utf8_lossy(&buf)),
                    }
                }
            });
        }
        let (etx, erx) = oneshot::channel();
        std::thread::spawn(move || {
            let status = child.wait();
            // Let the pipes drain, so the last words are in the log before the exit is reported
            // (bounded: a grandchild may hold a pipe open).
            let until = Instant::now() + Duration::from_millis(500);
            for r in readers {
                let _ = r.recv_timeout(until.saturating_duration_since(Instant::now()));
            }
            let _ = etx.send(status.ok());
        });
        Ok((pid, erx))
    }

    /// Supervision, for the gateway's life: start, wait for /health, follow it, restart at exit.
    pub async fn supervise(gw: Arc<Gateway>) {
        let e = &gw.engine;
        let mut quick_failures = 0u32;
        loop {
            if gw.stopping() {
                return;
            }
            if e.inner.lock().unwrap().held_down {
                e.set_state(State::Stopped);
                let mut rx = e.changed.subscribe();
                tokio::select! { _ = e.wake.notified() => {}, _ = rx.changed() => {} }
                continue;
            }
            let cfg = gw.cfg();
            e.set_state(State::Starting);
            let (pid, mut exit) = match e.spawn(&gw).await {
                Ok(x) => x,
                Err(why) => {
                    e.log(&format!("start failed: {why}"));
                    e.inner.lock().unwrap().failure = Some((why, Instant::now()));
                    e.bump();
                    e.backoff(&gw, cfg.engine.restart_backoff_s).await;
                    continue;
                }
            };
            let t0 = Instant::now();
            {
                let mut i = e.inner.lock().unwrap();
                i.pid = Some(pid);
                i.started = Some(t0);
                i.ready_s = None;
                i.starts += 1;
                i.restart = false;
            }
            e.bump();
            let status = e.follow(&gw, &mut exit, t0).await;
            let after = t0.elapsed().as_secs_f64();
            let (requested, was) = {
                let mut i = e.inner.lock().unwrap();
                let was = i.state;
                i.pid = None;
                i.stop_deadline = None;
                i.last_exit = Some(ExitInfo {
                    code: status.and_then(|s| s.code()),
                    signal: status.and_then(|s| s.signal()),
                    unix_s: now_unix(),
                    after_s: after,
                });
                let requested = was == State::Stopping || i.restart || i.held_down;
                if !requested {
                    let lines = gw.logs.tail(Some("engine"), 20);
                    let tail = lines
                        .iter()
                        .rev()
                        .find(|l| l.text.starts_with("E ") || l.text.contains("error"))
                        .or(lines.last())
                        .map(|l| l.text.clone())
                        .unwrap_or_default();
                    let what = if i.ready_s.is_none() { "exited during startup" } else { "exited" };
                    i.failure = Some((format!("{what} ({}): {tail}", describe(status)), Instant::now()));
                }
                (requested, was)
            };
            e.log(&format!("exited ({}) after {after:.1} s, was {}", describe(status), was.name()));
            e.set_state(if gw.stopping() { State::Stopped } else { State::Starting });
            if gw.stopping() {
                return;
            }
            if requested {
                quick_failures = 0;
                continue;
            }
            // An engine that keeps dying at once is not restarted in a tight loop.
            quick_failures = if after < 60.0 { quick_failures + 1 } else { 0 };
            let wait = cfg.engine.restart_backoff_s.saturating_mul(quick_failures.clamp(1, 6) as u64);
            e.log(&format!("restarting in {wait} s"));
            e.backoff(&gw, wait).await;
        }
    }

    async fn backoff(&self, gw: &Gateway, s: u64) {
        let mut rx = self.changed.subscribe();
        let until = tokio::time::Instant::now() + Duration::from_secs(s);
        loop {
            if gw.stopping() || self.inner.lock().unwrap().restart {
                return;
            }
            tokio::select! {
                _ = tokio::time::sleep_until(until) => return,
                _ = self.wake.notified() => return,
                _ = rx.changed() => {}
            }
        }
    }

    /// From the start to the exit: Ready once /health answers, Starting again while it stops
    /// answering, SIGKILL when the first answer takes longer than start-timeout-s.
    async fn follow(&self, gw: &Arc<Gateway>, exit: &mut oneshot::Receiver<Option<ExitStatus>>, t0: Instant) -> Option<ExitStatus> {
        let mut misses = 0u32;
        let mut ticks = 0u64;
        let mut killed = false;
        loop {
            let cfg = gw.cfg();
            let ready = self.state() == State::Ready;
            let poll = if ready { Duration::from_secs(1) } else { Duration::from_millis(cfg.engine.health_poll_ms) };
            tokio::select! {
                s = &mut *exit => return s.ok().flatten(),
                _ = tokio::time::sleep(poll) => {}
            }
            if self.state() == State::Stopping {
                continue;
            }
            let up = health(gw).await;
            ticks += 1;
            match (ready, up) {
                (false, true) => {
                    {
                        let mut i = self.inner.lock().unwrap();
                        if i.state == State::Stopping {
                            continue;
                        }
                        i.ready_s.get_or_insert(t0.elapsed().as_secs_f64());
                        i.failure = None;
                    }
                    misses = 0;
                    self.set_state(State::Ready);
                    self.log(&format!("ready after {:.1} s", t0.elapsed().as_secs_f64()));
                    let g = gw.clone();
                    tokio::spawn(async move { crate::listing::refresh(&g).await });
                }
                (true, false) => {
                    misses += 1;
                    if misses == 3 {
                        self.log("/health stopped answering: requests are held until it does");
                        self.set_state(State::Starting);
                    }
                }
                (true, true) => {
                    misses = 0;
                    if ticks % 30 == 0 {
                        let g = gw.clone();
                        tokio::spawn(async move { crate::listing::refresh(&g).await });
                    }
                }
                (false, false) => {
                    let never = self.inner.lock().unwrap().ready_s.is_none();
                    if never && !killed && t0.elapsed() > Duration::from_secs(cfg.engine.start_timeout_s) {
                        killed = true;
                        let why = format!("no /health 200 within {} s (start-timeout-s): SIGKILL", cfg.engine.start_timeout_s);
                        self.log(&why);
                        self.inner.lock().unwrap().failure = Some((why, Instant::now()));
                        self.signal(libc::SIGKILL);
                    }
                }
            }
        }
    }

    /// Following an engine someone else runs: Ready while /health answers.
    pub async fn watch(gw: Arc<Gateway>) {
        let e = &gw.engine;
        e.set_state(State::Starting);
        let mut misses = 0u32;
        let mut ticks = 0u64;
        while !gw.stopping() {
            let ready = e.state() == State::Ready;
            let up = health(&gw).await;
            ticks += 1;
            if up {
                misses = 0;
                if !ready {
                    e.inner.lock().unwrap().failure = None;
                    e.set_state(State::Ready);
                    e.log("ready (not supervised)");
                }
                if !ready || ticks % 30 == 0 {
                    let g = gw.clone();
                    tokio::spawn(async move { crate::listing::refresh(&g).await });
                }
            } else if ready {
                misses += 1;
                if misses == 3 {
                    e.log("/health stopped answering: requests are held until it does");
                    e.set_state(State::Starting);
                }
            }
            let poll = if e.state() == State::Ready { 1000 } else { gw.cfg().engine.health_poll_ms };
            tokio::time::sleep(Duration::from_millis(poll)).await;
        }
    }

    /// SIGTERM, SIGKILL after stop-timeout-s; returns once it is gone. `hold`: stays stopped
    /// until start(); otherwise the supervisor starts it again at once.
    pub async fn stop(gw: &Arc<Gateway>, why: &str, hold: bool) {
        let e = &gw.engine;
        let timeout = Duration::from_secs(gw.cfg().engine.stop_timeout_s);
        let mut rx = e.changed.subscribe();
        let (pid, deadline, first) = {
            let mut i = e.inner.lock().unwrap();
            if hold {
                i.held_down = true;
            } else {
                i.restart = true;
            }
            let Some(pid) = i.pid else {
                drop(i);
                e.bump();
                e.wake.notify_waiters();
                return;
            };
            let first = i.stop_deadline.is_none();
            if first {
                i.stop_deadline = Some(tokio::time::Instant::now() + timeout);
            }
            i.state = State::Stopping;
            (pid, i.stop_deadline.unwrap(), first)
        };
        e.bump();
        if first {
            e.log(&format!("stopping ({why}): SIGTERM to {pid}"));
            unsafe { libc::kill(pid as i32, libc::SIGTERM) };
        }
        loop {
            if e.inner.lock().unwrap().pid != Some(pid) {
                return;
            }
            tokio::select! {
                _ = rx.changed() => {}
                _ = tokio::time::sleep_until(deadline) => {
                    if e.inner.lock().unwrap().pid == Some(pid) {
                        e.log(&format!("still running after {} s: SIGKILL", timeout.as_secs()));
                        unsafe { libc::kill(pid as i32, libc::SIGKILL) };
                    }
                    let _ = tokio::time::timeout(Duration::from_secs(10), async {
                        while e.inner.lock().unwrap().pid == Some(pid) { let _ = rx.changed().await; }
                    }).await;
                    return;
                }
            }
        }
    }

    /// Lets a stopped engine start again (POST /manager/start).
    pub fn start(&self) {
        self.inner.lock().unwrap().held_down = false;
        self.bump();
        self.wake.notify_waiters();
    }

    /// A place among the engine's requests once it answers /health: held while it starts,
    /// bounded by hold-timeout-s and by the client staying.
    pub async fn acquire(gw: &Arc<Gateway>, gone: &Gone) -> Result<Lease, Refusal> {
        let e = &gw.engine;
        let cfg = gw.cfg();
        let mut lease = {
            e.inner.lock().unwrap().in_flight += 1;
            Lease { gw: gw.clone(), held: false }
        };
        let deadline = tokio::time::Instant::now() + Duration::from_secs(cfg.hold_timeout_s);
        loop {
            let mut rx = e.changed.subscribe();
            {
                let mut i = e.inner.lock().unwrap();
                if i.state == State::Ready {
                    if lease.held {
                        i.held -= 1;
                        lease.held = false;
                    }
                    return Ok(lease);
                }
                if gw.stopping() {
                    return Err(Refusal::Unavailable("the gateway is stopping".into()));
                }
                if i.held_down {
                    return Err(Refusal::Unavailable("the engine is stopped (POST /manager/start starts it)".into()));
                }
                if cfg.hold_timeout_s == 0 || tokio::time::Instant::now() >= deadline {
                    let why = i.failure.as_ref().map(|f| format!(": {}", f.0)).unwrap_or_default();
                    return Err(Refusal::Unavailable(format!(
                        "the engine is {} (after {} s, hold-timeout-s){why}",
                        i.state.name(),
                        cfg.hold_timeout_s
                    )));
                }
                if !lease.held {
                    lease.held = true;
                    i.held += 1;
                }
            }
            tokio::select! {
                r = rx.changed() => { if r.is_err() { return Err(Refusal::Unavailable("the engine is gone".into())); } }
                _ = tokio::time::sleep_until(deadline) => {}
                _ = gone.wait() => return Err(Refusal::Gone),
            }
        }
    }

    pub fn status(&self, gw: &Gateway) -> serde_json::Value {
        let cfg = gw.cfg();
        let i = self.inner.lock().unwrap();
        serde_json::json!({
            "state": i.state,
            "supervised": cfg.engine.supervise,
            "pid": i.pid,
            "url": format!("http://{}:{}", cfg.engine_host, cfg.engine_port),
            "binary": cfg.engine_binary,
            "config": cfg.engine_config,
            "starts": i.starts,
            "uptime_s": i.started.filter(|_| i.pid.is_some()).map(|t| t.elapsed().as_secs_f64()),
            "ready_after_s": i.ready_s,
            "in_flight": i.in_flight,
            "held": i.held,
            "stopped_by_request": i.held_down,
            "last_exit": i.last_exit,
            "last_failure": i.failure.as_ref().map(|f| serde_json::json!({"why": f.0, "ago_s": f.1.elapsed().as_secs()})),
        })
    }
}

/// The engine's API key, from the environment variable gateway.toml names.
pub fn api_key(gw: &Gateway) -> Option<String> {
    let env = gw.cfg().engine.api_key_env.clone();
    if env.is_empty() {
        return None;
    }
    std::env::var(env).ok().filter(|k| !k.is_empty())
}

/// GET `path` on the engine as its local operator (loopback Host, its key), within 2 s: the
/// status and body.
pub async fn get(gw: &Gateway, path: &str) -> Option<(u16, bytes::Bytes)> {
    call(gw, hyper::Method::GET, path, Duration::from_secs(2)).await
}

/// POST `path` (no body) on the engine as its local operator, within `timeout`: the status and
/// body. For the fleet's admin routes (/admin/models/NAME/unload, /park).
pub async fn post(gw: &Gateway, path: &str, timeout: Duration) -> Option<(u16, bytes::Bytes)> {
    call(gw, hyper::Method::POST, path, timeout).await
}

async fn call(gw: &Gateway, method: hyper::Method, path: &str, timeout: Duration) -> Option<(u16, bytes::Bytes)> {
    use http_body_util::{BodyExt, Empty};
    let cfg = gw.cfg();
    let (host, port) = (cfg.engine_host.clone(), cfg.engine_port);
    let key = api_key(gw);
    let fut = async {
        let s = tokio::net::TcpStream::connect((host.as_str(), port)).await.ok()?;
        let (mut tx, conn) = hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(s)).await.ok()?;
        tokio::spawn(conn);
        let mut b = hyper::Request::builder().method(method).uri(path).header("host", format!("127.0.0.1:{port}"));
        if let Some(k) = key {
            b = b.header("authorization", format!("Bearer {k}"));
        }
        let r = tx.send_request(b.body(Empty::<bytes::Bytes>::new()).ok()?).await.ok()?;
        let st = r.status().as_u16();
        let body = r.into_body().collect().await.ok()?.to_bytes();
        Some((st, body))
    };
    tokio::time::timeout(timeout, fut).await.ok().flatten()
}

pub async fn get_json(gw: &Gateway, path: &str) -> Option<serde_json::Value> {
    let (st, body) = get(gw, path).await?;
    if st != 200 {
        return None;
    }
    serde_json::from_slice(&body).ok()
}

pub async fn health(gw: &Gateway) -> bool {
    matches!(get(gw, "/health").await, Some((200, _)))
}
