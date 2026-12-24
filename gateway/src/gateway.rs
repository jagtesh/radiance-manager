//! The gateway's state: its settings, the routes, the logs, the engine it supervises and what the
//! engine last said of its models.

use crate::config::{self, Config};
use crate::engine::Engine;
use crate::listing::Listing;
use crate::logs::Logs;
use crate::routing::Routes;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

pub struct Gateway {
    pub mcp: Arc<radman_mcp::Service>,
    cfg: RwLock<Arc<Config>>,
    routes: RwLock<Arc<Routes>>,
    pub logs: Arc<Logs>,
    pub engine: Engine,
    pub listing: Mutex<Listing>,
    pub started_unix: u64,
    pub shutting_down: AtomicBool,
    me: Arc<str>,
}

pub fn now_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()
}

impl Gateway {
    pub fn new(cfg: Config, logs: Arc<Logs>) -> Arc<Gateway> {
        let listing = Listing::load(cfg.model_meta_file.as_deref());
        Arc::new(Gateway {
            mcp: Arc::new(radman_mcp::Service::new(cfg.mcp.max_jobs as usize)),
            routes: RwLock::new(Arc::new(Routes::new(&cfg))),
            engine: Engine::new(logs.clone()),
            cfg: RwLock::new(Arc::new(cfg)),
            logs,
            listing: Mutex::new(listing),
            started_unix: now_unix(),
            shutting_down: AtomicBool::new(false),
            me: "gateway".into(),
        })
    }

    pub fn log(&self, text: &str) {
        self.logs.line(&self.me, text);
    }
    pub fn cfg(&self) -> Arc<Config> {
        self.cfg.read().unwrap().clone()
    }
    pub fn routes(&self) -> Arc<Routes> {
        self.routes.read().unwrap().clone()
    }
    pub fn stopping(&self) -> bool {
        self.shutting_down.load(Ordering::SeqCst)
    }

    /// Re-reads gateway.yaml and the files it names (SIGHUP, POST /manager/reload); a file that
    /// does not load refuses the whole reload. The engine is sent SIGHUP too, so it re-reads its
    /// radiance.yaml (docs/MULTIMODEL.md, hot reload). A change to [engine] applies at the
    /// engine's next start.
    pub async fn reload(self: &Arc<Self>) -> Result<String, String> {
        let path = self.cfg().path.clone();
        let mut cfg = tokio::task::spawn_blocking(move || config::load(&path)).await.map_err(|e| e.to_string())??;
        let old = self.cfg();
        let mut notes = Vec::new();
        if old.engine != cfg.engine || old.engine_binary != cfg.engine_binary || old.engine_config != cfg.engine_config {
            notes.push("[engine] changed: it applies at the engine's next start (POST /manager/restart)".to_string());
        }
        if old.listen != cfg.listen {
            notes.push("listen changed: it applies at the gateway's next start".to_string());
        }
        if old.tls.as_ref().map(|t| t.listen) != cfg.tls.as_ref().map(|t| t.listen) {
            notes.push("TLS listener changed: it applies at the gateway's next start".to_string());
            cfg.tls = old.tls.clone();
        }
        notes.extend(cfg.warnings.iter().map(|w| format!("warning: {w}")));
        self.logs.set_cap(cfg.log_ring_lines as usize);
        let n = cfg.routes.len();
        *self.routes.write().unwrap() = Arc::new(Routes::new(&cfg));
        *self.cfg.write().unwrap() = Arc::new(cfg);
        if self.engine.signal(libc::SIGHUP) {
            notes.push("the engine was sent SIGHUP".to_string());
        }
        let msg = format!("reloaded: {n} routes{}", notes.iter().map(|x| format!("; {x}")).collect::<String>());
        self.log(&msg);
        Ok(msg)
    }
}
