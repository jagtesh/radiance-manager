//! gateway.yaml: the gateway's own settings, its models' and its routes' (`routes:`, crate::routes),
//! and the files it names (the API keys, loras.yaml). Relative paths are read from gateway.yaml's
//! directory. An unknown key, a key twice or a bad value refuses the whole file, at start and at
//! reload (crate::yaml).

use crate::loras::Catalog;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct File {
    #[serde(default = "d_listen", deserialize_with = "crate::yaml::string")]
    listen: String,
    tls: Option<TlsFiles>,
    #[serde(default, deserialize_with = "crate::yaml::string")]
    keys_file: String,
    #[serde(default, deserialize_with = "crate::yaml::string")]
    lora_profiles: String,
    #[serde(default, deserialize_with = "crate::yaml::string")]
    lora_dir: String,
    #[serde(default, deserialize_with = "crate::yaml::string")]
    model_meta_file: String,
    #[serde(default = "d_body")]
    max_body_mib: u64,
    #[serde(default = "d_conns")]
    max_connections: u64,
    #[serde(default = "d_header")]
    client_header_timeout_s: u64,
    #[serde(default = "d_hold")]
    hold_timeout_s: u64,
    #[serde(default = "d_retry")]
    retry_after_s: u64,
    #[serde(default = "d_ring")]
    log_ring_lines: u64,
    #[serde(default = "yes")]
    admin_loopback_only: bool,
    #[serde(default)]
    engine: Engine,
    #[serde(default)]
    mcp: Mcp,
    #[serde(default)]
    models: crate::yaml::Map<ModelSpec>,
    #[serde(default)]
    routes: crate::yaml::Map<crate::routes::Spec>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TlsFiles {
    #[serde(default = "d_tls_listen", deserialize_with = "crate::yaml::string")]
    listen: String,
    #[serde(deserialize_with = "crate::yaml::string")]
    cert: String,
    #[serde(deserialize_with = "crate::yaml::string")]
    key: String,
}

fn d_tls_listen() -> String {
    "0.0.0.0:8443".into()
}

#[derive(Debug, Clone)]
pub struct Tls {
    pub listen: SocketAddr,
    cert: PathBuf,
    key: PathBuf,
    pub server: std::sync::Arc<tokio_rustls::rustls::ServerConfig>,
}

impl TlsFiles {
    fn load(self, path: &Path) -> Result<Tls, String> {
        use tokio_rustls::rustls::{pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer}, ServerConfig};
        let listen = self.listen.parse().map_err(|_| format!("tls.listen = {:?}: expected address:port", self.listen))?;
        let cert = resolve_path(path, &self.cert);
        let key = resolve_path(path, &self.key);
        let chain = CertificateDer::pem_file_iter(&cert)
            .and_then(|it| it.collect::<Result<Vec<_>, _>>())
            .map_err(|e| format!("tls.cert {}: {e}", cert.display()))?;
        let private = PrivateKeyDer::from_pem_file(&key).map_err(|e| format!("tls.key {}: {e}", key.display()))?;
        let server = ServerConfig::builder().with_no_client_auth().with_single_cert(chain, private)
            .map_err(|e| format!("tls.cert and tls.key: {e}"))?;
        Ok(Tls { listen, cert, key, server: server.into() })
    }
}

fn d_listen() -> String {
    "0.0.0.0:8000".into()
}
fn d_body() -> u64 {
    64
}
fn d_conns() -> u64 {
    1024
}
fn d_header() -> u64 {
    60
}
fn d_hold() -> u64 {
    300
}
fn d_retry() -> u64 {
    5
}
fn d_ring() -> u64 {
    4000
}

/// `engine:` the one engine process and how to reach it.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub struct Engine {
    /// Start the engine as a child and restart it when it exits. Off: someone else runs it, and
    /// the gateway only waits for its /health.
    #[serde(default = "yes")]
    pub supervise: bool,
    /// The radiance executable (`radiance --config <config>`).
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub binary: String,
    /// The engine's radiance.yaml.
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub config: String,
    /// Where the engine listens (its server.host and server.port): http://HOST:PORT.
    #[serde(default = "d_url", deserialize_with = "crate::yaml::string")]
    pub url: String,
    /// RADIANCE_HOME for the child; empty: inherited (or the YAML's server.radiance-home).
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub radiance_home: String,
    /// The environment variable holding the engine's API key, when its YAML sets one
    /// (server.api-key-env): sent on every request the gateway makes to it.
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub api_key_env: String,
    #[serde(default = "d_start")]
    pub start_timeout_s: u64,
    #[serde(default = "d_stop")]
    pub stop_timeout_s: u64,
    #[serde(default = "d_poll")]
    pub health_poll_ms: u64,
    #[serde(default = "d_backoff")]
    pub restart_backoff_s: u64,
}

fn d_url() -> String {
    "http://127.0.0.1:8001".into()
}
fn d_start() -> u64 {
    600
}
fn d_stop() -> u64 {
    45
}
fn d_poll() -> u64 {
    250
}
fn d_backoff() -> u64 {
    5
}

impl Default for Engine {
    fn default() -> Engine {
        serde_norway::from_str("{}").unwrap()
    }
}

/// `mcp:` the MCP endpoint at /mcp.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub struct Mcp {
    #[serde(default = "yes")]
    pub enabled: bool,
    /// MCP images and job records.
    #[serde(default = "d_store", deserialize_with = "crate::yaml::string")]
    pub store: String,
    /// The public origin for upload and image links, and the one browser Origin accepted; empty:
    /// relative links and no browser origins.
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub public_url: String,
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub default_image: String,
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub default_edit: String,
    #[serde(default = "d_jobs")]
    pub max_jobs: u64,
    #[serde(default = "d_wait")]
    pub wait_seconds: u64,
}

fn d_store() -> String {
    "../runtime/mcp".into()
}
fn d_jobs() -> u64 {
    16
}
fn d_wait() -> u64 {
    180
}

impl Default for Mcp {
    fn default() -> Mcp {
        serde_norway::from_str("{}").unwrap()
    }
}

/// `models: NAME:` what the gateway says about one of the engine's models (the engine knows
/// nothing of it). NAME is the engine's model id.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub struct ModelSpec {
    /// In /v1/models, /model/info and the MCP catalogue (false: routed, never listed).
    #[serde(default = "yes")]
    pub listed: bool,
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub display_name: String,
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub description: String,
    #[serde(default, deserialize_with = "crate::yaml::strings")]
    pub capabilities_in: Vec<String>,
    #[serde(default, deserialize_with = "crate::yaml::strings")]
    pub capabilities_out: Vec<String>,
    #[serde(default)]
    pub supports_function_calling: bool,
    /// The `reasoning_effort` levels /v1/models and /model/info advertise for this model, the
    /// first the one a request naming none gets (radiance.yaml's `reasoning-effort`). Empty:
    /// none advertised. The engine decides what it accepts (its `reasoning-effort-map`).
    #[serde(default, deserialize_with = "crate::yaml::strings")]
    pub reasoning_efforts: Vec<String>,
    /// Canvas for omitted dimensions on generation and edit routes. Empty leaves sizing to the engine.
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub default_image_size: String,
    /// Image tools: aligned edit references and beside generation references (Krea Identity
    /// Edit V2).
    #[serde(default)]
    pub image_reference_layout: bool,
    /// The model an MCP image call with quality "high" goes to instead (never an HTTP field).
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub high_quality: String,
    /// The loras.yaml entry this model reads (its LoRAs and profiles); empty: its name.
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub lora_section: String,
    /// The profile a request gets when it names no profile and no LoRAs; empty: none.
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub lora_profile: String,
    /// The identity edit (a request's `mode = "identity_edit"`): the LoRA it always applies, as
    /// `NAME` or `NAME:STRENGTH` (NAME one of the model's loras.yaml LoRAs, strength 1 by default),
    /// put ahead of the request's stack. Empty: the model has no identity edit. Radium's
    /// `image-edit-lora`.
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub edit_lora: String,
    /// The stack an identity edit naming no profile and no LoRAs gets (empty: `lora-profile`).
    /// Also enables `mode = "identity_edit"` even without `edit-lora`. Radium's
    /// `image-edit-lora-profile`.
    #[serde(default, deserialize_with = "crate::yaml::string")]
    pub edit_lora_profile: String,
    /// The identity edit's `ref_boost` when the client sends none (radium's
    /// pipeline.identity_ref_boost).
    #[serde(default)]
    pub edit_ref_boost: Option<f64>,
    /// The model serves `mode = "enhance"`: an edit with `strength` (crate::images).
    #[serde(default)]
    pub enhance: bool,
    /// An enhance request's steps when it gives none (the engine runs four times as many).
    #[serde(default)]
    pub enhance_steps: Option<u64>,
}

impl ModelSpec {
    fn fallback() -> ModelSpec {
        ModelSpec { listed: true, ..Default::default() }
    }
}

/// A public ID of gateway.yaml `routes:`: where it goes, what it does to a request, how it is listed.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub model: String,
    /// Applied to a request body (routing::apply_params): `key` replaces, `key?` is set when absent.
    pub params: Map<String, Value>,
    pub name: String,
    pub description: String,
    pub listed: bool,
    /// This alias accepts only JSON decision requests on the shared model.
    pub decision_only: bool,
    /// Nonempty: every request to this ID is refused with this message (501), and it is never
    /// listed. For an old ID whose feature the engine does not have.
    pub refuse: String,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub path: PathBuf,
    pub listen: SocketAddr,
    pub tls: Option<Tls>,
    pub api_keys: Vec<String>,
    pub keys_file: Option<PathBuf>,
    pub model_meta_file: Option<PathBuf>,
    pub max_body_mib: u64,
    pub max_connections: u64,
    pub client_header_timeout_s: u64,
    pub hold_timeout_s: u64,
    pub retry_after_s: u64,
    pub log_ring_lines: u64,
    pub admin_loopback_only: bool,
    pub engine: Engine,
    /// engine:'s paths resolved against gateway.yaml.
    pub engine_binary: PathBuf,
    pub engine_config: PathBuf,
    pub engine_host: String,
    pub engine_port: u16,
    pub mcp: Mcp,
    pub mcp_store: PathBuf,
    /// `models:`, in file order.
    pub models: Vec<(String, ModelSpec)>,
    pub routes: Vec<(String, Route)>,
    /// The LoRA profiles file (loras.yaml), when one is set.
    pub loras: Option<Catalog>,
    /// What loaded but deserves a look; `--check` prints them, a start or reload logs them.
    pub warnings: Vec<String>,
}

static NO_SPEC: std::sync::OnceLock<ModelSpec> = std::sync::OnceLock::new();

impl Config {
    /// The gateway's settings for one engine model; the defaults (listed, nothing more) for a
    /// model gateway.yaml does not name.
    pub fn model(&self, name: &str) -> &ModelSpec {
        self.models
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, s)| s)
            .unwrap_or_else(|| NO_SPEC.get_or_init(ModelSpec::fallback))
    }
    pub fn high_quality(&self, model: &str) -> Option<&str> {
        Some(self.model(model).high_quality.as_str()).filter(|v| !v.is_empty())
    }
    /// The loras.yaml section a model's profiles are in.
    pub fn lora_section<'a>(&'a self, model: &'a str) -> &'a str {
        let s = &self.model(model).lora_section;
        if s.is_empty() {
            model
        } else {
            s
        }
    }
    /// The identity edit's LoRA as the engine names it, and its strength (`edit-lora`); None: the
    /// model has no identity edit.
    pub fn edit_lora(&self, model: &str) -> Result<Option<(String, f64)>, String> {
        let spec = self.model(model);
        if spec.edit_lora.is_empty() {
            return Ok(None);
        }
        let (key, weight) = match spec.edit_lora.rsplit_once(':') {
            Some((k, w)) => {
                let w: f64 = w.trim().parse().map_err(|_| format!("edit-lora = {:?}: the strength after ':' is not a number", spec.edit_lora))?;
                (k.trim(), w)
            }
            None => (spec.edit_lora.trim(), 1.0),
        };
        if !weight.is_finite() || weight == 0.0 || weight.abs() > 16.0 {
            return Err(format!("edit-lora = {:?}: the strength must be nonzero and within [-16, 16]", spec.edit_lora));
        }
        let section = self.lora_section(model);
        let cat = self.loras.as_ref().ok_or("edit-lora needs lora-profiles")?;
        let lora = cat
            .sections
            .get(section)
            .and_then(|s| s.lora(key))
            .ok_or_else(|| format!("edit-lora = {:?}: {key} is not one of {section}'s LoRAs in {}", spec.edit_lora, cat.path.display()))?;
        Ok(Some((lora.engine_name.clone(), weight)))
    }
    /// What gateway.yaml says of the model's image modes (crate::images).
    pub fn modes(&self, model: &str) -> Result<crate::images::Modes, String> {
        let s = self.model(model);
        let edit_lora = self.edit_lora(model)?;
        Ok(crate::images::Modes {
            identity_edit: edit_lora.is_some() || !s.edit_lora_profile.is_empty(),
            edit_lora,
            edit_ref_boost: s.edit_ref_boost,
            enhance: s.enhance,
            enhance_steps: s.enhance_steps,
        })
    }
    /// The profile a request gets when it names none and no LoRAs: for an identity edit its
    /// `edit-lora-profile` (else `lora-profile`), otherwise `lora-profile`.
    pub fn default_profile(&self, model: &str, identity_edit: bool) -> &str {
        let s = self.model(model);
        if identity_edit && !s.edit_lora_profile.is_empty() {
            &s.edit_lora_profile
        } else {
            &s.lora_profile
        }
    }
    pub fn max_body_bytes(&self) -> usize {
        (self.max_body_mib as usize) << 20
    }
}

pub fn resolve_path(conf: &Path, v: &str) -> PathBuf {
    let p = Path::new(v);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        conf.parent().unwrap_or(Path::new(".")).join(p)
    }
}

fn opt_path(conf: &Path, v: &str) -> Option<PathBuf> {
    (!v.is_empty()).then(|| resolve_path(conf, v))
}

/// The engine URL's host and port: only http://HOST:PORT (the engine listens on plain HTTP,
/// on this machine).
fn engine_addr(url: &str) -> Result<(String, u16), String> {
    let uri: hyper::Uri = url.parse().map_err(|_| format!("engine.url: {url:?} is not a URL"))?;
    if uri.scheme_str() != Some("http") || uri.path_and_query().is_some_and(|p| p.as_str() != "/") {
        return Err(format!("engine.url: {url:?}: expected http://HOST:PORT"));
    }
    let host = uri.host().ok_or_else(|| format!("engine.url: {url:?} has no host"))?;
    let host = host.trim_start_matches('[').trim_end_matches(']').to_string();
    let port = uri.port_u16().ok_or_else(|| format!("engine.url: {url:?} has no port"))?;
    Ok((host, port))
}

pub fn load(path: &Path) -> Result<Config, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: cannot read: {e}", path.display()))?;
    load_text(path, &text)
}

pub fn load_text(path: &Path, text: &str) -> Result<Config, String> {
    let ps = path.display().to_string();
    let f: File = crate::yaml::parse(&ps, text)?;
    let listen: SocketAddr = f.listen.parse().map_err(|_| format!("{ps}: listen = {:?}: expected address:port", f.listen))?;
    for (k, v, lo, hi) in [
        ("max-body-mib", f.max_body_mib, 1, 4096),
        ("max-connections", f.max_connections, 1, 1_000_000),
        ("client-header-timeout-s", f.client_header_timeout_s, 1, 3600),
        ("hold-timeout-s", f.hold_timeout_s, 0, 86400),
        ("retry-after-s", f.retry_after_s, 1, 3600),
        ("engine.start-timeout-s", f.engine.start_timeout_s, 1, 86400),
        ("engine.stop-timeout-s", f.engine.stop_timeout_s, 1, 3600),
        ("engine.health-poll-ms", f.engine.health_poll_ms, 10, 10000),
        ("engine.restart-backoff-s", f.engine.restart_backoff_s, 0, 3600),
        ("mcp.max-jobs", f.mcp.max_jobs, 1, 1024),
        ("mcp.wait-seconds", f.mcp.wait_seconds, 0, 3600),
    ] {
        if v < lo || v > hi {
            return Err(format!("{ps}: {k} = {v}: must be in [{lo}, {hi}]"));
        }
    }
    let (engine_host, engine_port) = engine_addr(&f.engine.url).map_err(|e| format!("{ps}: {e}"))?;
    if f.engine.supervise && (f.engine.binary.is_empty() || f.engine.config.is_empty()) {
        return Err(format!("{ps}: engine.supervise: true needs binary and config"));
    }
    let models = f.models.0;
    for (name, s) in &models {
        if !s.high_quality.is_empty() {
            if s.high_quality == *name {
                return Err(format!("{ps}: models.{name}.high-quality names {name} itself"));
            }
            if models.iter().any(|(n, x)| *n == s.high_quality && !x.high_quality.is_empty()) {
                return Err(format!("{ps}: models.{name}.high-quality = {}, which has one of its own (one step only)", s.high_quality));
            }
        }
    }
    let origin = f.mcp.public_url.trim_end_matches('/');
    if !origin.is_empty() {
        let uri: hyper::Uri = origin.parse().map_err(|_| format!("{ps}: mcp.public-url must be an http(s) origin"))?;
        if !matches!(uri.scheme_str(), Some("http" | "https"))
            || uri.authority().is_none_or(|a| a.as_str().contains('@'))
            || uri.path_and_query().is_some_and(|pq| pq.as_str() != "/")
        {
            return Err(format!("{ps}: mcp.public-url must be an http(s) origin without credentials, path or query"));
        }
    }
    if f.mcp.enabled && f.mcp.store.is_empty() {
        return Err(format!("{ps}: mcp.store must not be empty when MCP is enabled"));
    }
    let tls = f.tls.map(|files| files.load(path)).transpose()?;
    if tls.as_ref().is_some_and(|t| t.listen == listen) {
        return Err(format!("{ps}: tls.listen must differ from listen"));
    }
    let mut cfg = Config {
        path: path.to_path_buf(),
        listen,
        tls,
        api_keys: Vec::new(),
        keys_file: opt_path(path, &f.keys_file),
        model_meta_file: opt_path(path, &f.model_meta_file),
        max_body_mib: f.max_body_mib,
        max_connections: f.max_connections,
        client_header_timeout_s: f.client_header_timeout_s,
        hold_timeout_s: f.hold_timeout_s,
        retry_after_s: f.retry_after_s,
        log_ring_lines: f.log_ring_lines,
        admin_loopback_only: f.admin_loopback_only,
        engine_binary: resolve_path(path, &f.engine.binary),
        engine_config: resolve_path(path, &f.engine.config),
        engine_host,
        engine_port,
        engine: f.engine,
        mcp_store: resolve_path(path, &f.mcp.store),
        mcp: f.mcp,
        models,
        routes: Vec::new(),
        loras: None,
        warnings: Vec::new(),
    };
    if let Some(p) = opt_path(path, &f.lora_profiles) {
        cfg.loras = Some(crate::loras::load(&p, opt_path(path, &f.lora_dir).as_deref())?);
    } else if !f.lora_dir.is_empty() {
        return Err(format!("{ps}: lora-dir is set but lora-profiles is not"));
    }
    for (name, s) in &cfg.models {
        for (key, profile) in [("lora-profile", &s.lora_profile), ("edit-lora-profile", &s.edit_lora_profile)] {
            if profile.is_empty() {
                continue;
            }
            let cat = cfg.loras.as_ref().ok_or_else(|| format!("{ps}: models.{name}.{key} needs lora-profiles"))?;
            cat.loras_of(cfg.lora_section(name), profile).map_err(|e| format!("{ps}: models.{name}.{key}: {e}"))?;
        }
        cfg.edit_lora(name).map_err(|e| format!("{ps}: models.{name}.{e}"))?;
        if let Some(b) = s.edit_ref_boost {
            if s.edit_lora.is_empty() && s.edit_lora_profile.is_empty() {
                return Err(format!("{ps}: models.{name}.edit-ref-boost needs edit-lora or edit-lora-profile"));
            }
            if !b.is_finite() || b < 0.0 {
                return Err(format!("{ps}: models.{name}.edit-ref-boost = {b}: must be a number >= 0"));
            }
        }
        if let Some(n) = s.enhance_steps {
            if !s.enhance {
                return Err(format!("{ps}: models.{name}.enhance-steps needs enhance = true"));
            }
            if !(1..=50).contains(&n) {
                return Err(format!("{ps}: models.{name}.enhance-steps = {n}: must be in [1, 50] (the engine runs four times as many, at most 200)"));
            }
        }
    }
    let (routes, warnings) = crate::routes::load(&cfg, f.routes).map_err(|e| format!("{ps}: {e}"))?;
    cfg.routes = routes;
    cfg.warnings.extend(warnings.into_iter().map(|w| format!("{ps}: {w}")));
    if let Some(p) = &cfg.keys_file {
        let t = std::fs::read_to_string(p).map_err(|e| format!("keys-file {}: {e}", p.display()))?;
        cfg.api_keys = t.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(String::from).collect();
        if cfg.api_keys.is_empty() {
            return Err(format!("keys-file {}: no key in it (leave keys-file empty for no keys)", p.display()));
        }
    }
    Ok(cfg)
}

/// `--print-config`: the settings as resolved, keys counted, never shown.
pub fn print_config(cfg: &Config) -> String {
    let mut s = String::new();
    let mut line = |k: &str, v: String| s += &format!("{k:<30} {v}\n");
    line("config", cfg.path.display().to_string());
    line("listen", cfg.listen.to_string());
    if let Some(tls) = &cfg.tls {
        line("tls.listen", tls.listen.to_string());
        line("tls.cert", tls.cert.display().to_string());
        line("tls.key", tls.key.display().to_string());
    }
    line(
        "keys-file",
        cfg.keys_file.as_ref().map(|p| format!("{} ({} keys)", p.display(), cfg.api_keys.len())).unwrap_or_else(|| "(none: open)".into()),
    );
    line(
        "lora-profiles",
        cfg.loras.as_ref().map(|c| format!("{} ({} sections)", c.path.display(), c.sections.len())).unwrap_or_default(),
    );
    line("engine.supervise", cfg.engine.supervise.to_string());
    line("engine.binary", cfg.engine_binary.display().to_string());
    line("engine.config", cfg.engine_config.display().to_string());
    line("engine.url", format!("http://{}:{}", cfg.engine_host, cfg.engine_port));
    line("engine.api-key-env", cfg.engine.api_key_env.clone());
    line("hold-timeout-s", cfg.hold_timeout_s.to_string());
    line("mcp.enabled", cfg.mcp.enabled.to_string());
    line("mcp.store", cfg.mcp_store.display().to_string());
    for (name, m) in &cfg.models {
        line(&format!("model {name}"), format!("{m:?}"));
    }
    for (id, r) in &cfg.routes {
        let what = if r.params.is_empty() { "(alias)".to_string() } else { Value::Object(r.params.clone()).to_string() };
        line(&format!("route {id}"), format!("{} {what}", r.model));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conf(text: &str) -> Result<Config, String> {
        load_text(Path::new("/tmp/gateway.yaml"), text)
    }

    #[test]
    fn config_defaults_and_the_engine_address() {
        let c = conf("listen: \"127.0.0.1:9000\"\nengine:\n  supervise: false\n  url: \"http://127.0.0.1:8123\"\n").unwrap();
        assert_eq!(c.listen.port(), 9000);
        assert_eq!((c.engine_host.as_str(), c.engine_port), ("127.0.0.1", 8123));
        assert_eq!(c.hold_timeout_s, 300);
        assert!(c.model("anything").listed);
        assert!(c.mcp.enabled);
        assert_eq!(c.mcp_store, PathBuf::from("/tmp/../runtime/mcp"));
        assert!(c.routes.is_empty());
    }

    #[test]
    fn config_refuses_unknown_keys_bad_values_and_half_an_engine() {
        let sup = "engine:\n  supervise: false\n";
        let err = |t: &str| conf(t).unwrap_err();
        assert!(err(&format!("lisen: x\n{sup}")).contains("unknown field `lisen`"));
        assert!(err(&format!("listen: nowhere\n{sup}")).contains("address:port"));
        assert!(err(&format!("max-body-mib: 0\n{sup}")).contains("[1, 4096]"));
        assert!(err("engine:\n  binary: x\n").contains("needs binary and config"));
        assert!(err("engine:\n  supervise: false\n  url: \"https://x:1\"\n").contains("http://HOST:PORT"));
        assert!(err("engine:\n  supervise: false\n  url: \"http://x:1/v1\"\n").contains("http://HOST:PORT"));
        assert!(err(&format!("{sup}models:\n  a:\n    listd: false\n")).contains("unknown field"));
        assert!(err(&format!("{sup}models:\n  a:\n    high-quality: a\n")).contains("itself"));
        assert!(err(&format!("{sup}models:\n  a:\n    high-quality: b\n  b:\n    high-quality: c\n")).contains("one step"));
        assert!(err(&format!("{sup}mcp:\n  public-url: \"http://u@h\"\n")).contains("origin"));
        assert!(err(&format!("lora-dir: x\n{sup}")).contains("lora-profiles"));
        // YAML's pitfalls: wrong types, a key twice, a model twice; the file, the place and the line.
        let e = err(&format!("{sup}max-body-mib: \"64\"\n"));
        assert!(e.starts_with("/tmp/gateway.yaml: max-body-mib: invalid type") && e.contains("line 3"), "{e}");
        assert!(err(&format!("{sup}keys-file: 0.5\n")).contains("a string"));
        assert!(err(&format!("{sup}admin-loopback-only: on\n")).contains("expected a boolean"));
        assert!(err("engine:\n  supervise: false\nengine:\n  supervise: false\n").contains("duplicate field `engine`"));
        let e = err(&format!("{sup}models:\n  a: {{}}\n  b: {{}}\n  a: {{}}\n"));
        assert!(e.contains("duplicate key `a`") && e.contains("line"), "{e}");
        assert!(err(&format!("{sup}models:\n  a:\n    capabilities-in: [text, 1]\n")).contains("a string"));
        assert!(err(&format!("{sup}routes: [a, b]\n")).contains("expected a mapping"));
    }

    #[test]
    fn config_keys_file_is_counted_never_printed() {
        let d = std::env::temp_dir().join(format!("gw-conf-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("keys"), "# keys\nk1\n\n k2 \n").unwrap();
        let c = load_text(&d.join("gateway.yaml"), "keys-file: keys\nengine:\n  supervise: false\n").unwrap();
        assert_eq!(c.api_keys, ["k1", "k2"]);
        let p = print_config(&c);
        assert!(p.contains("(2 keys)") && !p.contains("k1"), "{p}");
        std::fs::write(d.join("keys"), "# none\n").unwrap();
        assert!(load_text(&d.join("gateway.yaml"), "keys-file: keys\nengine:\n  supervise: false\n").unwrap_err().contains("no key"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// `edit-lora`: a LoRA of the model's entry, sent by its engine name, strength 1 unless
    /// given; `edit-lora-profile` the identity edit's default stack.
    #[test]
    fn config_edit_lora_and_its_profile() {
        let d = std::env::temp_dir().join(format!("gw-conf-edit-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("loras.yaml"),
            "krea2:\n  loras:\n    id: sub/example_edit_v2.safetensors\n    r: r.safetensors\n  profiles:\n    default: {r: 1}\n    edit: {r: 0.8}\n",
        )
        .unwrap();
        let base = "lora-profiles: loras.yaml\nlora-dir: .\nengine:\n  supervise: false\nmodels:\n";
        let load = |models: &str| load_text(&d.join("gateway.yaml"), &format!("{base}{models}"));
        let c = load("  krea2:\n    lora-profile: default\n    edit-lora: id\n    edit-lora-profile: edit\n  hq:\n    lora-section: krea2\n    edit-lora: \"id:0.5\"\n").unwrap();
        assert_eq!(c.edit_lora("krea2").unwrap(), Some(("sub/example_edit_v2".to_string(), 1.0)));
        assert_eq!(c.edit_lora("hq").unwrap(), Some(("sub/example_edit_v2".to_string(), 0.5)));
        assert_eq!(c.edit_lora("other").unwrap(), None);
        assert_eq!((c.default_profile("krea2", true), c.default_profile("krea2", false)), ("edit", "default"));
        assert_eq!(c.default_profile("hq", true), "");
        assert!(load("  krea2:\n    edit-lora: nope\n").unwrap_err().contains("not one of krea2's LoRAs"));
        assert!(load("  krea2:\n    edit-lora: \"id:x\"\n").unwrap_err().contains("not a number"));
        assert!(load("  krea2:\n    edit-lora: \"id:0\"\n").unwrap_err().contains("nonzero"));
        // edit-lora-profile works standalone (without edit-lora) to select the edit stack in loras.yaml.
        let c2 = load("  krea2:\n    lora-profile: default\n    edit-lora-profile: edit\n    edit-ref-boost: 2\n").unwrap();
        let m2 = c2.modes("krea2").unwrap();
        assert!((m2.identity_edit && m2.edit_lora.is_none() && m2.edit_ref_boost == Some(2.0)));
        assert!(load("  krea2:\n    edit-lora: id\n    edit-lora-profile: nope\n").unwrap_err().contains("unknown LoRA profile"));
        // edit-ref-boost and enhance.
        let c = load("  krea2:\n    edit-lora: id\n    edit-ref-boost: 2\n  kroma:\n    enhance: true\n    enhance-steps: 12\n").unwrap();
        let m = c.modes("krea2").unwrap();
        assert_eq!((m.identity_edit, m.edit_ref_boost, m.enhance), (true, Some(2.0), false));
        let m = c.modes("kroma").unwrap();
        assert_eq!((m.identity_edit, m.edit_lora.is_none(), m.enhance, m.enhance_steps), (false, true, true, Some(12)));
        assert!(load("  krea2:\n    edit-ref-boost: 2\n").unwrap_err().contains("needs edit-lora or edit-lora-profile"));
        assert!(load("  kroma:\n    enhance-steps: 12\n").unwrap_err().contains("needs enhance"));
        assert!(load("  kroma:\n    enhance: true\n    enhance-steps: 51\n").unwrap_err().contains("[1, 50]"));
        assert!(load("  kroma:\n    enhance: true\n    enhance-steps: 12.5\n").unwrap_err().contains("invalid type"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The checked-in conf/examples/gateway.yaml loads (the keys file is not in the tree; only its absence
    /// may fail).
    #[test]
    fn config_the_checked_in_gateway_yaml_loads() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../conf/examples/gateway.yaml");
        if let Err(e) = load(Path::new(path)) {
            assert!(e.contains("keys-file"), "{e}");
        }
    }
}
