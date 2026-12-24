//! radman-gateway: keys, route presets, LoRA profiles, MCP and logs in front of one upstream
//! Radiance engine, which it supervises (README.md).
//!
//!   radman-gateway [--config PATH] [--check] [--print-config] [--version]

use radman_gateway::{config, engine::Engine, gateway::Gateway, logs::Logs, server};
use std::path::{Path, PathBuf};

/// If `gateway_cfg` does not exist yet and a sibling `examples/` directory holds sample YAML
/// files (e.g. `conf/examples/*.yaml` in a fresh clone), copy any missing sample files into place.
fn seed_missing_configs(gateway_cfg: &Path) {
    if gateway_cfg.exists() {
        return;
    }
    let Some(dir) = gateway_cfg.parent() else { return };
    let examples = dir.join("examples");
    if !examples.is_dir() {
        return;
    }
    let _ = std::fs::create_dir_all(dir);
    for name in ["gateway.yaml", "radiance.yaml", "loras.yaml"] {
        let src = examples.join(name);
        let dst = if name == "gateway.yaml" { gateway_cfg.to_path_buf() } else { dir.join(name) };
        if src.is_file() && !dst.exists() {
            match std::fs::copy(&src, &dst) {
                Ok(_) => eprintln!("[gateway] created {} from {}", dst.display(), src.display()),
                Err(e) => eprintln!("[gateway] warning: could not copy {} to {}: {e}", src.display(), dst.display()),
            }
        }
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: radman-gateway [--config PATH] [--check] [--print-config] [--version]\n\
         \n  --config PATH     gateway.yaml (default: conf/gateway.yaml of the tree this executable was built in)\n  \
         --check           load the settings and the files they name, print the warnings, exit\n  \
         --print-config    the settings as resolved (keys counted, never shown)\n"
    );
    std::process::exit(2)
}

fn main() {
    let mut conf: Option<PathBuf> = None;
    let (mut check, mut print) = (false, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--config" => conf = Some(args.next().map(PathBuf::from).unwrap_or_else(|| usage())),
            "--check" => check = true,
            "--print-config" => print = true,
            "--version" => {
                println!("radman-gateway {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            _ => usage(),
        }
    }
    let path = conf.unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../conf/gateway.yaml")));
    seed_missing_configs(&path);
    let path = std::fs::canonicalize(&path).unwrap_or(path);
    let cfg = match config::load(&path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[gateway] {e}");
            std::process::exit(1)
        }
    };
    if print {
        print!("{}", config::print_config(&cfg));
        return;
    }
    for w in &cfg.warnings {
        eprintln!("[gateway] warning: {w}");
    }
    if check {
        let mut bad = false;
        if cfg.engine.supervise {
            for (what, p) in [("engine.binary", &cfg.engine_binary), ("engine.config", &cfg.engine_config)] {
                if !p.is_file() {
                    eprintln!("[gateway] {what} {} is not a file", p.display());
                    bad = true;
                }
            }
        }
        println!("{}: {} routes, {} models described, {}", path.display(), cfg.routes.len(), cfg.models.len(),
                 if bad { "not ready" } else { "ok" });
        std::process::exit(if bad { 1 } else { 0 });
    }

    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    rt.block_on(async move {
        let logs = Logs::new(cfg.log_ring_lines as usize);
        let listen = cfg.listen;
        let supervise = cfg.engine.supervise;
        let gw = Gateway::new(cfg, logs);
        for w in &gw.cfg().warnings {
            gw.log(&format!("warning: {w}"));
        }
        let listener = match tokio::net::TcpListener::bind(listen).await {
            Ok(l) => l,
            Err(e) => {
                gw.log(&format!("cannot listen on {listen}: {e}"));
                std::process::exit(1)
            }
        };
        let cfg = gw.cfg();
        let https = if let Some(tls) = &cfg.tls {
            match tokio::net::TcpListener::bind(tls.listen).await {
                Ok(l) => {
                    gw.log(&format!("HTTPS on {}", tls.listen));
                    Some(l)
                }
                Err(e) => {
                    gw.log(&format!("cannot listen on {} for HTTPS: {e}", tls.listen));
                    std::process::exit(1)
                }
            }
        } else {
            None
        };
        gw.log(&format!(
            "listening on {listen}: engine {} at http://{}:{}{}, {} routes",
            cfg.engine_binary.display(),
            cfg.engine_host,
            cfg.engine_port,
            if supervise { "" } else { " (not supervised)" },
            cfg.routes.len()
        ));
        let engine = if supervise { tokio::spawn(Engine::supervise(gw.clone())) } else { tokio::spawn(Engine::watch(gw.clone())) };
        let srv = tokio::spawn(server::serve(gw.clone(), listener, https));
        let mut hup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()).unwrap();
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        let mut int = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).unwrap();
        loop {
            tokio::select! {
                _ = hup.recv() => {
                    if let Err(e) = gw.reload().await { gw.log(&format!("reload refused: {e}")); }
                }
                _ = term.recv() => break,
                _ = int.recv() => break,
            }
        }
        gw.log("stopping");
        srv.abort();
        gw.shutting_down.store(true, std::sync::atomic::Ordering::SeqCst);
        if supervise {
            Engine::stop(&gw, "the gateway is stopping", true).await;
        }
        engine.abort();
        gw.log("stopped");
    });
}
