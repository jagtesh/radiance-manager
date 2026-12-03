//! GET /metrics: the gateway's own state in Prometheus text. The engine keeps its own /metrics,
//! reached as /upstream/engine/metrics.

use crate::engine::State;
use crate::gateway::Gateway;
use std::fmt::Write;

pub fn render(gw: &Gateway) -> String {
    let mut o = String::new();
    let head = |o: &mut String, name: &str, kind: &str, help: &str| {
        let _ = writeln!(o, "# HELP {name} {help}\n# TYPE {name} {kind}");
    };
    head(&mut o, "radman_gateway_up", "gauge", "1 while the gateway serves.");
    let _ = writeln!(o, "radman_gateway_up 1");
    let (state, starts, in_flight, held) = {
        let i = gw.engine.inner.lock().unwrap();
        (i.state, i.starts, i.in_flight, i.held)
    };
    head(&mut o, "radman_gateway_engine_state", "gauge", "1 for the engine's state as the gateway sees it.");
    for s in [State::Stopped, State::Starting, State::Ready, State::Stopping] {
        let _ = writeln!(o, "radman_gateway_engine_state{{state=\"{}\"}} {}", s.name(), u8::from(s == state));
    }
    head(&mut o, "radman_gateway_engine_starts_total", "counter", "Starts of the engine under this gateway.");
    let _ = writeln!(o, "radman_gateway_engine_starts_total {starts}");
    head(&mut o, "radman_gateway_in_flight", "gauge", "Requests passed to the engine or held, not finished.");
    let _ = writeln!(o, "radman_gateway_in_flight {in_flight}");
    head(&mut o, "radman_gateway_held", "gauge", "Requests held while the engine does not answer /health.");
    let _ = writeln!(o, "radman_gateway_held {held}");
    o
}
