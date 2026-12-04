//! radman's gateway (README.md): the library behind the `radman-gateway` binary, split so the
//! integration tests and the fake engine share it.
pub mod config;
pub mod engine;
pub mod gateway;
pub mod images;
mod litellm;
pub mod listing;
pub mod logs;
pub mod loras;
pub mod mcp;
pub mod metrics;
pub mod routes;
pub mod routing;
pub mod server;
pub mod yaml;
