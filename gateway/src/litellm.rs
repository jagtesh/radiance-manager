//! LiteLLM-compatible model and MCP discovery for clients such as OpenClient.

use crate::{
    gateway::Gateway,
    mcp,
    server::{self, Resp},
};
use hyper::{body::Incoming, Method, Request, StatusCode};
use serde_json::{json, Value};
use std::{net::SocketAddr, sync::Arc};

pub(crate) enum Route {
    ModelInfo,
    McpServers,
    McpTools,
    McpCall,
}

impl Route {
    pub(crate) fn resolve(method: &Method, path: &str) -> Option<Self> {
        match (method, path) {
            (&Method::GET, "/model/info" | "/v1/model/info") => Some(Self::ModelInfo),
            // OpenClient appends these REST paths to its configured /v1 base URL.
            (&Method::GET, "/v1/mcp/server" | "/v1/v1/mcp/server") => Some(Self::McpServers),
            (&Method::GET, "/mcp-rest/tools/list" | "/v1/mcp-rest/tools/list") => {
                Some(Self::McpTools)
            }
            (&Method::POST, "/mcp-rest/tools/call" | "/v1/mcp-rest/tools/call") => {
                Some(Self::McpCall)
            }
            _ => None,
        }
    }

    pub(crate) async fn handle(
        self,
        m: Arc<Gateway>,
        req: Request<Incoming>,
        peer: SocketAddr,
    ) -> Resp {
        match self {
            Self::ModelInfo => model_info(&m),
            rest => mcp_rest(rest, m, req, peer).await,
        }
    }
}

/// LiteLLM-style discovery used by clients such as OpenClient to choose an inference endpoint:
/// every listed ID, as /v1/models has them.
fn model_info(m: &Gateway) -> Resp {
    let cfg = m.cfg();
    let routes = m.routes();
    let data: Vec<Value> = crate::listing::cards(m).iter().filter_map(|card| {
        let id = card["id"].as_str()?;
        let target = routes.target(&cfg, id);
        if target.decision_only {
            return Some(json!({"model_name": id, "model_info": {
                "mode": "decision", "supports_vision": cfg.model(&target.model).capabilities_in.iter().any(|s| s == "image"),
                "supported_output_modalities": ["decision"], "supported_endpoints": ["/v1/decide"]
            }}));
        }
        let base = card["parent"].as_str().unwrap_or(&target.model);
        let model = cfg.model(base);
        let (input, output) = (&model.capabilities_in, &model.capabilities_out);
        let image_output = output.iter().any(|modality| modality == "image");
        let mode = if image_output { "image_generation" } else { "chat" };
        let mut info = json!({
            "mode": mode,
            "supports_vision": input.iter().any(|modality| modality == "image"),
        });
        if mode == "chat" && model.supports_function_calling {
            info["supports_function_calling"] = json!(true);
        }
        if mode == "chat" && !model.reasoning_efforts.is_empty() {
            info["supports_reasoning"] = json!(true);
            info["supported_reasoning_efforts"] = json!(model.reasoning_efforts);
            info["default_reasoning_effort"] = card["default_reasoning_effort"].clone();
        }
        if !output.is_empty() {
            info["supported_output_modalities"] = json!(output);
        }
        // OpenClient uses image_generation plus supports_vision for dedicated image edits.
        if image_output && target.is_image_edit_preset() {
            info["supported_endpoints"] = json!(["/v1/images/edits"]);
        }
        Some(json!({ "model_name": id, "model_info": info }))
    }).collect();
    server::json_resp(StatusCode::OK, &json!({ "data": data }))
}

const REST_SERVER_ID: &str = "radiance-image";

async fn mcp_rest(route: Route, m: Arc<Gateway>, req: Request<Incoming>, peer: SocketAddr) -> Resp {
    let enabled = m.cfg().mcp.enabled;
    if matches!(route, Route::McpServers) {
        let servers = if enabled {
            json!([{
                "server_id": REST_SERVER_ID,
                "server_name": "Radiance Image",
                "description": "Generate and edit images using Radiance models.",
            }])
        } else {
            json!([])
        };
        return server::json_resp(StatusCode::OK, &servers);
    }
    if !enabled {
        return server::error(StatusCode::NOT_FOUND, "not_found_error", "MCP is disabled");
    }
    let opts = mcp::settings(&m);
    if !mcp::origin_allowed(req.headers(), &opts) {
        return server::error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "Origin is not the configured [mcp] public-url",
        );
    }
    if matches!(route, Route::McpTools) {
        if server::query_param(req.uri().query(), "server_id")
            .is_some_and(|id| id != REST_SERVER_ID)
        {
            return server::error(
                StatusCode::NOT_FOUND,
                "not_found_error",
                "Unknown MCP server",
            );
        }
        return server::json_resp(StatusCode::OK, &mcp::catalog(&m).tools());
    }
    let (_, body) = match server::read_body(&m, req).await {
        Ok(request) => request,
        Err(response) => return response,
    };
    let params: Value = match serde_json::from_slice(&body) {
        Ok(params) => params,
        Err(_) => {
            return server::error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "Expected a JSON object",
            )
        }
    };
    match params["server_id"].as_str() {
        Some(REST_SERVER_ID) => {}
        Some(_) => {
            return server::error(
                StatusCode::NOT_FOUND,
                "not_found_error",
                "Unknown MCP server",
            )
        }
        None => {
            return server::error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "server_id is required",
            )
        }
    }
    match mcp::call_tool(&m, &params, opts, peer).await {
        Ok(result) => server::json_resp(StatusCode::OK, &result),
        Err(message) => server::error(StatusCode::BAD_REQUEST, "invalid_request_error", message),
    }
}
