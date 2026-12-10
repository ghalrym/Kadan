use crate::config::{normalize_host, save_config, DesktopConfig, RunMode, SavedServer};
use axum::body::Body;
use axum::extract::ws::{Message as AxumWsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{FromRequestParts, Request, State};
use axum::http::{header, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message as TungsteniteMessage;
use url::Url;
use uuid::Uuid;

/// Preferred loopback port on phones so the WebView keeps a stable origin (and `localStorage`)
/// across OS app restarts, falling back to an ephemeral port if occupied.
const PREFERRED_MOBILE_PROXY_PORT: u16 = 47291;
const MOBILE_SERVERS_FILE: &str = "mobile-servers.json";
const MOBILE_TOKENS_FILE: &str = "mobile-tokens.json";

#[derive(Clone)]
pub enum AssetSource {
    #[cfg(mobile)]
    TauriResolver(Arc<tauri::AppHandle>),
    #[cfg(test)]
    StaticMap(Arc<HashMap<String, Vec<u8>>>),
}

impl AssetSource {
    fn get_bytes(&self, rel_path: &str) -> Option<Vec<u8>> {
        let normalized = rel_path.trim_start_matches('/');
        let key = if normalized.is_empty() {
            "index.html"
        } else {
            normalized
        };
        match self {
            #[cfg(mobile)]
            Self::TauriResolver(handle) => {
                let resolver = handle.asset_resolver();
                resolver
                    .get(key.to_string())
                    .or_else(|| resolver.get(format!("/{key}")))
                    .map(|asset| asset.bytes)
            }
            #[cfg(test)]
            Self::StaticMap(map) => map.get(key).cloned(),
        }
    }
}

#[derive(Clone)]
pub struct MobileProxyState {
    data_dir: PathBuf,
    platform_os: &'static str,
    config: Arc<RwLock<DesktopConfig>>,
    tokens: Arc<RwLock<HashMap<String, String>>>,
    resolved_upstreams: Arc<RwLock<HashMap<String, String>>>,
    pending_pair_uri: Arc<Mutex<Option<String>>>,
    client: reqwest::Client,
    probe_client: reqwest::Client,
    assets: AssetSource,
}

impl MobileProxyState {
    pub fn new(data_dir: PathBuf, platform_os: &'static str, assets: AssetSource) -> Self {
        let config = load_mobile_config(&data_dir);
        let tokens = load_mobile_tokens(&data_dir);
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(120))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("mobile reqwest client");
        let probe_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(4))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("mobile probe client");
        Self {
            data_dir,
            platform_os,
            config: Arc::new(RwLock::new(config)),
            tokens: Arc::new(RwLock::new(tokens)),
            resolved_upstreams: Arc::new(RwLock::new(HashMap::new())),
            pending_pair_uri: Arc::new(Mutex::new(None)),
            client,
            probe_client,
            assets,
        }
    }

    pub fn set_pending_pair_uri(&self, uri: String) {
        if let Ok(mut guard) = self.pending_pair_uri.lock() {
            *guard = Some(uri);
        }
    }

    pub fn take_pending_pair_uri(&self) -> Option<String> {
        self.pending_pair_uri
            .lock()
            .ok()
            .and_then(|mut guard| guard.take())
    }

    fn config_path(&self) -> PathBuf {
        self.data_dir.join(MOBILE_SERVERS_FILE)
    }

    fn tokens_path(&self) -> PathBuf {
        self.data_dir.join(MOBILE_TOKENS_FILE)
    }

    fn current_config(&self) -> DesktopConfig {
        self.config
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_else(|_| default_mobile_config())
    }

    fn active_candidates(&self) -> Vec<String> {
        let cfg = self.current_config();
        let active = cfg.active_host.trim().to_string();
        if active.is_empty() {
            return Vec::new();
        }
        let mut out = vec![active.clone()];
        if let Some(saved) = cfg.saved_servers.iter().find(|item| item.host == active) {
            if let Some(fallback) = &saved.fallback_host {
                let fb = fallback.trim();
                if !fb.is_empty() && !out.iter().any(|existing| existing == fb) {
                    out.push(fb.to_string());
                }
            }
        }
        out
    }

    fn token_for_host(&self, host: &str) -> Option<String> {
        let tokens = self.tokens.read().ok()?;
        if let Some(tok) = tokens.get(host) {
            return Some(tok.clone());
        }
        let cfg = self.current_config();
        if let Some(saved) = cfg
            .saved_servers
            .iter()
            .find(|item| item.host == host || item.fallback_host.as_deref() == Some(host))
        {
            if let Some(tok) = tokens.get(&saved.host) {
                return Some(tok.clone());
            }
            if let Some(fb) = &saved.fallback_host {
                if let Some(tok) = tokens.get(fb) {
                    return Some(tok.clone());
                }
            }
        }
        None
    }

    fn store_token_for_hosts(&self, hosts: &[String], token: &str) -> Result<(), String> {
        let mut map = self
            .tokens
            .write()
            .map_err(|_| "Token store lock poisoned".to_string())?;
        for host in hosts {
            let trimmed = host.trim();
            if !trimmed.is_empty() {
                map.insert(trimmed.to_string(), token.to_string());
            }
        }
        persist_mobile_tokens(&self.tokens_path(), &map)
    }

    fn remove_tokens_for_hosts(&self, hosts: &[String]) {
        if let Ok(mut map) = self.tokens.write() {
            for host in hosts {
                map.remove(host);
            }
            let _ = persist_mobile_tokens(&self.tokens_path(), &map);
        }
    }

    fn cached_upstream(&self, active_host: &str) -> Option<String> {
        self.resolved_upstreams
            .read()
            .ok()
            .and_then(|map| map.get(active_host).cloned())
    }

    fn remember_upstream(&self, active_host: &str, resolved: &str) {
        if let Ok(mut map) = self.resolved_upstreams.write() {
            map.insert(active_host.to_string(), resolved.to_string());
        }
    }

    fn clear_resolved_upstreams(&self) {
        if let Ok(mut map) = self.resolved_upstreams.write() {
            map.clear();
        }
    }

    async fn probe_host(&self, host: &str) -> Result<(Option<String>, Option<String>, u64), String> {
        let health_url = format!("{}/kadan/api/health", host.trim_end_matches('/'));
        let started = Instant::now();
        let resp = self
            .probe_client
            .get(&health_url)
            .send()
            .await
            .map_err(|err| format!("Could not reach {host}: {err}"))?;
        let latency_ms = started.elapsed().as_millis() as u64;
        if !resp.status().is_success() {
            return Err(format!("Server returned HTTP {}", resp.status().as_u16()));
        }
        let body = resp
            .json::<serde_json::Value>()
            .await
            .unwrap_or_else(|_| serde_json::json!({}));
        let version = body
            .get("version")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        let app = body
            .get("app")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);
        Ok((version, app, latency_ms))
    }

    async fn resolve_reachable_upstream(&self) -> Result<String, String> {
        let candidates = self.active_candidates();
        let Some(primary) = candidates.first().cloned() else {
            return Err("No computer is connected yet.".to_string());
        };
        if let Some(cached) = self.cached_upstream(&primary) {
            if self.probe_host(&cached).await.is_ok() {
                return Ok(cached);
            }
        }
        let mut last_err = "Can't connect to that computer.".to_string();
        for candidate in &candidates {
            match self.probe_host(candidate).await {
                Ok(_) => {
                    self.remember_upstream(&primary, candidate);
                    return Ok(candidate.clone());
                }
                Err(err) => last_err = err,
            }
        }
        Err(last_err)
    }

    fn preferred_upstream_without_probe(&self) -> Option<String> {
        let candidates = self.active_candidates();
        let primary = candidates.first()?;
        self.cached_upstream(primary)
            .or_else(|| Some(primary.clone()))
    }
}

fn default_mobile_config() -> DesktopConfig {
    DesktopConfig {
        mode: Some(RunMode::Connect),
        active_host: String::new(),
        saved_servers: Vec::new(),
    }
}

fn load_mobile_config(data_dir: &Path) -> DesktopConfig {
    let path = data_dir.join(MOBILE_SERVERS_FILE);
    let Ok(raw) = fs::read_to_string(path) else {
        return default_mobile_config();
    };
    let mut cfg = serde_json::from_str::<DesktopConfig>(&raw).unwrap_or_else(|_| default_mobile_config());
    cfg.mode = Some(RunMode::Connect);
    cfg
}

fn load_mobile_tokens(data_dir: &Path) -> HashMap<String, String> {
    let path = data_dir.join(MOBILE_TOKENS_FILE);
    let Ok(raw) = fs::read_to_string(path) else {
        return HashMap::new();
    };
    serde_json::from_str::<HashMap<String, String>>(&raw).unwrap_or_default()
}

fn persist_mobile_tokens(path: &Path, tokens: &HashMap<String, String>) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|err| format!("Could not create data folder: {err}"))?;
    }
    let payload =
        serde_json::to_string(tokens).map_err(|err| format!("Could not serialize tokens: {err}"))?;
    fs::write(path, payload).map_err(|err| format!("Could not save mobile sign-in: {err}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

pub fn inject_mobile_client_script(html: &[u8], platform_os: &str) -> Vec<u8> {
    let script = format!(
        "<script>window.__KADAN_CLIENT__={{\"platform\":\"mobile\",\"os\":{},\"canHost\":false,\"canRunWork\":false,\"canSelfUpdate\":false,\"canPickLocalFolder\":false,\"canManageConnections\":true}};</script>",
        serde_json::to_string(platform_os).unwrap_or_else(|_| "\"ios\"".to_string())
    );
    let text = String::from_utf8_lossy(html);
    if let Some(pos) = text.find("<head>") {
        let insert_at = pos + "<head>".len();
        let mut out = String::with_capacity(text.len() + script.len());
        out.push_str(&text[..insert_at]);
        out.push_str(&script);
        out.push_str(&text[insert_at..]);
        return out.into_bytes();
    }
    let mut out = String::with_capacity(text.len() + script.len());
    out.push_str(&script);
    out.push_str(&text);
    out.into_bytes()
}

pub async fn start_mobile_loopback_proxy(
    data_dir: PathBuf,
    platform_os: &'static str,
    assets: AssetSource,
) -> Result<(SocketAddr, MobileProxyState), String> {
    let state = MobileProxyState::new(data_dir, platform_os, assets);
    let app = mobile_router(state.clone());

    let listener = match TcpListener::bind(("127.0.0.1", PREFERRED_MOBILE_PROXY_PORT)).await {
        Ok(bound) => bound,
        Err(_) => TcpListener::bind(("127.0.0.1", 0))
            .await
            .map_err(|err| format!("Could not bind local proxy: {err}"))?,
    };
    let addr = listener
        .local_addr()
        .map_err(|err| format!("Could not read proxy address: {err}"))?;

    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            eprintln!("Kadan mobile loopback proxy stopped: {err}");
        }
    });

    Ok((addr, state))
}

pub fn mobile_router(state: MobileProxyState) -> Router {
    Router::new()
        .route("/__kadan_desktop__/config", get(get_config).put(put_config))
        .route("/__kadan_desktop__/connection", get(get_connection))
        .route("/__kadan_desktop__/test", post(test_connection))
        .route("/__kadan_desktop__/mobile-login", post(mobile_login))
        .route("/__kadan_desktop__/mobile-logout", post(mobile_logout))
        .route("/__kadan_desktop__/pair-redeem", post(pair_redeem))
        .route("/__kadan_desktop__/pending-pair", get(pending_pair))
        .route("/kadan/{*path}", any(proxy_upstream))
        .route("/tsuchi/{*path}", any(proxy_upstream))
        .route("/hikari/{*path}", any(proxy_upstream))
        .route("/.well-known/{*path}", any(proxy_upstream))
        .fallback(get(serve_frontend))
        .with_state(state)
}

async fn get_config(State(state): State<MobileProxyState>) -> Json<DesktopConfig> {
    Json(state.current_config())
}

async fn put_config(
    State(state): State<MobileProxyState>,
    Json(mut next): Json<DesktopConfig>,
) -> Response {
    next.mode = Some(RunMode::Connect);
    let saved = match save_config(&state.config_path(), next) {
        Ok(cfg) => cfg,
        Err(detail) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "detail": detail })),
            )
                .into_response();
        }
    };
    if let Ok(mut guard) = state.config.write() {
        *guard = saved.clone();
    }
    state.clear_resolved_upstreams();
    Json(saved).into_response()
}

#[derive(Deserialize)]
struct TestServerPayload {
    host: String,
}

#[derive(Serialize)]
struct ServerTestResult {
    ok: bool,
    message: String,
    version: Option<String>,
    app: Option<String>,
    latency_ms: Option<u64>,
}

async fn test_connection(
    State(state): State<MobileProxyState>,
    Json(payload): Json<TestServerPayload>,
) -> Json<ServerTestResult> {
    let normalized = match normalize_host(&payload.host) {
        Ok(host) => host,
        Err(message) => {
            return Json(ServerTestResult {
                ok: false,
                message,
                version: None,
                app: None,
                latency_ms: None,
            });
        }
    };
    match state.probe_host(&normalized).await {
        Ok((version, app, latency_ms)) => Json(ServerTestResult {
            ok: true,
            message: String::new(),
            version,
            app,
            latency_ms: Some(latency_ms),
        }),
        Err(message) => Json(ServerTestResult {
            ok: false,
            message,
            version: None,
            app: None,
            latency_ms: None,
        }),
    }
}

#[derive(Serialize)]
struct MobileConnectionStatus {
    mode: RunMode,
    active_host: String,
    server_state: &'static str,
    detail: String,
    work_local_ready: bool,
    local_active_runs: usize,
    dirty_sync_pending: bool,
}

async fn get_connection(State(state): State<MobileProxyState>) -> Json<MobileConnectionStatus> {
    let cfg = state.current_config();
    let active_host = cfg.active_host.trim().to_string();
    if active_host.is_empty() {
        return Json(MobileConnectionStatus {
            mode: RunMode::Connect,
            active_host,
            server_state: "disconnected",
            detail: String::new(),
            work_local_ready: false,
            local_active_runs: 0,
            dirty_sync_pending: false,
        });
    }
    match state.resolve_reachable_upstream().await {
        Ok(_) => Json(MobileConnectionStatus {
            mode: RunMode::Connect,
            active_host,
            server_state: "connected",
            detail: String::new(),
            work_local_ready: false,
            local_active_runs: 0,
            dirty_sync_pending: false,
        }),
        Err(detail) => Json(MobileConnectionStatus {
            mode: RunMode::Connect,
            active_host,
            server_state: "disconnected",
            detail,
            work_local_ready: false,
            local_active_runs: 0,
            dirty_sync_pending: false,
        }),
    }
}

#[derive(Deserialize)]
struct MobileLoginPayload {
    password: String,
    label: Option<String>,
}

async fn mobile_login(
    State(state): State<MobileProxyState>,
    Json(payload): Json<MobileLoginPayload>,
) -> Response {
    let upstream = match state.resolve_reachable_upstream().await {
        Ok(url) => url,
        Err(detail) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({ "detail": detail, "code": "network" })),
            )
                .into_response();
        }
    };
    let endpoint = format!("{}/kadan/api/auth/mobile-login", upstream.trim_end_matches('/'));
    let mut body = serde_json::json!({ "password": payload.password });
    if let Some(label) = payload.label {
        if !label.trim().is_empty() {
            body["label"] = serde_json::Value::String(label);
        }
    }
    let resp = match state
        .client
        .post(&endpoint)
        .header("X-Kadan-Mobile-Platform", state.platform_os)
        .json(&body)
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({
                    "detail": format!("Can't reach that computer: {err}"),
                    "code": "network"
                })),
            )
                .into_response();
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let json = resp
        .json::<serde_json::Value>()
        .await
        .unwrap_or_else(|_| serde_json::json!({ "detail": "Unexpected response from Kadan." }));
    if !status.is_success() {
        return (status, Json(json)).into_response();
    }
    let Some(token) = json.get("token").and_then(|v| v.as_str()) else {
        return (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "detail": "Kadan did not return a mobile sign-in." })),
        )
            .into_response();
    };
    let hosts = state.active_candidates();
    if let Err(detail) = state.store_token_for_hosts(&hosts, token) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "detail": detail })),
        )
            .into_response();
    }
    Json(serde_json::json!({
        "configured": json.get("configured").and_then(|v| v.as_bool()).unwrap_or(true),
        "authenticated": json.get("authenticated").and_then(|v| v.as_bool()).unwrap_or(true),
        "is_local": false,
        "can_setup": false,
        "session_id": json.get("session_id").cloned().unwrap_or(serde_json::Value::Null),
        "password_updated_at": json.get("password_updated_at").cloned().unwrap_or(serde_json::Value::Null),
    }))
    .into_response()
}

async fn mobile_logout(State(state): State<MobileProxyState>) -> Json<serde_json::Value> {
    let hosts = state.active_candidates();
    if let Some(upstream) = state.preferred_upstream_without_probe() {
        if let Some(token) = state.token_for_host(&upstream) {
            let endpoint = format!("{}/kadan/api/auth/logout", upstream.trim_end_matches('/'));
            let _ = state
                .client
                .post(&endpoint)
                .header(header::AUTHORIZATION, format!("Bearer {token}"))
                .header("X-Kadan-Mobile-Platform", state.platform_os)
                .send()
                .await;
        }
    }
    state.remove_tokens_for_hosts(&hosts);
    Json(serde_json::json!({ "ok": true }))
}

#[derive(Deserialize)]
struct PairRedeemPayload {
    host_name: Option<String>,
    tailscale_url: Option<String>,
    lan_url: Option<String>,
    code: String,
}

async fn pair_redeem(
    State(state): State<MobileProxyState>,
    Json(payload): Json<PairRedeemPayload>,
) -> Response {
    let mut candidates = Vec::new();
    let tailscale_clean = payload
        .tailscale_url
        .as_deref()
        .and_then(|raw| normalize_host(raw).ok());
    let lan_clean = payload
        .lan_url
        .as_deref()
        .and_then(|raw| normalize_host(raw).ok());

    if let Some(ts) = &tailscale_clean {
        candidates.push(ts.clone());
    }
    if let Some(lan) = &lan_clean {
        if !candidates.iter().any(|item| item == lan) {
            candidates.push(lan.clone());
        }
    }
    if candidates.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "detail": "That pairing link is missing a computer address.",
                "code": "invalid_pairing_code"
            })),
        )
            .into_response();
    }

    let mut reachable: Option<String> = None;
    let mut last_err = String::new();
    for candidate in &candidates {
        match state.probe_host(candidate).await {
            Ok(_) => {
                reachable = Some(candidate.clone());
                break;
            }
            Err(err) => last_err = err,
        }
    }
    let Some(target) = reachable else {
        let hint = if tailscale_clean.is_some() {
            "Can't reach that computer. Make sure Tailscale is turned on on your phone or connect to the same Wi-Fi network."
        } else {
            "Can't reach that computer. Make sure your phone is on the same Wi-Fi network and your computer is awake."
        };
        return (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({
                "detail": format!("{hint} ({last_err})"),
                "code": "network"
            })),
        )
            .into_response();
    };

    let endpoint = format!("{}/kadan/api/auth/pair/redeem", target.trim_end_matches('/'));
    let resp = match state
        .client
        .post(&endpoint)
        .header("X-Kadan-Mobile-Platform", state.platform_os)
        .json(&serde_json::json!({ "code": payload.code }))
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({
                    "detail": format!("Can't reach that computer: {err}"),
                    "code": "network"
                })),
            )
                .into_response();
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let json = resp
        .json::<serde_json::Value>()
        .await
        .unwrap_or_else(|_| serde_json::json!({ "detail": "Unexpected response from Kadan." }));
    if !status.is_success() {
        return (status, Json(json)).into_response();
    }
    let Some(token) = json.get("token").and_then(|v| v.as_str()) else {
        return (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "detail": "Kadan did not return a mobile sign-in." })),
        )
            .into_response();
    };

    let primary = tailscale_clean
        .clone()
        .or_else(|| lan_clean.clone())
        .unwrap_or_else(|| target.clone());
    let fallback = match (&tailscale_clean, &lan_clean) {
        (Some(ts), Some(lan)) if ts != lan => Some(lan.clone()),
        _ => None,
    };
    let label = payload
        .host_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            primary
                .trim_start_matches("https://")
                .trim_start_matches("http://")
                .to_string()
        });

    let mut cfg = state.current_config();
    cfg.mode = Some(RunMode::Connect);
    cfg.active_host = primary.clone();
    if let Some(existing) = cfg.saved_servers.iter_mut().find(|srv| {
        srv.host == primary
            || (fallback.is_some() && srv.host == fallback.as_deref().unwrap_or(""))
    }) {
        existing.host = primary.clone();
        existing.fallback_host = fallback.clone();
        existing.label = label.clone();
    } else {
        cfg.saved_servers.push(SavedServer {
            id: Uuid::new_v4().to_string(),
            label: label.clone(),
            host: primary.clone(),
            fallback_host: fallback.clone(),
        });
    }
    let saved = match save_config(&state.config_path(), cfg) {
        Ok(cfg) => cfg,
        Err(detail) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "detail": detail })),
            )
                .into_response();
        }
    };
    if let Ok(mut guard) = state.config.write() {
        *guard = saved;
    }
    state.clear_resolved_upstreams();
    state.remember_upstream(&primary, &target);
    let mut token_hosts = vec![primary.clone()];
    if let Some(fb) = fallback {
        token_hosts.push(fb);
    }
    if let Err(detail) = state.store_token_for_hosts(&token_hosts, token) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "detail": detail })),
        )
            .into_response();
    }

    Json(serde_json::json!({
        "configured": json.get("configured").and_then(|v| v.as_bool()).unwrap_or(true),
        "authenticated": json.get("authenticated").and_then(|v| v.as_bool()).unwrap_or(true),
        "is_local": false,
        "can_setup": false,
        "session_id": json.get("session_id").cloned().unwrap_or(serde_json::Value::Null),
        "password_updated_at": json.get("password_updated_at").cloned().unwrap_or(serde_json::Value::Null),
        "active_host": primary,
        "label": label,
    }))
    .into_response()
}

async fn pending_pair(State(state): State<MobileProxyState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({ "uri": state.take_pending_pair_uri() }))
}

fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name,
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "host"
            | "content-length"
    )
}

fn upstream_origin(base: &str) -> Option<String> {
    let parsed = Url::parse(base).ok()?;
    let host = parsed.host_str()?;
    let origin = match parsed.port() {
        Some(port) => format!("{}://{host}:{port}", parsed.scheme()),
        None => format!("{}://{host}", parsed.scheme()),
    };
    Some(origin)
}

async fn proxy_upstream(
    State(state): State<MobileProxyState>,
    req: Request,
) -> Response {
    let (mut parts, body) = req.into_parts();
    let path_and_query = parts
        .uri
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| parts.uri.path().to_string());

    let Some(upstream) = state.preferred_upstream_without_probe() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "detail": "Connect to a computer running Kadan first.",
                "code": "network"
            })),
        )
            .into_response();
    };

    if let Ok(ws_upgrade) = WebSocketUpgrade::from_request_parts(&mut parts, &state).await {
        let token = state.token_for_host(&upstream);
        let ws_target = http_to_ws_url(&upstream, &path_and_query);
        let platform_os = state.platform_os;
        let origin = upstream_origin(&upstream);
        return ws_upgrade
            .on_upgrade(move |socket| async move {
                relay_mobile_websocket(socket, ws_target, token, origin, platform_os).await;
            })
            .into_response();
    }

    let method = parts.method.clone();
    let incoming_headers = parts.headers.clone();
    let body_bytes = match axum::body::to_bytes(body, 120 * 1024 * 1024).await {
        Ok(bytes) => bytes,
        Err(err) => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(serde_json::json!({ "detail": format!("Request body error: {err}") })),
            )
                .into_response();
        }
    };

    let primary_response = send_proxied_request(
        &state,
        &upstream,
        &path_and_query,
        &method,
        &incoming_headers,
        &body_bytes,
    )
    .await;

    let response = match primary_response {
        Ok(resp) => resp,
        Err(first_err) => {
            // Try automatic failover to any alternate address (e.g. Tailscale <-> LAN).
            match state.resolve_reachable_upstream().await {
                Ok(alt) if alt != upstream => {
                    match send_proxied_request(
                        &state,
                        &alt,
                        &path_and_query,
                        &method,
                        &incoming_headers,
                        &body_bytes,
                    )
                    .await
                    {
                        Ok(resp) => resp,
                        Err(err) => {
                            return (
                                StatusCode::BAD_GATEWAY,
                                Json(serde_json::json!({
                                    "detail": format!("Could not reach Kadan: {err}"),
                                    "code": "network"
                                })),
                            )
                                .into_response();
                        }
                    }
                }
                _ => {
                    return (
                        StatusCode::BAD_GATEWAY,
                        Json(serde_json::json!({
                            "detail": format!("Could not reach Kadan: {first_err}"),
                            "code": "network"
                        })),
                    )
                        .into_response();
                }
            }
        }
    };

    let status =
        StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut builder = Response::builder().status(status);
    for (name, value) in response.headers() {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop(&lower) || lower == "set-cookie" {
            continue;
        }
        if let (Ok(hname), Ok(hval)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) {
            builder = builder.header(hname, hval);
        }
    }
    let stream = response.bytes_stream();
    builder
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
}

async fn send_proxied_request(
    state: &MobileProxyState,
    upstream: &str,
    path_and_query: &str,
    method: &axum::http::Method,
    incoming_headers: &axum::http::HeaderMap,
    body_bytes: &bytes::Bytes,
) -> Result<reqwest::Response, reqwest::Error> {
    let target_url = format!("{}{}", upstream.trim_end_matches('/'), path_and_query);
    let req_method = reqwest::Method::from_bytes(method.as_str().as_bytes())
        .unwrap_or(reqwest::Method::GET);
    let mut req_builder = state.client.request(req_method, &target_url);
    let origin = upstream_origin(upstream);

    for (name, value) in incoming_headers {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop(&lower)
            || lower == "authorization"
            || lower == "cookie"
            || lower == "x-kadan-local-token"
            || lower == "x-kadan-desktop-version"
            || lower == "x-kadan-desktop-can-update"
        {
            continue;
        }
        if lower == "origin" {
            if let Some(ref up_origin) = origin {
                req_builder = req_builder.header("origin", up_origin.as_str());
            }
            continue;
        }
        if lower == "referer" {
            continue;
        }
        if let Ok(val) = value.to_str() {
            req_builder = req_builder.header(name.as_str(), val);
        }
    }

    req_builder = req_builder.header("X-Kadan-Mobile-Platform", state.platform_os);
    if let Some(token) = state.token_for_host(upstream) {
        req_builder = req_builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    if !body_bytes.is_empty() {
        req_builder = req_builder.body(body_bytes.clone());
    }
    req_builder.send().await
}

fn http_to_ws_url(upstream: &str, path_and_query: &str) -> String {
    let base = upstream.trim_end_matches('/');
    let ws_base = if let Some(rest) = base.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = base.strip_prefix("http://") {
        format!("ws://{rest}")
    } else {
        format!("ws://{base}")
    };
    format!("{ws_base}{path_and_query}")
}

async fn relay_mobile_websocket(
    client_ws: WebSocket,
    ws_url: String,
    token: Option<String>,
    origin: Option<String>,
    platform_os: &'static str,
) {
    let Ok(mut req) = ws_url.into_client_request() else {
        return;
    };
    if let Some(tok) = token {
        if let Ok(val) = HeaderValue::from_str(&format!("Bearer {tok}")) {
            req.headers_mut().insert(header::AUTHORIZATION, val);
        }
    }
    if let Some(orig) = origin {
        if let Ok(val) = HeaderValue::from_str(&orig) {
            req.headers_mut().insert(header::ORIGIN, val);
        }
    }
    if let Ok(val) = HeaderValue::from_str(platform_os) {
        req.headers_mut()
            .insert(HeaderName::from_static("x-kadan-mobile-platform"), val);
    }
    let Ok((upstream_ws, _)) = tokio_tungstenite::connect_async(req).await else {
        return;
    };
    let (mut c_tx, mut c_rx) = client_ws.split();
    let (mut u_tx, mut u_rx) = upstream_ws.split();

    let c2u = async {
        while let Some(Ok(msg)) = c_rx.next().await {
            let mapped = match msg {
                AxumWsMessage::Text(t) => TungsteniteMessage::Text(t.to_string().into()),
                AxumWsMessage::Binary(b) => TungsteniteMessage::Binary(b),
                AxumWsMessage::Ping(p) => TungsteniteMessage::Ping(p),
                AxumWsMessage::Pong(p) => TungsteniteMessage::Pong(p),
                AxumWsMessage::Close(_) => break,
            };
            if u_tx.send(mapped).await.is_err() {
                break;
            }
        }
    };
    let u2c = async {
        while let Some(Ok(msg)) = u_rx.next().await {
            let mapped = match msg {
                TungsteniteMessage::Text(t) => AxumWsMessage::Text(t.to_string().into()),
                TungsteniteMessage::Binary(b) => AxumWsMessage::Binary(b),
                TungsteniteMessage::Ping(p) => AxumWsMessage::Ping(p),
                TungsteniteMessage::Pong(p) => AxumWsMessage::Pong(p),
                TungsteniteMessage::Close(_) => break,
                TungsteniteMessage::Frame(_) => continue,
            };
            if c_tx.send(mapped).await.is_err() {
                break;
            }
        }
    };
    tokio::select! {
        _ = c2u => {}
        _ = u2c => {}
    }
}

async fn serve_frontend(State(state): State<MobileProxyState>, req: Request) -> Response {
    let raw_path = req.uri().path().trim_start_matches('/');
    let rel_path = if raw_path.is_empty() {
        "index.html"
    } else {
        raw_path
    };
    if rel_path.contains("..") {
        return StatusCode::BAD_REQUEST.into_response();
    }

    let (resolved_path, bytes) = if let Some(found) = state.assets.get_bytes(rel_path) {
        (rel_path, found)
    } else if !rel_path.contains('.') {
        match state.assets.get_bytes("index.html") {
            Some(index) => ("index.html", index),
            None => {
                return (
                    StatusCode::NOT_FOUND,
                    "Kadan mobile UI assets are missing.",
                )
                    .into_response();
            }
        }
    } else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let mime = mime_guess::from_path(resolved_path).first_or_octet_stream();
    let body = if resolved_path == "index.html" {
        inject_mobile_client_script(&bytes, state.platform_os)
    } else {
        bytes
    };

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime.as_ref())
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get as axum_get;

    fn test_assets() -> AssetSource {
        let mut map = HashMap::new();
        map.insert(
            "index.html".to_string(),
            b"<!doctype html><html><head><title>Kadan</title></head><body>ok</body></html>"
                .to_vec(),
        );
        AssetSource::StaticMap(Arc::new(map))
    }

    #[test]
    fn injects_mobile_client_capabilities_without_desktop_flag() {
        let html = b"<html><head><title>Kadan</title></head><body></body></html>";
        let injected = String::from_utf8(inject_mobile_client_script(html, "ios")).unwrap();
        assert!(injected.contains("window.__KADAN_CLIENT__"));
        assert!(injected.contains("\"platform\":\"mobile\""));
        assert!(injected.contains("\"os\":\"ios\""));
        assert!(injected.contains("\"canHost\":false"));
        assert!(injected.contains("\"canRunWork\":false"));
        assert!(!injected.contains("__KADAN_DESKTOP__"));
    }

    #[tokio::test]
    async fn pair_redeem_stores_bearer_token_and_proxies_with_failover() {
        // Fake Kadan host server verifying mobile header, pairing redeem, and Bearer auth.
        let fake_host = Router::new()
            .route(
                "/kadan/api/health",
                axum_get(|| async { Json(serde_json::json!({ "ok": true, "version": "0.1.0" })) }),
            )
            .route(
                "/kadan/api/auth/pair/redeem",
                post(|headers: axum::http::HeaderMap, Json(body): Json<serde_json::Value>| async move {
                    assert_eq!(
                        headers.get("x-kadan-mobile-platform").and_then(|v| v.to_str().ok()),
                        Some("ios")
                    );
                    assert_eq!(body.get("code").and_then(|v| v.as_str()), Some("pair-secret-123"));
                    Json(serde_json::json!({
                        "token": "kdn_own_mobile_test_token",
                        "session_id": "11111111-1111-4111-8111-111111111111",
                        "configured": true,
                        "authenticated": true,
                        "password_updated_at": "2026-12-06T00:00:00Z"
                    }))
                }),
            )
            .route(
                "/kadan/api/agents",
                axum_get(|headers: axum::http::HeaderMap| async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if auth == "Bearer kdn_own_mobile_test_token" {
                        (StatusCode::OK, Json(serde_json::json!([{ "key": "kadan" }]))).into_response()
                    } else {
                        StatusCode::UNAUTHORIZED.into_response()
                    }
                }),
            );

        let host_listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let host_addr = host_listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(host_listener, fake_host).await;
        });
        let host_url = format!("http://{host_addr}");

        let tmp = std::env::temp_dir().join(format!("kadan-mobile-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let (proxy_addr, state) =
            start_mobile_loopback_proxy(tmp.clone(), "ios", test_assets())
                .await
                .unwrap();
        let proxy_base = format!("http://{proxy_addr}");
        let client = reqwest::Client::new();

        // Index HTML receives mobile client capability bootstrap.
        let index = client.get(&proxy_base).send().await.unwrap().text().await.unwrap();
        assert!(index.contains("window.__KADAN_CLIENT__"));

        // Pair redeem falls over from unreachable Tailscale URL to reachable LAN URL.
        let pair_resp = client
            .post(format!("{proxy_base}/__kadan_desktop__/pair-redeem"))
            .json(&serde_json::json!({
                "host_name": "Living Room PC",
                "tailscale_url": "http://127.0.0.1:1",
                "lan_url": host_url,
                "code": "pair-secret-123"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(pair_resp.status(), StatusCode::OK);
        let pair_json = pair_resp.json::<serde_json::Value>().await.unwrap();
        assert_eq!(pair_json["authenticated"], true);
        assert!(pair_json.get("token").is_none());

        // Subsequent API calls automatically include Authorization: Bearer kdn_own_mobile_test_token.
        let agents_resp = client
            .get(format!("{proxy_base}/kadan/api/agents"))
            .send()
            .await
            .unwrap();
        assert_eq!(agents_resp.status(), StatusCode::OK);
        let agents = agents_resp.json::<serde_json::Value>().await.unwrap();
        assert_eq!(agents[0]["key"], "kadan");

        // Pending deep link URI is queued and consumed once.
        state.set_pending_pair_uri("kadan://pair?v=1&c=abc&l=http://10.0.0.2:8000".to_string());
        let first_pop = client
            .get(format!("{proxy_base}/__kadan_desktop__/pending-pair"))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap();
        assert_eq!(
            first_pop["uri"].as_str(),
            Some("kadan://pair?v=1&c=abc&l=http://10.0.0.2:8000")
        );
        let second_pop = client
            .get(format!("{proxy_base}/__kadan_desktop__/pending-pair"))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap();
        assert!(second_pop["uri"].is_null());

        let _ = fs::remove_dir_all(&tmp);
    }
}
