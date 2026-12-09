use crate::computer_config::ComputerConfig;
use crate::config::{normalize_host, save_config, DesktopConfig, RunMode};
use crate::hardware::{collect_hardware, computer_name};
use crate::host_config::{save_config as save_host_config, ServerConfig};
use crate::host_updater::AppUpdater;
use crate::supervisor::{AgentLinkConfig, ServerSupervisor, ServiceId};
use crate::updater;
use crate::work_computer::{
    WorkComputer, WorkComputerStatus, WorkTarget, LOGOUT_PATH, WORK_DEVICE_TOKEN_PATH,
};
use crate::work_sidecar::{WorkSidecar, LOCAL_AUTH_TOKEN_HEADER, OWNER_SESSION_COOKIE};
use axum::body::Body;
use axum::extract::ws::{Message as AxumMsg, WebSocket, WebSocketUpgrade};
use axum::extract::{FromRequestParts, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message as TungMsg;

const LOGIN_PATH: &str = "/kadan/api/auth/login";
const AUTH_STATUS_PATH: &str = "/kadan/api/auth/status";
const WORK_MODE_HEADER: &str = "x-kadan-work-mode";
const TARGET_MACHINE_HEADER: &str = "x-kadan-target-machine";
const CONNECTION_CACHE_TTL: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ServerState {
    Connected,
    AuthRequired,
    Disconnected,
}

impl ServerState {
    fn as_str(self) -> &'static str {
        match self {
            Self::Connected => "connected",
            Self::AuthRequired => "auth_required",
            Self::Disconnected => "disconnected",
        }
    }
}

struct ConnectionCache {
    state: ServerState,
    checked_at: Option<Instant>,
    target_host: String,
}

impl ConnectionCache {
    fn empty() -> Self {
        Self {
            state: ServerState::Disconnected,
            checked_at: None,
            target_host: String::new(),
        }
    }
}

#[derive(Serialize)]
struct DesktopConnectionStatus {
    mode: RunMode,
    active_host: String,
    server_state: &'static str,
    detail: String,
    work_local_ready: bool,
    local_active_runs: usize,
    dirty_sync_pending: bool,
    machine_id: String,
    local_agent_enabled: bool,
    local_agent_ready: bool,
}

#[derive(Serialize)]
struct LocalAgentStatus {
    machine_id: String,
    computer_name: String,
    mode: RunMode,
    local_agent_enabled: bool,
    local_agent_ready: bool,
    local_api_url: String,
    has_existing_local_data: bool,
}

#[derive(Deserialize)]
struct LocalAgentPreference {
    enabled: bool,
}

struct ProxyConfig {
    desktop: DesktopConfig,
    session_generation: u64,
}

#[derive(Clone)]
pub struct ProxyState {
    config: Arc<RwLock<ProxyConfig>>,
    connection_cache: Arc<RwLock<ConnectionCache>>,
    pub web_root: PathBuf,
    pub proxy_origin: String,
    pub client: reqwest::Client,
    pub app_handle: Option<Arc<tauri::AppHandle>>,
    computer: Arc<ComputerConfig>,
    work: Arc<Mutex<WorkComputer>>,
    work_sidecar: WorkSidecar,
    /// Runs Kadan's services when this app hosts them.
    pub supervisor: Arc<ServerSupervisor>,
    pub host_updater: Arc<AppUpdater>,
}

impl ProxyState {
    fn mode(&self) -> RunMode {
        self.config.read().unwrap().desktop.run_mode()
    }

    fn request_target(&self) -> (WorkTarget, u64) {
        let port = self.supervisor.config().server_port;
        let config = self.config.read().unwrap();
        (
            WorkTarget {
                active_host: config.desktop.upstream(port),
                mode: config.desktop.run_mode(),
            },
            config.session_generation,
        )
    }

    fn local_auth_token(&self, mode: RunMode) -> Option<&str> {
        (mode == RunMode::Host).then(|| self.supervisor.local_auth_token())
    }

    pub fn local_agent_enabled(&self) -> bool {
        self.computer
            .local_agent_enabled(self.mode(), self.supervisor.has_existing_local_agent_data())
    }

    fn local_loopback_base(&self) -> String {
        format!("http://127.0.0.1:{}", self.supervisor.config().server_port)
    }

    fn computer_name(&self) -> String {
        computer_name()
    }

    pub fn build_agent_link(&self, device_token: Option<String>) -> AgentLinkConfig {
        let (target, _) = self.request_target();
        let enabled = self
            .computer
            .local_agent_enabled(target.mode, self.supervisor.has_existing_local_agent_data());
        AgentLinkConfig {
            machine_id: self.computer.machine_id.clone(),
            role: target.mode.work_role().to_string(),
            computer_name: self.computer_name(),
            server_url: (target.mode == RunMode::Connect && !target.active_host.trim().is_empty())
                .then_some(target.active_host),
            device_token,
            local_agent_enabled: enabled,
        }
    }

    pub async fn sync_agent_link(&self) {
        let token = self.work.lock().await.active_device_token();
        let link = self.build_agent_link(token);
        let changed = self.supervisor.set_agent_link(link.clone());
        if changed && link.role == "remote" && link.local_agent_enabled {
            if self.supervisor.is_api_running() {
                let _ = self.supervisor.restart_service(ServiceId::Runner).await;
            } else {
                let sup = self.supervisor.clone();
                tokio::spawn(async move {
                    let _ = sup.start_all().await;
                });
            }
        }
    }

    pub fn hide_window_on_close(&self) -> bool {
        let config = self.config.read().unwrap();
        let keep_bg = self.computer.keep_available_in_background() || self.local_agent_enabled();
        crate::tray::should_hide_to_tray_on_close(
            config.desktop.run_mode(),
            !config.desktop.active_host.trim().is_empty(),
            keep_bg,
        )
    }

    pub fn update_tray(&self) {
        if let (Some(app), Ok(work)) = (&self.app_handle, self.work.try_lock()) {
            let (target, _) = self.request_target();
            crate::tray::update_status(
                app,
                target.mode,
                !target.active_host.is_empty(),
                self.computer.keep_available_in_background(),
                work.is_signed_in(),
            );
        }
    }

    pub async fn maintain_work(&self) {
        let result = async {
            let mut work = self.work.lock().await;
            work.retarget(&self.client, &self.request_target().0)
                .await?;
            work.maintain(&self.client).await
        }
        .await;
        if let Err(error) = result {
            eprintln!("{error}");
        }
        self.sync_agent_link().await;
        self.update_tray();
    }

    /// Call before exiting to install an update: stops an idle sidecar cleanly,
    /// or keeps a busy sidecar running through the restart in both Host and Connect modes.
    pub async fn prepare_work_for_restart(&self) {
        self.work_sidecar.prepare_for_restart(&self.client).await;
    }

    /// Reverts `prepare_work_for_restart` if installing the update fails before exit.
    pub fn cancel_work_restart(&self) {
        self.work_sidecar.cancel_restart();
    }

    pub async fn shutdown(&self) {
        self.work_sidecar.cancel_startup_for_exit();
        self.work.lock().await.shutdown(&self.client).await;
        self.supervisor.stop_all().await;
    }

    fn unreachable_detail(&self, upstream: &str) -> String {
        match self.mode() {
            RunMode::Host => "Kadan is still starting on this computer, or it is stopped. Try again in a moment, or start it from Kadan Server → Settings.".to_string(),
            RunMode::Connect => format!("Can’t reach Kadan at {upstream}. Check the address in Settings."),
        }
    }

    fn invalidate_connection_cache(&self) {
        let mut cache = self.connection_cache.write().unwrap();
        cache.checked_at = None;
    }

    fn record_connection_state(&self, host: &str, next: ServerState) -> ServerState {
        let mut cache = self.connection_cache.write().unwrap();
        let prev = cache.state;
        cache.state = next;
        cache.checked_at = Some(Instant::now());
        cache.target_host = host.to_string();
        prev
    }

    async fn probe_server_state(
        &self,
        cookie_header: Option<&str>,
        force: bool,
    ) -> (ServerState, String) {
        let (target, _) = self.request_target();
        let active_host = target.active_host.clone();
        if active_host.trim().is_empty() {
            self.record_connection_state(&active_host, ServerState::Disconnected);
            return (
                ServerState::Disconnected,
                "Choose a Kadan Server in Settings.".to_string(),
            );
        }
        if !force {
            let cache = self.connection_cache.read().unwrap();
            if cache.target_host == active_host
                && cache
                    .checked_at
                    .is_some_and(|at| at.elapsed() < CONNECTION_CACHE_TTL)
            {
                let detail = if cache.state == ServerState::Disconnected {
                    self.unreachable_detail(&active_host)
                } else {
                    String::new()
                };
                return (cache.state, detail);
            }
        }

        let probe_url = build_upstream_url(&active_host, AUTH_STATUS_PATH, false);
        let mut builder = self
            .client
            .get(&probe_url)
            .timeout(Duration::from_millis(1500));
        if let Some(token) = self.local_auth_token(target.mode) {
            builder = builder.header(LOCAL_AUTH_TOKEN_HEADER, token);
        }
        if let Some(cookie) = cookie_header {
            builder = builder.header(axum::http::header::COOKIE, cookie);
        }

        let (state, detail) = match builder.send().await {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    let body = resp.json::<serde_json::Value>().await.unwrap_or_default();
                    let authenticated = body
                        .get("authenticated")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    if authenticated {
                        (ServerState::Connected, String::new())
                    } else {
                        (ServerState::AuthRequired, String::new())
                    }
                } else if status == StatusCode::NOT_FOUND {
                    // Older backend without owner auth endpoint.
                    (ServerState::Connected, String::new())
                } else if status == StatusCode::UNAUTHORIZED {
                    (ServerState::AuthRequired, String::new())
                } else if status == StatusCode::BAD_GATEWAY
                    || status == StatusCode::SERVICE_UNAVAILABLE
                    || status == StatusCode::GATEWAY_TIMEOUT
                {
                    (
                        ServerState::Disconnected,
                        self.unreachable_detail(&active_host),
                    )
                } else {
                    (ServerState::Connected, String::new())
                }
            }
            Err(_) => (
                ServerState::Disconnected,
                self.unreachable_detail(&active_host),
            ),
        };

        let prev = self.record_connection_state(&active_host, state);
        if prev != ServerState::Connected && state == ServerState::Connected {
            let desktop = self.clone();
            tokio::spawn(async move {
                desktop.work_sidecar.trigger_sync(&desktop.client).await;
            });
        }
        (state, detail)
    }
}

#[derive(Deserialize)]
struct TestRequest {
    host: String,
}

#[derive(Serialize)]
struct TestResponse {
    ok: bool,
    message: String,
    version: Option<String>,
    app: Option<String>,
    latency_ms: Option<u64>,
}

pub async fn start_loopback_proxy(
    config: DesktopConfig,
    web_root: PathBuf,
    app_handle: Option<Arc<tauri::AppHandle>>,
    work_sidecar: WorkSidecar,
    computer: Arc<ComputerConfig>,
    supervisor: Arc<ServerSupervisor>,
    host_updater: Arc<AppUpdater>,
) -> Result<(SocketAddr, ProxyState), String> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(2))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| format!("Could not bind local desktop proxy: {e}"))?;
    let addr = listener
        .local_addr()
        .map_err(|e| format!("Could not read proxy address: {e}"))?;

    let state = ProxyState {
        config: Arc::new(RwLock::new(ProxyConfig {
            desktop: config,
            session_generation: 0,
        })),
        connection_cache: Arc::new(RwLock::new(ConnectionCache::empty())),
        web_root,
        proxy_origin: format!("http://{addr}"),
        client,
        app_handle,
        work: Arc::new(Mutex::new(WorkComputer::new(
            computer.clone(),
            work_sidecar.clone(),
            supervisor.local_auth_token().to_string(),
            Some(format!("http://127.0.0.1:{}", supervisor.config().server_port)),
        ))),
        work_sidecar,
        computer,
        supervisor,
        host_updater,
    };

    let app = proxy_router(state.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    Ok((addr, state))
}

fn proxy_router(state: ProxyState) -> Router {
    Router::new()
        .route("/__kadan_desktop__/config", get(get_config).put(put_config))
        .route("/__kadan_desktop__/connection", get(get_connection))
        .route(
            "/__kadan_desktop__/work-computer",
            get(get_work_computer).put(put_work_computer),
        )
        .route(
            "/__kadan_desktop__/local-agent",
            get(get_local_agent).put(put_local_agent),
        )
        .route("/__kadan_local__/{*path}", any(proxy_local_agent_api))
        .route("/__kadan_desktop__/test", post(test_connection))
        .route("/__kadan_desktop__/pick-folder", post(pick_folder))
        .route(
            "/__kadan_desktop__/clipboard-picture",
            post(clipboard_picture),
        )
        .route("/__kadan_desktop__/save-download", post(save_download))
        .route("/__kadan_desktop__/updates", get(check_desktop_updates))
        .route(
            "/__kadan_desktop__/updates/install",
            post(install_desktop_update),
        )
        .route("/__kadan_desktop__/host", get(host_status))
        .route(
            "/__kadan_desktop__/host/settings",
            axum::routing::put(put_host_settings),
        )
        .route("/__kadan_desktop__/host/start", post(host_start))
        .route("/__kadan_desktop__/host/stop", post(host_stop))
        .route("/__kadan_desktop__/host/restart", post(host_restart))
        .route("/__kadan_desktop__/host/logs", get(host_logs))
        .route(
            "/kadan/api/work/harnesses/{harness}/sign-in",
            get(proxy_local_work_sign_in)
                .post(proxy_local_work_sign_in)
                .delete(proxy_local_work_sign_in),
        )
        .route(
            "/kadan/api/work/harnesses/{harness}/sign-in/submit",
            post(proxy_local_work_sign_in),
        )
        .route("/kadan/api/work/{*path}", any(proxy_work_api))
        .route("/kadan/api/work", any(proxy_work_api))
        .route("/kadan/api/{*path}", any(proxy_api))
        .route("/kadan/api", any(proxy_api))
        .route("/tsuchi/api/{*path}", any(proxy_api))
        .route("/tsuchi/api", any(proxy_api))
        .route("/hikari/v1/{*path}", any(proxy_api))
        .route("/hikari/model-lifecycle/{*path}", any(proxy_api))
        .route("/hikari/health", any(proxy_api))
        .route("/hikari/openapi.json", any(proxy_api))
        .route("/hikari/docs", any(proxy_api))
        .route("/api/{*path}", any(proxy_api))
        .route("/api", any(proxy_api))
        .fallback(get(serve_frontend))
        .with_state(state)
}

async fn get_config(State(state): State<ProxyState>) -> Json<DesktopConfig> {
    Json(state.config.read().unwrap().desktop.clone())
}

async fn get_connection(
    State(state): State<ProxyState>,
    req: Request,
) -> Json<DesktopConnectionStatus> {
    let cookie = req
        .headers()
        .get(axum::http::header::COOKIE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let (server_state, detail) = state.probe_server_state(cookie.as_deref(), true).await;
    let (target, _) = state.request_target();

    let health = {
        let mut work = state.work.lock().await;
        let _ = work.retarget(&state.client, &target).await;
        if let Some(h) = work.sidecar_health(&state.client).await {
            Some(h)
        } else if work.ensure_local_running(&state.client).await.is_ok() {
            work.sidecar_health(&state.client).await
        } else {
            None
        }
    };

    let local_agent_enabled = state.local_agent_enabled();
    let local_agent_ready = local_agent_enabled && state.supervisor.is_api_running();

    Json(DesktopConnectionStatus {
        mode: target.mode,
        active_host: target.active_host,
        server_state: server_state.as_str(),
        detail,
        work_local_ready: health.as_ref().is_some_and(|h| h.local_store_enabled)
            || health.is_some(),
        local_active_runs: health.as_ref().map(|h| h.local_active_runs).unwrap_or(0),
        dirty_sync_pending: health.as_ref().is_some_and(|h| h.dirty_sync_pending),
        machine_id: state.computer.machine_id.clone(),
        local_agent_enabled,
        local_agent_ready,
    })
}

async fn get_local_agent(State(state): State<ProxyState>) -> Json<LocalAgentStatus> {
    let enabled = state.local_agent_enabled();
    Json(LocalAgentStatus {
        machine_id: state.computer.machine_id.clone(),
        computer_name: state.computer_name(),
        mode: state.mode(),
        local_agent_enabled: enabled,
        local_agent_ready: enabled && state.supervisor.is_api_running(),
        local_api_url: state.local_loopback_base(),
        has_existing_local_data: state.supervisor.has_existing_local_agent_data(),
    })
}

async fn notify_agent_disabled_on_server(state: &ProxyState) {
    let (target, _) = state.request_target();
    let token = state.work.lock().await.active_device_token();
    let payload = serde_json::json!({
        "computer_name": state.computer_name(),
        "role": target.mode.work_role(),
        "agent_enabled": false,
        "display_name": "Kadan Agent",
        "online": true,
        "model_readiness": "stopped",
    });
    let url = format!(
        "{}/kadan/api/network/agents/{}/link/heartbeat",
        target.active_host.trim_end_matches('/'),
        state.computer.machine_id
    );
    let mut req = state.client.put(&url).json(&payload);
    if target.mode == RunMode::Host {
        req = req.header(LOCAL_AUTH_TOKEN_HEADER, state.supervisor.local_auth_token());
    } else if let Some(tok) = token {
        req = req.header(axum::http::header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let _ = req.send().await;
}

async fn put_local_agent(
    State(state): State<ProxyState>,
    Json(pref): Json<LocalAgentPreference>,
) -> Response {
    if let Err(err) = state.computer.set_local_agent_enabled(pref.enabled) {
        return host_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Could not save local agent setting: {err}"),
        );
    }
    let token = state.work.lock().await.active_device_token();
    let link = state.build_agent_link(token);
    state.supervisor.set_agent_link(link);
    if !pref.enabled {
        notify_agent_disabled_on_server(&state).await;
    }
    let sup = state.supervisor.clone();
    let enabled = pref.enabled;
    tokio::spawn(async move {
        if let Err(err) = sup.apply_local_agent_enabled(enabled).await {
            eprintln!("Could not apply local agent setting: {err}");
        }
    });
    state.update_tray();
    get_local_agent(State(state)).await.into_response()
}

async fn put_config(
    State(state): State<ProxyState>,
    Json(incoming): Json<DesktopConfig>,
) -> Response {
    let mut work = state.work.lock().await;
    let before = state.request_target().0;
    let saved = match save_config(&state.computer.desktop_config_path(), incoming) {
        Ok(saved) => saved,
        Err(detail) => return host_error(StatusCode::UNPROCESSABLE_ENTITY, detail),
    };
    let after = WorkTarget {
        active_host: saved.upstream(state.supervisor.config().server_port),
        mode: saved.run_mode(),
    };
    let changed_server = before != after;
    {
        let mut config = state.config.write().unwrap();
        config.desktop = saved.clone();
        if changed_server {
            config.session_generation += 1;
        }
    }

    if changed_server {
        state.invalidate_connection_cache();
        // Stop sending presence to the old server before stopping any host services.
        if let Err(error) = work.retarget(&state.client, &after).await {
            eprintln!("{error}");
        }
        let device_token = work.active_device_token();
        let next_link = state.build_agent_link(device_token);
        state.supervisor.set_agent_link(next_link.clone());
        match (before.mode, after.mode) {
            (RunMode::Connect, RunMode::Host) => {
                let supervisor = state.supervisor.clone();
                tokio::spawn(async move {
                    let _ = supervisor.start_all().await;
                });
            }
            (RunMode::Host, RunMode::Connect) => {
                if next_link.local_agent_enabled {
                    let supervisor = state.supervisor.clone();
                    tokio::spawn(async move {
                        let _ = supervisor.start_all().await;
                    });
                } else {
                    state.supervisor.stop_all().await;
                }
            }
            _ => {
                if after.mode == RunMode::Connect && next_link.local_agent_enabled {
                    let supervisor = state.supervisor.clone();
                    tokio::spawn(async move {
                        let _ = supervisor.restart_service(ServiceId::Runner).await;
                    });
                }
            }
        }
        let work_state = state.clone();
        tokio::spawn(async move { work_state.maintain_work().await });
    }
    drop(work);
    state.update_tray();

    let mut response = Json(saved).into_response();
    if changed_server {
        // Cookies on the loopback webview origin are shared across upstreams.
        response.headers_mut().append(
            axum::http::header::SET_COOKIE,
            HeaderValue::from_static("kadan_session=; Max-Age=0; Path=/; HttpOnly; SameSite=Lax"),
        );
    }
    response
}

#[derive(Deserialize)]
struct WorkComputerPreference {
    keep_available_in_background: bool,
}

async fn work_computer_status(state: &ProxyState) -> Json<WorkComputerStatus> {
    let mut work = state.work.lock().await;
    let (target, _) = state.request_target();
    if let Err(error) = work.retarget(&state.client, &target).await {
        eprintln!("{error}");
    } else if let Err(error) = work.refresh_auth(&state.client).await {
        eprintln!("{error}");
    }
    let status = work.status(target.mode);
    drop(work);
    state.update_tray();
    Json(status)
}

async fn get_work_computer(State(state): State<ProxyState>) -> Json<WorkComputerStatus> {
    work_computer_status(&state).await
}

async fn put_work_computer(
    State(state): State<ProxyState>,
    Json(preference): Json<WorkComputerPreference>,
) -> Response {
    if let Err(error) = state
        .computer
        .set_keep_available_in_background(preference.keep_available_in_background)
    {
        eprintln!("Could not save Work computer settings: {error}");
        return host_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Could not save this computer’s Work setting. Try again.",
        );
    }
    work_computer_status(&state).await.into_response()
}

async fn test_connection(
    State(state): State<ProxyState>,
    Json(payload): Json<TestRequest>,
) -> Response {
    let host = match normalize_host(&payload.host) {
        Ok(h) => h,
        Err(detail) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(serde_json::json!({ "detail": detail })),
            )
                .into_response();
        }
    };
    let start = Instant::now();
    let health_urls = [
        format!("{host}/kadan/api/health"),
        format!("{host}/api/health"),
    ];
    let mut last_status: Option<u16> = None;
    for health_url in &health_urls {
        match state
            .client
            .get(health_url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                let latency_ms = start.elapsed().as_millis() as u64;
                let body: serde_json::Value = resp.json().await.unwrap_or_default();
                let version = body
                    .get("version")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let app = body
                    .get("app")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                return Json(TestResponse {
                    ok: true,
                    message: "Connected to Kadan Server.".to_string(),
                    version,
                    app,
                    latency_ms: Some(latency_ms),
                })
                .into_response();
            }
            Ok(resp) => {
                last_status = Some(resp.status().as_u16());
            }
            Err(_) => {
                break;
            }
        }
    }
    if let Some(code) = last_status {
        return Json(TestResponse {
            ok: false,
            message: format!(
                "Server responded with HTTP {code}. Check that it is running Kadan Server."
            ),
            version: None,
            app: None,
            latency_ms: None,
        })
        .into_response();
    }
    Json(TestResponse {
        ok: false,
        message: format!(
            "Could not reach Kadan Server at {host}. Make sure Kadan Server is running and reachable."
        ),
        version: None,
        app: None,
        latency_ms: None,
    })
    .into_response()
}

fn is_websocket_upgrade(headers: &HeaderMap) -> bool {
    headers
        .get(axum::http::header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .map(|v| v.eq_ignore_ascii_case("websocket"))
        .unwrap_or(false)
}

fn build_upstream_url(base: &str, path_and_query: &str, ws: bool) -> String {
    let trimmed = base.trim_end_matches('/');
    let base_url = if ws {
        if let Some(rest) = trimmed.strip_prefix("https://") {
            format!("wss://{rest}")
        } else if let Some(rest) = trimmed.strip_prefix("http://") {
            format!("ws://{rest}")
        } else {
            format!("ws://{trimmed}")
        }
    } else {
        trimmed.to_string()
    };
    format!("{base_url}{path_and_query}")
}

#[derive(Serialize)]
struct PickFolderResponse {
    path: Option<String>,
    cancelled: bool,
    supported: bool,
}

fn run_native_folder_dialog() -> Option<Result<Option<String>, String>> {
    #[cfg(target_os = "linux")]
    {
        for (bin, args) in [
            (
                "zenity",
                &[
                    "--file-selection",
                    "--directory",
                    "--title=Choose project folder",
                ][..],
            ),
            (
                "kdialog",
                &[
                    "--getexistingdirectory",
                    ".",
                    "--title",
                    "Choose project folder",
                ][..],
            ),
        ] {
            match std::process::Command::new(bin).args(args).output() {
                Ok(out) if out.status.success() => {
                    let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    return Some(Ok(if chosen.is_empty() {
                        None
                    } else {
                        Some(chosen)
                    }));
                }
                Ok(_) => return Some(Ok(None)),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => return Some(Err(err.to_string())),
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        match std::process::Command::new("osascript")
            .args([
                "-e",
                "POSIX path of (choose folder with prompt \"Choose project folder\")",
            ])
            .output()
        {
            Ok(out) if out.status.success() => {
                let chosen = String::from_utf8_lossy(&out.stdout)
                    .trim()
                    .trim_end_matches('/')
                    .to_string();
                Some(Ok(if chosen.is_empty() {
                    None
                } else {
                    Some(chosen)
                }))
            }
            Ok(_) => Some(Ok(None)),
            Err(err) => Some(Err(err.to_string())),
        }
    }
    #[cfg(target_os = "windows")]
    {
        let script = "Add-Type -AssemblyName System.Windows.Forms; \
            $d = New-Object System.Windows.Forms.FolderBrowserDialog; \
            $d.Description = 'Choose project folder'; \
            if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }";
        match std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .output()
        {
            Ok(out) if out.status.success() => {
                let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
                Some(Ok(if chosen.is_empty() {
                    None
                } else {
                    Some(chosen)
                }))
            }
            Ok(_) => Some(Ok(None)),
            Err(err) => Some(Err(err.to_string())),
        }
    }
}

/// Whether a clipboard request came from Kadan's own page and not another site.
fn from_own_page(headers: &HeaderMap, proxy_origin: &str) -> bool {
    headers
        .get(axum::http::header::ORIGIN)
        .and_then(|origin| origin.to_str().ok())
        .is_some_and(|origin| origin == proxy_origin)
}

/// The copied picture as PNG, or no content when the clipboard holds none.
async fn clipboard_picture(State(state): State<ProxyState>, headers: HeaderMap) -> Response {
    if !from_own_page(&headers, &state.proxy_origin) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let Some(app) = &state.app_handle else {
        return StatusCode::NO_CONTENT.into_response();
    };
    match crate::clipboard::picture_png(app).await {
        Ok(Some(png)) => ([(axum::http::header::CONTENT_TYPE, "image/png")], png).into_response(),
        Ok(None) => StatusCode::NO_CONTENT.into_response(),
        Err(error) => {
            eprintln!("Could not read a picture from the clipboard: {error}");
            StatusCode::NO_CONTENT.into_response()
        }
    }
}

async fn pick_folder() -> Response {
    let result = tokio::task::spawn_blocking(run_native_folder_dialog).await;
    match result {
        Ok(Some(Ok(Some(path)))) => Json(PickFolderResponse {
            path: Some(path),
            cancelled: false,
            supported: true,
        })
        .into_response(),
        Ok(Some(Ok(None))) => Json(PickFolderResponse {
            path: None,
            cancelled: true,
            supported: true,
        })
        .into_response(),
        Ok(None) => Json(PickFolderResponse {
            path: None,
            cancelled: false,
            supported: false,
        })
        .into_response(),
        Ok(Some(Err(detail))) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "detail": detail })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "detail": err.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct SaveDownloadRequest {
    url: String,
    filename: Option<String>,
}

#[derive(Serialize)]
struct SaveDownloadResponse {
    saved: bool,
    cancelled: bool,
    path: Option<String>,
    filename: Option<String>,
    supported: bool,
}

fn is_valid_relative_download_url(url: &str) -> bool {
    url.starts_with('/')
        && !url.starts_with("//")
        && !url.contains('\r')
        && !url.contains('\n')
        && !url.contains('\0')
}

fn sanitize_download_filename(raw: Option<&str>, url: &str) -> String {
    let from_url = url
        .split(['?', '#'])
        .next()
        .unwrap_or("")
        .rsplit('/')
        .find(|segment| !segment.is_empty());
    let candidate = raw
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .or(from_url)
        .unwrap_or("download");
    let leaf = candidate
        .rsplit(['/', '\\'])
        .find(|segment| !segment.is_empty())
        .unwrap_or("download");
    let cleaned: String = leaf
        .chars()
        .filter(|ch| !ch.is_control() && !matches!(ch, '/' | '\\' | '\0'))
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    if trimmed.is_empty() {
        "download".to_string()
    } else {
        trimmed.to_string()
    }
}

fn extract_content_disposition_filename(headers: &reqwest::header::HeaderMap) -> Option<String> {
    let value = headers
        .get(reqwest::header::CONTENT_DISPOSITION)?
        .to_str()
        .ok()?;
    for part in value.split(';').skip(1) {
        let trimmed = part.trim();
        let lower = trimmed.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("filename=") {
            let offset = trimmed.len() - rest.len();
            let raw = trimmed[offset..].trim().trim_matches('"');
            if !raw.is_empty() {
                return Some(raw.to_string());
            }
        }
    }
    None
}

fn default_download_dir() -> PathBuf {
    if let Some(dirs) = directories::UserDirs::new() {
        if let Some(downloads) = dirs.download_dir() {
            return downloads.to_path_buf();
        }
        return dirs.home_dir().to_path_buf();
    }
    std::env::temp_dir()
}

fn unique_destination_path(dir: &Path, filename: &str) -> PathBuf {
    let mut candidate = dir.join(filename);
    if !candidate.exists() {
        return candidate;
    }
    let path = Path::new(filename);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(filename);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{e}"))
        .unwrap_or_default();
    let mut counter = 1u32;
    while candidate.exists() {
        candidate = dir.join(format!("{stem} ({counter}){ext}"));
        counter += 1;
    }
    candidate
}

fn run_native_save_dialog(default_path: PathBuf) -> Option<Result<Option<PathBuf>, String>> {
    #[cfg(target_os = "linux")]
    {
        let filename_arg = format!("--filename={}", default_path.to_string_lossy());
        let path_str = default_path.to_string_lossy().to_string();
        let candidates: [(&str, Vec<&str>); 2] = [
            (
                "zenity",
                vec![
                    "--file-selection",
                    "--save",
                    "--title=Save file",
                    &filename_arg,
                ],
            ),
            (
                "kdialog",
                vec!["--getsavefilename", &path_str, "--title", "Save file"],
            ),
        ];
        for (bin, args) in candidates {
            match std::process::Command::new(bin).args(args).output() {
                Ok(out) if out.status.success() => {
                    let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    return Some(Ok(if chosen.is_empty() {
                        None
                    } else {
                        Some(PathBuf::from(chosen))
                    }));
                }
                Ok(_) => return Some(Ok(None)),
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => return Some(Err(err.to_string())),
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        let default_dir = default_path
            .parent()
            .unwrap_or_else(|| Path::new("/"))
            .to_string_lossy()
            .to_string();
        let default_name = default_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("download")
            .to_string();
        match std::process::Command::new("osascript")
            .args([
                "-e",
                "on run argv\nreturn POSIX path of (choose file name with prompt \"Save file\" default location (POSIX file (item 1 of argv)) default name (item 2 of argv))\nend run",
                "--",
                &default_dir,
                &default_name,
            ])
            .output()
        {
            Ok(out) if out.status.success() => {
                let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
                Some(Ok(if chosen.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(chosen))
                }))
            }
            Ok(_) => Some(Ok(None)),
            Err(err) => Some(Err(err.to_string())),
        }
    }
    #[cfg(target_os = "windows")]
    {
        let default_dir = default_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_string_lossy()
            .to_string();
        let default_name = default_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("download")
            .to_string();
        let script = "Add-Type -AssemblyName System.Windows.Forms; \
            $d = New-Object System.Windows.Forms.SaveFileDialog; \
            $d.Title = 'Save file'; \
            $d.InitialDirectory = $env:KADAN_SAVE_DIR; \
            $d.FileName = $env:KADAN_SAVE_NAME; \
            $d.OverwritePrompt = $true; \
            if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.FileName }";
        match std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .env("KADAN_SAVE_DIR", default_dir)
            .env("KADAN_SAVE_NAME", default_name)
            .output()
        {
            Ok(out) if out.status.success() => {
                let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
                Some(Ok(if chosen.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(chosen))
                }))
            }
            Ok(_) => Some(Ok(None)),
            Err(err) => Some(Err(err.to_string())),
        }
    }
}

async fn save_download(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(payload): Json<SaveDownloadRequest>,
) -> Response {
    if !is_valid_relative_download_url(&payload.url) {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({ "detail": "Invalid download address." })),
        )
            .into_response();
    }

    let (target, _) = state.request_target();
    let active_host = target.active_host;
    let upstream = build_upstream_url(&active_host, &payload.url, false);
    let mut download_req = state.client.get(&upstream);
    if let Some(cookie) = headers.get(axum::http::header::COOKIE) {
        download_req = download_req.header(reqwest::header::COOKIE, cookie);
    }
    if let Some(token) = state.local_auth_token(target.mode) {
        download_req = download_req.header(LOCAL_AUTH_TOKEN_HEADER, token);
    }
    let resp = match download_req.send().await {
        Ok(resp) => resp,
        Err(_) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({
                    "detail": state.unreachable_detail(&active_host),
                    "code": "server_unreachable"
                })),
            )
                .into_response();
        }
    };

    if !resp.status().is_success() {
        let upstream_status = resp.status();
        let code_num = upstream_status.as_u16();
        let body_bytes = resp.bytes().await.unwrap_or_default();
        let parsed = serde_json::from_slice::<serde_json::Value>(&body_bytes).ok();
        let detail = parsed
            .as_ref()
            .and_then(|value| value.get("detail"))
            .and_then(|value| value.as_str())
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                format!("Could not download file from Kadan Server (HTTP {code_num}).")
            });
        let err_code = parsed
            .as_ref()
            .and_then(|value| value.get("code"))
            .and_then(|value| value.as_str())
            .map(str::to_string);
        let status = if upstream_status.is_client_error() {
            StatusCode::from_u16(code_num).unwrap_or(StatusCode::BAD_REQUEST)
        } else {
            StatusCode::BAD_GATEWAY
        };
        let mut body = serde_json::json!({ "detail": detail });
        if let Some(code) = err_code {
            body["code"] = serde_json::Value::String(code);
        }
        return (status, Json(body)).into_response();
    }

    let header_name = extract_content_disposition_filename(resp.headers());
    let filename = sanitize_download_filename(
        payload.filename.as_deref().or(header_name.as_deref()),
        &payload.url,
    );
    let bytes = match resp.bytes().await {
        Ok(bytes) => bytes,
        Err(_) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({
                    "detail": "Download was interrupted. Try again."
                })),
            )
                .into_response();
        }
    };

    let default_dir = default_download_dir();
    let default_path = default_dir.join(&filename);
    let dialog_result =
        tokio::task::spawn_blocking(move || run_native_save_dialog(default_path)).await;

    let (destination, supported) = match dialog_result {
        Ok(Some(Ok(Some(chosen)))) => (chosen, true),
        Ok(Some(Ok(None))) => {
            return Json(SaveDownloadResponse {
                saved: false,
                cancelled: true,
                path: None,
                filename: None,
                supported: true,
            })
            .into_response();
        }
        Ok(None) => (unique_destination_path(&default_dir, &filename), false),
        Ok(Some(Err(detail))) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "detail": format!("Could not open save dialog: {detail}")
                })),
            )
                .into_response();
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "detail": format!("Could not open save dialog: {err}")
                })),
            )
                .into_response();
        }
    };

    if let Some(parent) = destination.parent() {
        if let Err(err) = tokio::fs::create_dir_all(parent).await {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "detail": format!("Could not save file: {err}")
                })),
            )
                .into_response();
        }
    }

    if let Err(err) = tokio::fs::write(&destination, &bytes).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "detail": format!("Could not save file: {err}")
            })),
        )
            .into_response();
    }

    let saved_name = destination
        .file_name()
        .and_then(|n| n.to_str())
        .map(ToOwned::to_owned)
        .unwrap_or(filename);
    Json(SaveDownloadResponse {
        saved: true,
        cancelled: false,
        path: Some(destination.to_string_lossy().to_string()),
        filename: Some(saved_name),
        supported,
    })
    .into_response()
}

async fn check_desktop_updates() -> Response {
    match updater::check_for_update().await {
        Ok(res) => Json(res).into_response(),
        Err(detail) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({ "detail": detail })),
        )
            .into_response(),
    }
}

async fn install_desktop_update(State(state): State<ProxyState>) -> Response {
    match updater::download_and_install(state.app_handle.clone()).await {
        Ok(res) => Json(res).into_response(),
        Err(detail) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({ "detail": detail })),
        )
            .into_response(),
    }
}

fn extract_session_cookie(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(axum::http::header::COOKIE)?.to_str().ok()?;
    for part in raw.split(';') {
        let trimmed = part.trim();
        if let Some((name, value)) = trimmed.split_once('=') {
            if name.trim() == OWNER_SESSION_COOKIE {
                let token = value.trim();
                if !token.is_empty() {
                    return Some(token.to_string());
                }
            }
        }
    }
    None
}

fn extract_set_cookie_session(headers: &reqwest::header::HeaderMap) -> Option<String> {
    for value in headers.get_all(reqwest::header::SET_COOKIE) {
        let Ok(text) = value.to_str() else {
            continue;
        };
        let first = text.split(';').next().unwrap_or("").trim();
        if let Some((name, raw_val)) = first.split_once('=') {
            if name.trim() == OWNER_SESSION_COOKIE {
                let cleaned = raw_val.trim().trim_matches('"');
                return (!cleaned.is_empty()).then(|| cleaned.to_string());
            }
        }
    }
    None
}

fn strip_secure_cookie_attribute(value: &str) -> String {
    value
        .split(';')
        .map(str::trim)
        .filter(|part| !part.eq_ignore_ascii_case("secure"))
        .collect::<Vec<_>>()
        .join("; ")
}

fn rewrite_proxy_origin_header(value: &str, proxy_origin: &str, upstream: &str) -> String {
    let Ok(url) = url::Url::parse(upstream) else {
        return value.to_string();
    };
    let target_origin = url.origin().ascii_serialization();
    if value == proxy_origin {
        return target_origin;
    }
    if let Some(rest) = value.strip_prefix(proxy_origin) {
        if rest.starts_with('/') {
            return format!("{target_origin}{rest}");
        }
    }
    value.to_string()
}

async fn proxy_local_work_sign_in(State(state): State<ProxyState>, req: Request) -> Response {
    let cookie = req
        .headers()
        .get(axum::http::header::COOKIE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let (server_state, _) = state.probe_server_state(cookie.as_deref(), false).await;
    let use_local = server_state != ServerState::Connected;
    proxy_local_work_inner(state, req, use_local).await
}

async fn proxy_work_api(State(state): State<ProxyState>, req: Request) -> Response {
    let cookie = req
        .headers()
        .get(axum::http::header::COOKIE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let (server_state, _) = state.probe_server_state(cookie.as_deref(), false).await;
    let use_local = if server_state != ServerState::Connected {
        true
    } else if let Some(health) = state.work_sidecar.current_health(&state.client).await {
        if health.local_active_runs > 0 || health.dirty_sync_pending {
            let desktop = state.clone();
            tokio::spawn(async move {
                desktop.work_sidecar.trigger_sync(&desktop.client).await;
            });
            true
        } else {
            false
        }
    } else {
        false
    };
    if use_local {
        proxy_local_work_inner(state, req, true).await
    } else {
        proxy_api(State(state), req).await
    }
}

async fn proxy_local_work_inner(state: ProxyState, req: Request, local_mode: bool) -> Response {
    let session_cookie = extract_session_cookie(req.headers());
    let local_work = async {
        let mut work = state.work.lock().await;
        let (target, _) = state.request_target();
        work.retarget(&state.client, &target).await?;
        if !local_mode && target.mode == RunMode::Connect {
            if let Some(cookie) = session_cookie {
                if let Err(error) = work.observe_session(&state.client, cookie, false).await {
                    eprintln!("{error}");
                }
            }
        }
        if local_mode {
            work.ensure_local_running(&state.client).await
        } else {
            work.ensure_running(&state.client).await
        }
    }
    .await;
    let work_base = match local_work {
        Ok(base) => base,
        Err(detail) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "detail": detail,
                    "code": "local_work_unavailable"
                })),
            )
                .into_response();
        }
    };

    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or(req.uri().path());
    let local_path = path_and_query
        .strip_prefix("/kadan")
        .unwrap_or(path_and_query);
    let upstream = build_upstream_url(&work_base, local_path, false);

    let method = req.method().clone();
    let headers = req.headers().clone();
    let mut builder = state.client.request(method, &upstream);
    for (name, value) in &headers {
        if is_hop_by_hop(name)
            || name == axum::http::header::HOST
            || name == axum::http::header::COOKIE
            || name == axum::http::header::AUTHORIZATION
            || name == LOCAL_AUTH_TOKEN_HEADER
            || name.as_str().eq_ignore_ascii_case(WORK_MODE_HEADER)
        {
            continue;
        }
        builder = builder.header(name, value);
    }
    builder = builder.header(
        WORK_MODE_HEADER,
        if local_mode { "local" } else { "upstream" },
    );
    let body_stream = req.into_body().into_data_stream();
    builder = builder.body(reqwest::Body::wrap_stream(body_stream));

    match builder.send().await {
        Ok(resp) => {
            let status = resp.status();
            let resp_headers = resp.headers().clone();
            let stream = resp.bytes_stream();
            let mut out = Response::builder().status(status);
            for (name, value) in &resp_headers {
                if is_hop_by_hop(name) {
                    continue;
                }
                if let (Ok(n), Ok(v)) = (
                    HeaderName::from_bytes(name.as_str().as_bytes()),
                    HeaderValue::from_bytes(value.as_bytes()),
                ) {
                    out = out.header(n, v);
                }
            }
            out.body(Body::from_stream(stream))
                .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
        }
        Err(_) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({
                "detail": "Local Work runtime stopped responding. Try refreshing.",
                "code": "local_work_unreachable"
            })),
        )
            .into_response(),
    }
}

async fn proxy_local_agent_api(State(state): State<ProxyState>, mut req: Request) -> Response {
    let orig = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or(req.uri().path())
        .to_string();
    let stripped = orig.strip_prefix("/__kadan_local__").unwrap_or(&orig);
    let rewritten = if stripped.starts_with('/') {
        stripped.to_string()
    } else {
        format!("/{stripped}")
    };
    if let Ok(uri) = rewritten.parse() {
        *req.uri_mut() = uri;
    }
    if let Ok(val) = HeaderValue::from_str(&state.computer.machine_id) {
        req.headers_mut()
            .insert(HeaderName::from_static(TARGET_MACHINE_HEADER), val);
    }
    proxy_api(State(state), req).await
}

async fn proxy_api(State(state): State<ProxyState>, req: Request) -> Response {
    let (target, generation) = state.request_target();
    let targets_this_computer = req
        .headers()
        .get(TARGET_MACHINE_HEADER)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|mid| mid.eq_ignore_ascii_case(&state.computer.machine_id));
    let route_to_local_loopback = targets_this_computer && state.local_agent_enabled();
    let local_base = state.local_loopback_base();
    let active_host: &str = if route_to_local_loopback {
        &local_base
    } else {
        &target.active_host
    };
    let effective_mode = if route_to_local_loopback {
        RunMode::Host
    } else {
        target.mode
    };
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or(req.uri().path())
        .to_string();

    if is_websocket_upgrade(req.headers()) {
        let (mut parts, _body) = req.into_parts();
        let ws_cookie = parts
            .headers
            .get(axum::http::header::COOKIE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let ws_origin = parts
            .headers
            .get(axum::http::header::ORIGIN)
            .and_then(|v| v.to_str().ok())
            .map(|v| rewrite_proxy_origin_header(v, &state.proxy_origin, active_host));
        let ws_local_token = state.local_auth_token(effective_mode).map(str::to_string);
        match WebSocketUpgrade::from_request_parts(&mut parts, &state).await {
            Ok(upgrade) => {
                let upstream = build_upstream_url(active_host, &path_and_query, true);
                return upgrade.on_upgrade(move |socket| {
                    relay_websocket(socket, upstream, ws_cookie, ws_origin, ws_local_token)
                });
            }
            Err(resp) => return resp.into_response(),
        }
    }

    let upstream = build_upstream_url(active_host, &path_and_query, false);
    // The desktop handles device-token issuance itself. Never return a token through
    // the webview proxy, including paths normalized by the HTTP client or server.
    let route = format!("{}{}", state.proxy_origin, req.uri().path());
    let route_path = url::Url::parse(&route).ok().map(|url| {
        percent_encoding::percent_decode_str(url.path())
            .decode_utf8_lossy()
            .into_owned()
    });
    if route_path
        .as_deref()
        .is_some_and(|path| path.trim_end_matches('/') == WORK_DEVICE_TOKEN_PATH)
    {
        return StatusCode::NOT_FOUND.into_response();
    }
    let method = req.method().clone();
    let headers = req.headers().clone();

    let mut builder = state.client.request(method.clone(), &upstream);
    for (name, value) in &headers {
        if is_hop_by_hop(name)
            || name == axum::http::header::HOST
            || name.as_str().eq_ignore_ascii_case(LOCAL_AUTH_TOKEN_HEADER)
            || name.as_str().eq_ignore_ascii_case(TARGET_MACHINE_HEADER)
        {
            continue;
        }
        if name == axum::http::header::ORIGIN || name == axum::http::header::REFERER {
            if let Ok(raw) = value.to_str() {
                let rewritten = rewrite_proxy_origin_header(raw, &state.proxy_origin, active_host);
                builder = builder.header(name, rewritten);
                continue;
            }
        }
        builder = builder.header(name, value);
    }
    if let Some(token) = state.local_auth_token(effective_mode) {
        builder = builder.header(LOCAL_AUTH_TOKEN_HEADER, token);
    }
    // Only a client of another computer is a separate app for that server to update.
    if effective_mode == RunMode::Connect {
        builder = builder
            .header("X-Kadan-Desktop-Version", updater::current_version())
            .header(
                "X-Kadan-Desktop-Can-Update",
                if updater::can_self_update_locally() {
                    "true"
                } else {
                    "false"
                },
            );
    }

    let body_stream = req.into_body().into_data_stream();
    builder = builder.body(reqwest::Body::wrap_stream(body_stream));

    match builder.send().await {
        Ok(resp) => {
            let status = resp.status();
            let resp_headers = resp.headers().clone();
            let mut forward_session_cookie = true;
            if effective_mode == RunMode::Connect {
                forward_session_cookie = state.request_target() == (target.clone(), generation);
                if forward_session_cookie && status.is_success() {
                    if method == Method::POST && route_path.as_deref() == Some(LOGOUT_PATH) {
                        state.invalidate_connection_cache();
                        sign_out_work(&state, &target, generation).await;
                    } else {
                        let login_cookie = (method == Method::POST
                            && route_path.as_deref() == Some(LOGIN_PATH))
                        .then(|| extract_set_cookie_session(&resp_headers))
                        .flatten();
                        let new_login = login_cookie.is_some();
                        if new_login {
                            state.invalidate_connection_cache();
                        }
                        if let Some(cookie) =
                            login_cookie.or_else(|| extract_session_cookie(&headers))
                        {
                            let desktop = state.clone();
                            let target = target.clone();
                            tokio::spawn(async move {
                                observe_work_session(
                                    &desktop, &target, generation, cookie, new_login,
                                )
                                .await;
                            });
                        }
                    }
                }
            }
            let stream = resp.bytes_stream();
            let mut out = Response::builder().status(status);
            for (name, value) in &resp_headers {
                if is_hop_by_hop(name) {
                    continue;
                }
                if name == reqwest::header::SET_COOKIE {
                    if !forward_session_cookie {
                        continue;
                    }
                    if let Ok(raw) = value.to_str() {
                        let cleaned = strip_secure_cookie_attribute(raw);
                        if let Ok(v) = HeaderValue::from_str(&cleaned) {
                            out = out.header(axum::http::header::SET_COOKIE, v);
                            continue;
                        }
                    }
                }
                if let (Ok(n), Ok(v)) = (
                    HeaderName::from_bytes(name.as_str().as_bytes()),
                    HeaderValue::from_bytes(value.as_bytes()),
                ) {
                    out = out.header(n, v);
                }
            }
            out.body(Body::from_stream(stream))
                .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
        }
        Err(_) => {
            state.record_connection_state(active_host, ServerState::Disconnected);
            (
                StatusCode::BAD_GATEWAY,
                Json(serde_json::json!({
                    "detail": state.unreachable_detail(active_host),
                    "code": "server_unreachable"
                })),
            )
                .into_response()
        }
    }
}

async fn observe_work_session(
    state: &ProxyState,
    target: &WorkTarget,
    generation: u64,
    cookie: String,
    new_login: bool,
) {
    let mut work = state.work.lock().await;
    if state.request_target() != (target.clone(), generation) {
        return;
    }
    let result = async {
        work.retarget(&state.client, target).await?;
        work.observe_session(&state.client, cookie, new_login).await
    }
    .await;
    if let Err(error) = result {
        eprintln!("{error}");
    }
    drop(work);
    state.update_tray();
}

async fn sign_out_work(state: &ProxyState, target: &WorkTarget, generation: u64) {
    let mut work = state.work.lock().await;
    if state.request_target() != (target.clone(), generation) {
        return;
    }
    state.config.write().unwrap().session_generation += 1;
    let result = async {
        work.retarget(&state.client, target).await?;
        work.sign_out(&state.client).await
    }
    .await;
    if let Err(error) = result {
        eprintln!("{error}");
    }
    drop(work);
    state.update_tray();
}

#[derive(Serialize)]
struct HostStatusResponse {
    mode: RunMode,
    status: crate::supervisor::ServerStatusSnapshot,
    settings: ServerConfig,
    hardware: crate::hardware::HardwareSummary,
    updates: crate::host_updater::UpdateStatus,
}

fn host_error(status: StatusCode, detail: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "detail": detail.into() }))).into_response()
}

/// What this computer runs, for Kadan Server's settings when Kadan hosts here.
async fn host_status(State(state): State<ProxyState>) -> Json<HostStatusResponse> {
    Json(HostStatusResponse {
        mode: state.mode(),
        status: state.supervisor.snapshot(),
        settings: state.supervisor.config(),
        hardware: tokio::task::spawn_blocking(collect_hardware)
            .await
            .unwrap_or_default(),
        updates: state.host_updater.status(),
    })
}

#[derive(Deserialize)]
struct HostSettingsRequest {
    settings: ServerConfig,
    #[serde(default)]
    restart: bool,
}

async fn put_host_settings(
    State(state): State<ProxyState>,
    Json(payload): Json<HostSettingsRequest>,
) -> Response {
    if let Err(detail) = save_host_config(&payload.settings) {
        return host_error(StatusCode::UNPROCESSABLE_ENTITY, detail);
    }
    if let Some(app) = &state.app_handle {
        use tauri_plugin_autostart::ManagerExt;
        let _ = if payload.settings.launch_at_login {
            app.as_ref().autolaunch().enable()
        } else {
            app.as_ref().autolaunch().disable()
        };
    }
    state
        .host_updater
        .set_data_dir(PathBuf::from(&payload.settings.data_dir));
    state.supervisor.update_config(payload.settings.clone());
    if payload.restart && state.mode() == RunMode::Host {
        if let Err(detail) = state.supervisor.start_all().await {
            return host_error(StatusCode::BAD_GATEWAY, detail);
        }
    }
    Json(payload.settings).into_response()
}

#[derive(Deserialize)]
struct HostServiceControlRequest {
    service: Option<String>,
}

fn parse_optional_service(body: &[u8]) -> Result<Option<ServiceId>, &'static str> {
    if body.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(None);
    }
    let parsed: HostServiceControlRequest =
        serde_json::from_slice(body).map_err(|_| "Invalid service control request.")?;
    match parsed.service.as_deref() {
        None | Some("") => Ok(None),
        Some(key) => ServiceId::from_key(key).map(Some).ok_or("Unknown service."),
    }
}

async fn host_start(State(state): State<ProxyState>, body: axum::body::Bytes) -> Response {
    let service = match parse_optional_service(&body) {
        Ok(svc) => svc,
        Err(detail) => return host_error(StatusCode::UNPROCESSABLE_ENTITY, detail),
    };
    state.invalidate_connection_cache();
    let result = match service {
        Some(id) => state.supervisor.start_one_service(id).await,
        None => state.supervisor.start_all().await,
    };
    match result {
        Ok(()) => Json(state.supervisor.snapshot()).into_response(),
        Err(detail) => host_error(StatusCode::BAD_GATEWAY, detail),
    }
}

async fn host_stop(State(state): State<ProxyState>, body: axum::body::Bytes) -> Response {
    let service = match parse_optional_service(&body) {
        Ok(svc) => svc,
        Err(detail) => return host_error(StatusCode::UNPROCESSABLE_ENTITY, detail),
    };
    state.invalidate_connection_cache();
    match service {
        Some(id) => state.supervisor.stop_one_service(id).await,
        None => state.supervisor.stop_all().await,
    }
    Json(state.supervisor.snapshot()).into_response()
}

#[derive(Deserialize)]
struct HostRestartRequest {
    service: String,
}

async fn host_restart(
    State(state): State<ProxyState>,
    Json(payload): Json<HostRestartRequest>,
) -> Response {
    let Some(id) = ServiceId::from_key(&payload.service) else {
        return host_error(StatusCode::UNPROCESSABLE_ENTITY, "Unknown service.");
    };
    match state.supervisor.restart_service(id).await {
        Ok(()) => Json(state.supervisor.snapshot()).into_response(),
        Err(detail) => host_error(StatusCode::BAD_GATEWAY, detail),
    }
}

#[derive(Deserialize)]
struct HostLogsQuery {
    service: Option<String>,
}

async fn host_logs(
    State(state): State<ProxyState>,
    axum::extract::Query(query): axum::extract::Query<HostLogsQuery>,
) -> Json<Vec<crate::supervisor::LogEntry>> {
    Json(state.supervisor.logs(query.service.as_deref()))
}

async fn relay_websocket(
    client_ws: WebSocket,
    upstream_url: String,
    cookie: Option<String>,
    origin: Option<String>,
    local_auth_token: Option<String>,
) {
    let Ok(mut ws_req) = upstream_url.into_client_request() else {
        return;
    };
    if let Some(cookie) = cookie {
        if let Ok(val) = cookie.parse() {
            ws_req.headers_mut().insert("cookie", val);
        }
    }
    if let Some(origin) = origin {
        if let Ok(val) = origin.parse() {
            ws_req.headers_mut().insert("origin", val);
        }
    }
    if let Some(token) = local_auth_token {
        if let Ok(val) = token.parse() {
            ws_req.headers_mut().insert(LOCAL_AUTH_TOKEN_HEADER, val);
        }
    }
    let Ok((upstream_ws, _)) = tokio_tungstenite::connect_async(ws_req).await else {
        return;
    };
    let (mut client_tx, mut client_rx) = client_ws.split();
    let (mut up_tx, mut up_rx) = upstream_ws.split();

    let c2u = async {
        while let Some(Ok(msg)) = client_rx.next().await {
            let mapped = match msg {
                AxumMsg::Text(t) => Some(TungMsg::Text(t.to_string().into())),
                AxumMsg::Binary(b) => Some(TungMsg::Binary(b)),
                AxumMsg::Ping(p) => Some(TungMsg::Ping(p)),
                AxumMsg::Pong(p) => Some(TungMsg::Pong(p)),
                AxumMsg::Close(_) => {
                    let _ = up_tx.send(TungMsg::Close(None)).await;
                    break;
                }
            };
            if let Some(m) = mapped {
                if up_tx.send(m).await.is_err() {
                    break;
                }
            }
        }
    };

    let u2c = async {
        while let Some(Ok(msg)) = up_rx.next().await {
            let mapped = match msg {
                TungMsg::Text(t) => Some(AxumMsg::Text(t.to_string().into())),
                TungMsg::Binary(b) => Some(AxumMsg::Binary(b)),
                TungMsg::Ping(p) => Some(AxumMsg::Ping(p)),
                TungMsg::Pong(p) => Some(AxumMsg::Pong(p)),
                TungMsg::Close(_) => {
                    let _ = client_tx.send(AxumMsg::Close(None)).await;
                    break;
                }
                TungMsg::Frame(_) => None,
            };
            if let Some(m) = mapped {
                if client_tx.send(m).await.is_err() {
                    break;
                }
            }
        }
    };

    tokio::select! {
        _ = c2u => {}
        _ = u2c => {}
    }
}

fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str().to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
    )
}

fn safe_join(root: &Path, req_path: &str) -> Option<PathBuf> {
    let rel = req_path.trim_start_matches('/');
    if rel.is_empty() {
        return None;
    }
    let candidate = root.join(rel);
    let canon_root = root.canonicalize().ok()?;
    let canon_cand = candidate.canonicalize().ok()?;
    if canon_cand.starts_with(&canon_root) && canon_cand.is_file() {
        Some(canon_cand)
    } else {
        None
    }
}

fn inject_desktop_flag(html: String) -> String {
    let snippet = "<script>window.__KADAN_DESKTOP__ = true;</script>";
    if let Some(idx) = html.find("<head>") {
        let mut out = String::with_capacity(html.len() + snippet.len());
        out.push_str(&html[..idx + 6]);
        out.push_str(snippet);
        out.push_str(&html[idx + 6..]);
        out
    } else {
        format!("{snippet}{html}")
    }
}

async fn serve_frontend(State(state): State<ProxyState>, req: Request) -> Response {
    let path = req.uri().path();
    if let Some(file_path) = safe_join(&state.web_root, path) {
        if let Ok(bytes) = tokio::fs::read(&file_path).await {
            let mime = mime_guess::from_path(&file_path).first_or_octet_stream();
            return (
                [(axum::http::header::CONTENT_TYPE, mime.as_ref().to_string())],
                bytes,
            )
                .into_response();
        }
    }

    if path.starts_with("/assets/") {
        return StatusCode::NOT_FOUND.into_response();
    }

    let index_path = state.web_root.join("index.html");
    match tokio::fs::read_to_string(&index_path).await {
        Ok(html) => Html(inject_desktop_flag(html)).into_response(),
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Html("<h1>Kadan frontend assets not found</h1>".to_string()),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::computer_config::{tests::TestDirectory, DeviceCredential};
    use serde_json::{json, Value};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tokio::sync::mpsc;

    #[test]
    fn only_kadans_own_page_may_read_the_clipboard() {
        let from = |origin: Option<&str>| {
            let mut headers = HeaderMap::new();
            if let Some(origin) = origin {
                headers.insert(axum::http::header::ORIGIN, origin.parse().unwrap());
            }
            from_own_page(&headers, "http://127.0.0.1:4100")
        };
        assert!(from(Some("http://127.0.0.1:4100")));
        assert!(!from(Some("http://127.0.0.1:4101")));
        assert!(!from(Some("https://example.com")));
        assert!(!from(None));
    }

    async fn mock_service(app: Router) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        address
    }

    #[test]
    fn maps_http_and_https_to_ws_and_wss() {
        assert_eq!(
            build_upstream_url("http://192.168.1.50:8630", "/api/agents/a/calls", true),
            "ws://192.168.1.50:8630/api/agents/a/calls"
        );
        assert_eq!(
            build_upstream_url("https://kadan.example/", "/api/agents/a/calls", true),
            "wss://kadan.example/api/agents/a/calls"
        );
    }

    #[test]
    fn injects_desktop_flag_into_head() {
        let html = "<!doctype html><html><head><title>Kadan</title></head><body></body></html>";
        let out = inject_desktop_flag(html.to_string());
        assert!(out.contains("<head><script>window.__KADAN_DESKTOP__ = true;</script><title>"));
    }

    #[test]
    fn validates_relative_download_urls_and_sanitizes_filenames() {
        assert!(is_valid_relative_download_url(
            "/kadan/api/group-chat/chatgpt-plugin.zip"
        ));
        assert!(!is_valid_relative_download_url("https://example.com/a.zip"));
        assert!(!is_valid_relative_download_url("//example.com/a.zip"));
        assert!(!is_valid_relative_download_url("/kadan\r\n/evil"));

        assert_eq!(
            sanitize_download_filename(
                Some("../evil/kadan-group-chat-plugin.zip"),
                "/kadan/api/group-chat/chatgpt-plugin.zip"
            ),
            "kadan-group-chat-plugin.zip"
        );
        assert_eq!(
            sanitize_download_filename(None, "/kadan/api/group-chat/chatgpt-plugin.zip?v=1"),
            "chatgpt-plugin.zip"
        );
        assert_eq!(sanitize_download_filename(Some("..."), "/"), "download");
    }

    #[test]
    fn unique_destination_path_avoids_overwriting_existing_files() {
        let tmp =
            std::env::temp_dir().join(format!("kadan-desktop-unique-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let first = unique_destination_path(&tmp, "kadan-group-chat-plugin.zip");
        assert_eq!(first, tmp.join("kadan-group-chat-plugin.zip"));
        std::fs::write(&first, b"one").unwrap();

        let second = unique_destination_path(&tmp, "kadan-group-chat-plugin.zip");
        assert_eq!(second, tmp.join("kadan-group-chat-plugin (1).zip"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn proxy_serves_config_and_relays_upstream() {
        let upstream_app = Router::new()
            .route(
                "/api/health",
                get(|| async {
                    Json(json!({"status": "ok", "version": "0.1.0", "app": "kadan-server"}))
                }),
            )
            .route(
                "/kadan/api/work/{collection}",
                get(
                    |axum::extract::Path(collection): axum::extract::Path<String>| async move {
                        Json(json!({"server": collection}))
                    },
                ),
            );
        let upstream_addr = mock_service(upstream_app).await;
        let directory = TestDirectory::new();
        let tmp = directory.0.clone();
        std::fs::write(
            tmp.join("index.html"),
            "<html><head><title>Test</title></head><body>ok</body></html>",
        )
        .unwrap();

        let work_app = Router::new()
            .route(
                "/api/work/upstream",
                axum::routing::put(|| async { StatusCode::OK }),
            )
            .route(
                "/api/work/harnesses/codex/sign-in",
                any(|| async { Json(json!({"status": "local sign-in"})) }),
            )
            .route(
                "/api/work/harnesses/codex/sign-in/submit",
                post(|| async { Json(json!({"status": "local submit"})) }),
            );
        let work_addr = mock_service(work_app).await;

        let cfg = DesktopConfig {
            mode: Some(RunMode::Connect),
            active_host: format!("http://{upstream_addr}"),
            saved_servers: vec![],
        };
        let host_config = ServerConfig {
            server_port: upstream_addr.port(),
            data_dir: tmp.to_string_lossy().to_string(),
            ..ServerConfig::default()
        };
        let computer = Arc::new(ComputerConfig::load(&tmp).unwrap());
        let (proxy_addr, desktop) = start_loopback_proxy(
            cfg,
            tmp.clone(),
            None,
            WorkSidecar::fixed_url(format!("http://{work_addr}")),
            computer.clone(),
            Arc::new(ServerSupervisor::new(host_config, None, None)),
            Arc::new(AppUpdater::new(tmp.clone())),
        )
        .await
        .unwrap();
        // Both desktop modes use the same Work URLs and the same native sign-in routes.
        let client = reqwest::Client::new();
        let base = format!("http://{proxy_addr}");
        for mode in [RunMode::Connect, RunMode::Host] {
            desktop.config.write().unwrap().desktop.mode = Some(mode);
            for collection in ["machines", "projects", "threads", "harnesses"] {
                let response: Value = client
                    .get(format!("{base}/kadan/api/work/{collection}"))
                    .send()
                    .await
                    .unwrap()
                    .error_for_status()
                    .unwrap()
                    .json()
                    .await
                    .unwrap();
                assert_eq!(response["server"], collection);
            }
            let sign_in = format!("{base}/kadan/api/work/harnesses/codex/sign-in");
            for method in [Method::GET, Method::POST, Method::DELETE] {
                let local: Value = client
                    .request(method, &sign_in)
                    .send()
                    .await
                    .unwrap()
                    .error_for_status()
                    .unwrap()
                    .json()
                    .await
                    .unwrap();
                assert_eq!(local["status"], "local sign-in");
            }
            let submitted: Value = client
                .post(format!("{sign_in}/submit"))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(submitted["status"], "local submit");
        }
        desktop.config.write().unwrap().desktop.mode = Some(RunMode::Connect);

        let preference = format!("{base}/__kadan_desktop__/work-computer");
        let original: Value = client
            .get(&preference)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            original,
            json!({
                "machine_id": computer.machine_id,
                "role": "remote",
                "keep_available_in_background": true,
                "auth_revoked": false,
            }),
        );
        assert!(desktop.hide_window_on_close());
        let updated: Value = client
            .put(&preference)
            .json(&json!({"keep_available_in_background": false}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(updated["keep_available_in_background"], false);
        assert_eq!(updated["machine_id"], original["machine_id"]);
        assert!(!desktop.hide_window_on_close());
        assert!(!ComputerConfig::load(&tmp)
            .unwrap()
            .keep_available_in_background());

        let html = client
            .get(format!("http://{proxy_addr}/"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(html.contains("window.__KADAN_DESKTOP__ = true"));

        let health: serde_json::Value = client
            .get(format!("http://{proxy_addr}/api/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(health["status"], "ok");

        let tested: serde_json::Value = client
            .post(format!("http://{proxy_addr}/__kadan_desktop__/test"))
            .json(&serde_json::json!({ "host": format!("http://{upstream_addr}") }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(tested["ok"], true);
        assert_eq!(tested["version"], "0.1.0");

        let host: serde_json::Value = client
            .get(format!("http://{proxy_addr}/__kadan_desktop__/host"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(host["mode"], "connect");
        assert_eq!(host["status"]["running"], false);
    }

    #[tokio::test]
    async fn hosting_sends_requests_to_this_computers_services() {
        let upstream_app = Router::new().route(
            "/api/health",
            get(|headers: HeaderMap| async move {
                Json(serde_json::json!({
                    "status": "ok",
                    "desktop_header": headers.contains_key("x-kadan-desktop-version"),
                }))
            }),
        );
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(upstream_listener, upstream_app).await;
        });
        let tmp = std::env::temp_dir().join(format!("kadan-host-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);

        let host = ServerConfig {
            server_port: upstream_addr.port(),
            ..ServerConfig::default()
        };
        let cfg = DesktopConfig {
            mode: Some(RunMode::Host),
            active_host: "http://192.0.2.1:9".to_string(),
            saved_servers: vec![],
        };
        let (proxy_addr, _) = start_loopback_proxy(
            cfg,
            tmp.clone(),
            None,
            WorkSidecar::fixed_url("http://127.0.0.1:9".to_string()),
            Arc::new(ComputerConfig::load(&tmp).unwrap()),
            Arc::new(ServerSupervisor::new(host, None, None)),
            Arc::new(AppUpdater::new(tmp.clone())),
        )
        .await
        .unwrap();

        let health: serde_json::Value = reqwest::Client::new()
            .get(format!("http://{proxy_addr}/api/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(health["status"], "ok");
        assert_eq!(health["desktop_header"], false);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn strips_secure_cookie_attribute_and_rewrites_proxy_origin() {
        assert_eq!(
            strip_secure_cookie_attribute(
                "kadan_session=kdn_own_abc; Max-Age=2592000; Path=/; HttpOnly; SameSite=Lax; Secure"
            ),
            "kadan_session=kdn_own_abc; Max-Age=2592000; Path=/; HttpOnly; SameSite=Lax"
        );
        assert_eq!(
            rewrite_proxy_origin_header(
                "http://127.0.0.1:51234",
                "http://127.0.0.1:51234",
                "https://kadan.tail1234.ts.net"
            ),
            "https://kadan.tail1234.ts.net"
        );
        assert_eq!(
            rewrite_proxy_origin_header(
                "http://127.0.0.1:51234/settings",
                "http://127.0.0.1:51234",
                "https://kadan.tail1234.ts.net"
            ),
            "https://kadan.tail1234.ts.net/settings"
        );
        // Untrusted third-party Origin is never rewritten.
        assert_eq!(
            rewrite_proxy_origin_header(
                "https://evil.example",
                "http://127.0.0.1:51234",
                "https://kadan.tail1234.ts.net"
            ),
            "https://evil.example"
        );
    }

    #[tokio::test]
    async fn host_mode_sends_local_auth_token_and_connect_mode_does_not() {
        let upstream_app = Router::new().route(
            "/kadan/api/echo",
            get(|headers: HeaderMap| async move {
                Json(serde_json::json!({
                    "local_token": headers
                        .get(LOCAL_AUTH_TOKEN_HEADER)
                        .and_then(|v| v.to_str().ok()),
                    "origin": headers
                        .get(axum::http::header::ORIGIN)
                        .and_then(|v| v.to_str().ok()),
                }))
            }),
        );
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(upstream_listener, upstream_app).await;
        });

        let tmp =
            std::env::temp_dir().join(format!("kadan-auth-proxy-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);

        let host_cfg = ServerConfig {
            server_port: upstream_addr.port(),
            ..ServerConfig::default()
        };
        let supervisor = Arc::new(ServerSupervisor::new(host_cfg, None, None));
        let expected_token = supervisor.local_auth_token().to_string();

        // Host mode injects supervisor local auth token.
        let (host_proxy_addr, _) = start_loopback_proxy(
            DesktopConfig {
                mode: Some(RunMode::Host),
                active_host: format!("http://{upstream_addr}"),
                saved_servers: vec![],
            },
            tmp.clone(),
            None,
            WorkSidecar::fixed_url("http://127.0.0.1:9".to_string()),
            Arc::new(ComputerConfig::load(&tmp).unwrap()),
            supervisor.clone(),
            Arc::new(AppUpdater::new(tmp.clone())),
        )
        .await
        .unwrap();

        let client = reqwest::Client::new();
        let host_resp: serde_json::Value = client
            .get(format!("http://{host_proxy_addr}/kadan/api/echo"))
            .header("Origin", format!("http://{host_proxy_addr}"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(host_resp["local_token"], expected_token);
        assert_eq!(host_resp["origin"], format!("http://{upstream_addr}"));

        // Connect mode never forwards local auth token (even if supplied by caller).
        let (connect_proxy_addr, _) = start_loopback_proxy(
            DesktopConfig {
                mode: Some(RunMode::Connect),
                active_host: format!("http://{upstream_addr}"),
                saved_servers: vec![],
            },
            tmp.clone(),
            None,
            WorkSidecar::fixed_url("http://127.0.0.1:9".to_string()),
            Arc::new(ComputerConfig::load(&tmp).unwrap()),
            supervisor,
            Arc::new(AppUpdater::new(tmp.clone())),
        )
        .await
        .unwrap();

        let connect_resp: serde_json::Value = client
            .get(format!("http://{connect_proxy_addr}/kadan/api/echo"))
            .header(LOCAL_AUTH_TOKEN_HEADER, "spoofed")
            .header("Origin", format!("http://{connect_proxy_addr}"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(connect_resp["local_token"].is_null());
        assert_eq!(connect_resp["origin"], format!("http://{upstream_addr}"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
    #[derive(Clone)]
    struct WorkServerMock {
        login_count: Arc<AtomicUsize>,
        mint_count: Arc<AtomicUsize>,
        registrations: mpsc::UnboundedSender<(HeaderMap, Value)>,
        minted: mpsc::UnboundedSender<(HeaderMap, Value)>,
        offline: mpsc::UnboundedSender<(String, HeaderMap)>,
    }

    async fn next_event<T>(events: &mut mpsc::UnboundedReceiver<T>) -> T {
        tokio::time::timeout(Duration::from_secs(5), events.recv())
            .await
            .expect("mock service did not receive an update")
            .unwrap()
    }

    #[tokio::test]
    async fn connect_sign_in_hands_off_device_tokens_and_stays_offline_after_revocation() {
        let directory = TestDirectory::new();
        let computer = Arc::new(ComputerConfig::load(&directory.0).unwrap());
        let (registered_tx, mut registered_rx) = mpsc::unbounded_channel();
        let (minted_tx, mut minted_rx) = mpsc::unbounded_channel();
        let (offline_tx, mut offline_rx) = mpsc::unbounded_channel();
        let server_state = WorkServerMock {
            login_count: Arc::new(AtomicUsize::new(0)),
            mint_count: Arc::new(AtomicUsize::new(0)),
            registrations: registered_tx,
            minted: minted_tx,
            offline: offline_tx,
        };
        let server = mock_service(
            Router::new()
                .route(
                    LOGIN_PATH,
                    post(|State(server): State<WorkServerMock>| async move {
                        let login = server.login_count.fetch_add(1, Ordering::Relaxed) + 1;
                        (
                            [(
                                axum::http::header::SET_COOKIE,
                                format!("kadan_session=owner-{login}; Path=/; HttpOnly; Secure"),
                            )],
                            Json(json!({"authenticated": true})),
                        )
                    }),
                )
                .route(
                    LOGOUT_PATH,
                    post(|| async {
                        (
                            [(
                                axum::http::header::SET_COOKIE,
                                "kadan_session=; Max-Age=0; Path=/; HttpOnly",
                            )],
                            Json(json!({"ok": true})),
                        )
                    }),
                )
                .route(
                    "/kadan/api/work/projects",
                    get(|| async { Json(json!([])) }),
                )
                .route(
                    "/kadan/api/work/machines",
                    post(
                        |State(server): State<WorkServerMock>,
                         headers: HeaderMap,
                         Json(body): Json<Value>| async move {
                            server.registrations.send((headers, body)).unwrap();
                            StatusCode::CREATED
                        },
                    ),
                )
                .route(
                    WORK_DEVICE_TOKEN_PATH,
                    post(
                        |State(server): State<WorkServerMock>,
                         headers: HeaderMap,
                         Json(body): Json<Value>| async move {
                            let token = server.mint_count.fetch_add(1, Ordering::Relaxed) + 1;
                            server.minted.send((headers, body)).unwrap();
                            (
                                StatusCode::CREATED,
                                Json(json!({"token": format!("device-token-{token}")})),
                            )
                        },
                    ),
                )
                .route(
                    "/kadan/api/work/machines/{machine}/offline",
                    post(
                        |State(server): State<WorkServerMock>,
                         axum::extract::Path(machine): axum::extract::Path<String>,
                         headers: HeaderMap| async move {
                            server.offline.send((machine, headers)).unwrap();
                            StatusCode::OK
                        },
                    ),
                )
                .with_state(server_state.clone()),
        )
        .await;

        let revoked = Arc::new(AtomicBool::new(false));
        let (handoff_tx, mut handoff_rx) = mpsc::unbounded_channel();
        let sidecar = mock_service(
            Router::new()
                .route(
                    "/api/work/health",
                    get(|State(revoked): State<Arc<AtomicBool>>| async move {
                        Json(json!({"auth_revoked": revoked.load(Ordering::Relaxed)}))
                    }),
                )
                .route(
                    "/api/work/upstream",
                    axum::routing::put({
                        let revoked = revoked.clone();
                        move |Json(upstream): Json<Value>| async move {
                            revoked.store(false, Ordering::Relaxed);
                            handoff_tx.send(upstream).unwrap();
                            StatusCode::OK
                        }
                    }),
                )
                .with_state(revoked.clone()),
        )
        .await;

        let active_host = format!("http://{server}");
        let (proxy, desktop) = start_loopback_proxy(
            DesktopConfig {
                mode: Some(RunMode::Connect),
                active_host: active_host.clone(),
                saved_servers: vec![],
            },
            directory.0.clone(),
            None,
            WorkSidecar::fixed_url(format!("http://{sidecar}")),
            computer.clone(),
            Arc::new(ServerSupervisor::new(ServerConfig::default(), None, None)),
            Arc::new(AppUpdater::new(directory.0.clone())),
        )
        .await
        .unwrap();
        let client = reqwest::Client::new();
        let proxy = format!("http://{proxy}");
        let control = format!("{proxy}/__kadan_desktop__/work-computer");

        let login = client
            .post(format!("{proxy}{LOGIN_PATH}"))
            .send()
            .await
            .unwrap();
        assert!(login.status().is_success());
        assert_eq!(
            extract_set_cookie_session(login.headers()).as_deref(),
            Some("owner-1")
        );
        assert!(!login.text().await.unwrap().contains("device-token"));

        let (headers, registered) = next_event(&mut registered_rx).await;
        assert_eq!(headers[axum::http::header::COOKIE], "kadan_session=owner-1");
        assert_eq!(headers[axum::http::header::ORIGIN], active_host);
        assert_eq!(registered["id"], computer.machine_id);
        assert_eq!(registered["role"], "remote");
        assert_eq!(registered["os"], std::env::consts::OS);
        assert_eq!(registered["app_version"], env!("CARGO_PKG_VERSION"));
        let (headers, minted) = next_event(&mut minted_rx).await;
        assert_eq!(headers[axum::http::header::COOKIE], "kadan_session=owner-1");
        assert_eq!(headers[axum::http::header::ORIGIN], active_host);
        assert_eq!(minted["machine_id"], computer.machine_id);
        assert_eq!(minted["label"], registered["hostname"]);
        let upstream = next_event(&mut handoff_rx).await;
        assert_eq!(upstream["active_host"], active_host);
        assert_eq!(upstream["machine_id"], computer.machine_id);
        assert_eq!(upstream["machine_role"], "remote");
        assert_eq!(upstream["app_version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(upstream["device_token"], "device-token-1");
        assert!(upstream["session_cookie"].is_null());
        assert!(upstream["local_auth_token"].is_null());
        assert!(matches!(
            ComputerConfig::load(&directory.0).unwrap().device_credential(&active_host).unwrap(),
            Some(DeviceCredential::Active { token, .. }) if token == "device-token-1"
        ));

        for path in ["work-computer", "config"] {
            let public = client
                .get(format!("{proxy}/__kadan_desktop__/{path}"))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap()
                .text()
                .await
                .unwrap();
            assert!(!public.contains("device-token-1"));
            assert!(!public.contains("device_token"));
        }
        for path in [
            WORK_DEVICE_TOKEN_PATH,
            "/kadan/api/auth/%77ork-device-token",
        ] {
            let protected = client
                .post(format!("{proxy}{path}"))
                .header(axum::http::header::COOKIE, "kadan_session=owner-1")
                .send()
                .await
                .unwrap();
            assert_eq!(protected.status(), StatusCode::NOT_FOUND);
        }

        revoked.store(true, Ordering::Relaxed);
        let status: Value = client
            .get(&control)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status["auth_revoked"], true);
        assert!(matches!(
            ComputerConfig::load(&directory.0)
                .unwrap()
                .device_credential(&active_host)
                .unwrap(),
            Some(DeviceCredential::Revoked { .. })
        ));
        let (target, generation) = desktop.request_target();
        observe_work_session(&desktop, &target, generation, "owner-1".into(), false).await;
        assert_eq!(server_state.mint_count.load(Ordering::Relaxed), 1);

        // A valid cookie on an ordinary Work request can establish a new connection too.
        client
            .get(format!("{proxy}/kadan/api/work/projects"))
            .header(axum::http::header::COOKIE, "kadan_session=owner-2")
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let upstream = next_event(&mut handoff_rx).await;
        assert_eq!(upstream["device_token"], "device-token-2");
        let status: Value = client
            .get(&control)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status["auth_revoked"], false);

        client
            .post(format!("{proxy}{LOGOUT_PATH}"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let detached = next_event(&mut handoff_rx).await;
        assert!(detached["machine_id"].is_null());
        let (machine, headers) = next_event(&mut offline_rx).await;
        assert_eq!(machine, computer.machine_id);
        assert_eq!(
            headers[axum::http::header::AUTHORIZATION],
            "Bearer device-token-2"
        );
        assert!(computer.device_credential(&active_host).unwrap().is_none());
        observe_work_session(&desktop, &target, generation, "owner-2".into(), false).await;
        assert_eq!(server_state.mint_count.load(Ordering::Relaxed), 2);

        // Quit sends offline before exit while retaining the credential for next launch.
        client
            .post(format!("{proxy}{LOGIN_PATH}"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let upstream = next_event(&mut handoff_rx).await;
        assert_eq!(upstream["device_token"], "device-token-3");
        desktop.shutdown().await;
        assert!(next_event(&mut handoff_rx).await["machine_id"].is_null());
        let (machine, headers) = next_event(&mut offline_rx).await;
        assert_eq!(machine, computer.machine_id);
        assert_eq!(
            headers[axum::http::header::AUTHORIZATION],
            "Bearer device-token-3"
        );
        assert!(matches!(
            computer.device_credential(&active_host).unwrap(),
            Some(DeviceCredential::Active { token, .. }) if token == "device-token-3"
        ));
    }
    #[tokio::test]
    async fn switching_servers_detaches_from_the_old_server_and_uses_the_destination_token() {
        let directory = TestDirectory::new();
        let computer = Arc::new(ComputerConfig::load(&directory.0).unwrap());
        let (offline, mut offline_events) = mpsc::unbounded_channel();
        let server = Router::new().route(
            "/kadan/api/work/machines/{machine}/offline",
            post(move |headers: HeaderMap| async move {
                offline
                    .send(headers[axum::http::header::AUTHORIZATION].clone())
                    .unwrap();
                StatusCode::OK
            }),
        );
        let first = format!("http://{}", mock_service(server.clone()).await);
        let second = format!("http://{}", mock_service(server).await);
        for (host, token) in [(&first, "token-a"), (&second, "token-b")] {
            computer
                .set_device_credential(
                    host,
                    Some(DeviceCredential::Active {
                        token: token.into(),
                        session_hash: "test".into(),
                    }),
                )
                .unwrap();
        }

        let (handoff, mut updates) = mpsc::unbounded_channel();
        let sidecar = mock_service(
            Router::new()
                .route(
                    "/api/work/upstream",
                    axum::routing::put(move |Json(update): Json<Value>| async move {
                        handoff.send(update).unwrap();
                        StatusCode::OK
                    }),
                )
                .route(
                    "/api/work/health",
                    get(|| async { Json(json!({"auth_revoked": false})) }),
                ),
        )
        .await;
        let mut config = DesktopConfig {
            mode: Some(RunMode::Connect),
            active_host: first.clone(),
            saved_servers: vec![],
        };
        let (proxy, desktop) = start_loopback_proxy(
            config.clone(),
            directory.0.clone(),
            None,
            WorkSidecar::fixed_url(format!("http://{sidecar}")),
            computer.clone(),
            Arc::new(ServerSupervisor::new(ServerConfig::default(), None, None)),
            Arc::new(AppUpdater::new(directory.0.clone())),
        )
        .await
        .unwrap();

        desktop.maintain_work().await;
        let old = next_event(&mut updates).await;
        assert_eq!(old["active_host"], first);
        assert_eq!(old["device_token"], "token-a");

        config.active_host = second.clone();
        let response = reqwest::Client::new()
            .put(format!("http://{proxy}/__kadan_desktop__/config"))
            .json(&config)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        assert!(response.headers()[axum::http::header::SET_COOKIE]
            .to_str()
            .unwrap()
            .contains("Max-Age=0"));

        assert!(next_event(&mut updates).await["machine_id"].is_null());
        assert_eq!(next_event(&mut offline_events).await, "Bearer token-a");
        let new = next_event(&mut updates).await;
        assert_eq!(new["active_host"], second);
        assert_eq!(new["device_token"], "token-b");
        assert_eq!(new["machine_id"], old["machine_id"]);
        assert!(new["session_cookie"].is_null());
        assert!(matches!(
            computer.device_credential(&first).unwrap(),
            Some(DeviceCredential::Active { token, .. }) if token == "token-a"
        ));
    }

    #[test]
    fn host_service_control_request_parses_empty_and_named_services() {
        assert_eq!(parse_optional_service(b""), Ok(None));
        assert_eq!(parse_optional_service(b"   "), Ok(None));
        assert_eq!(
            parse_optional_service(br#"{"service":"worker"}"#),
            Ok(Some(ServiceId::Worker))
        );
        assert_eq!(
            parse_optional_service(br#"{"service":"runner"}"#),
            Ok(Some(ServiceId::Runner))
        );
        assert_eq!(parse_optional_service(br#"{"service":null}"#), Ok(None));
        assert!(parse_optional_service(br#"{"service":"unknown"}"#).is_err());
    }

    #[tokio::test]
    async fn offline_server_routes_work_api_to_local_sidecar_and_reports_disconnected() {
        let directory = TestDirectory::new();
        let computer = Arc::new(ComputerConfig::load(&directory.0).unwrap());

        // Allocate and immediately drop a loopback port so connecting fails fast.
        let closed_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let offline_host = format!("http://127.0.0.1:{closed_port}");

        let sidecar = mock_service(
            Router::new()
                .route(
                    "/api/work/upstream",
                    axum::routing::put(|| async { StatusCode::OK }),
                )
                .route(
                    "/api/work/health",
                    get(|| async {
                        Json(json!({
                            "auth_revoked": false,
                            "local_store_enabled": true,
                            "local_active_runs": 0,
                            "dirty_sync_pending": false,
                            "registered_upstream": false
                        }))
                    }),
                )
                .route(
                    "/api/work/threads",
                    get(|headers: HeaderMap| async move {
                        let mode = headers
                            .get(WORK_MODE_HEADER)
                            .and_then(|v| v.to_str().ok())
                            .unwrap_or("");
                        Json(json!([{"id": "local-thread-1", "mode": mode}]))
                    }),
                ),
        )
        .await;

        let config = DesktopConfig {
            mode: Some(RunMode::Connect),
            active_host: offline_host.clone(),
            saved_servers: vec![],
        };
        let (proxy, _desktop) = start_loopback_proxy(
            config,
            directory.0.clone(),
            None,
            WorkSidecar::fixed_url(format!("http://{sidecar}")),
            computer,
            Arc::new(ServerSupervisor::new(ServerConfig::default(), None, None)),
            Arc::new(AppUpdater::new(directory.0.clone())),
        )
        .await
        .unwrap();

        let client = reqwest::Client::new();
        let conn: Value = client
            .get(format!("http://{proxy}/__kadan_desktop__/connection"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(conn["server_state"], "disconnected");
        assert_eq!(conn["work_local_ready"], true);

        let threads: Value = client
            .get(format!("http://{proxy}/kadan/api/work/threads"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(threads[0]["id"], "local-thread-1");
        assert_eq!(threads[0]["mode"], "local");
    }

    #[tokio::test]
    async fn reconnected_server_keeps_local_work_until_dirty_sync_settles() {
        let directory = TestDirectory::new();
        let computer = Arc::new(ComputerConfig::load(&directory.0).unwrap());
        let dirty = Arc::new(AtomicBool::new(true));
        let (sync_tx, mut sync_rx) = tokio::sync::mpsc::unbounded_channel::<()>();

        let upstream = mock_service(
            Router::new()
                .route(
                    AUTH_STATUS_PATH,
                    get(|| async { Json(json!({"authenticated": true, "configured": true})) }),
                )
                .route(
                    "/kadan/api/work/threads",
                    get(|| async { Json(json!([{"source": "server"}])) }),
                ),
        )
        .await;

        let dirty_health = dirty.clone();
        let sidecar = mock_service(
            Router::new()
                .route(
                    "/api/work/upstream",
                    axum::routing::put(|| async { StatusCode::OK }),
                )
                .route(
                    "/api/work/health",
                    get(move || {
                        let dirty_health = dirty_health.clone();
                        async move {
                            Json(json!({
                                "auth_revoked": false,
                                "local_store_enabled": true,
                                "local_active_runs": 0,
                                "dirty_sync_pending": dirty_health.load(Ordering::Relaxed),
                                "registered_upstream": true
                            }))
                        }
                    }),
                )
                .route(
                    "/api/work/sync/now",
                    post(move || {
                        let sync_tx = sync_tx.clone();
                        async move {
                            let _ = sync_tx.send(());
                            Json(json!({"synced": true}))
                        }
                    }),
                )
                .route(
                    "/api/work/threads",
                    get(|| async { Json(json!([{"source": "local"}])) }),
                ),
        )
        .await;

        let config = DesktopConfig {
            mode: Some(RunMode::Connect),
            active_host: format!("http://{upstream}"),
            saved_servers: vec![],
        };
        let (proxy, desktop) = start_loopback_proxy(
            config,
            directory.0.clone(),
            None,
            WorkSidecar::fixed_url(format!("http://{sidecar}")),
            computer,
            Arc::new(ServerSupervisor::new(ServerConfig::default(), None, None)),
            Arc::new(AppUpdater::new(directory.0.clone())),
        )
        .await
        .unwrap();
        desktop.maintain_work().await;

        let client = reqwest::Client::new();
        // Establish the connected state first and drain the transition's sync trigger.
        let (connected_state, _) = desktop.probe_server_state(None, true).await;
        assert_eq!(connected_state, ServerState::Connected);
        tokio::time::timeout(std::time::Duration::from_secs(2), sync_rx.recv())
            .await
            .expect("initial reconnect should trigger background sync")
            .expect("sync channel open");
        while sync_rx.try_recv().is_ok() {}

        // While dirty_sync_pending is true, a subsequent Work request stays on the local
        // sidecar and independently triggers another background dirty sync.
        let while_dirty: Value = client
            .get(format!("http://{proxy}/kadan/api/work/threads"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(while_dirty[0]["source"], "local");
        tokio::time::timeout(std::time::Duration::from_secs(2), sync_rx.recv())
            .await
            .expect("dirty Work request should trigger another background sync")
            .expect("sync channel open");

        // Once dirty_sync_pending clears, Work requests route back to Kadan Server.
        dirty.store(false, Ordering::Relaxed);
        let after_sync: Value = client
            .get(format!("http://{proxy}/kadan/api/work/threads"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(after_sync[0]["source"], "server");
    }

    #[tokio::test]
    async fn local_agent_toggle_and_direct_loopback_routing_work_when_server_offline() {
        let directory = TestDirectory::new();
        let computer = Arc::new(ComputerConfig::load(&directory.0).unwrap());
        let machine_id = computer.machine_id.clone();

        // Mock local loopback agent API (stands in for this computer's local agent stack)
        let local_agent_api = mock_service(Router::new().route(
            "/kadan/api/agents",
            get(|headers: HeaderMap| async move {
                let has_local_tok = headers.contains_key(LOCAL_AUTH_TOKEN_HEADER);
                Json(json!([{ "source": "local_agent", "authed": has_local_tok }]))
            }),
        ))
        .await;

        let server_cfg = ServerConfig {
            server_port: local_agent_api.port(),
            data_dir: directory.0.to_string_lossy().to_string(),
            ..ServerConfig::default()
        };

        // Connect mode pointing at an unreachable remote server
        let config = DesktopConfig {
            mode: Some(RunMode::Connect),
            active_host: "http://127.0.0.1:1".to_string(),
            saved_servers: vec![],
        };
        let (proxy, _desktop) = start_loopback_proxy(
            config,
            directory.0.clone(),
            None,
            WorkSidecar::fixed_url("http://127.0.0.1:1".to_string()),
            computer.clone(),
            Arc::new(ServerSupervisor::new(server_cfg, None, None)),
            Arc::new(AppUpdater::new(directory.0.clone())),
        )
        .await
        .unwrap();

        let client = reqwest::Client::new();
        // Default on a fresh Connect machine with no local data is false
        let initial: Value = client
            .get(format!("http://{proxy}/__kadan_desktop__/local-agent"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(initial["local_agent_enabled"], false);
        assert_eq!(initial["machine_id"], machine_id);

        // Enable local agent preference directly and verify direct loopback routing works offline
        computer.set_local_agent_enabled(true).unwrap();
        let via_header: Value = client
            .get(format!("http://{proxy}/kadan/api/agents"))
            .header(TARGET_MACHINE_HEADER, &machine_id)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(via_header[0]["source"], "local_agent");
        assert_eq!(via_header[0]["authed"], true);

        let via_prefix: Value = client
            .get(format!("http://{proxy}/__kadan_local__/kadan/api/agents"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(via_prefix[0]["source"], "local_agent");
        assert_eq!(via_prefix[0]["authed"], true);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_requests_share_proxy_state_handles_across_workers() {
        let directory = TestDirectory::new();
        let computer = Arc::new(ComputerConfig::load(&directory.0).unwrap());
        let upstream = mock_service(Router::new().route(
            "/kadan/api/ping",
            get(|| async { Json(json!({ "ok": true })) }),
        ))
        .await;

        let server_cfg = ServerConfig {
            server_port: upstream.port(),
            data_dir: directory.0.to_string_lossy().to_string(),
            ..ServerConfig::default()
        };
        let (proxy, desktop) = start_loopback_proxy(
            DesktopConfig {
                mode: Some(RunMode::Host),
                active_host: String::new(),
                saved_servers: vec![],
            },
            directory.0.clone(),
            None,
            WorkSidecar::fixed_url("http://127.0.0.1:1".to_string()),
            computer,
            Arc::new(ServerSupervisor::new(server_cfg, None, None)),
            Arc::new(AppUpdater::new(directory.0.clone())),
        )
        .await
        .unwrap();

        // Keep AppHandle behind Arc so per-request ProxyState clones never
        // clone or drop Tauri's runtime handle on Tokio worker threads.
        let _: &Option<Arc<tauri::AppHandle>> = &desktop.app_handle;
        let cloned = desktop.clone();
        assert!(Arc::ptr_eq(&desktop.config, &cloned.config));
        assert!(Arc::ptr_eq(&desktop.supervisor, &cloned.supervisor));

        let client = reqwest::Client::new();
        let mut tasks = tokio::task::JoinSet::new();
        for idx in 0..32 {
            let client = client.clone();
            let url = match idx % 3 {
                0 => format!("http://{proxy}/__kadan_desktop__/config"),
                1 => format!("http://{proxy}/__kadan_desktop__/local-agent"),
                _ => format!("http://{proxy}/kadan/api/ping"),
            };
            tasks.spawn(async move {
                let resp = client.get(&url).send().await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK);
                let body: Value = resp.json().await.unwrap();
                body
            });
        }

        let mut completed = 0;
        while let Some(res) = tasks.join_next().await {
            let body = res.unwrap();
            assert!(body.is_object());
            completed += 1;
        }
        assert_eq!(completed, 32);
    }
}
