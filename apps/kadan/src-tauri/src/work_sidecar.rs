use crate::config::RunMode;
use axum::http::header::{COOKIE, ORIGIN};
use serde::{Deserialize, Serialize};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

#[derive(Debug, Clone)]
pub struct SidecarPaths {
    pub python_bin: Option<PathBuf>,
    pub services_root: Option<PathBuf>,
}

fn find_first_existing(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|p| p.exists()).cloned()
}

pub fn discover_sidecar_paths(resource_dir: Option<&Path>) -> SidecarPaths {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let dev_repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(|p| p.to_path_buf());

    let mut python_candidates = Vec::new();
    let mut services_candidates = Vec::new();

    if let Ok(explicit_py) = std::env::var("KADAN_DESKTOP_PYTHON") {
        if !explicit_py.trim().is_empty() {
            python_candidates.push(PathBuf::from(explicit_py));
        }
    }
    if let Ok(explicit_services) = std::env::var("KADAN_DESKTOP_SERVICES_DIR") {
        if !explicit_services.trim().is_empty() {
            services_candidates.push(PathBuf::from(explicit_services));
        }
    }

    if let Some(res) = resource_dir {
        // "runtime" is the bundled server runtime, which also carries the Work package.
        for name in ["work-runtime", "runtime"] {
            let rt = res.join(name);
            #[cfg(windows)]
            python_candidates.push(rt.join("venv/Scripts/python.exe"));
            #[cfg(not(windows))]
            python_candidates.push(rt.join("venv/bin/python"));
            services_candidates.push(rt.join("services"));
        }
    }

    if let Some(exe) = exe_dir {
        let rt = exe.join("work-runtime");
        #[cfg(windows)]
        python_candidates.push(rt.join("venv/Scripts/python.exe"));
        #[cfg(not(windows))]
        python_candidates.push(rt.join("venv/bin/python"));
        services_candidates.push(rt.join("services"));
    }

    if let Some(repo) = dev_repo {
        let bundled_runtime = repo.join("apps/kadan/src-tauri/resources/runtime");
        #[cfg(windows)]
        {
            python_candidates.push(bundled_runtime.join("venv/Scripts/python.exe"));
            python_candidates.push(repo.join(".venv/Scripts/python.exe"));
        }
        #[cfg(not(windows))]
        {
            python_candidates.push(bundled_runtime.join("venv/bin/python"));
            python_candidates.push(repo.join(".venv/bin/python"));
        }
        services_candidates.push(bundled_runtime.join("services"));
        services_candidates.push(repo.join("services"));
    }

    SidecarPaths {
        python_bin: find_first_existing(&python_candidates),
        services_root: find_first_existing(&services_candidates),
    }
}

fn allocate_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Could not allocate a local port for Work: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Could not read allocated local port for Work: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

fn build_pythonpath(services_root: &Path) -> String {
    let mut parts: Vec<PathBuf> = vec![
        services_root.join("kadan"),
        services_root.join("tsuchi"),
        services_root.join("tracing"),
    ];
    if let Ok(existing) = std::env::var("PYTHONPATH") {
        if !existing.trim().is_empty() {
            parts.push(PathBuf::from(existing));
        }
    }
    std::env::join_paths(parts)
        .ok()
        .and_then(|os| os.into_string().ok())
        .unwrap_or_else(|| services_root.join("kadan").display().to_string())
}

pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const LOCAL_AUTH_TOKEN_HEADER: &str = "x-kadan-local-token";
pub const OWNER_SESSION_COOKIE: &str = "kadan_session";

#[derive(Clone, PartialEq, Serialize)]
pub struct WorkUpstream {
    pub active_host: String,
    pub machine_id: String,
    pub machine_role: &'static str,
    pub app_version: &'static str,
    pub local_auth_token: Option<String>,
    pub local_api_url: Option<String>,
    pub local_host_auth_token: Option<String>,
    pub device_token: Option<String>,
    pub session_cookie: Option<String>,
}

impl WorkUpstream {
    pub fn has_auth(&self) -> bool {
        self.local_auth_token.is_some()
            || self.device_token.is_some()
            || self.session_cookie.is_some()
    }

    pub async fn mark_offline(&self, client: &reqwest::Client) -> Result<(), String> {
        if !self.has_auth() {
            return Ok(());
        }
        let path = format!("/kadan/api/work/machines/{}/offline", self.machine_id);
        let mut request = client
            .post(format!("{}{path}", self.active_host))
            .timeout(Duration::from_secs(2));
        if let Some(token) = &self.local_auth_token {
            request = request.header(LOCAL_AUTH_TOKEN_HEADER, token);
        } else if let Some(token) = &self.device_token {
            request = request.bearer_auth(token);
        } else if let Some(cookie) = &self.session_cookie {
            let origin = url::Url::parse(&self.active_host)
                .map_err(|error| error.to_string())?
                .origin()
                .ascii_serialization();
            request = request
                .header(COOKIE, format!("{OWNER_SESSION_COOKIE}={cookie}"))
                .header(ORIGIN, origin);
        }
        let response = request.send().await.map_err(|error| error.to_string())?;
        if !response.status().is_success() {
            return Err(format!("Kadan Server returned {}", response.status()));
        }
        Ok(())
    }
}

#[derive(Clone, Deserialize)]
pub struct WorkHealth {
    pub auth_revoked: bool,
    #[serde(default)]
    pub instance_id: Option<String>,
    #[serde(default)]
    pub lifetime: Option<String>,
    #[serde(default)]
    pub active_runs: usize,
    #[serde(default)]
    pub local_active_runs: usize,
    #[serde(default)]
    pub local_store_enabled: bool,
    #[serde(default)]
    pub dirty_sync_pending: bool,
}

pub const SIDECAR_RECORD_FILE: &str = "work-sidecar.json";
const LEASE_RENEW_EVERY: Duration = Duration::from_secs(4);

/// Stable identifier for the bundled runtime.
/// On Linux AppImage, `services_root` lives inside an ephemeral `/tmp/.mount_*`
/// directory that changes on every launch, so identify by the AppImage path instead.
fn runtime_identity(services_root: &Path, appimage: Option<&str>) -> String {
    if let Some(path) = appimage.map(str::trim).filter(|path| !path.is_empty()) {
        return format!("appimage:{path}");
    }
    services_root.display().to_string()
}

fn current_appimage() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        std::env::var("APPIMAGE").ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Where a running sidecar can be found again after the app restarts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SidecarRecord {
    port: u16,
    pid: u32,
    instance_id: String,
    app_version: String,
    runtime: String,
}

impl SidecarRecord {
    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// False for a sidecar left behind by another version of Kadan.
    fn matches_app(&self, runtime: Option<&str>) -> bool {
        self.app_version == APP_VERSION && Some(self.runtime.as_str()) == runtime
    }
}

fn read_record(path: &Path) -> Option<SidecarRecord> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn write_record(path: &Path, record: &SidecarRecord) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let body = serde_json::to_vec(record).map_err(|error| error.to_string())?;
    std::fs::write(path, body).map_err(|error| error.to_string())
}

fn remove_record(path: &Path) {
    if let Err(error) = std::fs::remove_file(path) {
        if error.kind() != std::io::ErrorKind::NotFound {
            eprintln!("Could not forget the previous local Work process: {error}");
        }
    }
}

fn process_exists(pid: u32) -> bool {
    let pid = sysinfo::Pid::from_u32(pid);
    let mut system = sysinfo::System::new();
    system.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::Some(&[pid]),
        true,
        sysinfo::ProcessRefreshKind::nothing(),
    );
    system.process(pid).is_some()
}

fn kill_process(pid: u32) {
    let pid = sysinfo::Pid::from_u32(pid);
    let mut system = sysinfo::System::new();
    system.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::Some(&[pid]),
        true,
        sysinfo::ProcessRefreshKind::nothing(),
    );
    if let Some(process) = system.process(pid) {
        if !process.kill() {
            eprintln!("Could not stop the local Work process.");
        }
    }
}

async fn wait_for_exit(pid: u32, limit: Duration) -> bool {
    let deadline = tokio::time::Instant::now() + limit;
    while process_exists(pid) {
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    true
}

async fn fetch_health(client: &reqwest::Client, base_url: &str) -> Option<WorkHealth> {
    client
        .get(format!("{base_url}/api/work/health"))
        .timeout(Duration::from_secs(1))
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?
        .json()
        .await
        .ok()
}

async fn post_lifetime(client: &reqwest::Client, base_url: &str, action: &str) -> bool {
    client
        .post(format!("{base_url}/api/work/lifetime/{action}"))
        .timeout(Duration::from_secs(2))
        .send()
        .await
        .is_ok_and(|response| response.status().is_success())
}

/// Removes `.kadan-old.<pid>` files left behind when a Windows update moved
/// locked runtime binaries aside while a busy sidecar finished its step.
fn cleanup_stale_runtime_backups(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            cleanup_stale_runtime_backups(&path);
        } else if file_type.is_file()
            && entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.contains(".kadan-old."))
        {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// True when the sidecar can run in its own user scope, so that stopping the
/// app's own service or scope leaves it running and signing out still ends it.
fn user_scope_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        let manager = std::env::var_os("XDG_RUNTIME_DIR")
            .map(|dir| PathBuf::from(dir).join("systemd/private"))
            .is_some_and(|socket| socket.exists());
        let launcher = std::env::var_os("PATH").is_some_and(|paths| {
            std::env::split_paths(&paths).any(|dir| dir.join("systemd-run").is_file())
        });
        manager && launcher
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

struct RunningSidecar {
    base_url: String,
    upstream: WorkUpstream,
    /// The process, when this app started it.
    child: Option<Child>,
    /// The process ID, when a previous run of the app started it.
    pid: Option<u32>,
    /// Instance ID reported by `/api/work/health`, used to verify an adopted process.
    instance_id: Option<String>,
    /// Whether the sidecar stops by itself when the app stops renewing its lease.
    leased: bool,
    /// True when this sidecar belongs to another version and is only finishing its active turn.
    retiring: bool,
    lease_renewed: Option<Instant>,
}

impl RunningSidecar {
    async fn is_alive(&mut self, client: &reqwest::Client) -> Result<bool, String> {
        if let Some(child) = self.child.as_mut() {
            return Ok(child.try_wait().map_err(|e| e.to_string())?.is_none());
        }
        if let Some(pid) = self.pid {
            if !process_exists(pid) {
                return Ok(false);
            }
            if self.retiring {
                return Ok(self.matches_health(client).await);
            }
        }
        Ok(true)
    }

    async fn matches_health(&self, client: &reqwest::Client) -> bool {
        let Some(expected) = self.instance_id.as_deref() else {
            return true;
        };
        fetch_health(client, &self.base_url)
            .await
            .is_some_and(|health| health.instance_id.as_deref() == Some(expected))
    }

    /// Renews the sidecar's lease when due. Returns `false` if an adopted
    /// sidecar no longer answers with its expected instance ID.
    async fn renew_lease(&mut self, client: &reqwest::Client) -> bool {
        if !self.leased
            || self.retiring
            || self
                .lease_renewed
                .is_some_and(|renewed| renewed.elapsed() < LEASE_RENEW_EVERY)
        {
            return true;
        }
        if post_lifetime(client, &self.base_url, "lease").await {
            self.lease_renewed = Some(Instant::now());
            return true;
        }
        if self.child.is_none() && self.pid.is_some() {
            return self.matches_health(client).await;
        }
        true
    }

    async fn stop(mut self, client: &reqwest::Client) {
        // The sidecar closes its runner when its machine ID is cleared. Use the
        // same shutdown path on Windows and Linux, then stop the local process.
        let detached = serde_json::json!({
            "active_host": self.upstream.active_host,
            "machine_id": null,
            "machine_role": RunMode::Connect.work_role(),
            "app_version": APP_VERSION,
            "local_auth_token": null,
            "device_token": null,
            "session_cookie": null,
        });
        let graceful = client
            .put(format!("{}/api/work/upstream", self.base_url))
            .json(&detached)
            .timeout(Duration::from_secs(3))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status);
        if let Err(error) = graceful {
            eprintln!("Could not stop the Work runner gracefully: {error}");
        }
        if self.leased {
            post_lifetime(client, &self.base_url, "stop").await;
        }
        if let Some(child) = &mut self.child {
            if let Err(error) = child.kill().await {
                eprintln!("Could not stop the local Work process: {error}");
            }
        } else if let Some(pid) = self.pid {
            if !wait_for_exit(pid, Duration::from_secs(3)).await {
                kill_process(pid);
            }
        }
    }
}

#[derive(Clone)]
pub struct WorkSidecar {
    resource_dir: Option<PathBuf>,
    #[cfg(test)]
    fixed_url: Option<String>,
    /// Remembers the running sidecar so the next launch of the app can find it.
    record_path: Option<PathBuf>,
    /// Per-installation directory holding offline local SQLite Work mirrors.
    local_work_dir: Option<PathBuf>,
    state: Arc<Mutex<Option<RunningSidecar>>>,
    app_exiting: Arc<AtomicBool>,
    restarting: Arc<AtomicBool>,
}

impl WorkSidecar {
    pub fn new(resource_dir: Option<PathBuf>, record_path: Option<PathBuf>) -> Self {
        Self {
            resource_dir,
            #[cfg(test)]
            fixed_url: None,
            record_path,
            local_work_dir: None,
            state: Arc::new(Mutex::new(None)),
            app_exiting: Arc::new(AtomicBool::new(false)),
            restarting: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn with_local_work_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.local_work_dir = dir;
        self
    }

    #[cfg(test)]
    pub fn fixed_url(url: String) -> Self {
        Self {
            fixed_url: Some(url),
            ..Self::new(None, None)
        }
    }

    /// Finds the sidecar a previous run of the app left working, if any.
    async fn attach(
        &self,
        client: &reqwest::Client,
        upstream: &WorkUpstream,
        runtime: Option<&str>,
    ) -> Option<RunningSidecar> {
        let path = self.record_path.as_deref()?;
        let record = read_record(path)?;
        let base_url = record.base_url();
        let health = fetch_health(client, &base_url)
            .await
            .filter(|health| health.instance_id.as_deref() == Some(&record.instance_id));
        let Some(health) = health else {
            remove_record(path);
            return None;
        };
        if health.lifetime.as_deref() == Some("stopping") {
            if !wait_for_exit(record.pid, Duration::from_secs(3)).await {
                kill_process(record.pid);
            }
            remove_record(path);
            return None;
        }
        let retiring =
            health.lifetime.as_deref() == Some("retiring") || !record.matches_app(runtime);
        if retiring {
            // Another version of Kadan started it. It finishes the step it is on,
            // then exits so this version can start its own.
            post_lifetime(client, &base_url, "retire").await;
            if wait_for_exit(record.pid, Duration::from_secs(2)).await {
                remove_record(path);
                return None;
            }
            // Leave the retiring sidecar's upstream untouched so its active turn finishes.
            return Some(RunningSidecar {
                base_url,
                upstream: upstream.clone(),
                child: None,
                pid: Some(record.pid),
                instance_id: Some(record.instance_id),
                leased: true,
                retiring: true,
                lease_renewed: None,
            });
        }
        let mut running = RunningSidecar {
            base_url,
            upstream: upstream.clone(),
            child: None,
            pid: Some(record.pid),
            instance_id: Some(record.instance_id),
            leased: true,
            retiring: false,
            lease_renewed: None,
        };
        if let Err(error) = update_upstream(client, &running.base_url, upstream).await {
            eprintln!("{error}");
            running.stop(client).await;
            remove_record(path);
            return None;
        }
        running.renew_lease(client).await;
        Some(running)
    }

    /// Starts the sidecar and waits until it answers.
    async fn launch(
        &self,
        client: &reqwest::Client,
        mut cmd: Command,
        base_url: &str,
    ) -> Result<Child, String> {
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Could not start local Work runtime: {e}"))?;
        let health_url = format!("{base_url}/api/work/health");
        for _ in 0..80 {
            if self.app_exiting.load(Ordering::Relaxed) {
                child.kill().await.map_err(|error| error.to_string())?;
                return Err("Kadan is closing.".to_string());
            }
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                return Err(format!(
                    "Local Work runtime exited before becoming ready ({status})."
                ));
            }
            if client
                .get(&health_url)
                .timeout(Duration::from_millis(250))
                .send()
                .await
                .is_ok_and(|response| response.status().is_success())
            {
                return Ok(child);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if let Err(error) = child.kill().await {
            eprintln!("Could not stop the local Work process after startup failed: {error}");
        }
        Err("Timed out waiting for the local Work runtime to start.".to_string())
    }

    pub async fn ensure_running(
        &self,
        client: &reqwest::Client,
        upstream: WorkUpstream,
    ) -> Result<String, String> {
        let mut guard = self.state.lock().await;
        if self.app_exiting.load(Ordering::Relaxed) {
            return Err("Kadan is closing.".to_string());
        }
        if let Some(running) = guard.as_mut() {
            if running.is_alive(client).await? {
                if !running.retiring && running.upstream != upstream {
                    update_upstream(client, &running.base_url, &upstream).await?;
                    running.upstream = upstream.clone();
                }
                if running.renew_lease(client).await {
                    return Ok(running.base_url.clone());
                }
            }
            *guard = None;
        }

        #[cfg(test)]
        if let Some(url) = &self.fixed_url {
            update_upstream(client, url, &upstream).await?;
            *guard = Some(RunningSidecar {
                base_url: url.clone(),
                upstream,
                child: None,
                pid: None,
                instance_id: None,
                leased: false,
                retiring: false,
                lease_renewed: None,
            });
            return Ok(url.clone());
        }

        let paths = discover_sidecar_paths(self.resource_dir.as_deref());
        let appimage = current_appimage();
        let runtime = paths
            .services_root
            .as_ref()
            .map(|root| runtime_identity(root, appimage.as_deref()));
        if let Some(running) = self.attach(client, &upstream, runtime.as_deref()).await {
            let base_url = running.base_url.clone();
            *guard = Some(running);
            return Ok(base_url);
        }

        let python_bin = paths.python_bin.ok_or_else(|| {
            "Local Work runtime is not available on this computer (Python environment not found)."
                .to_string()
        })?;
        let services_root = paths.services_root.ok_or_else(|| {
            "Local Work runtime files were not found on this computer.".to_string()
        })?;

        if let Some(runtime_dir) = services_root.parent() {
            cleanup_stale_runtime_backups(runtime_dir);
        }

        // Both Host and Connect sidecars outlive app restarts/crashes and stop
        // by their lease (or explicit Quit / server switch / sign-out).
        let detached = true;
        let own_scope: &[bool] = if user_scope_available() {
            &[true, false]
        } else {
            &[false]
        };
        let mut failure = String::new();
        for scoped in own_scope {
            if self.app_exiting.load(Ordering::Relaxed) {
                return Err("Kadan is closing.".to_string());
            }
            let port = allocate_loopback_port()?;
            let base_url = format!("http://127.0.0.1:{port}");
            let instance_id = uuid::Uuid::new_v4().to_string();
            let cmd = sidecar_command(
                &python_bin,
                &services_root,
                port,
                &instance_id,
                &upstream,
                self.local_work_dir.as_deref(),
                detached,
                *scoped,
            );
            let child = match self.launch(client, cmd, &base_url).await {
                Ok(child) => child,
                Err(error) => {
                    failure = error;
                    continue;
                }
            };
            if let (Some(path), Some(pid)) = (&self.record_path, child.id()) {
                let record = SidecarRecord {
                    port,
                    pid,
                    instance_id: instance_id.clone(),
                    app_version: APP_VERSION.to_string(),
                    runtime: runtime_identity(&services_root, appimage.as_deref()),
                };
                if let Err(error) = write_record(path, &record) {
                    eprintln!("Could not remember the local Work process: {error}");
                }
            }
            let update = update_upstream(client, &base_url, &upstream).await;
            let mut running = RunningSidecar {
                base_url: base_url.clone(),
                upstream,
                child: Some(child),
                pid: None,
                instance_id: Some(instance_id),
                leased: true,
                retiring: false,
                lease_renewed: None,
            };
            running.renew_lease(client).await;
            *guard = Some(running);
            update?;
            return Ok(base_url);
        }
        Err(failure)
    }

    pub async fn current_health(&self, client: &reqwest::Client) -> Option<WorkHealth> {
        let url = {
            let guard = self.state.lock().await;
            guard.as_ref()?.base_url.clone()
        };
        fetch_health(client, &url).await
    }

    pub async fn trigger_sync(&self, client: &reqwest::Client) {
        let url = {
            let guard = self.state.lock().await;
            let Some(running) = guard.as_ref() else {
                return;
            };
            running.base_url.clone()
        };
        let _ = client
            .post(format!("{url}/api/work/sync/now"))
            .timeout(Duration::from_secs(5))
            .send()
            .await;
    }

    pub async fn health(
        &self,
        client: &reqwest::Client,
        upstream: &WorkUpstream,
    ) -> Option<WorkHealth> {
        let url = {
            let guard = self.state.lock().await;
            let running = guard
                .as_ref()
                .filter(|running| &running.upstream == upstream)?;
            running.base_url.clone()
        };
        client
            .get(format!("{url}/api/work/health"))
            .timeout(Duration::from_millis(500))
            .send()
            .await
            .ok()?
            .error_for_status()
            .ok()?
            .json()
            .await
            .ok()
    }

    /// Call before exiting to install an update.
    ///
    /// If the sidecar is idle (`active_runs == 0`), stop it right away so no
    /// runtime files stay open during the update and the new app starts fresh.
    /// If a task step is running (or health cannot be read), leave the sidecar
    /// running through the restart so the updated app can retire it after the
    /// step finishes.
    pub async fn prepare_for_restart(&self, client: &reqwest::Client) {
        let (has_attached, target) = {
            let guard = self.state.lock().await;
            if let Some(running) = guard.as_ref() {
                (
                    true,
                    Some((running.base_url.clone(), running.instance_id.clone())),
                )
            } else {
                let recorded = self
                    .record_path
                    .as_deref()
                    .and_then(read_record)
                    .map(|record| (record.base_url(), Some(record.instance_id)));
                (false, recorded)
            }
        };

        let Some((base_url, expected_id)) = target else {
            return;
        };
        let health = fetch_health(client, &base_url)
            .await
            .filter(|h| expected_id.is_none() || h.instance_id == expected_id);

        match health {
            Some(h) if h.active_runs == 0 => {
                self.restarting.store(false, Ordering::Relaxed);
                if has_attached {
                    self.shutdown(client).await;
                } else {
                    self.stop_recorded(client).await;
                }
            }
            Some(_) => {
                self.restarting.store(true, Ordering::Relaxed);
            }
            None => {
                // If an attached sidecar did not answer health in time, avoid killing
                // a potentially busy step; if only a stale record existed, forget it.
                if has_attached {
                    self.restarting.store(true, Ordering::Relaxed);
                } else if let Some(path) = self.record_path.as_deref() {
                    remove_record(path);
                }
            }
        }
    }

    /// Reverts `prepare_for_restart` if installing the update fails before exit.
    pub fn cancel_restart(&self) {
        self.restarting.store(false, Ordering::Relaxed);
    }

    pub async fn shutdown(&self, client: &reqwest::Client) -> bool {
        let Some(running) = self.state.lock().await.take() else {
            self.stop_recorded(client).await;
            return false;
        };
        if self.restarting.load(Ordering::Relaxed) {
            // Its lease runs out if the app does not come back.
            return true;
        }
        if let Some(path) = &self.record_path {
            remove_record(path);
        }
        let upstream = running.upstream.clone();
        running.stop(client).await;
        // Send after stopping the process so a final heartbeat cannot undo it.
        if let Err(error) = upstream.mark_offline(client).await {
            eprintln!("Could not mark this Work computer offline: {error}");
        }
        true
    }

    /// Quitting stops a sidecar left by a previous run even if this run never used it.
    async fn stop_recorded(&self, client: &reqwest::Client) {
        if self.restarting.load(Ordering::Relaxed) {
            return;
        }
        let Some(path) = self.record_path.as_deref() else {
            return;
        };
        let Some(record) = read_record(path) else {
            return;
        };
        remove_record(path);
        let base_url = record.base_url();
        let ours = fetch_health(client, &base_url)
            .await
            .is_some_and(|health| health.instance_id.as_deref() == Some(&record.instance_id));
        if ours {
            post_lifetime(client, &base_url, "stop").await;
            if !wait_for_exit(record.pid, Duration::from_secs(3)).await {
                kill_process(record.pid);
            }
        }
    }

    pub fn cancel_startup_for_exit(&self) {
        self.app_exiting.store(true, Ordering::Relaxed);
    }
}

async fn update_upstream(
    client: &reqwest::Client,
    url: &str,
    upstream: &WorkUpstream,
) -> Result<(), String> {
    client
        .put(format!("{url}/api/work/upstream"))
        .json(upstream)
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|error| format!("Could not update the local Work connection: {error}"))?;
    Ok(())
}

fn sidecar_command(
    python_bin: &Path,
    services_root: &Path,
    port: u16,
    instance_id: &str,
    upstream: &WorkUpstream,
    local_work_dir: Option<&Path>,
    detached: bool,
    own_scope: bool,
) -> Command {
    let active_host = upstream.active_host.trim_end_matches('/');
    let mut cmd = if own_scope {
        let mut launcher = Command::new("systemd-run");
        launcher
            .args(["--user", "--scope", "--collect", "--quiet"])
            .arg(format!("--unit=kadan-work-{instance_id}"))
            .arg("--")
            .arg(python_bin);
        launcher
    } else {
        Command::new(python_bin)
    };
    cmd.args([
        "-m",
        "kadan.work.desktop_server",
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--active-host",
        active_host,
        "--machine-id",
        &upstream.machine_id,
        "--machine-role",
        upstream.machine_role,
        "--app-version",
        upstream.app_version,
        "--owner-lease",
        "--instance-id",
        instance_id,
    ])
    .env("PYTHONPATH", build_pythonpath(services_root))
    .env("KADAN_TSUCHI_URL", format!("{active_host}/tsuchi"))
    .env("KADAN_HIKARI_URL", format!("{active_host}/hikari"))
    .env("KADAN_MACHINE_ID", &upstream.machine_id)
    .env("KADAN_MACHINE_ROLE", upstream.machine_role)
    .env("KADAN_APP_VERSION", upstream.app_version)
    .env("KADAN_MACHINE_OS", std::env::consts::OS)
    .env_remove("KADAN_DEVICE_TOKEN")
    .env("PYTHONUNBUFFERED", "1")
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(if detached {
        Stdio::null()
    } else {
        Stdio::inherit()
    })
    // A sidecar that outlives the app stops by its lease instead.
    .kill_on_drop(!detached);
    if let Some(local_dir) = local_work_dir {
        cmd.arg("--local-work-dir")
            .arg(local_dir)
            .env("KADAN_LOCAL_WORK_DIR", local_dir);
    }
    #[cfg(unix)]
    if detached {
        // Signals sent to the app's process group must not reach it.
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let flags = if detached {
            CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        } else {
            CREATE_NO_WINDOW
        };
        cmd.creation_flags(flags);
    }
    if let Some(hostname) = sysinfo::System::host_name() {
        cmd.env("KADAN_MACHINE_HOSTNAME", hostname);
    }
    for (name, value) in [
        ("KADAN_LOCAL_AUTH_TOKEN", &upstream.local_auth_token),
        ("KADAN_LOCAL_API_URL", &upstream.local_api_url),
        ("KADAN_LOCAL_HOST_AUTH_TOKEN", &upstream.local_host_auth_token),
        ("KADAN_SESSION_COOKIE", &upstream.session_cookie),
        ("KADAN_WORK_DEVICE_TOKEN", &upstream.device_token),
    ] {
        // Use only the active connection's credentials, even if the runtime has a .env file.
        cmd.env(name, value.as_deref().unwrap_or_default());
    }
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::{Path as RoutePath, State};
    use axum::routing::{get, post, put};
    use axum::{Json, Router};
    use serde_json::json;
    use std::sync::Mutex as StdMutex;

    type Calls = Arc<StdMutex<Vec<String>>>;

    const GONE_PID: u32 = u32::MAX - 1;

    async fn fake_sidecar(lifetime: &'static str) -> (u16, Calls) {
        fake_sidecar_with_runs(lifetime, 0).await
    }

    async fn fake_sidecar_with_runs(lifetime: &'static str, active_runs: usize) -> (u16, Calls) {
        let calls: Calls = Arc::default();
        let app = Router::new()
            .route(
                "/api/work/health",
                get(move || async move {
                    Json(json!({
                        "auth_revoked": false,
                        "instance_id": "sidecar-a",
                        "lifetime": lifetime,
                        "active_runs": active_runs,
                    }))
                }),
            )
            .route(
                "/api/work/upstream",
                put(|State(calls): State<Calls>| async move {
                    calls.lock().unwrap().push("upstream".to_string());
                    Json(json!({"status": "ok"}))
                }),
            )
            .route(
                "/api/work/lifetime/{action}",
                post(
                    move |State(calls): State<Calls>, RoutePath(action): RoutePath<String>| async move {
                        calls.lock().unwrap().push(action);
                        Json(json!({"lifetime": "owned", "active_runs": active_runs}))
                    },
                ),
            )
            .with_state(calls.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (port, calls)
    }

    fn upstream(role: RunMode) -> WorkUpstream {
        WorkUpstream {
            active_host: "http://127.0.0.1:9".to_string(),
            machine_id: "52b98f73-1fc1-4c2f-8ab2-cc39cd5fa36a".to_string(),
            machine_role: role.work_role(),
            app_version: APP_VERSION,
            local_auth_token: None,
            local_api_url: None,
            local_host_auth_token: None,
            device_token: Some("token".to_string()),
            session_cookie: None,
        }
    }

    fn record(port: u16, pid: u32) -> SidecarRecord {
        SidecarRecord {
            port,
            pid,
            instance_id: "sidecar-a".to_string(),
            app_version: APP_VERSION.to_string(),
            runtime: "/opt/kadan/services".to_string(),
        }
    }

    fn record_file(name: &str, record: &SidecarRecord) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("kadan-sidecar-{name}-{}", uuid::Uuid::new_v4()));
        let path = dir.join(SIDECAR_RECORD_FILE);
        write_record(&path, record).unwrap();
        path
    }

    fn seen(calls: &Calls) -> Vec<String> {
        calls.lock().unwrap().clone()
    }

    #[test]
    fn record_round_trips_and_names_its_version() {
        let saved = record(4100, 77);
        let path = record_file("roundtrip", &saved);
        assert_eq!(read_record(&path), Some(saved.clone()));
        assert!(saved.matches_app(Some("/opt/kadan/services")));
        assert!(!saved.matches_app(Some("/opt/kadan-next/services")));
        assert!(!saved.matches_app(None));
        let older = SidecarRecord {
            app_version: "0.0.1-older".to_string(),
            ..saved
        };
        assert!(!older.matches_app(Some("/opt/kadan/services")));
        remove_record(&path);
        assert_eq!(read_record(&path), None);
        remove_record(&path);
    }

    #[test]
    fn runtime_identity_ignores_ephemeral_appimage_mount_paths() {
        let first = runtime_identity(
            Path::new("/tmp/.mount_Kadan111/usr/lib/kadan/runtime/services"),
            Some("/home/user/Applications/Kadan.AppImage"),
        );
        let second = runtime_identity(
            Path::new("/tmp/.mount_Kadan222/usr/lib/kadan/runtime/services"),
            Some("/home/user/Applications/Kadan.AppImage"),
        );
        assert_eq!(first, second);
        assert_eq!(first, "appimage:/home/user/Applications/Kadan.AppImage");
        assert_eq!(
            runtime_identity(Path::new("/opt/kadan/services"), None),
            "/opt/kadan/services"
        );
    }

    #[test]
    fn cleanup_stale_runtime_backups_removes_only_kadan_old_files() {
        let dir = std::env::temp_dir().join(format!("kadan-cleanup-{}", uuid::Uuid::new_v4()));
        let nested = dir.join("venv").join("Scripts");
        std::fs::create_dir_all(&nested).unwrap();
        let keep = nested.join("python.exe");
        let stale_exe = nested.join("python.exe.kadan-old.1234");
        let stale_dll = dir.join("python312.dll.kadan-old.5678");
        std::fs::write(&keep, b"live").unwrap();
        std::fs::write(&stale_exe, b"old").unwrap();
        std::fs::write(&stale_dll, b"old").unwrap();

        cleanup_stale_runtime_backups(&dir);

        assert!(keep.exists());
        assert!(!stale_exe.exists());
        assert!(!stale_dll.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecars_for_both_host_and_connect_run_detached_with_owner_lease() {
        let command = |role, own_scope| {
            let cmd = sidecar_command(
                Path::new("/opt/kadan/python"),
                Path::new("/opt/kadan/services"),
                4100,
                "sidecar-a",
                &upstream(role),
                Some(Path::new("/tmp/kadan-work-local")),
                true,
                own_scope,
            );
            let std_cmd = cmd.as_std();
            let mut words = vec![std_cmd.get_program().to_string_lossy().to_string()];
            words.extend(
                std_cmd
                    .get_args()
                    .map(|arg| arg.to_string_lossy().to_string()),
            );
            (words, cmd.get_kill_on_drop())
        };

        let (direct, killed_with_app) = command(RunMode::Connect, false);
        assert_eq!(direct[0], "/opt/kadan/python");
        assert!(direct
            .windows(3)
            .any(|w| w == ["--owner-lease", "--instance-id", "sidecar-a"]));
        assert!(direct
            .windows(2)
            .any(|w| w == ["--local-work-dir", "/tmp/kadan-work-local"]));
        let pythonpath = build_pythonpath(Path::new("/opt/kadan/services"));
        assert!(pythonpath.contains("tsuchi"));
        assert!(pythonpath.contains("kadan"));
        assert!(!killed_with_app);

        let (scoped, killed_with_app) = command(RunMode::Connect, true);
        assert_eq!(
            scoped[..8],
            [
                "systemd-run",
                "--user",
                "--scope",
                "--collect",
                "--quiet",
                "--unit=kadan-work-sidecar-a",
                "--",
                "/opt/kadan/python",
            ]
        );
        assert!(!killed_with_app);

        let (hosted, killed_with_app) = command(RunMode::Host, false);
        assert!(hosted.contains(&"--owner-lease".to_string()));
        assert!(!killed_with_app);
    }

    #[tokio::test]
    async fn the_app_picks_up_the_sidecar_it_left_running() {
        let (port, calls) = fake_sidecar("unowned").await;
        let path = record_file("attach", &record(port, std::process::id()));
        let sidecar = WorkSidecar::new(None, Some(path.clone()));
        let client = reqwest::Client::new();

        let mut running = sidecar
            .attach(
                &client,
                &upstream(RunMode::Connect),
                Some("/opt/kadan/services"),
            )
            .await
            .expect("the recorded sidecar is reused");
        assert_eq!(running.base_url, format!("http://127.0.0.1:{port}"));
        assert_eq!(seen(&calls), ["upstream", "lease"]);
        assert!(running.is_alive(&client).await.unwrap());
        assert!(read_record(&path).is_some());

        // The lease is renewed on a timer, not on every request.
        assert!(running.renew_lease(&client).await);
        assert_eq!(seen(&calls), ["upstream", "lease"]);
        running.lease_renewed = Some(Instant::now() - LEASE_RENEW_EVERY);
        assert!(running.renew_lease(&client).await);
        assert_eq!(seen(&calls), ["upstream", "lease", "lease"]);
    }

    #[tokio::test]
    async fn adopted_sidecar_is_considered_dead_when_server_disappears_even_if_pid_exists() {
        let client = reqwest::Client::new();
        let mut running = RunningSidecar {
            base_url: "http://127.0.0.1:9".to_string(),
            upstream: upstream(RunMode::Connect),
            child: None,
            pid: Some(std::process::id()),
            instance_id: Some("sidecar-a".to_string()),
            leased: true,
            retiring: false,
            lease_renewed: None,
        };
        // Even if the OS reused the recorded PID, a failed lease renewal checks health
        // and reports the sidecar dead so the app starts a fresh one.
        assert!(!running.renew_lease(&client).await);

        running.retiring = true;
        assert!(!running.is_alive(&client).await.unwrap());
    }

    #[tokio::test]
    async fn a_record_for_something_else_on_that_port_is_forgotten() {
        let (port, calls) = fake_sidecar("owned").await;
        let stranger = SidecarRecord {
            instance_id: "sidecar-b".to_string(),
            ..record(port, std::process::id())
        };
        let path = record_file("stranger", &stranger);
        let sidecar = WorkSidecar::new(None, Some(path.clone()));
        let attached = sidecar
            .attach(
                &reqwest::Client::new(),
                &upstream(RunMode::Connect),
                Some("/opt/kadan/services"),
            )
            .await;
        assert!(attached.is_none());
        assert!(seen(&calls).is_empty());
        assert_eq!(read_record(&path), None);
    }

    #[tokio::test(start_paused = true)]
    async fn a_sidecar_from_another_version_is_asked_to_finish_and_leave() {
        let client = reqwest::Client::new();

        // Still on a step: the app asks it to retire and leaves its upstream untouched
        // so the running turn finishes instead of being cancelled by a version update.
        let (port, calls) = fake_sidecar("owned").await;
        let path = record_file("retire-busy", &record(port, std::process::id()));
        let sidecar = WorkSidecar::new(None, Some(path.clone()));
        let attached = sidecar
            .attach(
                &client,
                &upstream(RunMode::Connect),
                Some("/opt/kadan-next/services"),
            )
            .await
            .expect("the retiring sidecar stays attached until its active step ends");
        assert!(attached.retiring);
        assert_eq!(seen(&calls), ["retire"]);
        assert!(read_record(&path).is_some());

        // Already gone: the app starts its own.
        let (port, calls) = fake_sidecar("owned").await;
        let path = record_file("retire-idle", &record(port, GONE_PID));
        let sidecar = WorkSidecar::new(None, Some(path.clone()));
        let attached = sidecar
            .attach(
                &client,
                &upstream(RunMode::Connect),
                Some("/opt/kadan-next/services"),
            )
            .await;
        assert!(attached.is_none());
        assert_eq!(seen(&calls), ["retire"]);
        assert_eq!(read_record(&path), None);

        // Already stopping: wait for exit, forget it, and start a fresh one.
        let (port, calls) = fake_sidecar("stopping").await;
        let path = record_file("stopping", &record(port, GONE_PID));
        let sidecar = WorkSidecar::new(None, Some(path.clone()));
        let attached = sidecar
            .attach(
                &client,
                &upstream(RunMode::Connect),
                Some("/opt/kadan/services"),
            )
            .await;
        assert!(attached.is_none());
        assert!(seen(&calls).is_empty());
        assert_eq!(read_record(&path), None);
    }

    async fn adopt(sidecar: &WorkSidecar, role: RunMode) {
        let running = sidecar
            .attach(
                &reqwest::Client::new(),
                &upstream(role),
                Some("/opt/kadan/services"),
            )
            .await
            .unwrap();
        *sidecar.state.lock().await = Some(running);
    }

    #[tokio::test]
    async fn quitting_stops_the_sidecar_and_forgets_it() {
        let (port, calls) = fake_sidecar("owned").await;
        let path = record_file("quit", &record(port, GONE_PID));
        let sidecar = WorkSidecar::new(None, Some(path.clone()));
        adopt(&sidecar, RunMode::Connect).await;

        sidecar.shutdown(&reqwest::Client::new()).await;
        assert_eq!(seen(&calls), ["upstream", "lease", "upstream", "stop"]);
        assert_eq!(read_record(&path), None);
        assert!(sidecar.state.lock().await.is_none());
    }

    #[tokio::test]
    async fn quitting_stops_a_sidecar_this_run_never_used() {
        let (port, calls) = fake_sidecar("unowned").await;
        let path = record_file("quit-unused", &record(port, GONE_PID));
        let sidecar = WorkSidecar::new(None, Some(path.clone()));

        assert!(!sidecar.shutdown(&reqwest::Client::new()).await);
        assert_eq!(seen(&calls), ["stop"]);
        assert_eq!(read_record(&path), None);
    }

    #[tokio::test]
    async fn restarting_for_an_update_keeps_busy_sidecars_and_stops_idle_ones_in_both_modes() {
        let client = reqwest::Client::new();

        // Busy sidecars keep running through updates in both Connect and Host modes.
        for (name, role) in [
            ("restart-busy-connect", RunMode::Connect),
            ("restart-busy-host", RunMode::Host),
        ] {
            let (port, calls) = fake_sidecar_with_runs("owned", 1).await;
            let path = record_file(name, &record(port, GONE_PID));
            let sidecar = WorkSidecar::new(None, Some(path.clone()));
            adopt(&sidecar, role).await;

            sidecar.prepare_for_restart(&client).await;
            assert!(sidecar.shutdown(&client).await);
            assert_eq!(seen(&calls), ["upstream", "lease"]);
            assert!(read_record(&path).is_some());
        }

        // Idle sidecars stop immediately before the installer runs, freeing runtime files.
        for (name, role) in [
            ("restart-idle-connect", RunMode::Connect),
            ("restart-idle-host", RunMode::Host),
        ] {
            let (port, calls) = fake_sidecar_with_runs("owned", 0).await;
            let path = record_file(name, &record(port, GONE_PID));
            let sidecar = WorkSidecar::new(None, Some(path.clone()));
            adopt(&sidecar, role).await;

            sidecar.prepare_for_restart(&client).await;
            assert_eq!(seen(&calls), ["upstream", "lease", "upstream", "stop"]);
            assert_eq!(read_record(&path), None);
        }

        // If an update fails before exit, cancel_restart restores normal quit behavior.
        let (port, calls) = fake_sidecar_with_runs("owned", 1).await;
        let path = record_file("restart-cancelled", &record(port, GONE_PID));
        let sidecar = WorkSidecar::new(None, Some(path.clone()));
        adopt(&sidecar, RunMode::Host).await;
        sidecar.prepare_for_restart(&client).await;
        sidecar.cancel_restart();

        sidecar.shutdown(&client).await;
        assert_eq!(seen(&calls), ["upstream", "lease", "upstream", "stop"]);
        assert_eq!(read_record(&path), None);
    }

    #[test]
    fn process_exists_checks_single_pid() {
        assert!(process_exists(std::process::id()));
        assert!(!process_exists(GONE_PID));
    }
}
