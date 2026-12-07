use crate::control::ControlEndpoint;
use crate::hardware::collect_hardware;
use crate::host_config::ServerConfig;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use uuid::Uuid;

const MAX_LOG_LINES: usize = 600;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceId {
    Api,
    Runner,
    Worker,
}

impl ServiceId {
    pub fn all() -> [ServiceId; 3] {
        [ServiceId::Api, ServiceId::Runner, ServiceId::Worker]
    }

    pub fn label(self) -> &'static str {
        match self {
            ServiceId::Api => "Main service",
            ServiceId::Runner => "Agent",
            ServiceId::Worker => "AI models",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            ServiceId::Api => "api",
            ServiceId::Runner => "runner",
            ServiceId::Worker => "worker",
        }
    }

    pub fn from_key(key: &str) -> Option<ServiceId> {
        match key {
            "api" => Some(ServiceId::Api),
            "runner" => Some(ServiceId::Runner),
            "worker" => Some(ServiceId::Worker),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ServicePhase {
    Stopped,
    Starting,
    Running,
    Error,
}

#[derive(Debug, Clone, Serialize)]
pub struct ServiceStatus {
    pub id: String,
    pub label: String,
    pub phase: ServicePhase,
    pub message: String,
    pub url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LogEntry {
    pub timestamp: u64,
    pub service: String,
    pub line: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ServerStatusSnapshot {
    pub running: bool,
    pub services: Vec<ServiceStatus>,
    pub server_local_url: String,
    pub worker_binary_found: bool,
    pub python_runtime_found: bool,
}

#[derive(Debug, Clone)]
pub struct RuntimePaths {
    pub python_bin: Option<PathBuf>,
    pub services_root: Option<PathBuf>,
    pub frontend_dir: Option<PathBuf>,
    pub worker_bin: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct CompiledWorkloadInfo {
    id: String,
    #[serde(default)]
    uses_gpu: bool,
}

#[derive(Debug, Deserialize)]
struct WorkerCapabilities {
    #[serde(default)]
    workloads: Vec<CompiledWorkloadInfo>,
}

fn find_first_existing(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|p| p.exists()).cloned()
}

pub fn discover_runtime_paths(resource_dir: Option<&Path>) -> RuntimePaths {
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
    let mut frontend_candidates = Vec::new();
    let mut worker_candidates = Vec::new();

    if let Ok(explicit_py) = std::env::var("KADAN_SERVER_PYTHON") {
        python_candidates.push(PathBuf::from(explicit_py));
    }
    if let Ok(explicit_worker) = std::env::var("KADAN_WORKER_BIN") {
        worker_candidates.push(PathBuf::from(explicit_worker));
    }

    if let Some(res) = resource_dir {
        let rt = res.join("runtime");
        #[cfg(windows)]
        {
            python_candidates.push(rt.join("venv/Scripts/python.exe"));
            python_candidates.push(rt.join("python/python.exe"));
            worker_candidates.push(rt.join("bin/kadan-worker.exe"));
        }
        #[cfg(not(windows))]
        {
            python_candidates.push(rt.join("venv/bin/python"));
            python_candidates.push(rt.join("python/bin/python3"));
            worker_candidates.push(rt.join("bin/kadan-worker"));
        }
        services_candidates.push(rt.join("services"));
        frontend_candidates.push(rt.join("web"));
    }

    if let Some(ed) = &exe_dir {
        #[cfg(windows)]
        worker_candidates.push(ed.join("kadan-worker.exe"));
        #[cfg(not(windows))]
        worker_candidates.push(ed.join("kadan-worker"));
    }

    if let Some(repo) = &dev_repo {
        #[cfg(windows)]
        {
            python_candidates
                .push(repo.join("apps/kadan/src-tauri/resources/runtime/venv/Scripts/python.exe"));
            python_candidates.push(repo.join(".venv/Scripts/python.exe"));
            worker_candidates
                .push(repo.join("apps/kadan/src-tauri/resources/runtime/bin/kadan-worker.exe"));
            worker_candidates
                .push(repo.join("services/hikari/inference_worker/build/kadan-worker.exe"));
        }
        #[cfg(not(windows))]
        {
            python_candidates
                .push(repo.join("apps/kadan/src-tauri/resources/runtime/venv/bin/python"));
            python_candidates.push(repo.join(".venv/bin/python"));
            worker_candidates
                .push(repo.join("apps/kadan/src-tauri/resources/runtime/bin/kadan-worker"));
            worker_candidates
                .push(repo.join("services/hikari/inference_worker/build/kadan-worker"));
        }
        services_candidates.push(repo.join("apps/kadan/src-tauri/resources/runtime/services"));
        services_candidates.push(repo.join("services"));
        frontend_candidates.push(repo.join("apps/kadan/src-tauri/resources/runtime/web"));
        frontend_candidates.push(repo.join("services/frontend/dist"));
    }

    RuntimePaths {
        python_bin: find_first_existing(&python_candidates),
        services_root: find_first_existing(&services_candidates),
        frontend_dir: find_first_existing(&frontend_candidates),
        worker_bin: find_first_existing(&worker_candidates),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentLinkConfig {
    pub machine_id: String,
    pub role: String,
    pub computer_name: String,
    pub server_url: Option<String>,
    pub device_token: Option<String>,
    pub local_agent_enabled: bool,
}

impl Default for AgentLinkConfig {
    fn default() -> Self {
        Self {
            machine_id: String::new(),
            role: "host".to_string(),
            computer_name: String::new(),
            server_url: None,
            device_token: None,
            local_agent_enabled: true,
        }
    }
}

struct ManagedState {
    running: bool,
    config: ServerConfig,
    agent_link: AgentLinkConfig,
    control: Option<ControlEndpoint>,
    statuses: HashMap<ServiceId, ServiceStatus>,
    logs: VecDeque<LogEntry>,
    children: HashMap<ServiceId, Vec<Child>>,
}

pub struct ServerSupervisor {
    paths: RuntimePaths,
    local_auth_token: String,
    state: Arc<Mutex<ManagedState>>,
    client: reqwest::Client,
}

impl ServerSupervisor {
    pub fn new(
        config: ServerConfig,
        resource_dir: Option<PathBuf>,
        control: Option<ControlEndpoint>,
    ) -> Self {
        let paths = discover_runtime_paths(resource_dir.as_deref());
        let local_auth_token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        let mut statuses = HashMap::new();
        for id in ServiceId::all() {
            statuses.insert(
                id,
                ServiceStatus {
                    id: id.key().to_string(),
                    label: id.label().to_string(),
                    phase: ServicePhase::Stopped,
                    message: "Stopped".to_string(),
                    url: None,
                },
            );
        }
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .expect("http client");
        Self {
            paths,
            local_auth_token,
            state: Arc::new(Mutex::new(ManagedState {
                running: false,
                config,
                agent_link: AgentLinkConfig::default(),
                control,
                statuses,
                logs: VecDeque::with_capacity(MAX_LOG_LINES),
                children: HashMap::new(),
            })),
            client,
        }
    }

    pub fn local_auth_token(&self) -> &str {
        &self.local_auth_token
    }

    pub fn set_control_endpoint(&self, control: ControlEndpoint) {
        self.state.lock().unwrap().control = Some(control);
    }

    pub fn config(&self) -> ServerConfig {
        self.state.lock().unwrap().config.clone()
    }

    pub fn update_config(&self, config: ServerConfig) {
        self.state.lock().unwrap().config = config;
    }

    pub fn set_agent_link(&self, link: AgentLinkConfig) -> bool {
        let mut guard = self.state.lock().unwrap();
        let changed = guard.agent_link != link;
        guard.agent_link = link;
        changed
    }

    pub fn is_api_running(&self) -> bool {
        let guard = self.state.lock().unwrap();
        matches!(
            guard.statuses.get(&ServiceId::Api).map(|s| &s.phase),
            Some(ServicePhase::Running)
        )
    }

    pub fn has_existing_local_agent_data(&self) -> bool {
        let tsuchi_dir = PathBuf::from(&self.state.lock().unwrap().config.data_dir).join("tsuchi");
        tsuchi_dir.join("tsuchi.sqlite3").is_file() || tsuchi_dir.join("tsuchi.db").is_file()
    }

    pub fn snapshot(&self) -> ServerStatusSnapshot {
        let guard = self.state.lock().unwrap();
        let services = ServiceId::all()
            .iter()
            .map(|id| guard.statuses[id].clone())
            .collect();
        let base = format!("http://127.0.0.1:{}", guard.config.server_port);
        ServerStatusSnapshot {
            running: guard.running,
            services,
            server_local_url: base,
            worker_binary_found: self.paths.worker_bin.is_some(),
            python_runtime_found: self.paths.python_bin.is_some()
                && self.paths.services_root.is_some(),
        }
    }

    pub fn logs(&self, filter: Option<&str>) -> Vec<LogEntry> {
        let guard = self.state.lock().unwrap();
        guard
            .logs
            .iter()
            .filter(|entry| {
                filter
                    .map(|f| f == "all" || entry.service == f)
                    .unwrap_or(true)
            })
            .cloned()
            .collect()
    }

    fn set_status(
        &self,
        id: ServiceId,
        phase: ServicePhase,
        message: impl Into<String>,
        url: Option<String>,
    ) {
        let mut guard = self.state.lock().unwrap();
        if let Some(slot) = guard.statuses.get_mut(&id) {
            slot.phase = phase;
            slot.message = message.into();
            slot.url = url;
        }
    }

    pub async fn start_all(&self) -> Result<(), String> {
        self.stop_all().await;
        let (cfg, link) = {
            let guard = self.state.lock().unwrap();
            (guard.config.clone(), guard.agent_link.clone())
        };
        let is_remote = link.role == "remote";
        if is_remote && !link.local_agent_enabled {
            return Ok(());
        }
        let data_dir = PathBuf::from(&cfg.data_dir);
        for sub in ["tsuchi", "models"] {
            std::fs::create_dir_all(data_dir.join(sub))
                .map_err(|e| format!("Could not prepare data folder: {e}"))?;
        }

        self.state.lock().unwrap().running = true;

        // 1. Combined API (Tsuchi + Hikari SQLite + Kadan + unified frontend on one port)
        self.start_service(ServiceId::Api).await?;
        let base = format!("http://127.0.0.1:{}", cfg.server_port);
        for probe in [
            format!("{base}/tsuchi/api/health"),
            format!("{base}/hikari/health"),
            format!("{base}/kadan/api/health"),
        ] {
            self.wait_healthy(ServiceId::Api, &probe, &base, Duration::from_secs(25))
                .await?;
        }

        if link.local_agent_enabled {
            // 2. Kadan Agent Runner
            self.start_service(ServiceId::Runner).await?;

            // 3. Native C++ Local Model Workers (Hikari owns all model downloads & lifecycle)
            if let Err(err) = self.start_service(ServiceId::Worker).await {
                push_log_shared(&self.state, "worker", format!("Worker not started: {err}"));
                self.set_status(ServiceId::Worker, ServicePhase::Error, err, None);
            }
        }

        Ok(())
    }

    pub async fn apply_local_agent_enabled(&self, enabled: bool) -> Result<(), String> {
        let link = {
            let mut guard = self.state.lock().unwrap();
            guard.agent_link.local_agent_enabled = enabled;
            guard.agent_link.clone()
        };
        let is_remote = link.role == "remote";
        if is_remote {
            if enabled {
                self.start_all().await
            } else {
                self.stop_all().await;
                Ok(())
            }
        } else if enabled {
            if self.is_api_running() {
                self.start_service(ServiceId::Runner).await?;
                if let Err(err) = self.start_service(ServiceId::Worker).await {
                    push_log_shared(&self.state, "worker", format!("Worker not started: {err}"));
                    self.set_status(ServiceId::Worker, ServicePhase::Error, err, None);
                }
                Ok(())
            } else {
                self.start_all().await
            }
        } else {
            self.stop_service(ServiceId::Worker).await;
            self.stop_service(ServiceId::Runner).await;
            Ok(())
        }
    }

    pub async fn stop_all(&self) {
        self.state.lock().unwrap().running = false;
        for id in [ServiceId::Worker, ServiceId::Runner, ServiceId::Api] {
            self.stop_service(id).await;
        }
    }

    pub async fn stop_one_service(&self, id: ServiceId) {
        if id == ServiceId::Api {
            self.stop_all().await;
            return;
        }
        self.stop_service(id).await;
    }

    pub async fn start_one_service(&self, id: ServiceId) -> Result<(), String> {
        if id == ServiceId::Api {
            self.state.lock().unwrap().running = true;
        }
        self.start_service(id).await?;
        if id == ServiceId::Api {
            let cfg = self.state.lock().unwrap().config.clone();
            let base = format!("http://127.0.0.1:{}", cfg.server_port);
            self.wait_healthy(
                id,
                &format!("{base}/kadan/api/health"),
                &base,
                Duration::from_secs(25),
            )
            .await?;
        }
        Ok(())
    }

    pub async fn restart_service(&self, id: ServiceId) -> Result<(), String> {
        self.stop_service(id).await;
        self.start_service(id).await?;
        if id == ServiceId::Api {
            let cfg = self.state.lock().unwrap().config.clone();
            let base = format!("http://127.0.0.1:{}", cfg.server_port);
            self.wait_healthy(
                id,
                &format!("{base}/kadan/api/health"),
                &base,
                Duration::from_secs(25),
            )
            .await?;
        }
        Ok(())
    }

    async fn stop_service(&self, id: ServiceId) {
        let children = self
            .state
            .lock()
            .unwrap()
            .children
            .remove(&id)
            .unwrap_or_default();
        for mut child in children {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(4), child.wait()).await;
        }
        self.set_status(id, ServicePhase::Stopped, "Stopped", None);
    }

    async fn start_workers(&self, cfg: &ServerConfig) -> Result<(), String> {
        self.set_status(ServiceId::Worker, ServicePhase::Starting, "Starting…", None);

        let data_dir = PathBuf::from(&cfg.data_dir);
        let local_base = format!("http://127.0.0.1:{}", cfg.server_port);
        let ws_url = format!("ws://127.0.0.1:{}/hikari/v1/workers", cfg.server_port);
        let model_dir = data_dir.join("models").to_string_lossy().to_string();

        let mut spawned: Vec<Child> = Vec::new();

        if let Some(bin) = self.paths.worker_bin.clone() {
            let has_gpu = !collect_hardware().gpus.is_empty();
            let probe = Command::new(&bin)
                .arg("--list-workloads")
                .stdin(Stdio::null())
                .output()
                .await
                .map_err(|e| format!("Could not inspect local model worker: {e}"))?;

            let workloads: Vec<String> = if probe.status.success() {
                serde_json::from_slice::<WorkerCapabilities>(&probe.stdout)
                    .map(|caps| {
                        caps.workloads
                            .into_iter()
                            .filter(|w| !w.uses_gpu || has_gpu)
                            .map(|w| w.id)
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };

            let workloads = if workloads.is_empty() {
                if has_gpu {
                    vec![
                        "llm".into(),
                        "decision".into(),
                        "speech".into(),
                        "tts".into(),
                        "image".into(),
                    ]
                } else {
                    vec!["decision".into()]
                }
            } else {
                workloads
            };

            let worker_data = bin
                .parent()
                .and_then(|p| p.parent())
                .map(|p| p.join("share/kadan"))
                .filter(|p| p.exists());

            for workload in &workloads {
                let mut cmd = Command::new(&bin);
                cmd.arg(format!("--workload={workload}"))
                    .arg(format!("--api-url={ws_url}"))
                    .arg(format!("--token={}", cfg.worker_token))
                    .arg(format!("--model-dir={model_dir}"))
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .kill_on_drop(true);
                if let Some(ref share) = worker_data {
                    cmd.env("KADAN_WORKER_DATA_DIR", share);
                }
                #[cfg(windows)]
                {
                    const CREATE_NO_WINDOW: u32 = 0x08000000;
                    cmd.creation_flags(CREATE_NO_WINDOW);
                }
                let mut child = cmd
                    .spawn()
                    .map_err(|e| format!("Failed to start {workload} worker: {e}"))?;
                self.pipe_logs("worker", Some(workload), &mut child);
                spawned.push(child);
            }
        } else {
            push_log_shared(
                &self.state,
                "worker",
                "Local model worker binary was not found; continuing with subscription worker only.".to_string(),
            );
        }

        // Start the zero-VRAM Python subscription LLM worker shim so users can power
        // Chat & thinking with an attached Claude/Codex/Antigravity/Grok subscription
        // on both GPU and no-GPU computers.
        if let (Some(python), Some(services)) = (
            self.paths.python_bin.clone(),
            self.paths.services_root.clone(),
        ) {
            let sep = if cfg!(windows) { ";" } else { ":" };
            let kadan_dir = services.join("kadan");
            let tracing = services.join("tracing");
            let mut sub_cmd = Command::new(python);
            sub_cmd
                .current_dir(&kadan_dir)
                .env("PYTHONUNBUFFERED", "1")
                .env(
                    "PYTHONPATH",
                    format!("{}{sep}{}", kadan_dir.display(), tracing.display()),
                )
                .env("HIKARI_API_URL", format!("{local_base}/hikari"))
                .env("HIKARI_WORKER_TOKEN", &cfg.worker_token)
                .env("HIKARI_MODEL_DIR", &model_dir)
                .env("KADAN_TSUCHI_URL", format!("{local_base}/tsuchi"))
                .env("KADAN_HIKARI_URL", format!("{local_base}/hikari"))
                .env("KADAN_LOCAL_AUTH_TOKEN", &self.local_auth_token)
                .args(["-m", "kadan.work.subscription_worker"])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            #[cfg(windows)]
            {
                const CREATE_NO_WINDOW: u32 = 0x08000000;
                sub_cmd.creation_flags(CREATE_NO_WINDOW);
            }
            match sub_cmd.spawn() {
                Ok(mut child) => {
                    self.pipe_logs("worker", Some("subscription_llm"), &mut child);
                    spawned.push(child);
                }
                Err(err) => {
                    push_log_shared(
                        &self.state,
                        "worker",
                        format!("[subscription_llm] Failed to start subscription worker: {err}"),
                    );
                }
            }
        }

        if spawned.is_empty() {
            return Err(
                "Local model worker binary was not found in this installation.".to_string(),
            );
        }

        let count = spawned.len();
        self.state
            .lock()
            .unwrap()
            .children
            .insert(ServiceId::Worker, spawned);
        self.set_status(
            ServiceId::Worker,
            ServicePhase::Running,
            format!("Running ({count} abilities)"),
            None,
        );
        Ok(())
    }

    fn pipe_logs(&self, service: &str, prefix: Option<&str>, child: &mut Child) {
        let state_out = self.state.clone();
        let svc_key = service.to_string();
        let tag = prefix.map(|p| format!("[{p}] ")).unwrap_or_default();
        if let Some(stdout) = child.stdout.take() {
            let s = state_out.clone();
            let k = svc_key.clone();
            let t = tag.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    push_log_shared(&s, &k, format!("{t}{line}"));
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let s = state_out;
            let k = svc_key;
            let t = tag;
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    push_log_shared(&s, &k, format!("{t}{line}"));
                }
            });
        }
    }

    async fn start_service(&self, id: ServiceId) -> Result<(), String> {
        let (cfg, link, control) = {
            let guard = self.state.lock().unwrap();
            (
                guard.config.clone(),
                guard.agent_link.clone(),
                guard.control.clone(),
            )
        };
        if id == ServiceId::Worker {
            return self.start_workers(&cfg).await;
        }

        let bind_host = if link.role == "remote" || !cfg.bind_all_interfaces {
            "127.0.0.1"
        } else {
            "0.0.0.0"
        };
        let data_dir = PathBuf::from(&cfg.data_dir);
        let sep = if cfg!(windows) { ";" } else { ":" };

        let mut cmd = match id {
            ServiceId::Worker => unreachable!(),
            ServiceId::Api => {
                let python = self.paths.python_bin.clone().ok_or_else(|| {
                    "Kadan’s runtime is missing from this installation. Reinstall Kadan."
                        .to_string()
                })?;
                let services = self
                    .paths
                    .services_root
                    .clone()
                    .ok_or_else(|| "Kadan services directory was not found.".to_string())?;
                let pythonpath = [
                    services.join("api"),
                    services.join("hikari"),
                    services.join("tsuchi"),
                    services.join("kadan"),
                    services.join("tracing"),
                ]
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(sep);

                let db_path = data_dir.join("hikari.db");
                let sqlite_url =
                    format!("sqlite:///{}", db_path.to_string_lossy().replace('\\', "/"));
                let local_base = format!("http://127.0.0.1:{}", cfg.server_port);

                let mut c = Command::new(python);
                c.current_dir(services.join("api"))
                    .env("PYTHONUNBUFFERED", "1")
                    .env("PYTHONPATH", pythonpath)
                    .env("TSUCHI_DATA_DIR", data_dir.join("tsuchi"))
                    .env("HIKARI_DATABASE_URL", sqlite_url)
                    .env("HIKARI_AUTO_MIGRATE", "true")
                    .env("HIKARI_WORKER_TOKEN", &cfg.worker_token)
                    .env("HIKARI_MODEL_DIR", data_dir.join("models"))
                    .env("KADAN_TSUCHI_URL", format!("{local_base}/tsuchi"))
                    .env("KADAN_HIKARI_URL", format!("{local_base}/hikari"))
                    .env("KADAN_LOCAL_AUTH_TOKEN", &self.local_auth_token)
                    .env("KADAN_SUBSCRIPTION_WORKER_SUPERVISED", "1")
                    .env("KADAN_SERVER_PORT", cfg.server_port.to_string())
                    .env("KADAN_APP_VERSION", env!("CARGO_PKG_VERSION"))
                    .args([
                        "-m",
                        "uvicorn",
                        "combined.main:app",
                        "--host",
                        bind_host,
                        "--port",
                        &cfg.server_port.to_string(),
                    ]);
                if let Some(ref ctrl) = control {
                    c.env("KADAN_SERVER_CONTROL_URL", &ctrl.url)
                        .env("KADAN_SERVER_CONTROL_TOKEN", &ctrl.token);
                }
                if let Some(web) = &self.paths.frontend_dir {
                    c.env("KADAN_FRONTEND_DIR", web);
                }
                c
            }
            ServiceId::Runner => {
                let python = self
                    .paths
                    .python_bin
                    .clone()
                    .ok_or_else(|| "Python runtime not found.".to_string())?;
                let services = self
                    .paths
                    .services_root
                    .clone()
                    .ok_or_else(|| "Kadan services directory was not found.".to_string())?;
                let kadan_dir = services.join("kadan");
                let tracing = services.join("tracing");
                let local_base = format!("http://127.0.0.1:{}", cfg.server_port);
                let mut c = Command::new(python);
                c.current_dir(&kadan_dir)
                    .env("PYTHONUNBUFFERED", "1")
                    .env(
                        "PYTHONPATH",
                        format!("{}{sep}{}", kadan_dir.display(), tracing.display()),
                    )
                    .env("KADAN_TSUCHI_URL", format!("{local_base}/tsuchi"))
                    .env("KADAN_HIKARI_URL", format!("{local_base}/hikari"))
                    .env("KADAN_LOCAL_API_URL", &local_base)
                    .env("KADAN_LOCAL_AUTH_TOKEN", &self.local_auth_token)
                    .env("KADAN_SUBSCRIPTION_WORKER_SUPERVISED", "1")
                    .env("KADAN_SERVER_PORT", cfg.server_port.to_string())
                    .env("KADAN_APP_VERSION", env!("CARGO_PKG_VERSION"))
                    .env("KADAN_RUNNER_ID", "runner-1")
                    .env("KADAN_MACHINE_ROLE", &link.role)
                    .args(["-m", "kadan.runner"]);
                if !link.machine_id.is_empty() {
                    c.env("KADAN_MACHINE_ID", &link.machine_id);
                }
                if !link.computer_name.is_empty() {
                    c.env("KADAN_COMPUTER_NAME", &link.computer_name);
                }
                if link.role == "remote" {
                    if let Some(ref server_url) = link.server_url {
                        c.env("KADAN_KADAN_SERVER_URL", server_url);
                    }
                    if let Some(ref device_token) = link.device_token {
                        c.env("KADAN_DEVICE_TOKEN", device_token);
                    }
                }
                if let Some(ref ctrl) = control {
                    c.env("KADAN_SERVER_CONTROL_URL", &ctrl.url)
                        .env("KADAN_SERVER_CONTROL_TOKEN", &ctrl.token);
                }
                c
            }
        };

        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        self.set_status(id, ServicePhase::Starting, "Starting…", None);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to start {}: {e}", id.label()))?;

        self.pipe_logs(id.key(), None, &mut child);

        self.state.lock().unwrap().children.insert(id, vec![child]);
        if matches!(id, ServiceId::Runner) {
            self.set_status(id, ServicePhase::Running, "Running", None);
        }
        Ok(())
    }

    async fn wait_healthy(
        &self,
        id: ServiceId,
        health_url: &str,
        base_url: &str,
        timeout: Duration,
    ) -> Result<(), String> {
        let deadline = tokio::time::Instant::now() + timeout;
        while tokio::time::Instant::now() < deadline {
            if let Ok(resp) = self.client.get(health_url).send().await {
                if resp.status().is_success() {
                    self.set_status(
                        id,
                        ServicePhase::Running,
                        "Healthy",
                        Some(base_url.to_string()),
                    );
                    return Ok(());
                }
            }
            let exited = {
                let mut guard = self.state.lock().unwrap();
                guard
                    .children
                    .get_mut(&id)
                    .and_then(|list| list.first_mut())
                    .and_then(|child| child.try_wait().ok().flatten())
            };
            if let Some(status) = exited {
                let msg = format!("Stopped unexpectedly ({status}). Check the logs.");
                self.set_status(id, ServicePhase::Error, msg.clone(), None);
                return Err(format!("{} failed to start: {msg}", id.label()));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        let msg = format!("Timed out waiting for {health_url}.");
        self.set_status(id, ServicePhase::Error, msg.clone(), None);
        Err(format!("{}: {msg}", id.label()))
    }
}

fn push_log_shared(state: &Arc<Mutex<ManagedState>>, service: &str, line: String) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut guard = state.lock().unwrap();
    if guard.logs.len() >= MAX_LOG_LINES {
        guard.logs.pop_front();
    }
    guard.logs.push_back(LogEntry {
        timestamp: now,
        service: service.to_string(),
        line,
    });
}
