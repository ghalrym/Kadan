mod clipboard;
mod computer_config;
mod config;
mod control;
mod hardware;
mod host_config;
mod host_updater;
mod proxy;
mod supervisor;
mod tray;
mod updater;
mod work_computer;
mod work_sidecar;

use computer_config::ComputerConfig;
use config::RunMode;
use host_updater::AppUpdater;
use proxy::ProxyState;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use supervisor::ServerSupervisor;
use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use work_sidecar::WorkSidecar;

fn resolve_web_root(app: &tauri::AppHandle) -> PathBuf {
    if let Ok(res_dir) = app.path().resource_dir() {
        let bundled = res_dir.join("web");
        if bundled.join("index.html").is_file() && bundled.join("assets").is_dir() {
            return bundled;
        }
    }
    let dev_dist =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../services/frontend/dist");
    if dev_dist.join("index.html").is_file() {
        return dev_dist;
    }
    PathBuf::from("web")
}

pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            None,
        ))
        .setup(|app| {
            let handle = app.handle().clone();
            let cfg = config::load_config();
            let path = config::config_path();
            let computer = Arc::new(ComputerConfig::load(
                path.parent()
                    .filter(|path| !path.as_os_str().is_empty())
                    .unwrap_or(Path::new(".")),
            )?);
            let host_cfg = host_config::load_config();
            let web_root = resolve_web_root(&handle);
            let resource_dir = handle.path().resource_dir().ok();

            // Kadan's own services: started here when this computer hosts them.
            let host_updater = Arc::new(AppUpdater::new(PathBuf::from(&host_cfg.data_dir)));
            let supervisor = Arc::new(ServerSupervisor::new(
                host_cfg.clone(),
                resource_dir.clone(),
                None,
            ));
            let control_endpoint = tauri::async_runtime::block_on(control::start_control_server(
                host_updater.clone(),
                supervisor.clone(),
                Some(handle.clone()),
            ))
            .map_err(std::io::Error::other)?;
            supervisor.set_control_endpoint(control_endpoint);

            let hosting = cfg.run_mode() == RunMode::Host;
            let initial_local_agent_enabled = computer
                .local_agent_enabled(cfg.run_mode(), supervisor.has_existing_local_agent_data());
            let initial_device_token = if !hosting && !cfg.active_host.trim().is_empty() {
                computer
                    .device_credential(&cfg.active_host)
                    .ok()
                    .flatten()
                    .and_then(|cred| match cred {
                        computer_config::DeviceCredential::Active { token, .. } => Some(token),
                        _ => None,
                    })
            } else {
                None
            };
            let computer_name = {
                let host = hardware::collect_hardware().hostname;
                if host.trim().is_empty() {
                    "This computer".to_string()
                } else {
                    host
                }
            };
            supervisor.set_agent_link(supervisor::AgentLinkConfig {
                machine_id: computer.machine_id.clone(),
                role: cfg.run_mode().work_role().to_string(),
                computer_name,
                server_url: (!hosting && !cfg.active_host.trim().is_empty())
                    .then_some(cfg.active_host.clone()),
                device_token: initial_device_token,
                local_agent_enabled: initial_local_agent_enabled,
            });
            if (hosting || initial_local_agent_enabled) && host_cfg.auto_start_server {
                let sup = supervisor.clone();
                tauri::async_runtime::spawn(async move {
                    let _ = sup.start_all().await;
                });
            }

            let (addr, desktop) = tauri::async_runtime::block_on(proxy::start_loopback_proxy(
                cfg,
                web_root,
                Some(handle.clone()),
                WorkSidecar::new(
                    resource_dir,
                    path.parent()
                        .map(|dir| dir.join(work_sidecar::SIDECAR_RECORD_FILE)),
                )
                .with_local_work_dir(path.parent().map(|dir| dir.join("work-local"))),
                computer,
                supervisor,
                host_updater,
            ))
            .map_err(std::io::Error::other)?;

            tray::setup_tray(&handle)?;
            desktop.update_tray();
            app.manage(desktop.clone());

            // A Connect computer can keep working with the window closed and the
            // browser session expired. Keep its runner and credential state current.
            tauri::async_runtime::spawn(async move {
                loop {
                    desktop.maintain_work().await;
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
            });

            let url: url::Url = format!("http://{addr}/")
                .parse()
                .expect("valid loopback URL");
            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title("Kadan")
                .inner_size(1200.0, 820.0)
                .min_inner_size(820.0, 580.0)
                .resizable(true)
                .build()?;

            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let keep_running = window
                    .try_state::<ProxyState>()
                    .is_some_and(|desktop| desktop.hide_window_on_close());
                if let Err(error) = window.hide() {
                    eprintln!("Could not hide the Kadan window: {error}");
                }
                if !keep_running {
                    window.app_handle().exit(0);
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building Kadan");

    app.run(move |app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(desktop) = app_handle.try_state::<ProxyState>() {
                tauri::async_runtime::block_on(desktop.shutdown());
            }
        }
    });
}
