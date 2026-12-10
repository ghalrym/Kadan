#[cfg(desktop)]
mod clipboard;
#[cfg(desktop)]
mod computer_config;
mod config;
#[cfg(desktop)]
mod control;
#[cfg(desktop)]
mod hardware;
#[cfg(desktop)]
mod host_config;
#[cfg(desktop)]
mod host_updater;
#[cfg(any(mobile, test))]
mod mobile;
#[cfg(desktop)]
mod proxy;
#[cfg(desktop)]
mod supervisor;
#[cfg(desktop)]
mod tray;
#[cfg(desktop)]
mod updater;
#[cfg(desktop)]
mod work_computer;
#[cfg(desktop)]
mod work_sidecar;

#[cfg(desktop)]
use computer_config::ComputerConfig;
#[cfg(desktop)]
use config::RunMode;
#[cfg(desktop)]
use host_updater::AppUpdater;
#[cfg(desktop)]
use proxy::ProxyState;
#[cfg(desktop)]
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(desktop)]
use std::time::Duration;
#[cfg(desktop)]
use supervisor::ServerSupervisor;
#[cfg(desktop)]
use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder, WindowEvent};
#[cfg(desktop)]
use work_sidecar::WorkSidecar;

#[cfg(mobile)]
use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};

#[cfg(desktop)]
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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    #[cfg(desktop)]
    run_desktop();
    #[cfg(mobile)]
    run_mobile();
}

#[cfg(desktop)]
fn run_desktop() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            None,
        ))
        .setup(|app| {
            // Share one main-thread-created AppHandle via Arc so background tasks and
            // per-request Axum handlers never clone or drop Tauri's runtime handle off-thread.
            let handle = Arc::new(app.handle().clone());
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
                Some(Arc::clone(&handle)),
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
            let computer_name = hardware::computer_name();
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
                Some(Arc::clone(&handle)),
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

#[cfg(mobile)]
fn run_mobile() {
    let app = tauri::Builder::default()
        .setup(|app| {
            let handle = Arc::new(app.handle().clone());
            let data_dir = handle
                .path()
                .app_data_dir()
                .map_err(|err| std::io::Error::other(err.to_string()))?;
            let platform_os = if cfg!(target_os = "ios") {
                "ios"
            } else {
                "android"
            };
            let (addr, mobile_state) =
                tauri::async_runtime::block_on(mobile::start_mobile_loopback_proxy(
                    data_dir,
                    platform_os,
                    mobile::AssetSource::TauriResolver(Arc::clone(&handle)),
                ))
                .map_err(std::io::Error::other)?;
            app.manage(mobile_state);

            let url: url::Url = format!("http://{addr}/")
                .parse()
                .expect("valid loopback URL");
            #[cfg_attr(not(target_os = "ios"), allow(unused_variables))]
            let win = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url)).build()?;
            #[cfg(target_os = "ios")]
            {
                let _ = win.with_webview(|platform_webview| {
                    use objc2::runtime::AnyObject;
                    // Let CSS handle safe areas via env(safe-area-inset-*) instead of WKWebView
                    // shrinking the layout viewport by top+bottom insets (which leaves a blank
                    // band behind the home indicator).
                    unsafe {
                        let wk_webview = platform_webview.inner() as *mut AnyObject;
                        if !wk_webview.is_null() {
                            let scroll_view: *mut AnyObject =
                                objc2::msg_send![wk_webview, scrollView];
                            if !scroll_view.is_null() {
                                // UIScrollViewContentInsetAdjustmentBehavior::Never == 2
                                let _: () = objc2::msg_send![
                                    scroll_view,
                                    setContentInsetAdjustmentBehavior: 2_isize
                                ];
                                // Keep the outer WKWebView scroll view locked so opening the iOS
                                // keyboard never scrolls the whole app shell out of view; all
                                // inner feeds/lists scroll inside their own CSS containers.
                                let _: () = objc2::msg_send![scroll_view, setScrollEnabled: false];
                            }
                        }
                    }
                });
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Kadan mobile");

    app.run(move |app_handle, event| {
        #[cfg(target_os = "ios")]
        if let RunEvent::Opened { urls } = event {
            if let Some(pair_url) = urls
                .into_iter()
                .find(|u| u.scheme().eq_ignore_ascii_case("kadan"))
            {
                if let Some(state) = app_handle.try_state::<mobile::MobileProxyState>() {
                    state.set_pending_pair_uri(pair_url.to_string());
                }
                if let Some(win) = app_handle.get_webview_window("main") {
                    let _ = win.eval("window.dispatchEvent(new CustomEvent('kadan:pair-uri'))");
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    fn parse_major_minor(version: &str) -> (u64, u64) {
        let mut parts = version.split('.');
        let major = parts
            .next()
            .and_then(|part| part.parse::<u64>().ok())
            .expect("Tauri major version");
        let minor = parts
            .next()
            .and_then(|part| part.split('-').next())
            .and_then(|part| part.parse::<u64>().ok())
            .expect("Tauri minor version");
        (major, minor)
    }

    #[test]
    fn tauri_runtime_includes_off_thread_window_target_fix() {
        // tauri-runtime-wry < 2.13.0 owns tao's EventLoopWindowTarget inside
        // DispatcherMainThreadContext, causing a cross-thread data race on
        // tao's non-atomic Rc (and glibc heap corruption) whenever AppHandle
        // or its runtime handle is cloned/dropped on worker threads.
        let (major, minor) = parse_major_minor(tauri::VERSION);
        assert!(
            (major, minor) >= (2, 13),
            "tauri >= 2.13.0 is required for thread-safe EventLoopWindowTarget Weak storage; found {}",
            tauri::VERSION
        );
    }
}
