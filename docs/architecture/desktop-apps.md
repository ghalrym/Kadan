# Desktop application: Kadan

Kadan ships as one Tauri v2 desktop app (`apps/kadan/`), built as versioned GitHub Release artifacts by `.github/workflows/release-apps.yml` with no Docker or external Postgres dependency. The same app either runs Kadan's services on its own computer or connects to another computer running them. It replaced the separate Kadan Server and Kadan Desktop apps; see [Install and use](../user-expectations/install-and-use.md) for what people see.

## Two modes, one proxy

`config.rs` stores a `mode` beside the saved servers in the client's `servers.json`:

- **`host`** ("This computer"): the app supervises the combined stack itself and every request goes to `http://127.0.0.1:<server_port>`.
- **`connect`** ("Another computer"): nothing heavy starts, and requests go to the chosen `active_host`.

Settings saved before the merge have no `mode`. A client pointed at a loopback address hosts; one pointed elsewhere keeps connecting. A computer that only ran Kadan Server had no client settings, so it gets the default, `host`. Its server settings (`server-config.json` under the old Kadan Server config directory) and data folder are reused unchanged, so existing installs keep their data.

Both modes share the embedded loopback reverse proxy (`proxy.rs`, `axum` + `reqwest` + `tokio-tungstenite`, bound to `127.0.0.1:<ephemeral>`). It serves the built `services/frontend/dist`, injects `window.__KADAN_DESKTOP__ = true`, and relays `/kadan/*`, `/tsuchi/*` and `/hikari/*` (REST, SSE, uploads, downloads and WebSockets) to `ProxyState::upstream()`, which resolves the mode on every request. Serving from `http://127.0.0.1` keeps the webview in a secure context even when the other computer is plain `http://192.168.x.x`, so microphone capture works for voice input.

Changing the mode through `PUT /__kadan_desktop__/config` starts or stops the local services immediately and retargets the local Work sidecar.

## Local Kadan agent on this computer

`computer_config.rs` also persists an independent `local_agent_enabled: Option<bool>` preference (managed through `GET` / `PUT /__kadan_desktop__/local-agent` and exposed alongside `machine_id` and `local_agent_ready` in `GET /__kadan_desktop__/connection`). Host mode defaults to `true`; Connect mode defaults to `true` when an existing `<data_dir>/tsuchi/tsuchi.db` is present (so standalone users connecting to a server keep their local agent) and `false` on fresh Connect installs.

- **In Host mode:** `supervisor.rs` always starts `api` (the server hub) and starts or stops `runner` and `worker` according to `local_agent_enabled`. Toggling it off stops local `worker` and `runner` and marks the host's `network_agents` record `agent_enabled = false` while keeping the server hub running for connected computers, Group Chat, and Work.
- **In Connect mode:** When `local_agent_enabled` is `false`, only the lightweight Work sidecar runs. When `true`, `supervisor.rs` supervises a loopback-only (`127.0.0.1`) local agent stack (`api` + `runner` configured with `KADAN_MACHINE_ID`, `KADAN_MACHINE_ROLE=remote`, `KADAN_KADAN_SERVER_URL`, `KADAN_DEVICE_TOKEN`, and `KADAN_LOCAL_API_URL` + local `kadan-worker`s) using this computer's local data folder and downloaded models.
- **Direct local routing:** In `proxy.rs`, requests carrying `X-Kadan-Target-Machine: <this_machine_id>` or targeting `/__kadan_local__/*` route straight to this computer's loopback local agent stack with `X-Kadan-Local-Token`, keeping this computer's own agent, Space, Routines, Plugins, and AI models fully usable even when the remote server is unreachable. See [Network Kadan Agents architecture](kadan/network-agents.md).

## Connected Work computers

`computer_config.rs` persists the installation's `machine_id` and `keep_available_in_background`, which defaults to `true`. Work device credentials are stored per server address in `work-device-tokens.dat`. The file uses owner-only `0600` permissions on Unix and Windows DPAPI through `windows-sys` on Windows.

`work_computer.rs` observes an owner sign-in in Connect mode, registers the desktop as a Work computer, and calls `POST /kadan/api/auth/work-device-token` to mint its persistent device credential. It passes the computer identity, active server, and appropriate authentication to the local Work sidecar, and keeps the sidecar running in local mode (`ensure_local_running`) even when the configured server is offline or unauthenticated (stopping upstream heartbeats on revocation without taking down local coding tools). On a server switch it disconnects the old sidecar before loading the credential for the new server. Revocation stops the authenticated upstream session and prevents the same browser session from silently minting a replacement; a fresh sign-in can register the computer again. See [Owner authentication](kadan/owner-auth.md#work-device-sessions).

`work_sidecar.rs` adds `services/tsuchi` to `PYTHONPATH` and passes `--local-work-dir` / `KADAN_LOCAL_WORK_DIR` (pointing at `work-local/` under the desktop config directory) so the sidecar maintains a per-server local Work mirror. `proxy.rs` serves `GET /__kadan_desktop__/connection` (1.5s upstream probe with 2s cache reporting `mode`, `active_host`, `server_state: "connected" | "auth_required" | "disconnected"`, `detail`, `work_local_ready`, `local_active_runs`, and `dirty_sync_pending`). For `/kadan/api/work/*`, `proxy.rs` keeps `/kadan/api/work/harnesses/{harness}/sign-in` and `/submit` on the local sidecar and dynamically routes the rest through `proxy_work_api`: when the server is disconnected or unauthenticated, or while `local_active_runs > 0 || dirty_sync_pending`, requests go to the local sidecar with `X-Kadan-Work-Mode: local` (and trigger a background `POST /api/work/sync/now` once upstream reconnects); once synced and idle, requests forward to the upstream server with a 2s connect timeout and automatic local fallback on transport failure. Native controls remain under `/__kadan_desktop__/*`, including `GET /__kadan_desktop__/work-computer` and `PUT /__kadan_desktop__/work-computer`.

`clipboard.rs` backs `POST /__kadan_desktop__/clipboard-picture`, which returns the clipboard's picture as PNG or no content. The Linux webview (WebKitGTK) does not hand pasted picture data to the page, so the message box asks the app when a paste carries nothing the page can see. The read uses GTK's clipboard on the main thread. Windows and macOS webviews deliver pasted pictures to the page themselves, so the endpoint answers with no content there. It only answers requests whose `Origin` is the app's own page, so another site open in a browser cannot read the clipboard through it.

`lib.rs` hides the window on close. In Host mode, and in Connect mode with a server selected and background availability enabled, the app stays in the tray. `tray.rs` updates the availability label based on mode, sign-in, and the preference, and offers **Open Kadan** and **Quit Kadan**. On exit, the desktop stops the sidecar before sending the offline update so a final heartbeat cannot overwrite it. A normal quit retains the device credential for the next launch.

### Sidecar lifetime

The sidecar's life is tied to a lease from the app instead of to the app's process, so coding tools survive an app restart in both Host and Connect modes without being able to run unattended. Harnesses talk to the sidecar over stdio, so they live exactly as long as it does.

- `work_sidecar.rs` starts the sidecar with `--owner-lease` and an instance ID, records its port, process ID, instance ID, app version and runtime identity (using the AppImage path on Linux AppImage so ephemeral `/tmp/.mount_*` paths do not look like version changes) in `work-sidecar.json` beside `servers.json`, and renews the lease through `POST /api/work/lifetime/lease` from the five-second maintenance loop.
- On launch the app reads that record and reuses the sidecar when `GET /api/work/health` reports the same instance ID, sending it the current connection and credentials. Rotating Host mode's per-launch `local_auth_token` on the same server updates credentials in place without cancelling active turns. A sidecar from another app version or runtime is sent `POST /api/work/lifetime/retire`: if idle it exits immediately; if on a step it takes no new turns, keeps its existing connection undisturbed until that step finishes, and exits, after which the app starts its own.
- In both Host and Connect modes the sidecar is started outside the app's lifetime: `kill_on_drop` is off, `stderr` is detached (`Stdio::null()`), it gets its own process group on Unix (`CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW` on Windows), and on Linux with a user service manager it runs in its own transient scope (`systemd-run --user --scope`), falling back to a plain process when that fails. The scope keeps it alive when the app's own service or scope is stopped and still ends it at sign-out.
- **Quit Kadan**, a server switch, and Work sign-out stop it at once through `POST /api/work/lifetime/stop`, then wait for the process and kill it if it lingers. Quitting also stops a recorded sidecar that this run never attached to.
- Installing an update in either mode (`updater.rs` and `host_updater.rs`) calls `prepare_for_restart`: an idle sidecar (`active_runs == 0`) is stopped before the installer runs, while a busy sidecar stays alive through the restart so the updated app can retire it after its active step finishes. On Windows NSIS updates, `windows_nsis_update_script` moves any locked `.exe`/`.dll`/`.pyd` files inside the bundled runtime aside to `*.kadan-old.<pid>` before running `/S` so an active sidecar cannot block file replacement; `cleanup_stale_runtime_backups` removes them once the old sidecar exits.

The sidecar decides when to leave; see [Work sidecar lifetime](kadan/work.md#sidecar-lifetime). The lifetime routes are reachable only on the sidecar's loopback port; `proxy.rs` does not forward them.

## Hosting: supervising Kadan's services

`supervisor.rs` manages three service groups in dependency order, with health checks, isolated restarts, teardown on quit and ring-buffered per-service logs:

1. **`api`** (`uvicorn combined.main:app` in `services/api/`): serves `/tsuchi`, `/hikari` (SQLite via `HIKARI_DATABASE_URL=sqlite:///<data_dir>/hikari.db`, WAL mode, automatic Alembic migrations) and `/kadan` on one port (default `8000`).
2. **`runner`** (`python -m kadan.runner`): runs conversation turns and image and pet queues against the local API.
3. **`worker`** (native C++20/CUDA `kadan-worker`): lists its compiled workloads and launches one process per supported capability (`llm` Inkling 2 Mini for language, vision and decisions, `speech` Qwen3-ASR 1.7B, `tts` Qwen3-TTS, `image` FLUX.2 Klein 4B), skipping GPU-only workloads on computers without a GPU. Workers connect to `ws://127.0.0.1:<port>/hikari/v1/workers` and share `<data_dir>/models` and Hikari's memory ledger.

The web pages control hosting through native endpoints on the same proxy, which keeps every flow in the web UI: `GET /__kadan_desktop__/host` (mode, service status, settings, hardware), `PUT /__kadan_desktop__/host/settings` (network access, port, data folder, start with the app, launch at login through `tauri-plugin-autostart`), `POST …/host/start`, `…/host/stop`, `…/host/restart` and `GET …/host/logs`. `POST …/host/start` and `…/host/stop` accept an optional `{"service": "worker" | "runner" | "api"}` JSON body backed by `supervisor.rs::start_one_service` and `stop_one_service`, allowing **AI models** (`worker`) and **AI agent** (`runner`) to be stopped and started independently while leaving the main service and local coding tools running (`"api"` starts or stops all services). [Settings › Advanced](../user-expectations/settings/advanced.md) shows them only inside the app.

Quitting the host desktop stops its supervised services.

## Bundling

Because the inference engines are native C++, the Python services need only light packages. `scripts/bundle-kadan-runtime.sh` (Linux and macOS) and `scripts/bundle-kadan-runtime.ps1` (Windows) stage `apps/kadan/src-tauri/resources/runtime/`:

- a relocatable Python `venv`
- the Python service sources (`api`, `tracing`, `tsuchi`, `hikari/api`, `kadan`)
- the built web app (`web/`)
- the installed `kadan-worker` runtime (`bin/`, `libexec/`, `lib/`, `share/kadan/`)

The release job bundles that runtime into every Linux and Windows installer, so one download can host or connect. The app is larger for people who only connect; that is accepted for now. The local Work sidecar (`work_sidecar.rs`) also finds its Python and services in that runtime. During development, `supervisor.rs` and `work_sidecar.rs` fall back to the repository's `.venv` and `services/`.

### Hikari SQLite support

`services/hikari/api/database.py` honors `HIKARI_DATABASE_URL` when set (enabling SQLite WAL mode and foreign keys) while keeping `POSTGRES_*` configuration for Postgres deployments. ORM columns use SQLAlchemy `.with_variant(...)` so PostgreSQL keeps native `JSONB`/`ARRAY` and SQLite uses portable `JSON`.

## Updates

The release workflow stamps the version into `apps/kadan`, archives macOS `.app.tar.gz` bundles beside `.dmg`, and publishes `release-manifest.json` with SHA-256 checksums under one app key, `kadan`.

- **Hosting (`host_updater.rs`, `control.rs`):** a per-launch, bearer-authenticated loopback control server is passed to `api` and `runner` as `KADAN_SERVER_CONTROL_URL` and `KADAN_SERVER_CONTROL_TOKEN`. It checks GitHub Releases, downloads and verifies the `Kadan` installer into `<data_dir>/updates/staging/`, stops the supervised services, replaces the app (Linux AppImage swap, Windows NSIS silent install and relaunch, macOS `.app.tar.gz` swap), and tracks Kadan apps connected to it so they update too.
- **Connected apps (`updater.rs`):** only in `connect` mode does the proxy send `X-Kadan-Desktop-Version` and `X-Kadan-Desktop-Can-Update`, so a hosting app never counts itself as a remote client. When the computer it connects to records a pending update, the web app acknowledges it and runs the local self-updater.
- **Agent update flow (`services/kadan/kadan/runner/tools/updates.py`):** `check_app_update` inspects availability for this computer and connected apps. `install_app_update` stages and verifies first, delivers the agent's restart announcement, completes the run, and only then triggers `/updates/apply`, so a restart cannot replay mid-inference.

## Mobile client (`src/mobile.rs`)

`apps/kadan/` shares the same Tauri v2 crate for iOS and Android (`tauri.ios.conf.json`, `tauri.android.conf.json`, `Info.ios.plist`, `capabilities/mobile.json`) with desktop-only modules (`supervisor`, `work_sidecar`, `work_computer`, `control`, `hardware`, `tray`, `updater`, `host_updater`, `autostart`) compiled out behind `#[cfg(desktop)]`.

- **Connect-only loopback proxy (`mobile.rs`):** Runs an in-process Axum loopback proxy (preferring `127.0.0.1:47291` with `:0` fallback so WebView `localStorage` survives app restarts), serves `services/frontend/dist` directly through `app.asset_resolver()` (working inside iOS bundles and Android APKs without unpacking to disk), and injects `window.__KADAN_CLIENT__` (`platform: "mobile"`, `canHost: false`, `canRunWork: false`, `canSelfUpdate: false`, `canManageConnections: true`) instead of `window.__KADAN_DESKTOP__`.
- **Sandboxed Bearer auth & dual-address failover:** Stores `mobile-servers.json` and `mobile-tokens.json` (`0600`) inside `app.path().app_data_dir()`. Each proxied `/kadan/*`, `/tsuchi/*`, and `/hikari/*` HTTP or WebSocket request injects `Authorization: Bearer kdn_own_...` and `X-Kadan-Mobile-Platform: ios|android`, avoiding CORS/third-party-cookie breakage while keeping `window.isSecureContext === true` for dictation. Saved servers support an optional `fallback_host` so a phone paired with both Tailscale HTTPS and LAN HTTP automatically probes `/kadan/api/health` and fails over between them.
- **Deep-link QR pairing:** `Info.ios.plist` registers the `kadan://` URL scheme (`kadan://pair?v=1&n=...&t=...&l=...&c=...`). `RunEvent::Opened` queues incoming pairing URIs in `MobileProxyState` and dispatches `kadan:pair-uri` to the WebView, which calls `POST /__kadan_desktop__/pair-redeem` to probe the addresses, redeem the single-use code, store the Bearer credential, and enter the app automatically.
