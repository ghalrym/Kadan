# Native Work threads and coding harness wrapper

See [Work threads and coding assistants](../../user-expectations/kadan/work.md) for the user-visible behavior.

## Responsibilities and boundaries

**Tsuchi** owns the Work registry and durable state. `work_machines` stores desktop identity, role (`host` or `remote`), OS, last seen time, and assistant snapshots. `work_projects`, `work_threads`, and `work_runs` each carry `machine_id`. Projects are unique by `(machine_id, root_path)`. Thread data records `origin_participant_id` when a Group Chat participant launched it. Tsuchi also owns `work_activity`, shared sign-ins in `work_harnesses`, and `work_settings`. It applies `client_request_id` idempotency and updates run, thread, and bucket state in the same transaction.

Work activity updates streaming rows in place until they are finalized. The `tail` and `before_position` parameters let clients load recent activity and page backward. `GET` and `PUT /api/work/settings` expose the shared `default_permission_mode`, which defaults to `full_auto`.

On startup, Tsuchi's `work_schema.py` upgrades existing SQLite databases in place. It rebuilds legacy tables as needed, assigns projects without a computer to a placeholder host, and derives thread and run ownership from their parent records. When the real host first registers, Tsuchi transfers the legacy rows to its ID in the same transaction and preserves the project, thread, run, and activity IDs.

**Kadan Server** serves the unified `/api/work/*` API in `api/routes/work.py`. In the Combined API, the routes are mounted under `/kadan`. The desktop's `proxy.rs` forwards Work requests to the active server when connected and synced, keeps assistant sign-in helpers on the local sidecar, and falls back to the local sidecar with `X-Kadan-Work-Mode: local` whenever the server is disconnected/unauthenticated or local offline work is still active or awaiting sync. Native controls stay under `/__kadan_desktop__/*`. See [Desktop application](../desktop-apps.md#connected-work-computers).

**Frontend** groups projects under their computers in `ProjectPicker.tsx`. `FolderPickerDialog.tsx` browses remote folders and Windows drives, and the desktop uses its native folder picker for its own computer. `ComputersSettings.tsx` manages registration details and projects. `Sidebar.tsx` and `WorkThreadView.tsx` use server-provided computer metadata and thread attribution. Chat Markdown uses `#work/<thread_id>` links to open the shared thread.

## Presence, folder access, and validation

`DesktopWorkPresence` in `work/desktop_server.py` registers the desktop identity with Kadan Server and sends a heartbeat every 10 seconds. Tsuchi reports the computer offline after 35 seconds without a heartbeat or as soon as it records an explicit offline update. The sidecar probes local assistants and their live model lists every 30 seconds and on sign-in changes. It publishes a redacted snapshot at registration and on heartbeats. `auth_source` distinguishes shared Kadan credentials (`kadan`), a local CLI sign-in (`local`), server-backed Inkling (`server`), and no sign-in (`none`). For online computers, Kadan Server checks Inkling against its own Hikari service, which runs inference for every desktop.

`WorkCommandBroker` in `work/command_broker.py` relays remote filesystem requests without requiring incoming connections to the desktop. The sidecar long-polls `GET /api/work/machines/{machine_id}/commands` and posts to `POST /api/work/machines/{machine_id}/commands/{command_id}/result`. Commands are limited to `list_directory` and `inspect_directory`. The sidecar resolves paths on the target OS, including Windows drive roots and Linux directories. The API can inspect host folders directly and matches remote replies to the computer and command that received the request.

`WorkClient` rejects launch, message, and folder requests for a known offline computer with `409 computer_offline`. At launch it validates the assistant's installation, sign-in, and model availability (`422 harness_unavailable_on_machine`) and rejects a project paired with a different computer (`422 project_machine_mismatch`). Reads, organization, and deletion use durable state in Tsuchi and remain available offline.

## Sidecar lifetime

`SidecarLifetime` in `work/lifetime.py` bounds how long the desktop sidecar runs without the Kadan app. It is enabled by `--owner-lease`; without it the app owns the process as before. The app's side is described in [Desktop application](../desktop-apps.md#sidecar-lifetime).

- **Owned:** the app renewed the lease within 30 seconds. The runner claims turns normally.
- **Unowned:** the lease lapsed. The runner stops claiming (`WorkRunner.accepting_runs`), running turns continue, and a renewal makes the sidecar owned again. With nothing running it exits 60 seconds after the lapse was noticed; with a turn running it exits when the turn ends or after 30 minutes, whichever comes first. The wait is measured from when the lapse is noticed, so a clock that jumped while the computer slept still leaves the app time to renew.
- **Retiring:** a newer app asked it to leave. It behaves like an unowned sidecar with no grace period and ignores renewals for the purpose of claiming.
- **Stopping:** the person quit. It exits immediately.

Exiting goes through the normal shutdown path, so presence is marked offline and a turn that is still running is cancelled the same way quitting cancels it. A turn that ended with the process, without a clean shutdown, is recovered by lease expiry as described below.

`GET /api/work/health` reports `instance_id`, `app_version`, `lifetime`, `active_runs`, `local_active_runs`, `upstream_active_runs`, `local_store_enabled`, `dirty_sync_pending`, and `registered_upstream`. Reading health does not renew the lease.

In Host mode, `PUT /api/work/upstream` rotates `local_auth_token` (and metadata such as `app_version`) in place on the existing `LocalServices` so a Host app restart does not cancel active runs. If a turn finishes during a brief Host API restart, `WorkRunner._finish_run` retries transient 5xx/unreachable errors before giving up (cancelled turns do not retry so shutdown stays immediate).

## Offline local mirror and reconnect sync

To keep external coding tools (`codex`, `claude`, `antigravity`, `grok`) fully usable on one continuous project and thread list when Kadan Server is off or unreachable, the desktop sidecar embeds an offline Work mirror backed by Tsuchi:

- **Per-server local store (`work/local_store.py`):** `LocalWorkStore` initializes a per-server directory under `<local_work_dir>/<normalize_server_key(server_url)>/` containing an isolated Tsuchi SQLite database (`tsuchi.db`, mounted in-process via `httpx.ASGITransport` with zero extra ports) and an atomic `0600` `WorkSyncJournal` (`sync_journal.json`) tracking dirty project/thread IDs and machine-scoped deletions (`deleted_project_ids`, `deleted_thread_ids`). A local `WorkRunner` (`offline_mode=True`) executes external harness turns directly against this in-process store.
- **Local-mode routing (`work/desktop_server.py`):** Middleware inspects `X-Kadan-Work-Mode: local` (or falls back locally when upstream is unregistered, dirty, or has active local runs), injects the local `LocalWorkStore` services into `request.state.work_services`, grants loopback owner scope for local UI requests, and journals mutations. `InklingHarnessAdapter.check_availability` returns `status="not_connected"` when `offline_mode=True`, when Hikari is unreachable, or when the Inkling checkpoint is `complete` with `inference_available=False` (Host AI models stopped).
- **Tsuchi sync contract (`services/tsuchi/tsuchi/routes.py`, `repository.py`):**
  - `GET /api/work/sync/snapshot?machine_id=...` exports the machine's canonical projects, threads, runs, and activity (proxied by Kadan at `GET /api/work/sync/snapshot`, guarded by `require_work_access(request, machine_id=...)`).
  - `POST /api/work/sync` (`POST /api/work/sync` in Kadan, guarded by `require_work_access`) atomically merges dirty projects, threads, runs, activity, and machine-scoped deletions into Tsuchi: remapping projects by `(machine_id, root_path)`, upserting threads/runs idempotently by UUID or `client_request_id` with monotonic metadata merge, finalizing streaming activity rows, and rejecting deletions of records belonging to other machines.
  - `POST /api/work/sync/import` atomically hydrates the local Tsuchi mirror from an upstream snapshot while preserving any locally dirty records until they have been pushed.
- **Reconnect catch-up (`run_sync_loop` and `POST /api/work/sync/now`):** Once the sidecar registers with upstream, it pushes dirty local records and refreshes its mirror periodically and on demand. Sync never interrupts active offline runs (`local_active_runs > 0` defers upload and keeps `proxy.rs` pinned to the local sidecar until active turns finish and the journal drains).

## Scheduling and recovery

The sidecar's `WorkRunner` claims runs for its own `machine_id` via Tsuchi's `POST /api/work/runs/claim`. Claiming is atomic and takes the eligible queued or lease-expired turn before any follow-up for that thread. The runner renews its lease during active and silent turns, runs the harness in `project.root_path`, and persists activity and pending requests.

`kadan-runner` starts `WorkCentralReconciler` (`work/reconciler.py`) independently of the optional server-side `WorkRunner`, which is off by default. The reconciler wakes expired snoozes through `POST /api/work/threads/wake-snoozed` in Tsuchi. When an active turn's lease expires and its computer is offline, it marks the turn failed using an optimistic version check. It uses the same wakeup function as the desktop runner to notify the originating Chat or Group Chat. Tsuchi queues external agent updates when it records the thread transition. See [Group Chat architecture](group-chat.md#external-agent-work-tools).

## Extensible harness adapter contract

`services/kadan/kadan/work/contract.py` defines the stable contract implemented by every coding harness (both the built-in local Inkling 2 Mini harness and external CLI harnesses):

- `HarnessAdapter`:
  - `check_availability(services) -> HarnessAvailability`: Reports installation/service readiness, UI auth state (`login_method="local"` for local harnesses with no external credentials), model catalog, and capabilities (`supports_steer`, `supports_resume`, `supports_approvals`, `supports_questions`, `supports_images`).
  - `start_sign_in(services, payload)`, `sign_in_status(services)`, `submit_sign_in(services, payload)`, `sign_out(services)`: UI-driven auth lifecycle backed by Tsuchi `/api/work/harnesses/{harness}` (raw credentials are never returned by public Kadan routes). Local harnesses return their live model readiness without external credentials.
  - `open_session(config: SessionConfig, services) -> HarnessSession`: Opens or resumes a live session bound directly to `config.working_dir` (`project.root_path`) and `config.priority` (`"background"` for agent-launched threads, `"interactive"` for user-driven threads).
- `HarnessSession`:
  - `session_id`: Durable provider session/thread ID persisted on `WorkThread.harness_session_id` for resume across turns and restarts.
  - `start_turn(prompt) -> AsyncIterator[NormalizedEvent]`: Streams uniform events (`session_started`, `text_delta`, `reasoning_delta`, `assistant_message`, `tool_call`, `tool_result`, `file_change`, `pending_question`, `pending_approval`, `status`, `error`, `turn_completed`). Sessions declaring `supports_images = True` also accept optional `images: Sequence[str] | None` forwarded from `WorkRun.images`.
  - `supports_images`: When true, `start_turn` also takes `images`, the run's pictures as base64 data URLs, and the adapter passes them in its tool's own format: `image_url` parts for Inkling, base64 `image` content blocks for Claude Code, and `image` inputs for Codex. The ACP tools (Antigravity, Grok) leave it false because picture support there depends on a capability each agent reports only after a session opens. A run's pictures never ride on a live steer, so a message with pictures always starts its own turn.
  - `steer(prompt) -> bool`: Optional inline live steering; returning `False` causes `WorkRunner` to run the follow-up turn sequentially.
  - `interrupt()`: Requests immediate cancellation of the active turn.
  - `respond_pending(request_id, response)`: Delivers user answers or permission decisions back to the harness.
  - `close()`: Cleans up child processes and temporary auth homes.
- `HarnessRegistry` (`services/kadan/kadan/work/registry.py`): Registers adapters by `harness_id`.

## Bundled harnesses

1. **Inkling (Local) (`inkling_adapter.py`, `inkling_tools.py`, `inkling_budget.py`, `inkling_policy.py`):** First-party coding harness hyper-optimized for Hikari's resident Inkling 2 Mini engine (`hikari-worker-llm`) with uncapped generation, official sampling (`temperature=1.0`, `top_p=1.0`, default `reasoning_effort="high"` via `HarnessModelInfo.default_options`), live thinking streaming and interleaved reasoning replay, base-weights routing (`weight_variant="base"`), immutable static prefix discipline, lean 9-tool surface with parallel read-only dispatch and `view_image`, actual-token-anchored two-tier context management, and zero-`/v1/decisions` local policy guardrails. See [Inkling 2 Mini coding harness](inkling-harness.md).
2. **Codex (`codex_adapter.py`):** Drives `codex app-server --listen stdio://` over newline-delimited JSON-RPC (`stdio_jsonrpc.py`) in full coding-harness mode (`thread/start`, `thread/resume`, `turn/start`, `turn/steer`, `turn/interrupt`, plus server-initiated approval and `requestUserInput` round-trips). Live models and reasoning levels are discovered via `model/list` (paginated) and cached with `ModelCatalogCache`. Browser device-code auth (`codex login --device-auth`) is driven by `auth_flows.py`.
3. **Claude Code (`claude_adapter.py`):** Drives `claude -p --input-format stream-json --output-format stream-json --verbose --include-partial-messages --thinking-display summarized --permission-prompt-tool stdio` in full coding-harness mode with `--model`, `--effort`, `--resume`, live steering (`user` JSON frames over stdin), `control_request` / `control_response` for tool approvals and `AskUserQuestion`, and `interrupt`. Tracks in-process background tasks (`background_tasks_changed`, `task_started`, `task_updated`, `task_notification`, plus `Bash`/`Monitor` tool-result fallback) so the session stays alive across intermediate `result` frames until background tasks finish and report back, while ignoring zero-turn startup orphan-task notifications (`worker_restart`) before a user prompt runs. Live models and supported effort levels are discovered via `control_request(subtype="initialize")` and cached with `ModelCatalogCache`. Browser `setup-token` auth is driven via PTY in `auth_flows.py`.
4. **Shared ACP client (`acp_client.py`):** Bidirectional JSON-RPC 2.0 stdio client that negotiates **ACP v2** first (`initialize` with `protocolVersion: 2` and `session/resume`) and automatically falls back to **ACP v1** (`protocolVersion: 1` and `session/load`) when a server rejects v2. Powers both `AntigravityHarnessAdapter` (`antigravity_adapter.py`, `antigravity-acp` / `agy acp`) and `GrokHarnessAdapter` (`grok_adapter.py`). Live models are discovered via `discover_acp_models` (`models.availableModels` / `configOptions`) or the CLI `models` subcommand (`agy models`, `grok models`), cached with `ModelCatalogCache`, and queried concurrently in `WorkClient.list_harnesses()`.

## Replay safety and event-driven chat wakeups

- Both 1-on-1 Chat and Group Chat expose `runner/tools/work.py` to Kadan's built-in agent. The tools use the server's `WorkClient` for computer and assistant discovery, folder browsing and project registration, and the thread lifecycle. Launch and send use deterministic `client_request_id` values derived from `conversation.action_id` so a replay cannot duplicate a thread or turn. `services/kadan/AGENT.md` directs the agent to resolve ambiguous projects with the user and save standing preferences to core memory.
- When an agent-launched thread needs input or reaches a terminal state, `emit_work_wakeup` posts an idempotent `kind="work"` event run to Tsuchi at `POST /api/agents/{key}/resources/{conversation_id}/event-runs`. For Group Chat, it includes the room and originating participant so the follow-up stays in that room. `AgentRuns.context()` exposes the update as `work_thread_event`.
- The external `t3_code` MCP preset (`mcp_presets.py`) and `T3ThreadEvents` watcher (`t3_events.py`) remain intact under **Plugins** so both integrations coexist cleanly.
