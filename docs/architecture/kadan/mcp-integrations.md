# Remote MCP integrations and T3 Code

The [plugin expectations](../../user-expectations/kadan/plugins.md) describe the user experience. Kadan connects to remote MCP servers over Streamable HTTP so the conversation agent can delegate coding work to T3 Code (and call any other remote MCP service) without embedding coding harnesses in Kadan.

## Data ownership (`tsuchi`)

Tsuchi stores all plugin configuration, built-in toggle state, and durable wake/job state in global SQLite tables (Kadan is single-agent, so connections are not scoped per agent):

- `builtin_plugins`: persisted toggle and config state (`slug`, `enabled`, `config`, `version`) for built-in Hikari/local plugins (starting with `images`, defaulting to `enabled=False`).
- `plugin_jobs`: durable async job queue (`id`, `plugin_slug`, `job_kind`, `label`, `agent_key`, `run_id`, `conversation_id`, `request_id`, `status`, `upload_status`, `owner_id`, `lease_expires_at`, `asset_id`, `result_metadata`, `delivered_message_id`, `hide_tools_on_wake`, `silent_on_cancel`, `event_run_id`, `version`) backing built-in Hikari generation plugins (such as `images` and future 3D asset generation). Terminal updates atomically enqueue an idempotent `RunEvent(kind="plugin")` event run in the same SQLite transaction. Legacy `image_jobs` rows remain readable and recoverable across upgrades.
- `mcp_servers`: server identity (`id`, `slug`, `name`, `preset`), `url`, optional `app_url`, `auth_type` (`oauth` | `bearer` | `none`), `auth_state` JSON (OAuth client credentials, tokens, expiry, metadata, or bearer token), `enabled`, `status` (`disconnected` | `authorizing` | `connected` | `error`), `status_error`, `pinned_tools` JSON array, cached `tools` metadata JSON array, `tools_synced_at`, `supports_events`, cached SEP-3415 `events` metadata JSON array, and optimistic-locking `version`.
- `mcp_oauth_states`: short-lived single-use OAuth PKCE state rows (`state`, `server_id`, `code_verifier`, `redirect_uri`, `expires_at`, `consumed_at`), atomically consumed via `POST /api/mcp-oauth-states/{state}/consume`.
- `mcp_event_subscriptions`: client-side SEP-3415 webhook subscriptions (`id`, `server_id`, `event_name`, `remote_subscription_id`, `callback_url`, `signing_secret` redacted from all browser projections, `filters`, `status`, `expires_at`, `refresh_before`, `last_cursor`, `last_error`, `version`).
- `plugin_watches`: durable remote plugin watches (`id`, `server_id`, `plugin_slug`, `mode` (`webhook` | `poll`), `event_name`, `subscription_id`, `external_ref`, `poll_tool`, `poll_args`, `origin_agent_key`, `origin_conversation_id`, `origin_run_id`, `status` (`watching` | `delivered` | `dropped`), `last_event_id`, `cursor`, `metadata`, `version`) correlating incoming push webhooks or poll responses to originating conversations or routine runs.
- `t3_thread_watches`: durable watch rows (`id`, `server_id`, `thread_id`, `run_id`, `environment_id`, `thread_link`, `thread_title`, `origin_agent_key`, `origin_conversation_id`, `origin_run_id`, `status` (`watching` | `delivered` | `dropped`), `last_pending_request_id`, `version`) so background T3 Code threads survive runner restarts.

Tsuchi's `RunEvent.kind` and `RoutineRunEventKind` accept `"plugin"` (alongside `"t3"`, `"work"`, `"group_chat"`, and legacy `"codex"`/`"image"`).

## Built-in plugins & `PluginJobs` (`kadan/api/builtin_plugins.py`, `kadan/runner/plugin_jobs.py`)

Built-in plugins are declared in `BUILTIN_PLUGINS` (starting with `IMAGES_PLUGIN_SPEC`, `default_enabled=False`) and managed through `GET /api/mcp/builtin` and `PUT /api/mcp/builtin/{slug}` (surfacing live Hikari model readiness alongside persisted `enabled` state).

- **Tool gating:** `BUILTIN_PLUGIN_TOOLS` holds each built-in plugin's tools (for `"images"`, `generate_image` and `read_task_status`). `AgentRuns.bound_tools` and `RoutineRuns.bound_tools` bind a built-in plugin's tools only when its slug is enabled.
- **Declarative wake policy:** Submitting a built-in async job records `hide_tools_on_wake` and `silent_on_cancel` on the `plugin_jobs` row. On wake, `AgentRuns` hides listed tools (preventing automatic re-submission loops), settles user-cancelled jobs silently without invoking the LLM, and injects `RunObservation(name="plugin_event", data=...)`. `send_message` accepts `plugin_job_id` (with transparent fallback when a plugin image wake passes `image_job_id`) so Tsuchi attaches the confirmed `asset_id` to `message.attachment_ids` atomically.
- **Pluggable Hikari handlers:** `PluginJobs` runs one lease-protected durable queue with `PluginJobHandler` adapters per `job_kind` (`ImagePluginJobHandler` for `"image"`, ready for future `"3d_asset"` handlers). It reuses the same VRAM preemption (`has_active_image_jobs` checks both `plugin_jobs` and legacy `image_jobs`), Hikari cancel fencing, and cross-platform upload-lock recovery (`upload/resolve`) as `ImageJobs`.

## Remote MCP push wakes (SEP-3415) & `PluginEvents` (`kadan/api/mcp_client.py`, `kadan/runner/plugin_events.py`)

During `refresh_tools`, `McpClient` inspects `initialize` `capabilities.events` and calls `events/list` when supported. Users can toggle push wake subscriptions via `POST /api/mcp/servers/{server_id}/events/subscribe` and `DELETE /api/mcp/servers/{server_id}/events/{subscription_id}`:

- Kadan persists a pending subscription with a random `whsec_...` secret before sending `events/subscribe`, so the remote server's SEP-3415 `{"type": "verification", "challenge": ...}` probe to `POST /api/mcp/events/{subscription_id}` validates immediately.
- `POST /api/mcp/events/{subscription_id}` is exempted from owner cookies (and allowed on Tailscale Funnel for `POST` with a strict UUID segment), rate-limited, body-capped at 128 KiB, and authenticated strictly via Standard Webhooks HMAC-SHA256 (`verify_standard_webhook` with a ±300s timestamp window).
- When `execute_mcp_tool` receives a pending async response (or `kadan_watch` hint) from a non-T3 server with active subscriptions or a `poll_tool`, it registers a `plugin_watch` row. Incoming webhooks or `PluginEvents` poll cycles queue idempotent `RunEvent(kind="plugin")` (or `RoutineRunEvent(kind="plugin")`) wakes and renew expiring subscriptions before `refresh_before`.

## Protocol and OAuth 2.1 client (`kadan/api/mcp_client.py`)

`McpClient` speaks MCP Streamable HTTP (`POST` JSON-RPC 2.0 accepting both `application/json` and `text/event-stream` responses, managing `Mcp-Session-Id` headers across `initialize`, `notifications/initialized`, `tools/list`, and `tools/call`).

- **OAuth 2.1 with PKCE and DCR:** On `connect`, `McpClient` probes the MCP endpoint. If it returns `401`, Kadan discovers authorization metadata via RFC 9728 (`WWW-Authenticate` `resource_metadata` or `/.well-known/oauth-protected-resource`) and RFC 8414 (`/.well-known/oauth-authorization-server`), performs RFC 7591 Dynamic Client Registration when no `client_id` is saved (or when the callback redirect URI changed), persists a PKCE state in Tsuchi, and returns an `authorize_url` for the browser. When Kadan is accessed over plain HTTP on a non-loopback LAN address and a strict OAuth 2.1 server rejects the LAN `redirect_uri` with HTTP `400`, `McpClient` retries registration with `http://localhost:<port>/api/mcp/oauth/callback` and sets `manual_callback: true` so same-machine browsers still complete automatically while remote LAN browsers can finish by pasting the redirected URL into `POST /api/mcp/oauth/complete`.
- **Callback and token refresh:** `GET /api/mcp/oauth/callback` (and `POST /api/mcp/oauth/complete` for pasted callback URLs) consumes the single-use PKCE state, exchanges the authorization code for tokens, immediately runs `tools/list`, saves the server as `connected`, and returns a minimal HTML page that notifies the opener window via `postMessage`. On subsequent `401` responses, `McpClient` refreshes tokens automatically when a `refresh_token` is present; otherwise it marks the server `disconnected` with a reconnect error.
- **Credential redaction:** `kadan/api/routes/mcp.py` projects every browser response through `McpServerPublic`, omitting tokens, refresh tokens, and OAuth client secrets.

## Tool binding, gateway, and replay safety (`kadan/runner/mcp_runtime.py`)

To avoid bloating model context windows with dozens of remote schemas, Kadan splits MCP tools into two tiers:

- **Pinned tools:** Directly bound to the conversation agent as `mcp__<slug>__<tool_name>` with their cached JSON Schema (`input_schema`). For the `t3_code` preset (`kadan/api/mcp_presets.py`), 8 core tools are pinned by default (`t3_project_list`, `t3_thread_list`, `t3_thread_read`, `t3_thread_launch`, `t3_thread_send`, `t3_thread_interrupt`, `t3_pending_request`, `orchestrator_capabilities`), with optional UI toggles for PR, CI, Issue, and Preview/Device groups.
- **On-demand gateway:** Whenever at least one enabled, connected MCP server exists, the runner also binds two small tools (`mcp_search_tools` and `mcp_call_tool`) so the agent can discover and invoke any unpinned remote tool without pre-binding its schema.

Execution rules in `mcp_runtime.py` and `agent_runs.py`:

- **Validation:** Dynamic MCP tool arguments are validated against the tool's cached JSON Schema before persisting or executing, using the same two-correction diagnostic path as static tools.
- **Idempotency & replay safety:** Read-only MCP tools (`annotations.readOnlyHint` or `idempotentHint`, plus known read-only T3 tools) and tools declaring `clientRequestId` in their schema replay safely after a runner restart. For any tool accepting `clientRequestId`, `execute_mcp_tool` deterministically injects the saved Kadan `action_id` when omitted. Non-idempotent state-changing calls without `clientRequestId` are never replayed after a crash; recovery returns an uncertainty notice.
- **Result bounding:** Tool outputs are truncated to 24 KB before entering the agent transcript, and remote errors return structured tool results rather than failing the run.

## Background T3 Code watcher (`kadan/runner/t3_events.py`)

When `execute_mcp_tool` receives a successful result from `t3_thread_launch` or `t3_thread_send` on a `t3_code` server, it extracts `threadId`, optional `runId` / `environmentId` / `link` / `title`, and upserts a `watching` row in Tsuchi's `t3_thread_watches`.

`T3ThreadEvents` runs inside `kadan-runner` on a 5-second poll loop:

1. Lists active `watching` rows from Tsuchi and resolves their `mcp_servers`. Watches for deleted servers are marked `dropped`.
2. Checks `t3_pending_request(action="list")` first. If a pending user question exists, it reads the question once (deduplicated via `last_pending_request_id`), queues an idempotent Tsuchi event run (`kind: "t3"`, `event_id = uuid5(watch.id, f"t3-q-{req_id}")`, `event_type: "pending_question"`), keeps the watch `watching`, and skips terminal status checks while the question remains open.
3. Calls `t3_thread_read(view="messages", limit=5, maxCharsPerItem=12000)`. When the target run or thread enters a terminal status (`completed`, `failed`, `interrupted`, `cancelled`, `rolled_back`, `idle`), it queues an idempotent event run (`event_id = uuid5(watch.id, "t3-done")`, `event_type: "thread_settled"`) with the latest assistant reply and thread link, then marks the watch `delivered`.
4. A 404 or trashed-conversation 409 from Tsuchi drops the watch without retrying; transient errors remain `watching` for the next poll.
