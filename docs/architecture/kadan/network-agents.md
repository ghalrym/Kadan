# Network Kadan Agents architecture

See [Kadan agents across your computers](../../user-expectations/kadan/network-agents.md) for the user-visible behavior.

## Identity and ownership boundaries

Each computer runs at most one local Kadan agent. Locally on disk, every computer keeps its existing single-agent Tsuchi namespace (`key="kadan"`) unchanged. Across the network (server registry, Group Chat, offline queues, live relay, and UI), every Kadan agent is identified solely by its computer's persistent `machine_id` (UUID).

- **Machine-local only:** Downloaded AI models and Hikari settings, Space pages/slides/files, Routines and routine schedules, MCP Plugins, Sleep & Dreaming datasets and LoRA adapters, Memories, Personality, Trash, and Backups stay purely on the agent's own computer.
- **Server-hosted hub:** Computer and network agent registry (`network_agents`), cached pet sprites (`network_agent_pets`), lightweight arrival-order 1-on-1 chat mirror (`network_agent_chat_messages`), durable offline outbound user message queue (`network_agent_queued_messages`), and the shared Group Chat room (`group_chat_participants` with `machine_id`).

## Tsuchi durable storage (`services/tsuchi/`)

Four SQLite tables coordinate network agents on the server:

- `network_agents`: keyed by `machine_id`, storing `computer_name`, `role` (`host` | `remote`), `agent_enabled`, `display_name`, `online`, `last_seen_at` (35-second staleness window for remote machines, mirroring `work_machines`), `model_readiness`, `pet_id`/`pet_name`/`pet_hash`, `last_agent_seq`, `group_chat_participant_id`, and optimistic `version`.
- `network_agent_pets`: keyed by `machine_id`, caching the active pet manifest JSON and sprite PNG bytes so avatars render in the sidebar and Group Chat even when a remote computer is offline.
- `network_agent_chat_messages`: keyed by `(machine_id, message_id)` with unique `(machine_id, agent_seq)`. Stores synced 1-on-1 messages in strictly monotonic arrival order assigned by the owning agent; conflicting sequence reuse by a different `message_id` fails with `409`.
- `network_agent_queued_messages`: keyed by `id` with `UNIQUE(machine_id, client_request_id)`. Stores pending outbound user messages (`sent_at`, `content`, `attachments`, `status: queued | delivered | failed | cancelled`). Syncing a message with a matching `client_request_id` atomically marks its queued row `delivered`.

Upserting a `network_agents` row atomically reconciles that `machine_id`'s `kadan_agent` participant in the default Group Chat room: a `host` machine claims any legacy `machine_id IS NULL` `kadan` participant, colliding display names derive unique handles including the computer name, and toggling `agent_enabled = false` sets `enabled = false` without erasing history.

## Outbound Agent Link & live relay (`services/kadan/kadan/api/`)

Connected computers never require open inbound ports:

- **`NetworkAgentBroker` (`network_agent_broker.py`):** In-memory rendezvous broker modeled on `WorkCommandBroker`. Supports lost-wakeup-free listener registration (`register_listener` clears the wake event before inspecting pending work), live HTTP relay dispatch (`dispatch_relay` / `complete_relay`), instant wake notifications (`notify`), and clean disconnect failure (`409 computer_offline`).
- **Relay allowlist:** `validate_relay_path` restricts relayed paths strictly to `/kadan/api/agents`, `/kadan/api/mcp`, `/kadan/api/status`, `/kadan/api/runners`, `/kadan/api/transcriptions`, and `/hikari/*` endpoints, rejecting traversal (`..`) and desktop control paths (`/__kadan_desktop__/*`).
- **Authentication:** Browser/app routes under `/api/network/agents/*` require owner authentication (`require_owner_auth`). Outbound Agent Link routes under `/api/network/agents/{machine_id}/link/*` require `require_work_access(request, machine_id=machine_id)`, binding each connected computer's persistent device token (`Authorization: Bearer kdn_own_...`) strictly to its own `machine_id`.
- **Multi-Kadan Group Chat routing (`group_chat_client.py`):** `ensure_kadan_participant` respects a disabled host network agent (`agent_enabled = false`), `list_public_participants` hides disabled `kadan_agent` participants and annotates `computer_name`/`online`, and `maybe_wake_kadan_agents` wakes remote `machine_id` participants via `network_agent_broker.notify(machine_id)` instead of queuing a run on the host's local runner.

## Runner network bridge (`services/kadan/kadan/runner/network_bridge.py`)

`NetworkAgentBridge` runs inside `kadan-runner` whenever `KADAN_MACHINE_ID` is configured:

- **Heartbeat & pet sync:** Periodically sends local agent display name, Hikari model readiness, and cached pet sprite uploads (only when `pet_hash` changes). On shutdown, posts `/link/offline`.
- **Arrival-order 1-on-1 sync & queue drain:** Pushes local persistent conversation messages at their 1-based monotonic arrival index (`agent_seq`). Pending server `queued_messages` are appended to the end of the local conversation under deterministic `uuid5(conversation_id, f"network-queue:{client_request_id}")` with `POST /api/agents/kadan/resources/{id}/runs` (strict arrival order, never back-inserting earlier timestamps), triggering normal local inference on this machine's downloaded model and syncing back to mark the queue row `delivered`.
- **Remote Group Chat turns:** When `/link/poll` signals `group_chat_wakeup`, the bridge queues an idempotent local `group_chat` event-run tagged with `{"source": "remote_server", "participant_id": ..., "trigger_seq": ...}`. `AgentRuns` and `RunConversation` hydrate unread Group Chat messages, advance cursors, and post replies via the bridge so the turn runs locally on this computer's own model, memories, Space, and MCP Plugins.
- **Local relay dispatch:** Incoming `relay_requests` from `/link/poll` are forwarded to `KADAN_LOCAL_API_URL` (`127.0.0.1:<port>`) with `X-Kadan-Local-Token`, returning status, safe headers, and body to the waiting remote caller.

## Desktop supervision and direct local routing (`apps/kadan/src-tauri/`)

See [Desktop application: Kadan](../desktop-apps.md#local-kadan-agent-on-this-computer) for `local_agent_enabled` persistence, loopback local agent supervision in Connect mode, and direct `/__kadan_local__/*` / `X-Kadan-Target-Machine` routing.
