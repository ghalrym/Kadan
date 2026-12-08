# Regular Chat (Chats)

See [Chats user expectations](../../user-expectations/kadan/regular-chat.md) for product behavior, [Tsuchi Regular Chat storage](../tsuchi/regular-chat.md) for SQLite tables, FTS5 search, idempotency, and backup/export internals, and [Memory tools and 3-tier cognitive memory architecture](memories.md) for the Cognitive Memory v2 tiers and reconciliation pipeline.

**Regular Chat** provides unlimited, topic-scoped neutral chat threads (`conversation_scope="regular_chat"`, `persona_mode="neutral"`) under each agent namespace while preserving strict isolation from the agent's primary persistent conversation, rolling compaction state, and companion persona—and sharing Cognitive Memory v2 recall and background learning across both modes.

## Service boundaries and ownership

| Layer | Files | Responsibilities |
| --- | --- | --- |
| Tsuchi | `services/tsuchi/tsuchi/repository.py`, `models.py`, `routes.py` | Isolated SQLite tables (`regular_chat_threads`, `regular_chat_messages`, `regular_chat_search` FTS5), `external_source`/`external_id` and UUID idempotency, cursor/offset pagination, optimistic version checks, monotonic in-place `memory_cursor` updates, asset trash protection, agent deletion cleanup, and export/backup inclusion. |
| Kadan API | `services/kadan/kadan/api/routes/agents/chats.py`, `regular_chat_broker.py`, `regular_chat_client.py`, `pydantic_models/regular_chat.py` | Owner-authenticated `/api/agents/{key}/chats*` CRUD, attachment hydration, bulk historical message import, in-memory neutral turn queue & SSE broker (`RegularChatTurnBroker`), and runner turn claim/event/completion handoff routes. |
| Kadan Runner | `services/kadan/kadan/runner/regular_chat.py`, `memory_queue.py`, `memory_dreamer.py`, `service.py` | Long-poll neutral turn execution (`RegularChatRunner`), persona-free prompt assembly with Memory v2 recall, Hikari streaming & cancellation polling, first-turn automatic titling, reusable Memory v2 learning bridge (`learn_from_regular_chat_thread()`), and Dreamer idle coordination. |
| Frontend | `services/frontend/src/kadan/Sidebar.tsx`, `RegularChatView.tsx`, `regularChat.ts`, `App.tsx` | `Agents \| Chats \| Tasks \| Routines` sidebar switcher, debounced FTS search & cursor pagination, neutral `RegularChatView` (no pet stage or persona chrome), SSE streaming with `Last-Event-ID` resume and detail fallback, inline rename, confirmation delete, and scoped attachment uploads (`regular.{threadId}`). |

## Isolation invariants

Regular Chat is deliberately isolated from the agent's primary persistent chat (`ResourceKind.CONVERSATION`):

- **Storage isolation:** Threads and messages live in dedicated Tsuchi tables (`regular_chat_threads`, `regular_chat_messages`, `regular_chat_search`) rather than `resources` or `agent_runs`. Creating, renaming, importing, or deleting Regular Chat threads never touches the primary conversation resource, `compacted_summary`, `compacted_through_message_id`, or primary `memory_extracted_through_message_id`.
- **Prompt and persona isolation:** `build_regular_chat_prompt()` never loads or injects the agent's persona, companion name, `AGENT.md`, pet mood, conversation tools, or primary chat transcript.
- **Inference prefix-cache isolation:** Each Regular Chat thread uses its own Hikari prefix-cache key (`kadan:regular-chat:{agent_key}:{thread_id}`, `reuse_prefix=True`) so utility threads never evict or collide with the primary chat's KV prefix.
- **Memory persona gate disabled:** `MemoryQueue.distill_regular_chat_slice()` calls `build_decision_questions(include_persona_gate=False)` so Regular Chat can write durable facts, preferences, projects, rules, and dated episodes into Cognitive Memory v2 without ever invoking persona updates.

## HTTP API contract (`routes/agents/chats.py`)

All routes require owner authentication (`require_owner_auth`) and use strict Pydantic models (`extra="forbid"`). When served through the combined API, Kadan is mounted under `/kadan` (so `/api/agents/{key}/chats` is reachable at `/kadan/api/agents/{key}/chats`).

### Thread management, messages, and imports

| Route | Behavior |
| --- | --- |
| `GET /api/agents/{key}/chats` | Lists threads ordered by `updated_at DESC, id DESC`. Supports `q` (FTS5 over title and messages, max 500 chars), `external_source`, `external_id`, `limit` (`1..200`, default `50`), and mutually exclusive `offset` (`0..1_000_000`) or opaque keyset `cursor` (`422 invalid_query` if both are supplied). |
| `POST /api/agents/{key}/chats` | Creates a thread (default title `"New chat"`). Idempotent on `(agent_key, external_source, external_id)` or `id`: returns `201` on creation, `200` on matching replay, `409 idempotency_conflict` on mismatch. `external_source` and `external_id` must be provided together. |
| `GET /api/agents/{key}/chats/{thread_id}`<br>`GET /api/agents/{key}/chats/{thread_id}/messages` | Returns `RegularChatThreadDetail`: thread metadata, hydrated `RegularChatMessageView` items (resolving `RegularChatAttachment` metadata and `/api/...` content URLs in bounded concurrency), pagination cursors (`after_seq`, `before_seq`, or `offset`, `limit` `1..500`, default `100`), `latest_seq`, and current `active_turn` if any. |
| `PATCH` / `PUT /api/agents/{key}/chats/{thread_id}` | Renames the thread (`title`, optional `expected_version`, optional `preserve_updated_at`). Returns `409 version_conflict` on version mismatch. |
| `DELETE /api/agents/{key}/chats/{thread_id}` | Permanently deletes the thread and all its messages (`204`, optional `expected_version` query param) and cancels any active turn in the broker (`cancel_thread`). |
| `POST /api/agents/{key}/chats/{thread_id}/messages` | Appends a `user` message (requires non-blank `content` or non-empty `attachment_ids`) and, when `trigger_reply=true` (default), enqueues a neutral turn. Returns `201` on create, `200` on idempotent replay, or `409 turn_in_progress` if another turn is active on the thread. |
| `POST /api/agents/{key}/chats/{thread_id}/messages/stream` | Appends the user message, forces `trigger_reply=true`, and streams the turn immediately as `text/event-stream`. |
| `GET /api/agents/{key}/chats/{thread_id}/events` | Subscribes to `text/event-stream` for `turn_id` (or the thread's latest turn), replaying events strictly after `after_event_id` or the `Last-Event-ID` header. Returns `404 turn_not_found` if no stream exists for an existing thread. |
| `POST /api/agents/{key}/chats/{thread_id}/messages/import`<br>`POST /api/agents/{key}/chats/{thread_id}/messages/batch` | Idempotent chronological bulk upsert of `1..500` historical messages (e.g. ChatGPT Import) without triggering assistant turns. Returns `201` when `created_count > 0`, `200` when all items already existed. |
| `PUT /api/agents/{key}/chats/{thread_id}/memory-cursor` | Advances `memory_cursor` and `memory_cursor_seq` monotonically in place without bumping thread `version` or `updated_at`. |

### Neutral runner handoff routes

| Route | Behavior |
| --- | --- |
| `POST /api/regular-chat/turns/claim` | Long-polls up to `wait_seconds` (`0..25`, default `0`) for the oldest queued neutral turn matching `agent_keys` (empty list claims any agent). Returns `200` with `RegularChatTurn` or `204 No Content` on timeout. |
| `GET /api/agents/{key}/chats/{thread_id}/turns/{turn_id}` | Reads current turn status (polled by the runner to detect mid-flight cancellation). |
| `POST /api/agents/{key}/chats/{thread_id}/turns/{turn_id}/events` | Publishes incremental `delta`, `sources`, or `title_updated` events (`apply_title=true` conditionally renames the thread if still `"New chat"`). Rejects terminal turns with `409 turn_not_active`. |
| `POST /api/agents/{key}/chats/{thread_id}/turns/{turn_id}/complete` | Persists the assistant message deterministically (`message_id` or `uuid5(turn.id, "regular-chat-assistant")`) unless `already_persisted_message_id` is supplied, optionally applies `title` if the thread still has the default title, hydrates attachments, and emits `turn_completed`. |
| `POST /api/agents/{key}/chats/{thread_id}/turns/{turn_id}/fail` | Marks the turn `failed` with plain-language `error` and `code`, broadcasting `turn_failed`. |
| `POST /api/agents/{key}/chats/{thread_id}/turns/{turn_id}/cancel` | Marks the turn `cancelled`, cancels any in-process handler task, and broadcasts `turn_cancelled` (idempotent on already-terminal turns). |

## In-memory turn broker and SSE streaming (`regular_chat_broker.py`)

`RegularChatTurnBroker` coordinates interactive turns between API requests and the runner process:

- **Idempotency and concurrency:** Enqueue keys each turn by `turn.id = user_message.id`. Re-submitting the same `user_message.id` returns the existing turn; submitting a different message while a `queued` or `running` turn exists for `(agent_key, thread_id)` raises `409 turn_in_progress`.
- **Ordered event log and replay:** Each `_TurnRecord` appends monotonically numbered `RegularChatStreamEvent` frames (`id: <seq>\nevent: <kind>\ndata: <json>\n\n`) across eight event kinds: `message_saved`, `turn_started`, `delta`, `sources`, `title_updated`, `turn_completed`, `turn_failed`, and `turn_cancelled`. Subscribers resume from `after_event_id` or `Last-Event-ID` and receive `: keepalive` comments every `15 s` (`DEFAULT_SSE_KEEPALIVE_SECONDS`) with `Cache-Control: no-cache, no-store` and `X-Accel-Buffering: no`.
- **Bounded memory & shutdown:** Up to `MAX_RETAINED_TERMINAL_TURNS` (`256`) finished turns without active waiters are kept for late SSE reconnects before oldest-first eviction. `close()` cancels in-flight turns on API shutdown.
- **Pluggable execution:** The broker supports both external runner claims (`/api/regular-chat/turns/claim`) and an optional in-process handler hook (`set_turn_handler()`).

## Neutral runner execution, prompt assembly, and auto-titling (`runner/regular_chat.py`)

`RegularChatRunner` runs inside `RunnerServices` (`services/kadan/kadan/runner/service.py`) alongside live agent runs:

1. **Claiming and preemption:** Long-polls `/api/regular-chat/turns/claim` (`CLAIM_WAIT_SECONDS = 5.0`) filtered to the runner's assigned `agent_keys`, running up to `MAX_CONCURRENT_REGULAR_CHAT_TURNS` (`4`) turns concurrently. Before starting inference, `_preempt_background_work()` immediately calls `preempt()` on `memory_queue`, `memory_dreamer`, `heartbeat`, and `chatgpt_importer` so interactive turns take GPU priority.
2. **Neutral prompt assembly (`build_regular_chat_prompt()`):**
   - Starts with `REGULAR_CHAT_SYSTEM_PROMPT` (neutral, clear, direct Markdown assistant).
   - Loads Tier 1 Working Profile + Tier 2 Episodic Timeline via `build_core_memories_snapshot(..., include_observations=True)` within `CORE_MEMORIES_MAX_CHARS + OBSERVATIONS_MAX_CHARS` (degrading cleanly if memory recall fails).
   - Loads Tier 3 hybrid archival memories via `recall_archival_memories()` using the triggering user message and up to 2 preceding turns (`recent_context`, capped at 1,200 chars), excluding IDs already present in the working profile, and formats them under `RECALLED_MEMORIES_HEADER` within `RECALL_MAX_CHARS`.
   - Packs the newest messages up to `trigger_message_id` (capped at `MAX_HISTORY_MESSAGES = 96`) into the remaining model context character budget (`context_characters(context_limit)`). Raises `422 context_limit_exceeded` if the triggering message itself cannot fit.
   - Resolves up to `MAX_CHAT_IMAGES_PER_CONTEXT` (`8`) recent user image attachments (up to `MAX_CHAT_IMAGES_PER_MESSAGE = 16` per message) into multimodal message content.
3. **Streaming and cancellation:** Calls `AgentInference.complete_text()` with `priority="interactive"`, `conversation_key="kadan:regular-chat:{agent_key}:{thread_id}"`, `reuse_prefix=True`, and model-appropriate sampling parameters (Inkling 2 Mini vs Qwen 4). Concurrently runs `_watch_turn_cancellation()` polling `GET .../turns/{turn_id}` every `CANCEL_POLL_SECONDS` (`1.0 s`) so cancelling or deleting the thread aborts prefill/reasoning promptly.
4. **Automatic first-turn titling:** When `POST .../messages` or `.../messages/stream` sees `auto_title=true`, `thread.title == "New chat"`, and `thread.message_count <= 2`, the turn is flagged `auto_title=true`. After the reply completes, `generate_thread_title()` requests a 3–6 word plain-language title (max `MAX_AUTO_TITLE_CHARS = 60`, `reuse_prefix=False`, `reasoning_effort="low"`, falling back to `suggest_fallback_title()` on error). `auto_title_if_default()` applies the rename with `expected_version` optimistic locking (up to 3 retries) and `preserve_updated_at=True`, aborting silently if the user already renamed the thread away from `"New chat"`.

## Cognitive Memory v2 learning bridge and Dreamer coordination

Regular Chat feeds durable user knowledge back into the agent's shared Memory v2 store without duplicating extraction logic:

- **Reusable learning entry point:** `learn_from_regular_chat_thread()` (`services/kadan/kadan/runner/regular_chat.py`) serves both live interactive turns and historical imports (such as ChatGPT Import). It reads pages strictly past `thread.memory_cursor_seq` (`after_seq=cursor_seq`, limit `100`), groups turns with `select_turn_slice()`, distills each slice via `MemoryQueue.distill_regular_chat_slice()`, and advances `memory_cursor` monotonically via `PUT /api/agents/{key}/chats/{thread_id}/memory-cursor` (retrying `409` conflicts up to `CURSOR_UPDATE_RETRIES = 3`, succeeding immediately if another worker already advanced the cursor past `target_seq`).
- **Post-turn scheduling & idle sweep:** Upon turn completion, `RegularChatRunner._trigger_post_turn_memory_learning()` notifies `MemoryQueue.schedule_regular_chat_thread(agent_key, thread_id)`. During idle sweeps, `MemoryQueue._poll_regular_chat_agent()` processes scheduled threads and recent threads with `message_count > memory_cursor_seq` once `MEMORY_QUEUE_IDLE_DELAY` has elapsed since `last_message_at` (or `updated_at`), one slice at a time (`max_slices=1`, `respect_active_runs=True`), with per-thread exponential failure backoff and immediate preemption when active chat or image jobs start.
- **Persona-free distillation:** `MemoryQueue.distill_regular_chat_slice()` evaluates `build_decision_questions(include_persona_gate=False)` (`should_save_memory` and `should_record_episode`, plus the dense-slice safeguard), extracts candidates and optional dated episodes, runs Retrieve-Then-Reconcile (`_reconcile_and_apply`, `_record_episode`) attributing `conversation_id=thread_id`, and halves the slice automatically on extraction errors (down to 2 messages) before retrying.
- **Dreamer awareness:** `MemoryDreamer` adds `regular_chat_runner.active_agent_keys()` to `_active_agent_keys()` and includes the newest Regular Chat `last_message_at` when checking whether an agent has been quiet for its idle delay.

## Frontend architecture (`Sidebar.tsx`, `RegularChatView.tsx`, `regularChat.ts`)

- **Sidebar switcher:** `SidebarMode` is `"agents" | "chats" | "threads" | "routines"` (defaulting to `"threads"` / **Tasks**). Selecting **Chats** loads the active agent's threads (`REGULAR_CHAT_PAGE_SIZE = 30`) with debounced server-side FTS search (`?q=`), keyset **Show more chats** pagination (`next_cursor`), newest-first sorting by `last_message_at ?? updated_at`, imported source badges (`formatThreadSourceLabel()`), inline rename, and `ConfirmDialog` delete.
- **Neutral chat view:** `RegularChatView.tsx` renders a clean header (title, optional `Imported from …` pill, `+`, rename, and `…` menu), starter prompts when empty, 30-minute timestamp dividers, **Show earlier messages** (`before_seq`, `REGULAR_CHAT_MESSAGE_PAGE_SIZE = 100`), **Jump to latest**, Markdown replies with optional source links, inline image previews / download links, and the shared `ChatComposer` with scoped `ChatAttachments` (`regular.{threadId}`), voice input, stop button, and neutral readiness banner (`regularChatReadinessStatus()`).
- **Resilient streaming:** Sending posts to `POST .../messages/stream` with a client-generated `message_id` and `expected_version`. If the SSE stream drops after `message_saved` without a terminal event, the client reconnects to `GET .../events?turn_id=...&after_event_id=...` (with `Last-Event-ID`) and falls back to refreshing `GET .../chats/{thread_id}` if the turn already finished. Opening a thread with a live `active_turn` automatically attaches to its SSE stream.

## Backup and restore parity

Regular Chat threads and messages live inside Tsuchi SQLite (`regular_chat_threads`, `regular_chat_messages`, and the `regular_chat_search` FTS5 index), are serialized in `AgentExport` ZIP archives (`regular_chat_threads` and `regular_chat_messages`), and are preserved and restored automatically with full Tsuchi store backups (with `_backfill_regular_chat_search()` repairing FTS5 rows on startup if needed). See [Tsuchi Regular Chat storage](../tsuchi/regular-chat.md) and [Export and backup](../tsuchi/backup.md).
