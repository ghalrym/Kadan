# Regular Chat storage

Tsuchi owns durable persistence for [Chats (Regular Chat)](../../user-expectations/kadan/regular-chat.md): isolated multi-thread metadata, ordered messages, SQLite FTS5 full-text search, import idempotency, monotonic memory cursors, and export/backup inclusion. See [Kadan Regular Chat architecture](../kadan/regular-chat.md) for the turn broker, SSE streaming, neutral prompt assembly, and Cognitive Memory v2 learning bridge.

## SQLite schema

Regular Chat records are scoped to an agent namespace (`agents.key`) in three dedicated SQLite structures in `services/tsuchi/tsuchi/repository.py`, kept completely separate from `resources` (`ResourceKind.CONVERSATION`) and `agent_runs`:

- **`regular_chat_threads`:**
  - Columns: `id` (UUID primary key), `agent_key` (`REFERENCES agents(key)`), `title`, `external_source`, `external_id`, `memory_cursor` (nullable message UUID), `message_count` (`DEFAULT 0`), `last_message_at`, `created_at`, `updated_at`, `data` (canonical `RegularChatThread` JSON including `conversation_scope="regular_chat"`, `memory_cursor_seq`, and `version`).
  - Constraints & indexes: `UNIQUE(agent_key, external_source, external_id)`, `regular_chat_threads_agent_activity(agent_key, updated_at DESC, id DESC)`, and `regular_chat_threads_external(agent_key, external_source, external_id)`.
- **`regular_chat_messages`:**
  - Columns: `id` (UUID primary key), `thread_id` (`REFERENCES regular_chat_threads(id) ON DELETE CASCADE`), `agent_key` (`REFERENCES agents(key)`), `seq` (`>= 1`), `role` (`CHECK(role IN ('user', 'assistant'))`), `content`, `external_id`, `created_at`, `data` (canonical `RegularChatMessage` JSON including deduplicated `attachment_ids` and `sources`).
  - Constraints & indexes: `UNIQUE(thread_id, seq)`, `UNIQUE(thread_id, external_id)`, `regular_chat_messages_thread_seq(thread_id, seq)`, `regular_chat_messages_thread_created(thread_id, created_at, seq)`, and `regular_chat_messages_agent(agent_key, thread_id)`.
- **`regular_chat_search` (FTS5):**
  - Virtual table `USING fts5(thread_id UNINDEXED, agent_key UNINDEXED, title, content, tokenize='unicode61')`.
  - Synchronized via `_sync_regular_chat_search()` whenever a thread is created, renamed, deleted, or appended to (once at the end of a batch append rather than per message).
  - On database startup, `_backfill_regular_chat_search()` removes orphaned FTS rows and indexes any thread missing from `regular_chat_search`.

## Idempotency, concurrency, and pagination

- **Thread idempotency (`create_regular_chat_thread`):**
  - `external_source` and `external_id` must be supplied together (both `None` or both non-blank).
  - Matching `(agent_key, external_source, external_id)` returns the existing thread with `created=False` (`200 OK`); supplying a conflicting `id` raises `409 idempotency_conflict`.
  - Matching an existing `id` returns `created=False` (`200 OK`) if `agent_key`, `external_source`, `external_id`, `title`, and optional `created_at` match; otherwise raises `409 idempotency_conflict`.
- **Message idempotency (`_append_regular_chat_message_tx`):**
  - Matching `(thread_id, external_id)` or `id` returns the existing message with `created=False` (`200 OK`) when `role`, `content`, `attachment_ids`, `sources`, and optional `created_at` match; any payload or ID mismatch raises `409 idempotency_conflict`.
  - Attached `attachment_ids` are verified against active (non-trashed) assets in the same `agent_key` namespace before insertion.
  - Batch appends (`append_regular_chat_messages_batch`) process `1..500` messages inside one SQLite write transaction, applying optional `expected_version` once before the first new write and updating `regular_chat_search` once after the loop.
- **Optimistic concurrency:** `rename_regular_chat_thread()`, `delete_regular_chat_thread()`, `append_regular_chat_message()`, and `append_regular_chat_messages_batch()` accept optional `expected_version` and reject stale versions with `409`. Renaming supports `preserve_updated_at=True` (used by automatic first-turn titling so sidebar activity order does not jump).
- **Monotonic in-place memory cursor (`update_regular_chat_memory_cursor`):** Verifies `memory_cursor` belongs to `thread_id`, rejects backwards moves (`target_seq < current.memory_cursor_seq`) with `409`, treats matching cursors as idempotent no-ops, and updates `memory_cursor` + `memory_cursor_seq` in place **without** bumping `version` or `updated_at` so background Cognitive Memory v2 extraction never conflicts with live sends or alters thread ordering.
- **Pagination:**
  - Thread listing (`list_regular_chat_threads`) orders by `updated_at DESC, id DESC` and supports either `offset` (`0..1_000_000`) or an opaque base64url keyset cursor `{"u": updated_at, "i": id}` (mutually exclusive; `422` if both are set), plus optional `q` FTS5 filtering and `external_source`/`external_id` filters (`limit` `1..200`, default `50`).
  - Message listing (`list_regular_chat_messages`) supports `after_seq`, `before_seq`, both, or `offset` (`limit` `1..500`, default `100`). With neither cursor nor offset, it returns the newest `limit` messages in ascending `seq` order along with `total`, `latest_seq`, `has_more`, `next_after_seq`, and `next_before_seq`.

## Asset protection, namespace deletion, export, and backup

- **Asset trash protection:** Moving an asset to Trash inspects `regular_chat_messages` (in addition to active resources) and rejects with `409` while any Regular Chat message still references that `asset_id`.
- **Permanent agent deletion (`DELETE /api/agents/{key}`):** Deletes `regular_chat_search`, `regular_chat_messages`, and `regular_chat_threads` for `key` inside the same SQLite transaction as the rest of the namespace (see [Agent namespaces](namespaces.md)).
- **Agent export & full store backup:** `AgentExport` (`services/tsuchi/tsuchi/models.py`) includes `regular_chat_threads` (ordered by `created_at, id`) and `regular_chat_messages` (ordered by `thread_id, seq`) in the exported ZIP manifest. Archiving `<data_dir>/tsuchi` preserves all Regular Chat tables and FTS5 state together (see [Export and backup](backup.md)).

## HTTP routes (`routes.py`)

| Route | Purpose |
| --- | --- |
| `GET /api/agents/{key}/regular-chats` | List/search threads (`q`, `external_source`, `external_id`, `limit`, `offset`, `cursor`). |
| `POST /api/agents/{key}/regular-chats` | Create a thread idempotently (`201` created, `200` existing). |
| `GET /api/agents/{key}/regular-chats/{thread_id}` | Fetch one thread's metadata. |
| `PUT /api/agents/{key}/regular-chats/{thread_id}` | Rename a thread (`expected_version`, `preserve_updated_at`). |
| `DELETE /api/agents/{key}/regular-chats/{thread_id}` | Permanently delete a thread, its messages, and its FTS5 entry (`204`, optional `expected_version`). |
| `GET /api/agents/{key}/regular-chats/{thread_id}/messages` | Read paginated thread messages (`after_seq`, `before_seq`, `offset`, `limit`). |
| `POST /api/agents/{key}/regular-chats/{thread_id}/messages` | Append one message idempotently (`201` created, `200` existing). |
| `POST /api/agents/{key}/regular-chats/{thread_id}/messages/batch` | Chronological idempotent bulk append (`1..500` messages; `201` if any created, `200` if all existed). |
| `PUT /api/agents/{key}/regular-chats/{thread_id}/memory-cursor` | Advance `memory_cursor` / `memory_cursor_seq` monotonically in place. |
