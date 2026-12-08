# ChatGPT Import storage and unlimited upload defaults

Tsuchi owns durable persistence for [Import from ChatGPT](../../user-expectations/kadan/chatgpt-import.md): resumable import job state, per-agent source-ID idempotency ledger records, optimistic concurrency, namespace deletion cleanup, backup/restore parity, and the default unlimited asset upload configuration. See [Kadan ChatGPT Import architecture](../kadan/chatgpt-import.md) for `.zip` staging, archive inspection, deterministic importers, Dot Chat attribution, persona evolution, and Memory v2 replay.

## SQLite schema

ChatGPT Import state is scoped to an agent namespace (`agents.key`) across two dedicated tables in `services/tsuchi/tsuchi/repository.py`:

- **`chatgpt_import_jobs`:**
  - Columns: `id` (UUID primary key), `agent_key` (`REFERENCES agents(key)`), `status` (`CHECK(status IN ('queued', 'running', 'completed', 'failed'))`), `selected_categories_json` (JSON list of 1–5 unique categories from `dot_chat`, `regular_chat`, `spaces_pages`, `images_library`, `sites`), `selected_dot_room_id`, `staged_zip_path`, `source_filename`, `progress_json` (`ChatGptImportProgress`), `checkpoint_json` (arbitrary runner checkpoint state), `summary_json` (`ChatGptImportSummary`), `error`, `version` (`INTEGER NOT NULL DEFAULT 1`), `created_at`, `updated_at`, `completed_at`.
  - Indexes: `chatgpt_import_jobs_agent_created(agent_key, created_at DESC, id)` for newest-first per-agent listings and `chatgpt_import_jobs_status(status, updated_at)` for active-job worker polling.
- **`chatgpt_import_ledger`:**
  - Columns: `agent_key` (`REFERENCES agents(key)`), `source_type` (`^[a-z][a-z0-9_]{0,63}$`), `source_id` (`1..512` nonblank chars), `kadan_id` (`1..256` nonblank chars), `source_updated_at`, `metadata_json` (`DEFAULT '{}'`), `created_at`, `updated_at`.
  - Constraints & indexes: `PRIMARY KEY (agent_key, source_type, source_id)`, `chatgpt_import_ledger_kadan(agent_key, kadan_id)`, and `chatgpt_import_ledger_type_updated(agent_key, source_type, updated_at DESC)`.

## Job lifecycle, concurrency, and idempotency

- **Single active job per agent:** `create_chatgpt_import_job()` (and transitioning a `failed` job back to `queued`/`running`) runs `_require_no_other_active_chatgpt_import()`, rejecting concurrent `queued` or `running` jobs for the same `agent_key` with `409`.
- **Idempotent job creation:** Supplying a caller-generated `id` returns the existing `ChatGptImportJob` when `agent_key`, `selected_categories`, `selected_dot_room_id`, `staged_zip_path`, and `source_filename` match, and raises `409` on conflicting reuse of the same `id`.
- **Optimistic version concurrency & terminal immutability:** `update_chatgpt_import_job()` accepts optional `expected_version` (`409` on mismatch), increments `version` on every write, rejects any modification of a `completed` job with `409`, and sets `completed_at` when entering `completed` or `failed`.
- **Explicit nullable clears:** Because omitted fields preserve stored values, `ChatGptImportJobUpdate` provides `clear_selected_dot_room_id`, `clear_staged_zip_path`, and `clear_error` (mutually exclusive with supplying a value for the same field) so Kadan clears `staged_zip_path` atomically when finalizing a job and cleaning up the staged `.zip`.

## Source-ID idempotency ledger

Monthly re-imports rely on `(agent_key, source_type, source_id) → kadan_id` mappings persisted in `chatgpt_import_ledger`. Kadan writes these `source_type` values:

| `source_type` | `source_id` | `kadan_id` |
| --- | --- | --- |
| `library_file` | ChatGPT library file ID or archive media path | Tsuchi `assets.id` UUID |
| `library_directory` | Non-root `library_files.json` `directory_id` | Kadan Space folder resource UUID (caching the LLM-chosen folder name) |
| `space_page` | Normalized ChatGPT Space page ID | Tsuchi `space` resource UUID |
| `space_deck` | Normalized ChatGPT `granola_presentation` page ID | Tsuchi `deck` resource UUID |
| `regular_chat_thread` | ChatGPT conversation ID | Tsuchi `regular_chat_threads.id` UUID |
| `regular_chat_message` | `"{conversation_id}:{node_id}"` | Tsuchi `regular_chat_messages.id` UUID |
| `site` | ChatGPT site / project ID or directory key | Tsuchi `sites.id` UUID |
| `dot_message` | `"{room_id}:{message_id}"` (or SHA-256 fallback) | Deterministic `Message.id` UUID in primary conversation |

- **Bulk lookup (`POST .../ledger/lookup`):** Accepts up to `5,000` keys per request (either `items: [{source_type, source_id}]`, `(source_type, source_ids)`, or both), queries SQLite in 400-key `IN (...)` chunks (`_fetch_chatgpt_ledger_map()`), and returns both found `entries` and `missing` keys.
- **Bulk idempotent upsert (`PUT .../ledger`):** Accepts `1..5,000` entries per request inside one write transaction, deduplicating within the batch, skipping no-op writes whose `kadan_id`, `source_updated_at`, and canonical `metadata_json` are unchanged (preserving `created_at` and `updated_at`), and returning `{entries, inserted, updated}`.

## HTTP routes (`routes.py`)

| Route | Purpose |
| --- | --- |
| `GET /api/chatgpt-imports/active` | Lists all `queued` and `running` jobs across agents (oldest first) for `ChatGptImportWorker` polling and crash resumption. |
| `GET /api/agents/{key}/chatgpt-imports` | Lists jobs for one agent newest-first (`status`, `limit` `1..200`, `offset`). |
| `POST /api/agents/{key}/chatgpt-imports` | Creates a `queued` import job (`201`, enforcing single-active-job and `id` idempotency). |
| `GET /api/agents/{key}/chatgpt-imports/{job_id}` | Reads a single import job. |
| `PUT /api/agents/{key}/chatgpt-imports/{job_id}` | Updates job status, progress, checkpoint, summary, error, or nullable clear flags with optional `expected_version`. |
| `GET /api/agents/{key}/chatgpt-imports/ledger` | Lists ledger entries for an agent (optional `source_type`, `source_id`, `limit` `1..5000`, `offset`). |
| `POST /api/agents/{key}/chatgpt-imports/ledger/lookup` | Bulk-checks up to `5,000` `(source_type, source_id)` keys, returning `entries` and `missing`. |
| `PUT /api/agents/{key}/chatgpt-imports/ledger` | Bulk-upserts `1..5,000` ledger mappings atomically. |

## Namespace deletion and backup/restore behavior

- **Permanent agent deletion (`DELETE /api/agents/{key}`):** Deletes `chatgpt_import_jobs` and `chatgpt_import_ledger` rows for `key` inside the same SQLite write transaction as the rest of the agent namespace (see [Agent namespaces](namespaces.md)).
- **Full store backup & restore:** Archiving `<data_dir>/tsuchi` preserves `tsuchi.sqlite3` intact—including `chatgpt_import_jobs` and `chatgpt_import_ledger` alongside all imported Space items, assets, Regular Chats, Sites, memories, and primary conversations—so restoring a full store preserves monthly re-import deduplication and allows interrupted jobs to see their ledger history (see [Export and backup](backup.md)).
- **Per-agent ZIP export (`AgentExport`):** Includes all imported domain records and files (Space items, assets, Chats, Sites, memories, conversations, personas); operational `chatgpt_import_jobs` and `chatgpt_import_ledger` tables remain store-level SQLite state rather than part of `manifest.json`.

## Removal of the default 100 MiB upload cap

To support large media files, library exports, and multi-gigabyte imports without arbitrary rejection:

- **Tsuchi configuration (`services/tsuchi/tsuchi/config.py`):** `Settings.max_upload_bytes` defaults to `None` (unlimited, bounded only by available disk space). Setting `TSUCHI_MAX_UPLOAD_BYTES` to an empty/whitespace string normalizes to `None`; setting a positive integer re-enables an explicit operator cap.
- **Tsuchi file ingestion (`services/tsuchi/tsuchi/services.py`):** `FileStorage.__init__(repository, max_upload_bytes: int | None = None)` streams uploaded bytes in `1 MiB` chunks directly to disk and checks `size > self.max_upload_bytes` only when `max_upload_bytes is not None`, returning `413` on overflow.
- **Kadan upload proxy (`services/kadan/kadan/api/asset_uploads.py`):** `MAX_UPLOAD_BYTES: int | None = None` matches Tsuchi's unlimited default on both `upload_asset()` and `upload_asset_stream()`, while still hashing and confirming byte counts and SHA-256 digests in bounded `64 KiB` chunks (see [Chat attachment uploads and submission](../kadan/chat-attachments.md)).
