# ChatGPT Import

See [Import from ChatGPT user expectations](../../user-expectations/kadan/chatgpt-import.md) for product behavior, [Tsuchi ChatGPT Import storage](../tsuchi/chatgpt-import.md) for SQLite job/ledger tables and the unlimited upload default, [Regular Chat](regular-chat.md) for Chats storage and learning handoffs, [Sites](sites.md) for static site publishing and sandboxing, [Space](space.md) for Space item semantics, and [Memory tools and 3-tier cognitive memory architecture](memories.md) for Cognitive Memory v2.

ChatGPT Import ingests multi-gigabyte ChatGPT data export `.zip` archives into an agent namespace across five selectable categories (`dot_chat`, `regular_chat`, `spaces_pages`, `images_library`, and `sites`), using durable Tsuchi jobs, a source-ID idempotency ledger for monthly re-imports, pure-Python Yjs presentation decoding, safe bare-repo `.bundle` extraction, symmetric-debiased Dot speaker attribution, progressive persona evolution, and full-corpus Cognitive Memory v2 learning.

## Service boundaries and ownership

| Layer | Files | Responsibilities |
| --- | --- | --- |
| Tsuchi | `services/tsuchi/tsuchi/repository.py`, `models.py`, `routes.py`, `config.py`, `services.py` | Durable `chatgpt_import_jobs` and `chatgpt_import_ledger` tables, single-active-job constraint per agent, optimistic version concurrency, bulk ledger lookup/upsert, unlimited default upload cap (`max_upload_bytes = None`), namespace deletion cleanup, and full-store backup preservation. |
| Kadan API | `services/kadan/kadan/api/routes/agents/chatgpt_imports.py`, `chatgpt_import.py`, `yjs_decoder.py`, `pydantic_models/chatgpt_import.py`, `asset_uploads.py`, `config.py` | Owner-authenticated upload/inspect/discard/start/list/get routes, uniform disk `.zip` staging (`ChatGptZipStaging`), lazy central-directory inspection (`ChatGptArchiveInspector`), deterministic importers (`ChatGptDeterministicImporter`), Space link-graph reconstruction, pure-Python Yjs v1 decoder (`yjs_decoder.py`), safe `.bundle` unpacking, and Tsuchi client (`ChatGptImportClient`). |
| Kadan Runner | `services/kadan/kadan/runner/chatgpt_import.py`, `memory_queue.py`, `memory_dreamer.py`, `regular_chat.py`, `service.py` | Crash-resumable background worker (`ChatGptImportWorker`), interactive-chat preemption, LLM library folder naming, Dot-only `group_chats.json` attribution + chunked audit, chronological interleave into primary chat, progressive persona evolution + `# Onboarding` gap-filling, full-corpus Memory v2 learning, and `MemoryDreamer` consolidation. |
| Frontend | `services/frontend/src/kadan/ChatGptImportDialog.tsx`, `chatgptImport.ts`, `settings/YourAgentSection.tsx`, `SettingsPage.tsx`, `App.tsx` | Instant client-side ZIP magic + Central Directory pre-validation, streaming upload progress (`XMLHttpRequest`), 5-category checklist, conditional multi-room Dot picker, live background job polling & progress view, active-import status badge on Settings › Your agent, completion summary with unresolved-asset details, and **Open Chats** / **Open Space** / **Open Sites** handoffs. |

## Uniform streaming `.zip` upload, staging, and lazy inspection

Uploads follow one uniform streaming path whether the desktop app runs in host mode or connects to a remote Kadan server (`ChatGptZipStaging` in `services/kadan/kadan/api/chatgpt_import.py`):

- **Staging layout:** Defaults to `<tempdir>/kadan-chatgpt-imports/{agent_key}/{upload_id}.zip` alongside `{upload_id}.meta.json` (overridable via `KADAN_CHATGPT_IMPORT_STAGING_DIR`). Paths are validated against `agent_key` and resolved strictly inside `base_dir`.
- **Chunked streaming:** `stage_upload()` reads `UploadFile` in `STREAM_CHUNK_BYTES` (`1 MiB`) chunks into `{upload_id}.zip.part` while hashing SHA-256 and checking the 4-byte ZIP magic signature (`PK\x03\x04`, `PK\x05\x06`, or `PK\x07\x08`) on the first bytes. Once written, it verifies the ZIP central directory via `zipfile.ZipFile.infolist()` without decompressing member payloads, then atomically commits `.zip` and `.meta.json` via `os.replace()`.
- **Lazy inspection (`ChatGptArchiveIndex` & `ChatGptArchiveInspector`):**
  - Strips an optional single top-level wrapper folder (excluding reserved directories `pages`, `spaces`, `sites`, `dalle-generations`), skips `__MACOSX/` entries, and records unsafe path traversal entries in `unsafe_entries`.
  - Reads only targeted JSON indexes: `group_chats.json` (parsed via `parse_group_chats_rooms()` to detect candidate Dot rooms; sets `requires_dot_room_picker = len(dot_rooms) > 1`), streaming `conversations-*.json` counts via `iter_json_array_stream()` so multi-hundred-MB conversation shards never buffer in RAM, `spaces/*/metadata.json` + `pages/*/metadata.json` (counting `granola_presentation` decks), `library_files.json` + media entries, and `sites/*`.
- **Guaranteed cleanup:** Inspection failures remove the staged archive immediately; unstarted uploads can be discarded via `DELETE .../uploads/{upload_id}`; and `ChatGptImportClient.update_job()` automatically sets `clear_staged_zip_path=True` and deletes the staged `.zip` + `.meta.json` (using `_unlink_quiet()` with brief retries for Windows file-handle release) whenever a job reaches `completed` or `failed`.

## HTTP API contract (`routes/agents/chatgpt_imports.py`)

All routes require owner authentication (`require_owner_auth`) and use strict Pydantic models (`extra="forbid"`). Under the combined API, Kadan is mounted at `/kadan` (so `/api/agents/{key}/chatgpt-imports` is served at `/kadan/api/agents/{key}/chatgpt-imports`).

| Route | Behavior |
| --- | --- |
| `POST /api/agents/{key}/chatgpt-imports/uploads` | Streams multipart `.zip` (`file`, optional `upload_id`) into `ChatGptZipStaging` and returns `201` `ChatGptArchiveInspection` (cleaning up the staged file on failure). |
| `GET /api/agents/{key}/chatgpt-imports/uploads/{upload_id}` | Re-inspects an existing staged archive (`404 staged_upload_not_found` if missing). |
| `DELETE /api/agents/{key}/chatgpt-imports/uploads/{upload_id}` | Discards an unstarted staged `.zip` and its sidecar metadata (`204`). |
| `POST /api/agents/{key}/chatgpt-imports` | Validates `ChatGptImportStartRequest` (`upload_id`, `selected_categories`, optional `selected_dot_room_id`, optional `job_id`) against a fresh inspection of the staged archive. When `dot_chat` is selected and `len(dot_rooms) > 1`, requires a valid `selected_dot_room_id` (`422 dot_room_required` / `invalid_dot_room`); when exactly 1 room exists, auto-selects it. Creates a `queued` job in Tsuchi (`201`) with initial per-category counts and `checkpoint={"upload_id": ...}`. |
| `GET /api/agents/{key}/chatgpt-imports` | Lists jobs for `key` newest-first (`status` filter, `limit` `1..200`, `offset`). |
| `GET /api/agents/{key}/chatgpt-imports/{job_id}` | Reads live status, per-category progress, memory totals, warnings, and completion summary for one job. |

## Deterministic importers (`ChatGptDeterministicImporter`)

`ChatGptDeterministicImporter` (`services/kadan/kadan/api/chatgpt_import.py`) runs selected deterministic categories in strict dependency order—`images_library` → `spaces_pages` → `regular_chat` → `sites`—so Space pages, slide decks, Regular Chats, and Dot Chat share a populated `_AssetLookup` for media resolution.

### 1. Images & library files (`library_files.json` + archive media)

- Parses `library_files.json` records (collecting `file_id`, `asset_id`, `pointer`, and `file_drive_id` aliases) plus any unmatched standalone media / `.dat` blobs in the archive (resolving original filenames via `conversation_asset_file_names.json` when available).
- **Directory placement & cached LLM folder naming:**
  - Records whose `directory_id` is `personal-root:v1` (`PERSONAL_ROOT_DIRECTORY_ID`), `null`, or blank are uploaded directly to top-level Space (`folder_id=None`) with no artificial wrapper folder.
  - Non-root `directory_id` buckets are checked against the Tsuchi ledger (`source_type="library_directory"`). Already-mapped buckets reuse their existing Space folder UUID; new buckets invoke the pluggable `FolderNamer` callback—injected by `ChatGptImportWorker` via `make_llm_folder_namer()` (`name_library_folder()` samples up to `MAX_FOLDER_SAMPLE_FILENAMES = 25` deduplicated filenames and requests a 2–4 word Title Case name capped at `MAX_FOLDER_NAME_CHARS = 60`, sanitized by `sanitize_folder_name()` with `default_library_folder_namer()` as a deterministic fallback)—create the top-level Space folder, and record the `(directory_id → folder_id)` mapping in the ledger.
- **Streaming asset upload:** Skips symlinked ZIP members (`_is_zip_symlink`), copies each member in 64 KiB chunks into a `SpooledTemporaryFile(max_size=1 MiB)`, and streams into Tsuchi via `upload_asset_stream()` with a deterministic UUID (`_deterministic_asset_id(agent_key, source_id)`). Missing blobs referenced in `library_files.json` are recorded in `unresolved_assets` and skipped cleanly. Imported files are upserted to the ledger under `source_type="library_file"`.

### 2. Space link-graph hierarchy reconstruction (`spaces_pages`)

`build_space_tree()` reconstructs a deterministic acyclic `Space → Page → Subpage` forest directly at top-level Space (`assigned_parent_id=None` for roots, with no `"Imported from ChatGPT"` wrapper folder):

1. **Root discovery:** Maps `spaces/*/metadata.json` `root_page_id` entries as protected Space roots (applying the Space's title and emoji when the root page's own title is empty or generic like `"Untitled"` or `"Home"`).
2. **Directed edges:** Collects candidate `parent → child` edges from `parent_page_id` / `parent_id` metadata and internal `https://chatgpt.com/space/page_<id>` Markdown links (`extract_space_internal_links()`), ignoring self-links, edges targeting declared roots, and navigation backlinks filtered by `is_navigation_backlink()` (such as `[Home]`, `[← Back]`, or `[Back to ...]`).
3. **Deterministic traversal & cycle breaking:** Runs BFS from declared Space roots first, then attaches unvisited pages with a known `space_id` beneath their Space root, then promotes unvisited in-degree-0 standalone pages as top-level roots. Any remaining nodes belong to pure disconnected cycles; the algorithm breaks each cycle deterministically by selecting the node with the earliest `created_at` (tie-breaking lexicographically on `page_id`) as a top-level root and continuing BFS.
4. **Two-pass creation & link rewriting:**
   - **Pass 1 (topological order, parents before children):** Resolves inline `library-file:`, `file-service://`, and `sediment://` references (`resolve_library_file_references()`, including base64 decoding of `fde1_` FileDrive tokens and unambiguous filename fallback) into `/api/agents/{agent_key}/assets/{asset_id}/content` URLs + `attachment_ids` (or clean italicized placeholder text + `unresolved_assets` when omitted from the export). Creates pages via `services.space.create_page()` (`source_type="space_page"`) and slide decks via `services.space.create_slides()` (`source_type="space_deck"`).
   - **Pass 2:** Updates newly created pages that still contain forward or cross-branch `https://chatgpt.com/space/page_<id>` links (`rewrite_space_markdown_links()`) so every resolved target points to `/space/pages/{uuid}` or `/space/slides/{uuid}`.

### 3. Pure-Python `granola_presentation` Yjs slide decoding (`yjs_decoder.py`)

ChatGPT presentation pages (`document_type == "granola_presentation"`) store slide state inside Yjs v1 binary updates (`yjs_state_update`) in `pages/<id>/content/checkpoints/*.json` (or `current.json`).

- `services/kadan/kadan/api/yjs_decoder.py` implements a self-contained, zero-dependency pure-Python Yjs v1 / lib0 binary decoder (`_Lib0Reader`, `_YStore`, `_parse_yjs_store`, `_resolve_parents`, `_order_sequence_items`, `decode_yjs_update`) so Linux and Windows behave identically without native Node/Rust Yjs bindings. Decoding is bounded by `_MAX_CONTAINER_DEPTH = 64` and `_MAX_STRUCTS = 500_000` and supports base64 strings, integer byte arrays, hex strings, and nested byte payloads (`decode_yjs_bytes()`).
- `extract_granola_presentation_slides()` locates `presentationState` (`slidesById` + `slideOrder` or numeric slide ordering), extracts each slide's title, subtitle/body/bullets/elements, speaker notes, and image reference (resolved through `_AssetLookup` into `image_asset_id`), selects native layouts (`split`, `image`, `title`, or `text`), assigns deterministic slide UUIDs (`_deterministic_slide_id()`), and caps decks at `MAX_SLIDES_PER_DECK = 100`.
- If the Yjs payload is absent or malformed, a warning is recorded and the importer falls back cleanly to splitting `fallback_markdown` on `---` dividers (or creating a single title slide) so the deck still imports as a native Kadan `ResourceKind.DECK`.

### 4. Regular Chat delegation (`conversations-*.json`)

- Streams each `conversations-*.json` shard via `iter_json_array_stream()` in 100-thread batches (`extract_conversation_branch()` walks from `current_node` back to root, filtering to substantive `user`/`assistant` messages and collecting attachment refs).
- Checks `regular_chat_thread` and `regular_chat_message` (`"{conversation_id}:{node_id}"`) against the Tsuchi ledger; skips threads with no new messages, creates new threads via `services.regular_chat.create_thread()` with `external_source="chatgpt"` and `external_id=conversation_id`, and appends only unimported messages via `services.regular_chat.import_messages()` in `REGULAR_CHAT_BATCH_SIZE = 500` batches (see [Regular Chat](regular-chat.md)).

### 5. Sites `.bundle` and static archive import (`sites/`)

- Delegates each new site (checked via `source_type="site"`) to `services.sites.create_site()` with `source="import"` and collision-safe slug resolution (`_create_site_with_unique_slug()`).
- **Safe git `.bundle` extraction (`extract_git_bundle_files()`):** Rejects any archive path traversal entries under `sites/{site_dir}/` (`SiteBundleSecurityError`) and rejects symlinked `.bundle` entries. Unpacks `.bundle` files inside a temporary bare repository (`git init --bare --template=`) with `_safe_git_env()` (`GIT_CONFIG_NOSYSTEM=1`, `GIT_CONFIG_GLOBAL=os.devnull`, `GIT_TERMINAL_PROMPT=0`, `GIT_ALLOW_PROTOCOL=file`, `GIT_LFS_SKIP_SMUDGE=1`), an empty `core.hooksPath`, `core.symlinks=false`, `submodule.recurse=false`, `protocol.allow=never`, `protocol.file.allow=always`, and a 60-second timeout (`GIT_SUBPROCESS_TIMEOUT_SECONDS`). Reads objects directly via `git bundle list-heads`, `git fetch --no-tags --no-recurse-submodules`, `git ls-tree -r -z`, and `git cat-file blob`—executing zero git hooks and zero working-tree checkouts. Rejects symlinks (`120000`), submodules (`160000`), unsafe paths, and bundles exceeding Tsuchi's site caps (`10 MiB` per file, `50 MiB` total, `500` files). Automatically selects a static build root (`dist/`, `build/`, `public/`, `out/`, or repository root) and picks `index.html` (or first `.html`) as `entry_file`.
- Also supports non-bundle direct static file folders inside `sites/` (`_extract_direct_zip_site_files()`) with the same path, symlink, and size validations.

## Runner worker, Dot Chat pipeline, and Memory v2 replay (`runner/chatgpt_import.py`)

`ChatGptImportWorker` runs inside `RunnerServices` (`services/kadan/kadan/runner/service.py`) alongside `AgentRunner`, `RegularChatRunner`, `MemoryQueue`, and `MemoryDreamer`.

### Polling, checkpointing, preemption, and coordination

- **Polling & resumption:** Polls `GET /api/chatgpt-imports/active` every `IMPORT_POLL_SECONDS` (`3.0 s`), restricted to the runner's assigned `agent_keys`. Resumes `running` jobs ahead of `queued` jobs after a crash or restart, checking Hikari chat readiness (and `/hikari/v1/decisions` readiness whenever `dot_chat` or `regular_chat` is selected) before starting.
- **Durable checkpoints:** Persists structured `checkpoint` JSON (`completed_deterministic`, `dot_chat` sub-state, `pending_memory_*`, `learned_*`, `category_stats`, `warnings`, `errors`, `unresolved_assets`, `final_dream_done`) via optimistic `expected_version` `PUT` updates (refreshing and retrying once on `409`). Transient upstream errors (`409`, `502`, `503`, `504`) keep the job `running` and resumable on a later poll; fatal errors (`_FatalImportError`, `BadZipFile`, `LargeZipFile`, or non-transient `ServiceError`) mark the job `failed` and trigger staged `.zip` cleanup.
- **Cooperative preemption:** `AgentRunner.reconcile()` and `RegularChatRunner._preempt_background_work()` call `chatgpt_importer.preempt()`, cancelling the active in-flight work task without losing durable checkpoints. Between work units, `_yield_to_interactive()` also checks for active Regular Chat turns, active `agent_runs`, or active image jobs, sleeping `INTERACTIVE_YIELD_SECONDS` (`0.5 s`) while interactive work holds the GPU.
- **Background daemon coordination:** `MemoryQueue._active_agent_keys()`, `MemoryDreamer._active_agent_keys()`, `AgentHeartbeat._active_chat_agent_keys()`, and `IdleCompactor.poll_once()` all include `chatgpt_importer.active_agent_keys()` so background idle sweeps and heartbeat decisions never race an active import on the same agent.

### Dot-only `group_chats.json` attribution, audit, and chronological merge

Because ChatGPT's `group_chats.json` omits explicit `user` vs `assistant` role labels for Dot turns, Phase 2 runs a two-stage attribution pipeline over *only* newly discovered messages (messages already present under `source_type="dot_message"` in the Tsuchi ledger are skipped):

1. **Room isolation (`extract_dot_room_messages()`):** Extracts only the selected Dot room (auto-selecting when 1 room exists, requiring `selected_dot_room_id` when >1 room exists, and ignoring all other multi-person rooms). Builds deterministic per-message `source_id` keys (`"{room_id}:{msg_id}"` or SHA-256 fallback) in chronological order.
2. **Symmetric-debiased `/hikari/v1/decisions` attribution (`attribute_dot_message()`):**
   - Formats a neutral chronological excerpt via `build_attribution_window()` (`ATTRIBUTION_WINDOW_BEFORE = 3`, `ATTRIBUTION_WINDOW_AFTER = 2`, `ATTRIBUTION_MSG_MAX_CHARS = 900`) with zero user/AI identity hints (no names, persona, or product names).
   - Evaluates two Choice questions in one `/hikari/v1/decisions` call: `speaker_user_first` (`[user, assistant]`) and `speaker_assistant_first` (`[assistant, user]`).
   - Computes `symmetric_debiased_log_odds()`:
     $$\text{avg\_ll} = \frac{1}{2}\left(\ln\frac{p_u^{\text{fwd}}}{p_a^{\text{fwd}}} + \ln\frac{p_u^{\text{rev}}}{p_a^{\text{rev}}}\right)$$
     canceling additive first-option logit bias $\delta$ and classifying `user` when $\text{avg\_ll} \ge 0$, else `assistant`. Checkpoints every `ATTRIBUTION_CHECKPOINT_INTERVAL = 10` messages.
3. **Chunked LLM post-pass audit (`audit_dot_attributions_chunk()`):** Reviews consecutive new turns in chunks of `DOT_AUDIT_CHUNK_SIZE = 24` with `DOT_AUDIT_CONTEXT_OVERLAP = 2` read-only preceding turns (`priority="background"`, `reuse_prefix=False`), applying only clear conversational-flow flips returned as validated JSON (`parse_audit_flips_json()`), checkpointed per chunk.
4. **Idempotent chronological interleave (`_merge_into_primary_conversation()`):** Assigns deterministic UUIDs (`dot_message_uuid(agent_key, source_id)`), resolves attachment refs via `_AssetLookup`, interleaves only new messages chronologically into the agent's primary `ResourceKind.CONVERSATION` (`merge_messages_chronologically()` with `expected_version` retries), upserts `dot_message` ledger rows, and compacts the transient `attributed_roles`/`attributed_confidences` maps out of `checkpoint`.

### Progressive persona evolution and organic `# Onboarding` gap-filling

- **Chronological Dot replay (`select_dot_replay_slice()` & wave-batched commit):** Replays only `merged_message_ids` from `dot_state["replay_index"]` in session-aware chronological windows (`DOT_REPLAY_MAX_MESSAGES = 48`, `DOT_REPLAY_MAX_CHARS = 18_000`, snapping cleanly at ≥30-minute pauses once minimum session size is met):
  - Evaluates `build_decision_questions(include_persona_gate=True)` on compact excerpts (`format_decision_excerpt()`, ≤6,500 chars) and honors the Decisions gate (only applying the dense-slice safeguard when borderline `>= 0.30`).
  - While onboarding persona fields remain incomplete, replays one slice at a time (`PERSONA_ONBOARDING_THRESHOLD = 0.45`) so each slice observes newly filled persona gaps; once all core persona fields are populated, switches to wave-batched execution (`DOT_REPLAY_WAVE_SIZE = 6`) that runs KV-cached Stage 1 extraction (`BULK_IMPORT_EXTRACTION_SYSTEM_PROMPT`, `BULK_EXTRACT_CONVERSATION_KEY`, `reasoning_tokens = 96`) back-to-back across the wave, followed by strict chronological Stage 2 reconciliation (`BULK_RECONCILE_CONVERSATION_KEY`, weak archival neighbor filtering, bounded `502` retry/fallback), episode logging, steady-state persona evolution (`PERSONA_STEADY_THRESHOLD = 0.72`), and per-slice durable checkpointing.
  - Runs `MemoryDreamer.dream_agent()` every `DREAM_EVERY_DOT_MESSAGES = 1_800` replayed messages (with a versioned `"keep"` pair cache so unchanged distinct pairs are not re-evaluated repeatedly, plus one trailing consolidation when replay finishes) and advances the primary conversation's `memory_extracted_through_message_id` when unset and aligned with the last replayed message so `MemoryQueue` does not double-replay.
- **Natural gap-filling onboarding (`inspect_persona_gaps()` & `seed_persona_gap_onboarding()`):** After Dot replay completes, inspects the saved persona against `KEY_PERSONA_FIELDS` (`Name`, `User's Name`, `Vibe & Tone`, `Role`, `Communication Style`, `Appearance`). If all fields are populated, removes `# Onboarding`; otherwise appends a gentle `# Onboarding` note listing only the genuinely remaining fields so the agent discovers them organically during normal chat rather than running a form or survey.

### Full-corpus Cognitive Memory v2 learning (Phase 3 & Phase 4)

1. **Regular Chat (`_learn_regular_chats()`):** Iterates imported thread IDs (plus any skipped threads from an interrupted prior run where `message_count > memory_cursor_seq`), calling `learn_from_regular_chat_thread()` with session-sized windows (`REGULAR_CHAT_IMPORT_MAX_MESSAGES = 48`, `REGULAR_CHAT_IMPORT_MAX_CHARS = 18_000`), Decisions-gate filtering (`allow_dense_bypass=False`), KV prefix caching, weak archival neighbor filtering, and cooperative yields between slices. Because `distill_regular_chat_slice()` uses `build_decision_questions(include_persona_gate=False)`, Regular Chat learning never modifies the agent's persona or primary Dot conversation.
2. **Space pages & slide decks (`_learn_space_items()`):** Formats each newly imported `SPACE` or `DECK` via `format_space_resource_for_memory()`, skips items shorter than `MIN_DOCUMENT_LEARN_CHARS` (`20`), chunks into up to `MAX_DOCUMENT_CHUNKS = 4` chunks of `DOCUMENT_CHUNK_CHARS = 6000` chars, extracts candidates/episodes with KV-cached `DOCUMENT_MEMORY_EXTRACTION_PROMPT`, and reconciles into Memory v2 with weak archival neighbor filtering.
3. **Sites (`_learn_sites()`):** Reads each newly imported site's entry file plus up to 2 additional readable text/code files (`MAX_SITE_PREVIEW_FILES = 3`, `MAX_SITE_FILE_PREVIEW_CHARS = 2000`, HTML stripped to text), builds a concise site dossier, extracts up to 2 `project` memory candidates via `SITE_MEMORY_EXTRACTION_PROMPT` (falling back to a deterministic `Site: {title}` fact if extraction returns none), and reconciles into Memory v2.
4. **Final consolidation & completion:** When any memories were learned across the job and `final_dream_done` is false, runs one final `MemoryDreamer.dream_agent()` pass, builds `ChatGptImportSummary` (with plain-language `headline`), and persists `status="completed"` (triggering staged `.zip` cleanup).
