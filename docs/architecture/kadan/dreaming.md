# Sleep, Dreaming v1, and Native Web Search

See [Sleep, Dreaming, and Web Reading](../../user-expectations/kadan/dreaming.md) for the user-visible behavior.

## Responsibilities and service boundaries

- **Tsuchi (`services/tsuchi/tsuchi/models.py`, `repository.py`, `routes.py`):** Owns durable SQLite storage for `agent_dream_settings`, `agent_dream_runs`, `agent_dream_dataset`, and `agent_dream_dataset_refs`; enforces optimistic locking, lease-fenced run claims, `LOCAL_TRAINABLE_HARNESSES` anti-distillation rejection (`422`), `cognitive` private-ref isolation (`422`), domain/category/`weight_variant` alignment (`422`), per-domain rolling retention caps, Forget integrity cascades, backup (`ExportManifest`), and namespace deletion.
- **Kadan Runner (`services/kadan/kadan/runner/sleep_lifecycle.py`, `dreaming.py`, `dreaming_sandbox.py`, `tools/web.py`, `tools/sleep.py`, `agent_runs.py`, `routine_runs.py`, `heartbeat.py`, `service.py`):**
  - Evaluates local sleep phases (`awake`, `drowsy`, `sleeping`) and manages drowsy/wake-up transitions, queued primary-chat holding during sleep, `AgentHeartbeat` sleep pause, and `RoutineRuns` dreaming preemption.
  - Executes the four-stage Light Dreaming pipeline (`day_review`, `memory_consolidation`, `web_research`, `dataset_curation`) with per-stage checkpointing, disposable git worktree simulation, Best-of-N trajectory verification, and plain-language Dream Journal generation.
  - Provides zero-config DuckDuckGo `web_search` and `web_fetch` with SSRF guards, `weight_variant="base"` enforcement, and fail-closed Decision privacy gating for both daytime chat/routines and Stage 3 overnight web reading.
- **Hikari (`services/hikari/`):** Supplies local Inkling 2 Mini inference: `weight_variant="base"` (`task_class="harness"`) for privacy gating, web search/reading, and coding/cognitive dreaming; `weight_variant="abliterated"` (`task_class="persona_chat"`) when available for persona chat reflection; and `POST /v1/decisions` single-forward-pass Noul checks for the pre-flight web privacy gate.
- **Kadan API (`services/kadan/kadan/api/routes/agents/dreaming.py`, `routes/agents/conversations/runs.py`, `sleep_schedule.py`, `dreaming_client.py`):** Exposes owner-authenticated endpoints for sleep settings, live status, early wake, Dream Journal pagination/detail, and Dream Dataset inspection/removal; enriches `ConversationRuns` snapshots with lightweight sleep phase and active stage fields.
- **Frontend (`services/frontend/src/kadan/dreaming.ts`, `settings/SleepDreamingCard.tsx`, `DreamJournalView.tsx`, `Chat.tsx`, `AgentCard.tsx`, `agentRuns.ts`, `petExpression.ts`, `Pet.tsx`):** Renders the Settings › Your agent › Sleep & Dreaming form, sleeping chat banner with **Wake up early**, read-only Dream Journal, and stage-aware v3 pet states (`drowsy`, `sleeping`, `dreaming`, `reading`, `writing`, `stretching`, `startled`).

## Tsuchi durable storage and guardrails

### SQLite tables and indexes

Timestamps in indexed columns use fixed-width microsecond UTC ISO-8601 (`iso_utc`) so lexicographical ordering matches chronological order:

- `agent_dream_settings(agent_key TEXT PRIMARY KEY REFERENCES agents(key), version INTEGER NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL)`
  - Defaults to `enabled=False`, `sleep_time="23:00"`, `wake_time="07:00"`, `timezone=None` (host local), `web_curiosity_enabled=True`, `deferred_until=None`, `woken_early_until=None`, and adapter rebuild flags (`needs_cognitive_adapter_rebuild`, `needs_chat_adapter_rebuild`, `needs_harness_adapter_rebuild`).
- `agent_dream_runs(id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key), sleep_window_start TEXT NOT NULL, sleep_window_end TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL)`
  - Indexes: `agent_dream_runs_agent_window(agent_key, sleep_window_start, id)` and `agent_dream_runs_agent_status(agent_key, status, created_at, id)`.
  - Stores `current_stage`, `stage_checkpoint`, `worker_id`, `runner_id`, `lease_expires_at`, `journal_summary`, `journal_highlights`, `skip_reason`, and monotonic `version`.
- `agent_dream_dataset(id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key), domain TEXT NOT NULL, category TEXT NOT NULL, active INTEGER NOT NULL, pinned_anchor INTEGER NOT NULL, quality_score REAL NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL)`
  - Indexes: `agent_dream_dataset_agent_domain(agent_key, domain, active, created_at, id)` and `agent_dream_dataset_retention(agent_key, domain, active, pinned_anchor, quality_score, created_at, id)`.
- `agent_dream_dataset_refs(item_id TEXT NOT NULL REFERENCES agent_dream_dataset(id) ON DELETE CASCADE, agent_key TEXT NOT NULL, ref_kind TEXT NOT NULL, ref_id TEXT NOT NULL, PRIMARY KEY(item_id, ref_kind, ref_id))`
  - Index: `agent_dream_dataset_refs_lookup(agent_key, ref_kind, ref_id, item_id)` for fast Forget cascades.

### Three-domain Dream Dataset isolation and anti-distillation

Dreaming v1 curates three separate datasets preparing for future per-domain adapter training without cross-domain contamination:

| Domain | Allowed categories | Required `weight_variant` | Provenance rules |
| --- | --- | --- | --- |
| `cognitive` | `web_knowledge`, `reasoning_practice`, `cognitive_anchor` | `base` | Must have zero private source references (`422` if `source_refs` is non-empty). |
| `chat` | `chat_correction`, `persona_exemplar`, `memory_habit`, `chat_anchor` | `abliterated` or `base` | May reference `memory`, `conversation`, `message`, or `routine_run`. |
| `harness` | `work_correction`, `tool_efficiency`, `error_recovery`, `coding_practice`, `harness_anchor` | `base` | Must record `source_harness` in `LOCAL_TRAINABLE_HARNESSES = frozenset({"inkling"})` (`422` otherwise). |

Tsuchi enforces all three invariants at write time (`422` on violation):
1. **Anti-distillation:** Any dataset item whose `source_harness` is set and not in `LOCAL_TRAINABLE_HARNESSES` (for example `"claude"`, `"codex"`, `"gemini"`, `"opencode"`) is rejected with `422`.
2. **Cognitive isolation:** Any `cognitive` item with non-empty `source_refs` is rejected with `422`.
3. **Domain alignment:** Categories and `weight_variant` values must match the target `domain`.

### Rolling retention cap and Forget integrity cascades

- **Per-domain rolling cap:** Each `(agent_key, domain)` keeps up to `1500` active items (`DREAM_DATASET_DOMAIN_CAP`). When exceeded, Tsuchi prunes the oldest non-anchor, lowest-`quality_score` items while preserving `pinned_anchor=True` and highest-signal records.
- **Forget cascades:** Tsuchi automatically deletes referencing personal (`chat` / `harness`) `agent_dream_dataset` items and sets the corresponding `needs_chat_adapter_rebuild` / `needs_harness_adapter_rebuild` flag whenever:
  - A `memory` resource is moved to trash (`ref_kind="memory"`).
  - A `conversation` is moved to trash or cleared (`ref_kind="conversation"`), or individual messages are removed (`ref_kind="message"`).
  - A Work thread (`ref_kind="work_thread"`), project (`ref_kind="work_project"`), or machine (`ref_kind="work_machine"`) is deleted.
  - `cognitive` items carry no private refs and are never affected by personal Forget operations.
- **Backup and deletion:** `ExportManifest` exports `dream_settings`, `dream_runs`, and `dream_dataset`. `DELETE /api/agents/{key}` removes all rows across all four dreaming tables.

## Zero-config DuckDuckGo web search, SSRF guards, and privacy gate

`services/kadan/kadan/runner/tools/web.py` implements `web_search`, `web_fetch`, and `WebSearchService` (`WebResearchClient`) shared by daytime chat, routines, and Stage 3 overnight web reading:

- **Search transport and parsing:** Queries DuckDuckGo's public HTML endpoint (`https://html.duckduckgo.com/html/`) with automatic Lite fallback (`https://lite.duckduckgo.com/lite/`), bounded timeouts, monotonic `AsyncRateLimiter` throttling, ad filtering, deduplication, and `/l/?uddg=...` redirect unwrapping.
- **Safe page fetch and SSRF protection:**
  - Enforces `http`/`https` schemes, text/HTML content types, and strict response byte and extracted Markdown character bounds using stdlib HTML-to-Markdown conversion.
  - Rejects obfuscated IP notations and classifies resolved IPv4/IPv6 addresses (including IPv4-mapped IPv6, CGNAT `100.64.0.0/10`, loopback, RFC1918, link-local, multicast, and reserved ranges) before connecting.
  - Disables automatic HTTP redirects and validates every redirect hop manually against the same SSRF checks up to a strict hop ceiling.
- **`base`-only weight enforcement:**
  - `check_base_weights_catalog` inspects Hikari `/v1/models` before any web step.
  - If `abliterated` is currently active and matching-precision `base` is downloaded locally, web calls route with `weight_variant="base"` / `task_class="harness"` so Hikari hot-swaps automatically and daytime chat returns cleanly to `task_class="persona_chat"` on ordinary turns.
  - If only `abliterated` weights are downloaded locally, `ensure_base_weights_for_web` refuses with `WebAccessBlockedError` in plain language—never falling back to `abliterated`.
- **Fail-closed pre-flight privacy gate:**
  - Runs deterministic secret/PII checks (`deterministic_privacy_check`: API keys, bearer tokens, emails, phone numbers, local filesystem paths, IPs, private hostnames) followed by a Hikari `Noul` Decision check (`POST /v1/decisions` on `weight_variant="base"`).
  - If Hikari Decisions is unreachable or errors, the gate fails closed and blocks outbound network traffic.
  - Supports an optional sanitize-and-retry rewrite pass for queries, which is itself re-gated deterministically and via Hikari Decisions on `base`.
  - Emits sanitized `WebAuditEvent` records that never log raw blocked queries or secrets.
- **Daytime tool surface (`services/kadan/kadan/runner/tools/__init__.py`, `agent_runs.py`, `routine_runs.py`):**
  - `WEB_TOOLS` (`web_search`, `web_fetch`) are exposed in `CONVERSATION_TOOLS` / `ALL_TOOLS` for primary chat (`AgentRuns`) and background routines (`RoutineRuns`), while explicitly excluded from Group Chat runs.
  - Once web content enters a run's transcript (`transcript_has_web_content`), follow-up inference steps within that run stay pinned to `task_class="harness"` (`weight_variant="base"`). Both chat and routine web calls emit `"reading"` pet activity.

## Sleep lifecycle, chat queuing, and Routine coexistence

- **Local schedule evaluation (`services/kadan/kadan/api/sleep_schedule.py`):** Uses `zoneinfo.ZoneInfo` with pinned `tzdata` for Windows/Linux parity and DST-safe wall-clock windows (including overnight wrap-around such as `23:00` → `07:00`). Computes `phase` in `{"awake", "drowsy", "sleeping"}` (with a 30-minute drowsy wind-down window before bedtime), honoring one-night `deferred_until` and `woken_early_until`.
- **Sleep lifecycle manager (`services/kadan/kadan/runner/sleep_lifecycle.py`):**
  - Polls assigned agents, publishes `"drowsy"` / `"sleeping"` / `"stretching"` pet expressions, and fires `on_wake_early` callbacks to preempt active dreaming.
  - Agent chat tools (`services/kadan/kadan/runner/tools/sleep.py`): `defer_bedtime_tonight` (one-night deferral) and `adjust_sleep_schedule` (persistent schedule edit).
- **Queued overnight chat and wake-up (`runner/service.py`, `runner/agent_runs.py`):**
  - While an agent's phase is `"sleeping"`, `AgentRuns` skips claiming primary-chat runs so user messages stay safely persisted in Tsuchi (`status="queued"`) without being dropped or timing out.
  - On scheduled wake or early wake, queued primary-chat runs claim and execute with a morning context cue; if the user framed their overnight message for morning (e.g. *"When you wake up…"*), `agent_runs.py` instructs the agent to respond naturally without apologizing for sleeping.
- **Heartbeat and Routine coexistence (`runner/heartbeat.py`, `runner/routine_runs.py`):**
  - `AgentHeartbeat` pauses automatically while `phase == "sleeping"` so autonomous check-ins stay silent overnight.
  - `RoutineRuns` calls `dreaming.preempt()` before claiming due routine work so scheduled routines always take GPU priority over dreaming.

## Four-stage Light Dreaming runner and Best-of-N curation

`services/kadan/kadan/runner/dreaming.py` (`DreamingRunner`) and `services/kadan/kadan/runner/dreaming_sandbox.py` run overnight cycles whenever an agent is in `phase == "sleeping"` and no higher-priority chat or routine run is active:

1. **Stage 1 — `day_review` (Chat + Work):** Scans the last 24 hours of primary chat, settled routine runs, and Work threads for user corrections, bloated multi-step runs, and high-signal highlights. For external-harness Work threads (where `harness not in LOCAL_TRAINABLE_HARNESSES`), extracts **only the user's raw prompt** (`_extract_raw_user_prompt_only`) and never reads external assistant replies or tool traces.
2. **Stage 2 — `memory_consolidation`:** Consolidates and deduplicates stale/redundant memories (`writing` pet state) while preserving source references.
3. **Stage 3 — `web_research`:** When `web_curiosity_enabled=True` and `base` weights are available, selects bounded curiosity topics across `cognitive`, `chat`, and `harness` tracks and runs privacy-gated `WebSearchService` queries (`reading` pet state). Skips cleanly with a plain-language journal notice if only `abliterated` weights exist or web access fails.
4. **Stage 4 — `dataset_curation`:** Runs on-policy Best-of-N trajectory curation over `EFFORT_SWEEP` (`select_best_of_n_trajectory`), strips exploration/meta framing (`strip_exploration_framing`), and writes verified records to Tsuchi's `cognitive`, `chat`, and `harness` Dream Datasets with strict provenance.

### Disposable worktree simulation and side-effect blocking

For `harness` coding practice and prompt-only replays of external-harness user prompts (`services/kadan/kadan/runner/dreaming_sandbox.py`):

- **`DisposableWorktreeSandbox`:** Creates an isolated, detached temporary git worktree (cleaned up unconditionally on exit) so dreaming practice never mutates the user's working tree or branches.
- **`classify_simulation_command`:** Blocks or simulates external side effects before execution—including `git push`, `gh pr`/`issue` mutations, `npm`/`cargo`/`twine` publishes, `ssh`/`scp`/`rsync`, and mutating `curl`/`wget` calls—so overnight practice stays strictly local and read-only toward external systems.

### Checkpointing, preemption, hard wake cutoff, and offline skips

- Every stage persists progress in `stage_checkpoint` under a renewable worker lease. Preemption by a scheduled Routine cancels the active asyncio task and checkpoints `status="paused"` so dreaming resumes from the last completed stage once the routine finishes.
- Reaching `sleep_window_end` enforces a hard wake cutoff (finalizing partial results into the Dream Journal and restoring `sleeping` → `stretching`/`awake`), and **Wake up early** marks the run `status="interrupted"` (`reason="wake_early"`).
- Nights missed while the host computer is offline or asleep are recorded as skipped (`skip_reason="offline"`) without daytime catch-up.

## Public Kadan API and frontend integration

All routes in `services/kadan/kadan/api/routes/agents/dreaming.py` enforce `Depends(require_owner_auth)` (owner session cookie + CSRF origin check on remote state-changing requests; trusted loopback / desktop host token locally):

| Endpoint | Purpose |
| --- | --- |
| `GET /api/agents/{key}/dreaming/settings` | Returns `DreamingSettingsResponse` including `effective_timezone` and monotonic `version`. |
| `PUT /api/agents/{key}/dreaming/settings` | Updates opt-in toggle, bedtime/wake time, timezone, `web_curiosity_enabled`, or deferral with optimistic locking (`expected_version` → `409`) and plain-language schedule validation (`422`). |
| `GET /api/agents/{key}/dreaming/status` | Returns `DreamingStatusResponse`: live `phase`, `active_stage`, `next_bedtime_local`, `next_wake_local`, `queued_message_count`, and deferral/early-wake flags. |
| `POST /api/agents/{key}/dreaming/wake` | Interrupts active/paused dream runs (`reason="wake_early"`), persists `woken_early_until`, emits a `"startled"` sleep pet expression, and releases queued primary-chat messages. |
| `GET /api/agents/{key}/dreaming/journal` | Paginated `DreamJournalPage` (`status`, `limit`, `cursor`) of night summaries and highlights. |
| `GET /api/agents/{key}/dreaming/journal/{run_id}` | Detailed `DreamJournalEntry` for one night. |
| `GET /api/agents/{key}/dreaming/dataset` | Paginated `DreamDatasetPageResponse` filtered by `domain`, `category`, and `active_only`, with `counts_by_domain`. |
| `DELETE /api/agents/{key}/dreaming/dataset/{item_id}` | Removes one curated Dream Dataset item (`204`). |

`GET /api/agents/{key}/conversations/{conversation_id}/runs` (`ConversationRuns`) enriches each chat poll snapshot with `sleep_phase`, `wake_at`, `wake_at_local`, and `dreaming_stage` (degrading gracefully to `"awake"` on storage errors). The frontend (`Chat.tsx`, `agentRuns.ts`, `petExpression.ts`, `Pet.tsx`) uses these fields to drive stage-aware pet animations, prioritize the warm sleeping banner with **Wake up early** ahead of queued-run status, and trigger `"stretching"` (scheduled wake) or `"startled"` (early wake) reactions without interrupting active chat composition.
