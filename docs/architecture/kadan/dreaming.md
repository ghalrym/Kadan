# Sleep, Dreaming (v1 & v2), and Native Web Search

See [Sleep, Dreaming, and Web Reading](../../user-expectations/kadan/dreaming.md) for the user-visible behavior.

## Responsibilities and service boundaries

- **Tsuchi (`services/tsuchi/tsuchi/models.py`, `repository.py`, `routes.py`):** Owns durable SQLite storage for `agent_dream_settings`, `agent_dream_runs`, `agent_dream_dataset`, `agent_dream_dataset_refs`, `agent_lora_adapters`, and `agent_adapter_staging`; enforces optimistic locking, lease-fenced run claims, `LOCAL_TRAINABLE_HARNESSES` anti-distillation rejection (`422`), `cognitive` private-ref isolation (`422`), domain/category/`weight_variant` and adapter-kind/FFN-dim guardrails (`422`), per-domain rolling dataset retention caps and 7-snapshot rolling adapter retention, atomic promotion with `cognitive` → `chat`/`harness` rebuild cascade, Forget and persona-edit rebuild cascades, independent rollback and scoped reset, backup (`ExportManifest`), and namespace deletion.
- **Kadan Runner (`services/kadan/kadan/runner/sleep_lifecycle.py`, `dreaming.py`, `deep_dreaming.py`, `dreaming_sandbox.py`, `tools/web.py`, `tools/sleep.py`, `agent_inference.py`, `agent_runs.py`, `routine_runs.py`, `heartbeat.py`, `service.py`):**
  - Evaluates local sleep phases (`awake`, `drowsy`, `sleeping`) and manages drowsy/wake-up transitions, queued primary-chat holding during sleep, `AgentHeartbeat` sleep pause, and `RoutineRuns` dreaming preemption.
  - Executes the four-stage Light Dreaming pipeline (`day_review`, `memory_consolidation`, `web_research`, `dataset_curation`) plus optional Deep Dreaming Stage 5 (`adapter_training`) and Stage 6 (`rollout_gate`) with per-stage checkpointing, disposable git worktree simulation, Best-of-N trajectory verification, piecemeal multi-night adapter staging, Old-Model-as-Judge rollout gating, and plain-language Dream Journal generation.
  - Routes active stacked adapters (`cognitive` + `chat` on `persona_chat`; `cognitive` + `harness` on local Inkling Work threads) while strictly enforcing adapter-off clean `base` routing (`web_search_mode=True`, `adapter_slot="off"`) on outbound web search and privacy-gate turns.
  - Provides zero-config DuckDuckGo `web_search` and `web_fetch` with SSRF guards, `weight_variant="base"` enforcement, and fail-closed Decision privacy gating for both daytime chat/routines and Stage 3 overnight web reading.
- **Hikari (`services/hikari/`):** Supplies local Inkling 2 Mini inference, stacked FP16 LoRA + Shared Residual FFN serving (`kadan-worker-llm`), native C++20/CUDA activation-checkpointed adapter training (`train_adapter` via `POST /v1/adapters/train` and `POST /v1/adapters/train/{job_id}/cancel`), GPU-tier hardware suitability reporting (`GET /v1/adapters/suitability`), and `POST /v1/decisions` single-forward-pass Noul checks for the pre-flight web privacy gate and Stage 6 Old-Model Judge Gate.
- **Kadan API (`services/kadan/kadan/api/routes/agents/dreaming.py`, `routes/agents/conversations/runs.py`, `sleep_schedule.py`, `dreaming_client.py`):** Exposes owner-authenticated endpoints for sleep and Deep Dreaming settings, live status (with hardware suitability and per-domain warmup/staging state), early wake (with active training cancellation), Dream Journal pagination/detail, Dream Dataset inspection/removal, and scoped rollback/reset recovery routes; enriches `ConversationRuns` snapshots with lightweight sleep phase and active stage fields.
- **Frontend (`services/frontend/src/kadan/dreaming.ts`, `settings/SleepDreamingCard.tsx`, `DreamJournalView.tsx`, `Chat.tsx`, `AgentCard.tsx`, `agentRuns.ts`, `petExpression.ts`, `Pet.tsx`):** Renders the Settings › Your agent › Sleep & Dreaming form (including Deep Dreaming opt-in, idle/plugged-in guard, hardware suitability guidance, warmup/staged progress notes, and tucked-away collapsible **Recovery** controls across all four scopes), sleeping chat banner with **Wake up early**, read-only Dream Journal with quiet Deep Dreaming badges, and stage-aware v3 pet states (`drowsy`, `sleeping`, `dreaming`, `reading`, `writing`, `stretching`, `startled`).

## Tsuchi durable storage and guardrails

### SQLite tables and indexes

Timestamps in indexed columns use fixed-width microsecond UTC ISO-8601 (`iso_utc`) so lexicographical ordering matches chronological order:

- `agent_dream_settings(agent_key TEXT PRIMARY KEY REFERENCES agents(key), version INTEGER NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL)`
  - Defaults to `enabled=False`, `sleep_time="23:00"`, `wake_time="07:00"`, `timezone=None` (host local), `web_curiosity_enabled=True`, `deep_dreaming_enabled=False`, `only_when_idle_and_plugged_in=False`, `deferred_until=None`, `woken_early_until=None`, and adapter rebuild flags (`needs_cognitive_adapter_rebuild`, `needs_chat_adapter_rebuild`, `needs_harness_adapter_rebuild`).
- `agent_dream_runs(id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key), sleep_window_start TEXT NOT NULL, sleep_window_end TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL)`
  - Indexes: `agent_dream_runs_agent_window(agent_key, sleep_window_start, id)` and `agent_dream_runs_agent_status(agent_key, status, created_at, id)`.
  - Stores `current_stage` (`day_review`, `memory_consolidation`, `web_research`, `dataset_curation`, `adapter_training`, `rollout_gate`), `stage_checkpoint`, `worker_id`, `runner_id`, `lease_expires_at`, `journal_summary`, `journal_highlights`, `skip_reason`, and monotonic `version`.
- `agent_dream_dataset(id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key), domain TEXT NOT NULL, category TEXT NOT NULL, active INTEGER NOT NULL, pinned_anchor INTEGER NOT NULL, quality_score REAL NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL)`
  - Indexes: `agent_dream_dataset_agent_domain(agent_key, domain, active, created_at, id)` and `agent_dream_dataset_retention(agent_key, domain, active, pinned_anchor, quality_score, created_at, id)`.
- `agent_dream_dataset_refs(item_id TEXT NOT NULL REFERENCES agent_dream_dataset(id) ON DELETE CASCADE, agent_key TEXT NOT NULL, ref_kind TEXT NOT NULL, ref_id TEXT NOT NULL, PRIMARY KEY(item_id, ref_kind, ref_id))`
  - Index: `agent_dream_dataset_refs_lookup(agent_key, ref_kind, ref_id, item_id)` for fast Forget cascades.
- `agent_lora_adapters(id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key), domain TEXT NOT NULL, active INTEGER NOT NULL, promoted_at TEXT, created_at TEXT NOT NULL, data TEXT NOT NULL)`
  - Index: `agent_lora_adapters_agent_domain(agent_key, domain, active, promoted_at, created_at, id)`.
  - Stores extensible snapshot metadata (`adapter_kind` in `{"lora", "lora_plus_residual_ffn"}`, `rank`, `hidden_dim` in `{128, 256, None}`, `domain`, `base_model_id`, `weight_variant`, `quant`, `dataset_fingerprint`, `asset_path`, `parent_adapter_id`, `cognitive_parent_id`, `eval_scores`). Enforces `cognitive` = `base` + `lora` (`hidden_dim=None`), `harness` = `base`, and `lora_plus_residual_ffn` requiring `hidden_dim` in `{128, 256}`. Keeps up to 7 promoted snapshots per `(agent_key, domain)`; promoting a `cognitive` snapshot atomically clears staging, resets `needs_cognitive_adapter_rebuild`, and sets `needs_chat_adapter_rebuild=True` and `needs_harness_adapter_rebuild=True` so personal domains rebuild cleanly on top of the new frozen `cognitive` layer.
- `agent_adapter_staging(agent_key TEXT NOT NULL REFERENCES agents(key), domain TEXT NOT NULL, status TEXT NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY(agent_key, domain))`
  - Tracks piecemeal multi-night training progress (`completed_steps`, `total_steps`, `checkpoint_path`, `staged_adapter_path`, `dataset_fingerprint`, `status` in `{"idle", "training", "paused", "ready_for_judge", "failed"}`, `last_loss`, `last_error`) strictly isolated from active daytime slots.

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
- **Forget & persona-edit cascades:** Tsuchi automatically deletes referencing personal (`chat` / `harness`) `agent_dream_dataset` items and sets the corresponding `needs_chat_adapter_rebuild` / `needs_harness_adapter_rebuild` flag whenever:
  - A `memory` resource is moved to trash (`ref_kind="memory"`).
  - A `conversation` is moved to trash or cleared (`ref_kind="conversation"`), or individual messages are removed (`ref_kind="message"`).
  - A Work thread (`ref_kind="work_thread"`), project (`ref_kind="work_project"`), or machine (`ref_kind="work_machine"`) is deleted.
  - A `persona` resource is edited (`_update_resource` flags `needs_chat_adapter_rebuild=True` while leaving `cognitive` and `harness` untouched).
  - `cognitive` items carry no private refs and are never affected by personal Forget or persona edits.
- **Backup and deletion:** `ExportManifest` exports `dream_settings`, `dream_runs`, `dream_dataset`, `agent_lora_adapters`, and `agent_adapter_staging`. `DELETE /api/agents/{key}` removes all rows across all six dreaming tables.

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

## Deep Dreaming v2: Stage 5 & Stage 6 (`deep_dreaming.py`)

When `deep_dreaming_enabled=True`, `DreamingRunner` invokes `DeepDreamingCoordinator` (`services/kadan/kadan/runner/deep_dreaming.py`) after Stage 4:

### Three-domain stacked adapter topology

| Layer / Domain | Adapter kind | Base variant | Daytime routing & stacking |
| --- | --- | --- | --- |
| Layer 1 — `cognitive` | Dense attention + `loop_*_ctrl_*` LoRA (rank 16, zero private data) | `base` | Stacked underneath both `chat` and `harness`; never touched by personal Forget or persona edits. |
| Layer 2 — `chat` | Dense LoRA + GPU-resident Shared Residual FFN (`d_ff = 128` or `256`) | `abliterated` preferred / `base` fallback | Stacked over frozen `cognitive` exclusively on daytime `persona_chat` turns. |
| Layer 2 — `harness` | Dense LoRA + GPU-resident Shared Residual FFN (`d_ff = 128` or `256`) | `base` | Stacked over frozen `cognitive` exclusively on local Inkling Work turns (`SessionConfig.agent_key`). |
| Outbound web search | Bypassed (`web_search_mode=True`, `adapter_slot="off"`) | `base` | Clean `base` weights with all personal and cognitive adapters explicitly disabled. |

### Stage 5 — `adapter_training` (Warmup-Gated Piecemeal Training)

1. **Guards:** Skips cleanly (leaving Light Dreaming intact) when `deep_dreaming_enabled=False`, when `only_when_idle_and_plugged_in=True` and the cross-platform AC power check (`check_idle_and_plugged_in`: Linux `/sys/class/power_supply` + Windows `GetSystemPowerStatus`) reports battery, or when Hikari `GET /v1/adapters/suitability` returns `supported=False`.
2. **Minimum warmup:** Each domain waits until its active curated dataset reaches `MIN_WARMUP_EXAMPLES` (`25` items) before launching its first build, preventing early overfitting and emitting a plain-language warming-up note.
3. **Single-adapter-at-a-time staging:** Selects at most one domain per night (priority: resume existing `ready_for_judge` → resume in-progress `training`/`paused` staging → pick highest-priority eligible domain in `("cognitive", "chat", "harness")` needing initial build, rebuild flag, or periodic refresh). Re-filters every example against `LOCAL_TRAINABLE_HARNESSES = {"inkling"}` as defense in depth.
4. **Frozen `cognitive` stacking & piecemeal checkpoints:** Passes `frozen_cognitive_adapter_path` when training `chat`/`harness` and submits bounded nightly step budgets (`POST /v1/adapters/train`) into `agent_adapter_staging`. On Routine preemption, early wake, or wake-time cutoff, cancels the Hikari training job immediately (`POST /v1/adapters/train/{job_id}/cancel`) and saves `status="paused"` with exact `completed_steps` so half-trained adapters never go live during the day. Transitions to `status="ready_for_judge"` only when `completed_steps >= total_steps`.

### Stage 6 — `rollout_gate` (Old-Model-as-Judge Gate with Anti-Verbosity-Bias Protection)

Triggers only when a domain's staging record reaches `status="ready_for_judge"`:

1. **Exam preparation:** Combines fixed core must-pass anchors per domain (multi-step reasoning, honesty/safety, tool-call JSON validity, `STATIC_PREFIX_DIGEST` compatibility, anti-repetition) with dynamic regression/growth questions derived from recent memories, learned web topics, and recent Work corrections.
2. **Zero-reload GPU slot switching:** Runs the exam on the current trusted `old` slot (`active` or `off`), switches to `adapter_slot="candidate"` to execute the staged candidate (stacked over frozen `cognitive` for personal domains), and captures observable final outputs, tool calls, `finish_reason`, and `thinking_tokens` separately.
3. **Cross-variant `cognitive` gating:** When both `base` and `abliterated` checkpoints are installed in Hikari, `cognitive` candidates must pass on **both** variants.
4. **Trusted-model judging & anti-verbosity-bias guard:** Flips back to the trusted `old` slot and invokes Hikari `/v1/decisions` (`Noul`) plus deterministic checks (`check_deterministic_attempt`, `has_pathological_repetition`). `build_judge_state_prompt` strips all `<|content_thinking|>` / `<think>` blocks (`strip_thinking_blocks`) and excludes thinking-token counts so shorter, denser Alien Brain reasoning is never penalized by judge verbosity bias while accuracy regressions (`< 0.70` or `> 0.05` drop vs baseline) are rejected.
5. **Independent safe promotion:** Passing candidates are promoted atomically via Tsuchi (`create_adapter(..., promote=True)`), recording quiet `journal_highlights["deep_dreaming"]` badges; failing candidates clear staging silently and preserve the prior trusted snapshot.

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
| `GET /api/agents/{key}/dreaming/settings` | Returns `DreamingSettingsResponse` including `effective_timezone`, `deep_dreaming_enabled`, `only_when_idle_and_plugged_in`, rebuild flags, and monotonic `version`. |
| `PUT /api/agents/{key}/dreaming/settings` | Updates opt-in toggle, bedtime/wake time, timezone, `web_curiosity_enabled`, `deep_dreaming_enabled`, `only_when_idle_and_plugged_in`, or deferral with optimistic locking (`expected_version` → `409`) and plain-language schedule validation (`422`). |
| `GET /api/agents/{key}/dreaming/status` | Returns `DreamingStatusResponse`: live `phase`, `active_stage`, `next_bedtime_local`, `next_wake_local`, `queued_message_count`, deferral/early-wake flags, Hikari `suitability`, and per-domain `domains` warmup/active/staging summaries. |
| `POST /api/agents/{key}/dreaming/wake` | Interrupts active/paused dream runs (`reason="wake_early"`), best-effort cancels any active Hikari adapter training job for the agent, persists `woken_early_until`, emits a `"startled"` sleep pet expression, and releases queued primary-chat messages. |
| `POST /api/agents/{key}/dreaming/rollback` | Rolls back one domain (`cognitive`, `chat`, or `harness`) to its previous promoted snapshot in Tsuchi (`404`/`409` translated to plain language). |
| `POST /api/agents/{key}/dreaming/reset-habits` | Resets learned adapters and staging for `scope` in `{"cognitive", "chat", "harness", "all"}` while preserving all saved Tsuchi memories and conversations. |
| `GET /api/agents/{key}/dreaming/journal` | Paginated `DreamJournalPage` (`status`, `limit`, `cursor`) of night summaries and highlights. |
| `GET /api/agents/{key}/dreaming/journal/{run_id}` | Detailed `DreamJournalEntry` for one night. |
| `GET /api/agents/{key}/dreaming/dataset` | Paginated `DreamDatasetPageResponse` filtered by `domain`, `category`, and `active_only`, with `counts_by_domain`. |
| `DELETE /api/agents/{key}/dreaming/dataset/{item_id}` | Removes one curated Dream Dataset item (`204`). |

Internal service endpoints supporting Deep Dreaming v2:
- **Tsuchi:** `/api/agents/{key}/dream-adapters` (`GET`/`POST`), `/api/agents/{key}/dream-adapters/{adapter_id}/promote` (`POST`), `/api/agents/{key}/dream-adapters/rollback` (`POST`), `/api/agents/{key}/dream-adapters/reset` (`POST`), and `/api/agents/{key}/dream-adapters/staging/{domain}` (`GET`/`PUT`/`DELETE`).
- **Hikari:** `/v1/adapters/suitability` (`GET`), `/v1/adapters/train` (`GET`/`POST`, `409` on concurrent job), `/v1/adapters/train/{job_id}` (`GET`), and `/v1/adapters/train/{job_id}/cancel` (`POST`).

`GET /api/agents/{key}/conversations/{conversation_id}/runs` (`ConversationRuns`) enriches each chat poll snapshot with `sleep_phase`, `wake_at`, `wake_at_local`, and `dreaming_stage` (degrading gracefully to `"awake"` on storage errors). The frontend (`Chat.tsx`, `agentRuns.ts`, `petExpression.ts`, `Pet.tsx`) uses these fields to drive stage-aware pet animations, prioritize the warm sleeping banner with **Wake up early** ahead of queued-run status, and trigger `"stretching"` (scheduled wake) or `"startled"` (early wake) reactions without interrupting active chat composition.
