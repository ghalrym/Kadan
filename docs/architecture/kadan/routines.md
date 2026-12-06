# Agent Routines and Heartbeat

See [Routines and Heartbeat](../../user-expectations/kadan/routines.md) for the user-visible behavior.

## Responsibilities and service boundaries

- **Tsuchi (`services/tsuchi/tsuchi/models.py`, `repository.py`, `routes.py`, `routine_schedules.py`):** Owns durable SQLite storage for `agent_routines`, `agent_routine_runs`, and `agent_heartbeat_state`; enforces optimistic locking, atomic `trigger_routine` anti-overlap and one-time removal, `claim_routine_run` lease fencing, unconsumed event requeue, keyset pagination, backup/export (`ExportManifest`), and namespace deletion; holds ephemeral in-memory heartbeat pulse TTLs.
- **Kadan Runner (`services/kadan/kadan/runner/routine_scheduler.py`, `routine_runs.py`, `heartbeat.py`, `tools/routines.py`, `service.py`):** Runs three background loops for runner-assigned agents: `RoutineScheduler` (evaluating due routines, catch-up grace windows, and `only_when_idle`), `RoutineRuns` (claiming and executing isolated background runs with primary-chat bridge tools and autonomous handoffs), and `AgentHeartbeat` (always-on 1-minute local Decision check with global interactive suppression, cooldown, and ephemeral pet pulse).
- **Hikari (`services/hikari/`):** Supplies local Inkling 2 Mini inference: `POST /v1/decisions` single-forward-pass Noul scoring for Heartbeat (preserving active chat KV cache), `priority="background"` `/v1/chat/completions` for routine runs, and `/v1/images/generations` with `x-kadan-request-id` cancellation for routine-launched image jobs.
- **Kadan API (`services/kadan/kadan/api/`: `routes/agents/routines.py`, `routes/agents/conversations/runs.py`, `routine_schedules.py`, `routines_client.py`):** Exposes owner-authenticated public routes for routine CRUD, run audit logs, stop/acknowledge controls, and heartbeat status; sanitizes audit transcripts and error details; enriches `ConversationRuns` snapshots with graceful heartbeat and unread-failure fields.
- **Frontend (`services/frontend/src/kadan/Sidebar.tsx`, `NewRoutineView.tsx`, `RoutineForm.tsx`, `RoutineDetailView.tsx`, `RoutineRunView.tsx`, `routines.ts`, `App.tsx`, `Chat.tsx`):** Renders the **Threads / Routines** sidebar toggle and shelves, **Work thread / Routine** creator toggle, detail and read-only audit views, cursor-preserving Settled pagination, adaptive polling, and idle pet heartbeat pulse mood priority.

## Tsuchi storage schema and contracts

### SQLite tables and indexes

All timestamps stored in indexed SQLite columns are formatted via `iso_utc` as fixed-width microsecond UTC ISO-8601 strings so lexicographical SQLite comparisons match chronological ordering exactly:

- `agent_routines(id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key), next_run_at TEXT NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL)`
  - Indexes: `agent_routines_agent_next(agent_key, next_run_at, id)` and `agent_routines_next(next_run_at, id)`.
- `agent_routine_runs(id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key), source TEXT NOT NULL, routine_id TEXT, idempotency_key TEXT, status TEXT NOT NULL, error_seen_at TEXT, created_at TEXT NOT NULL, finished_at TEXT, updated_at TEXT NOT NULL, data TEXT NOT NULL, UNIQUE(agent_key, idempotency_key))`
  - Indexes: `agent_routine_runs_agent_status(agent_key, status, created_at, id)`, `agent_routine_runs_agent_routine(agent_key, routine_id, created_at)`, `agent_routine_runs_agent_settled(agent_key, finished_at, created_at, id)`, and `agent_routine_runs_unread_failed(agent_key, status, error_seen_at)`.
- `agent_heartbeat_state(agent_key TEXT PRIMARY KEY REFERENCES agents(key), updated_at TEXT NOT NULL, data TEXT NOT NULL)`

### Ephemeral heartbeat pulse TTL

`services/tsuchi/tsuchi/routes.py` keeps transient pet-pulse state strictly in memory (`heartbeat_pulses: dict[str, datetime]` guarded by `heartbeat_pulse_lock`) rather than writing to SQLite on every pulse:

- `PUT /api/agents/{key}/heartbeat/pulse` sets or clears an expiry (`ttl_seconds` in `1..60`, default `15`; `AgentHeartbeat` passes `6` seconds) and prunes expired entries.
- `GET /api/agents/{key}/heartbeat` and `PUT /api/agents/{key}/heartbeat` project live `pulsing` and `pulse_until` onto `AgentHeartbeatState` via `with_heartbeat_pulse`.
- Pulses are cleared immediately on `clear_pulse=True`, on `pulsing=False`, on expiry, and on `DELETE /api/agents/{key}`.

### Keyset pagination and optimistic locking

- `GET /api/agents/{key}/routine-runs` supports `bucket` (`"running"` or `"settled"`), `routine_id`, `status`, `source`, `q`, `limit` (`1..200`, default `50`), `offset` (`0..1_000_000`), and keyset `cursor` (rejecting `cursor` combined with `offset > 0` with HTTP `422`).
- Ordering and cursor encoding:
  - `bucket="running"`: ascending `(created_at, id)` with cursor fields `{d: "asc", c, i}`.
  - `bucket="settled"` (and unfiltered): descending `(COALESCE(finished_at, created_at), created_at, id)` with cursor fields `{d: "desc", s, c, i}`.
  - Cursors are URL-safe base64 JSON strings validated for direction, field set, aware timestamps, and UUID syntax (`422` on malformed or mismatched cursors).
- Every `RoutineRunPage` includes `unread_failed_count` (`status = 'failed' AND error_seen_at IS NULL`).
- `AgentRoutine` and `RoutineRun` carry monotonic `version` counters; `PUT /api/agents/{key}/routines/{routine_id}`, `PUT /api/agents/{key}/routine-runs/{run_id}`, and optional `expected_version` checks on `DELETE` and `trigger` fail with HTTP `409` on mismatch.

### Trigger, claim, update, and event contracts

- **`POST /api/agents/{key}/routines/{routine_id}/trigger` (`trigger_routine`):**
  - Checks `idempotency_key` first (returning the existing run if it matches `source="routine"` and `routine_id`, or `409` on conflict).
  - Enforces optional `expected_version` and `only_if_due` (`triggered=False, skipped_reason="not_due"`).
  - Performs an atomic anti-overlap check for any existing `queued` or `running` run for the same `(agent_key, routine_id)`. If active, returns `triggered=False, skipped_reason="already_running"` and, when `advance_on_skip=True` on a due recurring routine, advances `next_run_at` to the next future occurrence.
  - Enqueues a new `queued` `RoutineRun` snapshotting `title` and `instructions`. In the same SQLite write transaction, one-time schedules (`once_exact`, `once_timer`) delete the `agent_routines` row (`routine=None`), while recurring schedules advance `next_run_at` and record `last_run_at`.
- **`POST /api/runners/{runner_id}/routine-runs/claim` (`claim_routine_run`):**
  - Verifies the runner's `worker_id` and unexpired infrastructure lease (`409` if ownership changed or the agent is not assigned to the runner).
  - Scans `queued` and `running` runs across the runner's assigned agents in `(created_at ASC, id ASC)` order, skipping any `routine_id` that already has a live (unexpired-lease) `running` run.
  - Claims the oldest queued or lease-expired run, setting `status="running"`, `runner_id`, `worker_id`, `lease_expires_at` (`lease_seconds` `5..300`, default `60`), `started_at`, and incrementing `version`.
- **`PUT /api/agents/{key}/routine-runs/{run_id}` (`update_routine_run`):**
  - Validates worker/runner lease ownership (`_owned_routine_run`), `expected_version`, append-only transcript immutability (max `2000` entries), lease expiry within five minutes, and single live active run per `routine_id`.
  - Marks `consume_event_ids` with `consumed_at = now`.
  - **Unconsumed event requeue:** If the caller requests `status="completed"` while any event in `next_events` still has `consumed_at is None`, Tsuchi transitions the run to `status="queued"` (clearing `runner_id`, `worker_id`, `lease_expires_at`, and `finished_at`) rather than `completed` so follow-up events arriving concurrently with completion are guaranteed to be processed.
- **`POST /api/agents/{key}/routine-runs/{run_id}/events` (`enqueue_routine_run_event`):**
  - Idempotent by event `id` or `idempotency_key` (`409` on payload mismatch, cancelled/failed target run, or `200`-event / `2000`-transcript-entry limits).
  - Appends both a `RoutineRunEvent` and a `RoutineObservationEntry(role="event", name=f"{kind}_event")`. If the run was already `completed`, wakes it atomically back to `status="queued"` and clears `finished_at` and lease fields.
- **Additional Tsuchi endpoints:**
  - `GET /api/runners/{runner_id}/due-routines`: joins `agent_routines` with `runner_assignments` for `next_run_at <= due_before`.
  - `POST /api/agents/{key}/routine-runs`: creates `source="heartbeat"` (or direct) runs with `UNIQUE(agent_key, idempotency_key)` deduplication.
  - `POST /api/agents/{key}/routine-runs/{run_id}/primary-chat-deliveries`: lease-fenced idempotent recording of `posted_to_primary_chat = True` and `primary_chat_message_ids`.
  - `POST /api/agents/{key}/routine-runs/{run_id}/stop`: cancels a queued/running run and clears its lease.
  - `POST /api/agents/{key}/routine-runs/{run_id}/acknowledge`: sets `error_seen_at` on a failed run (`409` if not failed).
- **Run now (Kadan API `POST /api/agents/{key}/routines/{routine_id}/run-now`):** Calls Tsuchi `trigger_routine` with a unique `routine:{id}:manual:{uuid}` idempotency key, `trigger_reason="Run now"`, `scheduled_for=now`, the routine's current `next_run_at` (so a recurring schedule is unchanged), its `expected_version`, and `advance_on_skip=False`. It returns the queued `RoutineRunSummary` with `202`; the runner's `RoutineRunExecutor` claims it on its next poll. An active run for the same routine yields `409 already_running` instead of a second run, matching scheduled triggers. One-time routines are removed by the trigger, as they are when they fire on schedule.
- **Ownership handoff, backup, and deletion:**
  - Runner handoff (`_expire_agent_runs`) expires active `agent_routine_runs` leases alongside `agent_runs`.
  - `ExportManifest` includes `agent_routines`, `agent_routine_runs`, and `heartbeat_state`.
  - `DELETE /api/agents/{key}` removes all rows from `agent_routine_runs`, `agent_routines`, and `agent_heartbeat_state` and clears the in-memory heartbeat pulse.

## Schedule math, timezone parity, DST, fuzzy jitter, and catch-up

Schedule models (`RoutineSchedule`, discriminated on `kind`) and calculations live in `services/kadan/kadan/api/routine_schedules.py` and `services/tsuchi/tsuchi/routine_schedules.py`:

- **Schedule kinds and cadences:**
  - `once_exact`: `local_datetime` (`YYYY-MM-DDTHH:MM[:SS]`) + optional IANA or `±HH:MM` `timezone`.
  - `once_timer`: `duration_seconds` (`1..31_536_000`) + resolved `run_at` UTC timestamp.
  - `recurring_fixed` / `recurring_fuzzy` (`jitter_minutes` `1..180`, default `10`): `cadence` in `interval` (`interval_minutes` `1..43200`), `daily`, `weekdays` (Mon–Fri), `weekly` (`weekdays` ISO `0=Monday..6=Sunday`), or `monthly` (`day_of_month` `1..31`, clamped to `calendar.monthrange(year, month)[1]` in shorter months).
- **Windows and Linux `tzdata` parity:** `tzdata` is pinned in `services/tsuchi`, `services/kadan`, and `services/api` so `zoneinfo.ZoneInfo` resolves IANA zones identically on Windows and Linux. `local_timezone_name()` resolves host local timezone in order: `TZ` env var → `datetime.now().astimezone().tzinfo.key` → Windows Registry `TimeZoneKeyName` mapped via `_WINDOWS_TZ_TO_IANA` on `win32` (or `/etc/localtime` realpath / `/etc/timezone` on POSIX) → fixed `±HH:MM` offset fallback.
- **DST behavior:** Calendar schedules construct wall-clock datetimes with `ZoneInfo` (`datetime(year, month, day, hour, minute, tzinfo=tz)`) and convert to UTC, preserving local wall time across spring-forward and fall-back transitions. `interval` and `once_timer` advance by pure UTC `timedelta`.
- **Fuzzy jitter without cycle skipping:** `recurring_fuzzy` draws uniformly in `[-jitter_seconds, +jitter_seconds]` using `secrets.SystemRandom`.
  - For calendar cadences, when `previous_scheduled_for` is provided, `reference = max(current, previous_scheduled_for + timedelta(minutes=jitter_minutes))`. Advancing from `previous_scheduled_for + jitter` prevents an early-jittered run from firing twice in the same day/week/month cycle, while taking `max(current, ...)` avoids pushing `current` past the next cycle during late catch-up. Any jittered candidate `<= current` clamps to `max(base, current + 1s)`.
  - For `interval` cadences, `effective_jitter = min(jitter_seconds, max(0, int((base - current).total_seconds()) - 1))` guarantees the next fire stays strictly in the future.
- **Missed-run catch-up and grace window:**
  - `recurring_grace_window(schedule)` returns `timedelta(hours=2)` for calendar cadences and `min(timedelta(hours=2), timedelta(seconds=(interval_minutes * 60) / 2))` for `interval` cadences.
  - `format_lateness_trigger_reason(lateness)` emits `"scheduled"` below 120 seconds and `"late_catchup:<minutes>m"` at `>= 120` seconds (injected into the routine task prompt so the agent naturally acknowledges delays).
  - One-time routines always catch up once immediately with delay context. Recurring routines catch up at most once if `lateness <= grace`; stale recurring occurrences (`lateness > grace`) advance directly to the next future fire time without stacking.

## RoutineScheduler and isolated RoutineRuns executor

### RoutineScheduler (`services/kadan/kadan/runner/routine_scheduler.py`)

- Polls `GET /api/runners/{runner_id}/due-routines` every `5` seconds (`SCHEDULER_POLL_SECONDS`), plus immediate wakeup via `scheduler.wakeup` when routines are created or updated.
- Evaluates the catch-up grace window first, then checks `only_when_idle` when enabled. `_is_agent_busy` caches lookups per tick and treats an agent as busy if any of the following is active:
  1. Active chat or routine image generation (`GET /api/image-jobs?active=true` or in-flight `ImageJobs.routine_tasks`).
  2. Active or queued primary chat run for `agent_key` (`GET /api/agent-runs`).
  3. Active or queued routine run for `agent_key` (`bucket="running"`).
  4. Active Work run (`GET /api/work/runs?active_only=true`, status in `queued`/`preparing`/`running`/`waiting`) whose `WorkThread.origin_agent_key` is `None` (user-launched) or equals `agent_key`.
- When busy, recurring `only_when_idle` routines advance past the skipped occurrence; one-time `only_when_idle` routines stay pending for a future tick.
- Triggers due routines with deterministic `idempotency_key=f"routine:{routine.id}:{scheduled_for.isoformat()}"`, `expected_version`, `advance_on_skip=True`, and `only_if_due=True`, then signals `routine_runs.wakeup` and marks the agent busy for the remainder of the tick.

### RoutineRuns (`services/kadan/kadan/runner/routine_runs.py`)

- Claims runs every `1` second (`CLAIM_POLL_SECONDS`) up to `MAX_CONCURRENT_ROUTINE_RUNS = 4`, executing each run in an isolated LangGraph `StateGraph` (`prepare -> model <-> tool`) while a background `renew_lease` task refreshes the 60-second lease every 10 seconds.
- Uses a per-run `asyncio.Lock` and retries HTTP `409` version conflicts on `update_routine_run` up to `WRITE_ATTEMPTS` when a concurrent `POST .../events` bumps `version`, while immediately aborting on `lease_lost` (cancellation or ownership handoff).
- **Inference and quiet-by-default transcript:** Calls `AgentInference.call_step` with `priority="background"`, conversation key `f"kadan:routine:{run.agent_key}:{run.id}"`, `task_class="persona_chat"` when abliterated weights are available, conversational sampling + DRY defaults (`temperature=0.9`, `top_p=1.0`, `min_p=0.0`, `presence_penalty=0.2`, `dry_multiplier=0.8`, `dry_base=1.75`, `dry_allowed_length=2`), and the shared `MAX_COMMANDS`, `MAX_ARGUMENT_CORRECTIONS`, `MAX_ERROR_RETRIES`, and `MAX_CONTEXT` limits. When a scheduled routine (`routine_id is not None`) has prior settled runs that posted to primary chat, `RoutineRuns.context()` injects up to three recent excerpts as a bounded `recent_routine_deliveries` observation so recurring routines avoid repeating earlier phrasing without modifying the cached static system prefix. Plain assistant text with no tool call is appended only to `run.transcript` and finishes the run without posting to primary chat.
- **Tool surface and primary-chat bridge (`services/kadan/kadan/runner/tools/routines.py`):**
  - Excludes primary-chat-bound `send_message`, `read_conversation_history`, and `search_conversation_history` (conversely, `AgentRuns` excludes routine tools from Group Chat runs).
  - Adds `ROUTINE_ONLY_TOOLS` (`send_to_primary_chat`, `read_primary_chat_recent`, `read_primary_chat_history`, `search_primary_chat_history`) alongside `SHARED_TOOLS` (`list_routines`, `create_routine`, `update_routine`, `cancel_routine`, `list_routine_runs`, `read_routine_run`) and the standard memory, persona, workspace, Work, T3/MCP, image, and app-update tools.
  - `send_to_primary_chat` derives a deterministic `message_id = uuid5(run.id, f"primary-chat:{action_id}")`, deduplicates against existing primary-chat messages across 409 version-conflict retries, and records delivery via `POST .../primary-chat-deliveries`.
- **Autonomous Work, T3 Code, and image handoffs:**
  - Routine runs set `origin_conversation_id = ROUTINE_RUN_ORIGIN_CONVERSATION_ID` (`UUID("00000000-0000-4000-8000-000000000001")`) and `origin_run_id = run.id`.
  - **Native Work:** `work_thread_launch` injects `model_options={"permission_mode": "full_auto"}` when called from a routine run. `WorkRunner` detects `ROUTINE_RUN_ORIGIN_CONVERSATION_ID` and posts `kind="work"` events to `/api/agents/{key}/routine-runs/{origin_run_id}/events` with `serialize_routine_event_content` (clamped `<= 20,000` chars) and wakes `routine_runs`.
  - **T3 Code MCP:** `execute_mcp_tool` in `mcp_runtime.py` injects `runtimeMode="full-access"` on `t3_thread_launch` for routine origins when unset and supported by the tool schema. `T3ThreadEvents._queue_event` detects `ROUTINE_RUN_ORIGIN_CONVERSATION_ID` and routes `kind="t3"` events to `.../routine-runs/{origin_run_id}/events`.
  - **Routine images:** `ImageJobs.submit_routine_image` (`image_jobs.py`) posts to Hikari `/v1/images/generations` with `x-kadan-request-id: uuid5(job_id, "request")`, validates and uploads the PNG to Tsuchi with deterministic `asset_id = uuid5(job_id, "image")`, polls the parent routine run for terminal `cancelled`/`failed` status to cancel in-flight Hikari generation via `asyncio.shield(self.cancel_image_request(request_id))`, and posts `kind="image"` completion/failure events to `.../routine-runs/{routine_run_id}/events`.
- **Deterministic terminal failure heads-up:** `handle_failure` delivers an idempotent plain-language message (`message_id = uuid5(run.id, "routine_failure_heads_up")`) to primary chat before saving `status="failed"` with `error`.

## AgentHeartbeat 1-minute Decision loop

`AgentHeartbeat` (`services/kadan/kadan/runner/heartbeat.py`) is started unconditionally in `services/kadan/kadan/runner/service.py` for `runner.assigned_keys`:

- **Cadence and thresholds:**
  - Interval: `60s` default (`KADAN_HEARTBEAT_INTERVAL_SECONDS`), checked against persisted `last_heartbeat_at` with an internal poll ceiling of `10s`.
  - Post-wake cooldown: `900s` (15 minutes) default (`KADAN_HEARTBEAT_COOLDOWN_SECONDS`), persisted durably via `last_wake_at` and anchored to `max(last_wake_at, latest_settled_heartbeat.finished_at)` so long-running wake runs still enforce a full 15-minute cooldown after completion. During cooldown, ticks record `last_heartbeat_at` and `last_decision_reason="cooldown"` without calling Hikari Decisions or pulsing the pet.
  - Ephemeral pet pulse: `HEARTBEAT_PULSE_TTL_SECONDS = 6`.
  - Wake thresholds: `should_wake >= 0.75` (`HEARTBEAT_WAKE_THRESHOLD`); wake category selected from `has_pending_followup`, `has_authorized_proactive_work`, and `should_check_in` (defaulting to `check_in` if the highest category score is `< 0.50`).
- **Global interactive, image-generation, and local-Work suppression and safe preemption:**
  - Before evaluating any agent, `tick()` requires Hikari `inference_status().state == "ready"`, zero active or queued interactive chat runs globally across `GET /api/agent-runs`, zero active chat or routine image jobs (`GET /api/image-jobs?active=true` and `ImageJobs.routine_tasks`), and zero actively running local `inkling` Work threads without pending user requests (`GET /api/work/threads`) so Heartbeat does not compete with interactive chat, image generation, or local coding runs for GPU memory or throughput.
  - `_evaluate_agent()` re-checks `_active_chat_agent_keys()`, `_has_active_image_jobs()`, and `_has_active_local_work()` immediately after `evaluate_decisions()` returns so interactive chat, image generation, or local Work starting mid-evaluation cancels any wake-up and clears the pulse.
  - `AgentRunner`, `AgentRuns`, and `ImageJobs` invoke `heartbeat.preempt()` when interactive chat or image generation starts, cancelling any in-flight evaluation task and scheduling best-effort pulse clearing for live idle pulses without duplicating cleanup on a task that is already cancelling.
- **Bounded newest-first state snapshot (`build_heartbeat_state_snapshot`):**
  - Strictly bounded to `<= 7000` characters (`MAX_HEARTBEAT_STATE_CHARS`; `AgentInference.evaluate_decisions` enforces `<= 7500` state chars and `<= 15800` serialized JSON chars to stay inside Hikari's 8000 / 16000 limits).
  - Contains six budgeted sections:
    1. **Time & Activity:** Local weekday/time/timezone, elapsed time since last user message, late-night quiet-hours cue (`23:00–06:59` local unless user chatted within `20` minutes), and time since last heartbeat wake-up.
    2. **Core Memories & Standing Clearances** (`<= 1350` chars).
    3. **Primary Chat:** Compacted summary (`<= 900` chars) plus up to `6` recent messages (`<= 1200` chars, `240`-char excerpts) joined newest-first via `_join_bounded_recent_section` so the latest turns are never truncated away.
    4. **Work Threads** (`<= 900` chars, up to `6`, active and pending-request threads sorted first).
    5. **Upcoming Scheduled Routines** (`<= 900` chars, up to `8`, preventing Heartbeat from duplicating scheduled work).
    6. **Recent Settled Routine & Heartbeat Runs** (`<= 900` chars, up to `6`).
- **Single-forward-pass evaluation and wake-up:**
  - Calls Hikari `POST /v1/decisions` with the four `Noul` questions in one forward pass, leaving the active chat KV cache untouched.
  - Below `0.75`: records `last_heartbeat_at` and `"quiet (should_wake=...)"` in `agent_heartbeat_state`; creates no `RoutineRun`.
  - At or above `0.75`: creates a `RoutineRun` with `source="heartbeat"`, `routine_id=None`, category-specific `trigger_reason` (`heartbeat:followup`, `heartbeat:proactive_work`, `heartbeat:check_in`), and deterministic per-minute `idempotency_key=f"heartbeat:{agent_key}:{YYYYMMDDTHHMMZ}"` so duplicate ticks cannot double-enqueue, records `last_wake_at`, and wakes `RoutineRuns`.

## Public Kadan API, snapshot enrichment, and sanitization

All endpoints in `services/kadan/kadan/api/routes/agents/routines.py` enforce `Depends(require_owner_auth)` (owner session cookie + CSRF origin validation on remote state-changing requests; trusted loopback / desktop host token locally) and verify that returned records match the requested `agent_key` (`502` on mismatch):

| Endpoint | Purpose |
| --- | --- |
| `GET /api/agents/{key}/routines` | Lists routines (`q` filter) with `host_timezone`, `schedule_summary`, `next_run_local`, and local-date `bucket` (`"upcoming"` if due today or tomorrow, else `"later"`). |
| `POST /api/agents/{key}/routines` | Creates a routine (auto-generating a title from instructions if blank, defaulting non-interval timezone to host local, waking `RoutineScheduler`). |
| `GET /api/agents/{key}/routines/{routine_id}` | Returns `RoutineDetailResponse` (`routine`, `host_timezone`, and up to 10 recent settled runs). |
| `PUT /api/agents/{key}/routines/{routine_id}` | Updates a routine with optimistic locking (`expected_version` → `409`) and wakes `RoutineScheduler`. |
| `DELETE /api/agents/{key}/routines/{routine_id}` | Deletes a routine (optional `expected_version`; `204`); past settled runs remain intact. |
| `GET /api/agents/{key}/routine-runs` | Lists paginated `RoutineRunSummary` rows (`bucket`, `routine_id`, `status`, `source`, `q`, `limit`, `cursor`) plus `unread_failed_count`. |
| `GET /api/agents/{key}/routine-runs/{run_id}` | Returns `RoutineRunDetail` with `routine_exists`, `instructions_snapshot`, sanitized `error` / `error_details`, filtered audit `transcript`, and `events`. |
| `POST /api/agents/{key}/routine-runs/{run_id}/stop` | Cancels a queued or running run and returns the updated summary. |
| `POST /api/agents/{key}/routine-runs/{run_id}/acknowledge` | Marks a failed run seen (`error_seen_at`) and returns the updated `unread_failed_count`. |
| `GET /api/agents/{key}/heartbeat` | Returns `AgentHeartbeatView` (`pulsing`, `pulse_until`, `last_heartbeat_at`, `last_wake_at`, `last_decision_reason`). |

### Audit and error sanitization

- `_to_audit_transcript` omits internal `system` prompt entries and the synthetic `user` task wrapper (since `instructions_snapshot` is already exposed cleanly), returning `assistant`, `tool_call`, `tool_result`, `event`, and `observation` audit entries.
- `_sanitize_run_error` scrubs internal identifiers (`worker_id`, `runner_id`, `owner_id`, `lease_expires_at`, `trace_parent`, `idempotency_key`), Kadan tokens (`kdn_own_*`, `kdn_gcc_*`, `kdn_mcp_*`), and `x-kadan-local-token`. When the raw error contains technical markers (tracebacks, Python exceptions, localhost URLs, or scrubbed internals), `error` is mapped to a plain-language summary (`<= 300` chars) while scrubbed `error_details` (`<= 4000` chars) is returned for opt-in inspection.

### Conversation snapshot enrichment and frontend behavior

- `GET /api/agents/{key}/conversations/{conversation_id}/runs` (`ConversationRuns`) concurrently fetches `heartbeat_pulsing`, `last_heartbeat_at`, and `unread_failed_routine_runs`, degrading gracefully to `False`, `None`, and `0` on storage errors so interactive chat polling never breaks.
- `App.tsx` polls routines adaptively (`4s` when runs are active or a run view is open, `15s` when browsing Routines, `30s` otherwise) and polls `/heartbeat` every `5s` when off Chat (using `ConversationRuns` while on Chat).
- `mergeSettledRunsRefresh` preserves older Settled pages loaded via **Show more** across background refreshes; `resolveChatPetRestingMood` ensures active chat, model loading, image jobs, and user drafting always take priority over the idle Heartbeat thinking pulse (`waiting` state).
