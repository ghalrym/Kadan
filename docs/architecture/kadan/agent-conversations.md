# Agent conversations

An agent conversation separates durable work, model inference and visible message delivery. This lets the browser disconnect and the runner restart without making either the browser connection or a model response the authority for what the user has received.

| Component | Responsibility |
| --- | --- |
| Kadan API | Accept messages and expose saved conversation and work state. |
| Kadan runner | Own an assigned agent's work, prepare its context, obtain model decisions and execute enabled tools. |
| Tsuchi | Store conversations, queued runs, instruction snapshots, commands, tool results and delivery receipts. |
| Hikari | Execute inference through its existing workers and resource management. It does not execute Kadan tools or store the agent conversation. |

## Conversation selection and context

Each agent has one ever-persistent conversation thread in Kadan; see [Persistent conversation and compaction](#persistent-conversation-and-compaction) for storage, compaction and routes. Every run belongs to one conversation (`run.conversation_id`), so ownership, queueing and delivery below apply per conversation without change. Agent keys match `[a-z0-9][a-z0-9_-]{0,63}` and are permanent namespace identifiers; creating an agent stores no model state.

When `GET /api/agents` finds an empty Tsuchi store (fresh install), Kadan automatically and idempotently bootstraps the default agent (`key="kadan"`, `name="Kadan Agent"`) under a per-service lock: creating the agent (ignoring 409 races), ensuring its single persistent conversation exists, seeding an initial assistant greeting under a deterministic UUID (when the conversation has no messages yet, ignoring 409 races), and seeding its starter onboarding persona when none exists (ignoring 409 races). Existing installations with one or more agents are returned unchanged and never overwritten or re-seeded.

Kadan proxies `GET /api/agents/{key}`, `PUT /api/agents/{key}` and `DELETE /api/agents/{key}` to Tsuchi for name reconciliation, renaming and permanent deletion. The rename write accepts a normalized, nonblank `name` (at most 500 characters) and required `expected_name`, compared exactly with the current name inside one write transaction. A mismatch returns 409 unless the requested name is already saved, making a repeated successful request harmless. Only the name column changes; namespace keys and associated state remain intact. The browser retains the draft on failure and requires a reload before retrying. Successful saves update the roster name without changing selection or reloading the conversation. Agents can also update their own display name through the `rename_self` tool.

`DELETE /api/agents/{key}` returns 204 (or 404 if the agent does not exist) after Tsuchi permanently removes the agent and all records and stored asset files belonging to that namespace while leaving global MCP server configurations and any other agents intact. Because deletion removes the agent's runner assignment and active runs, the runner stops any in-flight task on its next reconcile cycle. When deleting the sole agent empties the store, the next `GET /api/agents` immediately triggers the idempotent default-agent auto-bootstrap above, creating a fresh `kadan` / `"Kadan Agent"` with its opening greeting and starter persona. See [Agent namespaces](../tsuchi/namespaces.md) for Tsuchi's deletion transaction and disk cleanup rules.

When preparing context, the runner builds `system` from the shared instruction file, character persona framing, the conversation's epoch-frozen `core_memories_snapshot` (initializing and persisting it once per epoch when unset), and `compacted_summary` (when present and anchored to a saved message), followed by uncompacted user and assistant messages after `compacted_through_message_id` (at most 97 recent messages, subject to the selected model's context budget and bound tool definitions), plus quiet inline `time_context` episode boundary observations and optional tail observations (`recalled_memories` from non-core archival recall, `recent_run_errors`, and any triggering event). Older history remains intact in Tsuchi for scrolling, search, export, and conversation-history tools. This separates durable records from the bounded input to one run while keeping the `system` prefix byte-identical within a compaction epoch for Hikari's KV cache.

Ambient temporal awareness (`kadan/runner/time_context.py`) separates coarse episode continuity from exact clock lookups so user messages remain untouched and the model is not primed to parrot clock timestamps on every turn:

- **Episode boundaries (`time_context`):** Inline `RunObservation(name="time_context")` entries are placed deterministically before messages that begin a new episode (the start of the uncompacted window, a pause of at least 45 minutes, a local date or coarse time-of-day period change across `early morning`, `morning`, `afternoon`, `evening`, and `late night`, or a turn with a drowsy/wake sleep cue). Active back-and-forth turns within the same episode receive no extra time observations, and immediate assistant replies never split a turn over a period rollover. Folding drowsy and wake-up sleep cues into the triggering turn's `time_context` observation keeps `system` frozen across sleep transitions so Hikari's prefix cache stays hot. Event-triggered runs without a user message (`image_job_event`, `work_thread_event`, `group_chat_event`) receive a tail `time_context` observation before the event when the conversation window is empty or time shifted since the last included message.
- **On-demand watch (`get_current_time`):** Exact local clock time, 24-hour `HH:MM`, date, weekday, period, IANA/offset timezone, and local ISO timestamp are exposed through the zero-argument `get_current_time` conversation tool (available in 1-on-1 chat, Group Chat, and routines) using the agent's configured sleep timezone or the host's local timezone.
- **Local-time compaction anchoring (`kadan/runner/compaction.py`):** Rolling compaction formats messages with coarse local stamps (`Tue Dec 1, 2026 late night`) in the agent's effective local timezone instead of UTC, and instructs the summarizer to anchor time-sensitive events to explicit local dates rather than floating relative words (`today`, `this morning`, `yesterday`, `tonight`).

A user-triggered run ends its history at the triggering record. Attachments on that turn and background events are separate observations. An ordinary turn has no extra routing message or task dump. The agent can query image job records for its conversation through `read_task_status`. This includes terminal outcomes.

Before converting the reported context window into a character budget, the runner reserves `REASONING_TOKENS + REPLY_TOKENS + 1024` tokens for generation and template overhead. Input sizing uses a three-characters-per-token estimate, not exact tokenization; Hikari remains responsible for the actual token limit.

Bound tool definitions consume the same model context budget as instructions and history. Additional tool definitions can make a small configured window too narrow even for a short task; context preparation then fails visibly before inference rather than silently omitting tools or instructions. Larger windows still trim older delivered turns first.

The runner can search literal text and read older delivered user/assistant messages
through conversation tools scoped to its owned run. Results follow the existing
tool-result transcript path, retaining source roles, identities and timestamps as
evidence. Each page bounds eligible messages scanned and returned content; message
anchors require the source version, so changes reject continuation rather than
silently mixing snapshots. Coverage and content cuts are explicit. The existing
resource read fetches the full stored snapshot before these bounds are applied;
there is no new index, endpoint or independent history store.

Browser selection is local, and per-agent drafts use the tab's session storage. The outbox retains the original message identity, mode and attachments for reconciliation and retry. Browser state is not a durable work queue.

The user expectations for [agent conversations](../../user-expectations/kadan/agent-conversations.md) describe the product behavior. See [Persona instructions](personas.md) for instruction snapshots.

## Persistent conversation and compaction

Each agent's persistent chat is stored as a Tsuchi `conversation` resource in the agent's namespace; Kadan keeps no separate chat store. Saved pages, slides and files live in [Space](space.md), not in chats.

To enforce one persistent thread per agent while remaining backwards-compatible with existing routes, `POST /api/agents/{key}/conversations` returns the agent's existing active conversation when one already exists (guarded by a per-agent lock) instead of creating duplicate chats. If an agent has no active conversation (first use, or after trashing in Tsuchi), `POST /conversations` creates a new one.

Durable rolling compaction state (`compacted_summary`, `compacted_through_message_id`, `compacted_at`) lives directly on the Tsuchi conversation resource and is updated through `PUT /api/agents/{key}/resources/{id}/compaction` with `expected_version` optimistic locking. Compaction never deletes or mutates visible chat messages.

Two automatic compaction paths run in `kadan-runner` (`kadan/runner/compaction.py`):

1. **In-run budget compaction:** During `AgentRuns.context`, when there are more than 8 uncompacted user/assistant messages and either the uncompacted text plus existing summary exceeds 65% of the available context character budget or there are more than 60 uncompacted messages, the runner compacts all older uncompacted messages before the most recent 8 messages (never compacting `trigger_message_id`) via Hikari at `interactive` priority with `reuse_prefix=False` and no `conversation_id`, refreshes `core_memories_snapshot`, persists both atomically to Tsuchi (retrying on 409 if a trailing user message arrived concurrently without changing the compacted prefix), and continues preparing the run seamlessly. Transient compaction errors fall back to ordinary tail trimming so user replies are not blocked.
2. **Background idle auto-compaction:** `IdleCompactor` runs periodically in `kadan-runner` for agents assigned to that runner. When an agent's persistent thread has uncompacted messages after `compacted_through_message_id`, has no active or queued runs, its latest message is older than 30 minutes, and Hikari language inference is ready, it folds all uncompacted messages into the rolling summary at `background` priority with `reuse_prefix=False` and no `conversation_id`, refreshes `core_memories_snapshot`, and persists both atomically with `expected_version` and `require_idle: true`. If a user message or run arrives concurrently, Tsuchi rejects the stale write with 409 and the compactor skips cleanly without clobbering state.

Renaming a chat rewrites the whole conversation resource through Tsuchi's versioned update while runs append messages to it concurrently. Kadan therefore edits Tsuchi's own JSON (keeping fields it does not model, including compaction state), sends the version it read and, on a version conflict, re-reads and retries up to five times before reporting that the chat is busy. A conflict can never overwrite a newer message list. Trashing a chat uses the same retry. Trashing a chat while a reply is running leaves that run unable to save further messages; Tsuchi stops offering runs for trashed conversations.

New chats are stored with the title `New chat`. The single conversation that Kadan created per agent before multiple chats was titled `Chain`. When the stored title, stripped, is one of these defaults and the chat has a user message, the summary title is that first nonblank user message with whitespace collapsed, cut to 60 characters including a trailing `…`. The rule is applied when summaries are built, so the stored title is never rewritten and a renamed chat keeps its name. The preview uses the same first user message, cut to 160 characters, or is empty.

All routes are scoped to `/api/agents/{key}`, reject unknown fields and return plain-language errors as `{detail, code}`:

| Route | Result |
| --- | --- |
| `GET /conversations` | `ConversationSummary[]`: every active chat, newest `updated_at` first, then by ID |
| `POST /conversations` | 201 with the agent's existing active persistent conversation `Resource`, or creates a new one if none exists (optional `title`, default `New chat`) |
| `PUT /conversations/{conversation_id}` | `ConversationSummary`; optional `title`. An empty body returns the current summary without writing, and a `null` title is rejected |
| `DELETE /conversations/{conversation_id}` | 204; the chat moves to Tsuchi's trash |

`ConversationSummary` has `id`, `agent_key`, `title` (the display title above), `message_count`, `preview`, `version`, `created_at` and `updated_at`. Summaries omit message bodies; the chat view loads the open conversation as a resource and then follows it through the conversation runs snapshot. A conversation ID that is missing, trashed or not a conversation returns 404. The list pages through Tsuchi 200 records at a time and merges pages by ID, keeping the newest version when a concurrent write moves a record between pages.

## Tool binding

`bound_tools(run)` binds Kadan's core conversation, memory, Space, image and single-persona tools consistently for context preparation, transcript budgeting, inference binding and fresh-command validation. Connected [Remote MCP integrations](mcp-integrations.md) dynamically supply pinned MCP tools and the two-tool MCP gateway. No other useful tools are pruned to fit context. When users mention saved Space pages or memories in chat, the agent finds and reads them through its normal tools rather than per-message reference pickers.

## Model decisions and delivery

The runner uses a bounded LangGraph loop around context preparation, inference and tool execution. Hikari accepts role-tagged messages and tool definitions and returns text and tool calls separately. Kadan uses the returned action and arguments directly. Kadan validates the tool and its arguments before persisting and executing it. Keeping that boundary in Kadan gives the same tool behavior to every conversation entry point without adding agent orchestration to the inference service.

An enabled tool's schema-validation failure is saved as a validation diagnostic with its own record type. The next model decision receives the tool name and at most five field paths/error codes, with no argument values or validator messages. Paths retain at most four segments; unusual or oversized field names are redacted. This preserves useful evidence without retaining the rejected payload. Two correction attempts are shared across the run, including after successful calls or restart; the third rejection is saved before terminal failure. Rejections consume the command and context budgets. Ownership fencing applies to every rejection checkpoint and subsequent decision. Unknown tools, malformed command envelopes and execution failures do not enter this correction path. Saved executable actions and delivery receipts retain their existing recovery rules. See [Agent actions](../../user-expectations/kadan/agent-actions.md).

Only the `send_message` tool delivers an agent message to the conversation. Completing inference, returning a tool result or finishing a run does not itself deliver a reply. This distinction prevents internal reasoning and command output from becoming user messages, and lets a run end silently when it has nothing further to communicate.

A completed nonempty plain answer becomes a `send_message` command with `end_run=true` only when that tool is bound. The existing run owner validates, records and delivers it through the ordinary action path. Empty output and an explicit `finish` call remain silent; malformed structured tool output is never executed or delivered raw. Literal markup in ordinary replies is preserved.

### Error retries and recovery replies

Transient preparation errors and inference/command errors (including multi-action tool steps, unknown tools, malformed commands, output-limit errors and upstream service errors) are retried up to `MAX_ERROR_RETRIES` (3) times while verifying lease ownership before each retry. Command and output-limit retries include an ephemeral `step_retry_feedback` observation in the retry prompt without mutating the durable transcript. Ownership loss (`lease_lost`) and user cancellation are never retried.

If a run still cannot complete after retries (or hits a non-retryable limit such as `MAX_COMMANDS`, `MAX_ARGUMENT_CORRECTIONS`, context limits, unreadable instructions or an unrecovered historical transcript), `handle_failure` delivers an assistant reply under a deterministic message ID (`uuid5(run.id, "failure_reply")`) and completes the run while preserving the internal failure detail on `AgentRun.error`. When a valid transcript exists and inference is ready, Kadan runs a single recovery inference bound only to `send_message` with a `run_failure_context` observation instructing the agent to tell the user it struggled without volunteering exact error details unless asked; otherwise (or if recovery inference fails) it delivers `FALLBACK_FAILURE_REPLY`. Subsequent runs in the same conversation read recent errored runs via `GET /api/agents/{key}/resources/{conversation_id}/runs` and attach up to three recent errors (within the uncompacted window, retired once two subsequent user-triggered turns succeed cleanly, and within the remaining context budget) as a `recent_run_errors` observation placed before the triggering user message so the agent can explain what happened if asked without derailing ordinary conversation or breaking prefix continuity. The web UI never renders `Response failed` notices in Chat or Activity.

## Conversation work snapshots

The Kadan conversation-runs polling response projects validated Tsuchi work records
into `AgentRunSummary` and `ImageJobSummary`. Run summaries contain identities,
trigger message/job IDs, delivery receipts, status, an optional durable `read_at`
timestamp, error, an optional ephemeral `draft` preview while running, and
creation/update times.
Image summaries contain identities, prompt, status, error, delivery message ID and
creation/update times. The conversation resource and an optional current
`agent_name` (fetched gracefully from Tsuchi's agent record so self-renames appear
immediately in polling clients) remain part of the snapshot.

The runner persists `read_at` monotonically on `AgentRun` once Hikari accepts the chat completion stream—after context preparation and any in-run compaction finish. `GET /kadan/api/status` reads `model_state` and `inference_stage` (`reading` for LLM `prefill_*` stages, `responding` for `decode_token`, otherwise `null`) atomically from Hikari's in-memory `GET /model-lifecycle` snapshot (never `/v1/metrics`), suppressing `inference_stage` whenever the selected model is not `ready`. The chat UI withholds the receipt until the conversation's first runs snapshot arrives, marks the latest user message **Read** once its triggering run either has `read_at` while running on a ready model or completes cleanly (`error == null`), and shows **Reading…** while a run is active with `model_state == "ready"` and `inference_stage == "reading"`. Failed 1-on-1 runs that recover via `handle_failure` keep `error` non-null and remain **Delivered**.

Conversation inference runs at `interactive` priority with `reasoning_effort="low"` and conversational sampling defaults (`temperature=0.9`, `top_p=1.0`, `min_p=0.0`, `presence_penalty=0.2`, `dry_multiplier=0.8`, `dry_base=1.75`, `dry_allowed_length=2`) so chat replies are scheduled ahead of background Hikari requests between turns, respond quickly without over-analyzing casual turns, stay on Inkling 2 Mini's native distribution, and avoid verbatim turn-to-turn repetition (background compaction and memory extraction remain deterministic). While a plain text reply streams from Hikari, the runner publishes throttled ephemeral draft updates to Tsuchi (`PUT /api/agents/{key}/runs/{run_id}/draft`). Drafts live only in Tsuchi process memory—never in SQLite and without incrementing run versions—and clear automatically on delivery, cancellation, completion, or if the turn resolves to a non-message tool call.

This narrows the polling response contract: internal transcripts, instructions,
tool results, leases, ownership and image-upload coordination are omitted. Clients
expecting these internal fields must update to the summary contract. Run
creation and cancellation responses, runner access and Tsuchi records remain
unchanged. Reads require an active conversation; records from another agent or
conversation fail the snapshot rather than appearing as activity. Upstream failures
remain errors instead of empty work lists. The snapshot records run state and chat
delivery; it does not establish that external actions succeeded.

## Durable ownership and effects

Tsuchi saves a user's message and its queued run atomically. One run at a time owns a conversation; leases and version checks fence stale owners. Commands are saved before execution, and stable action IDs and delivery receipts let recovery distinguish work already delivered from work still pending. Run progress belongs in Tsuchi rather than only in process memory, so a restarted runner can resume saved work while preserving the conversation.

These receipts do not make every external effect repeatable. Tools without an idempotent storage key, such as Space document creation and persona saves, report an uncertain outcome after a restart instead of replaying. Changes to tool recovery must preserve that distinction.

Image generation is a separate durable job. Submission ends its initiating run instead of holding an agent turn open while Hikari works. A terminal image event queues another run in the same conversation, allowing ordinary messages to continue and the agent to deliver the eventual result. Idle conversations do not require model polling. User-cancelled image event runs settle silently without invoking inference (since the chat UI already reports cancellation), and terminal image event runs exclude `generate_image` from their bound tools so failed or cancelled jobs can never trigger automatic retry loops. While an image job is active, background LLM loops (`AgentHeartbeat`, `IdleCompactor`, and `MemoryQueue`) defer and are preempted so higher-priority LLM work does not starve image generation.

Before uploading generated artwork, Kadan persists the job's pending upload outcome. Recovery fences the original Hikari request without resubmitting generation, then asks Tsuchi to resolve a pending upload. An unresolved outcome keeps the job active for later recovery, including cancellation. Lease expiry permits a new Kadan owner; it does not prove storage has stopped writing. After storage confirms success, Kadan verifies the deterministic asset's identity, PNG bytes and checksum before completing the job. Cancellation suppresses completion and delivery while retaining any saved artwork. Terminal events and image delivery continue to use the existing transactional event and delivery receipts. See [Image upload settlement](../tsuchi/image-uploads.md).

Hikari's scheduling, model lifecycle and memory constraints are described in [Inference architecture](../hikari/inference.md); conversation ownership must remain independent of those execution policies.

## Shared instruction file

The human-maintained `services/kadan/AGENT.md` supplies base instructions. Context preparation reads it once per new run and saves the resulting snapshot in Tsuchi; resumed runs keep that snapshot. This prevents an edit from changing the meaning of already checkpointed work.

The image includes `/app/AGENT.md`. Operators can bind-mount an edited file read-only there, or set `KADAN_AGENT_INSTRUCTION_FILE` to another readable file. Supply the same intended file to every runner. It is separate from memories and persona records, and changing it does not alter tool schemas, run limits, ownership or cancellation rules.

See the user expectations for [shared agent instructions](../../user-expectations/kadan/agent-instructions.md).
