# Inkling 2 Mini coding harness

See [Work threads and coding assistants](../../user-expectations/kadan/work.md) for user-visible behavior and [Native Work threads](work.md) for the shared `HarnessAdapter` / `WorkRunner` contract.

## Purpose and module layout

Unlike external CLI wrappers, Kadan's built-in **Inkling (Local)** harness (`harness_id = "inkling"`) runs directly against Hikari's resident C++ Strata MoE engine (`hikari-worker-llm`) serving Inkling 2 Mini with zero `/v1/decisions` round-trips. It is organized into four focused modules under `services/kadan/kadan/work/`:

- `inkling_adapter.py`: `InklingHarnessAdapter` and `InklingHarnessSession` — availability discovery against Hikari `/v1/models`, uncapped streaming agent loop with live thinking and interleaved reasoning replay, `finish_reason == "length"` recovery, parallel read-only tool dispatch, live steering, cancellation, lossless session hydration, and telemetry surfacing.
- `inkling_tools.py`: Hand-crafted minimal 9-tool coding surface (~650-token canonical schema prefix), relative-and-absolute path resolution, null-tolerant Pydantic argument validation, trailing-whitespace-tolerant unique edit fallback with nearby-line mismatch hints, recursive `**/` file search, `view_image` native multimodal tool output, and bounded head/tail capture.
- `inkling_budget.py`: Actual-token-anchored budgeting (`TokenAnchor`) against `HIKARI_LLM_CONTEXT_LIMIT` and two-tier context management (Tier-1 zero-LLM pruning + Tier-2 structured working-memory compaction).
- `inkling_policy.py`: Sub-millisecond local deterministic command-safety classification, loop/stuck detection, and real-time `StreamRepetitionWatchdog` guarding uncapped generation without touching GPU KV cache or triggering weight swaps.

## Uncapped generation, sampling, and native reasoning

Inkling 2 Mini is a 3× looped MoE model calibrated around Thinking Machines Lab's native `reasoning_effort` scale (`none`, `minimal`, `low`, `medium`, `high` / `0.9` default, `xhigh`, `max`). Artificial `max_tokens` or `reasoning_tokens` caps prematurely sever thinking blocks and truncate large `write_file` tool calls, so the harness removes them:

- **No artificial output, thinking, or step caps:** Every `/v1/chat/completions` step omits `max_tokens` and `reasoning_tokens`, letting Hikari grant the exact remaining context window (`capacity - prompt_tokens`). `InklingHarnessSession` runs with `max_steps=None` by default; termination is governed by model completion, explicit cancellation, `StreamRepetitionWatchdog`, or local loop/context guardrails.
- **Official sampling defaults:** Requests send `temperature=1.0`, `top_p=1.0`, `top_k=0`, `min_p=0.0` (no repetition/presence penalties), matching Thinking Machines Lab's recommended decoding distribution. Because no penalties are active, `hikari-worker-llm` also keeps tool-call JSON on-distribution instead of dropping to greedy `T=0`.
- **Effort default and picker integration:** `InklingHarnessAdapter` advertises `options={"reasoning_effort": ["minimal", "low", "medium", "high", "xhigh"]}` and `default_options={"reasoning_effort": "high"}` on `HarnessModelInfo`, so both the Work UI `ModelPicker` and session runtime default to `high` (`0.9`).
- **Live thinking streaming and interleaved replay:** Every step sets `include_reasoning=True`. Hikari streams `delta.reasoning_content` chunks, which the harness emits immediately as `NormalizedEvent(kind="reasoning_delta")` so Work UI expands live thinking in place. Assistant messages preserve `reasoning_content` across tool steps within the active turn so Inkling keeps continuous working memory and Hikari's prompt prefix stays bit-for-bit aligned for `will_live_hit` KV reuse.
- **True `finish_reason == "length"` recovery:** A truncated response is never misreported as `completed`. The session records partial progress, prunes/compacts headroom if needed, and injects a concise continuation nudge (up to `MAX_LENGTH_RECOVERIES = 2`), raising a plain-language `HarnessError` if truncation persists.
- **Real-time `StreamRepetitionWatchdog`:** Monitors thinking and text streams incrementally for pathological character runs or repeated n-gram blocks (configured generously so normal large source files never false-positive). On detection, it aborts the SSE stream immediately and injects one clean recovery nudge before failing cleanly if degeneration repeats.

## Base-weights routing and Hikari scheduling harmony

- Every `/v1/chat/completions` request (turn steps and Tier-2 compaction summaries) selects `"weight_variant": "base"` resolved through `resolve_task_weight_variant(task_class="harness")` when a base checkpoint is downloaded (falling back cleanly to an installed abliterated checkpoint if only abliterated is present). Direct persona chat continues using abliterated weights while Hikari hot-swaps only the 34 differing tensors in place without reloading `hikari-worker-llm`.
- **Deep Dreaming adapter stacking (`cognitive` + `harness`):** When `SessionConfig.agent_key` is populated (from `WorkThread.origin_agent_key` via `WorkRunner`), `_stream_hikari_step` resolves active `cognitive` and `harness` adapters from Tsuchi (`resolve_active_adapter_routing(..., domain="harness")`) and attaches `task_class="harness"`, `adapter_slot="active"`, `adapter_domain="harness"`, `cognitive_adapter_id`/`cognitive_adapter_path`, and `domain_adapter_id`/`domain_adapter_path` on `/v1/chat/completions`—keeping coding LoRA + Residual FFN habits completely isolated from casual `chat` adapters and from clean `base` outbound web search (`web_search_mode=True`, `adapter_slot="off"`).
- `WorkRunner` sets `SessionConfig.priority = "background"` whenever a Work thread was launched autonomously by a chat agent (`thread.origin_agent_key is not None`) and `"interactive"` when a user drives the thread directly. Under Hikari's fairness-bounded scheduler (`docs/architecture/hikari/worker-llm.md`), interactive chat stays responsive without mid-generation preemption.
- Context-limit, VRAM/RAM admission, and missing-checkpoint errors returned by Hikari are translated into plain-language `HarnessError` messages without silent truncation or model substitution.

## Prefix-cache and GPU boundary snapshot invariants

`hikari-worker-llm` keeps a bounded host compacted checkpoint pool and two GPU-resident boundary snapshots (~164 MiB each) that enable zero-copy KV rewind (`checkpoint_hit`, `will_live_hit`, and `static_prefix_hit`). Prefix cache entries and GPU boundary slots are tagged by `(weight_variant, cognitive_adapter_id, domain_adapter_id)` so cached activations never mix across `chat`, `harness`, Stage 6 Judge candidates, and adapter-off `base` web-search turns. To maximize cache hits across steps and across turns:

1. **Byte-identical static prefix:** `STATIC_SYSTEM_PROMPT` and `INKLING_TOOL_SCHEMAS` (hand-crafted minimal schemas with sorted canonical JSON keys, ~650 tokens total) contain zero volatile data (no timestamps, working directories, git state, or shifting tool lists). Before every inference call, `_assert_prefix_invariant()` verifies the SHA-256 digest of `(messages[0]["content"], canonical_tool_schemas_json())` matches `STATIC_PREFIX_DIGEST`.
2. **One-time Turn-1 workspace orientation:** On a thread's first user message, `build_workspace_context(working_dir)` prepends a concise `<workspace_context>` block (OS, working directory, top-level files, available runtimes, and Git branch/status) to the user message rather than the system prompt, preserving `STATIC_PREFIX_DIGEST` while eliminating wasted `pwd`/`ls` discovery steps.
3. **Append-only turn history with zero `/v1/decisions` interference:** User prompts, live steering updates, assistant messages (with `reasoning_content` and `tool_calls`), and tool results are appended strictly in order with zero side-channel `/v1/decisions` calls that would flush or snapshot/re-upload GPU KV state.
4. **Stable conversation key and lossless hydration:** Every step passes `conversation_id = f"inkling:{thread_id}"` and `reuse_prefix = True`. `InklingHarnessAdapter` retains exact in-process `InklingSessionState` per `thread_id` across turns, and after a runner restart `_hydrate_from_tsuchi` reconstructs user messages, assistant text, tool calls, tool results, and file-change state onto the same immutable static prefix (`static_prefix_hit`).
5. **Telemetry and context display:** Each inference pass emits a silent metadata-only `status` activity event (`text=""`, `raw["telemetry"]` carrying `weight_variant`, `priority`, `reasoning_effort`, `static_prefix_sha256`, `cache_hit`, `cache_reason`, `reused_tokens`, `stored_tokens`, `weight_swap_ms`, `prefill_ms`, `cache_restore_ms`, `image_encode_ms`, `reasoning_ms`, `thinking_tokens`, `output_tokens`, `decode_tokens_per_second`, `ttft_ms`, `duration_ms`, `prompt_tokens`, `context_limit`, `finish_reason`). The Work thread UI filters telemetry status entries out of the message stream and surfaces only the latest context usage outside the conversation feed in the composer footer bar.

## Lean 9-tool coding surface

Inkling 2 Mini sees nine low-ambiguity tools with minimal canonical schemas:

| Tool | Purpose | Key guardrails |
| --- | --- | --- |
| `read_file` | Read 1-based line ranges (`start_line`, `end_line`) | Defaults to 300 lines, clamped to `MAX_READ_LINES` (600) and `MAX_TOOL_RESULT_CHARS` (24,000); rejects binary files; accepts relative or absolute paths |
| `find_files` | Recursive glob search | Proper `**/` segment matching; skips `.git`, `node_modules`, `.venv`, build caches; capped at `MAX_FIND_RESULTS` (150) |
| `search_text` | Text/regex search (`rg` with pure-Python fallback) | Accepts relative or absolute paths, capped at `MAX_SEARCH_MATCHES` (80) |
| `edit_file` | Exact-match targeted replacement (`replace_all` optional) | Falls back to trailing-whitespace-tolerant unique match before failing; rejects ambiguous matches with line numbers; on miss returns top nearby line windows via `difflib` for one-step self-correction |
| `write_file` | Create, overwrite, or append (`append=true`) to a file | Auto-creates parent directories; emits `file_change` (`created`/`modified`) |
| `run_command` | Shell command (defaulting `cwd` to `working_dir`) | Explicit timeout (default 120s, max 600s), own process group killed cleanly on timeout/cancel, 14,000-char head/tail output capping (`MAX_CHATTY_TOOL_RESULT_CHARS`), local deterministic approval policy |
| `git_inspect` | Focused `status`, `diff` (optional `--cached`), or `log` | Bounded read-only Git inspection without arbitrary shell execution |
| `view_image` | Inspect a PNG or JPEG image file natively (relative or absolute, e.g. `/tmp/shot.png`) | Validates and normalizes local images into a PNG data URL returned inside a multimodal `role="tool"` message for Inkling's `mmproj` vision encoder |
| `ask_user` | Pause thread with structured `pending_question` | Supports clickable options; relayed to originating chat conversation if agent-launched |

- **Parallel read-only dispatch:** When the model emits multiple calls in one step and every valid call is in `READ_ONLY_TOOLS` (`read_file`, `find_files`, `search_text`, `git_inspect`, `view_image`), the session executes them concurrently via `asyncio.gather` while preserving deterministic emission and message order. Mutating or interactive calls execute sequentially.
- **Output bounding (`cap_tool_output`):** `read_file` stays generous at `24,000` characters while chatty discovery/shell tools (`run_command`, `search_text`, `find_files`) cap at `14,000` characters (`MAX_CHATTY_TOOL_RESULT_CHARS`) with 60% head + 40% tail preservation and an explicit truncation notice before entering prompt history.
- **Guided argument-validation recovery (`validate_tool_arguments`):** Explicit `null` values for optional fields with non-`None` defaults are coerced to defaults automatically. Unknown tools, malformed JSON, and Pydantic `ValidationError`s (`extra="forbid"`) return a structured `tool` error message listing field problems and a recovery hint instead of aborting the turn. Four consecutive validation failures abort cleanly.

## Actual-token-anchored budgeting and two-tier context management

- Before every step, `compute_budget_snapshot` estimates total prompt + tool + reasoning + image tokens against the active `HIKARI_LLM_CONTEXT_LIMIT` (discovered from Hikari `/v1/models`, default `65536`, clamped to `[4096, 1048576]`), reserving `8192` tokens of output headroom (capped to 25% of small windows). `TokenAnchor` anchors the baseline to the latest real token count reported by Hikari (`stored_tokens` or `prefill_tokens + output_tokens`), estimating only newly appended messages since the last observed step.
- **Tier 1 — Zero-LLM pruning (`prune_history_for_headroom`, trigger `78%`, target `68%`, min-gain hysteresis `12%`):** Strips `reasoning_content` from earlier completed user turns and older active-turn steps outside the recent 6 atomic groups (strictly preserving interleaved `reasoning_content` inside the recent tail), and collapses stale oversized tool outputs or old tool images outside the recent tail into 1-line stubs without spending an inference call or breaking tool-call pairing. To avoid busting Hikari's live KV prefix cache (`will_live_hit`) on tiny 1-message micro-prunes, non-forced Tier-1 mutations only apply when they either bring utilization to `<= 68%` or reclaim at least `12%` of `available_prompt_tokens`.
- **Tier 2 — Structured working-memory compaction (trigger `86%`):** If headroom is still tight after Tier-1 pruning, `_compact_history` partitions history via `partition_messages_for_compaction` (keeping `messages[0]` untouched and assistant `tool_calls` + `tool` results atomic) and requests a concise five-section summary (**Goal**, **Modified files**, **Verified checks**, **Open blockers**, **Next steps**) from Hikari (`reuse_prefix=False`, `reasoning_effort="low"`, falling back to `WorkingMemoryTracker.format_deterministic_summary`). `rebuild_compacted_messages` resets history onto `[STATIC_SYSTEM_PROMPT, handoff_message, *recent_tail]`, resets `TokenAnchor`, and re-verifies `STATIC_PREFIX_DIGEST`.
- If a single prompt still exceeds `available_prompt_tokens` after both tiers, the turn fails with a clear `HarnessError` rather than silently dropping messages.

## Deterministic local policy guardrails (`inkling_policy.py`)

`inkling_policy.py` replaces all prior `/v1/decisions` calls inside the coding harness:

1. **Command safety / approval gating (`classify_command_approval`):**
   - In **Full access** mode (`permission_mode="full_auto"`, default for `SessionConfig` and new threads unless changed via `work_settings.default_permission_mode`, persisted in `WorkThread.model_options["permission_mode"]` and forwarded by `WorkRunner` to every harness), all commands run directly with zero approval prompts.
   - In **Supervised** mode (`permission_mode="ask"`):
     - Hard-stop destructive patterns (`rm -rf`, `find -delete`, `git push --force`, `git reset --hard`, `git clean -fdx`, `sudo`/`su`, `mkfs`/`dd`/`systemctl`, remote shell pipes `curl|sh`, recursive `chmod`/`chown`) always emit `pending_approval` regardless of session approval.
     - Safe compound local commands (read-only inspection, standard file ops, local build/test/lint/typecheck runners, local git commands, and headless browser checks) are parsed with a quote-aware splitter (`&&`, `||`, `;`, `|`) and auto-allowed with zero latency.
     - External/network/package-install, shell substitutions (`$()`, backticks, embedded newlines), heredocs, or unrecognized commands prompt for approval until approved once or for the session.
2. **Loop / stuck detection (`evaluate_loop_state`):** Inspects recent `StepRecord` signatures; triggers a concise strategy-change nudge on 3 consecutive tool errors (and again at 5) or 3 repeated identical signatures in the last 6 steps, and pauses with `pending_question` (`ask_user`) if unrecovered repetition persists (6 consecutive tool errors, 5 repeated signatures, or 2+ nudges without progress).
3. **Stream repetition watchdog (`StreamRepetitionWatchdog`):** Detects runaway degenerate output loops in real time during uncapped streaming.

## Multimodal attachments and visual self-verification

`WorkRun.images` stores validated PNG/JPEG data URLs (up to 16 per turn) attached by the user, encoded as Hikari's ordered `[{"type": "text", ...}, {"type": "image_url", ...}]` user message parts. In addition, the `view_image` tool returns a multimodal `role="tool"` message containing an `image_url` part so Inkling 2 Mini can inspect rendered screenshots or generated visual assets directly through its built-in `mmproj` vision encoder.
