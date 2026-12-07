# Model settings and downloads

Hikari separates fixed capability assignments, checkpoint acquisition and model residency. `ModelAssignments` defines the API's assignments; the frontend presents the same fixed capabilities. Language (including multimodal screenshot vision and single-pass decisions) uses one active local language model at a time: **Inkling 2 Mini** by default (`inkling-2-mini-iq4-nl` or `inkling-2-mini-q8-0`) or **Qwen 4 35B** (`qwen4-35b-{q2,q4,q8}-engram-{q4,q8}`), persisted via `llm-selection.json` with `HIKARI_LLM_MODEL` / `HIKARI_LLM_QUANT` as fallback defaults. See [model expectations](../../user-expectations/hikari/model-settings.md).

`GET /v1/settings` returns fixed assignments, observed checkpoints (including `remaining_download_bytes` per checkpoint), the active `chat_backend` (`mode: "local" | "subscription"` and optional `subscription: {provider, model, effort}` persisted atomically in `HIKARI_MODEL_DIR/chat-backend.json`), and live `subscription_status` reported by the connected `subscription_llm` worker. `PUT` updates `llm_model` (accepting all 8 Inkling 2 Mini and Qwen 4 35B IDs and persisting `llm-selection.json` across native stores) and/or `chat_backend`. Tier selection, Whisper selection, transcript formatting, manual language loading and public saved-context controls are removed. Old tier and selection files are ignored without deleting or rewriting them. Existing checkpoint directories and volumes are untouched.

## Subscription chat worker shim

When `chat_backend.mode == "subscription"`, Hikari routes `/v1/chat/completions` (`ChatTask`) to the connected `subscription_llm` worker (`python -m kadan.work.subscription_worker`, supervised by the desktop host alongside `kadan-worker` with 0 VRAM admission) while routing `/v1/decisions` to the pure-CPU `decision` worker (`qwen3.5-2b-q4-k-m`). Because routing sits behind Hikari's existing `/v1/chat/completions` and `/v1/decisions` APIs, `kadan-runner` (agent runs, routines, compaction, memory extraction, heartbeat, pet expressions, and group chat) requires no alternate inference client.

The subscription worker reuses Kadan's Work coding tool adapters (`ClaudeHarnessAdapter`, `CodexHarnessAdapter`, `AntigravityHarnessAdapter`, `GrokHarnessAdapter`) and their Settings › Coding tools credentials. To preserve `kadan-runner`'s single-tool-per-step OpenAI contract while running CLI harnesses:

- Built-in coding tools are locked down (`--tools ""` for Claude, `sandbox="read-only"` + `approvalPolicy="untrusted"` with non-MCP auto-decline for Codex, and disabled filesystem capabilities + non-MCP rejection for ACP).
- Each conversation's bound OpenAI `tools` are served over an authenticated loopback MCP bridge (`DynamicToolMcpBridge`) wired into the CLI via `kadan.work.mcp_stdio`.
- Incoming MCP `tools/call` requests suspend on an `asyncio.Future` and yield OpenAI `finish_reason="tool_calls"` (one call per step, queueing any parallel MCP burst). When `kadan-runner` submits the next step carrying the matching `ToolMessage`, the worker resolves that future and resumes the same live CLI session.
- Work's local `KadanHarnessAdapter` (`inkling_adapter.py`) reports unavailable while `chat_backend.mode == "subscription"` so Work never double-wraps a subscription CLI inside the local Inkling loop.

Worker protocol 5 rejects older workers whose settings and preparation still depend on tiers. All local workloads — native Inkling 2 Mini and Qwen 4 35B language/vision/decisions, CPU Qwen 3.5 2B decisions, FLUX.2 Klein 4B, Qwen3-TTS speech, and Qwen3-ASR 1.7B transcription — are Apache 2.0 licensed and share the native store. The API exposes a checkpoint only while its owning worker is connected. A native store can report every catalog entry on its volume without being able to execute each one, so observations are filtered against the reporting worker's type before they enter the combined model list. Duplicate owner observations are copied once; primary native settings remain authoritative.

`llm_model` selection writes and synchronization target all connected native persistence stores (`llm`, `decision`, `tts`, `speech`, `image`). With no native persistence owner, saving fails explicitly. Model files, volume identity, normal request admission and inference routing are unchanged.

`POST /v1/models/{model_id}/download` queues acquisition without requiring a license-acknowledgement payload. `DELETE` on the same path requests cancellation. HTTP 202 acknowledges the operation rather than completion or immediate resource release. Clients poll model status for the outcome. A second active download for the same checkpoint, or cancellation with no active download, is a conflict. Cancellation does not delete a completed checkpoint. Unknown or unavailable checkpoints fail before queueing.

Settings starts downloads immediately either for every capability (the summary button) or for one row, and submits only the idle, incomplete checkpoints among them through the per-model download endpoint. Other active downloads do not block starting additional checkpoints; failed submissions require a fresh status read before retrying because earlier requests may have been accepted.

Inference preparation requires a verified local checkpoint and never initiates acquisition. GGUF preparation retains its metadata validation and derived-asset checks; image encoders/tokenizers, Qwen3-TTS and Qwen3-ASR tokenizer assets, and the native image runtime remain in place. Missing or unusable files produce an error.

Progress is reported per checkpoint. Aggregate percentages may use catalog estimates before byte totals are known; checkpoint state establishes completion.

Completed native status reports sum the downloaded artifact sizes recorded in a validated completion manifest. Existing layout-specific checks remain, including pinned composite/GGUF file lists and single-file revisions. Both downloaded and total bytes use that sum; invalid or incomplete stores do not receive completed totals. Markers and derived caches are excluded. Settings uses observed totals first, labels catalog fallbacks as estimates, and identifies missing sizes explicitly.

## Checkpoint storage

The catalog (`services/hikari/inference_worker/catalog.json`) pins revisions and SHA-256 digests and verifies downloaded files before publishing them.
Kadan stores downloaded models inside `<data_dir>/models` (or `KADAN_MODEL_DIR`).
The six Qwen 4 35B manifests share base weight shards, `mmproj-BF16.gguf`, and Engram companion shards (`engram-Q4_K.gguf` / `engram-Q8_0.gguf`) across variants. During acquisition, `ModelStore` deduplicates already-verified sibling files matching the exact expected SHA-256 and byte length using `std::filesystem::create_hard_link` with an atomic copy fallback across filesystems (zero symlinks for Windows and Linux parity), reports exact `remaining_download_bytes` excluding already-present verified siblings, and preserves shared inodes safely in `ModelStore::remove(...)`.
Do not modify completed checkpoints externally or share a store between
independent API servers.

Cancellation joins checkpoint preparation and native cleanup. Memory reservations
are conservative admission estimates, not physical hard limits; other programs
can change available memory. A cleanup failure stops admission rather than
reusing uncertain allocations. Recovered model directories can remain on their
existing storage; copying the entire collection is unnecessary.
