# Language-model lifecycle and context

The public lifecycle describes the native `hikari-worker-llm` Strata worker running the active local language model: Inkling 2 Mini (`inkling-2-mini-iq4-nl` by default, or `inkling-2-mini-q8-0`) or Qwen 4 35B (`qwen4-35b-{q2,q4,q8}-engram-{q4,q8}`), selected via `llm-selection.json` or `HIKARI_LLM_MODEL` / `HIKARI_LLM_QUANT`. See [language lifecycle expectations](../../user-expectations/hikari/model-lifecycle.md).

`GET /model-lifecycle` reports the current residency state (`unloaded`, `loading`, or `ready`) of the connected `llm` worker alongside the active language checkpoint, effective context limit (`HIKARI_LLM_CONTEXT_LIMIT`, default `65536`), and in-memory `inference_progress` when `state == "ready"` and an LLM workload is actively running (suppressed while loading, unloaded, errored, or when another workload is active). Switching between checkpoints unloads cleanly before loading the newly selected checkpoint on the next request. Missing workers, incomplete checkpoints and unconfirmed cleanup report an error. A download does not establish successful inference.

`POST /model-lifecycle/unload` cancels owned language jobs, joins cleanup, and requests confirmed native offload before returning status. Physical charges remain until release is confirmed. It neither removes checkpoint files nor cancels media work. Public manual loading and saved-context endpoints remain retired; context size is configured via `HIKARI_LLM_CONTEXT_LIMIT` on `hikari-worker-llm`.

Placement, memory admission, prefix-cache reuse, and GPU sharing with other workers (such as FLUX.2 Klein 4B and Qwen3-TTS) are described in [Language worker](worker-llm.md) and [Inference architecture](inference.md).
