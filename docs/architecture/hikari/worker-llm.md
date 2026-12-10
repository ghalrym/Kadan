# Language worker (`llm`)

Serves public chat, agent tool-calling turns, multimodal screenshot vision, and single-pass decisions on Hikari's native C++ Strata engine, supporting **Inkling 2 Mini** (`inkling2_loop`, default) and **Qwen 4 35B** (`qwen4exp`, optional switch under **Settings › AI models › More options**), with one active language model at a time. Legacy Qwen 2/3 LLM checkpoints and the separate LFM3 text/vision Python workers remain removed.

## Program

- Built into the unified `kadan-worker` binary (`--workload=llm`) and also
  available standalone as `kadan-worker-llm` from
  `services/hikari/inference_worker/workers/llm/`.
- Configured via `llm-selection.json` (saved from **AI models**, accepting all 8 language model IDs) or fallback
  environment variables:
  - `HIKARI_LLM_MODEL`: explicit language model ID override (`inkling-2-mini-*` or `qwen4-35b-{q2,q4,q8}-engram-{q4,q8}`).
  - `HIKARI_LLM_QUANT`: `IQ4_NL` (default) or `Q8_0` (Inkling 2 Mini fallback when `HIKARI_LLM_MODEL` is unset).
  - `HIKARI_LLM_PATH`: optional explicit local GGUF path override for development/benchmarking.
  - `HIKARI_LLM_CONTEXT_LIMIT`: effective context window in tokens (default `65536`, range `[4096, 1048576]`).
- Connects to `/hikari/v1/workers` and takes memory only as the API grants it.
  Workers on one computer share its RAM and GPUs in the API's ledger.

## Serves

- `POST /v1/chat/completions` (text, structured tools, and multimodal `image_url` screenshots).
- `POST /v1/decisions` (single-forward-pass logit-softmax Noul checks).
- Public lifecycle reads and explicit unload via `/model-lifecycle`.

## Engine

- Native GGUF looped-MoE architecture (`inkling2_loop`: 24 physical layers, 48 logical slots with 40 sliding-window and 8 full-attention slots) with a bundled vision projector (`mmproj`) for native image encoding.
- Supports Inkling 2 Mini's chat template, reasoning blocks (including optional live `reasoning` streaming and `reasoning_content` return when `include_reasoning` is enabled), tool-call JSON and tool-role history, and multimodal image embeddings on both `user` and `tool` messages.
- **Single-GPU resident fast path:** When the packed weights and FP16 KV + F32 short-conv state fit on the single state GPU (e.g. `inkling-2-mini-iq4-nl` on a 24 GiB GPU), all 48 logical slots execute end-to-end in VRAM with zero host activation round-trips:
  - Packed `IQ4_NL` and `Q8_0` weight chunks are repacked on GPU at admission into 16B/32B-aligned SoA layout (`[contiguous qs] ++ [contiguous FP16 scales]`, same exact byte footprint, non-colliding `DeviceWeights::Key` widths) for single coalesced `LDG.32`/`LDG.64` loads.
  - Prompt prefill runs FP16 Tensor Core `cublasGemmEx` (`FP16 × FP16 -> FP32`) for dense projections (`m >= 16`) and async GPU-sorted CSR bucketing + grouped tiled quantized MMQ kernels (`gate_up + SiTU` and `down` across all 128 experts in 2 launches per layer, zero host syncs and zero temporary FP16 weight materialization) for MoE layers.
  - Token decode quantizes inputs to Q8 blocks and runs packed `IQ4_NL`/`Q8_0` `__dp4a` kernels with a fused multi-matrix projection megakernel (combining shared-input attention/control projections), fused Inkling kernels (`mix_states + rms_norm`, `ctrl_blend + rms_norm`, `qkvr_clip + tau + FP16 KV store`, `attn_fp16 + sigmoid gate`, `post_conv + residual`, indirect-GPU `moe_gate_up + SiTU` and deterministic `moe_down + reduce`, `output + softcap`), and either 2-stage GPU `argmax` + finiteness checking (8-byte D2H result on greedy steps), GPU Gumbel-Max temperature sampling (penalty-free full-softmax steps including tool JSON when `temperature > 0, top_p = 1, top_k = 0, min_p = 0`), or full-vocab logits transfer + host `sample_logits` (`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, and DRY n-gram penalty over non-special conversation history kept separate from thinking tokens so reasoning blocks cannot evict recent turns; inside `<|content_invoke_tool_json|>` blocks, penalties are suspended to protect structured tool payloads while stochastic temperature sampling remains active whenever `temperature > 0`).
  - Single-token decode captures and replays all 48 slots plus the output head (and `argmax` on greedy steps) in a single CUDA Graph reading position from a 64-byte device parameter struct, automatically invalidating on KV mirror growth or request reset.
- **Single-GPU hybrid expert offload:** When all non-expert matrices and FP16 KV mirrors fit on a single GPU but the full routed expert inventory does not (e.g. `inkling-2-mini-iq4-nl` on a 16 GiB GPU or `inkling-2-mini-q8-0` on a 24 GiB GPU), `InklingGpuRunner` enters hybrid mode automatically without affecting high-VRAM GPUs (which stay on the 100% GPU-resident CUDA Graph path):
  - All non-expert matrices, activations, residual streams, norms, short-convs, FP16 KV attention, loop controllers, router, and output head stay 100% GPU-resident using the fused CUDA / FP16 Tensor Core / SoA `__dp4a` kernels.
  - Remaining VRAM is filled with routed expert pairs (`gate_up` + `down`) whole-layer first, prioritizing the 12 looped core layers (`blk.6..17`, which execute 3× per token = 36 of 48 logical slots) ahead of prelude/coda layers so the majority of slots run zero-sync pure GPU.
  - Offloaded experts stay cached in host RAM via an LRU cache bounded by the engine's reserved host weight-cache budget (freed by storing host KV and `CheckpointPool` entries in FP16 matching GPU mirrors). On decode (`rows == 1`), VRAM-resident active experts run on GPU concurrently with host-RAM-cached offloaded experts on CPU via `ggml-cpu` (`CpuMatvec`); on prefill (`rows > 1`), offloaded active experts stream double-buffered through pinned staging into the grouped tiled MMQ kernels. Hybrid mode skips allocating the 328 MiB GPU boundary snapshots so constrained VRAM stays available for KV mirrors and hot experts.
- **Strata tiered fallback and recovery:** When the model spans multiple GPUs or even non-expert weights exceed a single GPU, execution falls back transparently to batched `GgufWeights::project` with specialized in-kernel `IQ4_NL`/`Q8_0` decoders, TF32 Tensor Core prefill, FP16 KV mirrors, and concurrent host `ggml-cpu` expert execution. If a previously active single-GPU executor falls back to Strata mid-request (for example after transient VRAM exhaustion), it releases its repacked SoA device weights and clears Strata placement so Strata can admit its AoS weights into freed VRAM, then re-enables the single-GPU executor on the next fresh request reset.
- Supports prefix cache reuse and a bounded multi-slot compacted checkpoint pool in host RAM (minimum one full-context KV/recurrent slot, expanding up to `kMaxCheckpointPoolSlots = 4` slots via `plan_chat_host_memory` when spare host RAM is available without starving hybrid offloaded-expert caching) holding per-conversation boundary and live checkpoints plus cross-conversation static system/tool prefix checkpoints, with image-span fencing so stale multimodal embeddings are never reused across mismatched images. On the single-GPU resident path, two bounded GPU-resident boundary snapshots (40 active FP16 SWA windows + 48 F32 short-conv states each, ~164 MiB per slot in `arena.recurrent`) allow warm multi-turn `checkpoint_hit` and `static_prefix_hit` rewinds to rewind the 8 append-only full-attention KV mirrors in place (0 bytes copied) and restore SWA/conv state device-to-device without re-uploading from host RAM.
- Reports separate timing telemetry for cache restore, image encoding, prompt prefill, reasoning, first visible token, and decode throughput.

### Qwen 4 35B (`qwen4exp`) engine

- **Architecture (`qwen4exp.cpp` / `qwen4exp.hpp`):** Native GGUF `qwen4exp` 40-layer hybrid MoE transformer (`n_embd = 2048`, 4-stream mHC residual manifold, 30 Gated DeltaNet recurrent layers + 10 Sparse QSA full-attention layers with Lightning Indexer top-K selection, 256 routed experts top-8 + shared expert, CPU-resident Engram `per_layer_token_embd.weight` companion shard `engram-Q4_K`/`Q8_0`, and built-in `blk.40` MTP speculative head). Uses Qwen 4's `<|im_start|>`/`<|im_end|>` chat template, `<think>...</think>` reasoning blocks, `<tool_call>`/`<tool_response>` formatting, and 5-tier `reasoning_effort` (`none`, `low`, `high`, `xhigh`, with API clamping `minimal -> low`, `medium -> high`, `max -> xhigh`).
- **Single-GPU CUDA fast path & entropy-prioritized hybrid Strata (`qwen4_gpu.cuh`):**
  - Supports every GGUF quantization used across `UD-IQ2_S`, `UD-Q4_K_XL`, and `UD-Q8_K_XL` (`IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `F16`, `BF16`, `F32`) directly in-kernel with zero F32 weight expansion on decode.
  - Decode (`m <= 4`) runs Q8 quantized activations + warp-level `__dp4a` packed matvec kernels; prefill (`m >= 16`) runs FP16 Tensor Core `cublasGemmEx` for dense projections and GPU-sorted CSR grouped expert dispatch for MoE, with fused CUDA kernels for 4-stream mHC (`mhc_read`/`mhc_write`), 30× Gated DeltaNet (`conv`, L2 norm, recurrence, gated RMSNorm), and 10× Sparse QSA + Lightning Indexer.
  - **Hybrid VRAM/RAM/disk placement:** Non-expert matrices, DeltaNet states, QSA KV + Lightning Indexer K cache, and `blk.40` MTP stay pinned in VRAM; Engram `per_layer_token_embd.weight` stays in CPU RAM (excluded from GPU VRAM admission in `worker_requirement.cpp`); remaining VRAM holds whole-layer routed experts plus a dynamically sized hot-expert VRAM cache, while spilled layers stay pinned in host RAM with zero-copy mapped RAM slabs and dual-buffer async H2D streaming so both 8 GB GPUs (e.g. `qwen4-35b-q2-engram-q4`) and 24 GB+ GPUs run cleanly without OOM.
  - **Hybrid CUDA Graphs & built-in `blk.40` MTP speculative decoding:** Full-trunk decode plus adaptive MTP drafting (`blk.40`, `default_mtp_draft_len = 3` when fully GPU-resident and `hybrid_mtp_draft_len = 2` in hybrid expert-offload mode to avoid PCIe miss amplification and keep +63 MiB for hot experts, gracefully stepping down when VRAM is tight) and batched target verification execute inside captured CUDA Graphs with in-place hot-cache promotion (no graph recapture), deterministic bit-exact rollback of KV, DeltaNet, and Lightning Indexer state on draft rejection, exact greedy parity against non-speculative decoding, and lossless Leviathan stochastic Top-K/Top-P verification.
  - **Revision upgrades (`ModelStore`):** When a pinned Qwen 4 revision advances (such as the Dec 7 `blk.40` MTP weight refresh), `ModelStore` scans prior verified revision directories to hardlink unchanged `engram` and `mmproj` files with zero re-download, supports verified GGUF `blk.40.*` byte-range grafting into staging (falling back cleanly to a full download on any header/range/SHA-256 mismatch), and prunes superseded directories of the upgraded model ID after atomic promotion.
- **Native `mmproj-BF16` vision (`qwen4_vision.{hpp,cpp}`, `qwen4_vision_gpu.cuh`):** Implements Qwen 4's BF16 ViT + 2D spatial patch merger, 3D M-RoPE `(t, h, w)` + `rope_delta` position encoding, and `ple_image_token_id` masking on both GPU and host CPU. Automatically falls back to zero-extra-VRAM CPU execution when remaining GPU VRAM cannot accommodate the vision projector.

## Memory

- **Minimum:** model weights + vision projector + FP16 KV mirror, F32 short-conv/parameter and GPU boundary snapshot device state + VRAM headroom, plus host RAM for staging and prefix checkpoint state.
- **Context:** sized from the configured `HIKARI_LLM_CONTEXT_LIMIT` (default `65536`) or an explicit request context limit within the checkpoint's supported maximum.
- **Several GPUs:** the budget may span GPUs where supported, with per-GPU headroom enforced. At the default `IQ4_NL` quant and `65536` context, FP16 KV + GPU boundary device state (~2.67 GiB) allows the entire model to pack cleanly onto a single 24 GiB GPU, leaving other GPUs free for image and audio workloads.

## Scheduling

- Priority 1, shared with decisions: the highest.
- Within language requests, `interactive` requests (Kadan chat turns) run ahead of `background` requests between turns and can also cooperatively preempt an in-progress `background` generation at a token boundary (`InferenceOwner::run_preempting_interactive` + `Engine::suspend_live_request` / `resume_suspended_request`), saving the background turn's exact committed KV/recurrent state into `CheckpointPool` before resuming seamlessly—subject to the fairness bound (`max_priority_streak_ = 3`) so waiting background work never starves.
- `GET /v1/models` publishes hardware-derived `recommended_parallel_slots` and `max_concurrent_llm_slots` computed from connected LLM worker GPU VRAM and active checkpoint size (reserving 1 slot for interactive Kadan chat), and `CheckpointPool` expands up to `kMaxCheckpointPoolSlots = 8` on roomy hosts while protecting shared static-prefix entries from eviction ahead of per-conversation checkpoints. `qwen4exp` also supports optional GPU-resident DeltaNet/PLE boundary snapshots (`save_boundary` / `restore_boundary`) for zero-KV-copy prefix rewinds when running fully GPU-resident.
- While it is not loaded, other workers leave its minimum free where possible so chat can start beside an image (FLUX.2 Klein 4B) request.
- When idle lower-priority workers hold memory, it takes back the VRAM it lacks so GPU sharing between LLM and image generation works automatically without manual unloading.
- Any change to its budget closes the engine cleanly before releasing memory; the next request reloads within the new budget.

## Constraints

- Keep the decode path on batched `GgufWeights::project` with in-kernel
  dequantization. No F32 expansion of weights on that path.
- Never silently truncate chat history or substitute another model to force a fit.
