#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>

#include "kadan/checkpoint.hpp"
#include "kadan/gguf_checkpoint.hpp"
#include "kadan/inference_cache.hpp"
#include "kadan/inkling_adapter.hpp"
#include "kadan/model_worker.hpp"
#include "kadan/text_prefix.hpp"
#include "kadan/text_projection_timing.hpp"
#include "kadan/text_state.hpp"
#include "kadan/worker_compute.hpp"

namespace kadan::text {
// Native text + vision engine for the GGUF checkpoint: inkling2_loop + inkling2v.
// Checkpoint data stays on disk; projections stream packed rows through the
// worker's bounded device banks and layer math is F32 on the host.

// Validates the exact metadata contract of a supported architecture and
// returns its config model type ("inkling2_loop").
std::string validate_metadata(const checkpoint::GgufMetadata&);
// Validates the config.json derived from that metadata.
void validate_config(const char* root, std::shared_ptr<checkpoint::MemoryBudget>);

// Pre-projected image embeddings that replace prompt tokens starting at `offset`
// (absolute prompt position) without applying token_embd_norm. For models with
// 2D M-RoPE (Qwen4), `grid_w` and `grid_h` hold the post-merge spatial grid
// dimensions (`grid_w * grid_h == tokens`).
struct ImageSpan {
    std::size_t offset = 0;
    std::size_t tokens = 0;
    std::vector<float> embeddings;
    std::size_t grid_w = 0;
    std::size_t grid_h = 0;
};

// Returns the exact number of Inkling 2 vision tokens a PNG image produces.
std::size_t image_token_count(std::span<const std::uint8_t> png_bytes);
// Returns the exact number of Qwen 4 vision tokens a PNG image produces.
std::size_t qwen4_image_token_count(std::span<const std::uint8_t> png_bytes);

// host covers metadata, parameters, live state, checkpoint_pool, and scratch.
// cache is host RAM for weight slices that do not win VRAM residency; zero
// streams them from disk. device_state is the full-context GPU KV/recurrent/
// parameter state envelope. checkpoint_pool is the host CheckpointPool budget
// (at least one full-context state slot; expanded up to kMaxCheckpointPoolSlots
// when spare host RAM is available). variant_delta is the packed byte size of
// Inkling variant-differing tensors used to keep pinned-host swap headroom.
struct Plan {
    std::size_t context, host, packed, tensors, execution_weights,
        cache = 0, device_state = 0, checkpoint_pool = 0, variant_delta = 0;
};

inline constexpr std::size_t kBaselineCheckpointPoolSlots = 4;
inline constexpr std::size_t kMaxCheckpointPoolSlots = 8;
inline constexpr std::size_t kChatHostHeadroomBytes = 4ULL * 1024 * 1024 * 1024;
#ifdef KADAN_UNIFIED_MEMORY
// Minimum host headroom required to admit a chat engine on unified-memory Metal
// hosts (beside the OS probe margin and Metal device headroom).
inline constexpr std::size_t kChatMinHostHeadroomBytes = 512ULL * 1024 * 1024;
#else
inline constexpr std::size_t kChatMinHostHeadroomBytes = kChatHostHeadroomBytes;
#endif
// Extra VRAM cushion above packed weights + full device state before treating
// the model as fully GPU-resident (covers runtime scratch, vision & alignment).
inline constexpr std::size_t kFullGpuResidencyCushionBytes = 1536ULL * 1024 * 1024;

// Sizes `layout.checkpoint_pool`, `layout.host`, and `layout.cache` from the
// worker's available host RAM and GPU VRAM budgets:
//  1. Small-VRAM hybrid systems keep priority host RAM (`layout.cache`) for
//     weights that do not fit in VRAM.
//  2. Concurrent conversations get up to `kBaselineCheckpointPoolSlots` (4)
//     full-context state slots in CheckpointPool ahead of optional swap reserve.
//  3. Variant hot-swaps retain `2 * variant_delta` unreserved host RAM above
//     headroom so `select_inkling_swap_tier()` picks `pinned_host_ram` rather
//     than falling back to slow disk `stream_repack`.
//  4. Roomy hosts expand CheckpointPool up to `kMaxCheckpointPoolSlots` (8) for
//     parallel subagent swarms without sacrificing pinned swap headroom.
//  5. Remaining host RAM goes to `layout.cache` (capped at `layout.packed`).
inline void plan_chat_host_memory(
    Plan& layout, std::size_t available_host_bytes, std::size_t available_gpu_bytes
) {
    if (layout.host > available_host_bytes
        || available_host_bytes - layout.host < kChatHostHeadroomBytes) {
        layout.cache = 0;
        return;
    }
    std::size_t excess = available_host_bytes - layout.host - kChatHostHeadroomBytes;

    const std::size_t device_overhead =
        layout.device_state > std::numeric_limits<std::size_t>::max()
                                  - kFullGpuResidencyCushionBytes
            ? std::numeric_limits<std::size_t>::max()
            : layout.device_state + kFullGpuResidencyCushionBytes;
    const std::size_t usable_vram = available_gpu_bytes > device_overhead
                                        ? available_gpu_bytes - device_overhead
                                        : 0;
    const std::size_t priority_weight_cache =
        layout.packed > usable_vram ? layout.packed - usable_vram : 0;

    // 1. Protect hybrid offloaded weights first so small-VRAM systems never regress.
    const std::size_t base_cache = std::min(priority_weight_cache, excess);
    excess -= base_cache;

    // 2. Expand CheckpointPool up to kBaselineCheckpointPoolSlots (base already has 1).
    const std::size_t one_slot = layout.checkpoint_pool;
    if (one_slot > 0 && kBaselineCheckpointPoolSlots > 1) {
        const std::size_t extra_slots = kBaselineCheckpointPoolSlots - 1;
        const std::size_t max_extra_pool =
            one_slot > std::numeric_limits<std::size_t>::max() / extra_slots
                ? std::numeric_limits<std::size_t>::max()
                : one_slot * extra_slots;
        const std::size_t extra_pool = std::min(max_extra_pool, excess);
        layout.checkpoint_pool += extra_pool;
        layout.host += extra_pool;
        excess -= extra_pool;
    }

    // 3. Keep 2 * variant_delta unreserved in host RAM (above the 4 GiB headroom)
    //    so Inkling variant hot-swaps select pinned_host_ram (~200 ms) instead of
    //    disk stream_repack (~1.2 s).
    const std::size_t swap_reserve =
        layout.variant_delta > std::numeric_limits<std::size_t>::max() / 2
            ? std::numeric_limits<std::size_t>::max()
            : layout.variant_delta * 2;
    const std::size_t reserved_for_swap = std::min(swap_reserve, excess);
    excess -= reserved_for_swap;

    // 4. On roomy hosts, expand CheckpointPool further up to kMaxCheckpointPoolSlots
    //    so parallel subagent swarms keep more conversations warm in RAM.
    if (one_slot > 0 && kMaxCheckpointPoolSlots > kBaselineCheckpointPoolSlots) {
        const std::size_t burst_slots =
            kMaxCheckpointPoolSlots - kBaselineCheckpointPoolSlots;
        const std::size_t max_burst_pool =
            one_slot > std::numeric_limits<std::size_t>::max() / burst_slots
                ? std::numeric_limits<std::size_t>::max()
                : one_slot * burst_slots;
        const std::size_t burst_pool = std::min(max_burst_pool, excess);
        layout.checkpoint_pool += burst_pool;
        layout.host += burst_pool;
        excess -= burst_pool;
    }

    // 5. Give any remaining host RAM to the weight cache (capped at packed).
    const std::size_t extra_cache =
        layout.packed > base_cache ? std::min(layout.packed - base_cache, excess) : 0;
    layout.cache = base_cache + extra_cache;
}

Plan plan(
    const char* root, std::size_t context, const std::atomic_bool* cancel = nullptr
);

struct PrefixSnapshot final : serving::InferenceCache {
    Prefix prefix;
    ModelState state;
    std::vector<ImageTag> images;
    std::vector<WeightIdentity> weights;
    std::string variant;
    std::size_t context = 0;
    Bytes bytes() const override;
};

class Engine final : public serving::ResidentEngine {
public:
    Engine(
        const char* root,
        Plan,
        const ComputePlan&,
        std::shared_ptr<Resources> owner = {},
        const std::atomic_bool* cancel = nullptr,
        std::string initial_variant = {}
    );
    ~Engine() override;
    void set_cancel(const std::atomic_bool&);
    // Hot-swaps differing weights to `target_root` / `target_variant` in place
    // while keeping shared weights, GPU buffers, CUDA Graph, and variant-tagged
    // checkpoints intact. Returns false if full reload is required.
    bool switch_variant(
        const char* target_root,
        std::string_view target_variant,
        const std::atomic_bool& cancel
    );
    std::string_view architecture() const;
    std::string_view active_variant() const;
    std::string_view active_cache_tag() const;
    double last_weight_swap_ms() const;
    // Mounts/selects a composed stacked adapter slot (or bypasses when slot is
    // null / scales are 0) and tags Prefix, CheckpointPool, and GPU boundaries
    // with `(weight_variant, cognitive_adapter_id, domain_adapter_id)`.
    bool configure_adapters(
        unsigned slot_idx,
        const StackedAdapterSlot* slot,
        float lora_scale,
        float ffn_scale,
        std::string_view cognitive_adapter_id,
        std::string_view domain_adapter_id,
        const std::atomic_bool& cancel
    );
    serving::Info info() const override;
    std::size_t begin_request(
        std::span<const unsigned> prompt,
        std::string_view conversation,
        bool reuse_prefix
    ) override;
    std::size_t begin_request(
        std::span<const unsigned> prompt,
        std::string_view conversation,
        bool reuse_prefix,
        std::span<const ImageTag> prompt_images
    );

    struct SuspendedRequest {
        std::string conversation;
        std::vector<unsigned> tokens;
        std::vector<ImageTag> images;
        std::string variant;
    };

    void end_request() override;
    // Cooperatively suspends an active request (e.g. a background subagent
    // yielding to an interactive Kadan chat turn) by saving its exact committed
    // KV/recurrent state into CheckpointPool and marking the engine idle.
    SuspendedRequest suspend_live_request(std::string_view conversation);
    // Resumes a previously suspended request from CheckpointPool at its exact
    // committed token length (no extra prompt tokens required).
    bool resume_suspended_request(const SuspendedRequest& saved);
    // Clears transient active/poisoned request state without wiping the
    // cross-conversation CheckpointPool (used when aborting a transient run
    // such as a cancelled decision evaluation).
    void abort_request();
    // Removes any CheckpointPool entries belonging to `conversation`.
    void forget_conversation(std::string_view conversation);
    // Prefill of the next request keeps a host copy of the model state after
    // this many prompt tokens (zero for none). A later request in the same
    // conversation whose prompt extends those tokens resumes from that copy
    // when the live state has moved past them, as when callers replace the
    // last message each turn.
    void checkpoint_at(std::size_t tokens);
    // Keeps a cross-conversation static prefix checkpoint (exact token match,
    // no images) after this many prompt tokens during prefill.
    void checkpoint_static_at(std::size_t tokens);
    double last_cache_restore_ms() const;
    Footprint prefix_memory() const;
    std::unique_ptr<PrefixSnapshot> take_prefix();
    bool restore_prefix(std::unique_ptr<PrefixSnapshot>);
    std::size_t stored_prefix_tokens() const;
    std::string_view prefix_reason() const;
    void park() override;
    void reset() override;
    // Encodes a PNG image through the companion mmproj vision encoder into
    // [tokens * n_embd] projected embeddings ready for prefill().
    ImageSpan encode_image(std::span<const std::uint8_t> png_bytes);
    ImageSpan encode_image(std::span<const std::uint8_t> png_bytes, bool allow_gpu);
    // Returns the exact vision token count for the loaded model's architecture.
    std::size_t image_token_count(std::span<const std::uint8_t> png_bytes) const;
    // false commits a token without computing the vocabulary projection.
    serving::Token step(unsigned token, bool logits) override;
    // Commits a single token and returns the full vocabulary logits for custom
    // sampling.
    std::vector<float> step_logits(unsigned token);
    // Optional GPU-side penalty-free softmax(logits / temperature) or top-k/top-p
    // sampling inside the captured decode CUDA Graph; returns nullopt if unsupported.
    std::optional<serving::Token> step_sample(
        unsigned token,
        float temperature,
        std::uint64_t rng_seed,
        float top_p = 1.0f,
        std::size_t top_k = 0
    );
    // Optional pipelined async single-token decode: launches the next GPU CUDA
    // Graph step without blocking so host detokenization and streaming overlap
    // with GPU execution. Returns false if synchronous step/step_sample is needed.
    bool begin_step_async(
        unsigned token, bool stochastic, float temperature, std::uint64_t rng_seed
    );
    serving::Token finish_step_async();
    void abort_step_async() noexcept;

    struct VerifyGreedyResult {
        std::size_t accepted_drafts = 0;
        serving::Token next;
    };

    // Optional lossless greedy speculative verification: evaluates tokens[0]
    // plus draft tokens[1..k] in one GPU pass, commits accepted tokens + exact
    // short-conv/KV state, and returns the exact next token (or nullopt if
    // unsupported).
    bool supports_verify_greedy() const noexcept;
    std::optional<VerifyGreedyResult> verify_greedy(std::span<const unsigned> tokens);

    struct MtpStepResult {
        std::vector<serving::Token> tokens;
        std::size_t drafted = 0;
        std::size_t accepted = 0;
    };

    struct MtpStats {
        std::uint64_t rounds = 0;
        std::uint64_t drafted_tokens = 0;
        std::uint64_t accepted_tokens = 0;
    };

    // Optional built-in blk.40 MTP speculative decoding (greedy when temperature <= 0,
    // lossless Leviathan rejection sampling when temperature > 0).
    bool supports_mtp() const noexcept;
    std::optional<MtpStepResult> step_mtp(
        unsigned token,
        std::size_t n_max,
        float temperature,
        std::uint64_t rng_seed,
        float top_p = 1.0f,
        std::size_t top_k = 0
    );
    MtpStats mtp_stats() const noexcept;
    // Optional isolated GPU batch decision evaluation that preserves live chat
    // KV/boundaries/CUDA Graph without host D2H/H2D round-trips and projects
    // only the sparse candidate readout rows. Returns nullopt if unsupported.
    std::optional<std::vector<std::vector<float>>> evaluate_decisions(
        std::span<const unsigned> shared_prefix,
        std::span<const std::span<const unsigned>> suffixes,
        std::span<const std::span<const std::uint32_t>> readout_ids
    );
    bool eos(unsigned token) const;
    std::size_t committed_tokens() const;
    // Layer-major bounded prefill. Progress token counts commit only after all
    // layers of a chunk; failures poison the request state until reset.
    serving::Token prefill(
        std::span<const unsigned>,
        const std::function<void(const char*, std::size_t)>& progress
    );
    serving::Token prefill(
        std::span<const unsigned>,
        std::span<const ImageSpan> images,
        const std::function<void(const char*, std::size_t)>& progress
    );
    // Single-forward-pass prefill returning the final token's full vocabulary
    // logits without autoregressive decoding.
    std::vector<float> prefill_logits(
        std::span<const unsigned>,
        const std::function<void(const char*, std::size_t)>& progress
    );
    std::vector<float> prefill_logits(
        std::span<const unsigned>,
        std::span<const ImageSpan> images,
        const std::function<void(const char*, std::size_t)>& progress
    );
    void close() override;
    std::shared_ptr<Resources> resources() const;

    // Work since the previous call, and current weight residency.
    struct Timing {
        double projection_seconds, attention_seconds, prepare_seconds, device_seconds,
            host_wait_seconds, recurrent_seconds;
        std::size_t projections, batches;
        std::uint64_t streamed_bytes, host_bytes, packed_bytes, device_bytes, ram_bytes;
        std::size_t device_slices, ram_slices;
        ProjectionTiming projection_detail;
    };

    Timing take_timing();
    void set_projection_timing(bool enabled);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace kadan::text
