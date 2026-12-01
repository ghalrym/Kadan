#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kadan/inkling_gpu.hpp"
#include "kadan/inkling_variant.hpp"

namespace kadan {

// Versioned binary adapter format for Inkling 2 Mini (inkling2_loop):
//   - Stacked dense non-expert FP16 LoRA (attention + loop control projections)
//   - Optional GPU-resident Shared Residual FFN ("129th Expert") per personal domain
//   - Extensible header layout ready for wider FFNs or routed personal mini-MoE in v3+.
inline constexpr std::array<char, 8> kInklingAdapterMagic = {
    'K', 'A', 'D', 'N', '_', 'A', 'D', 'P'
};
inline constexpr std::uint32_t kInklingAdapterFormatVersion = 1;
inline constexpr std::size_t kMaxAdapterSlots = 4;  // off, chat, harness, candidate
inline constexpr std::size_t kMaxStackedLoraRank = 64;
inline constexpr std::size_t kMaxResidualFfnDim = 512;
inline constexpr std::size_t kMaxAdapterFileBytes = 512ULL * 1024 * 1024;

enum class AdapterKind : std::uint8_t {
    lora = 0,
    residual_ffn = 1,
    bundle = 2,
};

enum class AdapterDomain : std::uint8_t {
    cognitive = 0,
    chat = 1,
    harness = 2,
};

enum class AdapterSlotMode : std::uint8_t {
    off = 0,
    active = 1,
    candidate = 2,
};

enum class AdapterTaskClass : std::uint8_t {
    persona_chat = 0,
    harness = 1,
    web_search = 2,
    judge_eval = 3,
};

// Strictly GPU-resident dense non-expert projection targets on Inkling 2 Mini.
// Leaves all 128 routed MoE experts and mmproj vision weights untouched.
enum class LoraTargetKind : std::uint8_t {
    attn_q = 0,
    attn_k = 1,
    attn_v = 2,
    attn_o = 3,
    attn_gate = 4,
    loop_ctrl_down = 5,
    loop_ctrl_gain = 6,
    loop_ctrl_forget = 7,
};

inline constexpr std::size_t kAttnLoraTargetsPerLayer = 5;
inline constexpr std::size_t kLoopCtrlLoraTargetsPerCtrl = 3;
inline constexpr std::size_t kTotalAttnLoraTargets =
    InklingGeometry::n_phys * kAttnLoraTargetsPerLayer;  // 120
inline constexpr std::size_t kTotalLoopLoraTargets = InklingGeometry::loop_core_len
                                                     * InklingGeometry::loop_ctrl_count
                                                     * kLoopCtrlLoraTargetsPerCtrl;
inline constexpr std::size_t kTotalLoraTargets =
    kTotalAttnLoraTargets + kTotalLoopLoraTargets;  // 264

struct LoraTargetKey {
    std::uint8_t phys_layer = 0;  // 0..23 for attn_*, 6..17 for loop_ctrl_*
    std::uint8_t ctrl_index = 0;  // 0 for attn_*, 0..3 (q, k, v, ffn) for loop_ctrl_*
    LoraTargetKind kind = LoraTargetKind::attn_q;

    bool operator==(const LoraTargetKey&) const = default;
};

struct LoraTargetDims {
    std::size_t in = 0;
    std::size_t out = 0;
};

inline constexpr bool is_loop_lora_target(LoraTargetKind kind) {
    return kind == LoraTargetKind::loop_ctrl_down
           || kind == LoraTargetKind::loop_ctrl_gain
           || kind == LoraTargetKind::loop_ctrl_forget;
}

inline constexpr bool is_valid_lora_target(LoraTargetKey key) {
    if (is_loop_lora_target(key.kind)) {
        return key.phys_layer >= InklingGeometry::loop_start
               && key.phys_layer < InklingGeometry::loop_end
               && key.ctrl_index < InklingGeometry::loop_ctrl_count;
    }
    return key.phys_layer < InklingGeometry::n_phys && key.ctrl_index == 0;
}

inline constexpr LoraTargetDims lora_target_dims(LoraTargetKey key) {
    using G = InklingGeometry;
    switch (key.kind) {
    case LoraTargetKind::attn_q:
        return {G::n_embd, G::n_embd_q};
    case LoraTargetKind::attn_k:
        return {G::n_embd, G::n_embd_k_gqa};
    case LoraTargetKind::attn_v:
        return {G::n_embd, G::n_embd_k_gqa};
    case LoraTargetKind::attn_o:
        return {G::n_embd_q, G::n_embd};
    case LoraTargetKind::attn_gate:
        return {G::n_embd, G::n_embd_q};
    case LoraTargetKind::loop_ctrl_down:
        return {2 * G::n_embd, G::loop_gate_rank};
    case LoraTargetKind::loop_ctrl_gain:
        return {G::loop_gate_rank, G::n_embd};
    case LoraTargetKind::loop_ctrl_forget:
        return {G::loop_gate_rank, G::n_embd};
    }
    return {0, 0};
}

// Dense index [0..kTotalLoraTargets) for O(1) device and host lookup.
inline constexpr std::size_t lora_target_index(LoraTargetKey key) {
    if (!is_loop_lora_target(key.kind)) {
        return std::size_t(key.phys_layer) * kAttnLoraTargetsPerLayer
               + std::size_t(key.kind);
    }
    const std::size_t loop_idx =
        std::size_t(key.phys_layer) - InklingGeometry::loop_start;
    const std::size_t kind_off =
        std::size_t(key.kind) - std::size_t(LoraTargetKind::loop_ctrl_down);
    return kTotalAttnLoraTargets
           + (loop_idx * InklingGeometry::loop_ctrl_count + std::size_t(key.ctrl_index))
                 * kLoopCtrlLoraTargetsPerCtrl
           + kind_off;
}

inline constexpr LoraTargetKey lora_target_from_index(std::size_t idx) {
    if (idx < kTotalAttnLoraTargets) {
        return {
            static_cast<std::uint8_t>(idx / kAttnLoraTargetsPerLayer),
            0,
            static_cast<LoraTargetKind>(idx % kAttnLoraTargetsPerLayer)
        };
    }
    const std::size_t rem = idx - kTotalAttnLoraTargets;
    const std::size_t per_layer =
        InklingGeometry::loop_ctrl_count * kLoopCtrlLoraTargetsPerCtrl;
    const std::size_t loop_idx = rem / per_layer;
    const std::size_t inner = rem % per_layer;
    const std::size_t ctrl = inner / kLoopCtrlLoraTargetsPerCtrl;
    const std::size_t kind_off = inner % kLoopCtrlLoraTargetsPerCtrl;
    return {
        static_cast<std::uint8_t>(InklingGeometry::loop_start + loop_idx),
        static_cast<std::uint8_t>(ctrl),
        static_cast<LoraTargetKind>(
            std::size_t(LoraTargetKind::loop_ctrl_down) + kind_off
        )
    };
}

std::optional<AdapterKind> parse_adapter_kind(std::string_view value);
std::string_view adapter_kind_name(AdapterKind kind);
std::optional<AdapterDomain> parse_adapter_domain(std::string_view value);
std::string_view adapter_domain_name(AdapterDomain domain);
std::optional<AdapterSlotMode> parse_adapter_slot_mode(std::string_view value);
std::string_view adapter_slot_mode_name(AdapterSlotMode mode);
std::optional<AdapterTaskClass> parse_adapter_task_class(std::string_view value);
std::string_view adapter_task_class_name(AdapterTaskClass task_class);

// Portable IEEE-754 binary16 conversion (round-to-nearest-even).
std::uint16_t f32_to_fp16(float value);
float fp16_to_f32(std::uint16_t bits);

struct AdapterMetadata {
    std::uint32_t format_version = kInklingAdapterFormatVersion;
    AdapterKind adapter_kind = AdapterKind::lora;
    AdapterDomain domain = AdapterDomain::cognitive;
    std::uint16_t rank = 0;
    float alpha = 0.0f;
    std::uint16_t hidden_dim = 0;  // 0, 128, or 256 for Shared Residual FFN
    float ffn_scale = 1.0f;
    std::uint32_t flags = 0;
    std::string adapter_id;
    std::string base_model_id;
    std::string weight_variant;  // "base" or "abliterated"
    std::string quant;           // "iq4-nl" or "q8-0"
};

struct LoraMatrixPair {
    LoraTargetKey key{};
    std::size_t in = 0;
    std::size_t out = 0;
    std::size_t rank = 0;
    // Row-major FP16 matrices: A is [rank, in], B is [out, rank].
    std::vector<std::uint16_t> a_fp16;
    std::vector<std::uint16_t> b_fp16;
};

struct ResidualFfnLayer {
    std::uint8_t phys_layer = 0;  // 0..23
    std::size_t hidden_dim = 0;   // e.g. 128 or 256
    // Row-major FP16 matrices:
    //   w_gate: [hidden_dim, n_embd]
    //   w_up:   [hidden_dim, n_embd]
    //   w_down: [n_embd, hidden_dim] (zero-initialized on creation)
    std::vector<std::uint16_t> w_gate_fp16;
    std::vector<std::uint16_t> w_up_fp16;
    std::vector<std::uint16_t> w_down_fp16;
};

struct InklingAdapter {
    AdapterMetadata meta;
    std::vector<LoraMatrixPair> lora_layers;
    std::vector<ResidualFfnLayer> residual_ffn_layers;
};

// Creates a zero-initialized (exact identity) LoRA / Residual FFN / bundle adapter
// with all dense targets allocated to the canonical Inkling 2 Mini dimensions.
InklingAdapter make_zero_inkling_adapter(const AdapterMetadata& meta);

// Validates metadata, dimensions, domain rules, and finiteness of all FP16 weights.
void validate_inkling_adapter(const InklingAdapter& adapter);

// Versioned little-endian binary serialization and parsing ("KADN_ADP" v1).
std::vector<std::byte> serialize_inkling_adapter(const InklingAdapter& adapter);
InklingAdapter parse_inkling_adapter(std::span<const std::byte> bytes);
void save_inkling_adapter_file(
    const std::filesystem::path& path, const InklingAdapter& adapter
);
InklingAdapter load_inkling_adapter_file(const std::filesystem::path& path);

// Composed stacked device/host slot holding:
//   - Rank-concatenated LoRA [A_cog; A_dom] and pre-scaled [B_cog * s_cog, B_dom *
//   s_dom]
//     so `y += lora_scale * B_eff(A_eff x)` runs with zero extra kernel launches.
//   - Active domain's GPU-resident Shared Residual FFN ("129th Expert") across 24
//   layers.
struct StackedLoraEntry {
    std::size_t in = 0;
    std::size_t out = 0;
    std::size_t rank = 0;
    std::vector<std::uint16_t> a_fp16;  // [rank, in]
    std::vector<std::uint16_t> b_fp16;  // [out, rank] (already multiplied by alpha / r)
};

struct StackedAdapterSlot {
    std::string cognitive_adapter_id;
    std::string domain_adapter_id;
    std::optional<AdapterDomain> active_domain;
    std::uint16_t max_lora_rank = 0;
    std::uint16_t ffn_hidden_dim = 0;
    float default_lora_scale = 0.0f;
    float default_ffn_scale = 0.0f;
    std::array<StackedLoraEntry, kTotalLoraTargets> lora{};
    std::array<ResidualFfnLayer, InklingGeometry::n_phys> residual_ffn{};

    bool has_lora() const {
        return max_lora_rank > 0;
    }

    bool has_residual_ffn() const {
        return ffn_hidden_dim > 0;
    }

    bool empty() const {
        return !has_lora() && !has_residual_ffn();
    }
};

// Composes optional `cognitive` foundation LoRA with optional personal `domain`
// (`chat` or `harness`) LoRA + Shared Residual FFN into one stacked slot buffer.
StackedAdapterSlot
compose_stacked_adapter(const InklingAdapter* cognitive, const InklingAdapter* domain);

// Exact reference F32 computation over FP16 adapter weights (used by Strata/host
// execution and verified against CUDA kernels in unit tests):
//   dst[r, o] += scale * sum_k B[o, k] * (sum_i A[k, i] * x[r, i])
void apply_lora_fp16_f32(
    const StackedLoraEntry& entry,
    std::span<const float> x,
    std::span<float> dst,
    std::size_t rows,
    float scale
);

// Exact reference F32 computation for the Shared Residual FFN ("129th Expert"):
//   dst[r, d] += scale * sum_h W_down[d, h] * (SiLU(W_gate x)[h] * (W_up x)[h])
void apply_residual_ffn_fp16_f32(
    const ResidualFfnLayer& layer,
    std::span<const float> x,
    std::span<float> dst,
    std::size_t rows,
    float scale
);

// Exact VRAM accounting helpers (pure C++, unit-testable without CUDA).
std::size_t inkling_stacked_lora_vram_bytes(std::size_t stacked_rank);
std::size_t inkling_residual_ffn_vram_bytes(std::size_t hidden_dim);
std::size_t inkling_adapter_scratch_bytes(
    std::size_t max_rows, std::size_t stacked_rank, std::size_t hidden_dim
);
std::size_t inkling_adapter_vram_bytes(
    std::size_t stacked_rank, std::size_t hidden_dim, std::size_t max_rows = 512
);

// Prefix / CheckpointPool / GPU boundary cache fencing keyed by
// (weight_variant, cognitive_adapter_id, domain_adapter_id).
// Returns plain `weight_variant` when both adapter IDs are empty for full
// backward compatibility with adapter-off prefix caches.
std::string format_adapter_cache_tag(
    std::string_view weight_variant,
    std::string_view cognitive_adapter_id = {},
    std::string_view domain_adapter_id = {}
);

// Deterministic 64-bit hash of the composite cache tag for GPU boundary slots.
std::uint64_t hash_adapter_cache_tag(std::string_view cache_tag);

struct AdapterRoutingInput {
    std::string active_model_id;
    InklingVariant active_variant = InklingVariant::base;
    AdapterTaskClass task_class = AdapterTaskClass::persona_chat;
    AdapterSlotMode slot_mode = AdapterSlotMode::active;
    bool web_search_mode = false;
    std::optional<AdapterDomain> requested_domain;
    std::string cognitive_adapter_id;
    std::string cognitive_quant;
    std::string domain_adapter_id;
    std::string domain_weight_variant;
    std::string domain_quant;
};

struct AdapterRoutingDecision {
    bool allowed = false;
    bool bypassed = false;
    bool use_cognitive = false;
    bool use_domain = false;
    std::optional<AdapterDomain> effective_domain;
    float lora_scale = 0.0f;
    float ffn_scale = 0.0f;
    std::string effective_cognitive_id;
    std::string effective_domain_id;
    std::string cache_tag;
    std::uint64_t cache_tag_hash = 0;
    std::string error;
};

// Enforces strict variant, domain, and web-search isolation rules:
//   - Web search mode / slot off: all adapters strictly bypassed (scale=0) on `base`.
//   - `cognitive` LoRA: composes across `base` and `abliterated` at matching quant.
//   - `chat` adapter: allowed only on `persona_chat` (or `judge_eval` targeting
//   `chat`).
//   - `harness` adapter: allowed only on `harness` (or `judge_eval` targeting
//   `harness`)
//     on `base` weights.
AdapterRoutingDecision resolve_adapter_routing(const AdapterRoutingInput& input);

// Pure C++ multi-slot adapter bank tracking pre-mounted slots (`off`, `chat`,
// `harness`, `candidate`) for <1 ms instant zero-recapture switching.
class AdapterSlotBank {
public:
    struct SlotState {
        bool mounted = false;
        std::string label;
        StackedAdapterSlot slot;
        std::size_t vram_bytes = 0;
    };

    AdapterSlotBank();

    void mount(unsigned slot_idx, std::string label, StackedAdapterSlot slot);
    void unmount(unsigned slot_idx);
    void clear();

    bool select(unsigned slot_idx, float lora_scale, float ffn_scale);
    void bypass();

    unsigned active_slot_index() const {
        return active_slot_;
    }

    float active_lora_scale() const {
        return active_lora_scale_;
    }

    float active_ffn_scale() const {
        return active_ffn_scale_;
    }

    const StackedAdapterSlot* active_slot() const;
    const SlotState& slot_state(unsigned slot_idx) const;
    std::size_t total_vram_bytes() const;

private:
    std::array<SlotState, kMaxAdapterSlots> slots_{};
    unsigned active_slot_ = 0;
    float active_lora_scale_ = 0.0f;
    float active_ffn_scale_ = 0.0f;
};

}  // namespace kadan
