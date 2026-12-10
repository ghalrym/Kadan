#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kadan/gguf_quantization.hpp"
#include "kadan/text_state.hpp"
#include "kadan/weight_identity.hpp"

namespace kadan {

// Compile-time geometry of Inkling 2 Mini (inkling2_loop), shared between the
// host reference model, the GPU-resident CUDA executor, and unit tests.
struct InklingGeometry {
    static constexpr std::size_t n_phys = 24;
    static constexpr std::size_t n_embd = 2304;
    static constexpr std::size_t n_heads = 24;
    static constexpr std::size_t n_kv_heads = 8;
    static constexpr std::size_t head_dim = 128;
    static constexpr std::size_t n_embd_k_gqa = n_kv_heads * head_dim;  // 1024
    static constexpr std::size_t n_embd_q = n_heads * head_dim;         // 3072
    static constexpr std::size_t n_rel = 16;
    static constexpr std::size_t n_rel_extent = 1024;
    static constexpr std::size_t n_swa_window = 1024;
    static constexpr std::size_t n_block_size = 6;
    static constexpr std::size_t n_conv = 4;
    static constexpr std::size_t n_conv_hist = n_conv - 1;  // 3
    static constexpr std::size_t n_conv_channels =
        2 * n_embd_k_gqa + 2 * n_embd;  // 6656
    static constexpr std::size_t n_vocab_padded = 201024;
    static constexpr std::size_t n_vocab_unpadded = 200058;
    static constexpr std::size_t n_experts = 128;
    static constexpr std::size_t n_experts_used = 8;
    static constexpr std::size_t n_ff_exp = 1152;
    static constexpr std::size_t loop_start = 6;
    static constexpr std::size_t loop_end = 18;
    static constexpr std::size_t loop_core_len = loop_end - loop_start;  // 12
    static constexpr std::size_t loop_passes = 3;
    static constexpr std::size_t loop_gate_rank = 64;
    static constexpr std::size_t loop_ctrl_count = 4;
    static constexpr std::size_t n_slots =
        n_phys + (loop_passes - 1) * loop_core_len;  // 48
    static constexpr std::size_t n_swa_slots = 40;
    static constexpr std::size_t n_gpu_boundary_slots = 2;

    // Q8_0 GPU KV mirror row layout (per K or V half, 64-byte aligned):
    //   [n_embd_k_gqa int8_t quantized values (1024 B)]
    //   + [n_embd_k_gqa / 32 __half scales (64 B)] = 1088 B.
    static constexpr std::size_t n_kv_q8_blocks = n_embd_k_gqa / 32;  // 32
    static constexpr std::size_t kv_q8_scales_offset = n_embd_k_gqa;  // 1024
    static constexpr std::size_t kv_q8_row_bytes =
        n_embd_k_gqa + n_kv_q8_blocks * sizeof(std::uint16_t);  // 1088

    static constexpr bool is_swa_phys(std::size_t ip) {
        return (ip % n_block_size) != (n_block_size - 1);
    }

    static constexpr std::size_t slot_phys(std::size_t slot) {
        return slot < n_phys ? slot : loop_start + (slot - n_phys) % loop_core_len;
    }

    static constexpr std::size_t
    slot_kv_capacity(std::size_t slot, std::size_t context) {
        return is_swa_phys(slot_phys(slot)) ? std::min(context, n_swa_window) : context;
    }

    static constexpr std::size_t
    slot_ring_capacity(std::size_t slot, std::size_t context) {
        return is_swa_phys(slot_phys(slot)) ? 2 * slot_kv_capacity(slot, context)
                                            : context;
    }
};

// Compile-time geometry and pure-C++ admission/math contracts for Thinking
// Machines' official first-party Inkling 2 Mini DSpark drafter (`mtp.safetensors`).
// Kept cleanly separated from `InklingGeometry` so alternative draft modules can
// reuse the target verification boundary without pulling third-party weights.
struct InklingMtpGeometry {
    static constexpr std::size_t n_layers = 3;
    static constexpr std::size_t n_embd = InklingGeometry::n_embd;          // 2304
    static constexpr std::size_t n_heads = InklingGeometry::n_heads;        // 24
    static constexpr std::size_t n_kv_heads = InklingGeometry::n_kv_heads;  // 8
    static constexpr std::size_t head_dim = InklingGeometry::head_dim;      // 128
    static constexpr std::size_t n_embd_q = n_heads * head_dim;             // 3072
    static constexpr std::size_t n_embd_k_gqa = n_kv_heads * head_dim;      // 1024
    static constexpr std::size_t n_ff = 9216;
    static constexpr std::size_t block_size = 8;
    static constexpr std::size_t max_draft_tokens = block_size - 1;  // 7
    // Empirically optimal default draft count for Inkling's 128-expert top-8 MoE
    // verification (B = 4 fits 100%-occupancy MaxM=4 verify kernels and balances
    // unique-expert HBM reads against accepted tokens/round; overridable 1..7 via
    // HIKARI_INKLING_MTP_DRAFT_TOKENS).
    static constexpr std::size_t default_draft_tokens = 3;
    static constexpr std::size_t markov_rank = 256;
    static constexpr std::size_t rnn_in_dim = 2 * markov_rank + 2 * n_embd;  // 5120
    static constexpr std::size_t rnn_out_dim = 3 * markov_rank;              // 768
    static constexpr std::size_t n_target_layers = 4;
    static constexpr std::array<std::size_t, n_target_layers> target_layer_ids = {
        5, 23, 41, 48
    };
    static constexpr std::size_t swa_window = 1024;
    static constexpr std::size_t swa_ring_capacity = 2 * swa_window;  // 2048
    static constexpr std::size_t n_vocab_padded = InklingGeometry::n_vocab_padded;
    static constexpr std::size_t n_vocab_unpadded = InklingGeometry::n_vocab_unpadded;
    static constexpr float rms_eps = 1e-6f;
    static constexpr float rope_theta = 1000000.0f;
    static constexpr float final_logit_softcap = 30.0f;

    static constexpr bool is_swa_layer(std::size_t il) noexcept {
        return il == 0 || il == 2;
    }

    static constexpr std::size_t
    layer_kv_capacity(std::size_t il, std::size_t context) noexcept {
        return is_swa_layer(il) ? std::min(context, swa_window) : context;
    }

    static constexpr std::size_t
    layer_ring_capacity(std::size_t il, std::size_t context) noexcept {
        return is_swa_layer(il) ? 2 * layer_kv_capacity(il, context) : context;
    }
};

struct InklingMtpTensorSpec {
    std::string name;
    std::array<std::uint64_t, 2> shape{};
    std::size_t rank = 0;
};

// Exact 54-tensor BF16 contract for official `thinkingmachines/Inkling-2-Mini`
// `mtp.safetensors`.
inline std::vector<InklingMtpTensorSpec> inkling_mtp_required_tensors() {
    using M = InklingMtpGeometry;
    std::vector<InklingMtpTensorSpec> specs;
    specs.reserve(54);
    auto add1 = [&](std::string n, std::uint64_t d0) {
        specs.push_back({std::move(n), {d0, 0}, 1});
    };
    auto add2 = [&](std::string n, std::uint64_t d0, std::uint64_t d1) {
        specs.push_back({std::move(n), {d0, d1}, 2});
    };
    add2("fuse_weight", M::n_layers + 1, M::n_target_layers);
    add1("mask_embed", M::n_embd);
    add1("norm.weight", M::n_embd);
    for (std::size_t il = 0; il < M::n_layers; ++il) {
        const std::string p = "layers." + std::to_string(il) + ".";
        add1(p + "dflare_norm.weight", M::n_embd);
        add1(p + "input_layernorm.weight", M::n_embd);
        add1(p + "post_attention_layernorm.weight", M::n_embd);
        add2(p + "self_attn.q_proj.weight", M::n_embd_q, M::n_embd);
        add2(p + "self_attn.k_proj.weight", M::n_embd_k_gqa, M::n_embd);
        add2(p + "self_attn.v_proj.weight", M::n_embd_k_gqa, M::n_embd);
        add2(p + "self_attn.o_proj.weight", M::n_embd, M::n_embd_q);
        add1(p + "self_attn.q_norm.weight", M::head_dim);
        add1(p + "self_attn.k_norm.weight", M::head_dim);
        add2(p + "self_attn.k_proj_ctx.weight", M::n_embd_k_gqa, M::n_embd);
        add2(p + "self_attn.v_proj_ctx.weight", M::n_embd_k_gqa, M::n_embd);
        add1(p + "self_attn.k_norm_ctx.weight", M::head_dim);
        add2(p + "mlp.gate_proj.weight", M::n_ff, M::n_embd);
        add2(p + "mlp.up_proj.weight", M::n_ff, M::n_embd);
        add2(p + "mlp.down_proj.weight", M::n_embd, M::n_ff);
    }
    add1("markov_head.dflare_norm.weight", M::n_embd);
    add2("markov_head.markov_w1.weight", M::n_vocab_padded, M::markov_rank);
    add2("markov_head.rnn_proj.weight", M::rnn_out_dim, M::rnn_in_dim);
    add1("markov_head.rnn_proj.bias", M::rnn_out_dim);
    add2("markov_head.hidden_out.weight", M::n_embd, M::markov_rank);
    add1("markov_head.hidden_out.bias", M::n_embd);
    return specs;
}

// Row-wise softmax of `fuse_weight [4, 4]` into per-layer context mix weights
// (rows 0..2 for draft layers 0..2, row 3 for the Markov RNN context `f_rnn`).
inline std::array<
    std::array<float, InklingMtpGeometry::n_target_layers>,
    InklingMtpGeometry::n_layers + 1>
inkling_mtp_softmax_fuse_weights(std::span<const float> raw_4x4) {
    using M = InklingMtpGeometry;
    if (raw_4x4.size() != (M::n_layers + 1) * M::n_target_layers)
        throw std::runtime_error("inkling_mtp_fuse_weight_shape");
    std::array<std::array<float, M::n_target_layers>, M::n_layers + 1> out{};
    for (std::size_t r = 0; r < M::n_layers + 1; ++r) {
        float max_v = -std::numeric_limits<float>::infinity();
        for (std::size_t c = 0; c < M::n_target_layers; ++c) {
            const float v = raw_4x4[r * M::n_target_layers + c];
            if (!std::isfinite(v))
                throw std::runtime_error("inkling_mtp_fuse_weight_nonfinite");
            max_v = std::max(max_v, v);
        }
        double sum = 0.0;
        std::array<double, M::n_target_layers> exps{};
        for (std::size_t c = 0; c < M::n_target_layers; ++c) {
            exps[c] = std::exp(
                static_cast<double>(raw_4x4[r * M::n_target_layers + c] - max_v)
            );
            sum += exps[c];
        }
        const double inv = sum > 0.0 ? (1.0 / sum) : 0.0;
        for (std::size_t c = 0; c < M::n_target_layers; ++c)
            out[r][c] = static_cast<float>(exps[c] * inv);
    }
    return out;
}

// Exact GPU VRAM footprint of DSpark weights (27 attention+MLP linear projections
// either repacked to SoA Q8_0 or kept BF16, plus BF16 markov_w1, folded
// markov_w2 + bias, BF16 rnn_proj, and F32 norms/biases).
inline std::size_t inkling_mtp_weight_bytes(bool quantize_q8 = true) noexcept {
    using M = InklingMtpGeometry;
    constexpr std::size_t align = 256;
    auto up = [](std::size_t n) noexcept {
        return (n + align - 1) / align * align;
    };
    auto mat_bytes = [&](std::size_t out_dim, std::size_t in_dim) noexcept {
        if (quantize_q8)
            return up(out_dim * (in_dim / 32u) * 34u);
        return up(out_dim * in_dim * sizeof(std::uint16_t));
    };
    std::size_t per_layer = 0;
    per_layer += mat_bytes(M::n_embd_q, M::n_embd);      // q_proj
    per_layer += mat_bytes(M::n_embd_k_gqa, M::n_embd);  // k_proj
    per_layer += mat_bytes(M::n_embd_k_gqa, M::n_embd);  // v_proj
    per_layer += mat_bytes(M::n_embd, M::n_embd_q);      // o_proj
    per_layer += mat_bytes(M::n_embd_k_gqa, M::n_embd);  // k_proj_ctx
    per_layer += mat_bytes(M::n_embd_k_gqa, M::n_embd);  // v_proj_ctx
    per_layer += mat_bytes(M::n_ff, M::n_embd);          // gate_proj
    per_layer += mat_bytes(M::n_ff, M::n_embd);          // up_proj
    per_layer += mat_bytes(M::n_embd, M::n_ff);          // down_proj

    std::size_t total = M::n_layers * per_layer;
    // markov_w1 [n_vocab_unpadded, 256] BF16
    total += up(M::n_vocab_unpadded * M::markov_rank * sizeof(std::uint16_t));
    // folded markov_w2 [n_vocab_unpadded, 256] (Q8_0 SoA or BF16) + F32 bias
    total += mat_bytes(M::n_vocab_unpadded, M::markov_rank);
    total += up(M::n_vocab_unpadded * sizeof(float));
    // rnn_proj.weight [768, 5120] BF16 + small F32 norms/biases/fuse/mask
    total += up(M::rnn_out_dim * M::rnn_in_dim * sizeof(std::uint16_t));
    total += up(2ULL << 20);  // norms, biases, alignment & runtime state slack
    return total;
}

// Exact GPU VRAM footprint of DSpark's 3-layer FP16 KV caches + boundary
// snapshots for `context` tokens.
inline std::size_t
inkling_mtp_kv_bytes(std::size_t context, bool include_boundaries = true) noexcept {
    using M = InklingMtpGeometry;
    std::size_t total = 0;
    for (std::size_t il = 0; il < M::n_layers; ++il) {
        const std::size_t cap = M::layer_ring_capacity(il, context);
        total += 2u * cap * M::n_embd_k_gqa * sizeof(std::uint16_t);
    }
    if (include_boundaries) {
        const std::size_t swa_win = std::min(context, M::swa_window);
        // 2 SWA layers (0 and 2) x 2 boundary slots + f_rnn snapshots.
        total += InklingGeometry::n_gpu_boundary_slots
                 * (2u * 2u * swa_win * M::n_embd_k_gqa * sizeof(std::uint16_t)
                    + M::n_embd * sizeof(float));
    }
    return total;
}

inline std::size_t inkling_mtp_vram_bytes(
    std::size_t context, bool quantize_q8 = true, bool include_boundaries = true
) noexcept {
    return inkling_mtp_weight_bytes(quantize_q8)
           + inkling_mtp_kv_bytes(context, include_boundaries);
}

// Pure-C++ admission policy for Inkling DSpark MTP: never displaces routed
// experts (disabled in hybrid mode) and requires spare VRAM headroom above the
// drafter weights + initial KV allocation so constrained GPUs degrade cleanly
// instead of failing admission.
inline bool inkling_mtp_should_admit(
    std::size_t spare_vram_bytes,
    std::size_t context,
    bool hybrid_mode,
    bool quantize_q8 = true,
    std::size_t min_headroom_bytes = 256ULL << 20
) noexcept {
    if (hybrid_mode || context == 0)
        return false;
    const std::size_t weights = inkling_mtp_weight_bytes(quantize_q8);
    // Reserve full SWA KV + initial 2048-row full-attention KV + boundary reserve.
    const std::size_t initial_ctx = std::min<std::size_t>(context, 2048u);
    const std::size_t initial_kv = inkling_mtp_kv_bytes(initial_ctx, true);
    if (weights > std::numeric_limits<std::size_t>::max() - initial_kv)
        return false;
    const std::size_t need = weights + initial_kv;
    if (need > std::numeric_limits<std::size_t>::max() - min_headroom_bytes)
        return false;
    return spare_vram_bytes >= need + min_headroom_bytes;
}

// Descriptor for official Inkling 2 Mini DSpark drafter (`mtp.safetensors`).
struct InklingMtpLayerParams {
    std::span<const float> dflare_norm;
    std::span<const float> input_layernorm;
    std::span<const float> post_attention_layernorm;
    std::span<const float> q_norm;
    std::span<const float> k_norm;
    std::span<const float> k_norm_ctx;
};

struct InklingMtpModelDesc {
    bool quantize_q8 = true;
    std::size_t max_draft_tokens = InklingMtpGeometry::default_draft_tokens;
    std::array<
        std::array<float, InklingMtpGeometry::n_target_layers>,
        InklingMtpGeometry::n_layers + 1>
        fuse_alpha{};
    std::span<const float> mask_embed;          // [2304]
    std::span<const float> norm_weight;         // [2304]
    std::span<const float> markov_dflare_norm;  // [2304]
    std::span<const float> rnn_proj_bias;       // [768]
    std::span<const float> hidden_out_weight;   // [2304, 256] row-major F32
    std::span<const float> hidden_out_bias;     // [2304]
    std::array<InklingMtpLayerParams, InklingMtpGeometry::n_layers> layers{};
    // Reads raw BF16 bytes `[byte_offset .. byte_offset + dst.size())` of a
    // named tensor directly from `mtp.safetensors` without retaining a 636 MB
    // host copy.
    std::function<void(std::string_view, std::size_t, std::span<std::byte>)>
        read_raw_bf16;
};

struct InklingMtpStats {
    std::uint64_t rounds = 0;
    std::uint64_t drafted_tokens = 0;
    std::uint64_t accepted_tokens = 0;
};

struct InklingMtpStepResult {
    // Committed accepted draft tokens followed by the bonus/resampled next token.
    // Always has 1 <= tokens.size() <= 1 + n_max.
    std::vector<unsigned> tokens;
    std::size_t drafted = 0;
    std::size_t accepted = 0;
};

struct InklingMtpHostVerifyOutcome {
    std::size_t accepted = 0;
    unsigned next_token = 0;
};

// Host-side lossless Leviathan verifier callback used when sampling penalties
// (presence_penalty, repetition_penalty, DRY, min_p, or top_p without GPU top_k)
// are active. `target_logits` holds `(1 + draft_tokens.size()) * n_vocab_unpadded`
// softcapped F32 logits; `fetch_draft_probs_row(i)` lazily copies ONLY the single
// rejected row `i`'s full-vocab draft probability vector from GPU on demand.
using InklingMtpHostVerifyFn = std::function<InklingMtpHostVerifyOutcome(
    std::span<const unsigned> draft_tokens,
    std::span<const float> draft_q_picked,
    std::span<float> target_logits,
    const std::function<std::span<const float>(std::size_t)>& fetch_draft_probs_row
)>;

using InklingMtpEmbedFn =
    std::function<void(std::span<const unsigned>, std::span<float>)>;

// Descriptor for one immutable packed (or F32) matrix loaded into the device
// weight bank. `encoding` empty means raw F32 rows.
struct InklingMatrixDesc {
    WeightIdentity identity{};
    std::optional<gguf::Encoding> encoding;
    std::size_t in = 0;
    std::size_t out = 0;
    std::size_t row_bytes = 0;
    std::function<void(std::size_t, std::span<std::byte>)> source;
};

struct InklingPhysLayerDesc {
    bool is_swa = false;
    bool has_attn_res = false;
    bool has_exp_bias = false;

    std::span<const float> attn_norm;
    std::span<const float> attn_q_inp_norm;
    std::span<const float> attn_k_inp_norm;
    std::span<const float> attn_v_inp_norm;
    std::span<const float> attn_q_clip;
    std::span<const float> attn_rel_bias;
    std::span<const float> attn_rel_clip;
    std::array<std::span<const float>, InklingGeometry::n_conv> attn_k_conv;
    std::array<std::span<const float>, InklingGeometry::n_conv> attn_v_conv;
    std::array<std::span<const float>, InklingGeometry::n_conv> attn_post_conv;
    std::array<std::span<const float>, InklingGeometry::n_conv> ffn_post_conv;
    std::span<const float> attn_res_query;
    std::span<const float> ffn_res_query;
    std::span<const float> ffn_norm;
    std::span<const float> ffn_exp_probs_b;

    InklingMatrixDesc wq, wk, wv, wo, wgate, wrel, wsink;
    InklingMatrixDesc wk_conv_proj, wv_conv_proj;
    InklingMatrixDesc wffn_router;
    std::array<InklingMatrixDesc, InklingGeometry::n_experts> wffn_gate_up;
    std::array<InklingMatrixDesc, InklingGeometry::n_experts> wffn_down;
};

struct InklingLoopLayerDesc {
    std::span<const float> msg_query;
    std::array<InklingMatrixDesc, InklingGeometry::loop_ctrl_count> ctrl_down;
    std::array<InklingMatrixDesc, InklingGeometry::loop_ctrl_count> ctrl_gain;
    std::array<InklingMatrixDesc, InklingGeometry::loop_ctrl_count> ctrl_forget;
};

struct InklingGpuModelDesc {
    std::size_t context = 0;
    std::size_t total_matrix_bytes = 0;
    std::size_t non_expert_bytes = 0;
    std::span<const float> out_norm;
    std::span<const float> out_res_query;
    InklingMatrixDesc output_weight;
    std::vector<InklingPhysLayerDesc> layers;
    std::vector<InklingLoopLayerDesc> loop_layers;
    // Optional host-side MoE decode callback for offloaded routed experts in
    // hybrid single-GPU mode. Computes:
    //   out[d] = sum_j weights[j] *
    //   down[experts[j]](SiTU(gate_up[experts[j]](ffn_h)))[d]
    // using host-RAM cached packed weights and ggml-cpu workers. Returns false
    // if host execution is unsupported for the tensor encoding (caller streams
    // the experts through GPU staging instead).
    std::function<bool(
        std::size_t phys_layer,
        std::span<const unsigned> experts,
        std::span<const float> weights,
        std::span<const float> ffn_h,
        std::span<float> out,
        const std::atomic_bool& cancel
    )>
        host_moe_decode;
    // Optional batched host-side MoE prefill callback for small/medium turns
    // (`1 < rows <= kHostMoePrefillMaxRows`) in hybrid single-GPU mode.
    // Evaluates all experts flagged in `is_offloaded[e] != 0` on host RAM via
    // ggml-cpu, reading each active expert once across all routed tokens.
    std::function<bool(
        std::size_t phys_layer,
        std::size_t rows,
        std::span<const unsigned> row_experts,
        std::span<const float> row_weights,
        std::span<const std::uint8_t> is_offloaded,
        std::span<const float> ffn_h,
        std::span<float> out,
        const std::atomic_bool& cancel
    )>
        host_moe_prefill;
    // Optional host-RAM-cached whole-expert reader for offloaded experts in
    // hybrid single-GPU mode (prefill streaming or decode GPU fallback).
    // `is_down == false` reads `ffn_gate_up_exps[expert]`; `true` reads
    // `ffn_down_exps[expert]`.
    std::function<void(
        std::size_t phys_layer,
        std::size_t expert,
        bool is_down,
        std::span<std::byte> dst,
        const std::atomic_bool& cancel
    )>
        host_read_expert;
    // Optional batched parallel reader into contiguous strided pinned staging.
    std::function<void(
        std::size_t phys_layer,
        std::span<const unsigned> experts,
        bool is_down,
        std::byte* dst_base,
        std::size_t dst_stride,
        std::size_t expert_bytes,
        const std::atomic_bool& cancel
    )>
        host_read_experts_batch;
    // Optional zero-copy pinned host slab lookup for hybrid prefill streaming:
    // populates `out_ptrs[i]` and `out_pinned[i]` (1 when backed by CUDA-pinned
    // memory safe for direct `cudaMemcpyAsync` without staging memcpy) and returns
    // an opaque lifetime guard that keeps the slabs alive until DMA finishes.
    std::function<std::shared_ptr<const void>(
        std::size_t phys_layer,
        std::span<const unsigned> experts,
        bool is_down,
        std::size_t expert_bytes,
        std::span<const std::byte*> out_ptrs,
        std::span<std::uint8_t> out_pinned,
        const std::atomic_bool& cancel
    )>
        host_pin_experts_batch;
    // Optional official first-party DSpark MTP drafter (`mtp.safetensors`).
    std::optional<InklingMtpModelDesc> mtp;
};

// Pure-C++ hybrid VRAM expert placement plan (unit-testable without CUDA).
// When the full model fits in `bank_capacity_bytes`, `full_resident` is true
// and every layer keeps all 128 experts in VRAM (identical to the full-GPU
// fast path). When VRAM is constrained (e.g. 16 GiB GPU running IQ4_NL, or
// 24 GiB GPU running Q8_0), all non-expert matrices stay pinned in VRAM and
// routed expert pairs (gate_up + down) fill the remaining budget prioritizing
// the 12 looped core layers (6..17, executed 3x per token = 36 of 48 slots)
// whole-layer first so most slots run zero-sync pure GPU.
struct InklingHybridPlan {
    bool feasible = false;
    bool full_resident = false;
    std::size_t non_expert_bytes = 0;
    std::size_t resident_expert_bytes = 0;
    std::size_t total_resident_experts = 0;
    std::size_t full_resident_layers = 0;
    std::array<std::size_t, InklingGeometry::n_phys> layer_resident_experts{};
};

inline InklingHybridPlan plan_inkling_hybrid_experts(
    std::size_t bank_capacity_bytes,
    std::size_t non_expert_bytes,
    const std::array<std::size_t, InklingGeometry::n_phys>& layer_expert_pair_bytes,
    std::size_t headroom_bytes = 32ULL << 20
) {
    using G = InklingGeometry;
    InklingHybridPlan plan{};
    plan.non_expert_bytes = non_expert_bytes;
    if (non_expert_bytes > std::numeric_limits<std::size_t>::max() - headroom_bytes)
        return plan;
    const std::size_t min_required = non_expert_bytes + headroom_bytes;
    if (bank_capacity_bytes < min_required)
        return plan;

    plan.feasible = true;
    const std::size_t available_expert_bytes = bank_capacity_bytes - min_required;

    std::size_t total_expert_bytes = 0;
    bool overflow = false;
    for (std::size_t i = 0; i < G::n_phys; ++i) {
        const std::size_t layer_bytes = layer_expert_pair_bytes[i] * G::n_experts;
        if (layer_expert_pair_bytes[i]
            > std::numeric_limits<std::size_t>::max() / G::n_experts) {
            overflow = true;
            break;
        }
        if (total_expert_bytes
            > std::numeric_limits<std::size_t>::max() - layer_bytes) {
            overflow = true;
            break;
        }
        total_expert_bytes += layer_bytes;
    }
    if (!overflow && available_expert_bytes >= total_expert_bytes) {
        plan.full_resident = true;
        plan.resident_expert_bytes = total_expert_bytes;
        plan.total_resident_experts = G::n_phys * G::n_experts;
        plan.full_resident_layers = G::n_phys;
        plan.layer_resident_experts.fill(G::n_experts);
        return plan;
    }

    // Priority order: looped core (6..17, 3x/token), then prelude (0..5) and coda
    // (18..23). Packing whole layers first minimizes layers needing host syncs.
    std::array<std::size_t, G::n_phys> order{};
    std::size_t pos = 0;
    for (std::size_t ip = G::loop_start; ip < G::loop_end; ++ip)
        order[pos++] = ip;
    for (std::size_t ip = 0; ip < G::loop_start; ++ip)
        order[pos++] = ip;
    for (std::size_t ip = G::loop_end; ip < G::n_phys; ++ip)
        order[pos++] = ip;

    std::size_t remaining = available_expert_bytes;
    for (const std::size_t ip : order) {
        const std::size_t pair = layer_expert_pair_bytes[ip];
        const std::size_t count =
            pair == 0 ? G::n_experts
                      : std::min<std::size_t>(G::n_experts, remaining / pair);
        plan.layer_resident_experts[ip] = count;
        remaining -= count * pair;
        plan.resident_expert_bytes += count * pair;
        plan.total_resident_experts += count;
        if (count == G::n_experts)
            ++plan.full_resident_layers;
    }
    return plan;
}

// Pure-C++ scratch sizing helper (unit-testable without CUDA).
// Computes the required scratch arena bytes on the single state device for
// `max_rows` (up to 512) of GPU-resident (or hybrid) Inkling 2 Mini execution.
inline std::size_t
inkling_gpu_scratch_bytes(std::size_t max_rows, bool hybrid_mode = false) {
    constexpr std::size_t align = 256;
    auto up = [](std::size_t n) {
        return (n + align - 1) / align * align;
    };
    using G = InklingGeometry;
    const std::size_t rows = std::max<std::size_t>(max_rows, 1);
    const std::size_t expert_rows = rows * G::n_experts_used;
    // Residual stream pool (9 buffers of [rows, n_embd]), attention buffers
    // (q, k, v, r, sinks, gate, attn_out, 3 inputs, 4 messages, control
    // concat/gate/gain/forget), MoE buffers (router, gather/down f32+fp16,
    // gate_up f32, act f32+fp16), FP16 weight decode tile (3072*2304*2 =
    // 14.16 MiB), Q8 quantized input buffer, routing metadata, output logits,
    // attention partials (32 MiB), and cuBLAS workspace (8 MiB).
    std::size_t total = 0;
    total += 9
             * up(
                 rows * G::n_embd * sizeof(float)
             );  // cur_a/b, prelude, bank0/out, blocks[0..3]
    total += 7 * up(rows * G::n_embd * sizeof(float));        // inputs[3] + messages[4]
    total += 3 * up(rows * G::n_embd_q * sizeof(float));      // q, gate, attn_out
    total += 4 * up(rows * G::n_embd_k_gqa * sizeof(float));  // k_raw, v_raw, k, v
    total += up(rows * G::n_heads * G::n_rel * sizeof(float));          // r_cur
    total += up(rows * G::n_heads * sizeof(float));                     // sinks
    total += 2 * up(rows * G::n_conv * G::n_kv_heads * sizeof(float));  // dyn conv taps
    total += up(rows * 2 * G::n_embd * sizeof(float));                  // ctrl concat
    total += up(rows * G::loop_gate_rank * sizeof(float));              // ctrl gate
    total += 2 * up(rows * G::n_embd * sizeof(float));  // ctrl gain/forget
    total += up(rows * G::n_experts * sizeof(float));   // router logits
    // Disjoint phase union: MoE activations vs dense FP16 GEMM vs attention partials.
    const std::size_t moe_phase = up(expert_rows * G::n_embd * sizeof(float))
                                  + up(expert_rows * G::n_ff_exp * sizeof(float));
    const std::size_t fp16_phase =
        up(rows * 2 * G::n_embd * sizeof(std::uint16_t))
        + up(G::n_embd_q * G::n_embd * sizeof(std::uint16_t));
    total += up(std::max({moe_phase, fp16_phase, std::size_t(8ULL * 1024 * 1024)}));
    total += up(expert_rows * (G::n_embd / 32) * 36);  // Q8 quantized input buffer
    total += up(G::n_vocab_unpadded * sizeof(float));  // final logits
    total += up(8ULL * 1024 * 1024);                   // cuBLAS workspace
    total += up(2ULL * 1024 * 1024);                   // routing/indices/staging
    if (hybrid_mode) {
        constexpr std::size_t hybrid_half = 8ULL * 1024 * 1024;
        constexpr std::size_t max_batch = 8;
        total += 4 * up(hybrid_half);  // 2x raw + 2x SoA staging halves
        total += up(sizeof(unsigned));
        total += 2 * up(max_batch * sizeof(unsigned));
        total += 2 * up(max_batch * sizeof(void*));
        total += up(G::n_embd * sizeof(float));  // host MoE decode sum buffer
    }
    return total;
}

// Exact bytes of one GPU-resident boundary snapshot (40 active Q8_0 SWA windows
// + 48 F32 short-conv states). Full-attention KV mirrors are append-only and
// rewind in place with zero bytes copied.
inline std::size_t inkling_gpu_boundary_bytes(std::size_t context) {
    using G = InklingGeometry;
    const std::size_t swa_win = std::min(context, G::n_swa_window);
    const std::size_t swa_bytes = G::n_swa_slots * 2 * swa_win * G::kv_q8_row_bytes;
    const std::size_t conv_bytes =
        G::n_slots * G::n_conv_hist * G::n_conv_channels * sizeof(float);
    return swa_bytes + conv_bytes;
}

struct InklingGpuSampleParams {
    float inv_temp = 1.0f;
    std::uint64_t rng_seed = 0;
    bool stochastic = false;
};

struct InklingGpuVerifyResult {
    std::size_t accepted_drafts = 0;
    unsigned next_token = 0;
};

struct InklingGpuDecisionSuffix {
    std::span<const float> embeddings;  // [rows * n_embd]
    std::size_t rows = 0;
    std::span<const std::uint32_t> readout_ids;  // unique vocab rows to project
};

// Descriptor for GPU-resident Inkling 2 Mini Vision encoder (mmproj ViT + MLP).
struct InklingVisionMatrixDesc {
    std::uint32_t ggml_type = 0;  // 0=F32, 1=F16, 8=Q8_0, 30=BF16
    std::size_t in = 0;
    std::size_t out = 0;
    std::size_t bytes = 0;
    std::function<void(std::span<std::byte>)> read_raw;
};

struct InklingVisionBlockDesc {
    std::span<const float> ln1_w, ln1_b, ln2_w, ln2_b, ls1_w, ls2_w;
    std::span<const float> q_b, k_b, v_b, out_b, up_b, down_b;
    InklingVisionMatrixDesc q_w, k_w, v_w, out_w, up_w, down_w;
};

struct InklingVisionEncodeDesc {
    std::size_t grid_w = 0;
    std::size_t grid_h = 0;
    std::span<const float> pixels;                   // [aligned_h * aligned_w * 3] F32
    std::span<const float> patch_embd;               // [1024, 3, 20, 20] F32
    std::span<const float> position_embd;            // [32*32, 1024] F32
    std::span<const float> class_embd;               // [1024] F32
    std::span<const float> class_pos_embd;           // [1024] F32
    std::span<const float> pre_ln_w;                 // [1024] F32
    std::span<const float> pre_ln_b;                 // [1024] F32
    std::span<const InklingVisionBlockDesc> blocks;  // [23]
    InklingVisionMatrixDesc mm1_w;                   // [4096 x 4096]
    InklingVisionMatrixDesc mm2_w;                   // [2304 x 4096]
    std::span<float> output;  // [(grid_w/2)*(grid_h/2) * 2304] F32
};

// GPU-resident Inkling 2 Mini forward executor owned by a single-GPU
// DenseCompute when the model's packed weights + FP16 KV state fit in VRAM.
class InklingGpuExecutor {
public:
    virtual ~InklingGpuExecutor() = default;

    // Resets GPU-resident KV/conv validity (invalidates any captured decode graph).
    virtual void reset() = 0;

    // Releases GPU-resident SoA weights, mirrors, and variant slabs before
    // falling back to Strata so orphaned SoA tiles do not starve AoS admission.
    virtual void release_weights() {
    }

    // Copies the 40 active FP16 SWA windows and 48 F32 short-conv states on GPU
    // (D2D) into boundary slot `slot_idx` (< n_gpu_boundary_slots) at `valid_tokens`.
    virtual void save_boundary(
        unsigned /*slot_idx*/,
        std::size_t /*valid_tokens*/,
        const std::atomic_bool& /*cancel*/
    ) {
    }

    // Restores GPU state to `boundary_tokens` from boundary slot `slot_idx` D2D,
    // rewinding the 8 full-attention KV mirrors in place (0 bytes copied).
    virtual bool restore_boundary(
        unsigned /*slot_idx*/,
        std::size_t /*boundary_tokens*/,
        const std::atomic_bool& /*cancel*/
    ) {
        return false;
    }

    // Copies GPU-resident FP16 KV + F32 conv state back into host `slots`
    // for prefix checkpointing (`CheckpointPool`). Only copies [0..valid_tokens)
    // for full-attention slots and the active ring for SWA slots.
    virtual void sync_to_host(
        std::span<text::InklingLayerState> slots,
        std::size_t valid_tokens,
        const std::atomic_bool& cancel
    ) = 0;

    // Uploads host `slots` (after checkpoint restore) into GPU FP16 KV + F32 conv.
    virtual void sync_from_host(
        std::span<const text::InklingLayerState> slots,
        std::size_t valid_tokens,
        const std::atomic_bool& cancel
    ) = 0;

    // Runs all 48 Inkling 2 Mini logical slots 100% on GPU from pre-embedded
    // `input_embeddings` ([rows * n_embd]). Returns `logits` ([n_vocab_unpadded])
    // when `want_logits` is true and `argmax_out` is null; when `argmax_out` is
    // non-null, computes exact argmax + finiteness on GPU and writes only the
    // winning token ID (avoiding an 800 KB logits D2H copy). Returns false if
    // the device cannot admit the full model or KV state (clean Strata fallback).
    virtual bool forward(
        std::span<const float> input_embeddings,
        std::size_t rows,
        std::size_t position,
        bool want_logits,
        std::vector<float>& logits_out,
        const std::function<void(const char*, std::size_t)>& progress,
        const std::atomic_bool& cancel,
        unsigned* argmax_out = nullptr,
        const InklingGpuSampleParams* sample_params = nullptr
    ) = 0;

    // Optional non-blocking single-token CUDA Graph decode pipeline.
    // `begin_decode_async` launches the already-captured decode CUDA Graph and
    // enqueues the 8-byte ArgmaxResult D2H copy without synchronizing so the host
    // can overlap detokenization and WebSocket streaming with GPU execution.
    // Returns false when a synchronous `forward()` is needed (first token before
    // capture, KV mirror growth, or hybrid CPU-offload mode).
    virtual bool begin_decode_async(
        std::span<const float> /*input_embedding*/,
        std::size_t /*position*/,
        const std::atomic_bool& /*cancel*/,
        const InklingGpuSampleParams* /*sample_params*/ = nullptr
    ) {
        return false;
    }

    // Completes a launch started by `begin_decode_async`, synchronizing the stream
    // and returning the winning token ID (throwing on NaN/Inf or CUDA error).
    virtual unsigned finish_decode_async(
        const std::function<void(const char*, std::size_t)>& /*progress*/
    ) {
        throw std::logic_error("inkling_gpu_no_async_decode");
    }

    // Safely drains any in-flight async decode launch on cancellation/error.
    virtual void abort_decode_async() noexcept {
    }

    // True when routed MoE experts are partially or fully offloaded to host RAM.
    virtual bool is_hybrid() const noexcept {
        return false;
    }

    // Verifies 1 committed token + k draft tokens (2 <= tokens.size() <= 8) in a
    // single GPU forward pass + single-pass multi-row LM head argmax. Restores
    // exact per-row short-conv state D2D on partial rejection and updates KV
    // valid length to `position + out.accepted_drafts + 1`. Returns false when
    // unsupported (e.g. hybrid CPU-offload mode or insufficient scratch).
    virtual bool verify_greedy(
        std::span<const float> /*input_embeddings*/,
        std::size_t /*position*/,
        std::span<const unsigned> /*tokens*/,
        InklingGpuVerifyResult& /*out*/,
        const std::atomic_bool& /*cancel*/
    ) {
        return false;
    }

    // Optional official first-party DSpark MTP speculative decoding
    // (`mtp.safetensors`). Supports greedy (`temperature <= 0`), GPU full-softmax /
    // top-k+top-p Leviathan rejection sampling (`host_verify == nullptr`), and
    // host-penalty Leviathan rejection sampling (`host_verify != nullptr`) with exact
    // KV/conv rollback.
    virtual bool supports_mtp() const noexcept {
        return false;
    }

    virtual std::size_t max_mtp_draft_tokens() const noexcept {
        return 0;
    }

    virtual InklingMtpStats mtp_stats() const noexcept {
        return {};
    }

    virtual bool step_mtp(
        unsigned /*input_token*/,
        std::span<const float> /*input_embedding*/,
        std::size_t /*position*/,
        std::size_t /*n_max*/,
        float /*temperature*/,
        std::uint64_t /*rng_seed*/,
        float /*top_p*/,
        std::size_t /*top_k*/,
        const InklingMtpEmbedFn& /*embed_tokens*/,
        const InklingMtpHostVerifyFn* /*host_verify*/,
        InklingMtpStepResult& /*out*/,
        const std::atomic_bool& /*cancel*/
    ) {
        return false;
    }

    // Returns how many leading tokens of `prefix_tokens` are already warm in the
    // dedicated persistent secondary Decisions GPU KV slot (0 if cold/unavailable).
    virtual std::size_t decision_prefix_match(
        std::span<const unsigned> /*prefix_tokens*/,
        std::size_t /*max_total_tokens*/ = 0
    ) const noexcept {
        return 0;
    }

    // Evaluates 1..8 decision questions in an isolated secondary GPU KV slot
    // (persistent when VRAM headroom allows, or transient overlay on tight VRAM)
    // without disturbing live chat KV mirrors, GPU boundary snapshots, or the
    // captured decode CUDA Graph, projecting only each question's readout rows.
    // Returns false when VRAM cannot be admitted (clean fallback).
    virtual bool evaluate_decisions(
        std::span<const unsigned> /*prefix_tokens*/,
        std::span<const float> /*prefix_embeddings*/,
        std::size_t /*prefix_rows*/,
        std::span<const InklingGpuDecisionSuffix> /*suffixes*/,
        std::vector<std::vector<float>>& /*readout_logits_out*/,
        const std::atomic_bool& /*cancel*/
    ) {
        return false;
    }
};
}  // namespace kadan
