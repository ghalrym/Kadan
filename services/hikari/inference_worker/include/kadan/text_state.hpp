#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <variant>
#include <vector>

namespace kadan::text {
// Pure-C++ IEEE-754 binary16 conversions (round-to-nearest-even) matching
// CUDA __float2half_rn / __half2float so host KV caches stay in FP16 alongside
// GPU KV mirrors without precision mismatch or extra conversion overhead.
inline std::uint16_t fp32_to_fp16(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exp = (bits >> 23) & 0xffu;
    const std::uint32_t mant = bits & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0u)
            return static_cast<std::uint16_t>(sign | 0x7c00u);
        const std::uint32_t payload = (mant >> 13) | 1u;
        return static_cast<std::uint16_t>(sign | 0x7c00u | (payload & 0x03ffu));
    }
    const int unbiased = int(exp) - 127;
    if (unbiased > 15)
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (unbiased < -24)
        return static_cast<std::uint16_t>(sign);
    if (unbiased < -14) {
        // Subnormal binary16: implicit leading 1 shifted right by (-14 - unbiased)
        // + 13.
        const unsigned shift = unsigned(-1 - unbiased);
        const std::uint32_t sig = 0x800000u | mant;
        const std::uint32_t half_ulp = std::uint32_t(1) << (shift - 1u);
        const std::uint32_t rem_mask = (std::uint32_t(1) << shift) - 1u;
        const std::uint32_t rem = sig & rem_mask;
        std::uint32_t rounded = sig >> shift;
        if (rem > half_ulp || (rem == half_ulp && (rounded & 1u)))
            ++rounded;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    const std::uint32_t h_exp = std::uint32_t(unbiased + 15);
    const std::uint32_t rem = mant & 0x1fffu;
    std::uint32_t h_mant = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            if (h_exp + 1u >= 31u)
                return static_cast<std::uint16_t>(sign | 0x7c00u);
            return static_cast<std::uint16_t>(sign | ((h_exp + 1u) << 10));
        }
    }
    return static_cast<std::uint16_t>(sign | (h_exp << 10) | h_mant);
}

inline float fp16_to_fp32(std::uint16_t bits) {
    const std::uint32_t sign = std::uint32_t(bits & 0x8000u) << 16;
    std::uint32_t exp = (bits >> 10) & 0x1fu;
    std::uint32_t mant = bits & 0x03ffu;
    if (exp == 31u)
        return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    if (exp != 0u)
        return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
    if (mant == 0u)
        return std::bit_cast<float>(sign);
    std::uint32_t shift = 0u;
    while ((mant & 0x0400u) == 0u) {
        mant <<= 1;
        ++shift;
    }
    return std::bit_cast<float>(
        sign | ((113u - shift) << 23) | ((mant & 0x03ffu) << 13)
    );
}

inline bool fp16_is_finite(std::uint16_t bits) {
    return (bits & 0x7c00u) != 0x7c00u;
}

struct AttentionState {
    std::vector<float> keys, values;
};

struct InklingAttentionState {
    std::vector<std::uint16_t> keys, values;
};

struct InklingLayerState {
    InklingAttentionState attention;
    // Causal short-convolution history for K, V, attn_post_conv, and ffn_post_conv:
    // (l_cache - 1) * (2 * n_embd_k_gqa + 2 * n_embd) floats.
    std::vector<float> conv;
    bool sliding_window = false;
};

struct Qwen4DeltaNetState {
    // Causal depthwise conv1d history: (conv_kernel - 1) * conv_channels floats.
    std::vector<float> conv;
    // Gated DeltaNet recurrent state: num_v_heads * state_size * state_size floats.
    std::vector<float> ssm;
    // Optional dilated causal PLE conv1d history on blk.1:
    // (ple_conv_kernel - 1) * ple_ngram_size * (hc * n_embd) floats.
    std::vector<float> ple_conv;
};

struct Qwen4QsaState {
    // FP16 KV cache: [context, kv_heads, head_dim] each.
    std::vector<std::uint16_t> keys, values;
    // FP16 lightning indexer raw keys: [context, idx_dim].
    std::vector<std::uint16_t> indexer_k_raw;
    // FP16 lightning indexer pooled keys: [context / compress_ratio, idx_dim].
    std::vector<std::uint16_t> indexer_k_pooled;
    std::size_t compress_ratio = 4;
};

struct Qwen4TokenHistoryState {
    // Last (ple_ngram_size - 1) = 2 committed token IDs for incremental Engram
    // 3-gram hashing across prefix/checkpoint restores.
    std::array<std::uint32_t, 2> recent_tokens{0, 0};
    std::uint32_t recent_count = 0;
    // Cumulative M-RoPE position compression from earlier 2D vision spans:
    // linear KV index `pos` maps to 1D text RoPE coordinate `pos - rope_delta`.
    std::uint32_t rope_delta = 0;
};

struct ModelState {
    std::vector<std::variant<
        AttentionState,
        InklingLayerState,
        Qwen4DeltaNetState,
        Qwen4QsaState,
        Qwen4TokenHistoryState>>
        layers;
};

inline std::size_t
leading_floats(std::size_t full_size, std::size_t positions, std::size_t context) {
    if (!context || !positions || !full_size)
        return 0;
    if (positions >= context)
        return full_size;
    if (full_size % context == 0)
        return (full_size / context) * positions;
    const auto per_pos = full_size / context;
    const auto rem = full_size % context;
    const auto extra = (rem * positions + context - 1) / context;
    return std::min(full_size, per_pos * positions + extra);
}

inline std::size_t state_memory_bytes(const ModelState& state) {
    std::size_t bytes =
        state.layers.capacity() * sizeof(decltype(state.layers)::value_type);
    const auto attention_bytes = [](const auto& s) {
        using Elem = std::decay_t<decltype(s.keys)>::value_type;
        return (s.keys.capacity() + s.values.capacity()) * sizeof(Elem);
    };
    for (const auto& layer : state.layers) {
        std::visit(
            [&](const auto& s) {
                using T = std::decay_t<decltype(s)>;
                if constexpr (std::is_same_v<T, AttentionState>) {
                    bytes += attention_bytes(s);
                } else if constexpr (std::is_same_v<T, InklingLayerState>) {
                    bytes += attention_bytes(s.attention)
                             + s.conv.capacity() * sizeof(float);
                } else if constexpr (std::is_same_v<T, Qwen4DeltaNetState>) {
                    bytes +=
                        (s.conv.capacity() + s.ssm.capacity() + s.ple_conv.capacity())
                        * sizeof(float);
                } else if constexpr (std::is_same_v<T, Qwen4QsaState>) {
                    bytes +=
                        (s.keys.capacity() + s.values.capacity()
                         + s.indexer_k_raw.capacity() + s.indexer_k_pooled.capacity())
                        * sizeof(std::uint16_t);
                } else {
                    static_assert(std::is_same_v<T, Qwen4TokenHistoryState>);
                }
            },
            layer
        );
    }
    return bytes;
}

// Copies only the leading `positions` rows of full-context KV buffers into a
// right-sized checkpoint; sliding-window ring buffers, recurrent states, and
// short-convolution histories are copied whole.
inline ModelState
compact_state(const ModelState& full, std::size_t positions, std::size_t context) {
    if (!context || positions > context)
        throw std::runtime_error("gguf_text_checkpoint_shape");
    ModelState out;
    out.layers.reserve(full.layers.size());
    const auto slice = [&](const auto& src, std::size_t pos, std::size_t ctx) {
        using VecT = std::decay_t<decltype(src)>;
        const auto count = leading_floats(src.size(), pos, ctx);
        return VecT(src.begin(), src.begin() + std::ptrdiff_t(count));
    };
    for (const auto& layer : full.layers) {
        std::visit(
            [&](const auto& src) {
                using T = std::decay_t<decltype(src)>;
                if constexpr (std::is_same_v<T, AttentionState>) {
                    out.layers.emplace_back(
                        AttentionState{
                            slice(src.keys, positions, context),
                            slice(src.values, positions, context)
                        }
                    );
                } else if constexpr (std::is_same_v<T, InklingLayerState>) {
                    InklingLayerState dst;
                    dst.sliding_window = src.sliding_window;
                    if (src.sliding_window) {
                        dst.attention.keys = src.attention.keys;
                        dst.attention.values = src.attention.values;
                    } else {
                        dst.attention.keys =
                            slice(src.attention.keys, positions, context);
                        dst.attention.values =
                            slice(src.attention.values, positions, context);
                    }
                    dst.conv = src.conv;
                    out.layers.emplace_back(std::move(dst));
                } else if constexpr (std::is_same_v<T, Qwen4DeltaNetState>) {
                    out.layers.emplace_back(src);
                } else if constexpr (std::is_same_v<T, Qwen4QsaState>) {
                    Qwen4QsaState dst;
                    dst.compress_ratio = src.compress_ratio;
                    dst.keys = slice(src.keys, positions, context);
                    dst.values = slice(src.values, positions, context);
                    dst.indexer_k_raw = slice(src.indexer_k_raw, positions, context);
                    const std::size_t max_pools =
                        src.compress_ratio ? context / src.compress_ratio : 0;
                    const std::size_t live_pools =
                        src.compress_ratio ? positions / src.compress_ratio : 0;
                    dst.indexer_k_pooled =
                        max_pools ? slice(src.indexer_k_pooled, live_pools, max_pools)
                                  : std::vector<std::uint16_t>{};
                    out.layers.emplace_back(std::move(dst));
                } else {
                    static_assert(std::is_same_v<T, Qwen4TokenHistoryState>);
                    out.layers.emplace_back(src);
                }
            },
            layer
        );
    }
    return out;
}

// Restores a compacted checkpoint into a full-capacity live ModelState.
inline void restore_compact_state(
    const ModelState& compact,
    ModelState& target,
    std::size_t positions,
    std::size_t context
) {
    if (!context || positions > context
        || compact.layers.size() != target.layers.size())
        throw std::runtime_error("gguf_text_checkpoint_layers");
    const auto restore_leading =
        [&](const auto& src, auto& dst, std::size_t pos, std::size_t ctx) {
            const auto expected = leading_floats(dst.size(), pos, ctx);
            if (src.size() != expected || expected > dst.size())
                throw std::runtime_error("gguf_text_checkpoint_shape");
            std::copy_n(src.begin(), expected, dst.begin());
        };
    for (std::size_t i = 0; i < compact.layers.size(); ++i) {
        if (compact.layers[i].index() != target.layers[i].index())
            throw std::runtime_error("gguf_text_checkpoint_layers");
        std::visit(
            [&](const auto& src) {
                using T = std::decay_t<decltype(src)>;
                auto& dst = std::get<T>(target.layers[i]);
                if constexpr (std::is_same_v<T, AttentionState>) {
                    restore_leading(src.keys, dst.keys, positions, context);
                    restore_leading(src.values, dst.values, positions, context);
                } else if constexpr (std::is_same_v<T, InklingLayerState>) {
                    if (src.sliding_window != dst.sliding_window
                        || src.conv.size() != dst.conv.size())
                        throw std::runtime_error("gguf_text_checkpoint_shape");
                    if (src.sliding_window) {
                        if (src.attention.keys.size() != dst.attention.keys.size()
                            || src.attention.values.size()
                                   != dst.attention.values.size())
                            throw std::runtime_error("gguf_text_checkpoint_shape");
                        std::copy(
                            src.attention.keys.begin(),
                            src.attention.keys.end(),
                            dst.attention.keys.begin()
                        );
                        std::copy(
                            src.attention.values.begin(),
                            src.attention.values.end(),
                            dst.attention.values.begin()
                        );
                    } else {
                        restore_leading(
                            src.attention.keys, dst.attention.keys, positions, context
                        );
                        restore_leading(
                            src.attention.values,
                            dst.attention.values,
                            positions,
                            context
                        );
                    }
                    std::copy(src.conv.begin(), src.conv.end(), dst.conv.begin());
                } else if constexpr (std::is_same_v<T, Qwen4DeltaNetState>) {
                    if (src.conv.size() != dst.conv.size()
                        || src.ssm.size() != dst.ssm.size()
                        || src.ple_conv.size() != dst.ple_conv.size())
                        throw std::runtime_error("gguf_text_checkpoint_shape");
                    std::copy(src.conv.begin(), src.conv.end(), dst.conv.begin());
                    std::copy(src.ssm.begin(), src.ssm.end(), dst.ssm.begin());
                    std::copy(
                        src.ple_conv.begin(), src.ple_conv.end(), dst.ple_conv.begin()
                    );
                } else if constexpr (std::is_same_v<T, Qwen4QsaState>) {
                    if (src.compress_ratio != dst.compress_ratio)
                        throw std::runtime_error("gguf_text_checkpoint_shape");
                    restore_leading(src.keys, dst.keys, positions, context);
                    restore_leading(src.values, dst.values, positions, context);
                    restore_leading(
                        src.indexer_k_raw, dst.indexer_k_raw, positions, context
                    );
                    const std::size_t max_pools =
                        src.compress_ratio ? context / src.compress_ratio : 0;
                    const std::size_t live_pools =
                        src.compress_ratio ? positions / src.compress_ratio : 0;
                    if (max_pools) {
                        restore_leading(
                            src.indexer_k_pooled,
                            dst.indexer_k_pooled,
                            live_pools,
                            max_pools
                        );
                    } else if (!src.indexer_k_pooled.empty()) {
                        throw std::runtime_error("gguf_text_checkpoint_shape");
                    }
                } else {
                    static_assert(std::is_same_v<T, Qwen4TokenHistoryState>);
                    dst = src;
                }
            },
            compact.layers[i]
        );
    }
}
}  // namespace kadan::text
