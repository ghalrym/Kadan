#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "kadan/gguf_quantization.hpp"
#include "kadan/text_state.hpp"
#include "kadan/weight_identity.hpp"

namespace kadan {

// Compile-time geometry of Qwen4-35B-A3B (qwen4exp), shared between the host
// reference model, the single-GPU CUDA fast path, hybrid Strata placement, and
// unit tests.
struct Qwen4Geometry {
    static constexpr std::size_t n_main_layers = 40;
    static constexpr std::size_t n_mtp_layers_max = 1;
    static constexpr std::size_t n_recr_layers = 30;
    static constexpr std::size_t n_qsa_layers = 10;
    static constexpr std::size_t mtp_layer = 40;

    static constexpr std::size_t n_embd = 2048;
    static constexpr std::size_t hc_mult = 4;
    static constexpr std::size_t hc_dim = hc_mult * n_embd;  // 8192
    static constexpr std::size_t hc_low_rank = 256;
    static constexpr std::size_t n_vocab = 248320;
    static constexpr std::size_t max_context = 1048576;

    // Qwen Sparse Attention (QSA) layers: 3, 7, ..., 39 (+ blk.40 MTP).
    static constexpr std::size_t n_heads = 16;
    static constexpr std::size_t n_kv_heads = 2;
    static constexpr std::size_t head_dim = 256;
    static constexpr std::size_t n_embd_q = n_heads * head_dim;      // 4096
    static constexpr std::size_t n_embd_kv = n_kv_heads * head_dim;  // 512
    static constexpr std::size_t full_attn_interval = 4;
    static constexpr std::size_t rope_dim = 64;
    static constexpr float rope_base = 10000000.0f;
    static constexpr std::array<int, 4> rope_sections = {11, 11, 10, 0};
    static constexpr std::size_t idx_heads = 4;
    static constexpr std::size_t idx_dim = 128;
    static constexpr std::size_t idx_top_k = 2048;
    static constexpr std::size_t idx_compress_ratio = 4;

    // Gated DeltaNet recurrent layers: 30 layers where (il + 1) % 4 != 0.
    static constexpr std::size_t ssm_conv_kernel = 4;
    static constexpr std::size_t ssm_conv_hist = ssm_conv_kernel - 1;  // 3
    static constexpr std::size_t ssm_state_size = 128;
    static constexpr std::size_t ssm_k_heads = 16;
    static constexpr std::size_t ssm_v_heads = 32;
    static constexpr std::size_t ssm_key_dim = ssm_k_heads * ssm_state_size;    // 2048
    static constexpr std::size_t ssm_value_dim = ssm_v_heads * ssm_state_size;  // 4096
    static constexpr std::size_t ssm_conv_channels =
        2 * ssm_key_dim + ssm_value_dim;  // 8192

    // 256-expert MoE + 1 sigmoid-gated shared expert.
    static constexpr std::size_t n_experts = 256;
    static constexpr std::size_t n_experts_used = 8;
    static constexpr std::size_t n_ff_exp = 512;
    static constexpr std::size_t n_ff_shexp = 512;

    // Engram / Per-Layer N-gram Embeddings (blk.1).
    static constexpr std::size_t ple_layer = 1;
    static constexpr std::size_t ple_ngram_size = 3;
    static constexpr std::size_t ple_heads_per_ngram = 8;
    static constexpr std::size_t ple_n_heads =
        (ple_ngram_size - 1) * ple_heads_per_ngram;  // 16
    static constexpr std::size_t ple_head_dim = 128;
    static constexpr std::size_t ple_emb_dim = ple_n_heads * ple_head_dim;  // 2048
    static constexpr std::size_t ple_conv_kernel = 4;
    static constexpr std::size_t ple_conv_hist =
        (ple_conv_kernel - 1) * ple_ngram_size;  // 9

    static constexpr float rms_eps = 1e-6f;
    static constexpr std::size_t default_mtp_draft_len = 3;
    static constexpr std::size_t hybrid_mtp_draft_len = 2;
    static constexpr std::size_t max_mtp_draft_len = 4;

    static constexpr bool is_recurrent_layer(std::size_t il) {
        return il < n_main_layers && ((il + 1) % full_attn_interval != 0);
    }

    static constexpr bool is_ple_layer(std::size_t il) {
        return il == ple_layer;
    }

    // Maps physical layer `il` (0..39) to its compact DeltaNet index (0..29).
    static constexpr std::size_t recurrent_slot(std::size_t il) {
        return il - (il / full_attn_interval);
    }

    // Maps physical QSA layer `il` (3,7,...,39 or 40) to its QSA index (0..10).
    static constexpr std::size_t qsa_slot(std::size_t il) {
        return il == mtp_layer ? n_qsa_layers : (il / full_attn_interval);
    }

    // Empirical Qwen4-35B-A3B layer routing entropy order (descending):
    // Highest-entropy layers (blk.14, 0, 18, 39, 2, 1, 38, 23, 26, 35, 22, 21,
    // 36, 34) thrash if partially cached and are pinned as whole GPU layers first.
    // Most skewed layers (blk.19, 24, 6, 20, 7, 15, 10, 8, 16, 27, 31, 28) sit at
    // the tail so they spill first and benefit most from per-expert hot caches.
    static constexpr std::array<std::size_t, n_main_layers> kLayerEntropyOrder = {
        14, 0,  18, 39, 2, 1,  38, 23, 26, 35, 22, 21, 36, 34,  // top 14 thrashers
        37, 3,  4,  5,  9, 11, 12, 13, 17, 25, 29, 30, 32, 33,  // mid-entropy
        28, 31, 27, 16, 8, 10, 15, 7,  20, 6,  24, 19           // 12 most skewed
    };
};

// Descriptor for one immutable packed (or F32) matrix loaded into VRAM.
// `encoding` empty means raw F32 rows.
struct Qwen4MatrixDesc {
    WeightIdentity identity{};
    std::optional<gguf::Encoding> encoding;
    std::size_t in = 0;
    std::size_t out = 0;
    std::size_t row_bytes = 0;
    std::function<void(std::size_t, std::span<std::byte>)> source;
};

struct Qwen4LayerDesc {
    bool recurrent = false;
    bool has_ple = false;
    bool merged_hc_attn = false;
    bool merged_hc_ffn = false;
    bool merged_qkv_gate = false;
    bool merged_beta_alpha = false;
    bool merged_gate_up_exps = false;

    std::span<const float> hc_attn_norm;
    std::span<const float> hc_ffn_norm;
    std::span<const float> ffn_gate_inp_shexp;

    Qwen4MatrixDesc hc_attn_down_inject;
    Qwen4MatrixDesc hc_attn_down;
    Qwen4MatrixDesc hc_attn_inject;
    Qwen4MatrixDesc hc_attn_up;

    Qwen4MatrixDesc hc_ffn_down_inject;
    Qwen4MatrixDesc hc_ffn_down;
    Qwen4MatrixDesc hc_ffn_inject;
    Qwen4MatrixDesc hc_ffn_up;

    // DeltaNet (recurrent == true)
    std::span<const float> ssm_conv1d;
    std::span<const float> ssm_dt;
    std::span<const float> ssm_a;
    std::span<const float> ssm_norm;
    Qwen4MatrixDesc attn_qkv_gate;
    Qwen4MatrixDesc attn_qkv;
    Qwen4MatrixDesc attn_gate;
    Qwen4MatrixDesc ssm_beta_alpha;
    Qwen4MatrixDesc ssm_beta;
    Qwen4MatrixDesc ssm_alpha;
    Qwen4MatrixDesc ssm_out;

    // QSA (recurrent == false)
    std::span<const float> attn_q_norm;
    std::span<const float> attn_k_norm;
    std::span<const float> idx_q_norm;
    std::span<const float> idx_k_norm;
    Qwen4MatrixDesc attn_q;
    Qwen4MatrixDesc attn_k;
    Qwen4MatrixDesc attn_v;
    Qwen4MatrixDesc attn_output;
    Qwen4MatrixDesc idx_q_proj;
    Qwen4MatrixDesc idx_k_proj;

    // Engram / PLE (has_ple == true, blk.1)
    std::span<const float> ple_norm_key;
    std::span<const float> ple_norm_query;
    std::span<const float> ple_norm_conv;
    std::span<const float> ple_conv1d;
    Qwen4MatrixDesc ple_key;
    Qwen4MatrixDesc ple_value;

    // MoE + Shared Expert
    Qwen4MatrixDesc ffn_gate_inp;
    Qwen4MatrixDesc ffn_gate_shexp;
    Qwen4MatrixDesc ffn_up_shexp;
    Qwen4MatrixDesc ffn_down_shexp;
    std::array<Qwen4MatrixDesc, Qwen4Geometry::n_experts> ffn_gate_up_exps;
    std::array<Qwen4MatrixDesc, Qwen4Geometry::n_experts> ffn_gate_exps;
    std::array<Qwen4MatrixDesc, Qwen4Geometry::n_experts> ffn_up_exps;
    std::array<Qwen4MatrixDesc, Qwen4Geometry::n_experts> ffn_down_exps;
};

struct Qwen4MtpDesc {
    bool present = false;
    std::span<const float> enorm;
    std::span<const float> hnorm;
    std::span<const float> hc_head_norm;
    Qwen4MatrixDesc eh_proj;
    Qwen4MatrixDesc hc_head_down;
    Qwen4MatrixDesc hc_head_up;
    Qwen4LayerDesc layer;
};

struct Qwen4GpuModelDesc {
    std::size_t context = 0;
    float expert_weight_scale = 1.0f;
    bool has_ple_table = false;
    std::size_t total_backbone_bytes = 0;
    std::size_t non_expert_bytes = 0;
    std::array<std::size_t, Qwen4Geometry::n_main_layers> layer_expert_triple_bytes{};

    std::span<const float> output_hc_norm;
    Qwen4MatrixDesc output_hc_down;
    Qwen4MatrixDesc output_hc_up;
    Qwen4MatrixDesc output_weight;

    std::vector<Qwen4LayerDesc> layers;  // 40 main layers
    Qwen4MtpDesc mtp;                    // optional blk.40

    // Optional host-RAM-cached expert reader for spilled MoE layers in hybrid mode.
    // `which`: 0 = gate (or merged gate_up), 1 = up, 2 = down.
    std::function<void(
        std::size_t layer,
        std::size_t expert,
        int which,
        std::span<std::byte> dst,
        const std::atomic_bool& cancel
    )>
        host_read_expert;

    // Optional raw parallel reader for populating a spilled layer's pinned
    // zero-copy host slab (`[256, gate + up + down]`) directly from the GGUF
    // checkpoint without duplicating bytes in GgufWeights's LRU cache.
    std::function<void(
        std::size_t layer,
        std::span<std::byte> dst_all_experts,
        std::size_t gate_bytes,
        std::size_t up_bytes,
        std::size_t down_bytes,
        const std::atomic_bool& cancel
    )>
        host_read_layer_experts_raw;

    // Host RAM budget (bytes) allowed for pinned zero-copy mapped spilled expert
    // slabs (`cudaHostAllocMapped`). 0 disables zero-copy mapping.
    std::size_t host_pinned_moe_budget = 0;

    // Optional host-side CPU MoE decode callback for uncached spilled experts during
    // small-batch decode (`m <= 4`) when running off host RAM is faster than PCIe DMA.
    // Returns false if unsupported so the GPU streams the expert via pinned staging.
    std::function<bool(
        std::size_t layer,
        std::span<const unsigned> experts,
        std::span<const float> weights,
        std::span<const float> ffn_h,
        std::span<float> out,
        const std::atomic_bool& cancel
    )>
        host_moe_decode;

    // Optional host-side token embedding lookup for MTP draft steps (`blk.40`
    // consumes `token_embd[tok]` for each drafted token).
    std::function<void(unsigned token, std::span<float> dst)> host_token_embedding;
};

// Pure-C++ entropy-prioritized hybrid VRAM expert placement plan (unit-testable
// without CUDA).
//
// Invariant:
//   - All non-MoE dense weights + output.weight + blk.40 MTP weights stay pinned
//     in VRAM first (`non_expert_bytes`).
//   - Remaining VRAM fills routed MoE experts in two phases:
//       Phase A: Pin whole 256-expert layers in descending routing-entropy order
//                (`Qwen4Geometry::kLayerEntropyOrder`) so high-entropy thrashers
//                never spill.
//       Phase B: Allocate leftover VRAM slack as per-expert GPU hot-cache slots
//                (up to `kMaxHotCacheExpertsPerLayer` = 128) in ascending-entropy
//                (most-skewed-first) order so skewed layers like blk.19, 24, 6, 20
//                achieve ~98-99% hit rates.
struct Qwen4HybridPlan {
    static constexpr std::size_t kMinHotCacheExpertsPerLayer = 16;
    static constexpr std::size_t kMaxHotCacheExpertsPerLayer = 128;

    bool feasible = false;
    bool full_resident = false;
    std::size_t non_expert_bytes = 0;
    std::size_t resident_expert_bytes = 0;
    std::size_t total_resident_experts = 0;
    std::size_t full_resident_layers = 0;
    std::size_t hot_cached_layers = 0;
    std::array<std::size_t, Qwen4Geometry::n_main_layers> layer_resident_experts{};
};

inline Qwen4HybridPlan plan_qwen4_hybrid_experts(
    std::size_t bank_capacity_bytes,
    std::size_t non_expert_bytes,
    const std::array<std::size_t, Qwen4Geometry::n_main_layers>&
        layer_expert_triple_bytes,
    std::size_t headroom_bytes = 64ULL << 20
) {
    using G = Qwen4Geometry;
    Qwen4HybridPlan plan{};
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
    for (std::size_t il = 0; il < G::n_main_layers; ++il) {
        const std::size_t exp_bytes = layer_expert_triple_bytes[il];
        if (exp_bytes > std::numeric_limits<std::size_t>::max() / G::n_experts) {
            overflow = true;
            break;
        }
        const std::size_t layer_bytes = exp_bytes * G::n_experts;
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
        plan.total_resident_experts = G::n_main_layers * G::n_experts;
        plan.full_resident_layers = G::n_main_layers;
        plan.layer_resident_experts.fill(G::n_experts);
        return plan;
    }

    std::size_t remaining = available_expert_bytes;
    // Compute a balanced per-spilled-layer hot-cache target so skewed layers
    // receive generous GPU hot caches (up to 96-128 slots, ~95-99% hit rate)
    // instead of leaving 9-10 skewed layers with 0 slots.
    std::size_t sum_exp_bytes = 0;
    for (std::size_t il = 0; il < G::n_main_layers; ++il)
        sum_exp_bytes += layer_expert_triple_bytes[il];
    const std::size_t target_hot_slots =
        sum_exp_bytes > 0 ? std::clamp<std::size_t>(
                                (available_expert_bytes / sum_exp_bytes) / 2,
                                Qwen4HybridPlan::kMinHotCacheExpertsPerLayer,
                                96
                            )
                          : 0;

    // Phase A: Pin full 256-expert layers in descending routing-entropy order
    // while keeping enough VRAM to hot-cache the remaining skewed layers.
    for (std::size_t idx = 0; idx < G::n_main_layers; ++idx) {
        const std::size_t il = G::kLayerEntropyOrder[idx];
        const std::size_t exp_bytes = layer_expert_triple_bytes[il];
        if (exp_bytes == 0) {
            plan.layer_resident_experts[il] = G::n_experts;
            plan.total_resident_experts += G::n_experts;
            ++plan.full_resident_layers;
            continue;
        }
        if (exp_bytes <= std::numeric_limits<std::size_t>::max() / G::n_experts) {
            const std::size_t full_layer_bytes = exp_bytes * G::n_experts;
            std::size_t reserve_for_spilled = 0;
            for (std::size_t j = idx + 1; j < G::n_main_layers; ++j) {
                reserve_for_spilled +=
                    layer_expert_triple_bytes[G::kLayerEntropyOrder[j]]
                    * target_hot_slots;
            }
            if (remaining >= full_layer_bytes
                && (idx == 0 || remaining - full_layer_bytes >= reserve_for_spilled)) {
                plan.layer_resident_experts[il] = G::n_experts;
                plan.resident_expert_bytes += full_layer_bytes;
                plan.total_resident_experts += G::n_experts;
                ++plan.full_resident_layers;
                remaining -= full_layer_bytes;
            } else {
                // Stop pinning full layers once the remaining VRAM is needed to give
                // every remaining skewed layer its hot-cache reserve.
                break;
            }
        }
    }

    // Phase B: Water-fill GPU hot-cache slots across all spilled layers, then
    // give leftover slack up to `kMaxHotCacheExpertsPerLayer` (128) to the most
    // skewed layers first (reverse entropy order: blk.19, 24, 6, 20, ...).
    std::size_t spilled_unit_bytes = 0;
    for (std::size_t il = 0; il < G::n_main_layers; ++il) {
        if (plan.layer_resident_experts[il] < G::n_experts)
            spilled_unit_bytes += layer_expert_triple_bytes[il];
    }
    if (spilled_unit_bytes > 0) {
        const std::size_t base_slots = std::min<std::size_t>(
            remaining / spilled_unit_bytes, Qwen4HybridPlan::kMaxHotCacheExpertsPerLayer
        );
        if (base_slots >= Qwen4HybridPlan::kMinHotCacheExpertsPerLayer) {
            for (std::size_t rev = G::n_main_layers; rev > 0; --rev) {
                const std::size_t il = G::kLayerEntropyOrder[rev - 1];
                if (plan.layer_resident_experts[il] == G::n_experts)
                    continue;
                const std::size_t exp_bytes = layer_expert_triple_bytes[il];
                if (exp_bytes == 0)
                    continue;
                plan.layer_resident_experts[il] = base_slots;
                plan.resident_expert_bytes += base_slots * exp_bytes;
                plan.total_resident_experts += base_slots;
                ++plan.hot_cached_layers;
                remaining -= base_slots * exp_bytes;
            }
        }
    }
    static_assert(Qwen4HybridPlan::kMaxHotCacheExpertsPerLayer <= G::n_experts);
    for (std::size_t rev = G::n_main_layers; rev > 0; --rev) {
        const std::size_t il = G::kLayerEntropyOrder[rev - 1];
        const std::size_t cur = plan.layer_resident_experts[il];
        if (cur >= Qwen4HybridPlan::kMaxHotCacheExpertsPerLayer)
            continue;
        const std::size_t exp_bytes = layer_expert_triple_bytes[il];
        if (exp_bytes == 0)
            continue;
        const std::size_t can_add = remaining / exp_bytes;
        const std::size_t want_add = Qwen4HybridPlan::kMaxHotCacheExpertsPerLayer - cur;
        const std::size_t add = std::min(can_add, want_add);
        if (cur == 0 && add < Qwen4HybridPlan::kMinHotCacheExpertsPerLayer)
            continue;
        if (add == 0)
            continue;
        if (cur == 0)
            ++plan.hot_cached_layers;
        plan.layer_resident_experts[il] = cur + add;
        plan.resident_expert_bytes += add * exp_bytes;
        plan.total_resident_experts += add;
        remaining -= add * exp_bytes;
    }

    return plan;
}

// MTP speculative decoding telemetry and verification result.
struct Qwen4MtpStats {
    std::size_t rounds = 0;
    std::size_t drafted_tokens = 0;
    std::size_t accepted_tokens = 0;
};

struct Qwen4MtpStepResult {
    // Committed accepted draft tokens followed by the bonus/resampled next token.
    // Always has 1 <= tokens.size() <= 1 + n_max.
    std::vector<unsigned> tokens;
    std::size_t drafted = 0;
    std::size_t accepted = 0;
};

// Pure-C++ greedy & lossless stochastic MTP verification helpers (unit-testable
// without CUDA):
// - Greedy (`temp == 0`): accepts draft[i] iff argmax(target_logits[i]) == draft[i];
//   emits bonus token = argmax(target_logits[accepted]).
// - Stochastic (`temp > 0`): Leviathan et al. lossless rejection sampling:
//   For each draft i = 0..n_draft-1:
//     Accept with probability min(1, p_target(d_i) / p_draft(d_i)).
//     On first rejection, resample from normalize(max(0, p_target - p_draft)).
//     If all drafts are accepted, sample bonus token from p_target[n_draft].
inline Qwen4MtpStepResult qwen4_mtp_verify_greedy(
    std::span<const unsigned> draft_tokens,
    std::span<const unsigned> target_argmax  // size == draft_tokens.size() + 1
) {
    Qwen4MtpStepResult res;
    res.drafted = draft_tokens.size();
    std::size_t accepted = 0;
    for (std::size_t i = 0; i < draft_tokens.size(); ++i) {
        if (target_argmax[i] == draft_tokens[i]) {
            res.tokens.push_back(draft_tokens[i]);
            ++accepted;
        } else {
            res.tokens.push_back(target_argmax[i]);
            res.accepted = accepted;
            return res;
        }
    }
    res.accepted = accepted;
    res.tokens.push_back(target_argmax[draft_tokens.size()]);
    return res;
}

inline Qwen4MtpStepResult qwen4_mtp_verify_stochastic(
    std::span<const unsigned> draft_tokens,
    std::span<const std::vector<float>> draft_probs,  // size == n_draft, each [vocab]
    std::span<const std::vector<float>>
        target_probs,                  // size == n_draft + 1, each [vocab]
    std::span<const float> uniform_u,  // size == n_draft + 1, in [0, 1)
    float bonus_u                      // in [0, 1) for residual/bonus draw
) {
    Qwen4MtpStepResult res;
    res.drafted = draft_tokens.size();
    std::size_t accepted = 0;
    for (std::size_t i = 0; i < draft_tokens.size(); ++i) {
        const unsigned d = draft_tokens[i];
        const float pt = target_probs[i][d];
        const float pd = draft_probs[i][d];
        const float ratio =
            pd > 0.0f ? std::min(1.0f, pt / pd) : (pt > 0.0f ? 1.0f : 0.0f);
        if (uniform_u[i] < ratio) {
            res.tokens.push_back(d);
            ++accepted;
        } else {
            // Resample from norm(max(0, p_target - p_draft)).
            const auto& tp = target_probs[i];
            const auto& dp = draft_probs[i];
            double sum = 0.0;
            for (std::size_t v = 0; v < tp.size(); ++v) {
                const float diff = tp[v] - dp[v];
                if (diff > 0.0f)
                    sum += double(diff);
            }
            unsigned sampled = 0;
            if (sum > 0.0) {
                const double thresh = double(bonus_u) * sum;
                double acc = 0.0;
                for (std::size_t v = 0; v < tp.size(); ++v) {
                    const float diff = tp[v] - dp[v];
                    if (diff > 0.0f) {
                        acc += double(diff);
                        sampled = unsigned(v);
                        if (acc >= thresh)
                            break;
                    }
                }
            } else {
                // Degenerate numerical tie: sample directly from target_probs[i].
                double acc = 0.0;
                for (std::size_t v = 0; v < tp.size(); ++v) {
                    acc += double(tp[v]);
                    sampled = unsigned(v);
                    if (acc >= double(bonus_u))
                        break;
                }
            }
            res.tokens.push_back(sampled);
            res.accepted = accepted;
            return res;
        }
    }
    res.accepted = accepted;
    // All drafts accepted: sample bonus token from target_probs[n_draft].
    const auto& bp = target_probs[draft_tokens.size()];
    double acc = 0.0;
    unsigned bonus = 0;
    for (std::size_t v = 0; v < bp.size(); ++v) {
        acc += double(bp[v]);
        bonus = unsigned(v);
        if (acc >= double(bonus_u))
            break;
    }
    res.tokens.push_back(bonus);
    return res;
}

inline constexpr std::size_t kQwen4MaxGpuTopK = 64;

struct Qwen4SparseProb {
    unsigned token = 0;
    float prob = 0.0f;
};

// Converts descending-sorted top-K `(logit, token)` candidates into a normalized
// sparse probability distribution after temperature scaling and optional nucleus
// (`top_p`) truncation, matching `text::sample_logits` semantics exactly.
inline std::vector<Qwen4SparseProb> qwen4_topk_to_sparse_probs(
    std::span<const std::pair<float, unsigned>> topk_sorted,
    float temperature,
    float top_p
) {
    std::vector<Qwen4SparseProb> out;
    if (topk_sorted.empty())
        return out;
    const float inv_temp = temperature > 0.0f ? (1.0f / temperature) : 1.0f;
    const double top_scaled =
        static_cast<double>(topk_sorted.front().first) * static_cast<double>(inv_temp);
    std::vector<double> probs(topk_sorted.size());
    double total = 0.0;
    for (std::size_t i = 0; i < topk_sorted.size(); ++i) {
        const double scaled =
            static_cast<double>(topk_sorted[i].first) * static_cast<double>(inv_temp);
        probs[i] = std::exp(scaled - top_scaled);
        total += probs[i];
    }
    if (total <= 0.0 || !std::isfinite(total)) {
        out.push_back({topk_sorted.front().second, 1.0f});
        return out;
    }
    for (double& p : probs)
        p /= total;

    std::size_t kept = probs.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cumulative = 0.0;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            cumulative += probs[i];
            if (cumulative >= static_cast<double>(top_p)) {
                kept = i + 1;
                break;
            }
        }
    }

    double kept_sum = 0.0;
    for (std::size_t i = 0; i < kept; ++i)
        kept_sum += probs[i];
    const double inv_kept = kept_sum > 0.0 ? (1.0 / kept_sum) : 1.0;

    out.reserve(kept);
    for (std::size_t i = 0; i < kept; ++i) {
        out.push_back({topk_sorted[i].second, static_cast<float>(probs[i] * inv_kept)});
    }
    return out;
}

inline unsigned
qwen4_sample_sparse_probs(std::span<const Qwen4SparseProb> probs, float u01) {
    if (probs.empty())
        return 0u;
    double acc = 0.0;
    unsigned chosen = probs.front().token;
    for (const auto& entry : probs) {
        acc += static_cast<double>(entry.prob);
        chosen = entry.token;
        if (acc >= static_cast<double>(u01))
            break;
    }
    return chosen;
}

// Lossless Leviathan stochastic speculative rejection sampling on sparse
// Top-K/Top-P distributions (mathematically identical to dense rejection
// sampling where tokens outside Top-K/Top-P have probability 0).
inline Qwen4MtpStepResult qwen4_mtp_verify_stochastic_sparse(
    std::span<const unsigned> draft_tokens,
    std::span<const std::vector<Qwen4SparseProb>> draft_probs,
    std::span<const std::vector<Qwen4SparseProb>> target_probs,
    std::span<const float> u_draws,
    float bonus_u
) {
    Qwen4MtpStepResult res;
    res.drafted = draft_tokens.size();
    if (target_probs.size() < draft_tokens.size() + 1
        || draft_probs.size() < draft_tokens.size()
        || u_draws.size() < draft_tokens.size()) {
        return res;
    }
    auto lookup_prob = [](const std::vector<Qwen4SparseProb>& dist,
                          unsigned tok) -> float {
        for (const auto& e : dist) {
            if (e.token == tok)
                return e.prob;
        }
        return 0.0f;
    };

    res.tokens.reserve(draft_tokens.size() + 1);
    std::size_t accepted = 0;
    for (std::size_t i = 0; i < draft_tokens.size(); ++i) {
        const unsigned d = draft_tokens[i];
        const float q = lookup_prob(draft_probs[i], d);
        const float p = lookup_prob(target_probs[i], d);
        const float accept_prob = q > 0.0f ? std::min(1.0f, p / q) : 0.0f;
        if (u_draws[i] <= accept_prob) {
            res.tokens.push_back(d);
            ++accepted;
        } else {
            // Residual norm(max(0, p_target - p_draft)) is supported strictly on
            // tokens present in `target_probs[i]`.
            const auto& tp = target_probs[i];
            const auto& dp = draft_probs[i];
            double sum = 0.0;
            for (const auto& te : tp) {
                const float diff = te.prob - lookup_prob(dp, te.token);
                if (diff > 0.0f)
                    sum += static_cast<double>(diff);
            }
            unsigned sampled = tp.empty() ? 0u : tp.front().token;
            if (sum > 0.0) {
                const double thresh = static_cast<double>(bonus_u) * sum;
                double acc = 0.0;
                for (const auto& te : tp) {
                    const float diff = te.prob - lookup_prob(dp, te.token);
                    if (diff > 0.0f) {
                        acc += static_cast<double>(diff);
                        sampled = te.token;
                        if (acc >= thresh)
                            break;
                    }
                }
            } else {
                sampled = qwen4_sample_sparse_probs(tp, bonus_u);
            }
            res.tokens.push_back(sampled);
            res.accepted = accepted;
            return res;
        }
    }
    res.accepted = accepted;
    res.tokens.push_back(
        qwen4_sample_sparse_probs(target_probs[draft_tokens.size()], bonus_u)
    );
    return res;
}

// ============================================================================
// Qwen 4 Vision (`mmproj-BF16.gguf` / `qwen3vl_merger`) & M-RoPE 3D Contracts
// ============================================================================

struct Qwen4VisionGeometry {
    static constexpr std::size_t image_size = 768;
    static constexpr std::size_t patch_size = 16;
    static constexpr std::size_t spatial_merge_size = 2;
    static constexpr std::size_t align = patch_size * spatial_merge_size;  // 32
    static constexpr std::size_t grid_base = image_size / patch_size;      // 48
    static constexpr std::size_t min_merged_tokens = 8;
    static constexpr std::size_t max_merged_tokens = 4096;
    static constexpr std::size_t min_pixels = min_merged_tokens * align * align;
    static constexpr std::size_t max_pixels = max_merged_tokens * align * align;
    static constexpr std::size_t layers = 27;
    static constexpr std::size_t n_embd = 1152;
    static constexpr std::size_t n_ff = 4304;
    static constexpr std::size_t n_heads = 16;
    static constexpr std::size_t head_dim = n_embd / n_heads;              // 72
    static constexpr std::size_t rope_dims = head_dim / 2;                 // 36
    static constexpr std::size_t proj_dim = Qwen4Geometry::n_embd;         // 2048
    static constexpr std::size_t merged_dim = n_embd * 4;                  // 4608
    static constexpr std::size_t patch_dim = 3 * patch_size * patch_size;  // 768
    static constexpr float ln_eps = 1e-6f;
    static constexpr float rope_theta = 10000.0f;
    static constexpr float image_mean = 0.5f;
    static constexpr float image_std = 0.5f;
};

struct Qwen4VisionSize {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t patches_x = 0;
    std::size_t patches_y = 0;
    std::size_t grid_w = 0;  // post-merge token columns (patches_x / 2)
    std::size_t grid_h = 0;  // post-merge token rows (patches_y / 2)

    std::size_t n_patches() const noexcept {
        return patches_x * patches_y;
    }

    std::size_t n_tokens() const noexcept {
        return grid_w * grid_h;
    }
};

// Matches llama.cpp `mtmd_image_preprocessor_qwen3vl::smart_resize` and HF
// Qwen3VLImageProcessor smart_resize (round-half-even to `factor = 32`, clamped to
// `[min_pixels, max_pixels]`).
inline Qwen4VisionSize qwen4_vision_smart_resize(
    std::size_t width,
    std::size_t height,
    std::size_t min_pixels = Qwen4VisionGeometry::min_pixels,
    std::size_t max_pixels = Qwen4VisionGeometry::max_pixels
) {
    if (width == 0 || height == 0)
        return {};
    constexpr double factor = double(Qwen4VisionGeometry::align);
    const double h = double(std::max<std::size_t>(1, height));
    const double w = double(std::max<std::size_t>(1, width));
    double h_bar = std::nearbyint(h / factor) * factor;
    double w_bar = std::nearbyint(w / factor) * factor;
    if (h_bar * w_bar > double(max_pixels)) {
        const double beta = std::sqrt((h * w) / double(max_pixels));
        h_bar = std::floor(h / beta / factor) * factor;
        w_bar = std::floor(w / beta / factor) * factor;
    } else if (h_bar * w_bar < double(min_pixels)) {
        const double beta = std::sqrt(double(min_pixels) / (h * w));
        h_bar = std::ceil(h * beta / factor) * factor;
        w_bar = std::ceil(w * beta / factor) * factor;
    }
    const std::size_t out_w =
        std::max<std::size_t>(Qwen4VisionGeometry::align, std::size_t(w_bar));
    const std::size_t out_h =
        std::max<std::size_t>(Qwen4VisionGeometry::align, std::size_t(h_bar));
    Qwen4VisionSize sz{};
    sz.width = out_w;
    sz.height = out_h;
    sz.patches_x = out_w / Qwen4VisionGeometry::patch_size;
    sz.patches_y = out_h / Qwen4VisionGeometry::patch_size;
    sz.grid_w = sz.patches_x / Qwen4VisionGeometry::spatial_merge_size;
    sz.grid_h = sz.patches_y / Qwen4VisionGeometry::spatial_merge_size;
    return sz;
}

// Computes exact bounded DeviceWorkspace scratch required by the CUDA Qwen 4
// vision encoder (streaming BF16 weights one matrix at a time — zero persistent VRAM).
inline std::size_t qwen4_vision_scratch_bytes(std::size_t n_patches, bool use_bf16) {
    using V = Qwen4VisionGeometry;
    const auto align256 = [](std::size_t x) {
        return (x + 255u) & ~std::size_t(255u);
    };
    const std::size_t n_tokens = n_patches / 4u;
    const std::size_t params_floats =
        V::n_embd * V::patch_dim                   // summed patch_embd (w0 + w1)
        + V::n_embd                                // patch_embd.bias
        + V::grid_base * V::grid_base * V::n_embd  // position_embd [48*48, 1152]
        + V::layers * (V::n_embd * 9u + V::n_ff)   // block norms/biases
        + V::n_embd * 2u                           // post_ln w, b
        + V::merged_dim                            // mm.0 bias
        + V::proj_dim;                             // mm.2 bias
    const std::size_t max_w_elems = V::merged_dim * V::merged_dim;  // mm.0 [4608, 4608]
    const std::size_t max_w_raw_bytes = max_w_elems * 2u;           // BF16 mmproj
    const std::size_t max_act_elems = std::max(
        {n_patches * V::n_ff, n_tokens * V::merged_dim, n_patches * V::patch_dim}
    );
    const std::size_t work_a_elems = std::max(
        {n_patches * V::n_ff, n_patches * 3u * V::n_embd, n_tokens * V::merged_dim}
    );
    const std::size_t work_b_elems =
        std::max(n_patches * V::n_embd, n_tokens * V::proj_dim);
    std::size_t total = 0;
    total += align256(params_floats * sizeof(float));
    total += align256(n_patches * V::patch_dim * sizeof(float));  // pixels
    total += align256(n_patches * V::n_embd * sizeof(float));     // cur
    total += align256(work_a_elems * sizeof(float));              // work_a
    total += align256(work_b_elems * sizeof(float));              // work_b
    total += align256(max_act_elems * (use_bf16 ? 2u : 4u));      // act_buf
    total += align256(max_w_raw_bytes);                           // w_raw
    if (!use_bf16)
        total += align256(max_w_elems * sizeof(float));  // w_f32
    return total;
}

// Pure-C++ VRAM-pressure fallback decision for Qwen 4 Vision:
// Uses GPU only when the bounded streaming scratch fits cleanly inside both
// `scratch_limit` and `available_vram` (with headroom so pinned LLM weights are
// never evicted). Otherwise returns false so the caller runs host CPU vision.
inline bool qwen4_vision_should_use_gpu(
    std::size_t available_vram_bytes,
    std::size_t scratch_limit_bytes,
    std::size_t n_patches,
    bool use_bf16 = true
) {
    if (n_patches == 0 || (n_patches % 4u) != 0u)
        return false;
    const std::size_t need_bytes = qwen4_vision_scratch_bytes(n_patches, use_bf16);
    constexpr std::size_t kMinVramHeadroom = 32ULL << 20;
    if (need_bytes > scratch_limit_bytes)
        return false;
    if (available_vram_bytes < need_bytes + kMinVramHeadroom)
        return false;
    return true;
}

struct Qwen4VisionMatrixDesc {
    std::uint32_t ggml_type = 30;  // 0=F32, 1=F16, 8=Q8_0, 30=BF16
    std::size_t in = 0;
    std::size_t out = 0;
    std::size_t bytes = 0;
    std::function<void(std::span<std::byte>)> read_raw;
};

struct Qwen4VisionBlockDesc {
    std::span<const float> ln1_w, ln1_b, ln2_w, ln2_b;
    std::span<const float> qkv_b, out_b, up_b, down_b;
    Qwen4VisionMatrixDesc qkv_w, out_w, up_w, down_w;
};

struct Qwen4VisionEncodeDesc {
    std::size_t patches_x = 0;
    std::size_t patches_y = 0;
    std::span<const float> pixels;                 // [aligned_h * aligned_w * 3] F32
    std::span<const float> patch_embd_sum;         // [1152, 3, 16, 16] F32 (w0 + w1)
    std::span<const float> patch_bias;             // [1152] F32
    std::span<const float> position_embd;          // [48*48, 1152] F32
    std::span<const Qwen4VisionBlockDesc> blocks;  // [27]
    std::span<const float> post_ln_w;              // [1152] F32
    std::span<const float> post_ln_b;              // [1152] F32
    Qwen4VisionMatrixDesc mm0_w;                   // [4608 x 4608]
    std::span<const float> mm0_b;                  // [4608] F32
    Qwen4VisionMatrixDesc mm2_w;                   // [2048 x 4608]
    std::span<const float> mm2_b;                  // [2048] F32
    std::span<float> output;  // [(patches_x/2)*(patches_y/2) * 2048] F32
};

// 3D Interleaved M-RoPE coordinate for one Qwen 4 prompt/decode token.
struct Qwen4MropePos {
    std::uint32_t t = 0;
    std::uint32_t h = 0;
    std::uint32_t w = 0;

    bool operator==(const Qwen4MropePos&) const = default;
};

struct Qwen4ImageGridSpan {
    std::size_t offset = 0;
    std::size_t tokens = 0;
    std::size_t grid_w = 0;
    std::size_t grid_h = 0;
};

// Builds exact Qwen 4 M-RoPE `(t, h, w)` coordinates for `count` tokens starting
// at linear KV index `start_pos` with prior cumulative compression `rope_delta`.
// Image spans with `grid_w > 0 && grid_h > 0 && grid_w * grid_h == tokens`
// receive 2D spatial coordinates `(t = rp, h = rp + row, w = rp + col)` and
// advance `rp` by `max(grid_w, grid_h)` (matching llama.cpp
// `mtmd_helper_image_get_decoder_pos` + `mtmd_image_tokens_get_n_pos`).
// Updates `out_rope_delta` to the cumulative compression after all `count` tokens.
inline std::vector<Qwen4MropePos> qwen4_build_mrope_positions(
    std::size_t start_pos,
    std::size_t count,
    std::uint32_t rope_delta,
    std::span<const Qwen4ImageGridSpan> images,
    std::uint32_t& out_rope_delta
) {
    std::vector<Qwen4MropePos> coords(count);
    std::size_t rp = start_pos >= rope_delta ? (start_pos - rope_delta) : 0u;
    std::size_t i = 0;
    while (i < count) {
        const std::size_t abs_pos = start_pos + i;
        const Qwen4ImageGridSpan* hit = nullptr;
        for (const auto& img : images) {
            if (img.grid_w > 0 && img.grid_h > 0
                && img.grid_w * img.grid_h == img.tokens && abs_pos >= img.offset
                && abs_pos < img.offset + img.tokens) {
                hit = &img;
                break;
            }
        }
        if (hit && abs_pos == hit->offset && i + hit->tokens <= count) {
            for (std::size_t k = 0; k < hit->tokens; ++k) {
                const std::size_t row = k / hit->grid_w;
                const std::size_t col = k % hit->grid_w;
                coords[i + k] = Qwen4MropePos{
                    std::uint32_t(rp),
                    std::uint32_t(rp + row),
                    std::uint32_t(rp + col),
                };
            }
            rp += std::max(hit->grid_w, hit->grid_h);
            i += hit->tokens;
        } else if (hit) {
            // Partial chunk overlap inside an image span: derive the span's base `rp0`
            // from its start so split-chunk prefill matches single-chunk prefill!
            const std::size_t k0 = abs_pos - hit->offset;
            const std::size_t span_rem = std::min(count - i, hit->tokens - k0);
            // At the start of the span, `rp` was held constant at `rp`.
            for (std::size_t s = 0; s < span_rem; ++s) {
                const std::size_t k = k0 + s;
                const std::size_t row = k / hit->grid_w;
                const std::size_t col = k % hit->grid_w;
                coords[i + s] = Qwen4MropePos{
                    std::uint32_t(rp),
                    std::uint32_t(rp + row),
                    std::uint32_t(rp + col),
                };
            }
            if (k0 + span_rem == hit->tokens)
                rp += std::max(hit->grid_w, hit->grid_h);
            i += span_rem;
        } else {
            coords[i] =
                Qwen4MropePos{std::uint32_t(rp), std::uint32_t(rp), std::uint32_t(rp)};
            ++rp;
            ++i;
        }
    }
    const std::size_t end_pos = start_pos + count;
    out_rope_delta = end_pos >= rp ? std::uint32_t(end_pos - rp) : 0u;
    return coords;
}

class Qwen4GpuExecutor {
public:
    virtual ~Qwen4GpuExecutor() = default;

    virtual bool is_hybrid() const noexcept = 0;
    virtual const Qwen4HybridPlan& hybrid_plan() const noexcept = 0;
    virtual bool supports_mtp() const noexcept = 0;

    virtual std::size_t mtp_draft_limit() const noexcept {
        return supports_mtp() ? Qwen4Geometry::default_mtp_draft_len : 0;
    }

    virtual Qwen4MtpStats mtp_stats() const noexcept = 0;

    // Pre-sizes QSA KV + indexer mirrors once for the full prefill length
    // before chunked execution begins, reclaiming optional hot-expert cache
    // slots if desktop VRAM pressure shrank available headroom after load.
    virtual void prepare_prefill(
        std::size_t /*total_tokens*/,
        bool /*fresh_reset*/,
        const std::atomic_bool& /*cancel*/
    ) {
    }

    // Prefill `rows` tokens starting at `position`.
    // `embeddings`: [rows, 2048], `ple_emb`: [rows, 2048] (or empty if no PLE table).
    // `mrope_pos`: optional per-token 3D `(t, h, w)` coordinates (when empty,
    // defaults to 1D `(pos - rope_delta, pos - rope_delta, pos - rope_delta)`).
    // If `out_logits` is non-empty, writes the final row's [n_vocab] logits.
    // Returns argmax token of the final row when `compute_argmax` is true.
    virtual unsigned prefill(
        std::span<const unsigned> tokens,
        std::span<const float> embeddings,
        std::span<const float> ple_emb,
        std::size_t position,
        std::span<float> out_logits,
        bool compute_argmax,
        const std::atomic_bool& cancel,
        std::span<const Qwen4MropePos> mrope_pos = {},
        std::uint32_t rope_delta = 0
    ) = 0;

    // Single-token decode (CUDA Graph accelerated when resident/piecewise).
    virtual unsigned step_greedy(
        unsigned token,
        std::span<const float> embedding,
        std::span<const float> ple_emb,
        std::size_t position,
        const std::atomic_bool& cancel,
        std::uint32_t rope_delta = 0
    ) = 0;

    virtual unsigned step_sample(
        unsigned token,
        std::span<const float> embedding,
        std::span<const float> ple_emb,
        std::size_t position,
        float temperature,
        std::uint64_t rng_seed,
        const std::atomic_bool& cancel,
        std::uint32_t rope_delta = 0,
        float top_p = 1.0f,
        std::size_t top_k = 0
    ) = 0;

    virtual void step_logits(
        unsigned token,
        std::span<const float> embedding,
        std::span<const float> ple_emb,
        std::size_t position,
        std::span<float> out_logits,
        const std::atomic_bool& cancel,
        std::uint32_t rope_delta = 0
    ) = 0;

    // Multi-token MTP speculative decode round (drafts `n_max` tokens with blk.40,
    // verifies fixed batch `1 + n_max` with main model, rolls back DeltaNet/PLE/QSA
    // state on partial acceptance, and updates blk.40 catch-up state).
    // When `temperature <= 0.0f`, runs exact greedy verification; otherwise runs
    // lossless stochastic rejection sampling with `rng_seed` (CUDA-Graph Top-K/Top-P
    // when `1 <= top_k <= kQwen4MaxGpuTopK`).
    virtual std::optional<Qwen4MtpStepResult> step_mtp(
        unsigned input_token,
        std::span<const float> input_embedding,
        std::span<const float> input_ple_emb,
        std::size_t position,
        std::size_t n_max,
        float temperature,
        std::uint64_t rng_seed,
        std::function<void(std::span<const unsigned>, std::span<float>)> ple_gather_fn,
        const std::atomic_bool& cancel,
        std::uint32_t rope_delta = 0,
        float top_p = 1.0f,
        std::size_t top_k = 0
    ) = 0;

    // Isolated single-forward-pass decision readout without disturbing live chat state.
    virtual std::optional<std::vector<std::vector<float>>> evaluate_decisions(
        std::span<const float> shared_emb,
        std::span<const float> shared_ple,
        std::span<const std::vector<float>> suffix_embs,
        std::span<const std::vector<float>> suffix_ples,
        std::span<const std::span<const std::uint32_t>> readout_ids,
        const std::atomic_bool& cancel
    ) = 0;

    // Exact bidirectional state sync with host ModelState for CheckpointPool.
    virtual void sync_to_host(
        text::ModelState& host_state,
        std::size_t valid_tokens,
        const std::atomic_bool& cancel
    ) = 0;

    virtual void sync_from_host(
        const text::ModelState& host_state,
        std::size_t valid_tokens,
        const std::atomic_bool& cancel
    ) = 0;

    // Optional GPU-resident DeltaNet/PLE boundary snapshots for zero-KV-copy
    // prefix rewinds (QSA KV/indexer caches are strictly append-only).
    virtual void save_boundary(
        unsigned /*slot_idx*/,
        std::size_t /*valid_tokens*/,
        std::uint64_t /*cache_tag_id*/,
        const std::atomic_bool& /*cancel*/
    ) {
    }

    virtual bool restore_boundary(
        unsigned /*slot_idx*/,
        std::size_t /*boundary_tokens*/,
        std::uint64_t /*cache_tag_id*/,
        const std::atomic_bool& /*cancel*/
    ) {
        return false;
    }

    virtual void reset(const std::atomic_bool& cancel) = 0;
};

}  // namespace kadan
