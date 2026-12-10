#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "cpu_matvec.hpp"
#include "gguf_model.hpp"
#include "kadan/checkpoint.hpp"

namespace kadan::text {
namespace {
constexpr std::size_t n_phys = 24;
constexpr std::size_t n_embd = 2304;
constexpr std::size_t n_heads = 24;
constexpr std::size_t n_kv_heads = 8;
constexpr std::size_t head_dim = 128;
constexpr std::size_t n_embd_k_gqa = n_kv_heads * head_dim;  // 1024
constexpr std::size_t n_embd_q = n_heads * head_dim;         // 3072
constexpr std::size_t n_rel = 16;
constexpr std::size_t n_rel_extent = 1024;
constexpr std::size_t n_swa_window = 1024;
constexpr std::size_t n_block_size = 6;
constexpr std::size_t n_conv = 4;
constexpr std::size_t n_conv_hist = n_conv - 1;                         // 3
constexpr std::size_t n_conv_channels = 2 * n_embd_k_gqa + 2 * n_embd;  // 6656
constexpr std::size_t n_vocab_padded = 201024;
constexpr std::size_t n_vocab_unpadded = 200058;
constexpr std::size_t n_experts = 128;
constexpr std::size_t n_experts_used = 8;
constexpr std::size_t n_ff_exp = 1152;
constexpr std::size_t loop_start = 6;
constexpr std::size_t loop_end = 18;
constexpr std::size_t loop_core_len = loop_end - loop_start;  // 12
constexpr std::size_t loop_passes = 3;
constexpr std::size_t loop_gate_rank = 64;
constexpr std::size_t loop_ctrl_count = 4;  // q, k, v, ffn
constexpr std::size_t n_slots = n_phys + (loop_passes - 1) * loop_core_len;  // 48
constexpr unsigned eos_token = 200006;

constexpr float rms_eps = 1e-6f;
constexpr float qk_clip_threshold = 22.627416997969522f;  // 16 * sqrt(2)
constexpr float rel_clip_threshold = 8.0f;
constexpr float log_scale_floor = 8192.0f;
constexpr float log_scale_alpha = 0.1f;
constexpr float expert_weights_scale = 8.0f;
constexpr float expert_weights_norm_eps = 1e-20f;
constexpr float situ_beta = 4.0f;
constexpr float situ_linear_beta = 25.0f;
constexpr float final_logit_softcap = 30.0f;

constexpr bool is_swa_phys(std::size_t ip) {
    return (ip % n_block_size) != (n_block_size - 1);
}

constexpr std::size_t slot_phys(std::size_t slot) {
    return slot < n_phys ? slot : loop_start + (slot - n_phys) % loop_core_len;
}

constexpr std::size_t slot_kv_capacity(std::size_t slot, std::size_t context) {
    return is_swa_phys(slot_phys(slot)) ? std::min(context, n_swa_window) : context;
}

std::string blk(std::size_t i, const char* suffix) {
    return "blk." + std::to_string(i) + "." + suffix;
}

constexpr std::array<const char*, loop_ctrl_count> ctrl_names = {"q", "k", "v", "ffn"};

bool close_to(double actual, double expected, double tol) {
    return std::isfinite(actual) && std::abs(actual - expected) <= tol;
}

template <class Metadata> void validate_inkling2_metadata(const Metadata& m) {
    need(m.string("general.architecture") == "inkling2_loop", "gguf_text_architecture");
    need(m.integer("inkling2_loop.block_count") == n_phys, "gguf_text_metadata");
    need(m.integer("inkling2_loop.context_length") == 1048576, "gguf_text_metadata");
    need(m.integer("inkling2_loop.embedding_length") == n_embd, "gguf_text_metadata");

    const auto heads = m.integers("inkling2_loop.attention.head_count");
    const auto kv_heads = m.integers("inkling2_loop.attention.head_count_kv");
    need(heads.size() == n_phys && kv_heads.size() == n_phys, "gguf_text_metadata");
    for (std::size_t i = 0; i < n_phys; ++i)
        need(
            heads[i] == std::int64_t(n_heads)
                && kv_heads[i] == std::int64_t(n_kv_heads),
            "gguf_text_metadata"
        );

    need(
        m.integer("inkling2_loop.attention.key_length") == head_dim
            && m.integer("inkling2_loop.attention.value_length") == head_dim,
        "gguf_text_metadata"
    );
    need(
        close_to(
            m.number("inkling2_loop.attention.layer_norm_rms_epsilon"), rms_eps, 1e-8
        ),
        "gguf_text_metadata"
    );
    need(
        close_to(m.number("inkling2_loop.attention.qk_clip"), qk_clip_threshold, 1e-3),
        "gguf_text_metadata"
    );
    need(
        m.integer("inkling2_loop.attention.relative_length") == n_rel
            && m.integer("inkling2_loop.attention.relative_extent") == n_rel_extent
            && close_to(
                m.number("inkling2_loop.attention.relative_clip"),
                rel_clip_threshold,
                1e-4
            ),
        "gguf_text_metadata"
    );
    need(
        m.integer("inkling2_loop.attention.log_scale_floor") == 8192
            && close_to(
                m.number("inkling2_loop.attention.log_scale_alpha"),
                log_scale_alpha,
                1e-4
            ),
        "gguf_text_metadata"
    );
    need(
        m.integer("inkling2_loop.attention.sliding_window") == n_swa_window,
        "gguf_text_metadata"
    );
    const auto swa = m.booleans("inkling2_loop.attention.sliding_window_pattern");
    need(swa.size() == n_phys, "gguf_text_metadata");
    for (std::size_t i = 0; i < n_phys; ++i)
        need(swa[i] == is_swa_phys(i), "gguf_text_metadata");

    need(
        m.integer("inkling2_loop.attn_res.block_size") == n_block_size,
        "gguf_text_metadata"
    );
    need(m.integer("inkling2_loop.shortconv.l_cache") == n_conv, "gguf_text_metadata");
    need(
        m.integer("inkling2_loop.vocab_size") == n_vocab_padded
            && m.integer("inkling2_loop.vocab_size_unpadded") == n_vocab_unpadded,
        "gguf_text_metadata"
    );
    need(
        m.integer("inkling2_loop.expert_count") == n_experts
            && m.integer("inkling2_loop.expert_used_count") == n_experts_used
            && m.integer("inkling2_loop.expert_feed_forward_length") == n_ff_exp
            && close_to(
                m.number("inkling2_loop.expert_weights_scale"),
                expert_weights_scale,
                1e-4
            ),
        "gguf_text_metadata"
    );
    need(
        close_to(m.number("inkling2_loop.activation.situ_beta"), situ_beta, 1e-4)
            && close_to(
                m.number("inkling2_loop.activation.situ_linear_beta"),
                situ_linear_beta,
                1e-4
            )
            && close_to(
                m.number("inkling2_loop.final_logit_softcapping"),
                final_logit_softcap,
                1e-4
            ),
        "gguf_text_metadata"
    );
    need(
        m.integer("inkling2_loop.loop.start") == loop_start
            && m.integer("inkling2_loop.loop.end") == loop_end
            && m.integer("inkling2_loop.loop.count") == loop_passes
            && m.integer("inkling2_loop.loop.gate_rank") == loop_gate_rank,
        "gguf_text_metadata"
    );
    if (m.has("inkling2_loop.loop.varying"))
        need(!m.boolean("inkling2_loop.loop.varying"), "gguf_text_metadata");
    if (m.has("tokenizer.ggml.eos_token_id"))
        need(
            m.integer("tokenizer.ggml.eos_token_id") == eos_token, "gguf_text_metadata"
        );
}

void bind_small_2d_or_1d(
    GgufWeights& w, const std::string& name, std::size_t rows, std::size_t cols
) {
    const auto& t = w.gguf().tensor(name);
    if (rows == 1 && t.rank == 1)
        w.vector(name, {cols});
    else
        w.table(name, rows, cols);
}

Vec load_small_2d_or_1d(const GgufWeights& w, const std::string& name) {
    if (w.gguf().tensor(name).rank == 1)
        return w.read(name);
    return w.decode(name);
}

struct ConvWeights {
    std::array<Vec, n_conv>
        tap;  // tap[k][c] = weight[c * n_conv + k] (t-3, t-2, t-1, t)
};

ConvWeights transpose_conv(const Vec& raw, std::size_t channels) {
    ConvWeights out;
    for (std::size_t k = 0; k < n_conv; ++k)
        out.tap[k].resize(channels);
    if (raw.size() < channels * n_conv)
        return out;
    for (std::size_t c = 0; c < channels; ++c)
        for (std::size_t k = 0; k < n_conv; ++k)
            out.tap[k][c] = raw[c * n_conv + k];
    return out;
}

void rms_norm_rows(
    const GgufWeights& weights,
    std::span<float> x,
    std::span<const float> weight,
    std::size_t rows,
    float eps
) {
    const std::size_t width = weight.size();
    if (rows < 8) {
        rms_norm(x, weight, eps);
        return;
    }
    weights.parallel(rows, [&](std::size_t r) {
        rms_norm(x.subspan(r * width, width), weight, eps);
    });
}

void rms_norm_rows(
    const GgufWeights& weights,
    std::span<float> x,
    std::size_t width,
    std::size_t rows,
    float eps
) {
    if (rows < 8) {
        rms_norm(x, width, eps);
        return;
    }
    weights.parallel(rows, [&](std::size_t r) {
        rms_norm(x.subspan(r * width, width), width, eps);
    });
}

// Per-row optional scaling followed by L2 norm clipping to `threshold`:
//   y = (x * scale) * (threshold / max(||x * scale||_2, threshold))
void clip_heads(
    const GgufWeights& weights,
    std::span<float> x,
    std::size_t rows,
    std::size_t heads,
    std::size_t dim,
    const Vec* scale,
    float threshold
) {
    const auto do_row = [&](std::size_t r) {
        for (std::size_t h = 0; h < heads; ++h) {
            float* ptr = x.data() + (r * heads + h) * dim;
            double sum_sq = 0.0;
            if (scale) {
                const float* s = scale->data() + h * dim;
                for (std::size_t d = 0; d < dim; ++d) {
                    const float v = ptr[d] * s[d];
                    ptr[d] = v;
                    sum_sq += double(v) * double(v);
                }
            } else {
                for (std::size_t d = 0; d < dim; ++d)
                    sum_sq += double(ptr[d]) * double(ptr[d]);
            }
            const float norm = std::sqrt(float(sum_sq));
            if (norm > threshold) {
                const float factor = threshold / norm;
                for (std::size_t d = 0; d < dim; ++d)
                    ptr[d] *= factor;
            }
        }
    };
    if (rows >= 8)
        weights.parallel(rows, do_row);
    else
        for (std::size_t r = 0; r < rows; ++r)
            do_row(r);
}

// Block attention residuals:
// Stack [blocks..., cur], apply unweighted RMSNorm(1e-6) to each state, compute
// softmax((S @ query) / sqrt(n_embd)) over the state dimension, and return the
// weighted sum of the normalized states for each query row.
// Output layout: n_queries vectors of [rows * n_embd].
std::vector<Vec> mix_states(
    const GgufWeights& weights,
    const std::vector<const Vec*>& blocks,
    const Vec& cur,
    const Vec& query,
    std::size_t n_queries,
    std::size_t rows
) {
    const std::size_t n_states = blocks.size() + 1;
    std::vector<Vec> outputs(n_queries, Vec(rows * n_embd, 0.0f));
    const float inv_sqrt_d = 1.0f / std::sqrt(float(n_embd));

    const auto do_row = [&](std::size_t r) {
        thread_local Vec norm_states;
        thread_local Vec scores_buf;
        norm_states.resize(n_states * n_embd);
        scores_buf.resize(n_states);

        for (std::size_t s = 0; s < n_states; ++s) {
            const float* src =
                (s < blocks.size() ? blocks[s]->data() : cur.data()) + r * n_embd;
            float* dst = norm_states.data() + s * n_embd;
            double sum_sq = 0.0;
            for (std::size_t d = 0; d < n_embd; ++d)
                sum_sq += double(src[d]) * double(src[d]);
            const float inv =
                1.0f / std::sqrt(float(sum_sq / double(n_embd)) + rms_eps);
            for (std::size_t d = 0; d < n_embd; ++d)
                dst[d] = src[d] * inv;
        }
        for (std::size_t q = 0; q < n_queries; ++q) {
            const float* qv = query.data() + q * n_embd;
            float max_score = -INFINITY;
            for (std::size_t s = 0; s < n_states; ++s) {
                const float* sv = norm_states.data() + s * n_embd;
                float dot = 0.0f;
                for (std::size_t d = 0; d < n_embd; ++d)
                    dot += sv[d] * qv[d];
                scores_buf[s] = dot * inv_sqrt_d;
                max_score = std::max(max_score, scores_buf[s]);
            }
            double denom = 0.0;
            for (std::size_t s = 0; s < n_states; ++s) {
                scores_buf[s] = std::exp(scores_buf[s] - max_score);
                denom += double(scores_buf[s]);
            }
            const float inv_denom = float(1.0 / denom);
            float* out = outputs[q].data() + r * n_embd;
            {
                const float w0 = scores_buf[0] * inv_denom;
                const float* sv0 = norm_states.data();
                for (std::size_t d = 0; d < n_embd; ++d)
                    out[d] = w0 * sv0[d];
            }
            for (std::size_t s = 1; s < n_states; ++s) {
                const float w = scores_buf[s] * inv_denom;
                const float* sv = norm_states.data() + s * n_embd;
                for (std::size_t d = 0; d < n_embd; ++d)
                    out[d] += w * sv[d];
            }
        }
    };

    if (rows >= 8)
        weights.parallel(rows, do_row);
    else
        for (std::size_t r = 0; r < rows; ++r)
            do_row(r);
    return outputs;
}

// Causal short convolution with residual and optional input-dependent per-head taps.
// `conv_state` holds [n_conv_channels, n_conv_hist] floats (oldest..newest).
// `channel_offset` selects the slice [channel_offset .. channel_offset + channels).
// `weight.tap[k]` holds [channels] floats for lag k=0..3 (oldest..newest: t-3..t).
// `dynamic` (if non-null) holds [rows, dyn_heads, n_conv] floats with lag 0=t .. 3=t-3.
Vec convolve(
    const GgufWeights& weights,
    const Vec& cur,
    std::size_t rows,
    std::size_t channels,
    const ConvWeights& weight,
    const Vec* dynamic,
    std::size_t dyn_heads,
    std::span<float> conv_state,
    std::size_t channel_offset
) {
    Vec out(rows * channels);
    const float scale = 1.0f / std::sqrt(float((dynamic ? 2 : 1) * n_conv + 1));
    const float* w0 = weight.tap[0].data();
    const float* w1 = weight.tap[1].data();
    const float* w2 = weight.tap[2].data();
    const float* w3 = weight.tap[3].data();

    // Fast path for single-token decode: no temporary history buffer, no thread wakeup.
    if (rows == 1) {
        const float* x = cur.data();
        float* dst = out.data();
        float* state_base = conv_state.data() + channel_offset * n_conv_hist;
        if (!dynamic) {
            for (std::size_t c = 0; c < channels; ++c) {
                float* hist = state_base + c * n_conv_hist;
                const float h0 = hist[0], h1 = hist[1], h2 = hist[2];
                const float x_cur = x[c];
                const float acc = h0 * w0[c] + h1 * w1[c] + h2 * w2[c] + x_cur * w3[c];
                dst[c] = (x_cur + acc) * scale;
                hist[0] = h1;
                hist[1] = h2;
                hist[2] = x_cur;
            }
        } else {
            const std::size_t head_width = channels / dyn_heads;
            for (std::size_t dh = 0; dh < dyn_heads; ++dh) {
                const float* taps = dynamic->data() + dh * n_conv;
                const float t0 = taps[0], t1 = taps[1], t2 = taps[2], t3 = taps[3];
                const std::size_t c0 = dh * head_width;
                const std::size_t c1 = c0 + head_width;
                for (std::size_t c = c0; c < c1; ++c) {
                    float* hist = state_base + c * n_conv_hist;
                    const float h0 = hist[0], h1 = hist[1], h2 = hist[2];
                    const float x_cur = x[c];
                    const float acc = h0 * (w0[c] + t3) + h1 * (w1[c] + t2)
                                      + h2 * (w2[c] + t1) + x_cur * (w3[c] + t0);
                    dst[c] = (x_cur + acc) * scale;
                    hist[0] = h1;
                    hist[1] = h2;
                    hist[2] = x_cur;
                }
            }
        }
        return out;
    }

    // Multi-row path: unpack 3 history rows so every row reads contiguous memory.
    std::array<Vec, n_conv_hist> hist_rows;
    for (std::size_t k = 0; k < n_conv_hist; ++k)
        hist_rows[k].resize(channels);
    float* state_base = conv_state.data() + channel_offset * n_conv_hist;
    for (std::size_t c = 0; c < channels; ++c) {
        const float* hist = state_base + c * n_conv_hist;
        hist_rows[0][c] = hist[0];
        hist_rows[1][c] = hist[1];
        hist_rows[2][c] = hist[2];
    }

    const std::size_t head_width = dyn_heads ? channels / dyn_heads : 0;
    const auto do_row = [&](std::size_t r) {
        const float* x0 =
            r >= 3 ? cur.data() + (r - 3) * channels : hist_rows[r].data();
        const float* x1 =
            r >= 2 ? cur.data() + (r - 2) * channels : hist_rows[r + 1].data();
        const float* x2 =
            r >= 1 ? cur.data() + (r - 1) * channels : hist_rows[r + 2].data();
        const float* x3 = cur.data() + r * channels;
        float* dst = out.data() + r * channels;
        if (!dynamic) {
            for (std::size_t c = 0; c < channels; ++c) {
                const float acc =
                    x0[c] * w0[c] + x1[c] * w1[c] + x2[c] * w2[c] + x3[c] * w3[c];
                dst[c] = (x3[c] + acc) * scale;
            }
        } else {
            for (std::size_t dh = 0; dh < dyn_heads; ++dh) {
                const float* taps = dynamic->data() + (r * dyn_heads + dh) * n_conv;
                const float t0 = taps[0], t1 = taps[1], t2 = taps[2], t3 = taps[3];
                const std::size_t c0 = dh * head_width;
                const std::size_t c1 = c0 + head_width;
                for (std::size_t c = c0; c < c1; ++c) {
                    const float acc = x0[c] * (w0[c] + t3) + x1[c] * (w1[c] + t2)
                                      + x2[c] * (w2[c] + t1) + x3[c] * (w3[c] + t0);
                    dst[c] = (x3[c] + acc) * scale;
                }
            }
        }
    };

    if (rows >= 8)
        weights.parallel(rows, do_row);
    else
        for (std::size_t r = 0; r < rows; ++r)
            do_row(r);

    // Commit the trailing 3 rows back into conv_state.
    const float* n0 =
        rows >= 3 ? cur.data() + (rows - 3) * channels : hist_rows[rows].data();
    const float* n1 =
        rows >= 2 ? cur.data() + (rows - 2) * channels : hist_rows[rows + 1].data();
    const float* n2 = cur.data() + (rows - 1) * channels;
    for (std::size_t c = 0; c < channels; ++c) {
        float* hist = state_base + c * n_conv_hist;
        hist[0] = n0[c];
        hist[1] = n1[c];
        hist[2] = n2[c];
    }
    return out;
}

struct PhysLayer {
    bool is_swa = false;
    Vec attn_norm;        // SWA only
    Vec attn_q_inp_norm;  // Full only
    Vec attn_k_inp_norm;  // Full only
    Vec attn_v_inp_norm;  // Full only

    Vec attn_q_clip;    // [n_heads, head_dim]
    Vec attn_rel_bias;  // [n_rel_extent, n_rel]
    Vec attn_rel_clip;  // [n_heads, n_rel]

    ConvWeights attn_k_conv;     // 4 x [n_embd_k_gqa]
    ConvWeights attn_v_conv;     // 4 x [n_embd_k_gqa]
    ConvWeights attn_post_conv;  // 4 x [n_embd]
    ConvWeights ffn_post_conv;   // 4 x [n_embd]

    bool has_attn_res = false;
    Vec attn_res_query;  // [1 or 3, n_embd]
    Vec ffn_res_query;   // [n_embd]
    Vec ffn_norm;        // [n_embd]
    bool has_exp_bias = false;
    Vec ffn_exp_probs_b;  // [n_experts]

    // Tensor names for device/Strata projections
    std::string wq, wk, wv, wo, wgate, wrel, wsink;
    std::string wk_conv_proj, wv_conv_proj;
    std::string wffn_router, wffn_gate_up, wffn_down;

    // Pre-resolved handles & metadata for zero-lookup hybrid CPU MoE execution.
    GgufWeights::HostMatrixHandle gu_host;
    GgufWeights::HostMatrixHandle dn_host;
    bool host_moe_supported = false;
    bool fuse_dn_quant = false;
    std::size_t gu_in_bytes = 0;
    std::size_t dn_in_bytes = 0;
    std::size_t dn_chunk_bytes = 0;
};

struct LoopLayer {
    Vec msg_query;  // [loop_ctrl_count=4, n_embd]
    std::array<std::string, loop_ctrl_count> ctrl_down;
    std::array<std::string, loop_ctrl_count> ctrl_gain;
    std::array<std::string, loop_ctrl_count> ctrl_forget;
};

class Inkling2LoopModel final : public Model {
public:
    Inkling2LoopModel(
        const GgufWeights& weights,
        DenseCompute& compute,
        std::size_t context,
        std::uint32_t /*initial_variant_id*/ = 0
    )
        : weights_(weights), compute_(compute), context_(context) {
        tok_norm_ = weights_.read("token_embd_norm.weight");
        out_norm_ = weights_.read("output_norm.weight");
        out_res_query_ = weights_.read("output_res_query.weight");

        layers_.resize(n_phys);
        for (std::size_t i = 0; i < n_phys; ++i) {
            auto& l = layers_[i];
            l.is_swa = is_swa_phys(i);
            l.wq = blk(i, "attn_q.weight");
            l.wk = blk(i, "attn_k.weight");
            l.wv = blk(i, "attn_v.weight");
            l.wo = blk(i, "attn_output.weight");
            l.wgate = blk(i, "attn_gate.weight");
            l.wrel = blk(i, "attn_rel.weight");
            l.wsink = blk(i, "attn_sink_proj.weight");
            l.wffn_router = blk(i, "ffn_gate_inp.weight");
            l.wffn_gate_up = blk(i, "ffn_gate_up_exps.weight");
            l.wffn_down = blk(i, "ffn_down_exps.weight");

            if (l.is_swa) {
                l.attn_norm = weights_.read(blk(i, "attn_norm.weight"));
            } else {
                l.attn_q_inp_norm = weights_.read(blk(i, "attn_q_inp_norm.weight"));
                l.attn_k_inp_norm = weights_.read(blk(i, "attn_k_inp_norm.weight"));
                l.attn_v_inp_norm = weights_.read(blk(i, "attn_v_inp_norm.weight"));
                l.wk_conv_proj = blk(i, "attn_k_conv_proj.weight");
                l.wv_conv_proj = blk(i, "attn_v_conv_proj.weight");
            }

            l.attn_q_clip = weights_.decode(blk(i, "attn_q_clip.weight"));
            l.attn_rel_bias = weights_.decode(blk(i, "attn_rel_bias.weight"));
            l.attn_rel_clip = weights_.decode(blk(i, "attn_rel_clip.weight"));
            l.attn_k_conv = transpose_conv(
                weights_.decode(blk(i, "attn_k_conv.weight")), n_embd_k_gqa
            );
            l.attn_v_conv = transpose_conv(
                weights_.decode(blk(i, "attn_v_conv.weight")), n_embd_k_gqa
            );
            l.attn_post_conv = transpose_conv(
                weights_.decode(blk(i, "attn_post_conv.weight")), n_embd
            );
            l.ffn_post_conv =
                transpose_conv(weights_.decode(blk(i, "ffn_post_conv.weight")), n_embd);

            if (i > 0) {
                l.has_attn_res = true;
                l.attn_res_query =
                    load_small_2d_or_1d(weights_, blk(i, "attn_res_query.weight"));
            }
            l.ffn_res_query = weights_.read(blk(i, "ffn_res_query.weight"));
            l.ffn_norm = weights_.read(blk(i, "ffn_norm.weight"));

            const auto bias_name = blk(i, "exp_probs_b.bias");
            l.has_exp_bias = has_tensor(weights_.gguf(), bias_name);
            if (l.has_exp_bias)
                l.ffn_exp_probs_b = weights_.read(bias_name);
        }

        loop_layers_.resize(loop_core_len);
        for (std::size_t ip = loop_start; ip < loop_end; ++ip) {
            auto& ll = loop_layers_[ip - loop_start];
            ll.msg_query = weights_.decode(blk(ip, "loop_msg_query.weight"));
            for (std::size_t c = 0; c < loop_ctrl_count; ++c) {
                const std::string prefix =
                    std::string("loop_") + ctrl_names[c] + "_ctrl_";
                ll.ctrl_down[c] = blk(ip, (prefix + "down.weight").c_str());
                ll.ctrl_gain[c] = blk(ip, (prefix + "gain.weight").c_str());
                ll.ctrl_forget[c] = blk(ip, (prefix + "forget.weight").c_str());
            }
        }

        init_state();
        refresh_host_moe_handles();
        load_optional_mtp();
    }

    ~Inkling2LoopModel() override {
        clear_gpu_executor();
    }

    static constexpr std::size_t kHostDecodeGuUnitCols = 64;

    void refresh_host_moe_handles() {
        constexpr std::size_t kGuUnitCols = kHostDecodeGuUnitCols;
        for (auto& l : layers_) {
            l.gu_host = weights_.resolve_host_matrix(l.wffn_gate_up, 2 * n_ff_exp);
            l.dn_host = weights_.resolve_host_matrix(l.wffn_down, n_embd);
            l.host_moe_supported = l.gu_host.entry && l.dn_host.entry
                                   && CpuMatvec::supported(l.gu_host.type, n_embd)
                                   && CpuMatvec::supported(l.dn_host.type, n_ff_exp);
            if (l.host_moe_supported) {
                l.gu_in_bytes = CpuMatvec::input_row_bytes(l.gu_host.type, n_embd);
                l.dn_in_bytes = CpuMatvec::input_row_bytes(l.dn_host.type, n_ff_exp);
                const std::size_t dn_blck = CpuMatvec::input_block_size(l.dn_host.type);
                l.fuse_dn_quant =
                    (dn_blck > 0 && (kGuUnitCols % dn_blck == 0)
                     && (n_ff_exp % kGuUnitCols == 0));
                l.dn_chunk_bytes =
                    l.fuse_dn_quant
                        ? CpuMatvec::input_row_bytes(l.dn_host.type, kGuUnitCols)
                        : 0;
            } else {
                l.gu_in_bytes = 0;
                l.dn_in_bytes = 0;
                l.fuse_dn_quant = false;
                l.dn_chunk_bytes = 0;
            }
        }
    }

    std::size_t vocabulary() const override {
        return n_vocab_unpadded;
    }

    bool eos(unsigned token) const override {
        return token == eos_token;
    }

    std::size_t device_state_bytes() const override {
        return inkling2_loop_device_state_bytes(context_, true);
    }

    std::size_t hybrid_device_state_bytes() const override {
        return inkling2_loop_device_state_bytes(context_, false);
    }

    Bytes device_weight_bytes() const override {
        const auto& gguf = weights_.gguf();
        auto tbytes = [&](const std::string& name) -> Bytes {
            return gguf.tensor(name).bytes;
        };
        const auto& out_t = gguf.tensor("output.weight");
        const Bytes out_row = out_t.bytes / n_vocab_padded;
        Bytes total = Bytes(n_vocab_unpadded) * out_row;
        for (const auto& l : layers_) {
            total += tbytes(l.wq) + tbytes(l.wk) + tbytes(l.wv) + tbytes(l.wo)
                     + tbytes(l.wgate) + tbytes(l.wrel) + tbytes(l.wsink)
                     + tbytes(l.wffn_router) + tbytes(l.wffn_gate_up)
                     + tbytes(l.wffn_down);
            if (!l.is_swa)
                total += tbytes(l.wk_conv_proj) + tbytes(l.wv_conv_proj);
        }
        for (const auto& ll : loop_layers_) {
            for (std::size_t c = 0; c < loop_ctrl_count; ++c) {
                total += tbytes(ll.ctrl_down[c]) + tbytes(ll.ctrl_gain[c])
                         + tbytes(ll.ctrl_forget[c]);
            }
        }
        // Leave modest alignment/chunking slack without locking away unused VRAM
        // (token_embd.weight stays on CPU and is excluded).
        return total + Bytes(16) * 1024 * 1024;
    }

    void reset() override {
        if (slots_.size() != n_slots) {
            init_state();
        } else {
            for (auto& slot : slots_) {
                if (!slot.attention.keys.empty())
                    std::fill(
                        slot.attention.keys.begin(),
                        slot.attention.keys.end(),
                        std::uint16_t(0)
                    );
                if (!slot.attention.values.empty())
                    std::fill(
                        slot.attention.values.begin(),
                        slot.attention.values.end(),
                        std::uint16_t(0)
                    );
                std::fill(slot.conv.begin(), slot.conv.end(), 0.0f);
            }
        }
        if (gpu_) {
            gpu_->reset();
        } else if (gpu_fallback_recoverable_) {
            // A prior request fell back to Strata due to transient/large-context
            // VRAM pressure after GPU execution had already worked on this device.
            // Retire Strata's AoS slices so the next request cleanly recovers the
            // GPU-resident executor instead of staying permanently degraded.
            weights_.reset_placement(&compute_);
            gpu_tried_ = false;
            gpu_fallback_recoverable_ = false;
        }
        gpu_valid_tokens_ = 0;
        host_state_stale_ = false;
        gpu_needs_upload_ = false;
    }

    ModelState take_state() override {
        ensure_all_host_kv(context_);
        if (host_state_stale_ && gpu_) {
            gpu_->sync_to_host(slots_, gpu_valid_tokens_, weights_.cancel());
            host_state_stale_ = false;
        }
        ModelState out;
        out.layers.reserve(n_slots);
        for (auto& slot : slots_)
            out.layers.emplace_back(std::move(slot));
        slots_.clear();
        return out;
    }

    ModelState snapshot_state(std::size_t tokens, std::size_t context) override {
        const std::size_t need_rows = std::min(
            context_,
            std::max(tokens, host_state_stale_ ? gpu_valid_tokens_ : std::size_t(0))
        );
        ensure_all_host_kv(need_rows);
        if (host_state_stale_ && gpu_) {
            gpu_->sync_to_host(slots_, gpu_valid_tokens_, weights_.cancel());
            host_state_stale_ = false;
        }
        ModelState compacted;
        compacted.layers.reserve(n_slots);
        for (const auto& s : slots_) {
            InklingLayerState copy;
            copy.sliding_window = s.sliding_window;
            copy.conv = s.conv;
            if (s.sliding_window || tokens >= context) {
                copy.attention.keys = s.attention.keys;
                copy.attention.values = s.attention.values;
            } else {
                const std::size_t keep = tokens * n_embd_k_gqa;
                copy.attention.keys.assign(
                    s.attention.keys.begin(),
                    s.attention.keys.begin() + std::ptrdiff_t(keep)
                );
                copy.attention.values.assign(
                    s.attention.values.begin(),
                    s.attention.values.begin() + std::ptrdiff_t(keep)
                );
            }
            compacted.layers.emplace_back(std::move(copy));
        }
        return compacted;
    }

    void restore_state(ModelState state) override {
        need(state.layers.size() == n_slots, "gguf_text_state_layers");
        slots_.clear();
        slots_.reserve(n_slots);
        for (std::size_t s = 0; s < n_slots; ++s) {
            auto& entry = std::get<InklingLayerState>(state.layers[s]);
            const auto cap = slot_kv_capacity(s, context_);
            need(
                entry.sliding_window == is_swa_phys(slot_phys(s))
                    && entry.attention.keys.size() == cap * n_embd_k_gqa
                    && entry.attention.values.size() == cap * n_embd_k_gqa
                    && entry.conv.size() == n_conv_hist * n_conv_channels,
                "gguf_text_state_shape"
            );
            slots_.push_back(std::move(entry));
        }
        host_state_stale_ = false;
        gpu_needs_upload_ = true;
    }

    bool restore_compact_state_direct(
        const ModelState& compact, std::size_t positions
    ) override {
        if (compact.layers.size() != n_slots || positions > context_)
            return false;
        if (slots_.size() != n_slots)
            init_state();
        for (std::size_t s = 0; s < n_slots; ++s) {
            const auto* src = std::get_if<InklingLayerState>(&compact.layers[s]);
            if (!src)
                return false;
            const bool is_swa = is_swa_phys(slot_phys(s));
            const std::size_t expected_vals =
                (is_swa ? slot_kv_capacity(s, context_) : positions) * n_embd_k_gqa;
            if (src->sliding_window != is_swa
                || src->attention.keys.size() != expected_vals
                || src->attention.values.size() != expected_vals
                || src->conv.size() != n_conv_hist * n_conv_channels)
                return false;
        }
        for (std::size_t s = 0; s < n_slots; ++s) {
            const auto& src = std::get<InklingLayerState>(compact.layers[s]);
            auto& dst = slots_[s];
            dst.sliding_window = src.sliding_window;
            dst.attention.keys.assign(
                src.attention.keys.begin(), src.attention.keys.end()
            );
            dst.attention.values.assign(
                src.attention.values.begin(), src.attention.values.end()
            );
            std::copy(src.conv.begin(), src.conv.end(), dst.conv.begin());
        }
        host_state_stale_ = false;
        gpu_needs_upload_ = true;
        return true;
    }

    void save_gpu_boundary(
        unsigned slot_idx, std::size_t tokens, std::uint64_t /*cache_tag_id*/
    ) override {
        if (!gpu_ || gpu_needs_upload_ || gpu_valid_tokens_ != tokens || !tokens)
            return;
        gpu_->save_boundary(slot_idx, tokens, weights_.cancel());
    }

    bool try_rewind_gpu_boundary(
        unsigned slot_idx, std::size_t boundary_tokens, std::uint64_t /*cache_tag_id*/
    ) override {
        if (!gpu_ || gpu_needs_upload_ || !boundary_tokens
            || gpu_valid_tokens_ < boundary_tokens)
            return false;
        if (!gpu_->restore_boundary(slot_idx, boundary_tokens, weights_.cancel()))
            return false;
        gpu_valid_tokens_ = boundary_tokens;
        host_state_stale_ = true;
        gpu_needs_upload_ = false;
        return true;
    }

    bool has_gpu_executor() const override {
        return bool(gpu_);
    }

    void release_device_executors() override {
        clear_gpu_executor();
    }

    std::optional<unsigned> forward_argmax(
        std::span<const unsigned> tokens,
        std::size_t position,
        const Progress& progress,
        std::span<const ImageSpan> images
    ) override {
        return forward_select_gpu(tokens, position, progress, images, nullptr);
    }

    std::optional<unsigned> forward_sample(
        std::span<const unsigned> tokens,
        std::size_t position,
        float temperature,
        std::uint64_t rng_seed,
        const Progress& progress,
        float top_p = 1.0f,
        std::size_t top_k = 0
    ) override {
        if (!(temperature > 0.0f) || !std::isfinite(temperature) || top_p < 1.0f
            || top_k > 0)
            return std::nullopt;
        InklingGpuSampleParams sp{1.0f / temperature, rng_seed, true};
        return forward_select_gpu(tokens, position, progress, {}, &sp);
    }

    bool begin_forward_async(
        unsigned token,
        std::size_t position,
        bool stochastic,
        float temperature,
        std::uint64_t rng_seed
    ) override {
        if (!gpu_ || gpu_->is_hybrid() || position + 1 > context_ || gpu_needs_upload_
            || gpu_valid_tokens_ != position)
            return false;
        InklingGpuSampleParams sp{};
        const InklingGpuSampleParams* sp_ptr = nullptr;
        if (stochastic) {
            if (!(temperature > 0.0f) || !std::isfinite(temperature))
                return false;
            sp = {1.0f / temperature, rng_seed, true};
            sp_ptr = &sp;
        }
        const auto emb = embed_single_row(token);
        if (!gpu_->begin_decode_async(emb, position, weights_.cancel(), sp_ptr))
            return false;
        async_position_ = position;
        return true;
    }

    unsigned finish_forward_async(const Progress& progress) override {
        const unsigned chosen = gpu_->finish_decode_async(progress);
        gpu_succeeded_once_ = true;
        gpu_valid_tokens_ = async_position_ + 1;
        host_state_stale_ = true;
        return chosen;
    }

    void abort_forward_async() noexcept override {
        if (gpu_)
            gpu_->abort_decode_async();
    }

    bool supports_verify_greedy() const noexcept override {
        return gpu_ && !gpu_->is_hybrid();
    }

    bool supports_mtp() const noexcept override {
        return gpu_ && gpu_->supports_mtp();
    }

    std::size_t mtp_draft_limit() const noexcept override {
        return gpu_ ? gpu_->max_mtp_draft_tokens() : 0u;
    }

    bool supports_mtp_host_verify() const noexcept override {
        return gpu_ && gpu_->supports_mtp();
    }

    Qwen4MtpStats mtp_stats() const noexcept override {
        if (!gpu_)
            return {};
        const auto s = gpu_->mtp_stats();
        return {
            static_cast<std::size_t>(s.rounds),
            static_cast<std::size_t>(s.drafted_tokens),
            static_cast<std::size_t>(s.accepted_tokens)
        };
    }

    std::optional<Qwen4MtpStepResult> forward_mtp(
        unsigned input_token,
        std::size_t position,
        std::size_t n_max,
        float temperature,
        std::uint64_t rng_seed,
        float top_p = 1.0f,
        std::size_t top_k = 0
    ) override {
        return run_mtp_step(
            input_token, position, n_max, temperature, rng_seed, top_p, top_k, nullptr
        );
    }

    std::optional<Qwen4MtpStepResult> forward_mtp_host_verified(
        unsigned input_token,
        std::size_t position,
        std::size_t n_max,
        float temperature,
        std::uint64_t rng_seed,
        const Engine::MtpHostVerifyFn& host_verify
    ) override {
        const InklingMtpHostVerifyFn adapter =
            [&host_verify](
                std::span<const unsigned> draft_tokens,
                std::span<const float> draft_q_picked,
                std::span<float> target_logits,
                const std::function<std::span<const float>(std::size_t)>&
                    fetch_draft_probs_row
            ) -> InklingMtpHostVerifyOutcome {
            const auto res = host_verify(
                draft_tokens, draft_q_picked, target_logits, fetch_draft_probs_row
            );
            return {res.accepted, res.next_token};
        };
        return run_mtp_step(
            input_token, position, n_max, temperature, rng_seed, 1.0f, 0u, &adapter
        );
    }

    std::optional<VerifyGreedyResult> forward_verify_greedy(
        std::span<const unsigned> tokens, std::size_t position
    ) override {
        const std::size_t rows = tokens.size();
        if (!gpu_ || gpu_->is_hybrid() || rows < 2 || rows > 8
            || position + rows > context_)
            return std::nullopt;
        if (position == 0) {
            gpu_->reset();
            gpu_valid_tokens_ = 0;
            gpu_needs_upload_ = false;
        } else if (gpu_needs_upload_ || gpu_valid_tokens_ != position) {
            ensure_all_host_kv(position);
            gpu_->sync_from_host(slots_, position, weights_.cancel());
            gpu_valid_tokens_ = position;
            gpu_needs_upload_ = false;
        }
        Vec embs = embed_rows(tokens, position, {});
        InklingGpuVerifyResult gpu_out{};
        if (!gpu_->verify_greedy(embs, position, tokens, gpu_out, weights_.cancel()))
            return std::nullopt;
        gpu_succeeded_once_ = true;
        gpu_valid_tokens_ = position + gpu_out.accepted_drafts + 1;
        host_state_stale_ = true;
        return VerifyGreedyResult{gpu_out.accepted_drafts, gpu_out.next_token};
    }

    std::optional<std::vector<std::vector<float>>> evaluate_decisions(
        std::span<const unsigned> shared_prefix,
        std::span<const std::span<const unsigned>> suffixes,
        std::span<const std::span<const std::uint32_t>> readout_ids
    ) override {
        if (suffixes.empty() || suffixes.size() != readout_ids.size())
            return std::nullopt;
        if (!gpu_tried_) {
            gpu_tried_ = true;
            gpu_ = try_create_gpu_executor();
        }
        if (!gpu_)
            return std::nullopt;
        weights_.check_unchanged();
        Vec prefix_emb;
        if (!shared_prefix.empty())
            prefix_emb = embed_rows(shared_prefix, 0, {});
        std::vector<Vec> suf_embs;
        suf_embs.reserve(suffixes.size());
        std::vector<InklingGpuDecisionSuffix> gpu_sufs;
        gpu_sufs.reserve(suffixes.size());
        for (std::size_t i = 0; i < suffixes.size(); ++i) {
            suf_embs.push_back(embed_rows(suffixes[i], shared_prefix.size(), {}));
            gpu_sufs.push_back({suf_embs.back(), suffixes[i].size(), readout_ids[i]});
        }
        std::vector<std::vector<float>> out;
        if (!gpu_->evaluate_decisions(
                shared_prefix,
                prefix_emb,
                shared_prefix.size(),
                gpu_sufs,
                out,
                weights_.cancel()
            ))
            return std::nullopt;
        return out;
    }

    std::optional<unsigned> forward_select_gpu(
        std::span<const unsigned> tokens,
        std::size_t position,
        const Progress& progress,
        std::span<const ImageSpan> images,
        const InklingGpuSampleParams* sample_params
    ) {
        const std::size_t rows = tokens.size();
        need(rows > 0 && position + rows <= context_, "gguf_text_forward_range");
        if (!gpu_tried_) {
            gpu_tried_ = true;
            gpu_ = try_create_gpu_executor();
        }
        if (!gpu_)
            return std::nullopt;
        std::span<const float> cur_span;
        Vec cur_storage;
        if (rows == 1 && images.empty()) {
            cur_span = embed_single_row(tokens[0]);
        } else {
            cur_storage = embed_rows(tokens, position, images);
            cur_span = cur_storage;
        }
        if (rows > 1)
            weights_.check_unchanged();
        if (position == 0) {
            gpu_->reset();
            gpu_valid_tokens_ = 0;
            gpu_needs_upload_ = false;
        } else if (gpu_needs_upload_ || gpu_valid_tokens_ != position) {
            ensure_all_host_kv(position);
            gpu_->sync_from_host(slots_, position, weights_.cancel());
            gpu_valid_tokens_ = position;
            gpu_needs_upload_ = false;
        }
        Vec unused_logits;
        unsigned chosen = 0;
        if (gpu_->forward(
                cur_span,
                rows,
                position,
                false,
                unused_logits,
                progress,
                weights_.cancel(),
                &chosen,
                sample_params
            )) {
            if (rows > 1)
                weights_.check_unchanged();
            gpu_succeeded_once_ = true;
            gpu_valid_tokens_ = position + rows;
            host_state_stale_ = true;
            return chosen;
        }
        fall_back_to_strata();
        return std::nullopt;
    }

    Vec forward(
        std::span<const unsigned> tokens,
        std::size_t position,
        bool logits,
        const Progress& progress,
        std::span<const ImageSpan> images
    ) override {
        const std::size_t rows = tokens.size();
        need(rows > 0 && position + rows <= context_, "gguf_text_forward_range");

        // 1. Token embeddings (+ token_embd_norm) with optional raw image embeddings
        //    (image embeddings explicitly skip token_embd_norm, per inkling2.cpp).
        Vec cur = embed_rows(tokens, position, images);

        // Fast path: 100% GPU-resident 48-slot forward pass (+ decode CUDA Graph)
        // when the single state GPU holds all packed weights and FP16 KV state.
        if (!gpu_tried_) {
            gpu_tried_ = true;
            gpu_ = try_create_gpu_executor();
        }
        if (gpu_) {
            if (rows > 1)
                weights_.check_unchanged();
            if (position == 0) {
                gpu_->reset();
                gpu_valid_tokens_ = 0;
                gpu_needs_upload_ = false;
            } else if (gpu_needs_upload_ || gpu_valid_tokens_ != position) {
                ensure_all_host_kv(position);
                gpu_->sync_from_host(slots_, position, weights_.cancel());
                gpu_valid_tokens_ = position;
                gpu_needs_upload_ = false;
            }
            Vec gpu_logits;
            if (gpu_->forward(
                    cur, rows, position, logits, gpu_logits, progress, weights_.cancel()
                )) {
                if (rows > 1)
                    weights_.check_unchanged();
                gpu_succeeded_once_ = true;
                gpu_valid_tokens_ = position + rows;
                host_state_stale_ = true;
                return gpu_logits;
            }
            // Device could not grow state; sync back to host, release stranded
            // SoA weights from the shared bank, and fall back cleanly to Strata.
            fall_back_to_strata();
        }

        // Precompute full-attention log-scale tau(pos) for this chunk.
        Vec tau(rows);
        for (std::size_t r = 0; r < rows; ++r) {
            const float pos1 = float(position + r + 1);
            tau[r] =
                1.0f
                + log_scale_alpha * std::log(std::max(1.0f, pos1 / log_scale_floor));
        }

        // Block residual stream history.
        std::vector<Vec> block_storage;
        block_storage.reserve(16);
        auto block_ptrs = [](const std::vector<Vec>& storage) {
            std::vector<const Vec*> ptrs;
            ptrs.reserve(storage.size());
            for (const auto& b : storage)
                ptrs.push_back(&b);
            return ptrs;
        };

        std::size_t visit = 0;

        // 2. Prelude: physical layers 0..5 (slots 0..5)
        for (std::size_t ip = 0; ip < loop_start; ++ip) {
            cur = run_layer(
                ip, ip, cur, block_storage, nullptr, nullptr, position, rows, tau
            );
            if (progress)
                progress("layer", ++visit);
        }

        // 3. Looped core: passes 0, 1, 2 over physical layers 6..17
        const Vec prelude = cur;
        const std::vector<Vec> prelude_blocks = block_storage;
        for (std::size_t pass = 0; pass < loop_passes; ++pass) {
            std::vector<Vec> bank;
            Vec bank_out;
            if (pass > 0) {
                bank.assign(
                    block_storage.begin() + std::ptrdiff_t(prelude_blocks.size() + 1),
                    block_storage.end()
                );
                bank_out = std::move(cur);
                cur = prelude;
                block_storage = prelude_blocks;
            }
            const auto bank_refs = block_ptrs(bank);
            for (std::size_t ip = loop_start; ip < loop_end; ++ip) {
                const std::size_t slot =
                    pass == 0 ? ip
                              : n_phys + (pass - 1) * loop_core_len + (ip - loop_start);
                if (pass == 0) {
                    cur = run_layer(
                        slot,
                        ip,
                        cur,
                        block_storage,
                        nullptr,
                        nullptr,
                        position,
                        rows,
                        tau
                    );
                } else {
                    const auto& loop = loop_layers_[ip - loop_start];
                    auto messages = mix_states(
                        weights_,
                        bank_refs,
                        bank_out,
                        loop.msg_query,
                        loop_ctrl_count,
                        rows
                    );
                    cur = run_layer(
                        slot,
                        ip,
                        cur,
                        block_storage,
                        &messages,
                        &loop,
                        position,
                        rows,
                        tau
                    );
                }
                if (progress)
                    progress("layer", ++visit);
            }
        }

        // 4. Coda: physical layers 18..23 (slots 18..23)
        for (std::size_t ip = loop_end; ip < n_phys; ++ip) {
            cur = run_layer(
                ip, ip, cur, block_storage, nullptr, nullptr, position, rows, tau
            );
            if (progress)
                progress("layer", ++visit);
        }

        if (!logits)
            return {};

        // 5. Final output head (last row only):
        //    mix(blocks, cur, output_res_query) -> output_norm -> output.weight
        //    -> softcap 30*tanh(x/30) -> slice [0..n_vocab_unpadded)
        std::vector<Vec> last_blocks;
        last_blocks.reserve(block_storage.size());
        for (const auto& b : block_storage)
            last_blocks.emplace_back(
                b.begin() + std::ptrdiff_t((rows - 1) * n_embd), b.end()
            );
        Vec last_cur(cur.begin() + std::ptrdiff_t((rows - 1) * n_embd), cur.end());
        auto mixed_out = mix_states(
            weights_, block_ptrs(last_blocks), last_cur, out_res_query_, 1, 1
        );
        Vec hidden = std::move(mixed_out[0]);
        rms_norm(hidden, out_norm_, rms_eps);
        Vec raw_logits = weights_.project(compute_, "output.weight", hidden);
        need(raw_logits.size() == n_vocab_padded, "gguf_text_logits_shape");
        Vec result(n_vocab_unpadded);
        const float inv_cap = 1.0f / final_logit_softcap;
        for (std::size_t i = 0; i < n_vocab_unpadded; ++i)
            result[i] = final_logit_softcap * std::tanh(raw_logits[i] * inv_cap);
        return result;
    }

private:
    std::span<const float> embed_single_row(unsigned tok) {
        need(tok < n_vocab_unpadded, "gguf_text_token_range");
        if (embed_cache_.empty())
            embed_cache_.resize(kEmbedCacheSlots);
        auto& entry = embed_cache_[tok & (kEmbedCacheSlots - 1u)];
        if (entry.token != tok) {
            if (decode_emb_buf_.size() != n_embd)
                decode_emb_buf_.resize(n_embd);
            auto row_span = std::span(decode_emb_buf_);
            weights_.rows("token_embd.weight", tok, row_span);
            rms_norm(row_span, tok_norm_, rms_eps);
            entry.token = tok;
            std::memcpy(entry.vec.data(), row_span.data(), n_embd * sizeof(float));
        }
        return std::span<const float>(entry.vec.data(), n_embd);
    }

    Vec embed_rows(
        std::span<const unsigned> tokens,
        std::size_t position,
        std::span<const ImageSpan> images
    ) {
        const std::size_t rows = tokens.size();
        Vec cur(rows * n_embd);
        if (embed_cache_.empty())
            embed_cache_.resize(kEmbedCacheSlots);
        std::vector<bool> is_image_row;
        if (!images.empty()) {
            is_image_row.assign(rows, false);
            for (const auto& img : images) {
                need(
                    img.embeddings.size() == img.tokens * n_embd,
                    "gguf_text_image_span_shape"
                );
                const std::size_t img_begin = img.offset;
                const std::size_t img_end = img.offset + img.tokens;
                const std::size_t ov_begin = std::max(position, img_begin);
                const std::size_t ov_end = std::min(position + rows, img_end);
                for (std::size_t p = ov_begin; p < ov_end; ++p) {
                    const std::size_t r = p - position;
                    const std::size_t src_row = p - img_begin;
                    std::memcpy(
                        cur.data() + r * n_embd,
                        img.embeddings.data() + src_row * n_embd,
                        n_embd * sizeof(float)
                    );
                    is_image_row[r] = true;
                }
            }
        }
        for (std::size_t r = 0; r < rows; ++r) {
            if (!is_image_row.empty() && is_image_row[r])
                continue;
            const unsigned tok = tokens[r];
            need(tok < n_vocab_unpadded, "gguf_text_token_range");
            auto row_span = std::span(cur).subspan(r * n_embd, n_embd);
            auto& entry = embed_cache_[tok & (kEmbedCacheSlots - 1u)];
            if (entry.token == tok) {
                std::memcpy(row_span.data(), entry.vec.data(), n_embd * sizeof(float));
            } else {
                weights_.rows("token_embd.weight", tok, row_span);
                rms_norm(row_span, tok_norm_, rms_eps);
                entry.token = tok;
                std::memcpy(entry.vec.data(), row_span.data(), n_embd * sizeof(float));
            }
        }
        return cur;
    }

    static bool
    has_tensor(const checkpoint::GgufCheckpoint& gguf, std::string_view name) {
        for (std::size_t i = 0; i < gguf.tensor_count(); ++i)
            if (gguf.tensor_at(i).name == name)
                return true;
        return false;
    }

    void init_state() {
        slots_.clear();
        slots_.reserve(n_slots);
        for (std::size_t s = 0; s < n_slots; ++s) {
            InklingLayerState st;
            st.sliding_window = is_swa_phys(slot_phys(s));
            // Keep host KV buffers empty until materialized by a host snapshot,
            // state transfer, or Strata fallback, saving ~2.16 GiB RAM at 64K.
            st.conv.assign(n_conv_hist * n_conv_channels, 0.0f);
            slots_.push_back(std::move(st));
        }
    }

    void ensure_host_kv_slot(std::size_t s, std::size_t min_full_rows) {
        if (slots_.size() != n_slots)
            init_state();
        auto& st = slots_[s];
        const std::size_t cap = is_swa_phys(slot_phys(s))
                                    ? slot_kv_capacity(s, context_)
                                    : std::min(context_, min_full_rows);
        const std::size_t need_vals = cap * n_embd_k_gqa;
        if (st.attention.keys.size() < need_vals) {
            st.attention.keys.resize(need_vals, std::uint16_t(0));
            st.attention.values.resize(need_vals, std::uint16_t(0));
        }
    }

    void ensure_all_host_kv(std::size_t min_full_rows) {
        if (slots_.size() != n_slots)
            init_state();
        for (std::size_t s = 0; s < n_slots; ++s)
            ensure_host_kv_slot(s, min_full_rows);
    }

    // Cross-pass gated control for one or more controllers batched on device.
    // inputs[k] = (1 - forget_k) * inputs[k] + gain_k * messages[k]
    void apply_controls(
        std::span<Vec> targets,
        std::span<const Vec> messages,
        const LoopLayer& loop,
        std::size_t ctrl_base,
        std::size_t rows
    ) {
        const std::size_t count = targets.size();
        std::vector<Vec> concats(count);
        std::vector<GgufWeights::Projection> down_jobs;
        down_jobs.reserve(count);

        for (std::size_t k = 0; k < count; ++k) {
            auto& cat = concats[k];
            cat.resize(rows * 2 * n_embd);
            const auto& a_src = targets[k];
            const auto& b_src = messages[k];
            const auto pack_row = [&](std::size_t r) {
                float* dst_a = cat.data() + r * 2 * n_embd;
                float* dst_b = dst_a + n_embd;
                std::memcpy(dst_a, a_src.data() + r * n_embd, n_embd * sizeof(float));
                std::memcpy(dst_b, b_src.data() + r * n_embd, n_embd * sizeof(float));
                rms_norm(std::span(dst_a, n_embd), n_embd, rms_eps);
                rms_norm(std::span(dst_b, n_embd), n_embd, rms_eps);
            };
            if (rows >= 8)
                weights_.parallel(rows, pack_row);
            else
                for (std::size_t r = 0; r < rows; ++r)
                    pack_row(r);
            down_jobs.push_back({loop.ctrl_down[ctrl_base + k], cat, 0});
        }
        auto gates = weights_.project(compute_, down_jobs);

        std::vector<GgufWeights::Projection> up_jobs;
        up_jobs.reserve(count * 2);
        for (std::size_t k = 0; k < count; ++k) {
            up_jobs.push_back({loop.ctrl_gain[ctrl_base + k], gates[k], 0});
            up_jobs.push_back({loop.ctrl_forget[ctrl_base + k], gates[k], 0});
        }
        auto up = weights_.project(compute_, up_jobs);

        for (std::size_t k = 0; k < count; ++k) {
            const auto& g = up[2 * k];
            const auto& f = up[2 * k + 1];
            const auto& msg = messages[k];
            auto& dst = targets[k];
            const auto blend_row = [&](std::size_t r) {
                const std::size_t base = r * n_embd;
                for (std::size_t d = 0; d < n_embd; ++d) {
                    const float gain = std::tanh(g[base + d]);
                    const float forget = std::tanh(f[base + d]);
                    dst[base + d] =
                        (1.0f - forget) * dst[base + d] + gain * msg[base + d];
                }
            };
            if (rows >= 8)
                weights_.parallel(rows, blend_row);
            else
                for (std::size_t r = 0; r < rows; ++r)
                    blend_row(r);
        }
    }

    Vec run_layer(
        std::size_t slot,
        std::size_t ip,
        const Vec& cur_in,
        std::vector<Vec>& block_storage,
        const std::vector<Vec>* messages,
        const LoopLayer* loop,
        std::size_t position,
        std::size_t rows,
        const Vec& tau
    ) {
        weights_.check_cancel();
        ensure_host_kv_slot(slot, context_);
        const auto& l = layers_[ip];
        auto& st = slots_[slot];

        std::vector<const Vec*> block_refs;
        block_refs.reserve(block_storage.size());
        for (const auto& b : block_storage)
            block_refs.push_back(&b);

        // Attention inputs: SWA mixes 1 query; full-attention mixes 3 (Q, K, V).
        // When SWA has no loop controls, Q/K/V share a single normalized buffer so
        // dense_gguf_batch deduplicates the input upload.
        const bool shared_swa_input = l.is_swa && !messages;
        std::array<Vec, 3> inputs;
        if (l.has_attn_res) {
            const std::size_t nq = l.is_swa ? 1 : 3;
            auto mixed =
                mix_states(weights_, block_refs, cur_in, l.attn_res_query, nq, rows);
            if (shared_swa_input) {
                inputs[0] = std::move(mixed[0]);
            } else if (l.is_swa) {
                inputs[0] = std::move(mixed[0]);
                inputs[1] = inputs[0];
                inputs[2] = inputs[0];
            } else {
                inputs[0] = std::move(mixed[0]);
                inputs[1] = std::move(mixed[1]);
                inputs[2] = std::move(mixed[2]);
            }
        } else if (shared_swa_input) {
            inputs[0] = cur_in;
        } else {
            inputs[0] = cur_in;
            inputs[1] = cur_in;
            inputs[2] = cur_in;
        }

        if (messages) {
            apply_controls(
                std::span(inputs),
                std::span<const Vec>(messages->data(), 3),
                *loop,
                0,
                rows
            );
        }

        if (shared_swa_input) {
            rms_norm_rows(weights_, inputs[0], l.attn_norm, rows, rms_eps);
        } else if (l.is_swa) {
            for (std::size_t j = 0; j < 3; ++j)
                rms_norm_rows(weights_, inputs[j], l.attn_norm, rows, rms_eps);
        } else {
            rms_norm_rows(weights_, inputs[0], l.attn_q_inp_norm, rows, rms_eps);
            rms_norm_rows(weights_, inputs[1], l.attn_k_inp_norm, rows, rms_eps);
            rms_norm_rows(weights_, inputs[2], l.attn_v_inp_norm, rows, rms_eps);
        }

        const std::span<const float> in_q = inputs[0];
        const std::span<const float> in_k = shared_swa_input
                                                ? std::span<const float>(inputs[0])
                                                : std::span<const float>(inputs[1]);
        const std::span<const float> in_v = shared_swa_input
                                                ? std::span<const float>(inputs[0])
                                                : std::span<const float>(inputs[2]);

        // Batched Q, K, V, R, sink, gate (+ dynamic conv taps on full-attention layers)
        std::vector<GgufWeights::Projection> attn_jobs;
        attn_jobs.reserve(l.is_swa ? 6 : 8);
        attn_jobs.push_back({l.wq, in_q, 0});
        attn_jobs.push_back({l.wk, in_k, 0});
        attn_jobs.push_back({l.wv, in_v, 0});
        attn_jobs.push_back({l.wrel, in_q, 0});
        attn_jobs.push_back({l.wsink, in_q, 0});
        attn_jobs.push_back({l.wgate, in_q, 0});
        if (!l.is_swa) {
            attn_jobs.push_back({l.wk_conv_proj, in_k, 0});
            attn_jobs.push_back({l.wv_conv_proj, in_v, 0});
        }
        auto attn_proj = weights_.project(compute_, attn_jobs);

        Vec q = std::move(attn_proj[0]);
        Vec k_raw = std::move(attn_proj[1]);
        Vec v_raw = std::move(attn_proj[2]);
        Vec r_cur = std::move(attn_proj[3]);
        Vec sinks = std::move(attn_proj[4]);
        Vec gate = std::move(attn_proj[5]);

        const auto conv_started = std::chrono::steady_clock::now();
        Vec k = convolve(
            weights_,
            k_raw,
            rows,
            n_embd_k_gqa,
            l.attn_k_conv,
            l.is_swa ? nullptr : &attn_proj[6],
            l.is_swa ? 0 : n_kv_heads,
            st.conv,
            0
        );
        Vec v = convolve(
            weights_,
            v_raw,
            rows,
            n_embd_k_gqa,
            l.attn_v_conv,
            l.is_swa ? nullptr : &attn_proj[7],
            l.is_swa ? 0 : n_kv_heads,
            st.conv,
            n_embd_k_gqa
        );
        weights_.add_recurrent(
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - conv_started
            )
                .count()
        );

        clip_heads(
            weights_, q, rows, n_heads, head_dim, &l.attn_q_clip, qk_clip_threshold
        );
        clip_heads(weights_, k, rows, n_kv_heads, head_dim, nullptr, qk_clip_threshold);
        rms_norm_rows(weights_, v, head_dim, rows * n_kv_heads, rms_eps);
        clip_heads(
            weights_, r_cur, rows, n_heads, n_rel, &l.attn_rel_clip, rel_clip_threshold
        );

        if (!l.is_swa) {
            const auto scale_row = [&](std::size_t r) {
                const float t = tau[r];
                float* qp = q.data() + r * n_embd_q;
                for (std::size_t i = 0; i < n_embd_q; ++i)
                    qp[i] *= t;
                float* rp = r_cur.data() + r * n_heads * n_rel;
                for (std::size_t i = 0; i < n_heads * n_rel; ++i)
                    rp[i] *= t;
            };
            if (rows >= 8)
                weights_.parallel(rows, scale_row);
            else
                for (std::size_t r = 0; r < rows; ++r)
                    scale_row(r);
        }

        // Attention with relative-position bias + learned virtual sink logit.
        const auto attn_started = std::chrono::steady_clock::now();
        Vec attn_out(rows * n_embd_q, 0.0f);
        const float qk_scale = 1.0f / std::sqrt(float(head_dim));
        const std::size_t group = n_heads / n_kv_heads;

        if (l.is_swa) {
            const std::size_t swa_win = slot_kv_capacity(slot, context_);
            DenseCompute::InklingAttention req{
                slot,
                ip,
                q,
                r_cur,
                sinks,
                l.attn_rel_bias,
                st.attention.keys,
                st.attention.values,
                k,
                v,
                rows,
                position,
                n_heads,
                n_kv_heads,
                head_dim,
                n_rel,
                n_rel_extent,
                swa_win,
                qk_scale,
                attn_out
            };
            if (!compute_.attend_inkling_cached(req, weights_.cancel())) {
                // Host fallback reads directly from host ring + new chunk (zero 8 MiB
                // copy).
                weights_.parallel(rows * n_heads, [&](std::size_t work) {
                    const std::size_t r = work / n_heads;
                    const std::size_t h = work % n_heads;
                    const std::size_t kv_h = h / group;
                    const std::size_t pos_q = position + r;
                    const std::size_t pos_k_min =
                        pos_q + 1 > swa_win ? pos_q + 1 - swa_win : 0;
                    const std::size_t count = pos_q - pos_k_min + 1;

                    const float* qv = q.data() + (r * n_heads + h) * head_dim;
                    const float* rv = r_cur.data() + (r * n_heads + h) * n_rel;
                    const float sink_logit = sinks[r * n_heads + h];

                    thread_local Vec scores;
                    scores.resize(count);
                    float max_score = sink_logit;
                    for (std::size_t j = 0; j < count; ++j) {
                        const std::size_t pos_k = pos_k_min + j;
                        const std::size_t dist = pos_q - pos_k;
                        float dot = 0.0f;
                        if (pos_k < position) {
                            const std::uint16_t* kv =
                                st.attention.keys.data()
                                + ((pos_k % swa_win) * n_kv_heads + kv_h) * head_dim;
                            for (std::size_t d = 0; d < head_dim; ++d)
                                dot += qv[d] * fp16_to_fp32(kv[d]);
                        } else {
                            const float* kv =
                                k.data()
                                + ((pos_k - position) * n_kv_heads + kv_h) * head_dim;
                            for (std::size_t d = 0; d < head_dim; ++d)
                                dot += qv[d] * kv[d];
                        }
                        const float* rb = l.attn_rel_bias.data() + dist * n_rel;
                        float rel_dot = 0.0f;
                        for (std::size_t d = 0; d < n_rel; ++d)
                            rel_dot += rv[d] * rb[d];
                        const float sc = dot * qk_scale + rel_dot;
                        scores[j] = sc;
                        max_score = std::max(max_score, sc);
                    }

                    double denom = std::exp(double(sink_logit - max_score));
                    for (std::size_t j = 0; j < count; ++j) {
                        scores[j] = std::exp(scores[j] - max_score);
                        denom += double(scores[j]);
                    }
                    const float inv_denom = float(1.0 / denom);
                    float* out = attn_out.data() + (r * n_heads + h) * head_dim;
                    for (std::size_t j = 0; j < count; ++j) {
                        const float p = scores[j] * inv_denom;
                        const std::size_t pos_k = pos_k_min + j;
                        if (pos_k < position) {
                            const std::uint16_t* vv =
                                st.attention.values.data()
                                + ((pos_k % swa_win) * n_kv_heads + kv_h) * head_dim;
                            for (std::size_t d = 0; d < head_dim; ++d)
                                out[d] += p * fp16_to_fp32(vv[d]);
                        } else {
                            const float* vv =
                                v.data()
                                + ((pos_k - position) * n_kv_heads + kv_h) * head_dim;
                            for (std::size_t d = 0; d < head_dim; ++d)
                                out[d] += p * vv[d];
                        }
                    }
                });
            }

            // Commit the last min(rows, swa_win) entries into host FP16 ring state.
            const std::size_t commit_begin = rows > swa_win ? rows - swa_win : 0;
            for (std::size_t r = commit_begin; r < rows; ++r) {
                const std::size_t ring_idx = (position + r) % swa_win;
                std::uint16_t* dst_k =
                    st.attention.keys.data() + ring_idx * n_embd_k_gqa;
                std::uint16_t* dst_v =
                    st.attention.values.data() + ring_idx * n_embd_k_gqa;
                const float* src_k = k.data() + r * n_embd_k_gqa;
                const float* src_v = v.data() + r * n_embd_k_gqa;
                for (std::size_t d = 0; d < n_embd_k_gqa; ++d) {
                    dst_k[d] = fp32_to_fp16(src_k[d]);
                    dst_v[d] = fp32_to_fp16(src_v[d]);
                }
            }
        } else {
            // Full attention: write directly into full-context FP16 KV cache.
            const std::size_t kv_elems = rows * n_embd_k_gqa;
            std::uint16_t* dst_k = st.attention.keys.data() + position * n_embd_k_gqa;
            std::uint16_t* dst_v = st.attention.values.data() + position * n_embd_k_gqa;
            for (std::size_t i = 0; i < kv_elems; ++i) {
                dst_k[i] = fp32_to_fp16(k[i]);
                dst_v[i] = fp32_to_fp16(v[i]);
            }

            DenseCompute::InklingAttention req{
                slot,
                ip,
                q,
                r_cur,
                sinks,
                l.attn_rel_bias,
                st.attention.keys,
                st.attention.values,
                k,
                v,
                rows,
                position,
                n_heads,
                n_kv_heads,
                head_dim,
                n_rel,
                n_rel_extent,
                0,
                qk_scale,
                attn_out
            };
            if (!compute_.attend_inkling_cached(req, weights_.cancel())) {
                weights_.parallel(rows * n_heads, [&](std::size_t work) {
                    const std::size_t r = work / n_heads;
                    const std::size_t h = work % n_heads;
                    const std::size_t kv_h = h / group;
                    const std::size_t pos_q = position + r;
                    const std::size_t visible = pos_q + 1;

                    const float* qv = q.data() + (r * n_heads + h) * head_dim;
                    const float* rv = r_cur.data() + (r * n_heads + h) * n_rel;
                    const float sink_logit = sinks[r * n_heads + h];

                    thread_local Vec scores;
                    scores.resize(visible);
                    float max_score = sink_logit;
                    for (std::size_t t = 0; t < visible; ++t) {
                        const std::uint16_t* kv = st.attention.keys.data()
                                                  + (t * n_kv_heads + kv_h) * head_dim;
                        float dot = 0.0f;
                        for (std::size_t d = 0; d < head_dim; ++d)
                            dot += qv[d] * fp16_to_fp32(kv[d]);
                        float sc = dot * qk_scale;
                        const std::size_t dist = pos_q - t;
                        if (dist < n_rel_extent) {
                            const float* rb = l.attn_rel_bias.data() + dist * n_rel;
                            float rel_dot = 0.0f;
                            for (std::size_t d = 0; d < n_rel; ++d)
                                rel_dot += rv[d] * rb[d];
                            sc += rel_dot;
                        }
                        scores[t] = sc;
                        max_score = std::max(max_score, sc);
                    }

                    double denom = std::exp(double(sink_logit - max_score));
                    for (std::size_t t = 0; t < visible; ++t) {
                        scores[t] = std::exp(scores[t] - max_score);
                        denom += double(scores[t]);
                    }
                    const float inv_denom = float(1.0 / denom);
                    float* out = attn_out.data() + (r * n_heads + h) * head_dim;
                    for (std::size_t t = 0; t < visible; ++t) {
                        const float p = scores[t] * inv_denom;
                        const std::uint16_t* vv = st.attention.values.data()
                                                  + (t * n_kv_heads + kv_h) * head_dim;
                        for (std::size_t d = 0; d < head_dim; ++d)
                            out[d] += p * fp16_to_fp32(vv[d]);
                    }
                });
            }
        }
        weights_.add_attention(
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - attn_started
            )
                .count()
        );

        // Sigmoid output gate -> attn_output projection -> attn_post_conv
        {
            const auto gate_row = [&](std::size_t r) {
                float* ao = attn_out.data() + r * n_embd_q;
                const float* gp = gate.data() + r * n_embd_q;
                for (std::size_t d = 0; d < n_embd_q; ++d)
                    ao[d] *= sigmoid(gp[d]);
            };
            if (rows >= 8)
                weights_.parallel(rows, gate_row);
            else
                for (std::size_t r = 0; r < rows; ++r)
                    gate_row(r);
        }
        Vec wo_out = weights_.project(compute_, l.wo, attn_out);
        Vec attn_final = convolve(
            weights_,
            wo_out,
            rows,
            n_embd,
            l.attn_post_conv,
            nullptr,
            0,
            st.conv,
            2 * n_embd_k_gqa
        );

        // Block residual stream update:
        // First layer of each 6-layer block pushes inpSA to blocks and starts a fresh
        // stream.
        Vec ffn_inp;
        if (ip % n_block_size == 0) {
            block_storage.push_back(cur_in);
            ffn_inp = std::move(attn_final);
        } else {
            ffn_inp.resize(rows * n_embd);
            const auto add_row = [&](std::size_t r) {
                const float* a = cur_in.data() + r * n_embd;
                const float* b = attn_final.data() + r * n_embd;
                float* dst = ffn_inp.data() + r * n_embd;
                for (std::size_t d = 0; d < n_embd; ++d)
                    dst[d] = a[d] + b[d];
            };
            if (rows >= 8)
                weights_.parallel(rows, add_row);
            else
                for (std::size_t r = 0; r < rows; ++r)
                    add_row(r);
        }

        // MoE FFN input: mix(blocks, ffn_inp, ffn_res_query) -> optional loop ctrl ->
        // ffn_norm
        block_refs.clear();
        for (const auto& b : block_storage)
            block_refs.push_back(&b);
        auto ffn_mixed =
            mix_states(weights_, block_refs, ffn_inp, l.ffn_res_query, 1, rows);
        Vec ffn_h = std::move(ffn_mixed[0]);
        if (messages) {
            std::array<Vec, 1> target{std::move(ffn_h)};
            apply_controls(
                std::span(target),
                std::span<const Vec>(messages->data() + 3, 1),
                *loop,
                3,
                rows
            );
            ffn_h = std::move(target[0]);
        }
        rms_norm_rows(weights_, ffn_h, l.ffn_norm, rows, rms_eps);

        // MoE routing: sigmoid(h @ ffn_gate_inp), top-8 by (probs + bias),
        // normalize selected probs by (sum + 1e-20), scale by 8.0.
        Vec router_logits = weights_.project(compute_, l.wffn_router, ffn_h);

        struct RowChoice {
            std::size_t expert;
            float weight;
        };

        std::vector<std::array<RowChoice, n_experts_used>> row_choices(rows);
        {
            const auto route_row = [&](std::size_t r) {
                const float* lr = router_logits.data() + r * n_experts;
                std::array<float, n_experts> probs;
                std::array<float, n_experts> sel_scores;
                std::array<std::size_t, n_experts> idx;
                for (std::size_t e = 0; e < n_experts; ++e) {
                    probs[e] = sigmoid(lr[e]);
                    sel_scores[e] =
                        probs[e] + (l.has_exp_bias ? l.ffn_exp_probs_b[e] : 0.0f);
                    idx[e] = e;
                }
                std::partial_sort(
                    idx.begin(),
                    idx.begin() + n_experts_used,
                    idx.end(),
                    [&](std::size_t a, std::size_t b) {
                        return sel_scores[a] > sel_scores[b];
                    }
                );
                double sum = 0.0;
                for (std::size_t k = 0; k < n_experts_used; ++k)
                    sum += double(probs[idx[k]]);
                const float inv =
                    expert_weights_scale / float(sum + double(expert_weights_norm_eps));
                for (std::size_t k = 0; k < n_experts_used; ++k) {
                    const std::size_t e = idx[k];
                    row_choices[r][k] = {e, probs[e] * inv};
                }
            };
            if (rows >= 16)
                weights_.parallel(rows, route_row);
            else
                for (std::size_t r = 0; r < rows; ++r)
                    route_row(r);
        }

        struct Route {
            std::size_t row;
            float weight;
        };

        struct ScatterRef {
            std::size_t active_idx;
            std::size_t slot_in_expert;
            float weight;
        };

        std::array<std::vector<Route>, n_experts> assignments;
        std::array<std::size_t, n_experts> expert_to_active;
        expert_to_active.fill(n_experts);
        std::vector<std::array<ScatterRef, n_experts_used>> row_scatter(rows);

        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t k = 0; k < n_experts_used; ++k) {
                const auto& ch = row_choices[r][k];
                const std::size_t pos = assignments[ch.expert].size();
                assignments[ch.expert].push_back({r, ch.weight});
                row_scatter[r][k] = {ch.expert, pos, ch.weight};
            }
        }

        // Pack active experts for batched Strata projection (VRAM + RAM-CPU +
        // Disk-stream).
        std::vector<std::size_t> active_experts;
        active_experts.reserve(n_experts);
        for (std::size_t e = 0; e < n_experts; ++e) {
            if (assignments[e].empty())
                continue;
            expert_to_active[e] = active_experts.size();
            active_experts.push_back(e);
        }

        std::vector<Vec> expert_inputs;
        std::vector<GgufWeights::Projection> gate_up_jobs;
        gate_up_jobs.reserve(active_experts.size());
        if (rows == 1) {
            // Single decode row: all 8 experts share ffn_h so dense_gguf_batch uploads
            // once.
            for (std::size_t i = 0; i < active_experts.size(); ++i)
                gate_up_jobs.push_back({l.wffn_gate_up, ffn_h, active_experts[i]});
        } else {
            expert_inputs.resize(active_experts.size());
            weights_.parallel(active_experts.size(), [&](std::size_t i) {
                const auto& routes = assignments[active_experts[i]];
                auto& inp = expert_inputs[i];
                inp.resize(routes.size() * n_embd);
                for (std::size_t j = 0; j < routes.size(); ++j)
                    std::memcpy(
                        inp.data() + j * n_embd,
                        ffn_h.data() + routes[j].row * n_embd,
                        n_embd * sizeof(float)
                    );
            });
            for (std::size_t i = 0; i < active_experts.size(); ++i)
                gate_up_jobs.push_back(
                    {l.wffn_gate_up, expert_inputs[i], active_experts[i]}
                );
        }
        auto gate_up_outs = weights_.project(compute_, gate_up_jobs);

        // SiTU activation:
        //   act = (situ_beta * tanh(gate / situ_beta) * sigmoid(gate))
        //       * (situ_linear_beta * tanh(up / situ_linear_beta))
        std::vector<Vec> act_outs(active_experts.size());
        weights_.parallel(active_experts.size(), [&](std::size_t i) {
            const std::size_t m = assignments[active_experts[i]].size();
            const auto& gu = gate_up_outs[i];
            auto& act = act_outs[i];
            act.resize(m * n_ff_exp);
            const float inv_beta = 1.0f / situ_beta;
            const float inv_lb = 1.0f / situ_linear_beta;
            for (std::size_t r = 0; r < m; ++r) {
                const float* gate_p = gu.data() + r * (2 * n_ff_exp);
                const float* up_p = gate_p + n_ff_exp;
                float* dst = act.data() + r * n_ff_exp;
                for (std::size_t d = 0; d < n_ff_exp; ++d) {
                    const float g = gate_p[d];
                    const float u = up_p[d];
                    const float g_act =
                        situ_beta * std::tanh(g * inv_beta) * sigmoid(g);
                    const float u_act = situ_linear_beta * std::tanh(u * inv_lb);
                    dst[d] = g_act * u_act;
                }
            }
        });

        std::vector<GgufWeights::Projection> down_jobs;
        down_jobs.reserve(active_experts.size());
        for (std::size_t i = 0; i < active_experts.size(); ++i)
            down_jobs.push_back({l.wffn_down, act_outs[i], active_experts[i]});
        auto down_outs = weights_.project(compute_, down_jobs);

        Vec moe_out(rows * n_embd);
        {
            const auto scatter_row = [&](std::size_t r) {
                float* dst = moe_out.data() + r * n_embd;
                {
                    const auto& ref0 = row_scatter[r][0];
                    const float w0 = ref0.weight;
                    const float* src0 =
                        down_outs[expert_to_active[ref0.active_idx]].data()
                        + ref0.slot_in_expert * n_embd;
                    for (std::size_t d = 0; d < n_embd; ++d)
                        dst[d] = w0 * src0[d];
                }
                for (std::size_t k = 1; k < n_experts_used; ++k) {
                    const auto& ref = row_scatter[r][k];
                    const float w = ref.weight;
                    const float* src =
                        down_outs[expert_to_active[ref.active_idx]].data()
                        + ref.slot_in_expert * n_embd;
                    for (std::size_t d = 0; d < n_embd; ++d)
                        dst[d] += w * src[d];
                }
            };
            if (rows >= 8)
                weights_.parallel(rows, scatter_row);
            else
                for (std::size_t r = 0; r < rows; ++r)
                    scatter_row(r);
        }

        // ffn_post_conv + residual add
        Vec ffn_final = convolve(
            weights_,
            moe_out,
            rows,
            n_embd,
            l.ffn_post_conv,
            nullptr,
            0,
            st.conv,
            2 * n_embd_k_gqa + n_embd
        );
        Vec out(rows * n_embd);
        {
            const auto add_row = [&](std::size_t r) {
                const float* a = ffn_inp.data() + r * n_embd;
                const float* b = ffn_final.data() + r * n_embd;
                float* dst = out.data() + r * n_embd;
                for (std::size_t d = 0; d < n_embd; ++d)
                    dst[d] = a[d] + b[d];
            };
            if (rows >= 8)
                weights_.parallel(rows, add_row);
            else
                for (std::size_t r = 0; r < rows; ++r)
                    add_row(r);
        }
        return out;
    }

    bool run_host_moe_decode(
        std::size_t phys_layer,
        std::span<const unsigned> experts,
        std::span<const float> exp_weights,
        std::span<const float> ffn_h,
        std::span<float> out,
        const std::atomic_bool& cancel
    ) const {
        need(!cancel.load(), "gguf_text_cancelled");
        need(
            phys_layer < n_phys && experts.size() == exp_weights.size()
                && !experts.empty() && experts.size() <= n_experts_used
                && ffn_h.size() == n_embd && out.size() == n_embd,
            "inkling_host_moe_shape"
        );
        const auto& l = layers_[phys_layer];
        if (!l.host_moe_supported)
            return false;

        const std::size_t count = experts.size();
        const std::uint32_t gu_type = l.gu_host.type;
        const std::uint32_t dn_type = l.dn_host.type;
        const std::size_t gu_row_bytes = l.gu_host.row_bytes;
        const std::size_t dn_row_bytes = l.dn_host.row_bytes;

        std::array<const std::byte*, n_experts_used> gu_ptrs{};
        std::array<const std::byte*, n_experts_used> dn_ptrs{};
        std::array<std::shared_ptr<const GgufWeights::HostExpertSlab>, n_experts_used>
            gu_keep;
        std::array<std::shared_ptr<const GgufWeights::HostExpertSlab>, n_experts_used>
            dn_keep;
        if (!weights_.try_get_flat_host_slices(
                l.gu_host, experts, std::span(gu_ptrs).first(count)
            )) {
            weights_.read_or_cache_host_slices(
                l.gu_host, experts, std::span(gu_keep).first(count), cancel
            );
            for (std::size_t j = 0; j < count; ++j)
                gu_ptrs[j] = gu_keep[j]->data();
        }
        if (!weights_.try_get_flat_host_slices(
                l.dn_host, experts, std::span(dn_ptrs).first(count)
            )) {
            weights_.read_or_cache_host_slices(
                l.dn_host, experts, std::span(dn_keep).first(count), cancel
            );
            for (std::size_t j = 0; j < count; ++j)
                dn_ptrs[j] = dn_keep[j]->data();
        }

        constexpr std::size_t kMaxGuInBytes = n_embd * sizeof(float);
        constexpr std::size_t kMaxDnInBytes = n_ff_exp * sizeof(float);
        need(
            l.gu_in_bytes <= kMaxGuInBytes && l.dn_in_bytes <= kMaxDnInBytes,
            "inkling_host_moe_shape"
        );
        alignas(64) std::array<std::byte, kMaxGuInBytes> gu_in;
        CpuMatvec::quantize_input(gu_type, ffn_h.data(), n_embd, gu_in.data());

        const bool fuse_dn_q = l.fuse_dn_quant;
        const std::size_t dn_chunk_bytes = l.dn_chunk_bytes;
        alignas(64) std::array<std::array<std::byte, kMaxDnInBytes>, n_experts_used>
            dn_in;
        std::array<std::array<float, n_ff_exp>, n_experts_used> act_fallback;

        // Barrier 1: fine-grained 64-col chunks (144 tasks for 8 experts -> full
        // 16-core dynamic load balancing) fusing gate + up + SiTU + inline Q8_0
        // activation quantization directly into stack-local `dn_in` (eliminating
        // both heap allocations and the separate quantization barrier).
        constexpr std::size_t gu_unit_cols = kHostDecodeGuUnitCols;
        constexpr std::size_t gu_units = (n_ff_exp + gu_unit_cols - 1) / gu_unit_cols;
        weights_.parallel(count * gu_units, [&](std::size_t u) {
            const std::size_t j = u / gu_units;
            const std::size_t chunk_idx = u % gu_units;
            const std::size_t first = chunk_idx * gu_unit_cols;
            const std::size_t end = std::min(first + gu_unit_cols, n_ff_exp);
            const std::size_t len = end - first;
            float g_buf[gu_unit_cols];
            float u_buf[gu_unit_cols];
            const std::byte* gu_ptr = gu_ptrs[j];
            CpuMatvec::dot_slice(
                gu_type, n_embd, gu_ptr, gu_row_bytes, first, end, gu_in.data(), g_buf
            );
            CpuMatvec::dot_slice(
                gu_type,
                n_embd,
                gu_ptr,
                gu_row_bytes,
                n_ff_exp + first,
                n_ff_exp + end,
                gu_in.data(),
                u_buf
            );
            if (fuse_dn_q) {
                float act_buf[gu_unit_cols];
                CpuMatvec::situ_activate(
                    g_buf, u_buf, len, situ_beta, situ_linear_beta, act_buf
                );
                CpuMatvec::quantize_input(
                    dn_type, act_buf, len, dn_in[j].data() + chunk_idx * dn_chunk_bytes
                );
            } else {
                float* dst = act_fallback[j].data() + first;
                CpuMatvec::situ_activate(
                    g_buf, u_buf, len, situ_beta, situ_linear_beta, dst
                );
            }
        });

        need(!cancel.load(), "gguf_text_cancelled");
        if (!fuse_dn_q) {
            weights_.parallel(count, [&](std::size_t j) {
                CpuMatvec::quantize_input(
                    dn_type, act_fallback[j].data(), n_ff_exp, dn_in[j].data()
                );
            });
        }

        // Barrier 2: fused down projection + weighted expert reduction + finite
        // check across 72 fine-grained 32-col chunks (zero partial buffer, full
        // 16-core dynamic load balance).
        constexpr std::size_t dn_unit_cols = 32;
        constexpr std::size_t dn_units = (n_embd + dn_unit_cols - 1) / dn_unit_cols;
        std::atomic<bool> nonfinite{false};
        weights_.parallel(dn_units, [&](std::size_t u) {
            const std::size_t first = u * dn_unit_cols;
            const std::size_t end = std::min(first + dn_unit_cols, n_embd);
            const std::size_t len = end - first;
            float acc[dn_unit_cols];
            float tmp[dn_unit_cols];
            CpuMatvec::dot_slice(
                dn_type,
                n_ff_exp,
                dn_ptrs[0],
                dn_row_bytes,
                first,
                end,
                dn_in[0].data(),
                tmp
            );
            const float w0 = exp_weights[0];
            for (std::size_t k = 0; k < len; ++k)
                acc[k] = w0 * tmp[k];
            for (std::size_t j = 1; j < count; ++j) {
                CpuMatvec::dot_slice(
                    dn_type,
                    n_ff_exp,
                    dn_ptrs[j],
                    dn_row_bytes,
                    first,
                    end,
                    dn_in[j].data(),
                    tmp
                );
                const float w = exp_weights[j];
                for (std::size_t k = 0; k < len; ++k)
                    acc[k] += w * tmp[k];
            }
            bool ok = true;
            for (std::size_t k = 0; k < len; ++k) {
                out[first + k] = acc[k];
                ok = ok && std::isfinite(acc[k]);
            }
            if (!ok)
                nonfinite.store(true, std::memory_order_relaxed);
        });
        need(!nonfinite.load(std::memory_order_relaxed), "gguf_text_nonfinite");
        return true;
    }

    bool run_host_moe_prefill(
        std::size_t phys_layer,
        std::size_t rows,
        std::span<const unsigned> row_experts,
        std::span<const float> row_weights,
        std::span<const std::uint8_t> is_offloaded,
        std::span<const float> ffn_h,
        std::span<float> out,
        const std::atomic_bool& cancel
    ) const {
        need(!cancel.load(), "gguf_text_cancelled");
        need(
            phys_layer < n_phys && rows > 0
                && row_experts.size() == rows * n_experts_used
                && row_weights.size() == rows * n_experts_used
                && is_offloaded.size() == n_experts && ffn_h.size() == rows * n_embd
                && out.size() == rows * n_embd,
            "inkling_host_moe_shape"
        );
        const auto& l = layers_[phys_layer];
        const auto& gu_gguf = weights_.tensor_checkpoint(l.wffn_gate_up);
        const auto& dn_gguf = weights_.tensor_checkpoint(l.wffn_down);
        const auto& gu_tensor = gu_gguf.tensor(l.wffn_gate_up);
        const auto& dn_tensor = dn_gguf.tensor(l.wffn_down);
        if (!CpuMatvec::supported(gu_tensor.type, n_embd)
            || !CpuMatvec::supported(dn_tensor.type, n_ff_exp))
            return false;

        std::array<std::vector<unsigned>, n_experts> exp_rows;
        std::array<std::vector<std::size_t>, n_experts> exp_rk;
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t k = 0; k < n_experts_used; ++k) {
                const std::size_t rk = r * n_experts_used + k;
                const unsigned e = row_experts[rk];
                need(e < n_experts, "inkling_host_moe_expert_range");
                if (is_offloaded[e]) {
                    exp_rows[e].push_back(unsigned(r));
                    exp_rk[e].push_back(rk);
                }
            }
        }

        std::vector<unsigned> active_experts;
        active_experts.reserve(n_experts);
        std::vector<std::size_t> exp_slot_base;
        exp_slot_base.reserve(n_experts);
        std::vector<std::int32_t> rk_to_slot(rows * n_experts_used, -1);
        std::size_t total_missed = 0;
        for (unsigned e = 0; e < n_experts; ++e) {
            if (exp_rows[e].empty())
                continue;
            active_experts.push_back(e);
            exp_slot_base.push_back(total_missed);
            for (std::size_t idx = 0; idx < exp_rk[e].size(); ++idx)
                rk_to_slot[exp_rk[e][idx]] = std::int32_t(total_missed + idx);
            total_missed += exp_rows[e].size();
        }
        if (total_missed == 0) {
            std::fill(out.begin(), out.end(), 0.0f);
            return true;
        }

        const std::size_t n_active = active_experts.size();
        const std::size_t gu_row_bytes = (gu_tensor.bytes / n_experts) / (2 * n_ff_exp);
        const std::size_t dn_row_bytes = (dn_tensor.bytes / n_experts) / n_embd;

        std::vector<std::shared_ptr<const GgufWeights::HostExpertSlab>> gu_slices(
            n_active
        );
        std::vector<std::shared_ptr<const GgufWeights::HostExpertSlab>> dn_slices(
            n_active
        );
        weights_.read_or_cache_host_slices(
            l.gu_host, active_experts, gu_slices, cancel
        );
        weights_.read_or_cache_host_slices(
            l.dn_host, active_experts, dn_slices, cancel
        );

        const CpuMatvec gu_mv(gu_tensor.type, ffn_h, n_embd);
        Vec slot_out(total_missed * n_embd);

        if (n_active >= 24) {
            // Single-barrier expert-parallel path: each thread evaluates one active
            // expert across all its routed tokens in L1/L2 cache.
            weights_.parallel(n_active, [&](std::size_t ai) {
                if (cancel.load(std::memory_order_relaxed))
                    return;
                const unsigned e = active_experts[ai];
                const auto& rlist = exp_rows[e];
                const std::size_t m = rlist.size();
                const std::size_t slot_base = exp_slot_base[ai];
                Vec gate_buf(m * n_ff_exp);
                Vec up_buf(m * n_ff_exp);
                const std::byte* gu_ptr = gu_slices[ai]->data();
                gu_mv.run_rows(
                    gu_ptr, gu_row_bytes, 0, n_ff_exp, rlist, gate_buf.data(), n_ff_exp
                );
                gu_mv.run_rows(
                    gu_ptr,
                    gu_row_bytes,
                    n_ff_exp,
                    2 * n_ff_exp,
                    rlist,
                    up_buf.data(),
                    n_ff_exp
                );
                const std::size_t total_act = m * n_ff_exp;
                CpuMatvec::situ_activate(
                    gate_buf.data(),
                    up_buf.data(),
                    total_act,
                    situ_beta,
                    situ_linear_beta,
                    gate_buf.data()
                );
                const CpuMatvec dn_mv(dn_tensor.type, gate_buf, n_ff_exp);
                dn_mv.run(
                    dn_slices[ai]->data(),
                    dn_row_bytes,
                    0,
                    n_embd,
                    std::span(slot_out).subspan(slot_base * n_embd, m * n_embd),
                    n_embd
                );
            });
            need(!cancel.load(), "gguf_text_cancelled");
        } else {
            // Column-chunked path when few distinct experts are active (e.g. 2-4 rows),
            // keeping all CPU cores busy.
            Vec act(total_missed * n_ff_exp);
            constexpr std::size_t unit_cols = 64;
            constexpr std::size_t gu_units = (n_ff_exp + unit_cols - 1) / unit_cols;
            weights_.parallel(n_active * gu_units, [&](std::size_t u) {
                const std::size_t ai = u / gu_units;
                const std::size_t first = (u % gu_units) * unit_cols;
                const std::size_t end = std::min(first + unit_cols, n_ff_exp);
                const std::size_t len = end - first;
                const unsigned e = active_experts[ai];
                const auto& rlist = exp_rows[e];
                const std::size_t m = rlist.size();
                const std::size_t slot_base = exp_slot_base[ai];
                Vec g_buf(m * len);
                Vec u_buf(m * len);
                const std::byte* gu_ptr = gu_slices[ai]->data();
                gu_mv.run_rows(
                    gu_ptr, gu_row_bytes, first, end, rlist, g_buf.data(), len
                );
                gu_mv.run_rows(
                    gu_ptr,
                    gu_row_bytes,
                    n_ff_exp + first,
                    n_ff_exp + end,
                    rlist,
                    u_buf.data(),
                    len
                );
                for (std::size_t k = 0; k < m; ++k) {
                    float* dst = act.data() + (slot_base + k) * n_ff_exp + first;
                    const float* gp = g_buf.data() + k * len;
                    const float* up = u_buf.data() + k * len;
                    CpuMatvec::situ_activate(
                        gp, up, len, situ_beta, situ_linear_beta, dst
                    );
                }
            });
            need(!cancel.load(), "gguf_text_cancelled");
            std::vector<std::optional<CpuMatvec>> dn_mvs(n_active);
            weights_.parallel(n_active, [&](std::size_t ai) {
                const std::size_t m = exp_rows[active_experts[ai]].size();
                const std::size_t slot_base = exp_slot_base[ai];
                dn_mvs[ai].emplace(
                    dn_tensor.type,
                    std::span<const float>(act).subspan(
                        slot_base * n_ff_exp, m * n_ff_exp
                    ),
                    n_ff_exp
                );
            });
            constexpr std::size_t dn_units = (n_embd + unit_cols - 1) / unit_cols;
            weights_.parallel(n_active * dn_units, [&](std::size_t u) {
                const std::size_t ai = u / dn_units;
                const std::size_t first = (u % dn_units) * unit_cols;
                const std::size_t end = std::min(first + unit_cols, n_embd);
                const std::size_t m = exp_rows[active_experts[ai]].size();
                const std::size_t slot_base = exp_slot_base[ai];
                dn_mvs[ai]->run(
                    dn_slices[ai]->data(),
                    dn_row_bytes,
                    first,
                    end,
                    std::span(slot_out).subspan(slot_base * n_embd, m * n_embd),
                    n_embd
                );
            });
            need(!cancel.load(), "gguf_text_cancelled");
        }

        // Parallel weighted scatter per row + finite check.
        std::atomic<bool> nonfinite{false};
        weights_.parallel(rows, [&](std::size_t r) {
            float* dst = out.data() + r * n_embd;
            bool initialized = false;
            for (std::size_t k = 0; k < n_experts_used; ++k) {
                const std::size_t rk = r * n_experts_used + k;
                const std::int32_t sidx = rk_to_slot[rk];
                if (sidx < 0)
                    continue;
                const float w = row_weights[rk];
                const float* src = slot_out.data() + std::size_t(sidx) * n_embd;
                if (!initialized) {
                    for (std::size_t d = 0; d < n_embd; ++d)
                        dst[d] = w * src[d];
                    initialized = true;
                } else {
                    for (std::size_t d = 0; d < n_embd; ++d)
                        dst[d] += w * src[d];
                }
            }
            if (!initialized) {
                std::fill(dst, dst + n_embd, 0.0f);
            } else {
                for (std::size_t d = 0; d < n_embd; ++d) {
                    if (!std::isfinite(dst[d])) {
                        nonfinite.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            }
        });
        need(!nonfinite.load(std::memory_order_relaxed), "gguf_text_nonfinite");
        return true;
    }

    void read_host_expert(
        std::size_t phys_layer,
        std::size_t expert,
        bool is_down,
        std::span<std::byte> dst,
        const std::atomic_bool& cancel
    ) const {
        need(phys_layer < n_phys && expert < n_experts, "inkling_host_moe_shape");
        const auto& l = layers_[phys_layer];
        weights_.read_host_slice_into(
            is_down ? l.wffn_down : l.wffn_gate_up, expert, dst, cancel
        );
    }

    void read_host_experts_batch(
        std::size_t phys_layer,
        std::span<const unsigned> experts,
        bool is_down,
        std::byte* dst_base,
        std::size_t dst_stride,
        std::size_t expert_bytes,
        const std::atomic_bool& cancel
    ) const {
        need(phys_layer < n_phys, "inkling_host_moe_shape");
        if (experts.empty())
            return;
        const auto& l = layers_[phys_layer];
        const auto& handle = is_down ? l.dn_host : l.gu_host;
        std::vector<std::shared_ptr<const GgufWeights::HostExpertSlab>> slices(
            experts.size()
        );
        weights_.read_or_cache_host_slices(handle, experts, slices, cancel);
        auto copy_one = [&](std::size_t b) {
            need(slices[b]->size() == expert_bytes, "gguf_text_projection_shape");
            std::memcpy(dst_base + b * dst_stride, slices[b]->data(), expert_bytes);
        };
        if (experts.size() >= 2)
            weights_.parallel(experts.size(), copy_one);
        else
            copy_one(0);
    }

    std::shared_ptr<const void> pin_host_experts_batch(
        std::size_t phys_layer,
        std::span<const unsigned> experts,
        bool is_down,
        std::size_t expert_bytes,
        std::span<const std::byte*> out_ptrs,
        std::span<std::uint8_t> out_pinned,
        const std::atomic_bool& cancel
    ) const {
        need(
            phys_layer < n_phys && experts.size() == out_ptrs.size()
                && experts.size() == out_pinned.size(),
            "inkling_host_moe_shape"
        );
        if (experts.empty())
            return {};
        const auto& l = layers_[phys_layer];
        const auto& handle = is_down ? l.dn_host : l.gu_host;
        auto guard = std::make_shared<
            std::vector<std::shared_ptr<const GgufWeights::HostExpertSlab>>>(
            experts.size()
        );
        weights_.read_or_cache_host_slices(handle, experts, *guard, cancel);
        weights_.pin_host_slabs(*guard);
        for (std::size_t b = 0; b < experts.size(); ++b) {
            need((*guard)[b]->size() == expert_bytes, "gguf_text_projection_shape");
            out_ptrs[b] = (*guard)[b]->data();
            out_pinned[b] = (*guard)[b]->pinned ? 1u : 0u;
        }
        return guard;
    }

    std::unique_ptr<InklingGpuExecutor> try_create_gpu_executor() {
        InklingGpuModelDesc desc;
        desc.context = context_;
        desc.out_norm = out_norm_;
        desc.out_res_query = out_res_query_;
        desc.output_weight = weights_.describe_matrix("output.weight");
        std::size_t total_bytes = n_vocab_unpadded * desc.output_weight.row_bytes;
        std::size_t non_expert_bytes = total_bytes;

        auto bind_mat = [&](const std::string& name,
                            std::size_t expert = 0,
                            bool is_expert = false) {
            auto m = weights_.describe_matrix(name, expert);
            const std::size_t bytes = m.out * m.row_bytes;
            total_bytes += bytes;
            if (!is_expert)
                non_expert_bytes += bytes;
            return m;
        };

        desc.layers.resize(n_phys);
        for (std::size_t i = 0; i < n_phys; ++i) {
            const auto& src = layers_[i];
            auto& dst = desc.layers[i];
            dst.is_swa = src.is_swa;
            dst.has_attn_res = src.has_attn_res;
            dst.has_exp_bias = src.has_exp_bias;
            dst.attn_norm = src.attn_norm;
            dst.attn_q_inp_norm = src.attn_q_inp_norm;
            dst.attn_k_inp_norm = src.attn_k_inp_norm;
            dst.attn_v_inp_norm = src.attn_v_inp_norm;
            dst.attn_q_clip = src.attn_q_clip;
            dst.attn_rel_bias = src.attn_rel_bias;
            dst.attn_rel_clip = src.attn_rel_clip;
            for (std::size_t k = 0; k < n_conv; ++k) {
                dst.attn_k_conv[k] = src.attn_k_conv.tap[k];
                dst.attn_v_conv[k] = src.attn_v_conv.tap[k];
                dst.attn_post_conv[k] = src.attn_post_conv.tap[k];
                dst.ffn_post_conv[k] = src.ffn_post_conv.tap[k];
            }
            dst.attn_res_query = src.attn_res_query;
            dst.ffn_res_query = src.ffn_res_query;
            dst.ffn_norm = src.ffn_norm;
            dst.ffn_exp_probs_b = src.ffn_exp_probs_b;

            dst.wq = bind_mat(src.wq);
            dst.wk = bind_mat(src.wk);
            dst.wv = bind_mat(src.wv);
            dst.wo = bind_mat(src.wo);
            dst.wgate = bind_mat(src.wgate);
            dst.wrel = bind_mat(src.wrel);
            dst.wsink = bind_mat(src.wsink);
            if (!src.is_swa) {
                dst.wk_conv_proj = bind_mat(src.wk_conv_proj);
                dst.wv_conv_proj = bind_mat(src.wv_conv_proj);
            }
            dst.wffn_router = bind_mat(src.wffn_router);
            for (std::size_t e = 0; e < n_experts; ++e) {
                dst.wffn_gate_up[e] = bind_mat(src.wffn_gate_up, e, true);
                dst.wffn_down[e] = bind_mat(src.wffn_down, e, true);
            }
        }
        desc.loop_layers.resize(loop_core_len);
        for (std::size_t i = 0; i < loop_core_len; ++i) {
            const auto& src = loop_layers_[i];
            auto& dst = desc.loop_layers[i];
            dst.msg_query = src.msg_query;
            for (std::size_t c = 0; c < loop_ctrl_count; ++c) {
                dst.ctrl_down[c] = bind_mat(src.ctrl_down[c]);
                dst.ctrl_gain[c] = bind_mat(src.ctrl_gain[c]);
                dst.ctrl_forget[c] = bind_mat(src.ctrl_forget[c]);
            }
        }
        desc.total_matrix_bytes = total_bytes;
        desc.non_expert_bytes = non_expert_bytes;
        desc.host_moe_decode = [this](
                                   std::size_t phys_layer,
                                   std::span<const unsigned> experts,
                                   std::span<const float> exp_weights,
                                   std::span<const float> ffn_h,
                                   std::span<float> out,
                                   const std::atomic_bool& cancel
                               ) {
            return run_host_moe_decode(
                phys_layer, experts, exp_weights, ffn_h, out, cancel
            );
        };
        desc.host_moe_prefill = [this](
                                    std::size_t phys_layer,
                                    std::size_t rows,
                                    std::span<const unsigned> row_experts,
                                    std::span<const float> row_weights,
                                    std::span<const std::uint8_t> is_offloaded,
                                    std::span<const float> ffn_h,
                                    std::span<float> out,
                                    const std::atomic_bool& cancel
                                ) {
            return run_host_moe_prefill(
                phys_layer,
                rows,
                row_experts,
                row_weights,
                is_offloaded,
                ffn_h,
                out,
                cancel
            );
        };
        desc.host_read_expert = [this](
                                    std::size_t phys_layer,
                                    std::size_t expert,
                                    bool is_down,
                                    std::span<std::byte> dst,
                                    const std::atomic_bool& cancel
                                ) {
            read_host_expert(phys_layer, expert, is_down, dst, cancel);
        };
        desc.host_read_experts_batch = [this](
                                           std::size_t phys_layer,
                                           std::span<const unsigned> experts,
                                           bool is_down,
                                           std::byte* dst_base,
                                           std::size_t dst_stride,
                                           std::size_t expert_bytes,
                                           const std::atomic_bool& cancel
                                       ) {
            read_host_experts_batch(
                phys_layer, experts, is_down, dst_base, dst_stride, expert_bytes, cancel
            );
        };
        desc.host_pin_experts_batch = [this](
                                          std::size_t phys_layer,
                                          std::span<const unsigned> experts,
                                          bool is_down,
                                          std::size_t expert_bytes,
                                          std::span<const std::byte*> out_ptrs,
                                          std::span<std::uint8_t> out_pinned,
                                          const std::atomic_bool& cancel
                                      ) {
            return pin_host_experts_batch(
                phys_layer, experts, is_down, expert_bytes, out_ptrs, out_pinned, cancel
            );
        };
        if (mtp_.shard) {
            InklingMtpModelDesc mdesc{};
            mdesc.quantize_q8 = mtp_.quantize_q8;
            mdesc.max_draft_tokens = mtp_.max_draft_tokens;
            mdesc.fuse_alpha = mtp_.fuse_alpha;
            mdesc.mask_embed = mtp_.mask_embed;
            mdesc.norm_weight = mtp_.norm_weight;
            mdesc.markov_dflare_norm = mtp_.markov_dflare_norm;
            mdesc.rnn_proj_bias = mtp_.rnn_proj_bias;
            mdesc.hidden_out_weight = mtp_.hidden_out_weight;
            mdesc.hidden_out_bias = mtp_.hidden_out_bias;
            for (std::size_t il = 0; il < InklingMtpGeometry::n_layers; ++il) {
                mdesc.layers[il].dflare_norm = mtp_.layers[il].dflare_norm;
                mdesc.layers[il].input_layernorm = mtp_.layers[il].input_layernorm;
                mdesc.layers[il].post_attention_layernorm =
                    mtp_.layers[il].post_attention_layernorm;
                mdesc.layers[il].q_norm = mtp_.layers[il].q_norm;
                mdesc.layers[il].k_norm = mtp_.layers[il].k_norm;
                mdesc.layers[il].k_norm_ctx = mtp_.layers[il].k_norm_ctx;
            }
            auto shard = mtp_.shard;
            mdesc.read_raw_bf16 = [shard](
                                      std::string_view name,
                                      std::size_t byte_offset,
                                      std::span<std::byte> dst
                                  ) {
                shard->read_tensor(
                    name,
                    byte_offset,
                    std::span<std::uint8_t>(
                        reinterpret_cast<std::uint8_t*>(dst.data()), dst.size()
                    )
                );
            };
            desc.mtp = std::move(mdesc);
        }
        auto gpu = compute_.create_inkling_gpu(std::move(desc), weights_.cancel());
        if (gpu && gpu->is_hybrid()) {
            const Bytes pin_cap =
                std::min<Bytes>(weights_.ram_budget() / 2, 8ULL << 30);
            weights_.set_hybrid_pin_compute(&compute_, pin_cap);
        } else {
            weights_.set_hybrid_pin_compute(nullptr, 0);
        }
        return gpu;
    }

    struct HostMtpLayer {
        Vec dflare_norm;
        Vec input_layernorm;
        Vec post_attention_layernorm;
        Vec q_norm;
        Vec k_norm;
        Vec k_norm_ctx;
    };

    struct HostMtpWeights {
        std::shared_ptr<checkpoint::Shard> shard;
        bool quantize_q8 = true;
        std::size_t max_draft_tokens = InklingMtpGeometry::default_draft_tokens;
        std::array<
            std::array<float, InklingMtpGeometry::n_target_layers>,
            InklingMtpGeometry::n_layers + 1>
            fuse_alpha{};
        Vec mask_embed;
        Vec norm_weight;
        Vec markov_dflare_norm;
        Vec rnn_proj_bias;
        Vec hidden_out_weight;
        Vec hidden_out_bias;
        std::array<HostMtpLayer, InklingMtpGeometry::n_layers> layers{};
    };

    void load_optional_mtp() {
        using M = InklingMtpGeometry;
        if (const char* env = std::getenv("HIKARI_INKLING_MTP")) {
            const std::string_view v(env);
            if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF")
                return;
        }
        if (weights_.root().empty())
            return;
        const std::filesystem::path mtp_path =
            std::filesystem::path(weights_.root()) / "mtp.safetensors";
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(mtp_path, ec);
        if (ec || !std::filesystem::exists(st) || std::filesystem::is_symlink(st)
            || !std::filesystem::is_regular_file(st)) {
            return;
        }

        if (const char* bf16_env = std::getenv("HIKARI_INKLING_MTP_BF16")) {
            const std::string_view v(bf16_env);
            if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON")
                mtp_.quantize_q8 = false;
        }
        if (const char* n_env = std::getenv("HIKARI_INKLING_MTP_DRAFT_TOKENS")) {
            char* end = nullptr;
            const long parsed = std::strtol(n_env, &end, 10);
            if (end && *end == '\0' && parsed >= 1
                && parsed <= static_cast<long>(M::max_draft_tokens)) {
                mtp_.max_draft_tokens = static_cast<std::size_t>(parsed);
            }
        }

        auto budget = std::make_shared<checkpoint::MemoryBudget>(16ULL << 20);
        auto shard = std::make_shared<checkpoint::Shard>(
            weights_.root().c_str(), "mtp.safetensors", std::move(budget)
        );
        const auto specs = inkling_mtp_required_tensors();
        for (const auto& spec : specs) {
            const auto info = shard->tensor(spec.name);
            need(
                info.dtype == checkpoint::Dtype::bf16 && info.rank == spec.rank,
                "inkling_mtp_tensor_contract"
            );
            for (std::size_t d = 0; d < spec.rank; ++d) {
                need(info.shape[d] == spec.shape[d], "inkling_mtp_tensor_shape");
            }
        }

        auto read_f32 = [&](std::string_view name, std::size_t count) -> Vec {
            Vec out(count);
            shard->read_float_tensor(name, 0, out, weights_.cancel());
            for (float v : out)
                need(std::isfinite(v), "inkling_mtp_nonfinite_weight");
            return out;
        };

        const Vec raw_fuse =
            read_f32("fuse_weight", (M::n_layers + 1) * M::n_target_layers);
        mtp_.fuse_alpha = inkling_mtp_softmax_fuse_weights(raw_fuse);
        mtp_.mask_embed = read_f32("mask_embed", M::n_embd);
        mtp_.norm_weight = read_f32("norm.weight", M::n_embd);
        mtp_.markov_dflare_norm = read_f32("markov_head.dflare_norm.weight", M::n_embd);
        mtp_.rnn_proj_bias = read_f32("markov_head.rnn_proj.bias", M::rnn_out_dim);
        mtp_.hidden_out_weight =
            read_f32("markov_head.hidden_out.weight", M::n_embd * M::markov_rank);
        mtp_.hidden_out_bias = read_f32("markov_head.hidden_out.bias", M::n_embd);
        for (std::size_t il = 0; il < M::n_layers; ++il) {
            const std::string p = "layers." + std::to_string(il) + ".";
            auto& dst = mtp_.layers[il];
            dst.dflare_norm = read_f32(p + "dflare_norm.weight", M::n_embd);
            dst.input_layernorm = read_f32(p + "input_layernorm.weight", M::n_embd);
            dst.post_attention_layernorm =
                read_f32(p + "post_attention_layernorm.weight", M::n_embd);
            dst.q_norm = read_f32(p + "self_attn.q_norm.weight", M::head_dim);
            dst.k_norm = read_f32(p + "self_attn.k_norm.weight", M::head_dim);
            dst.k_norm_ctx = read_f32(p + "self_attn.k_norm_ctx.weight", M::head_dim);
        }
        mtp_.shard = std::move(shard);
    }

    std::optional<Qwen4MtpStepResult> run_mtp_step(
        unsigned input_token,
        std::size_t position,
        std::size_t n_max,
        float temperature,
        std::uint64_t rng_seed,
        float top_p,
        std::size_t top_k,
        const InklingMtpHostVerifyFn* host_verify
    ) {
        if (!gpu_ || !gpu_->supports_mtp() || n_max == 0 || position == 0
            || gpu_needs_upload_ || gpu_valid_tokens_ != position)
            return std::nullopt;
        const std::size_t eff_max = std::min(n_max, gpu_->max_mtp_draft_tokens());
        if (eff_max == 0 || position + 1 + eff_max > context_)
            return std::nullopt;
        if (!host_verify && temperature > 0.0f && top_k == 0 && top_p < 1.0f)
            return std::nullopt;

        const auto anchor_emb = embed_single_row(input_token);
        const InklingMtpEmbedFn embed_fn =
            [this](std::span<const unsigned> toks, std::span<float> dst) {
                need(dst.size() == toks.size() * n_embd, "inkling_mtp_embed_shape");
                for (std::size_t r = 0; r < toks.size(); ++r) {
                    const auto row = embed_single_row(toks[r]);
                    std::memcpy(
                        dst.data() + r * n_embd, row.data(), n_embd * sizeof(float)
                    );
                }
            };
        InklingMtpStepResult gpu_out{};
        if (!gpu_->step_mtp(
                input_token,
                anchor_emb,
                position,
                eff_max,
                temperature,
                rng_seed,
                top_p,
                top_k,
                embed_fn,
                host_verify,
                gpu_out,
                weights_.cancel()
            ))
            return std::nullopt;
        gpu_succeeded_once_ = true;
        gpu_valid_tokens_ = position + 1 + gpu_out.accepted;
        host_state_stale_ = true;
        Qwen4MtpStepResult out{};
        out.tokens = std::move(gpu_out.tokens);
        out.drafted = gpu_out.drafted;
        out.accepted = gpu_out.accepted;
        return out;
    }

    const GgufWeights& weights_;
    DenseCompute& compute_;
    std::size_t context_ = 0;

    Vec tok_norm_, out_norm_, out_res_query_;
    std::vector<PhysLayer> layers_;
    std::vector<LoopLayer> loop_layers_;
    std::vector<InklingLayerState> slots_;
    HostMtpWeights mtp_;

    static constexpr std::size_t kEmbedCacheSlots = 4096;

    struct EmbedCacheEntry {
        unsigned token = ~0u;
        std::array<float, n_embd> vec{};
    };

    std::vector<EmbedCacheEntry> embed_cache_;
    Vec decode_emb_buf_;
    std::size_t async_position_ = 0;

    void clear_gpu_executor() {
        if (gpu_) {
            gpu_->release_weights();
            gpu_.reset();
        }
        weights_.set_hybrid_pin_compute(nullptr, 0);
        weights_.clear_hybrid_host_cache();
        weights_.reset_placement();
        gpu_tried_ = false;
        gpu_succeeded_once_ = false;
        gpu_fallback_recoverable_ = false;
        host_state_stale_ = false;
        gpu_needs_upload_ = false;
        gpu_valid_tokens_ = 0;
    }

    void fall_back_to_strata() {
        if (host_state_stale_ && gpu_) {
            ensure_all_host_kv(context_);
            gpu_->sync_to_host(slots_, gpu_valid_tokens_, weights_.cancel());
            host_state_stale_ = false;
        }
        if (gpu_) {
            gpu_->release_weights();
            gpu_.reset();
        }
        weights_.set_hybrid_pin_compute(nullptr, 0);
        weights_.clear_hybrid_host_cache();
        weights_.reset_placement();
        gpu_valid_tokens_ = 0;
        gpu_needs_upload_ = false;
        if (gpu_succeeded_once_)
            gpu_fallback_recoverable_ = true;
    }

    bool gpu_tried_ = false;
    bool gpu_succeeded_once_ = false;
    bool gpu_fallback_recoverable_ = false;
    bool host_state_stale_ = false;
    bool gpu_needs_upload_ = false;
    std::size_t gpu_valid_tokens_ = 0;
    std::unique_ptr<InklingGpuExecutor> gpu_;
};
}  // namespace

void validate_inkling2_loop(const checkpoint::GgufMetadata& m) {
    validate_inkling2_metadata(m);
}

void validate_inkling2_loop(const checkpoint::GgufCheckpoint& c) {
    validate_inkling2_metadata(c);
}

void bind_inkling2_loop(GgufWeights& w) {
    validate_inkling2_loop(w.gguf());
    w.table("token_embd.weight", n_vocab_padded, n_embd);
    w.vector("token_embd_norm.weight", {n_embd});
    w.matrix("output.weight", n_vocab_padded, n_embd);
    w.vector("output_norm.weight", {n_embd});
    w.vector("output_res_query.weight", {n_embd});

    for (std::size_t i = 0; i < n_phys; ++i) {
        const bool swa = is_swa_phys(i);
        w.matrix(blk(i, "attn_q.weight"), n_embd_q, n_embd);
        w.matrix(blk(i, "attn_k.weight"), n_embd_k_gqa, n_embd);
        w.matrix(blk(i, "attn_v.weight"), n_embd_k_gqa, n_embd);
        w.matrix(blk(i, "attn_output.weight"), n_embd, n_embd_q);
        w.matrix(blk(i, "attn_gate.weight"), n_embd_q, n_embd);
        w.matrix(blk(i, "attn_rel.weight"), n_rel * n_heads, n_embd);
        w.matrix(blk(i, "attn_sink_proj.weight"), n_heads, n_embd);

        w.table(blk(i, "attn_q_clip.weight"), n_heads, head_dim);
        w.table(blk(i, "attn_rel_bias.weight"), n_rel_extent, n_rel);
        w.table(blk(i, "attn_rel_clip.weight"), n_heads, n_rel);

        w.table(blk(i, "attn_k_conv.weight"), n_embd_k_gqa, n_conv);
        w.table(blk(i, "attn_v_conv.weight"), n_embd_k_gqa, n_conv);
        w.table(blk(i, "attn_post_conv.weight"), n_embd, n_conv);
        w.table(blk(i, "ffn_post_conv.weight"), n_embd, n_conv);

        if (swa) {
            w.vector(blk(i, "attn_norm.weight"), {n_embd});
        } else {
            w.vector(blk(i, "attn_q_inp_norm.weight"), {n_embd});
            w.vector(blk(i, "attn_k_inp_norm.weight"), {n_embd});
            w.vector(blk(i, "attn_v_inp_norm.weight"), {n_embd});
            w.matrix(blk(i, "attn_k_conv_proj.weight"), n_conv * n_kv_heads, n_embd);
            w.matrix(blk(i, "attn_v_conv_proj.weight"), n_conv * n_kv_heads, n_embd);
        }

        if (i > 0)
            bind_small_2d_or_1d(
                w, blk(i, "attn_res_query.weight"), swa ? 1 : 3, n_embd
            );
        w.vector(blk(i, "ffn_res_query.weight"), {n_embd});
        w.vector(blk(i, "ffn_norm.weight"), {n_embd});
        w.matrix(blk(i, "ffn_gate_inp.weight"), n_experts, n_embd);

        const auto bias_name = blk(i, "exp_probs_b.bias");
        for (std::size_t t = 0; t < w.gguf().tensor_count(); ++t) {
            if (w.gguf().tensor_at(t).name == bias_name) {
                w.vector(bias_name, {n_experts});
                break;
            }
        }
        w.matrix(blk(i, "ffn_gate_up_exps.weight"), 2 * n_ff_exp, n_embd, n_experts);
        w.matrix(blk(i, "ffn_down_exps.weight"), n_embd, n_ff_exp, n_experts);
    }

    for (std::size_t ip = loop_start; ip < loop_end; ++ip) {
        w.table(blk(ip, "loop_msg_query.weight"), loop_ctrl_count, n_embd);
        for (std::size_t c = 0; c < loop_ctrl_count; ++c) {
            const std::string prefix = std::string("loop_") + ctrl_names[c] + "_ctrl_";
            w.matrix(
                blk(ip, (prefix + "down.weight").c_str()), loop_gate_rank, 2 * n_embd
            );
            w.matrix(blk(ip, (prefix + "gain.weight").c_str()), n_embd, loop_gate_rank);
            w.matrix(
                blk(ip, (prefix + "forget.weight").c_str()), n_embd, loop_gate_rank
            );
        }
    }
    w.finish();
}

std::size_t inkling2_loop_state_bytes(std::size_t context) {
    // Host KV state stays in FP16 (2 bytes/value) matching GPU KV mirrors;
    // short-convolution history remains F32.
    std::size_t kv_values = 0;
    std::size_t conv_floats = 0;
    for (std::size_t s = 0; s < n_slots; ++s) {
        const auto cap = slot_kv_capacity(s, context);
        kv_values += 2 * cap * n_embd_k_gqa;
        conv_floats += n_conv_hist * n_conv_channels;
    }
    return kv_values * sizeof(std::uint16_t) + conv_floats * sizeof(float);
}

std::size_t
inkling2_loop_device_state_bytes(std::size_t context, bool include_boundaries) {
    // Mirrored GPU KV caches use Q8_0 (1088 B/row per K/V half, ~47% smaller
    // than FP16); short-conv state, relative-position bias tables and small
    // resident layer params stay F32. Includes 2 bounded GPU boundary snapshots
    // (40 Q8_0 SWA windows + 48 conv states each) on the full-resident path for
    // zero-reupload prefix rewind; hybrid mode skips boundary snapshots to
    // maximize resident expert layers.
    std::size_t total = 0;
    for (std::size_t s = 0; s < n_slots; ++s) {
        const std::size_t cap =
            is_swa_phys(slot_phys(s)) ? 2 * slot_kv_capacity(s, context) : context;
        total += 2 * cap * InklingGeometry::kv_q8_row_bytes;
        total += n_conv_hist * n_conv_channels * sizeof(float);
    }
    if (include_boundaries)
        total +=
            InklingGeometry::n_gpu_boundary_slots * inkling_gpu_boundary_bytes(context);
    total += n_phys * n_rel_extent * n_rel * sizeof(float);
    total += 16ULL * 1024 * 1024;  // small layer params, pointer tables & step state
    return total;
}

std::unique_ptr<Model> inkling2_loop_model(
    const GgufWeights& weights,
    DenseCompute& compute,
    std::size_t context,
    std::uint32_t initial_variant_id
) {
    return std::make_unique<Inkling2LoopModel>(
        weights, compute, context, initial_variant_id
    );
}
}  // namespace kadan::text
