// Pure-CPU Qwen3.5-2B (`qwen35`) forward pass for Hikari Decisions.
// Implements 24 dense hybrid layers (18 Gated DeltaNet + 6 Gated Full Attention,
// interval 4) using packed quantized `CpuMatvec` kernels in host RAM with shared
// prefix checkpointing and sparse readout-row LM-head projection.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "cpu_matvec.hpp"
#include "gguf_model.hpp"
#include "kadan/gguf_quantization.hpp"

namespace kadan::text {
namespace {
constexpr std::size_t n_layers = 24;
constexpr std::size_t n_embd = 2048;
constexpr std::size_t n_ff = 6144;
constexpr std::size_t n_vocab = 248320;
constexpr std::size_t max_context = 262144;

// Gated Full Attention layers (every 4th layer: 3, 7, 11, 15, 19, 23).
constexpr std::size_t n_heads = 8;
constexpr std::size_t n_kv_heads = 2;
constexpr std::size_t head_dim = 256;
constexpr std::size_t n_embd_q = n_heads * head_dim;      // 2048
constexpr std::size_t n_embd_kv = n_kv_heads * head_dim;  // 512
constexpr std::size_t full_attn_interval = 4;
constexpr std::size_t rope_dim = 64;
constexpr float rope_base = 10000000.0f;
constexpr std::array<int, 4> rope_sections = {11, 11, 10, 0};

// Gated DeltaNet recurrent layers (18 layers: (il + 1) % 4 != 0).
constexpr std::size_t ssm_conv_kernel = 4;
constexpr std::size_t ssm_conv_hist = ssm_conv_kernel - 1;  // 3
constexpr std::size_t ssm_state_size = 128;
constexpr std::size_t ssm_k_heads = 16;
constexpr std::size_t ssm_v_heads = 16;
constexpr std::size_t ssm_key_dim = ssm_k_heads * ssm_state_size;           // 2048
constexpr std::size_t ssm_value_dim = ssm_v_heads * ssm_state_size;         // 2048
constexpr std::size_t ssm_conv_channels = 2 * ssm_key_dim + ssm_value_dim;  // 6144

constexpr float rms_eps = 1e-6f;
constexpr unsigned eos_im_end = 248046;
constexpr unsigned eos_endoftext = 248044;

constexpr bool is_recurrent_layer(std::size_t il) {
    return il < n_layers && ((il + 1) % full_attn_interval != 0);
}

std::string blk(std::size_t i, const char* suffix) {
    return "blk." + std::to_string(i) + "." + suffix;
}

bool close_to(double actual, double expected, double tol) {
    return std::isfinite(actual) && std::abs(actual - expected) <= tol;
}

template <class Metadata> void validate_qwen35_metadata(const Metadata& m) {
    need(m.string("general.architecture") == "qwen35", "gguf_text_architecture");
    need(
        m.integer("qwen35.block_count") == n_layers
            && m.integer("qwen35.context_length") == max_context
            && m.integer("qwen35.embedding_length") == n_embd
            && m.integer("qwen35.feed_forward_length") == n_ff,
        "gguf_text_metadata"
    );
    need(
        m.integer("qwen35.attention.head_count") == n_heads
            && m.integer("qwen35.attention.head_count_kv") == n_kv_heads
            && m.integer("qwen35.attention.key_length") == head_dim
            && m.integer("qwen35.attention.value_length") == head_dim
            && close_to(
                m.number("qwen35.attention.layer_norm_rms_epsilon"), rms_eps, 1e-8
            ),
        "gguf_text_metadata"
    );
    if (m.has("qwen35.full_attention_interval")) {
        need(
            m.integer("qwen35.full_attention_interval") == full_attn_interval,
            "gguf_text_metadata"
        );
    }
    need(
        m.integer("qwen35.rope.dimension_count") == rope_dim
            && close_to(m.number("qwen35.rope.freq_base"), rope_base, 1e2),
        "gguf_text_metadata"
    );
    const auto sections = m.integers("qwen35.rope.dimension_sections");
    need(sections.size() == 4, "gguf_text_metadata");
    for (std::size_t i = 0; i < 4; ++i)
        need(sections[i] == rope_sections[i], "gguf_text_metadata");
    need(
        m.integer("qwen35.ssm.conv_kernel") == ssm_conv_kernel
            && m.integer("qwen35.ssm.state_size") == ssm_state_size
            && m.integer("qwen35.ssm.group_count") == ssm_k_heads
            && m.integer("qwen35.ssm.time_step_rank") == ssm_v_heads
            && m.integer("qwen35.ssm.inner_size") == ssm_value_dim,
        "gguf_text_metadata"
    );
}

struct HostMatrix {
    std::string name;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::uint32_t type = 0;
    std::size_t row_bytes = 0;
    std::shared_ptr<const GgufWeights::HostExpertSlab> slab;
    Vec f32_fallback;
};

class Qwen35Model final : public Model {
public:
    Qwen35Model(const GgufWeights& weights, std::size_t context)
        : weights_(weights), context_(context) {
        need(context_ > 0 && context_ <= max_context, "gguf_text_context_bound");
        validate_qwen35_metadata(weights_.gguf());

        output_name_ = weights_.gguf().has("output.weight") ? "output.weight"
                                                            : "token_embd.weight";
        output_norm_ = weights_.read("output_norm.weight");

        // Pin all 24 layer weight matrices into host RAM via the hybrid cache
        // (total ~860 MiB for Qwen3.5-2B Q4_K_M; well inside the worker budget).
        layers_.resize(n_layers);
        for (std::size_t il = 0; il < n_layers; ++il) {
            weights_.check_cancel();
            auto& lp = layers_[il];
            lp.recurrent = is_recurrent_layer(il);
            lp.attn_norm = weights_.read(blk(il, "attn_norm.weight"));
            lp.post_attention_norm =
                weights_.read(blk(il, "post_attention_norm.weight"));
            if (lp.recurrent) {
                lp.attn_qkv =
                    load_matrix(blk(il, "attn_qkv.weight"), ssm_conv_channels, n_embd);
                lp.attn_gate =
                    load_matrix(blk(il, "attn_gate.weight"), ssm_value_dim, n_embd);
                lp.ssm_alpha =
                    load_matrix(blk(il, "ssm_alpha.weight"), ssm_v_heads, n_embd);
                lp.ssm_beta =
                    load_matrix(blk(il, "ssm_beta.weight"), ssm_v_heads, n_embd);
                lp.ssm_out =
                    load_matrix(blk(il, "ssm_out.weight"), n_embd, ssm_value_dim);
                lp.ssm_conv1d = weights_.decode(blk(il, "ssm_conv1d.weight"));
                lp.ssm_dt = weights_.read(blk(il, "ssm_dt.bias"));
                lp.ssm_a = weights_.read(blk(il, "ssm_a"));
                lp.ssm_norm = weights_.read(blk(il, "ssm_norm.weight"));
            } else {
                lp.attn_q = load_matrix(blk(il, "attn_q.weight"), 2 * n_embd_q, n_embd);
                lp.attn_k = load_matrix(blk(il, "attn_k.weight"), n_embd_kv, n_embd);
                lp.attn_v = load_matrix(blk(il, "attn_v.weight"), n_embd_kv, n_embd);
                lp.attn_output =
                    load_matrix(blk(il, "attn_output.weight"), n_embd, n_embd_q);
                lp.attn_q_norm = weights_.read(blk(il, "attn_q_norm.weight"));
                lp.attn_k_norm = weights_.read(blk(il, "attn_k_norm.weight"));
            }
            lp.ffn_gate = load_matrix(blk(il, "ffn_gate.weight"), n_ff, n_embd);
            lp.ffn_up = load_matrix(blk(il, "ffn_up.weight"), n_ff, n_embd);
            lp.ffn_down = load_matrix(blk(il, "ffn_down.weight"), n_embd, n_ff);
        }

        // Best-effort pin of token_embd.weight (~416 MiB) for zero-disk-I/O lookups.
        // Falls back transparently to pread / overlapped I/O if host budget is tight.
        const Bytes embd_bytes = weights_.table_bytes("token_embd.weight");
        if (embd_bytes > 0)
            (void)weights_.pin_table_in_ram("token_embd.weight", embd_bytes);

        allocate_state(state_);
    }

    std::size_t vocabulary() const override {
        return n_vocab;
    }

    bool eos(unsigned token) const override {
        return token == eos_im_end || token == eos_endoftext;
    }

    void reset() override {
        reset_state(state_);
    }

    ModelState take_state() override {
        ModelState out = std::move(state_);
        allocate_state(state_);
        return out;
    }

    void restore_state(ModelState next) override {
        need(next.layers.size() == n_layers, "gguf_text_state_shape");
        state_ = std::move(next);
    }

    Vec forward(
        std::span<const unsigned> tokens,
        std::size_t position,
        bool logits,
        const Progress& progress,
        std::span<const ImageSpan> /*images*/ = {}
    ) override {
        Vec last_hidden = run_backbone(tokens, position, progress);
        if (!logits || last_hidden.empty())
            return {};
        rms_norm(last_hidden, output_norm_, rms_eps);
        return project_output_all(last_hidden);
    }

    // Fast CPU single-pass decision evaluator: prefills the shared state prefix
    // once, snapshots the compact state, then for each question restores the
    // prefix, prefills only its short suffix, and computes dot products ONLY
    // for the sparse candidate readout token rows.
    std::optional<std::vector<std::vector<float>>> evaluate_decisions(
        std::span<const unsigned> shared_prefix,
        std::span<const std::span<const unsigned>> suffixes,
        std::span<const std::span<const std::uint32_t>> readout_ids
    ) override {
        need(suffixes.size() == readout_ids.size(), "qwen35_decision_shape");
        const Progress noop;
        reset_state(state_);

        ModelState prefix_snapshot;
        if (!shared_prefix.empty()) {
            (void)run_backbone(shared_prefix, 0, noop);
            if (suffixes.size() > 1)
                prefix_snapshot = compact_state(state_, shared_prefix.size(), context_);
        }

        std::vector<std::vector<float>> results;
        results.reserve(suffixes.size());
        Vec row_buf(n_embd);

        for (std::size_t q = 0; q < suffixes.size(); ++q) {
            weights_.check_cancel();
            if (q > 0) {
                if (!shared_prefix.empty()) {
                    reset_state(state_);
                    restore_compact_state(
                        prefix_snapshot, state_, shared_prefix.size(), context_
                    );
                } else {
                    reset_state(state_);
                }
            }
            Vec last_hidden;
            if (!suffixes[q].empty()) {
                last_hidden = run_backbone(suffixes[q], shared_prefix.size(), noop);
            } else {
                need(!shared_prefix.empty(), "qwen35_decision_empty_tokens");
                // Re-running is unreachable because shared_token_prefix_length is
                // strictly shorter than the shortest sequence.
                need(false, "qwen35_decision_empty_suffix");
            }
            rms_norm(last_hidden, output_norm_, rms_eps);

            const auto ids = readout_ids[q];
            std::vector<float> scores(ids.size(), 0.0f);
            for (std::size_t j = 0; j < ids.size(); ++j) {
                const std::uint32_t tid = ids[j];
                need(tid < n_vocab, "qwen35_decision_token_id");
                weights_.rows(output_name_, tid, row_buf);
                double dot = 0.0;
                for (std::size_t d = 0; d < n_embd; ++d)
                    dot += double(last_hidden[d]) * double(row_buf[d]);
                scores[j] = static_cast<float>(dot);
            }
            results.push_back(std::move(scores));
        }

        reset_state(state_);
        return results;
    }

private:
    struct LayerParams {
        bool recurrent = false;
        Vec attn_norm;
        Vec post_attention_norm;
        // DeltaNet
        HostMatrix attn_qkv;
        HostMatrix attn_gate;
        HostMatrix ssm_alpha;
        HostMatrix ssm_beta;
        HostMatrix ssm_out;
        Vec ssm_conv1d;
        Vec ssm_dt;
        Vec ssm_a;
        Vec ssm_norm;
        // Full attention
        HostMatrix attn_q;
        HostMatrix attn_k;
        HostMatrix attn_v;
        HostMatrix attn_output;
        Vec attn_q_norm;
        Vec attn_k_norm;
        // FFN
        HostMatrix ffn_gate;
        HostMatrix ffn_up;
        HostMatrix ffn_down;
    };

    HostMatrix
    load_matrix(const std::string& name, std::size_t rows, std::size_t cols) const {
        const auto handle = weights_.resolve_host_matrix(name, rows);
        HostMatrix m;
        m.name = name;
        m.rows = rows;
        m.cols = cols;
        m.type = handle.type;
        m.row_bytes = handle.row_bytes;
        if (CpuMatvec::supported(m.type, cols)) {
            m.slab = weights_.read_or_cache_host_slice(name, 0, weights_.cancel());
        } else {
            m.f32_fallback = weights_.decode(name);
        }
        return m;
    }

    Vec project_cpu(const HostMatrix& m, std::span<const float> input) const {
        need(input.size() % m.cols == 0, "qwen35_project_shape");
        const std::size_t n_rows_in = input.size() / m.cols;
        Vec out(n_rows_in * m.rows, 0.0f);
        if (!n_rows_in)
            return out;

        if (m.slab) {
            CpuMatvec mv(m.type, input, m.cols);
            constexpr std::size_t kChunk = 64;
            const std::size_t chunks = (m.rows + kChunk - 1) / kChunk;
            weights_.parallel(chunks, [&](std::size_t chunk) {
                const std::size_t first = chunk * kChunk;
                const std::size_t end = std::min(m.rows, first + kChunk);
                mv.run(m.slab->data(), m.row_bytes, first, end, out, m.rows);
            });
            return out;
        }

        // F32 fallback (e.g. if a tiny tensor is stored uncompressed).
        const float* w = m.f32_fallback.data();
        weights_.parallel(m.rows, [&](std::size_t r) {
            const float* wrow = w + r * m.cols;
            for (std::size_t t = 0; t < n_rows_in; ++t) {
                const float* xrow = input.data() + t * m.cols;
                double acc = 0.0;
                for (std::size_t c = 0; c < m.cols; ++c)
                    acc += double(xrow[c]) * double(wrow[c]);
                out[t * m.rows + r] = static_cast<float>(acc);
            }
        });
        return out;
    }

    Vec project_output_all(std::span<const float> hidden) const {
        Vec logits(n_vocab, 0.0f);
        constexpr std::size_t kChunk = 1024;
        const std::size_t chunks = (n_vocab + kChunk - 1) / kChunk;
        weights_.parallel(chunks, [&](std::size_t chunk) {
            const std::size_t first = chunk * kChunk;
            const std::size_t end = std::min(n_vocab, first + kChunk);
            const std::size_t count = end - first;
            Vec rows(count * n_embd);
            weights_.rows(output_name_, first, rows);
            for (std::size_t i = 0; i < count; ++i) {
                const float* w = rows.data() + i * n_embd;
                double dot = 0.0;
                for (std::size_t d = 0; d < n_embd; ++d)
                    dot += double(hidden[d]) * double(w[d]);
                logits[first + i] = static_cast<float>(dot);
            }
        });
        return logits;
    }

    void allocate_state(ModelState& st) const {
        st.layers.clear();
        st.layers.reserve(n_layers);
        for (std::size_t il = 0; il < n_layers; ++il) {
            if (is_recurrent_layer(il)) {
                Qwen4DeltaNetState dn;
                dn.conv.assign(ssm_conv_hist * ssm_conv_channels, 0.0f);
                dn.ssm.assign(ssm_v_heads * ssm_state_size * ssm_state_size, 0.0f);
                st.layers.emplace_back(std::move(dn));
            } else {
                AttentionState att;
                att.keys.assign(context_ * n_embd_kv, 0.0f);
                att.values.assign(context_ * n_embd_kv, 0.0f);
                st.layers.emplace_back(std::move(att));
            }
        }
    }

    static void reset_state(ModelState& st) {
        for (auto& layer : st.layers) {
            if (auto* dn = std::get_if<Qwen4DeltaNetState>(&layer)) {
                std::fill(dn->conv.begin(), dn->conv.end(), 0.0f);
                std::fill(dn->ssm.begin(), dn->ssm.end(), 0.0f);
            } else if (auto* att = std::get_if<AttentionState>(&layer)) {
                std::fill(att->keys.begin(), att->keys.end(), 0.0f);
                std::fill(att->values.begin(), att->values.end(), 0.0f);
            }
        }
    }

    Vec run_backbone(
        std::span<const unsigned> tokens, std::size_t position, const Progress& progress
    ) {
        const std::size_t n_tokens = tokens.size();
        if (n_tokens == 0)
            return {};
        need(position + n_tokens <= context_, "gguf_text_context_limit");

        // Gather input embeddings.
        Vec hidden(n_tokens * n_embd);
        for (std::size_t t = 0; t < n_tokens; ++t) {
            need(tokens[t] < n_vocab, "gguf_text_token_id");
            weights_.rows(
                "token_embd.weight",
                tokens[t],
                std::span<float>(hidden).subspan(t * n_embd, n_embd)
            );
        }

        const float attn_scale = 1.0f / std::sqrt(float(head_dim));
        const float gdn_q_scale = 1.0f / std::sqrt(float(ssm_state_size));

        for (std::size_t il = 0; il < n_layers; ++il) {
            weights_.check_cancel();
            const auto& lp = layers_[il];
            auto& st = state_.layers[il];

            Vec normed = hidden;
            rms_norm(normed, lp.attn_norm, rms_eps);

            Vec attn_out;
            if (lp.recurrent) {
                attn_out = run_deltanet_layer(
                    lp, std::get<Qwen4DeltaNetState>(st), normed, n_tokens, gdn_q_scale
                );
            } else {
                attn_out = run_full_attn_layer(
                    lp,
                    std::get<AttentionState>(st),
                    normed,
                    n_tokens,
                    position,
                    attn_scale
                );
            }

            for (std::size_t i = 0; i < hidden.size(); ++i)
                hidden[i] += attn_out[i];

            Vec ffn_in = hidden;
            rms_norm(ffn_in, lp.post_attention_norm, rms_eps);
            Vec gate = project_cpu(lp.ffn_gate, ffn_in);
            Vec up = project_cpu(lp.ffn_up, ffn_in);
            for (std::size_t i = 0; i < gate.size(); ++i)
                gate[i] = silu(gate[i]) * up[i];
            Vec ffn_out = project_cpu(lp.ffn_down, gate);
            for (std::size_t i = 0; i < hidden.size(); ++i)
                hidden[i] += ffn_out[i];

            if (progress)
                progress("layer", il + 1);
        }

        Vec last(n_embd);
        std::memcpy(
            last.data(), hidden.data() + (n_tokens - 1) * n_embd, n_embd * sizeof(float)
        );
        return last;
    }

    Vec run_deltanet_layer(
        const LayerParams& lp,
        Qwen4DeltaNetState& st,
        std::span<const float> normed,
        std::size_t n_tokens,
        float q_scale
    ) const {
        Vec qkv = project_cpu(lp.attn_qkv, normed);
        Vec z = project_cpu(lp.attn_gate, normed);
        Vec alpha_raw = project_cpu(lp.ssm_alpha, normed);
        Vec beta_raw = project_cpu(lp.ssm_beta, normed);

        // Causal depthwise 1D convolution (kernel=4) + SiLU.
        Vec conv_out(n_tokens * ssm_conv_channels, 0.0f);
        const float* conv_w = lp.ssm_conv1d.data();
        for (std::size_t t = 0; t < n_tokens; ++t) {
            const float* x_t = qkv.data() + t * ssm_conv_channels;
            float* y_t = conv_out.data() + t * ssm_conv_channels;
            for (std::size_t c = 0; c < ssm_conv_channels; ++c) {
                const float* w = conv_w + c * ssm_conv_kernel;
                const float h0 = st.conv[0 * ssm_conv_channels + c];
                const float h1 = st.conv[1 * ssm_conv_channels + c];
                const float h2 = st.conv[2 * ssm_conv_channels + c];
                const float cur = x_t[c];
                const float sum = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * cur;
                y_t[c] = silu(sum);
                st.conv[0 * ssm_conv_channels + c] = h1;
                st.conv[1 * ssm_conv_channels + c] = h2;
                st.conv[2 * ssm_conv_channels + c] = cur;
            }
        }

        // Gated delta rule recurrence across heads in parallel.
        Vec out(n_tokens * ssm_value_dim, 0.0f);
        for (std::size_t t = 0; t < n_tokens; ++t) {
            float* row = conv_out.data() + t * ssm_conv_channels;
            auto q_tok = std::span<float>(row, ssm_key_dim);
            auto k_tok = std::span<float>(row + ssm_key_dim, ssm_key_dim);
            const float* v_row = row + 2 * ssm_key_dim;

            l2_norm(q_tok, ssm_state_size, rms_eps);
            l2_norm(k_tok, ssm_state_size, rms_eps);
            for (float& qv : q_tok)
                qv *= q_scale;

            weights_.parallel(ssm_v_heads, [&](std::size_t hv) {
                const std::size_t hk = hv % ssm_k_heads;
                const float beta = sigmoid(beta_raw[t * ssm_v_heads + hv]);
                const float gate =
                    softplus(alpha_raw[t * ssm_v_heads + hv] + lp.ssm_dt[hv])
                    * lp.ssm_a[hv];
                const float decay = std::exp(gate);
                auto head_state = std::span<float>(st.ssm).subspan(
                    hv * ssm_state_size * ssm_state_size,
                    ssm_state_size * ssm_state_size
                );
                auto head_out = std::span<float>(out).subspan(
                    t * ssm_value_dim + hv * ssm_state_size, ssm_state_size
                );
                delta_rule(
                    head_state,
                    std::span<const float>(q_tok).subspan(
                        hk * ssm_state_size, ssm_state_size
                    ),
                    std::span<const float>(k_tok).subspan(
                        hk * ssm_state_size, ssm_state_size
                    ),
                    std::span<const float>(v_row + hv * ssm_state_size, ssm_state_size),
                    std::span<const float>(&decay, 1),
                    beta,
                    head_out
                );
                // Qwen 3.5 GDN uses RMSNorm * SiLU(z).
                rms_norm(head_out, lp.ssm_norm, rms_eps);
                const float* z_head =
                    z.data() + t * ssm_value_dim + hv * ssm_state_size;
                for (std::size_t d = 0; d < ssm_state_size; ++d)
                    head_out[d] *= silu(z_head[d]);
            });
        }

        return project_cpu(lp.ssm_out, out);
    }

    Vec run_full_attn_layer(
        const LayerParams& lp,
        AttentionState& st,
        std::span<const float> normed,
        std::size_t n_tokens,
        std::size_t position,
        float attn_scale
    ) const {
        Vec q_full =
            project_cpu(lp.attn_q, normed);  // [n_tokens, n_heads, 2 * head_dim]
        Vec k_cur = project_cpu(lp.attn_k, normed);  // [n_tokens, n_kv_heads, head_dim]
        Vec v_cur = project_cpu(lp.attn_v, normed);  // [n_tokens, n_kv_heads, head_dim]

        // De-interleave Q and output gate from [n_tokens, n_heads, 2 * head_dim].
        Vec q(n_tokens * n_embd_q);
        Vec gate(n_tokens * n_embd_q);
        for (std::size_t t = 0; t < n_tokens; ++t) {
            for (std::size_t h = 0; h < n_heads; ++h) {
                const float* src = q_full.data() + (t * n_heads + h) * (2 * head_dim);
                std::memcpy(
                    q.data() + (t * n_heads + h) * head_dim,
                    src,
                    head_dim * sizeof(float)
                );
                std::memcpy(
                    gate.data() + (t * n_heads + h) * head_dim,
                    src + head_dim,
                    head_dim * sizeof(float)
                );
            }
        }

        rms_norm(q, lp.attn_q_norm, rms_eps);
        rms_norm(k_cur, lp.attn_k_norm, rms_eps);

        for (std::size_t t = 0; t < n_tokens; ++t) {
            const std::size_t pos = position + t;
            rope(
                std::span<float>(q).subspan(t * n_embd_q, n_embd_q),
                head_dim,
                rope_dim,
                pos,
                rope_base
            );
            rope(
                std::span<float>(k_cur).subspan(t * n_embd_kv, n_embd_kv),
                head_dim,
                rope_dim,
                pos,
                rope_base
            );
        }

        // Write K/V into the layer KV cache.
        std::memcpy(
            st.keys.data() + position * n_embd_kv,
            k_cur.data(),
            n_tokens * n_embd_kv * sizeof(float)
        );
        std::memcpy(
            st.values.data() + position * n_embd_kv,
            v_cur.data(),
            n_tokens * n_embd_kv * sizeof(float)
        );

        // CPU causal grouped-query attention parallelized over (query_row, head).
        const std::size_t total_work = n_tokens * n_heads;
        const std::size_t group_size = n_heads / n_kv_heads;
        Vec pregate(n_tokens * n_embd_q, 0.0f);
        weights_.parallel(total_work, [&](std::size_t idx) {
            const std::size_t t = idx / n_heads;
            const std::size_t h = idx % n_heads;
            const std::size_t kv_h = h / group_size;
            const std::size_t visible = position + t + 1;
            const float* q_vec = q.data() + (t * n_heads + h) * head_dim;
            float* out_vec = pregate.data() + (t * n_heads + h) * head_dim;

            Vec scores(visible);
            float max_score = -std::numeric_limits<float>::infinity();
            for (std::size_t k_pos = 0; k_pos < visible; ++k_pos) {
                const float* k_vec =
                    st.keys.data() + k_pos * n_embd_kv + kv_h * head_dim;
                double dot = 0.0;
                for (std::size_t d = 0; d < head_dim; ++d)
                    dot += double(q_vec[d]) * double(k_vec[d]);
                const float s = static_cast<float>(dot) * attn_scale;
                scores[k_pos] = s;
                if (s > max_score)
                    max_score = s;
            }
            double denom = 0.0;
            for (std::size_t k_pos = 0; k_pos < visible; ++k_pos) {
                const float w = std::exp(scores[k_pos] - max_score);
                scores[k_pos] = w;
                denom += double(w);
            }
            const float inv_denom = denom > 0.0 ? float(1.0 / denom) : 0.0f;
            std::fill(out_vec, out_vec + head_dim, 0.0f);
            for (std::size_t k_pos = 0; k_pos < visible; ++k_pos) {
                const float w = scores[k_pos] * inv_denom;
                const float* v_vec =
                    st.values.data() + k_pos * n_embd_kv + kv_h * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d)
                    out_vec[d] += w * v_vec[d];
            }
            // Apply Qwen 3.5 sigmoid attention output gate.
            const float* g_vec = gate.data() + (t * n_heads + h) * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d)
                out_vec[d] *= sigmoid(g_vec[d]);
        });

        return project_cpu(lp.attn_output, pregate);
    }

    const GgufWeights& weights_;
    std::size_t context_ = 0;
    std::string output_name_;
    Vec output_norm_;
    std::vector<LayerParams> layers_;
    ModelState state_;
};
}  // namespace

void validate_qwen35(const checkpoint::GgufMetadata& metadata) {
    validate_qwen35_metadata(metadata);
}

void validate_qwen35(const checkpoint::GgufCheckpoint& checkpoint) {
    validate_qwen35_metadata(checkpoint);
}

void bind_qwen35(GgufWeights& weights) {
    validate_qwen35_metadata(weights.gguf());
    weights.table("token_embd.weight", n_vocab, n_embd);
    weights.vector("output_norm.weight", {n_embd});
    if (weights.gguf().has("output.weight"))
        weights.table("output.weight", n_vocab, n_embd);
    for (std::size_t il = 0; il < n_layers; ++il) {
        weights.vector(blk(il, "attn_norm.weight"), {n_embd});
        weights.vector(blk(il, "post_attention_norm.weight"), {n_embd});
        if (is_recurrent_layer(il)) {
            weights.table(blk(il, "attn_qkv.weight"), ssm_conv_channels, n_embd);
            weights.table(blk(il, "attn_gate.weight"), ssm_value_dim, n_embd);
            weights.table(blk(il, "ssm_alpha.weight"), ssm_v_heads, n_embd);
            weights.table(blk(il, "ssm_beta.weight"), ssm_v_heads, n_embd);
            weights.table(
                blk(il, "ssm_conv1d.weight"), ssm_conv_channels, ssm_conv_kernel
            );
            weights.vector(blk(il, "ssm_dt.bias"), {ssm_v_heads});
            weights.vector(blk(il, "ssm_a"), {ssm_v_heads});
            weights.vector(blk(il, "ssm_norm.weight"), {ssm_state_size});
            weights.table(blk(il, "ssm_out.weight"), n_embd, ssm_value_dim);
        } else {
            weights.table(blk(il, "attn_q.weight"), 2 * n_embd_q, n_embd);
            weights.table(blk(il, "attn_k.weight"), n_embd_kv, n_embd);
            weights.table(blk(il, "attn_v.weight"), n_embd_kv, n_embd);
            weights.vector(blk(il, "attn_q_norm.weight"), {head_dim});
            weights.vector(blk(il, "attn_k_norm.weight"), {head_dim});
            weights.table(blk(il, "attn_output.weight"), n_embd, n_embd_q);
        }
        weights.table(blk(il, "ffn_gate.weight"), n_ff, n_embd);
        weights.table(blk(il, "ffn_up.weight"), n_ff, n_embd);
        weights.table(blk(il, "ffn_down.weight"), n_embd, n_ff);
    }
    weights.finish();
}

std::size_t qwen35_state_bytes(std::size_t context) {
    need(context > 0 && context <= max_context, "gguf_text_context_bound");
    constexpr std::size_t recurrent_layers = 18;
    constexpr std::size_t full_layers = 6;
    const std::size_t per_recurrent = (ssm_conv_hist * ssm_conv_channels
                                       + ssm_v_heads * ssm_state_size * ssm_state_size)
                                      * sizeof(float);
    const std::size_t per_full = 2 * context * n_embd_kv * sizeof(float);
    return recurrent_layers * per_recurrent + full_layers * per_full;
}

std::unique_ptr<Model> qwen35_model(
    const GgufWeights& weights,
    DenseCompute* /*compute*/,
    std::size_t context,
    std::uint32_t /*initial_variant_id*/
) {
    return std::make_unique<Qwen35Model>(weights, context);
}
}  // namespace kadan::text
