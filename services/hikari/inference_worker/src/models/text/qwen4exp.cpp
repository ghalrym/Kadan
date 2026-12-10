#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "cpu_matvec.hpp"
#include "gguf_model.hpp"
#include "kadan/qwen4_gpu.hpp"

namespace kadan::text {
namespace {
constexpr std::size_t n_main_layers = 40;
constexpr std::size_t n_mtp_layers_max = 1;
constexpr std::size_t n_embd = 2048;
constexpr std::size_t hc_mult = 4;
constexpr std::size_t hc_dim = hc_mult * n_embd;  // 8192
constexpr std::size_t hc_low_rank = 256;
constexpr std::size_t n_vocab = 248320;
constexpr std::size_t max_context = 1048576;

// Qwen Sparse Attention (QSA) layers (every 4th layer: 3, 7, ..., 39; plus blk.40 MTP).
constexpr std::size_t n_heads = 16;
constexpr std::size_t n_kv_heads = 2;
constexpr std::size_t head_dim = 256;
constexpr std::size_t n_embd_q = n_heads * head_dim;      // 4096
constexpr std::size_t n_embd_kv = n_kv_heads * head_dim;  // 512
constexpr std::size_t full_attn_interval = 4;
constexpr std::size_t rope_dim = 64;
constexpr float rope_base = 10000000.0f;
constexpr std::array<int, 4> rope_sections = {11, 11, 10, 0};
constexpr std::size_t idx_heads = 4;
constexpr std::size_t idx_dim = 128;
constexpr std::size_t idx_top_k = 2048;
constexpr std::size_t idx_compress_ratio = 4;

// Gated DeltaNet recurrent layers (30 layers: il < 40 && (il + 1) % 4 != 0).
constexpr std::size_t ssm_conv_kernel = 4;
constexpr std::size_t ssm_conv_hist = ssm_conv_kernel - 1;  // 3
constexpr std::size_t ssm_state_size = 128;
constexpr std::size_t ssm_k_heads = 16;
constexpr std::size_t ssm_v_heads = 32;
constexpr std::size_t ssm_key_dim = ssm_k_heads * ssm_state_size;           // 2048
constexpr std::size_t ssm_value_dim = ssm_v_heads * ssm_state_size;         // 4096
constexpr std::size_t ssm_conv_channels = 2 * ssm_key_dim + ssm_value_dim;  // 8192

// 256-expert MoE + 1 sigmoid-gated shared expert.
constexpr std::size_t n_experts = 256;
constexpr std::size_t n_experts_used = 8;
constexpr std::size_t n_ff_exp = 512;
constexpr std::size_t n_ff_shexp = 512;

// Engram / Per-Layer N-gram Embeddings (blk.1).
constexpr std::size_t ple_layer = 1;
constexpr std::size_t ple_ngram_size = 3;
constexpr std::size_t ple_heads_per_ngram = 8;
constexpr std::size_t ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram;  // 16
constexpr std::size_t ple_head_dim = 128;
constexpr std::size_t ple_emb_dim = ple_n_heads * ple_head_dim;  // 2048
constexpr std::size_t ple_conv_kernel = 4;
constexpr std::size_t ple_conv_hist = (ple_conv_kernel - 1) * ple_ngram_size;  // 9

constexpr float rms_eps = 1e-6f;
constexpr unsigned default_eos_im_end = 248046;
constexpr unsigned default_eos_endoftext = 248044;
[[maybe_unused]] constexpr unsigned default_ple_image_token = 248056;

constexpr bool is_recurrent_layer(std::size_t il) {
    return il < n_main_layers && ((il + 1) % full_attn_interval != 0);
}

constexpr bool is_ple_layer(std::size_t il) {
    return il == ple_layer;
}

std::string blk(std::size_t i, const char* suffix) {
    return "blk." + std::to_string(i) + "." + suffix;
}

bool close_to(double actual, double expected, double tol) {
    return std::isfinite(actual) && std::abs(actual - expected) <= tol;
}

template <class Metadata>
Qwen4PleHashSpec
validate_qwen4exp_metadata(const Metadata& m, std::size_t* out_block_count = nullptr) {
    need(m.string("general.architecture") == "qwen4exp", "gguf_text_architecture");
    const std::size_t block_count = m.integer("qwen4exp.block_count");
    const std::size_t nextn =
        m.has("qwen4exp.nextn_predict_layers")
            ? std::size_t(m.integer("qwen4exp.nextn_predict_layers"))
            : 0;
    need(
        nextn <= n_mtp_layers_max && block_count == n_main_layers + nextn,
        "gguf_text_metadata"
    );
    if (out_block_count)
        *out_block_count = block_count;

    need(
        m.integer("qwen4exp.context_length") == max_context
            && m.integer("qwen4exp.embedding_length") == n_embd,
        "gguf_text_metadata"
    );
    need(
        m.integer("qwen4exp.attention.head_count") == n_heads
            && m.integer("qwen4exp.attention.head_count_kv") == n_kv_heads
            && m.integer("qwen4exp.attention.key_length") == head_dim
            && m.integer("qwen4exp.attention.value_length") == head_dim
            && close_to(
                m.number("qwen4exp.attention.layer_norm_rms_epsilon"), rms_eps, 1e-8
            ),
        "gguf_text_metadata"
    );
    if (m.has("qwen4exp.full_attention_interval")) {
        need(
            m.integer("qwen4exp.full_attention_interval") == full_attn_interval,
            "gguf_text_metadata"
        );
    }
    need(
        m.integer("qwen4exp.rope.dimension_count") == rope_dim
            && close_to(m.number("qwen4exp.rope.freq_base"), rope_base, 1e2),
        "gguf_text_metadata"
    );
    const auto sections = m.integers("qwen4exp.rope.dimension_sections");
    need(sections.size() == 4, "gguf_text_metadata");
    for (std::size_t i = 0; i < 4; ++i)
        need(sections[i] == rope_sections[i], "gguf_text_metadata");

    need(
        m.integer("qwen4exp.expert_count") == n_experts
            && m.integer("qwen4exp.expert_used_count") == n_experts_used
            && m.integer("qwen4exp.expert_feed_forward_length") == n_ff_exp
            && m.integer("qwen4exp.expert_shared_feed_forward_length") == n_ff_shexp,
        "gguf_text_metadata"
    );
    need(
        m.integer("qwen4exp.ssm.conv_kernel") == ssm_conv_kernel
            && m.integer("qwen4exp.ssm.state_size") == ssm_state_size
            && m.integer("qwen4exp.ssm.group_count") == ssm_k_heads
            && m.integer("qwen4exp.ssm.time_step_rank") == ssm_v_heads
            && m.integer("qwen4exp.ssm.inner_size") == ssm_value_dim,
        "gguf_text_metadata"
    );
    need(
        m.integer("qwen4exp.hyper_connection.count") == hc_mult
            && m.integer("qwen4exp.hyper_connection.low_rank") == hc_low_rank,
        "gguf_text_metadata"
    );
    need(
        m.integer("qwen4exp.attention.indexer.head_count") == idx_heads
            && m.integer("qwen4exp.attention.indexer.key_length") == idx_dim
            && m.integer("qwen4exp.attention.indexer.top_k") == idx_top_k,
        "gguf_text_metadata"
    );
    if (m.has("qwen4exp.attention.recurrent_layers")) {
        const auto recr = m.booleans("qwen4exp.attention.recurrent_layers");
        need(recr.size() == block_count, "gguf_text_metadata");
        for (std::size_t il = 0; il < block_count; ++il)
            need(recr[il] == is_recurrent_layer(il), "gguf_text_metadata");
    }
    if (m.has("qwen4exp.attention.compress_ratios")) {
        const auto ratios = m.integers("qwen4exp.attention.compress_ratios");
        need(ratios.size() == block_count, "gguf_text_metadata");
        for (std::size_t il = 0; il < block_count; ++il) {
            const std::int64_t expected =
                is_recurrent_layer(il) ? 0 : std::int64_t(idx_compress_ratio);
            need(ratios[il] == expected, "gguf_text_metadata");
        }
    }

    const auto ple_layers = m.integers("qwen4exp.ple.layers");
    need(
        ple_layers.size() == 1 && ple_layers[0] == std::int64_t(ple_layer),
        "gguf_text_metadata"
    );
    need(
        m.integer("qwen4exp.ple.ngram_size") == ple_ngram_size
            && m.integer("qwen4exp.ple.heads_per_ngram") == ple_heads_per_ngram
            && m.integer("qwen4exp.ple.conv_kernel") == ple_conv_kernel
            && m.integer("qwen4exp.embedding_length_per_layer_input") == ple_head_dim,
        "gguf_text_metadata"
    );

    Qwen4PleHashSpec spec;
    spec.ngram_size = ple_ngram_size;
    spec.heads_per_ngram = ple_heads_per_ngram;
    const auto eos_id = m.integer("qwen4exp.ple.eos_token_id");
    need(eos_id < n_vocab, "gguf_text_metadata");
    spec.eos_token_id = static_cast<std::uint32_t>(eos_id);
    if (m.has("qwen4exp.ple.image_token_id")) {
        const auto img_id = m.integer("qwen4exp.ple.image_token_id");
        need(img_id < n_vocab, "gguf_text_metadata");
        spec.image_token_id = static_cast<std::uint32_t>(img_id);
    } else {
        spec.image_token_id = spec.eos_token_id;
    }

    const auto mults = m.integers("qwen4exp.ple.layer_multipliers");
    need(mults.size() == ple_ngram_size, "gguf_text_metadata");
    for (std::size_t i = 0; i < ple_ngram_size; ++i) {
        need(mults[i] > 0, "gguf_text_metadata");
        spec.multipliers[i] = static_cast<std::uint64_t>(mults[i]);
    }
    const auto offsets = m.integers("qwen4exp.ple.head_offsets");
    const auto vocabs = m.integers("qwen4exp.ple.head_vocab_sizes");
    need(
        offsets.size() == ple_n_heads && vocabs.size() == ple_n_heads,
        "gguf_text_metadata"
    );
    for (std::size_t h = 0; h < ple_n_heads; ++h) {
        need(
            offsets[h] >= 0 && vocabs[h] > 0
                && offsets[h] <= std::numeric_limits<std::int32_t>::max()
                && vocabs[h] <= std::numeric_limits<std::int32_t>::max()
                && offsets[h] + vocabs[h] <= std::numeric_limits<std::int32_t>::max(),
            "gguf_text_metadata"
        );
        spec.head_offsets[h] = static_cast<std::uint32_t>(offsets[h]);
        spec.head_vocab_sizes[h] = static_cast<std::uint32_t>(vocabs[h]);
    }
    return spec;
}

void bind_hc_norm(GgufWeights& w, const std::string& name) {
    const auto& t = w.gguf().tensor(name);
    if (t.rank == 1)
        w.vector(name, {hc_dim});
    else
        w.vector(name, {n_embd, hc_mult});
}

void bind_merged_or_pair(
    GgufWeights& w,
    const std::string& merged,
    const std::string& a,
    const std::string& b,
    std::size_t cols,
    std::size_t rows_a,
    std::size_t rows_b
) {
    if (w.gguf().has_tensor(merged)) {
        w.matrix(merged, rows_a + rows_b, cols);
    } else {
        w.matrix(a, rows_a, cols);
        w.matrix(b, rows_b, cols);
    }
}

void bind_layer_tensors(GgufWeights& w, std::size_t il) {
    bind_hc_norm(w, blk(il, "hc_attn_norm.weight"));
    w.matrix(blk(il, "hc_attn_up.weight"), hc_dim, hc_low_rank);
    bind_merged_or_pair(
        w,
        blk(il, "hc_attn_down_inject.weight"),
        blk(il, "hc_attn_down.weight"),
        blk(il, "hc_attn_inject.weight"),
        hc_dim,
        hc_low_rank,
        hc_mult
    );
    bind_hc_norm(w, blk(il, "hc_ffn_norm.weight"));
    w.matrix(blk(il, "hc_ffn_up.weight"), hc_dim, hc_low_rank);
    bind_merged_or_pair(
        w,
        blk(il, "hc_ffn_down_inject.weight"),
        blk(il, "hc_ffn_down.weight"),
        blk(il, "hc_ffn_inject.weight"),
        hc_dim,
        hc_low_rank,
        hc_mult
    );

    if (is_recurrent_layer(il)) {
        bind_merged_or_pair(
            w,
            blk(il, "attn_qkv_gate.weight"),
            blk(il, "attn_qkv.weight"),
            blk(il, "attn_gate.weight"),
            n_embd,
            ssm_conv_channels,
            ssm_value_dim
        );
        w.table(blk(il, "ssm_conv1d.weight"), ssm_conv_channels, ssm_conv_kernel);
        w.vector(blk(il, "ssm_dt.bias"), {ssm_v_heads});
        w.vector(blk(il, "ssm_a"), {ssm_v_heads});
        bind_merged_or_pair(
            w,
            blk(il, "ssm_beta_alpha.weight"),
            blk(il, "ssm_beta.weight"),
            blk(il, "ssm_alpha.weight"),
            n_embd,
            ssm_v_heads,
            ssm_v_heads
        );
        w.vector(blk(il, "ssm_norm.weight"), {ssm_state_size});
        w.matrix(blk(il, "ssm_out.weight"), n_embd, ssm_value_dim);
    } else {
        w.matrix(blk(il, "attn_q.weight"), n_embd_q * 2, n_embd);
        w.matrix(blk(il, "attn_k.weight"), n_embd_kv, n_embd);
        w.matrix(blk(il, "attn_v.weight"), n_embd_kv, n_embd);
        w.matrix(blk(il, "attn_output.weight"), n_embd, n_embd_q);
        w.vector(blk(il, "attn_q_norm.weight"), {head_dim});
        w.vector(blk(il, "attn_k_norm.weight"), {head_dim});
        w.matrix(blk(il, "indexer.q_proj.weight"), idx_heads * idx_dim, n_embd);
        w.matrix(blk(il, "indexer.k_proj.weight"), idx_dim, n_embd);
        w.vector(blk(il, "indexer.q_norm.weight"), {idx_dim});
        w.vector(blk(il, "indexer.k_norm.weight"), {idx_dim});
    }

    if (is_ple_layer(il)) {
        w.matrix(blk(il, "ple_key.weight"), hc_dim, n_embd);
        w.matrix(blk(il, "ple_value.weight"), n_embd, n_embd);
        bind_hc_norm(w, blk(il, "ple_norm_key.weight"));
        bind_hc_norm(w, blk(il, "ple_norm_query.weight"));
        bind_hc_norm(w, blk(il, "ple_norm_conv.weight"));
        w.table(blk(il, "ple_conv1d.weight"), hc_dim, ple_conv_kernel);
    }

    w.matrix(blk(il, "ffn_gate_inp.weight"), n_experts, n_embd);
    if (w.gguf().has_tensor(blk(il, "ffn_gate_up_exps.weight"))) {
        w.matrix(blk(il, "ffn_gate_up_exps.weight"), 2 * n_ff_exp, n_embd, n_experts);
    } else {
        w.matrix(blk(il, "ffn_gate_exps.weight"), n_ff_exp, n_embd, n_experts);
        w.matrix(blk(il, "ffn_up_exps.weight"), n_ff_exp, n_embd, n_experts);
    }
    w.matrix(blk(il, "ffn_down_exps.weight"), n_embd, n_ff_exp, n_experts);
    w.vector(blk(il, "ffn_gate_inp_shexp.weight"), {n_embd});
    w.matrix(blk(il, "ffn_gate_shexp.weight"), n_ff_shexp, n_embd);
    w.matrix(blk(il, "ffn_up_shexp.weight"), n_ff_shexp, n_embd);
    w.matrix(blk(il, "ffn_down_shexp.weight"), n_embd, n_ff_shexp);
}

// Grouped RMSNorm over `hc_mult` streams of `n_embd` per token.
void grouped_rms_norm_hc(
    std::span<const float> x,
    std::span<const float> gamma,
    std::size_t rows,
    std::span<float> out
) {
    need(
        x.size() == rows * hc_dim && gamma.size() == hc_dim && out.size() == x.size(),
        "qwen4exp_norm_shape"
    );
    for (std::size_t t = 0; t < rows; ++t) {
        for (std::size_t s = 0; s < hc_mult; ++s) {
            const float* src = x.data() + t * hc_dim + s * n_embd;
            const float* w = gamma.data() + s * n_embd;
            float* dst = out.data() + t * hc_dim + s * n_embd;
            double sum = 0.0;
            for (std::size_t d = 0; d < n_embd; ++d)
                sum += double(src[d]) * src[d];
            const float scale = 1.0f / std::sqrt(float(sum / double(n_embd)) + rms_eps);
            for (std::size_t d = 0; d < n_embd; ++d)
                dst[d] = src[d] * scale * w[d];
        }
    }
}

void hc_combine_in_place(
    std::span<float> residual,
    std::span<const float> block_out,
    std::span<const float> inject,
    std::size_t rows
) {
    need(
        residual.size() == rows * hc_dim && block_out.size() == rows * n_embd
            && inject.size() == rows * hc_mult,
        "qwen4exp_hc_combine_shape"
    );
    for (std::size_t t = 0; t < rows; ++t) {
        const float* b = block_out.data() + t * n_embd;
        for (std::size_t s = 0; s < hc_mult; ++s) {
            const float w = 2.0f * sigmoid(inject[t * hc_mult + s]);
            float* r = residual.data() + t * hc_dim + s * n_embd;
            for (std::size_t d = 0; d < n_embd; ++d)
                r[d] += w * b[d];
        }
    }
}

void causal_depthwise_conv1d(
    std::span<float> history,
    std::span<const float> input,
    std::span<const float> weight,
    std::size_t rows,
    std::size_t channels,
    std::size_t kernel,
    std::size_t dilation,
    std::span<float> output
) {
    const std::size_t hist_len = (kernel - 1) * dilation;
    need(
        history.size() == hist_len * channels && input.size() == rows * channels
            && weight.size() == channels * kernel && output.size() == rows * channels,
        "qwen4exp_conv1d_shape"
    );
    Vec padded((hist_len + rows) * channels);
    std::copy(history.begin(), history.end(), padded.begin());
    std::copy(
        input.begin(), input.end(), padded.begin() + std::ptrdiff_t(history.size())
    );
    for (std::size_t t = 0; t < rows; ++t) {
        float* dst = output.data() + t * channels;
        for (std::size_t c = 0; c < channels; ++c) {
            const float* w = weight.data() + c * kernel;
            float acc = 0.0f;
            for (std::size_t k = 0; k < kernel; ++k)
                acc += w[k] * padded[(t + k * dilation) * channels + c];
            dst[c] = acc;
        }
    }
    const auto tail = padded.begin() + std::ptrdiff_t(rows * channels);
    std::copy(tail, padded.end(), history.begin());
}

class Qwen4ExpModel final : public Model {
public:
    Qwen4ExpModel(
        const GgufWeights& weights, DenseCompute& compute, std::size_t context
    )
        : weights_(weights), compute_(compute), context_(context) {
        need(context_ > 0 && context_ <= max_context, "qwen4exp_context_bound");
        const auto& gguf = weights_.gguf();
        ple_spec_ = validate_qwen4exp_metadata(gguf, &block_count_);
        eos_primary_ = gguf.has("tokenizer.ggml.eos_token_id")
                           ? unsigned(gguf.integer("tokenizer.ggml.eos_token_id"))
                           : default_eos_im_end;
        eos_ple_ = ple_spec_.eos_token_id;
        expert_weight_scale_ = gguf.has("qwen4exp.expert_weights_scale")
                                   ? float(gguf.number("qwen4exp.expert_weights_scale"))
                                   : 1.0f;
        output_name_ =
            gguf.has_tensor("output.weight") ? "output.weight" : "token_embd.weight";
        has_ple_table_ = gguf.has_tensor("per_layer_token_embd.weight");
        if (gguf.has_tensor("per_layer_token_embd.scale")) {
            const auto s = weights_.read("per_layer_token_embd.scale");
            ple_scale_ = s.empty() ? 1.0f : s[0];
        }

        // Compute backbone-only device weight footprint (excludes companion PLE
        // table and token_embd table so VRAM planning never reserves for them).
        device_weight_bytes_ = 0;
        for (std::size_t i = 0; i < gguf.tensor_count(); ++i) {
            const auto& t = gguf.tensor_at(i);
            if (t.name == "per_layer_token_embd.weight"
                || t.name == "token_embd.weight")
                continue;
            device_weight_bytes_ += t.bytes;
        }

        // Pin companion Engram/PLE table in host RAM only when RAM budget has
        // enough spare room (leaving at least half of RAM budget for offloaded
        // routed experts when hybrid spilling is active, or pinning whole table
        // when the budget comfortably covers it).
        if (has_ple_table_) {
            const Bytes ple_bytes = weights_.table_bytes("per_layer_token_embd.weight");
            if (weights_.ram_budget() >= ple_bytes)
                (void)weights_.pin_table_in_ram(
                    "per_layer_token_embd.weight", weights_.ram_budget()
                );
        }

        // Load small host-resident F32/F16 parameters for the 40 main layers.
        output_hc_norm_ = weights_.read("output_hc_norm.weight");
        layers_.resize(n_main_layers);
        for (std::size_t il = 0; il < n_main_layers; ++il) {
            load_layer_params(il, layers_[il]);
            resolve_layer_host_moe(il, layers_[il]);
        }
        if (block_count_ > n_main_layers) {
            const std::size_t mtp_il = n_main_layers;
            mtp_enorm_ = weights_.read(blk(mtp_il, "nextn.enorm.weight"));
            mtp_hnorm_ = weights_.read(blk(mtp_il, "nextn.hnorm.weight"));
            mtp_hc_head_norm_ = weights_.read(blk(mtp_il, "nextn.hc_head_norm.weight"));
            load_layer_params(mtp_il, mtp_layer_);
        }
        allocate_state();
    }

    ~Qwen4ExpModel() override {
        clear_gpu_executor();
    }

    std::size_t vocabulary() const override {
        return n_vocab;
    }

    bool eos(unsigned token) const override {
        return token == eos_primary_ || token == eos_ple_ || token == default_eos_im_end
               || token == default_eos_endoftext;
    }

    std::size_t device_state_bytes() const override {
        return qwen4exp_device_state_bytes(
            context_, block_count_ > n_main_layers, Qwen4Geometry::default_mtp_draft_len
        );
    }

    std::size_t hybrid_device_state_bytes() const override {
        return qwen4exp_device_state_bytes(
            context_, block_count_ > n_main_layers, Qwen4Geometry::hybrid_mtp_draft_len
        );
    }

    Bytes device_weight_bytes() const override {
        return device_weight_bytes_;
    }

    bool has_gpu_executor() const override {
        return gpu_ != nullptr;
    }

    void release_device_executors() override {
        clear_gpu_executor();
    }

    void prepare_prefill(std::size_t total_tokens) override {
        if (total_tokens == 0 || total_tokens > context_)
            return;
        if (auto* gpu = ensure_gpu()) {
            gpu->prepare_prefill(
                total_tokens, gpu_valid_tokens_ == 0, weights_.cancel()
            );
        }
    }

    void reset() override {
        for (auto& layer : state_.layers) {
            std::visit(
                [](auto& s) {
                    using T = std::decay_t<decltype(s)>;
                    if constexpr (std::is_same_v<T, Qwen4DeltaNetState>) {
                        std::fill(s.conv.begin(), s.conv.end(), 0.0f);
                        std::fill(s.ssm.begin(), s.ssm.end(), 0.0f);
                        std::fill(s.ple_conv.begin(), s.ple_conv.end(), 0.0f);
                    } else if constexpr (std::is_same_v<T, Qwen4QsaState>) {
                        std::fill(s.keys.begin(), s.keys.end(), std::uint16_t{0});
                        std::fill(s.values.begin(), s.values.end(), std::uint16_t{0});
                        std::fill(
                            s.indexer_k_raw.begin(),
                            s.indexer_k_raw.end(),
                            std::uint16_t{0}
                        );
                        std::fill(
                            s.indexer_k_pooled.begin(),
                            s.indexer_k_pooled.end(),
                            std::uint16_t{0}
                        );
                    } else if constexpr (std::is_same_v<T, Qwen4TokenHistoryState>) {
                        s = Qwen4TokenHistoryState{};
                    }
                },
                layer
            );
        }
        gpu_valid_tokens_ = 0;
        gpu_state_dirty_ = false;
        gpu_boundary_tokens_ = {0, 0};
        gpu_boundary_tag_ = {0, 0};
        if (gpu_)
            gpu_->reset(weights_.cancel());
    }

    ModelState take_state() override {
        if (gpu_ && !gpu_state_dirty_ && gpu_valid_tokens_ > 0)
            gpu_->sync_to_host(state_, gpu_valid_tokens_, weights_.cancel());
        ModelState out = std::move(state_);
        allocate_state();
        gpu_valid_tokens_ = 0;
        gpu_state_dirty_ = false;
        gpu_boundary_tokens_ = {0, 0};
        gpu_boundary_tag_ = {0, 0};
        if (gpu_)
            gpu_->reset(weights_.cancel());
        return out;
    }

    ModelState snapshot_state(std::size_t tokens, std::size_t context) override {
        if (gpu_ && !gpu_state_dirty_ && tokens > 0)
            gpu_->sync_to_host(state_, tokens, weights_.cancel());
        return compact_state(state_, tokens, context);
    }

    void restore_state(ModelState incoming) override {
        need(incoming.layers.size() == n_main_layers + 1, "qwen4exp_state_layers");
        for (std::size_t il = 0; il < n_main_layers; ++il) {
            if (is_recurrent_layer(il)) {
                need(
                    std::holds_alternative<Qwen4DeltaNetState>(incoming.layers[il]),
                    "qwen4exp_state_type"
                );
                const auto& d = std::get<Qwen4DeltaNetState>(incoming.layers[il]);
                need(
                    d.conv.size() == ssm_conv_hist * ssm_conv_channels
                        && d.ssm.size() == ssm_v_heads * ssm_state_size * ssm_state_size
                        && d.ple_conv.size()
                               == (is_ple_layer(il) ? ple_conv_hist * hc_dim : 0),
                    "qwen4exp_state_shape"
                );
            } else {
                need(
                    std::holds_alternative<Qwen4QsaState>(incoming.layers[il]),
                    "qwen4exp_state_type"
                );
                const auto& q = std::get<Qwen4QsaState>(incoming.layers[il]);
                need(
                    q.compress_ratio == idx_compress_ratio
                        && q.keys.size() == context_ * n_embd_kv
                        && q.values.size() == context_ * n_embd_kv
                        && q.indexer_k_raw.size() == context_ * idx_dim
                        && q.indexer_k_pooled.size()
                               == (context_ / idx_compress_ratio) * idx_dim,
                    "qwen4exp_state_shape"
                );
            }
        }
        need(
            std::holds_alternative<Qwen4TokenHistoryState>(
                incoming.layers[n_main_layers]
            ),
            "qwen4exp_state_type"
        );
        state_ = std::move(incoming);
        gpu_valid_tokens_ = context_;
        gpu_state_dirty_ = true;
    }

    bool restore_compact_state_direct(
        const ModelState& compact, std::size_t positions
    ) override {
        restore_compact_state(compact, state_, positions, context_);
        gpu_valid_tokens_ = positions;
        if (gpu_) {
            gpu_->sync_from_host(state_, positions, weights_.cancel());
            gpu_state_dirty_ = false;
        } else {
            gpu_state_dirty_ = true;
        }
        return true;
    }

    void save_gpu_boundary(
        unsigned slot_idx, std::size_t tokens, std::uint64_t cache_tag_id
    ) override {
        if (!gpu_ || gpu_state_dirty_ || gpu_valid_tokens_ != tokens || !tokens
            || slot_idx >= 2u)
            return;
        gpu_->save_boundary(slot_idx, tokens, cache_tag_id, weights_.cancel());
        gpu_boundary_history_[slot_idx] =
            std::get<Qwen4TokenHistoryState>(state_.layers[n_main_layers]);
        gpu_boundary_tokens_[slot_idx] = tokens;
        gpu_boundary_tag_[slot_idx] = cache_tag_id;
    }

    bool try_rewind_gpu_boundary(
        unsigned slot_idx, std::size_t boundary_tokens, std::uint64_t cache_tag_id
    ) override {
        if (!gpu_ || gpu_state_dirty_ || !boundary_tokens || slot_idx >= 2u
            || gpu_valid_tokens_ < boundary_tokens
            || gpu_boundary_tokens_[slot_idx] != boundary_tokens
            || gpu_boundary_tag_[slot_idx] != cache_tag_id)
            return false;
        if (!gpu_->restore_boundary(
                slot_idx, boundary_tokens, cache_tag_id, weights_.cancel()
            ))
            return false;
        state_.layers[n_main_layers] = gpu_boundary_history_[slot_idx];
        gpu_valid_tokens_ = boundary_tokens;
        return true;
    }

    Vec forward(
        std::span<const unsigned> tokens,
        std::size_t position,
        bool logits,
        const Progress& progress,
        std::span<const ImageSpan> images
    ) override {
        if (auto* gpu = ensure_gpu()) {
            need(
                !tokens.empty() && position <= context_
                    && tokens.size() <= context_ - position,
                "qwen4exp_position"
            );
            sync_gpu_state_if_needed(position);
            auto [mrope, start_delta] =
                build_mrope_and_advance(position, tokens.size(), images);
            auto [emb, ple] = gather_embeddings_and_ple(tokens, position, images);
            Vec out_logits(logits ? n_vocab : 0);
            if (tokens.size() == 1 && logits && mrope.empty()) {
                gpu->step_logits(
                    tokens[0],
                    emb,
                    ple,
                    position,
                    out_logits,
                    weights_.cancel(),
                    start_delta
                );
            } else {
                (void)gpu->prefill(
                    tokens,
                    emb,
                    ple,
                    position,
                    out_logits,
                    false,
                    weights_.cancel(),
                    mrope,
                    start_delta
                );
            }
            gpu_valid_tokens_ = std::max(gpu_valid_tokens_, position + tokens.size());
            if (progress)
                progress("layer", n_main_layers);
            return out_logits;
        }
        const Vec final_hidden =
            forward_hidden(tokens, position, logits, progress, images);
        if (!logits)
            return {};
        return weights_.project(compute_, output_name_, final_hidden);
    }

    std::optional<unsigned> forward_argmax(
        std::span<const unsigned> tokens,
        std::size_t position,
        const Progress& progress,
        std::span<const ImageSpan> images
    ) override {
        auto* gpu = ensure_gpu();
        if (!gpu)
            return std::nullopt;
        need(
            !tokens.empty() && position <= context_
                && tokens.size() <= context_ - position,
            "qwen4exp_position"
        );
        sync_gpu_state_if_needed(position);
        auto [mrope, start_delta] =
            build_mrope_and_advance(position, tokens.size(), images);
        auto [emb, ple] = gather_embeddings_and_ple(tokens, position, images);
        unsigned winner = 0;
        if (tokens.size() == 1 && mrope.empty()) {
            winner = gpu->step_greedy(
                tokens[0], emb, ple, position, weights_.cancel(), start_delta
            );
        } else {
            winner = gpu->prefill(
                tokens,
                emb,
                ple,
                position,
                {},
                true,
                weights_.cancel(),
                mrope,
                start_delta
            );
        }
        gpu_valid_tokens_ = std::max(gpu_valid_tokens_, position + tokens.size());
        if (progress)
            progress("layer", n_main_layers);
        return winner;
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
        if (tokens.size() != 1)
            return std::nullopt;
        if (top_k > kQwen4MaxGpuTopK || (top_k == 0 && top_p < 1.0f))
            return std::nullopt;
        auto* gpu = ensure_gpu();
        if (!gpu)
            return std::nullopt;
        need(position < context_, "qwen4exp_position");
        sync_gpu_state_if_needed(position);
        const auto [mrope, start_delta] = build_mrope_and_advance(position, 1, {});
        (void)mrope;
        auto [emb, ple] = gather_embeddings_and_ple(tokens, position, {});
        const unsigned winner = gpu->step_sample(
            tokens[0],
            emb,
            ple,
            position,
            temperature,
            rng_seed,
            weights_.cancel(),
            start_delta,
            top_p,
            top_k
        );
        gpu_valid_tokens_ = std::max(gpu_valid_tokens_, position + 1);
        if (progress)
            progress("layer", n_main_layers);
        return winner;
    }

    bool supports_mtp() const noexcept override {
        return gpu_ && gpu_->supports_mtp();
    }

    std::size_t mtp_draft_limit() const noexcept override {
        return gpu_ ? gpu_->mtp_draft_limit() : 0;
    }

    Qwen4MtpStats mtp_stats() const noexcept override {
        return gpu_ ? gpu_->mtp_stats() : Qwen4MtpStats{};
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
        auto* gpu = ensure_gpu();
        if (!gpu || !gpu->supports_mtp() || n_max == 0
            || position + 1 + n_max > context_)
            return std::nullopt;
        if (temperature > 0.0f
            && (top_k > kQwen4MaxGpuTopK || (top_k == 0 && top_p < 1.0f)))
            return std::nullopt;
        need(input_token < n_vocab, "qwen4exp_token_range");
        sync_gpu_state_if_needed(position);

        // Snapshot Engram 3-gram token history before speculative verification so
        // partial acceptance commits the exact accepted prefix (bit-identical to
        // sequential single-token decoding).
        auto& live_hist =
            std::get<Qwen4TokenHistoryState>(state_.layers[n_main_layers]);
        const Qwen4TokenHistoryState saved_hist = live_hist;

        Vec input_emb(n_embd);
        weights_.rows("token_embd.weight", input_token, input_emb);

        Vec input_ple;
        if (has_ple_table_) {
            Qwen4TokenHistoryState one_hist = saved_hist;
            const std::array<unsigned, 1> one_tok{input_token};
            const auto row_indices =
                qwen4exp_ple_row_indices(ple_spec_, one_tok, {}, &one_hist);
            input_ple.resize(ple_emb_dim);
            weights_.gather_rows("per_layer_token_embd.weight", row_indices, input_ple);
            if (ple_scale_ != 1.0f) {
                for (float& v : input_ple)
                    v *= ple_scale_;
            }
        }

        auto ple_gather_fn = [&](std::span<const unsigned> batch_tokens,
                                 std::span<float> out_ple) {
            if (!has_ple_table_)
                return;
            Qwen4TokenHistoryState batch_hist = saved_hist;
            const auto row_indices =
                qwen4exp_ple_row_indices(ple_spec_, batch_tokens, {}, &batch_hist);
            weights_.gather_rows("per_layer_token_embd.weight", row_indices, out_ple);
            if (ple_scale_ != 1.0f) {
                for (float& v : out_ple)
                    v *= ple_scale_;
            }
        };

        const std::uint32_t rope_delta = position == 0 ? 0u : saved_hist.rope_delta;
        auto res = gpu->step_mtp(
            input_token,
            input_emb,
            input_ple,
            position,
            n_max,
            temperature,
            rng_seed,
            std::move(ple_gather_fn),
            weights_.cancel(),
            rope_delta,
            top_p,
            top_k
        );
        if (!res)
            return std::nullopt;

        // Commit exact accepted prefix [input_token, tokens[0..accepted-1]] to
        // Engram token history (tokens[accepted] is the newly predicted next token).
        std::vector<unsigned> committed;
        committed.reserve(1 + res->accepted);
        committed.push_back(input_token);
        for (std::size_t i = 0; i < res->accepted; ++i)
            committed.push_back(res->tokens[i]);
        Qwen4TokenHistoryState committed_hist = saved_hist;
        (void)qwen4exp_ple_row_indices(ple_spec_, committed, {}, &committed_hist);
        live_hist = committed_hist;
        gpu_valid_tokens_ = std::max(gpu_valid_tokens_, position + 1 + res->accepted);
        return res;
    }

    // Isolated single-forward-pass decision evaluation preserving live chat
    // state and projecting only the sparse candidate readout rows.
    std::optional<std::vector<std::vector<float>>> evaluate_decisions(
        std::span<const unsigned> shared_prefix,
        std::span<const std::span<const unsigned>> suffixes,
        std::span<const std::span<const std::uint32_t>> readout_ids
    ) override {
        if (suffixes.empty() || suffixes.size() != readout_ids.size())
            return std::nullopt;
        for (std::size_t i = 0; i < suffixes.size(); ++i) {
            if (suffixes[i].empty() || readout_ids[i].empty())
                return std::nullopt;
            if (shared_prefix.size() + suffixes[i].size() > context_)
                return std::nullopt;
            for (std::uint32_t id : readout_ids[i])
                need(id < n_vocab, "qwen4exp_decision_token_range");
        }
        if (auto* gpu = ensure_gpu()) {
            Qwen4TokenHistoryState prefix_hist{};
            Vec shared_emb;
            Vec shared_ple;
            if (!shared_prefix.empty()) {
                auto [se, sp] =
                    gather_embeddings_and_ple(shared_prefix, 0, {}, &prefix_hist);
                shared_emb = std::move(se);
                shared_ple = std::move(sp);
            }
            std::vector<Vec> suffix_embs;
            std::vector<Vec> suffix_ples;
            suffix_embs.reserve(suffixes.size());
            suffix_ples.reserve(suffixes.size());
            for (std::size_t i = 0; i < suffixes.size(); ++i) {
                Qwen4TokenHistoryState branch_hist = prefix_hist;
                auto [se, sp] = gather_embeddings_and_ple(
                    suffixes[i], shared_prefix.size(), {}, &branch_hist
                );
                suffix_embs.push_back(std::move(se));
                suffix_ples.push_back(std::move(sp));
            }
            if (auto res = gpu->evaluate_decisions(
                    shared_emb,
                    shared_ple,
                    suffix_embs,
                    suffix_ples,
                    readout_ids,
                    weights_.cancel()
                )) {
                return res;
            }
        }
        ModelState saved = take_state();

        struct RestoreGuard {
            Qwen4ExpModel* self;
            ModelState* saved;

            ~RestoreGuard() {
                if (self && saved)
                    self->restore_state(std::move(*saved));
            }
        } guard{this, &saved};

        reset();
        if (!shared_prefix.empty())
            (void)forward_hidden(shared_prefix, 0, false, {}, {});
        const ModelState prefix_snapshot =
            shared_prefix.empty()
                ? ModelState{}
                : compact_state(state_, shared_prefix.size(), context_);

        std::vector<std::vector<float>> results;
        results.reserve(suffixes.size());
        for (std::size_t i = 0; i < suffixes.size(); ++i) {
            weights_.check_cancel();
            if (i > 0) {
                reset();
                if (!shared_prefix.empty())
                    restore_compact_state(
                        prefix_snapshot, state_, shared_prefix.size(), context_
                    );
            }
            const Vec hidden =
                forward_hidden(suffixes[i], shared_prefix.size(), true, {}, {});
            const auto ids = readout_ids[i];
            std::vector<std::uint64_t> row_idx(ids.size());
            for (std::size_t j = 0; j < ids.size(); ++j) {
                need(ids[j] < n_vocab, "qwen4exp_decision_token_range");
                row_idx[j] = ids[j];
            }
            Vec out_rows(ids.size() * n_embd);
            weights_.gather_rows(output_name_, row_idx, out_rows);
            std::vector<float> scores(ids.size());
            for (std::size_t j = 0; j < ids.size(); ++j) {
                double dot = 0.0;
                const float* w = out_rows.data() + j * n_embd;
                for (std::size_t d = 0; d < n_embd; ++d)
                    dot += double(hidden[d]) * double(w[d]);
                scores[j] = float(dot);
            }
            results.push_back(std::move(scores));
        }
        return results;
    }

private:
    struct LayerParams {
        bool recurrent = false;
        bool has_ple = false;
        bool merged_hc_attn = false;
        bool merged_hc_ffn = false;
        bool merged_qkv_gate = false;
        bool merged_beta_alpha = false;
        bool merged_gate_up_exps = false;
        Vec hc_attn_norm;
        Vec hc_ffn_norm;
        Vec ffn_gate_inp_shexp;
        // DeltaNet
        Vec ssm_conv1d;
        Vec ssm_dt;
        Vec ssm_a;
        Vec ssm_norm;
        // QSA
        Vec attn_q_norm;
        Vec attn_k_norm;
        Vec idx_q_norm;
        Vec idx_k_norm;
        // PLE (blk.1)
        Vec ple_norm_key;
        Vec ple_norm_query;
        Vec ple_norm_conv;
        Vec ple_conv1d;
        // Host hybrid MoE handles
        GgufWeights::HostMatrixHandle gate_up_host;
        GgufWeights::HostMatrixHandle gate_host;
        GgufWeights::HostMatrixHandle up_host;
        GgufWeights::HostMatrixHandle down_host;
        bool host_moe_supported = false;
        std::size_t gate_in_bytes = 0;
        std::size_t up_in_bytes = 0;
        std::size_t down_in_bytes = 0;
    };

    void load_layer_params(std::size_t il, LayerParams& lp) const {
        const auto& gguf = weights_.gguf();
        lp.recurrent = is_recurrent_layer(il);
        lp.has_ple = is_ple_layer(il);
        lp.merged_hc_attn = gguf.has_tensor(blk(il, "hc_attn_down_inject.weight"));
        lp.merged_hc_ffn = gguf.has_tensor(blk(il, "hc_ffn_down_inject.weight"));
        lp.merged_gate_up_exps = gguf.has_tensor(blk(il, "ffn_gate_up_exps.weight"));
        lp.hc_attn_norm = weights_.read(blk(il, "hc_attn_norm.weight"));
        lp.hc_ffn_norm = weights_.read(blk(il, "hc_ffn_norm.weight"));
        lp.ffn_gate_inp_shexp = weights_.read(blk(il, "ffn_gate_inp_shexp.weight"));
        if (lp.recurrent) {
            lp.merged_qkv_gate = gguf.has_tensor(blk(il, "attn_qkv_gate.weight"));
            lp.merged_beta_alpha = gguf.has_tensor(blk(il, "ssm_beta_alpha.weight"));
            lp.ssm_conv1d = weights_.decode(blk(il, "ssm_conv1d.weight"));
            lp.ssm_dt = weights_.read(blk(il, "ssm_dt.bias"));
            lp.ssm_a = weights_.read(blk(il, "ssm_a"));
            lp.ssm_norm = weights_.read(blk(il, "ssm_norm.weight"));
        } else {
            lp.attn_q_norm = weights_.read(blk(il, "attn_q_norm.weight"));
            lp.attn_k_norm = weights_.read(blk(il, "attn_k_norm.weight"));
            lp.idx_q_norm = weights_.read(blk(il, "indexer.q_norm.weight"));
            lp.idx_k_norm = weights_.read(blk(il, "indexer.k_norm.weight"));
        }
        if (lp.has_ple) {
            lp.ple_norm_key = weights_.read(blk(il, "ple_norm_key.weight"));
            lp.ple_norm_query = weights_.read(blk(il, "ple_norm_query.weight"));
            lp.ple_norm_conv = weights_.read(blk(il, "ple_norm_conv.weight"));
            lp.ple_conv1d = weights_.decode(blk(il, "ple_conv1d.weight"));
        }
    }

    void resolve_layer_host_moe(std::size_t il, LayerParams& lp) const {
        lp.down_host =
            weights_.resolve_host_matrix(blk(il, "ffn_down_exps.weight"), n_embd);
        if (lp.merged_gate_up_exps) {
            lp.gate_up_host = weights_.resolve_host_matrix(
                blk(il, "ffn_gate_up_exps.weight"), 2 * n_ff_exp
            );
            lp.host_moe_supported =
                lp.gate_up_host.entry && lp.down_host.entry
                && CpuMatvec::supported(lp.gate_up_host.type, n_embd)
                && CpuMatvec::supported(lp.down_host.type, n_ff_exp);
            if (lp.host_moe_supported) {
                lp.gate_in_bytes =
                    CpuMatvec::input_row_bytes(lp.gate_up_host.type, n_embd);
                lp.down_in_bytes =
                    CpuMatvec::input_row_bytes(lp.down_host.type, n_ff_exp);
            }
        } else {
            lp.gate_host =
                weights_.resolve_host_matrix(blk(il, "ffn_gate_exps.weight"), n_ff_exp);
            lp.up_host =
                weights_.resolve_host_matrix(blk(il, "ffn_up_exps.weight"), n_ff_exp);
            lp.host_moe_supported =
                lp.gate_host.entry && lp.up_host.entry && lp.down_host.entry
                && CpuMatvec::supported(lp.gate_host.type, n_embd)
                && CpuMatvec::supported(lp.up_host.type, n_embd)
                && CpuMatvec::supported(lp.down_host.type, n_ff_exp);
            if (lp.host_moe_supported) {
                lp.gate_in_bytes =
                    CpuMatvec::input_row_bytes(lp.gate_host.type, n_embd);
                lp.up_in_bytes = CpuMatvec::input_row_bytes(lp.up_host.type, n_embd);
                lp.down_in_bytes =
                    CpuMatvec::input_row_bytes(lp.down_host.type, n_ff_exp);
            }
        }
    }

    static Qwen4MatrixDesc to_qwen4_matrix(const InklingMatrixDesc& m) {
        Qwen4MatrixDesc out;
        out.identity = m.identity;
        out.in = m.in;
        out.out = m.out;
        out.row_bytes = m.row_bytes;
        out.encoding = m.encoding;
        out.source = m.source;
        return out;
    }

    std::pair<std::vector<Qwen4MropePos>, std::uint32_t> build_mrope_and_advance(
        std::size_t position, std::size_t rows, std::span<const ImageSpan> images
    ) {
        auto& tok_hist = std::get<Qwen4TokenHistoryState>(state_.layers[n_main_layers]);
        const std::uint32_t start_delta = position == 0 ? 0u : tok_hist.rope_delta;
        std::vector<Qwen4ImageGridSpan> grid_spans;
        grid_spans.reserve(images.size());
        bool any_grid = false;
        for (const auto& s : images) {
            if (s.tokens > 0 && s.grid_w > 0 && s.grid_h > 0
                && s.grid_w * s.grid_h == s.tokens) {
                grid_spans.push_back({s.offset, s.tokens, s.grid_w, s.grid_h});
                any_grid = true;
            }
        }
        if (!any_grid) {
            tok_hist.rope_delta = start_delta;
            return {{}, start_delta};
        }
        std::uint32_t new_delta = start_delta;
        auto coords = qwen4_build_mrope_positions(
            position, rows, start_delta, grid_spans, new_delta
        );
        tok_hist.rope_delta = new_delta;
        return {std::move(coords), start_delta};
    }

    std::pair<Vec, Vec> gather_embeddings_and_ple(
        std::span<const unsigned> tokens,
        std::size_t position,
        std::span<const ImageSpan> images,
        Qwen4TokenHistoryState* hist_override = nullptr
    ) {
        const std::size_t rows = tokens.size();
        Vec emb(rows * n_embd);
        std::vector<std::uint8_t> is_image_tok(rows, 0);
        for (std::size_t t = 0; t < rows; ++t) {
            need(tokens[t] < n_vocab, "qwen4exp_token_range");
            weights_.rows(
                "token_embd.weight",
                tokens[t],
                std::span<float>(emb).subspan(t * n_embd, n_embd)
            );
        }
        for (const auto& span : images) {
            if (span.tokens == 0)
                continue;
            need(span.embeddings.size() == span.tokens * n_embd, "qwen4exp_image_span");
            const std::size_t begin = std::max(position, span.offset);
            const std::size_t end =
                std::min(position + rows, span.offset + span.tokens);
            for (std::size_t p = begin; p < end; ++p) {
                const std::size_t t = p - position;
                const std::size_t img_i = p - span.offset;
                std::memcpy(
                    emb.data() + t * n_embd,
                    span.embeddings.data() + img_i * n_embd,
                    n_embd * sizeof(float)
                );
                is_image_tok[t] = 1;
            }
        }

        Vec ple_emb;
        if (has_ple_table_) {
            auto* tok_hist =
                hist_override
                    ? hist_override
                    : &std::get<Qwen4TokenHistoryState>(state_.layers[n_main_layers]);
            const auto row_indices =
                qwen4exp_ple_row_indices(ple_spec_, tokens, is_image_tok, tok_hist);
            ple_emb.resize(rows * ple_emb_dim);
            weights_.gather_rows("per_layer_token_embd.weight", row_indices, ple_emb);
            if (ple_scale_ != 1.0f) {
                for (float& v : ple_emb)
                    v *= ple_scale_;
            }
        }
        return {std::move(emb), std::move(ple_emb)};
    }

    void sync_gpu_state_if_needed(std::size_t position) {
        if (!gpu_ || !gpu_state_dirty_)
            return;
        const std::size_t valid = std::min(gpu_valid_tokens_, position);
        gpu_->sync_from_host(state_, valid, weights_.cancel());
        gpu_state_dirty_ = false;
    }

    void read_host_expert(
        std::size_t il,
        std::size_t expert,
        int which,
        std::span<std::byte> dst,
        const std::atomic_bool& cancel
    ) const {
        need(il < n_main_layers && expert < n_experts, "qwen4exp_host_expert_range");
        const auto& lp = layers_[il];
        std::string name;
        if (which == 0)
            name = lp.merged_gate_up_exps ? blk(il, "ffn_gate_up_exps.weight")
                                          : blk(il, "ffn_gate_exps.weight");
        else if (which == 1)
            name = blk(il, "ffn_up_exps.weight");
        else
            name = blk(il, "ffn_down_exps.weight");
        weights_.read_host_slice_into(name, expert, dst, cancel);
    }

    bool run_host_moe_decode(
        std::size_t il,
        std::span<const unsigned> experts,
        std::span<const float> exp_weights,
        std::span<const float> x_in,
        std::span<float> out,
        const std::atomic_bool& cancel
    ) const {
        need(!cancel.load(), "gguf_text_cancelled");
        if (il >= n_main_layers || experts.empty()
            || experts.size() != exp_weights.size() || experts.size() > n_experts_used
            || x_in.size() != n_embd || out.size() != n_embd) {
            return false;
        }
        const auto& lp = layers_[il];
        if (!lp.host_moe_supported)
            return false;

        const std::size_t count = experts.size();
        constexpr std::size_t kMaxInBytes = n_embd * sizeof(float);
        constexpr std::size_t kMaxDnInBytes = n_ff_exp * sizeof(float);

        std::array<const std::byte*, n_experts_used> g_ptrs{};
        std::array<const std::byte*, n_experts_used> u_ptrs{};
        std::array<const std::byte*, n_experts_used> d_ptrs{};
        std::array<std::shared_ptr<const GgufWeights::HostExpertSlab>, n_experts_used>
            g_keep, u_keep, d_keep;

        if (lp.merged_gate_up_exps) {
            if (!weights_.try_get_flat_host_slices(
                    lp.gate_up_host, experts, std::span(g_ptrs).first(count)
                )) {
                weights_.read_or_cache_host_slices(
                    lp.gate_up_host, experts, std::span(g_keep).first(count), cancel
                );
                for (std::size_t j = 0; j < count; ++j)
                    g_ptrs[j] = g_keep[j]->data();
            }
        } else {
            if (!weights_.try_get_flat_host_slices(
                    lp.gate_host, experts, std::span(g_ptrs).first(count)
                )) {
                weights_.read_or_cache_host_slices(
                    lp.gate_host, experts, std::span(g_keep).first(count), cancel
                );
                for (std::size_t j = 0; j < count; ++j)
                    g_ptrs[j] = g_keep[j]->data();
            }
            if (!weights_.try_get_flat_host_slices(
                    lp.up_host, experts, std::span(u_ptrs).first(count)
                )) {
                weights_.read_or_cache_host_slices(
                    lp.up_host, experts, std::span(u_keep).first(count), cancel
                );
                for (std::size_t j = 0; j < count; ++j)
                    u_ptrs[j] = u_keep[j]->data();
            }
        }
        if (!weights_.try_get_flat_host_slices(
                lp.down_host, experts, std::span(d_ptrs).first(count)
            )) {
            weights_.read_or_cache_host_slices(
                lp.down_host, experts, std::span(d_keep).first(count), cancel
            );
            for (std::size_t j = 0; j < count; ++j)
                d_ptrs[j] = d_keep[j]->data();
        }

        alignas(64) std::array<std::byte, kMaxInBytes> q_gate_in{};
        alignas(64) std::array<std::byte, kMaxInBytes> q_up_in{};
        const std::uint32_t g_type =
            lp.merged_gate_up_exps ? lp.gate_up_host.type : lp.gate_host.type;
        const std::size_t g_rb =
            lp.merged_gate_up_exps ? lp.gate_up_host.row_bytes : lp.gate_host.row_bytes;
        CpuMatvec::quantize_input(g_type, x_in.data(), n_embd, q_gate_in.data());
        const bool same_gu_type =
            lp.merged_gate_up_exps || (lp.up_host.type == lp.gate_host.type);
        if (!same_gu_type)
            CpuMatvec::quantize_input(
                lp.up_host.type, x_in.data(), n_embd, q_up_in.data()
            );
        const std::byte* u_in_ptr = same_gu_type ? q_gate_in.data() : q_up_in.data();

        alignas(64) std::array<std::array<std::byte, kMaxDnInBytes>, n_experts_used>
            dn_in;
        std::array<std::array<float, n_ff_exp>, n_experts_used> acts;

        // Barrier 1: Gate + Up + SiLU activation across experts in parallel.
        weights_.parallel(count, [&](std::size_t j) {
            float g_buf[n_ff_exp];
            float u_buf[n_ff_exp];
            if (lp.merged_gate_up_exps) {
                CpuMatvec::dot_slice(
                    g_type,
                    n_embd,
                    g_ptrs[j],
                    g_rb,
                    0,
                    n_ff_exp,
                    q_gate_in.data(),
                    g_buf
                );
                CpuMatvec::dot_slice(
                    g_type,
                    n_embd,
                    g_ptrs[j],
                    g_rb,
                    n_ff_exp,
                    2 * n_ff_exp,
                    q_gate_in.data(),
                    u_buf
                );
            } else {
                CpuMatvec::dot_slice(
                    g_type,
                    n_embd,
                    g_ptrs[j],
                    g_rb,
                    0,
                    n_ff_exp,
                    q_gate_in.data(),
                    g_buf
                );
                CpuMatvec::dot_slice(
                    lp.up_host.type,
                    n_embd,
                    u_ptrs[j],
                    lp.up_host.row_bytes,
                    0,
                    n_ff_exp,
                    u_in_ptr,
                    u_buf
                );
            }
            for (std::size_t d = 0; d < n_ff_exp; ++d)
                acts[j][d] = silu(g_buf[d]) * u_buf[d];
            CpuMatvec::quantize_input(
                lp.down_host.type, acts[j].data(), n_ff_exp, dn_in[j].data()
            );
        });

        // Barrier 2: Down projection split across 64-col chunks for full multi-core
        // saturation with zero atomic contention on `out`.
        constexpr std::size_t kDownUnit = 64;
        constexpr std::size_t kDownUnits = n_embd / kDownUnit;
        weights_.parallel(kDownUnits, [&](std::size_t unit) {
            const std::size_t first = unit * kDownUnit;
            const std::size_t end = first + kDownUnit;
            float accum[kDownUnit]{};
            float tmp[kDownUnit];
            for (std::size_t j = 0; j < count; ++j) {
                CpuMatvec::dot_slice(
                    lp.down_host.type,
                    n_ff_exp,
                    d_ptrs[j],
                    lp.down_host.row_bytes,
                    first,
                    end,
                    dn_in[j].data(),
                    tmp
                );
                const float w = exp_weights[j];
                for (std::size_t d = 0; d < kDownUnit; ++d)
                    accum[d] += w * tmp[d];
            }
            std::memcpy(out.data() + first, accum, kDownUnit * sizeof(float));
        });
        return true;
    }

    Qwen4LayerDesc build_layer_desc(
        std::size_t il,
        const LayerParams& lp,
        std::size_t& non_expert_bytes,
        std::size_t* out_expert_triple_bytes
    ) const {
        Qwen4LayerDesc dst;
        dst.recurrent = lp.recurrent;
        dst.has_ple = lp.has_ple;
        dst.merged_hc_attn = lp.merged_hc_attn;
        dst.merged_hc_ffn = lp.merged_hc_ffn;
        dst.merged_qkv_gate = lp.merged_qkv_gate;
        dst.merged_beta_alpha = lp.merged_beta_alpha;
        dst.merged_gate_up_exps = lp.merged_gate_up_exps;

        dst.hc_attn_norm = lp.hc_attn_norm;
        dst.hc_ffn_norm = lp.hc_ffn_norm;
        dst.ffn_gate_inp_shexp = lp.ffn_gate_inp_shexp;
        if (lp.recurrent) {
            dst.ssm_conv1d = lp.ssm_conv1d;
            dst.ssm_dt = lp.ssm_dt;
            dst.ssm_a = lp.ssm_a;
            dst.ssm_norm = lp.ssm_norm;
        } else {
            dst.attn_q_norm = lp.attn_q_norm;
            dst.attn_k_norm = lp.attn_k_norm;
            dst.idx_q_norm = lp.idx_q_norm;
            dst.idx_k_norm = lp.idx_k_norm;
        }
        if (lp.has_ple) {
            dst.ple_norm_key = lp.ple_norm_key;
            dst.ple_norm_query = lp.ple_norm_query;
            dst.ple_norm_conv = lp.ple_norm_conv;
            dst.ple_conv1d = lp.ple_conv1d;
        }

        auto bind_dense = [&](const std::string& name) {
            auto m = to_qwen4_matrix(weights_.describe_matrix(name));
            non_expert_bytes += m.out * m.row_bytes;
            return m;
        };

        if (lp.merged_hc_attn) {
            dst.hc_attn_down_inject = bind_dense(blk(il, "hc_attn_down_inject.weight"));
        } else {
            dst.hc_attn_down = bind_dense(blk(il, "hc_attn_down.weight"));
            dst.hc_attn_inject = bind_dense(blk(il, "hc_attn_inject.weight"));
        }
        dst.hc_attn_up = bind_dense(blk(il, "hc_attn_up.weight"));

        if (lp.merged_hc_ffn) {
            dst.hc_ffn_down_inject = bind_dense(blk(il, "hc_ffn_down_inject.weight"));
        } else {
            dst.hc_ffn_down = bind_dense(blk(il, "hc_ffn_down.weight"));
            dst.hc_ffn_inject = bind_dense(blk(il, "hc_ffn_inject.weight"));
        }
        dst.hc_ffn_up = bind_dense(blk(il, "hc_ffn_up.weight"));

        if (lp.recurrent) {
            if (lp.merged_qkv_gate) {
                dst.attn_qkv_gate = bind_dense(blk(il, "attn_qkv_gate.weight"));
            } else {
                dst.attn_qkv = bind_dense(blk(il, "attn_qkv.weight"));
                dst.attn_gate = bind_dense(blk(il, "attn_gate.weight"));
            }
            if (lp.merged_beta_alpha) {
                dst.ssm_beta_alpha = bind_dense(blk(il, "ssm_beta_alpha.weight"));
            } else {
                dst.ssm_beta = bind_dense(blk(il, "ssm_beta.weight"));
                dst.ssm_alpha = bind_dense(blk(il, "ssm_alpha.weight"));
            }
            dst.ssm_out = bind_dense(blk(il, "ssm_out.weight"));
        } else {
            dst.attn_q = bind_dense(blk(il, "attn_q.weight"));
            dst.attn_k = bind_dense(blk(il, "attn_k.weight"));
            dst.attn_v = bind_dense(blk(il, "attn_v.weight"));
            dst.attn_output = bind_dense(blk(il, "attn_output.weight"));
            dst.idx_q_proj = bind_dense(blk(il, "indexer.q_proj.weight"));
            dst.idx_k_proj = bind_dense(blk(il, "indexer.k_proj.weight"));
        }

        if (lp.has_ple) {
            dst.ple_key = bind_dense(blk(il, "ple_key.weight"));
            dst.ple_value = bind_dense(blk(il, "ple_value.weight"));
        }

        dst.ffn_gate_inp = bind_dense(blk(il, "ffn_gate_inp.weight"));
        dst.ffn_gate_shexp = bind_dense(blk(il, "ffn_gate_shexp.weight"));
        dst.ffn_up_shexp = bind_dense(blk(il, "ffn_up_shexp.weight"));
        dst.ffn_down_shexp = bind_dense(blk(il, "ffn_down_shexp.weight"));

        std::size_t triple = 0;
        for (std::size_t e = 0; e < n_experts; ++e) {
            std::size_t e_bytes = 0;
            if (lp.merged_gate_up_exps) {
                dst.ffn_gate_up_exps[e] = to_qwen4_matrix(
                    weights_.describe_matrix(blk(il, "ffn_gate_up_exps.weight"), e)
                );
                e_bytes +=
                    dst.ffn_gate_up_exps[e].out * dst.ffn_gate_up_exps[e].row_bytes;
            } else {
                dst.ffn_gate_exps[e] = to_qwen4_matrix(
                    weights_.describe_matrix(blk(il, "ffn_gate_exps.weight"), e)
                );
                dst.ffn_up_exps[e] = to_qwen4_matrix(
                    weights_.describe_matrix(blk(il, "ffn_up_exps.weight"), e)
                );
                e_bytes += dst.ffn_gate_exps[e].out * dst.ffn_gate_exps[e].row_bytes
                           + dst.ffn_up_exps[e].out * dst.ffn_up_exps[e].row_bytes;
            }
            dst.ffn_down_exps[e] = to_qwen4_matrix(
                weights_.describe_matrix(blk(il, "ffn_down_exps.weight"), e)
            );
            e_bytes += dst.ffn_down_exps[e].out * dst.ffn_down_exps[e].row_bytes;
            if (e == 0)
                triple = e_bytes;
            if (!out_expert_triple_bytes)
                non_expert_bytes += e_bytes;
        }
        if (out_expert_triple_bytes)
            *out_expert_triple_bytes = triple;
        return dst;
    }

    Qwen4GpuExecutor* ensure_gpu() {
        if (gpu_)
            return gpu_.get();
        if (gpu_attempted_)
            return nullptr;
        gpu_attempted_ = true;
        if (!weights_.gguf().has_tensor("output.weight"))
            return nullptr;

        Qwen4GpuModelDesc desc;
        desc.context = context_;
        desc.expert_weight_scale = expert_weight_scale_;
        desc.has_ple_table = has_ple_table_;
        desc.output_hc_norm = output_hc_norm_;

        std::size_t non_expert_bytes = 0;
        desc.output_hc_down =
            to_qwen4_matrix(weights_.describe_matrix("output_hc_down.weight"));
        desc.output_hc_up =
            to_qwen4_matrix(weights_.describe_matrix("output_hc_up.weight"));
        desc.output_weight = to_qwen4_matrix(weights_.describe_matrix("output.weight"));
        non_expert_bytes += desc.output_hc_down.out * desc.output_hc_down.row_bytes
                            + desc.output_hc_up.out * desc.output_hc_up.row_bytes
                            + desc.output_weight.out * desc.output_weight.row_bytes;

        desc.layers.resize(n_main_layers);
        for (std::size_t il = 0; il < n_main_layers; ++il) {
            desc.layers[il] = build_layer_desc(
                il, layers_[il], non_expert_bytes, &desc.layer_expert_triple_bytes[il]
            );
        }

        if (block_count_ > n_main_layers) {
            const std::size_t mtp_il = n_main_layers;
            desc.mtp.present = true;
            desc.mtp.enorm = mtp_enorm_;
            desc.mtp.hnorm = mtp_hnorm_;
            desc.mtp.hc_head_norm = mtp_hc_head_norm_;
            desc.mtp.eh_proj = to_qwen4_matrix(
                weights_.describe_matrix(blk(mtp_il, "nextn.eh_proj.weight"))
            );
            desc.mtp.hc_head_down = to_qwen4_matrix(
                weights_.describe_matrix(blk(mtp_il, "nextn.hc_head_down.weight"))
            );
            desc.mtp.hc_head_up = to_qwen4_matrix(
                weights_.describe_matrix(blk(mtp_il, "nextn.hc_head_up.weight"))
            );
            non_expert_bytes +=
                desc.mtp.eh_proj.out * desc.mtp.eh_proj.row_bytes
                + desc.mtp.hc_head_down.out * desc.mtp.hc_head_down.row_bytes
                + desc.mtp.hc_head_up.out * desc.mtp.hc_head_up.row_bytes;
            // All of blk.40 (dense + MoE) is pinned in VRAM first alongside dense
            // weights.
            desc.mtp.layer =
                build_layer_desc(mtp_il, mtp_layer_, non_expert_bytes, nullptr);
        }

        desc.non_expert_bytes = non_expert_bytes;
        desc.host_read_expert = [this](
                                    std::size_t il,
                                    std::size_t expert,
                                    int which,
                                    std::span<std::byte> dst,
                                    const std::atomic_bool& cancel
                                ) {
            read_host_expert(il, expert, which, dst, cancel);
        };
        desc.host_read_layer_experts_raw = [this](
                                               std::size_t il,
                                               std::span<std::byte> dst_all,
                                               std::size_t gate_bytes,
                                               std::size_t up_bytes,
                                               std::size_t down_bytes,
                                               const std::atomic_bool& cancel
                                           ) {
            need(il < n_main_layers, "qwen4exp_host_expert_range");
            const auto& lp = layers_[il];
            const std::size_t triple = gate_bytes + up_bytes + down_bytes;
            need(dst_all.size() == n_experts * triple, "qwen4exp_host_expert_range");
            const std::string g_name = lp.merged_gate_up_exps
                                           ? blk(il, "ffn_gate_up_exps.weight")
                                           : blk(il, "ffn_gate_exps.weight");
            const std::string u_name = blk(il, "ffn_up_exps.weight");
            const std::string d_name = blk(il, "ffn_down_exps.weight");
            weights_.parallel(n_experts, [&](std::size_t e) {
                if (cancel.load())
                    return;
                auto* base = dst_all.data() + e * triple;
                weights_.read_host_slice_raw(
                    g_name, e, std::span(base, gate_bytes), cancel
                );
                if (!lp.merged_gate_up_exps && up_bytes > 0) {
                    weights_.read_host_slice_raw(
                        u_name, e, std::span(base + gate_bytes, up_bytes), cancel
                    );
                }
                weights_.read_host_slice_raw(
                    d_name,
                    e,
                    std::span(base + gate_bytes + up_bytes, down_bytes),
                    cancel
                );
            });
            need(!cancel.load(), "gguf_text_cancelled");
        };
        // Prioritize zero-copy mapped host slabs for spilled MoE layers so all 40
        // layers stay GPU-addressable (preserving CUDA Graph decode/MTP verify),
        // keeping a bounded reserve for fallback host-side expert caching.
        const Bytes ram_budget = weights_.ram_budget();
        const Bytes fallback_reserve = std::min<Bytes>(ram_budget / 4, 2ULL << 30);
        desc.host_pinned_moe_budget = std::min<Bytes>(
            ram_budget > fallback_reserve ? (ram_budget - fallback_reserve)
                                          : (ram_budget / 2),
            24ULL << 30
        );
        desc.host_moe_decode = [this](
                                   std::size_t il,
                                   std::span<const unsigned> experts,
                                   std::span<const float> exp_weights,
                                   std::span<const float> x_in,
                                   std::span<float> out,
                                   const std::atomic_bool& cancel
                               ) {
            return run_host_moe_decode(il, experts, exp_weights, x_in, out, cancel);
        };
        desc.host_token_embedding = [this](unsigned token, std::span<float> out) {
            need(token < n_vocab && out.size() == n_embd, "qwen4exp_token_range");
            weights_.rows("token_embd.weight", token, out);
        };

        gpu_ = compute_.create_qwen4_gpu(std::move(desc), weights_.cancel());
        if (gpu_ && gpu_->is_hybrid()) {
            const Bytes pin_cap = std::min<Bytes>(fallback_reserve, 8ULL << 30);
            weights_.set_hybrid_pin_compute(&compute_, pin_cap);
        } else {
            weights_.set_hybrid_pin_compute(nullptr, 0);
        }
        return gpu_.get();
    }

    void allocate_state() {
        state_.layers.clear();
        state_.layers.reserve(n_main_layers + 1);
        for (std::size_t il = 0; il < n_main_layers; ++il) {
            if (is_recurrent_layer(il)) {
                Qwen4DeltaNetState s;
                s.conv.assign(ssm_conv_hist * ssm_conv_channels, 0.0f);
                s.ssm.assign(ssm_v_heads * ssm_state_size * ssm_state_size, 0.0f);
                if (is_ple_layer(il))
                    s.ple_conv.assign(ple_conv_hist * hc_dim, 0.0f);
                state_.layers.emplace_back(std::move(s));
            } else {
                Qwen4QsaState s;
                s.compress_ratio = idx_compress_ratio;
                s.keys.assign(context_ * n_embd_kv, std::uint16_t{0});
                s.values.assign(context_ * n_embd_kv, std::uint16_t{0});
                s.indexer_k_raw.assign(context_ * idx_dim, std::uint16_t{0});
                s.indexer_k_pooled.assign(
                    (context_ / idx_compress_ratio) * idx_dim, std::uint16_t{0}
                );
                state_.layers.emplace_back(std::move(s));
            }
        }
        state_.layers.emplace_back(Qwen4TokenHistoryState{});
    }

    struct HcMixResult {
        Vec mixed;   // [rows, n_embd]
        Vec inject;  // [rows, hc_mult] (empty when compute_inject == false)
    };

    HcMixResult run_hc_mix(
        std::span<const float> res_hc,
        std::span<const float> w_norm,
        const std::string& down_inject_name,
        const std::string& down_name,
        const std::string& up_name,
        const std::string& inject_name,
        bool merged_down_inject,
        bool compute_inject,
        std::size_t rows
    ) const {
        Vec xn(rows * hc_dim);
        grouped_rms_norm_hc(res_hc, w_norm, rows, xn);

        Vec lo(rows * hc_low_rank);
        Vec inject;
        const float inv_hc = 1.0f / float(hc_mult);
        if (compute_inject && merged_down_inject) {
            const Vec combined = weights_.project(compute_, down_inject_name, xn);
            inject.resize(rows * hc_mult);
            for (std::size_t t = 0; t < rows; ++t) {
                const float* row = combined.data() + t * (hc_low_rank + hc_mult);
                for (std::size_t j = 0; j < hc_low_rank; ++j)
                    lo[t * hc_low_rank + j] = silu(row[j] * inv_hc);
                for (std::size_t s = 0; s < hc_mult; ++s)
                    inject[t * hc_mult + s] = row[hc_low_rank + s] * inv_hc;
            }
        } else if (compute_inject) {
            const std::array<GgufWeights::Projection, 2> batch{
                {{down_name, xn, 0}, {inject_name, xn, 0}}
            };
            const auto out = weights_.project(compute_, batch);
            for (std::size_t i = 0; i < lo.size(); ++i)
                lo[i] = silu(out[0][i] * inv_hc);
            inject.resize(rows * hc_mult);
            for (std::size_t i = 0; i < inject.size(); ++i)
                inject[i] = out[1][i] * inv_hc;
        } else {
            const Vec raw_lo = weights_.project(compute_, down_name, xn);
            for (std::size_t i = 0; i < lo.size(); ++i)
                lo[i] = silu(raw_lo[i] * inv_hc);
        }

        const Vec gate = weights_.project(compute_, up_name, lo);
        Vec mixed(rows * n_embd, 0.0f);
        for (std::size_t t = 0; t < rows; ++t) {
            float* m = mixed.data() + t * n_embd;
            for (std::size_t s = 0; s < hc_mult; ++s) {
                const float* x_s = xn.data() + t * hc_dim + s * n_embd;
                const float* g_s = gate.data() + t * hc_dim + s * n_embd;
                for (std::size_t d = 0; d < n_embd; ++d)
                    m[d] += x_s[d] * sigmoid(g_s[d]);
            }
            for (std::size_t d = 0; d < n_embd; ++d)
                m[d] *= inv_hc;
        }
        return {std::move(mixed), std::move(inject)};
    }

    void run_ple(
        std::size_t il,
        std::span<const float> ple_emb,
        std::span<float> res_hc,
        std::size_t rows
    ) {
        const auto& lp = layers_[il];
        auto& st = std::get<Qwen4DeltaNetState>(state_.layers[il]);
        const std::array<GgufWeights::Projection, 2> kv_batch{
            {{blk(il, "ple_key.weight"), ple_emb, 0},
             {blk(il, "ple_value.weight"), ple_emb, 0}}
        };
        const auto kv = weights_.project(compute_, kv_batch);
        Vec key_norm(rows * hc_dim);
        Vec query_norm(rows * hc_dim);
        grouped_rms_norm_hc(kv[0], lp.ple_norm_key, rows, key_norm);
        grouped_rms_norm_hc(res_hc, lp.ple_norm_query, rows, query_norm);

        const float inv_sqrt_d = 1.0f / std::sqrt(float(n_embd));
        Vec gated(rows * hc_dim);
        for (std::size_t t = 0; t < rows; ++t) {
            const float* val = kv[1].data() + t * n_embd;
            for (std::size_t s = 0; s < hc_mult; ++s) {
                const float* k = key_norm.data() + t * hc_dim + s * n_embd;
                const float* q = query_norm.data() + t * hc_dim + s * n_embd;
                double dot = 0.0;
                for (std::size_t d = 0; d < n_embd; ++d)
                    dot += double(k[d]) * double(q[d]);
                const float scaled = float(dot) * inv_sqrt_d;
                const float mag = std::sqrt(std::max(std::abs(scaled), 1e-6f));
                const float sgn = scaled > 0.0f ? 1.0f : (scaled < 0.0f ? -1.0f : 0.0f);
                const float g = sigmoid(sgn * mag);
                float* dst = gated.data() + t * hc_dim + s * n_embd;
                for (std::size_t d = 0; d < n_embd; ++d)
                    dst[d] = val[d] * g;
            }
        }

        Vec conv_in(rows * hc_dim);
        grouped_rms_norm_hc(gated, lp.ple_norm_conv, rows, conv_in);
        Vec conv_out(rows * hc_dim);
        causal_depthwise_conv1d(
            st.ple_conv,
            conv_in,
            lp.ple_conv1d,
            rows,
            hc_dim,
            ple_conv_kernel,
            ple_ngram_size,
            conv_out
        );
        for (std::size_t i = 0; i < res_hc.size(); ++i)
            res_hc[i] += gated[i] + silu(conv_out[i]);
    }

    Vec run_deltanet(std::size_t il, std::span<const float> cur, std::size_t rows) {
        const auto& lp = layers_[il];
        auto& st = std::get<Qwen4DeltaNetState>(state_.layers[il]);

        std::vector<GgufWeights::Projection> projs;
        projs.reserve(4);
        if (lp.merged_qkv_gate) {
            projs.push_back({blk(il, "attn_qkv_gate.weight"), cur, 0});
        } else {
            projs.push_back({blk(il, "attn_qkv.weight"), cur, 0});
            projs.push_back({blk(il, "attn_gate.weight"), cur, 0});
        }
        if (lp.merged_beta_alpha) {
            projs.push_back({blk(il, "ssm_beta_alpha.weight"), cur, 0});
        } else {
            projs.push_back({blk(il, "ssm_beta.weight"), cur, 0});
            projs.push_back({blk(il, "ssm_alpha.weight"), cur, 0});
        }
        const auto proj_out = weights_.project(compute_, projs);

        Vec qkv(rows * ssm_conv_channels);
        Vec z(rows * ssm_value_dim);
        std::size_t idx = 0;
        if (lp.merged_qkv_gate) {
            const auto& qkvz = proj_out[idx++];
            const std::size_t stride = ssm_conv_channels + ssm_value_dim;
            for (std::size_t t = 0; t < rows; ++t) {
                std::memcpy(
                    qkv.data() + t * ssm_conv_channels,
                    qkvz.data() + t * stride,
                    ssm_conv_channels * sizeof(float)
                );
                std::memcpy(
                    z.data() + t * ssm_value_dim,
                    qkvz.data() + t * stride + ssm_conv_channels,
                    ssm_value_dim * sizeof(float)
                );
            }
        } else {
            qkv = proj_out[idx++];
            z = proj_out[idx++];
        }

        Vec beta_raw(rows * ssm_v_heads);
        Vec alpha_raw(rows * ssm_v_heads);
        if (lp.merged_beta_alpha) {
            const auto& ba = proj_out[idx++];
            for (std::size_t t = 0; t < rows; ++t) {
                std::memcpy(
                    beta_raw.data() + t * ssm_v_heads,
                    ba.data() + t * (2 * ssm_v_heads),
                    ssm_v_heads * sizeof(float)
                );
                std::memcpy(
                    alpha_raw.data() + t * ssm_v_heads,
                    ba.data() + t * (2 * ssm_v_heads) + ssm_v_heads,
                    ssm_v_heads * sizeof(float)
                );
            }
        } else {
            beta_raw = proj_out[idx++];
            alpha_raw = proj_out[idx++];
        }

        const auto rec_started = std::chrono::steady_clock::now();
        Vec conv_out(rows * ssm_conv_channels);
        causal_depthwise_conv1d(
            st.conv,
            qkv,
            lp.ssm_conv1d,
            rows,
            ssm_conv_channels,
            ssm_conv_kernel,
            1,
            conv_out
        );
        for (float& v : conv_out)
            v = silu(v);

        Vec q_tok(ssm_key_dim), k_tok(ssm_key_dim), out(rows * ssm_value_dim);
        const float q_scale = 1.0f / std::sqrt(float(ssm_state_size));
        for (std::size_t t = 0; t < rows; ++t) {
            const float* row = conv_out.data() + t * ssm_conv_channels;
            std::memcpy(q_tok.data(), row, ssm_key_dim * sizeof(float));
            std::memcpy(k_tok.data(), row + ssm_key_dim, ssm_key_dim * sizeof(float));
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
                // Qwen4 GDN uses sigmoid output gate (not SiLU).
                rms_norm(head_out, lp.ssm_norm, rms_eps);
                const float* z_head =
                    z.data() + t * ssm_value_dim + hv * ssm_state_size;
                for (std::size_t d = 0; d < ssm_state_size; ++d)
                    head_out[d] *= sigmoid(z_head[d]);
            });
        }
        weights_.add_recurrent(
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - rec_started
            )
                .count()
        );
        return weights_.project(compute_, blk(il, "ssm_out.weight"), out);
    }

    Vec run_qsa(
        std::size_t il,
        std::span<const float> cur,
        std::size_t rows,
        std::size_t position,
        std::span<const Qwen4MropePos> mrope_pos = {},
        std::uint32_t start_rope_delta = 0
    ) {
        const auto& lp = layers_[il];
        auto& st = std::get<Qwen4QsaState>(state_.layers[il]);

        const std::array<GgufWeights::Projection, 5> batch{
            {{blk(il, "attn_q.weight"), cur, 0},
             {blk(il, "attn_k.weight"), cur, 0},
             {blk(il, "attn_v.weight"), cur, 0},
             {blk(il, "indexer.q_proj.weight"), cur, 0},
             {blk(il, "indexer.k_proj.weight"), cur, 0}}
        };
        const auto proj = weights_.project(compute_, batch);
        const auto& q_full = proj[0];
        Vec k_cur = proj[1];
        const auto& v_cur = proj[2];
        Vec idx_q = proj[3];
        const auto& idx_k_raw = proj[4];

        const auto attn_started = std::chrono::steady_clock::now();

        // Split interleaved [q_h(256), gate_h(256)] per head.
        Vec q_cur(rows * n_embd_q);
        Vec gate(rows * n_embd_q);
        for (std::size_t t = 0; t < rows; ++t) {
            for (std::size_t h = 0; h < n_heads; ++h) {
                const float* src = q_full.data() + (t * n_heads + h) * (2 * head_dim);
                std::memcpy(
                    q_cur.data() + (t * n_heads + h) * head_dim,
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

        rms_norm(q_cur, lp.attn_q_norm, rms_eps);
        rms_norm(k_cur, lp.attn_k_norm, rms_eps);
        rms_norm(idx_q, lp.idx_q_norm, rms_eps);

        for (std::size_t t = 0; t < rows; ++t) {
            const std::size_t abs_p = position + t;
            const std::int64_t def_p =
                abs_p >= start_rope_delta ? std::int64_t(abs_p - start_rope_delta) : 0;
            const std::int64_t pt =
                !mrope_pos.empty() ? std::int64_t(mrope_pos[t].t) : def_p;
            const std::int64_t ph =
                !mrope_pos.empty() ? std::int64_t(mrope_pos[t].h) : def_p;
            const std::int64_t pw =
                !mrope_pos.empty() ? std::int64_t(mrope_pos[t].w) : def_p;
            imrope(
                std::span<float>(q_cur).subspan(t * n_embd_q, n_embd_q),
                head_dim,
                rope_dim,
                pt,
                ph,
                pw,
                pt,
                rope_sections,
                rope_base
            );
            imrope(
                std::span<float>(k_cur).subspan(t * n_embd_kv, n_embd_kv),
                head_dim,
                rope_dim,
                pt,
                ph,
                pw,
                pt,
                rope_sections,
                rope_base
            );
            imrope(
                std::span<float>(idx_q).subspan(
                    t * idx_heads * idx_dim, idx_heads * idx_dim
                ),
                idx_dim,
                rope_dim,
                pt,
                ph,
                pw,
                pt,
                rope_sections,
                rope_base
            );
        }

        // Write K, V, and raw indexer K into FP16 caches.
        for (std::size_t t = 0; t < rows; ++t) {
            const std::size_t pos = position + t;
            for (std::size_t i = 0; i < n_embd_kv; ++i) {
                st.keys[pos * n_embd_kv + i] = fp32_to_fp16(k_cur[t * n_embd_kv + i]);
                st.values[pos * n_embd_kv + i] = fp32_to_fp16(v_cur[t * n_embd_kv + i]);
            }
            for (std::size_t i = 0; i < idx_dim; ++i) {
                st.indexer_k_raw[pos * idx_dim + i] =
                    fp32_to_fp16(idx_k_raw[t * idx_dim + i]);
            }
        }

        // Pool newly completed compress_ratio=4 blocks into indexer_k_pooled.
        const std::size_t total_after = position + rows;
        const std::size_t first_pool = position / idx_compress_ratio;
        const std::size_t completed_pools = total_after / idx_compress_ratio;
        Vec pool_buf(idx_dim);
        for (std::size_t b = first_pool; b < completed_pools; ++b) {
            std::fill(pool_buf.begin(), pool_buf.end(), 0.0f);
            const std::size_t start_tok = b * idx_compress_ratio;
            for (std::size_t m = 0; m < idx_compress_ratio; ++m) {
                const std::uint16_t* raw =
                    st.indexer_k_raw.data() + (start_tok + m) * idx_dim;
                for (std::size_t d = 0; d < idx_dim; ++d)
                    pool_buf[d] += fp16_to_fp32(raw[d]);
            }
            const float inv_pool = 1.0f / float(idx_compress_ratio);
            for (float& v : pool_buf)
                v *= inv_pool;
            rms_norm(pool_buf, lp.idx_k_norm, rms_eps);
            std::int64_t rep_t = start_tok >= start_rope_delta
                                     ? std::int64_t(start_tok - start_rope_delta)
                                     : 0;
            std::int64_t rep_h = rep_t;
            std::int64_t rep_w = rep_t;
            if (!mrope_pos.empty() && start_tok >= position
                && (start_tok - position) < mrope_pos.size()) {
                const auto& mp = mrope_pos[start_tok - position];
                rep_t = std::int64_t(mp.t);
                rep_h = std::int64_t(mp.h);
                rep_w = std::int64_t(mp.w);
            }
            imrope(
                pool_buf,
                idx_dim,
                rope_dim,
                rep_t,
                rep_h,
                rep_w,
                rep_t,
                rope_sections,
                rope_base
            );
            std::uint16_t* dst = st.indexer_k_pooled.data() + b * idx_dim;
            for (std::size_t d = 0; d < idx_dim; ++d)
                dst[d] = fp32_to_fp16(pool_buf[d]);
        }

        // Decode pooled indexer keys up to completed_pools when sparse selection
        // is needed for any token in this chunk.
        Vec pooled_f32;
        if (total_after > idx_top_k && completed_pools > 0) {
            pooled_f32.resize(completed_pools * idx_dim);
            for (std::size_t i = 0; i < pooled_f32.size(); ++i)
                pooled_f32[i] = fp16_to_fp32(st.indexer_k_pooled[i]);
        }

        const float attn_scale = 1.0f / std::sqrt(float(head_dim));
        const std::size_t gqa_ratio = n_heads / n_kv_heads;
        Vec attn_out(rows * n_embd_q, 0.0f);

        for (std::size_t t = 0; t < rows; ++t) {
            weights_.check_cancel();
            const std::size_t visible = position + t + 1;
            const auto selected = qwen4exp_qsa_select_positions(
                std::span<const float>(idx_q).subspan(
                    t * idx_heads * idx_dim, idx_heads * idx_dim
                ),
                pooled_f32,
                visible,
                idx_heads,
                idx_dim,
                idx_compress_ratio,
                idx_top_k
            );

            weights_.parallel(n_heads, [&](std::size_t h) {
                const std::size_t kv_h = h / gqa_ratio;
                const float* q_ptr = q_cur.data() + (t * n_heads + h) * head_dim;
                Vec scores(selected.size());
                float max_score = -std::numeric_limits<float>::infinity();
                for (std::size_t s_i = 0; s_i < selected.size(); ++s_i) {
                    const std::uint16_t* k_ptr =
                        st.keys.data() + (selected[s_i] * n_kv_heads + kv_h) * head_dim;
                    float dot = 0.0f;
                    for (std::size_t d = 0; d < head_dim; ++d)
                        dot += q_ptr[d] * fp16_to_fp32(k_ptr[d]);
                    scores[s_i] = dot * attn_scale;
                    max_score = std::max(max_score, scores[s_i]);
                }
                double denom = 0.0;
                for (float& sc : scores) {
                    sc = std::exp(sc - max_score);
                    denom += sc;
                }
                float* out_ptr = attn_out.data() + (t * n_heads + h) * head_dim;
                std::fill(out_ptr, out_ptr + head_dim, 0.0f);
                const double inv_denom = 1.0 / denom;
                for (std::size_t s_i = 0; s_i < selected.size(); ++s_i) {
                    const float p = float(scores[s_i] * inv_denom);
                    const std::uint16_t* v_ptr =
                        st.values.data()
                        + (selected[s_i] * n_kv_heads + kv_h) * head_dim;
                    for (std::size_t d = 0; d < head_dim; ++d)
                        out_ptr[d] += p * fp16_to_fp32(v_ptr[d]);
                }
                const float* g_ptr = gate.data() + (t * n_heads + h) * head_dim;
                for (std::size_t d = 0; d < head_dim; ++d)
                    out_ptr[d] *= sigmoid(g_ptr[d]);
            });
        }

        weights_.add_attention(
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - attn_started
            )
                .count()
        );
        return weights_.project(compute_, blk(il, "attn_output.weight"), attn_out);
    }

    Vec run_moe(std::size_t il, std::span<const float> cur, std::size_t rows) const {
        const auto& lp = layers_[il];
        const std::array<GgufWeights::Projection, 3> head_batch{
            {{blk(il, "ffn_gate_inp.weight"), cur, 0},
             {blk(il, "ffn_gate_shexp.weight"), cur, 0},
             {blk(il, "ffn_up_shexp.weight"), cur, 0}}
        };
        const auto head_out = weights_.project(compute_, head_batch);
        const auto& router_logits = head_out[0];
        const auto& sh_gate = head_out[1];
        const auto& sh_up = head_out[2];

        Vec sh_act(rows * n_ff_shexp);
        for (std::size_t i = 0; i < sh_act.size(); ++i)
            sh_act[i] = silu(sh_gate[i]) * sh_up[i];
        Vec ffn_out =
            weights_.project(compute_, blk(il, "ffn_down_shexp.weight"), sh_act);
        for (std::size_t t = 0; t < rows; ++t) {
            double dot = 0.0;
            const float* x = cur.data() + t * n_embd;
            for (std::size_t d = 0; d < n_embd; ++d)
                dot += double(x[d]) * double(lp.ffn_gate_inp_shexp[d]);
            const float s_gate = sigmoid(float(dot));
            float* dst = ffn_out.data() + t * n_embd;
            for (std::size_t d = 0; d < n_embd; ++d)
                dst[d] *= s_gate;
        }

        // Route top-8 experts per token and group tokens by expert.
        struct Assignment {
            std::size_t token;
            float weight;
        };

        std::array<std::vector<Assignment>, n_experts> groups;
        for (std::size_t t = 0; t < rows; ++t) {
            const auto chosen = qwen4exp_moe_route_topk(
                std::span<const float>(router_logits).subspan(t * n_experts, n_experts),
                n_experts_used,
                expert_weight_scale_
            );
            for (const auto& [e, w] : chosen)
                groups[e].push_back({t, w});
        }

        std::vector<std::size_t> active_experts;
        std::vector<Vec> packed_inputs;
        for (std::size_t e = 0; e < n_experts; ++e) {
            if (groups[e].empty())
                continue;
            active_experts.push_back(e);
            Vec x_e(groups[e].size() * n_embd);
            for (std::size_t k = 0; k < groups[e].size(); ++k) {
                std::memcpy(
                    x_e.data() + k * n_embd,
                    cur.data() + groups[e][k].token * n_embd,
                    n_embd * sizeof(float)
                );
            }
            packed_inputs.push_back(std::move(x_e));
        }

        std::vector<Vec> act_inputs(active_experts.size());
        if (lp.merged_gate_up_exps) {
            const std::string name = blk(il, "ffn_gate_up_exps.weight");
            std::vector<GgufWeights::Projection> gu_jobs;
            gu_jobs.reserve(active_experts.size());
            for (std::size_t idx = 0; idx < active_experts.size(); ++idx)
                gu_jobs.push_back({name, packed_inputs[idx], active_experts[idx]});
            const auto gu_out = weights_.project(compute_, gu_jobs);
            for (std::size_t idx = 0; idx < active_experts.size(); ++idx) {
                const std::size_t m = groups[active_experts[idx]].size();
                act_inputs[idx].resize(m * n_ff_exp);
                for (std::size_t k = 0; k < m; ++k) {
                    const float* row = gu_out[idx].data() + k * (2 * n_ff_exp);
                    float* dst = act_inputs[idx].data() + k * n_ff_exp;
                    for (std::size_t j = 0; j < n_ff_exp; ++j)
                        dst[j] = silu(row[j]) * row[n_ff_exp + j];
                }
            }
        } else {
            const std::string gname = blk(il, "ffn_gate_exps.weight");
            const std::string uname = blk(il, "ffn_up_exps.weight");
            std::vector<GgufWeights::Projection> gu_jobs;
            gu_jobs.reserve(active_experts.size() * 2);
            for (std::size_t idx = 0; idx < active_experts.size(); ++idx) {
                gu_jobs.push_back({gname, packed_inputs[idx], active_experts[idx]});
                gu_jobs.push_back({uname, packed_inputs[idx], active_experts[idx]});
            }
            const auto gu_out = weights_.project(compute_, gu_jobs);
            for (std::size_t idx = 0; idx < active_experts.size(); ++idx) {
                const auto& g = gu_out[2 * idx];
                const auto& u = gu_out[2 * idx + 1];
                act_inputs[idx].resize(g.size());
                for (std::size_t j = 0; j < g.size(); ++j)
                    act_inputs[idx][j] = silu(g[j]) * u[j];
            }
        }

        const std::string dname = blk(il, "ffn_down_exps.weight");
        std::vector<GgufWeights::Projection> down_jobs;
        down_jobs.reserve(active_experts.size());
        for (std::size_t idx = 0; idx < active_experts.size(); ++idx)
            down_jobs.push_back({dname, act_inputs[idx], active_experts[idx]});
        const auto down_out = weights_.project(compute_, down_jobs);

        for (std::size_t idx = 0; idx < active_experts.size(); ++idx) {
            const auto& grp = groups[active_experts[idx]];
            for (std::size_t k = 0; k < grp.size(); ++k) {
                const float w = grp[k].weight;
                const float* src = down_out[idx].data() + k * n_embd;
                float* dst = ffn_out.data() + grp[k].token * n_embd;
                for (std::size_t d = 0; d < n_embd; ++d)
                    dst[d] += w * src[d];
            }
        }
        return ffn_out;
    }

    Vec forward_hidden(
        std::span<const unsigned> tokens,
        std::size_t position,
        bool compute_final_hidden,
        const Progress& progress,
        std::span<const ImageSpan> images
    ) {
        const std::size_t rows = tokens.size();
        need(
            rows > 0 && position <= context_ && rows <= context_ - position,
            "qwen4exp_position"
        );
        weights_.check_cancel();

        // Gather token embeddings and apply optional multimodal image spans.
        Vec emb(rows * n_embd);
        std::vector<std::uint8_t> is_image_tok(rows, 0);
        for (std::size_t t = 0; t < rows; ++t) {
            need(tokens[t] < n_vocab, "qwen4exp_token_range");
            weights_.rows(
                "token_embd.weight",
                tokens[t],
                std::span<float>(emb).subspan(t * n_embd, n_embd)
            );
        }
        for (const auto& span : images) {
            if (span.tokens == 0)
                continue;
            need(span.embeddings.size() == span.tokens * n_embd, "qwen4exp_image_span");
            const std::size_t begin = std::max(position, span.offset);
            const std::size_t end =
                std::min(position + rows, span.offset + span.tokens);
            for (std::size_t p = begin; p < end; ++p) {
                const std::size_t t = p - position;
                const std::size_t img_i = p - span.offset;
                std::memcpy(
                    emb.data() + t * n_embd,
                    span.embeddings.data() + img_i * n_embd,
                    n_embd * sizeof(float)
                );
                is_image_tok[t] = 1;
            }
        }

        // Build M-RoPE coordinates and advance cumulative compression delta.
        const auto [mrope_pos, start_rope_delta] =
            build_mrope_and_advance(position, rows, images);

        // Gather Engram/PLE 3-gram x 8-head embeddings before the layer loop.
        Vec ple_emb;
        if (has_ple_table_) {
            auto& tok_hist =
                std::get<Qwen4TokenHistoryState>(state_.layers[n_main_layers]);
            const auto row_indices =
                qwen4exp_ple_row_indices(ple_spec_, tokens, is_image_tok, &tok_hist);
            ple_emb.resize(rows * ple_emb_dim);
            weights_.gather_rows("per_layer_token_embd.weight", row_indices, ple_emb);
            if (ple_scale_ != 1.0f) {
                for (float& v : ple_emb)
                    v *= ple_scale_;
            }
        }

        // Initialize 4-stream hyper-connection residual as 4 copies of emb.
        Vec res_hc(rows * hc_dim);
        for (std::size_t t = 0; t < rows; ++t) {
            const float* src = emb.data() + t * n_embd;
            for (std::size_t s = 0; s < hc_mult; ++s) {
                std::memcpy(
                    res_hc.data() + t * hc_dim + s * n_embd, src, n_embd * sizeof(float)
                );
            }
        }

        for (std::size_t il = 0; il < n_main_layers; ++il) {
            weights_.check_cancel();
            const auto& lp = layers_[il];
            if (lp.has_ple && has_ple_table_)
                run_ple(il, ple_emb, res_hc, rows);

            auto attn_mix = run_hc_mix(
                res_hc,
                lp.hc_attn_norm,
                blk(il, "hc_attn_down_inject.weight"),
                blk(il, "hc_attn_down.weight"),
                blk(il, "hc_attn_up.weight"),
                blk(il, "hc_attn_inject.weight"),
                lp.merged_hc_attn,
                true,
                rows
            );
            const Vec attn_out = lp.recurrent ? run_deltanet(il, attn_mix.mixed, rows)
                                              : run_qsa(
                                                    il,
                                                    attn_mix.mixed,
                                                    rows,
                                                    position,
                                                    mrope_pos,
                                                    start_rope_delta
                                                );
            hc_combine_in_place(res_hc, attn_out, attn_mix.inject, rows);

            auto ffn_mix = run_hc_mix(
                res_hc,
                lp.hc_ffn_norm,
                blk(il, "hc_ffn_down_inject.weight"),
                blk(il, "hc_ffn_down.weight"),
                blk(il, "hc_ffn_up.weight"),
                blk(il, "hc_ffn_inject.weight"),
                lp.merged_hc_ffn,
                true,
                rows
            );
            const Vec ffn_out = run_moe(il, ffn_mix.mixed, rows);
            hc_combine_in_place(res_hc, ffn_out, ffn_mix.inject, rows);

            if (progress)
                progress("layer", il + 1);
        }

        if (!compute_final_hidden)
            return {};
        const auto last_row =
            std::span<const float>(res_hc).subspan((rows - 1) * hc_dim, hc_dim);
        auto head_mix = run_hc_mix(
            last_row,
            output_hc_norm_,
            "",
            "output_hc_down.weight",
            "output_hc_up.weight",
            "",
            false,
            false,
            1
        );
        return std::move(head_mix.mixed);
    }

    void clear_gpu_executor() {
        gpu_.reset();
        weights_.set_hybrid_pin_compute(nullptr, 0);
        weights_.clear_hybrid_host_cache();
        weights_.reset_placement();
        gpu_attempted_ = false;
        gpu_state_dirty_ = false;
        gpu_valid_tokens_ = 0;
        gpu_boundary_tokens_ = {0, 0};
        gpu_boundary_tag_ = {0, 0};
    }

    const GgufWeights& weights_;
    DenseCompute& compute_;
    std::size_t context_ = 0;
    std::size_t block_count_ = n_main_layers;
    unsigned eos_primary_ = default_eos_im_end;
    unsigned eos_ple_ = default_eos_endoftext;
    float expert_weight_scale_ = 1.0f;
    float ple_scale_ = 1.0f;
    bool has_ple_table_ = false;
    std::string output_name_;
    Bytes device_weight_bytes_ = 0;
    Qwen4PleHashSpec ple_spec_;
    Vec output_hc_norm_;
    std::vector<LayerParams> layers_;
    Vec mtp_enorm_;
    Vec mtp_hnorm_;
    Vec mtp_hc_head_norm_;
    LayerParams mtp_layer_;
    ModelState state_;
    std::unique_ptr<Qwen4GpuExecutor> gpu_;
    bool gpu_attempted_ = false;
    bool gpu_state_dirty_ = false;
    std::size_t gpu_valid_tokens_ = 0;
    std::array<Qwen4TokenHistoryState, 2> gpu_boundary_history_{};
    std::array<std::size_t, 2> gpu_boundary_tokens_{0, 0};
    std::array<std::uint64_t, 2> gpu_boundary_tag_{0, 0};
};
}  // namespace

std::vector<std::uint64_t> qwen4exp_ple_row_indices(
    const Qwen4PleHashSpec& spec,
    std::span<const unsigned> tokens,
    std::span<const std::uint8_t> is_image_token,
    Qwen4TokenHistoryState* history
) {
    need(
        spec.ngram_size == ple_ngram_size && spec.heads_per_ngram == ple_heads_per_ngram
            && (is_image_token.empty() || is_image_token.size() == tokens.size()),
        "qwen4exp_ple_spec"
    );
    const std::uint32_t eos = spec.eos_token_id;
    const std::uint32_t img_tok =
        spec.image_token_id != 0 ? spec.image_token_id : spec.eos_token_id;
    auto effective_tok = [&](std::size_t i) -> std::uint32_t {
        if (!is_image_token.empty() && is_image_token[i])
            return img_tok;
        return tokens[i];
    };

    std::array<std::uint32_t, 2> prev{eos, eos};
    std::uint32_t prev_count = 0;
    if (history) {
        prev = history->recent_tokens;
        prev_count = std::min<std::uint32_t>(history->recent_count, 2);
    }

    std::vector<std::uint64_t> out(tokens.size() * ple_n_heads);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        std::array<std::uint64_t, ple_ngram_size> ctx{};
        const std::uint32_t cur = effective_tok(i);
        ctx[0] = cur;
        bool cut = false;
        for (std::size_t s = 1; s < ple_ngram_size; ++s) {
            std::int64_t t = -1;
            if (!cut) {
                if (i >= s) {
                    t = effective_tok(i - s);
                } else {
                    const std::size_t back_in_prev = s - i;  // 1 or 2
                    if (back_in_prev <= prev_count) {
                        // prev[prev_count - back_in_prev] is oldest-first
                        t = prev[prev_count - back_in_prev];
                    }
                }
            }
            cut = cut || t < 0 || std::uint32_t(t) == eos;
            ctx[s] = cut ? eos : std::uint64_t(t);
        }
        for (std::size_t n = 2; n <= ple_ngram_size; ++n) {
            std::uint64_t mixed = ctx[0] * spec.multipliers[0];
            for (std::size_t j = 1; j < n; ++j)
                mixed ^= ctx[j] * spec.multipliers[j];
            const std::size_t base = (n - 2) * ple_heads_per_ngram;
            for (std::size_t g = 0; g < ple_heads_per_ngram; ++g) {
                const std::size_t h_i = base + g;
                out[i * ple_n_heads + h_i] =
                    (mixed % spec.head_vocab_sizes[h_i]) + spec.head_offsets[h_i];
            }
        }
    }

    if (history && !tokens.empty()) {
        // Advance oldest-first window of the last 2 effective tokens.
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const std::uint32_t cur = effective_tok(i);
            if (prev_count < 2) {
                prev[prev_count++] = cur;
            } else {
                prev[0] = prev[1];
                prev[1] = cur;
            }
        }
        history->recent_tokens = prev;
        history->recent_count = prev_count;
    }
    return out;
}

std::vector<std::size_t> qwen4exp_qsa_select_positions(
    std::span<const float> idx_q,
    std::span<const float> idx_k_pooled,
    std::size_t visible_tokens,
    std::size_t n_idx_heads,
    std::size_t n_idx_dim,
    std::size_t compress_ratio,
    std::size_t top_k
) {
    need(
        visible_tokens > 0 && n_idx_heads > 0 && n_idx_dim > 0 && compress_ratio > 1
            && top_k % compress_ratio == 0 && idx_q.size() == n_idx_heads * n_idx_dim,
        "qwen4exp_qsa_select_shape"
    );
    const std::size_t n_complete_blocks = visible_tokens / compress_ratio;
    const std::size_t max_blocks = top_k / compress_ratio;
    if (n_complete_blocks <= max_blocks) {
        std::vector<std::size_t> all(visible_tokens);
        std::iota(all.begin(), all.end(), std::size_t{0});
        return all;
    }
    need(
        idx_k_pooled.size() >= n_complete_blocks * n_idx_dim,
        "qwen4exp_qsa_select_shape"
    );
    const float weight = 1.0f / std::sqrt(float(n_idx_dim));
    std::vector<std::pair<float, std::size_t>> scored(n_complete_blocks);
    for (std::size_t b = 0; b < n_complete_blocks; ++b) {
        const float* k_ptr = idx_k_pooled.data() + b * n_idx_dim;
        float score = 0.0f;
        for (std::size_t h = 0; h < n_idx_heads; ++h) {
            const float* q_ptr = idx_q.data() + h * n_idx_dim;
            float dot = 0.0f;
            for (std::size_t d = 0; d < n_idx_dim; ++d)
                dot += q_ptr[d] * k_ptr[d];
            if (dot > 0.0f)
                score += dot * weight;
        }
        scored[b] = {score, b};
    }
    std::nth_element(
        scored.begin(),
        scored.begin() + std::ptrdiff_t(max_blocks),
        scored.end(),
        [](const auto& a, const auto& b) {
            if (a.first != b.first)
                return a.first > b.first;
            return a.second < b.second;
        }
    );
    const std::size_t tail_start = n_complete_blocks * compress_ratio;
    const std::size_t tail_count = visible_tokens - tail_start;
    std::vector<std::size_t> selected;
    selected.reserve(max_blocks * compress_ratio + tail_count);
    for (std::size_t i = 0; i < max_blocks; ++i) {
        const std::size_t base = scored[i].second * compress_ratio;
        for (std::size_t m = 0; m < compress_ratio; ++m)
            selected.push_back(base + m);
    }
    for (std::size_t p = tail_start; p < visible_tokens; ++p)
        selected.push_back(p);
    std::sort(selected.begin(), selected.end());
    return selected;
}

std::vector<std::pair<std::size_t, float>> qwen4exp_moe_route_topk(
    std::span<const float> logits, std::size_t top_k, float weight_scale
) {
    need(!logits.empty() && top_k > 0 && top_k <= logits.size(), "qwen4exp_moe_route");
    float max_v = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
        need(std::isfinite(v), "qwen4exp_moe_nonfinite");
        max_v = std::max(max_v, v);
    }
    std::vector<std::pair<float, std::size_t>> probs(logits.size());
    double sum_all = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float p = std::exp(logits[i] - max_v);
        probs[i] = {p, i};
        sum_all += p;
    }
    need(sum_all > 0.0 && std::isfinite(sum_all), "qwen4exp_moe_nonfinite");
    const double inv_all = 1.0 / sum_all;
    for (auto& [p, _] : probs)
        p = float(double(p) * inv_all);
    std::partial_sort(
        probs.begin(),
        probs.begin() + std::ptrdiff_t(top_k),
        probs.end(),
        [](const auto& a, const auto& b) {
            if (a.first != b.first)
                return a.first > b.first;
            return a.second < b.second;
        }
    );
    double sum_top = 0.0;
    for (std::size_t i = 0; i < top_k; ++i)
        sum_top += probs[i].first;
    const double inv_top = sum_top > 1e-20 ? (double(weight_scale) / sum_top) : 0.0;
    std::vector<std::pair<std::size_t, float>> result;
    result.reserve(top_k);
    for (std::size_t i = 0; i < top_k; ++i)
        result.emplace_back(probs[i].second, float(double(probs[i].first) * inv_top));
    return result;
}

void validate_qwen4exp(const checkpoint::GgufMetadata& m) {
    (void)validate_qwen4exp_metadata(m);
}

void validate_qwen4exp(const checkpoint::GgufCheckpoint& c) {
    (void)validate_qwen4exp_metadata(c);
}

void bind_qwen4exp(GgufWeights& w) {
    const auto& gguf = w.gguf();
    std::size_t block_count = n_main_layers;
    const auto ple_spec = validate_qwen4exp_metadata(gguf, &block_count);

    w.table("token_embd.weight", n_vocab, n_embd);
    if (gguf.has_tensor("output.weight"))
        w.matrix("output.weight", n_vocab, n_embd);
    bind_hc_norm(w, "output_hc_norm.weight");
    w.matrix("output_hc_down.weight", hc_low_rank, hc_dim);
    w.matrix("output_hc_up.weight", hc_dim, hc_low_rank);

    // Companion Engram/PLE table (host RAM / disk via GgufWeights::table()).
    std::uint64_t min_ple_rows = 0;
    for (std::size_t h = 0; h < ple_n_heads; ++h) {
        min_ple_rows = std::max<std::uint64_t>(
            min_ple_rows,
            std::uint64_t(ple_spec.head_offsets[h]) + ple_spec.head_vocab_sizes[h]
        );
    }
    const auto& ple_tensor = gguf.tensor("per_layer_token_embd.weight");
    need(
        ple_tensor.rank == 2 && ple_tensor.shape[0] == ple_head_dim
            && ple_tensor.shape[1] >= min_ple_rows,
        "gguf_text_table"
    );
    w.table("per_layer_token_embd.weight", ple_tensor.shape[1], ple_head_dim);
    if (gguf.has_tensor("per_layer_token_embd.scale"))
        w.vector("per_layer_token_embd.scale", {1});

    for (std::size_t il = 0; il < n_main_layers; ++il)
        bind_layer_tensors(w, il);

    // Optional embedded blk.40 MTP speculative head.
    for (std::size_t il = n_main_layers; il < block_count; ++il) {
        bind_layer_tensors(w, il);
        w.matrix(blk(il, "nextn.eh_proj.weight"), n_embd, 2 * n_embd);
        w.vector(blk(il, "nextn.enorm.weight"), {n_embd});
        bind_hc_norm(w, blk(il, "nextn.hnorm.weight"));
        bind_hc_norm(w, blk(il, "nextn.hc_head_norm.weight"));
        w.matrix(blk(il, "nextn.hc_head_down.weight"), hc_low_rank, hc_dim);
        w.matrix(blk(il, "nextn.hc_head_up.weight"), hc_dim, hc_low_rank);
    }

    w.finish();
}

std::size_t qwen4exp_state_bytes(std::size_t context) {
    need(context > 0 && context <= max_context, "gguf_text_context_bound");
    constexpr std::size_t n_recr = 30;
    constexpr std::size_t n_qsa = 10;
    const std::size_t deltanet_bytes =
        n_recr
            * (ssm_conv_hist * ssm_conv_channels
               + ssm_v_heads * ssm_state_size * ssm_state_size)
            * sizeof(float)
        + ple_conv_hist * hc_dim * sizeof(float);
    const std::size_t qsa_layer_bytes = (2 * context * n_embd_kv + context * idx_dim
                                         + (context / idx_compress_ratio) * idx_dim)
                                        * sizeof(std::uint16_t);
    return deltanet_bytes + n_qsa * qsa_layer_bytes + sizeof(Qwen4TokenHistoryState);
}

std::size_t qwen4exp_device_state_bytes(
    std::size_t context, bool include_mtp, std::size_t mtp_draft_len
) {
    const std::size_t base = qwen4exp_state_bytes(context);
    constexpr std::size_t n_recr = 30;
    const std::size_t deltanet_bytes =
        n_recr
            * (ssm_conv_hist * ssm_conv_channels
               + ssm_v_heads * ssm_state_size * ssm_state_size)
            * sizeof(float)
        + ple_conv_hist * hc_dim * sizeof(float);
    // Device mirrors store K/V as 2 * context * n_embd_kv FP16 and idx_k raw/pooled
    // inside a 2 * context * idx_dim FP16 mirror; add 1-layer resize headroom so
    // growing a mirror in place never trips VRAM admission.
    const std::size_t qsa_layer_bytes =
        (2 * context * n_embd_kv + 2 * context * idx_dim) * sizeof(std::uint16_t);
    const std::size_t device_qsa_extra =
        (10 * context * idx_dim * 3 / 4) * sizeof(std::uint16_t) + qsa_layer_bytes;
    // Small F32 norm/SSM/conv parameters + pointer tables + activation reserve on
    // device.
    constexpr std::size_t resident_param_bytes = 32ULL * 1024 * 1024;
    // When MTP is enabled, reserve blk.40 QSA mirror + `mtp_draft_len`
    // DeltaNet/PLE rollback snapshots.
    const std::size_t mtp_extra =
        include_mtp ? (qsa_layer_bytes + mtp_draft_len * deltanet_bytes) : 0;
    return base + device_qsa_extra + mtp_extra + resident_param_bytes;
}

std::unique_ptr<Model> qwen4exp_model(
    const GgufWeights& weights,
    DenseCompute& compute,
    std::size_t context,
    std::uint32_t /*initial_variant_id*/
) {
    return std::make_unique<Qwen4ExpModel>(weights, compute, context);
}
}  // namespace kadan::text
