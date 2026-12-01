#include "kadan/inkling_trainer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace kadan {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr std::size_t kGib = 1024ULL * 1024 * 1024;
constexpr std::size_t kMib = 1024ULL * 1024;

bool is_looped_phys_layer(std::uint8_t phys_layer) {
    return phys_layer >= InklingGeometry::loop_start
           && phys_layer < InklingGeometry::loop_end;
}

float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

void atomic_replace_file(
    const std::filesystem::path& tmp_path, const std::filesystem::path& dst_path
) {
#ifdef _WIN32
    if (!MoveFileExW(
            tmp_path.c_str(),
            dst_path.c_str(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH
        )) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        throw std::runtime_error("inkling_train_ckpt_atomic_rename_failed");
    }
#else
    std::error_code ec;
    std::filesystem::rename(tmp_path, dst_path, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        throw std::runtime_error("inkling_train_ckpt_atomic_rename_failed");
    }
#endif
}

struct ByteWriter {
    std::vector<std::byte> out;

    template <class T> void write_le(T value) {
        static_assert(std::is_trivially_copyable_v<T>);
        const std::size_t pos = out.size();
        out.resize(pos + sizeof(T));
        std::memcpy(out.data() + pos, &value, sizeof(T));
    }

    void write_string(std::string_view s) {
        if (s.size() > 65535u)
            throw std::invalid_argument("inkling_train_ckpt_string_too_long");
        write_le<std::uint16_t>(static_cast<std::uint16_t>(s.size()));
        const std::size_t pos = out.size();
        out.resize(pos + s.size());
        if (!s.empty())
            std::memcpy(out.data() + pos, s.data(), s.size());
    }

    void write_f32_vec(std::span<const float> values) {
        write_le<std::uint64_t>(static_cast<std::uint64_t>(values.size()));
        if (values.empty())
            return;
        const std::size_t bytes = values.size() * sizeof(float);
        const std::size_t pos = out.size();
        out.resize(pos + bytes);
        std::memcpy(out.data() + pos, values.data(), bytes);
    }

    void write_tensor(const TrainableTensor& t) {
        write_le<std::uint64_t>(static_cast<std::uint64_t>(t.rows));
        write_le<std::uint64_t>(static_cast<std::uint64_t>(t.cols));
        write_f32_vec(t.weight);
        write_f32_vec(t.m);
        write_f32_vec(t.v);
    }
};

struct ByteReader {
    std::span<const std::byte> data;
    std::size_t offset = 0;

    std::size_t remaining() const {
        return data.size() - offset;
    }

    template <class T> T read_le() {
        static_assert(std::is_trivially_copyable_v<T>);
        if (remaining() < sizeof(T))
            throw std::runtime_error("inkling_train_ckpt_truncated");
        T value{};
        std::memcpy(&value, data.data() + offset, sizeof(T));
        offset += sizeof(T);
        return value;
    }

    std::string read_string() {
        const auto len = read_le<std::uint16_t>();
        if (remaining() < len)
            throw std::runtime_error("inkling_train_ckpt_truncated_string");
        std::string s(len, '\0');
        if (len > 0)
            std::memcpy(s.data(), data.data() + offset, len);
        offset += len;
        return s;
    }

    std::vector<float> read_f32_vec(std::size_t expected_count) {
        const auto count = static_cast<std::size_t>(read_le<std::uint64_t>());
        if (count != expected_count)
            throw std::runtime_error("inkling_train_ckpt_tensor_size_mismatch");
        const std::size_t bytes = count * sizeof(float);
        if (remaining() < bytes)
            throw std::runtime_error("inkling_train_ckpt_truncated_tensor");
        std::vector<float> out(count);
        if (bytes > 0)
            std::memcpy(out.data(), data.data() + offset, bytes);
        offset += bytes;
        for (float v : out) {
            if (!std::isfinite(v))
                throw std::runtime_error("inkling_train_ckpt_nonfinite");
        }
        return out;
    }

    TrainableTensor read_tensor(std::size_t expected_rows, std::size_t expected_cols) {
        const auto r = static_cast<std::size_t>(read_le<std::uint64_t>());
        const auto c = static_cast<std::size_t>(read_le<std::uint64_t>());
        if (r != expected_rows || c != expected_cols)
            throw std::runtime_error("inkling_train_ckpt_tensor_shape_mismatch");
        const std::size_t n = r * c;
        TrainableTensor t;
        t.rows = r;
        t.cols = c;
        t.weight = read_f32_vec(n);
        t.m = read_f32_vec(n);
        t.v = read_f32_vec(n);
        t.grad.assign(n, 0.0f);
        return t;
    }
};

bool tensor_grads_finite(const TrainableTensor& t) {
    for (float g : t.grad) {
        if (!std::isfinite(g))
            return false;
    }
    return true;
}

double tensor_grad_sq_norm(const TrainableTensor& t) {
    double acc = 0.0;
    for (float g : t.grad)
        acc += double(g) * double(g);
    return acc;
}

void scale_tensor_grad(TrainableTensor& t, float factor) {
    for (float& g : t.grad)
        g *= factor;
}

void adamw_update_tensor(
    TrainableTensor& t,
    float lr,
    float weight_decay,
    float beta1,
    float beta2,
    float eps,
    float inv_bc1,
    float inv_bc2
) {
    const std::size_t n = t.weight.size();
    const float decay = 1.0f - lr * weight_decay;
    for (std::size_t i = 0; i < n; ++i) {
        const float g = t.grad[i];
        t.m[i] = beta1 * t.m[i] + (1.0f - beta1) * g;
        t.v[i] = beta2 * t.v[i] + (1.0f - beta2) * g * g;
        const float m_hat = t.m[i] * inv_bc1;
        const float v_hat = t.v[i] * inv_bc2;
        t.weight[i] = t.weight[i] * decay - lr * m_hat / (std::sqrt(v_hat) + eps);
    }
}

void init_kaiming_uniform(
    TrainableTensor& t, std::size_t fan_in, std::mt19937_64& rng
) {
    const float bound =
        fan_in > 0 ? std::sqrt(1.0f / static_cast<float>(fan_in)) : 0.01f;
    std::uniform_real_distribution<float> dist(-bound, bound);
    for (float& w : t.weight)
        w = dist(rng);
}

}  // namespace

void validate_train_config(const AdapterTrainConfig& config) {
    if (config.domain == AdapterDomain::cognitive) {
        if (config.adapter_kind != AdapterKind::lora || config.residual_ffn_dim != 0)
            throw std::invalid_argument("inkling_train_cognitive_no_residual_ffn");
        if (config.weight_variant != "base")
            throw std::invalid_argument("inkling_train_cognitive_requires_base");
    } else if (config.domain == AdapterDomain::harness) {
        if (config.weight_variant != "base")
            throw std::invalid_argument("inkling_train_harness_requires_base");
    } else if (
        config.weight_variant != "base" && config.weight_variant != "abliterated"
    ) {
        throw std::invalid_argument("inkling_train_invalid_weight_variant");
    }

    const bool has_lora = config.adapter_kind == AdapterKind::lora
                          || config.adapter_kind == AdapterKind::bundle;
    const bool has_ffn = config.adapter_kind == AdapterKind::residual_ffn
                         || config.adapter_kind == AdapterKind::bundle;
    if (has_lora) {
        if (config.lora_rank == 0 || config.lora_rank > kMaxStackedLoraRank)
            throw std::invalid_argument("inkling_train_invalid_lora_rank");
        if (!std::isfinite(config.lora_alpha) || config.lora_alpha <= 0.0f)
            throw std::invalid_argument("inkling_train_invalid_lora_alpha");
    }
    if (has_ffn) {
        if (config.residual_ffn_dim == 0 || config.residual_ffn_dim > kMaxResidualFfnDim
            || (config.residual_ffn_dim % 32u) != 0u)
            throw std::invalid_argument("inkling_train_invalid_ffn_dim");
        if (!std::isfinite(config.ffn_scale) || config.ffn_scale <= 0.0f)
            throw std::invalid_argument("inkling_train_invalid_ffn_scale");
    }

    if (!std::isfinite(config.learning_rate) || config.learning_rate <= 0.0f
        || !std::isfinite(config.min_learning_rate) || config.min_learning_rate < 0.0f
        || config.min_learning_rate > config.learning_rate)
        throw std::invalid_argument("inkling_train_invalid_learning_rate");
    if (!std::isfinite(config.weight_decay) || config.weight_decay < 0.0f)
        throw std::invalid_argument("inkling_train_invalid_weight_decay");
    if (!std::isfinite(config.beta1) || config.beta1 <= 0.0f || config.beta1 >= 1.0f
        || !std::isfinite(config.beta2) || config.beta2 <= 0.0f || config.beta2 >= 1.0f
        || !std::isfinite(config.eps) || config.eps <= 0.0f)
        throw std::invalid_argument("inkling_train_invalid_adamw_params");
    if (!std::isfinite(config.max_grad_norm) || config.max_grad_norm <= 0.0f
        || !std::isfinite(config.loop_grad_clip_norm)
        || config.loop_grad_clip_norm <= 0.0f
        || !std::isfinite(config.loop_residual_scale)
        || config.loop_residual_scale <= 0.0f || config.loop_residual_scale > 1.0f)
        throw std::invalid_argument("inkling_train_invalid_stability_params");
    if (!std::isfinite(config.kl_beta) || config.kl_beta < 0.0f)
        throw std::invalid_argument("inkling_train_invalid_kl_beta");
    if (config.grad_accum_steps == 0 || config.max_steps == 0
        || config.max_steps_this_slice == 0 || config.max_seq_len == 0
        || config.max_seq_len > 32768u)
        throw std::invalid_argument("inkling_train_invalid_schedule");
}

TrainingVramEstimate inkling_training_vram_bytes(
    const AdapterTrainConfig& config, std::size_t frozen_cognitive_rank
) {
    validate_train_config(config);
    TrainingVramEstimate est;

    const bool has_lora = config.adapter_kind == AdapterKind::lora
                          || config.adapter_kind == AdapterKind::bundle;
    const bool has_ffn = config.adapter_kind == AdapterKind::residual_ffn
                         || config.adapter_kind == AdapterKind::bundle;

    std::size_t lora_params = 0;
    if (has_lora) {
        for (std::size_t idx = 0; idx < kTotalLoraTargets; ++idx) {
            const auto dims = lora_target_dims(lora_target_from_index(idx));
            lora_params += (dims.in + dims.out) * std::size_t(config.lora_rank);
        }
    }
    std::size_t ffn_params = 0;
    if (has_ffn) {
        ffn_params = InklingGeometry::n_phys * 3u * InklingGeometry::n_embd
                     * std::size_t(config.residual_ffn_dim);
    }

    est.trainable_params = lora_params + ffn_params;
    // Per trainable parameter: FP32 master weight + FP32 grad + AdamW m + AdamW v = 16
    // B.
    est.optimizer_state_bytes = est.trainable_params * 4u * sizeof(float);

    // Activation checkpointing across 48 logical slots (FP16 residual input per slot)
    // plus one physical layer's active backward scratch (F32 activations + gradients).
    const std::size_t slot_ckpt = InklingGeometry::n_slots * config.max_seq_len
                                  * InklingGeometry::n_embd * sizeof(std::uint16_t);
    const std::size_t layer_scratch =
        config.max_seq_len
        * (4u * InklingGeometry::n_embd + 2u * InklingGeometry::n_embd_q
           + 2u * std::size_t(config.residual_ffn_dim))
        * sizeof(float);
    est.activation_ckpt_bytes = slot_ckpt + layer_scratch;

    if (frozen_cognitive_rank > 0)
        est.frozen_cognitive_bytes =
            inkling_stacked_lora_vram_bytes(frozen_cognitive_rank);

    est.total_training_bytes = est.optimizer_state_bytes + est.activation_ckpt_bytes
                               + est.frozen_cognitive_bytes;
    return est;
}

TrainingTierRecommendation recommend_training_tier(
    std::size_t available_vram_bytes, std::size_t base_model_vram_bytes
) {
    TrainingTierRecommendation rec;
    // Keep at least 512 MiB physical headroom for CUDA context and OS stability.
    constexpr std::size_t kSafetyMargin = 512ULL * kMib;
    if (available_vram_bytes <= base_model_vram_bytes + kSafetyMargin) {
        rec.supported = false;
        rec.reason = "Not enough free graphics memory above the resident model for "
                     "Deep Dreaming; "
                     "Light Dreaming is recommended on this computer.";
        return rec;
    }
    const std::size_t headroom =
        available_vram_bytes - base_model_vram_bytes - kSafetyMargin;

    // Try high-capacity tier first (d_ff=256, rank 32 cog / 16 domain, 2048 seq).
    AdapterTrainConfig high_cfg;
    high_cfg.domain = AdapterDomain::chat;
    high_cfg.adapter_kind = AdapterKind::bundle;
    high_cfg.lora_rank = 16;
    high_cfg.lora_alpha = 32.0f;
    high_cfg.residual_ffn_dim = 256;
    high_cfg.max_seq_len = 2048;
    const auto high_est = inkling_training_vram_bytes(high_cfg, 32);
    if (headroom >= high_est.total_training_bytes
        && available_vram_bytes >= 20ULL * kGib) {
        rec.supported = true;
        rec.recommended_ffn_dim = 256;
        rec.recommended_cognitive_rank = 32;
        rec.recommended_domain_rank = 16;
        rec.recommended_max_seq_len = 2048;
        rec.estimated_training_vram_bytes = high_est.total_training_bytes;
        rec.reason = "Full-capacity Deep Dreaming supported.";
        return rec;
    }

    // Compact tier (d_ff=128, rank 16 cog / 8 domain, 1024 seq) fits ~550-700 MiB
    // headroom.
    AdapterTrainConfig compact_cfg;
    compact_cfg.domain = AdapterDomain::chat;
    compact_cfg.adapter_kind = AdapterKind::bundle;
    compact_cfg.lora_rank = 8;
    compact_cfg.lora_alpha = 16.0f;
    compact_cfg.residual_ffn_dim = 128;
    compact_cfg.max_seq_len = 1024;
    const auto compact_est = inkling_training_vram_bytes(compact_cfg, 16);
    if (headroom >= compact_est.total_training_bytes) {
        rec.supported = true;
        rec.recommended_ffn_dim = 128;
        rec.recommended_cognitive_rank = 16;
        rec.recommended_domain_rank = 8;
        rec.recommended_max_seq_len = 1024;
        rec.estimated_training_vram_bytes = compact_est.total_training_bytes;
        rec.reason = "Compact Deep Dreaming supported.";
        return rec;
    }

    rec.supported = false;
    rec.estimated_training_vram_bytes = compact_est.total_training_bytes;
    rec.reason = "Available graphics memory is too tight for Deep Dreaming; "
                 "Light Dreaming is recommended on this computer.";
    return rec;
}

void AdapterTrainState::zero_grads() {
    for (auto& pair : lora_layers) {
        pair.a.zero_grad();
        pair.b.zero_grad();
    }
    for (auto& fl : residual_ffn_layers) {
        fl.w_gate.zero_grad();
        fl.w_up.zero_grad();
        fl.w_down.zero_grad();
    }
}

std::size_t AdapterTrainState::total_parameters() const {
    std::size_t total = 0;
    for (const auto& pair : lora_layers)
        total += pair.a.size() + pair.b.size();
    for (const auto& fl : residual_ffn_layers)
        total += fl.w_gate.size() + fl.w_up.size() + fl.w_down.size();
    return total;
}

AdapterTrainState init_fresh_train_state(const AdapterTrainConfig& config) {
    validate_train_config(config);
    AdapterTrainState state;
    state.config = config;
    std::mt19937_64 rng(config.seed);

    const bool has_lora = config.adapter_kind == AdapterKind::lora
                          || config.adapter_kind == AdapterKind::bundle;
    const bool has_ffn = config.adapter_kind == AdapterKind::residual_ffn
                         || config.adapter_kind == AdapterKind::bundle;

    if (has_lora) {
        state.lora_layers.reserve(kTotalLoraTargets);
        for (std::size_t idx = 0; idx < kTotalLoraTargets; ++idx) {
            const auto key = lora_target_from_index(idx);
            const auto dims = lora_target_dims(key);
            TrainableLoraPair pair;
            pair.key = key;
            pair.in = dims.in;
            pair.out = dims.out;
            pair.rank = config.lora_rank;
            pair.a.resize_zero(pair.rank, pair.in);
            pair.b.resize_zero(pair.out, pair.rank);
            // Kaiming uniform init on A, strict zero-init on B -> exact identity at
            // step 0.
            init_kaiming_uniform(pair.a, pair.in, rng);
            state.lora_layers.push_back(std::move(pair));
        }
    }

    if (has_ffn) {
        state.residual_ffn_layers.reserve(InklingGeometry::n_phys);
        for (std::uint8_t ip = 0; ip < InklingGeometry::n_phys; ++ip) {
            TrainableResidualFfnLayer fl;
            fl.phys_layer = ip;
            fl.hidden_dim = config.residual_ffn_dim;
            fl.embd_dim = InklingGeometry::n_embd;
            fl.w_gate.resize_zero(fl.hidden_dim, fl.embd_dim);
            fl.w_up.resize_zero(fl.hidden_dim, fl.embd_dim);
            fl.w_down.resize_zero(fl.embd_dim, fl.hidden_dim);
            // Seeded init on W_gate/W_up, strict zero-init on W_down -> exact identity.
            init_kaiming_uniform(fl.w_gate, fl.embd_dim, rng);
            init_kaiming_uniform(fl.w_up, fl.embd_dim, rng);
            state.residual_ffn_layers.push_back(std::move(fl));
        }
    }

    return state;
}

InklingAdapter export_fp16_adapter(const AdapterTrainState& state) {
    validate_train_config(state.config);
    InklingAdapter adp;
    adp.meta.format_version = kInklingAdapterFormatVersion;
    adp.meta.adapter_kind = state.config.adapter_kind;
    adp.meta.domain = state.config.domain;
    adp.meta.rank = state.config.lora_rank;
    adp.meta.alpha = state.config.lora_alpha;
    adp.meta.hidden_dim = state.config.residual_ffn_dim;
    adp.meta.ffn_scale = state.config.ffn_scale;
    adp.meta.adapter_id = state.config.adapter_id;
    adp.meta.base_model_id = state.config.base_model_id;
    adp.meta.weight_variant = state.config.weight_variant;
    adp.meta.quant = state.config.quant;

    auto to_fp16 = [](const std::vector<float>& src) {
        std::vector<std::uint16_t> out(src.size());
        for (std::size_t i = 0; i < src.size(); ++i)
            out[i] = f32_to_fp16(src[i]);
        return out;
    };

    adp.lora_layers.reserve(state.lora_layers.size());
    for (const auto& pair : state.lora_layers) {
        LoraMatrixPair dst;
        dst.key = pair.key;
        dst.in = pair.in;
        dst.out = pair.out;
        dst.rank = pair.rank;
        dst.a_fp16 = to_fp16(pair.a.weight);
        dst.b_fp16 = to_fp16(pair.b.weight);
        adp.lora_layers.push_back(std::move(dst));
    }

    adp.residual_ffn_layers.reserve(state.residual_ffn_layers.size());
    for (const auto& fl : state.residual_ffn_layers) {
        ResidualFfnLayer dst;
        dst.phys_layer = fl.phys_layer;
        dst.hidden_dim = fl.hidden_dim;
        dst.w_gate_fp16 = to_fp16(fl.w_gate.weight);
        dst.w_up_fp16 = to_fp16(fl.w_up.weight);
        dst.w_down_fp16 = to_fp16(fl.w_down.weight);
        adp.residual_ffn_layers.push_back(std::move(dst));
    }

    validate_inkling_adapter(adp);
    return adp;
}

void lora_forward_train(
    const TrainableLoraPair& pair,
    std::span<const float> x,
    std::span<float> y,
    std::span<float> mid_out,
    std::size_t rows,
    float alpha,
    float scale
) {
    if (pair.rank == 0 || rows == 0)
        return;
    if (x.size() != rows * pair.in || y.size() != rows * pair.out
        || mid_out.size() != rows * pair.rank)
        throw std::invalid_argument("lora_forward_train_shape");

    const float eff_scale = scale * (alpha / static_cast<float>(pair.rank));
    for (std::size_t row = 0; row < rows; ++row) {
        const float* xrow = x.data() + row * pair.in;
        float* mrow = mid_out.data() + row * pair.rank;
        for (std::size_t r = 0; r < pair.rank; ++r) {
            const float* arow = pair.a.weight.data() + r * pair.in;
            double sum = 0.0;
            for (std::size_t i = 0; i < pair.in; ++i)
                sum += double(arow[i]) * double(xrow[i]);
            mrow[r] = static_cast<float>(sum);
        }
        if (eff_scale == 0.0f)
            continue;
        float* yrow = y.data() + row * pair.out;
        for (std::size_t o = 0; o < pair.out; ++o) {
            const float* brow = pair.b.weight.data() + o * pair.rank;
            double sum = 0.0;
            for (std::size_t r = 0; r < pair.rank; ++r)
                sum += double(brow[r]) * double(mrow[r]);
            yrow[o] += static_cast<float>(double(eff_scale) * sum);
        }
    }
}

void lora_backward_accumulate(
    TrainableLoraPair& pair,
    std::span<const float> x,
    std::span<const float> mid,
    std::span<const float> dy,
    std::span<float> dx_accum,
    std::size_t rows,
    float alpha,
    float scale
) {
    if (pair.rank == 0 || rows == 0 || scale == 0.0f)
        return;
    if (x.size() != rows * pair.in || mid.size() != rows * pair.rank
        || dy.size() != rows * pair.out)
        throw std::invalid_argument("lora_backward_shape");
    if (!dx_accum.empty() && dx_accum.size() != rows * pair.in)
        throw std::invalid_argument("lora_backward_dx_shape");

    const float eff_scale = scale * (alpha / static_cast<float>(pair.rank));
    std::vector<float> dmid(pair.rank, 0.0f);

    for (std::size_t row = 0; row < rows; ++row) {
        const float* xrow = x.data() + row * pair.in;
        const float* mrow = mid.data() + row * pair.rank;
        const float* dyrow = dy.data() + row * pair.out;

        // dB[o, r] += eff_scale * dy[o] * mid[r]
        // dmid[r]   = eff_scale * sum_o B[o, r] * dy[o]
        std::fill(dmid.begin(), dmid.end(), 0.0f);
        for (std::size_t o = 0; o < pair.out; ++o) {
            const float s_dy = eff_scale * dyrow[o];
            const float* brow = pair.b.weight.data() + o * pair.rank;
            float* dbrow = pair.b.grad.data() + o * pair.rank;
            for (std::size_t r = 0; r < pair.rank; ++r) {
                dbrow[r] += s_dy * mrow[r];
                dmid[r] += s_dy * brow[r];
            }
        }

        // dA[r, i] += dmid[r] * x[i]
        // dx[i]    += sum_r A[r, i] * dmid[r]
        float* dxrow = dx_accum.empty() ? nullptr : (dx_accum.data() + row * pair.in);
        for (std::size_t r = 0; r < pair.rank; ++r) {
            const float dm = dmid[r];
            const float* arow = pair.a.weight.data() + r * pair.in;
            float* darow = pair.a.grad.data() + r * pair.in;
            for (std::size_t i = 0; i < pair.in; ++i) {
                darow[i] += dm * xrow[i];
                if (dxrow)
                    dxrow[i] += dm * arow[i];
            }
        }
    }
}

void frozen_lora_backward_input(
    const StackedLoraEntry& frozen_entry,
    std::span<const float> dy,
    std::span<float> dx_accum,
    std::size_t rows,
    float scale
) {
    if (frozen_entry.rank == 0 || rows == 0 || scale == 0.0f || dx_accum.empty())
        return;
    if (dy.size() != rows * frozen_entry.out
        || dx_accum.size() != rows * frozen_entry.in)
        throw std::invalid_argument("frozen_lora_backward_shape");

    // StackedLoraEntry.b_fp16 is already pre-scaled by alpha / rank.
    std::vector<float> dmid(frozen_entry.rank, 0.0f);
    for (std::size_t row = 0; row < rows; ++row) {
        const float* dyrow = dy.data() + row * frozen_entry.out;
        float* dxrow = dx_accum.data() + row * frozen_entry.in;
        std::fill(dmid.begin(), dmid.end(), 0.0f);
        for (std::size_t o = 0; o < frozen_entry.out; ++o) {
            const float s_dy = scale * dyrow[o];
            const std::uint16_t* brow =
                frozen_entry.b_fp16.data() + o * frozen_entry.rank;
            for (std::size_t r = 0; r < frozen_entry.rank; ++r)
                dmid[r] += s_dy * fp16_to_f32(brow[r]);
        }
        for (std::size_t r = 0; r < frozen_entry.rank; ++r) {
            const float dm = dmid[r];
            const std::uint16_t* arow =
                frozen_entry.a_fp16.data() + r * frozen_entry.in;
            for (std::size_t i = 0; i < frozen_entry.in; ++i)
                dxrow[i] += dm * fp16_to_f32(arow[i]);
        }
    }
}

void residual_ffn_forward_train(
    const TrainableResidualFfnLayer& layer,
    std::span<const float> x,
    std::span<float> y,
    ResidualFfnActivationCache& cache,
    std::size_t rows,
    float ffn_scale
) {
    if (layer.hidden_dim == 0 || rows == 0)
        return;
    const std::size_t d = layer.embd_dim;
    const std::size_t h_dim = layer.hidden_dim;
    if (x.size() != rows * d || y.size() != rows * d)
        throw std::invalid_argument("residual_ffn_forward_train_shape");

    cache.gate_pre.resize(rows * h_dim);
    cache.up_pre.resize(rows * h_dim);
    cache.act_mid.resize(rows * h_dim);

    for (std::size_t row = 0; row < rows; ++row) {
        const float* xrow = x.data() + row * d;
        float* g_out = cache.gate_pre.data() + row * h_dim;
        float* u_out = cache.up_pre.data() + row * h_dim;
        float* m_out = cache.act_mid.data() + row * h_dim;

        for (std::size_t h = 0; h < h_dim; ++h) {
            const float* wg = layer.w_gate.weight.data() + h * d;
            const float* wu = layer.w_up.weight.data() + h * d;
            double gsum = 0.0;
            double usum = 0.0;
            for (std::size_t i = 0; i < d; ++i) {
                const double xv = xrow[i];
                gsum += double(wg[i]) * xv;
                usum += double(wu[i]) * xv;
            }
            const float gf = static_cast<float>(gsum);
            const float uf = static_cast<float>(usum);
            g_out[h] = gf;
            u_out[h] = uf;
            m_out[h] = (gf * sigmoid_f32(gf)) * uf;
        }

        if (ffn_scale == 0.0f)
            continue;
        float* yrow = y.data() + row * d;
        for (std::size_t o = 0; o < d; ++o) {
            const float* wd = layer.w_down.weight.data() + o * h_dim;
            double sum = 0.0;
            for (std::size_t h = 0; h < h_dim; ++h)
                sum += double(wd[h]) * double(m_out[h]);
            yrow[o] += static_cast<float>(double(ffn_scale) * sum);
        }
    }
}

void residual_ffn_backward_accumulate(
    TrainableResidualFfnLayer& layer,
    std::span<const float> x,
    const ResidualFfnActivationCache& cache,
    std::span<const float> dy,
    std::span<float> dx_accum,
    std::size_t rows,
    float ffn_scale
) {
    if (layer.hidden_dim == 0 || rows == 0 || ffn_scale == 0.0f)
        return;
    const std::size_t d = layer.embd_dim;
    const std::size_t h_dim = layer.hidden_dim;
    if (x.size() != rows * d || dy.size() != rows * d
        || cache.gate_pre.size() != rows * h_dim || cache.up_pre.size() != rows * h_dim
        || cache.act_mid.size() != rows * h_dim)
        throw std::invalid_argument("residual_ffn_backward_shape");
    if (!dx_accum.empty() && dx_accum.size() != rows * d)
        throw std::invalid_argument("residual_ffn_backward_dx_shape");

    std::vector<float> dact(h_dim, 0.0f);
    for (std::size_t row = 0; row < rows; ++row) {
        const float* xrow = x.data() + row * d;
        const float* dyrow = dy.data() + row * d;
        const float* g_pre = cache.gate_pre.data() + row * h_dim;
        const float* u_pre = cache.up_pre.data() + row * h_dim;
        const float* m_act = cache.act_mid.data() + row * h_dim;

        // dW_down[o, h] += ffn_scale * dy[o] * m_act[h]
        // dact[h]        = ffn_scale * sum_o W_down[o, h] * dy[o]
        std::fill(dact.begin(), dact.end(), 0.0f);
        for (std::size_t o = 0; o < d; ++o) {
            const float s_dy = ffn_scale * dyrow[o];
            const float* wd = layer.w_down.weight.data() + o * h_dim;
            float* dwd = layer.w_down.grad.data() + o * h_dim;
            for (std::size_t h = 0; h < h_dim; ++h) {
                dwd[h] += s_dy * m_act[h];
                dact[h] += s_dy * wd[h];
            }
        }

        // m_act[h] = silu(g) * u
        // d_u = dact * silu(g)
        // d_g = dact * u * sig(g) * (1 + g * (1 - sig(g)))
        float* dxrow = dx_accum.empty() ? nullptr : (dx_accum.data() + row * d);
        for (std::size_t h = 0; h < h_dim; ++h) {
            const float g = g_pre[h];
            const float u = u_pre[h];
            const float sig = sigmoid_f32(g);
            const float silu_g = g * sig;
            const float dsilu = sig * (1.0f + g * (1.0f - sig));
            const float dg = dact[h] * u * dsilu;
            const float du = dact[h] * silu_g;

            const float* wg = layer.w_gate.weight.data() + h * d;
            const float* wu = layer.w_up.weight.data() + h * d;
            float* dwg = layer.w_gate.grad.data() + h * d;
            float* dwu = layer.w_up.grad.data() + h * d;
            for (std::size_t i = 0; i < d; ++i) {
                dwg[i] += dg * xrow[i];
                dwu[i] += du * xrow[i];
                if (dxrow)
                    dxrow[i] += dg * wg[i] + du * wu[i];
            }
        }
    }
}

std::vector<float> compute_reference_log_probs(
    std::span<const float> ref_logits,
    std::span<const unsigned> targets,
    std::span<const std::uint8_t> assistant_mask,
    std::size_t vocab_size
) {
    const std::size_t seq_len = targets.size();
    if (vocab_size == 0 || assistant_mask.size() != seq_len
        || ref_logits.size() != seq_len * vocab_size)
        throw std::invalid_argument("reference_log_probs_shape");

    std::vector<float> out(seq_len, 0.0f);
    for (std::size_t t = 0; t < seq_len; ++t) {
        if (assistant_mask[t] == 0u)
            continue;
        const unsigned tgt = targets[t];
        if (tgt >= vocab_size)
            throw std::invalid_argument("reference_log_probs_target_oob");
        const float* row = ref_logits.data() + t * vocab_size;
        float max_v = row[0];
        for (std::size_t v = 1; v < vocab_size; ++v)
            max_v = std::max(max_v, row[v]);
        double sum_exp = 0.0;
        for (std::size_t v = 0; v < vocab_size; ++v)
            sum_exp += std::exp(double(row[v] - max_v));
        const double lse = double(max_v) + std::log(sum_exp);
        out[t] = static_cast<float>(double(row[tgt]) - lse);
    }
    return out;
}

LossMetrics compute_weighted_assistant_loss(
    std::span<const float> logits,
    std::span<const unsigned> targets,
    std::span<const std::uint8_t> assistant_mask,
    std::size_t vocab_size,
    float advantage_weight,
    std::span<float> d_logits_out,
    std::span<const float> ref_log_probs,
    float kl_beta
) {
    const std::size_t seq_len = targets.size();
    if (vocab_size == 0 || assistant_mask.size() != seq_len
        || logits.size() != seq_len * vocab_size
        || d_logits_out.size() != seq_len * vocab_size)
        throw std::invalid_argument("weighted_assistant_loss_shape");
    if (!ref_log_probs.empty() && ref_log_probs.size() != seq_len)
        throw std::invalid_argument("weighted_assistant_loss_ref_shape");
    if (!std::isfinite(advantage_weight) || advantage_weight < 0.0f
        || !std::isfinite(kl_beta) || kl_beta < 0.0f)
        throw std::invalid_argument("weighted_assistant_loss_invalid_weight");

    std::fill(d_logits_out.begin(), d_logits_out.end(), 0.0f);

    std::size_t active_tokens = 0;
    for (std::uint8_t m : assistant_mask) {
        if (m != 0u)
            ++active_tokens;
    }

    LossMetrics metrics;
    metrics.active_assistant_tokens = active_tokens;
    if (active_tokens == 0)
        return metrics;

    const double inv_n = 1.0 / static_cast<double>(active_tokens);
    const double w_ce = double(advantage_weight) * inv_n;
    const bool use_kl = !ref_log_probs.empty() && kl_beta > 0.0f;
    const double w_kl = use_kl ? (double(kl_beta) * inv_n) : 0.0;

    double ce_acc = 0.0;
    double kl_acc = 0.0;
    std::vector<double> probs(vocab_size);

    for (std::size_t t = 0; t < seq_len; ++t) {
        if (assistant_mask[t] == 0u)
            continue;
        const unsigned tgt = targets[t];
        if (tgt >= vocab_size)
            throw std::invalid_argument("weighted_assistant_loss_target_oob");

        const float* row = logits.data() + t * vocab_size;
        float* drow = d_logits_out.data() + t * vocab_size;
        float max_v = row[0];
        for (std::size_t v = 1; v < vocab_size; ++v)
            max_v = std::max(max_v, row[v]);

        double sum_exp = 0.0;
        for (std::size_t v = 0; v < vocab_size; ++v) {
            probs[v] = std::exp(double(row[v] - max_v));
            sum_exp += probs[v];
        }
        const double inv_sum = 1.0 / sum_exp;
        const double lse = double(max_v) + std::log(sum_exp);
        const double log_p_y = double(row[tgt]) - lse;

        ce_acc += -w_ce * log_p_y;
        double grad_coeff = w_ce;
        if (use_kl) {
            const double diff = log_p_y - double(ref_log_probs[t]);
            kl_acc += 0.5 * w_kl * diff * diff;
            grad_coeff -= w_kl * diff;
        }

        for (std::size_t v = 0; v < vocab_size; ++v) {
            const double p = probs[v] * inv_sum;
            const double ind = (v == tgt) ? 1.0 : 0.0;
            drow[v] = static_cast<float>(grad_coeff * (p - ind));
        }
    }

    metrics.ce_loss = static_cast<float>(ce_acc);
    metrics.kl_loss = static_cast<float>(kl_acc);
    metrics.total_loss = static_cast<float>(ce_acc + kl_acc);
    return metrics;
}

float scheduled_learning_rate(std::uint64_t step, const AdapterTrainConfig& config) {
    if (config.warmup_steps > 0 && step < config.warmup_steps) {
        const float frac =
            static_cast<float>(step + 1u) / static_cast<float>(config.warmup_steps);
        return config.learning_rate * frac;
    }
    if (config.max_steps <= config.warmup_steps)
        return config.learning_rate;
    const std::uint64_t decay_steps = config.max_steps - config.warmup_steps;
    const std::uint64_t progress =
        std::min<std::uint64_t>(step - config.warmup_steps, decay_steps);
    const float cos_val =
        0.5f * (1.0f + std::cos(kPi * float(progress) / float(decay_steps)));
    return config.min_learning_rate
           + (config.learning_rate - config.min_learning_rate) * cos_val;
}

StepStats clip_and_adamw_step(AdapterTrainState& state) {
    StepStats stats;
    const auto& cfg = state.config;

    // 1. Verify finiteness of all gradients before touching any weight or moment.
    for (const auto& pair : state.lora_layers) {
        if (!tensor_grads_finite(pair.a) || !tensor_grads_finite(pair.b))
            return stats;
    }
    for (const auto& fl : state.residual_ffn_layers) {
        if (!tensor_grads_finite(fl.w_gate) || !tensor_grads_finite(fl.w_up)
            || !tensor_grads_finite(fl.w_down))
            return stats;
    }

    // 2. 3x loop stability on blk.6..17: apply conservative loop_residual_scale
    //    and clip looped-layer gradient L2 norm separately before global clipping.
    double loop_sq = 0.0;
    for (auto& pair : state.lora_layers) {
        if (is_looped_phys_layer(pair.key.phys_layer)) {
            if (cfg.loop_residual_scale < 1.0f) {
                scale_tensor_grad(pair.a, cfg.loop_residual_scale);
                scale_tensor_grad(pair.b, cfg.loop_residual_scale);
            }
            loop_sq += tensor_grad_sq_norm(pair.a) + tensor_grad_sq_norm(pair.b);
        }
    }
    for (auto& fl : state.residual_ffn_layers) {
        if (is_looped_phys_layer(fl.phys_layer)) {
            if (cfg.loop_residual_scale < 1.0f) {
                scale_tensor_grad(fl.w_gate, cfg.loop_residual_scale);
                scale_tensor_grad(fl.w_up, cfg.loop_residual_scale);
                scale_tensor_grad(fl.w_down, cfg.loop_residual_scale);
            }
            loop_sq += tensor_grad_sq_norm(fl.w_gate) + tensor_grad_sq_norm(fl.w_up)
                       + tensor_grad_sq_norm(fl.w_down);
        }
    }
    stats.loop_grad_norm = static_cast<float>(std::sqrt(loop_sq));
    if (stats.loop_grad_norm > cfg.loop_grad_clip_norm && stats.loop_grad_norm > 0.0f) {
        const float loop_clip = cfg.loop_grad_clip_norm / stats.loop_grad_norm;
        for (auto& pair : state.lora_layers) {
            if (is_looped_phys_layer(pair.key.phys_layer)) {
                scale_tensor_grad(pair.a, loop_clip);
                scale_tensor_grad(pair.b, loop_clip);
            }
        }
        for (auto& fl : state.residual_ffn_layers) {
            if (is_looped_phys_layer(fl.phys_layer)) {
                scale_tensor_grad(fl.w_gate, loop_clip);
                scale_tensor_grad(fl.w_up, loop_clip);
                scale_tensor_grad(fl.w_down, loop_clip);
            }
        }
    }

    // 3. Global L2 gradient clipping across all trainable tensors.
    double global_sq = 0.0;
    for (const auto& pair : state.lora_layers)
        global_sq += tensor_grad_sq_norm(pair.a) + tensor_grad_sq_norm(pair.b);
    for (const auto& fl : state.residual_ffn_layers)
        global_sq += tensor_grad_sq_norm(fl.w_gate) + tensor_grad_sq_norm(fl.w_up)
                     + tensor_grad_sq_norm(fl.w_down);
    stats.global_grad_norm = static_cast<float>(std::sqrt(global_sq));
    if (stats.global_grad_norm > cfg.max_grad_norm && stats.global_grad_norm > 0.0f) {
        const float g_clip = cfg.max_grad_norm / stats.global_grad_norm;
        for (auto& pair : state.lora_layers) {
            scale_tensor_grad(pair.a, g_clip);
            scale_tensor_grad(pair.b, g_clip);
        }
        for (auto& fl : state.residual_ffn_layers) {
            scale_tensor_grad(fl.w_gate, g_clip);
            scale_tensor_grad(fl.w_up, g_clip);
            scale_tensor_grad(fl.w_down, g_clip);
        }
    }

    // 4. Decoupled FP32 AdamW update with bias correction.
    const float lr = scheduled_learning_rate(state.step, cfg);
    const std::uint64_t next_step = state.step + 1u;
    const float bc1 = 1.0f - std::pow(cfg.beta1, static_cast<float>(next_step));
    const float bc2 = 1.0f - std::pow(cfg.beta2, static_cast<float>(next_step));
    const float inv_bc1 = 1.0f / std::max(bc1, 1e-12f);
    const float inv_bc2 = 1.0f / std::max(bc2, 1e-12f);

    for (auto& pair : state.lora_layers) {
        adamw_update_tensor(
            pair.a,
            lr,
            cfg.weight_decay,
            cfg.beta1,
            cfg.beta2,
            cfg.eps,
            inv_bc1,
            inv_bc2
        );
        adamw_update_tensor(
            pair.b,
            lr,
            cfg.weight_decay,
            cfg.beta1,
            cfg.beta2,
            cfg.eps,
            inv_bc1,
            inv_bc2
        );
    }
    for (auto& fl : state.residual_ffn_layers) {
        adamw_update_tensor(
            fl.w_gate,
            lr,
            cfg.weight_decay,
            cfg.beta1,
            cfg.beta2,
            cfg.eps,
            inv_bc1,
            inv_bc2
        );
        adamw_update_tensor(
            fl.w_up,
            lr,
            cfg.weight_decay,
            cfg.beta1,
            cfg.beta2,
            cfg.eps,
            inv_bc1,
            inv_bc2
        );
        adamw_update_tensor(
            fl.w_down,
            lr,
            cfg.weight_decay,
            cfg.beta1,
            cfg.beta2,
            cfg.eps,
            inv_bc1,
            inv_bc2
        );
    }

    state.step = next_step;
    stats.applied = true;
    stats.learning_rate = lr;
    return stats;
}

std::vector<std::byte> serialize_training_checkpoint(const AdapterTrainState& state) {
    validate_train_config(state.config);
    ByteWriter w;
    for (char c : kInklingTrainCkptMagic)
        w.write_le<std::uint8_t>(static_cast<std::uint8_t>(c));
    w.write_le<std::uint32_t>(kInklingTrainCkptVersion);

    const auto& cfg = state.config;
    w.write_le<std::uint8_t>(static_cast<std::uint8_t>(cfg.domain));
    w.write_le<std::uint8_t>(static_cast<std::uint8_t>(cfg.adapter_kind));
    w.write_le<std::uint16_t>(cfg.lora_rank);
    w.write_le<float>(cfg.lora_alpha);
    w.write_le<std::uint16_t>(cfg.residual_ffn_dim);
    w.write_le<std::uint16_t>(0u);
    w.write_le<float>(cfg.ffn_scale);
    w.write_le<float>(cfg.learning_rate);
    w.write_le<float>(cfg.min_learning_rate);
    w.write_le<float>(cfg.weight_decay);
    w.write_le<float>(cfg.beta1);
    w.write_le<float>(cfg.beta2);
    w.write_le<float>(cfg.eps);
    w.write_le<float>(cfg.max_grad_norm);
    w.write_le<float>(cfg.loop_grad_clip_norm);
    w.write_le<float>(cfg.loop_residual_scale);
    w.write_le<float>(cfg.kl_beta);
    w.write_le<std::uint64_t>(static_cast<std::uint64_t>(cfg.grad_accum_steps));
    w.write_le<std::uint64_t>(static_cast<std::uint64_t>(cfg.max_steps));
    w.write_le<std::uint64_t>(static_cast<std::uint64_t>(cfg.max_steps_this_slice));
    w.write_le<std::uint64_t>(static_cast<std::uint64_t>(cfg.warmup_steps));
    w.write_le<std::uint64_t>(static_cast<std::uint64_t>(cfg.max_seq_len));
    w.write_le<std::uint64_t>(cfg.seed);
    w.write_string(cfg.adapter_id);
    w.write_string(cfg.base_model_id);
    w.write_string(cfg.weight_variant);
    w.write_string(cfg.quant);

    w.write_le<std::uint64_t>(state.step);
    w.write_le<std::uint64_t>(state.dataset_cursor);
    w.write_le<double>(state.cumulative_loss);
    w.write_le<std::uint64_t>(state.loss_samples);

    w.write_le<std::uint32_t>(static_cast<std::uint32_t>(state.lora_layers.size()));
    for (const auto& pair : state.lora_layers) {
        w.write_le<std::uint8_t>(pair.key.phys_layer);
        w.write_le<std::uint8_t>(pair.key.ctrl_index);
        w.write_le<std::uint8_t>(static_cast<std::uint8_t>(pair.key.kind));
        w.write_le<std::uint8_t>(0u);
        w.write_le<std::uint32_t>(static_cast<std::uint32_t>(pair.in));
        w.write_le<std::uint32_t>(static_cast<std::uint32_t>(pair.out));
        w.write_le<std::uint16_t>(static_cast<std::uint16_t>(pair.rank));
        w.write_le<std::uint16_t>(0u);
        w.write_tensor(pair.a);
        w.write_tensor(pair.b);
    }

    w.write_le<std::uint32_t>(
        static_cast<std::uint32_t>(state.residual_ffn_layers.size())
    );
    for (const auto& fl : state.residual_ffn_layers) {
        w.write_le<std::uint8_t>(fl.phys_layer);
        w.write_le<std::uint8_t>(0u);
        w.write_le<std::uint16_t>(static_cast<std::uint16_t>(fl.hidden_dim));
        w.write_le<std::uint32_t>(static_cast<std::uint32_t>(fl.embd_dim));
        w.write_tensor(fl.w_gate);
        w.write_tensor(fl.w_up);
        w.write_tensor(fl.w_down);
    }

    return w.out;
}

AdapterTrainState parse_training_checkpoint(std::span<const std::byte> bytes) {
    if (bytes.size() > kMaxTrainCkptBytes)
        throw std::runtime_error("inkling_train_ckpt_too_large");
    ByteReader r{bytes, 0};
    for (char expected : kInklingTrainCkptMagic) {
        if (static_cast<char>(r.read_le<std::uint8_t>()) != expected)
            throw std::runtime_error("inkling_train_ckpt_bad_magic");
    }
    if (r.read_le<std::uint32_t>() != kInklingTrainCkptVersion)
        throw std::runtime_error("inkling_train_ckpt_unsupported_version");

    AdapterTrainState state;
    auto& cfg = state.config;
    const auto dom_raw = r.read_le<std::uint8_t>();
    const auto kind_raw = r.read_le<std::uint8_t>();
    if (dom_raw > static_cast<std::uint8_t>(AdapterDomain::harness)
        || kind_raw > static_cast<std::uint8_t>(AdapterKind::bundle))
        throw std::runtime_error("inkling_train_ckpt_invalid_enum");
    cfg.domain = static_cast<AdapterDomain>(dom_raw);
    cfg.adapter_kind = static_cast<AdapterKind>(kind_raw);
    cfg.lora_rank = r.read_le<std::uint16_t>();
    cfg.lora_alpha = r.read_le<float>();
    cfg.residual_ffn_dim = r.read_le<std::uint16_t>();
    (void)r.read_le<std::uint16_t>();
    cfg.ffn_scale = r.read_le<float>();
    cfg.learning_rate = r.read_le<float>();
    cfg.min_learning_rate = r.read_le<float>();
    cfg.weight_decay = r.read_le<float>();
    cfg.beta1 = r.read_le<float>();
    cfg.beta2 = r.read_le<float>();
    cfg.eps = r.read_le<float>();
    cfg.max_grad_norm = r.read_le<float>();
    cfg.loop_grad_clip_norm = r.read_le<float>();
    cfg.loop_residual_scale = r.read_le<float>();
    cfg.kl_beta = r.read_le<float>();
    cfg.grad_accum_steps = static_cast<std::size_t>(r.read_le<std::uint64_t>());
    cfg.max_steps = static_cast<std::size_t>(r.read_le<std::uint64_t>());
    cfg.max_steps_this_slice = static_cast<std::size_t>(r.read_le<std::uint64_t>());
    cfg.warmup_steps = static_cast<std::size_t>(r.read_le<std::uint64_t>());
    cfg.max_seq_len = static_cast<std::size_t>(r.read_le<std::uint64_t>());
    cfg.seed = r.read_le<std::uint64_t>();
    cfg.adapter_id = r.read_string();
    cfg.base_model_id = r.read_string();
    cfg.weight_variant = r.read_string();
    cfg.quant = r.read_string();
    validate_train_config(cfg);

    state.step = r.read_le<std::uint64_t>();
    state.dataset_cursor = r.read_le<std::uint64_t>();
    state.cumulative_loss = r.read_le<double>();
    state.loss_samples = r.read_le<std::uint64_t>();

    const auto lora_count = r.read_le<std::uint32_t>();
    if (lora_count > kTotalLoraTargets)
        throw std::runtime_error("inkling_train_ckpt_too_many_lora_layers");
    state.lora_layers.reserve(lora_count);
    for (std::uint32_t i = 0; i < lora_count; ++i) {
        TrainableLoraPair pair;
        pair.key.phys_layer = r.read_le<std::uint8_t>();
        pair.key.ctrl_index = r.read_le<std::uint8_t>();
        const auto tk_raw = r.read_le<std::uint8_t>();
        (void)r.read_le<std::uint8_t>();
        if (tk_raw > static_cast<std::uint8_t>(LoraTargetKind::loop_ctrl_forget))
            throw std::runtime_error("inkling_train_ckpt_invalid_target_kind");
        pair.key.kind = static_cast<LoraTargetKind>(tk_raw);
        if (!is_valid_lora_target(pair.key))
            throw std::runtime_error("inkling_train_ckpt_invalid_target_key");
        pair.in = r.read_le<std::uint32_t>();
        pair.out = r.read_le<std::uint32_t>();
        pair.rank = r.read_le<std::uint16_t>();
        (void)r.read_le<std::uint16_t>();
        if (pair.rank == 0 || pair.rank > kMaxStackedLoraRank)
            throw std::runtime_error("inkling_train_ckpt_invalid_rank");
        pair.a = r.read_tensor(pair.rank, pair.in);
        pair.b = r.read_tensor(pair.out, pair.rank);
        state.lora_layers.push_back(std::move(pair));
    }

    const auto ffn_count = r.read_le<std::uint32_t>();
    if (ffn_count > InklingGeometry::n_phys)
        throw std::runtime_error("inkling_train_ckpt_too_many_ffn_layers");
    state.residual_ffn_layers.reserve(ffn_count);
    for (std::uint32_t i = 0; i < ffn_count; ++i) {
        TrainableResidualFfnLayer fl;
        fl.phys_layer = r.read_le<std::uint8_t>();
        (void)r.read_le<std::uint8_t>();
        fl.hidden_dim = r.read_le<std::uint16_t>();
        fl.embd_dim = r.read_le<std::uint32_t>();
        if (fl.phys_layer >= InklingGeometry::n_phys || fl.hidden_dim == 0
            || fl.hidden_dim > kMaxResidualFfnDim || fl.embd_dim == 0)
            throw std::runtime_error("inkling_train_ckpt_invalid_ffn");
        fl.w_gate = r.read_tensor(fl.hidden_dim, fl.embd_dim);
        fl.w_up = r.read_tensor(fl.hidden_dim, fl.embd_dim);
        fl.w_down = r.read_tensor(fl.embd_dim, fl.hidden_dim);
        state.residual_ffn_layers.push_back(std::move(fl));
    }

    if (r.remaining() != 0)
        throw std::runtime_error("inkling_train_ckpt_trailing_bytes");
    return state;
}

void save_training_checkpoint_atomic(
    const std::filesystem::path& path, const AdapterTrainState& state
) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    const auto bytes = serialize_training_checkpoint(state);
    auto tmp_path = path;
    tmp_path += ".tmp";
    {
        std::ofstream file(tmp_path, std::ios::binary | std::ios::trunc);
        if (!file)
            throw std::runtime_error("inkling_train_ckpt_write_open_failed");
        file.write(
            reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size())
        );
        file.flush();
        if (!file.good())
            throw std::runtime_error("inkling_train_ckpt_write_failed");
    }
    atomic_replace_file(tmp_path, path);
}

AdapterTrainState load_training_checkpoint(const std::filesystem::path& path) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec || sz == 0 || sz > kMaxTrainCkptBytes)
        throw std::runtime_error("inkling_train_ckpt_read_invalid_size");
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("inkling_train_ckpt_read_open_failed");
    std::vector<std::byte> buf(static_cast<std::size_t>(sz));
    file.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    if (!file.good())
        throw std::runtime_error("inkling_train_ckpt_read_failed");
    return parse_training_checkpoint(buf);
}

std::string_view training_slice_status_name(TrainingSliceStatus status) {
    switch (status) {
    case TrainingSliceStatus::completed:
        return "completed";
    case TrainingSliceStatus::paused_for_night:
        return "paused";
    case TrainingSliceStatus::preempted:
        return "preempted";
    case TrainingSliceStatus::failed:
        return "failed";
    }
    return "failed";
}

TrainingSliceResult run_piecemeal_training_slice(
    AdapterTrainState& state,
    std::span<const TrainingExample> dataset,
    const MicroBatchStepFn& micro_step_fn,
    const std::filesystem::path& staging_ckpt_path,
    const std::filesystem::path& staging_adapter_path,
    const std::atomic_bool& cancel,
    const std::function<void(std::uint64_t step, std::uint64_t max_steps, float loss)>&
        progress
) {
    TrainingSliceResult res;
    res.max_steps = state.config.max_steps;
    if (dataset.empty() || !micro_step_fn) {
        res.status = TrainingSliceStatus::failed;
        res.error = "Training dataset or micro-batch callback is empty.";
        return res;
    }

    const std::size_t accum = state.config.grad_accum_steps;
    const float accum_scale = 1.0f / static_cast<float>(accum);
    const std::uint64_t slice_limit = std::min<std::uint64_t>(
        state.config.max_steps, state.step + state.config.max_steps_this_slice
    );

    bool preempted = false;
    while (state.step < slice_limit) {
        if (cancel.load()) {
            preempted = true;
            break;
        }
        state.zero_grads();
        double step_loss = 0.0;
        std::size_t micro_done = 0;

        for (std::size_t a = 0; a < accum; ++a) {
            if (cancel.load()) {
                preempted = true;
                break;
            }
            const auto& ex = dataset[state.dataset_cursor % dataset.size()];
            ++state.dataset_cursor;
            const float loss = micro_step_fn(state, ex, accum_scale, cancel);
            if (cancel.load()) {
                preempted = true;
                break;
            }
            if (std::isfinite(loss)) {
                step_loss += double(loss);
                ++micro_done;
            }
        }

        if (preempted) {
            // Discard partial micro-batch gradients cleanly without mutating weights.
            state.zero_grads();
            break;
        }

        const auto stats = clip_and_adamw_step(state);
        state.zero_grads();
        if (stats.applied) {
            ++res.steps_completed_in_slice;
            if (micro_done > 0) {
                const double avg = step_loss / static_cast<double>(micro_done);
                state.cumulative_loss += avg;
                ++state.loss_samples;
                if (progress)
                    progress(
                        state.step, state.config.max_steps, static_cast<float>(avg)
                    );
            }
        }
    }

    res.total_steps = state.step;
    res.mean_loss =
        state.loss_samples > 0
            ? static_cast<float>(
                  state.cumulative_loss / static_cast<double>(state.loss_samples)
              )
            : 0.0f;

    // Persist atomic staging checkpoint on every exit (preempted, paused, or completed)
    // so multi-night training resumes losslessly without exposing half-trained
    // adapters.
    if (!staging_ckpt_path.empty())
        save_training_checkpoint_atomic(staging_ckpt_path, state);

    if (preempted) {
        res.status = TrainingSliceStatus::preempted;
        return res;
    }

    if (state.step >= state.config.max_steps) {
        if (!staging_adapter_path.empty()) {
            const auto fp16_adp = export_fp16_adapter(state);
            auto tmp_adp = staging_adapter_path;
            tmp_adp += ".tmp";
            if (staging_adapter_path.has_parent_path()) {
                std::error_code ec;
                std::filesystem::create_directories(
                    staging_adapter_path.parent_path(), ec
                );
            }
            save_inkling_adapter_file(tmp_adp, fp16_adp);
            atomic_replace_file(tmp_adp, staging_adapter_path);
        }
        res.status = TrainingSliceStatus::completed;
        return res;
    }

    res.status = TrainingSliceStatus::paused_for_night;
    return res;
}

}  // namespace kadan
