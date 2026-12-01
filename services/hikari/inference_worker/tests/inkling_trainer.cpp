#include "kadan/inkling_trainer.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace kadan;

float max_abs_diff(std::span<const float> a, std::span<const float> b) {
    assert(a.size() == b.size());
    float worst = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i)
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
}

void fill_pattern(std::vector<float>& dst, float scale, int seed) {
    for (std::size_t i = 0; i < dst.size(); ++i) {
        const int v = int((i * 29u + std::size_t(seed) * 17u) % 23u) - 11;
        dst[i] = float(v) * scale;
    }
}

void test_lora_finite_difference_and_3x_loop_accumulation() {
    // Tiny synthetic LoRA matrix for exact finite-difference gradient verification
    TrainableLoraPair pair;
    pair.key = LoraTargetKey{6, 0, LoraTargetKind::attn_q};
    pair.in = 6;
    pair.out = 6;
    pair.rank = 3;
    pair.a.resize_zero(pair.rank, pair.in);
    pair.b.resize_zero(pair.out, pair.rank);
    fill_pattern(pair.a.weight, 0.03f, 3);
    fill_pattern(pair.b.weight, 0.03f, 7);

    const std::size_t rows = 2;
    const float alpha = 3.0f;
    const float scale = 0.8f;

    std::vector<float> x0(rows * pair.in);
    std::vector<float> target(rows * pair.out);
    fill_pattern(x0, 0.12f, 11);
    fill_pattern(target, 0.10f, 19);

    // 3x looped residual composition:
    //   h1 = h0 + lora(h0)
    //   h2 = h1 + lora(h1)
    //   h3 = h2 + lora(h2)
    //   L  = 0.5 * ||h3 - target||^2
    auto eval_3x_loss = [&](const TrainableLoraPair& p,
                            std::span<const float> x_in) -> double {
        std::vector<float> h(x_in.begin(), x_in.end());
        std::vector<float> mid(rows * p.rank, 0.0f);
        for (int pass = 0; pass < 3; ++pass) {
            std::vector<float> next = h;
            lora_forward_train(p, h, next, mid, rows, alpha, scale);
            h = std::move(next);
        }
        double loss = 0.0;
        for (std::size_t i = 0; i < h.size(); ++i) {
            const double diff = double(h[i]) - double(target[i]);
            loss += 0.5 * diff * diff;
        }
        return loss;
    };

    // Analytic forward + 3x backward accumulating (`+=`) into the SAME pair.a/b.grad
    std::vector<std::vector<float>> h_states(4);
    std::vector<std::vector<float>> mids(3, std::vector<float>(rows * pair.rank, 0.0f));
    h_states[0] = x0;
    for (int pass = 0; pass < 3; ++pass) {
        h_states[pass + 1] = h_states[pass];
        lora_forward_train(
            pair, h_states[pass], h_states[pass + 1], mids[pass], rows, alpha, scale
        );
    }

    std::vector<float> dh(rows * pair.out, 0.0f);
    for (std::size_t i = 0; i < dh.size(); ++i)
        dh[i] = h_states[3][i] - target[i];

    pair.a.zero_grad();
    pair.b.zero_grad();
    for (int pass = 2; pass >= 0; --pass) {
        std::vector<float> dx = dh;  // residual branch
        lora_backward_accumulate(
            pair, h_states[pass], mids[pass], dh, dx, rows, alpha, scale
        );
        dh = std::move(dx);
    }

    constexpr float eps = 1e-3f;
    // Check dA against central finite differences
    for (std::size_t i = 0; i < pair.a.weight.size(); ++i) {
        TrainableLoraPair p_plus = pair;
        TrainableLoraPair p_minus = pair;
        p_plus.a.weight[i] += eps;
        p_minus.a.weight[i] -= eps;
        const double num =
            (eval_3x_loss(p_plus, x0) - eval_3x_loss(p_minus, x0)) / (2.0 * eps);
        assert(std::fabs(double(pair.a.grad[i]) - num) < 2e-3);
    }
    // Check dB against central finite differences
    for (std::size_t i = 0; i < pair.b.weight.size(); ++i) {
        TrainableLoraPair p_plus = pair;
        TrainableLoraPair p_minus = pair;
        p_plus.b.weight[i] += eps;
        p_minus.b.weight[i] -= eps;
        const double num =
            (eval_3x_loss(p_plus, x0) - eval_3x_loss(p_minus, x0)) / (2.0 * eps);
        assert(std::fabs(double(pair.b.grad[i]) - num) < 2e-3);
    }
    // Check dx against central finite differences
    for (std::size_t i = 0; i < x0.size(); ++i) {
        std::vector<float> x_plus = x0;
        std::vector<float> x_minus = x0;
        x_plus[i] += eps;
        x_minus[i] -= eps;
        const double num =
            (eval_3x_loss(pair, x_plus) - eval_3x_loss(pair, x_minus)) / (2.0 * eps);
        assert(std::fabs(double(dh[i]) - num) < 2e-3);
    }
}

void test_residual_ffn_finite_difference_and_zero_init() {
    TrainableResidualFfnLayer fl;
    fl.phys_layer = 2;
    fl.embd_dim = 8;
    fl.hidden_dim = 4;
    fl.w_gate.resize_zero(fl.hidden_dim, fl.embd_dim);
    fl.w_up.resize_zero(fl.hidden_dim, fl.embd_dim);
    fl.w_down.resize_zero(fl.embd_dim, fl.hidden_dim);
    fill_pattern(fl.w_gate.weight, 0.05f, 5);
    fill_pattern(fl.w_up.weight, 0.05f, 13);

    const std::size_t rows = 2;
    const float ffn_scale = 0.75f;
    std::vector<float> x(rows * fl.embd_dim);
    std::vector<float> target(rows * fl.embd_dim);
    fill_pattern(x, 0.14f, 17);
    fill_pattern(target, 0.08f, 23);

    // Step 0 with zero-init W_down: exact identity forward, non-zero dW_down backward!
    {
        std::vector<float> y = x;
        ResidualFfnActivationCache cache;
        residual_ffn_forward_train(fl, x, y, cache, rows, ffn_scale);
        assert(max_abs_diff(y, x) == 0.0f);

        std::vector<float> dy(rows * fl.embd_dim);
        for (std::size_t i = 0; i < dy.size(); ++i)
            dy[i] = y[i] - target[i];
        std::vector<float> dx(rows * fl.embd_dim, 0.0f);
        residual_ffn_backward_accumulate(fl, x, cache, dy, dx, rows, ffn_scale);
        float max_dwd = 0.0f;
        for (float g : fl.w_down.grad)
            max_dwd = std::max(max_dwd, std::fabs(g));
        assert(max_dwd > 1e-4f);
        for (float g : fl.w_gate.grad)
            assert(g == 0.0f);
    }

    // Non-zero W_down: exact finite-difference verification of W_gate, W_up, W_down, dx
    fill_pattern(fl.w_down.weight, 0.05f, 31);
    fl.w_gate.zero_grad();
    fl.w_up.zero_grad();
    fl.w_down.zero_grad();

    auto eval_loss = [&](const TrainableResidualFfnLayer& layer,
                         std::span<const float> x_in) -> double {
        std::vector<float> y(x_in.begin(), x_in.end());
        ResidualFfnActivationCache c;
        residual_ffn_forward_train(layer, x_in, y, c, rows, ffn_scale);
        double loss = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const double diff = double(y[i]) - double(target[i]);
            loss += 0.5 * diff * diff;
        }
        return loss;
    };

    std::vector<float> y = x;
    ResidualFfnActivationCache cache;
    residual_ffn_forward_train(fl, x, y, cache, rows, ffn_scale);
    std::vector<float> dy(rows * fl.embd_dim);
    for (std::size_t i = 0; i < dy.size(); ++i)
        dy[i] = y[i] - target[i];
    std::vector<float> dx = dy;  // residual branch
    residual_ffn_backward_accumulate(fl, x, cache, dy, dx, rows, ffn_scale);

    constexpr float eps = 1e-3f;
    for (std::size_t i = 0; i < fl.w_gate.weight.size(); ++i) {
        auto p = fl;
        auto m = fl;
        p.w_gate.weight[i] += eps;
        m.w_gate.weight[i] -= eps;
        const double num = (eval_loss(p, x) - eval_loss(m, x)) / (2.0 * eps);
        assert(
            std::fabs(double(fl.w_gate.grad[i]) - num) < 1e-3 * (1.0 + std::fabs(num))
        );
    }
    for (std::size_t i = 0; i < fl.w_up.weight.size(); ++i) {
        auto p = fl;
        auto m = fl;
        p.w_up.weight[i] += eps;
        m.w_up.weight[i] -= eps;
        const double num = (eval_loss(p, x) - eval_loss(m, x)) / (2.0 * eps);
        assert(
            std::fabs(double(fl.w_up.grad[i]) - num) < 1e-3 * (1.0 + std::fabs(num))
        );
    }
    for (std::size_t i = 0; i < fl.w_down.weight.size(); ++i) {
        auto p = fl;
        auto m = fl;
        p.w_down.weight[i] += eps;
        m.w_down.weight[i] -= eps;
        const double num = (eval_loss(p, x) - eval_loss(m, x)) / (2.0 * eps);
        assert(
            std::fabs(double(fl.w_down.grad[i]) - num) < 1e-3 * (1.0 + std::fabs(num))
        );
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        auto xp = x;
        auto xm = x;
        xp[i] += eps;
        xm[i] -= eps;
        const double num = (eval_loss(fl, xp) - eval_loss(fl, xm)) / (2.0 * eps);
        assert(std::fabs(double(dx[i]) - num) < 1e-3 * (1.0 + std::fabs(num)));
    }
}

void test_frozen_cognitive_stacked_backward() {
    // Frozen cognitive LoRA + trainable domain LoRA in parallel:
    //   y = x + frozen_cog(x) + trainable_dom(x)
    StackedLoraEntry frozen_cog;
    frozen_cog.in = 6;
    frozen_cog.out = 6;
    frozen_cog.rank = 2;
    frozen_cog.a_fp16.resize(frozen_cog.rank * frozen_cog.in);
    frozen_cog.b_fp16.resize(frozen_cog.out * frozen_cog.rank);
    for (std::size_t i = 0; i < frozen_cog.a_fp16.size(); ++i)
        frozen_cog.a_fp16[i] = f32_to_fp16(float(int(i % 7u) - 3) * 0.05f);
    for (std::size_t i = 0; i < frozen_cog.b_fp16.size(); ++i)
        frozen_cog.b_fp16[i] = f32_to_fp16(float(int(i % 5u) - 2) * 0.06f);
    const auto frozen_a_snapshot = frozen_cog.a_fp16;
    const auto frozen_b_snapshot = frozen_cog.b_fp16;

    TrainableLoraPair dom;
    dom.key = LoraTargetKey{1, 0, LoraTargetKind::attn_q};
    dom.in = 6;
    dom.out = 6;
    dom.rank = 2;
    dom.a.resize_zero(dom.rank, dom.in);
    dom.b.resize_zero(dom.out, dom.rank);
    fill_pattern(dom.a.weight, 0.07f, 9);
    fill_pattern(dom.b.weight, 0.05f, 15);

    const std::size_t rows = 2;
    std::vector<float> x(rows * 6);
    std::vector<float> target(rows * 6);
    fill_pattern(x, 0.1f, 21);
    fill_pattern(target, 0.08f, 27);

    auto eval_loss = [&](std::span<const float> x_in) -> float {
        std::vector<float> y(x_in.begin(), x_in.end());
        apply_lora_fp16_f32(frozen_cog, x_in, y, rows, 1.0f);
        std::vector<float> mid(rows * dom.rank, 0.0f);
        lora_forward_train(dom, x_in, y, mid, rows, 4.0f, 1.0f);
        double loss = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const double d = double(y[i]) - double(target[i]);
            loss += 0.5 * d * d;
        }
        return static_cast<float>(loss);
    };

    std::vector<float> y = x;
    apply_lora_fp16_f32(frozen_cog, x, y, rows, 1.0f);
    std::vector<float> mid(rows * dom.rank, 0.0f);
    lora_forward_train(dom, x, y, mid, rows, 4.0f, 1.0f);

    std::vector<float> dy(rows * 6);
    for (std::size_t i = 0; i < dy.size(); ++i)
        dy[i] = y[i] - target[i];
    std::vector<float> dx = dy;
    frozen_lora_backward_input(frozen_cog, dy, dx, rows, 1.0f);
    lora_backward_accumulate(dom, x, mid, dy, dx, rows, 4.0f, 1.0f);

    constexpr float eps = 1e-3f;
    for (std::size_t i = 0; i < x.size(); ++i) {
        auto xp = x;
        auto xm = x;
        xp[i] += eps;
        xm[i] -= eps;
        const float num = (eval_loss(xp) - eval_loss(xm)) / (2.0f * eps);
        assert(std::fabs(dx[i] - num) < 2e-3f);
    }
    // Frozen cognitive weights must stay bit-identical
    assert(frozen_cog.a_fp16 == frozen_a_snapshot);
    assert(frozen_cog.b_fp16 == frozen_b_snapshot);
}

void test_weighted_assistant_loss_and_ref_kl() {
    const std::size_t seq_len = 4;
    const std::size_t vocab = 5;
    std::vector<float> logits = {
        1.0f,  -0.5f, 0.2f,  0.8f,  -1.2f,  // prompt token (mask = 0)
        -0.3f, 0.7f,  1.1f,  -0.4f, 0.1f,   // prompt token (mask = 0)
        0.5f,  1.4f,  -0.2f, 0.3f,  -0.9f,  // assistant token (mask = 1)
        -0.6f, 0.2f,  0.9f,  1.7f,  -0.1f,  // assistant token (mask = 1)
    };
    std::vector<float> ref_logits = {
        0.2f, 0.1f, -0.1f, 0.3f, 0.0f,  0.1f,  0.2f, 0.4f, -0.2f, 0.1f,
        0.3f, 0.9f, 0.1f,  0.0f, -0.5f, -0.2f, 0.4f, 0.5f, 1.1f,  0.2f,
    };
    const std::vector<unsigned> targets = {0u, 2u, 1u, 3u};
    const std::vector<std::uint8_t> mask = {0u, 0u, 1u, 1u};
    const float adv_weight = 1.75f;
    const float kl_beta = 0.25f;

    const auto ref_lp = compute_reference_log_probs(ref_logits, targets, mask, vocab);
    assert(ref_lp[0] == 0.0f && ref_lp[1] == 0.0f);
    assert(ref_lp[2] < 0.0f && ref_lp[3] < 0.0f);

    std::vector<float> d_logits(seq_len * vocab, 99.0f);
    const auto metrics = compute_weighted_assistant_loss(
        logits, targets, mask, vocab, adv_weight, d_logits, ref_lp, kl_beta
    );
    assert(metrics.active_assistant_tokens == 2u);
    assert(metrics.ce_loss > 0.0f);
    assert(metrics.kl_loss > 0.0f);
    assert(std::fabs(metrics.total_loss - (metrics.ce_loss + metrics.kl_loss)) < 1e-6f);

    // Prompt positions (mask == 0) must receive strictly 0.0f gradient!
    for (std::size_t t = 0; t < 2; ++t) {
        for (std::size_t v = 0; v < vocab; ++v)
            assert(d_logits[t * vocab + v] == 0.0f);
    }

    // Finite-difference check on ALL active assistant logits (CE + KL combined)
    constexpr float eps = 1e-3f;
    std::vector<float> scratch_d(seq_len * vocab, 0.0f);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        auto lp = logits;
        auto lm = logits;
        lp[i] += eps;
        lm[i] -= eps;
        const float fp =
            compute_weighted_assistant_loss(
                lp, targets, mask, vocab, adv_weight, scratch_d, ref_lp, kl_beta
            )
                .total_loss;
        const float fm =
            compute_weighted_assistant_loss(
                lm, targets, mask, vocab, adv_weight, scratch_d, ref_lp, kl_beta
            )
                .total_loss;
        const float num = (fp - fm) / (2.0f * eps);
        assert(std::fabs(d_logits[i] - num) < 2e-3f);
    }
}

void test_adamw_loop_stability_and_nonfinite_guard() {
    AdapterTrainState st;
    st.config.domain = AdapterDomain::cognitive;
    st.config.adapter_kind = AdapterKind::lora;
    st.config.lora_rank = 2;
    st.config.lora_alpha = 4.0f;
    st.config.learning_rate = 1e-3f;
    st.config.min_learning_rate = 1e-4f;
    st.config.weight_decay = 0.01f;
    st.config.warmup_steps = 2;
    st.config.max_steps = 10;
    st.config.max_grad_norm = 10.0f;
    st.config.loop_grad_clip_norm = 0.5f;
    st.config.loop_residual_scale = 0.5f;

    // One prelude layer (layer 0) and one looped layer (layer 6)
    TrainableLoraPair pre;
    pre.key = LoraTargetKey{0, 0, LoraTargetKind::attn_q};
    pre.in = 4;
    pre.out = 4;
    pre.rank = 2;
    pre.a.resize_zero(2, 4);
    pre.b.resize_zero(4, 2);
    pre.a.weight.assign(8, 1.0f);
    pre.a.grad.assign(8, 0.1f);

    TrainableLoraPair loop;
    loop.key = LoraTargetKey{6, 0, LoraTargetKind::loop_ctrl_gain};
    loop.in = 4;
    loop.out = 4;
    loop.rank = 2;
    loop.a.resize_zero(2, 4);
    loop.b.resize_zero(4, 2);
    loop.a.weight.assign(8, 1.0f);
    loop.a.grad.assign(
        8, 10.0f
    );  // huge loop gradient -> must be scaled & clipped to 0.5

    st.lora_layers = {pre, loop};

    // Warmup LR check
    assert(std::fabs(scheduled_learning_rate(0, st.config) - 5e-4f) < 1e-7f);
    assert(std::fabs(scheduled_learning_rate(1, st.config) - 1e-3f) < 1e-7f);
    assert(std::fabs(scheduled_learning_rate(10, st.config) - 1e-4f) < 1e-7f);

    const auto stats = clip_and_adamw_step(st);
    assert(stats.applied);
    assert(st.step == 1u);
    assert(stats.loop_grad_norm > 0.5f);
    // Verify looped layer weight stayed bounded despite massive raw gradient
    for (float w : st.lora_layers[1].a.weight) {
        assert(std::isfinite(w));
        assert(std::fabs(w - 1.0f) < 1e-2f);
    }

    // Non-finite gradient must skip update cleanly without corrupting weights
    const auto w_before = st.lora_layers[0].a.weight;
    st.lora_layers[0].a.grad[0] = std::numeric_limits<float>::quiet_NaN();
    const auto bad_stats = clip_and_adamw_step(st);
    assert(!bad_stats.applied);
    assert(st.step == 1u);
    assert(st.lora_layers[0].a.weight == w_before);
}

void test_vram_sizing_and_tier_recommendation() {
    AdapterTrainConfig cog_cfg;
    cog_cfg.domain = AdapterDomain::cognitive;
    cog_cfg.adapter_kind = AdapterKind::lora;
    cog_cfg.lora_rank = 16;
    cog_cfg.lora_alpha = 32.0f;
    cog_cfg.max_seq_len = 1024;
    const auto cog_est = inkling_training_vram_bytes(cog_cfg, 0);
    assert(cog_est.trainable_params > 0);
    assert(cog_est.optimizer_state_bytes == cog_est.trainable_params * 16u);
    assert(cog_est.total_training_bytes > 300ULL * 1024 * 1024);

    // 24 GiB GPU with ~14 GiB resident base weights -> full d_ff=256 tier
    const auto high =
        recommend_training_tier(24ULL * 1024 * 1024 * 1024, 14ULL * 1024 * 1024 * 1024);
    assert(high.supported);
    assert(high.recommended_ffn_dim == 256);

    // 16 GiB GPU with ~14.2 GiB resident base weights -> compact d_ff=128 tier
    const auto compact =
        recommend_training_tier(16ULL * 1024 * 1024 * 1024, 14ULL * 1024 * 1024 * 1024);
    assert(compact.supported);
    assert(compact.recommended_ffn_dim == 128);

    // Tight 8 GiB GPU with 7.8 GiB used -> clean refusal recommending Light Dreaming
    const auto tight =
        recommend_training_tier(8ULL * 1024 * 1024 * 1024, 7800ULL * 1024 * 1024);
    assert(!tight.supported);
    assert(tight.recommended_ffn_dim == 0);
}

void test_atomic_staging_resume_and_preemption() {
    // Build a compact synthetic state (1 LoRA + 1 Residual FFN layer) to verify
    // bit-identical piecemeal resume across nights AND sub-second cancel preemption.
    auto make_state = []() {
        AdapterTrainState st;
        st.config.domain = AdapterDomain::chat;
        st.config.adapter_kind = AdapterKind::bundle;
        st.config.lora_rank = 4;
        st.config.lora_alpha = 8.0f;
        st.config.residual_ffn_dim = 128;
        st.config.ffn_scale = 1.0f;
        st.config.grad_accum_steps = 2;
        st.config.max_steps = 6;
        st.config.max_steps_this_slice = 6;
        st.config.warmup_steps = 2;
        st.config.adapter_id = "chat-stage-test";
        st.config.base_model_id = "inkling-2-mini-abliterated-iq4-nl";
        st.config.weight_variant = "abliterated";
        st.config.quant = "iq4-nl";

        TrainableLoraPair pair;
        pair.key = LoraTargetKey{0, 0, LoraTargetKind::attn_k};
        const auto dims = lora_target_dims(pair.key);
        pair.in = dims.in;
        pair.out = dims.out;
        pair.rank = 4;
        pair.a.resize_zero(pair.rank, pair.in);
        pair.b.resize_zero(pair.out, pair.rank);
        fill_pattern(pair.a.weight, 0.01f, 3);
        st.lora_layers.push_back(std::move(pair));

        TrainableResidualFfnLayer fl;
        fl.phys_layer = 0;
        fl.hidden_dim = 128;
        fl.embd_dim = InklingGeometry::n_embd;
        fl.w_gate.resize_zero(fl.hidden_dim, fl.embd_dim);
        fl.w_up.resize_zero(fl.hidden_dim, fl.embd_dim);
        fl.w_down.resize_zero(fl.embd_dim, fl.hidden_dim);
        fill_pattern(fl.w_gate.weight, 0.005f, 5);
        fill_pattern(fl.w_up.weight, 0.005f, 9);
        st.residual_ffn_layers.push_back(std::move(fl));
        return st;
    };

    std::vector<TrainingExample> dataset(4);
    for (std::size_t i = 0; i < dataset.size(); ++i) {
        dataset[i].tokens = {10u + unsigned(i), 20u + unsigned(i), 30u};
        dataset[i].assistant_mask = {0u, 1u, 1u};
        dataset[i].advantage_weight = 1.0f + 0.25f * float(i);
    }

    auto deterministic_micro = [](AdapterTrainState& st,
                                  const TrainingExample& ex,
                                  float accum_scale,
                                  const std::atomic_bool&) -> float {
        const float w = ex.advantage_weight * accum_scale * 0.01f;
        for (auto& p : st.lora_layers) {
            for (std::size_t i = 0; i < p.b.grad.size(); ++i)
                p.b.grad[i] += w * float((i % 7u) + 1u) * 0.01f;
            for (std::size_t i = 0; i < p.a.grad.size(); ++i)
                p.a.grad[i] += w * float((i % 5u) + 1u) * 0.005f;
        }
        for (auto& fl : st.residual_ffn_layers) {
            for (std::size_t i = 0; i < fl.w_down.grad.size(); ++i)
                fl.w_down.grad[i] += w * float((i % 3u) + 1u) * 0.002f;
        }
        return 1.5f / (1.0f + 0.1f * float(st.step));
    };

    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "kadan_inkling_trainer_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    // 1. Uninterrupted 6-step baseline
    auto full_state = make_state();
    std::atomic_bool no_cancel{false};
    const auto full_res = run_piecemeal_training_slice(
        full_state,
        dataset,
        deterministic_micro,
        tmp_dir / "full.ktrn",
        tmp_dir / "full.kadp",
        no_cancel
    );
    assert(full_res.status == TrainingSliceStatus::completed);
    assert(full_res.total_steps == 6u);
    assert(std::filesystem::exists(tmp_dir / "full.kadp"));

    // 2. Piecemeal 2-night run (3 steps night 1 + 3 steps night 2 via disk checkpoint)
    const auto piece_ckpt = tmp_dir / "piece.ktrn";
    const auto piece_adp = tmp_dir / "piece.kadp";
    {
        auto night1 = make_state();
        night1.config.max_steps_this_slice = 3;
        const auto r1 = run_piecemeal_training_slice(
            night1, dataset, deterministic_micro, piece_ckpt, piece_adp, no_cancel
        );
        assert(r1.status == TrainingSliceStatus::paused_for_night);
        assert(r1.total_steps == 3u);
        assert(std::filesystem::exists(piece_ckpt));
        // Half-trained adapter MUST NOT be exported before max_steps!
        assert(!std::filesystem::exists(piece_adp));
    }
    {
        auto night2 = load_training_checkpoint(piece_ckpt);
        assert(night2.step == 3u);
        night2.config.max_steps_this_slice = 3;
        const auto r2 = run_piecemeal_training_slice(
            night2, dataset, deterministic_micro, piece_ckpt, piece_adp, no_cancel
        );
        assert(r2.status == TrainingSliceStatus::completed);
        assert(r2.total_steps == 6u);
        assert(std::filesystem::exists(piece_adp));

        // Must be bit-identical to uninterrupted 6-step run!
        assert(night2.lora_layers[0].a.weight == full_state.lora_layers[0].a.weight);
        assert(night2.lora_layers[0].b.weight == full_state.lora_layers[0].b.weight);
        assert(night2.lora_layers[0].a.m == full_state.lora_layers[0].a.m);
        assert(night2.lora_layers[0].a.v == full_state.lora_layers[0].a.v);
        assert(
            night2.residual_ffn_layers[0].w_down.weight
            == full_state.residual_ffn_layers[0].w_down.weight
        );
        const auto a1 = load_inkling_adapter_file(tmp_dir / "full.kadp");
        const auto a2 = load_inkling_adapter_file(piece_adp);
        assert(a1.lora_layers[0].b_fp16 == a2.lora_layers[0].b_fp16);
        assert(
            a1.residual_ffn_layers[0].w_down_fp16
            == a2.residual_ffn_layers[0].w_down_fp16
        );
    }

    // 3. Sub-second Routine / Wake-early preemption mid-slice
    {
        auto preempt_state = make_state();
        std::atomic_bool cancel{false};
        const auto p_ckpt = tmp_dir / "preempt.ktrn";
        const auto p_adp = tmp_dir / "preempt.kadp";
        const auto r_pre = run_piecemeal_training_slice(
            preempt_state,
            dataset,
            deterministic_micro,
            p_ckpt,
            p_adp,
            cancel,
            [&](std::uint64_t step, std::uint64_t, float) {
                if (step >= 2u)
                    cancel.store(true);
            }
        );
        assert(r_pre.status == TrainingSliceStatus::preempted);
        assert(r_pre.total_steps == 2u);
        assert(std::filesystem::exists(p_ckpt));
        assert(!std::filesystem::exists(p_adp));
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

}  // namespace

int main() {
    test_lora_finite_difference_and_3x_loop_accumulation();
    test_residual_ffn_finite_difference_and_zero_init();
    test_frozen_cognitive_stacked_backward();
    test_weighted_assistant_loss_and_ref_kl();
    test_adamw_loop_stability_and_nonfinite_guard();
    test_vram_sizing_and_tier_recommendation();
    test_atomic_staging_resume_and_preemption();
    return 0;
}
