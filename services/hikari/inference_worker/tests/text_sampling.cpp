// Pure unit tests for kadan::text::sample_logits (no model load or inference).
#include "kadan/text_sampling.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <vector>

using kadan::text::build_sampling_distribution;
using kadan::text::DecodeStepMode;
using kadan::text::is_default_dry_breaker_text;
using kadan::text::kPenaltyBreakToken;
using kadan::text::next_unit_double;
using kadan::text::sample_from_distribution;
using kadan::text::sample_leviathan_residual;
using kadan::text::sample_logits;
using kadan::text::SamplingConfig;
using kadan::text::select_decode_step_mode;
using kadan::text::SparseProb;
using kadan::text::splitmix64;

int main() {
    // 1. Default config is greedy and returns exact argmax.
    {
        SamplingConfig cfg;
        assert(cfg.is_greedy());
        std::vector<float> logits = {-2.0f, 3.5f, 1.0f, 3.5f};
        std::uint64_t rng = splitmix64(42);
        const unsigned chosen = sample_logits(logits, cfg, {}, rng);
        assert(chosen == 1u);
    }

    // 2. Presence penalty penalizes seen tokens once (regardless of repeat count)
    //    and respects penalty_window.
    {
        SamplingConfig cfg;
        cfg.temperature = 0.0f;
        cfg.presence_penalty = 1.5f;
        cfg.penalty_window = 2;
        assert(!cfg.is_greedy());

        // Token 0 is outside the 2-token window [1, 1], so only token 1 is penalized.
        std::vector<float> logits = {2.0f, 3.0f, 2.2f};
        const std::array<unsigned, 3> history = {0u, 1u, 1u};
        std::uint64_t rng = splitmix64(1);
        const unsigned chosen = sample_logits(logits, cfg, history, rng);
        // Token 1 drops from 3.0 -> 1.5; token 2 (2.2) wins over token 0 (2.0).
        assert(chosen == 2u);
    }

    // 3. Repetition penalty divides positive logits and multiplies negative logits.
    {
        SamplingConfig cfg;
        cfg.temperature = 0.0f;
        cfg.repetition_penalty = 2.0f;
        std::vector<float> logits = {-1.0f, -1.5f};
        const std::array<unsigned, 1> history = {0u};
        std::uint64_t rng = splitmix64(2);
        const unsigned chosen = sample_logits(logits, cfg, history, rng);
        // Token 0 becomes -2.0; token 1 (-1.5) wins.
        assert(chosen == 1u);
    }

    // 4. Deterministic seed produces identical samples; non-zero temperature explores.
    {
        SamplingConfig cfg;
        cfg.temperature = 1.0f;
        cfg.top_p = 1.0f;
        std::uint64_t rng_a = splitmix64(12345);
        std::uint64_t rng_b = splitmix64(12345);
        std::set<unsigned> seen;
        for (int i = 0; i < 64; ++i) {
            std::vector<float> la = {1.0f, 1.0f, 1.0f, 1.0f};
            std::vector<float> lb = la;
            const unsigned a = sample_logits(la, cfg, {}, rng_a);
            const unsigned b = sample_logits(lb, cfg, {}, rng_b);
            assert(a == b);
            seen.insert(a);
        }
        assert(seen.size() == 4u);
    }

    // 5. min_p filters low-probability tail tokens relative to p_max.
    {
        SamplingConfig cfg;
        cfg.temperature = 1.0f;
        cfg.min_p = 0.2f;
        std::uint64_t rng = splitmix64(77);
        // Token 0 has score 10.0, token 1 has score 9.0 (ratio e^-1 ~= 0.368 >= 0.2),
        // token 2 has score 7.0 (ratio e^-3 ~= 0.05 < 0.2 -> filtered out).
        for (int i = 0; i < 100; ++i) {
            std::vector<float> logits = {10.0f, 9.0f, 7.0f, 0.0f};
            const unsigned chosen = sample_logits(logits, cfg, {}, rng);
            assert(chosen == 0u || chosen == 1u);
        }
    }

    // 6. top_k restricts candidate pool strictly to top k tokens.
    {
        SamplingConfig cfg;
        cfg.temperature = 1.0f;
        cfg.top_k = 2;
        std::uint64_t rng = splitmix64(99);
        for (int i = 0; i < 100; ++i) {
            std::vector<float> logits = {1.0f, 5.0f, 4.9f, 4.8f, 4.7f};
            const unsigned chosen = sample_logits(logits, cfg, {}, rng);
            assert(chosen == 1u || chosen == 2u);
        }
    }

    // 7. top_p restricts cumulative mass while always keeping at least 1 token.
    {
        SamplingConfig cfg;
        cfg.temperature = 1.0f;
        cfg.top_p = 0.5f;
        std::uint64_t rng = splitmix64(101);
        for (int i = 0; i < 64; ++i) {
            // Token 3 alone has >95% mass -> top_p=0.5 keeps only token 3.
            std::vector<float> logits = {0.0f, 0.0f, 0.0f, 8.0f};
            const unsigned chosen = sample_logits(logits, cfg, {}, rng);
            assert(chosen == 3u);
        }
    }

    // 8. Large-vocab fast path (200k tokens) stays accurate and skips -inf/NaN.
    {
        SamplingConfig cfg;
        cfg.temperature = 0.7f;
        cfg.min_p = 0.05f;
        cfg.top_p = 0.95f;
        std::vector<float> logits(200000, -10.0f);
        logits[0] = std::numeric_limits<float>::quiet_NaN();
        logits[1] = -std::numeric_limits<float>::infinity();
        logits[123456] = 12.0f;
        logits[65432] = 11.8f;
        std::uint64_t rng = splitmix64(555);
        std::set<unsigned> seen;
        for (int i = 0; i < 8; ++i) {
            auto copy = logits;
            const unsigned chosen = sample_logits(copy, cfg, {}, rng);
            assert(chosen == 123456u || chosen == 65432u);
            seen.insert(chosen);
        }
        assert(seen.size() == 2u);
    }

    // 9. Decode mode keeps stochastic sampling inside tool JSON even when penalties
    //    are active (instead of collapsing to greedy argmax).
    {
        SamplingConfig greedy;
        assert(select_decode_step_mode(greedy, false) == DecodeStepMode::greedy);
        assert(select_decode_step_mode(greedy, true) == DecodeStepMode::greedy);

        SamplingConfig penalized_greedy;
        penalized_greedy.temperature = 0.0f;
        penalized_greedy.presence_penalty = 0.4f;
        assert(
            select_decode_step_mode(penalized_greedy, false)
            == DecodeStepMode::host_sample
        );
        assert(
            select_decode_step_mode(penalized_greedy, true) == DecodeStepMode::greedy
        );

        SamplingConfig chat_penalized_full_softmax;
        chat_penalized_full_softmax.temperature = 0.9f;
        chat_penalized_full_softmax.top_p = 1.0f;
        chat_penalized_full_softmax.min_p = 0.0f;
        chat_penalized_full_softmax.presence_penalty = 0.2f;
        chat_penalized_full_softmax.dry_multiplier = 0.8f;
        assert(
            select_decode_step_mode(chat_penalized_full_softmax, false)
            == DecodeStepMode::host_sample
        );
        // Inside tool JSON, penalties are suspended so full-softmax runs on GPU!
        assert(
            select_decode_step_mode(chat_penalized_full_softmax, true)
            == DecodeStepMode::gpu_temperature
        );

        SamplingConfig chat_penalized_filtered;
        chat_penalized_filtered.temperature = 0.9f;
        chat_penalized_filtered.top_p = 0.95f;
        chat_penalized_filtered.presence_penalty = 0.4f;
        assert(
            select_decode_step_mode(chat_penalized_filtered, false)
            == DecodeStepMode::host_sample
        );
        assert(
            select_decode_step_mode(chat_penalized_filtered, true)
            == DecodeStepMode::host_sample
        );

        // Penalty-free Top-K/Top-P (e.g. Qwen 4 chat: T=0.7, top_p=0.8, top_k=20)
        // routes to the GPU Top-K/Top-P CUDA Graph + MTP fast path.
        SamplingConfig qwen4_chat;
        qwen4_chat.temperature = 0.7f;
        qwen4_chat.top_p = 0.8f;
        qwen4_chat.top_k = 20;
        qwen4_chat.min_p = 0.0f;
        assert(
            select_decode_step_mode(qwen4_chat, false) == DecodeStepMode::gpu_topk_topp
        );
        assert(
            select_decode_step_mode(qwen4_chat, true) == DecodeStepMode::gpu_topk_topp
        );

        // Above the GPU Top-K cap (64) or with min_p/penalties outside tool calls,
        // fall back cleanly to host_sample.
        SamplingConfig wide_topk = qwen4_chat;
        wide_topk.top_k = 65;
        assert(
            select_decode_step_mode(wide_topk, false) == DecodeStepMode::host_sample
        );

        SamplingConfig penalized_topk = qwen4_chat;
        penalized_topk.presence_penalty = 0.2f;
        assert(
            select_decode_step_mode(penalized_topk, false)
            == DecodeStepMode::host_sample
        );
        assert(
            select_decode_step_mode(penalized_topk, true)
            == DecodeStepMode::gpu_topk_topp
        );
    }

    // 10. DRY penalizes continuations of matched n-grams >= dry_allowed_length
    //     exponentially while leaving shorter matches unpenalized.
    {
        SamplingConfig cfg;
        cfg.temperature = 0.0f;
        cfg.dry_multiplier = 1.0f;
        cfg.dry_base = 2.0f;
        cfg.dry_allowed_length = 2;
        assert(cfg.has_dry());
        assert(cfg.has_penalties());
        assert(!cfg.is_greedy());

        // History ends with [1], matching earlier [1 -> 2] with match_len=1 < 2:
        // no DRY penalty should apply.
        {
            const std::array<unsigned, 5> history = {1u, 2u, 3u, 9u, 1u};
            std::vector<float> logits = {0.0f, 0.0f, 5.0f, 4.5f, 0.0f};
            std::uint64_t rng = splitmix64(10);
            assert(sample_logits(logits, cfg, history, rng) == 2u);
        }

        // History ends with [1, 2], matching earlier [1, 2 -> 3] with match_len=2:
        // token 3 loses 1.0 * 2^0 = 1.0 (5.0 -> 4.0), so token 4 (4.5) wins.
        {
            const std::array<unsigned, 6> history = {1u, 2u, 3u, 9u, 1u, 2u};
            std::vector<float> logits = {0.0f, 0.0f, 0.0f, 5.0f, 4.5f};
            std::uint64_t rng = splitmix64(11);
            assert(sample_logits(logits, cfg, history, rng) == 4u);
        }

        // History ends with [1, 2, 3], matching earlier [1, 2, 3 -> 4] with
        // match_len=3: token 4 loses 1.0 * 2^1 = 2.0 (5.0 -> 3.0), so token 0 (3.5)
        // wins.
        {
            const std::array<unsigned, 8> history = {1u, 2u, 3u, 4u, 9u, 1u, 2u, 3u};
            std::vector<float> logits = {3.5f, 0.0f, 0.0f, 0.0f, 5.0f};
            std::uint64_t rng = splitmix64(12);
            assert(sample_logits(logits, cfg, history, rng) == 0u);
        }

        // Sequence breakers (explicit dry_breakers or kPenaltyBreakToken) stop
        // matching across boundaries.
        {
            const std::array<unsigned, 7> history = {
                1u, kPenaltyBreakToken, 2u, 3u, 1u, kPenaltyBreakToken, 2u
            };
            std::vector<float> logits = {0.0f, 0.0f, 0.0f, 5.0f, 4.5f};
            std::uint64_t rng = splitmix64(13);
            // Match stops at kPenaltyBreakToken so match_len=1 < 2 -> no penalty.
            assert(sample_logits(logits, cfg, history, rng) == 3u);
        }
        {
            const std::array<unsigned, 7> history = {1u, 8u, 2u, 3u, 1u, 8u, 2u};
            const std::array<unsigned, 1> breakers = {8u};
            std::vector<float> logits = {0.0f, 0.0f, 0.0f, 5.0f, 4.5f};
            std::uint64_t rng = splitmix64(14);
            assert(sample_logits(logits, cfg, history, rng, breakers) == 3u);
        }

        // Respects dry_penalty_last_n window.
        {
            SamplingConfig windowed = cfg;
            windowed.dry_penalty_last_n = 4;
            const std::array<unsigned, 7> history = {1u, 2u, 3u, 9u, 9u, 1u, 2u};
            std::vector<float> logits = {0.0f, 0.0f, 0.0f, 5.0f, 4.5f};
            std::uint64_t rng = splitmix64(15);
            // Earlier [1, 2, 3] is outside the last 4 tokens [9, 9, 1, 2].
            assert(sample_logits(logits, windowed, history, rng) == 3u);
        }
    }

    // 11. Default DRY breaker text classification.
    {
        assert(is_default_dry_breaker_text(""));
        assert(is_default_dry_breaker_text("\n"));
        assert(is_default_dry_breaker_text(".\n"));
        assert(is_default_dry_breaker_text(":"));
        assert(is_default_dry_breaker_text(" :"));
        assert(is_default_dry_breaker_text("\""));
        assert(is_default_dry_breaker_text(" \""));
        assert(is_default_dry_breaker_text("*"));
        assert(is_default_dry_breaker_text(" **"));
        assert(!is_default_dry_breaker_text(" "));
        assert(!is_default_dry_breaker_text(" morning"));
        assert(!is_default_dry_breaker_text("7:00"));
        assert(!is_default_dry_breaker_text(","));
    }

    // 12. Lossless Leviathan rejection + residual sampling recovers exact target
    //     distribution (with penalties, top_p/top_k, and degenerate p == q ties).
    {
        SamplingConfig cfg;
        cfg.temperature = 0.9f;
        cfg.top_p = 1.0f;
        cfg.presence_penalty = 0.25f;
        const std::vector<float> base_logits = {2.1f, 1.4f, 0.3f, -0.5f};
        const std::array<unsigned, 1> history = {0u};

        auto logits_copy = base_logits;
        const auto p_dist = build_sampling_distribution(logits_copy, cfg, history);
        assert(p_dist.size() == 4u);
        double sum_p = 0.0;
        std::array<double, 4> p_exact{};
        for (const auto& e : p_dist) {
            sum_p += double(e.prob);
            p_exact[e.token] = double(e.prob);
        }
        assert(std::abs(sum_p - 1.0) < 1e-5);

        // Exact seed parity between sample_logits and build_sampling_distribution +
        // sample_from_distribution.
        std::uint64_t rng1 = splitmix64(9001);
        std::uint64_t rng2 = splitmix64(9001);
        for (int i = 0; i < 32; ++i) {
            auto l1 = base_logits;
            auto l2 = base_logits;
            const unsigned t1 = sample_logits(l1, cfg, history, rng1);
            const auto d2 = build_sampling_distribution(l2, cfg, history);
            const unsigned t2 = sample_from_distribution(d2, rng2);
            assert(t1 == t2);
        }

        // Skewed draft q that both over-estimates and under-estimates target p:
        // Leviathan accept/reject + residual must recover exact p_exact!
        const std::array<float, 4> q = {0.10f, 0.65f, 0.20f, 0.05f};
        std::array<std::size_t, 4> counts{};
        constexpr std::size_t kTrials = 40000;
        std::uint64_t rng = splitmix64(20260820);
        for (std::size_t trial = 0; trial < kTrials; ++trial) {
            // Draw d ~ q.
            const double ud = next_unit_double(rng);
            unsigned d = 3u;
            double acc = 0.0;
            for (unsigned v = 0; v < 4u; ++v) {
                acc += double(q[v]);
                if (ud < acc) {
                    d = v;
                    break;
                }
            }
            const double u_acc = next_unit_double(rng);
            unsigned emitted = 0u;
            if (p_exact[d] > 0.0
                && (q[d] <= 0.0f || u_acc * double(q[d]) < p_exact[d])) {
                emitted = d;
            } else {
                emitted = sample_leviathan_residual(p_dist, q, rng);
            }
            ++counts[emitted];
        }
        for (unsigned v = 0; v < 4u; ++v) {
            const double empirical = double(counts[v]) / double(kTrials);
            assert(std::abs(empirical - p_exact[v]) < 0.012);
        }

        // Residual support: tokens where p <= q receive zero mass when positive
        // residual exists, and out-of-support tokens are never drawn.
        const std::vector<SparseProb> sparse_p = {{0u, 0.7f}, {2u, 0.3f}};
        const std::array<float, 4> over_q = {0.2f, 0.4f, 0.4f, 0.0f};
        for (int i = 0; i < 64; ++i) {
            const unsigned r = sample_leviathan_residual(sparse_p, over_q, rng);
            assert(r == 0u);  // only token 0 has p > q (0.7 - 0.2 = 0.5)
        }

        // Degenerate p == q tie falls back safely to in-support token from p.
        const std::array<float, 4> equal_q = {0.7f, 0.0f, 0.3f, 0.0f};
        for (int i = 0; i < 32; ++i) {
            const unsigned r = sample_leviathan_residual(sparse_p, equal_q, rng);
            assert(r == 0u || r == 2u);
        }
    }

    std::cout << "Text sampling units passed\n";
    return 0;
}
