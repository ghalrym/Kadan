#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace kadan::text {

// Sentinel placed at turn/control boundaries in penalty history so DRY never
// bridges n-grams across separate messages while single-token penalties ignore it.
inline constexpr unsigned kPenaltyBreakToken = std::numeric_limits<unsigned>::max();

struct SamplingConfig {
    float temperature = 0.0f;
    float top_p = 1.0f;
    std::size_t top_k = 0;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    std::size_t penalty_window = 512;
    float dry_multiplier = 0.0f;
    float dry_base = 1.75f;
    std::size_t dry_allowed_length = 2;
    std::size_t dry_penalty_last_n = 2048;
    std::optional<std::uint64_t> seed;

    bool has_token_penalties() const noexcept {
        return repetition_penalty != 1.0f || presence_penalty != 0.0f;
    }

    bool has_dry() const noexcept {
        return dry_multiplier > 0.0f;
    }

    bool has_penalties() const noexcept {
        return has_token_penalties() || has_dry();
    }

    bool is_greedy() const noexcept {
        return temperature <= 0.0f && !has_penalties();
    }
};

inline constexpr std::size_t kMaxGpuTopK = 64;

enum class DecodeStepMode {
    greedy,
    gpu_temperature,
    gpu_topk_topp,
    host_sample,
};

// Choose decode execution path for one token step.
// Inside tool JSON, penalties are suspended so structured tool keys, UUIDs, and
// paths are never distorted, while stochastic temperature sampling stays active
// whenever temperature > 0 instead of collapsing to greedy argmax.
inline DecodeStepMode
select_decode_step_mode(const SamplingConfig& config, bool in_tool_json) noexcept {
    if (config.is_greedy() || (in_tool_json && config.temperature <= 0.0f))
        return DecodeStepMode::greedy;
    if (config.temperature > 0.0f && config.min_p <= 0.0f
        && (!config.has_penalties() || in_tool_json)) {
        if (config.top_p >= 1.0f && config.top_k == 0)
            return DecodeStepMode::gpu_temperature;
        if (config.top_k > 0 && config.top_k <= kMaxGpuTopK)
            return DecodeStepMode::gpu_topk_topp;
    }
    return DecodeStepMode::host_sample;
}

// Default DRY sequence breakers matching standard "\n", ":", "\"", "*" pieces so
// line breaks, labels, quotes, and markdown emphasis reset n-gram matching.
inline bool is_default_dry_breaker_text(std::string_view piece) noexcept {
    if (piece.empty())
        return true;
    if (piece.find('\n') != std::string_view::npos
        || piece.find('\r') != std::string_view::npos)
        return true;
    std::size_t i = 0;
    while (i < piece.size() && (piece[i] == ' ' || piece[i] == '\t'))
        ++i;
    if (i >= piece.size())
        return false;
    const char first = piece[i];
    return first == ':' || first == '"' || first == '*';
}

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double next_unit_double(std::uint64_t& state) noexcept {
    state = splitmix64(state);
    // 53-bit uniform double in [0, 1).
    return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
}

struct SparseProb {
    unsigned token = 0;
    float prob = 0.0f;
};

inline void apply_sampling_penalties(
    std::span<float> logits,
    const SamplingConfig& config,
    std::span<const unsigned> recent_tokens,
    std::span<const unsigned> dry_breakers = {}
) {
    if (config.has_token_penalties() && !recent_tokens.empty()) {
        const std::size_t start =
            (config.penalty_window > 0 && recent_tokens.size() > config.penalty_window)
                ? recent_tokens.size() - config.penalty_window
                : 0;
        std::vector<unsigned> seen(
            recent_tokens.begin() + static_cast<std::ptrdiff_t>(start),
            recent_tokens.end()
        );
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        for (const unsigned id : seen) {
            if (id < logits.size() && std::isfinite(logits[id])) {
                if (config.repetition_penalty != 1.0f) {
                    logits[id] = logits[id] < 0.0f
                                     ? logits[id] * config.repetition_penalty
                                     : logits[id] / config.repetition_penalty;
                }
                if (config.presence_penalty != 0.0f) {
                    logits[id] -= config.presence_penalty;
                }
            }
        }
    }

    if (config.has_dry() && !recent_tokens.empty()) {
        const std::size_t allowed = std::max<std::size_t>(config.dry_allowed_length, 1);
        const std::size_t n = recent_tokens.size();
        const auto is_breaker = [&](unsigned id) noexcept -> bool {
            return id >= logits.size()
                   || std::binary_search(dry_breakers.begin(), dry_breakers.end(), id);
        };
        if (n >= allowed && !is_breaker(recent_tokens[n - 1])) {
            const std::size_t win_start =
                (config.dry_penalty_last_n > 0 && n > config.dry_penalty_last_n)
                    ? n - config.dry_penalty_last_n
                    : 0;
            const unsigned last_token = recent_tokens[n - 1];
            std::vector<std::pair<unsigned, std::size_t>> matches;
            for (std::size_t i = n - 1; i > win_start; --i) {
                const std::size_t pos = i - 1;
                if (recent_tokens[pos] != last_token)
                    continue;
                const unsigned next_tok = recent_tokens[pos + 1];
                if (is_breaker(next_tok) || !std::isfinite(logits[next_tok]))
                    continue;
                std::size_t match_len = 1;
                while (pos >= win_start + match_len && (n - 1) >= win_start + match_len
                       && match_len < 64) {
                    const unsigned prev_cur = recent_tokens[n - 1 - match_len];
                    if (is_breaker(prev_cur)
                        || recent_tokens[pos - match_len] != prev_cur)
                        break;
                    ++match_len;
                }
                if (match_len < allowed)
                    continue;
                bool updated = false;
                for (auto& [tok, best_len] : matches) {
                    if (tok == next_tok) {
                        if (match_len > best_len)
                            best_len = match_len;
                        updated = true;
                        break;
                    }
                }
                if (!updated)
                    matches.emplace_back(next_tok, match_len);
            }
            const double base =
                config.dry_base > 1.0f ? static_cast<double>(config.dry_base) : 1.75;
            for (const auto& [tok, match_len] : matches) {
                const std::size_t exp_pow =
                    std::min<std::size_t>(match_len - allowed, 20);
                const double raw_penalty =
                    static_cast<double>(config.dry_multiplier)
                    * std::pow(base, static_cast<double>(exp_pow));
                const float penalty = static_cast<float>(std::min(raw_penalty, 100.0));
                logits[tok] -= penalty;
            }
        }
    }
}

// Applies configured penalties in-place on `logits` and returns the exact
// normalized sparse target distribution used by `sample_logits` (and by
// lossless Leviathan speculative verification when host penalties/filters run).
inline std::vector<SparseProb> build_sampling_distribution(
    std::span<float> logits,
    const SamplingConfig& config,
    std::span<const unsigned> recent_tokens,
    std::span<const unsigned> dry_breakers = {}
) {
    if (logits.empty())
        throw std::runtime_error("text_sampling_empty_logits");

    apply_sampling_penalties(logits, config, recent_tokens, dry_breakers);

    if (config.temperature <= 0.0f) {
        std::optional<unsigned> best;
        float best_val = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < logits.size(); ++i) {
            if (std::isfinite(logits[i]) && (!best || logits[i] > best_val)) {
                best_val = logits[i];
                best = static_cast<unsigned>(i);
            }
        }
        if (!best)
            throw std::runtime_error("text_sampling_nonfinite_logits");
        return {{*best, 1.0f}};
    }

    const float inv_temp = 1.0f / config.temperature;
    float max_scaled = -std::numeric_limits<float>::infinity();
    bool has_finite = false;
    for (float v : logits) {
        if (std::isfinite(v)) {
            const float s = v * inv_temp;
            if (!has_finite || s > max_scaled) {
                max_scaled = s;
                has_finite = true;
            }
        }
    }
    if (!has_finite)
        throw std::runtime_error("text_sampling_nonfinite_logits");

    // Pre-filter in log-space before sorting: min_p is mathematically exact
    // (exp(s - max_s) >= min_p <=> s >= max_s + log(min_p)), and on large
    // vocabularies without top_k we skip negligible tail entries (< exp(-25)).
    float cutoff = -std::numeric_limits<float>::infinity();
    if (config.min_p > 0.0f) {
        cutoff = max_scaled + std::log(config.min_p);
    } else if (config.top_k == 0 && logits.size() > 4096) {
        cutoff = max_scaled - 25.0f;
    }

    std::vector<std::pair<float, unsigned>> candidates;
    candidates.reserve(std::min<std::size_t>(logits.size(), 1024));
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i]))
            continue;
        const float s = logits[i] * inv_temp;
        if (s >= cutoff) {
            candidates.emplace_back(s, static_cast<unsigned>(i));
        }
    }
    if (candidates.empty())
        throw std::runtime_error("text_sampling_no_candidates");

    auto by_score = [](const auto& a, const auto& b) {
        if (a.first != b.first)
            return a.first > b.first;
        return a.second < b.second;
    };
    const std::size_t k = (config.top_k > 0 && config.top_k < candidates.size())
                              ? config.top_k
                              : candidates.size();
    if (k < candidates.size()) {
        std::partial_sort(
            candidates.begin(),
            candidates.begin() + static_cast<std::ptrdiff_t>(k),
            candidates.end(),
            by_score
        );
        candidates.resize(k);
    } else {
        std::sort(candidates.begin(), candidates.end(), by_score);
    }

    const float top_scaled = candidates.front().first;
    std::vector<double> probs(candidates.size());
    double total = 0.0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(candidates[i].first - top_scaled));
        total += probs[i];
    }
    if (total <= 0.0 || !std::isfinite(total))
        return {{candidates.front().second, 1.0f}};
    for (double& p : probs)
        p /= total;

    std::size_t kept = probs.size();
    if (config.top_p > 0.0f && config.top_p < 1.0f) {
        double cumulative = 0.0;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            cumulative += probs[i];
            if (cumulative >= static_cast<double>(config.top_p)) {
                kept = i + 1;
                break;
            }
        }
    }

    double kept_sum = 0.0;
    for (std::size_t i = 0; i < kept; ++i)
        kept_sum += probs[i];
    const double inv_kept = kept_sum > 0.0 ? (1.0 / kept_sum) : 1.0;

    std::vector<SparseProb> dist;
    dist.reserve(kept);
    for (std::size_t i = 0; i < kept; ++i) {
        dist.push_back({candidates[i].second, static_cast<float>(probs[i] * inv_kept)});
    }
    return dist;
}

inline unsigned
sample_from_distribution(std::span<const SparseProb> dist, std::uint64_t& rng_state) {
    if (dist.empty())
        throw std::runtime_error("text_sampling_no_candidates");
    if (dist.size() == 1)
        return dist.front().token;
    double kept_sum = 0.0;
    for (const auto& e : dist)
        kept_sum += static_cast<double>(e.prob);
    const double u = next_unit_double(rng_state) * kept_sum;
    double acc = 0.0;
    for (const auto& e : dist) {
        acc += static_cast<double>(e.prob);
        if (u < acc)
            return e.token;
    }
    return dist.back().token;
}

// Lossless Leviathan residual draw from normalize(max(0, p_target - p_draft)).
// Because `target_dist` holds the full non-zero support of `p_target`, any
// token outside `target_dist` has max(0, 0 - q) == 0 and contributes zero mass.
inline unsigned sample_leviathan_residual(
    std::span<const SparseProb> target_dist,
    std::span<const float> draft_probs_full,
    std::uint64_t& rng_state
) {
    if (target_dist.empty())
        throw std::runtime_error("text_sampling_no_candidates");
    double sum = 0.0;
    for (const auto& e : target_dist) {
        const float q =
            e.token < draft_probs_full.size() ? draft_probs_full[e.token] : 0.0f;
        const float diff = e.prob - q;
        if (diff > 0.0f)
            sum += static_cast<double>(diff);
    }
    if (sum <= 0.0 || !std::isfinite(sum))
        return sample_from_distribution(target_dist, rng_state);
    const double u = next_unit_double(rng_state) * sum;
    double acc = 0.0;
    unsigned chosen = target_dist.front().token;
    for (const auto& e : target_dist) {
        const float q =
            e.token < draft_probs_full.size() ? draft_probs_full[e.token] : 0.0f;
        const float diff = e.prob - q;
        if (diff > 0.0f) {
            acc += static_cast<double>(diff);
            chosen = e.token;
            if (u < acc)
                return chosen;
        }
    }
    return chosen;
}

inline unsigned sample_logits(
    std::span<float> logits,
    const SamplingConfig& config,
    std::span<const unsigned> recent_tokens,
    std::uint64_t& rng_state,
    std::span<const unsigned> dry_breakers = {}
) {
    const auto dist =
        build_sampling_distribution(logits, config, recent_tokens, dry_breakers);
    if (config.temperature <= 0.0f)
        return dist.front().token;
    return sample_from_distribution(dist, rng_state);
}

}  // namespace kadan::text
