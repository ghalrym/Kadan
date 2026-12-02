#pragma once
#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace kadan::serving {

// Zero-VRAM lossless prompt/context N-gram drafter for greedy speculative
// verification. Scans backward over recent context (prompt + generated tokens)
// for the most recent suffix N-gram match (defaulting to >= 4-gram so novel
// prose pays ~0% verification overhead, and briefly allowing 3-gram matches
// right after an accepted span to stay locked on across single-token edits)
// and proposes up to `max_draft` continuation tokens.
class PromptNgramDrafter {
public:
    static constexpr std::size_t kMaxSearchWindow = 8192;

    PromptNgramDrafter() = default;

    explicit PromptNgramDrafter(std::span<const unsigned> prompt) {
        history_.reserve(prompt.size() + 256);
        history_.assign(prompt.begin(), prompt.end());
    }

    void push(unsigned token) {
        history_.push_back(token);
    }

    void observe_outcome(std::size_t accepted_drafts) {
        if (accepted_drafts > 0) {
            warm_steps_ = 8;
        } else {
            warm_steps_ = 0;
        }
    }

    void tick_regular_step() {
        if (warm_steps_ > 0)
            --warm_steps_;
    }

    // Proposes 0 or >= 2 draft tokens following `current_token` (which is NOT yet
    // appended to `history_`). `allow_token(id)` filters out EOS/special tokens.
    template <typename AllowFn>
    std::size_t propose(
        unsigned current_token,
        std::size_t max_draft,
        AllowFn&& allow_token,
        std::vector<unsigned>& out_drafts
    ) const {
        out_drafts.clear();
        if (max_draft < 2 || history_.size() < 3)
            return 0;

        const std::size_t min_n = (warm_steps_ > 0) ? 3 : 4;
        const std::size_t max_n = std::min<std::size_t>(5, history_.size() + 1);
        if (max_n < min_n)
            return 0;

        const std::size_t hlen = history_.size();
        const std::size_t scan_lo =
            (hlen > kMaxSearchWindow) ? (hlen - kMaxSearchWindow) : 0;

        for (std::size_t n = max_n; n >= min_n; --n) {
            // Suffix of length n ends with `current_token` preceded by
            // `history_[hlen - (n - 1) .. hlen - 1]`.
            if (hlen < n + 1)
                continue;
            // Candidate match ending at index `end_idx` in `history_` (where
            // `history_[end_idx] == current_token` and continuation starts at
            // `end_idx + 1`).
            const std::size_t min_end = std::max(scan_lo + n - 1, n - 1);
            for (std::size_t end_idx = hlen - 1; end_idx >= min_end; --end_idx) {
                if (history_[end_idx] != current_token) {
                    if (end_idx == min_end)
                        break;
                    continue;
                }
                bool match = true;
                for (std::size_t back = 1; back < n; ++back) {
                    if (history_[end_idx - back] != history_[hlen - back]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    const std::size_t avail = std::min(max_draft, hlen - 1 - end_idx);
                    for (std::size_t j = 0; j < avail; ++j) {
                        const unsigned cand = history_[end_idx + 1 + j];
                        if (!allow_token(cand))
                            break;
                        out_drafts.push_back(cand);
                    }
                    if (out_drafts.size() >= 2)
                        return out_drafts.size();
                    out_drafts.clear();
                }
                if (end_idx == min_end)
                    break;
            }
        }
        return 0;
    }

private:
    std::vector<unsigned> history_;
    std::size_t warm_steps_ = 0;
};

}  // namespace kadan::serving
