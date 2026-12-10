#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <vector>

#include "kadan/chat_prompt.hpp"
#include "kadan/gguf_text.hpp"
#include "kadan/inference_engines.hpp"
#include "kadan/preparation.hpp"
#include "kadan/prompt_ngram_drafter.hpp"
#include "kadan/text_decision.hpp"
#include "kadan/text_sampling.hpp"
#include "kadan/text_tokenizer.hpp"
#include "kadan/utf8_stream.hpp"

namespace kadan::serving {
namespace {
TextPhaseMetrics phase_metrics(std::size_t tokens, const text::Engine::Timing& t) {
    return {
        tokens,
        t.projection_seconds,
        t.attention_seconds,
        t.prepare_seconds,
        t.device_seconds,
        t.host_wait_seconds,
        t.recurrent_seconds,
        t.projections,
        t.batches,
        t.streamed_bytes,
        t.host_bytes,
        t.packed_bytes,
        t.device_bytes,
        t.device_slices,
        t.ram_bytes,
        t.ram_slices,
        t.projection_detail.packed_calls,
        t.projection_detail.host_calls,
        t.projection_detail.large_row_calls,
        t.projection_detail.unsupported_calls,
        t.projection_detail.rows,
        t.projection_detail.batch_calls,
        t.projection_detail.batch_rejections,
        t.projection_detail.large_row_seconds,
        t.projection_detail.unsupported_seconds
    };
}

std::uint64_t hash_image(std::size_t offset, std::span<const std::uint8_t> bytes) {
    std::uint64_t h = 14695981039346656037ULL ^ std::uint64_t(offset);
    h *= 1099511628211ULL;
    for (auto b : bytes) {
        h ^= b;
        h *= 1099511628211ULL;
    }
    return h;
}

struct ChatCache final : InferenceCache {
    std::unique_ptr<text::PrefixSnapshot> prefix;
    WeightIdentity tokenizer;

    Bytes bytes() const override {
        return sizeof(*this) + prefix->bytes();
    }
};

class ChatEngine final : public InferenceEngine {
public:
    ChatEngine(
        std::shared_ptr<Resources> resources,
        Progress progress,
        std::function<void(const std::string&)> content,
        std::function<void(const std::string&)> reasoning = {},
        Workload workload = Workload::llm,
        bool cpu_only = false
    )
        : resources_(std::move(resources)), progress_(std::move(progress)),
          content_(std::move(content)), reasoning_(std::move(reasoning)),
          workload_(workload), cpu_only_(cpu_only) {
    }

    void set_preempt_hooks(PreemptHooks hooks) override {
        preempt_hooks_ = std::move(hooks);
    }

    void load(
        const InferenceRequest& request,
        const Footprint& available,
        const std::atomic_bool& cancel
    ) override {
        const auto root = request.configuration.checkpoint.string();
        capacity_ = request.configuration.context_limit;
        require(capacity_ > 0 && capacity_ <= 1048576, "chat_context_limit");
        ComputePlan plan{available, {}};
        auto layout = text::plan(root.c_str(), capacity_, &cancel);
        if (cpu_only_) {
            constexpr Bytes kCpuDecisionHeadroom = 768ULL * 1024 * 1024;
            const Bytes needed = layout.host + layout.packed + kCpuDecisionHeadroom;
            if (available[0] < needed)
                throw AdmissionWait("decision_host_headroom");
            layout.cache = layout.packed;
        } else {
#ifdef KADAN_UNIFIED_MEMORY
            constexpr Bytes kMinChatHostBudget = 512ULL * 1024 * 1024;
#else
            constexpr Bytes kMinChatHostBudget = 2ULL * 1024 * 1024 * 1024;
#endif
            if (available[0] < kMinChatHostBudget)
                throw AdmissionWait("chat_host_headroom");
            plan = media_plan(available);
            if (layout.host + text::kChatMinHostHeadroomBytes > available[0])
                throw AdmissionWait("text_host_headroom");
            Bytes available_gpu = 0;
            for (int device : plan.devices) {
                const std::size_t index = std::size_t(device) + 1;
                if (index < available.size()) {
                    const Bytes dev_bytes = available[index];
                    available_gpu =
                        dev_bytes > std::numeric_limits<Bytes>::max() - available_gpu
                            ? std::numeric_limits<Bytes>::max()
                            : available_gpu + dev_bytes;
                }
            }
            text::plan_chat_host_memory(layout, available[0], available_gpu);
        }
        model_ = std::make_unique<text::Engine>(
            root.c_str(), layout, plan, resources_, &cancel
        );
        model_id_ = request.model;
        checkpoint_ = request.configuration.checkpoint;
        tokenizer_ = std::make_unique<text::Tokenizer>(resources_, workload_);
        tokenizer_identity_ =
            checkpoint::GgufMetadata::file_identity(root + "/tokenizer.json");
        tokenizer_->load(root + "/tokenizer.json", cancel);

        is_qwen4_ = model_->architecture() == "qwen4exp";
        is_qwen35_ = model_->architecture() == "qwen35";
        id_message_model_.reset();
        id_content_thinking_.reset();
        id_content_text_.reset();
        id_content_invoke_tool_json_.reset();
        id_end_message_.reset();
        id_think_start_.reset();
        id_think_end_.reset();
        id_tool_call_start_.reset();
        id_tool_call_end_.reset();
        id_image_placeholder_.reset();

        if (is_qwen4_) {
            id_think_start_ = tokenizer_->added_token_id("<think>");
            id_think_end_ = tokenizer_->added_token_id("</think>");
            id_tool_call_start_ = tokenizer_->added_token_id("<tool_call>");
            id_tool_call_end_ = tokenizer_->added_token_id("</tool_call>");
            id_image_placeholder_ = tokenizer_->added_token_id("<|image_pad|>");
        } else {
            id_message_model_ = tokenizer_->added_token_id("<|message_model|>");
            id_content_thinking_ = tokenizer_->added_token_id("<|content_thinking|>");
            id_content_text_ = tokenizer_->added_token_id("<|content_text|>");
            id_content_invoke_tool_json_ =
                tokenizer_->added_token_id("<|content_invoke_tool_json|>");
            id_end_message_ = tokenizer_->added_token_id("<|end_message|>");
            id_image_placeholder_ = tokenizer_->added_token_id("<|unused_200054|>");
        }

        dry_breakers_.clear();
        const std::size_t vocab_size = tokenizer_->vocab_size();
        for (std::size_t id = 0; id < vocab_size; ++id) {
            const auto token_id = static_cast<std::uint32_t>(id);
            if (tokenizer_->is_special(token_id))
                continue;
            if (text::is_default_dry_breaker_text(tokenizer_->decode(token_id)))
                dry_breakers_.push_back(token_id);
        }
    }

    bool prefers_rebuild_on_growth(
        const Footprint& old_budget, const Footprint& new_budget
    ) const noexcept override {
        // Full-VRAM resident Inkling engines keep weights + KV + CUDA Graphs
        // intact across budget growth. Only hybrid CPU-offloaded engines request
        // a rebuild when GPU VRAM grows by >= 1 GiB so offloaded experts promote.
        if (!model_ || model_->supports_verify_greedy())
            return false;
        constexpr Bytes kPromoteThreshold = 1024ULL * 1024 * 1024;
        for (std::size_t i = 1; i < old_budget.size() && i < new_budget.size(); ++i) {
            if (new_budget[i] > old_budget[i]
                && new_budget[i] - old_budget[i] >= kPromoteThreshold)
                return true;
        }
        return false;
    }

    bool try_hot_swap(
        const InferenceRequest& request, const Footprint&, const std::atomic_bool&
    ) override {
        return model_ && request.configuration.context_limit == capacity_
               && request.model == model_id_
               && request.configuration.checkpoint == checkpoint_;
    }

    void prepare(
        const InferenceRequest& request,
        const Footprint& available,
        const std::atomic_bool& cancel
    ) override {
        check_cancel(cancel);
        if (request.operation == Operation::load)
            return;
        if (std::holds_alternative<DecisionRequest>(request.input)) {
            prepare_decisions(
                std::get<DecisionRequest>(request.input), available, cancel
            );
            return;
        }
        preparation_check(!cpu_only_, "This worker handles decisions only.", 422);
        prepared_decisions_.clear();
        const auto& input = std::get<ChatRequest>(request.input);
        const auto byte_limit = capacity_ * 1024ULL;
        const auto rendered =
            is_qwen4_
                ? qwen4_chat_prompt(
                      input.messages, byte_limit, input.tools, input.reasoning_effort
                  )
                : chat_prompt(
                      input.messages, byte_limit, input.tools, input.reasoning_effort
                  );
        qwen4_starts_in_thinking_ =
            is_qwen4_ && qwen4_effort_label(input.reasoning_effort) != "off";
        const std::size_t input_bytes = rendered.text.size();
        require(
            input_bytes > 0 && input_bytes <= byte_limit, "chat_input_transport_bound"
        );
        // The prompt and its leading messages' tokens.
        const Bytes scratch =
            8 * 1024 * 1024 + 8 * input_bytes + 2 * capacity_ * sizeof(std::uint32_t);
        if (available[0]
            < scratch + std::max<Bytes>(32 * 1024 * 1024, input_bytes * 1024ULL))
            throw AdmissionWait("chat_request_headroom");
        request_memory_ =
            std::make_unique<HostAllocation>(resources_, Workload::llm, scratch);

        const bool reuse = input.reuse_prefix;
        // Single-pass segmented tokenization: splitting at `static_prefix_bytes`
        // (after leading system messages) and `durable_prefix_bytes` (before any
        // trailing ephemeral `recalled_memories` observation) produces the exact
        // same BPE token stream as full-prompt tokenization while computing both
        // checkpoint token boundaries in one pass.
        std::vector<std::uint32_t> raw_tokens(capacity_);
        std::size_t raw_count = 0;
        std::size_t static_raw_count = 0;
        std::size_t durable_raw_count = 0;
        std::vector<std::size_t> splits;
        if (reuse) {
            if (rendered.static_prefix_bytes > 0
                && rendered.static_prefix_bytes < rendered.text.size())
                splits.push_back(rendered.static_prefix_bytes);
            if (rendered.durable_prefix_bytes > 0
                && rendered.durable_prefix_bytes < rendered.text.size()
                && rendered.durable_prefix_bytes > rendered.static_prefix_bytes)
                splits.push_back(rendered.durable_prefix_bytes);
        }
        if (!splits.empty()) {
            std::size_t seg_start = 0;
            std::size_t lit_idx = 0;
            for (std::size_t si = 0; si <= splits.size(); ++si) {
                const std::size_t seg_end =
                    si < splits.size() ? splits[si] : rendered.text.size();
                std::vector<std::pair<std::size_t, std::size_t>> seg_lits;
                while (lit_idx < rendered.literal_ranges.size()
                       && rendered.literal_ranges[lit_idx].second <= seg_end) {
                    const auto [s, e] = rendered.literal_ranges[lit_idx++];
                    seg_lits.emplace_back(s - seg_start, e - seg_start);
                }
                const std::string seg_text =
                    rendered.text.substr(seg_start, seg_end - seg_start);
                const auto seg_count = tokenizer_->encode(
                    seg_text,
                    std::span<std::uint32_t>(raw_tokens).subspan(raw_count),
                    cancel,
                    byte_limit,
                    seg_lits
                );
                raw_count += seg_count;
                if (si < splits.size()) {
                    require(raw_count < capacity_, "chat_context_exceeded");
                    if (seg_end == rendered.static_prefix_bytes)
                        static_raw_count = raw_count;
                    if (seg_end == rendered.durable_prefix_bytes)
                        durable_raw_count = raw_count;
                }
                seg_start = seg_end;
            }
        } else {
            raw_count = tokenizer_->encode(
                rendered.text, raw_tokens, cancel, byte_limit, rendered.literal_ranges
            );
        }
        raw_tokens.resize(raw_count);

        // Expand each <|unused_200054|> placeholder into N_img placeholder tokens
        // matching the exact Inkling 2 vision encoder output count.
        scheduled_images_.clear();
        std::vector<const std::vector<std::uint8_t>*> message_images;
        for (const auto& msg : input.messages)
            for (const auto& png : msg.decoded_images)
                message_images.push_back(&png);

        std::size_t static_boundary = 0;
        std::size_t durable_boundary = 0;
        if (message_images.empty()) {
            prompt_ = std::move(raw_tokens);
            if (static_raw_count > 0 && static_raw_count < prompt_.size())
                static_boundary = static_raw_count;
            if (durable_raw_count > 0 && durable_raw_count < prompt_.size())
                durable_boundary = durable_raw_count;
        } else {
            require(
                id_image_placeholder_.has_value(), "chat_missing_image_placeholder"
            );
            const auto placeholder = *id_image_placeholder_;
            prompt_.clear();
            prompt_.reserve(raw_count + message_images.size() * 256);
            std::size_t img_index = 0;
            for (std::size_t ri = 0; ri < raw_tokens.size(); ++ri) {
                if (static_raw_count > 0 && ri == static_raw_count
                    && scheduled_images_.empty())
                    static_boundary = prompt_.size();
                if (durable_raw_count > 0 && ri == durable_raw_count)
                    durable_boundary = prompt_.size();
                const auto id = raw_tokens[ri];
                if (id == placeholder) {
                    require(
                        img_index < message_images.size(),
                        "chat_image_placeholder_count"
                    );
                    const auto& png = *message_images[img_index++];
                    const auto n_img = model_->image_token_count(png);
                    require(
                        prompt_.size() + n_img <= capacity_, "chat_context_exceeded"
                    );
                    scheduled_images_.push_back(
                        {prompt_.size(), n_img, hash_image(prompt_.size(), png), png}
                    );
                    prompt_.insert(prompt_.end(), n_img, placeholder);
                } else {
                    require(prompt_.size() < capacity_, "chat_context_exceeded");
                    prompt_.push_back(id);
                }
            }
            require(img_index == message_images.size(), "chat_image_placeholder_count");
        }

        prompt_tokens_ = prompt_.size();
        if (input.max_output_tokens.has_value()) {
            max_output_ = *input.max_output_tokens;
            require(
                max_output_ > 0 && prompt_tokens_ + max_output_ <= capacity_,
                "chat_context_exceeded"
            );
        } else {
            require(prompt_tokens_ < capacity_, "chat_context_exceeded");
            max_output_ = capacity_ - prompt_tokens_;
        }
        reasoning_tokens_ = input.reasoning_tokens;
        sampling_ = text::SamplingConfig{};
        if (input.temperature.has_value())
            sampling_.temperature = *input.temperature;
        if (input.top_p.has_value())
            sampling_.top_p = *input.top_p;
        if (input.top_k.has_value())
            sampling_.top_k = *input.top_k;
        if (input.min_p.has_value())
            sampling_.min_p = *input.min_p;
        if (input.repetition_penalty.has_value())
            sampling_.repetition_penalty = *input.repetition_penalty;
        if (input.presence_penalty.has_value())
            sampling_.presence_penalty = *input.presence_penalty;
        if (input.dry_multiplier.has_value())
            sampling_.dry_multiplier = *input.dry_multiplier;
        if (input.dry_base.has_value())
            sampling_.dry_base = *input.dry_base;
        if (input.dry_allowed_length.has_value())
            sampling_.dry_allowed_length = *input.dry_allowed_length;
        if (input.dry_penalty_last_n.has_value())
            sampling_.dry_penalty_last_n = *input.dry_penalty_last_n;
        sampling_.seed = input.seed;

        std::vector<text::ImageTag> prompt_images;
        prompt_images.reserve(scheduled_images_.size());
        for (const auto& img : scheduled_images_)
            prompt_images.push_back({img.offset, img.tokens, img.hash});

        // Keep the state at the end of the durable conversation prefix (immediately
        // before any trailing ephemeral `recalled_memories` observation, or at the
        // end of the prompt when none is present) — including any vision embeddings
        // already folded into KV cache, keyed by exact ImageTag hashes in
        // CheckpointPool — so the next turn rewinds in place on GPU instead of
        // re-encoding images or re-prefilling conversation history.
        std::size_t leading = 0;
        if (reuse && input.conversation_id && prompt_tokens_ > static_boundary) {
            leading = (durable_boundary > static_boundary
                       && durable_boundary < prompt_tokens_)
                          ? durable_boundary
                          : prompt_tokens_;
        }
        model_->checkpoint_static_at(static_boundary);
        model_->checkpoint_at(leading);
        history_start_ = static_boundary;
        // Admission belongs before execution so fresh pressure can release/replan.
        try {
            model_->set_cancel(cancel);
            reused_tokens_ = model_->begin_request(
                prompt_, input.conversation_id.value_or(""), reuse, prompt_images
            );
        } catch (const std::exception& error) {
            const std::string reason = error.what();
            if (reason == "exhausted" || reason == "model_physical_headroom")
                throw AdmissionWait(reason);
            throw;
        }
    }

    Json
    execute(const InferenceRequest& request, const std::atomic_bool& cancel) override {
        if (request.operation == Operation::load)
            return Json::object();
        if (std::holds_alternative<DecisionRequest>(request.input))
            return execute_decisions(request, cancel);
        const auto milliseconds = [](auto duration) {
            return std::chrono::duration<double, std::milli>(duration).count();
        };
        const auto started = std::chrono::steady_clock::now();
        auto last = started;
        std::optional<std::chrono::steady_clock::time_point> first_token_at;
        std::optional<std::chrono::steady_clock::time_point> first_visible_at;
        std::optional<std::chrono::steady_clock::time_point> thinking_started_at;
        std::optional<std::chrono::steady_clock::time_point> thinking_ended_at;
        check_cancel(cancel);

        // Encode only images that overlap the uncached suffix.
        const auto image_started = std::chrono::steady_clock::now();
        std::vector<text::ImageSpan> image_spans;
        for (const auto& img : scheduled_images_) {
            if (img.offset + img.tokens <= reused_tokens_)
                continue;
            check_cancel(cancel);
            auto span = model_->encode_image(img.png);
            require(span.tokens == img.tokens, "chat_image_token_mismatch");
            span.offset = img.offset;
            image_spans.push_back(std::move(span));
        }
        const auto image_done = std::chrono::steady_clock::now();
        const double image_encode_ms =
            image_spans.empty() ? 0.0 : milliseconds(image_done - image_started);

        std::uint64_t rng_state = 0;
        if (sampling_.seed.has_value()) {
            rng_state = text::splitmix64(*sampling_.seed);
        } else {
            std::random_device rd;
            const auto now_ns = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count()
            );
            const auto id_hash =
                static_cast<std::uint64_t>(std::hash<std::string>{}(request.id));
            rng_state = text::splitmix64(
                (static_cast<std::uint64_t>(rd()) << 32)
                ^ static_cast<std::uint64_t>(rd()) ^ now_ns ^ id_hash
            );
        }

        const std::size_t history_keep =
            (sampling_.has_dry() && sampling_.dry_penalty_last_n == 0)
                ? capacity_
                : std::max<std::size_t>(
                      {sampling_.penalty_window, sampling_.dry_penalty_last_n, 512}
                  );
        std::vector<unsigned> conversation_history;
        std::vector<unsigned> thinking_history;
        auto push_break = [&](std::vector<unsigned>& history) {
            if (!sampling_.has_penalties())
                return;
            if (!history.empty() && history.back() != text::kPenaltyBreakToken)
                history.push_back(text::kPenaltyBreakToken);
        };
        auto record_penalty_token = [&](std::vector<unsigned>& history, unsigned id) {
            if (!sampling_.has_penalties())
                return;
            if (tokenizer_->is_special(id)) {
                push_break(history);
                return;
            }
            history.push_back(id);
            const std::size_t cap = history_keep < capacity_
                                        ? history_keep * 2
                                        : std::numeric_limits<std::size_t>::max();
            if (history.size() > cap) {
                history.erase(
                    history.begin(),
                    history.end() - static_cast<std::ptrdiff_t>(history_keep)
                );
            }
        };
        if (sampling_.has_penalties()) {
            const std::size_t start =
                history_start_ < prompt_.size() ? history_start_ : 0;
            for (std::size_t i = start; i < prompt_.size(); ++i)
                record_penalty_token(conversation_history, prompt_[i]);
            push_break(conversation_history);
        }

        auto sample_from = [&](std::vector<float>& logits,
                               std::span<const unsigned> history) -> Token {
            const unsigned chosen = text::sample_logits(
                logits, sampling_, history, rng_state, dry_breakers_
            );
            return {chosen, model_->eos(chosen), model_->committed_tokens()};
        };

        const auto suffix = std::span<const unsigned>(prompt_).subspan(reused_tokens_);
        progress_("prefill_begin", suffix.size());
        model_->set_projection_timing(bool(request.trace));
        model_->take_timing();
        const auto prefill_started = std::chrono::steady_clock::now();
        Token selected;
        {
            InferenceTrace tracing(request.trace, "prefill");
            if (sampling_.is_greedy()) {
                selected = model_->prefill(suffix, image_spans, progress_);
            } else {
                auto logits = model_->prefill_logits(suffix, image_spans, progress_);
                selected = sample_from(logits, conversation_history);
            }
            tracing.text_metrics(phase_metrics(suffix.size(), model_->take_timing()));
        }
        const auto prefill_done = std::chrono::steady_clock::now();
        const double prefill_ms = milliseconds(prefill_done - prefill_started);

        const auto& chat_input = std::get<ChatRequest>(request.input);
        const bool stream_reasoning = chat_input.include_reasoning;
        InklingStreamParser inkling_parser;
        Qwen4StreamParser qwen4_parser(qwen4_starts_in_thinking_);
        std::string text, reasoning_text, pending, reason = "length";
        std::size_t generated = 0, steps = 0, thinking_tokens = 0;
        bool forced_close_thinking = false;

        enum class StreamSpecial {
            inkling_message_model,
            inkling_content_thinking,
            inkling_content_text,
            inkling_content_invoke_tool_json,
            inkling_end_message,
            qwen4_think_start,
            qwen4_think_end,
            qwen4_tool_call_start,
            qwen4_tool_call_end
        };

        auto parser_in_thinking = [&]() -> bool {
            return is_qwen4_ ? qwen4_parser.in_thinking()
                             : inkling_parser.in_thinking();
        };
        auto parser_in_tool = [&]() -> bool {
            return is_qwen4_ ? qwen4_parser.in_tool_call()
                             : inkling_parser.in_tool_json();
        };

        auto emit_visible = [&](const std::string& piece) {
            if (piece.empty())
                return;
            if (!first_visible_at)
                first_visible_at = last;
            content_(piece);
            text += piece;
        };

        auto emit_thinking = [&](const std::string& piece) {
            if (piece.empty())
                return;
            reasoning_text += piece;
            if (stream_reasoning && reasoning_)
                reasoning_(piece);
        };

        auto flush_pending_utf8 = [&](bool final_chunk) {
            auto chunk = utf8_chunk(pending, final_chunk);
            if (!chunk.empty()) {
                if (is_qwen4_) {
                    auto parsed = qwen4_parser.on_chunk(chunk);
                    if (!parsed.thinking.empty())
                        emit_thinking(parsed.thinking);
                    if (!parsed.text.empty())
                        emit_visible(parsed.text);
                } else {
                    auto parsed = inkling_parser.on_chunk(chunk);
                    if (!parsed.thinking.empty())
                        emit_thinking(parsed.thinking);
                    if (!parsed.text.empty())
                        emit_visible(parsed.text);
                }
            }
        };

        auto match_special = [&](unsigned id) -> std::optional<StreamSpecial> {
            if (is_qwen4_) {
                if (id_think_start_ && id == *id_think_start_)
                    return StreamSpecial::qwen4_think_start;
                if (id_think_end_ && id == *id_think_end_)
                    return StreamSpecial::qwen4_think_end;
                if (id_tool_call_start_ && id == *id_tool_call_start_)
                    return StreamSpecial::qwen4_tool_call_start;
                if (id_tool_call_end_ && id == *id_tool_call_end_)
                    return StreamSpecial::qwen4_tool_call_end;
                return std::nullopt;
            }
            if (id_message_model_ && id == *id_message_model_)
                return StreamSpecial::inkling_message_model;
            if (id_content_thinking_ && id == *id_content_thinking_)
                return StreamSpecial::inkling_content_thinking;
            if (id_content_text_ && id == *id_content_text_)
                return StreamSpecial::inkling_content_text;
            if (id_content_invoke_tool_json_ && id == *id_content_invoke_tool_json_)
                return StreamSpecial::inkling_content_invoke_tool_json;
            if (id_end_message_ && id == *id_end_message_)
                return StreamSpecial::inkling_end_message;
            return std::nullopt;
        };

        std::uint64_t mtp_rounds = 0;
        std::uint64_t mtp_drafted = 0;
        std::uint64_t mtp_accepted = 0;

        {
            struct AsyncStepGuard {
                text::Engine* engine = nullptr;

                ~AsyncStepGuard() {
                    if (engine)
                        engine->abort_step_async();
                }
            } async_guard{model_.get()};

            // Zero-VRAM lossless prompt/context N-gram drafter for greedy decode
            // (auto-gated off in hybrid CPU-offload mode to eliminate overhead).
            const bool can_spec_verify =
                sampling_.is_greedy() && model_->supports_verify_greedy();
            PromptNgramDrafter drafter;
            std::vector<unsigned> draft_buf;
            std::vector<unsigned> verify_buf;
            if (can_spec_verify) {
                drafter = PromptNgramDrafter(prompt_);
                draft_buf.reserve(8);
                verify_buf.reserve(8);
            }

            auto emit_token_body = [&](unsigned tok_id,
                                       const std::optional<StreamSpecial>& sp) {
                progress_("decode_token", generated + 1);
                last = std::chrono::steady_clock::now();
                if (!first_token_at)
                    first_token_at = last;

                if (sp) {
                    flush_pending_utf8(true);
                    const bool was_thinking = parser_in_thinking();
                    if (is_qwen4_) {
                        switch (*sp) {
                        case StreamSpecial::qwen4_think_start:
                            qwen4_parser.on_special(
                                Qwen4StreamParser::Special::think_start
                            );
                            push_break(thinking_history);
                            if (!thinking_started_at)
                                thinking_started_at = last;
                            thinking_ended_at = last;
                            break;
                        case StreamSpecial::qwen4_think_end:
                            qwen4_parser.on_special(
                                Qwen4StreamParser::Special::think_end
                            );
                            if (was_thinking && !qwen4_parser.in_thinking())
                                thinking_ended_at = last;
                            push_break(conversation_history);
                            break;
                        case StreamSpecial::qwen4_tool_call_start:
                            qwen4_parser.on_special(
                                Qwen4StreamParser::Special::tool_call_start
                            );
                            if (was_thinking && !qwen4_parser.in_thinking())
                                thinking_ended_at = last;
                            if (!first_visible_at)
                                first_visible_at = last;
                            break;
                        case StreamSpecial::qwen4_tool_call_end:
                            qwen4_parser.on_special(
                                Qwen4StreamParser::Special::tool_call_end
                            );
                            break;
                        default:
                            break;
                        }
                    } else {
                        InklingStreamParser::Special isp =
                            InklingStreamParser::Special::end_message;
                        switch (*sp) {
                        case StreamSpecial::inkling_message_model:
                            isp = InklingStreamParser::Special::message_model;
                            break;
                        case StreamSpecial::inkling_content_thinking:
                            isp = InklingStreamParser::Special::content_thinking;
                            break;
                        case StreamSpecial::inkling_content_text:
                            isp = InklingStreamParser::Special::content_text;
                            break;
                        case StreamSpecial::inkling_content_invoke_tool_json:
                            isp =
                                InklingStreamParser::Special::content_invoke_tool_json;
                            break;
                        case StreamSpecial::inkling_end_message:
                            isp = InklingStreamParser::Special::end_message;
                            break;
                        default:
                            break;
                        }
                        inkling_parser.on_special(isp);
                        if (isp == InklingStreamParser::Special::content_thinking) {
                            push_break(thinking_history);
                            if (!thinking_started_at)
                                thinking_started_at = last;
                            thinking_ended_at = last;
                        } else if (was_thinking && !inkling_parser.in_thinking()) {
                            thinking_ended_at = last;
                        }
                        if (isp == InklingStreamParser::Special::content_text) {
                            push_break(conversation_history);
                        }
                        if (isp
                                == InklingStreamParser::Special::
                                    content_invoke_tool_json
                            && !first_visible_at) {
                            first_visible_at = last;
                        }
                    }
                } else {
                    require(
                        !tokenizer_->is_special(tok_id), "chat_unexpected_control_token"
                    );
                    if (parser_in_thinking()) {
                        record_penalty_token(thinking_history, tok_id);
                        ++thinking_tokens;
                        if (!thinking_started_at)
                            thinking_started_at = last;
                        thinking_ended_at = last;
                    } else if (!parser_in_tool()) {
                        record_penalty_token(conversation_history, tok_id);
                    }
                    pending += tokenizer_->decode(tok_id);
                    flush_pending_utf8(false);
                }
            };

            const auto mtp_before = model_->mtp_stats();
            const bool can_mtp = model_->supports_mtp();
            const std::size_t mtp_max_draft = can_mtp ? model_->mtp_draft_limit() : 0u;
            const bool can_mtp_host_verify =
                can_mtp && model_->supports_mtp_host_verify();

            InferenceTrace tracing(request.trace, "decode");
            const std::string suspend_conv =
                chat_input.conversation_id.value_or("__kadan_bg__:" + request.id);
            for (; generated < max_output_; ++generated) {
                check_cancel(cancel);
                if (selected.eos) {
                    reason = "stop";
                    break;
                }
                // Cooperatively yield at token boundaries whenever an interactive
                // Kadan chat request is waiting behind a background Work turn.
                if (request.priority == Priority::background
                    && preempt_hooks_.should_yield && preempt_hooks_.run_interactive
                    && preempt_hooks_.should_yield()) {
                    const auto suspended = model_->suspend_live_request(suspend_conv);
                    if (!suspended.tokens.empty()) {
                        const auto saved_prompt = prompt_;
                        const auto saved_prompt_tokens = prompt_tokens_;
                        const auto saved_reused_tokens = reused_tokens_;
                        const auto saved_images = scheduled_images_;
                        const auto saved_max_output = max_output_;
                        const auto saved_history_start = history_start_;
                        const auto saved_reasoning_tokens = reasoning_tokens_;
                        const auto saved_sampling = sampling_;
                        const auto saved_dry_breakers = dry_breakers_;
                        const auto saved_qwen4_thinking = qwen4_starts_in_thinking_;
                        auto saved_req_mem = std::move(request_memory_);

                        const bool ran = preempt_hooks_.run_interactive();

                        prompt_ = saved_prompt;
                        prompt_tokens_ = saved_prompt_tokens;
                        reused_tokens_ = saved_reused_tokens;
                        scheduled_images_ = saved_images;
                        max_output_ = saved_max_output;
                        history_start_ = saved_history_start;
                        reasoning_tokens_ = saved_reasoning_tokens;
                        sampling_ = saved_sampling;
                        dry_breakers_ = saved_dry_breakers;
                        qwen4_starts_in_thinking_ = saved_qwen4_thinking;
                        request_memory_ = std::move(saved_req_mem);

                        if (ran) {
                            model_->set_cancel(cancel);
                            if (!model_->resume_suspended_request(suspended)) {
                                // Lossless fallback if CheckpointPool evicted the
                                // suspended entry under extreme RAM pressure.
                                std::vector<text::ImageSpan> re_imgs;
                                for (const auto& img : scheduled_images_) {
                                    auto sp_img = model_->encode_image(img.png);
                                    sp_img.offset = img.offset;
                                    re_imgs.push_back(std::move(sp_img));
                                }
                                const auto resumed = model_->begin_request(
                                    suspended.tokens,
                                    suspend_conv,
                                    true,
                                    suspended.images
                                );
                                if (resumed < suspended.tokens.size()) {
                                    const auto tail =
                                        std::span<const unsigned>(suspended.tokens)
                                            .subspan(resumed);
                                    (void)model_->prefill(tail, re_imgs, progress_);
                                }
                            }
                        } else {
                            model_->set_cancel(cancel);
                            (void)model_->resume_suspended_request(suspended);
                        }
                        check_cancel(cancel);
                    }
                }

                const auto sp = match_special(selected.id);
                const bool next_in_thinking =
                    sp ? (*sp == StreamSpecial::inkling_content_thinking
                          || *sp == StreamSpecial::qwen4_think_start)
                       : parser_in_thinking();
                const bool next_in_tool_json =
                    sp ? (*sp == StreamSpecial::inkling_content_invoke_tool_json
                          || *sp == StreamSpecial::qwen4_tool_call_start)
                       : parser_in_tool();
                const std::size_t next_thinking_tokens = (!sp && parser_in_thinking())
                                                             ? (thinking_tokens + 1)
                                                             : thinking_tokens;
                const bool can_force_close =
                    is_qwen4_
                        ? (id_think_end_.has_value() && generated + 2 < max_output_)
                        : (id_end_message_ && id_message_model_ && id_content_text_
                           && generated + 4 < max_output_);
                const bool will_force_close =
                    !forced_close_thinking && reasoning_tokens_.has_value()
                    && next_in_thinking && next_thinking_tokens >= *reasoning_tokens_
                    && can_force_close;
                const bool valid_non_special =
                    sp.has_value() || !tokenizer_->is_special(selected.id);

                auto effective_qwen4_tool_sampling = [&]() {
                    // Keep Qwen 4 tool-call XML tags and parameter names tightly
                    // sampled across the 248K vocabulary.
                    auto tool_sampling = sampling_;
                    tool_sampling.temperature =
                        std::min(tool_sampling.temperature, 0.2f);
                    tool_sampling.top_p = std::min(tool_sampling.top_p, 0.8f);
                    if (tool_sampling.top_k == 0 || tool_sampling.top_k > 20)
                        tool_sampling.top_k = 20;
                    return tool_sampling;
                };

                // Native MTP speculative decoding (Qwen 4 built-in blk.40 or
                // Inkling 2 Mini official DSpark `mtp.safetensors`):
                // - Greedy (`temperature == 0`), GPU full-softmax stochastic, and
                //   GPU Top-K/Top-P run 100% on GPU.
                // - Host-penalty stochastic modes (presence_penalty, DRY, min_p,
                //   top_p without GPU top_k) run lossless Leviathan rejection
                //   sampling on the host against Inkling's batched verify logits.
                if (can_mtp && mtp_max_draft > 0 && valid_non_special
                    && !will_force_close && generated + 1 < max_output_) {
                    const auto eff_sampling = (is_qwen4_ && next_in_tool_json)
                                                  ? effective_qwen4_tool_sampling()
                                                  : sampling_;
                    const auto next_mode =
                        text::select_decode_step_mode(eff_sampling, next_in_tool_json);
                    const bool gpu_mtp_mode =
                        is_qwen4_
                            ? (next_mode == text::DecodeStepMode::greedy
                               || next_mode == text::DecodeStepMode::gpu_temperature
                               || next_mode == text::DecodeStepMode::gpu_topk_topp)
                            : (next_mode == text::DecodeStepMode::greedy
                               || (next_mode == text::DecodeStepMode::gpu_temperature
                                   && !eff_sampling.has_penalties()));
                    const bool host_mtp_mode =
                        !gpu_mtp_mode && can_mtp_host_verify && !is_qwen4_;
                    if (gpu_mtp_mode || host_mtp_mode) {
                        const std::size_t draft_limit = model_->mtp_draft_limit();
                        std::size_t n_max = std::min<std::size_t>(
                            draft_limit, max_output_ - generated - 1
                        );
                        if (!forced_close_thinking && reasoning_tokens_.has_value()
                            && next_in_thinking) {
                            const std::size_t rem_think =
                                (*reasoning_tokens_ > next_thinking_tokens)
                                    ? (*reasoning_tokens_ - next_thinking_tokens)
                                    : 0;
                            n_max = std::min(n_max, rem_think > 1 ? rem_think - 1 : 0);
                        }
                        if (n_max >= 1) {
                            const float mtp_temp =
                                (next_mode == text::DecodeStepMode::greedy)
                                    ? 0.0f
                                    : eff_sampling.temperature;
                            const float mtp_top_p =
                                (next_mode == text::DecodeStepMode::gpu_topk_topp)
                                    ? eff_sampling.top_p
                                    : 1.0f;
                            const std::size_t mtp_top_k =
                                (next_mode == text::DecodeStepMode::gpu_topk_topp)
                                    ? eff_sampling.top_k
                                    : 0u;
                            std::uint64_t mtp_seed = 0ULL;
                            if (mtp_temp > 0.0f) {
                                rng_state = text::splitmix64(rng_state);
                                mtp_seed = rng_state;
                            }
                            std::optional<text::Engine::MtpStepResult> mres;
                            if (gpu_mtp_mode) {
                                mres = model_->step_mtp(
                                    selected.id,
                                    n_max,
                                    mtp_temp,
                                    mtp_seed,
                                    mtp_top_p,
                                    mtp_top_k
                                );
                            } else {
                                const std::size_t vocab_size =
                                    model_->info().vocabulary;
                                const std::size_t hist_keep = std::max(
                                    sampling_.penalty_window,
                                    sampling_.dry_penalty_last_n
                                );
                                auto tail_copy = [&](const std::vector<unsigned>& src) {
                                    const std::size_t start =
                                        src.size() > hist_keep
                                            ? (src.size() - hist_keep)
                                            : 0u;
                                    std::vector<unsigned> out(
                                        src.begin() + std::ptrdiff_t(start), src.end()
                                    );
                                    out.reserve(out.size() + n_max + 2u);
                                    return out;
                                };
                                std::uint64_t verify_rng = rng_state;
                                const text::Engine::MtpHostVerifyFn host_verify =
                                    [&](
                                        std::span<const unsigned> draft_tokens,
                                        std::span<const float> draft_q_picked,
                                        std::span<float> target_logits,
                                        const std::function<
                                            std::span<const float>(std::size_t)>&
                                            fetch_draft_probs_row
                                    ) -> text::Engine::MtpHostVerifyOutcome {
                                    bool shadow_think = parser_in_thinking();
                                    bool shadow_tool = parser_in_tool();
                                    auto shadow_think_hist =
                                        tail_copy(thinking_history);
                                    auto shadow_conv_hist =
                                        tail_copy(conversation_history);

                                    auto advance_shadow = [&](unsigned tok) {
                                        const auto tsp = match_special(tok);
                                        if (tsp) {
                                            switch (*tsp) {
                                            case StreamSpecial::
                                                inkling_content_thinking:
                                                shadow_think = true;
                                                shadow_tool = false;
                                                shadow_think_hist.push_back(
                                                    text::kPenaltyBreakToken
                                                );
                                                break;
                                            case StreamSpecial::inkling_content_text:
                                                shadow_think = false;
                                                shadow_tool = false;
                                                shadow_conv_hist.push_back(
                                                    text::kPenaltyBreakToken
                                                );
                                                break;
                                            case StreamSpecial::
                                                inkling_content_invoke_tool_json:
                                                shadow_think = false;
                                                shadow_tool = true;
                                                break;
                                            case StreamSpecial::inkling_message_model:
                                            case StreamSpecial::inkling_end_message:
                                                shadow_think = false;
                                                shadow_tool = false;
                                                break;
                                            default:
                                                break;
                                            }
                                        } else if (shadow_think) {
                                            shadow_think_hist.push_back(tok);
                                        } else if (!shadow_tool) {
                                            shadow_conv_hist.push_back(tok);
                                        }
                                    };

                                    advance_shadow(selected.id);
                                    std::size_t accepted = 0;
                                    for (std::size_t i = 0; i < draft_tokens.size();
                                         ++i) {
                                        auto row_logits = target_logits.subspan(
                                            i * vocab_size, vocab_size
                                        );
                                        const std::span<const unsigned> active_hist =
                                            shadow_tool
                                                ? std::span<const unsigned>{}
                                                : (shadow_think
                                                       ? std::span<const unsigned>(
                                                             shadow_think_hist
                                                         )
                                                       : std::span<const unsigned>(
                                                             shadow_conv_hist
                                                         ));
                                        const auto dist =
                                            text::build_sampling_distribution(
                                                row_logits,
                                                sampling_,
                                                active_hist,
                                                dry_breakers_
                                            );
                                        const unsigned d = draft_tokens[i];
                                        bool accept = false;
                                        if (sampling_.temperature <= 0.0f) {
                                            accept = !dist.empty()
                                                     && dist.front().token == d;
                                        } else {
                                            float p_d = 0.0f;
                                            for (const auto& entry : dist) {
                                                if (entry.token == d) {
                                                    p_d = entry.prob;
                                                    break;
                                                }
                                            }
                                            const float q_d = draft_q_picked[i];
                                            const double u =
                                                text::next_unit_double(verify_rng);
                                            accept =
                                                p_d > 0.0f
                                                && (q_d <= 0.0f
                                                    || u * static_cast<double>(q_d)
                                                           < static_cast<double>(p_d));
                                        }
                                        if (accept) {
                                            if (model_->eos(d)
                                                || (!match_special(d)
                                                    && tokenizer_->is_special(d))) {
                                                return {i, d};
                                            }
                                            accepted = i + 1;
                                            advance_shadow(d);
                                        } else {
                                            unsigned next_tok = 0;
                                            if (sampling_.temperature <= 0.0f) {
                                                next_tok = dist.front().token;
                                            } else {
                                                const auto q_row =
                                                    fetch_draft_probs_row(i);
                                                next_tok =
                                                    text::sample_leviathan_residual(
                                                        dist, q_row, verify_rng
                                                    );
                                            }
                                            return {accepted, next_tok};
                                        }
                                    }

                                    auto bonus_logits = target_logits.subspan(
                                        draft_tokens.size() * vocab_size, vocab_size
                                    );
                                    const std::span<const unsigned> bonus_hist =
                                        shadow_tool
                                            ? std::span<const unsigned>{}
                                            : (shadow_think ? std::span<const unsigned>(
                                                                  shadow_think_hist
                                                              )
                                                            : std::span<const unsigned>(
                                                                  shadow_conv_hist
                                                              ));
                                    const auto bonus_dist =
                                        text::build_sampling_distribution(
                                            bonus_logits,
                                            sampling_,
                                            bonus_hist,
                                            dry_breakers_
                                        );
                                    const unsigned bonus_tok =
                                        (sampling_.temperature <= 0.0f)
                                            ? bonus_dist.front().token
                                            : text::sample_from_distribution(
                                                  bonus_dist, verify_rng
                                              );
                                    return {accepted, bonus_tok};
                                };
                                mres = model_->step_mtp(
                                    selected.id,
                                    n_max,
                                    mtp_temp,
                                    mtp_seed,
                                    1.0f,
                                    0u,
                                    &host_verify
                                );
                                if (mres)
                                    rng_state = verify_rng;
                            }
                            if (mres) {
                                emit_token_body(selected.id, sp);
                                bool hit_eos = false;
                                for (std::size_t j = 0; j < mres->accepted; ++j) {
                                    ++generated;
                                    const auto& dt = mres->tokens[j];
                                    if (dt.eos) {
                                        reason = "stop";
                                        hit_eos = true;
                                        break;
                                    }
                                    emit_token_body(dt.id, match_special(dt.id));
                                }
                                steps += mres->accepted + 1;
                                if (hit_eos)
                                    break;
                                selected = mres->tokens[mres->accepted];
                                continue;
                            }
                        }
                    }
                }

                // Lossless greedy speculative verification via prompt/context N-grams.
                // Only proposes non-special/non-EOS continuation tokens when an exact
                // 4-gram/5-gram (or warm 3-gram) suffix match exists in context,
                // guaranteeing lossless greedy verification and ~0% overhead on prose.
                if (can_spec_verify && valid_non_special && !will_force_close
                    && generated + 3 < max_output_) {
                    std::size_t k_max =
                        std::min<std::size_t>(7, max_output_ - generated - 1);
                    if (!forced_close_thinking && reasoning_tokens_.has_value()
                        && next_in_thinking) {
                        const std::size_t rem_think =
                            (*reasoning_tokens_ > next_thinking_tokens)
                                ? (*reasoning_tokens_ - next_thinking_tokens)
                                : 0;
                        k_max = std::min(k_max, rem_think > 1 ? rem_think - 1 : 0);
                    }
                    if (k_max >= 2
                        && drafter.propose(
                               selected.id,
                               k_max,
                               [&](unsigned cand) {
                                   return !model_->eos(cand)
                                          && !tokenizer_->is_special(cand);
                               },
                               draft_buf
                           ) >= 2) {
                        verify_buf.clear();
                        verify_buf.push_back(selected.id);
                        verify_buf.insert(
                            verify_buf.end(), draft_buf.begin(), draft_buf.end()
                        );
                        if (const auto vres = model_->verify_greedy(verify_buf)) {
                            emit_token_body(selected.id, sp);
                            drafter.push(selected.id);
                            for (std::size_t j = 0; j < vres->accepted_drafts; ++j) {
                                ++generated;
                                const unsigned dt = draft_buf[j];
                                emit_token_body(dt, std::nullopt);
                                drafter.push(dt);
                            }
                            drafter.observe_outcome(vres->accepted_drafts);
                            steps += vres->accepted_drafts + 1;
                            selected = vres->next;
                            continue;
                        }
                    }
                }

                // Overlap the next GPU CUDA Graph decode step with host
                // detokenization, stream parsing, and WebSocket callbacks when
                // the next step runs in greedy or GPU-temperature mode.
                bool launched_async = false;
                if (valid_non_special && !will_force_close
                    && generated + 1 < max_output_) {
                    const auto next_mode =
                        text::select_decode_step_mode(sampling_, next_in_tool_json);
                    if (next_mode == text::DecodeStepMode::greedy) {
                        launched_async =
                            model_->begin_step_async(selected.id, false, 1.0f, 0ULL);
                    } else if (
                        next_mode == text::DecodeStepMode::gpu_temperature
                        && !(is_qwen4_ && next_in_tool_json)
                    ) {
                        const auto candidate_seed = text::splitmix64(rng_state);
                        if (model_->begin_step_async(
                                selected.id, true, sampling_.temperature, candidate_seed
                            )) {
                            rng_state = candidate_seed;
                            launched_async = true;
                        }
                    }
                }

                emit_token_body(selected.id, sp);
                if (can_spec_verify) {
                    drafter.push(selected.id);
                    drafter.tick_regular_step();
                }

                auto next_token = [&](unsigned input_token) -> Token {
                    const auto eff_sampling = (is_qwen4_ && parser_in_tool())
                                                  ? effective_qwen4_tool_sampling()
                                                  : sampling_;
                    const auto mode =
                        text::select_decode_step_mode(eff_sampling, parser_in_tool());
                    if (mode == text::DecodeStepMode::greedy)
                        return model_->step(input_token, true);
                    // Penalty-free full-softmax temperature OR GPU Top-K/Top-P
                    // sampling runs directly on GPU inside the captured CUDA Graph
                    // (8-byte D2H result, no 800 KB+ logits transfer or 248K CPU sort).
                    if (mode == text::DecodeStepMode::gpu_temperature
                        || mode == text::DecodeStepMode::gpu_topk_topp) {
                        rng_state = text::splitmix64(rng_state);
                        const float eff_top_p =
                            (mode == text::DecodeStepMode::gpu_topk_topp)
                                ? eff_sampling.top_p
                                : 1.0f;
                        const std::size_t eff_top_k =
                            (mode == text::DecodeStepMode::gpu_topk_topp)
                                ? eff_sampling.top_k
                                : 0u;
                        if (const auto sampled = model_->step_sample(
                                input_token,
                                eff_sampling.temperature,
                                rng_state,
                                eff_top_p,
                                eff_top_k
                            ))
                            return *sampled;
                    }
                    auto logits = model_->step_logits(input_token);
                    if (parser_in_tool()) {
                        const unsigned chosen =
                            text::sample_logits(logits, eff_sampling, {}, rng_state);
                        return {
                            chosen, model_->eos(chosen), model_->committed_tokens()
                        };
                    }
                    return sample_from(
                        logits,
                        parser_in_thinking() ? thinking_history : conversation_history
                    );
                };

                // Close thinking block if caller supplied a reasoning_tokens budget.
                if (!forced_close_thinking && reasoning_tokens_.has_value()
                    && parser_in_thinking() && thinking_tokens >= *reasoning_tokens_
                    && can_force_close) {
                    forced_close_thinking = true;
                    thinking_ended_at = last;
                    flush_pending_utf8(true);
                    if (is_qwen4_) {
                        model_->step(selected.id, false);
                        qwen4_parser.on_special(Qwen4StreamParser::Special::think_end);
                        qwen4_parser.lock_out_thinking();
                        push_break(conversation_history);
                        if (can_spec_verify)
                            drafter.push(*id_think_end_);
                        selected = next_token(*id_think_end_);
                        steps += 2;
                        generated += 1;
                    } else {
                        model_->step(selected.id, false);
                        model_->step(*id_end_message_, false);
                        model_->step(*id_message_model_, false);
                        inkling_parser.on_special(
                            InklingStreamParser::Special::end_message
                        );
                        inkling_parser.on_special(
                            InklingStreamParser::Special::message_model
                        );
                        inkling_parser.on_special(
                            InklingStreamParser::Special::content_text
                        );
                        push_break(conversation_history);
                        if (can_spec_verify) {
                            drafter.push(*id_end_message_);
                            drafter.push(*id_message_model_);
                            drafter.push(*id_content_text_);
                        }
                        selected = next_token(*id_content_text_);
                        steps += 4;
                        generated += 3;
                    }
                    continue;
                }

                if (generated + 1 < max_output_) {
                    if (launched_async)
                        selected = model_->finish_step_async();
                    else
                        selected = next_token(selected.id);
                    ++steps;
                }
            }
            const auto mtp_after = model_->mtp_stats();
            mtp_rounds = mtp_after.rounds - mtp_before.rounds;
            mtp_drafted = mtp_after.drafted_tokens - mtp_before.drafted_tokens;
            mtp_accepted = mtp_after.accepted_tokens - mtp_before.accepted_tokens;
            tracing.text_metrics(phase_metrics(steps, model_->take_timing()));
        }

        flush_pending_utf8(true);
        auto calls = is_qwen4_ ? qwen4_parser.finish(request.id, reason != "length")
                               : inkling_parser.finish(request.id, reason != "length");
        if (!calls.empty())
            reason = "tool_calls";

        model_->end_request();
        scheduled_images_.clear();

        Json cache = nullptr;
        const auto& input = std::get<ChatRequest>(request.input);
        if (input.conversation_id) {
            const auto memory = model_->prefix_memory();
            Json devices = Json::object();
            for (std::size_t i = 1; i < memory.size(); ++i)
                if (memory[i])
                    devices["cuda:" + std::to_string(i - 1)] = memory[i];
            cache = {
                {"hit", reused_tokens_ != 0},
                {"reused_tokens", reused_tokens_},
                {"stored_tokens", model_->stored_prefix_tokens()},
                {"host_bytes", memory[0]},
                {"device_bytes", std::move(devices)},
                {"reason",
                 reused_tokens_ && restored_ ? "ram_hit"
                                             : std::string(model_->prefix_reason())},
                {"retention_reason",
                 input.reuse_prefix ? "resident_engine" : "disabled"}
            };
        }
        const double cache_restore_ms = model_->last_cache_restore_ms();
        restored_ = false;
        std::vector<std::uint32_t>().swap(prompt_);
        request_memory_.reset();

        const double reasoning_ms =
            thinking_started_at && thinking_ended_at
                ? milliseconds(*thinking_ended_at - *thinking_started_at)
                : 0.0;
        const auto ttft_point = first_visible_at ? first_visible_at : first_token_at;
        const Json decode_tps =
            first_token_at && generated > 1 && last > *first_token_at
                ? Json((generated - 1) * 1000.0 / milliseconds(last - *first_token_at))
                : Json(nullptr);
        Json payload{
            {"text", text},
            {"tool_calls", std::move(calls)},
            {"finish_reason", reason},
            {"cache", std::move(cache)},
            {"timing",
             {{"generation_ttft_ms",
               ttft_point ? Json(milliseconds(*ttft_point - started)) : Json(nullptr)},
              {"first_token_ms",
               first_token_at ? Json(milliseconds(*first_token_at - started))
                              : Json(nullptr)},
              {"prefill_ms", Json(prefill_ms)},
              {"image_encode_ms", Json(image_encode_ms)},
              {"cache_restore_ms", Json(cache_restore_ms)},
              {"reasoning_ms", Json(reasoning_ms)},
              {"thinking_tokens", thinking_tokens},
              {"output_tokens", generated},
              {"prefill_tokens", prompt_tokens_ - reused_tokens_},
              {"decode_tokens_per_second", decode_tps}}}
        };
        if (mtp_drafted > 0) {
            payload["timing"]["mtp_rounds"] = mtp_rounds;
            payload["timing"]["mtp_drafted_tokens"] = mtp_drafted;
            payload["timing"]["mtp_accepted_tokens"] = mtp_accepted;
            payload["timing"]["mtp_acceptance_rate"] =
                double(mtp_accepted) / double(mtp_drafted);
        }
        if (stream_reasoning && !reasoning_text.empty())
            payload["reasoning_content"] = std::move(reasoning_text);
        return present_chat(request, std::move(payload));
    }

    std::unique_ptr<InferenceCache> take_cache() override {
        if (!model_)
            return {};
        auto prefix = model_->take_prefix();
        if (!prefix)
            return {};
        auto cache = std::make_unique<ChatCache>();
        cache->prefix = std::move(prefix);
        cache->tokenizer = tokenizer_identity_;
        return cache;
    }

    void restore_cache(std::unique_ptr<InferenceCache> state) override {
        auto* cache = dynamic_cast<ChatCache*>(state.get());
        if (cache && cache->tokenizer == tokenizer_identity_)
            restored_ = model_->restore_prefix(std::move(cache->prefix));
    }

    void discard_cache() override {
        if (model_)
            model_->reset();
        restored_ = false;
    }

    void close() override {
        std::vector<std::uint32_t>().swap(prompt_);
        prepared_decisions_.clear();
        scheduled_images_.clear();
        request_memory_.reset();
        tokenizer_.reset();
        if (model_)
            model_->close();
        model_.reset();
    }

private:
    static constexpr std::size_t kDecisionTokenLimit = 65536;

    void prepare_decisions(
        const DecisionRequest& input,
        const Footprint& available,
        const std::atomic_bool& cancel
    ) {
        preparation_check(
            !input.state.empty() && input.state.size() <= 24000,
            "Decision state must fit 24000 characters.",
            422
        );
        preparation_check(
            !input.questions.empty() && input.questions.size() <= 64,
            "Decisions require 1 to 64 questions.",
            422
        );
        const Bytes scratch = 16 * 1024 * 1024 + input.questions.size() * 256 * 1024;
        if (available[0] < scratch + 32 * 1024 * 1024)
            throw AdmissionWait("decision_request_headroom");
        request_memory_ =
            std::make_unique<HostAllocation>(resources_, workload_, scratch);
        prepared_decisions_ = is_qwen35_  ? text::prepare_qwen35_decisions(
                                                input.state,
                                                input.questions,
                                                *tokenizer_,
                                                capacity_,
                                                kDecisionTokenLimit,
                                                cancel
                                            )
                              : is_qwen4_ ? text::prepare_qwen4_decisions(
                                                input.state,
                                                input.questions,
                                                *tokenizer_,
                                                capacity_,
                                                kDecisionTokenLimit,
                                                cancel
                                            )
                                          : text::prepare_inkling_decisions(
                                                input.state,
                                                input.questions,
                                                *tokenizer_,
                                                capacity_,
                                                kDecisionTokenLimit,
                                                cancel
                                            );
    }

    Json
    execute_decisions(const InferenceRequest& request, const std::atomic_bool& cancel) {
        const auto& input = std::get<DecisionRequest>(request.input);
        require(
            prepared_decisions_.size() == input.questions.size(), "decision_unprepared"
        );
        check_cancel(cancel);

        model_->set_cancel(cancel);

        // Fast path: evaluate all questions inside an isolated transient GPU KV
        // overlay using readout-only output projection so live chat KV mirrors,
        // GPU boundary snapshots, and the decode CUDA Graph stay untouched.
        {
            const std::size_t shared_prefix =
                text::shared_token_prefix_length(prepared_decisions_);
            std::vector<std::vector<std::uint32_t>> unique_ids(input.questions.size());
            std::vector<std::span<const unsigned>> suf_spans;
            std::vector<std::span<const std::uint32_t>> id_spans;
            suf_spans.reserve(input.questions.size());
            id_spans.reserve(input.questions.size());
            for (std::size_t i = 0; i < input.questions.size(); ++i) {
                const auto& prep = prepared_decisions_[i];
                suf_spans.push_back(
                    std::span<const unsigned>(prep.tokens).subspan(shared_prefix)
                );
                auto& ids = unique_ids[i];
                for (const auto& grp : prep.readout_groups) {
                    for (std::uint32_t tid : grp) {
                        if (std::find(ids.begin(), ids.end(), tid) == ids.end())
                            ids.push_back(tid);
                    }
                }
                id_spans.emplace_back(ids);
            }
            const auto shared_span =
                shared_prefix > 0
                    ? std::span<const unsigned>(prepared_decisions_[0].tokens)
                          .first(shared_prefix)
                    : std::span<const unsigned>{};
            std::size_t total_tokens = 0;
            for (const auto& q : prepared_decisions_)
                total_tokens += q.tokens.size();
            progress_("evaluating", total_tokens);
            InferenceTrace tracing(request.trace, "evaluate");
            std::optional<std::vector<std::vector<float>>> subset_logits;
            try {
                subset_logits =
                    model_->evaluate_decisions(shared_span, suf_spans, id_spans);
            } catch (...) {
                prepared_decisions_.clear();
                request_memory_.reset();
                throw;
            }
            if (subset_logits) {
                Json answers = Json::array();
                for (std::size_t i = 0; i < input.questions.size(); ++i) {
                    answers.push_back(
                        text::score_decision_subset_logits(
                            input.questions[i],
                            unique_ids[i],
                            (*subset_logits)[i],
                            prepared_decisions_[i].readout_groups
                        )
                    );
                }
                prepared_decisions_.clear();
                request_memory_.reset();
                return answers;
            }
        }

        const std::string decision_conv = "__decision__:" + request.id;

        // Strictly preserve the active chat conversation's KV cache across
        // decision evaluation. Restores unconditionally on success, error, or
        // cancellation so decisions never evict or corrupt live chat state.
        struct PrefixGuard {
            text::Engine* engine = nullptr;
            std::unique_ptr<text::PrefixSnapshot> saved;
            std::string transient_conv;
            std::vector<text::PreparedDecisionQuestion>* prepared = nullptr;
            std::unique_ptr<HostAllocation>* memory = nullptr;

            ~PrefixGuard() noexcept {
                try {
                    if (engine) {
                        engine->forget_conversation(transient_conv);
                        if (saved)
                            (void)engine->restore_prefix(std::move(saved));
                        else
                            engine->abort_request();
                    }
                } catch (...) {
                }
                if (prepared)
                    prepared->clear();
                if (memory)
                    memory->reset();
            }
        };

        PrefixGuard guard{
            model_.get(),
            model_->take_prefix(),
            decision_conv,
            &prepared_decisions_,
            &request_memory_
        };

        std::size_t total_tokens = 0;
        for (const auto& q : prepared_decisions_)
            total_tokens += q.tokens.size();
        progress_("evaluating", total_tokens);

        const std::size_t shared_prefix =
            text::shared_token_prefix_length(prepared_decisions_);
        const bool reuse_state_prefix = shared_prefix > 0;

        Json answers = Json::array();
        InferenceTrace tracing(request.trace, "evaluate");
        for (std::size_t i = 0; i < input.questions.size(); ++i) {
            check_cancel(cancel);
            const auto& prepared = prepared_decisions_[i];
            model_->checkpoint_static_at(0);
            model_->checkpoint_at(i == 0 ? shared_prefix : 0);
            std::size_t reused = 0;
            try {
                reused = model_->begin_request(
                    prepared.tokens, decision_conv, reuse_state_prefix
                );
            } catch (const std::exception& error) {
                const std::string reason = error.what();
                if (reason == "exhausted" || reason == "model_physical_headroom")
                    throw AdmissionWait(reason);
                throw;
            }
            const auto suffix =
                std::span<const unsigned>(prepared.tokens).subspan(reused);
            const auto logits = model_->prefill_logits(suffix, progress_);
            model_->end_request();
            answers.push_back(
                text::score_decision_logits(
                    input.questions[i], logits, prepared.readout_groups
                )
            );
        }
        return answers;
    }

    struct ScheduledImage {
        std::size_t offset = 0;
        std::size_t tokens = 0;
        std::uint64_t hash = 0;
        std::vector<std::uint8_t> png;
    };

    bool restored_ = false;
    std::string model_id_;
    fs::path checkpoint_;
    WeightIdentity tokenizer_identity_;
    std::size_t prompt_tokens_ = 0, reused_tokens_ = 0;
    std::shared_ptr<Resources> resources_;
    Progress progress_;
    std::function<void(const std::string&)> content_;
    std::function<void(const std::string&)> reasoning_;
    std::unique_ptr<text::Engine> model_;
    std::unique_ptr<text::Tokenizer> tokenizer_;
    std::unique_ptr<HostAllocation> request_memory_;
    std::vector<std::uint32_t> prompt_;
    std::vector<text::PreparedDecisionQuestion> prepared_decisions_;
    std::vector<ScheduledImage> scheduled_images_;
    std::size_t capacity_ = 65536, max_output_ = 65536;
    std::size_t history_start_ = 0;
    std::optional<std::size_t> reasoning_tokens_;
    text::SamplingConfig sampling_;
    std::vector<unsigned> dry_breakers_;

    Workload workload_ = Workload::llm;
    bool cpu_only_ = false;
    bool is_qwen4_ = false;
    bool is_qwen35_ = false;
    bool qwen4_starts_in_thinking_ = true;
    std::optional<std::uint32_t> id_message_model_;
    std::optional<std::uint32_t> id_content_thinking_;
    std::optional<std::uint32_t> id_content_text_;
    std::optional<std::uint32_t> id_content_invoke_tool_json_;
    std::optional<std::uint32_t> id_end_message_;
    std::optional<std::uint32_t> id_think_start_;
    std::optional<std::uint32_t> id_think_end_;
    std::optional<std::uint32_t> id_tool_call_start_;
    std::optional<std::uint32_t> id_tool_call_end_;
    std::optional<std::uint32_t> id_image_placeholder_;
    PreemptHooks preempt_hooks_;
};
}  // namespace

std::unique_ptr<InferenceEngine> chat_engine(
    std::shared_ptr<Resources> resources,
    Progress progress,
    std::function<void(const std::string&)> content,
    std::function<void(const std::string&)> reasoning
) {
    return std::make_unique<ChatEngine>(
        std::move(resources),
        std::move(progress),
        std::move(content),
        std::move(reasoning)
    );
}

std::unique_ptr<InferenceEngine>
decision_engine(std::shared_ptr<Resources> resources, Progress progress) {
    return std::make_unique<ChatEngine>(
        std::move(resources),
        std::move(progress),
        std::function<void(const std::string&)>{[](const std::string&) {}},
        std::function<void(const std::string&)>{},
        Workload::decision,
        true
    );
}
}  // namespace kadan::serving
