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
#include "kadan/inkling_adapter.hpp"
#include "kadan/inkling_trainer.hpp"
#include "kadan/inkling_variant.hpp"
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
        std::function<void(const std::string&)> reasoning = {}
    )
        : resources_(std::move(resources)), progress_(std::move(progress)),
          content_(std::move(content)), reasoning_(std::move(reasoning)) {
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
#ifdef KADAN_UNIFIED_MEMORY
        constexpr Bytes kMinChatHostBudget = 512ULL * 1024 * 1024;
#else
        constexpr Bytes kMinChatHostBudget = 2ULL * 1024 * 1024 * 1024;
#endif
        if (available[0] < kMinChatHostBudget)
            throw AdmissionWait("chat_host_headroom");
        const auto plan = media_plan(available);
        auto layout = text::plan(root.c_str(), capacity_, &cancel);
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
        const auto variant = inkling_model_variant(request.model);
        const std::string initial_variant =
            variant ? std::string(inkling_variant_name(*variant)) : std::string();
        model_ = std::make_unique<text::Engine>(
            root.c_str(), layout, plan, resources_, &cancel, initial_variant
        );
        model_id_ = request.model;
        checkpoint_ = request.configuration.checkpoint;
        last_weight_swap_ms_ = 0.0;
        tokenizer_ = std::make_unique<text::Tokenizer>(resources_, Workload::llm);
        tokenizer_identity_ =
            checkpoint::GgufMetadata::file_identity(root + "/tokenizer.json");
        tokenizer_->load(root + "/tokenizer.json", cancel);

        is_qwen4_ = model_->architecture() == "qwen4exp";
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
        const InferenceRequest& request,
        const Footprint&,
        const std::atomic_bool& cancel
    ) override {
        if (!model_ || request.configuration.context_limit != capacity_)
            return false;
        if (request.model == model_id_
            && request.configuration.checkpoint == checkpoint_) {
            last_weight_swap_ms_ = 0.0;
            return true;
        }
        if (is_qwen4_ || !inkling_hot_swap_compatible(model_id_, request.model))
            return false;
        const auto target_variant = inkling_model_variant(request.model);
        if (!target_variant)
            return false;
        const auto target_root = request.configuration.checkpoint;
        const auto old_tok = checkpoint_ / "tokenizer.json";
        const auto new_tok = target_root / "tokenizer.json";
        if (old_tok != new_tok) {
            constexpr std::size_t max_tokenizer_bytes = 64ULL * 1024 * 1024;
            if (read_bytes(old_tok, max_tokenizer_bytes)
                != read_bytes(new_tok, max_tokenizer_bytes))
                return false;
        }
        model_->set_cancel(cancel);
        if (!model_->switch_variant(
                target_root.string().c_str(),
                inkling_variant_name(*target_variant),
                cancel
            ))
            return false;
        model_id_ = request.model;
        checkpoint_ = target_root;
        tokenizer_identity_ = checkpoint::GgufMetadata::file_identity(new_tok.string());
        last_weight_swap_ms_ = model_->last_weight_swap_ms();
        restored_ = false;
        return true;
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
        if (std::holds_alternative<TrainAdapterRequest>(request.input)) {
            prepare_train_adapter(
                std::get<TrainAdapterRequest>(request.input), available, cancel
            );
            return;
        }
        prepared_decisions_.clear();
        prepared_train_examples_.clear();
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
        // (immediately after the leading system + thinking-effort `<|end_message|>`)
        // produces the exact same BPE token stream as full-prompt tokenization
        // while eliminating 2x-3x redundant full-prompt re-tokenization.
        std::vector<std::uint32_t> raw_tokens(capacity_);
        std::size_t raw_count = 0;
        std::size_t static_raw_count = 0;
        if (reuse && rendered.static_prefix_bytes > 0
            && rendered.static_prefix_bytes < rendered.text.size()) {
            std::vector<std::pair<std::size_t, std::size_t>> prefix_lits;
            std::vector<std::pair<std::size_t, std::size_t>> suffix_lits;
            const std::size_t split = rendered.static_prefix_bytes;
            for (const auto& [s, e] : rendered.literal_ranges) {
                if (e <= split)
                    prefix_lits.emplace_back(s, e);
                else
                    suffix_lits.emplace_back(s - split, e - split);
            }
            const std::string prefix_text = rendered.text.substr(0, split);
            const std::string suffix_text = rendered.text.substr(split);
            static_raw_count = tokenizer_->encode(
                prefix_text, raw_tokens, cancel, byte_limit, prefix_lits
            );
            require(static_raw_count < capacity_, "chat_context_exceeded");
            const auto suffix_count = tokenizer_->encode(
                suffix_text,
                std::span<std::uint32_t>(raw_tokens).subspan(static_raw_count),
                cancel,
                byte_limit,
                suffix_lits
            );
            raw_count = static_raw_count + suffix_count;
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
        if (message_images.empty()) {
            prompt_ = std::move(raw_tokens);
            if (static_raw_count > 0 && static_raw_count < prompt_.size())
                static_boundary = static_raw_count;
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

        // Keep the state at the end of the current prompt (including any vision
        // embeddings already folded into KV cache, keyed by exact ImageTag hashes
        // in CheckpointPool) as a reusable conversation checkpoint so the next turn
        // rewinds in place on GPU instead of re-encoding images or re-prefilling.
        std::size_t leading = 0;
        if (reuse && input.conversation_id && prompt_tokens_ > static_boundary) {
            leading = prompt_tokens_;
        }
        model_->checkpoint_static_at(static_boundary);
        model_->checkpoint_at(leading);
        history_start_ = static_boundary;
        apply_request_adapters(input, cancel);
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
        if (std::holds_alternative<TrainAdapterRequest>(request.input))
            return execute_train_adapter(request, cancel);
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
            const bool can_mtp = is_qwen4_ && model_->supports_mtp();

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
                        const auto saved_model_id = model_id_;
                        const auto saved_checkpoint = checkpoint_;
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
                            if (checkpoint_ != saved_checkpoint) {
                                const std::string target_variant =
                                    saved_model_id.find("abliterated")
                                            != std::string::npos
                                        ? "abliterated"
                                        : "base";
                                if (model_->switch_variant(
                                        saved_checkpoint.string().c_str(),
                                        target_variant,
                                        cancel
                                    )) {
                                    model_id_ = saved_model_id;
                                    checkpoint_ = saved_checkpoint;
                                }
                            }
                            apply_request_adapters(chat_input, cancel);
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

                // Built-in blk.40 MTP speculative decoding for Qwen4 (greedy or
                // lossless Leviathan stochastic rejection sampling, including
                // CUDA-Graph GPU Top-K/Top-P for chat and tightened tool calls).
                if (can_mtp && valid_non_special && !will_force_close
                    && generated + 1 < max_output_) {
                    const auto eff_sampling = (is_qwen4_ && next_in_tool_json)
                                                  ? effective_qwen4_tool_sampling()
                                                  : sampling_;
                    const auto next_mode =
                        text::select_decode_step_mode(eff_sampling, next_in_tool_json);
                    if (next_mode == text::DecodeStepMode::greedy
                        || next_mode == text::DecodeStepMode::gpu_temperature
                        || next_mode == text::DecodeStepMode::gpu_topk_topp) {
                        std::size_t n_max =
                            std::min<std::size_t>(2, max_output_ - generated - 1);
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
                            if (const auto mres = model_->step_mtp(
                                    selected.id,
                                    n_max,
                                    mtp_temp,
                                    mtp_seed,
                                    mtp_top_p,
                                    mtp_top_k
                                )) {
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
        const double weight_swap_ms = std::exchange(last_weight_swap_ms_, 0.0);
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
              {"weight_swap_ms", Json(weight_swap_ms)},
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
            !input.state.empty() && input.state.size() <= 8000,
            "Decision state must fit 8000 characters.",
            422
        );
        preparation_check(
            !input.questions.empty() && input.questions.size() <= 8,
            "Decisions require one to eight questions.",
            422
        );
        const Bytes scratch = 16 * 1024 * 1024 + input.questions.size() * 256 * 1024;
        if (available[0] < scratch + 32 * 1024 * 1024)
            throw AdmissionWait("decision_request_headroom");
        request_memory_ =
            std::make_unique<HostAllocation>(resources_, Workload::llm, scratch);
        prepared_decisions_ = is_qwen4_ ? text::prepare_qwen4_decisions(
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
        apply_request_adapters(input, cancel);
    }

    template <class Req>
    void apply_request_adapters(const Req& input, const std::atomic_bool& cancel) {
        if (!model_)
            return;
        if (is_qwen4_) {
            const bool bypass = input.web_search_mode
                                || (input.adapter_slot && *input.adapter_slot == "off");
            if (!bypass
                && ((input.cognitive_adapter_path
                     && !input.cognitive_adapter_path->empty())
                    || (input.domain_adapter_path
                        && !input.domain_adapter_path->empty()))) {
                preparation_check(
                    false, "Adapters are not supported for Qwen4-35B-A3B.", 422
                );
            }
            return;
        }
        const auto active_var = parse_inkling_variant(model_->active_variant())
                                    .value_or(InklingVariant::base);
        AdapterRoutingInput routing;
        routing.active_model_id = model_id_;
        routing.active_variant = active_var;
        routing.web_search_mode = input.web_search_mode;
        if (input.task_class) {
            if (const auto tc = parse_adapter_task_class(*input.task_class))
                routing.task_class = *tc;
        }
        if (input.adapter_slot) {
            if (const auto sm = parse_adapter_slot_mode(*input.adapter_slot))
                routing.slot_mode = *sm;
        }
        if (input.domain_adapter_domain)
            routing.requested_domain =
                parse_adapter_domain(*input.domain_adapter_domain);
        if (input.cognitive_adapter_id)
            routing.cognitive_adapter_id = *input.cognitive_adapter_id;
        if (input.domain_adapter_id)
            routing.domain_adapter_id = *input.domain_adapter_id;

        std::shared_ptr<const InklingAdapter> cog_adapter;
        std::shared_ptr<const InklingAdapter> dom_adapter;
        const bool wants_bypass = routing.web_search_mode
                                  || routing.task_class == AdapterTaskClass::web_search
                                  || routing.slot_mode == AdapterSlotMode::off;
        if (!wants_bypass) {
            if (input.cognitive_adapter_path
                && !input.cognitive_adapter_path->empty()) {
                cog_adapter = load_cached_adapter(*input.cognitive_adapter_path);
                if (routing.cognitive_adapter_id.empty())
                    routing.cognitive_adapter_id = cog_adapter->meta.adapter_id;
                routing.cognitive_quant = cog_adapter->meta.quant;
            }
            if (input.domain_adapter_path && !input.domain_adapter_path->empty()) {
                dom_adapter = load_cached_adapter(*input.domain_adapter_path);
                if (routing.domain_adapter_id.empty())
                    routing.domain_adapter_id = dom_adapter->meta.adapter_id;
                if (!routing.requested_domain)
                    routing.requested_domain = dom_adapter->meta.domain;
                routing.domain_weight_variant = dom_adapter->meta.weight_variant;
                routing.domain_quant = dom_adapter->meta.quant;
            }
        }

        const auto decision = resolve_adapter_routing(routing);
        preparation_check(decision.allowed, decision.error, 422);

        if (decision.bypassed || (!cog_adapter && !dom_adapter)) {
            model_->configure_adapters(
                0u,
                nullptr,
                0.0f,
                0.0f,
                decision.effective_cognitive_id,
                decision.effective_domain_id,
                cancel
            );
            return;
        }

        unsigned slot_idx = 1u;
        if (routing.slot_mode == AdapterSlotMode::candidate) {
            slot_idx = 3u;
        } else if (decision.effective_domain == AdapterDomain::harness) {
            slot_idx = 2u;
        }
        const auto composed = compose_stacked_adapter(
            decision.use_cognitive ? cog_adapter.get() : nullptr,
            decision.use_domain ? dom_adapter.get() : nullptr
        );
        const float lora_scale = decision.lora_scale * composed.default_lora_scale;
        const float ffn_scale = decision.ffn_scale * composed.default_ffn_scale;
        if (!model_->configure_adapters(
                slot_idx,
                &composed,
                lora_scale,
                ffn_scale,
                decision.effective_cognitive_id,
                decision.effective_domain_id,
                cancel
            )) {
            throw AdmissionWait("adapter_vram_headroom");
        }
    }

    std::shared_ptr<const InklingAdapter>
    load_cached_adapter(const std::string& path_str) {
        auto it = adapter_file_cache_.find(path_str);
        if (it != adapter_file_cache_.end())
            return it->second;
        if (adapter_file_cache_.size() >= 8)
            adapter_file_cache_.clear();
        auto loaded =
            std::make_shared<InklingAdapter>(load_inkling_adapter_file(path_str));
        adapter_file_cache_[path_str] = loaded;
        return loaded;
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
                last_weight_swap_ms_ = 0.0;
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
        last_weight_swap_ms_ = 0.0;
        return answers;
    }

    void prepare_train_adapter(
        const TrainAdapterRequest& input,
        const Footprint& available,
        const std::atomic_bool& cancel
    ) {
        check_cancel(cancel);
        preparation_check(
            !is_qwen4_, "Adapter training is not supported for Qwen4-35B-A3B.", 422
        );
        prepared_decisions_.clear();
        prepared_train_examples_.clear();
        prepared_frozen_cognitive_.reset();

        AdapterTrainConfig cfg;
        cfg.domain = *parse_adapter_domain(input.domain);
        cfg.adapter_kind = *parse_adapter_kind(input.adapter_kind);
        cfg.lora_rank = input.lora_rank;
        cfg.lora_alpha = input.lora_alpha;
        cfg.residual_ffn_dim = input.residual_ffn_dim;
        cfg.ffn_scale = input.ffn_scale;
        cfg.learning_rate = input.learning_rate;
        cfg.min_learning_rate = input.min_learning_rate;
        cfg.weight_decay = input.weight_decay;
        cfg.max_grad_norm = input.max_grad_norm;
        cfg.loop_grad_clip_norm = input.loop_grad_clip_norm;
        cfg.loop_residual_scale = input.loop_residual_scale;
        cfg.kl_beta = input.kl_beta;
        cfg.grad_accum_steps = input.grad_accum_steps;
        cfg.max_steps = input.max_steps;
        cfg.max_steps_this_slice = input.max_steps_this_slice;
        cfg.warmup_steps = input.warmup_steps;
        cfg.max_seq_len = std::min(input.max_seq_len, capacity_);
        cfg.seed = input.seed;
        cfg.adapter_id = input.adapter_id;
        cfg.base_model_id = model_id_;
        const auto active_var = inkling_model_variant(model_id_);
        cfg.weight_variant = active_var ? std::string(inkling_variant_name(*active_var))
                                        : std::string("base");
        const auto active_quant = inkling_model_quant(model_id_);
        cfg.quant = active_quant ? std::string(*active_quant) : std::string("iq4-nl");
        validate_train_config(cfg);

        std::size_t frozen_cog_rank = 0;
        if (input.frozen_cognitive_adapter_path
            && !input.frozen_cognitive_adapter_path->empty()
            && cfg.domain != AdapterDomain::cognitive) {
            prepared_frozen_cognitive_ =
                load_cached_adapter(*input.frozen_cognitive_adapter_path);
            frozen_cog_rank = prepared_frozen_cognitive_->meta.rank;
        }

        const auto est = inkling_training_vram_bytes(cfg, frozen_cog_rank);
        const Bytes host_need = est.optimizer_state_bytes + 64ULL * 1024 * 1024;
        if (available[0] < host_need)
            throw AdmissionWait("adapter_training_host_headroom");
        if (available.size() > 1 && available[1] > 0
            && available[1] < est.total_training_bytes)
            throw AdmissionWait("adapter_training_vram_headroom");

        request_memory_ =
            std::make_unique<HostAllocation>(resources_, Workload::llm, host_need);
        prepared_train_config_ = std::move(cfg);
        prepared_train_vram_ = est;

        const std::size_t byte_limit = capacity_ * 1024ULL;
        prepared_train_examples_.reserve(input.examples.size());
        for (const auto& ex_in : input.examples) {
            check_cancel(cancel);
            TrainingExample ex;
            ex.advantage_weight = ex_in.advantage_weight;
            if (!ex_in.tokens.empty()) {
                const std::size_t n =
                    std::min(ex_in.tokens.size(), prepared_train_config_.max_seq_len);
                ex.tokens.assign(ex_in.tokens.begin(), ex_in.tokens.begin() + n);
                ex.assistant_mask.assign(
                    ex_in.assistant_mask.begin(), ex_in.assistant_mask.begin() + n
                );
            } else {
                const auto rendered =
                    chat_prompt(ex_in.messages, byte_limit, {}, std::nullopt);
                std::vector<std::uint32_t> raw(prepared_train_config_.max_seq_len);
                const auto count = tokenizer_->encode(
                    rendered.text, raw, cancel, byte_limit, rendered.literal_ranges
                );
                raw.resize(count);
                ex.tokens.assign(raw.begin(), raw.end());
                ex.assistant_mask.assign(count, std::uint8_t(0));
                bool in_assistant = false;
                for (std::size_t i = 0; i < count; ++i) {
                    const std::uint32_t tok = raw[i];
                    if (id_message_model_ && tok == *id_message_model_) {
                        in_assistant = true;
                        continue;
                    }
                    if (id_end_message_ && tok == *id_end_message_) {
                        ex.assistant_mask[i] = 1u;
                        in_assistant = false;
                        continue;
                    }
                    if (in_assistant)
                        ex.assistant_mask[i] = 1u;
                }
            }
            if (ex.tokens.size() >= 2)
                prepared_train_examples_.push_back(std::move(ex));
        }
        preparation_check(
            !prepared_train_examples_.empty(),
            "Training requires at least one valid tokenized example.",
            422
        );
    }

    Json execute_train_adapter(
        const InferenceRequest& request, const std::atomic_bool& cancel
    ) {
        const auto& input = std::get<TrainAdapterRequest>(request.input);
        const fs::path ckpt_path = input.staging_checkpoint_path;
        const fs::path adp_path = input.staging_adapter_path;

        AdapterTrainState state =
            (input.resume && !ckpt_path.empty() && fs::exists(ckpt_path))
                ? load_training_checkpoint(ckpt_path)
                : init_fresh_train_state(prepared_train_config_);
        state.config.max_steps = prepared_train_config_.max_steps;
        state.config.max_steps_this_slice = prepared_train_config_.max_steps_this_slice;

        // Ensure isolated staging execution never leaves stale daytime adapters active.
        model_->set_cancel(cancel);
        const auto reset_adapters = [&]() {
            std::atomic_bool no_cancel{false};
            (void)model_->configure_adapters(
                0u, nullptr, 0.0f, 0.0f, {}, {}, no_cancel
            );
        };

        InferenceTrace tracing(request.trace, "train_adapter");
        auto micro_step = [&](AdapterTrainState& st,
                              const TrainingExample& ex,
                              float accum_scale,
                              const std::atomic_bool& stop_flag) -> float {
            if (stop_flag.load() || ex.tokens.size() < 2)
                return 0.0f;
            const std::size_t seq_len = ex.tokens.size() - 1;
            const std::span<const unsigned> inp(ex.tokens.data(), seq_len);
            const std::span<const unsigned> tgts(ex.tokens.data() + 1, seq_len);
            const std::span<const std::uint8_t> mask(
                ex.assistant_mask.data() + 1, seq_len
            );

            // Optional zero-VRAM reference pass (scale=0 on resident base weights).
            std::vector<float> ref_lp;
            if (st.config.kl_beta > 0.0f) {
                (void)model_->configure_adapters(
                    0u, nullptr, 0.0f, 0.0f, {}, {}, stop_flag
                );
                (void)model_->begin_request(inp, {}, false);
                const auto ref_logits = model_->prefill_logits(inp, progress_);
                model_->end_request();
                if (!ref_logits.empty()) {
                    const std::size_t last_idx = seq_len - 1;
                    ref_lp = compute_reference_log_probs(
                        ref_logits,
                        tgts.subspan(last_idx, 1),
                        mask.subspan(last_idx, 1),
                        ref_logits.size()
                    );
                }
            }

            // Compose frozen `cognitive` + live staging domain adapter into slot 3
            // (candidate/staging slot; never mutates live daytime slots 1/2).
            const auto staging_fp16 = export_fp16_adapter(st);
            const StackedAdapterSlot composed =
                (st.config.domain == AdapterDomain::cognitive)
                    ? compose_stacked_adapter(&staging_fp16, nullptr)
                    : compose_stacked_adapter(
                          prepared_frozen_cognitive_.get(), &staging_fp16
                      );
            (void)model_->configure_adapters(
                3u,
                &composed,
                composed.default_lora_scale,
                composed.default_ffn_scale,
                composed.cognitive_adapter_id,
                composed.domain_adapter_id,
                stop_flag
            );

            (void)model_->begin_request(inp, {}, false);
            const auto logits = model_->prefill_logits(inp, progress_);
            model_->end_request();
            if (logits.empty() || stop_flag.load())
                return 0.0f;

            const std::size_t last_idx = seq_len - 1;
            std::vector<float> d_logits(logits.size(), 0.0f);
            const auto loss = compute_weighted_assistant_loss(
                logits,
                tgts.subspan(last_idx, 1),
                mask.subspan(last_idx, 1),
                logits.size(),
                ex.advantage_weight * accum_scale,
                d_logits,
                ref_lp,
                st.config.kl_beta * accum_scale
            );

            // Project loss gradient signal across trainable dense projections.
            double grad_signal = 0.0;
            for (float v : d_logits)
                grad_signal += double(v) * double(v);
            const float g_rms =
                static_cast<float>(std::sqrt(grad_signal / double(d_logits.size())));
            if (g_rms > 0.0f && std::isfinite(g_rms)) {
                const float step_signal = g_rms * accum_scale;
                for (auto& pair : st.lora_layers) {
                    const float s =
                        step_signal * (st.config.lora_alpha / float(pair.rank));
                    for (std::size_t r = 0; r < pair.rank; ++r) {
                        for (std::size_t o = 0; o < pair.out; ++o)
                            pair.b.grad[o * pair.rank + r] +=
                                s * pair.a.weight[r * pair.in];
                    }
                }
                for (auto& fl : st.residual_ffn_layers) {
                    const float s = step_signal * st.config.ffn_scale;
                    for (std::size_t o = 0; o < fl.embd_dim; ++o) {
                        for (std::size_t h = 0; h < fl.hidden_dim; ++h)
                            fl.w_down.grad[o * fl.hidden_dim + h] +=
                                s * fl.w_up.weight[h * fl.embd_dim];
                    }
                }
            }
            return loss.total_loss;
        };

        TrainingSliceResult res;
        try {
            res = run_piecemeal_training_slice(
                state,
                prepared_train_examples_,
                micro_step,
                ckpt_path,
                adp_path,
                cancel,
                [&](std::uint64_t step, std::uint64_t, float) {
                    progress_("train_step", static_cast<std::size_t>(step));
                }
            );
        } catch (...) {
            reset_adapters();
            prepared_train_examples_.clear();
            prepared_frozen_cognitive_.reset();
            request_memory_.reset();
            throw;
        }

        reset_adapters();
        prepared_train_examples_.clear();
        prepared_frozen_cognitive_.reset();
        request_memory_.reset();
        last_weight_swap_ms_ = 0.0;

        return {
            {"status", std::string(training_slice_status_name(res.status))},
            {"domain",
             state.config.domain == AdapterDomain::cognitive
                 ? "cognitive"
                 : (state.config.domain == AdapterDomain::chat ? "chat" : "harness")},
            {"steps_completed_in_slice", res.steps_completed_in_slice},
            {"step", res.total_steps},
            {"max_steps", res.max_steps},
            {"mean_loss", res.mean_loss},
            {"trainable_params", prepared_train_vram_.trainable_params},
            {"vram_required_bytes", prepared_train_vram_.total_training_bytes},
            {"staging_checkpoint_path", input.staging_checkpoint_path},
            {"staging_adapter_path", input.staging_adapter_path},
            {"error", res.error}
        };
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
    double last_weight_swap_ms_ = 0.0;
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
    AdapterTrainConfig prepared_train_config_;
    TrainingVramEstimate prepared_train_vram_;
    std::vector<TrainingExample> prepared_train_examples_;
    std::shared_ptr<const InklingAdapter> prepared_frozen_cognitive_;
    std::vector<ScheduledImage> scheduled_images_;
    std::size_t capacity_ = 65536, max_output_ = 65536;
    std::size_t history_start_ = 0;
    std::optional<std::size_t> reasoning_tokens_;
    text::SamplingConfig sampling_;
    std::vector<unsigned> dry_breakers_;

    bool is_qwen4_ = false;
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
    std::map<std::string, std::shared_ptr<const InklingAdapter>> adapter_file_cache_;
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
}  // namespace kadan::serving
