#pragma once
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "kadan/image_upload.hpp"
#include "kadan/inference_trace.hpp"
#include "kadan/resources.hpp"
#include "kadan/text_decision.hpp"

namespace kadan::serving {
using Json = nlohmann::json;

struct RequestError : std::runtime_error {
    int status;

    explicit RequestError(const std::string& message, int code = 502)
        : std::runtime_error(message), status(code) {
    }
};
enum class Operation {
    generate,
    completion,
    load,
    unload,
    download,
    configure
};

struct ChatTool {
    std::string name;
    std::string description;
    Json parameters = Json::object();
    std::string type = "function";
};

struct ChatToolCall {
    std::string id;
    std::string name;
    Json arguments = Json::object();
};

struct ChatMessage {
    std::string role, text;
    std::vector<std::string> images = {};
    std::vector<std::vector<std::uint8_t>> decoded_images = {};
    std::vector<ChatToolCall> tool_calls = {};
    std::optional<std::string> tool_call_id = std::nullopt;
    std::optional<std::string> name = std::nullopt;
    std::optional<std::string> reasoning_content = std::nullopt;
    // Byte offset in text where each ordered content image occurred.
    std::vector<std::size_t> image_offsets = {};
};

struct ChatRequest {
    std::vector<ChatMessage> messages;
    std::vector<ChatTool> tools;
    std::optional<std::string> model, conversation_id, weight_variant;
    std::optional<std::string> task_class;
    std::optional<std::string> adapter_slot;
    std::optional<std::string> cognitive_adapter_id, cognitive_adapter_path;
    std::optional<std::string> domain_adapter_id, domain_adapter_path,
        domain_adapter_domain;
    bool web_search_mode = false;
    bool reuse_prefix = true;
    bool stream = false;
    bool include_reasoning = false;
    bool context_supplied = false;
    std::optional<std::size_t> context_limit;
    std::optional<std::size_t> max_output_tokens;
    std::optional<std::size_t> max_tokens;
    std::optional<std::size_t> reasoning_tokens;
    std::optional<std::string> reasoning_effort;
    std::optional<float> temperature;
    std::optional<float> top_p;
    std::optional<std::size_t> top_k;
    std::optional<float> min_p;
    std::optional<float> repetition_penalty;
    std::optional<float> presence_penalty;
    std::optional<float> dry_multiplier;
    std::optional<float> dry_base;
    std::optional<std::size_t> dry_allowed_length;
    std::optional<std::size_t> dry_penalty_last_n;
    std::optional<std::uint64_t> seed;
};

struct DecisionRequest {
    std::optional<std::string> model, weight_variant;
    std::optional<std::string> task_class;
    std::optional<std::string> adapter_slot;
    std::optional<std::string> cognitive_adapter_id, cognitive_adapter_path;
    std::optional<std::string> domain_adapter_id, domain_adapter_path,
        domain_adapter_domain;
    bool web_search_mode = false;
    std::string state;
    std::vector<text::DecisionQuestion> questions;
};

struct TrainAdapterExampleInput {
    std::vector<ChatMessage> messages;
    std::vector<unsigned> tokens;
    std::vector<std::uint8_t> assistant_mask;
    float advantage_weight = 1.0f;
};

struct TrainAdapterRequest {
    std::optional<std::string> model, weight_variant;
    std::string domain = "cognitive";   // "cognitive", "chat", "harness"
    std::string adapter_kind = "lora";  // "lora", "residual_ffn", "bundle"
    std::string adapter_id;
    std::uint16_t lora_rank = 16;
    float lora_alpha = 32.0f;
    std::uint16_t residual_ffn_dim = 0;
    float ffn_scale = 1.0f;
    float learning_rate = 2e-4f;
    float min_learning_rate = 2e-5f;
    float weight_decay = 0.01f;
    float max_grad_norm = 1.0f;
    float loop_grad_clip_norm = 0.5f;
    float loop_residual_scale = 0.5f;
    float kl_beta = 0.0f;
    std::size_t grad_accum_steps = 4;
    std::size_t max_steps = 100;
    std::size_t max_steps_this_slice = 25;
    std::size_t warmup_steps = 10;
    std::size_t max_seq_len = 2048;
    std::uint64_t seed = 42;
    bool resume = false;
    std::string staging_checkpoint_path;
    std::string staging_adapter_path;
    std::optional<std::string> frozen_cognitive_adapter_path;
    std::vector<TrainAdapterExampleInput> examples;
};

struct ImageRequest {
    std::string prompt, aspect = "1:1";
    std::optional<std::string> model;
    std::optional<std::uint64_t> seed;
    unsigned count = 4, steps = 4, width = 0, height = 0;
    std::optional<std::string> image, mask;
    std::vector<std::string> reference_images;
    std::optional<ImageUpload> source, edit_mask;
    std::vector<ImageUpload> reference_sources;
    float strength = .65f;
    bool reference = false;
    std::size_t source_width = 0, source_height = 0;
    std::optional<unsigned> batch_collection_target;
};

struct SpeechRequest {
    std::string script, model = "qwen-tts-1.7b-custom", language = "Auto";
    std::string speaker, instruction;
    std::filesystem::path tokenizer;
};

struct TranscriptionRequest {
    std::string audio;
    std::optional<std::string> model, language;
    std::filesystem::path tokenizer;
    std::vector<float> pcm;
};

struct DownloadRequest {
    std::string model;
    bool license_acknowledged = false;
};

struct ContextRequest {
    std::string model;
    std::optional<std::size_t> limit;
};

struct LlmSelectionRequest {
    std::string model;
};

using TaskInput = std::variant<
    ChatRequest,
    DecisionRequest,
    TrainAdapterRequest,
    ImageRequest,
    SpeechRequest,
    TranscriptionRequest,
    DownloadRequest,
    ContextRequest,
    LlmSelectionRequest>;

struct EngineConfiguration {
    std::filesystem::path checkpoint;
    std::size_t context_limit = 0;
    bool operator==(const EngineConfiguration&) const = default;
};

struct ContextLimits {
    std::optional<std::size_t> configured;
    std::size_t effective = 0, supported = 0;
};

enum class Priority : std::uint8_t {
    interactive = 0,
    background = 1
};

struct InferenceRequest {
    std::string id, model;
    TraceSink trace;
    Operation operation = Operation::generate;
    TaskInput input;
    Workload workload = Workload::llm;
    Priority priority = Priority::interactive;
    bool prepared = false;
    EngineConfiguration configuration;
    std::filesystem::path workspace;
    std::optional<ContextLimits> context;
};

InferenceRequest parse_request(const Json& envelope);
}  // namespace kadan::serving
