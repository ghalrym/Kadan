#pragma once
#include <algorithm>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kadan/inference_request.hpp"

namespace kadan::serving {
inline std::string trim_chat_text(std::string text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

inline std::string
inkling_effort_label(const std::optional<std::string>& reasoning_effort) {
    if (!reasoning_effort.has_value())
        return "0.9";
    const auto key = trim_chat_text(*reasoning_effort);
    if (key == "none")
        return "0";
    if (key == "minimal")
        return "0.1";
    if (key == "low")
        return "0.2";
    if (key == "medium")
        return "0.7";
    if (key == "high")
        return "0.9";
    if (key == "xhigh" || key == "max")
        return "0.99";
    throw std::invalid_argument("chat_reasoning_effort");
}

inline std::string inkling_role_token(std::string_view role) {
    if (role == "user")
        return "<|message_user|>";
    if (role == "assistant")
        return "<|message_model|>";
    if (role == "system")
        return "<|message_system|>";
    if (role == "tool")
        return "<|message_tool|>";
    throw std::invalid_argument("chat_role");
}

struct RenderedChat {
    std::string text;
    std::vector<std::pair<std::size_t, std::size_t>> literal_ranges;
    // Byte offset right after leading system messages + thinking-effort system
    // message when at least one leading system message precedes a non-system
    // message (0 otherwise). Always lands immediately after `<|end_message|>`.
    std::size_t static_prefix_bytes = 0;
    // Byte offset immediately before trailing ephemeral observation pairs
    // (such as `recalled_memories` injected after the latest user turn) when at
    // least one durable non-system message precedes them (0 otherwise). Saving
    // the conversation checkpoint here keeps Checkpoint B reusable on the next
    // turn after those ephemeral observations disappear.
    std::size_t durable_prefix_bytes = 0;

    void literal(std::string_view value) {
        if (value.empty())
            return;
        const auto start = text.size();
        text += value;
        literal_ranges.emplace_back(start, text.size());
    }
};

// Detects synthetic per-turn `recalled_memories` observation pairs emitted by
// Kadan after the triggering user message. Those pairs are not persisted into
// subsequent turns' conversation history, so conversation checkpoints belong
// immediately before them rather than at the very end of the prompt.
inline bool is_ephemeral_recall_pair(
    const ChatMessage& assistant_msg, const ChatMessage& tool_msg
) {
    if (assistant_msg.role != "assistant" || tool_msg.role != "tool")
        return false;
    if (!assistant_msg.text.empty() || !assistant_msg.images.empty())
        return false;
    if (assistant_msg.reasoning_content && !assistant_msg.reasoning_content->empty())
        return false;
    if (assistant_msg.tool_calls.size() != 1)
        return false;
    const auto& call = assistant_msg.tool_calls.front();
    if (call.name != "recalled_memories")
        return false;
    if (tool_msg.name && *tool_msg.name != "recalled_memories")
        return false;
    return call.id.empty() || !tool_msg.tool_call_id
           || *tool_msg.tool_call_id == call.id;
}

template <typename GetMessage>
std::size_t ephemeral_tail_index(std::size_t count, const GetMessage& at) {
    std::size_t tail = count;
    while (tail >= 2 && is_ephemeral_recall_pair(at(tail - 2), at(tail - 1))) {
        tail -= 2;
    }
    if (tail == count || tail == 0)
        return count;
    for (std::size_t i = 0; i < tail; ++i) {
        const auto& role = at(i).role;
        if (role != "system" && role != "developer")
            return tail;
    }
    return count;
}

inline void
inkling_tool_declare(RenderedChat& result, std::span<const ChatTool> tools) {
    if (tools.empty())
        return;
    Json specs = Json::array();
    for (const auto& tool : tools) {
        specs.push_back(
            Json{
                {"description", tool.description},
                {"name", tool.name},
                {"parameters",
                 tool.parameters.is_object() ? tool.parameters : Json::object()},
                {"type", tool.type.empty() ? std::string("function") : tool.type}
            }
        );
    }
    result.text += "<|message_system|>tool_declare<|content_xml|>";
    result.literal(specs.dump());
    result.text += "<|end_message|>";
}

// Renders messages in Inkling 2's exact checkpoint chat template.
// A prompt's leading messages render to its exact leading prefix (including
// tool_declare and the thinking-effort system message).
inline RenderedChat chat_messages(
    std::span<const ChatMessage> messages,
    std::size_t byte_limit,
    std::span<const ChatTool> tools = {},
    const std::optional<std::string>& reasoning_effort = std::nullopt,
    bool emit_trailing_effort = false
) {
    RenderedChat result;
    inkling_tool_declare(result, tools);
    const std::string effort_msg =
        "<|message_system|><|content_text|>Thinking effort level: "
        + inkling_effort_label(reasoning_effort) + "<|end_message|>";
    bool effort_emitted = false;
    const std::size_t durable_end_index =
        ephemeral_tail_index(messages.size(), [&](std::size_t i) -> const ChatMessage& {
            return messages[i];
        });

    for (std::size_t index = 0; index < messages.size(); ++index) {
        const auto& message = messages[index];
        std::string rtok = inkling_role_token(message.role);

        if (!effort_emitted && message.role != "system") {
            result.text += effort_msg;
            effort_emitted = true;
            if (index > 0)
                result.static_prefix_bytes = result.text.size();
        }
        if (index == durable_end_index) {
            result.durable_prefix_bytes = result.text.size();
        }

        std::string name;
        if (message.name) {
            name = *message.name;
        } else if (message.role == "tool" && message.tool_call_id) {
            for (const auto& previous : messages.first(index))
                for (const auto& call : previous.tool_calls)
                    if (call.id == *message.tool_call_id)
                        name = call.name;
        }

        auto open = [&](std::string_view channel) {
            result.text += rtok;
            result.literal(name);
            result.text += channel;
        };
        if (message.role == "assistant" && message.reasoning_content
            && !message.reasoning_content->empty()) {
            open("<|content_thinking|>");
            result.literal(*message.reasoning_content);
            result.text += "<|end_message|>";
        }
        auto emit_text = [&](std::string_view content) {
            open("<|content_text|>");
            result.literal(content);
            result.text += "<|end_message|>";
        };
        const auto text = std::string_view(message.text);
        std::size_t start = 0;
        for (std::size_t i = 0; i < message.images.size(); ++i) {
            if (message.role != "user" && message.role != "tool")
                throw std::invalid_argument("chat_image_role");
            const auto at = message.image_offsets.empty() ? text.size()
                                                          : message.image_offsets.at(i);
            if (at > text.size() || at < start)
                throw std::invalid_argument("chat_image_offset");
            if (at > start)
                emit_text(text.substr(start, at - start));
            open("<|content_image|>");
            result.text += "<|unused_200054|><|end_message|>";
            start = at;
        }
        if (start < text.size()
            || (message.images.empty() && message.tool_calls.empty()
                && (!message.reasoning_content || message.reasoning_content->empty())))
            emit_text(text.substr(start));

        if (message.role == "assistant" && !message.tool_calls.empty()) {
            for (const auto& tc : message.tool_calls) {
                if (tc.name.empty())
                    throw std::invalid_argument("chat_tool_call_name");
                if (message.name && !message.name->empty() && *message.name != tc.name)
                    throw std::invalid_argument("chat_assistant_name_mismatch");
                const Json args =
                    tc.arguments.is_object() ? tc.arguments : Json::object();
                result.text += "<|message_model|>";
                result.literal(tc.name);
                result.text += "<|content_invoke_tool_json|>";
                result.literal(
                    "{\"name\":" + Json(tc.name).dump() + ",\"args\":" + args.dump()
                    + "}"
                );
                result.text += "<|end_message|>";
            }
        }

        if (message.role == "assistant") {
            result.text += "<|content_model_end_sampling|>";
        }

        if (result.text.size() > byte_limit)
            throw std::invalid_argument("chat_prompt_bytes");
    }

    if (emit_trailing_effort && !effort_emitted) {
        result.text += effort_msg;
        if (result.text.size() > byte_limit)
            throw std::invalid_argument("chat_prompt_bytes");
    }
    return result;
}

// Full Inkling 2 prompt for generation.
inline RenderedChat chat_prompt(
    const std::vector<ChatMessage>& messages,
    std::size_t byte_limit,
    std::span<const ChatTool> tools = {},
    const std::optional<std::string>& reasoning_effort = std::nullopt
) {
    if (messages.empty() || messages.size() > byte_limit)
        throw std::invalid_argument("chat_messages");
    if (std::none_of(messages.begin(), messages.end(), [](const auto& message) {
            return message.role == "user" || message.role == "tool";
        }))
        throw std::invalid_argument("chat_user_required");
    return chat_messages(messages, byte_limit, tools, reasoning_effort, true);
}

// Only the checkpoint's tool channel can produce a call. Text and thinking are
// independent channels, even if their bytes spell a tool invocation.
class InklingStreamParser {
public:
    enum class Special {
        message_model,
        content_thinking,
        content_text,
        content_invoke_tool_json,
        end_message
    };

    bool in_thinking() const {
        return phase_ == Phase::thinking;
    }

    bool in_tool_json() const {
        return phase_ == Phase::tool_json;
    }

    void on_special(Special token) {
        if (phase_ == Phase::tool_json) {
            if (token != Special::end_message)
                throw std::invalid_argument("chat_incomplete_tool_call");
            close_tool();
        }
        switch (token) {
        case Special::message_model:
            phase_ = Phase::header;
            header_.clear();
            break;
        case Special::content_thinking:
            phase_ = Phase::thinking;
            break;
        case Special::content_text:
            phase_ = Phase::text;
            break;
        case Special::content_invoke_tool_json:
            phase_ = Phase::tool_json;
            break;
        case Special::end_message:
            phase_ = Phase::idle;
            header_.clear();
            break;
        }
    }

    struct Output {
        std::string text;
        std::string thinking;
    };

    Output on_chunk(std::string_view piece) {
        Output out;
        switch (phase_) {
        case Phase::text:
        case Phase::idle:
            out.text.assign(piece.begin(), piece.end());
            break;
        case Phase::tool_json:
            tool_buffer_ += piece;
            break;
        case Phase::header:
            header_ += piece;
            break;
        case Phase::thinking:
            out.thinking.assign(piece.begin(), piece.end());
            break;
        }
        return out;
    }

    std::string on_text(std::string_view piece) {
        return on_chunk(piece).text;
    }

    Json finish(const std::string& request_id, bool complete) {
        if (!complete)
            return Json::array();
        if (phase_ == Phase::tool_json)
            close_tool();
        for (std::size_t i = 0; i < calls_.size(); ++i)
            calls_[i]["id"] = "call_" + request_id + "_" + std::to_string(i);
        return std::move(calls_);
    }

private:
    void close_tool() {
        std::vector<std::set<std::string>> fields;
        auto unique = [&](int, Json::parse_event_t event, Json& value) {
            if (event == Json::parse_event_t::object_start)
                fields.emplace_back();
            else if (event == Json::parse_event_t::object_end)
                fields.pop_back();
            else if (
                event == Json::parse_event_t::key
                && !fields.back().insert(value.get<std::string>()).second
            )
                throw std::invalid_argument("chat_duplicate_tool_field");
            return true;
        };
        auto call = Json::parse(tool_buffer_, unique, false);
        if (!call.is_object() || !call.contains("name") || !call["name"].is_string()
            || (call.contains("args") == call.contains("arguments"))
            || call.size() != 2)
            throw std::invalid_argument("chat_invalid_tool_call");
        const auto name = call["name"].get<std::string>();
        const auto& args = call.at(call.contains("args") ? "args" : "arguments");
        if (name.empty() || name.size() > 120 || (!header_.empty() && header_ != name)
            || name.find_first_not_of(
                   "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_"
               ) != std::string::npos
            || !args.is_object())
            throw std::invalid_argument("chat_invalid_tool_call");
        calls_.push_back(
            {{"type", "function"},
             {"function", {{"name", name}, {"arguments", args.dump()}}}}
        );
        tool_buffer_.clear();
    }

    enum class Phase {
        idle,
        header,
        thinking,
        text,
        tool_json
    };
    Phase phase_ = Phase::idle;
    std::string header_, tool_buffer_;
    Json calls_ = Json::array();
};

// Normalizes caller reasoning_effort to Qwen 4's native four-level set
// (`off`, `low`, `high`, `xhigh`), clamping `none`->`off`, `minimal`->`low`,
// `medium`->`high`, and `max`->`xhigh`.
inline std::string
qwen4_effort_label(const std::optional<std::string>& reasoning_effort) {
    if (!reasoning_effort.has_value())
        return "high";
    const auto key = trim_chat_text(*reasoning_effort);
    if (key == "off" || key == "none")
        return "off";
    if (key == "low" || key == "minimal")
        return "low";
    if (key == "high" || key == "medium")
        return "high";
    if (key == "xhigh" || key == "max")
        return "xhigh";
    throw std::invalid_argument("chat_reasoning_effort");
}

inline void qwen4_render_tools(RenderedChat& result, std::span<const ChatTool> tools) {
    if (tools.empty())
        return;
    result.text +=
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user "
        "query.\n\nYou are provided with function signatures within <tools></tools> "
        "XML tags:\n<tools>\n";
    for (const auto& tool : tools) {
        const Json spec = {
            {"type", tool.type.empty() ? std::string("function") : tool.type},
            {"function",
             {{"name", tool.name},
              {"description", tool.description},
              {"parameters",
               tool.parameters.is_object() ? tool.parameters : Json::object()}}}
        };
        result.literal(spec.dump());
        result.text += '\n';
    }
    result.text +=
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
}

inline void
qwen4_render_tool_calls(RenderedChat& result, std::span<const ChatToolCall> calls) {
    for (const auto& tc : calls) {
        if (tc.name.empty())
            throw std::invalid_argument("chat_tool_call_name");
        result.text += "<tool_call>\n<function=";
        result.literal(tc.name);
        result.text += ">\n";
        if (tc.arguments.is_object()) {
            for (const auto& [arg_name, arg_value] : tc.arguments.items()) {
                result.text += "<parameter=";
                result.literal(arg_name);
                result.text += ">\n";
                if (arg_value.is_string())
                    result.literal(arg_value.get<std::string>());
                else
                    result.literal(arg_value.dump());
                result.text += "\n</parameter>\n";
            }
        } else if (!tc.arguments.is_null()) {
            throw std::invalid_argument("chat_tool_call_arguments");
        }
        result.text += "</function>\n</tool_call>";
    }
}

// Renders messages in Qwen 4's exact checkpoint chat template
// (`Qwen4-35B-A3B.jinja`). Text-only consecutive tool-result runs are reordered
// to match the preceding assistant message's `tool_calls[].id` order whenever
// every tool_call_id resolves; media runs preserve input order.
inline RenderedChat qwen4_chat_messages(
    std::span<const ChatMessage> messages,
    std::size_t byte_limit,
    std::span<const ChatTool> tools = {},
    const std::optional<std::string>& reasoning_effort = std::nullopt,
    bool add_generation_prompt = false,
    bool preserve_thinking = true
) {
    const std::string effort = qwen4_effort_label(reasoning_effort);
    RenderedChat result;
    result.text += "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    qwen4_render_tools(result, tools);
    result.text += "<|im_end|>\n";

    // Reorder text-only tool-result runs by preceding assistant tool_call_id.
    std::vector<const ChatMessage*> ordered;
    ordered.reserve(messages.size());
    std::vector<std::string> call_ids;

    struct PendingTool {
        std::size_t pos;
        const ChatMessage* msg;
    };

    std::vector<PendingTool> pending;
    bool unresolved = false;
    auto flush_pending = [&] {
        if (!pending.empty()) {
            if (!unresolved) {
                std::stable_sort(
                    pending.begin(),
                    pending.end(),
                    [](const PendingTool& a, const PendingTool& b) {
                        return a.pos < b.pos;
                    }
                );
            }
            for (const auto& item : pending)
                ordered.push_back(item.msg);
            pending.clear();
        }
        unresolved = false;
    };
    for (const auto& msg : messages) {
        if (msg.role != "tool") {
            flush_pending();
            if (msg.role == "assistant") {
                call_ids.clear();
                for (const auto& tc : msg.tool_calls)
                    if (!tc.id.empty())
                        call_ids.push_back(tc.id);
            }
            ordered.push_back(&msg);
        } else {
            if (!msg.images.empty())
                unresolved = true;
            std::optional<std::size_t> pos;
            if (msg.tool_call_id && !msg.tool_call_id->empty()) {
                for (std::size_t ci = 0; ci < call_ids.size(); ++ci) {
                    if (call_ids[ci] == *msg.tool_call_id) {
                        pos = ci;
                        break;
                    }
                }
            }
            if (!pos)
                unresolved = true;
            pending.push_back({pos.value_or(pending.size()), &msg});
        }
    }
    flush_pending();

    std::ptrdiff_t last_user = -1;
    if (!preserve_thinking) {
        for (std::size_t i = 0; i < ordered.size(); ++i)
            if (ordered[i]->role == "user")
                last_user = std::ptrdiff_t(i);
    }

    auto emit_content = [&](const ChatMessage& msg) {
        const std::string_view text(msg.text);
        std::size_t start = 0;
        for (std::size_t i = 0; i < msg.images.size(); ++i) {
            if (msg.role != "user" && msg.role != "tool")
                throw std::invalid_argument("chat_image_role");
            const auto at =
                msg.image_offsets.empty() ? text.size() : msg.image_offsets.at(i);
            if (at > text.size() || at < start)
                throw std::invalid_argument("chat_image_offset");
            if (at > start)
                result.literal(text.substr(start, at - start));
            result.text += "<|vision_start|><|image_pad|><|vision_end|>";
            start = at;
        }
        if (start < text.size())
            result.literal(text.substr(start));
    };

    bool saw_non_system = false;
    const std::size_t durable_end_index =
        ephemeral_tail_index(ordered.size(), [&](std::size_t i) -> const ChatMessage& {
            return *ordered[i];
        });
    for (std::size_t i = 0; i < ordered.size(); ++i) {
        const auto& msg = *ordered[i];
        const std::string_view role = msg.role == "developer"
                                          ? std::string_view("system")
                                          : std::string_view(msg.role);
        if (!saw_non_system && role != "system") {
            saw_non_system = true;
            result.static_prefix_bytes = result.text.size();
        }
        if (i == durable_end_index) {
            result.durable_prefix_bytes = result.text.size();
        }
        if (role == "system" || role == "user") {
            result.text += "<|im_start|>";
            result.text += role;
            result.text += '\n';
            emit_content(msg);
            result.text += "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning;
            if ((preserve_thinking || std::ptrdiff_t(i) >= last_user)
                && msg.reasoning_content && !msg.reasoning_content->empty()) {
                reasoning = trim_chat_text(*msg.reasoning_content);
            }
            const std::string content = trim_chat_text(msg.text);
            result.text += "<|im_start|>assistant\n<think>";
            result.literal(reasoning);
            result.text += "</think>";
            result.literal(content);
            if (!msg.tool_calls.empty())
                qwen4_render_tool_calls(result, msg.tool_calls);
            result.text += "<|im_end|>\n";
        } else if (role == "tool") {
            result.text += "<|im_start|>tool\n";
            emit_content(msg);
            result.text += "\n<|im_end|>\n";
        } else {
            throw std::invalid_argument("chat_role");
        }
        if (result.text.size() > byte_limit)
            throw std::invalid_argument("chat_prompt_bytes");
    }

    if (add_generation_prompt) {
        result.text += "<|im_start|>assistant\n<think>";
        if (effort == "off")
            result.text += "</think>";
        if (result.text.size() > byte_limit)
            throw std::invalid_argument("chat_prompt_bytes");
    }
    return result;
}

inline RenderedChat qwen4_chat_prompt(
    const std::vector<ChatMessage>& messages,
    std::size_t byte_limit,
    std::span<const ChatTool> tools = {},
    const std::optional<std::string>& reasoning_effort = std::nullopt
) {
    if (messages.empty() || messages.size() > byte_limit)
        throw std::invalid_argument("chat_messages");
    if (std::none_of(messages.begin(), messages.end(), [](const auto& message) {
            return message.role == "user" || message.role == "tool";
        }))
        throw std::invalid_argument("chat_user_required");
    return qwen4_chat_messages(messages, byte_limit, tools, reasoning_effort, true);
}

// Streaming parser for Qwen 4's native `<think>...</think>` reasoning channel
// and
// `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`
// structured tool invocations.
class Qwen4StreamParser {
public:
    enum class Special {
        think_start,
        think_end,
        tool_call_start,
        tool_call_end
    };

    explicit Qwen4StreamParser(bool starts_in_thinking = true)
        : phase_(starts_in_thinking ? Phase::thinking : Phase::text) {
    }

    bool in_thinking() const {
        return phase_ == Phase::thinking;
    }

    bool in_tool_call() const {
        return phase_ == Phase::tool_call;
    }

    void lock_out_thinking() noexcept {
        block_thinking_reopen_ = true;
    }

    void on_special(Special token) {
        if (phase_ == Phase::tool_call) {
            if (token != Special::tool_call_end)
                throw std::invalid_argument("chat_incomplete_tool_call");
            close_tool();
            phase_ = Phase::text;
            return;
        }
        if (phase_ == Phase::thinking) {
            if (token == Special::think_end)
                phase_ = Phase::text;
            return;
        }
        switch (token) {
        case Special::think_start:
            if (!block_thinking_reopen_)
                phase_ = Phase::thinking;
            break;
        case Special::think_end:
            phase_ = Phase::text;
            break;
        case Special::tool_call_start:
            phase_ = Phase::tool_call;
            tool_buffer_.clear();
            break;
        case Special::tool_call_end:
            throw std::invalid_argument("chat_invalid_tool_call");
        }
    }

    struct Output {
        std::string text;
        std::string thinking;
    };

    Output on_chunk(std::string_view piece) {
        Output out;
        switch (phase_) {
        case Phase::thinking:
            out.thinking.assign(piece.begin(), piece.end());
            break;
        case Phase::text:
            out.text.assign(piece.begin(), piece.end());
            break;
        case Phase::tool_call:
            tool_buffer_ += piece;
            break;
        }
        return out;
    }

    Json finish(const std::string& request_id, bool complete) {
        if (!complete)
            return Json::array();
        if (phase_ == Phase::tool_call)
            throw std::invalid_argument("chat_incomplete_tool_call");
        for (std::size_t i = 0; i < calls_.size(); ++i)
            calls_[i]["id"] = "call_" + request_id + "_" + std::to_string(i);
        return std::move(calls_);
    }

private:
    static std::string strip_optional_quotes(std::string value) {
        value = trim_chat_text(std::move(value));
        if (value.size() >= 2
            && ((value.front() == '"' && value.back() == '"')
                || (value.front() == '\'' && value.back() == '\''))) {
            value = trim_chat_text(value.substr(1, value.size() - 2));
        }
        return value;
    }

    static bool valid_tool_name(std::string_view name) {
        return !name.empty() && name.size() <= 120
               && name.find_first_not_of(
                      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_."
                      "-"
                  ) == std::string_view::npos;
    }

    static Json parse_unique_json(std::string_view raw) {
        std::vector<std::set<std::string>> fields;
        auto unique = [&](int, Json::parse_event_t event, Json& value) {
            if (event == Json::parse_event_t::object_start)
                fields.emplace_back();
            else if (event == Json::parse_event_t::object_end)
                fields.pop_back();
            else if (
                event == Json::parse_event_t::key
                && !fields.back().insert(value.get<std::string>()).second
            )
                throw std::invalid_argument("chat_duplicate_tool_field");
            return true;
        };
        return Json::parse(raw.begin(), raw.end(), unique, false);
    }

    static Json parse_param_value(std::string_view raw) {
        if (raw.empty())
            return Json(std::string{});
        const auto trimmed = trim_chat_text(std::string(raw));
        if (!trimmed.empty()
            && (trimmed.front() == '{' || trimmed.front() == '[' || trimmed == "true"
                || trimmed == "false" || trimmed == "null"
                || (trimmed.front() == '-'
                    || (trimmed.front() >= '0' && trimmed.front() <= '9')))) {
            auto parsed = Json::parse(trimmed, nullptr, false);
            if (!parsed.is_discarded())
                return parsed;
        }
        return Json(std::string(raw));
    }

    void close_tool() {
        const std::string_view body(tool_buffer_);
        const std::string_view fn_prefix = "<function=";
        const std::size_t fn_pos = body.find(fn_prefix);
        if (fn_pos == std::string_view::npos) {
            // Fallback for Qwen JSON tool-call envelope:
            // {"name": "...", "arguments": {...}} or {"name": "...", "args": {...}}.
            const std::string trimmed = trim_chat_text(tool_buffer_);
            if (trimmed.empty() || trimmed.front() != '{')
                throw std::invalid_argument("chat_invalid_tool_call");
            const Json call = parse_unique_json(trimmed);
            if (!call.is_object() || !call.contains("name") || !call["name"].is_string()
                || (call.contains("args") == call.contains("arguments"))
                || call.size() != 2) {
                throw std::invalid_argument("chat_invalid_tool_call");
            }
            const std::string name = trim_chat_text(call["name"].get<std::string>());
            const Json& args = call.at(call.contains("args") ? "args" : "arguments");
            if (!valid_tool_name(name) || !args.is_object())
                throw std::invalid_argument("chat_invalid_tool_call");
            calls_.push_back(
                {{"type", "function"},
                 {"function", {{"name", name}, {"arguments", args.dump()}}}}
            );
            tool_buffer_.clear();
            return;
        }
        const std::size_t name_start = fn_pos + fn_prefix.size();
        const std::size_t name_end = body.find('>', name_start);
        if (name_end == std::string_view::npos)
            throw std::invalid_argument("chat_invalid_tool_call");
        const std::string name = strip_optional_quotes(
            std::string(body.substr(name_start, name_end - name_start))
        );
        if (!valid_tool_name(name))
            throw std::invalid_argument("chat_invalid_tool_call");
        const std::size_t fn_close = body.rfind("</function>");
        if (fn_close == std::string_view::npos || fn_close < name_end + 1)
            throw std::invalid_argument("chat_invalid_tool_call");

        Json args = Json::object();
        const std::string_view params_body =
            body.substr(name_end + 1, fn_close - (name_end + 1));
        const std::string_view p_prefix = "<parameter=";
        const std::string_view p_close = "</parameter>";
        if (params_body.find(p_prefix) == std::string_view::npos) {
            const std::string trimmed = trim_chat_text(std::string(params_body));
            if (!trimmed.empty()) {
                if (trimmed.front() != '{')
                    throw std::invalid_argument("chat_invalid_tool_call");
                const Json parsed = parse_unique_json(trimmed);
                if (!parsed.is_object())
                    throw std::invalid_argument("chat_invalid_tool_call");
                args = parsed;
            }
        } else {
            std::set<std::string> seen_keys;
            std::size_t cursor = name_end + 1;
            while (cursor < fn_close) {
                const std::size_t p_pos = body.find(p_prefix, cursor);
                if (p_pos == std::string_view::npos || p_pos >= fn_close)
                    break;
                const std::size_t k_start = p_pos + p_prefix.size();
                const std::size_t k_end = body.find('>', k_start);
                if (k_end == std::string_view::npos || k_end >= fn_close)
                    throw std::invalid_argument("chat_invalid_tool_call");
                const std::string key = strip_optional_quotes(
                    std::string(body.substr(k_start, k_end - k_start))
                );
                if (key.empty() || !seen_keys.insert(key).second)
                    throw std::invalid_argument("chat_duplicate_tool_field");
                const std::size_t v_close = body.find(p_close, k_end + 1);
                if (v_close == std::string_view::npos || v_close > fn_close)
                    throw std::invalid_argument("chat_invalid_tool_call");
                std::string_view val = body.substr(k_end + 1, v_close - (k_end + 1));
                if (!val.empty() && val.front() == '\n')
                    val.remove_prefix(1);
                if (!val.empty() && val.back() == '\n')
                    val.remove_suffix(1);
                args[key] = parse_param_value(val);
                cursor = v_close + p_close.size();
            }
        }
        calls_.push_back(
            {{"type", "function"},
             {"function", {{"name", name}, {"arguments", args.dump()}}}}
        );
        tool_buffer_.clear();
    }

    enum class Phase {
        thinking,
        text,
        tool_call
    };
    Phase phase_ = Phase::thinking;
    bool block_thinking_reopen_ = false;
    std::string tool_buffer_;
    Json calls_ = Json::array();
};
}  // namespace kadan::serving
