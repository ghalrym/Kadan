// Control-only load completion on an unloaded engine; no load, prepare or inference.
#include <cassert>
#include <iostream>
#include <stdexcept>

#include "kadan/inference_engines.hpp"
#include "kadan/preparation.hpp"

using namespace kadan::serving;

int main() {
    auto engine = chat_engine(
        nullptr,
        [](const char*, std::size_t) {
            throw std::runtime_error("Unexpected progress");
        },
        [](const std::string&) { throw std::runtime_error("Unexpected content"); }
    );
    const std::atomic_bool running{false};
    for (const auto& override :
         std::vector<std::optional<Json>>{std::nullopt, Json(8192), Json(nullptr)}) {
        Json body = {{"feature", "llm"}, {"model_id", "chat"}};
        if (override)
            body["context_limit"] = *override;
        auto request = parse_request(
            {{"id", std::string(32, 'a')},
             {"command", "submit"},
             {"operation", "load"},
             {"input", body}}
        );
        request.model = "chat";
        assert(engine->execute(request, running) == Json::object());
    }
    std::cout << "Chat load-completion units passed; no model loaded or executed.\n";
}
