#include <limits>

#include "kadan/gguf_checkpoint.hpp"
#include "kadan/gguf_text.hpp"
#include "kadan/preparation.hpp"
#include "kadan/worker_compute.hpp"

namespace kadan::serving {
namespace {
constexpr Bytes gib = 1024ULL * 1024 * 1024;
// Media engines admit a device only with this much headroom (media_plan).
constexpr Bytes device_headroom = kMediaDeviceHeadroom;
// ChatEngine keeps this much host memory free beside its plan.
constexpr Bytes text_host_headroom = text::kChatMinHostHeadroomBytes;

std::string default_model(Workload workload, const ModelStore& store) {
    switch (workload) {
    case Workload::llm:
        return store.selected_llm_id();
    case Workload::decision:
        return "qwen3.5-2b-q4-k-m";
    case Workload::speech:
        return "qwen3-asr-1.7b";
    case Workload::image:
        return "flux.2-klein-4b";
    case Workload::tts:
        return "qwen-tts-1.7b-custom";
    }
    throw std::invalid_argument("workload");
}

// Device amounts are for the whole workload on one GPU. Each further GPU it
// spreads across needs another `device_floor` of its own (its compute context
// and admission headroom); the rest divides between them.
Json footprint(
    const std::string& model,
    Bytes host_min,
    Bytes host_pref,
    Bytes device_min,
    Bytes device_pref,
    Bytes device_floor
) {
    return {
        {"model", model},
        {"minimum", {host_min, device_min}},
        {"preferred", {host_pref, device_pref}},
        {"device_floor", device_floor}
    };
}
}  // namespace

Json worker_requirement(
    Workload workload,
    const std::optional<std::string>& requested,
    const ModelStore& store,
    const std::optional<Json>& requested_context
) {
    const auto model = requested ? *requested : default_model(workload, store);
    if (workload == Workload::speech) {
        preparation_check(
            model == "qwen3-asr-1.7b", "Hikari uses Qwen3-ASR 1.7B.", 422
        );
    }
    const auto& entry = store.entry(model);
    const Bytes weights = entry.estimated_bytes;
    // Minimums mirror each engine's own admission floor, so a granted budget
    // never leaves an engine waiting on memory it was promised. Preferred
    // amounts let an engine keep its whole checkpoint resident.
    switch (workload) {
    case Workload::speech: {
        // DeviceWeights retains BF16 projections; runtime_weight_bytes may override.
        const auto runtime = entry.runtime_weight_bytes.value_or(weights);
        preparation_check(
            runtime <= std::numeric_limits<Bytes>::max() - device_headroom
                && weights <= std::numeric_limits<Bytes>::max() - gib,
            "Speech weight inventory overflows its memory requirement"
        );
        return footprint(
            model,
            gib,
            weights + gib,
            device_headroom,
            runtime + device_headroom,
            device_headroom
        );
    }
    case Workload::tts:
        return footprint(
            model,
            2 * gib,
            weights + 2 * gib,
            device_headroom,
            weights + device_headroom,
            device_headroom
        );
    case Workload::image:
        // The host weight cache uses at most half the RAM left after request
        // and staging envelopes (image_weight_cache_bytes), so preferring
        // 2 * weights + floor lets machines with ample RAM cache the entire
        // checkpoint without raising the 4 GiB admission floor.
        static_assert(
            (std::numeric_limits<Bytes>::max() - image_host_floor) / 2
            <= std::numeric_limits<Bytes>::max() - device_headroom
        );
        preparation_check(
            weights <= (std::numeric_limits<Bytes>::max() - image_host_floor) / 2,
            "Image weight inventory overflows its memory requirement"
        );
        return footprint(
            model,
            image_host_floor,
            2 * weights + image_host_floor,
            device_headroom,
            weights + device_headroom,
            device_headroom
        );
    case Workload::decision: {
        // Pure-CPU Qwen3.5-2B single-pass decisions: zero GPU VRAM required.
        // ChatEngine::load(cpu_only_=true) reserves layout.host + layout.packed
        // plus Tokenizer::load()'s 768 MiB transient admission peak.
        constexpr Bytes decision_host_headroom = 768ULL * 1024 * 1024;
        if (!store.complete(entry)) {
            const Bytes host_min = weights + 2 * gib;
            const Bytes host_pref = weights + 2 * gib + 256ULL * 1024 * 1024;
            return footprint(model, host_min, host_pref, 0, 0, 0);
        }
        constexpr std::size_t kCpuDecisionContextLimit = 16384;
        const auto root = store.root() / (model + "-" + entry.revision);
        const auto config = read_document(root / "config.json");
        const auto supported = config.value("text_config", config)
                                   .at("max_position_embeddings")
                                   .get<std::size_t>();
        const auto context = std::min(kCpuDecisionContextLimit, supported);
        const std::atomic_bool cancel = false;
        const auto layout = text::plan(root.string().c_str(), context, &cancel);
        const Bytes host_min = layout.host + layout.packed + decision_host_headroom;
        const Bytes host_pref = host_min + 256ULL * 1024 * 1024;
        return footprint(model, host_min, host_pref, 0, 0, 0);
    }
    case Workload::llm:
        break;
    }
    if (!store.complete(entry))
        // Before the download only the catalog size is known.
        return footprint(
            model,
            text_host_headroom,
            weights + text_host_headroom,
            device_headroom,
            weights + device_headroom,
            device_headroom
        );
    // The MoE engine pins non-expert weights and its context state in VRAM and
    // caches routed experts in whatever budget remains, so it runs on far less
    // than its full size and prefers all of it. Routed experts are the rank-3
    // tensors with more than one expert. Device context state mirrors the host
    // state that layout.host already counts.
    const auto root = store.root() / (model + "-" + entry.revision);
    // The same context chat admission uses: the saved limit, else the
    // checkpoint's supported one.
    const auto config = read_document(root / "config.json");
    // A queued load's explicit context wins, as in chat preparation.
    const auto saved = requested_context ? *requested_context : store.context(model);
    const auto supported = config.value("text_config", config)
                               .at("max_position_embeddings")
                               .get<std::size_t>();
    const auto context = saved.is_null()
                             ? std::min(store.default_llm_context(), supported)
                             : saved.get<std::size_t>();
    const std::atomic_bool cancel = false;
    const auto layout = text::plan(root.string().c_str(), context, &cancel);
    const checkpoint::GgufCheckpoint gguf(root.string(), cancel);
    Bytes experts = 0;
    Bytes cpu_only_tables = 0;
    for (std::size_t i = 0; i < gguf.tensor_count(); ++i) {
        const auto& tensor = gguf.tensor_at(i);
        if (tensor.rank == 3 && tensor.shape[2] > 1)
            experts += tensor.bytes;
        else if (
            tensor.name == "token_embd.weight"
            || tensor.name == "per_layer_token_embd.weight"
        )
            cpu_only_tables += tensor.bytes;
    }
    Bytes vision_bytes = 0;
    Bytes mtp_bytes = 0;
    for (const auto& item : fs::directory_iterator(root)) {
        const auto name = item.path().filename().string();
        if (item.is_symlink() || !item.is_regular_file())
            continue;
        if (name.starts_with("mmproj-") && name.ends_with(".gguf"))
            vision_bytes += item.file_size();
        else if (name == "mtp.safetensors")
            mtp_bytes += item.file_size();
    }
    const Bytes off_gpu = experts + cpu_only_tables;
#ifdef KADAN_UNIFIED_MEMORY
    // Unified-memory Metal hosts share one physical pool, and Qwen 4's mmproj
    // falls back to host CPU when GPU memory is tight; host_min already counts
    // vision_bytes so do not charge it twice in device_min.
    const Bytes pinned = layout.packed > off_gpu ? layout.packed - off_gpu : 0;
#else
    const Bytes pinned =
        (layout.packed > off_gpu ? layout.packed - off_gpu : 0) + vision_bytes;
#endif
    const Bytes device_state = layout.device_state ? layout.device_state : layout.host;
    auto sat_add = [](Bytes a, Bytes b) {
        return a > std::numeric_limits<Bytes>::max() - b
                   ? std::numeric_limits<Bytes>::max()
                   : a + b;
    };
    auto sat_mul = [](Bytes a, std::size_t factor) {
        return factor > 0 && a > std::numeric_limits<Bytes>::max() / factor
                   ? std::numeric_limits<Bytes>::max()
                   : a * factor;
    };
    const Bytes extra_pool_pref =
        sat_mul(layout.checkpoint_pool, text::kMaxCheckpointPoolSlots - 1);
    const Bytes swap_cache_pref = sat_mul(layout.variant_delta, 2);
    const Bytes host_pref = sat_add(
        sat_add(
            sat_add(layout.host, layout.packed),
            sat_add(vision_bytes, text_host_headroom)
        ),
        sat_add(extra_pool_pref, swap_cache_pref)
    );
    // Optional MTP drafter (`mtp.safetensors`) adds to preferred VRAM only so
    // constrained GPUs still admit cleanly and automatically disable MTP.
    const Bytes device_pref = sat_add(
        sat_add(layout.packed, vision_bytes),
        sat_add(sat_add(device_state, mtp_bytes), device_headroom)
    );
    return footprint(
        model,
        layout.host + vision_bytes + text_host_headroom,
        host_pref,
        pinned + device_state + device_headroom,
        device_pref,
        device_headroom
    );
}
}  // namespace kadan::serving
