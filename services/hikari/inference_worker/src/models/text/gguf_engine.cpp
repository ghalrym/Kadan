#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <type_traits>
#include <variant>

#include "../../weights/metadata_json.hpp"
#include "gguf_model.hpp"
#include "inkling2_vision.hpp"
#include "kadan/gguf_text.hpp"
#include "kadan/inkling_adapter.hpp"
#include "kadan/inkling_variant.hpp"
#include "kadan/text_prefix.hpp"
#include "qwen4_vision.hpp"

namespace kadan::text {
namespace {
// Checkpoint metadata, cached parameters and bounded chunk activations.
// Prefill reads nearly every routed expert once per chunk, so long chunks
// spread that pass over more tokens, as llama.cpp's 512-token micro-batches do.
constexpr std::size_t fixed_bytes = 1024ULL << 20, chunk_rows = 1024;

struct Architecture {
    void (*bind)(GgufWeights&);
    std::size_t (*state)(std::size_t);
    std::size_t (*device_state)(std::size_t);
    std::unique_ptr<Model> (*model)(
        const GgufWeights&, DenseCompute&, std::size_t, std::uint32_t
    );
};

Architecture lookup_architecture(const std::string& name) {
    if (name == "inkling2_loop")
        return {
            bind_inkling2_loop,
            inkling2_loop_state_bytes,
            [](std::size_t context) {
                return inkling2_loop_device_state_bytes(context, true);
            },
            inkling2_loop_model
        };
    if (name == "qwen4exp")
        return {
            bind_qwen4exp,
            qwen4exp_state_bytes,
            [](std::size_t context) {
                return qwen4exp_device_state_bytes(context, true);
            },
            qwen4exp_model
        };
    throw std::runtime_error("gguf_text_architecture");
}

std::unique_ptr<GgufWeights> load(const char* root, const std::atomic_bool* cancel) {
    auto weights = std::make_unique<GgufWeights>(root, cancel);
    lookup_architecture(weights->gguf().string("general.architecture")).bind(*weights);
    return weights;
}

// One full-context live state plus its token buffer (the base unit of the host
// CheckpointPool budget).
std::size_t checkpoint_slot_bytes(const std::string& name, std::size_t context) {
    need(
        context && context <= serving::max_resident_capacity, "gguf_text_context_bound"
    );
    return lookup_architecture(name).state(context) + context * sizeof(unsigned);
}

// Total packed bytes of Inkling variant-differing tensors (attn_output and
// ffn_down_exps on the modified physical layers) used to size pinned host
// hot-swap headroom.
std::size_t variant_delta_bytes(const GgufWeights& weights) {
    const auto& gguf = weights.gguf();
    if (gguf.string("general.architecture") != "inkling2_loop")
        return 0;
    std::size_t total = 0;
    for (std::size_t i = 0; i < gguf.tensor_count(); ++i) {
        const auto& tensor = gguf.tensor_at(i);
        if (is_inkling_variant_tensor(tensor.name))
            total += tensor.bytes;
    }
    return total;
}
}  // namespace

std::string validate_metadata(const checkpoint::GgufMetadata& m) {
    const auto name = m.string("general.architecture");
    if (name == "inkling2_loop") {
        validate_inkling2_loop(m);
        return "inkling2_loop";
    }
    if (name == "qwen4exp") {
        validate_qwen4exp(m);
        return "qwen4exp";
    }
    throw std::runtime_error("gguf_text_architecture");
}

void validate_config(
    const char* root, std::shared_ptr<checkpoint::MemoryBudget> budget
) {
    const auto config = checkpoint::json::read(root, "config.json", 65536, budget);
    const auto type = std::string(config.at("model_type").string());
    const auto maximum = config.at("max_position_embeddings").integer();
    need(
        config.at("kadan_checkpoint_format").string() == "gguf"
            && (type == "inkling2_loop" || type == "qwen4exp") && maximum == 1048576,
        "gguf_text_config"
    );
}

Plan plan(const char* root, std::size_t context, const std::atomic_bool* cancel) {
    const auto weights = load(root, cancel);
    const auto name = weights->gguf().string("general.architecture");
    const std::size_t one_slot = checkpoint_slot_bytes(name, context);
    return {
        context,
        fixed_bytes + 2 * one_slot,
        weights->packed_bytes(),
        weights->gguf().tensor_count(),
        weights->execution_bytes(),
        0,
        lookup_architecture(name).device_state(context),
        one_slot,
        variant_delta_bytes(*weights)
    };
}

struct Engine::Impl {
    std::string root_dir;
    std::string arch_name;
    std::string active_variant;
    std::string active_cognitive_adapter_id;
    std::string active_domain_adapter_id;
    std::string active_cache_tag;
    Plan p;
    WorkerCompute execution;
    Handle memory = 0;
    std::unique_ptr<GgufWeights> weights;
    std::unique_ptr<Model> model;
    std::unique_ptr<InklingVision> vision;
    std::unique_ptr<Qwen4Vision> qwen4_vision;
    const std::atomic_bool* cancel = nullptr;
    Prefix prefix;
    CheckpointPool pool;
    std::vector<ImageTag> live_images, pending_images;
    std::vector<unsigned> static_tokens;
    bool async_pending = false;
    unsigned async_token = 0;
    Footprint retained_state;
    std::size_t tokens = 0, boundary = 0, static_boundary = 0;
    double cache_restore_ms = 0.0;
    double last_weight_swap_ms = 0.0;
    bool active = false, poisoned = false, save_static = false;

    void save_pool_entry(
        std::string_view conversation,
        bool is_static,
        std::span<const unsigned> entry_tokens,
        std::span<const ImageTag> entry_images,
        bool save_gpu_boundary = false,
        std::string_view entry_cache_tag = {}
    ) {
        if (!tokens || entry_tokens.size() != tokens || !pool.budget_bytes())
            return;
        const std::string_view cache_tag = entry_cache_tag.empty()
                                               ? std::string_view(active_cache_tag)
                                               : entry_cache_tag;
        if (save_gpu_boundary)
            model->save_gpu_boundary(
                is_static ? 0u : 1u, tokens, hash_adapter_cache_tag(cache_tag)
            );
        auto compacted = model->snapshot_state(tokens, p.context);
        pool.save(
            conversation,
            is_static,
            entry_tokens,
            entry_images,
            std::move(compacted),
            cache_tag
        );
    }

    void restore_pool_entry(const CheckpointPool::Entry& entry) {
        const auto started = std::chrono::steady_clock::now();
        if (!model->restore_compact_state_direct(entry.state, entry.tokens.size())) {
            auto state = model->take_state();
            try {
                restore_compact_state(
                    entry.state, state, entry.tokens.size(), p.context
                );
            } catch (...) {
                model->restore_state(std::move(state));
                throw;
            }
            model->restore_state(std::move(state));
        }
        tokens = entry.tokens.size();
        live_images = entry.images;
        prefix.resume(
            entry.tokens, entry.is_static ? "static_prefix_hit" : "checkpoint_hit"
        );
        cache_restore_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - started
        )
                               .count();
    }

    Impl(
        const char* root,
        Plan selected,
        const ComputePlan& compute_plan,
        std::shared_ptr<Resources> owner,
        const std::atomic_bool* cancel_flag,
        std::string initial_variant
    )
        : root_dir(root ? root : ""), active_variant(std::move(initial_variant)),
          active_cache_tag(format_adapter_cache_tag(active_variant)), p(selected),
          execution(compute_plan, Workload::llm, std::move(owner)),
          cancel(cancel_flag) {
        need(bool(execution.compute), "gguf_text_cuda_required");
        memory = execution.resources->reserve(
            Workload::llm, host_footprint(*execution.resources, p.host + p.cache)
        );
        try {
            prefix = Prefix(p.context);
            weights = load(root, cancel);
            const auto name = weights->gguf().string("general.architecture");
            arch_name = name;
            const std::size_t one_slot = checkpoint_slot_bytes(name, p.context);
            const std::size_t pool_budget =
                p.checkpoint_pool ? p.checkpoint_pool : one_slot;
            need(
                pool_budget >= one_slot
                    && pool_budget <= std::numeric_limits<std::size_t>::max()
                                          - fixed_bytes - one_slot
                    && weights->packed_bytes() == p.packed
                    && weights->gguf().tensor_count() == p.tensors
                    && weights->execution_bytes() == p.execution_weights
                    && fixed_bytes + one_slot + pool_budget == p.host,
                "gguf_text_preflight_changed"
            );
            pool = CheckpointPool(pool_budget);
            weights->set_ram_budget(p.cache);
            model = lookup_architecture(name).model(
                *weights,
                *execution.compute,
                p.context,
                inkling_variant_numeric_id(active_variant)
            );
            {
                std::atomic_bool no_cancel{false};
                model->set_active_adapters(
                    0u,
                    nullptr,
                    0.0f,
                    0.0f,
                    hash_adapter_cache_tag(active_cache_tag),
                    cancel ? *cancel : no_cancel
                );
            }
            // KV mirrors stay out of the weight bank's reservation; hybrid mode
            // skips GPU boundary snapshots so constrained GPUs keep that VRAM
            // available for routed experts.
            execution.compute->reserve_device_state(
                model->device_state_bytes(), model->hybrid_device_state_bytes()
            );
            // GGUF weight banks retain packed tensor bytes rather than decoded
            // F32 tensors; +12.5% slack keeps Placement's 90% device residency
            // threshold above the full packed footprint without locking away
            // spare VRAM needed by KV mirrors.
            const Bytes model_gpu_weights = model->device_weight_bytes();
            const Bytes slack = p.packed / 8;
            const Bytes packed_target =
                model_gpu_weights > 0
                    ? model_gpu_weights
                    : (p.packed > std::numeric_limits<Bytes>::max() - slack
                           ? std::numeric_limits<Bytes>::max()
                           : p.packed + slack);
            execution.compute->prepare_weights(packed_target);
            execution.resources->loaded(memory);
        } catch (...) {
            qwen4_vision.reset();
            vision.reset();
            model.reset();
            weights.reset();
            pool.clear();
            prefix = Prefix{};
            execution.resources->released(memory);
            memory = 0;
            throw;
        }
    }

    ~Impl() {
        qwen4_vision.reset();
        vision.reset();
        model.reset();
        weights.reset();
        pool.clear();
        prefix = Prefix{};
        if (memory) {
            execution.resources->begin_eviction(memory);
            execution.resources->released(memory);
        }
    }

    serving::Token select(const Vec& logits) const {
        need(logits.size() == model->vocabulary(), "gguf_text_logits");
        const auto chosen =
            unsigned(std::max_element(logits.begin(), logits.end()) - logits.begin());
        return {chosen, model->eos(chosen), tokens};
    }
};

Engine::Engine(
    const char* root,
    Plan p,
    const ComputePlan& compute_plan,
    std::shared_ptr<Resources> owner,
    const std::atomic_bool* cancel,
    std::string initial_variant
)
    : impl_(
          std::make_unique<Impl>(
              root,
              p,
              compute_plan,
              std::move(owner),
              cancel,
              std::move(initial_variant)
          )
      ) {
}

Engine::~Engine() = default;

void Engine::set_cancel(const std::atomic_bool& cancel) {
    impl_->cancel = &cancel;
    impl_->weights->set_cancel(cancel);
    if (impl_->vision)
        impl_->vision->set_cancel(cancel);
    if (impl_->qwen4_vision)
        impl_->qwen4_vision->set_cancel(cancel);
}

bool Engine::switch_variant(
    const char* target_root,
    std::string_view target_variant,
    const std::atomic_bool& cancel
) {
    auto& m = *impl_;
    need(!m.active, "gguf_text_request_state");
    m.last_weight_swap_ms = 0.0;
    if (!target_root || !*target_root)
        return false;
    if (target_variant == m.active_variant && m.root_dir == target_root)
        return true;

    // Preserve any valid outgoing live conversation in the variant-tagged
    // CheckpointPool before swapping weights so it can resume warmly when this
    // variant returns.
    if (!m.poisoned && m.prefix.stored() > 0 && !m.prefix.conversation().empty()
        && m.prefix.stored() == m.tokens) {
        m.save_pool_entry(
            m.prefix.conversation(),
            false,
            m.prefix.committed(),
            m.live_images,
            false,
            m.prefix.variant()
        );
    }

    const auto started = std::chrono::steady_clock::now();
    auto target_gguf = m.weights->prepare_variant_checkpoint(target_root, cancel);
    if (!target_gguf)
        return false;
    m.execution.resume();
    const bool gpu_active = m.model->has_gpu_executor();
    const auto target_id = inkling_variant_numeric_id(target_variant);
    if (!m.model->switch_variant(target_id, *target_gguf, cancel))
        return false;
    m.weights->commit_variant_checkpoint(
        std::move(target_gguf), gpu_active ? nullptr : m.execution.compute.get()
    );
    m.prefix.clear();
    m.live_images.clear();
    m.pending_images.clear();
    m.static_tokens.clear();
    m.retained_state.clear();
    m.tokens = 0;
    m.boundary = 0;
    m.static_boundary = 0;
    m.poisoned = false;
    m.save_static = false;
    m.active_variant = std::string(target_variant);
    m.active_cognitive_adapter_id.clear();
    m.active_domain_adapter_id.clear();
    m.active_cache_tag = format_adapter_cache_tag(m.active_variant);
    m.root_dir = target_root;
    m.last_weight_swap_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - started
    )
                                .count();
    return true;
}

std::string_view Engine::architecture() const {
    return impl_->arch_name;
}

std::string_view Engine::active_variant() const {
    return impl_->active_variant;
}

std::string_view Engine::active_cache_tag() const {
    return impl_->active_cache_tag;
}

bool Engine::configure_adapters(
    unsigned slot_idx,
    const StackedAdapterSlot* slot,
    float lora_scale,
    float ffn_scale,
    std::string_view cognitive_adapter_id,
    std::string_view domain_adapter_id,
    const std::atomic_bool& cancel
) {
    auto& m = *impl_;
    need(!m.active, "gguf_text_request_state");
    const std::string next_tag = format_adapter_cache_tag(
        m.active_variant, cognitive_adapter_id, domain_adapter_id
    );
    const std::uint64_t next_tag_hash = hash_adapter_cache_tag(next_tag);

    if (next_tag != m.active_cache_tag && !m.poisoned && m.prefix.stored() > 0
        && !m.prefix.conversation().empty() && m.prefix.stored() == m.tokens) {
        m.save_pool_entry(
            m.prefix.conversation(),
            false,
            m.prefix.committed(),
            m.live_images,
            false,
            m.prefix.variant()
        );
    }
    const bool ok = m.model->set_active_adapters(
        slot_idx, slot, lora_scale, ffn_scale, next_tag_hash, cancel
    );
    if (!ok)
        return false;
    if (next_tag != m.active_cache_tag) {
        m.prefix.clear();
        m.live_images.clear();
        m.pending_images.clear();
        m.static_tokens.clear();
        m.retained_state.clear();
        m.tokens = 0;
        m.boundary = 0;
        m.static_boundary = 0;
        m.poisoned = false;
        m.save_static = false;
    }
    m.active_cognitive_adapter_id = std::string(cognitive_adapter_id);
    m.active_domain_adapter_id = std::string(domain_adapter_id);
    m.active_cache_tag = next_tag;
    return true;
}

double Engine::last_weight_swap_ms() const {
    return impl_->last_weight_swap_ms;
}

std::shared_ptr<Resources> Engine::resources() const {
    return impl_->execution.resources;
}

serving::Info Engine::info() const {
    return {
        impl_->model->vocabulary(),
        impl_->p.context,
        impl_->p.execution_weights,
        impl_->p.host + impl_->p.cache
    };
}

// Every recurrent row is cleared and KV positions are rewritten before use.
void Engine::reset() {
    abort_step_async();
    impl_->execution.idle();
    impl_->model->reset();
    impl_->pool.clear();
    impl_->live_images.clear();
    impl_->pending_images.clear();
    impl_->static_tokens.clear();
    impl_->tokens = 0;
    impl_->boundary = 0;
    impl_->static_boundary = 0;
    impl_->cache_restore_ms = 0.0;
    impl_->poisoned = false;
    impl_->save_static = false;
    impl_->prefix.clear();
    impl_->retained_state.clear();
}

std::size_t Engine::begin_request(
    std::span<const unsigned> prompt, std::string_view conversation, bool reuse_prefix
) {
    return begin_request(prompt, conversation, reuse_prefix, {});
}

std::size_t Engine::begin_request(
    std::span<const unsigned> prompt,
    std::string_view conversation,
    bool reuse_prefix,
    std::span<const ImageTag> prompt_images
) {
    auto& m = *impl_;
    need(!m.active, "gguf_text_request_state");
    m.weights->check_unchanged();
    m.execution.resume();
    m.cache_restore_ms = 0.0;
    if (m.poisoned) {
        m.prefix.clear();
        m.live_images.clear();
    }

    const auto live_stored = m.prefix.stored();
    const bool live_variant_ok = m.prefix.variant() == m.active_cache_tag;
    const bool live_images_ok =
        !live_stored || images_match_prefix(m.live_images, prompt_images, live_stored);
    const bool will_live_hit =
        live_stored > 0 && reuse_prefix && !conversation.empty() && live_variant_ok
        && conversation == m.prefix.conversation() && live_stored < prompt.size()
        && live_images_ok
        && std::equal(
            m.prefix.committed().begin(), m.prefix.committed().end(), prompt.begin()
        );

    // Check whether a miss can rewind the still-live GPU KV state in place to
    // a matching checkpoint boundary (0 full-attention bytes copied or uploaded).
    std::size_t gpu_rewind_len = 0;
    bool gpu_rewind_static = false;
    std::vector<ImageTag> gpu_rewind_images;
    if (!will_live_hit && !m.poisoned && reuse_prefix && live_stored > 0
        && live_stored == m.tokens && live_variant_ok) {
        if (const auto* entry = m.pool.find_best(
                prompt, conversation, prompt_images, m.active_cache_tag
            )) {
            const std::size_t n = entry->tokens.size();
            if (n > 0 && n <= live_stored
                && std::equal(
                    entry->tokens.begin(),
                    entry->tokens.end(),
                    m.prefix.committed().begin()
                )
                && images_within_prefix(m.live_images, n) == entry->images) {
                gpu_rewind_len = n;
                gpu_rewind_static = entry->is_static;
                gpu_rewind_images = entry->images;
            }
        }
    }

    // Preserve a valid outgoing live conversation in the checkpoint pool before
    // resetting, so interleaving conversations or disposable non-reusable calls
    // (such as vision inspections) never clobber cached conversation state.
    // Skip saving the abandoned post-reasoning suffix when the same conversation
    // is rewinding directly to its own earlier checkpoint boundary on GPU.
    const bool same_conv_rewind = gpu_rewind_len > 0 && !conversation.empty()
                                  && conversation == m.prefix.conversation();
    if (!will_live_hit && !same_conv_rewind && !m.poisoned && live_stored > 0
        && !m.prefix.conversation().empty() && live_stored == m.tokens) {
        m.save_pool_entry(
            m.prefix.conversation(),
            false,
            m.prefix.committed(),
            m.live_images,
            false,
            m.prefix.variant()
        );
    }
    if (!will_live_hit && live_stored > 0 && (!live_images_ok || !live_variant_ok)) {
        m.prefix.clear();
        m.live_images.clear();
    }

    const auto reused =
        m.prefix.begin(prompt, conversation, reuse_prefix, m.active_cache_tag);
    need(!reused || reused == m.tokens, "gguf_text_prefix_position");
    m.pending_images.assign(prompt_images.begin(), prompt_images.end());
    m.save_static = reuse_prefix;
    m.static_tokens.clear();
    if (reuse_prefix && m.static_boundary > 0 && m.static_boundary < prompt.size()) {
        m.static_tokens.assign(prompt.begin(), prompt.begin() + m.static_boundary);
    }
    if (!reused) {
        bool rewound_on_gpu = false;
        if (gpu_rewind_len > 0) {
            const auto started = std::chrono::steady_clock::now();
            if (m.model->try_rewind_gpu_boundary(
                    gpu_rewind_static ? 0u : 1u,
                    gpu_rewind_len,
                    hash_adapter_cache_tag(m.active_cache_tag)
                )) {
                m.tokens = gpu_rewind_len;
                m.poisoned = false;
                m.live_images = std::move(gpu_rewind_images);
                m.prefix.resume(
                    prompt.first(gpu_rewind_len),
                    gpu_rewind_static ? "static_prefix_hit" : "checkpoint_hit"
                );
                m.cache_restore_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - started
                )
                                         .count();
                rewound_on_gpu = true;
            }
        }
        if (!rewound_on_gpu) {
            m.execution.idle();
            m.model->reset();
            m.tokens = 0;
            m.poisoned = false;
            m.retained_state.clear();
            m.live_images.clear();
            // Released mirrors re-upload the restored keys on first attention.
            if (reuse_prefix) {
                if (const auto* entry = m.pool.find_best(
                        prompt, conversation, prompt_images, m.active_cache_tag
                    )) {
                    try {
                        m.restore_pool_entry(*entry);
                    } catch (...) {
                        m.poisoned = true;
                        m.prefix.clear();
                        m.live_images.clear();
                        throw;
                    }
                }
            }
        }
    }
    m.active = true;
    return m.tokens;
}

void Engine::checkpoint_at(std::size_t tokens) {
    impl_->boundary = tokens;
}

void Engine::checkpoint_static_at(std::size_t tokens) {
    impl_->static_boundary = tokens;
}

double Engine::last_cache_restore_ms() const {
    return impl_->cache_restore_ms;
}

void Engine::end_request() {
    auto& m = *impl_;
    need(m.active && !m.poisoned, "gguf_text_request_state");
    m.retained_state = m.execution.idle({}, m.prefix.retaining());
    m.prefix.complete();
    m.boundary = 0;
    m.static_boundary = 0;
    m.save_static = false;
    m.pending_images.clear();
    m.static_tokens.clear();
    m.active = false;
}

Engine::SuspendedRequest Engine::suspend_live_request(std::string_view conversation) {
    auto& m = *impl_;
    abort_step_async();
    SuspendedRequest saved;
    if (!m.active || m.poisoned || m.tokens == 0)
        return saved;
    saved.conversation = conversation.empty() ? std::string("__kadan_suspended__")
                                              : std::string(conversation);
    saved.variant = m.active_cache_tag;
    const auto committed = m.prefix.committed();
    if (committed.size() == m.tokens) {
        saved.tokens.assign(committed.begin(), committed.end());
        saved.images = m.live_images;
        m.save_pool_entry(
            saved.conversation,
            false,
            committed,
            m.live_images,
            false,
            m.active_cache_tag
        );
    }
    m.retained_state = m.execution.idle({}, m.prefix.retaining());
    m.prefix.complete();
    m.boundary = 0;
    m.static_boundary = 0;
    m.save_static = false;
    m.pending_images.clear();
    m.static_tokens.clear();
    m.active = false;
    return saved;
}

bool Engine::resume_suspended_request(const SuspendedRequest& saved) {
    auto& m = *impl_;
    need(!m.active, "gguf_text_request_state");
    if (saved.tokens.empty())
        return false;
    m.weights->check_unchanged();
    m.execution.resume();
    m.cache_restore_ms = 0.0;
    // Fast path: if the engine still holds the exact live state, resume in place.
    if (!m.poisoned && m.tokens == saved.tokens.size()
        && m.prefix.stored() == saved.tokens.size()
        && m.prefix.variant() == m.active_cache_tag
        && std::equal(
            m.prefix.committed().begin(),
            m.prefix.committed().end(),
            saved.tokens.begin()
        )) {
        m.active = true;
        return true;
    }
    const auto* entry = m.pool.find_exact(
        saved.tokens, saved.conversation, saved.images, m.active_cache_tag
    );
    if (!entry)
        return false;
    m.execution.idle();
    m.model->reset();
    m.tokens = 0;
    m.poisoned = false;
    m.retained_state.clear();
    m.live_images.clear();
    m.prefix.clear();
    m.prefix.begin(saved.tokens, saved.conversation, true, m.active_cache_tag);
    m.restore_pool_entry(*entry);
    m.active = true;
    return true;
}

void Engine::abort_request() {
    auto& m = *impl_;
    m.execution.idle();
    m.model->reset();
    m.prefix = Prefix(m.p.context);
    m.live_images.clear();
    m.pending_images.clear();
    m.static_tokens.clear();
    m.retained_state.clear();
    m.tokens = 0;
    m.boundary = 0;
    m.static_boundary = 0;
    m.save_static = false;
    m.active = false;
    m.poisoned = false;
}

void Engine::forget_conversation(std::string_view conversation) {
    impl_->pool.erase(conversation);
}

Bytes PrefixSnapshot::bytes() const {
    return sizeof(*this) + prefix.memory_bytes() + images.capacity() * sizeof(ImageTag)
           + weights.capacity() * sizeof(WeightIdentity) + variant.capacity()
           + state_memory_bytes(state);
}

std::unique_ptr<PrefixSnapshot> Engine::take_prefix() {
    auto& m = *impl_;
    if (m.active || m.poisoned || !m.prefix.stored())
        return {};
    m.weights->check_unchanged();
    auto saved = std::make_unique<PrefixSnapshot>();
    const auto& gguf = m.weights->gguf();
    saved->weights.reserve(gguf.tensor_count());
    for (std::size_t i = 0; i < gguf.tensor_count(); ++i)
        saved->weights.push_back(m.weights->tensor_identity(gguf.tensor_at(i).name));
    saved->variant = m.active_cache_tag;
    saved->context = m.p.context;
    saved->state = m.model->take_state();
    saved->prefix = std::move(m.prefix);
    saved->images = std::move(m.live_images);
    m.prefix = Prefix(m.p.context);
    m.live_images.clear();
    m.tokens = 0;
    return saved;
}

bool Engine::restore_prefix(std::unique_ptr<PrefixSnapshot> saved) {
    auto& m = *impl_;
    const auto& gguf = m.weights->gguf();
    if (!saved || saved->context != m.p.context || saved->variant != m.active_cache_tag
        || saved->prefix.variant() != m.active_cache_tag
        || saved->weights.size() != gguf.tensor_count())
        return false;
    m.weights->check_unchanged();
    for (std::size_t i = 0; i < gguf.tensor_count(); ++i)
        if (saved->weights[i] != m.weights->tensor_identity(gguf.tensor_at(i).name))
            return false;
    m.active = false;
    m.poisoned = false;
    m.boundary = 0;
    m.static_boundary = 0;
    m.save_static = false;
    m.pending_images.clear();
    m.static_tokens.clear();
    m.model->restore_state(std::move(saved->state));
    m.prefix = std::move(saved->prefix);
    m.live_images = std::move(saved->images);
    m.tokens = m.prefix.stored();
    return true;
}

Footprint Engine::prefix_memory() const {
    const auto& m = *impl_;
    const auto pool_bytes = m.pool.used_bytes();
    if (!m.prefix.stored() && !pool_bytes)
        return Footprint(m.execution.resources->snapshot().used.size());
    Footprint bytes = m.prefix.stored() && !m.retained_state.empty()
                          ? m.retained_state
                          : Footprint(m.execution.resources->snapshot().used.size());
    const Bytes live_bytes =
        m.prefix.stored()
            ? lookup_architecture(m.weights->gguf().string("general.architecture"))
                      .state(m.p.context)
                  + m.p.context * sizeof(unsigned)
            : 0;
    bytes[0] = live_bytes + pool_bytes;
    return bytes;
}

std::size_t Engine::stored_prefix_tokens() const {
    return impl_->prefix.stored();
}

std::string_view Engine::prefix_reason() const {
    return impl_->prefix.reason();
}

void Engine::park() {
    abort_step_async();
    need(!impl_->active, "gguf_text_active_park");
    impl_->qwen4_vision.reset();
    impl_->vision.reset();
    impl_->execution.park();
    impl_->pool.clear();
    impl_->live_images.clear();
    impl_->pending_images.clear();
    impl_->static_tokens.clear();
    impl_->prefix.clear();
    impl_->retained_state.clear();
}

std::size_t Engine::image_token_count(std::span<const std::uint8_t> png_bytes) const {
    if (impl_->arch_name == "qwen4exp")
        return qwen4_image_token_count(png_bytes);
    return text::image_token_count(png_bytes);
}

ImageSpan Engine::encode_image(std::span<const std::uint8_t> png_bytes) {
    return encode_image(png_bytes, true);
}

ImageSpan
Engine::encode_image(std::span<const std::uint8_t> png_bytes, bool allow_gpu) {
    auto& m = *impl_;
    m.execution.resume();
    if (m.arch_name == "qwen4exp") {
        if (!m.qwen4_vision) {
            const auto mmproj = Qwen4Vision::find_mmproj(m.root_dir.c_str());
            need(!mmproj.empty(), "qwen4v_missing_mmproj");
            m.qwen4_vision = std::make_unique<Qwen4Vision>(mmproj, m.cancel);
        }
        return m.qwen4_vision->encode(png_bytes, *m.execution.compute, allow_gpu);
    }
    if (!m.vision) {
        const auto mmproj = InklingVision::find_mmproj(m.root_dir.c_str());
        need(!mmproj.empty(), "inkling2v_missing_mmproj");
        m.vision = std::make_unique<InklingVision>(mmproj, m.cancel);
    }
    return m.vision->encode(png_bytes, *m.execution.compute);
}

serving::Token Engine::step(unsigned token, bool logits) {
    auto& m = *impl_;
    need(m.active && !m.poisoned && m.tokens < m.p.context, "gguf_text_step_state");
    try {
        const std::array<unsigned, 1> row{token};
        if (logits) {
            if (const auto chosen = m.model->forward_argmax(row, m.tokens, {})) {
                m.weights->advance(1);
                ++m.tokens;
                m.prefix.commit(row);
                return {*chosen, m.model->eos(*chosen), m.tokens};
            }
        }
        const auto values = m.model->forward(row, m.tokens, logits, {});
        m.weights->advance(1);
        ++m.tokens;
        m.prefix.commit(row);
        if (!logits)
            return {0, false, m.tokens};
        return m.select(values);
    } catch (...) {
        m.poisoned = true;
        m.prefix.clear();
        m.live_images.clear();
        throw;
    }
}

std::vector<float> Engine::step_logits(unsigned token) {
    auto& m = *impl_;
    need(m.active && !m.poisoned && m.tokens < m.p.context, "gguf_text_step_state");
    try {
        const std::array<unsigned, 1> row{token};
        auto values = m.model->forward(row, m.tokens, true, {});
        m.weights->advance(1);
        ++m.tokens;
        m.prefix.commit(row);
        need(values.size() == m.model->vocabulary(), "gguf_text_logits");
        return values;
    } catch (...) {
        m.poisoned = true;
        m.prefix.clear();
        m.live_images.clear();
        throw;
    }
}

std::optional<serving::Token> Engine::step_sample(
    unsigned token,
    float temperature,
    std::uint64_t rng_seed,
    float top_p,
    std::size_t top_k
) {
    auto& m = *impl_;
    need(m.active && !m.poisoned && m.tokens < m.p.context, "gguf_text_step_state");
    try {
        const std::array<unsigned, 1> row{token};
        if (const auto chosen = m.model->forward_sample(
                row, m.tokens, temperature, rng_seed, {}, top_p, top_k
            )) {
            m.weights->advance(1);
            ++m.tokens;
            m.prefix.commit(row);
            return serving::Token{*chosen, m.model->eos(*chosen), m.tokens};
        }
        return std::nullopt;
    } catch (...) {
        m.poisoned = true;
        m.prefix.clear();
        m.live_images.clear();
        throw;
    }
}

bool Engine::begin_step_async(
    unsigned token, bool stochastic, float temperature, std::uint64_t rng_seed
) {
    auto& m = *impl_;
    if (m.async_pending)
        abort_step_async();
    if (!m.active || m.poisoned || m.tokens >= m.p.context)
        return false;
    try {
        if (!m.model->begin_forward_async(
                token, m.tokens, stochastic, temperature, rng_seed
            ))
            return false;
        m.async_pending = true;
        m.async_token = token;
        return true;
    } catch (...) {
        m.async_pending = false;
        m.poisoned = true;
        m.prefix.clear();
        m.live_images.clear();
        throw;
    }
}

serving::Token Engine::finish_step_async() {
    auto& m = *impl_;
    need(m.async_pending && m.active && !m.poisoned, "gguf_text_async_step_state");
    m.async_pending = false;
    try {
        const unsigned chosen = m.model->finish_forward_async({});
        const std::array<unsigned, 1> row{m.async_token};
        m.weights->advance(1);
        ++m.tokens;
        m.prefix.commit(row);
        return {chosen, m.model->eos(chosen), m.tokens};
    } catch (...) {
        m.poisoned = true;
        m.prefix.clear();
        m.live_images.clear();
        throw;
    }
}

void Engine::abort_step_async() noexcept {
    if (!impl_ || !impl_->async_pending)
        return;
    impl_->async_pending = false;
    if (impl_->model)
        impl_->model->abort_forward_async();
}

bool Engine::supports_verify_greedy() const noexcept {
    return impl_ && impl_->model && impl_->model->supports_verify_greedy();
}

std::optional<Engine::VerifyGreedyResult>
Engine::verify_greedy(std::span<const unsigned> tokens) {
    auto& m = *impl_;
    if (m.async_pending)
        abort_step_async();
    if (!m.active || m.poisoned || tokens.size() < 2
        || m.tokens + tokens.size() > m.p.context)
        return std::nullopt;
    try {
        const auto res = m.model->forward_verify_greedy(tokens, m.tokens);
        if (!res)
            return std::nullopt;
        const std::size_t committed = res->accepted_drafts + 1;
        m.weights->advance(committed);
        m.tokens += committed;
        m.prefix.commit(tokens.first(committed));
        return VerifyGreedyResult{
            res->accepted_drafts,
            serving::Token{res->next_token, m.model->eos(res->next_token), m.tokens}
        };
    } catch (...) {
        m.poisoned = true;
        m.prefix.clear();
        m.live_images.clear();
        throw;
    }
}

bool Engine::supports_mtp() const noexcept {
    return impl_ && impl_->model && impl_->model->supports_mtp();
}

std::optional<Engine::MtpStepResult> Engine::step_mtp(
    unsigned token,
    std::size_t n_max,
    float temperature,
    std::uint64_t rng_seed,
    float top_p,
    std::size_t top_k
) {
    auto& m = *impl_;
    if (m.async_pending)
        abort_step_async();
    if (!m.active || m.poisoned || n_max == 0 || m.tokens + 1 + n_max > m.p.context)
        return std::nullopt;
    try {
        const auto res = m.model->forward_mtp(
            token, m.tokens, n_max, temperature, rng_seed, top_p, top_k
        );
        if (!res || res->tokens.empty())
            return std::nullopt;
        const std::size_t committed = 1 + res->accepted;
        std::vector<unsigned> committed_tokens;
        committed_tokens.reserve(committed);
        committed_tokens.push_back(token);
        for (std::size_t i = 0; i < res->accepted; ++i)
            committed_tokens.push_back(res->tokens[i]);
        const std::size_t base_tokens = m.tokens;
        m.weights->advance(committed);
        m.tokens += committed;
        m.prefix.commit(committed_tokens);
        MtpStepResult out;
        out.drafted = res->drafted;
        out.accepted = res->accepted;
        out.tokens.reserve(res->tokens.size());
        for (std::size_t i = 0; i < res->tokens.size(); ++i) {
            const unsigned id = res->tokens[i];
            out.tokens.push_back(
                serving::Token{id, m.model->eos(id), base_tokens + 1 + i}
            );
        }
        return out;
    } catch (...) {
        m.poisoned = true;
        m.prefix.clear();
        m.live_images.clear();
        throw;
    }
}

Engine::MtpStats Engine::mtp_stats() const noexcept {
    if (!impl_ || !impl_->model)
        return {};
    const auto s = impl_->model->mtp_stats();
    return {s.rounds, s.drafted_tokens, s.accepted_tokens};
}

std::optional<std::vector<std::vector<float>>> Engine::evaluate_decisions(
    std::span<const unsigned> shared_prefix,
    std::span<const std::span<const unsigned>> suffixes,
    std::span<const std::span<const std::uint32_t>> readout_ids
) {
    auto& m = *impl_;
    if (m.active || m.poisoned)
        return std::nullopt;
    m.execution.resume();
    return m.model->evaluate_decisions(shared_prefix, suffixes, readout_ids);
}

bool Engine::eos(unsigned token) const {
    return impl_->model->eos(token);
}

std::size_t Engine::committed_tokens() const {
    return impl_->tokens;
}

serving::Token Engine::prefill(
    std::span<const unsigned> prompt,
    const std::function<void(const char*, std::size_t)>& progress
) {
    return prefill(prompt, {}, progress);
}

serving::Token Engine::prefill(
    std::span<const unsigned> prompt,
    std::span<const ImageSpan> images,
    const std::function<void(const char*, std::size_t)>& progress
) {
    auto& m = *impl_;
    need(
        m.active && !m.poisoned && !prompt.empty() && m.tokens <= m.p.context
            && prompt.size() <= m.p.context - m.tokens,
        "gguf_text_prefill_state"
    );
    try {
        std::size_t completed_layers = 0;
        const Progress layer_progress = [&](const char*, std::size_t) {
            if (progress)
                progress("prefill_layer", ++completed_layers);
        };
        Vec logits;
        std::optional<unsigned> chosen_last;
        for (std::size_t done = 0; done < prompt.size();) {
            auto count = std::min(chunk_rows, prompt.size() - done);
            // A chunk ends at a requested checkpoint boundary so the state is
            // saved at that exact token offset.
            if (m.static_boundary > m.tokens && m.static_boundary < m.tokens + count)
                count = m.static_boundary - m.tokens;
            if (m.boundary > m.tokens && m.boundary < m.tokens + count)
                count = m.boundary - m.tokens;
            const bool last = done + count == prompt.size();
            if (last) {
                chosen_last = m.model->forward_argmax(
                    prompt.subspan(done, count), m.tokens, layer_progress, images
                );
            }
            if (!chosen_last) {
                logits = m.model->forward(
                    prompt.subspan(done, count), m.tokens, last, layer_progress, images
                );
            }
            m.weights->advance(count);
            m.tokens += count;
            m.prefix.commit(prompt.subspan(done, count));
            m.live_images = images_within_prefix(m.pending_images, m.tokens);
            done += count;
            if (!last && m.static_boundary && m.tokens == m.static_boundary
                && m.save_static && m.live_images.empty()
                && m.static_tokens.size() == m.tokens) {
                m.save_pool_entry("", true, m.static_tokens, {}, true);
            }
            if (m.boundary && m.tokens == m.boundary && m.prefix.retaining()) {
                m.save_pool_entry(
                    m.prefix.conversation(),
                    false,
                    m.prefix.committed(),
                    m.live_images,
                    true
                );
            }
            if (progress) {
                progress("prefill_chunk", done);
                for (std::size_t row = done - count; row < done; ++row)
                    progress("prefill_token", row + 1);
            }
        }
        if (chosen_last)
            return {*chosen_last, m.model->eos(*chosen_last), m.tokens};
        return m.select(logits);
    } catch (...) {
        m.poisoned = true;
        m.prefix.clear();
        m.live_images.clear();
        throw;
    }
}

std::vector<float> Engine::prefill_logits(
    std::span<const unsigned> prompt,
    const std::function<void(const char*, std::size_t)>& progress
) {
    return prefill_logits(prompt, {}, progress);
}

std::vector<float> Engine::prefill_logits(
    std::span<const unsigned> prompt,
    std::span<const ImageSpan> images,
    const std::function<void(const char*, std::size_t)>& progress
) {
    auto& m = *impl_;
    need(
        m.active && !m.poisoned && !prompt.empty() && m.tokens <= m.p.context
            && prompt.size() <= m.p.context - m.tokens,
        "gguf_text_prefill_state"
    );
    try {
        std::size_t completed_layers = 0;
        const Progress layer_progress = [&](const char*, std::size_t) {
            if (progress)
                progress("prefill_layer", ++completed_layers);
        };
        Vec logits;
        for (std::size_t done = 0; done < prompt.size();) {
            auto count = std::min(chunk_rows, prompt.size() - done);
            if (m.static_boundary > m.tokens && m.static_boundary < m.tokens + count)
                count = m.static_boundary - m.tokens;
            if (m.boundary > m.tokens && m.boundary < m.tokens + count)
                count = m.boundary - m.tokens;
            const bool last = done + count == prompt.size();
            logits = m.model->forward(
                prompt.subspan(done, count), m.tokens, last, layer_progress, images
            );
            m.weights->advance(count);
            m.tokens += count;
            m.prefix.commit(prompt.subspan(done, count));
            m.live_images = images_within_prefix(m.pending_images, m.tokens);
            done += count;
            if (!last && m.static_boundary && m.tokens == m.static_boundary
                && m.save_static && m.live_images.empty()
                && m.static_tokens.size() == m.tokens) {
                m.save_pool_entry("", true, m.static_tokens, {}, true);
            }
            if (m.boundary && m.tokens == m.boundary && m.prefix.retaining()) {
                m.save_pool_entry(
                    m.prefix.conversation(),
                    false,
                    m.prefix.committed(),
                    m.live_images,
                    true
                );
            }
            if (progress) {
                progress("prefill_chunk", done);
                for (std::size_t row = done - count; row < done; ++row)
                    progress("prefill_token", row + 1);
            }
        }
        need(logits.size() == m.model->vocabulary(), "gguf_text_logits");
        return logits;
    } catch (...) {
        m.poisoned = true;
        m.prefix.clear();
        m.live_images.clear();
        throw;
    }
}

void Engine::set_projection_timing(bool enabled) {
    impl_->weights->set_projection_timing(enabled);
}

Engine::Timing Engine::take_timing() {
    const auto& w = *impl_->weights;
    const auto timing = w.take_timing();
    const auto placement = w.placement();
    return {
        timing.projection,
        timing.attention,
        timing.prepare,
        timing.device,
        timing.host_wait,
        timing.recurrent,
        timing.projections,
        timing.batches,
        timing.streamed,
        timing.host,
        w.packed_bytes(),
        placement.device,
        placement.ram,
        placement.device_slices,
        placement.ram_slices,
        timing.projection_detail
    };
}

void Engine::close() {
    auto owner = resources();
    impl_->active = false;
    impl_->qwen4_vision.reset();
    impl_->vision.reset();
    impl_->model.reset();
    impl_->execution.park();
    impl_.reset();
    for (auto bytes : owner->snapshot().used)
        need(bytes == 0, "gguf_text_cleanup_unconfirmed");
}
}  // namespace kadan::text
