#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "kadan/inference_cache.hpp"
#include "kadan/inference_request.hpp"

namespace kadan::serving {
enum class JobState {
    queued,
    preparing,
    loading,
    running,
    waiting_for_resources,
    succeeded,
    failed,
    cancelled
};

// A retry is legal only before inference begins and after physical cleanup.
struct AdmissionWait : ResourceExhausted {
    using ResourceExhausted::ResourceExhausted;
};

struct CleanupFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct PublicationFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct InferenceBatchItem {
    const InferenceRequest* request;
    const std::atomic_bool* cancel;
};

struct InferenceBatchResult {
    Json result;
    Json failure;
};

// Prompts and seeds vary; a denoising batch shares shape, sampling and its
// reference image. Source-latent edits keep their existing singleton path.
inline bool compatible_images(const InferenceRequest& a, const InferenceRequest& b) {
    const auto* left = std::get_if<ImageRequest>(&a.input);
    const auto* right = std::get_if<ImageRequest>(&b.input);
    if (!left || !right || a.workload != Workload::image
        || b.workload != Workload::image || a.operation != Operation::generate
        || b.operation != Operation::generate || a.model != b.model
        || a.configuration != b.configuration || left->width != right->width
        || left->height != right->height || left->steps != right->steps
        || left->reference != right->reference || left->strength != right->strength
        || left->source_width != right->source_width
        || left->source_height != right->source_height || left->edit_mask
        || right->edit_mask || bool(left->source) != bool(right->source))
        return false;
    if (left->source) {
        if (!left->reference || left->source->png != right->source->png
            || left->reference_sources.size() != right->reference_sources.size())
            return false;
        for (std::size_t i = 0; i < left->reference_sources.size(); ++i)
            if (left->reference_sources[i].png != right->reference_sources[i].png)
                return false;
        return true;
    }
    return left->reference_sources.empty() && right->reference_sources.empty();
}

class InferenceEngine {
public:
    virtual ~InferenceEngine() = default;
    virtual void
    load(const InferenceRequest&, const Footprint&, const std::atomic_bool&) = 0;
    virtual void
    prepare(const InferenceRequest&, const Footprint&, const std::atomic_bool&) = 0;
    virtual Json execute(const InferenceRequest&, const std::atomic_bool&) = 0;
    virtual void close() = 0;

    // Attempt an in-place variant swap when model/checkpoint changes on the same
    // workload without tearing down shared weights or resident GPU state.
    // Returns false to fall back to the standard cleanup + reload path.
    virtual bool
    try_hot_swap(const InferenceRequest&, const Footprint&, const std::atomic_bool&) {
        return false;
    }

    // True when the resident engine benefits from tearing down and rebuilding on
    // budget growth (e.g. a hybrid CPU-offloaded LLM promoted to full-VRAM budget).
    // Engines returning false resize in-place when all resident allocations fit.
    virtual bool prefers_rebuild_on_growth(
        const Footprint& /*old_budget*/, const Footprint& /*new_budget*/
    ) const noexcept {
        return false;
    }

    virtual std::unique_ptr<InferenceCache> take_cache() {
        return {};
    }

    virtual void restore_cache(std::unique_ptr<InferenceCache>) {
    }

    virtual void discard_cache() {
    }

    struct PreemptHooks {
        std::function<bool()> should_yield;
        std::function<bool()> run_interactive;
    };

    virtual void set_preempt_hooks(PreemptHooks) {
    }

    virtual std::size_t batch_capacity(const InferenceRequest&, const Footprint&) {
        return 1;
    }

    virtual void prepare_batch(
        std::span<const InferenceBatchItem> batch, const Footprint& available
    ) {
        if (batch.size() != 1)
            throw std::logic_error("unsupported_batch");
        prepare(*batch[0].request, available, *batch[0].cancel);
    }

    virtual std::vector<InferenceBatchResult>
    execute_batch(std::span<const InferenceBatchItem> batch) {
        if (batch.size() != 1)
            throw std::logic_error("unsupported_batch");
        return {{execute(*batch[0].request, *batch[0].cancel), nullptr}};
    }
};

// Exactly one execution thread calls advance(). Transport threads may only
// submit, cancel or stop. Engines receive the same ledger; no modality process
// is involved.
class InferenceOwner {
public:
    using Factory = std::function<
        std::unique_ptr<InferenceEngine>(Workload, std::shared_ptr<Resources>)>;
    using Prepare = std::function<void(InferenceRequest&, const std::atomic_bool&)>;
    using Probe = std::function<Footprint()>;
    using Clock = std::function<std::chrono::steady_clock::time_point()>;
    using Publish = std::function<void(const std::string&, JobState, const Json&)>;

    InferenceOwner(
        Footprint ceiling,
        Factory factory,
        Probe probe,
        Publish publish,
        std::size_t limit = 32,
        Prepare prepare = {},
        Clock clock = [] { return std::chrono::steady_clock::now(); },
        bool loaded = true
    )
        : ceiling_(std::move(ceiling)),
          resources_(std::make_shared<Resources>(ceiling_)),
          factory_(std::move(factory)), probe_(std::move(probe)),
          publish_(std::move(publish)), prepare_(std::move(prepare)),
          clock_(std::move(clock)), limit_(limit), loaded_(loaded) {
        if (!limit_ || limit_ > 1024)
            throw std::invalid_argument("queue_limit");
    }

    // The API grants a budget; the owner only pulls jobs while loaded. Engines
    // still load lazily from the queue head, bounded by this ceiling. Shrinking
    // a budget is refused while a job runs, because the API frees that memory
    // in its own ledger as soon as the call returns.
    bool
    load(Footprint budget, std::chrono::seconds cache_idle = std::chrono::hours(1)) {
        std::lock_guard guard(mutex_);
        if (budget.size() != ceiling_.size())
            throw std::invalid_argument("budget_shape");
        if (cache_idle.count() <= 0)
            throw std::invalid_argument("kv_cache_idle_seconds");
        bool shrinks = false;
        for (std::size_t i = 0; i < budget.size(); ++i)
            shrinks = shrinks || budget[i] < ceiling_[i];
        if (shrinks && executing_)
            return false;
        // A resident engine resizes in-place whenever all current allocations fit
        // the new budget (preserving CUDA weights, KV cache, and CUDA Graphs); it
        // only tears down when shrinking below resident usage, changing active GPU
        // topology, or explicitly requesting a rebuild on growth (hybrid -> full).
        if (shrinks || (budget != ceiling_ && !model_.empty())) {
            if (!release_requested_)
                release_prev_ceiling_ = ceiling_;
            release_requested_ = true;
        }
        cache_idle_ = cache_idle;
        ceiling_ = std::move(budget);
        loaded_ = true;
        return true;
    }

    // Stops pulling jobs and releases the engine on the execution thread. The
    // control listener reports "offloaded" once memory is physically free.
    bool offload() {
        std::lock_guard guard(mutex_);
        if (executing_)
            return false;
        discard_requested_ = !loaded_;
        loaded_ = false;
        release_requested_ = true;
        std::fill(ceiling_.begin(), ceiling_.end(), 0);
        return true;
    }

    bool busy() const {
        std::lock_guard guard(mutex_);
        return executing_;
    }

    struct Status {
        // `releasing`: a changed budget waits for the engine's cleanup.
        bool loaded, busy, releasing;
        std::size_t queued;
        std::string model;
        Footprint budget;
        Snapshot memory;
    };

    Status status() const {
        std::lock_guard guard(mutex_);
        return {
            loaded_,
            executing_,
            release_requested_,
            queue_.size(),
            model_,
            ceiling_,
            memory_snapshot()
        };
    }

    void set_control_listener(std::function<void(const char*)> listener) {
        std::lock_guard guard(mutex_);
        control_ = std::move(listener);
    }

    void submit(InferenceRequest request) {
        std::lock_guard guard(mutex_);
        if (stopping_ || poisoned_)
            throw std::runtime_error("worker_unavailable");
        if (request.id.empty() || request.id.size() > 128
            || request.model.size() > 4096)
            throw std::invalid_argument("request_bounds");
        if (queue_.size() >= limit_)
            throw std::runtime_error("queue_full");
        for (const auto& job : queue_)
            if (job->request.id == request.id)
                throw std::runtime_error("duplicate_request");
        const bool wake_interactive = executing_
                                      && executing_priority_ == Priority::background
                                      && request.priority == Priority::interactive;
        queue_.push_back(std::make_shared<Job>(std::move(request), clock_()));
        // Keep acceptance and admission under the same lock: advance() must not
        // publish preparation or completion before the queued acknowledgement.
        try {
            publish_(queue_.back()->request.id, JobState::queued, "");
        } catch (...) {
            queue_.pop_back();
            throw PublicationFailure("acceptance_publication_failed");
        }
        if (wake_interactive)
            interactive_waiting_.store(true, std::memory_order_release);
    }

    bool cancel(const std::string& id) {
        std::lock_guard guard(mutex_);
        for (const auto& job : queue_)
            if (job->request.id == id) {
                job->cancel.store(true);
                return true;
            }
        return false;
    }

    void stop() {
        std::lock_guard guard(mutex_);
        stopping_ = true;
        for (const auto& job : queue_)
            job->cancel.store(true);
    }

    // Returns false for no work or a recoverable physical-admission wait. A
    // waiting head remains at the front; the transport cannot overtake it with
    // another job.
    bool advance() {
        std::shared_ptr<Job> job;
        bool release = false, discard = false, idle = false;
        std::function<void(const char*)> control;
        {
            std::lock_guard guard(mutex_);
            if (poisoned_)
                throw std::runtime_error("cleanup_unconfirmed");
            release = std::exchange(release_requested_, false);
            discard = std::exchange(discard_requested_, false);
            control = control_;
            // An offloaded owner still retires a cancelled head so callers are
            // not left waiting for a load that may never come.
            if (!release
                && (queue_.empty() || (!loaded_ && !queue_.front()->cancel.load())))
                idle = true;
            if (!release && !idle) {
                if (loaded_ && !waiting_admission_ && !queue_.front()->cancel.load()) {
                    const bool has_background =
                        std::any_of(queue_.begin(), queue_.end(), [](const auto& item) {
                            return item->request.priority == Priority::background;
                        });
                    if (queue_.front()->request.priority == Priority::background) {
                        if (interactive_streak_ < max_priority_streak_) {
                            const auto it = std::find_if(
                                std::next(queue_.begin()),
                                queue_.end(),
                                [](const auto& item) {
                                    return item->request.priority
                                               == Priority::interactive
                                           && !item->cancel.load();
                                }
                            );
                            if (it != queue_.end()) {
                                auto chosen = *it;
                                queue_.erase(it);
                                queue_.push_front(std::move(chosen));
                                ++interactive_streak_;
                            } else {
                                interactive_streak_ = 0;
                            }
                        } else {
                            interactive_streak_ = 0;
                        }
                    } else if (has_background) {
                        ++interactive_streak_;
                    } else {
                        interactive_streak_ = 0;
                    }
                }
                job = queue_.front();
                executing_ = true;
                executing_priority_ = job->request.priority;
                // Queued interactive work is already governed by the fairness
                // streak above; mid-execution preemption wakes only when a new
                // interactive request arrives while this background job runs.
                interactive_waiting_.store(false, std::memory_order_release);
            }
        }
        if (idle)
            return maintain_cache(control);
        if (release) {
            if (discard)
                clear_detached();  // A second offload reclaims the remaining RAM.
            const bool is_loaded = loaded();
            bool resized_in_place = false;
            if (is_loaded && engine_) {
                Footprint old_ceiling, new_ceiling;
                {
                    std::lock_guard guard(mutex_);
                    old_ceiling = release_prev_ceiling_;
                    new_ceiling = ceiling_;
                }
                bool same_gpu_mask = (old_ceiling.size() == new_ceiling.size());
                for (std::size_t i = 1; same_gpu_mask && i < new_ceiling.size(); ++i)
                    same_gpu_mask = ((old_ceiling[i] > 0) == (new_ceiling[i] > 0));
                bool grew = false;
                for (std::size_t i = 0; i < new_ceiling.size(); ++i)
                    grew = grew || new_ceiling[i] > old_ceiling[i];
                const bool wants_rebuild =
                    grew
                    && engine_->prefers_rebuild_on_growth(old_ceiling, new_ceiling);
                if (same_gpu_mask && !wants_rebuild) {
                    const auto free = bounded_probe();
                    if (resources_->try_resize_capacity(new_ceiling)) {
                        resources_->refresh_available(free);
                        resized_in_place = true;
                    }
                }
            }
            if (!resized_in_place) {
                cleanup(true);
                std::lock_guard guard(mutex_);
                model_.clear();
                // Optional state must fit the acknowledged host grant.
                if (loaded_ && cached_bytes_ > ceiling_[0]) {
                    cache_.reset();
                    cached_bytes_ = 0;
                }
                if (!loaded_)
                    ceiling_[0] = cached_bytes_;
            }
            if (control)
                control(loaded() ? "resized" : "offloaded");
            return true;
        }

        struct Executing {
            InferenceOwner& owner;

            ~Executing() {
                std::lock_guard guard(owner.mutex_);
                owner.executing_ = false;
                owner.model_ = owner.resident_model_;
            }
        } executing{*this};

        prepare_job(job);
        if (job->cancel.load()) {
            finish(job, JobState::cancelled, "");
            return true;
        }
        if (!job->error.is_null()) {
            finish(job, JobState::failed, job->error);
            return true;
        }
        const auto& request = job->request;
        bool execution_started = false;
        std::vector<std::shared_ptr<Job>> jobs{job};
        try {
            if (request.operation == Operation::download
                || request.operation == Operation::configure) {
                finish(job, JobState::succeeded, Json::object());
                return true;
            }
            if (request.operation == Operation::unload) {
                cleanup(true);
                finish(job, JobState::succeeded, Json::object());
                return true;
            }
            if (!engine_ || resident_model_ != request.model
                || resident_workload_ != request.workload
                || resident_configuration_ != request.configuration
                || request.operation == Operation::load) {
                bool swapped = false;
                if (engine_ && resident_workload_ == request.workload
                    && resident_model_ != request.model
                    && request.operation != Operation::load) {
                    auto free = bounded_probe();
                    resources_->refresh_available(free);
                    InferenceTrace tracing(request.trace, "hot_swap");
                    swapped = engine_->try_hot_swap(request, free, job->cancel);
                    if (swapped) {
                        resident_model_ = request.model;
                        resident_configuration_ = request.configuration;
                        {
                            std::lock_guard guard(mutex_);
                            model_ = resident_model_;
                        }
                    }
                }
                if (!swapped) {
                    cleanup(
                        true
                    );  // Preserve completed state before freeing the model.
                    if (cache_
                        && (cache_->model != request.model
                            || cache_->configuration != request.configuration
                            || cache_->workload != request.workload))
                        clear_detached();
                    auto free = bounded_probe();
                    resources_->reset_capacity(free);
                    engine_ = factory_(request.workload, resources_);
                    if (!engine_)
                        throw std::runtime_error("unsupported_workload");
                    publish_(request.id, JobState::loading, "");
                    {
                        InferenceTrace tracing(request.trace, "load");
                        engine_->load(request, free, job->cancel);
                    }
                    if (cache_) {
                        engine_->restore_cache(std::move(cache_->state));
                        clear_detached();
                    }
                    resident_model_ = request.model;
                    resident_workload_ = request.workload;
                    resident_configuration_ = request.configuration;
                    {
                        std::lock_guard guard(mutex_);
                        model_ = resident_model_;
                    }
                }
            }
            if (job->cancel.load()) {
                cleanup();
                finish(job, JobState::cancelled, "");
                return true;
            }
            // Request-local scratch and context admission is required even when
            // the same model stays resident. No inference runs in prepare().
            auto available = bounded_probe();
            resources_->refresh_available(available);
            const auto capacity = engine_->batch_capacity(request, available);
            bool blocked = false;
            std::size_t images = image_count(request);
            if (capacity > images && compatible_images(request, request)) {
                // Snapshot candidates without holding the transport lock during
                // preparation. Jobs remain in the FIFO until terminal delivery.
                std::vector<std::shared_ptr<Job>> candidates;
                {
                    std::lock_guard guard(mutex_);
                    candidates.assign(std::next(queue_.begin()), queue_.end());
                }
                for (const auto& candidate : candidates) {
                    if (candidate->cancel.load()
                        || candidate->request.workload != Workload::image
                        || candidate->request.operation != Operation::generate) {
                        blocked = true;
                        break;
                    }
                    prepare_job(candidate);
                    if (!candidate->error.is_null() || candidate->cancel.load()
                        || !compatible_images(request, candidate->request)
                        || image_count(candidate->request) > capacity - images) {
                        blocked = true;
                        break;
                    }
                    jobs.push_back(candidate);
                    images += image_count(candidate->request);
                    if (images == capacity)
                        break;
                }
                // A producer may have fewer images to supply than worker capacity.
                // Scan the complete compatible FIFO prefix first: this hint only
                // shortens waiting, never limits an already queued batch.
                const auto target = std::min<std::size_t>(
                    capacity,
                    std::get<ImageRequest>(request.input)
                        .batch_collection_target.value_or(capacity)
                );
                if (!blocked && images < target
                    && clock_() - job->submitted < std::chrono::seconds(10))
                    return false;
            }
            std::vector<InferenceBatchItem> batch;
            batch.reserve(jobs.size());
            for (const auto& current : jobs)
                batch.push_back({&current->request, &current->cancel});
            for (;;) {
                try {
                    CudaPhaseScope shared_cuda(
                        std::any_of(
                            batch.begin(),
                            batch.end(),
                            [](const auto& item) { return bool(item.request->trace); }
                        ),
                        batch.size()
                    );
                    std::vector<std::unique_ptr<InferenceTrace>> tracing;
                    tracing.reserve(batch.size());
                    for (const auto& item : batch)
                        tracing.push_back(
                            std::make_unique<InferenceTrace>(
                                item.request->trace, "admission", shared_cuda.context()
                            )
                        );
                    engine_->prepare_batch(batch, available);
                    break;
                } catch (const ResourceExhausted&) {
                    if (jobs.size() == 1)
                        throw;
                    // A later prompt or the combined host buffers may not fit.
                    // Retain that suffix in the FIFO and admit the oldest prefix.
                    jobs.pop_back();
                    batch.pop_back();
                }
            }
            if (std::all_of(jobs.begin(), jobs.end(), [](const auto& current) {
                    return current->cancel.load();
                })) {
                cleanup();
                finish_batch(jobs, "");
                return true;
            }
            for (const auto& current : jobs)
                if (!current->cancel.load())
                    publish_(current->request.id, JobState::running, "");
            execution_started = true;
            std::vector<InferenceBatchResult> results;
            {
                struct PreemptHookGuard {
                    InferenceEngine* engine = nullptr;

                    ~PreemptHookGuard() {
                        if (engine)
                            engine->set_preempt_hooks({});
                    }
                } hook_guard;

                if (jobs.size() == 1 && request.priority == Priority::background) {
                    hook_guard.engine = engine_.get();
                    engine_->set_preempt_hooks(
                        {[this]() -> bool {
                             return interactive_waiting_.load(std::memory_order_acquire)
                                    && preempt_depth_ == 0
                                    && interactive_streak_ < max_priority_streak_;
                         },
                         [this]() -> bool { return run_preempting_interactive(); }}
                    );
                }
                CudaPhaseScope shared_cuda(
                    std::any_of(
                        batch.begin(),
                        batch.end(),
                        [](const auto& item) { return bool(item.request->trace); }
                    ),
                    batch.size()
                );
                std::vector<std::unique_ptr<InferenceTrace>> tracing;
                tracing.reserve(batch.size());
                for (const auto& item : batch)
                    tracing.push_back(
                        std::make_unique<InferenceTrace>(
                            item.request->trace, "execute", shared_cuda.context()
                        )
                    );
                results = engine_->execute_batch(batch);
            }
            if (results.size() != jobs.size())
                throw std::runtime_error("batch_result_count");
            if (std::any_of(
                    jobs.begin(),
                    jobs.end(),
                    [](const auto& current) { return current->cancel.load(); }
                )
                || std::any_of(results.begin(), results.end(), [](const auto& result) {
                       return !result.failure.is_null();
                   }))
                cleanup();
            else if (compatible_images(request, request)) {
                // execute_batch has recorded successful measurements and released
                // request scratch. This fresh projection is a producer hint, not
                // a reservation: the next FIFO batch always repeats admission.
                try {
                    auto free = bounded_probe();
                    resources_->refresh_available(free);
                    const auto next = std::clamp<std::size_t>(
                        engine_->batch_capacity(request, free),
                        1,
                        std::min<std::size_t>(limit_, 32)
                    );
                    for (auto& result : results)
                        if (result.result.is_object())
                            result.result["next_batch_capacity"] = next;
                } catch (const std::exception&) {
                    // A failed advisory probe cannot discard completed images.
                }
                // Transport cancellation may arrive during that extra probe or
                // projection. Discard advice and release the resident model before
                // publishing cancellation, just as on the normal execution path.
                if (std::any_of(jobs.begin(), jobs.end(), [](const auto& current) {
                        return current->cancel.load();
                    })) {
                    for (auto& result : results)
                        if (result.result.is_object())
                            result.result.erase("next_batch_capacity");
                    cleanup();  // Cleanup failures must escape the advisory catch.
                }
            }
            for (std::size_t index = 0; index < jobs.size(); ++index) {
                const auto& current = jobs[index];
                if (current->cancel.load()) {
                    // Cancellation can arrive during a previous terminal's
                    // publication, after the batch-wide cleanup check.
                    if (engine_)
                        cleanup();
                    finish(current, JobState::cancelled, "");
                } else if (!results[index].failure.is_null())
                    finish(current, JobState::failed, results[index].failure);
                else {
                    if (request.workload == Workload::llm
                        && (request.operation == Operation::completion
                            || request.operation == Operation::generate))
                        cache_used_ = clock_();
                    finish(current, JobState::succeeded, results[index].result);
                }
            }
            return true;
        } catch (const CleanupFailure&) {
            throw;
        } catch (const PublicationFailure&) {
            throw;
        } catch (const ResourceExhausted& error) {
            clear_detached();  // Optional RAM state must never block admission.
            const std::string reason = error.what();
            const bool host_pressure = reason.find("host_headroom") != std::string::npos
                                       || reason == "chat_request_headroom";
            cleanup(!execution_started && !host_pressure && !job->cancel.load());
            if (execution_started) {
                finish_batch(jobs, "admission_after_execution");
                return true;
            }
            if (job->cancel.load()) {
                finish(job, JobState::cancelled, "");
                return true;
            }
            // The reason tells the API which memory the engine could not get.
            {
                std::lock_guard guard(mutex_);
                waiting_admission_ = true;
            }
            publish_(
                request.id, JobState::waiting_for_resources, {{"error", error.what()}}
            );
            return false;
        } catch (const RequestError& error) {
            const Json failure{{"error", error.what()}, {"status_code", error.status}};
            cleanup();
            finish_batch(jobs, failure);
            return true;
        } catch (const std::exception& error) {
            const std::string diagnostic = error.what();
            cleanup();  // Failed cleanup poisons the owner and retains the FIFO head.
            finish_batch(jobs, diagnostic);
            return true;
        }
    }

    void shutdown() {
        stop();
        {
            std::lock_guard guard(mutex_);
            for (const auto& job : queue_)
                job->request.prepared = true;
        }
        while (pending())
            advance();
        clear_detached();
        cleanup();
    }

    std::size_t pending() const {
        std::lock_guard guard(mutex_);
        return queue_.size();
    }

    Snapshot snapshot() const {
        std::lock_guard guard(mutex_);
        return memory_snapshot();
    }

    // Physical free memory bounded by the granted budget, for engines that
    // size work from their own probes.
    Footprint bounded_probe() {
        auto free = probe_();
        std::lock_guard guard(mutex_);
        if (free.size() != ceiling_.size())
            throw std::runtime_error("probe_shape");
        for (std::size_t i = 0; i < free.size(); ++i) {
            const auto kept = i == 0 ? cached_bytes_ : 0;
            free[i] = std::min(free[i], ceiling_[i] > kept ? ceiling_[i] - kept : 0);
        }
        return free;
    }

private:
    bool loaded() const {
        std::lock_guard guard(mutex_);
        return loaded_;
    }

    struct Job {
        Job(InferenceRequest q, std::chrono::steady_clock::time_point time)
            : request(std::move(q)), submitted(time) {
        }

        InferenceRequest request;
        Json error;
        std::chrono::steady_clock::time_point submitted;
        std::atomic_bool cancel{false};
    };

    static std::size_t image_count(const InferenceRequest& request) {
        const auto* input = std::get_if<ImageRequest>(&request.input);
        return input ? input->count : 1;
    }

    void prepare_job(const std::shared_ptr<Job>& job) {
        if (job->request.prepared || job->cancel.load())
            return;
        publish_(job->request.id, JobState::preparing, "");
        try {
            if (!prepare_)
                throw std::runtime_error("preparation_unavailable");
            InferenceTrace tracing(job->request.trace, "prepare");
            prepare_(job->request, job->cancel);
        } catch (const RequestError& error) {
            job->error = {{"error", error.what()}, {"status_code", error.status}};
        } catch (const std::exception& error) {
            job->error = error.what();
        }
        job->request.prepared = true;
    }

    void
    finish_batch(const std::vector<std::shared_ptr<Job>>& jobs, const Json& error) {
        for (const auto& current : jobs)
            finish(
                current,
                current->cancel.load() ? JobState::cancelled : JobState::failed,
                error
            );
    }

    struct SavedCache {
        std::unique_ptr<InferenceCache> state;
        std::string model;
        EngineConfiguration configuration;
        Workload workload;
    };

    // Called with mutex_ held; detached bytes stay charged after model cleanup.
    Snapshot memory_snapshot() const {
        auto state = resources_->snapshot();
        state.used[0] += cached_bytes_;
        state.residents += cached_bytes_ ? 1 : 0;
        return state;
    }

    void clear_detached() {
        cache_.reset();
        std::lock_guard guard(mutex_);
        cached_bytes_ = 0;
    }

    bool maintain_cache(const std::function<void(const char*)>& control) {
        const auto now = clock_();
        std::chrono::seconds idle;
        {
            std::lock_guard guard(mutex_);
            if (!queue_.empty() || now < next_cache_probe_)
                return false;
            next_cache_probe_ = now + std::chrono::seconds(1);
            idle = cache_idle_;
            executing_ = true;
        }
        try {
            const bool expired = cache_used_ && now - *cache_used_ >= idle;
            const bool pressure = (cache_ || cache_used_) && probe_().at(0) == 0;
            if (expired || pressure) {
                clear_detached();
                if (engine_)
                    engine_->discard_cache();
                cache_used_.reset();
            }
            {
                std::lock_guard guard(mutex_);
                if (!loaded_)
                    ceiling_[0] = cached_bytes_;
                executing_ = false;
            }
            if ((expired || pressure) && control)
                control("cache_released");
            return expired || pressure;
        } catch (...) {
            std::lock_guard guard(mutex_);
            executing_ = false;
            throw;
        }
    }

    void cleanup(bool preserve = false) {
        if (!preserve)
            clear_detached();
        try {
            if (engine_ && preserve) {
                clear_detached();
                // State is optional. Failure to snapshot still permits model
                // eviction; physical cleanup remains mandatory below.
                try {
                    if (probe_().at(0) > 0) {
                        auto state = engine_->take_cache();
                        if (state) {
                            const auto bytes = state->bytes();
                            cache_ = std::make_unique<SavedCache>(SavedCache{
                                std::move(state),
                                resident_model_,
                                resident_configuration_,
                                resident_workload_
                            });
                            std::lock_guard guard(mutex_);
                            cached_bytes_ = bytes;
                        }
                    }
                } catch (const std::exception&) {
                    clear_detached();
                }
            }
            if (engine_)
                engine_->close();
            engine_.reset();
            resident_model_.clear();
            auto state = resources_->snapshot();
            if (state.residents
                || std::any_of(state.used.begin(), state.used.end(), [](auto n) {
                       return n != 0;
                   }))
                throw std::runtime_error("cleanup_unconfirmed");
        } catch (...) {
            std::lock_guard guard(mutex_);
            poisoned_ = true;
            throw CleanupFailure("cleanup_unconfirmed");
        }
    }

    void publish_terminal(
        const std::shared_ptr<Job>& job, JobState state, const Json& result
    ) {
        try {
            if (state == JobState::failed && !result.is_object())
                publish_(
                    job->request.id, state, {{"error", result}, {"status_code", 502}}
                );
            else
                publish_(job->request.id, state, result);
        } catch (...) {
            std::lock_guard guard(mutex_);
            poisoned_ = true;
            throw PublicationFailure("terminal_publication_failed");
        }
    }

    // Runs waiting interactive jobs compatible with the currently resident
    // engine while a background job has cooperatively suspended its state.
    bool run_preempting_interactive() {
        if (preempt_depth_ > 0 || !engine_)
            return false;

        struct DepthGuard {
            std::size_t& depth;

            ~DepthGuard() {
                --depth;
            }
        } guard{++preempt_depth_};

        bool ran_any = false;
        while (interactive_streak_ < max_priority_streak_) {
            std::shared_ptr<Job> interactive;
            {
                std::lock_guard lock(mutex_);
                if (!loaded_ || release_requested_ || queue_.size() < 2) {
                    interactive_waiting_.store(false, std::memory_order_release);
                    break;
                }
                const auto it = std::find_if(
                    std::next(queue_.begin()), queue_.end(), [this](const auto& item) {
                        return item->request.priority == Priority::interactive
                               && !item->cancel.load()
                               && item->request.workload == resident_workload_
                               && item->request.operation != Operation::unload;
                    }
                );
                if (it == queue_.end()) {
                    interactive_waiting_.store(false, std::memory_order_release);
                    break;
                }
                interactive = *it;
                queue_.erase(it);
                ++interactive_streak_;
            }

            prepare_job(interactive);
            if (interactive->cancel.load()) {
                publish_terminal(interactive, JobState::cancelled, "");
                continue;
            }
            if (!interactive->error.is_null()) {
                publish_terminal(interactive, JobState::failed, interactive->error);
                continue;
            }

            const auto& req = interactive->request;
            auto available = bounded_probe();
            resources_->refresh_available(available);
            const bool same_loaded = req.model == resident_model_
                                     && req.configuration == resident_configuration_
                                     && req.workload == resident_workload_;
            if (!same_loaded) {
                bool swapped = false;
                if (req.configuration == resident_configuration_
                    && req.workload == resident_workload_) {
                    try {
                        swapped =
                            engine_->try_hot_swap(req, available, interactive->cancel);
                    } catch (...) {
                        swapped = false;
                    }
                }
                if (!swapped) {
                    // Incompatible model requiring full reload: put back behind head
                    // so normal between-request scheduling handles it cleanly.
                    std::lock_guard lock(mutex_);
                    queue_.insert(std::next(queue_.begin()), interactive);
                    interactive_waiting_.store(false, std::memory_order_release);
                    break;
                }
                resident_model_ = req.model;
                {
                    std::lock_guard lock(mutex_);
                    model_ = resident_model_;
                }
            }

            ran_any = true;
            try {
                engine_->prepare(req, available, interactive->cancel);
                if (interactive->cancel.load()) {
                    publish_terminal(interactive, JobState::cancelled, "");
                    continue;
                }
                publish_(req.id, JobState::running, "");
                auto result = engine_->execute(req, interactive->cancel);
                if (interactive->cancel.load()) {
                    publish_terminal(interactive, JobState::cancelled, "");
                } else {
                    if (req.workload == Workload::llm
                        && (req.operation == Operation::completion
                            || req.operation == Operation::generate))
                        cache_used_ = clock_();
                    publish_terminal(interactive, JobState::succeeded, result);
                }
            } catch (const RequestError& error) {
                publish_terminal(
                    interactive,
                    JobState::failed,
                    {{"error", error.what()}, {"status_code", error.status}}
                );
            } catch (const std::exception& error) {
                publish_terminal(interactive, JobState::failed, error.what());
            }
        }
        std::string bg_id;
        {
            std::lock_guard lock(mutex_);
            if (!queue_.empty())
                bg_id = queue_.front()->request.id;
            const bool more =
                queue_.size() >= 2
                && std::any_of(
                    std::next(queue_.begin()), queue_.end(), [](const auto& item) {
                        return item->request.priority == Priority::interactive
                               && !item->cancel.load();
                    }
                );
            interactive_waiting_.store(more, std::memory_order_release);
        }
        if (ran_any && !bg_id.empty()) {
            // Re-bind streaming callbacks (`WorkerHost::channel.active`) back to
            // the resumed background request before it emits its next token.
            publish_(bg_id, JobState::running, "");
        }
        return ran_any;
    }

    void finish(const std::shared_ptr<Job>& job, JobState state, const Json& result) {
        {
            std::lock_guard guard(mutex_);
            if (queue_.empty() || queue_.front() != job)
                throw std::runtime_error("fifo_ownership");
            queue_.pop_front();  // Terminal execution is committed before transport
                                 // delivery.
            waiting_admission_ = false;
        }
        publish_terminal(job, state, result);
    }

    static constexpr std::size_t max_priority_streak_ = 3;
    std::unique_ptr<SavedCache> cache_;
    Bytes cached_bytes_ =
        0;  // Protected by mutex_; state itself is execution-thread owned.
    std::optional<std::chrono::steady_clock::time_point> cache_used_;
    std::chrono::steady_clock::time_point next_cache_probe_{};
    std::chrono::seconds cache_idle_{3600};
    Footprint ceiling_;
    Footprint release_prev_ceiling_;
    std::shared_ptr<Resources> resources_;
    Factory factory_;
    Probe probe_;
    Publish publish_;
    Prepare prepare_;
    Clock clock_;
    std::size_t limit_;
    std::size_t interactive_streak_ = 0;
    std::size_t preempt_depth_ = 0;
    Priority executing_priority_ = Priority::interactive;
    std::atomic_bool interactive_waiting_{false};
    bool waiting_admission_ = false;
    mutable std::mutex mutex_;
    std::deque<std::shared_ptr<Job>> queue_;
    std::unique_ptr<InferenceEngine> engine_;
    std::string resident_model_;
    EngineConfiguration resident_configuration_;
    Workload resident_workload_ = Workload::llm;
    bool stopping_ = false, poisoned_ = false;
    bool loaded_, executing_ = false, release_requested_ = false;
    bool discard_requested_ = false;
    std::string model_;
    std::function<void(const char*)> control_;
};
}  // namespace kadan::serving
