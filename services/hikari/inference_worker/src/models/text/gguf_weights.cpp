// GGUF text model plumbing; arithmetic follows llama.cpp
// 6420cf5dd588c68e48657a0bbd82bb3bd5ac7209 (ggml-cpu ops.cpp).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#include <ggml.h>

#include "cpu_matvec.hpp"
#include "gguf_model.hpp"
#include "kadan/gguf_quantization.hpp"
#include "kadan/inkling_variant.hpp"
#include "kadan/quantization.hpp"
#include "kadan/weight_inventory.hpp"

namespace kadan::text {
namespace {
inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline std::uint64_t hybrid_cache_key(std::uint32_t matrix_id, std::size_t expert) {
    return (std::uint64_t(matrix_id) << 32) | std::uint64_t(expert & 0xffffffffu);
}
}  // namespace

void need(bool condition, const char* error) {
    if (!condition)
        throw std::runtime_error(error);
}

Workers::Workers(std::size_t threads) {
    try {
        for (std::size_t i = 0; i < threads; ++i)
            threads_.emplace_back([this] { work(); });
    } catch (...) {
        stop_atomic_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard lock(mutex_);
        }
        start_.notify_all();
        for (auto& thread : threads_)
            thread.join();
        throw;
    }
}

Workers::~Workers() {
    stop_atomic_.store(true, std::memory_order_seq_cst);
    {
        std::lock_guard lock(mutex_);
    }
    start_.notify_all();
    for (auto& thread : threads_)
        thread.join();
}

void Workers::drain() {
    for (std::size_t i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < count_;)
        try {
            task_(i);
        } catch (...) {
            std::lock_guard lock(mutex_);
            if (!error_)
                error_ = std::current_exception();
        }
}

void Workers::work() {
    constexpr unsigned kSpinIters = 12000;
    std::size_t seen = 0;
    for (;;) {
        std::size_t g = generation_atomic_.load(std::memory_order_acquire);
        if (g == seen && !stop_atomic_.load(std::memory_order_acquire)) {
            for (unsigned s = 0; s < kSpinIters; ++s) {
                cpu_pause();
                g = generation_atomic_.load(std::memory_order_acquire);
                if (g != seen || stop_atomic_.load(std::memory_order_acquire))
                    break;
            }
        }
        if (g == seen && !stop_atomic_.load(std::memory_order_acquire)) {
            std::unique_lock lock(mutex_);
            sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
            start_.wait(lock, [&] {
                return stop_atomic_.load(std::memory_order_acquire)
                       || generation_atomic_.load(std::memory_order_acquire) != seen;
            });
            sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
            g = generation_atomic_.load(std::memory_order_acquire);
        }
        if (stop_atomic_.load(std::memory_order_acquire))
            return;
        seen = g;
        drain();
        if (active_atomic_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
            if (waiter_sleeping_.load(std::memory_order_seq_cst)) {
                std::lock_guard lock(mutex_);
                done_.notify_one();
            }
        }
    }
}

void Workers::start(std::size_t count, std::function<void(std::size_t)> body) {
    need(!started_, "gguf_text_workers_busy");
    if (threads_.empty()) {
        for (std::size_t i = 0; i < count; ++i)
            body(i);
        return;
    }
    task_ = std::move(body);
    count_ = count;
    next_.store(0, std::memory_order_relaxed);
    error_ = nullptr;
    started_ = true;
    active_atomic_.store(threads_.size(), std::memory_order_relaxed);
    const std::size_t next_gen = ++generation_;
    generation_atomic_.store(next_gen, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard lock(mutex_);
        start_.notify_all();
    }
}

void Workers::wait() {
    if (!started_)
        return;
    constexpr unsigned kWaitSpinIters = 12000;
    if (active_atomic_.load(std::memory_order_acquire) != 0) {
        for (unsigned s = 0; s < kWaitSpinIters; ++s) {
            cpu_pause();
            if (active_atomic_.load(std::memory_order_acquire) == 0)
                break;
        }
    }
    if (active_atomic_.load(std::memory_order_acquire) != 0) {
        std::unique_lock lock(mutex_);
        waiter_sleeping_.store(true, std::memory_order_seq_cst);
        done_.wait(lock, [&] {
            return active_atomic_.load(std::memory_order_acquire) == 0;
        });
        waiter_sleeping_.store(false, std::memory_order_relaxed);
    }
    started_ = false;
    task_ = {};
    if (error_)
        std::rethrow_exception(std::exchange(error_, nullptr));
}

void Workers::run(std::size_t count, const std::function<void(std::size_t)>& body) {
    if (count < 2 || threads_.empty()) {
        for (std::size_t i = 0; i < count; ++i)
            body(i);
        return;
    }
    start(count, body);
    drain();
    wait();
}

GgufWeights::GgufWeights(
    const char* root, const std::atomic_bool* cancel, const char* companion_ple
) {
    if (cancel)
        cancel_ = cancel;
    check_cancel();
    gguf_ = std::make_unique<checkpoint::GgufCheckpoint>(
        root, *cancel_, companion_ple ? std::string(companion_ple) : std::string{}
    );
    need(!gguf_->has("prism.hadamard.sign_values"), "gguf_text_hadamard_unsupported");
    for (std::size_t i = 0; i < gguf_->tensor_count(); ++i) {
        const auto& tensor = gguf_->tensor_at(i);
        // Companion PLE/Engram shards are host-RAM/disk tables and never live in
        // GPU VRAM or the backbone packed-weight offload budget.
        if (gguf_->is_companion_tensor(tensor.name))
            continue;
        packed_ = checkpoint::weight_bytes_add(packed_, tensor.bytes);
    }
}

GgufWeights::~GgufWeights() {
    clear_hybrid_host_cache();
}

void GgufWeights::check_cancel() const {
    need(!cancel_->load(), "gguf_text_cancelled");
}

void GgufWeights::bind(const std::string& name) {
    need(bound_.insert(name).second, "gguf_text_duplicate_binding");
}

void GgufWeights::vector(
    const std::string& name, std::initializer_list<std::uint64_t> shape
) {
    const auto& tensor = gguf_->tensor(name);
    need(tensor.type == 0 && tensor.rank == shape.size(), "gguf_text_vector");
    std::size_t i = 0, count = 1;
    for (auto size : shape) {
        need(tensor.shape[i++] == size, "gguf_text_vector");
        count *= size;
    }
    need(count <= (64ULL << 20), "gguf_text_vector_bound");
    bind(name);
    vectors_.emplace(name, count);
}

void GgufWeights::matrix(
    const std::string& name, std::size_t rows, std::size_t columns, std::size_t experts
) {
    const auto& tensor = gguf_->tensor(name);
    need(
        tensor.rank == (experts == 1 ? 2 : 3) && tensor.shape[0] == columns
            && tensor.shape[1] == rows && tensor.shape[2] == experts
            && (tensor.type == 0 || gguf::encoding(tensor.type)),
        "gguf_text_matrix"
    );
    bind(name);
    std::unique_ptr<std::atomic<const std::byte*>[]> ptrs;
    if (experts > 0) {
        ptrs = std::make_unique<std::atomic<const std::byte*>[]>(experts);
        for (std::size_t i = 0; i < experts; ++i)
            ptrs[i].store(nullptr, std::memory_order_relaxed);
    }
    matrices_.emplace(
        name,
        Matrix{
            rows,
            columns,
            experts,
            next_matrix_id_++,
            is_inkling_variant_tensor(name),
            {},
            std::move(ptrs)
        }
    );
    execution_ = checkpoint::weight_bytes_add(
        execution_, std::uint64_t(rows) * columns * experts * sizeof(float)
    );
}

void GgufWeights::table(
    const std::string& name, std::size_t rows, std::size_t columns, std::size_t experts
) {
    const auto& tensor = gguf_->tensor(name);
    need(
        tensor.rank == (experts == 1 ? 2 : 3) && tensor.shape[0] == columns
            && tensor.shape[1] == rows && tensor.shape[2] == experts
            && (tensor.type == 0 || gguf::encoding(tensor.type)),
        "gguf_text_table"
    );
    bind(name);
    std::unique_ptr<std::atomic<const std::byte*>[]> ptrs;
    if (experts > 0) {
        ptrs = std::make_unique<std::atomic<const std::byte*>[]>(experts);
        for (std::size_t i = 0; i < experts; ++i)
            ptrs[i].store(nullptr, std::memory_order_relaxed);
    }
    matrices_.emplace(
        name,
        Matrix{
            rows,
            columns,
            experts,
            next_matrix_id_++,
            is_inkling_variant_tensor(name),
            {},
            std::move(ptrs)
        }
    );
}

Vec GgufWeights::decode(const std::string& name) const {
    const auto it = matrices_.find(name);
    need(it != matrices_.end(), "gguf_text_missing_matrix");
    const auto& m = it->second;
    const auto count = m.rows * m.columns;
    need(count * m.experts <= (64ULL << 20), "gguf_text_decode_bound");
    Vec output(count * m.experts);
    for (std::size_t e = 0; e < m.experts; ++e)
        gguf_->read_rows(
            name, e, 0, std::span(output).subspan(e * count, count), *cancel_
        );
    return output;
}

void GgufWeights::skip(std::string_view prefix) {
    skipped_.emplace_back(prefix);
}

void GgufWeights::finish() {
    for (std::size_t i = 0; i < gguf_->tensor_count(); ++i) {
        const auto& name = gguf_->tensor_at(i).name;
        const bool skipped =
            std::any_of(skipped_.begin(), skipped_.end(), [&](const auto& prefix) {
                return name.starts_with(prefix);
            });
        need(bound_.contains(name) != skipped, "gguf_text_unbound_tensor");
    }
}

Vec GgufWeights::read(const std::string& name) const {
    const auto it = vectors_.find(name);
    need(it != vectors_.end(), "gguf_text_missing_vector");
    Vec output(it->second);
    gguf_->read_vector(name, output, *cancel_);
    return output;
}

void GgufWeights::rows(
    const std::string& name, std::size_t first, std::span<float> output
) const {
    const auto it = matrices_.find(name);
    need(
        it != matrices_.end() && it->second.experts == 1
            && output.size() % it->second.columns == 0,
        "gguf_text_rows"
    );
    const auto rt = resident_tables_.find(name);
    if (rt != resident_tables_.end()) {
        check_cancel();
        const auto& table = rt->second;
        const std::size_t count = output.size() / table.columns;
        need(first <= table.rows && count <= table.rows - first, "gguf_row_range");
        const auto type = static_cast<ggml_type>(table.type);
        const auto to_float =
            type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(type)->to_float;
        for (std::size_t r = 0; r < count; ++r) {
            check_cancel();
            const auto* src = table.data.get() + (first + r) * table.row_bytes;
            auto dst = output.subspan(r * table.columns, table.columns);
            if (type == GGML_TYPE_F32)
                std::memcpy(dst.data(), src, table.row_bytes);
            else
                to_float(src, dst.data(), std::int64_t(table.columns));
            need(quantization::all_finite(dst), "gguf_nonfinite_weight");
        }
        return;
    }
    gguf_->read_rows(name, 0, first, output, *cancel_);
}

void GgufWeights::gather_rows(
    const std::string& name,
    std::span<const std::uint64_t> row_indices,
    std::span<float> output
) const {
    const auto it = matrices_.find(name);
    need(
        it != matrices_.end() && it->second.experts == 1
            && output.size() == row_indices.size() * it->second.columns,
        "gguf_text_rows"
    );
    const auto rt = resident_tables_.find(name);
    if (rt != resident_tables_.end()) {
        check_cancel();
        const auto& table = rt->second;
        for (const auto row_index : row_indices)
            need(row_index < table.rows, "gguf_row_range");
        const auto type = static_cast<ggml_type>(table.type);
        const auto to_float =
            type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(type)->to_float;
        for (std::size_t i = 0; i < row_indices.size(); ++i) {
            check_cancel();
            const auto* src = table.data.get() + row_indices[i] * table.row_bytes;
            auto dst = output.subspan(i * table.columns, table.columns);
            if (type == GGML_TYPE_F32)
                std::memcpy(dst.data(), src, table.row_bytes);
            else
                to_float(src, dst.data(), std::int64_t(table.columns));
            need(quantization::all_finite(dst), "gguf_nonfinite_weight");
        }
        return;
    }
    gguf_->read_indexed_rows(name, 0, row_indices, output, *cancel_);
}

bool GgufWeights::pin_table_in_ram(const std::string& name, Bytes budget_bytes) const {
    check_cancel();
    const auto it = matrices_.find(name);
    need(it != matrices_.end() && it->second.experts == 1, "gguf_text_table");
    if (resident_tables_.contains(name))
        return true;
    const auto& tensor = gguf_->tensor(name);
    if (tensor.bytes == 0 || tensor.bytes > budget_bytes)
        return false;
    ResidentTable table;
    table.bytes = tensor.bytes;
    table.rows = it->second.rows;
    table.columns = it->second.columns;
    table.type = tensor.type;
    table.row_bytes =
        ggml_row_size(static_cast<ggml_type>(tensor.type), std::int64_t(table.columns));
    table.data.reset(new std::byte[table.bytes]);
    gguf_->read_packed_rows(
        name, 0, 0, std::span<std::byte>(table.data.get(), table.bytes), *cancel_
    );
    if (tensor.type == 0) {
        const std::span values(
            reinterpret_cast<const float*>(table.data.get()), table.rows * table.columns
        );
        need(quantization::all_finite(values), "gguf_text_nonfinite_weight");
    }
    resident_tables_.emplace(name, std::move(table));
    return true;
}

bool GgufWeights::table_in_ram(const std::string& name) const {
    return resident_tables_.contains(name);
}

void GgufWeights::release_table_ram(const std::string& name) const {
    resident_tables_.erase(name);
}

Bytes GgufWeights::table_bytes(const std::string& name) const {
    const auto it = matrices_.find(name);
    need(it != matrices_.end(), "gguf_text_missing_matrix");
    return gguf_->tensor(name).bytes;
}

// Applies one placement decision: device evictions leave the banks, host
// evictions free RAM, and a newly RAM-placed slice is read once from disk.
void GgufWeights::place(
    DenseCompute& compute,
    const SliceKey& key,
    Bytes bytes,
    Placement::Decision& decision
) const {
    if (!budgeted_) {
        Bytes device = 0;
        for (const auto& placement : compute.weight_placement())
            device += placement.planned_bytes;
        // Without a device plan every slice is retained by the banks' own policy.
        placement_.budgets(device ? device / 10 * 9 : ~Bytes(0), ram_budget_);
        budgeted_ = true;
    }
    // Only routed experts move between tiers; every other matrix is pinned.
    decision = placement_.use(key, bytes, matrices_.at(key.tensor).experts == 1);
    if (!decision.device_evicted.empty()) {
        std::vector<WeightIdentity> released;
        released.reserve(decision.device_evicted.size());
        for (const auto& slice : decision.device_evicted)
            released.push_back(tensor_identity(slice.tensor, slice.expert));
        compute.release_weights(released);
    }
    for (const auto& slice : decision.ram_evicted)
        ram_.erase(slice);
    if (decision.ram && !ram_.contains(key)) {
        const auto& m = matrices_.at(key.tensor);
        const auto& source_gguf = tensor_checkpoint(key.tensor);
        std::vector<std::byte> slice(bytes);
        source_gguf.read_packed_rows(key.tensor, key.expert, 0, slice, *cancel_);
        if (source_gguf.tensor(key.tensor).type == 0) {
            const std::span values(
                reinterpret_cast<const float*>(slice.data()), m.rows * m.columns
            );
            need(
                std::all_of(
                    values.begin(),
                    values.end(),
                    [](float v) { return std::isfinite(v); }
                ),
                "gguf_text_nonfinite_weight"
            );
        }
        ram_.emplace(key, std::move(slice));
    }
}

Vec GgufWeights::project(
    DenseCompute& compute,
    const std::string& name,
    std::span<const float> input,
    std::size_t expert
) const {
    const Projection request{name, input, expert};
    return std::move(project(compute, std::span(&request, 1)).front());
}

std::vector<Vec> GgufWeights::project(
    DenseCompute& compute, std::span<const Projection> requests
) const {
    check_cancel();
    const auto started = std::chrono::steady_clock::now();
    check_unchanged();

    struct Prepared {
        const Matrix* matrix;
        const checkpoint::GgufTensor* tensor;
        SliceKey key;
        Bytes bytes, row_bytes;
        bool device;
        WeightIdentity identity;
        DenseCompute::GgufWeightSource source;
    };

    std::vector<Prepared> prepared;
    prepared.reserve(requests.size());
    std::vector<Vec> outputs(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& request = requests[i];
        const auto it = matrices_.find(request.name);
        need(it != matrices_.end(), "gguf_text_missing_matrix");
        const auto& m = it->second;
        need(
            !request.input.empty() && request.input.size() % m.columns == 0
                && request.expert < m.experts,
            "gguf_text_projection_shape"
        );
        const auto& source_gguf = tensor_checkpoint(request.name);
        const auto& tensor = source_gguf.tensor(request.name);
        need(tensor.type == 0 || gguf::encoding(tensor.type), "gguf_text_encoding");
        SliceKey key{request.name, request.expert};
        const Bytes bytes = tensor.bytes / m.experts;
        Placement::Decision decision;
        place(compute, key, bytes, decision);
        // A later slice of this batch may displace an earlier one.
        for (const auto& evicted : decision.device_evicted)
            for (auto& earlier : prepared)
                if (earlier.key == evicted)
                    earlier.device = false;
        outputs[i].resize(request.input.size() / m.columns * m.rows);
        const auto row_bytes = bytes / m.rows;
        // RAM slices are looked up when read: later placements may evict them.
        auto source =
            [this, key, row_bytes](std::size_t first, std::span<std::byte> to) {
                const auto cached = ram_.find(key);
                if (cached != ram_.end())
                    std::memcpy(
                        to.data(), cached->second.data() + first * row_bytes, to.size()
                    );
                else
                    tensor_checkpoint(key.tensor)
                        .read_packed_rows(key.tensor, key.expert, first, to, *cancel_);
            };
        auto identity = identities_.find(key);
        if (identity == identities_.end())
            identity =
                identities_
                    .emplace(key, source_gguf.identity(request.name, request.expert))
                    .first;
        prepared.push_back(
            {&m,
             &tensor,
             std::move(key),
             bytes,
             row_bytes,
             decision.device,
             identity->second,
             std::move(source)}
        );
    }
    // Routed experts held in host RAM run on the host workers while the device
    // batch runs, as long as the host is expected to finish no later than the
    // device's PCIe stream (FreeToken's split of misses between CPU execution
    // and transfer). Resident, newly admitted and disk slices stay on the device.
    // Routed experts batch at any prefill row count: the device reruns its
    // packed pass per row group over weights it reads once. Other matrices with
    // more than decode rows use the device's SGEMM path.
    const auto batched = [&](std::size_t i) {
        const auto rows = requests[i].input.size() / prepared[i].matrix->columns;
        return rows
               <= (prepared[i].matrix->experts > 1 ? DenseCompute::gguf_batch_max_rows
                                                   : DenseCompute::gguf_batch_rows);
    };
    // Host work grows with input rows while the stream moves each slice once,
    // so host cost is bytes times rows.
    std::vector<bool> on_host(requests.size());
    Bytes host_bytes = 0, host_work = 0, stream_bytes = 0;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& p = prepared[i];
        if (p.device || !batched(i))
            continue;
        const auto work = p.bytes * (requests[i].input.size() / p.matrix->columns);
        const bool host = p.matrix->experts > 1 && ram_.contains(p.key)
                          && CpuMatvec::supported(p.tensor->type, p.matrix->columns);
        if (host
            && double(host_work + work) / host_rate_
                   <= double(stream_bytes + p.bytes) / stream_rate_) {
            on_host[i] = true;
            host_bytes += p.bytes;
            host_work += work;
        } else
            stream_bytes += p.bytes;
    }

    struct HostJob {
        std::size_t request;
        CpuMatvec product;
        const std::byte* weights;
    };

    std::vector<HostJob> host;
    std::vector<std::pair<std::size_t, std::size_t>> units;
    constexpr std::size_t unit_columns = 64;
    for (std::size_t i = 0; i < requests.size(); ++i)
        if (on_host[i]) {
            const auto& p = prepared[i];
            host.push_back(
                {i,
                 CpuMatvec(p.tensor->type, requests[i].input, p.matrix->columns),
                 ram_.at(p.key).data()}
            );
            for (std::size_t first = 0; first < p.matrix->rows; first += unit_columns)
                units.emplace_back(host.size() - 1, first);
        }
    std::atomic<std::size_t> remaining = units.size();
    std::chrono::steady_clock::time_point host_finished{};
    const auto host_started = std::chrono::steady_clock::now();

    // Every started unit finishes before this frame's data goes out of scope.
    struct Join {
        Workers* workers = nullptr;

        ~Join() {
            if (workers)
                try {
                    workers->wait();
                } catch (...) {
                }
        }
    } join;

    if (!units.empty()) {
        if (!workers_)
            parallel(0, [](std::size_t) {});
        workers_->start(units.size(), [&](std::size_t u) {
            const auto& [job, first] = units[u];
            const auto& h = host[job];
            const auto& p = prepared[h.request];
            h.product.run(
                h.weights,
                p.row_bytes,
                first,
                std::min(first + unit_columns, p.matrix->rows),
                outputs[h.request],
                p.matrix->rows
            );
            if (remaining.fetch_sub(1) == 1)
                host_finished = std::chrono::steady_clock::now();
        });
        join.workers = workers_.get();
    }
    const auto prepared_at = std::chrono::steady_clock::now();
    timing_.prepare += std::chrono::duration<double>(prepared_at - started).count();
    std::vector<DenseCompute::GgufBatchJob> jobs;
    std::vector<std::size_t> in_batch;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& p = prepared[i];
        if (on_host[i] || !batched(i))
            continue;
        in_batch.push_back(i);
        jobs.push_back(
            {&p.identity,
             p.tensor->type == 0 ? std::nullopt : gguf::encoding(p.tensor->type),
             &p.source,
             requests[i].input,
             p.matrix->columns,
             p.matrix->rows,
             outputs[i],
             p.device}
        );
    }
    std::vector<bool> done(requests.size());
    if (!jobs.empty()) {
        const auto device_started = std::chrono::steady_clock::now();
        const auto result = compute.dense_gguf_batch(jobs, *cancel_);
        const auto batch_seconds = std::chrono::duration<double>(
                                       std::chrono::steady_clock::now() - device_started
        )
                                       .count();
        timing_.device += batch_seconds;
        if (result != ProjectionResult::unsupported) {
            for (const auto i : in_batch) {
                need(
                    projection_output_finite(result, outputs[i]), "gguf_text_nonfinite"
                );
                done[i] = true;
            }
            // The whole batch time bounds the stream rate from below.
            if (stream_bytes >= (Bytes(1) << 20)) {
                const auto seconds =
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - device_started
                    )
                        .count();
                stream_rate_ = std::clamp(
                    .8 * stream_rate_ + .2 * double(stream_bytes) / seconds, 1e8, 1e12
                );
            }
        }
        if (projection_timing_) {
            auto& detail = timing_.projection_detail;
            ++detail.batch_calls;
            detail.batch_rejections += result == ProjectionResult::unsupported;
        }
    }
    if (join.workers) {
        join.workers = nullptr;
        const auto waiting = std::chrono::steady_clock::now();
        workers_->wait();
        timing_.host_wait +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - waiting)
                .count();
        for (const auto& h : host) {
            need(
                std::all_of(
                    outputs[h.request].begin(),
                    outputs[h.request].end(),
                    [](float v) { return std::isfinite(v); }
                ),
                "gguf_text_nonfinite"
            );
            done[h.request] = true;
        }
        if (host_bytes >= (Bytes(1) << 20)) {
            const auto seconds =
                std::chrono::duration<double>(host_finished - host_started).count();
            if (seconds > 0)
                host_rate_ = std::clamp(
                    .8 * host_rate_ + .2 * double(host_work) / seconds, 1e8, 1e13
                );
        }
        timing_.host += host_bytes;
    }
    // Record after adaptive rate updates so diagnostics are not charged to them.
    if (projection_timing_)
        for (std::size_t i = 0; i < requests.size(); ++i)
            if (done[i])
                timing_.projection_detail.add(
                    requests[i].input.size() / prepared[i].matrix->columns,
                    on_host[i] ? ProjectionTiming::Path::host
                               : ProjectionTiming::Path::packed
                );
    for (std::size_t i = 0; i < requests.size(); ++i) {
        if (done[i])
            continue;
        const auto& p = prepared[i];
        const auto& m = *p.matrix;
        const auto& request = requests[i];
        auto& output = outputs[i];
        const auto source_started = projection_timing_
                                        ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
        ProjectionResult result;
        if (p.tensor->type == 0) {
            const auto reader = [&](std::size_t first, std::span<float> destination) {
                p.source(first / m.columns, std::as_writable_bytes(destination));
            };
            result = compute.dense_source(
                p.identity,
                reader,
                {},
                request.input,
                m.columns,
                m.rows,
                output,
                *cancel_
            );
        } else {
            const auto encoding = gguf::encoding(p.tensor->type);
            if (!encoding)
                throw std::runtime_error("gguf_text_encoding");
            // Slices without device residency stream without displacing hot tiles.
            result = compute.dense_gguf_source(
                p.identity,
                *encoding,
                p.source,
                {},
                request.input,
                m.columns,
                m.rows,
                output,
                *cancel_,
                false,
                p.device
            );
        }
        if (projection_timing_)
            timing_.projection_detail.add(
                request.input.size() / m.columns,
                request.input.size() / m.columns > DenseCompute::gguf_batch_rows
                    ? ProjectionTiming::Path::large_rows
                    : ProjectionTiming::Path::batch_unsupported,
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - source_started
                )
                    .count()
            );
        need(result != ProjectionResult::unsupported, "gguf_text_cuda_required");
        need(projection_output_finite(result, output), "gguf_text_nonfinite");
    }
    // Resident rows remain valid only while every file is unchanged.
    check_unchanged();
    timing_.projection +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
            .count();
    timing_.projections += requests.size();
    ++timing_.batches;
    for (std::size_t i = 0; i < prepared.size(); ++i)
        if (!prepared[i].device && !on_host[i])
            timing_.streamed += prepared[i].bytes;
    return outputs;
}

void GgufWeights::parallel(
    std::size_t count, const std::function<void(std::size_t)>& body
) const {
    if (!workers_) {
        const auto cores = std::max(1u, std::thread::hardware_concurrency());
        // About one thread per physical core, bounded; the caller is the last.
        workers_ =
            std::make_unique<Workers>(std::clamp<std::size_t>(cores / 2, 1, 16) - 1);
    }
    workers_->run(count, body);
}

const checkpoint::GgufCheckpoint&
GgufWeights::tensor_checkpoint(std::string_view name) const {
    return (variant_gguf_ && is_inkling_variant_tensor(name)) ? *variant_gguf_ : *gguf_;
}

WeightIdentity
GgufWeights::tensor_identity(const std::string& name, std::size_t expert) const {
    SliceKey key{name, expert};
    auto it = identities_.find(key);
    if (it != identities_.end())
        return it->second;
    const auto& source_gguf = tensor_checkpoint(name);
    return identities_.emplace(std::move(key), source_gguf.identity(name, expert))
        .first->second;
}

void GgufWeights::check_unchanged() const {
    gguf_->check_unchanged();
    if (variant_gguf_)
        variant_gguf_->check_unchanged();
}

std::unique_ptr<checkpoint::GgufCheckpoint> GgufWeights::prepare_variant_checkpoint(
    const char* target_root, const std::atomic_bool& cancel
) const {
    if (!target_root || !*target_root)
        return {};
    auto target = std::make_unique<checkpoint::GgufCheckpoint>(target_root, cancel);
    if (target->has("prism.hadamard.sign_values"))
        return {};
    if (target->string("general.architecture") != gguf_->string("general.architecture")
        || target->tensor_count() != gguf_->tensor_count())
        return {};
    std::uint64_t target_packed = 0;
    for (std::size_t i = 0; i < gguf_->tensor_count(); ++i) {
        const auto& base = gguf_->tensor_at(i);
        const auto& cand = target->tensor_at(i);
        if (base.name != cand.name || base.type != cand.type || base.rank != cand.rank
            || base.shape != cand.shape || base.bytes != cand.bytes)
            return {};
        target_packed = checkpoint::weight_bytes_add(target_packed, cand.bytes);
    }
    if (target_packed != packed_)
        return {};
    // Verify small host-resident F32 vectors and tables (norms, clips, rel bias,
    // conv weights, loop msg_query) are identical; any divergence requires full reload.
    for (const auto& [name, count] : vectors_) {
        Vec base_v(count), cand_v(count);
        gguf_->read_vector(name, base_v, cancel);
        target->read_vector(name, cand_v, cancel);
        if (std::memcmp(base_v.data(), cand_v.data(), count * sizeof(float)) != 0)
            return {};
    }
    for (const auto& [name, m] : matrices_) {
        const std::size_t elems = m.rows * m.columns * m.experts;
        if (m.experts != 1 || elems > (1ULL << 20))
            continue;
        const auto& t = gguf_->tensor(name);
        if (t.type != 0 || is_inkling_variant_tensor(name))
            continue;
        Vec base_v(elems), cand_v(elems);
        gguf_->read_rows(name, 0, 0, base_v, cancel);
        target->read_rows(name, 0, 0, cand_v, cancel);
        if (std::memcmp(base_v.data(), cand_v.data(), elems * sizeof(float)) != 0)
            return {};
    }
    return target;
}

void GgufWeights::commit_variant_checkpoint(
    std::unique_ptr<checkpoint::GgufCheckpoint> target, DenseCompute* strata_compute
) {
    if (strata_compute) {
        std::vector<WeightIdentity> retired;
        for (const auto& [name, m] : matrices_) {
            if (!is_inkling_variant_tensor(name))
                continue;
            const auto evicted = placement_.evict_tensor(name);
            for (const auto& slice : evicted.device_evicted)
                retired.push_back(tensor_identity(slice.tensor, slice.expert));
            for (const auto& slice : evicted.ram_evicted)
                ram_.erase(slice);
            for (std::size_t e = 0; e < m.experts; ++e) {
                SliceKey key{name, e};
                ram_.erase(key);
                identities_.erase(key);
            }
        }
        if (!retired.empty())
            strata_compute->release_weights(retired);
    } else {
        for (const auto& [name, m] : matrices_) {
            if (!is_inkling_variant_tensor(name))
                continue;
            for (std::size_t e = 0; e < m.experts; ++e)
                identities_.erase(SliceKey{name, e});
        }
        std::lock_guard lock(hybrid_cache_mutex_);
        for (auto it = hybrid_cache_.begin(); it != hybrid_cache_.end();) {
            if (it->second.is_variant) {
                if (it->second.matrix) {
                    if (it->second.matrix->host_ptrs
                        && it->second.expert < it->second.matrix->experts)
                        it->second.matrix->host_ptrs[it->second.expert].store(
                            nullptr, std::memory_order_release
                        );
                    if (it->second.expert < it->second.matrix->host_slots.size())
                        it->second.matrix->host_slots[it->second.expert].reset();
                }
                hybrid_cache_used_ -= it->second.data->size();
                hybrid_cache_lru_.erase(it->second.lru_it);
                it = hybrid_cache_.erase(it);
            } else {
                ++it;
            }
        }
    }
    variant_gguf_ = std::move(target);
}

void GgufWeights::set_hybrid_pin_compute(
    DenseCompute* compute, Bytes max_pinned_bytes
) const {
    std::lock_guard lock(hybrid_cache_mutex_);
    hybrid_pin_compute_ = compute;
    hybrid_pin_budget_ = max_pinned_bytes;
    hybrid_pin_exhausted_.store(false, std::memory_order_relaxed);
}

void GgufWeights::pin_host_slabs(
    std::span<const std::shared_ptr<const HostExpertSlab>> slabs
) const {
    if (slabs.empty() || hybrid_pin_exhausted_.load(std::memory_order_relaxed))
        return;
    DenseCompute* pin_compute = nullptr;
    Bytes pin_budget = 0;
    {
        std::lock_guard lock(hybrid_cache_mutex_);
        pin_compute = hybrid_pin_compute_;
        pin_budget = hybrid_pin_budget_;
    }
    if (!pin_compute || pin_budget == 0)
        return;
    for (const auto& sp : slabs) {
        if (!sp || sp->pinned || !sp->buf || sp->bytes == 0)
            continue;
        auto* slab = const_cast<HostExpertSlab*>(sp.get());
        const Bytes cur_pinned = hybrid_pinned_used_.load(std::memory_order_relaxed);
        if (cur_pinned + slab->bytes > pin_budget)
            break;
        if (pin_compute->register_host_pinned(slab->writable_data(), slab->bytes)) {
            slab->pinned = true;
            slab->pin_compute = pin_compute;
            slab->pin_counter = &hybrid_pinned_used_;
            hybrid_pinned_used_.fetch_add(slab->bytes, std::memory_order_relaxed);
        } else {
            hybrid_pin_exhausted_.store(true, std::memory_order_relaxed);
            break;
        }
    }
}

GgufWeights::HostMatrixHandle GgufWeights::resolve_host_matrix(
    const std::string& name, std::size_t rows_per_expert
) const {
    const auto mit = matrices_.find(name);
    if (mit == matrices_.end())
        return {};
    const auto& m = mit->second;
    const auto& source_gguf = tensor_checkpoint(name);
    const auto& tensor = source_gguf.tensor(name);
    if (m.experts == 0 || rows_per_expert == 0)
        return {};
    return HostMatrixHandle{
        &(*mit),
        tensor.type,
        (tensor.bytes / m.experts) / rows_per_expert,
        m.experts,
    };
}

bool GgufWeights::try_get_flat_host_slices(
    const HostMatrixHandle& handle,
    std::span<const unsigned> experts,
    std::span<const std::byte*> out_ptrs
) const noexcept {
    if (hybrid_cache_evicting_.load(std::memory_order_acquire) || !handle.entry
        || experts.size() != out_ptrs.size())
        return false;
    using MapEntry = std::map<std::string, Matrix, std::less<>>::value_type;
    const Matrix& m = static_cast<const MapEntry*>(handle.entry)->second;
    if (!m.host_ptrs)
        return false;
    for (std::size_t i = 0; i < experts.size(); ++i) {
        const std::size_t e = experts[i];
        if (e >= m.experts)
            return false;
        const std::byte* ptr = m.host_ptrs[e].load(std::memory_order_acquire);
        if (!ptr)
            return false;
        out_ptrs[i] = ptr;
    }
    return true;
}

std::shared_ptr<const GgufWeights::HostExpertSlab>
GgufWeights::read_or_cache_host_slice(
    const std::string& name, std::size_t expert, const std::atomic_bool& cancel
) const {
    need(!cancel.load(), "gguf_text_cancelled");
    const auto mit = matrices_.find(name);
    need(mit != matrices_.end(), "gguf_text_missing_matrix");
    const auto& m = mit->second;
    need(expert < m.experts, "gguf_text_projection_shape");
    const std::uint64_t key = hybrid_cache_key(m.id, expert);
    {
        std::lock_guard lock(hybrid_cache_mutex_);
        const bool under_pressure =
            ram_budget_ > 0 && hybrid_cache_used_ * 4 >= ram_budget_ * 3;
        if (!under_pressure && expert < m.host_slots.size() && m.host_slots[expert])
            return m.host_slots[expert];
        const auto it = hybrid_cache_.find(key);
        if (it != hybrid_cache_.end()) {
            if (under_pressure && it->second.lru_it != hybrid_cache_lru_.begin()) {
                hybrid_cache_lru_.splice(
                    hybrid_cache_lru_.begin(), hybrid_cache_lru_, it->second.lru_it
                );
            }
            return it->second.data;
        }
    }
    const auto& source_gguf = tensor_checkpoint(name);
    const auto& tensor = source_gguf.tensor(name);
    const Bytes bytes = tensor.bytes / m.experts;
    auto slab = std::make_shared<HostExpertSlab>();
    slab->buf.reset(new std::byte[bytes]);
    slab->bytes = bytes;
    source_gguf.read_packed_rows(
        name, expert, 0, std::span<std::byte>(slab->writable_data(), bytes), cancel
    );
    if (tensor.type == 0) {
        const std::span values(
            reinterpret_cast<const float*>(slab->data()), m.rows * m.columns
        );
        need(
            std::all_of(
                values.begin(), values.end(), [](float v) { return std::isfinite(v); }
            ),
            "gguf_text_nonfinite_weight"
        );
    }
    if (bytes > ram_budget_)
        return slab;
    std::lock_guard lock(hybrid_cache_mutex_);
    if (const auto it = hybrid_cache_.find(key); it != hybrid_cache_.end()) {
        if (it->second.lru_it != hybrid_cache_lru_.begin()) {
            hybrid_cache_lru_.splice(
                hybrid_cache_lru_.begin(), hybrid_cache_lru_, it->second.lru_it
            );
        }
        return it->second.data;
    }
    while (hybrid_cache_used_ + bytes > ram_budget_ && !hybrid_cache_lru_.empty()) {
        hybrid_cache_evicting_.store(true, std::memory_order_release);
        const std::uint64_t victim = hybrid_cache_lru_.back();
        hybrid_cache_lru_.pop_back();
        const auto vit = hybrid_cache_.find(victim);
        if (vit != hybrid_cache_.end()) {
            if (vit->second.matrix) {
                if (vit->second.matrix->host_ptrs
                    && vit->second.expert < vit->second.matrix->experts)
                    vit->second.matrix->host_ptrs[vit->second.expert].store(
                        nullptr, std::memory_order_release
                    );
                if (vit->second.expert < vit->second.matrix->host_slots.size())
                    vit->second.matrix->host_slots[vit->second.expert].reset();
            }
            hybrid_cache_used_ -= vit->second.data->size();
            hybrid_cache_.erase(vit);
        }
    }
    if (hybrid_cache_used_ + bytes <= ram_budget_) {
        hybrid_cache_lru_.push_front(key);
        if (m.host_slots.size() < m.experts)
            m.host_slots.resize(m.experts);
        m.host_slots[expert] = slab;
        if (m.host_ptrs)
            m.host_ptrs[expert].store(slab->data(), std::memory_order_release);
        hybrid_cache_.emplace(
            key,
            HybridCacheEntry{slab, hybrid_cache_lru_.begin(), &m, expert, m.is_variant}
        );
        hybrid_cache_used_ += bytes;
    }
    return slab;
}

void GgufWeights::read_or_cache_host_slices(
    const HostMatrixHandle& handle,
    std::span<const unsigned> experts,
    std::span<std::shared_ptr<const HostExpertSlab>> out,
    const std::atomic_bool& cancel
) const {
    need(!cancel.load(), "gguf_text_cancelled");
    need(handle.entry && experts.size() == out.size(), "gguf_text_projection_shape");
    if (experts.empty())
        return;
    using MapEntry = std::map<std::string, Matrix, std::less<>>::value_type;
    const auto& kv = *static_cast<const MapEntry*>(handle.entry);
    const std::string& name = kv.first;
    const Matrix& m = kv.second;

    std::array<std::size_t, 128> miss_stack{};
    std::size_t miss_count = 0;
    std::vector<std::size_t> miss_overflow;
    auto push_miss = [&](std::size_t idx) {
        if (miss_count < miss_stack.size())
            miss_stack[miss_count++] = idx;
        else
            miss_overflow.push_back(idx);
    };
    {
        std::lock_guard lock(hybrid_cache_mutex_);
        const bool under_pressure =
            ram_budget_ > 0 && hybrid_cache_used_ * 4 >= ram_budget_ * 3;
        const bool has_slots = m.host_slots.size() == m.experts;
        for (std::size_t i = 0; i < experts.size(); ++i) {
            const std::size_t e = experts[i];
            need(e < m.experts, "gguf_text_projection_shape");
            if (!under_pressure && has_slots && m.host_slots[e]) {
                out[i] = m.host_slots[e];
                continue;
            }
            const std::uint64_t key = hybrid_cache_key(m.id, e);
            const auto it = hybrid_cache_.find(key);
            if (it != hybrid_cache_.end()) {
                if (under_pressure && it->second.lru_it != hybrid_cache_lru_.begin()) {
                    hybrid_cache_lru_.splice(
                        hybrid_cache_lru_.begin(), hybrid_cache_lru_, it->second.lru_it
                    );
                }
                out[i] = it->second.data;
            } else {
                push_miss(i);
            }
        }
    }
    const std::size_t total_misses = miss_count + miss_overflow.size();
    if (total_misses == 0)
        return;
    auto miss_at = [&](std::size_t mi) -> std::size_t {
        return mi < miss_count ? miss_stack[mi] : miss_overflow[mi - miss_count];
    };
    const auto& source_gguf = tensor_checkpoint(name);
    const auto& tensor = source_gguf.tensor(name);
    const Bytes bytes = tensor.bytes / m.experts;
    auto load_one = [&](std::size_t mi) {
        const std::size_t i = miss_at(mi);
        const std::size_t e = experts[i];
        auto slab = std::make_shared<HostExpertSlab>();
        slab->buf.reset(new std::byte[bytes]);
        slab->bytes = bytes;
        source_gguf.read_packed_rows(
            name, e, 0, std::span<std::byte>(slab->writable_data(), bytes), cancel
        );
        if (tensor.type == 0) {
            const std::span values(
                reinterpret_cast<const float*>(slab->data()), m.rows * m.columns
            );
            need(
                std::all_of(
                    values.begin(),
                    values.end(),
                    [](float v) { return std::isfinite(v); }
                ),
                "gguf_text_nonfinite_weight"
            );
        }
        out[i] = std::move(slab);
    };
    if (total_misses >= 2)
        parallel(total_misses, load_one);
    else
        load_one(0);
    if (bytes > ram_budget_)
        return;
    std::lock_guard lock(hybrid_cache_mutex_);
    if (m.host_slots.size() < m.experts)
        m.host_slots.resize(m.experts);
    for (std::size_t mi = 0; mi < total_misses; ++mi) {
        const std::size_t i = miss_at(mi);
        const std::size_t e = experts[i];
        const std::uint64_t key = hybrid_cache_key(m.id, e);
        if (const auto it = hybrid_cache_.find(key); it != hybrid_cache_.end()) {
            if (it->second.lru_it != hybrid_cache_lru_.begin()) {
                hybrid_cache_lru_.splice(
                    hybrid_cache_lru_.begin(), hybrid_cache_lru_, it->second.lru_it
                );
            }
            out[i] = it->second.data;
            continue;
        }
        while (hybrid_cache_used_ + bytes > ram_budget_ && !hybrid_cache_lru_.empty()) {
            hybrid_cache_evicting_.store(true, std::memory_order_release);
            const std::uint64_t victim = hybrid_cache_lru_.back();
            hybrid_cache_lru_.pop_back();
            const auto vit = hybrid_cache_.find(victim);
            if (vit != hybrid_cache_.end()) {
                if (vit->second.matrix) {
                    if (vit->second.matrix->host_ptrs
                        && vit->second.expert < vit->second.matrix->experts)
                        vit->second.matrix->host_ptrs[vit->second.expert].store(
                            nullptr, std::memory_order_release
                        );
                    if (vit->second.expert < vit->second.matrix->host_slots.size())
                        vit->second.matrix->host_slots[vit->second.expert].reset();
                }
                hybrid_cache_used_ -= vit->second.data->size();
                hybrid_cache_.erase(vit);
            }
        }
        if (hybrid_cache_used_ + bytes <= ram_budget_) {
            hybrid_cache_lru_.push_front(key);
            m.host_slots[e] = out[i];
            if (m.host_ptrs)
                m.host_ptrs[e].store(out[i]->data(), std::memory_order_release);
            hybrid_cache_.emplace(
                key,
                HybridCacheEntry{out[i], hybrid_cache_lru_.begin(), &m, e, m.is_variant}
            );
            hybrid_cache_used_ += bytes;
        }
    }
}

void GgufWeights::read_or_cache_host_slices(
    const std::string& name,
    std::span<const unsigned> experts,
    std::span<std::shared_ptr<const HostExpertSlab>> out,
    const std::atomic_bool& cancel
) const {
    const auto mit = matrices_.find(name);
    need(mit != matrices_.end(), "gguf_text_missing_matrix");
    HostMatrixHandle handle{&(*mit), 0, 0, mit->second.experts};
    read_or_cache_host_slices(handle, experts, out, cancel);
}

void GgufWeights::read_host_slice_into(
    const std::string& name,
    std::size_t expert,
    std::span<std::byte> dst,
    const std::atomic_bool& cancel
) const {
    const auto slice = read_or_cache_host_slice(name, expert, cancel);
    need(slice->size() == dst.size(), "gguf_text_projection_shape");
    std::memcpy(dst.data(), slice->data(), dst.size());
}

void GgufWeights::read_host_slice_raw(
    const std::string& name,
    std::size_t expert,
    std::span<std::byte> dst,
    const std::atomic_bool& cancel
) const {
    const auto mit = matrices_.find(name);
    need(mit != matrices_.end(), "gguf_text_missing_matrix");
    const Matrix& m = mit->second;
    need(expert < m.experts, "gguf_text_projection_shape");
    const auto& source_gguf = tensor_checkpoint(name);
    const auto& tensor = source_gguf.tensor(name);
    const Bytes bytes = tensor.bytes / m.experts;
    need(bytes == dst.size(), "gguf_text_projection_shape");
    source_gguf.read_packed_rows(name, expert, 0, dst, cancel);
}

void GgufWeights::clear_hybrid_host_cache() const {
    std::lock_guard lock(hybrid_cache_mutex_);
    for (const auto& [name, m] : matrices_) {
        if (m.host_ptrs) {
            for (std::size_t i = 0; i < m.experts; ++i)
                m.host_ptrs[i].store(nullptr, std::memory_order_release);
        }
        m.host_slots.clear();
    }
    hybrid_cache_.clear();
    hybrid_cache_lru_.clear();
    hybrid_cache_used_ = 0;
    hybrid_cache_evicting_.store(false, std::memory_order_release);
    hybrid_pin_exhausted_.store(false, std::memory_order_relaxed);
}

void GgufWeights::reset_placement(DenseCompute* compute) const {
    clear_hybrid_host_cache();
    const auto evicted = placement_.evict_all();
    ram_.clear();
    budgeted_ = false;
    if (compute && !evicted.device_evicted.empty()) {
        std::vector<WeightIdentity> retired;
        retired.reserve(evicted.device_evicted.size());
        for (const auto& slice : evicted.device_evicted)
            retired.push_back(tensor_identity(slice.tensor, slice.expert));
        compute->release_weights(retired);
    }
}

std::pair<Bytes, std::size_t> GgufWeights::hybrid_host_cache_stats() const {
    std::lock_guard lock(hybrid_cache_mutex_);
    return {hybrid_cache_used_, hybrid_cache_.size()};
}

InklingMatrixDesc
GgufWeights::describe_matrix(const std::string& name, std::size_t expert) const {
    const auto it = matrices_.find(name);
    need(it != matrices_.end(), "gguf_text_missing_matrix");
    const auto& m = it->second;
    need(expert < m.experts, "gguf_text_projection_shape");
    const auto& source_gguf = tensor_checkpoint(name);
    const auto& tensor = source_gguf.tensor(name);
    need(tensor.type == 0 || gguf::encoding(tensor.type), "gguf_text_encoding");
    const Bytes bytes = tensor.bytes / m.experts;
    const std::size_t row_bytes = bytes / m.rows;
    SliceKey key{name, expert};
    const auto id = tensor_identity(name, expert);
    auto source = [this, key](std::size_t first, std::span<std::byte> to) {
        tensor_checkpoint(key.tensor)
            .read_packed_rows(key.tensor, key.expert, first, to, *cancel_);
    };
    return InklingMatrixDesc{
        id,
        tensor.type == 0 ? std::nullopt : gguf::encoding(tensor.type),
        m.columns,
        m.rows,
        row_bytes,
        std::move(source)
    };
}

float sigmoid(float x) {
    return 1 / (1 + std::exp(-x));
}

float silu(float x) {
    return x / (1 + std::exp(-x));
}

float softplus(float x) {
    return x > 20 ? x : std::log1p(std::exp(x));
}

void rms_norm(std::span<float> x, std::span<const float> weight, float eps) {
    const auto width = weight.size();
    need(width && x.size() % width == 0, "gguf_text_norm_shape");
    for (std::size_t at = 0; at < x.size(); at += width) {
        double sum = 0;
        for (std::size_t i = 0; i < width; ++i)
            sum += double(x[at + i]) * x[at + i];
        const float scale = 1 / std::sqrt(float(sum / double(width)) + eps);
        for (std::size_t i = 0; i < width; ++i)
            x[at + i] = x[at + i] * scale * weight[i];
    }
    need(
        std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }),
        "gguf_text_norm_nonfinite"
    );
}

void rms_norm(std::span<float> x, std::size_t width, float eps) {
    need(width && x.size() % width == 0, "gguf_text_norm_shape");
    for (std::size_t at = 0; at < x.size(); at += width) {
        double sum = 0;
        for (std::size_t i = 0; i < width; ++i)
            sum += double(x[at + i]) * x[at + i];
        const float scale = 1 / std::sqrt(float(sum / double(width)) + eps);
        for (std::size_t i = 0; i < width; ++i)
            x[at + i] *= scale;
    }
}

void l2_norm(std::span<float> x, std::size_t width, float eps) {
    // ggml_rms_norm(x, eps / n) / sqrt(n) == x / sqrt(sum(x^2) + eps).
    rms_norm(x, width, eps / float(width));
    const float scale = 1 / std::sqrt(float(width));
    for (auto& v : x)
        v *= scale;
}

void rope(
    std::span<float> x,
    std::size_t width,
    std::size_t rotary,
    std::size_t position,
    float base
) {
    need(
        width && rotary && rotary % 2 == 0 && rotary <= width && x.size() % width == 0,
        "gguf_text_rope_shape"
    );
    const float theta_scale = std::pow(base, -2.0f / float(rotary));
    const auto half = rotary / 2;
    for (std::size_t at = 0; at < x.size(); at += width) {
        float theta = float(position);
        for (std::size_t i = 0; i < half; ++i) {
            const float c = std::cos(theta), s = std::sin(theta);
            const float a = x[at + i], b = x[at + i + half];
            x[at + i] = a * c - b * s;
            x[at + i + half] = a * s + b * c;
            theta *= theta_scale;
        }
    }
}

void imrope(
    std::span<float> x,
    std::size_t width,
    std::size_t rotary,
    std::int64_t pos_t,
    std::int64_t pos_h,
    std::int64_t pos_w,
    std::int64_t pos_e,
    std::array<int, 4> sections,
    float base
) {
    need(
        width && rotary && rotary % 2 == 0 && rotary <= width && x.size() % width == 0,
        "gguf_text_rope_shape"
    );
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    need(sect_dims > 0, "gguf_text_rope_shape");
    const float theta_scale = std::pow(base, -2.0f / float(rotary));
    const auto half = rotary / 2;
    for (std::size_t at = 0; at < x.size(); at += width) {
        float theta_t = float(pos_t);
        float theta_h = float(pos_h);
        float theta_w = float(pos_w);
        float theta_e = float(pos_e);
        for (std::size_t i = 0; i < half; ++i) {
            const int sector = int(i) % sect_dims;
            float theta = theta_t;
            if (sector % 3 == 1 && sector < 3 * sections[1])
                theta = theta_h;
            else if (sector % 3 == 2 && sector < 3 * sections[2])
                theta = theta_w;
            else if (sector % 3 == 0 && sector < 3 * sections[0])
                theta = theta_t;
            else
                theta = theta_e;
            const float c = std::cos(theta), s = std::sin(theta);
            const float a = x[at + i], b = x[at + i + half];
            x[at + i] = a * c - b * s;
            x[at + i + half] = a * s + b * c;
            theta_t *= theta_scale;
            theta_h *= theta_scale;
            theta_w *= theta_scale;
            theta_e *= theta_scale;
        }
    }
}

void attend(
    DenseCompute& compute,
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::size_t queries,
    std::size_t keys,
    std::size_t heads,
    std::size_t kv_heads,
    std::size_t dim,
    std::size_t offset,
    float scale,
    std::span<float> out,
    const std::atomic_bool& cancel
) {
    need(
        queries && heads && kv_heads && heads % kv_heads == 0 && dim
            && offset + queries == keys && q.size() == queries * heads * dim
            && k.size() >= keys * kv_heads * dim && v.size() >= k.size()
            && out.size() == q.size(),
        "gguf_text_attention_shape"
    );
    k = k.first(keys * kv_heads * dim);
    v = v.first(keys * kv_heads * dim);
    // The device divides by sqrt(dim); fold the model's scale into the queries.
    Vec scaled(q.begin(), q.end());
    const float factor = scale * std::sqrt(float(dim));
    for (auto& x : scaled)
        x *= factor;
    if (compute.attend(
            scaled,
            k,
            v,
            queries,
            keys,
            heads,
            kv_heads,
            dim,
            queries,
            0,
            offset,
            out,
            cancel
        ))
        return;
    Vec scores(keys);
    for (std::size_t row = 0; row < queries; ++row)
        for (std::size_t h = 0; h < heads; ++h) {
            need(!cancel.load(), "gguf_text_cancelled");
            const auto kv = h / (heads / kv_heads);
            const auto* query = q.data() + (row * heads + h) * dim;
            const auto visible = offset + row + 1;
            float maximum = -INFINITY;
            for (std::size_t t = 0; t < visible; ++t) {
                const auto* key = k.data() + (t * kv_heads + kv) * dim;
                float dot = 0;
                for (std::size_t d = 0; d < dim; ++d)
                    dot += query[d] * key[d];
                scores[t] = dot * scale;
                maximum = std::max(maximum, scores[t]);
            }
            double total = 0;
            for (std::size_t t = 0; t < visible; ++t) {
                scores[t] = std::exp(scores[t] - maximum);
                total += scores[t];
            }
            auto* y = out.data() + (row * heads + h) * dim;
            std::fill(y, y + dim, 0.f);
            for (std::size_t t = 0; t < visible; ++t) {
                const float p = float(scores[t] / total);
                const auto* value = v.data() + (t * kv_heads + kv) * dim;
                for (std::size_t d = 0; d < dim; ++d)
                    y[d] += p * value[d];
            }
        }
}

void delta_rule(
    std::span<float> state,
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const float> decay,
    float beta,
    std::span<float> out
) {
    const auto dim = k.size();
    need(
        dim && q.size() == dim && v.size() == dim && out.size() == dim
            && state.size() == dim * dim && (decay.size() == 1 || decay.size() == dim),
        "gguf_text_delta_shape"
    );
    // The decayed state g_i * S[i][j] is recomputed with the same rounding in
    // both passes instead of being stored, so the state is read twice and
    // written once. delta[j] = (v[j] - sum_i S'[i][j] k[i]) * beta, row by row.
    float delta[256];
    need(dim <= std::size(delta), "gguf_text_delta_shape");
    std::copy(v.begin(), v.end(), delta);
    for (std::size_t i = 0; i < dim; ++i) {
        const float g = decay[decay.size() == 1 ? 0 : i], key = k[i];
        const float* row = state.data() + i * dim;
        for (std::size_t j = 0; j < dim; ++j)
            delta[j] -= row[j] * g * key;
    }
    for (std::size_t j = 0; j < dim; ++j)
        delta[j] *= beta;
    std::fill(out.begin(), out.end(), 0.f);
    for (std::size_t i = 0; i < dim; ++i) {
        const float g = decay[decay.size() == 1 ? 0 : i], key = k[i], query = q[i];
        float* row = state.data() + i * dim;
        for (std::size_t j = 0; j < dim; ++j) {
            row[j] = row[j] * g + key * delta[j];
            out[j] += row[j] * query;
        }
    }
}
}  // namespace kadan::text
