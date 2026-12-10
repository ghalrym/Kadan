#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <span>
#include <thread>

#include "kadan/cleanup_error.hpp"
#include "kadan/cuda_phase_metrics.hpp"
#include "kadan/packed_read_team.hpp"
#include "kadan/resources.hpp"

namespace kadan {
// All submitted work must finish before caller-owned callbacks/spans are released,
// even when submission or an earlier device has failed. Preserve the first error.
inline void
join_device_tasks(std::span<std::future<void>> tasks, std::exception_ptr& error) {
    for (auto& task : tasks)
        try {
            task.get();
        } catch (...) {
            if (!error)
                error = std::current_exception();
        }
}

// The CUDA adapter and CPU-only unit fakes implement this lifecycle boundary.
// Failed allocate/create operations must leave no allocation/handle behind.
// These resource methods run on one owned thread; compute is supplied separately.
class DeviceOperations {
public:
    virtual ~DeviceOperations() = default;
    virtual void select(int device) = 0;
    virtual void allocate(Bytes bytes) = 0;
    virtual void free() = 0;
    virtual void* allocate_host(Bytes bytes) = 0;
    virtual void free_host(void* pointer) = 0;
    virtual void create_handle() = 0;
    virtual void configure_handle() = 0;
    virtual void destroy_handle() = 0;
    virtual void synchronize() = 0;
    virtual void reset() = 0;

    virtual void release_weights() {
    }
};

// One exact-sized high-water allocation, bounded by the device ledger. Growth
// frees the old allocation before admitting a replacement: never two buffers.
// Context/library overhead remains covered by the caller's context reservation.
class DeviceWorkspace {
public:
    static constexpr Bytes host_staging_capacity = 16 * 1024 * 1024;

    DeviceWorkspace(
        Resources& resources,
        int device,
        Workload workload,
        std::unique_ptr<DeviceOperations> operations
    )
        : resources_(resources), device_(device), workload_(workload),
          operations_(std::move(operations)) {
        const auto capacity = resources_.snapshot().capacity;
        if (!operations_ || device < 0 || std::size_t(device) + 1 >= capacity.size()
            || !capacity[device + 1])
            throw std::invalid_argument("compute_workspace_device");
    }

    DeviceWorkspace(const DeviceWorkspace&) = delete;
    DeviceWorkspace& operator=(const DeviceWorkspace&) = delete;

    DeviceOperations& operations() {
        return *operations_;
    }

    Bytes retained_bytes() const {
        return bytes_;
    }

    bool quarantined() const {
        return quarantined_;
    }

    void activate() {
        healthy();
        touched_ = true;
        try {
            operations_->select(device_);
        } catch (...) {
            quarantined_ = true;
            throw;
        }
    }

    void ensure(Bytes bytes) {
        healthy();
        if (!bytes)
            throw std::invalid_argument("compute_workspace_empty");
        if (bytes <= bytes_)
            return;
        try {
            // Even a failed selection may have initialized a context. Keep its
            // ownership until a successful explicit reset or process exit.
            activate();
            release_buffer();
            if (handle_) {
                synchronize();
                operations_->destroy_handle();
                handle_ = false;
            }
            auto footprint = resources_.snapshot().capacity;
            std::fill(footprint.begin(), footprint.end(), 0);
            footprint[device_ + 1] = bytes;
            reservation_ = resources_.reserve(workload_, std::move(footprint));
            operations_->allocate(bytes);
            allocated_ = true;
            bytes_ = bytes;
            resources_.loaded(reservation_);
            resident_ = true;
            resources_.pin(reservation_);
            pinned_ = true;
            if (!handle_) {
                operations_->create_handle();
                handle_ = true;
                operations_->configure_handle();
            }
        } catch (...) {
            const auto error = std::current_exception();
            if (quarantined_)
                throw;
            rethrow_after_cleanup(error, [&] { release(); });
        }
    }

    // One page-locked source buffer per device. Its fixed bound does not grow
    // with model size, and GPU scratch growth leaves the host address intact.
    std::span<std::byte> host_staging(Bytes requested) {
        healthy();
        if (!requested || requested > host_staging_capacity)
            throw std::invalid_argument("compute_host_staging_size");
        if (!host_data_) {
            try {
                activate();
                auto footprint = resources_.snapshot().capacity;
                std::fill(footprint.begin(), footprint.end(), 0);
                footprint[0] = host_staging_capacity;
                host_reservation_ = resources_.reserve(workload_, std::move(footprint));
                host_data_ = operations_->allocate_host(host_staging_capacity);
                if (!host_data_)
                    throw std::runtime_error("compute_host_staging_allocation");
                resources_.loaded(host_reservation_);
                host_resident_ = true;
                resources_.pin(host_reservation_);
                host_pinned_ = true;
            } catch (...) {
                const auto error = std::current_exception();
                rethrow_after_cleanup(error, [&] { release(); });
            }
        }
        return {static_cast<std::byte*>(host_data_), std::size_t(requested)};
    }

    PackedReadTeam& packed_read_team() {
        healthy();
        if (!packed_read_team_) {
            try {
                packed_read_team_ =
                    std::make_unique<PackedReadTeam>(resources_, workload_);
            } catch (...) {
                const auto error = std::current_exception();
                rethrow_after_cleanup(error, [&] { release(); });
            }
        }
        return *packed_read_team_;
    }

    void synchronize() {
        healthy();
        if (!touched_)
            return;
        try {
            operations_->synchronize();
        } catch (...) {
            quarantined_ = true;
            throw;
        }
    }

    // Retains scratch, BLAS handle, pinned host staging, and read threads across
    // warm retained-prefix turns after confirming all device work finished.
    void park_retained() {
        healthy();
        try {
            if (touched_)
                operations_->synchronize();
        } catch (...) {
            quarantined_ = true;
            throw;
        }
    }

    // A request boundary, including cancellation. No scratch/handle residency
    // survives successful release; the execution thread can be reused.
    void release() {
        healthy();
        try {
            if (touched_)
                operations_->synchronize();
            // Destroy before freeing: the BLAS handle may reference workspace.
            if (handle_) {
                operations_->destroy_handle();
                handle_ = false;
            }
            if (packed_read_team_) {
                packed_read_team_->close();
                packed_read_team_.reset();
            }
            release_host_buffer();
            release_buffer();
        } catch (...) {
            quarantined_ = true;
            throw;
        }
    }

    // Dedicated worker context owner only. Caller releases context accounting
    // only AFTER every selected device acknowledges this operation.
    void reset() {
        release();
        try {
            operations_->release_weights();
        } catch (...) {
            quarantined_ = true;
            throw;
        }
        if (!touched_)
            return;
        try {
            operations_->reset();
            touched_ = false;
        } catch (...) {
            quarantined_ = true;
            throw;
        }
    }

private:
    void healthy() const {
        if (quarantined_)
            throw std::runtime_error("compute_workspace_cleanup_unconfirmed");
    }

    // release() has acknowledged completion of all device work before this
    // allocation or its CPU accounting may be retired.
    void release_host_buffer() {
        if (host_data_) {
            operations_->free_host(host_data_);
            host_data_ = nullptr;
        }
        if (host_reservation_) {
            if (host_pinned_) {
                resources_.unpin(host_reservation_);
                host_pinned_ = false;
            }
            if (host_resident_) {
                resources_.begin_eviction(host_reservation_);
                host_resident_ = false;
            }
            resources_.released(host_reservation_);
            host_reservation_ = 0;
        }
    }

    void release_buffer() {
        try {
            if (allocated_) {
                synchronize();
                // A handle's previous custom workspace must not outlive its buffer.
                // Growth retires the handle as well; ordinary reuse creates neither.
                if (handle_) {
                    operations_->destroy_handle();
                    handle_ = false;
                }
                operations_->free();
                allocated_ = false;
            }
            if (reservation_) {
                if (pinned_) {
                    resources_.unpin(reservation_);
                    pinned_ = false;
                }
                if (resident_) {
                    resources_.begin_eviction(reservation_);
                    resident_ = false;
                }
                resources_.released(reservation_);
                reservation_ = 0;
            }
            bytes_ = 0;
        } catch (...) {
            quarantined_ = true;
            throw;
        }
    }

    Resources& resources_;
    int device_;
    Workload workload_;
    std::unique_ptr<DeviceOperations> operations_;
    std::unique_ptr<PackedReadTeam> packed_read_team_;
    Handle reservation_ = 0;
    Handle host_reservation_ = 0;
    void* host_data_ = nullptr;
    Bytes bytes_ = 0;
    bool allocated_ = false, handle_ = false, pinned_ = false, resident_ = false,
         touched_ = false, quarantined_ = false;
    bool host_pinned_ = false, host_resident_ = false;
};

// Bounded mailbox, persistent thread. The synchronous compute boundary joins
// every submitted future before host spans go out of scope. Destruction drains
// the one pending job and performs final cleanup on that same owning thread.
class DeviceThread {
public:
    DeviceThread(
        Resources& resources,
        int device,
        Workload workload,
        std::unique_ptr<DeviceOperations> operations
    )
        : workspace_(resources, device, workload, std::move(operations)),
          thread_([this] { run(); }) {
    }

    ~DeviceThread() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_one();
        thread_.join();
    }

    DeviceThread(const DeviceThread&) = delete;
    DeviceThread& operator=(const DeviceThread&) = delete;

    std::future<void> submit_work(
        std::function<void(DeviceWorkspace&)> function,
        std::atomic_bool* failed = nullptr,
        bool sync_after = true
    ) {
        return submit([function = std::move(function),
                       failed,
                       sync_after](DeviceWorkspace& workspace) {
            try {
                function(workspace);
                if (sync_after)
                    workspace.synchronize();
            } catch (...) {
                if (failed)
                    *failed = true;
                const auto error = std::current_exception();
                rethrow_after_cleanup(error, [&] { workspace.release(); });
            }
        });
    }

    std::future<void> submit(std::function<void(DeviceWorkspace&)> function) {
        std::packaged_task<void()> task(
            [this, function = std::move(function), phase = serving::cuda_phase] {
                serving::CudaPhaseScope tracing(phase);
                function(workspace_);
            }
        );
        auto result = task.get_future();
        {
            std::lock_guard lock(mutex_);
            if (stopping_ || pending_.valid())
                throw std::runtime_error("compute_device_thread_busy");
            pending_ = std::move(task);
        }
        ready_.notify_one();
        return result;
    }

private:
    void run() noexcept {
        for (;;) {
            std::packaged_task<void()> task;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [this] { return stopping_ || pending_.valid(); });
                if (!pending_.valid())
                    break;
                task = std::move(pending_);
            }
            task();
        }
        // Destructors cannot acknowledge cleanup failure. Leave uncertain
        // allocations charged; the parent must reap the worker before release.
        try {
            workspace_.reset();
        } catch (...) {
        }
    }

    DeviceWorkspace workspace_;
    std::mutex mutex_;
    std::condition_variable ready_;
    bool stopping_ = false;
    std::packaged_task<void()> pending_;
    std::thread thread_;
};
}  // namespace kadan
