#ifdef __APPLE__

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kadan/dense_compute.hpp"
#include "kadan/device_weights.hpp"
#include "kadan/gguf_quantization.hpp"
#include "kadan/resources.hpp"
#include "metal_device.hpp"
#include "metal_kernels_source.hpp"

namespace kadan {
namespace {

void require(bool condition, const char* error) {
    if (!condition)
        throw std::runtime_error(error);
}

void check_cancel(const std::atomic_bool& cancel) {
    if (cancel.load(std::memory_order_relaxed))
        throw std::runtime_error("metal_compute_cancelled");
}

struct GgufTablesHost {
    std::uint32_t iq3xxs[256];
    std::uint64_t iq2s[1024];
    std::uint32_t iq3s[512];
    std::int32_t iq4nl[16];
};

enum : std::uint32_t {
    kEncQ3K = 0,
    kEncQ4K = 1,
    kEncQ5K = 2,
    kEncQ8_0 = 3,
    kEncQ6K = 4,
    kEncIq3Xxs = 5,
    kEncIq4Nl = 6,
    kEncIq4Xs = 7,
    kEncIq2S = 8,
    kEncIq3S = 9,
    kEncBf16 = 10,
    kEncF16 = 11,
    kEncF32 = 12,
};

std::uint32_t encoding_id(gguf::Encoding enc) {
    switch (enc) {
    case gguf::Encoding::q3_k:    return kEncQ3K;
    case gguf::Encoding::q4_k:    return kEncQ4K;
    case gguf::Encoding::q5_k:    return kEncQ5K;
    case gguf::Encoding::q8_0:    return kEncQ8_0;
    case gguf::Encoding::q6_k:    return kEncQ6K;
    case gguf::Encoding::iq3_xxs: return kEncIq3Xxs;
    case gguf::Encoding::iq4_nl:  return kEncIq4Nl;
    case gguf::Encoding::iq4_xs:  return kEncIq4Xs;
    case gguf::Encoding::iq2_s:   return kEncIq2S;
    case gguf::Encoding::iq3_s:   return kEncIq3S;
    case gguf::Encoding::bf16:    return kEncBf16;
    case gguf::Encoding::f16:     return kEncF16;
    }
    throw std::invalid_argument("metal_gguf_encoding");
}

struct MatvecParams {
    std::uint32_t encoding;
    std::uint32_t rows;
    std::uint32_t in_dim;
    std::uint32_t out_dim;
    std::uint32_t row_bytes;
    std::uint32_t has_bias;
};

struct DequantParams {
    std::uint32_t encoding;
    std::uint32_t in_dim;
    std::uint32_t out_rows;
    std::uint32_t row_bytes;
};

struct AddBiasParams {
    std::uint32_t rows;
    std::uint32_t cols;
};

struct AttendParams {
    std::uint32_t rows;
    std::uint32_t keys;
    std::uint32_t heads;
    std::uint32_t kv_heads;
    std::uint32_t dim;
    std::uint32_t causal_queries;
    std::uint32_t window;
    std::uint32_t query_offset;
    float scale;
};

struct CachedAttendParams {
    std::uint32_t rows;
    std::uint32_t position;
    std::uint32_t heads;
    std::uint32_t kv_heads;
    std::uint32_t dim;
    std::uint32_t segments;
    std::uint32_t has_selected;
    float scale;
};

struct InklingAttendParams {
    std::uint32_t rows;
    std::uint32_t position;
    std::uint32_t heads;
    std::uint32_t kv_heads;
    std::uint32_t dim;
    std::uint32_t rel_dim;
    std::uint32_t rel_extent;
    std::uint32_t window;
    std::uint32_t ring_cap;
    std::uint32_t ring_mask;
    std::uint32_t segments;
    float scale;
};

struct DeltaParams {
    std::uint32_t rows;
    std::uint32_t channels;
    std::uint32_t key_heads;
    std::uint32_t value_heads;
    std::uint32_t dim;
    std::uint32_t kernel_size;
    std::uint32_t sigmoid_gate;
    float eps;
};

struct MetalBufferBox {
    id<MTLBuffer> buffer = nil;
    Bytes bytes = 0;
};

constexpr Bytes kScratchReserve = 256ULL * 1024 * 1024;
constexpr Bytes kTileDequantBudget = 32ULL * 1024 * 1024;
constexpr std::size_t kCachedAttentionDim = 256;
constexpr std::size_t kCachedAttentionSeg = 256;

class MetalWeightOps final : public WeightDeviceOperations {
public:
    MetalWeightOps(id<MTLDevice> device, Bytes weight_limit)
        : device_(device), limit_(weight_limit) {
    }

    void set_limit(Bytes limit) {
        limit_ = limit;
    }

    Bytes available_weight_bytes() override {
        const auto max_ws = static_cast<Bytes>(device_.recommendedMaxWorkingSetSize);
        const auto current = static_cast<Bytes>(device_.currentAllocatedSize);
        const Bytes device_free = max_ws > current ? max_ws - current : 0;
        const Bytes budget_free = limit_ > allocated_ ? limit_ - allocated_ : 0;
        return std::min(device_free, budget_free);
    }

    void* allocate_weight(Bytes bytes) override {
        if (!bytes)
            return nullptr;
        @autoreleasepool {
            id<MTLBuffer> buf =
                [device_ newBufferWithLength:static_cast<NSUInteger>(bytes)
                                     options:MTLResourceStorageModeShared];
            if (buf == nil)
                return nullptr;
            allocated_ += bytes;
            auto* box = new MetalBufferBox{buf, bytes};
            return box;
        }
    }

    void copy_weight(
        void* destination, std::size_t offset, std::span<const std::byte> source
    ) override {
        if (source.empty())
            return;
        auto* box = static_cast<MetalBufferBox*>(destination);
        require(box && box->buffer != nil, "metal_weight_destination");
        require(offset + source.size() <= box->bytes, "metal_weight_bounds");
        std::memcpy(
            static_cast<std::byte*>(box->buffer.contents) + offset,
            source.data(),
            source.size()
        );
    }

    void copy_weight_device(
        void* destination, std::size_t offset, const void* source, std::size_t bytes
    ) override {
        if (!bytes)
            return;
        auto* dst = static_cast<MetalBufferBox*>(destination);
        const auto* src = static_cast<const MetalBufferBox*>(source);
        require(dst && dst->buffer != nil && src && src->buffer != nil, "metal_copy");
        require(offset + bytes <= dst->bytes && offset + bytes <= src->bytes, "metal_copy_bounds");
        std::memcpy(
            static_cast<std::byte*>(dst->buffer.contents) + offset,
            static_cast<const std::byte*>(src->buffer.contents) + offset,
            bytes
        );
    }

    void free_weight(void* pointer) override {
        if (!pointer)
            return;
        auto* box = static_cast<MetalBufferBox*>(pointer);
        allocated_ = allocated_ >= box->bytes ? allocated_ - box->bytes : 0;
        delete box;
    }

    void synchronize_weights() override {
        // Shared storage mode buffers are coherent on command buffer completion.
    }

private:
    id<MTLDevice> device_ = nil;
    Bytes limit_ = 0;
    Bytes allocated_ = 0;
};

struct MirrorEntry {
    id<MTLBuffer> buffer = nil;
    std::size_t capacity = 0;
    std::size_t width = 0;
    std::size_t valid = 0;
    bool fp16 = false;
    Bytes reserved_bytes = 0;
    Handle handle = 0;
};

struct RecurrentEntry {
    id<MTLBuffer> buffer = nil;
    std::size_t floats = 0;
    Bytes reserved_bytes = 0;
    Handle handle = 0;
};

struct RelBiasEntry {
    id<MTLBuffer> buffer = nil;
    std::size_t floats = 0;
    Bytes reserved_bytes = 0;
    Handle handle = 0;
};

id<MTLDevice> select_metal_device(int device_index) {
    const auto infos = kadan::metal::probe_devices();
    require(
        device_index >= 0 && static_cast<std::size_t>(device_index) < infos.size(),
        "metal_device_index"
    );
    const auto target_id = infos[static_cast<std::size_t>(device_index)].registry_id;
    NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
    if (all != nil) {
        for (id<MTLDevice> dev in all) {
            if (static_cast<std::uint64_t>(dev.registryID) == target_id)
                return dev;
        }
    }
    id<MTLDevice> def = MTLCreateSystemDefaultDevice();
    require(def != nil, "metal_device_unavailable");
    return def;
}

id<MTLComputePipelineState>
make_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, NSString* name) {
    NSError* error = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    require(fn != nil, "metal_shader_function_missing");
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn
                                                                            error:&error];
    if (pso == nil) {
        const std::string msg =
            error != nil ? std::string(error.localizedDescription.UTF8String) : "unknown";
        throw std::runtime_error("metal_pipeline_failed: " + msg);
    }
    return pso;
}

class MetalCompute final : public DenseCompute {
public:
    MetalCompute(
        std::shared_ptr<Resources> resources,
        std::vector<int> devices,
        Workload workload
    )
        : resources_(std::move(resources)), devices_(std::move(devices)),
          workload_(workload) {
        require(resources_ && !devices_.empty(), "metal_compute_devices");
        device_index_ = devices_[0];
        @autoreleasepool {
            device_ = select_metal_device(device_index_);
            queue_ = [device_ newCommandQueue];
            require(queue_ != nil, "metal_command_queue");

            NSError* err = nil;
            NSString* src =
                [NSString stringWithUTF8String:kadan::metal::kMetalKernelsSource];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.mathMode = MTLMathModeSafe;
            library_ = [device_ newLibraryWithSource:src options:opts error:&err];
            if (library_ == nil) {
                const std::string msg =
                    err != nil ? std::string(err.localizedDescription.UTF8String)
                               : "unknown";
                throw std::runtime_error("metal_shader_compile_failed: " + msg);
            }

            pso_gguf_matvec_ = make_pipeline(device_, library_, @"kadan_gguf_matvec");
            pso_gguf_dequant_ =
                make_pipeline(device_, library_, @"kadan_gguf_dequant_f32");
            pso_add_bias_ = make_pipeline(device_, library_, @"kadan_add_bias_f32");
            pso_f32_to_f16_ = make_pipeline(device_, library_, @"kadan_f32_to_f16");
            pso_attend_ = make_pipeline(device_, library_, @"kadan_attend");
            pso_cached_attn_ =
                make_pipeline(device_, library_, @"kadan_cached_attention");
            pso_cached_combine_ =
                make_pipeline(device_, library_, @"kadan_cached_attention_combine");
            pso_inkling_attn_ =
                make_pipeline(device_, library_, @"kadan_inkling_attention");
            pso_inkling_combine_ =
                make_pipeline(device_, library_, @"kadan_inkling_attention_combine");
            pso_delta_conv_ = make_pipeline(device_, library_, @"kadan_delta_conv");
            pso_delta_l2_ = make_pipeline(device_, library_, @"kadan_delta_l2");
            pso_delta_heads_ = make_pipeline(device_, library_, @"kadan_delta_heads");

            GgufTablesHost host_tables{};
            for (std::size_t i = 0; i < 256; ++i)
                host_tables.iq3xxs[i] = gguf::detail::iq3xxs_grid_host[i];
            for (std::size_t i = 0; i < 1024; ++i)
                host_tables.iq2s[i] = gguf::detail::iq2s_grid_host[i];
            for (std::size_t i = 0; i < 512; ++i)
                host_tables.iq3s[i] = gguf::detail::iq3s_grid_host[i];
            for (std::size_t i = 0; i < 16; ++i)
                host_tables.iq4nl[i] = static_cast<std::int32_t>(
                    gguf::detail::iq4nl_values_host[i]
                );
            tables_buf_ = [device_ newBufferWithBytes:&host_tables
                                               length:sizeof(host_tables)
                                              options:MTLResourceStorageModeShared];
            require(tables_buf_ != nil, "metal_tables_buffer");
            dummy_buf_ = [device_ newBufferWithLength:64
                                              options:MTLResourceStorageModeShared];
            require(dummy_buf_ != nil, "metal_dummy_buffer");

            const Bytes max_weight_budget = compute_max_weight_budget();
            weight_ops_ =
                std::make_unique<MetalWeightOps>(device_, max_weight_budget);
            weights_ = std::make_unique<DeviceWeights>(
                *resources_, device_index_, workload_, max_weight_budget, *weight_ops_
            );
        }
    }

    ~MetalCompute() override {
        try {
            release_devices();
        } catch (...) {
        }
    }

    void reserve_device_state(Bytes full, Bytes hybrid = 0) override {
        std::lock_guard lock(mutex_);
        reserved_state_full_ = full;
        reserved_state_hybrid_ = hybrid;
    }

    bool prepare_weights(Bytes total_bytes) override {
        std::lock_guard lock(mutex_);
        if (!weights_)
            return false;
        const Bytes max_cap = compute_max_weight_budget();
        const Bytes avail_for_full =
            max_cap > reserved_state_full_ ? max_cap - reserved_state_full_ : 0;
        const bool full_fit = total_bytes <= avail_for_full;
        const Bytes state_hold =
            full_fit ? reserved_state_full_
                     : (reserved_state_hybrid_ ? reserved_state_hybrid_
                                               : reserved_state_full_);
        const Bytes bank_cap = max_cap > state_hold ? max_cap - state_hold : 0;
        weight_ops_->set_limit(bank_cap);
        if (weights_->reserved() == 0)
            weights_->bound(std::min(bank_cap, total_bytes));
        return full_fit;
    }

    Footprint release_scratch(bool retain_prefix = false) override {
        std::lock_guard lock(mutex_);
        release_scratch_locked();
        if (!retain_prefix) {
            release_prefix_state_locked();
            return Footprint(resources_->snapshot().capacity.size(), 0);
        }
        return prefix_footprint_locked();
    }

    void release_devices() override {
        std::lock_guard lock(mutex_);
        release_scratch_locked();
        release_prefix_state_locked();
        if (weights_)
            weights_->release();
    }

    Bytes release_weights(std::span<const WeightIdentity> sources) override {
        std::lock_guard lock(mutex_);
        return weights_ ? weights_->release_sources(sources) : 0;
    }

    Footprint retained_weights() const override {
        std::lock_guard lock(mutex_);
        Footprint f(resources_->snapshot().capacity.size(), 0);
        if (weights_ && static_cast<std::size_t>(device_index_ + 1) < f.size())
            f[static_cast<std::size_t>(device_index_ + 1)] = weights_->reserved();
        return f;
    }

    std::vector<DeviceWeightPlacement> weight_placement() const override {
        std::lock_guard lock(mutex_);
        if (!weights_)
            return {};
        return {{device_index_, weights_->capacity(), weights_->allocated()}};
    }

    bool supports_weight_sources() const override {
        return true;
    }

    bool supports_bf16_weights() const override {
        return true;
    }

    void dense(
        std::span<const float> weights,
        std::span<const float> bias,
        std::span<const float> input,
        std::size_t in,
        std::size_t out,
        std::span<float> output,
        const std::atomic_bool& cancel,
        bool /*precise*/ = false
    ) override {
        check_cancel(cancel);
        require(in > 0 && out > 0 && input.size() % in == 0, "metal_dense_shape");
        const std::size_t rows = input.size() / in;
        require(
            weights.size() == out * in && output.size() == rows * out
                && (bias.empty() || bias.size() == out),
            "metal_dense_bounds"
        );
        std::lock_guard lock(mutex_);
        @autoreleasepool {
            id<MTLBuffer> wbuf = [device_ newBufferWithBytes:weights.data()
                                                      length:weights.size_bytes()
                                                     options:MTLResourceStorageModeShared];
            require(wbuf != nil, "metal_dense_weight_alloc");
            run_single_projection_locked(
                wbuf,
                kEncF32,
                in * sizeof(float),
                bias,
                input,
                in,
                out,
                output,
                cancel
            );
        }
    }

    void dense_weight(
        const WeightIdentity& wid,
        std::span<const float> weights,
        std::span<const float> bias,
        std::span<const float> input,
        std::size_t in,
        std::size_t out,
        std::span<float> output,
        const std::atomic_bool& cancel,
        bool /*precise*/ = false
    ) override {
        check_cancel(cancel);
        require(in > 0 && out > 0 && input.size() % in == 0, "metal_dense_shape");
        const std::size_t rows = input.size() / in;
        require(
            weights.size() == out * in && output.size() == rows * out
                && (bias.empty() || bias.size() == out),
            "metal_dense_bounds"
        );
        std::lock_guard lock(mutex_);
        @autoreleasepool {
            const DeviceWeights::Key key{wid, 0, out, in * sizeof(float)};
            id<MTLBuffer> wbuf = nil;
            if (auto* ptr = weights_->find(key, true)) {
                wbuf = static_cast<MetalBufferBox*>(ptr)->buffer;
            } else {
                const auto bytes = std::as_bytes(weights);
                if (auto* retained = weights_->retain(key, bytes, cancel)) {
                    wbuf = static_cast<MetalBufferBox*>(retained)->buffer;
                } else {
                    wbuf = [device_ newBufferWithBytes:weights.data()
                                                length:weights.size_bytes()
                                               options:MTLResourceStorageModeShared];
                    require(wbuf != nil, "metal_dense_weight_alloc");
                }
            }
            run_single_projection_locked(
                wbuf,
                kEncF32,
                in * sizeof(float),
                bias,
                input,
                in,
                out,
                output,
                cancel
            );
        }
    }

    ProjectionResult dense_source(
        const WeightIdentity& wid,
        const FloatWeightSource& source,
        std::span<const float> bias,
        std::span<const float> input,
        std::size_t in,
        std::size_t out,
        std::span<float> output,
        const std::atomic_bool& cancel,
        bool /*precise*/ = false,
        ProjectionPolicy /*policy*/ = ProjectionPolicy::standard
    ) override {
        if (!in || !out || input.size() % in != 0)
            return ProjectionResult::unsupported;
        const std::size_t rows = input.size() / in;
        if (output.size() != rows * out || (!bias.empty() && bias.size() != out))
            return ProjectionResult::unsupported;
        check_cancel(cancel);
        std::lock_guard lock(mutex_);
        @autoreleasepool {
            const std::size_t row_bytes = in * sizeof(float);
            const DeviceWeights::Key key{wid, 0, out, row_bytes};
            id<MTLBuffer> wbuf = nil;
            if (auto* ptr = weights_->find(key, true)) {
                wbuf = static_cast<MetalBufferBox*>(ptr)->buffer;
            } else {
                std::vector<float> host(out * in);
                source(0, host);
                check_cancel(cancel);
                if (auto* retained =
                        weights_->retain(key, std::as_bytes(std::span(host)), cancel)) {
                    wbuf = static_cast<MetalBufferBox*>(retained)->buffer;
                } else {
                    wbuf = [device_ newBufferWithBytes:host.data()
                                                length:host.size() * sizeof(float)
                                               options:MTLResourceStorageModeShared];
                    require(wbuf != nil, "metal_source_weight_alloc");
                }
            }
            run_single_projection_locked(
                wbuf, kEncF32, row_bytes, bias, input, in, out, output, cancel
            );
            return check_finite(output) ? ProjectionResult::finite
                                        : (throw std::runtime_error("metal_nonfinite_output"),
                                           ProjectionResult::unvalidated);
        }
    }

    ProjectionResult dense_bf16_source(
        const WeightIdentity& wid,
        const Bf16WeightSource& source,
        std::span<const float> bias,
        std::span<const float> input,
        std::size_t in,
        std::size_t out,
        std::span<float> output,
        const std::atomic_bool& cancel
    ) override {
        if (!in || !out || input.size() % in != 0)
            return ProjectionResult::unsupported;
        const std::size_t rows = input.size() / in;
        if (output.size() != rows * out || (!bias.empty() && bias.size() != out))
            return ProjectionResult::unsupported;
        check_cancel(cancel);
        std::lock_guard lock(mutex_);
        @autoreleasepool {
            const std::size_t row_bytes = in * sizeof(std::uint16_t);
            const DeviceWeights::Key key{wid, 0, out, row_bytes};
            id<MTLBuffer> wbuf = nil;
            if (auto* ptr = weights_->find(key, true)) {
                wbuf = static_cast<MetalBufferBox*>(ptr)->buffer;
            } else {
                std::vector<std::uint16_t> host(out * in);
                source(0, host);
                check_cancel(cancel);
                if (auto* retained =
                        weights_->retain(key, std::as_bytes(std::span(host)), cancel)) {
                    wbuf = static_cast<MetalBufferBox*>(retained)->buffer;
                } else {
                    wbuf =
                        [device_ newBufferWithBytes:host.data()
                                             length:host.size() * sizeof(std::uint16_t)
                                            options:MTLResourceStorageModeShared];
                    require(wbuf != nil, "metal_bf16_weight_alloc");
                }
            }
            run_single_projection_locked(
                wbuf, kEncBf16, row_bytes, bias, input, in, out, output, cancel
            );
            require(check_finite(output), "metal_nonfinite_output");
            return ProjectionResult::finite;
        }
    }

    ProjectionResult dense_gguf_source(
        const WeightIdentity& wid,
        gguf::Encoding enc,
        const GgufWeightSource& source,
        std::span<const float> bias,
        std::span<const float> input,
        std::size_t in,
        std::size_t out,
        std::span<float> output,
        const std::atomic_bool& cancel,
        bool /*precise*/ = false,
        bool retain_misses = true
    ) override {
        if (!gguf::supported(enc) || !in || !out || input.size() % in != 0)
            return ProjectionResult::unsupported;
        const auto bvals = gguf::block_values(enc);
        if (in % bvals != 0)
            return ProjectionResult::unsupported;
        const std::size_t rows = input.size() / in;
        if (output.size() != rows * out || (!bias.empty() && bias.size() != out))
            return ProjectionResult::unsupported;
        check_cancel(cancel);
        std::lock_guard lock(mutex_);
        @autoreleasepool {
            const std::size_t row_bytes = (in / bvals) * gguf::block_bytes(enc);
            id<MTLBuffer> wbuf =
                resolve_gguf_weight_locked(wid, source, out, row_bytes, retain_misses, cancel);
            run_single_projection_locked(
                wbuf, encoding_id(enc), row_bytes, bias, input, in, out, output, cancel
            );
            require(check_finite(output), "metal_nonfinite_output");
            return ProjectionResult::finite;
        }
    }

    ProjectionResult dense_gguf_batch(
        std::span<const GgufBatchJob> jobs, const std::atomic_bool& cancel
    ) override {
        if (jobs.empty())
            return ProjectionResult::unsupported;
        // Validate every job before touching sources or outputs.
        for (const auto& job : jobs) {
            if (!job.identity || !job.source || !job.in || !job.out
                || job.input.size() % job.in != 0)
                return ProjectionResult::unsupported;
            const std::size_t rows = job.input.size() / job.in;
            if (!rows || rows > gguf_batch_max_rows || job.output.size() != rows * job.out)
                return ProjectionResult::unsupported;
            if (job.encoding) {
                if (!gguf::supported(*job.encoding))
                    return ProjectionResult::unsupported;
                if (job.in % gguf::block_values(*job.encoding) != 0)
                    return ProjectionResult::unsupported;
            }
        }
        check_cancel(cancel);
        std::lock_guard lock(mutex_);
        @autoreleasepool {
            struct PreparedJob {
                id<MTLBuffer> weight_buf = nil;
                std::uint32_t enc = kEncF32;
                std::size_t row_bytes = 0;
                std::size_t rows = 0;
                std::size_t in = 0;
                std::size_t out = 0;
                std::size_t in_offset = 0;
                std::size_t out_offset = 0;
            };
            std::vector<PreparedJob> prepared;
            prepared.reserve(jobs.size());
            std::size_t total_in_bytes = 0;
            std::size_t total_out_bytes = 0;
            auto align256 = [](std::size_t n) { return (n + 255u) & ~std::size_t(255u); };

            for (const auto& job : jobs) {
                check_cancel(cancel);
                const std::size_t rows = job.input.size() / job.in;
                const std::uint32_t enc =
                    job.encoding ? encoding_id(*job.encoding) : kEncF32;
                const std::size_t row_bytes =
                    job.encoding
                        ? (job.in / gguf::block_values(*job.encoding))
                              * gguf::block_bytes(*job.encoding)
                        : job.in * sizeof(float);
                id<MTLBuffer> wbuf = resolve_gguf_weight_locked(
                    *job.identity, *job.source, job.out, row_bytes, job.retain_misses, cancel
                );
                PreparedJob pj{};
                pj.weight_buf = wbuf;
                pj.enc = enc;
                pj.row_bytes = row_bytes;
                pj.rows = rows;
                pj.in = job.in;
                pj.out = job.out;
                pj.in_offset = total_in_bytes;
                pj.out_offset = total_out_bytes;
                total_in_bytes += align256(job.input.size_bytes());
                total_out_bytes += align256(job.output.size_bytes());
                prepared.push_back(std::move(pj));
            }

            id<MTLBuffer> in_buf =
                [device_ newBufferWithLength:std::max<NSUInteger>(total_in_bytes, 64)
                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> out_buf =
                [device_ newBufferWithLength:std::max<NSUInteger>(total_out_bytes, 64)
                                     options:MTLResourceStorageModeShared];
            require(in_buf != nil && out_buf != nil, "metal_batch_io_alloc");

            auto* in_base = static_cast<std::byte*>(in_buf.contents);
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                std::memcpy(
                    in_base + prepared[i].in_offset,
                    jobs[i].input.data(),
                    jobs[i].input.size_bytes()
                );
            }

            // Encode all jobs into ONE command buffer and submit once!
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            require(cmd != nil, "metal_command_buffer");

            id<MTLComputeCommandEncoder> matvec_enc = nil;
            auto ensure_matvec_enc = [&]() -> id<MTLComputeCommandEncoder> {
                if (matvec_enc == nil) {
                    matvec_enc = [cmd computeCommandEncoder];
                    require(matvec_enc != nil, "metal_compute_encoder");
                    [matvec_enc setComputePipelineState:pso_gguf_matvec_];
                    [matvec_enc setBuffer:dummy_buf_ offset:0 atIndex:2];
                    [matvec_enc setBuffer:tables_buf_ offset:0 atIndex:4];
                }
                return matvec_enc;
            };
            auto finish_matvec_enc = [&]() {
                if (matvec_enc != nil) {
                    [matvec_enc endEncoding];
                    matvec_enc = nil;
                }
            };

            id<MTLBuffer> tile_buf = nil;
            for (const auto& pj : prepared) {
                if (pj.rows <= gguf_batch_rows) {
                    auto enc = ensure_matvec_enc();
                    MatvecParams params{
                        pj.enc,
                        static_cast<std::uint32_t>(pj.rows),
                        static_cast<std::uint32_t>(pj.in),
                        static_cast<std::uint32_t>(pj.out),
                        static_cast<std::uint32_t>(pj.row_bytes),
                        0u
                    };
                    [enc setBuffer:pj.weight_buf offset:0 atIndex:0];
                    [enc setBuffer:in_buf offset:pj.in_offset atIndex:1];
                    [enc setBuffer:out_buf offset:pj.out_offset atIndex:3];
                    [enc setBytes:&params length:sizeof(params) atIndex:5];
                    const NSUInteger groups = (pj.out + 3u) / 4u;
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    finish_matvec_enc();
                    encode_large_gemm_locked(
                        cmd,
                        pj.weight_buf,
                        pj.enc,
                        pj.row_bytes,
                        in_buf,
                        pj.in_offset,
                        out_buf,
                        pj.out_offset,
                        pj.rows,
                        pj.in,
                        pj.out,
                        tile_buf
                    );
                }
            }
            finish_matvec_enc();

            [cmd commit];
            [cmd waitUntilCompleted];
            require(
                cmd.status == MTLCommandBufferStatusCompleted, "metal_batch_exec_failed"
            );

            const auto* out_base = static_cast<const std::byte*>(out_buf.contents);
            for (std::size_t i = 0; i < jobs.size(); ++i) {
                std::memcpy(
                    jobs[i].output.data(),
                    out_base + prepared[i].out_offset,
                    jobs[i].output.size_bytes()
                );
                require(check_finite(jobs[i].output), "metal_nonfinite_output");
            }
            return ProjectionResult::finite;
        }
    }

    bool attend(
        std::span<const float> q,
        std::span<const float> keys,
        std::span<const float> values,
        std::size_t rows,
        std::size_t key_count,
        std::size_t heads,
        std::size_t kv_heads,
        std::size_t dim,
        std::size_t causal_queries,
        std::size_t window,
        std::size_t query_offset,
        std::span<float> output,
        const std::atomic_bool& cancel
    ) override {
        if (!rows || !key_count || !heads || !kv_heads || heads % kv_heads != 0 || !dim
            || dim > kCachedAttentionDim || q.size() != rows * heads * dim
            || output.size() != q.size()
            || keys.size() != key_count * kv_heads * dim
            || values.size() != keys.size())
            return false;
        check_cancel(cancel);
        std::lock_guard lock(mutex_);
        @autoreleasepool {
            id<MTLBuffer> qbuf = [device_ newBufferWithBytes:q.data()
                                                      length:q.size_bytes()
                                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> kbuf = [device_ newBufferWithBytes:keys.data()
                                                      length:keys.size_bytes()
                                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> vbuf = [device_ newBufferWithBytes:values.data()
                                                      length:values.size_bytes()
                                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> obuf = [device_ newBufferWithLength:output.size_bytes()
                                                      options:MTLResourceStorageModeShared];
            require(
                qbuf != nil && kbuf != nil && vbuf != nil && obuf != nil,
                "metal_attend_alloc"
            );

            AttendParams p{
                static_cast<std::uint32_t>(rows),
                static_cast<std::uint32_t>(key_count),
                static_cast<std::uint32_t>(heads),
                static_cast<std::uint32_t>(kv_heads),
                static_cast<std::uint32_t>(dim),
                static_cast<std::uint32_t>(causal_queries),
                static_cast<std::uint32_t>(window),
                static_cast<std::uint32_t>(query_offset),
                1.0f / std::sqrt(static_cast<float>(dim))
            };
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_attend_];
            [enc setBuffer:qbuf offset:0 atIndex:0];
            [enc setBuffer:kbuf offset:0 atIndex:1];
            [enc setBuffer:vbuf offset:0 atIndex:2];
            [enc setBuffer:obuf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, heads, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require(
                cmd.status == MTLCommandBufferStatusCompleted, "metal_attend_failed"
            );
            std::memcpy(output.data(), obuf.contents, output.size_bytes());
            require(check_finite(output), "metal_nonfinite_output");
            return true;
        }
    }

    bool attend_cached(
        std::uint64_t layer,
        std::span<const float> q,
        std::span<const float> keys,
        std::span<const float> values,
        std::size_t rows,
        std::size_t position,
        std::size_t heads,
        std::size_t kv_heads,
        std::size_t dim,
        float scale,
        std::span<float> output,
        const std::atomic_bool& cancel,
        std::span<const std::uint32_t> selected = {},
        std::span<const std::uint32_t> offsets = {}
    ) override {
        const std::size_t width = kv_heads * dim;
        const std::size_t positions = position + rows;
        const bool has_selected = !selected.empty();
        if (!rows || !heads || !kv_heads || heads % kv_heads != 0 || !dim
            || dim > kCachedAttentionDim || q.size() != rows * heads * dim
            || output.size() != q.size() || keys.size() < positions * width
            || values.size() < positions * width)
            return false;
        if (has_selected && offsets.size() != rows + 1)
            return false;
        check_cancel(cancel);
        std::lock_guard lock(mutex_);
        @autoreleasepool {
            auto* m = ensure_mirror_locked(layer, positions, width, /*fp16=*/false);
            if (!m)
                return false;
            const std::size_t start_pos =
                (position <= m->valid) ? position : 0;
            const std::size_t copy_rows = positions - start_pos;
            auto* dst_k = static_cast<float*>(m->buffer.contents);
            auto* dst_v = dst_k + m->capacity * width;
            std::memcpy(
                dst_k + start_pos * width,
                keys.data() + start_pos * width,
                copy_rows * width * sizeof(float)
            );
            std::memcpy(
                dst_v + start_pos * width,
                values.data() + start_pos * width,
                copy_rows * width * sizeof(float)
            );
            m->valid = positions;

            std::size_t max_visible = positions;
            if (has_selected) {
                max_visible = 0;
                for (std::size_t r = 0; r < rows; ++r)
                    max_visible =
                        std::max<std::size_t>(max_visible, offsets[r + 1] - offsets[r]);
                if (!max_visible)
                    return false;
            }
            const std::size_t segments =
                (max_visible + kCachedAttentionSeg - 1) / kCachedAttentionSeg;
            const std::size_t partial_floats = rows * heads * segments * (dim + 2);

            id<MTLBuffer> qbuf = [device_ newBufferWithBytes:q.data()
                                                      length:q.size_bytes()
                                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> pbuf =
                [device_ newBufferWithLength:partial_floats * sizeof(float)
                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> obuf = [device_ newBufferWithLength:output.size_bytes()
                                                      options:MTLResourceStorageModeShared];
            id<MTLBuffer> sbuf =
                has_selected
                    ? [device_ newBufferWithBytes:selected.data()
                                           length:selected.size_bytes()
                                          options:MTLResourceStorageModeShared]
                    : dummy_buf_;
            id<MTLBuffer> offbuf =
                has_selected
                    ? [device_ newBufferWithBytes:offsets.data()
                                           length:offsets.size_bytes()
                                          options:MTLResourceStorageModeShared]
                    : dummy_buf_;
            require(
                qbuf != nil && pbuf != nil && obuf != nil && sbuf != nil && offbuf != nil,
                "metal_cached_attend_alloc"
            );

            CachedAttendParams p{
                static_cast<std::uint32_t>(rows),
                static_cast<std::uint32_t>(position),
                static_cast<std::uint32_t>(heads),
                static_cast<std::uint32_t>(kv_heads),
                static_cast<std::uint32_t>(dim),
                static_cast<std::uint32_t>(segments),
                has_selected ? 1u : 0u,
                scale
            };
            const NSUInteger v_offset = m->capacity * width * sizeof(float);

            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_cached_attn_];
            [enc setBuffer:qbuf offset:0 atIndex:0];
            [enc setBuffer:m->buffer offset:0 atIndex:1];
            [enc setBuffer:m->buffer offset:v_offset atIndex:2];
            [enc setBuffer:pbuf offset:0 atIndex:3];
            [enc setBuffer:sbuf offset:0 atIndex:4];
            [enc setBuffer:offbuf offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(rows, heads, segments)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_cached_combine_];
            [enc setBuffer:pbuf offset:0 atIndex:0];
            [enc setBuffer:obuf offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(rows, heads, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(dim, 128), 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require(
                cmd.status == MTLCommandBufferStatusCompleted,
                "metal_cached_attend_failed"
            );

            std::memcpy(output.data(), obuf.contents, output.size_bytes());
            require(check_finite(output), "metal_nonfinite_output");
            return true;
        }
    }

    bool attend_inkling_cached(
        const InklingAttention& a, const std::atomic_bool& cancel
    ) override {
        check_cancel(cancel);
        const std::size_t width = a.kv_heads * a.dim;
        const std::size_t positions = a.position + a.rows;
        if (!a.rows || !a.heads || !a.kv_heads || a.heads % a.kv_heads != 0 || !a.dim
            || a.dim > kCachedAttentionDim || !a.rel_dim || a.rel_dim > 32
            || !a.rel_extent || a.rel_bias.size() != a.rel_extent * a.rel_dim
            || a.q.size() != a.rows * a.heads * a.dim || a.output.size() != a.q.size()
            || a.rel_q.size() != a.rows * a.heads * a.rel_dim
            || a.sinks.size() != a.rows * a.heads
            || a.new_keys.size() != a.rows * width
            || a.new_values.size() != a.rows * width)
            return false;
        if (a.window) {
            if (a.rows > a.window || a.past_keys.size() < a.window * width
                || a.past_values.size() < a.window * width)
                return false;
        } else {
            if (a.past_keys.size() < positions * width
                || a.past_values.size() < positions * width)
                return false;
        }
        const std::size_t ring_cap = a.window ? 2 * a.window : 0;
        const std::uint32_t ring_mask =
            (ring_cap && (ring_cap & (ring_cap - 1)) == 0)
                ? static_cast<std::uint32_t>(ring_cap - 1)
                : 0u;
        const std::size_t longest =
            a.window ? std::min(positions, a.window) : positions;
        const std::size_t segments =
            (longest + kCachedAttentionSeg - 1) / kCachedAttentionSeg;

        std::lock_guard lock(mutex_);
        @autoreleasepool {
            auto* m = ensure_mirror_locked(
                a.layer, a.window ? ring_cap : positions, width, /*fp16=*/true
            );
            if (!m)
                return false;
            auto* rb = ensure_rel_bias_locked(a.rel_layer, a.rel_bias);
            if (!rb)
                return false;

            auto* m_keys = static_cast<std::uint16_t*>(m->buffer.contents);
            auto* m_vals = m_keys + m->capacity * width;

            // Populate/refresh FP16 mirror on unified memory.
            if (a.window) {
                if (m->valid != a.position) {
                    const std::size_t keep = std::min(a.position, a.window);
                    const std::size_t first_pos = a.position - keep;
                    for (std::size_t p = first_pos; p < a.position; ++p) {
                        const std::size_t src_slot = p % a.window;
                        const std::size_t dst_slot =
                            ring_mask ? (p & ring_mask) : (p % ring_cap);
                        std::memcpy(
                            m_keys + dst_slot * width,
                            a.past_keys.data() + src_slot * width,
                            width * sizeof(std::uint16_t)
                        );
                        std::memcpy(
                            m_vals + dst_slot * width,
                            a.past_values.data() + src_slot * width,
                            width * sizeof(std::uint16_t)
                        );
                    }
                }
            } else if (m->valid != a.position) {
                if (a.position > 0) {
                    std::memcpy(
                        m_keys,
                        a.past_keys.data(),
                        a.position * width * sizeof(std::uint16_t)
                    );
                    std::memcpy(
                        m_vals,
                        a.past_values.data(),
                        a.position * width * sizeof(std::uint16_t)
                    );
                }
            }

            // Convert new FP32 keys/values to FP16 on CPU/shared buffer or GPU.
            id<MTLBuffer> nk_buf =
                [device_ newBufferWithBytes:a.new_keys.data()
                                     length:a.new_keys.size_bytes()
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> nv_buf =
                [device_ newBufferWithBytes:a.new_values.data()
                                     length:a.new_values.size_bytes()
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> qbuf =
                [device_ newBufferWithBytes:a.q.data()
                                     length:a.q.size_bytes()
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> rqbuf =
                [device_ newBufferWithBytes:a.rel_q.data()
                                     length:a.rel_q.size_bytes()
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> sinkbuf =
                [device_ newBufferWithBytes:a.sinks.data()
                                     length:a.sinks.size_bytes()
                                    options:MTLResourceStorageModeShared];
            const std::size_t partial_floats =
                a.rows * a.heads * segments * (a.dim + 2);
            id<MTLBuffer> pbuf =
                [device_ newBufferWithLength:partial_floats * sizeof(float)
                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> obuf =
                [device_ newBufferWithLength:a.output.size_bytes()
                                     options:MTLResourceStorageModeShared];
            require(
                nk_buf != nil && nv_buf != nil && qbuf != nil && rqbuf != nil
                    && sinkbuf != nil && pbuf != nil && obuf != nil,
                "metal_inkling_attend_alloc"
            );

            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            // Upload new keys/values as FP16 into mirror (handles ring wrap cleanly).
            [enc setComputePipelineState:pso_f32_to_f16_];
            const NSUInteger v_base = m->capacity * width * sizeof(std::uint16_t);
            auto encode_f32_to_f16 = [&](id<MTLBuffer> src_b,
                                         NSUInteger src_off,
                                         id<MTLBuffer> dst_b,
                                         NSUInteger dst_off,
                                         std::uint32_t count) {
                [enc setBuffer:src_b offset:src_off atIndex:0];
                [enc setBuffer:dst_b offset:dst_off atIndex:1];
                [enc setBytes:&count length:sizeof(count) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(count, 256), 1, 1)];
            };
            if (a.window) {
                const std::size_t first_slot =
                    ring_mask ? (a.position & ring_mask) : (a.position % ring_cap);
                const std::size_t part1 = std::min(a.rows, ring_cap - first_slot);
                const std::size_t part2 = a.rows - part1;
                encode_f32_to_f16(
                    nk_buf,
                    0,
                    m->buffer,
                    first_slot * width * sizeof(std::uint16_t),
                    static_cast<std::uint32_t>(part1 * width)
                );
                encode_f32_to_f16(
                    nv_buf,
                    0,
                    m->buffer,
                    v_base + first_slot * width * sizeof(std::uint16_t),
                    static_cast<std::uint32_t>(part1 * width)
                );
                if (part2 > 0) {
                    encode_f32_to_f16(
                        nk_buf,
                        part1 * width * sizeof(float),
                        m->buffer,
                        0,
                        static_cast<std::uint32_t>(part2 * width)
                    );
                    encode_f32_to_f16(
                        nv_buf,
                        part1 * width * sizeof(float),
                        m->buffer,
                        v_base,
                        static_cast<std::uint32_t>(part2 * width)
                    );
                }
            } else {
                const auto count = static_cast<std::uint32_t>(a.rows * width);
                const NSUInteger off = a.position * width * sizeof(std::uint16_t);
                encode_f32_to_f16(nk_buf, 0, m->buffer, off, count);
                encode_f32_to_f16(nv_buf, 0, m->buffer, v_base + off, count);
            }

            InklingAttendParams p{
                static_cast<std::uint32_t>(a.rows),
                static_cast<std::uint32_t>(a.position),
                static_cast<std::uint32_t>(a.heads),
                static_cast<std::uint32_t>(a.kv_heads),
                static_cast<std::uint32_t>(a.dim),
                static_cast<std::uint32_t>(a.rel_dim),
                static_cast<std::uint32_t>(a.rel_extent),
                static_cast<std::uint32_t>(a.window),
                static_cast<std::uint32_t>(ring_cap),
                ring_mask,
                static_cast<std::uint32_t>(segments),
                a.scale
            };
            [enc setComputePipelineState:pso_inkling_attn_];
            [enc setBuffer:qbuf offset:0 atIndex:0];
            [enc setBuffer:rqbuf offset:0 atIndex:1];
            [enc setBuffer:rb->buffer offset:0 atIndex:2];
            [enc setBuffer:m->buffer offset:0 atIndex:3];
            [enc setBuffer:m->buffer offset:v_base atIndex:4];
            [enc setBuffer:pbuf offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(a.rows, a.heads, segments)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_inkling_combine_];
            [enc setBuffer:pbuf offset:0 atIndex:0];
            [enc setBuffer:sinkbuf offset:0 atIndex:1];
            [enc setBuffer:obuf offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(a.rows, a.heads, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(a.dim, 128), 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require(
                cmd.status == MTLCommandBufferStatusCompleted,
                "metal_inkling_attend_failed"
            );
            m->valid = positions;

            std::memcpy(a.output.data(), obuf.contents, a.output.size_bytes());
            require(check_finite(a.output), "metal_nonfinite_output");
            return true;
        }
    }

    bool delta_step(const DeltaStep& step, const std::atomic_bool& cancel) override {
        check_cancel(cancel);
        const std::size_t rows = step.rows;
        const std::size_t dim = step.dim;
        const std::size_t heads = step.value_heads;
        const std::size_t channels = dim * (2 * step.key_heads + heads);
        const std::size_t inner = heads * dim;
        if (!rows || !dim || dim > 256 || dim % 32 != 0 || !step.key_heads || !heads
            || step.kernel < 2 || step.qkv.size() != rows * channels
            || step.z.size() != rows * inner || step.alpha.size() != rows * heads
            || step.beta.size() != rows * heads
            || step.conv.size() != channels * step.kernel || step.dt.size() != heads
            || step.a.size() != heads || step.norm.size() != dim
            || step.output.size() != rows * inner)
            return false;

        const std::size_t past = step.kernel - 1;
        const std::size_t state_floats = heads * dim * dim;
        const std::size_t history_floats = past * channels;
        const std::size_t const_floats = channels * step.kernel + 2 * heads + dim;

        std::lock_guard lock(mutex_);
        @autoreleasepool {
            auto* r = ensure_recurrent_locked(
                step.layer, state_floats + history_floats + const_floats, step.fresh
            );
            if (!r) {
                require(step.fresh, "metal_recurrent_state_lost");
                return false;
            }
            auto* base = static_cast<float*>(r->buffer.contents);
            float* state_ptr = base;
            float* history_ptr = state_ptr + state_floats;
            float* weights_ptr = history_ptr + history_floats;
            float* dt_ptr = weights_ptr + channels * step.kernel;
            float* a_ptr = dt_ptr + heads;
            float* norm_ptr = a_ptr + heads;

            if (step.fresh) {
                if (!step.initial_state.empty() || !step.initial_history.empty()) {
                    require(
                        step.initial_state.size() == state_floats
                            && step.initial_history.size() == history_floats,
                        "metal_snapshot_shape"
                    );
                    std::memcpy(
                        state_ptr,
                        step.initial_state.data(),
                        step.initial_state.size_bytes()
                    );
                    std::memcpy(
                        history_ptr,
                        step.initial_history.data(),
                        step.initial_history.size_bytes()
                    );
                } else {
                    std::memset(
                        state_ptr, 0, (state_floats + history_floats) * sizeof(float)
                    );
                }
                std::memcpy(weights_ptr, step.conv.data(), step.conv.size_bytes());
                std::memcpy(dt_ptr, step.dt.data(), step.dt.size_bytes());
                std::memcpy(a_ptr, step.a.data(), step.a.size_bytes());
                std::memcpy(norm_ptr, step.norm.data(), step.norm.size_bytes());
            }

            id<MTLBuffer> qkv_buf =
                [device_ newBufferWithBytes:step.qkv.data()
                                     length:step.qkv.size_bytes()
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> z_buf =
                [device_ newBufferWithBytes:step.z.data()
                                     length:step.z.size_bytes()
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> alpha_buf =
                [device_ newBufferWithBytes:step.alpha.data()
                                     length:step.alpha.size_bytes()
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> beta_buf =
                [device_ newBufferWithBytes:step.beta.data()
                                     length:step.beta.size_bytes()
                                    options:MTLResourceStorageModeShared];
            id<MTLBuffer> mixed_buf =
                [device_ newBufferWithLength:rows * channels * sizeof(float)
                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> next_hist_buf =
                [device_ newBufferWithLength:std::max<NSUInteger>(
                                                 history_floats * sizeof(float), 64
                                             )
                                     options:MTLResourceStorageModeShared];
            id<MTLBuffer> out_buf =
                [device_ newBufferWithLength:step.output.size_bytes()
                                     options:MTLResourceStorageModeShared];
            require(
                qkv_buf != nil && z_buf != nil && alpha_buf != nil && beta_buf != nil
                    && mixed_buf != nil && next_hist_buf != nil && out_buf != nil,
                "metal_delta_alloc"
            );

            DeltaParams p{
                static_cast<std::uint32_t>(rows),
                static_cast<std::uint32_t>(channels),
                static_cast<std::uint32_t>(step.key_heads),
                static_cast<std::uint32_t>(heads),
                static_cast<std::uint32_t>(dim),
                static_cast<std::uint32_t>(step.kernel),
                step.sigmoid_gate ? 1u : 0u,
                step.eps
            };

            const NSUInteger hist_off = state_floats * sizeof(float);
            const NSUInteger w_off = (state_floats + history_floats) * sizeof(float);
            const NSUInteger dt_off =
                w_off + channels * step.kernel * sizeof(float);
            const NSUInteger a_off = dt_off + heads * sizeof(float);
            const NSUInteger norm_off = a_off + heads * sizeof(float);

            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            // 1. Causal depthwise conv + SiLU + next_history.
            const std::size_t conv_threads = std::max(rows, past) * channels;
            [enc setComputePipelineState:pso_delta_conv_];
            [enc setBuffer:qkv_buf offset:0 atIndex:0];
            [enc setBuffer:r->buffer offset:hist_off atIndex:1];
            [enc setBuffer:r->buffer offset:w_off atIndex:2];
            [enc setBuffer:mixed_buf offset:0 atIndex:3];
            [enc setBuffer:next_hist_buf offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(conv_threads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(
                                          std::min<NSUInteger>(conv_threads, 256), 1, 1
                                      )];

            // 2. L2 norm of q and k heads.
            [enc setComputePipelineState:pso_delta_l2_];
            [enc setBuffer:mixed_buf offset:0 atIndex:0];
            [enc setBytes:&p length:sizeof(p) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 2 * step.key_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];

            // 3. Per-head recurrent delta rule + RMSNorm + gating.
            [enc setComputePipelineState:pso_delta_heads_];
            [enc setBuffer:mixed_buf offset:0 atIndex:0];
            [enc setBuffer:z_buf offset:0 atIndex:1];
            [enc setBuffer:alpha_buf offset:0 atIndex:2];
            [enc setBuffer:beta_buf offset:0 atIndex:3];
            [enc setBuffer:r->buffer offset:dt_off atIndex:4];
            [enc setBuffer:r->buffer offset:a_off atIndex:5];
            [enc setBuffer:r->buffer offset:norm_off atIndex:6];
            [enc setBuffer:r->buffer offset:0 atIndex:7];
            [enc setBuffer:out_buf offset:0 atIndex:8];
            [enc setBytes:&p length:sizeof(p) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require(
                cmd.status == MTLCommandBufferStatusCompleted, "metal_delta_failed"
            );

            std::memcpy(history_ptr, next_hist_buf.contents, history_floats * sizeof(float));
            std::memcpy(step.output.data(), out_buf.contents, step.output.size_bytes());
            require(check_finite(step.output), "metal_nonfinite_output");
            return true;
        }
    }

    void copy_recurrent_state(
        std::uint64_t layer,
        std::span<float> state_out,
        std::span<float> history_out
    ) override {
        std::lock_guard lock(mutex_);
        auto it = recurrent_.find(layer);
        require(it != recurrent_.end() && it->second.buffer != nil, "metal_recurrent_missing");
        const auto& r = it->second;
        require(
            state_out.size() + history_out.size() <= r.floats, "metal_recurrent_bounds"
        );
        const auto* base = static_cast<const float*>(r.buffer.contents);
        if (!state_out.empty())
            std::memcpy(state_out.data(), base, state_out.size_bytes());
        if (!history_out.empty())
            std::memcpy(
                history_out.data(),
                base + state_out.size(),
                history_out.size_bytes()
            );
    }

private:
    static bool check_finite(std::span<const float> values) {
        for (float v : values) {
            if (!std::isfinite(v))
                return false;
        }
        return true;
    }

    Bytes compute_max_weight_budget() const {
        const auto snap = resources_->snapshot();
        const std::size_t idx = static_cast<std::size_t>(device_index_) + 1;
        if (idx >= snap.capacity.size())
            return 0;
        const Bytes cap = snap.capacity[idx];
        const Bytes used = snap.used[idx];
        const Bytes avail = cap > used ? cap - used : 0;
        return avail > kScratchReserve ? avail - kScratchReserve : 0;
    }

    Footprint device_footprint(Bytes bytes) const {
        Footprint f(resources_->snapshot().capacity.size(), 0);
        f[static_cast<std::size_t>(device_index_) + 1] = bytes;
        return f;
    }

    Footprint prefix_footprint_locked() const {
        Bytes total = 0;
        for (const auto& [_, m] : mirrors_)
            total += m.reserved_bytes;
        for (const auto& [_, r] : recurrent_)
            total += r.reserved_bytes;
        for (const auto& [_, rb] : rel_biases_)
            total += rb.reserved_bytes;
        return device_footprint(total);
    }

    void release_scratch_locked() {
        // Transient buffers are ARC-scoped per call; no lingering reservations.
    }

    void release_prefix_state_locked() {
        for (auto& [_, m] : mirrors_) {
            m.buffer = nil;
            if (m.handle)
                resources_->released(m.handle);
        }
        mirrors_.clear();
        for (auto& [_, r] : recurrent_) {
            r.buffer = nil;
            if (r.handle)
                resources_->released(r.handle);
        }
        recurrent_.clear();
        for (auto& [_, rb] : rel_biases_) {
            rb.buffer = nil;
            if (rb.handle)
                resources_->released(rb.handle);
        }
        rel_biases_.clear();
    }

    MirrorEntry* ensure_mirror_locked(
        std::uint64_t layer, std::size_t needed_rows, std::size_t width, bool fp16
    ) {
        auto it = mirrors_.find(layer);
        if (it != mirrors_.end() && it->second.width == width
            && it->second.fp16 == fp16 && it->second.capacity >= needed_rows) {
            return &it->second;
        }
        if (it != mirrors_.end()) {
            it->second.buffer = nil;
            if (it->second.handle)
                resources_->released(it->second.handle);
            mirrors_.erase(it);
        }
        const std::size_t cap_rows = std::max<std::size_t>(needed_rows, 256);
        const std::size_t elem_bytes = fp16 ? sizeof(std::uint16_t) : sizeof(float);
        const Bytes bytes = Bytes(2) * cap_rows * width * elem_bytes;
        Handle h = 0;
        try {
            h = resources_->reserve(workload_, device_footprint(bytes));
        } catch (...) {
            return nullptr;
        }
        id<MTLBuffer> buf = [device_ newBufferWithLength:static_cast<NSUInteger>(bytes)
                                                 options:MTLResourceStorageModeShared];
        if (buf == nil) {
            resources_->released(h);
            return nullptr;
        }
        auto [inserted, _] = mirrors_.emplace(
            layer, MirrorEntry{buf, cap_rows, width, 0, fp16, bytes, h}
        );
        return &inserted->second;
    }

    RecurrentEntry* ensure_recurrent_locked(
        std::uint64_t layer, std::size_t floats, bool fresh
    ) {
        auto it = recurrent_.find(layer);
        if (it != recurrent_.end() && it->second.floats == floats)
            return &it->second;
        if (!fresh)
            return nullptr;
        if (it != recurrent_.end()) {
            it->second.buffer = nil;
            if (it->second.handle)
                resources_->released(it->second.handle);
            recurrent_.erase(it);
        }
        const Bytes bytes = Bytes(floats) * sizeof(float);
        Handle h = 0;
        try {
            h = resources_->reserve(workload_, device_footprint(bytes));
        } catch (...) {
            return nullptr;
        }
        id<MTLBuffer> buf = [device_ newBufferWithLength:static_cast<NSUInteger>(bytes)
                                                 options:MTLResourceStorageModeShared];
        if (buf == nil) {
            resources_->released(h);
            return nullptr;
        }
        auto [inserted, _] =
            recurrent_.emplace(layer, RecurrentEntry{buf, floats, bytes, h});
        return &inserted->second;
    }

    RelBiasEntry* ensure_rel_bias_locked(
        std::uint64_t rel_layer, std::span<const float> rel_bias
    ) {
        auto it = rel_biases_.find(rel_layer);
        if (it != rel_biases_.end() && it->second.floats == rel_bias.size())
            return &it->second;
        if (it != rel_biases_.end()) {
            it->second.buffer = nil;
            if (it->second.handle)
                resources_->released(it->second.handle);
            rel_biases_.erase(it);
        }
        const Bytes bytes = rel_bias.size_bytes();
        Handle h = 0;
        try {
            h = resources_->reserve(workload_, device_footprint(bytes));
        } catch (...) {
            return nullptr;
        }
        id<MTLBuffer> buf = [device_ newBufferWithBytes:rel_bias.data()
                                                 length:static_cast<NSUInteger>(bytes)
                                                options:MTLResourceStorageModeShared];
        if (buf == nil) {
            resources_->released(h);
            return nullptr;
        }
        auto [inserted, _] = rel_biases_.emplace(
            rel_layer, RelBiasEntry{buf, rel_bias.size(), bytes, h}
        );
        return &inserted->second;
    }

    id<MTLBuffer> resolve_gguf_weight_locked(
        const WeightIdentity& wid,
        const GgufWeightSource& source,
        std::size_t out,
        std::size_t row_bytes,
        bool retain_misses,
        const std::atomic_bool& cancel
    ) {
        const DeviceWeights::Key key{wid, 0, out, row_bytes};
        if (auto* ptr = weights_->find(key, retain_misses))
            return static_cast<MetalBufferBox*>(ptr)->buffer;

        const std::size_t total_bytes = out * row_bytes;
        if (retain_misses) {
            std::vector<std::byte> host(total_bytes);
            source(0, host);
            check_cancel(cancel);
            if (auto* retained = weights_->retain(key, host, cancel))
                return static_cast<MetalBufferBox*>(retained)->buffer;
            id<MTLBuffer> tmp = [device_ newBufferWithBytes:host.data()
                                                     length:total_bytes
                                                    options:MTLResourceStorageModeShared];
            require(tmp != nil, "metal_gguf_weight_alloc");
            return tmp;
        }
        id<MTLBuffer> tmp = [device_ newBufferWithLength:total_bytes
                                                 options:MTLResourceStorageModeShared];
        require(tmp != nil, "metal_gguf_stream_alloc");
        source(
            0,
            std::span<std::byte>(
                static_cast<std::byte*>(tmp.contents), total_bytes
            )
        );
        check_cancel(cancel);
        return tmp;
    }

    void encode_large_gemm_locked(
        id<MTLCommandBuffer> cmd,
        id<MTLBuffer> wbuf,
        std::uint32_t enc,
        std::size_t row_bytes,
        id<MTLBuffer> in_buf,
        std::size_t in_offset,
        id<MTLBuffer> out_buf,
        std::size_t out_offset,
        std::size_t rows,
        std::size_t in,
        std::size_t out,
        id<MTLBuffer> __strong& tile_buf
    ) {
        MPSMatrixDescriptor* descA = [MPSMatrixDescriptor
            matrixDescriptorWithRows:rows
                             columns:in
                            rowBytes:in * sizeof(float)
                            dataType:MPSDataTypeFloat32];
        MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:in_buf
                                                     offset:in_offset
                                                 descriptor:descA];

        if (enc == kEncF32) {
            MPSMatrixDescriptor* descB = [MPSMatrixDescriptor
                matrixDescriptorWithRows:out
                                 columns:in
                                rowBytes:in * sizeof(float)
                                dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* descC = [MPSMatrixDescriptor
                matrixDescriptorWithRows:rows
                                 columns:out
                                rowBytes:out * sizeof(float)
                                dataType:MPSDataTypeFloat32];
            MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:wbuf
                                                         offset:0
                                                     descriptor:descB];
            MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:out_buf
                                                         offset:out_offset
                                                     descriptor:descC];
            MPSMatrixMultiplication* gemm = [[MPSMatrixMultiplication alloc]
                initWithDevice:device_
                 transposeLeft:NO
                transposeRight:YES
                    resultRows:rows
                 resultColumns:out
               interiorColumns:in
                         alpha:1.0
                          beta:0.0];
            [gemm encodeToCommandBuffer:cmd
                             leftMatrix:matA
                            rightMatrix:matB
                           resultMatrix:matC];
            return;
        }

        // Packed/BF16/F16 weights: stream tiled F32 dequant into bounded tile_buf,
        // then multiply each tile with MPSMatrixMultiplication into output columns.
        const std::size_t max_tile_rows = std::max<std::size_t>(
            1,
            std::min<std::size_t>(
                out, static_cast<std::size_t>(kTileDequantBudget / (in * sizeof(float)))
            )
        );
        const std::size_t needed_tile_bytes = max_tile_rows * in * sizeof(float);
        if (tile_buf == nil || tile_buf.length < needed_tile_bytes) {
            tile_buf = [device_ newBufferWithLength:needed_tile_bytes
                                            options:MTLResourceStorageModeShared];
            require(tile_buf != nil, "metal_tile_alloc");
        }

        MPSMatrixDescriptor* descC = [MPSMatrixDescriptor
            matrixDescriptorWithRows:rows
                             columns:out
                            rowBytes:out * sizeof(float)
                            dataType:MPSDataTypeFloat32];
        MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:out_buf
                                                     offset:out_offset
                                                 descriptor:descC];

        for (std::size_t r0 = 0; r0 < out; r0 += max_tile_rows) {
            const std::size_t tile_rows = std::min(max_tile_rows, out - r0);
            {
                id<MTLComputeCommandEncoder> denc = [cmd computeCommandEncoder];
                [denc setComputePipelineState:pso_gguf_dequant_];
                [denc setBuffer:wbuf offset:r0 * row_bytes atIndex:0];
                [denc setBuffer:tile_buf offset:0 atIndex:1];
                [denc setBuffer:tables_buf_ offset:0 atIndex:2];
                DequantParams dp{
                    enc,
                    static_cast<std::uint32_t>(in),
                    static_cast<std::uint32_t>(tile_rows),
                    static_cast<std::uint32_t>(row_bytes)
                };
                [denc setBytes:&dp length:sizeof(dp) atIndex:3];
                const std::size_t work =
                    (enc == kEncBf16 || enc == kEncF16)
                        ? tile_rows * in
                        : tile_rows * (in >> 3);
                [denc dispatchThreads:MTLSizeMake(work, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(work, 256), 1, 1)];
                [denc endEncoding];
            }

            MPSMatrixDescriptor* descB = [MPSMatrixDescriptor
                matrixDescriptorWithRows:tile_rows
                                 columns:in
                                rowBytes:in * sizeof(float)
                                dataType:MPSDataTypeFloat32];
            MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:tile_buf
                                                         offset:0
                                                     descriptor:descB];
            MPSMatrixMultiplication* gemm = [[MPSMatrixMultiplication alloc]
                initWithDevice:device_
                 transposeLeft:NO
                transposeRight:YES
                    resultRows:rows
                 resultColumns:tile_rows
               interiorColumns:in
                         alpha:1.0
                          beta:0.0];
            gemm.resultMatrixOrigin = MTLOriginMake(0, r0, 0);
            [gemm encodeToCommandBuffer:cmd
                             leftMatrix:matA
                            rightMatrix:matB
                           resultMatrix:matC];
        }
    }

    void run_single_projection_locked(
        id<MTLBuffer> wbuf,
        std::uint32_t enc,
        std::size_t row_bytes,
        std::span<const float> bias,
        std::span<const float> input,
        std::size_t in,
        std::size_t out,
        std::span<float> output,
        const std::atomic_bool& cancel
    ) {
        check_cancel(cancel);
        const std::size_t rows = input.size() / in;
        id<MTLBuffer> in_buf = [device_ newBufferWithBytes:input.data()
                                                    length:input.size_bytes()
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_buf = [device_ newBufferWithLength:output.size_bytes()
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> bias_buf =
            bias.empty()
                ? dummy_buf_
                : [device_ newBufferWithBytes:bias.data()
                                       length:bias.size_bytes()
                                      options:MTLResourceStorageModeShared];
        require(in_buf != nil && out_buf != nil && bias_buf != nil, "metal_proj_alloc");

        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        require(cmd != nil, "metal_command_buffer");

        if (rows <= gguf_batch_rows) {
            id<MTLComputeCommandEncoder> cenc = [cmd computeCommandEncoder];
            [cenc setComputePipelineState:pso_gguf_matvec_];
            [cenc setBuffer:wbuf offset:0 atIndex:0];
            [cenc setBuffer:in_buf offset:0 atIndex:1];
            [cenc setBuffer:bias_buf offset:0 atIndex:2];
            [cenc setBuffer:out_buf offset:0 atIndex:3];
            [cenc setBuffer:tables_buf_ offset:0 atIndex:4];
            MatvecParams p{
                enc,
                static_cast<std::uint32_t>(rows),
                static_cast<std::uint32_t>(in),
                static_cast<std::uint32_t>(out),
                static_cast<std::uint32_t>(row_bytes),
                bias.empty() ? 0u : 1u
            };
            [cenc setBytes:&p length:sizeof(p) atIndex:5];
            const NSUInteger groups = (out + 3u) / 4u;
            [cenc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [cenc endEncoding];
        } else {
            id<MTLBuffer> tile_buf = nil;
            encode_large_gemm_locked(
                cmd, wbuf, enc, row_bytes, in_buf, 0, out_buf, 0, rows, in, out, tile_buf
            );
            if (!bias.empty()) {
                id<MTLComputeCommandEncoder> benc = [cmd computeCommandEncoder];
                [benc setComputePipelineState:pso_add_bias_];
                [benc setBuffer:out_buf offset:0 atIndex:0];
                [benc setBuffer:bias_buf offset:0 atIndex:1];
                AddBiasParams bp{
                    static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(out)
                };
                [benc setBytes:&bp length:sizeof(bp) atIndex:2];
                const std::size_t total = rows * out;
                [benc dispatchThreads:MTLSizeMake(total, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(
                                              std::min<NSUInteger>(total, 256), 1, 1
                                          )];
                [benc endEncoding];
            }
        }

        [cmd commit];
        [cmd waitUntilCompleted];
        require(cmd.status == MTLCommandBufferStatusCompleted, "metal_proj_exec_failed");
        std::memcpy(output.data(), out_buf.contents, output.size_bytes());
    }

    mutable std::mutex mutex_;
    std::shared_ptr<Resources> resources_;
    std::vector<int> devices_;
    Workload workload_;
    int device_index_ = 0;
    Bytes reserved_state_full_ = 0;
    Bytes reserved_state_hybrid_ = 0;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLComputePipelineState> pso_gguf_matvec_ = nil;
    id<MTLComputePipelineState> pso_gguf_dequant_ = nil;
    id<MTLComputePipelineState> pso_add_bias_ = nil;
    id<MTLComputePipelineState> pso_f32_to_f16_ = nil;
    id<MTLComputePipelineState> pso_attend_ = nil;
    id<MTLComputePipelineState> pso_cached_attn_ = nil;
    id<MTLComputePipelineState> pso_cached_combine_ = nil;
    id<MTLComputePipelineState> pso_inkling_attn_ = nil;
    id<MTLComputePipelineState> pso_inkling_combine_ = nil;
    id<MTLComputePipelineState> pso_delta_conv_ = nil;
    id<MTLComputePipelineState> pso_delta_l2_ = nil;
    id<MTLComputePipelineState> pso_delta_heads_ = nil;

    id<MTLBuffer> tables_buf_ = nil;
    id<MTLBuffer> dummy_buf_ = nil;

    std::unique_ptr<MetalWeightOps> weight_ops_;
    std::unique_ptr<DeviceWeights> weights_;
    std::map<std::uint64_t, MirrorEntry> mirrors_;
    std::map<std::uint64_t, RecurrentEntry> recurrent_;
    std::map<std::uint64_t, RelBiasEntry> rel_biases_;
};

}  // namespace

std::shared_ptr<DenseCompute> metal_dense_compute(
    std::shared_ptr<Resources> resources, std::vector<int> devices, Workload workload
) {
    return std::make_shared<MetalCompute>(
        std::move(resources), std::move(devices), workload
    );
}

}  // namespace kadan

#endif  // __APPLE__
