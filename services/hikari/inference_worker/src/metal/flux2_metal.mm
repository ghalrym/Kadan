#ifdef __APPLE__

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../cuda/flux2_cuda.hpp"
#include "flux2_kernels_source.hpp"
#include "metal_device.hpp"

namespace kadan::image::gpu {
namespace {

constexpr int kMaxTrackedDevices = 16;

void need(bool ok, const char* msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

std::size_t shape_numel(const std::vector<std::int64_t>& shape) {
    if (shape.empty())
        return 0;
    std::size_t n = 1;
    for (std::int64_t s : shape) {
        need(s >= 0, "flux2_negative_shape");
        n *= static_cast<std::size_t>(s);
    }
    return n;
}

struct FluxBufferBox {
    id<MTLBuffer> buffer = nil;
};

id<MTLBuffer> unwrap(const void* data) {
    need(data != nullptr, "flux2_metal_null_tensor");
    return static_cast<const FluxBufferBox*>(data)->buffer;
}

id<MTLComputePipelineState>
make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    need(fn != nil, "flux2_metal_missing_kernel");
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn
                                                                         error:&err];
    if (pso == nil) {
        const std::string msg =
            err != nil ? std::string(err.localizedDescription.UTF8String) : "unknown";
        throw std::runtime_error("flux2_metal_pso_failed: " + msg);
    }
    return pso;
}

struct MetalDeviceState {
    std::mutex mutex;
    Bytes allocated = 0;
    Bytes peak = 0;
    bool initialized = false;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLCommandBuffer> pending = nil;
    unsigned pending_ops = 0;

    id<MTLComputePipelineState> cast_bf16_to_f32 = nil;
    id<MTLComputePipelineState> cast_f32_to_bf16 = nil;
    id<MTLComputePipelineState> add_bias_f32 = nil;
    id<MTLComputePipelineState> add_bias_bf16 = nil;
    id<MTLComputePipelineState> add_f32 = nil;
    id<MTLComputePipelineState> add_bf16 = nil;
    id<MTLComputePipelineState> add_inplace_f32 = nil;
    id<MTLComputePipelineState> embed_bf16_to_f32 = nil;
    id<MTLComputePipelineState> rms_norm_f32 = nil;
    id<MTLComputePipelineState> rms_norm_bf16 = nil;
    id<MTLComputePipelineState> transpose_to_heads_f32 = nil;
    id<MTLComputePipelineState> transpose_to_heads_bf16 = nil;
    id<MTLComputePipelineState> unheads_f32 = nil;
    id<MTLComputePipelineState> unheads_bf16 = nil;
    id<MTLComputePipelineState> text_rope_f32 = nil;
    id<MTLComputePipelineState> silu_mul_f32 = nil;
    id<MTLComputePipelineState> concat_last_3_f32 = nil;
    id<MTLComputePipelineState> sdpa_qwen3_f32 = nil;
    id<MTLComputePipelineState> silu_bf16 = nil;
    id<MTLComputePipelineState> split_mod = nil;
    id<MTLComputePipelineState> split_out_mod = nil;
    id<MTLComputePipelineState> modulated_norm_bf16 = nil;
    id<MTLComputePipelineState> gated_residual_bf16 = nil;
    id<MTLComputePipelineState> rope_bf16 = nil;
    id<MTLComputePipelineState> sdpa_bf16 = nil;
    id<MTLComputePipelineState> swiglu_bf16 = nil;
    id<MTLComputePipelineState> concat_axis1_bf16 = nil;
    id<MTLComputePipelineState> slice_axis1_bf16 = nil;
    id<MTLComputePipelineState> broadcast_batch_bf16 = nil;
    id<MTLComputePipelineState> euler_step_f32 = nil;
    id<MTLComputePipelineState> mix_source_noise_f32 = nil;
    id<MTLComputePipelineState> apply_latent_mask_f32 = nil;
    id<MTLComputePipelineState> group_norm_32_f32 = nil;
    id<MTLComputePipelineState> im2col_3x3 = nil;
    id<MTLComputePipelineState> add_channel_bias_nchw = nil;
    id<MTLComputePipelineState> upsample_nearest2d = nil;
    id<MTLComputePipelineState> vae_sdpa_f32 = nil;
    id<MTLComputePipelineState> nchw_to_seq = nil;
    id<MTLComputePipelineState> seq_to_nchw = nil;
    id<MTLComputePipelineState> vae_patchify_bn_norm = nil;
    id<MTLComputePipelineState> vae_bn_denorm_unpatchify = nil;
    id<MTLComputePipelineState> vae_clamp_rgba = nil;
    id<MTLComputePipelineState> crop_2d = nil;
    id<MTLComputePipelineState> paste_2d = nil;
};

MetalDeviceState& device_state(int device) {
    need(device >= 0 && device < kMaxTrackedDevices, "flux2_device_index");
    static std::array<MetalDeviceState, kMaxTrackedDevices> states;
    return states[static_cast<std::size_t>(device)];
}

id<MTLDevice> lookup_metal_device(int device) {
    const auto infos = kadan::metal::probe_devices();
    need(
        device >= 0 && static_cast<std::size_t>(device) < infos.size(),
        "flux2_metal_device_index"
    );
    const auto target = infos[static_cast<std::size_t>(device)].registry_id;
    NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
    if (all != nil) {
        for (id<MTLDevice> dev in all) {
            if (static_cast<std::uint64_t>(dev.registryID) == target)
                return dev;
        }
    }
    id<MTLDevice> def = MTLCreateSystemDefaultDevice();
    need(def != nil, "flux2_metal_unavailable");
    return def;
}

void ensure_initialized_locked(MetalDeviceState& st, int device) {
    if (st.initialized)
        return;
    @autoreleasepool {
        st.device = lookup_metal_device(device);
        st.queue = [st.device newCommandQueue];
        need(st.queue != nil, "flux2_metal_queue");

        NSError* err = nil;
        NSString* src =
            [NSString stringWithUTF8String:kadan::metal::kFlux2KernelsSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeSafe;
        st.library = [st.device newLibraryWithSource:src options:opts error:&err];
        if (st.library == nil) {
            const std::string msg =
                err != nil ? std::string(err.localizedDescription.UTF8String) : "unknown";
            throw std::runtime_error("flux2_metal_compile_failed: " + msg);
        }

        st.cast_bf16_to_f32 = make_pso(st.device, st.library, @"flux2_cast_bf16_to_f32");
        st.cast_f32_to_bf16 = make_pso(st.device, st.library, @"flux2_cast_f32_to_bf16");
        st.add_bias_f32 = make_pso(st.device, st.library, @"flux2_add_bias_f32");
        st.add_bias_bf16 = make_pso(st.device, st.library, @"flux2_add_bias_bf16");
        st.add_f32 = make_pso(st.device, st.library, @"flux2_add_f32");
        st.add_bf16 = make_pso(st.device, st.library, @"flux2_add_bf16");
        st.add_inplace_f32 = make_pso(st.device, st.library, @"flux2_add_inplace_f32");
        st.embed_bf16_to_f32 = make_pso(st.device, st.library, @"flux2_embed_bf16_to_f32");
        st.rms_norm_f32 = make_pso(st.device, st.library, @"flux2_rms_norm_f32");
        st.rms_norm_bf16 = make_pso(st.device, st.library, @"flux2_rms_norm_bf16");
        st.transpose_to_heads_f32 =
            make_pso(st.device, st.library, @"flux2_transpose_to_heads_f32");
        st.transpose_to_heads_bf16 =
            make_pso(st.device, st.library, @"flux2_transpose_to_heads_bf16");
        st.unheads_f32 = make_pso(st.device, st.library, @"flux2_unheads_f32");
        st.unheads_bf16 = make_pso(st.device, st.library, @"flux2_unheads_bf16");
        st.text_rope_f32 = make_pso(st.device, st.library, @"flux2_text_rope_f32");
        st.silu_mul_f32 = make_pso(st.device, st.library, @"flux2_silu_mul_f32");
        st.concat_last_3_f32 = make_pso(st.device, st.library, @"flux2_concat_last_3_f32");
        st.sdpa_qwen3_f32 = make_pso(st.device, st.library, @"flux2_sdpa_qwen3_f32");
        st.silu_bf16 = make_pso(st.device, st.library, @"flux2_silu_bf16");
        st.split_mod = make_pso(st.device, st.library, @"flux2_split_mod");
        st.split_out_mod = make_pso(st.device, st.library, @"flux2_split_out_mod");
        st.modulated_norm_bf16 =
            make_pso(st.device, st.library, @"flux2_modulated_norm_bf16");
        st.gated_residual_bf16 =
            make_pso(st.device, st.library, @"flux2_gated_residual_bf16");
        st.rope_bf16 = make_pso(st.device, st.library, @"flux2_rope_bf16");
        st.sdpa_bf16 = make_pso(st.device, st.library, @"flux2_sdpa_bf16");
        st.swiglu_bf16 = make_pso(st.device, st.library, @"flux2_swiglu_bf16");
        st.concat_axis1_bf16 = make_pso(st.device, st.library, @"flux2_concat_axis1_bf16");
        st.slice_axis1_bf16 = make_pso(st.device, st.library, @"flux2_slice_axis1_bf16");
        st.broadcast_batch_bf16 =
            make_pso(st.device, st.library, @"flux2_broadcast_batch_bf16");
        st.euler_step_f32 = make_pso(st.device, st.library, @"flux2_euler_step_f32");
        st.mix_source_noise_f32 =
            make_pso(st.device, st.library, @"flux2_mix_source_noise_f32");
        st.apply_latent_mask_f32 =
            make_pso(st.device, st.library, @"flux2_apply_latent_mask_f32");
        st.group_norm_32_f32 = make_pso(st.device, st.library, @"flux2_group_norm_32_f32");
        st.im2col_3x3 = make_pso(st.device, st.library, @"flux2_im2col_3x3");
        st.add_channel_bias_nchw =
            make_pso(st.device, st.library, @"flux2_add_channel_bias_nchw");
        st.upsample_nearest2d =
            make_pso(st.device, st.library, @"flux2_upsample_nearest2d");
        st.vae_sdpa_f32 = make_pso(st.device, st.library, @"flux2_vae_sdpa_f32");
        st.nchw_to_seq = make_pso(st.device, st.library, @"flux2_nchw_to_seq");
        st.seq_to_nchw = make_pso(st.device, st.library, @"flux2_seq_to_nchw");
        st.vae_patchify_bn_norm =
            make_pso(st.device, st.library, @"flux2_vae_patchify_bn_norm");
        st.vae_bn_denorm_unpatchify =
            make_pso(st.device, st.library, @"flux2_vae_bn_denorm_unpatchify");
        st.vae_clamp_rgba = make_pso(st.device, st.library, @"flux2_vae_clamp_rgba");
        st.crop_2d = make_pso(st.device, st.library, @"flux2_crop_2d");
        st.paste_2d = make_pso(st.device, st.library, @"flux2_paste_2d");
        st.initialized = true;
    }
}

void flush_locked(MetalDeviceState& st, bool wait) {
    if (st.pending == nil)
        return;
    id<MTLCommandBuffer> cmd = st.pending;
    st.pending = nil;
    st.pending_ops = 0;
    [cmd commit];
    if (wait) {
        [cmd waitUntilCompleted];
        need(cmd.status == MTLCommandBufferStatusCompleted, "flux2_metal_exec_failed");
    }
}

id<MTLCommandBuffer> cmd_locked(MetalDeviceState& st) {
    if (st.pending == nil) {
        st.pending = [st.queue commandBuffer];
        need(st.pending != nil, "flux2_metal_cmd");
        st.pending_ops = 0;
    }
    return st.pending;
}

void maybe_flush_locked(MetalDeviceState& st) {
    if (++st.pending_ops >= 64u)
        flush_locked(st, false);
}

void* tracked_alloc(int device, Bytes bytes) {
    if (!bytes)
        return nullptr;
    auto& st = device_state(device);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, device);
    @autoreleasepool {
        id<MTLBuffer> buf =
            [st.device newBufferWithLength:static_cast<NSUInteger>(bytes)
                                   options:MTLResourceStorageModeShared];
        need(buf != nil, "flux2_metal_oom");
        st.allocated += bytes;
        st.peak = std::max(st.peak, st.allocated);
        return new FluxBufferBox{buf};
    }
}

void tracked_free(int device, void* ptr, Bytes bytes) noexcept {
    if (!ptr)
        return;
    auto* box = static_cast<FluxBufferBox*>(ptr);
    if (device >= 0 && device < kMaxTrackedDevices) {
        auto& st = device_state(device);
        std::lock_guard lock(st.mutex);
        st.allocated = st.allocated >= bytes ? st.allocated - bytes : 0;
    }
    delete box;
}

void dispatch_1d(id<MTLComputeCommandEncoder> enc, std::size_t n) {
    if (!n)
        return;
    [enc dispatchThreads:MTLSizeMake(n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n, 256), 1, 1)];
}

struct UInt2 { std::uint32_t x, y; };
struct UInt3 { std::uint32_t x, y, z; };
struct UInt4 { std::uint32_t x, y, z, w; };

struct EmbedParams { std::uint32_t vocab, dim, seq; };
struct RmsParams { std::uint32_t rows, dim, gamma_is_bf16; float eps; };
struct Qwen3SdpaParams { std::uint32_t h_q, h_kv, seq; std::int32_t active_count; };
struct ModNormParams { std::uint32_t rows, d; float eps; };
struct SliceParams { std::uint32_t outer, src_mid, start, len, inner; };
struct EulerParams { std::uint32_t n; float scalar; };
struct MaskParams { std::uint32_t points, channels; float next_sigma; };
struct GroupNormParams { std::uint32_t C, HW, apply_silu; float eps; };
struct Im2ColParams {
    std::uint32_t C_in, H, W, H_out, W_out, p_start, chunk_p;
    std::int32_t stride, pad_top, pad_left;
};
struct VaeSdpaParams { std::uint32_t points, q_offset, q_count; };
struct PatchParams { std::uint32_t h, w; float bn_eps; };
struct CropParams { std::uint32_t C, src_H, src_W, y0, y_len, x0, x_len; };
struct PasteParams {
    std::uint32_t C, dst_H, dst_W, src_H, src_W, dst_y, dst_x, src_y, src_x, h_len, w_len;
};

}  // namespace

// ---------- Device management ----------

DeviceGuard::DeviceGuard(int device) : previous_(device), active_(false) {
}

DeviceGuard::~DeviceGuard() {
    if (active_)
        previous_ = -1;
}

void init_device(int device) {
    auto& st = device_state(device);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, device);
}

DeviceStats device_stats(int device) {
    auto& st = device_state(device);
    std::lock_guard lock(st.mutex);
    return {st.allocated, st.peak};
}

void reset_peak_stats(int device) {
    auto& st = device_state(device);
    std::lock_guard lock(st.mutex);
    st.peak = st.allocated;
}

void synchronize_device(int device) {
    auto& st = device_state(device);
    std::lock_guard lock(st.mutex);
    if (!st.initialized)
        return;
    flush_locked(st, true);
    // Ensure any earlier committed-but-unwaited command buffers complete too.
    @autoreleasepool {
        id<MTLCommandBuffer> barrier = [st.queue commandBuffer];
        if (barrier != nil) {
            [barrier commit];
            [barrier waitUntilCompleted];
            need(
                barrier.status == MTLCommandBufferStatusCompleted,
                "flux2_metal_sync_failed"
            );
        }
    }
}

void clear_device_workspaces(int device) {
    synchronize_device(device);
}

void destroy_device_handles(int device) noexcept {
    if (device < 0 || device >= kMaxTrackedDevices)
        return;
    try {
        synchronize_device(device);
    } catch (...) {
    }
}

void query_device_memory(int device, Bytes& free_bytes, Bytes& total_bytes) {
    const auto infos = kadan::metal::probe_devices();
    need(
        device >= 0 && static_cast<std::size_t>(device) < infos.size(),
        "flux2_metal_query_device"
    );
    const auto& info = infos[static_cast<std::size_t>(device)];
    total_bytes = info.total_bytes;
    free_bytes = info.total_bytes > info.used_bytes ? info.total_bytes - info.used_bytes : 0;
}

// ---------- Tensor ----------

Tensor::Tensor(int device, Dtype dtype, std::vector<std::int64_t> shape)
    : device_(device), dtype_(dtype), shape_(std::move(shape)),
      numel_(shape_numel(shape_)), bytes_(Bytes(numel_) * dtype_bytes(dtype_)) {
    data_ = tracked_alloc(device_, bytes_);
}

Tensor::~Tensor() {
    reset();
}

Tensor::Tensor(Tensor&& other) noexcept
    : data_(other.data_), device_(other.device_), dtype_(other.dtype_),
      shape_(std::move(other.shape_)), numel_(other.numel_), bytes_(other.bytes_) {
    other.data_ = nullptr;
    other.device_ = -1;
    other.numel_ = 0;
    other.bytes_ = 0;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = other.data_;
        device_ = other.device_;
        dtype_ = other.dtype_;
        shape_ = std::move(other.shape_);
        numel_ = other.numel_;
        bytes_ = other.bytes_;
        other.data_ = nullptr;
        other.device_ = -1;
        other.numel_ = 0;
        other.bytes_ = 0;
    }
    return *this;
}

void Tensor::reset() noexcept {
    if (data_) {
        tracked_free(device_, data_, bytes_);
        data_ = nullptr;
        bytes_ = 0;
        numel_ = 0;
        shape_.clear();
    }
}

Tensor& Tensor::reshape_inplace(std::vector<std::int64_t> new_shape) {
    need(shape_numel(new_shape) == numel_, "flux2_reshape_numel");
    shape_ = std::move(new_shape);
    return *this;
}

Tensor Tensor::to_dtype(Dtype target_dtype) const {
    if (target_dtype == dtype_)
        return clone();
    Tensor out(device_, target_dtype, shape_);
    if (numel_ == 0)
        return out;
    auto& st = device_state(device_);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, device_);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:(dtype_ == Dtype::bf16 ? st.cast_bf16_to_f32
                                                            : st.cast_f32_to_bf16)];
        [enc setBuffer:unwrap(data_) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data_) offset:0 atIndex:1];
        const auto n = static_cast<std::uint32_t>(numel_);
        [enc setBytes:&n length:sizeof(n) atIndex:2];
        dispatch_1d(enc, numel_);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor Tensor::clone() const {
    Tensor out(device_, dtype_, shape_);
    if (bytes_ == 0)
        return out;
    auto& st = device_state(device_);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, device_);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromBuffer:unwrap(data_)
                sourceOffset:0
                    toBuffer:unwrap(out.data_)
           destinationOffset:0
                        size:static_cast<NSUInteger>(bytes_)];
        [blit endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor Tensor::to(int target_device, Dtype target_dtype) const {
    if (target_device == device_)
        return to_dtype(target_dtype);
    synchronize_device(device_);
    Tensor dst(target_device, dtype_, shape_);
    if (bytes_ > 0)
        std::memcpy(unwrap(dst.data_).contents, unwrap(data_).contents, bytes_);
    return target_dtype == dtype_ ? std::move(dst) : dst.to_dtype(target_dtype);
}

Tensor Tensor::upload_raw(
    int device,
    Dtype stored_dtype,
    Dtype target_dtype,
    std::vector<std::int64_t> shape,
    const void* host_bytes,
    Bytes host_nbytes
) {
    const std::size_t n = shape_numel(shape);
    need(Bytes(n) * dtype_bytes(stored_dtype) == host_nbytes, "flux2_upload_bytes");
    Tensor raw(device, stored_dtype, shape);
    if (host_nbytes > 0)
        std::memcpy(unwrap(raw.data_).contents, host_bytes, host_nbytes);
    if (stored_dtype == target_dtype)
        return raw;
    return raw.to_dtype(target_dtype);
}

Tensor Tensor::from_cpu_float(
    int device,
    std::vector<std::int64_t> shape,
    std::span<const float> values,
    Dtype target_dtype
) {
    return upload_raw(
        device,
        Dtype::fp32,
        target_dtype,
        std::move(shape),
        values.data(),
        Bytes(values.size()) * sizeof(float)
    );
}

Tensor Tensor::from_cpu_int64(
    int device, std::vector<std::int64_t> shape, std::span<const std::int64_t> values
) {
    const std::size_t n = shape_numel(shape);
    need(values.size() == n, "flux2_int64_size");
    Tensor out(device, Dtype::fp32, {static_cast<std::int64_t>(n * 2)});
    if (n > 0)
        std::memcpy(unwrap(out.data_).contents, values.data(), n * sizeof(std::int64_t));
    return out;
}

std::vector<float> Tensor::to_cpu_float() const {
    if (dtype_ != Dtype::fp32)
        return to_dtype(Dtype::fp32).to_cpu_float();
    synchronize_device(device_);
    std::vector<float> out(numel_);
    if (bytes_ > 0)
        std::memcpy(out.data(), unwrap(data_).contents, bytes_);
    return out;
}

HostFloatTensor cpu_float(const Tensor& x) {
    HostFloatTensor result{x.shape(), x.to_cpu_float()};
    for (float v : result.data)
        need(std::isfinite(v), "image_aten_nonfinite");
    return result;
}

// ---------- Linear (MPSMatrixMultiplication, FP32 compute) ----------

Tensor linear(const Tensor& x, const Tensor& weight, const Tensor* bias) {
    need(weight.dim() == 2 && x.dim() >= 2, "flux2_linear_rank");
    const std::int64_t N = weight.size(0);
    const std::int64_t K = weight.size(1);
    need(x.size(-1) == K, "flux2_linear_k");
    const std::size_t M = x.numel() / static_cast<std::size_t>(K);
    std::vector<std::int64_t> out_shape = x.shape();
    out_shape.back() = N;

    const int dev = x.device();
    const Dtype dtype = x.dtype();

    // MPSMatrixMultiplication supports FP32 natively on all Apple Silicon GPUs;
    // BF16 tensors cast cleanly into temporary FP32 buffers for exact FP32 accumulation.
    Tensor x_f32_tmp;
    const Tensor* x_f32 = &x;
    if (x.dtype() != Dtype::fp32) {
        x_f32_tmp = x.to_dtype(Dtype::fp32);
        x_f32 = &x_f32_tmp;
    }
    Tensor w_f32_tmp;
    const Tensor* w_f32 = &weight;
    if (weight.dtype() != Dtype::fp32) {
        w_f32_tmp = weight.to_dtype(Dtype::fp32);
        w_f32 = &w_f32_tmp;
    }

    Tensor out_f32(dev, Dtype::fp32, out_shape);
    {
        auto& st = device_state(dev);
        std::lock_guard lock(st.mutex);
        ensure_initialized_locked(st, dev);
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = cmd_locked(st);
            MPSMatrixDescriptor* descA = [MPSMatrixDescriptor
                matrixDescriptorWithRows:M
                                 columns:static_cast<NSUInteger>(K)
                                rowBytes:static_cast<NSUInteger>(K) * sizeof(float)
                                dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* descB = [MPSMatrixDescriptor
                matrixDescriptorWithRows:static_cast<NSUInteger>(N)
                                 columns:static_cast<NSUInteger>(K)
                                rowBytes:static_cast<NSUInteger>(K) * sizeof(float)
                                dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* descC = [MPSMatrixDescriptor
                matrixDescriptorWithRows:M
                                 columns:static_cast<NSUInteger>(N)
                                rowBytes:static_cast<NSUInteger>(N) * sizeof(float)
                                dataType:MPSDataTypeFloat32];
            MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:unwrap(x_f32->data())
                                                         offset:0
                                                     descriptor:descA];
            MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:unwrap(w_f32->data())
                                                         offset:0
                                                     descriptor:descB];
            MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:unwrap(out_f32.data())
                                                         offset:0
                                                     descriptor:descC];
            MPSMatrixMultiplication* gemm = [[MPSMatrixMultiplication alloc]
                initWithDevice:st.device
                 transposeLeft:NO
                transposeRight:YES
                    resultRows:M
                 resultColumns:static_cast<NSUInteger>(N)
               interiorColumns:static_cast<NSUInteger>(K)
                         alpha:1.0
                          beta:0.0];
            [gemm encodeToCommandBuffer:cmd
                             leftMatrix:matA
                            rightMatrix:matB
                           resultMatrix:matC];
            maybe_flush_locked(st);
        }
    }

    Tensor out = dtype == Dtype::fp32 ? std::move(out_f32) : out_f32.to_dtype(dtype);
    if (bias && bias->defined()) {
        Tensor b_cast;
        const Tensor* b_ptr = bias;
        if (bias->dtype() != dtype) {
            b_cast = bias->to_dtype(dtype);
            b_ptr = &b_cast;
        }
        auto& st = device_state(dev);
        std::lock_guard lock(st.mutex);
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = cmd_locked(st);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:(dtype == Dtype::fp32 ? st.add_bias_f32
                                                               : st.add_bias_bf16)];
            [enc setBuffer:unwrap(out.data()) offset:0 atIndex:0];
            [enc setBuffer:unwrap(b_ptr->data()) offset:0 atIndex:1];
            UInt2 mn{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(N)};
            [enc setBytes:&mn length:sizeof(mn) atIndex:2];
            dispatch_1d(enc, M * static_cast<std::size_t>(N));
            [enc endEncoding];
            maybe_flush_locked(st);
        }
    }
    return out;
}

// ---------- Qwen3 text encoder ops ----------

Tensor embedding_bf16_to_fp32(const Tensor& weight, const Tensor& indices_i64) {
    need(weight.dim() == 2 && weight.dtype() == Dtype::bf16, "flux2_embed_weight");
    const std::int64_t vocab = weight.size(0);
    const std::int64_t dim = weight.size(1);
    const std::int64_t seq =
        static_cast<std::int64_t>(indices_i64.nbytes() / sizeof(std::int64_t));
    const int dev = weight.device();
    Tensor out(dev, Dtype::fp32, {seq, dim});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.embed_bf16_to_f32];
        [enc setBuffer:unwrap(weight.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(indices_i64.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:2];
        EmbedParams p{
            static_cast<std::uint32_t>(vocab),
            static_cast<std::uint32_t>(dim),
            static_cast<std::uint32_t>(seq)
        };
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor rms_norm(const Tensor& x, const Tensor& gamma, float eps) {
    const std::size_t dim = static_cast<std::size_t>(x.size(-1));
    const std::size_t rows = x.numel() / dim;
    const int dev = x.device();
    Tensor out(dev, x.dtype(), x.shape());
    Tensor g_bf16;
    const Tensor* gp = &gamma;
    if (x.dtype() == Dtype::bf16 && gamma.dtype() != Dtype::bf16) {
        g_bf16 = gamma.to_dtype(Dtype::bf16);
        gp = &g_bf16;
    }
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:(x.dtype() == Dtype::fp32 ? st.rms_norm_f32
                                                               : st.rms_norm_bf16)];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(gp->data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:2];
        RmsParams p{
            static_cast<std::uint32_t>(rows),
            static_cast<std::uint32_t>(dim),
            gp->dtype() == Dtype::bf16 ? 1u : 0u,
            eps
        };
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor transpose_to_heads(const Tensor& x, std::int64_t heads, std::int64_t head_dim) {
    const std::int64_t B = x.dim() == 3 ? x.size(0) : 1;
    const std::int64_t S = x.size(-2);
    need(x.size(-1) == heads * head_dim, "flux2_heads_dim");
    const int dev = x.device();
    Tensor out(dev, x.dtype(), {B, heads, S, head_dim});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:(x.dtype() == Dtype::fp32
                                          ? st.transpose_to_heads_f32
                                          : st.transpose_to_heads_bf16)];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        UInt4 bshd{
            static_cast<std::uint32_t>(B),
            static_cast<std::uint32_t>(S),
            static_cast<std::uint32_t>(heads),
            static_cast<std::uint32_t>(head_dim)
        };
        [enc setBytes:&bshd length:sizeof(bshd) atIndex:2];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor unheads(const Tensor& x) {
    need(x.dim() == 4, "flux2_unheads_rank");
    const int dev = x.device();
    Tensor out(dev, x.dtype(), {x.size(0), x.size(2), x.size(1) * x.size(3)});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:(x.dtype() == Dtype::fp32 ? st.unheads_f32
                                                               : st.unheads_bf16)];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        UInt4 bhsd{
            static_cast<std::uint32_t>(x.size(0)),
            static_cast<std::uint32_t>(x.size(1)),
            static_cast<std::uint32_t>(x.size(2)),
            static_cast<std::uint32_t>(x.size(3))
        };
        [enc setBytes:&bhsd length:sizeof(bhsd) atIndex:2];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor
text_rope_fp32(const Tensor& x, const Tensor& cos_table, const Tensor& sin_table) {
    need(x.dim() == 4 && x.size(0) == 1 && x.size(3) == 128, "flux2_text_rope_shape");
    const std::size_t H = static_cast<std::size_t>(x.size(1));
    const std::size_t S = static_cast<std::size_t>(x.size(2));
    const int dev = x.device();
    Tensor out(dev, Dtype::fp32, x.shape());
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.text_rope_f32];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(cos_table.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(sin_table.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:3];
        UInt2 hs{static_cast<std::uint32_t>(H), static_cast<std::uint32_t>(S)};
        [enc setBytes:&hs length:sizeof(hs) atIndex:4];
        dispatch_1d(enc, H * S * 64);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor sdpa_qwen3_fp32(
    const Tensor& q, const Tensor& k, const Tensor& v, std::int64_t active_count
) {
    need(q.dim() == 4 && q.size(0) == 1 && q.size(3) == 128, "flux2_qwen_sdpa_shape");
    const std::size_t H_q = static_cast<std::size_t>(q.size(1));
    const std::size_t H_kv = static_cast<std::size_t>(k.size(1));
    const std::size_t S = static_cast<std::size_t>(q.size(2));
    const int dev = q.device();
    Tensor out(dev, Dtype::fp32, q.shape());
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.sdpa_qwen3_f32];
        [enc setBuffer:unwrap(q.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(k.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(v.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:3];
        Qwen3SdpaParams p{
            static_cast<std::uint32_t>(H_q),
            static_cast<std::uint32_t>(H_kv),
            static_cast<std::uint32_t>(S),
            static_cast<std::int32_t>(active_count)
        };
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((S + 3u) / 4u, H_q, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor silu_mul_fp32(const Tensor& gate, const Tensor& up) {
    need(gate.numel() == up.numel(), "flux2_silu_mul_shape");
    const int dev = gate.device();
    Tensor out(dev, Dtype::fp32, gate.shape());
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.silu_mul_f32];
        [enc setBuffer:unwrap(gate.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(up.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:2];
        const auto n = static_cast<std::uint32_t>(gate.numel());
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        dispatch_1d(enc, gate.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor add_tensors(const Tensor& a, const Tensor& b) {
    need(a.numel() == b.numel() && a.dtype() == b.dtype(), "flux2_add_shape");
    const int dev = a.device();
    Tensor out(dev, a.dtype(), a.shape());
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:(a.dtype() == Dtype::fp32 ? st.add_f32
                                                               : st.add_bf16)];
        [enc setBuffer:unwrap(a.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(b.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:2];
        const auto n = static_cast<std::uint32_t>(a.numel());
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        dispatch_1d(enc, a.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

void add_inplace_fp32(Tensor& dst, const Tensor& src) {
    need(
        dst.numel() == src.numel() && dst.dtype() == Dtype::fp32
            && src.dtype() == Dtype::fp32,
        "flux2_add_inplace_shape"
    );
    auto& st = device_state(dst.device());
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dst.device());
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.add_inplace_f32];
        [enc setBuffer:unwrap(dst.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(src.data()) offset:0 atIndex:1];
        const auto n = static_cast<std::uint32_t>(dst.numel());
        [enc setBytes:&n length:sizeof(n) atIndex:2];
        dispatch_1d(enc, dst.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
}

Tensor concat_last_3_fp32(const Tensor& a, const Tensor& b, const Tensor& c) {
    need(
        a.dim() == 2 && b.shape() == a.shape() && c.shape() == a.shape(),
        "flux2_concat3_shape"
    );
    const std::size_t rows = static_cast<std::size_t>(a.size(0));
    const std::size_t d = static_cast<std::size_t>(a.size(1));
    const int dev = a.device();
    Tensor out(
        dev,
        Dtype::fp32,
        {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(3 * d)}
    );
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.concat_last_3_f32];
        [enc setBuffer:unwrap(a.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(b.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(c.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:3];
        UInt2 rd{static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(d)};
        [enc setBytes:&rd length:sizeof(rd) atIndex:4];
        dispatch_1d(enc, rows * 3 * d);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

// ---------- FLUX.2 Denoiser ops ----------

Tensor flux2_timestep_proj_bf16(int device, float sigma) {
    std::vector<float> proj(256);
    const double t = double(sigma) * 1000.0;
    const double scale = -std::log(10000.0) / 128.0;
    for (int i = 0; i < 128; ++i) {
        const double angle = t * std::exp(double(i) * scale);
        proj[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(angle));
        proj[static_cast<std::size_t>(128 + i)] = static_cast<float>(std::sin(angle));
    }
    return Tensor::from_cpu_float(device, {1, 256}, proj, Dtype::bf16);
}

Tensor silu_bf16(const Tensor& x) {
    const int dev = x.device();
    Tensor out(dev, Dtype::bf16, x.shape());
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.silu_bf16];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        const auto n = static_cast<std::uint32_t>(x.numel());
        [enc setBytes:&n length:sizeof(n) atIndex:2];
        dispatch_1d(enc, x.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

DoubleModulation split_double_modulation(const Tensor& projected_bf16) {
    need(projected_bf16.numel() % 6 == 0, "flux2_double_mod_shape");
    const std::size_t d = projected_bf16.numel() / 6;
    const int dev = projected_bf16.device();
    DoubleModulation res{
        {Tensor(dev, Dtype::fp32, {static_cast<std::int64_t>(d)}),
         Tensor(dev, Dtype::fp32, {static_cast<std::int64_t>(d)}),
         Tensor(dev, Dtype::bf16, {static_cast<std::int64_t>(d)})},
        {Tensor(dev, Dtype::fp32, {static_cast<std::int64_t>(d)}),
         Tensor(dev, Dtype::fp32, {static_cast<std::int64_t>(d)}),
         Tensor(dev, Dtype::bf16, {static_cast<std::int64_t>(d)})}
    };
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.split_mod];
        [enc setBuffer:unwrap(projected_bf16.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(res.attention.shift.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(res.attention.scale.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(res.attention.gate.data()) offset:0 atIndex:3];
        UInt2 doff0{static_cast<std::uint32_t>(d), 0u};
        [enc setBytes:&doff0 length:sizeof(doff0) atIndex:4];
        dispatch_1d(enc, d);

        [enc setBuffer:unwrap(res.mlp.shift.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(res.mlp.scale.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(res.mlp.gate.data()) offset:0 atIndex:3];
        UInt2 doff1{static_cast<std::uint32_t>(d), static_cast<std::uint32_t>(3 * d)};
        [enc setBytes:&doff1 length:sizeof(doff1) atIndex:4];
        dispatch_1d(enc, d);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return res;
}

ModulationTriple split_single_modulation(const Tensor& projected_bf16) {
    need(projected_bf16.numel() % 3 == 0, "flux2_single_mod_shape");
    const std::size_t d = projected_bf16.numel() / 3;
    const int dev = projected_bf16.device();
    ModulationTriple res{
        Tensor(dev, Dtype::fp32, {static_cast<std::int64_t>(d)}),
        Tensor(dev, Dtype::fp32, {static_cast<std::int64_t>(d)}),
        Tensor(dev, Dtype::bf16, {static_cast<std::int64_t>(d)})
    };
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.split_mod];
        [enc setBuffer:unwrap(projected_bf16.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(res.shift.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(res.scale.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(res.gate.data()) offset:0 atIndex:3];
        UInt2 doff{static_cast<std::uint32_t>(d), 0u};
        [enc setBytes:&doff length:sizeof(doff) atIndex:4];
        dispatch_1d(enc, d);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return res;
}

std::pair<Tensor, Tensor> split_out_modulation(const Tensor& projected_bf16) {
    need(projected_bf16.numel() % 2 == 0, "flux2_out_mod_shape");
    const std::size_t d = projected_bf16.numel() / 2;
    const int dev = projected_bf16.device();
    Tensor scale(dev, Dtype::fp32, {static_cast<std::int64_t>(d)});
    Tensor shift(dev, Dtype::fp32, {static_cast<std::int64_t>(d)});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.split_out_mod];
        [enc setBuffer:unwrap(projected_bf16.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(scale.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(shift.data()) offset:0 atIndex:2];
        const auto du = static_cast<std::uint32_t>(d);
        [enc setBytes:&du length:sizeof(du) atIndex:3];
        dispatch_1d(enc, d);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return {std::move(scale), std::move(shift)};
}

Tensor flux2_modulated_norm_bf16(
    const Tensor& x_bf16, const Tensor& shift_fp32, const Tensor& scale_fp32, float eps
) {
    const std::size_t d = static_cast<std::size_t>(x_bf16.size(-1));
    const std::size_t rows = x_bf16.numel() / d;
    const int dev = x_bf16.device();
    Tensor out(dev, Dtype::bf16, x_bf16.shape());
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.modulated_norm_bf16];
        [enc setBuffer:unwrap(x_bf16.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(shift_fp32.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(scale_fp32.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:3];
        ModNormParams p{
            static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(d), eps
        };
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

void flux2_gated_residual_bf16(
    Tensor& x_bf16, const Tensor& delta_bf16, const Tensor& gate_bf16
) {
    const std::size_t d = static_cast<std::size_t>(x_bf16.size(-1));
    const std::size_t rows = x_bf16.numel() / d;
    auto& st = device_state(x_bf16.device());
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, x_bf16.device());
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.gated_residual_bf16];
        [enc setBuffer:unwrap(x_bf16.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(delta_bf16.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(gate_bf16.data()) offset:0 atIndex:2];
        UInt2 rd{static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(d)};
        [enc setBytes:&rd length:sizeof(rd) atIndex:3];
        dispatch_1d(enc, rows * d);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
}

Tensor
flux2_rope_bf16(const Tensor& x_bf16, const Tensor& cos_fp32, const Tensor& sin_fp32) {
    need(x_bf16.dim() == 4 && x_bf16.size(3) == 128, "flux2_rope_shape");
    const std::size_t BH =
        static_cast<std::size_t>(x_bf16.size(0)) * static_cast<std::size_t>(x_bf16.size(1));
    const std::size_t S = static_cast<std::size_t>(x_bf16.size(2));
    const int dev = x_bf16.device();
    Tensor out(dev, Dtype::bf16, x_bf16.shape());
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.rope_bf16];
        [enc setBuffer:unwrap(x_bf16.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(cos_fp32.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(sin_fp32.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:3];
        UInt2 bhs{static_cast<std::uint32_t>(BH), static_cast<std::uint32_t>(S)};
        [enc setBytes:&bhs length:sizeof(bhs) atIndex:4];
        dispatch_1d(enc, BH * S * 64);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor sdpa_flux2_bf16(const Tensor& q, const Tensor& k, const Tensor& v) {
    need(q.dim() == 4 && q.size(3) == 128, "flux2_sdpa_shape");
    const std::size_t BH =
        static_cast<std::size_t>(q.size(0)) * static_cast<std::size_t>(q.size(1));
    const std::size_t S = static_cast<std::size_t>(q.size(2));
    const int dev = q.device();
    Tensor out(dev, Dtype::bf16, q.shape());
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.sdpa_bf16];
        [enc setBuffer:unwrap(q.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(k.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(v.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:3];
        UInt2 bhs{static_cast<std::uint32_t>(BH), static_cast<std::uint32_t>(S)};
        [enc setBytes:&bhs length:sizeof(bhs) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((S + 3u) / 4u, BH, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor flux2_swiglu_bf16(const Tensor& x_bf16) {
    need(x_bf16.size(-1) % 2 == 0, "flux2_swiglu_dim");
    const std::size_t half = static_cast<std::size_t>(x_bf16.size(-1) / 2);
    const std::size_t rows = x_bf16.numel() / (2 * half);
    auto out_shape = x_bf16.shape();
    out_shape.back() = static_cast<std::int64_t>(half);
    const int dev = x_bf16.device();
    Tensor out(dev, Dtype::bf16, std::move(out_shape));
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.swiglu_bf16];
        [enc setBuffer:unwrap(x_bf16.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        UInt2 rh{static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(half)};
        [enc setBytes:&rh length:sizeof(rh) atIndex:2];
        dispatch_1d(enc, rows * half);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor concat_axis1_bf16(const Tensor& a, const Tensor& b) {
    need(
        a.dim() == 3 && b.dim() == 3 && a.size(0) == b.size(0)
            && a.size(2) == b.size(2),
        "flux2_cat1_shape"
    );
    const int dev = a.device();
    Tensor out(dev, Dtype::bf16, {a.size(0), a.size(1) + b.size(1), a.size(2)});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.concat_axis1_bf16];
        [enc setBuffer:unwrap(a.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(b.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:2];
        UInt4 dims{
            static_cast<std::uint32_t>(a.size(0)),
            static_cast<std::uint32_t>(a.size(1)),
            static_cast<std::uint32_t>(b.size(1)),
            static_cast<std::uint32_t>(a.size(2))
        };
        [enc setBytes:&dims length:sizeof(dims) atIndex:3];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor concat_axis2_bf16(const Tensor& a, const Tensor& b) {
    need(
        a.dim() == 4 && b.dim() == 4 && a.size(0) == b.size(0) && a.size(1) == b.size(1)
            && a.size(3) == b.size(3),
        "flux2_cat2_shape"
    );
    const int dev = a.device();
    Tensor out(
        dev, Dtype::bf16, {a.size(0), a.size(1), a.size(2) + b.size(2), a.size(3)}
    );
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.concat_axis1_bf16];
        [enc setBuffer:unwrap(a.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(b.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:2];
        UInt4 dims{
            static_cast<std::uint32_t>(a.size(0) * a.size(1)),
            static_cast<std::uint32_t>(a.size(2)),
            static_cast<std::uint32_t>(b.size(2)),
            static_cast<std::uint32_t>(a.size(3))
        };
        [enc setBytes:&dims length:sizeof(dims) atIndex:3];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor slice_axis1_bf16(const Tensor& x, std::int64_t start, std::int64_t len) {
    need(
        x.dim() == 3 && start >= 0 && len >= 0 && start + len <= x.size(1),
        "flux2_slice1_shape"
    );
    const int dev = x.device();
    Tensor out(dev, Dtype::bf16, {x.size(0), len, x.size(2)});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.slice_axis1_bf16];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        SliceParams p{
            static_cast<std::uint32_t>(x.size(0)),
            static_cast<std::uint32_t>(x.size(1)),
            static_cast<std::uint32_t>(start),
            static_cast<std::uint32_t>(len),
            static_cast<std::uint32_t>(x.size(2))
        };
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor slice_last_bf16(const Tensor& x, std::int64_t start, std::int64_t len) {
    need(
        x.dim() >= 2 && start >= 0 && len >= 0 && start + len <= x.size(-1),
        "flux2_slicelast_shape"
    );
    const std::size_t outer = x.numel() / static_cast<std::size_t>(x.size(-1));
    auto out_shape = x.shape();
    out_shape.back() = len;
    const int dev = x.device();
    Tensor out(dev, Dtype::bf16, std::move(out_shape));
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.slice_axis1_bf16];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        SliceParams p{
            static_cast<std::uint32_t>(outer),
            static_cast<std::uint32_t>(x.size(-1)),
            static_cast<std::uint32_t>(start),
            static_cast<std::uint32_t>(len),
            1u
        };
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor concat_last_bf16(const Tensor& a, const Tensor& b) {
    need(
        a.dim() == 3 && b.dim() == 3 && a.size(0) == b.size(0)
            && a.size(1) == b.size(1),
        "flux2_catlast_shape"
    );
    const int dev = a.device();
    Tensor out(dev, Dtype::bf16, {a.size(0), a.size(1), a.size(2) + b.size(2)});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.concat_axis1_bf16];
        [enc setBuffer:unwrap(a.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(b.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:2];
        UInt4 dims{
            static_cast<std::uint32_t>(a.size(0) * a.size(1)),
            static_cast<std::uint32_t>(a.size(2)),
            static_cast<std::uint32_t>(b.size(2)),
            1u
        };
        [enc setBytes:&dims length:sizeof(dims) atIndex:3];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor stack_batch_bf16(const std::vector<Tensor>& items) {
    need(!items.empty() && items.front().dim() == 2, "flux2_stack_shape");
    const int dev = items.front().device();
    const Bytes item_bytes = items.front().nbytes();
    Tensor out(
        dev,
        Dtype::bf16,
        {static_cast<std::int64_t>(items.size()),
         items.front().size(0),
         items.front().size(1)}
    );
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        for (std::size_t i = 0; i < items.size(); ++i) {
            need(items[i].nbytes() == item_bytes, "flux2_stack_mismatch");
            [blit copyFromBuffer:unwrap(items[i].data())
                    sourceOffset:0
                        toBuffer:unwrap(out.data())
               destinationOffset:static_cast<NSUInteger>(i * item_bytes)
                            size:static_cast<NSUInteger>(item_bytes)];
        }
        [blit endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor broadcast_batch_bf16(const Tensor& single_2d, std::int64_t batch) {
    need(single_2d.dim() == 2 && batch >= 1, "flux2_broadcast_shape");
    const int dev = single_2d.device();
    Tensor out(dev, Dtype::bf16, {batch, single_2d.size(0), single_2d.size(1)});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.broadcast_batch_bf16];
        [enc setBuffer:unwrap(single_2d.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        UInt2 be{
            static_cast<std::uint32_t>(batch),
            static_cast<std::uint32_t>(single_2d.numel())
        };
        [enc setBytes:&be length:sizeof(be) atIndex:2];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

// ---------- Euler & edit mask ----------

void euler_step_fp32(Tensor& latent, const Tensor& velocity, float dt) {
    need(latent.numel() == velocity.numel(), "flux2_euler_shape");
    auto& st = device_state(latent.device());
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, latent.device());
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.euler_step_f32];
        [enc setBuffer:unwrap(latent.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(velocity.data()) offset:0 atIndex:1];
        EulerParams p{static_cast<std::uint32_t>(latent.numel()), dt};
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch_1d(enc, latent.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
}

void mix_source_noise_fp32(
    Tensor& latent, const Tensor& source, const Tensor& noise, float sigma
) {
    need(
        latent.numel() == source.numel() && latent.numel() == noise.numel(),
        "flux2_mix_shape"
    );
    auto& st = device_state(latent.device());
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, latent.device());
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.mix_source_noise_f32];
        [enc setBuffer:unwrap(latent.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(source.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(noise.data()) offset:0 atIndex:2];
        EulerParams p{static_cast<std::uint32_t>(latent.numel()), sigma};
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        dispatch_1d(enc, latent.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
}

void apply_latent_mask_fp32(
    Tensor& latent,
    const Tensor& source,
    const Tensor& noise,
    const Tensor& mask,
    float next_sigma
) {
    need(latent.dim() == 3 && latent.size(0) == 1, "flux2_mask_shape");
    const std::size_t points = static_cast<std::size_t>(latent.size(1));
    const std::size_t channels = static_cast<std::size_t>(latent.size(2));
    auto& st = device_state(latent.device());
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, latent.device());
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.apply_latent_mask_f32];
        [enc setBuffer:unwrap(latent.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(source.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(noise.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(mask.data()) offset:0 atIndex:3];
        MaskParams p{
            static_cast<std::uint32_t>(points),
            static_cast<std::uint32_t>(channels),
            next_sigma
        };
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        dispatch_1d(enc, points * channels);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
}

// ---------- VAE ops (FP32) ----------

Tensor group_norm_32_fp32(
    const Tensor& x,
    const Tensor& weight,
    const Tensor& bias,
    bool apply_silu,
    float eps
) {
    need(x.dim() == 4 && x.size(0) == 1 && x.size(1) % 32 == 0, "flux2_gn_shape");
    const std::size_t C = static_cast<std::size_t>(x.size(1));
    const std::size_t HW =
        static_cast<std::size_t>(x.size(2)) * static_cast<std::size_t>(x.size(3));
    const int dev = x.device();
    Tensor out(dev, Dtype::fp32, x.shape());
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.group_norm_32_f32];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(weight.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(bias.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:3];
        GroupNormParams p{
            static_cast<std::uint32_t>(C),
            static_cast<std::uint32_t>(HW),
            apply_silu ? 1u : 0u,
            eps
        };
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor conv2d_fp32(
    const Tensor& x, const Tensor& weight, const Tensor& bias, bool downsample
) {
    need(x.dim() == 4 && x.size(0) == 1 && weight.dim() == 4, "flux2_conv_rank");
    const std::size_t C_in = static_cast<std::size_t>(x.size(1));
    const std::size_t H = static_cast<std::size_t>(x.size(2));
    const std::size_t W = static_cast<std::size_t>(x.size(3));
    const std::size_t C_out = static_cast<std::size_t>(weight.size(0));
    const std::size_t kH = static_cast<std::size_t>(weight.size(2));
    const std::size_t kW = static_cast<std::size_t>(weight.size(3));
    need(static_cast<std::size_t>(weight.size(1)) == C_in, "flux2_conv_cin");

    const int dev = x.device();

    if (kH == 1 && kW == 1 && !downsample) {
        const std::size_t HW = H * W;
        Tensor out(
            dev,
            Dtype::fp32,
            {1,
             static_cast<std::int64_t>(C_out),
             static_cast<std::int64_t>(H),
             static_cast<std::int64_t>(W)}
        );
        auto& st = device_state(dev);
        std::lock_guard lock(st.mutex);
        ensure_initialized_locked(st, dev);
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = cmd_locked(st);
            // out[C_out, HW] = weight[C_out, C_in] @ x[C_in, HW]
            MPSMatrixDescriptor* descW = [MPSMatrixDescriptor
                matrixDescriptorWithRows:C_out
                                 columns:C_in
                                rowBytes:C_in * sizeof(float)
                                dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* descX = [MPSMatrixDescriptor
                matrixDescriptorWithRows:C_in
                                 columns:HW
                                rowBytes:HW * sizeof(float)
                                dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* descY = [MPSMatrixDescriptor
                matrixDescriptorWithRows:C_out
                                 columns:HW
                                rowBytes:HW * sizeof(float)
                                dataType:MPSDataTypeFloat32];
            MPSMatrix* matW = [[MPSMatrix alloc] initWithBuffer:unwrap(weight.data())
                                                         offset:0
                                                     descriptor:descW];
            MPSMatrix* matX = [[MPSMatrix alloc] initWithBuffer:unwrap(x.data())
                                                         offset:0
                                                     descriptor:descX];
            MPSMatrix* matY = [[MPSMatrix alloc] initWithBuffer:unwrap(out.data())
                                                         offset:0
                                                     descriptor:descY];
            MPSMatrixMultiplication* gemm = [[MPSMatrixMultiplication alloc]
                initWithDevice:st.device
                 transposeLeft:NO
                transposeRight:NO
                    resultRows:C_out
                 resultColumns:HW
               interiorColumns:C_in
                         alpha:1.0
                          beta:0.0];
            [gemm encodeToCommandBuffer:cmd
                             leftMatrix:matW
                            rightMatrix:matX
                           resultMatrix:matY];

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:st.add_channel_bias_nchw];
            [enc setBuffer:unwrap(out.data()) offset:0 atIndex:0];
            [enc setBuffer:unwrap(bias.data()) offset:0 atIndex:1];
            UInt2 chw{static_cast<std::uint32_t>(C_out), static_cast<std::uint32_t>(HW)};
            [enc setBytes:&chw length:sizeof(chw) atIndex:2];
            dispatch_1d(enc, C_out * HW);
            [enc endEncoding];
            maybe_flush_locked(st);
        }
        return out;
    }

    need(kH == 3 && kW == 3, "flux2_conv_kernel_size");
    const std::size_t H_out = downsample ? H / 2 : H;
    const std::size_t W_out = downsample ? W / 2 : W;
    const std::size_t HW_out = H_out * W_out;
    const std::size_t K = C_in * 9;
    const int stride = downsample ? 2 : 1;
    const int pad_top = downsample ? 0 : 1;
    const int pad_left = downsample ? 0 : 1;

    Tensor out(
        dev,
        Dtype::fp32,
        {1,
         static_cast<std::int64_t>(C_out),
         static_cast<std::int64_t>(H_out),
         static_cast<std::int64_t>(W_out)}
    );

    constexpr Bytes kMaxColBytes = 128ULL * 1024 * 1024;
    const std::size_t max_chunk_p =
        std::max<std::size_t>(1, static_cast<std::size_t>(kMaxColBytes / (K * sizeof(float))));
    const std::size_t col_p = std::min(HW_out, max_chunk_p);
    Tensor col(
        dev, Dtype::fp32, {static_cast<std::int64_t>(K), static_cast<std::int64_t>(col_p)}
    );

    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        MPSMatrixDescriptor* descW = [MPSMatrixDescriptor
            matrixDescriptorWithRows:C_out
                             columns:K
                            rowBytes:K * sizeof(float)
                            dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* descY = [MPSMatrixDescriptor
            matrixDescriptorWithRows:C_out
                             columns:HW_out
                            rowBytes:HW_out * sizeof(float)
                            dataType:MPSDataTypeFloat32];
        MPSMatrix* matW = [[MPSMatrix alloc] initWithBuffer:unwrap(weight.data())
                                                     offset:0
                                                 descriptor:descW];
        MPSMatrix* matY = [[MPSMatrix alloc] initWithBuffer:unwrap(out.data())
                                                     offset:0
                                                 descriptor:descY];

        for (std::size_t p_start = 0; p_start < HW_out; p_start += col_p) {
            const std::size_t chunk_p = std::min(col_p, HW_out - p_start);
            id<MTLCommandBuffer> cmd = cmd_locked(st);
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:st.im2col_3x3];
                [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
                [enc setBuffer:unwrap(col.data()) offset:0 atIndex:1];
                Im2ColParams ip{
                    static_cast<std::uint32_t>(C_in),
                    static_cast<std::uint32_t>(H),
                    static_cast<std::uint32_t>(W),
                    static_cast<std::uint32_t>(H_out),
                    static_cast<std::uint32_t>(W_out),
                    static_cast<std::uint32_t>(p_start),
                    static_cast<std::uint32_t>(chunk_p),
                    stride,
                    pad_top,
                    pad_left
                };
                [enc setBytes:&ip length:sizeof(ip) atIndex:2];
                dispatch_1d(enc, K * chunk_p);
                [enc endEncoding];
            }
            MPSMatrixDescriptor* descCol = [MPSMatrixDescriptor
                matrixDescriptorWithRows:K
                                 columns:chunk_p
                                rowBytes:chunk_p * sizeof(float)
                                dataType:MPSDataTypeFloat32];
            MPSMatrix* matCol = [[MPSMatrix alloc] initWithBuffer:unwrap(col.data())
                                                           offset:0
                                                       descriptor:descCol];
            MPSMatrixMultiplication* gemm = [[MPSMatrixMultiplication alloc]
                initWithDevice:st.device
                 transposeLeft:NO
                transposeRight:NO
                    resultRows:C_out
                 resultColumns:chunk_p
               interiorColumns:K
                         alpha:1.0
                          beta:0.0];
            gemm.resultMatrixOrigin = MTLOriginMake(0, p_start, 0);
            [gemm encodeToCommandBuffer:cmd
                             leftMatrix:matW
                            rightMatrix:matCol
                           resultMatrix:matY];
            // Flush per chunk when reusing `col` across chunks so im2col doesn't overwrite in-flight GEMM.
            if (p_start + col_p < HW_out)
                flush_locked(st, false);
        }

        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.add_channel_bias_nchw];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(bias.data()) offset:0 atIndex:1];
        UInt2 chw{
            static_cast<std::uint32_t>(C_out), static_cast<std::uint32_t>(HW_out)
        };
        [enc setBytes:&chw length:sizeof(chw) atIndex:2];
        dispatch_1d(enc, C_out * HW_out);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor upsample_nearest2d_fp32(const Tensor& x) {
    need(x.dim() == 4 && x.size(0) == 1, "flux2_upsample_shape");
    const int dev = x.device();
    Tensor out(dev, Dtype::fp32, {1, x.size(1), x.size(2) * 2, x.size(3) * 2});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.upsample_nearest2d];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        UInt3 chw{
            static_cast<std::uint32_t>(x.size(1)),
            static_cast<std::uint32_t>(x.size(2)),
            static_cast<std::uint32_t>(x.size(3))
        };
        [enc setBytes:&chw length:sizeof(chw) atIndex:2];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor vae_sdpa_fp32(
    const Tensor& q, const Tensor& k, const Tensor& v, const std::atomic_bool& cancel
) {
    need(q.dim() == 2 && q.size(1) == 512, "flux2_vae_sdpa_shape");
    const std::size_t points = static_cast<std::size_t>(q.size(0));
    const int dev = q.device();
    Tensor out(dev, Dtype::fp32, q.shape());
    constexpr std::size_t kChunk = 1024;
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    for (std::size_t row = 0; row < points; row += kChunk) {
        need(!cancel.load(), "image_cancelled");
        const std::size_t count = std::min(kChunk, points - row);
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = cmd_locked(st);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:st.vae_sdpa_f32];
            [enc setBuffer:unwrap(q.data()) offset:0 atIndex:0];
            [enc setBuffer:unwrap(k.data()) offset:0 atIndex:1];
            [enc setBuffer:unwrap(v.data()) offset:0 atIndex:2];
            [enc setBuffer:unwrap(out.data()) offset:0 atIndex:3];
            VaeSdpaParams p{
                static_cast<std::uint32_t>(points),
                static_cast<std::uint32_t>(row),
                static_cast<std::uint32_t>(count)
            };
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((count + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            maybe_flush_locked(st);
        }
    }
    return out;
}

Tensor nchw_to_seq_fp32(const Tensor& x) {
    need(x.dim() == 4 && x.size(0) == 1, "flux2_nchw_to_seq");
    const std::size_t C = static_cast<std::size_t>(x.size(1));
    const std::size_t HW =
        static_cast<std::size_t>(x.size(2)) * static_cast<std::size_t>(x.size(3));
    const int dev = x.device();
    Tensor out(
        dev, Dtype::fp32, {static_cast<std::int64_t>(HW), static_cast<std::int64_t>(C)}
    );
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.nchw_to_seq];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        UInt2 chw{static_cast<std::uint32_t>(C), static_cast<std::uint32_t>(HW)};
        [enc setBytes:&chw length:sizeof(chw) atIndex:2];
        dispatch_1d(enc, C * HW);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor
seq_to_nchw_fp32(const Tensor& x, std::int64_t c, std::int64_t h, std::int64_t w) {
    const std::size_t C = static_cast<std::size_t>(c);
    const std::size_t HW = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    need(x.numel() == C * HW, "flux2_seq_to_nchw");
    const int dev = x.device();
    Tensor out(dev, Dtype::fp32, {1, c, h, w});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.seq_to_nchw];
        [enc setBuffer:unwrap(x.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        UInt2 chw{static_cast<std::uint32_t>(C), static_cast<std::uint32_t>(HW)};
        [enc setBytes:&chw length:sizeof(chw) atIndex:2];
        dispatch_1d(enc, C * HW);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor vae_patchify_bn_norm_fp32(
    const Tensor& x_32, const Tensor& bn_mean, const Tensor& bn_var, float bn_eps
) {
    need(x_32.dim() == 4 && x_32.size(1) == 32, "flux2_patchify_shape");
    const std::size_t h = static_cast<std::size_t>(x_32.size(2) / 2);
    const std::size_t w = static_cast<std::size_t>(x_32.size(3) / 2);
    const int dev = x_32.device();
    Tensor out(dev, Dtype::fp32, {static_cast<std::int64_t>(h * w), 128});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.vae_patchify_bn_norm];
        [enc setBuffer:unwrap(x_32.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(bn_mean.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(bn_var.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:3];
        PatchParams p{
            static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(w), bn_eps
        };
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        dispatch_1d(enc, h * w * 128);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor vae_bn_denorm_unpatchify_fp32(
    const Tensor& latent_hw_128,
    std::int64_t h,
    std::int64_t w,
    const Tensor& bn_mean,
    const Tensor& bn_var,
    float bn_eps
) {
    need(
        latent_hw_128.numel() == static_cast<std::size_t>(h * w * 128),
        "flux2_unpatchify_shape"
    );
    const int dev = latent_hw_128.device();
    Tensor out(dev, Dtype::fp32, {1, 32, h * 2, w * 2});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.vae_bn_denorm_unpatchify];
        [enc setBuffer:unwrap(latent_hw_128.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(bn_mean.data()) offset:0 atIndex:1];
        [enc setBuffer:unwrap(bn_var.data()) offset:0 atIndex:2];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:3];
        PatchParams p{
            static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(w), bn_eps
        };
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor vae_clamp_rgba_fp32(const Tensor& rgb) {
    need(rgb.dim() == 4 && rgb.size(0) == 1 && rgb.size(1) == 3, "flux2_rgba_shape");
    const std::size_t HW =
        static_cast<std::size_t>(rgb.size(2)) * static_cast<std::size_t>(rgb.size(3));
    const int dev = rgb.device();
    Tensor out(dev, Dtype::fp32, {1, 4, rgb.size(2), rgb.size(3)});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.vae_clamp_rgba];
        [enc setBuffer:unwrap(rgb.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        const auto hwu = static_cast<std::uint32_t>(HW);
        [enc setBytes:&hwu length:sizeof(hwu) atIndex:2];
        dispatch_1d(enc, 4 * HW);
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor
slice_channel_fp32(const Tensor& x_nchw, std::int64_t c_start, std::int64_t c_len) {
    need(
        x_nchw.dim() == 4 && x_nchw.size(0) == 1 && c_start >= 0 && c_len > 0
            && c_start + c_len <= x_nchw.size(1),
        "flux2_slice_channel"
    );
    const std::size_t HW =
        static_cast<std::size_t>(x_nchw.size(2)) * static_cast<std::size_t>(x_nchw.size(3));
    const int dev = x_nchw.device();
    Tensor out(dev, Dtype::fp32, {1, c_len, x_nchw.size(2), x_nchw.size(3)});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromBuffer:unwrap(x_nchw.data())
                sourceOffset:static_cast<NSUInteger>(c_start) * HW * sizeof(float)
                    toBuffer:unwrap(out.data())
           destinationOffset:0
                        size:static_cast<NSUInteger>(out.nbytes())];
        [blit endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

Tensor crop_2d_fp32(
    const Tensor& x_nchw,
    std::int64_t y_start,
    std::int64_t y_len,
    std::int64_t x_start,
    std::int64_t x_len
) {
    need(x_nchw.dim() == 4 && x_nchw.size(0) == 1, "flux2_crop_shape");
    const int dev = x_nchw.device();
    Tensor out(dev, Dtype::fp32, {1, x_nchw.size(1), y_len, x_len});
    auto& st = device_state(dev);
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dev);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.crop_2d];
        [enc setBuffer:unwrap(x_nchw.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(out.data()) offset:0 atIndex:1];
        CropParams p{
            static_cast<std::uint32_t>(x_nchw.size(1)),
            static_cast<std::uint32_t>(x_nchw.size(2)),
            static_cast<std::uint32_t>(x_nchw.size(3)),
            static_cast<std::uint32_t>(y_start),
            static_cast<std::uint32_t>(y_len),
            static_cast<std::uint32_t>(x_start),
            static_cast<std::uint32_t>(x_len)
        };
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch_1d(enc, out.numel());
        [enc endEncoding];
        maybe_flush_locked(st);
    }
    return out;
}

void paste_2d_fp32(
    Tensor& dst_nchw,
    const Tensor& src_nchw,
    std::int64_t dst_y,
    std::int64_t dst_x,
    std::int64_t src_y,
    std::int64_t src_x,
    std::int64_t h_len,
    std::int64_t w_len
) {
    need(
        dst_nchw.dim() == 4 && src_nchw.dim() == 4
            && dst_nchw.size(1) == src_nchw.size(1),
        "flux2_paste_shape"
    );
    auto& st = device_state(dst_nchw.device());
    std::lock_guard lock(st.mutex);
    ensure_initialized_locked(st, dst_nchw.device());
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = cmd_locked(st);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:st.paste_2d];
        [enc setBuffer:unwrap(dst_nchw.data()) offset:0 atIndex:0];
        [enc setBuffer:unwrap(src_nchw.data()) offset:0 atIndex:1];
        PasteParams p{
            static_cast<std::uint32_t>(dst_nchw.size(1)),
            static_cast<std::uint32_t>(dst_nchw.size(2)),
            static_cast<std::uint32_t>(dst_nchw.size(3)),
            static_cast<std::uint32_t>(src_nchw.size(2)),
            static_cast<std::uint32_t>(src_nchw.size(3)),
            static_cast<std::uint32_t>(dst_y),
            static_cast<std::uint32_t>(dst_x),
            static_cast<std::uint32_t>(src_y),
            static_cast<std::uint32_t>(src_x),
            static_cast<std::uint32_t>(h_len),
            static_cast<std::uint32_t>(w_len)
        };
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch_1d(
            enc,
            static_cast<std::size_t>(dst_nchw.size(1)) * static_cast<std::size_t>(h_len)
                * static_cast<std::size_t>(w_len)
        );
        [enc endEncoding];
        maybe_flush_locked(st);
    }
}

}  // namespace kadan::image::gpu

#endif  // __APPLE__
