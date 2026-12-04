#pragma once

// GPU-resident Qwen 4 Vision encoder (`mmproj-BF16.gguf` / `qwen3vl_merger`):
// - Executes patch extraction in 2x2 block order, temporal-merged conv2d,
//   align_corners bilinear 48x48 position embedding, all 27 ViT blocks
//   (LayerNorm 1e-6, QKV/Out/FFN BF16 Tensor Core or F32 GEMMs, 2D Vision RoPE
//   d_head=72, FP32 bidirectional attention, tanh GELU), post-LN, and mm.0/mm.2
//   2x2 merger MLP 100% on GPU.
// - Allocates exclusively from bounded DeviceWorkspace scratch (`ws.ensure(...)`)
//   and streams weights one matrix at a time — zero persistent VRAM overhead and
//   zero LLM weight eviction. Returns false under VRAM pressure so caller falls
//   back cleanly to host CPU execution.

#include "kadan/qwen4_gpu.hpp"

namespace qwen4_vision_gpu_detail {

using V = kadan::Qwen4VisionGeometry;

__device__ inline float q4v_gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535588f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

// Extracts normalized RGB [aligned_h, aligned_w, 3] directly into 2x2 spatial-merge
// block-ordered patch columns [n_patches, 768] in [c, ky, kx] order.
// Grid: n_patches, Block: 256 threads.
__global__ void q4v_extract_patches_kernel(
    const float* __restrict__ pixels,
    float* __restrict__ patch_cols,
    unsigned grid_w,
    unsigned aligned_w
) {
    const unsigned p = blockIdx.x;
    const unsigned m = p >> 2;
    const unsigned sub = p & 3u;
    const unsigned ty = m / grid_w;
    const unsigned tx = m % grid_w;
    const unsigned py = (ty << 1) + (sub >> 1);
    const unsigned px = (tx << 1) + (sub & 1u);
    float* dst = patch_cols + std::size_t(p) * V::patch_dim;
    for (unsigned idx = threadIdx.x; idx < V::patch_dim; idx += blockDim.x) {
        const unsigned c = idx >> 8;      // / 256
        const unsigned rem = idx & 255u;  // % 256
        const unsigned ky = rem >> 4;     // / 16
        const unsigned kx = rem & 15u;    // % 16
        const unsigned iy = (py << 4) + ky;
        const unsigned ix = (px << 4) + kx;
        dst[idx] = pixels[(std::size_t(iy) * aligned_w + ix) * 3u + c];
    }
}

// Adds patch_bias and align_corners bilinearly interpolated 48x48 position
// embeddings to cur[0..n_patches, 1152] in place.
// Grid: n_patches, Block: 256 threads.
__global__ void q4v_add_bias_pos_emb_kernel(
    float* __restrict__ cur,
    const float* __restrict__ patch_bias,
    const float* __restrict__ position_embd,
    unsigned grid_w,
    unsigned patches_x,
    unsigned patches_y
) {
    const unsigned p = blockIdx.x;
    const unsigned m = p >> 2;
    const unsigned sub = p & 3u;
    const unsigned py = ((m / grid_w) << 1) + (sub >> 1);
    const unsigned px = ((m % grid_w) << 1) + (sub & 1u);

    const float sy = patches_y > 1u
                         ? float(py) * float(V::grid_base - 1u) / float(patches_y - 1u)
                         : 0.0f;
    const float sx = patches_x > 1u
                         ? float(px) * float(V::grid_base - 1u) / float(patches_x - 1u)
                         : 0.0f;
    const unsigned y0 = unsigned(floorf(sy));
    const unsigned y1 = min(y0 + 1u, unsigned(V::grid_base - 1u));
    const unsigned x0 = unsigned(floorf(sx));
    const unsigned x1 = min(x0 + 1u, unsigned(V::grid_base - 1u));
    const float wy = sy - float(y0);
    const float wx = sx - float(x0);

    const float* p00 = position_embd + std::size_t(y0 * V::grid_base + x0) * V::n_embd;
    const float* p01 = position_embd + std::size_t(y0 * V::grid_base + x1) * V::n_embd;
    const float* p10 = position_embd + std::size_t(y1 * V::grid_base + x0) * V::n_embd;
    const float* p11 = position_embd + std::size_t(y1 * V::grid_base + x1) * V::n_embd;

    float* row = cur + std::size_t(p) * V::n_embd;
    for (unsigned d = threadIdx.x; d < V::n_embd; d += blockDim.x) {
        const float pos_val = (1.0f - wy) * ((1.0f - wx) * p00[d] + wx * p01[d])
                              + wy * ((1.0f - wx) * p10[d] + wx * p11[d]);
        row[d] = row[d] + patch_bias[d] + pos_val;
    }
}

// LayerNorm over width = 1152 (eps = 1e-6), writing BF16 or F32.
// Grid: n_rows, Block: 256 threads.
template <bool WriteBf16>
__global__ void q4v_layernorm_kernel(
    const float* __restrict__ src,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_f32
) {
    const unsigned row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const float* rptr = src + std::size_t(row) * V::n_embd;

    float sum = 0.0f;
    for (unsigned d = tid; d < V::n_embd; d += 256u)
        sum += rptr[d];
    __shared__ float smem[8];
#pragma unroll
    for (unsigned off = 16u; off; off >>= 1u)
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if ((tid & 31u) == 0u)
        smem[tid >> 5] = sum;
    __syncthreads();
    if (tid < 8u) {
        float w = smem[tid];
#pragma unroll
        for (unsigned off = 4u; off; off >>= 1u)
            w += __shfl_xor_sync(0xffu, w, off);
        if (tid == 0u)
            smem[0] = w * (1.0f / float(V::n_embd));
    }
    __syncthreads();
    const float mean = smem[0];

    float var = 0.0f;
    for (unsigned d = tid; d < V::n_embd; d += 256u) {
        const float diff = rptr[d] - mean;
        var = fmaf(diff, diff, var);
    }
#pragma unroll
    for (unsigned off = 16u; off; off >>= 1u)
        var += __shfl_xor_sync(0xffffffffu, var, off);
    if ((tid & 31u) == 0u)
        smem[tid >> 5] = var;
    __syncthreads();
    if (tid < 8u) {
        float w = smem[tid];
#pragma unroll
        for (unsigned off = 4u; off; off >>= 1u)
            w += __shfl_xor_sync(0xffu, w, off);
        if (tid == 0u)
            smem[0] = rsqrtf(w * (1.0f / float(V::n_embd)) + V::ln_eps);
    }
    __syncthreads();
    const float inv = smem[0];

    for (unsigned d = tid; d < V::n_embd; d += 256u) {
        const float val = fmaf((rptr[d] - mean) * inv, weight[d], bias[d]);
        if constexpr (WriteBf16) {
            dst_bf16[std::size_t(row) * V::n_embd + d] = __float2bfloat16_rn(val);
        } else {
            dst_f32[std::size_t(row) * V::n_embd + d] = val;
        }
    }
}

// Adds QKV bias and applies 2D Vision RoPE (d_head=72, half=36, sect=18,
// theta=10000) to Q [0..1152) and K [1152..2304) in place on qkv [n_patches, 3456].
// Grid: n_patches, Block: 256 threads.
__global__ void q4v_qkv_bias_rope2d_kernel(
    float* __restrict__ qkv, const float* __restrict__ qkv_bias, unsigned grid_w
) {
    const unsigned p = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned m = p >> 2;
    const unsigned sub = p & 3u;
    const unsigned py = ((m / grid_w) << 1) + (sub >> 1);
    const unsigned px = ((m % grid_w) << 1) + (sub & 1u);

    float* row = qkv + std::size_t(p) * (3u * V::n_embd);
    // Add bias to V [2304..3456).
    for (unsigned d = tid; d < V::n_embd; d += 256u)
        row[2u * V::n_embd + d] += qkv_bias[2u * V::n_embd + d];

    // Precompute cos/sin for 36 pairs (0..17 -> py, 18..35 -> px) in shared memory.
    __shared__ float s_cos[36];
    __shared__ float s_sin[36];
    if (tid < 18u) {
        const float freq = powf(V::rope_theta, -float(tid) / 18.0f);
        const float ay = float(py) * freq;
        const float ax = float(px) * freq;
        __sincosf(ay, &s_sin[tid], &s_cos[tid]);
        __sincosf(ax, &s_sin[18u + tid], &s_cos[18u + tid]);
    }
    __syncthreads();

    // Rotate 16 heads * 36 pairs = 576 pairs for Q and 576 pairs for K.
    constexpr unsigned total_pairs = unsigned(V::n_heads * V::rope_dims);  // 576
    for (unsigned idx = tid; idx < total_pairs; idx += 256u) {
        const unsigned hd = idx / unsigned(V::rope_dims);
        const unsigned pair = idx % unsigned(V::rope_dims);
        const unsigned off0 = hd * unsigned(V::head_dim) + pair;
        const unsigned off1 = off0 + unsigned(V::rope_dims);
        const float c = s_cos[pair];
        const float s = s_sin[pair];

        const float q0 = row[off0] + qkv_bias[off0];
        const float q1 = row[off1] + qkv_bias[off1];
        row[off0] = fmaf(q0, c, -q1 * s);
        row[off1] = fmaf(q0, s, q1 * c);

        const unsigned koff0 = unsigned(V::n_embd) + off0;
        const unsigned koff1 = unsigned(V::n_embd) + off1;
        const float k0 = row[koff0] + qkv_bias[koff0];
        const float k1 = row[koff1] + qkv_bias[koff1];
        row[koff0] = fmaf(k0, c, -k1 * s);
        row[koff1] = fmaf(k0, s, k1 * c);
    }
}

// Bidirectional FP32 online-softmax attention for Qwen 4 ViT (16 heads, d_head=72).
// Grid: dim3((n_patches + 3) / 4, 16), Block: 128 threads (4 warps = 4 queries).
// Each lane holds up to 3 channels of d_head=72 (`lane, lane+32, lane+64`).
__global__ void q4v_flash_attention_kernel(
    const float* __restrict__ qkv,  // [n_patches, 3 * 1152]
    float* __restrict__ out,        // [n_patches, 1152]
    unsigned n_patches
) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned q_idx = blockIdx.x * 4u + warp;
    const unsigned hd = blockIdx.y;
    if (q_idx >= n_patches)
        return;

    constexpr unsigned stride = unsigned(3u * V::n_embd);
    const float scale = rsqrtf(float(V::head_dim));
    const unsigned d0 = lane;
    const unsigned d1 = lane + 32u;
    const unsigned d2 = lane + 64u;
    const bool has_d2 = d2 < V::head_dim;

    const float* qp = qkv + std::size_t(q_idx) * stride + hd * V::head_dim;
    const float q0 = qp[d0];
    const float q1 = qp[d1];
    const float q2 = has_d2 ? qp[d2] : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (unsigned t = 0; t < n_patches; ++t) {
        const float* kp = qkv + std::size_t(t) * stride + V::n_embd + hd * V::head_dim;
        float dot = fmaf(q0, kp[d0], q1 * kp[d1]);
        if (has_d2)
            dot = fmaf(q2, kp[d2], dot);
#pragma unroll
        for (unsigned off = 16u; off; off >>= 1u)
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float s = dot * scale;
        const float new_m = fmaxf(m_max, s);
        const float alpha = expf(m_max - new_m);
        const float p = expf(s - new_m);
        l_sum = fmaf(l_sum, alpha, p);

        const float* vp =
            qkv + std::size_t(t) * stride + 2u * V::n_embd + hd * V::head_dim;
        o0 = fmaf(o0, alpha, p * vp[d0]);
        o1 = fmaf(o1, alpha, p * vp[d1]);
        if (has_d2)
            o2 = fmaf(o2, alpha, p * vp[d2]);
        m_max = new_m;
    }

    const float inv = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    float* dst = out + (std::size_t(q_idx) * V::n_heads + hd) * V::head_dim;
    dst[d0] = o0 * inv;
    dst[d1] = o1 * inv;
    if (has_d2)
        dst[d2] = o2 * inv;
}

__global__ void q4v_bias_residual_kernel(
    float* __restrict__ cur,
    const float* __restrict__ add_in,
    const float* __restrict__ bias,
    std::size_t total,
    unsigned width
) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total)
        cur[i] += add_in[i] + bias[i % width];
}

__global__ void q4v_add_bias_kernel(
    float* __restrict__ x,
    const float* __restrict__ bias,
    std::size_t total,
    unsigned width
) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total)
        x[i] += bias[i % width];
}

template <bool WriteBf16>
__global__ void q4v_bias_gelu_tanh_kernel(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_f32,
    std::size_t total,
    unsigned width
) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const float v = q4v_gelu_tanh(src[i] + bias[i % width]);
    if constexpr (WriteBf16) {
        dst_bf16[i] = __float2bfloat16_rn(v);
    } else {
        dst_f32[i] = v;
    }
}

__global__ void q4v_f32_to_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n
) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void q4v_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, std::size_t n
) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __bfloat162float(src[i]);
}

template <bool ToBf16>
__global__ void q4v_f16_convert_kernel(
    const __half* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_f32,
    std::size_t n
) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float v = __half2float(src[i]);
    if constexpr (ToBf16) {
        dst_bf16[i] = __float2bfloat16_rn(v);
    } else {
        dst_f32[i] = v;
    }
}

template <bool ToBf16>
__global__ void q4v_dequant_q8_0_kernel(
    const unsigned char* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_f32,
    std::size_t n_blocks
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t b = idx >> 5;
    if (b >= n_blocks)
        return;
    const unsigned lane = unsigned(idx & 31u);
    const unsigned char* blk = src + b * 34u;
    std::uint16_t raw = std::uint16_t(blk[0]) | (std::uint16_t(blk[1]) << 8);
    __half dh;
    memcpy(&dh, &raw, sizeof(dh));
    const float d = __half2float(dh);
    const float val = d * float(static_cast<signed char>(blk[2u + lane]));
    if constexpr (ToBf16) {
        dst_bf16[idx] = __float2bfloat16_rn(val);
    } else {
        dst_f32[idx] = val;
    }
}

inline bool run_qwen4_vision_gpu(
    DeviceWorkspace& ws,
    std::size_t available_vram_bytes,
    const kadan::Qwen4VisionEncodeDesc& desc,
    const std::atomic_bool& cancel,
    const std::atomic_bool& failed
) {
    stop(cancel, failed);
    if (desc.patches_x == 0 || desc.patches_y == 0 || (desc.patches_x & 1u) != 0
        || (desc.patches_y & 1u) != 0 || desc.blocks.size() != V::layers) {
        return false;
    }

    const std::size_t n_patches = desc.patches_x * desc.patches_y;
    const std::size_t n_tokens = n_patches / 4u;
    const std::size_t grid_w = desc.patches_x / 2u;
    const std::size_t aligned_w = desc.patches_x * V::patch_size;
    const std::size_t aligned_h = desc.patches_y * V::patch_size;

    auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
    int dev = 0;
    int major = 0;
    checked(cudaGetDevice(&dev));
    checked(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    const bool use_bf16 = (major >= 8);

    if (!kadan::qwen4_vision_should_use_gpu(
            available_vram_bytes, arena.scratch_limit, n_patches, use_bf16
        )) {
        return false;
    }

    // Pack all small F32 parameters into one contiguous host->device blob.
    std::vector<float> param_blob;
    auto push_vec = [&](std::span<const float> s) -> std::size_t {
        const std::size_t off = param_blob.size();
        param_blob.insert(param_blob.end(), s.begin(), s.end());
        return off;
    };
    const std::size_t off_patch_w = push_vec(desc.patch_embd_sum);
    const std::size_t off_patch_b = push_vec(desc.patch_bias);
    const std::size_t off_pos_emb = push_vec(desc.position_embd);
    const std::size_t off_post_ln_w = push_vec(desc.post_ln_w);
    const std::size_t off_post_ln_b = push_vec(desc.post_ln_b);
    const std::size_t off_mm0_b = push_vec(desc.mm0_b);
    const std::size_t off_mm2_b = push_vec(desc.mm2_b);

    struct BlockOffs {
        std::size_t ln1_w, ln1_b, ln2_w, ln2_b, qkv_b, out_b, up_b, down_b;
    };

    std::array<BlockOffs, V::layers> b_offs{};
    std::size_t max_w_raw_bytes = std::max(desc.mm0_w.bytes, desc.mm2_w.bytes);
    std::size_t max_convert_elems = 0;
    auto check_mat = [&](const kadan::Qwen4VisionMatrixDesc& m) {
        max_w_raw_bytes = std::max(max_w_raw_bytes, m.bytes);
        const bool native_match =
            (use_bf16 && m.ggml_type == 30u) || (!use_bf16 && m.ggml_type == 0u);
        if (!native_match)
            max_convert_elems = std::max(max_convert_elems, m.in * m.out);
    };
    check_mat(desc.mm0_w);
    check_mat(desc.mm2_w);
    for (std::size_t i = 0; i < V::layers; ++i) {
        const auto& b = desc.blocks[i];
        check_mat(b.qkv_w);
        check_mat(b.out_w);
        check_mat(b.up_w);
        check_mat(b.down_w);
        b_offs[i] = {
            push_vec(b.ln1_w),
            push_vec(b.ln1_b),
            push_vec(b.ln2_w),
            push_vec(b.ln2_b),
            push_vec(b.qkv_b),
            push_vec(b.out_b),
            push_vec(b.up_b),
            push_vec(b.down_b),
        };
    }

    const auto align256 = [](std::size_t x) {
        return (x + 255u) & ~std::size_t(255u);
    };
    std::size_t off = 0;
    auto alloc = [&](std::size_t bytes) -> std::size_t {
        off = align256(off);
        const std::size_t r = off;
        off += bytes;
        return r;
    };

    const std::size_t max_act_elems = std::max(
        {n_patches * V::n_ff, n_tokens * V::merged_dim, n_patches * V::patch_dim}
    );
    const std::size_t work_a_elems = std::max(
        {n_patches * V::n_ff, n_patches * 3u * V::n_embd, n_tokens * V::merged_dim}
    );
    const std::size_t work_b_elems =
        std::max(n_patches * V::n_embd, n_tokens * V::proj_dim);

    const std::size_t o_params = alloc(param_blob.size() * sizeof(float));
    const std::size_t o_pixels = alloc(aligned_h * aligned_w * 3u * sizeof(float));
    const std::size_t o_cur = alloc(n_patches * V::n_embd * sizeof(float));
    const std::size_t o_work_a = alloc(work_a_elems * sizeof(float));
    const std::size_t o_work_b = alloc(work_b_elems * sizeof(float));
    const std::size_t o_act = alloc(max_act_elems * (use_bf16 ? 2u : 4u));
    const std::size_t o_w_raw = alloc(std::max<std::size_t>(max_w_raw_bytes, 256u));
    const std::size_t o_w_mat =
        alloc(std::max<std::size_t>(max_convert_elems * (use_bf16 ? 2u : 4u), 256u));
    const std::size_t total_scratch = align256(off);
    if (total_scratch > arena.scratch_limit)
        return false;

    try {
        ws.ensure(total_scratch);
    } catch (...) {
        return false;
    }

    cudaStream_t stream = arena.ensure_inkling_stream();
    checked(cublasSetStream(arena.blas, stream));

    auto* d_params = arena.at<float>(o_params);
    auto* d_pixels = arena.at<float>(o_pixels);
    auto* d_cur = arena.at<float>(o_cur);
    auto* d_work_a = arena.at<float>(o_work_a);
    auto* d_work_b = arena.at<float>(o_work_b);
    auto* d_act_bf16 = arena.at<__nv_bfloat16>(o_act);
    auto* d_act_f32 = arena.at<float>(o_act);
    auto* d_w_raw = arena.at<unsigned char>(o_w_raw);
    auto* d_w_bf16 = arena.at<__nv_bfloat16>(o_w_mat);
    auto* d_w_f32 = arena.at<float>(o_w_mat);

    checked(cudaMemcpyAsync(
        d_params,
        param_blob.data(),
        param_blob.size() * sizeof(float),
        cudaMemcpyHostToDevice,
        stream
    ));
    checked(cudaMemcpyAsync(
        d_pixels,
        desc.pixels.data(),
        desc.pixels.size() * sizeof(float),
        cudaMemcpyHostToDevice,
        stream
    ));

    // 1. Patch extraction in 2x2 block order -> patch GEMM -> bias + align_corners
    // pos_emb.
    q4v_extract_patches_kernel<<<unsigned(n_patches), 256, 0, stream>>>(
        d_pixels, d_work_a, unsigned(grid_w), unsigned(aligned_w)
    );
    checked(cudaGetLastError());

    const float one = 1.0f, zero = 0.0f;
    checked(cublasSgemm(
        arena.blas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        int(V::n_embd),
        int(n_patches),
        int(V::patch_dim),
        &one,
        d_params + off_patch_w,
        int(V::patch_dim),
        d_work_a,
        int(V::patch_dim),
        &zero,
        d_cur,
        int(V::n_embd)
    ));
    q4v_add_bias_pos_emb_kernel<<<unsigned(n_patches), 256, 0, stream>>>(
        d_cur,
        d_params + off_patch_b,
        d_params + off_pos_emb,
        unsigned(grid_w),
        unsigned(desc.patches_x),
        unsigned(desc.patches_y)
    );
    checked(cudaGetLastError());

    // Helper: stream one weight matrix through host staging -> d_w_raw, convert
    // if needed, and compute dst_f32[rows, out] = act[rows, in] * W^T.
    std::vector<std::byte> host_raw;
    auto run_gemm = [&](const kadan::Qwen4VisionMatrixDesc& mat,
                        unsigned rows,
                        float* dst_f32) {
        stop(cancel, failed);
        const std::size_t n_elems = mat.in * mat.out;
        if (mat.bytes <= DeviceWorkspace::host_staging_capacity) {
            checked(cudaStreamSynchronize(stream));
            auto stage = ws.host_staging(mat.bytes);
            mat.read_raw(stage);
            checked(cudaMemcpyAsync(
                d_w_raw, stage.data(), mat.bytes, cudaMemcpyHostToDevice, stream
            ));
        } else {
            if (host_raw.size() < mat.bytes)
                host_raw.resize(mat.bytes);
            mat.read_raw(std::span<std::byte>(host_raw.data(), mat.bytes));
            checked(cudaMemcpyAsync(
                d_w_raw, host_raw.data(), mat.bytes, cudaMemcpyHostToDevice, stream
            ));
        }
        if (use_bf16) {
            const __nv_bfloat16* w_ptr = d_w_bf16;
            if (mat.ggml_type == 30u) {
                w_ptr = reinterpret_cast<const __nv_bfloat16*>(d_w_raw);
            } else if (mat.ggml_type == 0u) {
                q4v_f32_to_bf16_kernel<<<
                    unsigned((n_elems + 255u) / 256u),
                    256,
                    0,
                    stream>>>(
                    reinterpret_cast<const float*>(d_w_raw), d_w_bf16, n_elems
                );
            } else if (mat.ggml_type == 1u) {
                q4v_f16_convert_kernel<true>
                    <<<unsigned((n_elems + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<const __half*>(d_w_raw),
                        d_w_bf16,
                        nullptr,
                        n_elems
                    );
            } else if (mat.ggml_type == 8u) {
                q4v_dequant_q8_0_kernel<true>
                    <<<unsigned((n_elems + 255u) / 256u), 256, 0, stream>>>(
                        d_w_raw, d_w_bf16, nullptr, n_elems / 32u
                    );
            } else {
                require(false, "qwen4v_gpu_unsupported_weight_type");
            }
            checked(cudaGetLastError());
            checked(cublasGemmEx(
                arena.blas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                int(mat.out),
                int(rows),
                int(mat.in),
                &one,
                w_ptr,
                CUDA_R_16BF,
                int(mat.in),
                d_act_bf16,
                CUDA_R_16BF,
                int(mat.in),
                &zero,
                dst_f32,
                CUDA_R_32F,
                int(mat.out),
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
        } else {
            const float* w_ptr = d_w_f32;
            if (mat.ggml_type == 0u) {
                w_ptr = reinterpret_cast<const float*>(d_w_raw);
            } else if (mat.ggml_type == 30u) {
                q4v_bf16_to_f32_kernel<<<
                    unsigned((n_elems + 255u) / 256u),
                    256,
                    0,
                    stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(d_w_raw), d_w_f32, n_elems
                );
            } else if (mat.ggml_type == 1u) {
                q4v_f16_convert_kernel<false>
                    <<<unsigned((n_elems + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<const __half*>(d_w_raw),
                        nullptr,
                        d_w_f32,
                        n_elems
                    );
            } else if (mat.ggml_type == 8u) {
                q4v_dequant_q8_0_kernel<false>
                    <<<unsigned((n_elems + 255u) / 256u), 256, 0, stream>>>(
                        d_w_raw, nullptr, d_w_f32, n_elems / 32u
                    );
            } else {
                require(false, "qwen4v_gpu_unsupported_weight_type");
            }
            checked(cudaGetLastError());
            checked(cublasSgemm(
                arena.blas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                int(mat.out),
                int(rows),
                int(mat.in),
                &one,
                w_ptr,
                int(mat.in),
                d_act_f32,
                int(mat.in),
                &zero,
                dst_f32,
                int(mat.out)
            ));
        }
    };

    // 2. All 27 ViT blocks on GPU.
    for (std::size_t i = 0; i < V::layers; ++i) {
        stop(cancel, failed);
        const auto& b = desc.blocks[i];
        const auto& bo = b_offs[i];

        if (use_bf16) {
            q4v_layernorm_kernel<true><<<unsigned(n_patches), 256, 0, stream>>>(
                d_cur, d_params + bo.ln1_w, d_params + bo.ln1_b, d_act_bf16, nullptr
            );
        } else {
            q4v_layernorm_kernel<false><<<unsigned(n_patches), 256, 0, stream>>>(
                d_cur, d_params + bo.ln1_w, d_params + bo.ln1_b, nullptr, d_act_f32
            );
        }
        checked(cudaGetLastError());

        run_gemm(b.qkv_w, unsigned(n_patches), d_work_a);
        q4v_qkv_bias_rope2d_kernel<<<unsigned(n_patches), 256, 0, stream>>>(
            d_work_a, d_params + bo.qkv_b, unsigned(grid_w)
        );
        checked(cudaGetLastError());

        q4v_flash_attention_kernel<<<
            dim3(unsigned((n_patches + 3u) / 4u), unsigned(V::n_heads)),
            128,
            0,
            stream>>>(d_work_a, d_work_b, unsigned(n_patches));
        checked(cudaGetLastError());

        if (use_bf16) {
            q4v_f32_to_bf16_kernel<<<
                unsigned((n_patches * V::n_embd + 255u) / 256u),
                256,
                0,
                stream>>>(d_work_b, d_act_bf16, n_patches * V::n_embd);
            checked(cudaGetLastError());
        } else {
            checked(cudaMemcpyAsync(
                d_act_f32,
                d_work_b,
                n_patches * V::n_embd * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
        }

        run_gemm(b.out_w, unsigned(n_patches), d_work_b);
        q4v_bias_residual_kernel<<<
            unsigned((n_patches * V::n_embd + 255u) / 256u),
            256,
            0,
            stream>>>(
            d_cur,
            d_work_b,
            d_params + bo.out_b,
            n_patches * V::n_embd,
            unsigned(V::n_embd)
        );
        checked(cudaGetLastError());

        if (use_bf16) {
            q4v_layernorm_kernel<true><<<unsigned(n_patches), 256, 0, stream>>>(
                d_cur, d_params + bo.ln2_w, d_params + bo.ln2_b, d_act_bf16, nullptr
            );
        } else {
            q4v_layernorm_kernel<false><<<unsigned(n_patches), 256, 0, stream>>>(
                d_cur, d_params + bo.ln2_w, d_params + bo.ln2_b, nullptr, d_act_f32
            );
        }
        checked(cudaGetLastError());

        run_gemm(b.up_w, unsigned(n_patches), d_work_a);
        if (use_bf16) {
            q4v_bias_gelu_tanh_kernel<true>
                <<<unsigned((n_patches * V::n_ff + 255u) / 256u), 256, 0, stream>>>(
                    d_work_a,
                    d_params + bo.up_b,
                    d_act_bf16,
                    nullptr,
                    n_patches * V::n_ff,
                    unsigned(V::n_ff)
                );
        } else {
            q4v_bias_gelu_tanh_kernel<false>
                <<<unsigned((n_patches * V::n_ff + 255u) / 256u), 256, 0, stream>>>(
                    d_work_a,
                    d_params + bo.up_b,
                    nullptr,
                    d_act_f32,
                    n_patches * V::n_ff,
                    unsigned(V::n_ff)
                );
        }
        checked(cudaGetLastError());

        run_gemm(b.down_w, unsigned(n_patches), d_work_b);
        q4v_bias_residual_kernel<<<
            unsigned((n_patches * V::n_embd + 255u) / 256u),
            256,
            0,
            stream>>>(
            d_cur,
            d_work_b,
            d_params + bo.down_b,
            n_patches * V::n_embd,
            unsigned(V::n_embd)
        );
        checked(cudaGetLastError());
    }

    // 3. Post-LayerNorm on [n_patches, 1152] -> already 2x2 block-ordered as
    //    [n_tokens, 4608] -> mm.0 + bias -> tanh GELU -> mm.2 + bias -> D2H output.
    if (use_bf16) {
        q4v_layernorm_kernel<true><<<unsigned(n_patches), 256, 0, stream>>>(
            d_cur,
            d_params + off_post_ln_w,
            d_params + off_post_ln_b,
            d_act_bf16,
            nullptr
        );
    } else {
        q4v_layernorm_kernel<false><<<unsigned(n_patches), 256, 0, stream>>>(
            d_cur,
            d_params + off_post_ln_w,
            d_params + off_post_ln_b,
            nullptr,
            d_act_f32
        );
    }
    checked(cudaGetLastError());

    run_gemm(desc.mm0_w, unsigned(n_tokens), d_work_a);
    if (use_bf16) {
        q4v_bias_gelu_tanh_kernel<true>
            <<<unsigned((n_tokens * V::merged_dim + 255u) / 256u), 256, 0, stream>>>(
                d_work_a,
                d_params + off_mm0_b,
                d_act_bf16,
                nullptr,
                n_tokens * V::merged_dim,
                unsigned(V::merged_dim)
            );
    } else {
        q4v_bias_gelu_tanh_kernel<false>
            <<<unsigned((n_tokens * V::merged_dim + 255u) / 256u), 256, 0, stream>>>(
                d_work_a,
                d_params + off_mm0_b,
                nullptr,
                d_act_f32,
                n_tokens * V::merged_dim,
                unsigned(V::merged_dim)
            );
    }
    checked(cudaGetLastError());

    run_gemm(desc.mm2_w, unsigned(n_tokens), d_work_b);
    q4v_add_bias_kernel<<<
        unsigned((n_tokens * V::proj_dim + 255u) / 256u),
        256,
        0,
        stream>>>(
        d_work_b, d_params + off_mm2_b, n_tokens * V::proj_dim, unsigned(V::proj_dim)
    );
    checked(cudaGetLastError());

    const std::size_t out_bytes = n_tokens * V::proj_dim * sizeof(float);
    require(desc.output.size() == n_tokens * V::proj_dim, "qwen4v_projected_shape");
    checked(cudaMemcpyAsync(
        desc.output.data(), d_work_b, out_bytes, cudaMemcpyDeviceToHost, stream
    ));
    checked(cudaStreamSynchronize(stream));
    checked(cublasSetStream(arena.blas, nullptr));
    return true;
}

}  // namespace qwen4_vision_gpu_detail
