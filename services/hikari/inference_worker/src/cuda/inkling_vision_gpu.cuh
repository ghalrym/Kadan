#pragma once

// GPU-resident Inkling 2 Mini Vision encoder (mmproj ViT + 2x2 spatial merge + MLP):
// - Executes patch conv2d, bilinear position embedding, Pre-LayerNorm, all 23 ViT
//   blocks (LayerNorm, QKV/Out/FFN BF16 Tensor Core or F32 GEMMs, 2D axial RoPE,
//   FP32 bidirectional FlashAttention, GELU(erf), LayerScale residual), 2x2 spatial
//   merge, and mm.1/mm.2 projector 100% on GPU with zero per-layer host round-trips.
// - Allocates exclusively from bounded DeviceWorkspace scratch (`ws.ensure(...)`)
//   and streams weights layer-by-layer through staging, preserving 100% of LLM
//   VRAM-resident experts and leaving zero persistent VRAM overhead on text-only chats.

namespace inkling_vision_gpu_detail {

constexpr unsigned kVEmbd = 1024u;
constexpr unsigned kVFf = 4096u;
constexpr unsigned kVHeads = 16u;
constexpr unsigned kVHeadDim = 64u;
constexpr unsigned kVProjDim = 2304u;
constexpr unsigned kVPatchSize = 20u;
constexpr unsigned kVPatchDim = 3u * kVPatchSize * kVPatchSize;  // 1200
constexpr unsigned kVGridBase = 32u;
constexpr float kVLnEps = 1e-5f;
constexpr float kVRopeTheta = 10000.0f;

// Extracts normalized RGB [aligned_h, aligned_w, 3] into patch matrix
// [n_patches, 1200] in [c, ky, kx] order matching v.patch_embd.weight.
__global__ void vision_extract_patches_kernel(
    const float* __restrict__ pixels,
    float* __restrict__ patch_cols,
    unsigned grid_w,
    unsigned grid_h
) {
    const unsigned p = blockIdx.x;
    const unsigned py = p / grid_w;
    const unsigned px = p % grid_w;
    const unsigned aligned_w = grid_w * kVPatchSize;
    float* dst = patch_cols + std::size_t(p) * kVPatchDim;
    for (unsigned idx = threadIdx.x; idx < kVPatchDim; idx += blockDim.x) {
        const unsigned c = idx / (kVPatchSize * kVPatchSize);
        const unsigned rem = idx % (kVPatchSize * kVPatchSize);
        const unsigned ky = rem / kVPatchSize;
        const unsigned kx = rem % kVPatchSize;
        const unsigned iy = py * kVPatchSize + ky;
        const unsigned ix = px * kVPatchSize + kx;
        dst[idx] = pixels[(std::size_t(iy) * aligned_w + ix) * 3u + c];
    }
}

// Adds CLS + bilinearly interpolated 32x32 position embeddings, then applies
// Pre-LayerNorm in place on cur[0..n_pos, 1024].
// Grid: n_pos blocks, Block: 256 threads (each thread handles 4 dims of 1024).
__global__ void vision_pos_cls_pre_ln_kernel(
    float* __restrict__ cur,
    const float* __restrict__ position_embd,
    const float* __restrict__ class_embd,
    const float* __restrict__ class_pos_embd,
    const float* __restrict__ pre_ln_w,
    const float* __restrict__ pre_ln_b,
    unsigned grid_w,
    unsigned grid_h
) {
    const unsigned row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    float* rptr = cur + std::size_t(row) * kVEmbd;

    float v[4];
    if (row == 0u) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned d = tid + j * 256u;
            v[j] = class_embd[d] + class_pos_embd[d];
        }
    } else {
        const unsigned p = row - 1u;
        const unsigned py = p / grid_w;
        const unsigned px = p % grid_w;
        const float sy = fminf(
            fmaxf(
                (float(py) + 0.5f) * (float(kVGridBase) / float(grid_h)) - 0.5f, 0.0f
            ),
            float(kVGridBase - 1u)
        );
        const float sx = fminf(
            fmaxf(
                (float(px) + 0.5f) * (float(kVGridBase) / float(grid_w)) - 0.5f, 0.0f
            ),
            float(kVGridBase - 1u)
        );
        const unsigned y0 = unsigned(floorf(sy));
        const unsigned y1 = min(y0 + 1u, kVGridBase - 1u);
        const unsigned x0 = unsigned(floorf(sx));
        const unsigned x1 = min(x0 + 1u, kVGridBase - 1u);
        const float wy = sy - float(y0);
        const float wx = sx - float(x0);
        const float* p00 = position_embd + std::size_t(y0 * kVGridBase + x0) * kVEmbd;
        const float* p01 = position_embd + std::size_t(y0 * kVGridBase + x1) * kVEmbd;
        const float* p10 = position_embd + std::size_t(y1 * kVGridBase + x0) * kVEmbd;
        const float* p11 = position_embd + std::size_t(y1 * kVGridBase + x1) * kVEmbd;
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned d = tid + j * 256u;
            const float pos_val = (1.0f - wy) * ((1.0f - wx) * p00[d] + wx * p01[d])
                                  + wy * ((1.0f - wx) * p10[d] + wx * p11[d]);
            v[j] = rptr[d] + pos_val;
        }
    }

    __shared__ float smem[8];
    float sum = v[0] + v[1] + v[2] + v[3];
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
            smem[0] = w * (1.0f / float(kVEmbd));
    }
    __syncthreads();
    const float mean = smem[0];

    float var = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) {
        const float diff = v[j] - mean;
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
            smem[0] = rsqrtf(w * (1.0f / float(kVEmbd)) + kVLnEps);
    }
    __syncthreads();
    const float inv = smem[0];

#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) {
        const unsigned d = tid + j * 256u;
        rptr[d] = (v[j] - mean) * inv * pre_ln_w[d] + pre_ln_b[d];
    }
}

// LayerNorm over width=1024 writing BF16 (or F32 when dst_f32 != nullptr).
template <bool WriteBf16>
__global__ void vision_layernorm_kernel(
    const float* __restrict__ src,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_f32
) {
    const unsigned row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const float* rptr = src + std::size_t(row) * kVEmbd;

    float v[4];
    float sum = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) {
        const unsigned d = tid + j * 256u;
        v[j] = rptr[d];
        sum += v[j];
    }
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
            smem[0] = w * (1.0f / float(kVEmbd));
    }
    __syncthreads();
    const float mean = smem[0];

    float var = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) {
        const float diff = v[j] - mean;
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
            smem[0] = rsqrtf(w * (1.0f / float(kVEmbd)) + kVLnEps);
    }
    __syncthreads();
    const float inv = smem[0];

    if constexpr (WriteBf16) {
        __nv_bfloat16* out = dst_bf16 + std::size_t(row) * kVEmbd;
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned d = tid + j * 256u;
            out[d] = __float2bfloat16((v[j] - mean) * inv * weight[d] + bias[d]);
        }
    } else {
        float* out = dst_f32 + std::size_t(row) * kVEmbd;
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned d = tid + j * 256u;
            out[d] = (v[j] - mean) * inv * weight[d] + bias[d];
        }
    }
}

// Fused add_bias + 2D axial RoPE in place on Q or K ([n_pos, 16, 64]).
// Grid: n_pos blocks, Block: 256 threads (each thread handles 2 pairs = 4 floats,
// i.e. 16 heads * 16 pairs = 256 pairs for W-half + 256 pairs for H-half).
__global__ void vision_bias_rope2d_kernel(
    float* __restrict__ qk, const float* __restrict__ bias, unsigned grid_w
) {
    const unsigned row = blockIdx.x;
    const unsigned tid = threadIdx.x;  // 0..255
    const unsigned h = tid >> 4;       // 0..15
    const unsigned pair = tid & 15u;   // 0..15

    const float pw = (row == 0u) ? 0.0f : float(((row - 1u) % grid_w) + 1u);
    const float ph = (row == 0u) ? 0.0f : float(((row - 1u) / grid_w) + 1u);
    const float inv_freq = powf(kVRopeTheta, -2.0f * float(pair) / 32.0f);

    const unsigned base_d = h * kVHeadDim;
    float* ptr = qk + std::size_t(row) * kVEmbd + base_d;

    // First half [0..32): pos_w
    const unsigned d0 = 2u * pair;
    const float a0 = ptr[d0] + bias[base_d + d0];
    const float a1 = ptr[d0 + 1u] + bias[base_d + d0 + 1u];
    float sw, cw;
    sincosf(pw * inv_freq, &sw, &cw);
    ptr[d0] = a0 * cw - a1 * sw;
    ptr[d0 + 1u] = a0 * sw + a1 * cw;

    // Second half [32..64): pos_h
    const unsigned d1 = 32u + 2u * pair;
    const float b0 = ptr[d1] + bias[base_d + d1];
    const float b1 = ptr[d1 + 1u] + bias[base_d + d1 + 1u];
    float sh, ch;
    sincosf(ph * inv_freq, &sh, &ch);
    ptr[d1] = b0 * ch - b1 * sh;
    ptr[d1 + 1u] = b0 * sh + b1 * ch;
}

__global__ void vision_add_bias_kernel(
    float* __restrict__ x,
    const float* __restrict__ bias,
    std::size_t total,
    unsigned width
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total)
        x[idx] += bias[idx % width];
}

// Bidirectional multi-head FP32 FlashAttention-2 for head_dim = 64, 16 heads.
// Grid: dim3((n_pos + 3) / 4, 16), Block: 128 threads (4 warps, 1 warp/query token).
// Zero O(n_pos^2) global memory; exact FP32 online softmax matching CPU reference.
__global__ void vision_flash_attention_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out,
    unsigned n_pos
) {
    constexpr unsigned kWarps = 4u;
    constexpr unsigned kBc = 32u;
    constexpr float kScale = 0.125f;  // 1 / sqrt(64)

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned head = blockIdx.y;
    const unsigned q_row = blockIdx.x * kWarps + warp;
    const bool valid_q = (q_row < n_pos);

    __shared__ float sK[kBc][kVHeadDim];
    __shared__ float sV[kBc][kVHeadDim];
    __shared__ float sS[kWarps][kBc];

    float q0 = 0.0f, q1 = 0.0f;
    if (valid_q) {
        const float* qp = Q + (std::size_t(q_row) * kVHeads + head) * kVHeadDim;
        const float2 qv = reinterpret_cast<const float2*>(qp)[lane];
        q0 = qv.x * kScale;
        q1 = qv.y * kScale;
    }

    float o0 = 0.0f, o1 = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (unsigned tile_start = 0u; tile_start < n_pos; tile_start += kBc) {
        const unsigned tile_len = min(kBc, n_pos - tile_start);
        // Collaborative float2 load of K and V tiles: 128 threads load 32*32 = 1024
        // float2s
        // -> 8 iterations of 128 threads, 100% coalesced!
        for (unsigned idx = threadIdx.x; idx < tile_len * 32u; idx += 128u) {
            const unsigned j = idx >> 5;
            const unsigned f2 = idx & 31u;
            const std::size_t kv_off =
                (std::size_t(tile_start + j) * kVHeads + head) * kVHeadDim;
            const float2 kv = reinterpret_cast<const float2*>(K + kv_off)[f2];
            const float2 vv = reinterpret_cast<const float2*>(V + kv_off)[f2];
            sK[j][2u * f2] = kv.x;
            sK[j][2u * f2 + 1u] = kv.y;
            sV[j][2u * f2] = vv.x;
            sV[j][2u * f2 + 1u] = vv.y;
        }
        __syncthreads();

        if (valid_q) {
            float tile_max = -INFINITY;
            for (unsigned j = 0u; j < tile_len; ++j) {
                float dot = fmaf(q0, sK[j][2u * lane], q1 * sK[j][2u * lane + 1u]);
#pragma unroll
                for (unsigned off = 16u; off; off >>= 1u)
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                if (lane == 0u) {
                    sS[warp][j] = dot;
                    tile_max = fmaxf(tile_max, dot);
                }
            }
            tile_max = __shfl_sync(0xffffffffu, tile_max, 0);
            const float m_new = fmaxf(m_run, tile_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
            o0 *= alpha;
            o1 *= alpha;
            l_run *= alpha;

            // Compute exp(s - m_new) across the 32 lanes in parallel!
            const float p_lane =
                (lane < tile_len) ? expf(sS[warp][lane] - m_new) : 0.0f;
            float tile_l = p_lane;
#pragma unroll
            for (unsigned off = 16u; off; off >>= 1u)
                tile_l += __shfl_xor_sync(0xffffffffu, tile_l, off);
            l_run += tile_l;
            m_run = m_new;

            if (lane < tile_len)
                sS[warp][lane] = p_lane;
            __syncwarp();

            for (unsigned j = 0u; j < tile_len; ++j) {
                const float p = sS[warp][j];
                o0 = fmaf(p, sV[j][2u * lane], o0);
                o1 = fmaf(p, sV[j][2u * lane + 1u], o1);
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = 1.0f / l_run;
        float* op = out + (std::size_t(q_row) * kVHeads + head) * kVHeadDim;
        reinterpret_cast<float2*>(op)[lane] = make_float2(o0 * inv_l, o1 * inv_l);
    }
}

#if __CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__)
__device__ __forceinline__ std::uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    std::uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    std::uint32_t a0,
    std::uint32_t a1,
    std::uint32_t a2,
    std::uint32_t a3,
    std::uint32_t b0,
    std::uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0;
    (void)d1;
    (void)d2;
    (void)d3;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

// Ampere+ BF16 Tensor Core bidirectional FlashAttention-2 (FP32 accumulation & softmax)
// for head_dim = 64, 16 heads.
// Grid: dim3((n_pos + 63) / 64, 16), Block: 128 threads (4 warps, 16 query rows/warp).
// Uses only 9 KiB SMEM and keeps Q, P, and O 100% in registers (zero P SMEM
// round-trip).
__global__ void vision_flash_attention_bf16_mma_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out,
    unsigned n_pos
) {
    constexpr unsigned kBr = 64u;
    constexpr unsigned kBc = 32u;
    constexpr float kScale = 0.125f;  // 1 / sqrt(64)

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned g = lane >> 2;  // 0..7
    const unsigned t = lane & 3u;  // 0..3
    const unsigned head = blockIdx.y;
    const unsigned q_base = blockIdx.x * kBr + warp * 16u;
    const unsigned r0 = q_base + g;
    const unsigned r1 = q_base + g + 8u;

    // Load warp's 16x64 Q tile directly into BF16 m16k16 A-fragments (4 k-steps of 16).
    std::uint32_t q_frag[4][4];
#pragma unroll
    for (unsigned ks = 0u; ks < 4u; ++ks) {
        const unsigned k0 = ks * 16u + 2u * t;
        const unsigned k1 = k0 + 8u;
        if (r0 < n_pos) {
            const float* qp0 = Q + (std::size_t(r0) * kVHeads + head) * kVHeadDim;
            q_frag[ks][0] = pack_bf16x2(qp0[k0] * kScale, qp0[k0 + 1u] * kScale);
            q_frag[ks][2] = pack_bf16x2(qp0[k1] * kScale, qp0[k1 + 1u] * kScale);
        } else {
            q_frag[ks][0] = 0u;
            q_frag[ks][2] = 0u;
        }
        if (r1 < n_pos) {
            const float* qp1 = Q + (std::size_t(r1) * kVHeads + head) * kVHeadDim;
            q_frag[ks][1] = pack_bf16x2(qp1[k0] * kScale, qp1[k0 + 1u] * kScale);
            q_frag[ks][3] = pack_bf16x2(qp1[k1] * kScale, qp1[k1 + 1u] * kScale);
        } else {
            q_frag[ks][1] = 0u;
            q_frag[ks][3] = 0u;
        }
    }

    // sK: [32][64] BF16 (as [32][32] uint32_t, padded to 34 to eliminate bank
    // conflicts) sVt: [64][32] BF16 transposed (as [64][16] uint32_t, padded to 18)
    __shared__ std::uint32_t sK[kBc][34];
    __shared__ std::uint32_t sVt[kVHeadDim][18];

    // FP32 output accumulator O[16][64]: 8 tiles of n=8, 4 floats/thread each.
    float o[8][4];
#pragma unroll
    for (unsigned nt = 0u; nt < 8u; ++nt) {
        o[nt][0] = 0.0f;
        o[nt][1] = 0.0f;
        o[nt][2] = 0.0f;
        o[nt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    for (unsigned tile_start = 0u; tile_start < n_pos; tile_start += kBc) {
        const unsigned tile_len = min(kBc, n_pos - tile_start);
        // Load K[32][64] into sK (1024 uint32_t = 8 per thread across 128 threads).
        for (unsigned idx = threadIdx.x; idx < kBc * 32u; idx += 128u) {
            const unsigned j = idx >> 5;
            const unsigned d2 = idx & 31u;
            if (j < tile_len) {
                const float* kp =
                    K + (std::size_t(tile_start + j) * kVHeads + head) * kVHeadDim;
                const float2 kv = reinterpret_cast<const float2*>(kp)[d2];
                sK[j][d2] = pack_bf16x2(kv.x, kv.y);
            } else {
                sK[j][d2] = 0u;
            }
        }
        // Load V[32][64] transposed into sVt[64][16] (pack consecutive j=2*j2, 2*j2+1).
        for (unsigned idx = threadIdx.x; idx < kVHeadDim * 16u; idx += 128u) {
            const unsigned d = idx >> 4;
            const unsigned j2 = idx & 15u;
            const unsigned j0 = 2u * j2;
            const unsigned j1 = j0 + 1u;
            const float v0 =
                (j0 < tile_len)
                    ? V[(std::size_t(tile_start + j0) * kVHeads + head) * kVHeadDim + d]
                    : 0.0f;
            const float v1 =
                (j1 < tile_len)
                    ? V[(std::size_t(tile_start + j1) * kVHeads + head) * kVHeadDim + d]
                    : 0.0f;
            sVt[d][j2] = pack_bf16x2(v0, v1);
        }
        __syncthreads();

        // 1. S[16][32] = Q[16][64] @ K[32][64]^T across 4 n=8 tiles.
        float s[4][4];
#pragma unroll
        for (unsigned nt = 0u; nt < 4u; ++nt) {
            s[nt][0] = 0.0f;
            s[nt][1] = 0.0f;
            s[nt][2] = 0.0f;
            s[nt][3] = 0.0f;
            const unsigned k_row = nt * 8u + g;
#pragma unroll
            for (unsigned ks = 0u; ks < 4u; ++ks) {
                const std::uint32_t b0 = sK[k_row][ks * 8u + t];
                const std::uint32_t b1 = sK[k_row][ks * 8u + t + 4u];
                mma_m16n8k16_bf16_f32(
                    s[nt][0],
                    s[nt][1],
                    s[nt][2],
                    s[nt][3],
                    q_frag[ks][0],
                    q_frag[ks][1],
                    q_frag[ks][2],
                    q_frag[ks][3],
                    b0,
                    b1
                );
            }
            // Mask out-of-range tail columns on the final tile.
            if (tile_len < kBc) {
                const unsigned c0 = nt * 8u + 2u * t;
                const unsigned c1 = c0 + 1u;
                if (c0 >= tile_len) {
                    s[nt][0] = -INFINITY;
                    s[nt][2] = -INFINITY;
                }
                if (c1 >= tile_len) {
                    s[nt][1] = -INFINITY;
                    s[nt][3] = -INFINITY;
                }
            }
        }

        // 2. Online softmax across 4 threads per row (only 2 warp shuffles!).
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (unsigned nt = 0u; nt < 4u; ++nt) {
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float m0_new = fmaxf(m0, tm0);
        const float m1_new = fmaxf(m1, tm1);
        const float a0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - m0_new);
        const float a1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - m1_new);
#pragma unroll
        for (unsigned nt = 0u; nt < 8u; ++nt) {
            o[nt][0] *= a0;
            o[nt][1] *= a0;
            o[nt][2] *= a1;
            o[nt][3] *= a1;
        }
        l0 *= a0;
        l1 *= a1;
        m0 = m0_new;
        m1 = m1_new;

        float tl0 = 0.0f, tl1 = 0.0f;
        std::uint32_t p_frag[2][4];
#pragma unroll
        for (unsigned nt = 0u; nt < 4u; ++nt) {
            const float p00 = expf(s[nt][0] - m0);
            const float p01 = expf(s[nt][1] - m0);
            const float p10 = expf(s[nt][2] - m1);
            const float p11 = expf(s[nt][3] - m1);
            tl0 += p00 + p01;
            tl1 += p10 + p11;
            const unsigned ks = nt >> 1;
            const unsigned sub = (nt & 1u) * 2u;
            p_frag[ks][sub + 0u] = pack_bf16x2(p00, p01);
            p_frag[ks][sub + 1u] = pack_bf16x2(p10, p11);
        }
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l0 += tl0;
        l1 += tl1;

        // 3. O[16][64] += P[16][32] @ V[32][64] across 8 n=8 tiles x 2 k=16 steps.
#pragma unroll
        for (unsigned nt = 0u; nt < 8u; ++nt) {
            const unsigned d = nt * 8u + g;
#pragma unroll
            for (unsigned ks = 0u; ks < 2u; ++ks) {
                const std::uint32_t b0 = sVt[d][ks * 8u + t];
                const std::uint32_t b1 = sVt[d][ks * 8u + t + 4u];
                mma_m16n8k16_bf16_f32(
                    o[nt][0],
                    o[nt][1],
                    o[nt][2],
                    o[nt][3],
                    p_frag[ks][0],
                    p_frag[ks][1],
                    p_frag[ks][2],
                    p_frag[ks][3],
                    b0,
                    b1
                );
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    if (r0 < n_pos) {
        float* op0 = out + (std::size_t(r0) * kVHeads + head) * kVHeadDim;
#pragma unroll
        for (unsigned nt = 0u; nt < 8u; ++nt) {
            const unsigned c = nt * 8u + 2u * t;
            op0[c] = o[nt][0] * inv_l0;
            op0[c + 1u] = o[nt][1] * inv_l0;
        }
    }
    if (r1 < n_pos) {
        float* op1 = out + (std::size_t(r1) * kVHeads + head) * kVHeadDim;
#pragma unroll
        for (unsigned nt = 0u; nt < 8u; ++nt) {
            const unsigned c = nt * 8u + 2u * t;
            op1[c] = o[nt][2] * inv_l1;
            op1[c + 1u] = o[nt][3] * inv_l1;
        }
    }
}
#endif

__global__ void vision_f32_to_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n)
        dst[idx] = __float2bfloat16(src[idx]);
}

__global__ void vision_bias_layerscale_res_kernel(
    float* __restrict__ cur,
    const float* __restrict__ proj,
    const float* __restrict__ bias,
    const float* __restrict__ ls,
    std::size_t total
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        const unsigned d = unsigned(idx & (kVEmbd - 1u));
        cur[idx] += (proj[idx] + bias[d]) * ls[d];
    }
}

template <bool WriteBf16, bool HasBias>
__global__ void vision_gelu_erf_kernel(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_f32,
    std::size_t total,
    unsigned width
) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        const float v = HasBias ? (src[idx] + bias[idx % width]) : src[idx];
        const float g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
        if constexpr (WriteBf16)
            dst_bf16[idx] = __float2bfloat16(g);
        else
            dst_f32[idx] = g;
    }
}

// 2x2 spatial merge dropping CLS row 0, writing directly to BF16 or F32.
template <bool WriteBf16>
__global__ void vision_spatial_merge_kernel(
    const float* __restrict__ cur,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_f32,
    unsigned grid_w,
    unsigned merged_w,
    unsigned n_tokens
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(n_tokens) * (4u * kVEmbd);
    if (idx >= total)
        return;
    const unsigned tok = unsigned(idx / (4u * kVEmbd));
    const unsigned rem = unsigned(idx % (4u * kVEmbd));
    const unsigned quad = rem / kVEmbd;  // 0..3
    const unsigned d = rem % kVEmbd;
    const unsigned by = tok / merged_w;
    const unsigned bx = tok % merged_w;
    const unsigned py = 2u * by + (quad >> 1);
    const unsigned px = 2u * bx + (quad & 1u);
    const unsigned src_row = py * grid_w + px + 1u;
    const float val = cur[std::size_t(src_row) * kVEmbd + d];
    if constexpr (WriteBf16)
        dst_bf16[idx] = __float2bfloat16(val);
    else
        dst_f32[idx] = val;
}

// Dequantize raw GGUF weight matrix (Q8_0, BF16, F16, or F32) into contiguous
// BF16 or F32 [out, in] on GPU.
template <bool WriteBf16>
__global__ void vision_dequant_q8_0_kernel(
    const unsigned char* __restrict__ raw,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_f32,
    std::size_t n_blocks
) {
    const std::size_t elem = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t blk = elem >> 5;
    if (blk >= n_blocks)
        return;
    const unsigned lane = unsigned(elem & 31u);
    const unsigned char* bp = raw + blk * 34u;
    __half d_h;
    memcpy(&d_h, bp, sizeof(d_h));
    const float val =
        __half2float(d_h) * float(reinterpret_cast<const signed char*>(bp + 2u)[lane]);
    if constexpr (WriteBf16)
        dst_bf16[elem] = __float2bfloat16(val);
    else
        dst_f32[elem] = val;
}

template <bool WriteBf16>
__global__ void vision_convert_f16_kernel(
    const __half* __restrict__ raw,
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_f32,
    std::size_t n
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float v = __half2float(raw[idx]);
        if constexpr (WriteBf16)
            dst_bf16[idx] = __float2bfloat16(v);
        else
            dst_f32[idx] = v;
    }
}

__global__ void vision_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ raw, float* __restrict__ dst_f32, std::size_t n
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n)
        dst_f32[idx] = __bfloat162float(raw[idx]);
}

inline bool supported_vision_type(std::uint32_t t) noexcept {
    // 0=F32, 1=F16, 8=Q8_0, 30=BF16
    return t == 0u || t == 1u || t == 8u || t == 30u;
}

inline std::size_t align256(std::size_t n) noexcept {
    return (n + 255u) & ~std::size_t(255u);
}

inline bool run_inkling_vision_gpu(
    DeviceWorkspace& ws,
    const kadan::InklingVisionEncodeDesc& desc,
    const std::atomic_bool& cancel,
    const std::atomic_bool& failed
) {
    auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
    if (desc.grid_w == 0 || desc.grid_h == 0 || (desc.grid_w & 1u) != 0
        || (desc.grid_h & 1u) != 0 || desc.blocks.size() != 23u)
        return false;
    if (!supported_vision_type(desc.mm1_w.ggml_type)
        || !supported_vision_type(desc.mm2_w.ggml_type))
        return false;
    std::size_t max_w_raw = std::max(desc.mm1_w.bytes, desc.mm2_w.bytes);
    for (const auto& b : desc.blocks) {
        if (!supported_vision_type(b.q_w.ggml_type)
            || !supported_vision_type(b.k_w.ggml_type)
            || !supported_vision_type(b.v_w.ggml_type)
            || !supported_vision_type(b.out_w.ggml_type)
            || !supported_vision_type(b.up_w.ggml_type)
            || !supported_vision_type(b.down_w.ggml_type))
            return false;
        max_w_raw = std::max({
            max_w_raw,
            b.q_w.bytes,
            b.k_w.bytes,
            b.v_w.bytes,
            b.out_w.bytes,
            b.up_w.bytes,
            b.down_w.bytes,
        });
    }

    const std::size_t n_patches = desc.grid_w * desc.grid_h;
    const std::size_t n_pos = n_patches + 1u;
    const std::size_t merged_w = desc.grid_w / 2u;
    const std::size_t merged_h = desc.grid_h / 2u;
    const std::size_t n_tokens = merged_w * merged_h;
    const bool use_bf16 = (arena.compute_major >= 8);
    const std::size_t w_elem_bytes = use_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);

    // Pack all immutable small F32 params + patch_embd + pos_embd into one flat H2D
    // blob.
    std::vector<float> param_blob;
    param_blob.reserve(2600000);
    auto push_span = [&](std::span<const float> s) -> std::size_t {
        while (param_blob.size() % 4u != 0u)
            param_blob.push_back(0.0f);
        const std::size_t off = param_blob.size();
        param_blob.insert(param_blob.end(), s.begin(), s.end());
        return off;
    };
    const std::size_t off_patch_embd = push_span(desc.patch_embd);
    const std::size_t off_pos_embd = push_span(desc.position_embd);
    const std::size_t off_cls = push_span(desc.class_embd);
    const std::size_t off_cls_pos = push_span(desc.class_pos_embd);
    const std::size_t off_pre_ln_w = push_span(desc.pre_ln_w);
    const std::size_t off_pre_ln_b = push_span(desc.pre_ln_b);

    struct BlockParamOffs {
        std::size_t ln1_w, ln1_b, ln2_w, ln2_b, ls1_w, ls2_w;
        std::size_t q_b, k_b, v_b, out_b, up_b, down_b;
    };

    std::array<BlockParamOffs, 23> b_offs{};
    for (std::size_t i = 0; i < 23u; ++i) {
        const auto& b = desc.blocks[i];
        b_offs[i] = {
            push_span(b.ln1_w),
            push_span(b.ln1_b),
            push_span(b.ln2_w),
            push_span(b.ln2_b),
            push_span(b.ls1_w),
            push_span(b.ls2_w),
            push_span(b.q_b),
            push_span(b.k_b),
            push_span(b.v_b),
            push_span(b.out_b),
            push_span(b.up_b),
            push_span(b.down_b),
        };
    }

    // Plan bounded scratch layout inside `arena` (zero persistent VRAM, zero
    // eviction!).
    std::size_t cursor = 0;
    auto alloc = [&](std::size_t bytes) -> std::size_t {
        const std::size_t off = align256(cursor);
        cursor = off + bytes;
        return off;
    };
    const std::size_t off_cur = alloc(n_pos * kVEmbd * sizeof(float));
    // work_a holds: pixels + patch_cols during patch embed, then Q/K/V (3*n_pos*1024),
    // or ffn_up (n_pos*4096), or mm1 (n_tokens*4096).
    const std::size_t pixels_bytes = desc.pixels.size() * sizeof(float);
    const std::size_t patch_cols_bytes = n_patches * kVPatchDim * sizeof(float);
    const std::size_t work_a_bytes = std::max({
        align256(pixels_bytes) + patch_cols_bytes,
        3u * n_pos * kVEmbd * sizeof(float),
        n_pos * kVFf * sizeof(float),
        n_tokens * kVFf * sizeof(float),
    });
    const std::size_t off_work_a = alloc(work_a_bytes);
    const std::size_t work_b_bytes =
        std::max(n_pos * kVEmbd, n_tokens * kVProjDim) * sizeof(float);
    const std::size_t off_work_b = alloc(work_b_bytes);
    const std::size_t off_act_w =
        alloc(std::max(n_pos * kVFf, n_tokens * kVFf) * w_elem_bytes);
    const std::size_t off_w_dense = alloc(std::size_t(kVFf) * kVFf * w_elem_bytes);
    const std::size_t off_w_raw = alloc(max_w_raw);
    const std::size_t off_params = alloc(param_blob.size() * sizeof(float));
    const std::size_t total_bytes = align256(cursor);

    if (total_bytes > arena.scratch_limit)
        return false;

    const void* old_arena_data = arena.data;
    ws.ensure(total_bytes);
    if (arena.data != old_arena_data)
        arena.invalidate_inkling_graph();

    cudaStream_t stream = arena.ensure_inkling_stream();
    checked(cublasSetStream(arena.blas, stream));

    auto* d_cur = arena.at<float>(off_cur);
    auto* d_work_a = arena.at<float>(off_work_a);
    auto* d_work_b = arena.at<float>(off_work_b);
    auto* d_act_bf16 = arena.at<__nv_bfloat16>(off_act_w);
    auto* d_act_f32 = arena.at<float>(off_act_w);
    auto* d_w_bf16 = arena.at<__nv_bfloat16>(off_w_dense);
    auto* d_w_f32 = arena.at<float>(off_w_dense);
    auto* d_w_raw = arena.at<unsigned char>(off_w_raw);
    auto* d_params = arena.at<float>(off_params);

    // Upload small params + pixels once.
    checked(cudaMemcpyAsync(
        d_params,
        param_blob.data(),
        param_blob.size() * sizeof(float),
        cudaMemcpyHostToDevice,
        stream
    ));
    auto* d_pixels = d_work_a;
    auto* d_patch_cols = arena.at<float>(off_work_a + align256(pixels_bytes));
    checked(cudaMemcpyAsync(
        d_pixels, desc.pixels.data(), pixels_bytes, cudaMemcpyHostToDevice, stream
    ));

    // 1. Patch extraction + conv2d GEMM + CLS/bilinear pos_embd + Pre-LayerNorm.
    vision_extract_patches_kernel<<<unsigned(n_patches), 256, 0, stream>>>(
        d_pixels, d_patch_cols, unsigned(desc.grid_w), unsigned(desc.grid_h)
    );
    checked(cudaGetLastError());
    {
        const float one = 1.0f, zero = 0.0f;
        checked(cublasSgemm(
            arena.blas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            int(kVEmbd),
            int(n_patches),
            int(kVPatchDim),
            &one,
            d_params + off_patch_embd,
            int(kVPatchDim),
            d_patch_cols,
            int(kVPatchDim),
            &zero,
            d_cur + kVEmbd,
            int(kVEmbd)
        ));
    }
    vision_pos_cls_pre_ln_kernel<<<unsigned(n_pos), 256, 0, stream>>>(
        d_cur,
        d_params + off_pos_embd,
        d_params + off_cls,
        d_params + off_cls_pos,
        d_params + off_pre_ln_w,
        d_params + off_pre_ln_b,
        unsigned(desc.grid_w),
        unsigned(desc.grid_h)
    );
    checked(cudaGetLastError());

    auto pinned = ws.host_staging(gguf_projection_staging_bytes);
    const std::size_t half_pinned = pinned.size() / 2u;
    std::byte* pinned_half[2] = {pinned.data(), pinned.data() + half_pinned};
    bool h2d_busy[2] = {false, false};
    unsigned stage_idx = 0u;
    // Ensure events exist on `arena` via ensure_inkling_copy_stream().
    (void)arena.ensure_inkling_copy_stream();

    auto run_gemm = [&](const kadan::InklingVisionMatrixDesc& mat,
                        unsigned rows,
                        float* dst_f32) {
        stop(cancel, failed);
        const std::size_t n_elems = mat.out * mat.in;
        if (mat.bytes <= half_pinned) {
            const unsigned p = stage_idx++ & 1u;
            if (h2d_busy[p]) {
                checked(cudaEventSynchronize(arena.inkling_h2d_ev[p]));
                h2d_busy[p] = false;
            }
            mat.read_raw(std::span<std::byte>(pinned_half[p], mat.bytes));
            checked(cudaMemcpyAsync(
                d_w_raw, pinned_half[p], mat.bytes, cudaMemcpyHostToDevice, stream
            ));
            checked(cudaEventRecord(arena.inkling_h2d_ev[p], stream));
            h2d_busy[p] = true;
        } else if (mat.bytes <= pinned.size()) {
            for (unsigned p = 0; p < 2u; ++p) {
                if (h2d_busy[p]) {
                    checked(cudaEventSynchronize(arena.inkling_h2d_ev[p]));
                    h2d_busy[p] = false;
                }
            }
            mat.read_raw(std::span<std::byte>(pinned.data(), mat.bytes));
            checked(cudaMemcpyAsync(
                d_w_raw, pinned.data(), mat.bytes, cudaMemcpyHostToDevice, stream
            ));
            checked(cudaEventRecord(arena.inkling_h2d_ev[0], stream));
            checked(cudaEventRecord(arena.inkling_h2d_ev[1], stream));
            h2d_busy[0] = true;
            h2d_busy[1] = true;
        } else {
            std::vector<std::byte> tmp(mat.bytes);
            mat.read_raw(tmp);
            checked(cudaMemcpyAsync(
                d_w_raw, tmp.data(), mat.bytes, cudaMemcpyHostToDevice, stream
            ));
            checked(cudaStreamSynchronize(stream));
        }

        const float one = 1.0f, zero = 0.0f;
        if (use_bf16) {
            const __nv_bfloat16* w_ptr = d_w_bf16;
            if (mat.ggml_type == 30u) {
                w_ptr = reinterpret_cast<const __nv_bfloat16*>(d_w_raw);
            } else if (mat.ggml_type == 8u) {
                vision_dequant_q8_0_kernel<true>
                    <<<unsigned((n_elems + 255u) / 256u), 256, 0, stream>>>(
                        d_w_raw, d_w_bf16, nullptr, n_elems / 32u
                    );
                checked(cudaGetLastError());
            } else if (mat.ggml_type == 1u) {
                vision_convert_f16_kernel<true>
                    <<<unsigned((n_elems + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<const __half*>(d_w_raw),
                        d_w_bf16,
                        nullptr,
                        n_elems
                    );
                checked(cudaGetLastError());
            } else {
                vision_f32_to_bf16_kernel<<<
                    unsigned((n_elems + 255u) / 256u),
                    256,
                    0,
                    stream>>>(
                    reinterpret_cast<const float*>(d_w_raw), d_w_bf16, n_elems
                );
                checked(cudaGetLastError());
            }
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
                CUBLAS_GEMM_DEFAULT
            ));
        } else {
            const float* w_ptr = d_w_f32;
            if (mat.ggml_type == 0u) {
                w_ptr = reinterpret_cast<const float*>(d_w_raw);
            } else if (mat.ggml_type == 8u) {
                vision_dequant_q8_0_kernel<false>
                    <<<unsigned((n_elems + 255u) / 256u), 256, 0, stream>>>(
                        d_w_raw, nullptr, d_w_f32, n_elems / 32u
                    );
                checked(cudaGetLastError());
            } else if (mat.ggml_type == 1u) {
                vision_convert_f16_kernel<false>
                    <<<unsigned((n_elems + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<const __half*>(d_w_raw),
                        nullptr,
                        d_w_f32,
                        n_elems
                    );
                checked(cudaGetLastError());
            } else {
                vision_bf16_to_f32_kernel<<<
                    unsigned((n_elems + 255u) / 256u),
                    256,
                    0,
                    stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(d_w_raw), d_w_f32, n_elems
                );
                checked(cudaGetLastError());
            }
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

    float* d_q = d_work_a;
    float* d_k = d_work_a + n_pos * kVEmbd;
    float* d_v = d_work_a + 2u * n_pos * kVEmbd;

    // 2. All 23 ViT encoder blocks, 100% on GPU.
    for (std::size_t i = 0; i < 23u; ++i) {
        stop(cancel, failed);
        const auto& b = desc.blocks[i];
        const auto& bo = b_offs[i];

        if (use_bf16) {
            vision_layernorm_kernel<true><<<unsigned(n_pos), 256, 0, stream>>>(
                d_cur, d_params + bo.ln1_w, d_params + bo.ln1_b, d_act_bf16, nullptr
            );
        } else {
            vision_layernorm_kernel<false><<<unsigned(n_pos), 256, 0, stream>>>(
                d_cur, d_params + bo.ln1_w, d_params + bo.ln1_b, nullptr, d_act_f32
            );
        }
        checked(cudaGetLastError());

        run_gemm(b.q_w, unsigned(n_pos), d_q);
        vision_bias_rope2d_kernel<<<unsigned(n_pos), 256, 0, stream>>>(
            d_q, d_params + bo.q_b, unsigned(desc.grid_w)
        );
        checked(cudaGetLastError());

        run_gemm(b.k_w, unsigned(n_pos), d_k);
        vision_bias_rope2d_kernel<<<unsigned(n_pos), 256, 0, stream>>>(
            d_k, d_params + bo.k_b, unsigned(desc.grid_w)
        );
        checked(cudaGetLastError());

        run_gemm(b.v_w, unsigned(n_pos), d_v);
        vision_add_bias_kernel<<<
            unsigned((n_pos * kVEmbd + 255u) / 256u),
            256,
            0,
            stream>>>(d_v, d_params + bo.v_b, n_pos * kVEmbd, kVEmbd);
        checked(cudaGetLastError());

        if (use_bf16) {
            vision_flash_attention_bf16_mma_kernel<<<
                dim3(unsigned((n_pos + 63u) / 64u), kVHeads),
                128,
                0,
                stream>>>(d_q, d_k, d_v, d_work_b, unsigned(n_pos));
        } else {
            vision_flash_attention_kernel<<<
                dim3(unsigned((n_pos + 3u) / 4u), kVHeads),
                128,
                0,
                stream>>>(d_q, d_k, d_v, d_work_b, unsigned(n_pos));
        }
        checked(cudaGetLastError());

        if (use_bf16) {
            vision_f32_to_bf16_kernel<<<
                unsigned((n_pos * kVEmbd + 255u) / 256u),
                256,
                0,
                stream>>>(d_work_b, d_act_bf16, n_pos * kVEmbd);
            checked(cudaGetLastError());
        } else {
            checked(cudaMemcpyAsync(
                d_act_f32,
                d_work_b,
                n_pos * kVEmbd * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
        }
        run_gemm(b.out_w, unsigned(n_pos), d_work_b);
        vision_bias_layerscale_res_kernel<<<
            unsigned((n_pos * kVEmbd + 255u) / 256u),
            256,
            0,
            stream>>>(
            d_cur, d_work_b, d_params + bo.out_b, d_params + bo.ls1_w, n_pos * kVEmbd
        );
        checked(cudaGetLastError());

        if (use_bf16) {
            vision_layernorm_kernel<true><<<unsigned(n_pos), 256, 0, stream>>>(
                d_cur, d_params + bo.ln2_w, d_params + bo.ln2_b, d_act_bf16, nullptr
            );
        } else {
            vision_layernorm_kernel<false><<<unsigned(n_pos), 256, 0, stream>>>(
                d_cur, d_params + bo.ln2_w, d_params + bo.ln2_b, nullptr, d_act_f32
            );
        }
        checked(cudaGetLastError());

        run_gemm(b.up_w, unsigned(n_pos), d_work_a);
        if (use_bf16) {
            vision_gelu_erf_kernel<true, true>
                <<<unsigned((n_pos * kVFf + 255u) / 256u), 256, 0, stream>>>(
                    d_work_a,
                    d_params + bo.up_b,
                    d_act_bf16,
                    nullptr,
                    n_pos * kVFf,
                    kVFf
                );
        } else {
            vision_gelu_erf_kernel<false, true>
                <<<unsigned((n_pos * kVFf + 255u) / 256u), 256, 0, stream>>>(
                    d_work_a, d_params + bo.up_b, nullptr, d_act_f32, n_pos * kVFf, kVFf
                );
        }
        checked(cudaGetLastError());

        run_gemm(b.down_w, unsigned(n_pos), d_work_b);
        vision_bias_layerscale_res_kernel<<<
            unsigned((n_pos * kVEmbd + 255u) / 256u),
            256,
            0,
            stream>>>(
            d_cur, d_work_b, d_params + bo.down_b, d_params + bo.ls2_w, n_pos * kVEmbd
        );
        checked(cudaGetLastError());
    }

    // 3. 2x2 spatial merge -> mm.1 -> GELU(erf) -> mm.2 -> D2H output.
    const std::size_t merge_elems = n_tokens * (4u * kVEmbd);
    if (use_bf16) {
        vision_spatial_merge_kernel<true>
            <<<unsigned((merge_elems + 255u) / 256u), 256, 0, stream>>>(
                d_cur,
                d_act_bf16,
                nullptr,
                unsigned(desc.grid_w),
                unsigned(merged_w),
                unsigned(n_tokens)
            );
    } else {
        vision_spatial_merge_kernel<false>
            <<<unsigned((merge_elems + 255u) / 256u), 256, 0, stream>>>(
                d_cur,
                nullptr,
                d_act_f32,
                unsigned(desc.grid_w),
                unsigned(merged_w),
                unsigned(n_tokens)
            );
    }
    checked(cudaGetLastError());

    run_gemm(desc.mm1_w, unsigned(n_tokens), d_work_a);
    if (use_bf16) {
        vision_gelu_erf_kernel<true, false>
            <<<unsigned((n_tokens * kVFf + 255u) / 256u), 256, 0, stream>>>(
                d_work_a, nullptr, d_act_bf16, nullptr, n_tokens * kVFf, kVFf
            );
    } else {
        vision_gelu_erf_kernel<false, false>
            <<<unsigned((n_tokens * kVFf + 255u) / 256u), 256, 0, stream>>>(
                d_work_a, nullptr, nullptr, d_act_f32, n_tokens * kVFf, kVFf
            );
    }
    checked(cudaGetLastError());

    run_gemm(desc.mm2_w, unsigned(n_tokens), d_work_b);

    const std::size_t out_bytes = n_tokens * kVProjDim * sizeof(float);
    require(desc.output.size() == n_tokens * kVProjDim, "inkling2v_projected_shape");
    checked(cudaMemcpyAsync(
        desc.output.data(), d_work_b, out_bytes, cudaMemcpyDeviceToHost, stream
    ));
    checked(cudaStreamSynchronize(stream));
    checked(cublasSetStream(arena.blas, nullptr));
    return true;
}

}  // namespace inkling_vision_gpu_detail
