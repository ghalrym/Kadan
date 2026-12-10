#pragma once

// Official Thinking Machines Inkling 2 Mini DSpark (`mtp.safetensors`) CUDA
// kernels and device helpers. Included inside `namespace inkling_gpu_detail`
// from `inkling_gpu.cuh`.
//
// Mathematical contract (verified against Thinking Machines `mtp_config` and
// llama.cpp PR #32218):
// - Target hidden-state taps at logical visits [5, 23, 41, 48] (48 = post-output_norm).
// - Per-layer context mix: row r=0..2 of softmax(fuse_weight[4,4]) -> rms_norm *
//   layers.{r}.dflare_norm -> k_proj_ctx / v_proj_ctx -> k_norm_ctx -> NeoX RoPE
//   (theta=1e6) -> FP16 KV cache (layers 0,2 SWA W=1024 ring 2048; layer 1 full).
// - Markov context state: row r=3 of softmax(fuse_weight[4,4]) -> rms_norm *
//   markov_head.dflare_norm -> f_rnn(pos0 - 1).
// - Draft block [anchor, mask_embed, ..., mask_embed] (B = 1 + n_draft <= 8):
//   3 dense GQA (24/8 heads, d=128) + SwiGLU (9216) layers with non-causal
//   block-uniform attention over [ctx_kv(anchor window) || block_kv(0..B-1)].
// - Final norm `norm.weight` -> shared `output.weight` (uncapped base logits)
//   -> rank-256 autoregressive RNN Markov head with load-time folded
//   `markov_w2 = output.weight @ hidden_out.weight`, `markov_w2_b = output.weight @
//   hidden_out.bias`, followed by softcap 30*tanh((base + bias)/30).
// - Lossless Leviathan rejection sampling on GPU (full-softmax penalty-free)
//   and host-verified Leviathan rejection sampling (when penalties/filters run),
//   plus exact greedy parity for temperature == 0.

using M = kadan::InklingMtpGeometry;

constexpr std::uint64_t kInklingMtpKvKeyBase = 0x494E4B0000000100ULL;
constexpr std::uint64_t kInklingMtpWeightsKey = 0x494E4B0000000200ULL;
constexpr std::uint64_t kInklingMtpParamsKey = 0x494E4B0000000201ULL;
constexpr std::uint64_t kInklingMtpStateKey = 0x494E4B0000000300ULL;
constexpr std::uint64_t kInklingMtpBoundaryKeyBase = 0x494E4B0000000310ULL;

__device__ inline float mtp_bf16_to_f32(std::uint16_t bits) {
    return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

__device__ inline std::uint16_t mtp_f32_to_bf16(float x) {
    const unsigned bits = __float_as_uint(x);
    // Round-to-nearest-even for normal/subnormal; preserve NaN payload bit.
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    const unsigned lsb = (bits >> 16) & 1u;
    const unsigned rounded = bits + 0x7fffu + lsb;
    return static_cast<std::uint16_t>(rounded >> 16);
}

// ============================================================================
// Load-time validation, Q8_0 SoA quantization, and output.weight folding
// ============================================================================

__global__ void mtp_bf16_validate_kernel(
    const std::uint16_t* __restrict__ src, std::size_t count, unsigned* __restrict__ bad
) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        if (!isfinite(mtp_bf16_to_f32(src[i])))
            atomicOr(bad, 1u);
    }
}

// One warp per 32-element block: validates BF16 finiteness and packs into
// 32B-aligned SoA Q8_0 matching `inkling_matvec_kernel<kWKindQ8_0, ...>` and
// `launch_dense_mma_q8`.
__global__ void mtp_bf16_to_q8_soa_validate_kernel(
    const std::uint16_t* __restrict__ src,
    unsigned char* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    std::size_t total_blocks,
    unsigned* __restrict__ bad
) {
    const std::size_t blk =
        (std::size_t(blockIdx.x) * (blockDim.x / 32u)) + (threadIdx.x >> 5);
    if (blk >= total_blocks)
        return;
    const unsigned lane = threadIdx.x & 31u;
    const float v = mtp_bf16_to_f32(src[blk * 32u + lane]);
    if (!isfinite(v))
        atomicOr(bad, 1u);
    float amax = fabsf(v);
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    dst_qs[blk * 32u + lane] = static_cast<unsigned char>(static_cast<signed char>(q));
    if (lane == 0u)
        dst_scales[blk] = __float2half_rn(d);
}

__global__ void mtp_f32_to_q8_soa_validate_kernel(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    std::size_t total_blocks,
    unsigned* __restrict__ bad
) {
    const std::size_t blk =
        (std::size_t(blockIdx.x) * (blockDim.x / 32u)) + (threadIdx.x >> 5);
    if (blk >= total_blocks)
        return;
    const unsigned lane = threadIdx.x & 31u;
    const float v = src[blk * 32u + lane];
    if (!isfinite(v))
        atomicOr(bad, 1u);
    float amax = fabsf(v);
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    dst_qs[blk * 32u + lane] = static_cast<unsigned char>(static_cast<signed char>(q));
    if (lane == 0u)
        dst_scales[blk] = __float2half_rn(d);
}

__global__ void mtp_f32_to_bf16_validate_kernel(
    const float* __restrict__ src,
    std::uint16_t* __restrict__ dst,
    std::size_t count,
    unsigned* __restrict__ bad
) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float v = src[i];
        if (!isfinite(v))
            atomicOr(bad, 1u);
        dst[i] = mtp_f32_to_bf16(v);
    }
}

// Dequantizes a contiguous slice [first_row .. first_row + row_count) of
// Inkling's chunked `output.weight` into F32 [row_count, 2304] for exact
// load-time folding `markov_w2 = output.weight @ hidden_out.weight`.
template <int Kind>
__global__ void mtp_dequant_output_slice_f32_kernel(
    const OutputChunkDesc* __restrict__ chunks,
    unsigned n_chunks,
    std::size_t qs_row_bytes,
    unsigned first_row,
    unsigned row_count,
    float* __restrict__ dst_f32
) {
    constexpr unsigned n_blocks = G::n_embd >> 5;  // 72
    const std::size_t blk_global =
        (std::size_t(blockIdx.x) * (blockDim.x / 32u)) + (threadIdx.x >> 5);
    const std::size_t total_blocks = std::size_t(row_count) * n_blocks;
    if (blk_global >= total_blocks)
        return;
    const unsigned local_r = static_cast<unsigned>(blk_global / n_blocks);
    const unsigned b = static_cast<unsigned>(blk_global % n_blocks);
    const unsigned col = first_row + local_r;
    const unsigned lane = threadIdx.x & 31u;

    unsigned lo = 0u, hi = n_chunks;
    while (hi - lo > 1u) {
        const unsigned mid = (lo + hi) >> 1;
        if (chunks[mid].first_row <= col)
            lo = mid;
        else
            hi = mid;
    }
    const OutputChunkDesc ch = chunks[lo];
    const unsigned lr = col - ch.first_row;
    const unsigned char* wrow = ch.qs + std::size_t(lr) * qs_row_bytes;

    float val = 0.0f;
    if constexpr (Kind == kWKindF32) {
        val = reinterpret_cast<const float*>(wrow)[b * 32u + lane];
    } else if constexpr (Kind == kWKindQ8_0) {
        const float d = __half2float(ch.scales[std::size_t(lr) * n_blocks + b]);
        const signed char q = static_cast<signed char>(wrow[b * 32u + lane]);
        val = d * float(q);
    } else {
        const float d = __half2float(ch.scales[std::size_t(lr) * n_blocks + b]);
        const unsigned byte = wrow[b * 16u + (lane & 15u)];
        const unsigned idx = (lane < 16u) ? (byte & 15u) : (byte >> 4);
        val = d * float(static_cast<signed char>(iq4nl_u8(idx)));
    }
    dst_f32[std::size_t(local_r) * G::n_embd + b * 32u + lane] = val;
}

// ============================================================================
// Multi-row BF16 linear projection (with optional bias) for rnn_proj and
// optional BF16 drafter mode (`HIKARI_INKLING_MTP_BF16=1`).
// ============================================================================

template <unsigned kMaxRows>
__global__ void mtp_matvec_bf16_kernel(
    const std::uint16_t* __restrict__ w,  // [out_dim, in_dim] BF16
    const float* __restrict__ bias,       // [out_dim] optional
    const float* __restrict__ x,          // [rows, in_dim] F32
    float* __restrict__ out,              // [rows, out_dim] F32
    unsigned in_dim,
    unsigned out_dim,
    unsigned rows
) {
    const unsigned warp = threadIdx.x >> 5;  // 0..3
    const unsigned lane = threadIdx.x & 31u;
    const unsigned o = blockIdx.x * 4u + warp;
    if (o >= out_dim)
        return;

    const std::uint16_t* wrow = w + std::size_t(o) * in_dim;
    const auto* wrow4 = reinterpret_cast<const uint4*>(wrow);  // 8 BF16 per load
    const unsigned vec_n = in_dim >> 3;

    float sum[kMaxRows];
#pragma unroll
    for (unsigned r = 0u; r < kMaxRows; ++r)
        sum[r] = 0.0f;

    for (unsigned v = lane; v < vec_n; v += 32u) {
        const uint4 packed = __ldcs(wrow4 + v);
        const float w0 =
            mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.x & 0xffffu));
        const float w1 = mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.x >> 16));
        const float w2 =
            mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.y & 0xffffu));
        const float w3 = mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.y >> 16));
        const float w4 =
            mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.z & 0xffffu));
        const float w5 = mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.z >> 16));
        const float w6 =
            mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.w & 0xffffu));
        const float w7 = mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.w >> 16));
        const unsigned base = v << 3;
        for (unsigned r = 0u; r < rows; ++r) {
            const float* xr = x + std::size_t(r) * in_dim + base;
            const float4 a = *reinterpret_cast<const float4*>(xr);
            const float4 b = *reinterpret_cast<const float4*>(xr + 4);
            sum[r] = fmaf(w0, a.x, fmaf(w1, a.y, fmaf(w2, a.z, fmaf(w3, a.w, sum[r]))));
            sum[r] = fmaf(w4, b.x, fmaf(w5, b.y, fmaf(w6, b.z, fmaf(w7, b.w, sum[r]))));
        }
    }

    const float bval = bias ? bias[o] : 0.0f;
    for (unsigned r = 0u; r < rows; ++r) {
        float acc = sum[r];
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0u)
            out[std::size_t(r) * out_dim + o] = acc + bval;
    }
}

// ============================================================================
// Multi-row LM head projection (reads output.weight ONCE for up to 8 rows).
// ApplySoftcap == false: DSpark base logits (softcap applied after Markov bias).
// ApplySoftcap == true:  Inkling target stochastic verification logits.
// ============================================================================

template <int Kind, bool ApplySoftcap, unsigned kMaxRows = 8u>
__global__ void inkling_output_logits_multi_kernel(
    const OutputChunkDesc* __restrict__ chunks,
    unsigned n_chunks,
    const Q8Block* __restrict__ x_q8,  // [rows, 72]
    const float* __restrict__ x_f32,   // [rows, 2304]
    std::size_t qs_row_bytes,
    unsigned out_dim,
    unsigned rows,
    float* __restrict__ out_logits  // [rows, out_dim]
) {
    constexpr unsigned n_blocks = G::n_embd >> 5;  // 72
    __shared__ Q8Block s_x[Kind != kWKindF32 ? (kMaxRows * n_blocks) : 1];
    if constexpr (Kind != kWKindF32)
        load_q8_shared(x_q8, s_x, rows * n_blocks);

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;

    auto find_chunk_idx = [&](unsigned col) -> unsigned {
        unsigned lo = 0u, hi = n_chunks;
        while (hi - lo > 1u) {
            const unsigned mid = (lo + hi) >> 1;
            if (chunks[mid].first_row <= col)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    };

    const unsigned stride = gridDim.x * 8u;
    for (unsigned col = blockIdx.x * 8u + warp; col < out_dim; col += stride) {
        const OutputChunkDesc ch = chunks[find_chunk_idx(col)];
        const unsigned lr = col - ch.first_row;
        const unsigned char* wrow = ch.qs + std::size_t(lr) * qs_row_bytes;
        float sum[kMaxRows];
#pragma unroll
        for (unsigned r = 0u; r < kMaxRows; ++r)
            sum[r] = 0.0f;

        if constexpr (Kind == kWKindF32) {
            const auto* wf = reinterpret_cast<const float4*>(wrow);
            for (unsigned v = lane; v < (G::n_embd >> 2); v += 32u) {
                const float4 w = __ldcs(wf + v);
                for (unsigned r = 0u; r < rows; ++r) {
                    const float4 x = reinterpret_cast<const float4*>(
                        x_f32 + std::size_t(r) * G::n_embd
                    )[v];
                    sum[r] = fmaf(
                        w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, sum[r])))
                    );
                }
            }
        } else {
            const __half* sc = ch.scales + std::size_t(lr) * n_blocks;
            for (unsigned b = lane; b < n_blocks; b += 32u) {
                const float wd = __half2float(__ldcs(sc + b));
                if constexpr (Kind == kWKindIQ4_NL) {
                    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(wrow) + b);
                    const int32_t wl0 = iq4nl_unpack4(v.x);
                    const int32_t wl1 = iq4nl_unpack4(v.y);
                    const int32_t wl2 = iq4nl_unpack4(v.z);
                    const int32_t wl3 = iq4nl_unpack4(v.w);
                    const int32_t wh0 = iq4nl_unpack4(v.x >> 4);
                    const int32_t wh1 = iq4nl_unpack4(v.y >> 4);
                    const int32_t wh2 = iq4nl_unpack4(v.z >> 4);
                    const int32_t wh3 = iq4nl_unpack4(v.w >> 4);
                    for (unsigned r = 0u; r < rows; ++r) {
                        const Q8Block& xb = s_x[r * n_blocks + b];
                        int32_t a = __dp4a(wl0, xb.qs[0], 0);
                        a = __dp4a(wl1, xb.qs[1], a);
                        a = __dp4a(wl2, xb.qs[2], a);
                        a = __dp4a(wl3, xb.qs[3], a);
                        a = __dp4a(wh0, xb.qs[4], a);
                        a = __dp4a(wh1, xb.qs[5], a);
                        a = __dp4a(wh2, xb.qs[6], a);
                        a = __dp4a(wh3, xb.qs[7], a);
                        sum[r] += wd * xb.d * float(a);
                    }
                } else {
                    const uint4 v0 =
                        __ldcs(reinterpret_cast<const uint4*>(wrow) + b * 2u);
                    const uint4 v1 =
                        __ldcs(reinterpret_cast<const uint4*>(wrow) + b * 2u + 1u);
                    for (unsigned r = 0u; r < rows; ++r) {
                        const Q8Block& xb = s_x[r * n_blocks + b];
                        int32_t a = __dp4a(static_cast<int32_t>(v0.x), xb.qs[0], 0);
                        a = __dp4a(static_cast<int32_t>(v0.y), xb.qs[1], a);
                        a = __dp4a(static_cast<int32_t>(v0.z), xb.qs[2], a);
                        a = __dp4a(static_cast<int32_t>(v0.w), xb.qs[3], a);
                        a = __dp4a(static_cast<int32_t>(v1.x), xb.qs[4], a);
                        a = __dp4a(static_cast<int32_t>(v1.y), xb.qs[5], a);
                        a = __dp4a(static_cast<int32_t>(v1.z), xb.qs[6], a);
                        a = __dp4a(static_cast<int32_t>(v1.w), xb.qs[7], a);
                        sum[r] += wd * xb.d * float(a);
                    }
                }
            }
        }

        for (unsigned r = 0u; r < rows; ++r) {
            float raw = sum[r];
#pragma unroll
            for (unsigned off = 16; off; off >>= 1)
                raw += __shfl_down_sync(0xffffffffu, raw, off);
            if (lane == 0u) {
                if constexpr (ApplySoftcap) {
                    raw = kFinalSoftcap * tanhf(raw * (1.0f / kFinalSoftcap));
                }
                out_logits[std::size_t(r) * out_dim + col] = raw;
            }
        }
    }
}

// ============================================================================
// Context feature fusion, NeoX RoPE, KV store, and block-uniform attention
// ============================================================================

// Computes `rms_norm(sum_{t=0..3} alpha[t] * tap_t[row], eps=1e-6) * dflare_norm`
// and optionally fuses Q8 quantization for downstream Q8_0 projections.
// Grid: rows CTAs, Block: 256 threads.
__global__ void mtp_fuse_rmsnorm_kernel(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    float a0,
    float a1,
    float a2,
    float a3,
    const float* __restrict__ norm_w,
    float* __restrict__ dst_f32,
    Q8Block* __restrict__ dst_q8,
    unsigned src_row_offset = 0u
) {
    __shared__ float s_red[8];
    const unsigned r = blockIdx.x;
    const unsigned sr = r + src_row_offset;
    const std::size_t s_off = std::size_t(sr) * M::n_embd;
    const std::size_t d_off = std::size_t(r) * M::n_embd;

    float vals[9];
    float sq = 0.0f;
#pragma unroll
    for (unsigned k = 0u; k < 9u; ++k) {
        const unsigned d = k * 256u + threadIdx.x;
        const float v = a0 * tap0[s_off + d] + a1 * tap1[s_off + d]
                        + a2 * tap2[s_off + d] + a3 * tap3[s_off + d];
        vals[k] = v;
        sq = fmaf(v, v, sq);
    }
    const float sum_sq = block_sum_256(sq, s_red);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / float(M::n_embd)) + M::rms_eps);

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
#pragma unroll
    for (unsigned k = 0u; k < 9u; ++k) {
        const unsigned d = k * 256u + threadIdx.x;
        const float out_v = vals[k] * inv_rms * norm_w[d];
        dst_f32[d_off + d] = out_v;
        if (dst_q8) {
            float amax = fabsf(out_v);
#pragma unroll
            for (unsigned off = 16; off; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float sc = amax * (1.0f / 127.0f);
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const int qi = max(-127, min(127, __float2int_rn(out_v * inv_sc)));
            const unsigned bv = static_cast<unsigned>(qi) & 0xffu;
            const unsigned b1 = __shfl_down_sync(0xffffffffu, bv, 1);
            const unsigned b2 = __shfl_down_sync(0xffffffffu, bv, 2);
            const unsigned b3 = __shfl_down_sync(0xffffffffu, bv, 3);
            const unsigned blk = (r * (M::n_embd >> 5)) + k * 8u + warp;
            if (lane == 0u)
                dst_q8[blk].d = sc;
            if ((lane & 3u) == 0u) {
                dst_q8[blk].qs[lane >> 2] =
                    static_cast<std::int32_t>(bv | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
        }
    }
}

// Per-head RMSNorm (128 dims) + NeoX half-split RoPE (theta=1e6) + FP16 KV store
// for injected context tokens. Grid: dim3(8, rows), Block: 128 threads.
__global__ void mtp_ctx_kv_norm_rope_store_kernel(
    const float* __restrict__ k_in,      // [rows, 8, 128]
    const float* __restrict__ v_in,      // [rows, 8, 128]
    const float* __restrict__ k_norm_w,  // [128]
    unsigned base_pos,
    bool is_swa,
    unsigned ring_cap,
    __half* __restrict__ dst_k,  // [ring_cap, 1024]
    __half* __restrict__ dst_v   // [ring_cap, 1024]
) {
    __shared__ float s_red[4];
    __shared__ float s_k[M::head_dim];
    const unsigned h = blockIdx.x;
    const unsigned r = blockIdx.y;
    const unsigned t = threadIdx.x;  // 0..127

    const std::size_t src_idx = (std::size_t(r) * M::n_kv_heads + h) * M::head_dim + t;
    const float kv = k_in[src_idx];
    const float vv = v_in[src_idx];

    const float sum_sq = block_sum_128(kv * kv, s_red);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / float(M::head_dim)) + M::rms_eps);
    s_k[t] = kv * inv_rms * k_norm_w[t];
    __syncthreads();

    const unsigned half = M::head_dim >> 1;  // 64
    const unsigned pair = t < half ? t : (t - half);
    const double inv_freq =
        pow(double(M::rope_theta), -double(2u * pair) / double(M::head_dim));
    const double angle = double(base_pos + r) * inv_freq;
    const float c = static_cast<float>(cos(angle));
    const float s = static_cast<float>(sin(angle));
    const float k_rot = (t < half) ? (s_k[pair] * c - s_k[pair + half] * s)
                                   : (s_k[pair] * s + s_k[pair + half] * c);

    const unsigned pos = base_pos + r;
    const unsigned slot = is_swa ? (pos % ring_cap) : pos;
    const std::size_t dst_idx =
        std::size_t(slot) * M::n_embd_k_gqa + std::size_t(h) * M::head_dim + t;
    dst_k[dst_idx] = __float2half_rn(k_rot);
    dst_v[dst_idx] = __float2half_rn(vv);
}

// Builds block input [anchor_emb, mask_embed, ..., mask_embed] ([B, 2304]).
// Grid: B CTAs, Block: 256 threads.
__global__ void mtp_build_block_input_kernel(
    const float* __restrict__ anchor_emb,  // [2304]
    const float* __restrict__ mask_embed,  // [2304]
    float* __restrict__ dst                // [B, 2304]
) {
    const unsigned r = blockIdx.x;
    const float* src = (r == 0u) ? anchor_emb : mask_embed;
    float* out = dst + std::size_t(r) * M::n_embd;
    for (unsigned d = threadIdx.x; d < M::n_embd; d += 256u)
        out[d] = src[d];
}

// In-place per-head RMSNorm + NeoX RoPE for draft block Q [B, 24, 128] and
// K_blk [B, 8, 128]. Grid: dim3(32, B), Block: 128 threads.
__global__ void mtp_block_qk_norm_rope_kernel(
    float* __restrict__ q_buf,         // [B, 24, 128]
    float* __restrict__ k_buf,         // [B, 8, 128]
    const float* __restrict__ q_norm,  // [128]
    const float* __restrict__ k_norm,  // [128]
    unsigned pos0
) {
    __shared__ float s_red[4];
    __shared__ float s_v[M::head_dim];
    const unsigned h_all = blockIdx.x;  // 0..23 -> Q, 24..31 -> K
    const unsigned r = blockIdx.y;
    const unsigned t = threadIdx.x;
    const bool is_q = h_all < M::n_heads;
    const unsigned h = is_q ? h_all : (h_all - M::n_heads);
    float* ptr = is_q ? (q_buf + (std::size_t(r) * M::n_heads + h) * M::head_dim)
                      : (k_buf + (std::size_t(r) * M::n_kv_heads + h) * M::head_dim);
    const float* nw = is_q ? q_norm : k_norm;

    const float v = ptr[t];
    const float sum_sq = block_sum_128(v * v, s_red);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / float(M::head_dim)) + M::rms_eps);
    s_v[t] = v * inv_rms * nw[t];
    __syncthreads();

    const unsigned half = M::head_dim >> 1;
    const unsigned pair = t < half ? t : (t - half);
    const double inv_freq =
        pow(double(M::rope_theta), -double(2u * pair) / double(M::head_dim));
    const double angle = double(pos0 + r) * inv_freq;
    const float c = static_cast<float>(cos(angle));
    const float s = static_cast<float>(sin(angle));
    ptr[t] = (t < half) ? (s_v[pair] * c - s_v[pair + half] * s)
                        : (s_v[pair] * s + s_v[pair + half] * c);
}

// Non-causal block-uniform GQA attention for DSpark draft block:
// Every block query r in [0..B-1] attends to:
//   - context KV positions p in [ctx_begin, pos0) (shared anchor window!)
//   - all B block positions j in [0..B-1] (non-causal within block!)
// Supports split-K when context is long: grid = dim3(24, B, splits), 128 threads
// (4 warps; each warp processes keys in stride-4, each lane owns 4 dims via float4).
__global__ void mtp_block_attn_split_kernel(
    const float* __restrict__ q,       // [B, 24, 128]
    const __half* __restrict__ ctx_k,  // [ring_cap, 1024]
    const __half* __restrict__ ctx_v,  // [ring_cap, 1024]
    const float* __restrict__ blk_k,   // [B, 8, 128]
    const float* __restrict__ blk_v,   // [B, 8, 128]
    unsigned pos0,
    unsigned ctx_begin,
    bool is_swa,
    unsigned ring_cap,
    unsigned B,
    unsigned splits,
    float* __restrict__ out_direct,  // [B, 24, 128] (used when splits == 1)
    float* __restrict__ partials     // [B, 24, splits, 130] (used when splits > 1)
) {
    const unsigned qh = blockIdx.x;
    const unsigned r = blockIdx.y;
    const unsigned sp = blockIdx.z;
    const unsigned kvh = qh / (M::n_heads / M::n_kv_heads);  // 24 / 8 = 3
    const unsigned warp = threadIdx.x >> 5;                  // 0..3
    const unsigned lane = threadIdx.x & 31u;   // 0..31 -> dims [lane*4 .. lane*4+3]
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)

    const float4 qv = reinterpret_cast<const float4*>(
        q + (std::size_t(r) * M::n_heads + qh) * M::head_dim
    )[lane];

    const unsigned n_ctx = pos0 > ctx_begin ? (pos0 - ctx_begin) : 0u;
    const unsigned total_keys = n_ctx + B;
    const unsigned chunk = (total_keys + splits - 1u) / splits;
    const unsigned k_start = sp * chunk;
    const unsigned k_end = min(total_keys, k_start + chunk);

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (unsigned idx = k_start + warp; idx < k_end; idx += 4u) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (idx < n_ctx) {
            const unsigned p = ctx_begin + idx;
            const unsigned slot = is_swa ? (p % ring_cap) : p;
            const std::size_t base = std::size_t(slot) * M::n_embd_k_gqa
                                     + std::size_t(kvh) * M::head_dim + lane * 4u;
            const __half2 kh0 = *reinterpret_cast<const __half2*>(ctx_k + base);
            const __half2 kh1 = *reinterpret_cast<const __half2*>(ctx_k + base + 2u);
            const __half2 vh0 = *reinterpret_cast<const __half2*>(ctx_v + base);
            const __half2 vh1 = *reinterpret_cast<const __half2*>(ctx_v + base + 2u);
            const float2 kf0 = __half22float2(kh0);
            const float2 kf1 = __half22float2(kh1);
            const float2 vf0 = __half22float2(vh0);
            const float2 vf1 = __half22float2(vh1);
            k0 = kf0.x;
            k1 = kf0.y;
            k2 = kf1.x;
            k3 = kf1.y;
            v0 = vf0.x;
            v1 = vf0.y;
            v2 = vf1.x;
            v3 = vf1.y;
        } else {
            const unsigned bj = idx - n_ctx;
            const std::size_t base =
                (std::size_t(bj) * M::n_kv_heads + kvh) * M::head_dim + lane * 4u;
            const float4 kf = *reinterpret_cast<const float4*>(blk_k + base);
            const float4 vf = *reinterpret_cast<const float4*>(blk_v + base);
            k0 = kf.x;
            k1 = kf.y;
            k2 = kf.z;
            k3 = kf.w;
            v0 = vf.x;
            v1 = vf.y;
            v2 = vf.z;
            v3 = vf.w;
        }

        float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float score = dot * scale;

        if (score > m_w) {
            const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - score);
            l_w = l_w * alpha + 1.0f;
            o0 = o0 * alpha + v0;
            o1 = o1 * alpha + v1;
            o2 = o2 * alpha + v2;
            o3 = o3 * alpha + v3;
            m_w = score;
        } else {
            const float w = expf(score - m_w);
            l_w += w;
            o0 = fmaf(w, v0, o0);
            o1 = fmaf(w, v1, o1);
            o2 = fmaf(w, v2, o2);
            o3 = fmaf(w, v3, o3);
        }
    }

    // Merge the 4 warps in shared memory.
    __shared__ float sm[4];
    __shared__ float sl[4];
    __shared__ float so[4][M::head_dim];
    if (lane == 0u) {
        sm[warp] = m_w;
        sl[warp] = l_w;
    }
    so[warp][lane * 4u + 0u] = o0;
    so[warp][lane * 4u + 1u] = o1;
    so[warp][lane * 4u + 2u] = o2;
    so[warp][lane * 4u + 3u] = o3;
    __syncthreads();

    if (warp == 0u) {
        const float m_all = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float w0 = (sm[0] == -INFINITY) ? 0.0f : expf(sm[0] - m_all);
        float w1 = (sm[1] == -INFINITY) ? 0.0f : expf(sm[1] - m_all);
        float w2 = (sm[2] == -INFINITY) ? 0.0f : expf(sm[2] - m_all);
        float w3 = (sm[3] == -INFINITY) ? 0.0f : expf(sm[3] - m_all);
        const float l_all = w0 * sl[0] + w1 * sl[1] + w2 * sl[2] + w3 * sl[3];

        float out4[4];
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            const unsigned d = lane * 4u + j;
            out4[j] = w0 * so[0][d] + w1 * so[1][d] + w2 * so[2][d] + w3 * so[3][d];
        }
        if (splits == 1u) {
            const float inv_l = l_all > 0.0f ? (1.0f / l_all) : 0.0f;
            float* dst = out_direct + (std::size_t(r) * M::n_heads + qh) * M::head_dim;
            reinterpret_cast<float4*>(dst)[lane] = make_float4(
                out4[0] * inv_l, out4[1] * inv_l, out4[2] * inv_l, out4[3] * inv_l
            );
        } else {
            const std::size_t p_off =
                ((std::size_t(r) * M::n_heads + qh) * splits + sp) * (M::head_dim + 4u);
            reinterpret_cast<float4*>(partials + p_off)[lane] =
                make_float4(out4[0], out4[1], out4[2], out4[3]);
            if (lane == 0u) {
                partials[p_off + M::head_dim] = m_all;
                partials[p_off + M::head_dim + 1u] = l_all;
            }
        }
    }
}

// Reduces split-K attention partials into out [B, 24, 128].
// Grid: dim3(24, B), Block: 128 threads.
__global__ void mtp_block_attn_reduce_kernel(
    const float* __restrict__ partials, unsigned splits, float* __restrict__ out
) {
    const unsigned qh = blockIdx.x;
    const unsigned r = blockIdx.y;
    const unsigned d = threadIdx.x;  // 0..127
    const std::size_t head_base = (std::size_t(r) * M::n_heads + qh) * splits;

    float m_max = -INFINITY;
    for (unsigned sp = 0u; sp < splits; ++sp) {
        const float ms = partials[(head_base + sp) * (M::head_dim + 4u) + M::head_dim];
        m_max = fmaxf(m_max, ms);
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (unsigned sp = 0u; sp < splits; ++sp) {
        const std::size_t off = (head_base + sp) * (M::head_dim + 4u);
        const float ms = partials[off + M::head_dim];
        if (ms == -INFINITY)
            continue;
        const float w = expf(ms - m_max);
        l_sum += w * partials[off + M::head_dim + 1u];
        acc = fmaf(w, partials[off + d], acc);
    }
    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    out[(std::size_t(r) * M::n_heads + qh) * M::head_dim + d] = acc * inv_l;
}

// Fused residual add `dst[i] = a[i] + b[i]` + RMSNorm(2304) + optional Q8 store.
// Grid: rows CTAs, Block: 256 threads.
__global__ void mtp_add_rmsnorm_2304_kernel(
    float* __restrict__ resid,         // in/out: resid += addend
    const float* __restrict__ addend,  // [rows, 2304]
    const float* __restrict__ norm_w,  // [2304] (optional: if null, only resid +=
                                       // addend)
    float* __restrict__ normed_out,    // [rows, 2304]
    Q8Block* __restrict__ dst_q8,
    unsigned row_offset = 0u
) {
    __shared__ float s_red[8];
    const unsigned r = blockIdx.x;
    const std::size_t r_off = std::size_t(r + row_offset) * M::n_embd;
    const std::size_t d_off = std::size_t(r) * M::n_embd;

    float vals[9];
    float sq = 0.0f;
#pragma unroll
    for (unsigned k = 0u; k < 9u; ++k) {
        const unsigned d = k * 256u + threadIdx.x;
        const float v =
            addend ? (resid[r_off + d] + addend[r_off + d]) : resid[r_off + d];
        if (addend)
            resid[r_off + d] = v;
        vals[k] = v;
        sq = fmaf(v, v, sq);
    }
    if (!norm_w || !normed_out)
        return;

    const float sum_sq = block_sum_256(sq, s_red);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / float(M::n_embd)) + M::rms_eps);
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
#pragma unroll
    for (unsigned k = 0u; k < 9u; ++k) {
        const unsigned d = k * 256u + threadIdx.x;
        const float out_v = vals[k] * inv_rms * norm_w[d];
        normed_out[d_off + d] = out_v;
        if (dst_q8) {
            float amax = fabsf(out_v);
#pragma unroll
            for (unsigned off = 16; off; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float sc = amax * (1.0f / 127.0f);
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const int qi = max(-127, min(127, __float2int_rn(out_v * inv_sc)));
            const unsigned bv = static_cast<unsigned>(qi) & 0xffu;
            const unsigned b1 = __shfl_down_sync(0xffffffffu, bv, 1);
            const unsigned b2 = __shfl_down_sync(0xffffffffu, bv, 2);
            const unsigned b3 = __shfl_down_sync(0xffffffffu, bv, 3);
            const unsigned blk = (r * (M::n_embd >> 5)) + k * 8u + warp;
            if (lane == 0u)
                dst_q8[blk].d = sc;
            if ((lane & 3u) == 0u) {
                dst_q8[blk].qs[lane >> 2] =
                    static_cast<std::int32_t>(bv | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
        }
    }
}

// SwiGLU(gate, up) = (gate / (1 + exp(-gate))) * up, with optional fused Q8 store.
// One warp per 32-element block; 8 blocks per 256-thread CTA.
__global__ void mtp_swiglu_q8_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out_f32,
    Q8Block* __restrict__ out_q8,
    std::size_t total_blocks
) {
    const std::size_t blk =
        (std::size_t(blockIdx.x) * (blockDim.x / 32u)) + (threadIdx.x >> 5);
    if (blk >= total_blocks)
        return;
    const unsigned lane = threadIdx.x & 31u;
    const std::size_t idx = blk * 32u + lane;
    const float g = gate[idx];
    const float val = (g / (1.0f + expf(-g))) * up[idx];
    if (out_f32)
        out_f32[idx] = val;
    if (out_q8) {
        float amax = fabsf(val);
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float sc = amax * (1.0f / 127.0f);
        const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(val * inv_sc)));
        const unsigned bv = static_cast<unsigned>(qi) & 0xffu;
        const unsigned b1 = __shfl_down_sync(0xffffffffu, bv, 1);
        const unsigned b2 = __shfl_down_sync(0xffffffffu, bv, 2);
        const unsigned b3 = __shfl_down_sync(0xffffffffu, bv, 3);
        if (lane == 0u)
            out_q8[blk].d = sc;
        if ((lane & 3u) == 0u) {
            out_q8[blk].qs[lane >> 2] =
                static_cast<std::int32_t>(bv | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
}

// ============================================================================
// Autoregressive Rank-256 Markov RNN Head & GPU Full-Softmax Sampling
// ============================================================================

struct MtpDrawUniforms {
    float draft_u[M::max_draft_tokens];  // uniform in [0, 1) for draft draw d=0..6
    float
        accept_u[M::max_draft_tokens];  // uniform in [0, 1) for Leviathan accept i=0..6
    float bonus_u;                      // uniform in [0, 1) for residual/bonus draw
};

struct MtpVerifyOut {
    unsigned accepted;
    unsigned next_token;
    unsigned nonfinite;
    unsigned pad;
};

// Packs `joint_in[5120] = [rnn_state(256) | markov_w1[prev](256) | h_norm[d](2304) |
// f_rnn(2304)]`. Grid: 1 CTA, Block: 256 threads.
__global__ void mtp_markov_pack_joint_kernel(
    const float* __restrict__ rnn_state,          // [256]
    const std::uint16_t* __restrict__ markov_w1,  // [n_vocab_unpadded, 256] BF16
    const unsigned* __restrict__ prev_tok,        // [1]
    const float* __restrict__ h_norm_d,           // [2304]
    const float* __restrict__ f_rnn,              // [2304]
    float* __restrict__ joint_in                  // [5120]
) {
    const unsigned t = threadIdx.x;  // 0..255
    const unsigned prev = prev_tok[0];
    joint_in[t] = rnn_state[t];
    joint_in[256u + t] = (prev < M::n_vocab_unpadded)
                             ? mtp_bf16_to_f32(markov_w1[std::size_t(prev) * 256u + t])
                             : 0.0f;
#pragma unroll
    for (unsigned k = 0u; k < 9u; ++k) {
        const unsigned d = k * 256u + t;
        joint_in[512u + d] = h_norm_d[d];
        joint_in[2816u + d] = f_rnn[d];
    }
}

// Updates `rnn_state[256]` and produces `markov[256]` (+ fused Q8Block[8]).
// Grid: 1 CTA, Block: 256 threads.
__global__ void mtp_markov_rnn_update_kernel(
    const float* __restrict__ joint_out,  // [768]
    float* __restrict__ rnn_state,        // [256]
    float* __restrict__ markov_f32,       // [256]
    Q8Block* __restrict__ markov_q8       // [8] (optional)
) {
    const unsigned t = threadIdx.x;  // 0..255
    const float gate = 1.0f / (1.0f + expf(-joint_out[t]));
    const float cand = tanhf(joint_out[256u + t]);
    const float prev_s = rnn_state[t];
    rnn_state[t] = cand + gate * (prev_s - cand);
    const float mv = tanhf(joint_out[512u + t]);
    markov_f32[t] = mv;
    if (markov_q8) {
        const unsigned warp = t >> 5;
        const unsigned lane = t & 31u;
        float amax = fabsf(mv);
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float sc = amax * (1.0f / 127.0f);
        const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(mv * inv_sc)));
        const unsigned bv = static_cast<unsigned>(qi) & 0xffu;
        const unsigned b1 = __shfl_down_sync(0xffffffffu, bv, 1);
        const unsigned b2 = __shfl_down_sync(0xffffffffu, bv, 2);
        const unsigned b3 = __shfl_down_sync(0xffffffffu, bv, 3);
        if (lane == 0u)
            markov_q8[warp].d = sc;
        if ((lane & 3u) == 0u) {
            markov_q8[warp].qs[lane >> 2] =
                static_cast<std::int32_t>(bv | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
}

// Persistent fused Markov bias + base_logits + softcap(30) + greedy argmax OR
// stochastic logits+max stage1. Grid: 256 CTAs, Block: 256 threads (8 warps).
template <bool IsQ8, bool GreedyOnly>
__global__ void mtp_markov_logits_stage1_kernel(
    const unsigned char* __restrict__ w2_qs,  // Q8: [V, 256] int8; BF16: [V, 256] u16
    const __half* __restrict__ w2_scales,     // Q8: [V, 8] half; BF16: null
    const float* __restrict__ w2_bias,        // [V]
    const float* __restrict__ base_logits_d,  // [V]
    const Q8Block* __restrict__ markov_q8,    // [8]
    const float* __restrict__ markov_f32,     // [256]
    unsigned vocab_size,
    float inv_temp,
    float* __restrict__ out_logits,  // [V] (written when !GreedyOnly)
    float* __restrict__ p_val,       // [256]
    unsigned* __restrict__ p_idx,    // [256]
    unsigned* __restrict__ p_bad     // [256]
) {
    __shared__ Q8Block s_mq8[8];
    __shared__ float s_mf32[256];
    __shared__ float sv[8];
    __shared__ unsigned si[8];
    __shared__ unsigned sb[8];
    if constexpr (IsQ8) {
        if (threadIdx.x < 8u)
            s_mq8[threadIdx.x] = markov_q8[threadIdx.x];
    } else {
        s_mf32[threadIdx.x] = markov_f32[threadIdx.x];
    }
    __syncthreads();

    const unsigned warp = threadIdx.x >> 5;   // 0..7
    const unsigned lane = threadIdx.x & 31u;  // 0..31

    float bv = -INFINITY;
    unsigned bi = 0xffffffffu;
    unsigned bad = 0u;

    const unsigned stride = gridDim.x * 8u;
    for (unsigned col = blockIdx.x * 8u + warp; col < vocab_size; col += stride) {
        float dot = 0.0f;
        if constexpr (IsQ8) {
            // 256 dims = 8 blocks of 32; 4 lanes per block -> 32 lanes cover all 8
            // blocks!
            const unsigned b = lane >> 2;    // 0..7
            const unsigned sub = lane & 3u;  // 0..3 (8 int8 per lane)
            const unsigned char* wrow = w2_qs + std::size_t(col) * 256u;
            const __half* sc = w2_scales + std::size_t(col) * 8u;
            const float wd = __half2float(__ldcs(sc + b));
            const uint2 p = __ldcs(reinterpret_cast<const uint2*>(wrow) + b * 4u + sub);
            const Q8Block& xb = s_mq8[b];
            int32_t a = __dp4a(static_cast<int32_t>(p.x), xb.qs[sub * 2u], 0);
            a = __dp4a(static_cast<int32_t>(p.y), xb.qs[sub * 2u + 1u], a);
            dot = wd * xb.d * float(a);
        } else {
            // 256 BF16 = 32 uint4 (8 BF16 per lane) -> 1 uint4 per lane!
            const auto* wrow = reinterpret_cast<const uint4*>(
                reinterpret_cast<const std::uint16_t*>(w2_qs) + std::size_t(col) * 256u
            );
            const uint4 packed = __ldcs(wrow + lane);
            const unsigned base = lane * 8u;
            dot = fmaf(
                mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.x & 0xffffu)),
                s_mf32[base + 0u],
                dot
            );
            dot = fmaf(
                mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.x >> 16)),
                s_mf32[base + 1u],
                dot
            );
            dot = fmaf(
                mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.y & 0xffffu)),
                s_mf32[base + 2u],
                dot
            );
            dot = fmaf(
                mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.y >> 16)),
                s_mf32[base + 3u],
                dot
            );
            dot = fmaf(
                mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.z & 0xffffu)),
                s_mf32[base + 4u],
                dot
            );
            dot = fmaf(
                mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.z >> 16)),
                s_mf32[base + 5u],
                dot
            );
            dot = fmaf(
                mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.w & 0xffffu)),
                s_mf32[base + 6u],
                dot
            );
            dot = fmaf(
                mtp_bf16_to_f32(static_cast<std::uint16_t>(packed.w >> 16)),
                s_mf32[base + 7u],
                dot
            );
        }

#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);

        if (lane == 0u) {
            const float raw = base_logits_d[col] + dot + w2_bias[col];
            const float logit = kFinalSoftcap * tanhf(raw * (1.0f / kFinalSoftcap));
            if (!isfinite(logit)) {
                bad = 1u;
            } else {
                if constexpr (GreedyOnly) {
                    if (bi == 0xffffffffu || logit > bv || (logit == bv && col < bi)) {
                        bv = logit;
                        bi = col;
                    }
                } else {
                    const float scaled = logit * inv_temp;
                    out_logits[col] = scaled;
                    if (bi == 0xffffffffu || scaled > bv) {
                        bv = scaled;
                        bi = col;
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        sv[warp] = bv;
        si[warp] = bi;
        sb[warp] = bad;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
        float v = threadIdx.x < 8u ? sv[threadIdx.x] : -INFINITY;
        unsigned idx = threadIdx.x < 8u ? si[threadIdx.x] : 0xffffffffu;
        unsigned b = threadIdx.x < 8u ? sb[threadIdx.x] : 0u;
#pragma unroll
        for (unsigned off = 4; off; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const unsigned oi = __shfl_down_sync(0xffffffffu, idx, off);
            const unsigned ob = __shfl_down_sync(0xffffffffu, b, off);
            argmax_merge(v, idx, b, ov, oi, ob);
        }
        if (threadIdx.x == 0u) {
            p_val[blockIdx.x] = v;
            p_idx[blockIdx.x] = idx;
            p_bad[blockIdx.x] = b;
        }
    }
}

// Stage 2 for greedy draft draw: writes winning token into draft_tokens[d] and
// prev_tok[0]. Grid: 1 CTA, Block: 256 threads.
__global__ void mtp_markov_greedy_stage2_kernel(
    const float* __restrict__ p_val,
    const unsigned* __restrict__ p_idx,
    const unsigned* __restrict__ p_bad,
    unsigned* __restrict__ draft_tokens,
    unsigned* __restrict__ prev_tok,
    unsigned* __restrict__ nonfinite_flag,
    unsigned draft_idx
) {
    const unsigned t = threadIdx.x;
    float v = p_val[t];
    unsigned idx = p_idx[t];
    unsigned b = p_bad[t];
    __shared__ float sv[8];
    __shared__ unsigned si[8];
    __shared__ unsigned sb[8];
#pragma unroll
    for (unsigned sh = 16; sh; sh >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, v, sh);
        const unsigned oi = __shfl_down_sync(0xffffffffu, idx, sh);
        const unsigned ob = __shfl_down_sync(0xffffffffu, b, sh);
        argmax_merge(v, idx, b, ov, oi, ob);
    }
    if ((t & 31u) == 0u) {
        sv[t >> 5] = v;
        si[t >> 5] = idx;
        sb[t >> 5] = b;
    }
    __syncthreads();
    if (t < 32u) {
        v = t < 8u ? sv[t] : -INFINITY;
        idx = t < 8u ? si[t] : 0xffffffffu;
        b = t < 8u ? sb[t] : 0u;
#pragma unroll
        for (unsigned sh = 4; sh; sh >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, sh);
            const unsigned oi = __shfl_down_sync(0xffffffffu, idx, sh);
            const unsigned ob = __shfl_down_sync(0xffffffffu, b, sh);
            argmax_merge(v, idx, b, ov, oi, ob);
        }
        if (t == 0u) {
            if (b)
                atomicOr(nonfinite_flag, 1u);
            const unsigned tok = (idx < M::n_vocab_unpadded) ? idx : 0u;
            draft_tokens[draft_idx] = tok;
            prev_tok[0] = tok;
        }
    }
}

struct MtpSampleControl {
    float max_val;
    float inv_z;
    float rem_target;
    unsigned win_cta;
    unsigned nonfinite;
};

// Reduces p_val[256]/p_bad[256] -> ctrl->max_val / ctrl->nonfinite.
// Grid: 1 CTA, Block: 256 threads.
__global__ void mtp_reduce_max_256_kernel(
    const float* __restrict__ p_val,
    const unsigned* __restrict__ p_bad,
    MtpSampleControl* __restrict__ ctrl,
    unsigned* __restrict__ global_nonfinite
) {
    const unsigned t = threadIdx.x;
    float v = p_val[t];
    unsigned b = p_bad[t];
    __shared__ float sv[8];
    __shared__ unsigned sb[8];
#pragma unroll
    for (unsigned sh = 16; sh; sh >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, sh));
        b |= __shfl_down_sync(0xffffffffu, b, sh);
    }
    if ((t & 31u) == 0u) {
        sv[t >> 5] = v;
        sb[t >> 5] = b;
    }
    __syncthreads();
    if (t < 32u) {
        v = t < 8u ? sv[t] : -INFINITY;
        b = t < 8u ? sb[t] : 0u;
#pragma unroll
        for (unsigned sh = 4; sh; sh >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, sh));
            b |= __shfl_down_sync(0xffffffffu, b, sh);
        }
        if (t == 0u) {
            ctrl->max_val = v;
            ctrl->nonfinite = b;
            if (b && global_nonfinite)
                atomicOr(global_nonfinite, 1u);
        }
    }
}

// Computes contiguous CTA-partitioned exp(scaled - max_val) into `dst_probs`
// and writes each CTA's sum to `cta_sums[blockIdx.x]`.
// Grid: 256 CTAs, Block: 256 threads.
__global__ void mtp_softmax_exp_part_kernel(
    const float* __restrict__ scaled_logits,  // [V]
    const MtpSampleControl* __restrict__ ctrl,
    unsigned vocab_size,
    float* __restrict__ dst_probs,  // [V]
    float* __restrict__ cta_sums    // [256]
) {
    __shared__ float s_red[8];
    const unsigned chunk = (vocab_size + gridDim.x - 1u) / gridDim.x;
    const unsigned beg = blockIdx.x * chunk;
    const unsigned end = min(vocab_size, beg + chunk);
    const float mv = ctrl->max_val;

    float sum = 0.0f;
    for (unsigned i = beg + threadIdx.x; i < end; i += blockDim.x) {
        const float e = expf(scaled_logits[i] - mv);
        dst_probs[i] = e;
        sum += e;
    }
    const float total = block_sum_256(sum, s_red);
    if (threadIdx.x == 0u)
        cta_sums[blockIdx.x] = total;
}

// Scans 256 CTA sums, finds the winning CTA for uniform `u01`, and computes
// `inv_z = 1 / total_sum`. Grid: 1 CTA, Block: 256 threads.
__global__ void mtp_pick_cta_256_kernel(
    const float* __restrict__ cta_sums, float u01, MtpSampleControl* __restrict__ ctrl
) {
    __shared__ float vals[256];
    const unsigned t = threadIdx.x;
    vals[t] = cta_sums[t];
    __syncthreads();
    if (t == 0u) {
        double total = 0.0;
        for (unsigned i = 0u; i < 256u; ++i)
            total += double(vals[i]);
        ctrl->inv_z = (total > 0.0 && isfinite(total)) ? float(1.0 / total) : 0.0f;
        const double target = double(u01) * total;
        double acc = 0.0;
        unsigned win = 0u;
        double prev = 0.0;
        for (unsigned i = 0u; i < 256u; ++i) {
            if (vals[i] > 0.0f) {
                win = i;
                prev = acc;
            }
            acc += double(vals[i]);
            if (acc > target) {
                win = i;
                break;
            }
        }
        ctrl->win_cta = win;
        ctrl->rem_target = float(fmax(0.0, target - prev));
    }
}

// Normalizes `probs[0..V)` by `ctrl->inv_z` AND on `blockIdx.x == ctrl->win_cta`
// picks the exact inverse-CDF token from the winning CTA's contiguous slice.
// Grid: 256 CTAs, Block: 256 threads.
__global__ void mtp_normalize_and_sample_kernel(
    float* __restrict__ probs,  // [V]
    const MtpSampleControl* __restrict__ ctrl,
    unsigned vocab_size,
    unsigned* __restrict__ draft_tokens,  // [n_draft] (or single output ptr)
    float* __restrict__ draft_q_picked,   // [n_draft] (optional)
    unsigned* __restrict__ prev_tok,      // [1] (optional)
    unsigned out_idx
) {
    const unsigned chunk = (vocab_size + gridDim.x - 1u) / gridDim.x;
    const unsigned beg = blockIdx.x * chunk;
    const unsigned end = min(vocab_size, beg + chunk);
    const float inv_z = ctrl->inv_z;

    if (blockIdx.x == ctrl->win_cta) {
        __shared__ unsigned s_tok;
        __shared__ float s_prob;
        if (threadIdx.x == 0u) {
            double acc = 0.0;
            const double rem = double(ctrl->rem_target);
            unsigned chosen = beg < end ? beg : 0u;
            float chosen_e = beg < end ? probs[beg] : 0.0f;
            for (unsigned i = beg; i < end; ++i) {
                const float e = probs[i];
                if (e > 0.0f) {
                    chosen = i;
                    chosen_e = e;
                }
                acc += double(e);
                if (acc > rem) {
                    chosen = i;
                    chosen_e = e;
                    break;
                }
            }
            s_tok = chosen;
            s_prob = chosen_e * inv_z;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            draft_tokens[out_idx] = s_tok;
            if (draft_q_picked)
                draft_q_picked[out_idx] = s_prob;
            if (prev_tok)
                prev_tok[0] = s_tok;
        }
    }

    for (unsigned i = beg + threadIdx.x; i < end; i += blockDim.x)
        probs[i] *= inv_z;
}

// ============================================================================
// GPU Full-Softmax Leviathan Rejection Sampling Kernels
// ============================================================================

// Stage 1: max(target_logits[r, :] * inv_temp) + finiteness for all B rows.
// Grid: dim3(256, B), Block: 256 threads.
__global__ void mtp_target_max_multi_kernel(
    const float* __restrict__ target_logits,  // [B, V]
    unsigned vocab_size,
    float inv_temp,
    float* __restrict__ p_val,    // [B, 256]
    unsigned* __restrict__ p_bad  // [B, 256]
) {
    const unsigned r = blockIdx.y;
    const float* row = target_logits + std::size_t(r) * vocab_size;
    const unsigned chunk = (vocab_size + gridDim.x - 1u) / gridDim.x;
    const unsigned beg = blockIdx.x * chunk;
    const unsigned end = min(vocab_size, beg + chunk);

    float mv = -INFINITY;
    unsigned bad = 0u;
    for (unsigned i = beg + threadIdx.x; i < end; i += blockDim.x) {
        const float v = row[i];
        if (!isfinite(v))
            bad = 1u;
        else
            mv = fmaxf(mv, v * inv_temp);
    }

    __shared__ float sv[8];
    __shared__ unsigned sb[8];
#pragma unroll
    for (unsigned off = 16; off; off >>= 1) {
        mv = fmaxf(mv, __shfl_down_sync(0xffffffffu, mv, off));
        bad |= __shfl_down_sync(0xffffffffu, bad, off);
    }
    if ((threadIdx.x & 31u) == 0u) {
        sv[threadIdx.x >> 5] = mv;
        sb[threadIdx.x >> 5] = bad;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
        float v = threadIdx.x < 8u ? sv[threadIdx.x] : -INFINITY;
        unsigned b = threadIdx.x < 8u ? sb[threadIdx.x] : 0u;
#pragma unroll
        for (unsigned off = 4; off; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
            b |= __shfl_down_sync(0xffffffffu, b, off);
        }
        if (threadIdx.x == 0u) {
            p_val[r * 256u + blockIdx.x] = v;
            p_bad[r * 256u + blockIdx.x] = b;
        }
    }
}

// Reduces [B, 256] max/bad -> row_max[B] + nonfinite. Grid: B CTAs, Block: 256 threads.
__global__ void mtp_target_max_reduce_kernel(
    const float* __restrict__ p_val,
    const unsigned* __restrict__ p_bad,
    float* __restrict__ row_max,
    unsigned* __restrict__ nonfinite_flag
) {
    const unsigned r = blockIdx.x;
    const unsigned t = threadIdx.x;
    float v = p_val[r * 256u + t];
    unsigned b = p_bad[r * 256u + t];
    __shared__ float sv[8];
    __shared__ unsigned sb[8];
#pragma unroll
    for (unsigned off = 16; off; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        b |= __shfl_down_sync(0xffffffffu, b, off);
    }
    if ((t & 31u) == 0u) {
        sv[t >> 5] = v;
        sb[t >> 5] = b;
    }
    __syncthreads();
    if (t < 32u) {
        v = t < 8u ? sv[t] : -INFINITY;
        b = t < 8u ? sb[t] : 0u;
#pragma unroll
        for (unsigned off = 4; off; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
            b |= __shfl_down_sync(0xffffffffu, b, off);
        }
        if (t == 0u) {
            row_max[r] = v;
            if (b)
                atomicOr(nonfinite_flag, 1u);
        }
    }
}

// In-place exp(target_logits[r, i] * inv_temp - row_max[r]) + CTA sums [B, 256].
// Grid: dim3(256, B), Block: 256 threads.
__global__ void mtp_target_exp_multi_kernel(
    float* __restrict__ target_logits,  // [B, V] in/out -> unnormalized exp
    const float* __restrict__ row_max,  // [B]
    unsigned vocab_size,
    float inv_temp,
    float* __restrict__ cta_sums  // [B, 256]
) {
    __shared__ float s_red[8];
    const unsigned r = blockIdx.y;
    float* row = target_logits + std::size_t(r) * vocab_size;
    const unsigned chunk = (vocab_size + gridDim.x - 1u) / gridDim.x;
    const unsigned beg = blockIdx.x * chunk;
    const unsigned end = min(vocab_size, beg + chunk);
    const float mv = row_max[r];

    float sum = 0.0f;
    for (unsigned i = beg + threadIdx.x; i < end; i += blockDim.x) {
        const float e = expf(row[i] * inv_temp - mv);
        row[i] = e;
        sum += e;
    }
    const float total = block_sum_256(sum, s_red);
    if (threadIdx.x == 0u)
        cta_sums[r * 256u + blockIdx.x] = total;
}

struct MtpLeviathanState {
    float row_inv_z[8];
    unsigned accepted;
    unsigned nonfinite;
};

// Computes exact row_inv_z[0..B-1] and runs sequential Leviathan accept tests
// i = 0..n_draft-1 on GPU. Grid: 1 CTA, Block: 256 threads.
__global__ void mtp_leviathan_accept_kernel(
    const float* __restrict__ target_exp,       // [B, V]
    const float* __restrict__ cta_sums,         // [B, 256]
    const unsigned* __restrict__ draft_tokens,  // [n_draft]
    const float* __restrict__ draft_q_picked,   // [n_draft]
    const unsigned* __restrict__ nonfinite_in,
    unsigned vocab_size,
    unsigned n_draft,
    MtpDrawUniforms uniforms,
    MtpLeviathanState* __restrict__ st
) {
    __shared__ float s_inv_z[8];
    const unsigned t = threadIdx.x;
    const unsigned B = n_draft + 1u;

    for (unsigned r = 0u; r < B; ++r) {
        __shared__ float s_red[8];
        const float total = block_sum_256(cta_sums[r * 256u + t], s_red);
        if (t == 0u)
            s_inv_z[r] = (total > 0.0f && isfinite(total)) ? (1.0f / total) : 0.0f;
        __syncthreads();
    }

    if (t == 0u) {
        for (unsigned r = 0u; r < B; ++r)
            st->row_inv_z[r] = s_inv_z[r];
        st->nonfinite = nonfinite_in ? *nonfinite_in : 0u;
        unsigned accepted = 0u;
        for (unsigned i = 0u; i < n_draft; ++i) {
            const unsigned d = draft_tokens[i];
            const float p_d =
                (d < vocab_size)
                    ? (target_exp[std::size_t(i) * vocab_size + d] * s_inv_z[i])
                    : 0.0f;
            const float q_d = draft_q_picked[i];
            const float u = uniforms.accept_u[i];
            if (p_d > 0.0f && (q_d <= 0.0f || u * q_d < p_d)) {
                accepted = i + 1u;
            } else {
                break;
            }
        }
        st->accepted = accepted;
    }
}

// Builds residual weights w[v] = max(0, p[r,v] - q[r,v]) (if rejected) or
// p[n_draft, v] (if all accepted) into `residual_buf`, and writes CTA sums.
// Grid: 256 CTAs, Block: 256 threads.
__global__ void mtp_leviathan_residual_part_kernel(
    const float* __restrict__ target_exp,   // [B, V]
    const float* __restrict__ draft_probs,  // [n_draft, V]
    const MtpLeviathanState* __restrict__ st,
    unsigned vocab_size,
    unsigned n_draft,
    float* __restrict__ residual_buf,  // [V]
    float* __restrict__ cta_sums       // [256]
) {
    __shared__ float s_red[8];
    const unsigned r = st->accepted;
    const float inv_z = st->row_inv_z[r];
    const bool is_rejected = r < n_draft;
    const float* t_row = target_exp + std::size_t(r) * vocab_size;
    const float* q_row =
        is_rejected ? (draft_probs + std::size_t(r) * vocab_size) : nullptr;

    const unsigned chunk = (vocab_size + gridDim.x - 1u) / gridDim.x;
    const unsigned beg = blockIdx.x * chunk;
    const unsigned end = min(vocab_size, beg + chunk);

    float sum = 0.0f;
    for (unsigned i = beg + threadIdx.x; i < end; i += blockDim.x) {
        const float p = t_row[i] * inv_z;
        const float w = is_rejected ? fmaxf(0.0f, p - q_row[i]) : p;
        residual_buf[i] = w;
        sum += w;
    }
    const float total = block_sum_256(sum, s_red);
    if (threadIdx.x == 0u)
        cta_sums[blockIdx.x] = total;
}

// Samples the final bonus/resampled token from `residual_buf` (falling back to
// `target_exp[r] * inv_z` if numerical cancellation yielded sum == 0) and writes
// `{accepted, next_token, nonfinite}` into `verify_out`.
// Grid: 1 CTA, Block: 256 threads (reads winning CTA's ~782 elements!).
__global__ void mtp_leviathan_sample_final_kernel(
    const float* __restrict__ residual_buf,
    const float* __restrict__ target_exp,
    const float* __restrict__ cta_sums,
    const MtpLeviathanState* __restrict__ st,
    unsigned vocab_size,
    float bonus_u,
    MtpVerifyOut* __restrict__ verify_out
) {
    __shared__ float s_sums[256];
    const unsigned t = threadIdx.x;
    s_sums[t] = cta_sums[t];
    __syncthreads();
    if (t != 0u)
        return;

    const unsigned r = st->accepted;
    double total = 0.0;
    for (unsigned i = 0u; i < 256u; ++i)
        total += double(s_sums[i]);

    const unsigned chunk = (vocab_size + 255u) / 256u;
    unsigned chosen = 0u;
    if (total > 0.0 && isfinite(total)) {
        const double target = double(bonus_u) * total;
        double acc = 0.0;
        unsigned win = 0u;
        double prev = 0.0;
        for (unsigned i = 0u; i < 256u; ++i) {
            if (s_sums[i] > 0.0f) {
                win = i;
                prev = acc;
            }
            acc += double(s_sums[i]);
            if (acc > target) {
                win = i;
                break;
            }
        }
        const unsigned beg = win * chunk;
        const unsigned end = min(vocab_size, beg + chunk);
        const double rem = fmax(0.0, target - prev);
        double local_acc = 0.0;
        chosen = beg < end ? beg : 0u;
        for (unsigned i = beg; i < end; ++i) {
            const float w = residual_buf[i];
            if (w > 0.0f)
                chosen = i;
            local_acc += double(w);
            if (local_acc > rem) {
                chosen = i;
                break;
            }
        }
    } else {
        // Degenerate numerical tie (p == q everywhere): sample from p[r].
        const float* t_row = target_exp + std::size_t(r) * vocab_size;
        const double inv_z = double(st->row_inv_z[r]);
        const double target = double(bonus_u);
        double acc = 0.0;
        for (unsigned i = 0u; i < vocab_size; ++i) {
            const double p = double(t_row[i]) * inv_z;
            if (p > 0.0)
                chosen = i;
            acc += p;
            if (acc > target) {
                chosen = i;
                break;
            }
        }
    }

    verify_out->accepted = r;
    verify_out->next_token = chosen;
    verify_out->nonfinite = st->nonfinite;
    verify_out->pad = 0u;
}

// ============================================================================
// GPU DSpark Runtime Descriptor (owned inside InklingGpuRunner)
// ============================================================================

struct MtpLayerGpu {
    const float* dflare_norm = nullptr;
    const float* input_layernorm = nullptr;
    const float* post_attention_layernorm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const float* k_norm_ctx = nullptr;

    // Q8_0 SoA handles (valid when quantize_q8 == true)
    MatrixRef wq_q8, wk_q8, wv_q8, wo_q8, wk_ctx_q8, wv_ctx_q8;
    MatrixRef wgate_q8, wup_q8, wdown_q8;

    // BF16 device pointers (valid when quantize_q8 == false)
    const std::uint16_t* wq_bf16 = nullptr;
    const std::uint16_t* wk_bf16 = nullptr;
    const std::uint16_t* wv_bf16 = nullptr;
    const std::uint16_t* wo_bf16 = nullptr;
    const std::uint16_t* wk_ctx_bf16 = nullptr;
    const std::uint16_t* wv_ctx_bf16 = nullptr;
    const std::uint16_t* wgate_bf16 = nullptr;
    const std::uint16_t* wup_bf16 = nullptr;
    const std::uint16_t* wdown_bf16 = nullptr;
};

struct MtpGpuState {
    bool ready = false;
    bool quantize_q8 = true;
    std::size_t max_draft_tokens = M::max_draft_tokens;
    std::size_t valid_tokens = ~std::size_t(0);  // ~0 == cold / needs fresh pos==0

    std::array<std::array<float, M::n_target_layers>, M::n_layers + 1> fuse_alpha{};
    const float* d_mask_embed = nullptr;
    const float* d_norm_weight = nullptr;
    const float* d_markov_dflare_norm = nullptr;
    const float* d_rnn_proj_bias = nullptr;

    const std::uint16_t* d_markov_w1_bf16 = nullptr;  // [V, 256] BF16
    const unsigned char* d_markov_w2_qs = nullptr;    // Q8 qs [V, 256] or BF16 [V, 256]
    const __half* d_markov_w2_scales = nullptr;       // Q8 scales [V, 8] or null
    const float* d_markov_w2_bias = nullptr;          // [V] F32
    const std::uint16_t* d_rnn_proj_bf16 = nullptr;   // [768, 5120] BF16

    std::array<MtpLayerGpu, M::n_layers> layers{};

    // Persistent device runtime state (in arena.recurrent[kInklingMtpStateKey]):
    float* d_f_rnn_last = nullptr;                       // [2304]
    float* d_f_rnn_boundary[G::n_gpu_boundary_slots]{};  // 2 x [2304]
    bool boundary_valid[G::n_gpu_boundary_slots]{};
    std::size_t boundary_tokens[G::n_gpu_boundary_slots]{};

    kadan::InklingMtpStats stats{};
};
