#pragma once

// Single-GPU CUDA fast path + entropy-prioritized hybrid VRAM/RAM/Disk Strata
// executor for Qwen4-35B-A3B (`qwen4exp`), including built-in `blk.40` MTP
// speculative decoding.
//
// Design invariants:
// - All VRAM allocations go through CudaDeviceOperations (`arena.weights`,
//   `arena.mirrors`, `arena.recurrent`, and `device_workspace`), preserving
//   WorkerCompute::idle() exact-byte accounting and guaranteed cleanup.
// - Decode (`m <= 8`) uses Q8 quantized activations + aligned __dp4a packed
//   matvec kernels (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `BF16`, `F16`,
//   `F32`) and in-kernel `gguf::decode_run` for compact quants (`IQ2_S`,
//   `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q3_K`) — zero F32 weight expansion.
// - Prefill (`m >= 16`) dequantizes tiles to FP16 and runs Tensor Core GEMM
//   via `cublasGemmEx` (FP32 accumulation) plus CSR-grouped MoE dispatch with
//   double-buffered pinned H2D DMA for spilled experts.
// - Companion Engram/PLE (`per_layer_token_embd.weight`) stays on host RAM /
//   disk with zero VRAM footprint; only the active chunk's gathered [m, 2048]
//   embeddings are copied into VRAM.

#include "kadan/qwen4_gpu.hpp"

namespace qwen4_gpu_detail {

using G = kadan::Qwen4Geometry;

constexpr std::uint64_t kQwen4ParamsKey = 0x5157340000000001ULL;
constexpr std::uint64_t kQwen4DeltaStateKey = 0x5157340000000002ULL;
constexpr std::uint64_t kQwen4DecisionStateKey = 0x5157340000000003ULL;
constexpr std::uint64_t kQwen4BoundaryStateKey = 0x5157340000000004ULL;
constexpr std::uint64_t kQwen4HotCacheKeyBase = 0x5157340000000100ULL;
constexpr std::uint64_t kQwen4QsaKvKeyBase = 0x5157340000001000ULL;
constexpr std::uint64_t kQwen4QsaIdxKeyBase = 0x5157340000002000ULL;
constexpr std::uint64_t kQwen4DecisionKvKeyBase = 0x5157340000003000ULL;
constexpr std::uint64_t kQwen4DecisionIdxKeyBase = 0x5157340000004000ULL;

constexpr std::size_t kMaxChunkRows = 1024;
constexpr std::size_t kGemmTileElems = 1024u * G::hc_dim;  // 16 MiB FP16 weight tile
constexpr unsigned kQsaDecodeSplits = 16u;
constexpr unsigned kMaxArgmaxBlocks = 512u;
constexpr unsigned kMaxBatchArgmaxRows = 5u;  // 1 + max_mtp_draft_len (4)
constexpr unsigned kOutputChunkRows = 4096u;
constexpr unsigned kOutputChunkShift = 12u;
constexpr unsigned kOutputChunkMask = kOutputChunkRows - 1u;
constexpr unsigned kMaxOutputChunks =
    unsigned((G::n_vocab + kOutputChunkRows - 1u) / kOutputChunkRows);  // 61

struct Q4MatrixRef {
    const unsigned char* data = nullptr;
    std::size_t row_bytes = 0;
    unsigned in = 0;
    unsigned out = 0;
    int kind = -1;  // -1 = F32, else int(gguf::Encoding)
};

// 32-element Q8_0 activation block with precomputed weighted sum `s = d * sum(qs)`
// so Q4_K / Q5_K `- dmin * m * sum(x)` terms execute in 1 FMA per sub-block.
struct alignas(4) Q4Q8Block {
    float d;
    float s;
    std::int32_t qs[8];
};

static_assert(sizeof(Q4Q8Block) == 40);

constexpr unsigned kMaxGpuTopK = unsigned(kadan::kQwen4MaxGpuTopK);

struct Q4ArgmaxOut {
    unsigned token;
    unsigned nonfinite;
};

struct Q4TopKItem {
    float logit;
    unsigned token;
};

struct Q4TopKRowOut {
    Q4TopKItem items[kMaxGpuTopK];
    unsigned count;
    unsigned nonfinite;
};

struct Q4TopKState {
    unsigned hist[2048];
    unsigned prefix_val;
    unsigned prefix_mask;
    unsigned rem_k;
    unsigned out_count;
    unsigned first_eq_tok;
};

struct Q4StepParams {
    unsigned position;
    unsigned sample_mode;  // 0 = greedy argmax, 1 = Gumbel-Max, 2 = GPU top-k/top-p
    float inv_temp;
    unsigned rope_pos;  // M-RoPE 1D position = position - rope_delta
    std::uint64_t rng_seed;
    float top_p;
    unsigned top_k;
};

// ============================================================================
// Low-level aligned loaders & __dp4a block dot helpers
// ============================================================================

__device__ inline unsigned q4_load_u16(const unsigned char* p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 8);
}

__device__ inline float q4_load_f16(const unsigned char* p) {
    const std::uint16_t bits = static_cast<std::uint16_t>(q4_load_u16(p));
    __half h;
    memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

__device__ inline std::int32_t q4_load_i32_u16(const unsigned char* p) {
    const unsigned lo = q4_load_u16(p);
    const unsigned hi = q4_load_u16(p + 2);
    return static_cast<std::int32_t>(lo | (hi << 16));
}

// Register-resident IQ4_NL LUT packed into 4 uint32 immediates (zero const-cache hit).
__device__ inline unsigned q4_iq4nl_byte(unsigned idx) {
    const unsigned w0 = (idx & 4u) ? 0xf6eaddcfu : 0xbfad9881u;
    const unsigned w1 = (idx & 4u) ? 0x71594535u : 0x26190d01u;
    const unsigned w = (idx & 8u) ? w1 : w0;
    return (w >> ((idx & 3u) << 3)) & 0xffu;
}

__device__ inline std::int32_t q4_iq4nl_unpack4(unsigned nibs) {
    const unsigned b0 = q4_iq4nl_byte(nibs & 15u);
    const unsigned b1 = q4_iq4nl_byte((nibs >> 8) & 15u);
    const unsigned b2 = q4_iq4nl_byte((nibs >> 16) & 15u);
    const unsigned b3 = q4_iq4nl_byte((nibs >> 24) & 15u);
    return static_cast<std::int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Quantizes [rows, in_dim] F32 activations into [rows, in_dim / 32] Q4Q8Block.
// Grid: dim3(in_dim / 32, rows), Block: 32 threads (1 warp per 32-element block).
__global__ void q4_quantize_q8_kernel(
    const float* __restrict__ x, Q4Q8Block* __restrict__ dst, unsigned in_dim
) {
    const unsigned b = blockIdx.x;
    const unsigned row = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const unsigned n_blocks = in_dim >> 5;
    const float v = x[std::size_t(row) * in_dim + b * 32u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
    int qsum = qi;
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        qsum += __shfl_down_sync(0xffffffffu, qsum, off);
    const unsigned bv = static_cast<unsigned>(qi) & 0xffu;
    const unsigned b1 = __shfl_down_sync(0xffffffffu, bv, 1);
    const unsigned b2 = __shfl_down_sync(0xffffffffu, bv, 2);
    const unsigned b3 = __shfl_down_sync(0xffffffffu, bv, 3);
    Q4Q8Block* out = dst + std::size_t(row) * n_blocks + b;
    if (lane == 0u) {
        out->d = d;
        out->s = d * float(qsum);
    }
    if ((lane & 3u) == 0u) {
        out->qs[lane >> 2] =
            static_cast<std::int32_t>(bv | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

// Q8_0: 34 bytes per 32 values (2-byte aligned stride).
__device__ inline float q4_dot_q8_0(const unsigned char* blk, const Q4Q8Block& xb) {
    const float wd = q4_load_f16(blk);
    const unsigned char* q = blk + 2;
    std::int32_t acc = 0;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        acc = __dp4a(q4_load_i32_u16(q + i * 4u), xb.qs[i], acc);
    return (wd * xb.d) * float(acc);
}

// IQ4_NL: 18 bytes per 32 values (2-byte aligned stride).
__device__ inline float q4_dot_iq4_nl(const unsigned char* blk, const Q4Q8Block& xb) {
    const float wd = q4_load_f16(blk);
    const unsigned char* q = blk + 2;
    std::int32_t acc = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned w = static_cast<unsigned>(q4_load_i32_u16(q + i * 4u));
        acc = __dp4a(q4_iq4nl_unpack4(w), xb.qs[i], acc);
        acc = __dp4a(q4_iq4nl_unpack4(w >> 4), xb.qs[i + 4], acc);
    }
    return (wd * xb.d) * float(acc);
}

// Q4_K: 144 bytes per 256 values (16-byte aligned), evaluated for 1 of 8 sub-blocks
// of 32 values (`group` in 0..7).
__device__ inline float
q4_dot_q4_k_group(const unsigned char* blk, unsigned group, const Q4Q8Block& xb) {
    const float d = q4_load_f16(blk);
    const float dmin = q4_load_f16(blk + 2);
    const unsigned char* sc = blk + 4;
    const unsigned scale =
        group < 4u ? (sc[group] & 63u)
                   : ((sc[group + 4u] & 15u) | ((sc[group - 4u] >> 6) << 4));
    const unsigned minv = group < 4u
                              ? (sc[group + 4u] & 63u)
                              : ((sc[group + 4u] >> 4) | ((sc[group] >> 6) << 4));
    const auto* qs = reinterpret_cast<const unsigned*>(blk + 16u + (group >> 1) * 32u);
    const unsigned shift = (group & 1u) ? 4u : 0u;
    std::int32_t acc = 0;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned packed = (qs[i] >> shift) & 0x0f0f0f0fu;
        acc = __dp4a(static_cast<std::int32_t>(packed), xb.qs[i], acc);
    }
    return fmaf((d * float(scale)) * xb.d, float(acc), -(dmin * float(minv)) * xb.s);
}

// Q5_K: 176 bytes per 256 values (16-byte aligned), evaluated for 1 of 8 sub-blocks
// of 32 values (`group` in 0..7).
__device__ inline float
q4_dot_q5_k_group(const unsigned char* blk, unsigned group, const Q4Q8Block& xb) {
    const float d = q4_load_f16(blk);
    const float dmin = q4_load_f16(blk + 2);
    const unsigned char* sc = blk + 4;
    const unsigned scale =
        group < 4u ? (sc[group] & 63u)
                   : ((sc[group + 4u] & 15u) | ((sc[group - 4u] >> 6) << 4));
    const unsigned minv = group < 4u
                              ? (sc[group + 4u] & 63u)
                              : ((sc[group + 4u] >> 4) | ((sc[group] >> 6) << 4));
    const auto* qh = reinterpret_cast<const unsigned*>(blk + 16u);
    const auto* qs = reinterpret_cast<const unsigned*>(blk + 48u + (group >> 1) * 32u);
    const unsigned shift = (group & 1u) ? 4u : 0u;
    std::int32_t acc = 0;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned lo = (qs[i] >> shift) & 0x0f0f0f0fu;
        const unsigned hi = ((qh[i] >> group) & 0x01010101u) << 4;
        acc = __dp4a(static_cast<std::int32_t>(lo | hi), xb.qs[i], acc);
    }
    return fmaf((d * float(scale)) * xb.d, float(acc), -(dmin * float(minv)) * xb.s);
}

// Q6_K: 210 bytes per 256 values (2-byte aligned stride), evaluated for 1 of 8
// 32-value quarters (`group` = half * 4 + quarter in 0..7).
__device__ inline float
q4_dot_q6_k_group(const unsigned char* blk, unsigned group, const Q4Q8Block& xb) {
    const float d = q4_load_f16(blk + 208);
    const unsigned half_i = group >> 2;
    const unsigned quarter = group & 3u;
    const unsigned char* ql = blk + half_i * 64u + (quarter & 1u) * 32u;
    const unsigned char* qh = blk + 128u + half_i * 32u;
    const signed char sc0 =
        static_cast<signed char>(blk[192u + half_i * 8u + 2u * quarter]);
    const signed char sc1 =
        static_cast<signed char>(blk[192u + half_i * 8u + 2u * quarter + 1u]);
    const unsigned lshift = quarter < 2u ? 0u : 4u;
    const unsigned hshift = 2u * quarter;

    std::int32_t acc0 = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned lv =
            (static_cast<unsigned>(q4_load_i32_u16(ql + i * 4u)) >> lshift)
            & 0x0f0f0f0fu;
        const unsigned hv =
            ((static_cast<unsigned>(q4_load_i32_u16(qh + i * 4u)) >> hshift)
             & 0x03030303u)
            << 4;
        const unsigned q6 = lv | hv;  // 4 bytes each in [0..63]
        // Exact per-byte (q - 32) as signed int8 with zero cross-lane borrow.
        const unsigned m = (q6 ^ 0x20202020u) & 0x20202020u;
        const std::int32_t packed =
            static_cast<std::int32_t>((q6 & 0x1f1f1f1fu) | m | (m << 1) | (m << 2));
        acc0 = __dp4a(packed, xb.qs[i], acc0);
    }
    std::int32_t acc1 = 0;
#pragma unroll
    for (unsigned i = 4; i < 8; ++i) {
        const unsigned lv =
            (static_cast<unsigned>(q4_load_i32_u16(ql + i * 4u)) >> lshift)
            & 0x0f0f0f0fu;
        const unsigned hv =
            ((static_cast<unsigned>(q4_load_i32_u16(qh + i * 4u)) >> hshift)
             & 0x03030303u)
            << 4;
        const unsigned q6 = lv | hv;
        const unsigned m = (q6 ^ 0x20202020u) & 0x20202020u;
        const std::int32_t packed =
            static_cast<std::int32_t>((q6 & 0x1f1f1f1fu) | m | (m << 1) | (m << 2));
        acc1 = __dp4a(packed, xb.qs[i], acc1);
    }
    return (d * xb.d) * (float(sc0) * float(acc0) + float(sc1) * float(acc1));
}

template <int Kind> __device__ inline constexpr bool q4_kind_uses_q8() {
    using kadan::gguf::Encoding;
    return Kind == int(Encoding::q8_0) || Kind == int(Encoding::q4_k)
           || Kind == int(Encoding::q5_k) || Kind == int(Encoding::q6_k)
           || Kind == int(Encoding::iq4_nl);
}

// Evaluates dot product of one packed weight row against `Rows` input vectors
// (1 warp per output row). Uses Q8 __dp4a for Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL,
// vectorized FMA for F32/F16/BF16, and gguf::decode_run for compact IQ quants.
template <int Kind, unsigned MaxRows>
__device__ inline void q4_warp_dot_row(
    const unsigned char* __restrict__ w_row,
    const Q4Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    unsigned in_dim,
    unsigned rows,
    float (&sums)[MaxRows]
) {
    using kadan::gguf::Encoding;
    const unsigned lane = threadIdx.x & 31u;
#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r)
        sums[r] = 0.0f;

    if constexpr (q4_kind_uses_q8<Kind>()) {
        const unsigned n_blocks = in_dim >> 5;
        for (unsigned b = lane; b < n_blocks; b += 32u) {
            if constexpr (Kind == int(Encoding::q8_0)) {
                const unsigned char* blk = w_row + std::size_t(b) * 34u;
                if constexpr (MaxRows == 1u) {
                    sums[0] += q4_dot_q8_0(blk, x_q8[b]);
                } else {
                    const float wd = q4_load_f16(blk);
                    const unsigned char* q = blk + 2;
                    std::int32_t wq[8];
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i)
                        wq[i] = q4_load_i32_u16(q + i * 4u);
#pragma unroll
                    for (unsigned r = 0; r < MaxRows; ++r)
                        if (r < rows) {
                            const Q4Q8Block& xb = x_q8[std::size_t(r) * n_blocks + b];
                            std::int32_t acc = 0;
#pragma unroll
                            for (unsigned i = 0; i < 8; ++i)
                                acc = __dp4a(wq[i], xb.qs[i], acc);
                            sums[r] += (wd * xb.d) * float(acc);
                        }
                }
            } else if constexpr (Kind == int(Encoding::iq4_nl)) {
                const unsigned char* blk = w_row + std::size_t(b) * 18u;
                if constexpr (MaxRows == 1u) {
                    sums[0] += q4_dot_iq4_nl(blk, x_q8[b]);
                } else {
                    const float wd = q4_load_f16(blk);
                    const unsigned char* q = blk + 2;
                    std::int32_t w_lo[4], w_hi[4];
#pragma unroll
                    for (unsigned i = 0; i < 4; ++i) {
                        const unsigned w =
                            static_cast<unsigned>(q4_load_i32_u16(q + i * 4u));
                        w_lo[i] = q4_iq4nl_unpack4(w);
                        w_hi[i] = q4_iq4nl_unpack4(w >> 4);
                    }
#pragma unroll
                    for (unsigned r = 0; r < MaxRows; ++r)
                        if (r < rows) {
                            const Q4Q8Block& xb = x_q8[std::size_t(r) * n_blocks + b];
                            std::int32_t acc = 0;
#pragma unroll
                            for (unsigned i = 0; i < 4; ++i) {
                                acc = __dp4a(w_lo[i], xb.qs[i], acc);
                                acc = __dp4a(w_hi[i], xb.qs[i + 4], acc);
                            }
                            sums[r] += (wd * xb.d) * float(acc);
                        }
                }
            } else if constexpr (Kind == int(Encoding::q4_k)) {
                const unsigned char* blk = w_row + std::size_t(b >> 3) * 144u;
                const unsigned grp = b & 7u;
                if constexpr (MaxRows == 1u) {
                    sums[0] += q4_dot_q4_k_group(blk, grp, x_q8[b]);
                } else {
                    const float d = q4_load_f16(blk);
                    const float dmin = q4_load_f16(blk + 2);
                    const unsigned char* sc = blk + 4;
                    const unsigned scale =
                        grp < 4u ? (sc[grp] & 63u)
                                 : ((sc[grp + 4u] & 15u) | ((sc[grp - 4u] >> 6) << 4));
                    const unsigned minv =
                        grp < 4u ? (sc[grp + 4u] & 63u)
                                 : ((sc[grp + 4u] >> 4) | ((sc[grp] >> 6) << 4));
                    const float ds = d * float(scale);
                    const float dm = -(dmin * float(minv));
                    const auto* qs =
                        reinterpret_cast<const unsigned*>(blk + 16u + (grp >> 1) * 32u);
                    const unsigned shift = (grp & 1u) ? 4u : 0u;
                    std::int32_t wq[8];
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i)
                        wq[i] =
                            static_cast<std::int32_t>((qs[i] >> shift) & 0x0f0f0f0fu);
#pragma unroll
                    for (unsigned r = 0; r < MaxRows; ++r)
                        if (r < rows) {
                            const Q4Q8Block& xb = x_q8[std::size_t(r) * n_blocks + b];
                            std::int32_t acc = 0;
#pragma unroll
                            for (unsigned i = 0; i < 8; ++i)
                                acc = __dp4a(wq[i], xb.qs[i], acc);
                            sums[r] += fmaf(ds * xb.d, float(acc), dm * xb.s);
                        }
                }
            } else if constexpr (Kind == int(Encoding::q5_k)) {
                const unsigned char* blk = w_row + std::size_t(b >> 3) * 176u;
                const unsigned grp = b & 7u;
                if constexpr (MaxRows == 1u) {
                    sums[0] += q4_dot_q5_k_group(blk, grp, x_q8[b]);
                } else {
                    const float d = q4_load_f16(blk);
                    const float dmin = q4_load_f16(blk + 2);
                    const unsigned char* sc = blk + 4;
                    const unsigned scale =
                        grp < 4u ? (sc[grp] & 63u)
                                 : ((sc[grp + 4u] & 15u) | ((sc[grp - 4u] >> 6) << 4));
                    const unsigned minv =
                        grp < 4u ? (sc[grp + 4u] & 63u)
                                 : ((sc[grp + 4u] >> 4) | ((sc[grp] >> 6) << 4));
                    const float ds = d * float(scale);
                    const float dm = -(dmin * float(minv));
                    const auto* qh = reinterpret_cast<const unsigned*>(blk + 16u);
                    const auto* qs =
                        reinterpret_cast<const unsigned*>(blk + 48u + (grp >> 1) * 32u);
                    const unsigned shift = (grp & 1u) ? 4u : 0u;
                    std::int32_t wq[8];
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i) {
                        const unsigned lo = (qs[i] >> shift) & 0x0f0f0f0fu;
                        const unsigned hi = ((qh[i] >> grp) & 0x01010101u) << 4;
                        wq[i] = static_cast<std::int32_t>(lo | hi);
                    }
#pragma unroll
                    for (unsigned r = 0; r < MaxRows; ++r)
                        if (r < rows) {
                            const Q4Q8Block& xb = x_q8[std::size_t(r) * n_blocks + b];
                            std::int32_t acc = 0;
#pragma unroll
                            for (unsigned i = 0; i < 8; ++i)
                                acc = __dp4a(wq[i], xb.qs[i], acc);
                            sums[r] += fmaf(ds * xb.d, float(acc), dm * xb.s);
                        }
                }
            } else if constexpr (Kind == int(Encoding::q6_k)) {
                const unsigned char* blk = w_row + std::size_t(b >> 3) * 210u;
                const unsigned grp = b & 7u;
                if constexpr (MaxRows == 1u) {
                    sums[0] += q4_dot_q6_k_group(blk, grp, x_q8[b]);
                } else {
                    const float d = q4_load_f16(blk + 208);
                    const unsigned half_i = grp >> 2;
                    const unsigned quarter = grp & 3u;
                    const unsigned char* ql = blk + half_i * 64u + (quarter & 1u) * 32u;
                    const unsigned char* qh = blk + 128u + half_i * 32u;
                    const float sc0 = float(
                        static_cast<signed char>(blk[192u + half_i * 8u + 2u * quarter])
                    );
                    const float sc1 = float(static_cast<signed char>(
                        blk[192u + half_i * 8u + 2u * quarter + 1u]
                    ));
                    const unsigned lshift = quarter < 2u ? 0u : 4u;
                    const unsigned hshift = 2u * quarter;
                    std::int32_t wq[8];
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i) {
                        const unsigned lv =
                            (static_cast<unsigned>(q4_load_i32_u16(ql + i * 4u))
                             >> lshift)
                            & 0x0f0f0f0fu;
                        const unsigned hv =
                            ((static_cast<unsigned>(q4_load_i32_u16(qh + i * 4u))
                              >> hshift)
                             & 0x03030303u)
                            << 4;
                        const unsigned q6 = lv | hv;
                        const unsigned m = (q6 ^ 0x20202020u) & 0x20202020u;
                        wq[i] = static_cast<std::int32_t>(
                            (q6 & 0x1f1f1f1fu) | m | (m << 1) | (m << 2)
                        );
                    }
#pragma unroll
                    for (unsigned r = 0; r < MaxRows; ++r)
                        if (r < rows) {
                            const Q4Q8Block& xb = x_q8[std::size_t(r) * n_blocks + b];
                            std::int32_t acc0 = 0, acc1 = 0;
#pragma unroll
                            for (unsigned i = 0; i < 4; ++i)
                                acc0 = __dp4a(wq[i], xb.qs[i], acc0);
#pragma unroll
                            for (unsigned i = 4; i < 8; ++i)
                                acc1 = __dp4a(wq[i], xb.qs[i], acc1);
                            sums[r] +=
                                (d * xb.d) * (sc0 * float(acc0) + sc1 * float(acc1));
                        }
                }
            }
        }
    } else if constexpr (Kind == -1) {
        const auto* w4 = reinterpret_cast<const float4*>(w_row);
        const unsigned n4 = in_dim >> 2;
        for (unsigned i = lane; i < n4; i += 32u) {
            const float4 wv = w4[i];
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (MaxRows == 1u || r < rows) {
                    const float4 xv = reinterpret_cast<const float4*>(
                        x_f32 + std::size_t(r) * in_dim
                    )[i];
                    sums[r] = fmaf(
                        wv.x,
                        xv.x,
                        fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, sums[r])))
                    );
                }
        }
    } else if constexpr (Kind == int(Encoding::bf16)) {
        const auto* w2 = reinterpret_cast<const uint2*>(w_row);
        const unsigned n4 = in_dim >> 2;
        for (unsigned i = lane; i < n4; i += 32u) {
            const uint2 p = w2[i];
            const float w0 = __uint_as_float((p.x & 0xffffu) << 16);
            const float w1 = __uint_as_float(p.x & 0xffff0000u);
            const float w2f = __uint_as_float((p.y & 0xffffu) << 16);
            const float w3 = __uint_as_float(p.y & 0xffff0000u);
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (MaxRows == 1u || r < rows) {
                    const float4 xv = reinterpret_cast<const float4*>(
                        x_f32 + std::size_t(r) * in_dim
                    )[i];
                    sums[r] = fmaf(
                        w0,
                        xv.x,
                        fmaf(w1, xv.y, fmaf(w2f, xv.z, fmaf(w3, xv.w, sums[r])))
                    );
                }
        }
    } else if constexpr (Kind == int(Encoding::f16)) {
        const auto* w2 = reinterpret_cast<const uint2*>(w_row);
        const unsigned n4 = in_dim >> 2;
        for (unsigned i = lane; i < n4; i += 32u) {
            const uint2 p = w2[i];
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&p.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&p.y));
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (MaxRows == 1u || r < rows) {
                    const float4 xv = reinterpret_cast<const float4*>(
                        x_f32 + std::size_t(r) * in_dim
                    )[i];
                    sums[r] = fmaf(
                        a.x,
                        xv.x,
                        fmaf(a.y, xv.y, fmaf(b.x, xv.z, fmaf(b.y, xv.w, sums[r])))
                    );
                }
        }
    } else {
        constexpr auto enc = Encoding(Kind);
        constexpr unsigned bv = unsigned(kadan::gguf::block_values(enc));
        constexpr std::size_t bb = kadan::gguf::block_bytes(enc);
        for (unsigned i = lane * 8u; i < in_dim; i += 256u) {
            float w[8];
            kadan::gguf::decode_run<enc>(w_row + std::size_t(i / bv) * bb, i % bv, w);
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (MaxRows == 1u || r < rows) {
                    const auto* x4 = reinterpret_cast<const float4*>(
                        x_f32 + std::size_t(r) * in_dim + i
                    );
                    const float4 a = x4[0], b = x4[1];
                    sums[r] = fmaf(
                        w[0],
                        a.x,
                        fmaf(
                            w[1],
                            a.y,
                            fmaf(
                                w[2],
                                a.z,
                                fmaf(
                                    w[3],
                                    a.w,
                                    fmaf(
                                        w[4],
                                        b.x,
                                        fmaf(
                                            w[5],
                                            b.y,
                                            fmaf(w[6], b.z, fmaf(w[7], b.w, sums[r]))
                                        )
                                    )
                                )
                            )
                        )
                    );
                }
        }
    }

#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r) {
        if (MaxRows > 1u && r >= rows)
            break;
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            sums[r] += __shfl_down_sync(0xffffffffu, sums[r], off);
    }
}

// Small-batch matvec kernel: 4 warps/CTA = 4 output columns per block.
template <int Kind, unsigned MaxRows>
__global__ void q4_matvec_kernel(
    const unsigned char* __restrict__ w,
    std::size_t row_bytes,
    const Q4Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    unsigned in_dim,
    unsigned out_dim,
    unsigned rows,
    unsigned out_stride
) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned col = blockIdx.x * 4u + warp;
    if (col >= out_dim)
        return;
    float sums[MaxRows];
    q4_warp_dot_row<Kind, MaxRows>(
        w + std::size_t(col) * row_bytes, x_q8, x_f32, in_dim, rows, sums
    );
    if (lane == 0u) {
#pragma unroll
        for (unsigned r = 0; r < MaxRows; ++r)
            if (MaxRows == 1u || r < rows)
                out[std::size_t(r) * out_stride + col] = sums[r];
    }
}

// Single-block Q8 dot helper for sub-warp and split-K matvec kernels.
template <int Kind, unsigned MaxRows>
__device__ inline void q4_accum_q8_block(
    const unsigned char* __restrict__ w_row,
    const Q4Q8Block* __restrict__ x_q8,
    unsigned n_blocks,
    unsigned b,
    unsigned rows,
    float (&sums)[MaxRows]
) {
    using kadan::gguf::Encoding;
    if constexpr (Kind == int(Encoding::q8_0)) {
        const unsigned char* blk = w_row + std::size_t(b) * 34u;
        if constexpr (MaxRows == 1u) {
            sums[0] += q4_dot_q8_0(blk, x_q8[b]);
        } else {
            const float wd = q4_load_f16(blk);
            const unsigned char* q = blk + 2;
            std::int32_t wq[8];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                wq[i] = q4_load_i32_u16(q + i * 4u);
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (r < rows) {
                    const Q4Q8Block& xb = x_q8[std::size_t(r) * n_blocks + b];
                    std::int32_t acc = 0;
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i)
                        acc = __dp4a(wq[i], xb.qs[i], acc);
                    sums[r] += (wd * xb.d) * float(acc);
                }
        }
    } else if constexpr (Kind == int(Encoding::iq4_nl)) {
        const unsigned char* blk = w_row + std::size_t(b) * 18u;
        if constexpr (MaxRows == 1u) {
            sums[0] += q4_dot_iq4_nl(blk, x_q8[b]);
        } else {
            const float wd = q4_load_f16(blk);
            const unsigned char* q = blk + 2;
            std::int32_t w_lo[4], w_hi[4];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned w = static_cast<unsigned>(q4_load_i32_u16(q + i * 4u));
                w_lo[i] = q4_iq4nl_unpack4(w);
                w_hi[i] = q4_iq4nl_unpack4(w >> 4);
            }
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (r < rows) {
                    const Q4Q8Block& xb = x_q8[std::size_t(r) * n_blocks + b];
                    std::int32_t acc = 0;
#pragma unroll
                    for (unsigned i = 0; i < 4; ++i) {
                        acc = __dp4a(w_lo[i], xb.qs[i], acc);
                        acc = __dp4a(w_hi[i], xb.qs[i + 4], acc);
                    }
                    sums[r] += (wd * xb.d) * float(acc);
                }
        }
    } else if constexpr (Kind == int(Encoding::q4_k)) {
        const unsigned char* blk = w_row + std::size_t(b >> 3) * 144u;
        const unsigned grp = b & 7u;
        if constexpr (MaxRows == 1u) {
            sums[0] += q4_dot_q4_k_group(blk, grp, x_q8[b]);
        } else {
            const float d = q4_load_f16(blk);
            const float dmin = q4_load_f16(blk + 2);
            const unsigned char* sc = blk + 4;
            const unsigned scale =
                grp < 4u ? (sc[grp] & 63u)
                         : ((sc[grp + 4u] & 15u) | ((sc[grp - 4u] >> 6) << 4));
            const unsigned minv = grp < 4u
                                      ? (sc[grp + 4u] & 63u)
                                      : ((sc[grp + 4u] >> 4) | ((sc[grp] >> 6) << 4));
            const float ds = d * float(scale);
            const float dm = -(dmin * float(minv));
            const auto* qs =
                reinterpret_cast<const unsigned*>(blk + 16u + (grp >> 1) * 32u);
            const unsigned shift = (grp & 1u) ? 4u : 0u;
            std::int32_t wq[8];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                wq[i] = static_cast<std::int32_t>((qs[i] >> shift) & 0x0f0f0f0fu);
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (r < rows) {
                    const Q4Q8Block& xb = x_q8[std::size_t(r) * n_blocks + b];
                    std::int32_t acc = 0;
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i)
                        acc = __dp4a(wq[i], xb.qs[i], acc);
                    sums[r] += fmaf(ds * xb.d, float(acc), dm * xb.s);
                }
        }
    } else if constexpr (Kind == int(Encoding::q5_k)) {
        const unsigned char* blk = w_row + std::size_t(b >> 3) * 176u;
        const unsigned grp = b & 7u;
        if constexpr (MaxRows == 1u) {
            sums[0] += q4_dot_q5_k_group(blk, grp, x_q8[b]);
        } else {
            const float d = q4_load_f16(blk);
            const float dmin = q4_load_f16(blk + 2);
            const unsigned char* sc = blk + 4;
            const unsigned scale =
                grp < 4u ? (sc[grp] & 63u)
                         : ((sc[grp + 4u] & 15u) | ((sc[grp - 4u] >> 6) << 4));
            const unsigned minv = grp < 4u
                                      ? (sc[grp + 4u] & 63u)
                                      : ((sc[grp + 4u] >> 4) | ((sc[grp] >> 6) << 4));
            const float ds = d * float(scale);
            const float dm = -(dmin * float(minv));
            const auto* qh = reinterpret_cast<const unsigned*>(blk + 16u);
            const auto* qs =
                reinterpret_cast<const unsigned*>(blk + 48u + (grp >> 1) * 32u);
            const unsigned shift = (grp & 1u) ? 4u : 0u;
            std::int32_t wq[8];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned lo = (qs[i] >> shift) & 0x0f0f0f0fu;
                const unsigned hi = ((qh[i] >> grp) & 0x01010101u) << 4;
                wq[i] = static_cast<std::int32_t>(lo | hi);
            }
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (r < rows) {
                    const Q4Q8Block& xb = x_q8[std::size_t(r) * n_blocks + b];
                    std::int32_t acc = 0;
#pragma unroll
                    for (unsigned i = 0; i < 8; ++i)
                        acc = __dp4a(wq[i], xb.qs[i], acc);
                    sums[r] += fmaf(ds * xb.d, float(acc), dm * xb.s);
                }
        }
    } else if constexpr (Kind == int(Encoding::q6_k)) {
        const unsigned char* blk = w_row + std::size_t(b >> 3) * 210u;
        const unsigned grp = b & 7u;
        if constexpr (MaxRows == 1u) {
            sums[0] += q4_dot_q6_k_group(blk, grp, x_q8[b]);
        } else {
            const float d = q4_load_f16(blk + 208);
            const unsigned half_i = grp >> 2;
            const unsigned quarter = grp & 3u;
            const unsigned char* ql = blk + half_i * 64u + (quarter & 1u) * 32u;
            const unsigned char* qh = blk + 128u + half_i * 32u;
            const float sc0 =
                float(static_cast<signed char>(blk[192u + half_i * 8u + 2u * quarter]));
            const float sc1 = float(
                static_cast<signed char>(blk[192u + half_i * 8u + 2u * quarter + 1u])
            );
            const unsigned lshift = quarter < 2u ? 0u : 4u;
            const unsigned hshift = 2u * quarter;
            std::int32_t wq[8];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned lv =
                    (static_cast<unsigned>(q4_load_i32_u16(ql + i * 4u)) >> lshift)
                    & 0x0f0f0f0fu;
                const unsigned hv =
                    ((static_cast<unsigned>(q4_load_i32_u16(qh + i * 4u)) >> hshift)
                     & 0x03030303u)
                    << 4;
                const unsigned q6 = lv | hv;
                const unsigned m = (q6 ^ 0x20202020u) & 0x20202020u;
                wq[i] = static_cast<std::int32_t>(
                    (q6 & 0x1f1f1f1fu) | m | (m << 1) | (m << 2)
                );
            }
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (r < rows) {
                    const Q4Q8Block& xb = x_q8[std::size_t(r) * n_blocks + b];
                    std::int32_t acc0 = 0, acc1 = 0;
#pragma unroll
                    for (unsigned i = 0; i < 4; ++i)
                        acc0 = __dp4a(wq[i], xb.qs[i], acc0);
#pragma unroll
                    for (unsigned i = 4; i < 8; ++i)
                        acc1 = __dp4a(wq[i], xb.qs[i], acc1);
                    sums[r] += (d * xb.d) * (sc0 * float(acc0) + sc1 * float(acc1));
                }
        }
    }
}

// Sub-warp short-K matvec (100% lane utilization for in_dim == 256 -> Lanes=8,
// in_dim == 512 -> Lanes=16). Preserves bit-identical FP32 reduction tree.
// Grid: (out_dim + RowsPerCta - 1) / RowsPerCta, Block: 128 threads.
template <int Kind, unsigned MaxRows, unsigned LanesPerRow>
__global__ void q4_matvec_shortk_kernel(
    const unsigned char* __restrict__ w,
    std::size_t row_bytes,
    const Q4Q8Block* __restrict__ x_q8,
    float* __restrict__ out,
    unsigned out_dim,
    unsigned rows,
    unsigned out_stride
) {
    static_assert(q4_kind_uses_q8<Kind>());
    constexpr unsigned RowsPerWarp = 32u / LanesPerRow;
    constexpr unsigned RowsPerCta = 4u * RowsPerWarp;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned sub = lane / LanesPerRow;
    const unsigned b = lane & (LanesPerRow - 1u);
    const unsigned col = blockIdx.x * RowsPerCta + warp * RowsPerWarp + sub;
    if (col >= out_dim)
        return;

    float sums[MaxRows];
#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r)
        sums[r] = 0.0f;
    q4_accum_q8_block<Kind, MaxRows>(
        w + std::size_t(col) * row_bytes, x_q8, LanesPerRow, b, rows, sums
    );
#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r) {
        if (MaxRows > 1u && r >= rows)
            break;
#pragma unroll
        for (unsigned off = LanesPerRow >> 1; off; off >>= 1)
            sums[r] += __shfl_down_sync(0xffffffffu, sums[r], off, LanesPerRow);
    }
    if (b == 0u) {
#pragma unroll
        for (unsigned r = 0; r < MaxRows; ++r)
            if (MaxRows == 1u || r < rows)
                out[std::size_t(r) * out_stride + col] = sums[r];
    }
}

// Split-K matvec for small out_dim (<= 512) and large in_dim (>= 2048):
// 1 output row per CTA, all 128 threads (4 warps) cooperate along K for 100% SM
// saturation (e.g. hc_down_inject 8192->260, ffn_gate_inp 2048->256, attn_k/v).
// Grid: out_dim, Block: 128 threads.
template <int Kind, unsigned MaxRows>
__global__ void q4_matvec_splitk_kernel(
    const unsigned char* __restrict__ w,
    std::size_t row_bytes,
    const Q4Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    unsigned in_dim,
    unsigned rows,
    unsigned out_stride
) {
    using kadan::gguf::Encoding;
    const unsigned col = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned char* w_row = w + std::size_t(col) * row_bytes;

    float sums[MaxRows];
#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r)
        sums[r] = 0.0f;

    if constexpr (q4_kind_uses_q8<Kind>()) {
        const unsigned n_blocks = in_dim >> 5;
        for (unsigned b = tid; b < n_blocks; b += 128u) {
            q4_accum_q8_block<Kind, MaxRows>(w_row, x_q8, n_blocks, b, rows, sums);
        }
    } else if constexpr (Kind == -1) {
        const auto* w4 = reinterpret_cast<const float4*>(w_row);
        const unsigned n4 = in_dim >> 2;
        for (unsigned i = tid; i < n4; i += 128u) {
            const float4 wv = w4[i];
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (MaxRows == 1u || r < rows) {
                    const float4 xv = reinterpret_cast<const float4*>(
                        x_f32 + std::size_t(r) * in_dim
                    )[i];
                    sums[r] = fmaf(
                        wv.x,
                        xv.x,
                        fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, sums[r])))
                    );
                }
        }
    } else if constexpr (Kind == int(Encoding::bf16)) {
        const auto* w2 = reinterpret_cast<const uint2*>(w_row);
        const unsigned n4 = in_dim >> 2;
        for (unsigned i = tid; i < n4; i += 128u) {
            const uint2 p = w2[i];
            const float w0 = __uint_as_float((p.x & 0xffffu) << 16);
            const float w1 = __uint_as_float(p.x & 0xffff0000u);
            const float w2f = __uint_as_float((p.y & 0xffffu) << 16);
            const float w3 = __uint_as_float(p.y & 0xffff0000u);
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (MaxRows == 1u || r < rows) {
                    const float4 xv = reinterpret_cast<const float4*>(
                        x_f32 + std::size_t(r) * in_dim
                    )[i];
                    sums[r] = fmaf(
                        w0,
                        xv.x,
                        fmaf(w1, xv.y, fmaf(w2f, xv.z, fmaf(w3, xv.w, sums[r])))
                    );
                }
        }
    } else if constexpr (Kind == int(Encoding::f16)) {
        const auto* w2 = reinterpret_cast<const uint2*>(w_row);
        const unsigned n4 = in_dim >> 2;
        for (unsigned i = tid; i < n4; i += 128u) {
            const uint2 p = w2[i];
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&p.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&p.y));
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r)
                if (MaxRows == 1u || r < rows) {
                    const float4 xv = reinterpret_cast<const float4*>(
                        x_f32 + std::size_t(r) * in_dim
                    )[i];
                    sums[r] = fmaf(
                        a.x,
                        xv.x,
                        fmaf(a.y, xv.y, fmaf(b.x, xv.z, fmaf(b.y, xv.w, sums[r])))
                    );
                }
        }
    }

    __shared__ float sh[4][MaxRows];
#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r) {
        if (MaxRows > 1u && r >= rows)
            break;
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            sums[r] += __shfl_down_sync(0xffffffffu, sums[r], off);
        if (lane == 0u)
            sh[warp][r] = sums[r];
    }
    __syncthreads();
    if (tid == 0u) {
#pragma unroll
        for (unsigned r = 0; r < MaxRows; ++r)
            if (MaxRows == 1u || r < rows)
                out[std::size_t(r) * out_stride + col] =
                    (sh[0][r] + sh[1][r]) + (sh[2][r] + sh[3][r]);
    }
}

// Fused shared-expert gate + up + SiLU for decode (`rows <= 4`):
// 1 output dim `h = blockIdx.x` (0..511) per CTA, 2 warps on gate + 2 warps on up
// (64 threads each = 1 Q8 block per thread for in_dim=2048!). Zero sh_up global
// memory round-trip, eliminates 80 launches per step.
// Grid: 512, Block: 128 threads.
template <int GateKind, int UpKind, unsigned MaxRows>
__global__ void q4_shexp_gate_up_silu_kernel(
    const unsigned char* __restrict__ w_gate,
    std::size_t gate_row_bytes,
    const unsigned char* __restrict__ w_up,
    std::size_t up_row_bytes,
    const Q4Q8Block* __restrict__ x_q8,
    float* __restrict__ out,  // [rows, 512]
    unsigned rows
) {
    static_assert(q4_kind_uses_q8<GateKind>() && q4_kind_uses_q8<UpKind>());
    constexpr unsigned n_blocks = unsigned(G::n_embd >> 5);  // 64
    const unsigned h = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned is_up = tid >> 6;  // 0 = gate (threads 0..63), 1 = up (64..127)
    const unsigned b = tid & 63u;     // 0..63 -> exact 1 block per thread!
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;

    float sums[MaxRows];
#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r)
        sums[r] = 0.0f;

    if (is_up == 0u) {
        q4_accum_q8_block<GateKind, MaxRows>(
            w_gate + std::size_t(h) * gate_row_bytes, x_q8, n_blocks, b, rows, sums
        );
    } else {
        q4_accum_q8_block<UpKind, MaxRows>(
            w_up + std::size_t(h) * up_row_bytes, x_q8, n_blocks, b, rows, sums
        );
    }

    __shared__ float sh[4][MaxRows];
#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r) {
        if (MaxRows > 1u && r >= rows)
            break;
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            sums[r] += __shfl_down_sync(0xffffffffu, sums[r], off);
        if (lane == 0u)
            sh[warp][r] = sums[r];
    }
    __syncthreads();
    if (tid == 0u) {
#pragma unroll
        for (unsigned r = 0; r < MaxRows; ++r)
            if (MaxRows == 1u || r < rows) {
                const float g = sh[0][r] + sh[1][r];
                const float u = sh[2][r] + sh[3][r];
                out[std::size_t(r) * G::n_ff_shexp + h] = (g / (1.0f + expf(-g))) * u;
            }
    }
}

// Fast 4-warp dequantizer: `out_rows` rows starting at `first_row` into FP16
// [out_rows, in_dim] for cuBLAS Tensor Core GEMM during prefill (`rows >= 8`).
// Grid: dim3(in_dim / 256, (out_rows + 3) / 4), Block: 128 threads (4 warps = 4 rows).
template <int Kind>
__global__ void q4_dequant_to_fp16_kernel(
    const unsigned char* __restrict__ w,
    std::size_t row_bytes,
    unsigned first_row,
    unsigned out_rows,
    unsigned in_dim,
    __half* __restrict__ dst
) {
    using kadan::gguf::Encoding;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = blockIdx.y * 4u + warp;
    if (r >= out_rows)
        return;
    const unsigned i = (blockIdx.x * 32u + lane) * 8u;
    if (i >= in_dim)
        return;
    const unsigned char* w_row = w + std::size_t(first_row + r) * row_bytes;
    __half* out = dst + std::size_t(r) * in_dim + i;

    if constexpr (Kind == int(Encoding::f16)) {
        *reinterpret_cast<uint4*>(out) =
            *reinterpret_cast<const uint4*>(w_row + i * 2u);
        return;
    }

    float vals[8];
    if constexpr (Kind == -1) {
        const auto* f = reinterpret_cast<const float4*>(w_row + i * sizeof(float));
        const float4 a = f[0], b = f[1];
        vals[0] = a.x;
        vals[1] = a.y;
        vals[2] = a.z;
        vals[3] = a.w;
        vals[4] = b.x;
        vals[5] = b.y;
        vals[6] = b.z;
        vals[7] = b.w;
    } else if constexpr (Kind == int(Encoding::bf16)) {
        const uint4 p = *reinterpret_cast<const uint4*>(w_row + i * 2u);
        vals[0] = __uint_as_float((p.x & 0xffffu) << 16);
        vals[1] = __uint_as_float(p.x & 0xffff0000u);
        vals[2] = __uint_as_float((p.y & 0xffffu) << 16);
        vals[3] = __uint_as_float(p.y & 0xffff0000u);
        vals[4] = __uint_as_float((p.z & 0xffffu) << 16);
        vals[5] = __uint_as_float(p.z & 0xffff0000u);
        vals[6] = __uint_as_float((p.w & 0xffffu) << 16);
        vals[7] = __uint_as_float(p.w & 0xffff0000u);
    } else if constexpr (Kind == int(Encoding::q8_0)) {
        const unsigned char* blk = w_row + std::size_t(i >> 5) * 34u;
        const float wd = q4_load_f16(blk);
        const unsigned sub = (lane & 3u) * 8u;
        const unsigned w0 = static_cast<unsigned>(q4_load_i32_u16(blk + 2u + sub));
        const unsigned w1 = static_cast<unsigned>(q4_load_i32_u16(blk + 6u + sub));
        vals[0] = wd * float(static_cast<signed char>(w0 & 0xffu));
        vals[1] = wd * float(static_cast<signed char>((w0 >> 8) & 0xffu));
        vals[2] = wd * float(static_cast<signed char>((w0 >> 16) & 0xffu));
        vals[3] = wd * float(static_cast<signed char>((w0 >> 24) & 0xffu));
        vals[4] = wd * float(static_cast<signed char>(w1 & 0xffu));
        vals[5] = wd * float(static_cast<signed char>((w1 >> 8) & 0xffu));
        vals[6] = wd * float(static_cast<signed char>((w1 >> 16) & 0xffu));
        vals[7] = wd * float(static_cast<signed char>((w1 >> 24) & 0xffu));
    } else if constexpr (Kind == int(Encoding::q4_k)) {
        const unsigned char* blk = w_row + std::size_t(blockIdx.x) * 144u;
        const unsigned group = lane >> 2;
        const unsigned sub = (lane & 3u) * 8u;
        const float d = q4_load_f16(blk);
        const float dmin = q4_load_f16(blk + 2);
        const unsigned char* sc = blk + 4;
        const unsigned scale =
            group < 4u ? (sc[group] & 63u)
                       : ((sc[group + 4u] & 15u) | ((sc[group - 4u] >> 6) << 4));
        const unsigned minv = group < 4u
                                  ? (sc[group + 4u] & 63u)
                                  : ((sc[group + 4u] >> 4) | ((sc[group] >> 6) << 4));
        const float ds = d * float(scale);
        const float dm = -(dmin * float(minv));
        const unsigned char* qs = blk + 16u + (group >> 1) * 32u + sub;
        const unsigned shift = (group & 1u) ? 4u : 0u;
        const unsigned w0 = static_cast<unsigned>(q4_load_i32_u16(qs)) >> shift;
        const unsigned w1 = static_cast<unsigned>(q4_load_i32_u16(qs + 4u)) >> shift;
        vals[0] = fmaf(ds, float(w0 & 15u), dm);
        vals[1] = fmaf(ds, float((w0 >> 8) & 15u), dm);
        vals[2] = fmaf(ds, float((w0 >> 16) & 15u), dm);
        vals[3] = fmaf(ds, float((w0 >> 24) & 15u), dm);
        vals[4] = fmaf(ds, float(w1 & 15u), dm);
        vals[5] = fmaf(ds, float((w1 >> 8) & 15u), dm);
        vals[6] = fmaf(ds, float((w1 >> 16) & 15u), dm);
        vals[7] = fmaf(ds, float((w1 >> 24) & 15u), dm);
    } else if constexpr (Kind == int(Encoding::q5_k)) {
        const unsigned char* blk = w_row + std::size_t(blockIdx.x) * 176u;
        const unsigned group = lane >> 2;
        const unsigned sub = (lane & 3u) * 8u;
        const float d = q4_load_f16(blk);
        const float dmin = q4_load_f16(blk + 2);
        const unsigned char* sc = blk + 4;
        const unsigned scale =
            group < 4u ? (sc[group] & 63u)
                       : ((sc[group + 4u] & 15u) | ((sc[group - 4u] >> 6) << 4));
        const unsigned minv = group < 4u
                                  ? (sc[group + 4u] & 63u)
                                  : ((sc[group + 4u] >> 4) | ((sc[group] >> 6) << 4));
        const float ds = d * float(scale);
        const float dm = -(dmin * float(minv));
        const unsigned char* qh = blk + 16u + sub;
        const unsigned char* qs = blk + 48u + (group >> 1) * 32u + sub;
        const unsigned shift = (group & 1u) ? 4u : 0u;
        const unsigned q0 = static_cast<unsigned>(q4_load_i32_u16(qs)) >> shift;
        const unsigned q1 = static_cast<unsigned>(q4_load_i32_u16(qs + 4u)) >> shift;
        const unsigned h0 = static_cast<unsigned>(q4_load_i32_u16(qh)) >> group;
        const unsigned h1 = static_cast<unsigned>(q4_load_i32_u16(qh + 4u)) >> group;
        vals[0] = fmaf(ds, float((q0 & 15u) | ((h0 & 1u) << 4)), dm);
        vals[1] = fmaf(ds, float(((q0 >> 8) & 15u) | (((h0 >> 8) & 1u) << 4)), dm);
        vals[2] = fmaf(ds, float(((q0 >> 16) & 15u) | (((h0 >> 16) & 1u) << 4)), dm);
        vals[3] = fmaf(ds, float(((q0 >> 24) & 15u) | (((h0 >> 24) & 1u) << 4)), dm);
        vals[4] = fmaf(ds, float((q1 & 15u) | ((h1 & 1u) << 4)), dm);
        vals[5] = fmaf(ds, float(((q1 >> 8) & 15u) | (((h1 >> 8) & 1u) << 4)), dm);
        vals[6] = fmaf(ds, float(((q1 >> 16) & 15u) | (((h1 >> 16) & 1u) << 4)), dm);
        vals[7] = fmaf(ds, float(((q1 >> 24) & 15u) | (((h1 >> 24) & 1u) << 4)), dm);
    } else if constexpr (Kind == int(Encoding::q6_k)) {
        const unsigned char* blk = w_row + std::size_t(blockIdx.x) * 210u;
        const unsigned group = lane >> 2;
        const unsigned half_i = group >> 2;
        const unsigned quarter = group & 3u;
        const unsigned sub = (lane & 3u) * 8u;
        const float d = q4_load_f16(blk + 208);
        const float sc = d
                         * float(static_cast<signed char>(
                             blk[192u + half_i * 8u + 2u * quarter + ((lane & 3u) >> 1)]
                         ));
        const unsigned char* ql = blk + half_i * 64u + (quarter & 1u) * 32u + sub;
        const unsigned char* qh = blk + 128u + half_i * 32u + sub;
        const unsigned lshift = quarter < 2u ? 0u : 4u;
        const unsigned hshift = 2u * quarter;
        const unsigned lv0 = static_cast<unsigned>(q4_load_i32_u16(ql)) >> lshift;
        const unsigned lv1 = static_cast<unsigned>(q4_load_i32_u16(ql + 4u)) >> lshift;
        const unsigned hv0 = static_cast<unsigned>(q4_load_i32_u16(qh)) >> hshift;
        const unsigned hv1 = static_cast<unsigned>(q4_load_i32_u16(qh + 4u)) >> hshift;
        vals[0] = sc * float(int((lv0 & 15u) | ((hv0 & 3u) << 4)) - 32);
        vals[1] = sc * float(int(((lv0 >> 8) & 15u) | (((hv0 >> 8) & 3u) << 4)) - 32);
        vals[2] = sc * float(int(((lv0 >> 16) & 15u) | (((hv0 >> 16) & 3u) << 4)) - 32);
        vals[3] = sc * float(int(((lv0 >> 24) & 15u) | (((hv0 >> 24) & 3u) << 4)) - 32);
        vals[4] = sc * float(int((lv1 & 15u) | ((hv1 & 3u) << 4)) - 32);
        vals[5] = sc * float(int(((lv1 >> 8) & 15u) | (((hv1 >> 8) & 3u) << 4)) - 32);
        vals[6] = sc * float(int(((lv1 >> 16) & 15u) | (((hv1 >> 16) & 3u) << 4)) - 32);
        vals[7] = sc * float(int(((lv1 >> 24) & 15u) | (((hv1 >> 24) & 3u) << 4)) - 32);
    } else {
        constexpr auto enc = Encoding(Kind);
        constexpr unsigned bv = unsigned(kadan::gguf::block_values(enc));
        constexpr std::size_t bb = kadan::gguf::block_bytes(enc);
        kadan::gguf::decode_run<enc>(w_row + std::size_t(i / bv) * bb, i % bv, vals);
    }

    const __half2 h0 = __float22half2_rn(make_float2(vals[0], vals[1]));
    const __half2 h1 = __float22half2_rn(make_float2(vals[2], vals[3]));
    const __half2 h2 = __float22half2_rn(make_float2(vals[4], vals[5]));
    const __half2 h3 = __float22half2_rn(make_float2(vals[6], vals[7]));
    uint4 pack;
    memcpy(&pack.x, &h0, sizeof(h0));
    memcpy(&pack.y, &h1, sizeof(h1));
    memcpy(&pack.z, &h2, sizeof(h2));
    memcpy(&pack.w, &h3, sizeof(h3));
    *reinterpret_cast<uint4*>(out) = pack;
}

__global__ void q4_f32_to_fp16_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, std::size_t n
) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = __float2half_rn(src[i]);
}

// Sparse decision readout: computes dot(output_weight[readout_ids[k]], hidden) for
// only the small set of requested token IDs across 4096-row output chunks.
template <int Kind>
__global__ void q4_readout_rows_kernel(
    const unsigned char* const* __restrict__ chunk_ptrs,
    std::size_t row_bytes,
    const std::uint32_t* __restrict__ ids,
    unsigned count,
    const Q4Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    unsigned in_dim,
    float* __restrict__ out
) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned idx = blockIdx.x * 4u + warp;
    if (idx >= count)
        return;
    const unsigned tok = ids[idx];
    const unsigned char* w_row = chunk_ptrs[tok >> kOutputChunkShift]
                                 + std::size_t(tok & kOutputChunkMask) * row_bytes;
    float sums[1];
    q4_warp_dot_row<Kind, 1>(w_row, x_q8, x_f32, in_dim, 1u, sums);
    if (lane == 0u)
        out[idx] = sums[0];
}

// Fused LM-head argmax / Gumbel-Max sampling (stage 1: per-block partial winner).
// Grid: kMaxArgmaxBlocks, Block: 128 threads (4 warps).
__device__ inline float q4_gumbel_noise(std::uint64_t seed, unsigned tok) {
    std::uint64_t z = seed ^ (std::uint64_t(tok) * 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    const float u = fmaxf(float(z >> 40) * (1.0f / 16777216.0f), 1e-7f);
    const float clamped = fminf(u, 1.0f - 1e-7f);
    return -logf(-logf(clamped));
}

template <int Kind>
__global__ void q4_lm_head_argmax_stage1_kernel(
    const unsigned char* const* __restrict__ chunk_ptrs,
    std::size_t row_bytes,
    const Q4Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    const Q4StepParams* __restrict__ step_params,
    unsigned vocab_size,
    float* __restrict__ block_vals,
    unsigned* __restrict__ block_ids,
    unsigned* __restrict__ nonfinite_flag
) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned total_warps = gridDim.x * 4u;
    const unsigned global_warp = blockIdx.x * 4u + warp;

    const unsigned sample_mode = step_params ? step_params->sample_mode : 0u;
    const float inv_temp = step_params ? step_params->inv_temp : 1.0f;
    const std::uint64_t rng_seed = step_params ? step_params->rng_seed : 0ULL;

    float best_val = -1e38f;
    unsigned best_id = 0u;
    unsigned bad = 0u;

    for (unsigned tok = global_warp; tok < vocab_size; tok += total_warps) {
        const unsigned char* w_row = chunk_ptrs[tok >> kOutputChunkShift]
                                     + std::size_t(tok & kOutputChunkMask) * row_bytes;
        float sums[1];
        q4_warp_dot_row<Kind, 1>(w_row, x_q8, x_f32, unsigned(G::n_embd), 1u, sums);
        if (lane == 0u) {
            float v = sums[0];
            if (!isfinite(v)) {
                bad = 1u;
            } else {
                if (sample_mode == 1u)
                    v = v * inv_temp + q4_gumbel_noise(rng_seed, tok);
                if (v > best_val || (v == best_val && tok < best_id)) {
                    best_val = v;
                    best_id = tok;
                }
            }
        }
    }

    __shared__ float s_val[4];
    __shared__ unsigned s_id[4];
    __shared__ unsigned s_bad[4];
    if (lane == 0u) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
        s_bad[warp] = bad;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv = s_val[0];
        unsigned bi = s_id[0];
        unsigned bb = s_bad[0];
        for (unsigned k = 1u; k < 4u; ++k) {
            bb |= s_bad[k];
            if (s_val[k] > bv || (s_val[k] == bv && s_id[k] < bi)) {
                bv = s_val[k];
                bi = s_id[k];
            }
        }
        block_vals[blockIdx.x] = bv;
        block_ids[blockIdx.x] = bi;
        if (bb)
            atomicOr(nonfinite_flag, 1u);
    }
}

__global__ void q4_lm_head_argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const unsigned* __restrict__ block_ids,
    const unsigned* __restrict__ nonfinite_flag,
    unsigned n_blocks,
    Q4ArgmaxOut* __restrict__ out
) {
    __shared__ float s_val[256];
    __shared__ unsigned s_id[256];
    const unsigned tid = threadIdx.x;
    float bv = -1e38f;
    unsigned bi = 0xffffffffu;
    for (unsigned idx = tid; idx < n_blocks; idx += 256u) {
        const float v = block_vals[idx];
        const unsigned id = block_ids[idx];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
    s_val[tid] = bv;
    s_id[tid] = bi;
    __syncthreads();
    for (unsigned stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const unsigned oi = s_id[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_id[tid])) {
                s_val[tid] = ov;
                s_id[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out->token = s_id[0];
        out->nonfinite = *nonfinite_flag;
    }
}

// Batched multi-row LM head greedy argmax: reads `output.weight` (~500 MB) ONCE
// across all `rows` (`rows <= MaxRows`, e.g. 3 in MTP verify) -> 3x less HBM traffic!
template <int Kind, unsigned MaxRows>
__global__ void q4_lm_head_argmax_batch_stage1_kernel(
    const unsigned char* const* __restrict__ chunk_ptrs,
    std::size_t row_bytes,
    const Q4Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    unsigned rows,
    unsigned vocab_size,
    float* __restrict__ block_vals,    // [rows, gridDim.x]
    unsigned* __restrict__ block_ids,  // [rows, gridDim.x]
    unsigned* __restrict__ nonfinite_flag
) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned total_warps = gridDim.x * 4u;
    const unsigned global_warp = blockIdx.x * 4u + warp;

    float best_val[MaxRows];
    unsigned best_id[MaxRows];
#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r) {
        best_val[r] = -1e38f;
        best_id[r] = 0u;
    }
    unsigned bad = 0u;

    for (unsigned tok = global_warp; tok < vocab_size; tok += total_warps) {
        const unsigned char* w_row = chunk_ptrs[tok >> kOutputChunkShift]
                                     + std::size_t(tok & kOutputChunkMask) * row_bytes;
        float sums[MaxRows];
        q4_warp_dot_row<Kind, MaxRows>(
            w_row, x_q8, x_f32, unsigned(G::n_embd), rows, sums
        );
        if (lane == 0u) {
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r) {
                if (r >= rows)
                    break;
                const float v = sums[r];
                if (!isfinite(v)) {
                    bad = 1u;
                } else if (v > best_val[r] || (v == best_val[r] && tok < best_id[r])) {
                    best_val[r] = v;
                    best_id[r] = tok;
                }
            }
        }
    }

    __shared__ float s_val[MaxRows][4];
    __shared__ unsigned s_id[MaxRows][4];
    __shared__ unsigned s_bad[4];
    if (lane == 0u) {
#pragma unroll
        for (unsigned r = 0; r < MaxRows; ++r) {
            s_val[r][warp] = best_val[r];
            s_id[r][warp] = best_id[r];
        }
        s_bad[warp] = bad;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        const unsigned bb = s_bad[0] | s_bad[1] | s_bad[2] | s_bad[3];
        if (bb)
            atomicOr(nonfinite_flag, 1u);
#pragma unroll
        for (unsigned r = 0; r < MaxRows; ++r) {
            if (r >= rows)
                break;
            float bv = s_val[r][0];
            unsigned bi = s_id[r][0];
            for (unsigned k = 1u; k < 4u; ++k) {
                if (s_val[r][k] > bv || (s_val[r][k] == bv && s_id[r][k] < bi)) {
                    bv = s_val[r][k];
                    bi = s_id[r][k];
                }
            }
            block_vals[std::size_t(r) * gridDim.x + blockIdx.x] = bv;
            block_ids[std::size_t(r) * gridDim.x + blockIdx.x] = bi;
        }
    }
}

// Grid: rows, Block: 256 threads.
__global__ void q4_lm_head_argmax_batch_stage2_kernel(
    const float* __restrict__ block_vals,    // [rows, n_blocks]
    const unsigned* __restrict__ block_ids,  // [rows, n_blocks]
    const unsigned* __restrict__ nonfinite_flag,
    unsigned n_blocks,
    Q4ArgmaxOut* __restrict__ out  // [rows]
) {
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const float* rv = block_vals + std::size_t(r) * n_blocks;
    const unsigned* ri = block_ids + std::size_t(r) * n_blocks;
    float bv = -1e38f;
    unsigned bi = 0xffffffffu;
    for (unsigned idx = tid; idx < n_blocks; idx += 256u) {
        const float v = rv[idx];
        const unsigned id = ri[idx];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
    __shared__ float s_val[256];
    __shared__ unsigned s_id[256];
    s_val[tid] = bv;
    s_id[tid] = bi;
    __syncthreads();
    for (unsigned stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const unsigned oi = s_id[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_id[tid])) {
                s_val[tid] = ov;
                s_id[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out[r].token = s_id[0];
        out[r].nonfinite = *nonfinite_flag;
    }
}

// Batched 1-pass LM head logits writer (`rows <= MaxRows`): reads `output.weight`
// (~500 MB) ONCE across all rows and writes `[rows, vocab_size]` logits to L2-hot
// scratch for exact GPU Top-K selection inside CUDA Graphs.
template <int Kind, unsigned MaxRows>
__global__ void q4_lm_head_logits_batch_kernel(
    const unsigned char* const* __restrict__ chunk_ptrs,
    std::size_t row_bytes,
    const Q4Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    unsigned rows,
    unsigned vocab_size,
    float* __restrict__ logits_out,
    unsigned* __restrict__ nonfinite_flag
) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned total_warps = gridDim.x * 4u;
    const unsigned global_warp = blockIdx.x * 4u + warp;

    unsigned bad = 0u;
    for (unsigned tok = global_warp; tok < vocab_size; tok += total_warps) {
        const unsigned char* w_row = chunk_ptrs[tok >> kOutputChunkShift]
                                     + std::size_t(tok & kOutputChunkMask) * row_bytes;
        float sums[MaxRows];
        q4_warp_dot_row<Kind, MaxRows>(
            w_row, x_q8, x_f32, unsigned(G::n_embd), rows, sums
        );
        if (lane == 0u) {
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r) {
                if (r >= rows)
                    break;
                const float v = sums[r];
                if (!isfinite(v))
                    bad = 1u;
                logits_out[std::size_t(r) * vocab_size + tok] = v;
            }
        }
    }
    if (lane == 0u && bad)
        atomicOr(nonfinite_flag, 1u);
}

__device__ inline unsigned q4_float_to_ordered_u32(float f) {
    if (!isfinite(f))
        return 0u;
    if (f == 0.0f)
        f = 0.0f;
    const unsigned bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Grid: rows, Block: 256 threads.
__global__ void q4_topk_reset_kernel(
    Q4TopKState* __restrict__ states,
    const Q4StepParams* __restrict__ step_params,
    unsigned vocab_size
) {
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < 2048u; i += 256u)
        states[r].hist[i] = 0u;
    if (tid == 0u) {
        unsigned k = step_params ? step_params->top_k : 1u;
        if (k == 0u)
            k = 1u;
        if (k > kMaxGpuTopK)
            k = kMaxGpuTopK;
        if (k > vocab_size)
            k = vocab_size;
        states[r].prefix_val = 0u;
        states[r].prefix_mask = 0u;
        states[r].rem_k = k;
        states[r].out_count = 0u;
        states[r].first_eq_tok = 0xffffffffu;
    }
}

// Grid: dim3(64, rows), Block: 256 threads.
template <unsigned Shift, unsigned Mask, bool CheckPrefix>
__global__ void q4_topk_hist_kernel(
    const float* __restrict__ logits,
    Q4TopKState* __restrict__ states,
    unsigned vocab_size
) {
    constexpr unsigned kBins = Mask + 1u;
    __shared__ unsigned s_hist[kBins];
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < kBins; i += 256u)
        s_hist[i] = 0u;
    __syncthreads();

    const unsigned r = blockIdx.y;
    const float* row_logits = logits + std::size_t(r) * vocab_size;
    const unsigned pval = CheckPrefix ? states[r].prefix_val : 0u;
    const unsigned pmask = CheckPrefix ? states[r].prefix_mask : 0u;

    const unsigned stride = gridDim.x * 256u;
    for (unsigned tok = blockIdx.x * 256u + tid; tok < vocab_size; tok += stride) {
        const unsigned u = q4_float_to_ordered_u32(row_logits[tok]);
        if (!CheckPrefix || (u & pmask) == pval)
            atomicAdd(&s_hist[(u >> Shift) & Mask], 1u);
    }
    __syncthreads();

    unsigned* g_hist = states[r].hist;
    for (unsigned i = tid; i < kBins; i += 256u) {
        const unsigned c = s_hist[i];
        if (c)
            atomicAdd(&g_hist[i], c);
    }
}

// Grid: rows, Block: 256 threads.
template <unsigned Shift, unsigned Mask, bool ClearHist>
__global__ void q4_topk_select_bin_kernel(Q4TopKState* __restrict__ states) {
    constexpr unsigned kBins = Mask + 1u;
    constexpr unsigned kPerThread = kBins / 256u;
    __shared__ unsigned s_chunk[256];
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    unsigned* hist = states[r].hist;

    unsigned local_sum = 0u;
#pragma unroll
    for (unsigned j = 0u; j < kPerThread; ++j)
        local_sum += hist[tid * kPerThread + j];
    s_chunk[tid] = local_sum;
    __syncthreads();

    if (tid == 0u) {
        const unsigned rem_k = states[r].rem_k;
        unsigned acc = 0u;
        unsigned chosen_bin = 0u;
        unsigned above = 0u;
        for (int c = 255; c >= 0; --c) {
            const unsigned cs = s_chunk[c];
            if (acc + cs >= rem_k) {
                const int hi = (c + 1) * int(kPerThread) - 1;
                const int lo = c * int(kPerThread);
                for (int b = hi; b >= lo; --b) {
                    const unsigned bc = hist[b];
                    if (acc + bc >= rem_k) {
                        chosen_bin = unsigned(b);
                        above = acc;
                        break;
                    }
                    acc += bc;
                }
                break;
            }
            acc += cs;
        }
        states[r].prefix_val |= (chosen_bin << Shift);
        states[r].prefix_mask |= (Mask << Shift);
        states[r].rem_k = rem_k - above;
    }
    __syncthreads();

    if constexpr (ClearHist) {
        for (unsigned i = tid; i < 2048u; i += 256u)
            hist[i] = 0u;
    }
}

// Grid: dim3(64, rows), Block: 256 threads.
__global__ void q4_topk_gather_kernel(
    const float* __restrict__ logits,
    Q4TopKState* __restrict__ states,
    unsigned vocab_size,
    Q4TopKRowOut* __restrict__ out
) {
    const unsigned r = blockIdx.y;
    const float* row_logits = logits + std::size_t(r) * vocab_size;
    const unsigned thresh_u = states[r].prefix_val;
    const unsigned stride = gridDim.x * 256u;
    for (unsigned tok = blockIdx.x * 256u + threadIdx.x; tok < vocab_size;
         tok += stride) {
        const float v = row_logits[tok];
        const unsigned u = q4_float_to_ordered_u32(v);
        if (u > thresh_u) {
            const unsigned pos = atomicAdd(&states[r].out_count, 1u);
            if (pos < kMaxGpuTopK)
                out[r].items[pos] = {v, tok};
        } else if (u == thresh_u) {
            atomicMin(&states[r].first_eq_tok, tok);
        }
    }
}

// Grid: rows, Block: 256 threads.
// Fills any exact threshold ties in deterministic ascending token-ID order,
// rank-sorts the exact top-K items descending by `(logit, -token)`, and when
// `sample_out != nullptr` applies exact double-precision softmax + top_p + draw.
__global__ void q4_topk_finalize_kernel(
    const float* __restrict__ logits,
    const Q4TopKState* __restrict__ states,
    const Q4StepParams* __restrict__ step_params,
    const unsigned* __restrict__ nonfinite_flag,
    unsigned vocab_size,
    Q4TopKRowOut* __restrict__ out,
    Q4ArgmaxOut* __restrict__ sample_out
) {
    const unsigned r = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const float* row_logits = logits + std::size_t(r) * vocab_size;

    unsigned k = step_params ? step_params->top_k : 1u;
    if (k == 0u)
        k = 1u;
    if (k > kMaxGpuTopK)
        k = kMaxGpuTopK;
    if (k > vocab_size)
        k = vocab_size;

    __shared__ unsigned s_cnt;
    __shared__ unsigned s_match[256];
    __shared__ Q4TopKItem s_in[kMaxGpuTopK];

    if (tid == 0u)
        s_cnt = states[r].out_count;
    __syncthreads();

    const unsigned thresh_u = states[r].prefix_val;
    const unsigned first_eq = states[r].first_eq_tok;
    if (s_cnt < k) {
        if (s_cnt + 1u == k && first_eq < vocab_size) {
            if (tid == 0u) {
                out[r].items[s_cnt] = {row_logits[first_eq], first_eq};
                s_cnt = k;
            }
            __syncthreads();
        } else {
            const unsigned start_tok = (first_eq < vocab_size) ? first_eq : 0u;
            for (unsigned base = start_tok; base < vocab_size && s_cnt < k;
                 base += 256u) {
                const unsigned tok = base + tid;
                unsigned hit = 0u;
                if (tok < vocab_size
                    && q4_float_to_ordered_u32(row_logits[tok]) == thresh_u) {
                    hit = 1u;
                }
                s_match[tid] = hit;
                __syncthreads();
                if (tid == 0u) {
                    for (unsigned j = 0u; j < 256u && s_cnt < k; ++j) {
                        if (s_match[j]) {
                            const unsigned t = base + j;
                            out[r].items[s_cnt] = {row_logits[t], t};
                            ++s_cnt;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    const unsigned final_k = (s_cnt < k) ? s_cnt : k;
    if (tid < final_k)
        s_in[tid] = out[r].items[tid];
    __syncthreads();

    if (tid < final_k) {
        const float li = s_in[tid].logit;
        const unsigned ti = s_in[tid].token;
        unsigned rank = 0u;
        for (unsigned j = 0u; j < final_k; ++j) {
            if (j == tid)
                continue;
            const float lj = s_in[j].logit;
            const unsigned tj = s_in[j].token;
            if (lj > li || (lj == li && tj < ti))
                ++rank;
        }
        out[r].items[rank] = s_in[tid];
    }
    __syncthreads();

    if (tid == 0u) {
        const unsigned nf = *nonfinite_flag;
        out[r].count = final_k;
        out[r].nonfinite = nf;
        if (sample_out != nullptr) {
            unsigned chosen = (final_k > 0u) ? out[r].items[0].token : 0u;
            if (final_k > 1u && step_params != nullptr) {
                const double inv_t = double(step_params->inv_temp);
                const double top_scaled = double(out[r].items[0].logit) * inv_t;
                double probs[kMaxGpuTopK];
                double total = 0.0;
                for (unsigned i = 0u; i < final_k; ++i) {
                    probs[i] = exp(double(out[r].items[i].logit) * inv_t - top_scaled);
                    total += probs[i];
                }
                if (total > 0.0 && isfinite(total)) {
                    for (unsigned i = 0u; i < final_k; ++i)
                        probs[i] /= total;
                    unsigned kept = final_k;
                    const float top_p = step_params->top_p;
                    if (top_p > 0.0f && top_p < 1.0f) {
                        double cum = 0.0;
                        for (unsigned i = 0u; i < final_k; ++i) {
                            cum += probs[i];
                            if (cum >= double(top_p)) {
                                kept = i + 1u;
                                break;
                            }
                        }
                    }
                    double kept_sum = 0.0;
                    for (unsigned i = 0u; i < kept; ++i)
                        kept_sum += probs[i];
                    std::uint64_t z =
                        step_params->rng_seed
                        + 0x9e3779b97f4a7c15ULL * (std::uint64_t(r) + 1ULL);
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                    z ^= (z >> 31);
                    const double u =
                        double(z >> 11) * (1.0 / 9007199254740992.0) * kept_sum;
                    double acc = 0.0;
                    chosen = out[r].items[kept - 1u].token;
                    for (unsigned i = 0u; i < kept; ++i) {
                        acc += probs[i];
                        if (u < acc) {
                            chosen = out[r].items[i].token;
                            break;
                        }
                    }
                }
            }
            sample_out[r].token = chosen;
            sample_out[r].nonfinite = nf;
        }
    }
}

// ============================================================================
// Fused Qwen 4 Architecture Kernels (mHC, PLE, DeltaNet, QSA, MoE, MTP)
// ============================================================================

__device__ inline float q4_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ inline float q4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Broadcast emb [rows, 2048] into 4 identical hyper-connection streams [rows, 8192].
__global__ void q4_init_hc_kernel(
    const float* __restrict__ emb, float* __restrict__ res_hc, unsigned rows
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(rows) * G::hc_dim;
    if (idx >= total)
        return;
    const unsigned t = unsigned(idx / G::hc_dim);
    const unsigned d = unsigned(idx % G::n_embd);
    res_hc[idx] = emb[std::size_t(t) * G::n_embd + d];
}

// Grouped RMSNorm over 4 hyper-connection streams per token:
// Grid: dim3(4, rows), Block: 256 threads.
__global__ void q4_hc_grouped_rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ out
) {
    const unsigned s = blockIdx.x;
    const unsigned t = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const float* src = x + std::size_t(t) * G::hc_dim + std::size_t(s) * G::n_embd;
    const float* w = gamma + std::size_t(s) * G::n_embd;
    float* dst = out + std::size_t(t) * G::hc_dim + std::size_t(s) * G::n_embd;

    float sq = 0.0f;
    for (unsigned d = tid; d < G::n_embd; d += 256u) {
        const float v = src[d];
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem[8];
    const float sum = inkling_gpu_detail::block_sum_256(sq, smem);
    const float scale = rsqrtf(sum * (1.0f / float(G::n_embd)) + G::rms_eps);
    for (unsigned d = tid; d < G::n_embd; d += 256u)
        dst[d] = src[d] * scale * w[d];
}

// Applies inv_hc = 0.25 scaling, SiLU on lo [rows, 256], and optional split of
// merged down_inject [rows, 260] into lo [rows, 256] + inject [rows, 4].
__global__ void q4_hc_down_silu_split_kernel(
    const float* __restrict__ combined,
    float* __restrict__ lo,
    float* __restrict__ inject,
    unsigned rows,
    bool merged
) {
    constexpr float inv_hc = 1.0f / float(G::hc_mult);
    const unsigned t = blockIdx.y;
    const unsigned tid = threadIdx.x;
    if (t >= rows)
        return;
    const unsigned stride =
        merged ? unsigned(G::hc_low_rank + G::hc_mult) : unsigned(G::hc_low_rank);
    const float* src = combined + std::size_t(t) * stride;
    if (tid < G::hc_low_rank)
        lo[std::size_t(t) * G::hc_low_rank + tid] = q4_silu(src[tid] * inv_hc);
    if (merged && inject && tid < G::hc_mult)
        inject[std::size_t(t) * G::hc_mult + tid] = src[G::hc_low_rank + tid] * inv_hc;
}

__global__ void q4_scale_inplace_kernel(float* __restrict__ x, float s, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] *= s;
}

// mixed[t, d] = 0.25 * sum_{s=0..3} xn[t, s, d] * sigmoid(gate[t, s, d]).
__global__ void q4_hc_mix_reduce_kernel(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    unsigned rows
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(rows) * G::n_embd;
    if (idx >= total)
        return;
    const unsigned t = unsigned(idx / G::n_embd);
    const unsigned d = unsigned(idx % G::n_embd);
    const float* xr = xn + std::size_t(t) * G::hc_dim + d;
    const float* gr = gate + std::size_t(t) * G::hc_dim + d;
    float acc = 0.0f;
#pragma unroll
    for (unsigned s = 0; s < G::hc_mult; ++s)
        acc = fmaf(xr[s * G::n_embd], q4_sigmoid(gr[s * G::n_embd]), acc);
    mixed[idx] = acc * (1.0f / float(G::hc_mult));
}

// res_hc[t, s, d] += (2 * sigmoid(inject[t, s])) * block_out[t, d].
__global__ void q4_hc_combine_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    unsigned rows
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(rows) * G::hc_dim;
    if (idx >= total)
        return;
    const unsigned t = unsigned(idx / G::hc_dim);
    const unsigned rem = unsigned(idx % G::hc_dim);
    const unsigned s = rem / G::n_embd;
    const unsigned d = rem % G::n_embd;
    const float w = 2.0f * q4_sigmoid(inject[std::size_t(t) * G::hc_mult + s]);
    res_hc[idx] = fmaf(w, block_out[std::size_t(t) * G::n_embd + d], res_hc[idx]);
}

// PLE (blk.1) per-stream dot product, signed-sqrt sigmoid gate, and value broadcast.
// Grid: dim3(4, rows), Block: 256 threads.
__global__ void q4_ple_gate_kernel(
    const float* __restrict__ key_norm,
    const float* __restrict__ query_norm,
    const float* __restrict__ value,
    float* __restrict__ gated
) {
    const unsigned s = blockIdx.x;
    const unsigned t = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const float* k = key_norm + std::size_t(t) * G::hc_dim + std::size_t(s) * G::n_embd;
    const float* q =
        query_norm + std::size_t(t) * G::hc_dim + std::size_t(s) * G::n_embd;
    const float* v = value + std::size_t(t) * G::n_embd;
    float* dst = gated + std::size_t(t) * G::hc_dim + std::size_t(s) * G::n_embd;

    float dot = 0.0f;
    for (unsigned d = tid; d < G::n_embd; d += 256u)
        dot = fmaf(k[d], q[d], dot);
    __shared__ float smem[8];
    const float total_dot = inkling_gpu_detail::block_sum_256(dot, smem);
    const float scaled = total_dot * rsqrtf(float(G::n_embd));
    const float mag = sqrtf(fmaxf(fabsf(scaled), 1e-6f));
    const float sgn = scaled > 0.0f ? 1.0f : (scaled < 0.0f ? -1.0f : 0.0f);
    const float g = q4_sigmoid(sgn * mag);
    for (unsigned d = tid; d < G::n_embd; d += 256u)
        dst[d] = v[d] * g;
}

// PLE dilated causal depthwise conv1d (k=4, d=3, hist=9) + SiLU + residual add:
//   res_hc += gated + silu(conv1d(conv_in))
// Updates `ple_conv_hist [9, 8192]` in place. When `snap_conv` is non-null and
// `rows <= 4`, saves post-step snapshots for t < rows - 1.
// Grid: (8192 + 255) / 256, Block: 256 threads (1 thread per channel c in 0..8191).
__global__ void q4_ple_dilated_conv_add_kernel(
    float* __restrict__ hist,
    const float* __restrict__ conv_in,
    const float* __restrict__ gated,
    const float* __restrict__ weight,  // [8192, 4]
    float* __restrict__ res_hc,
    unsigned rows,
    float* __restrict__ snap_hist,  // optional: snap[t] at snap_hist + t * snap_stride
    unsigned snap_slots,
    std::size_t snap_stride_floats
) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= G::hc_dim)
        return;
    constexpr unsigned K = unsigned(G::ple_conv_kernel);  // 4
    constexpr unsigned D = unsigned(G::ple_ngram_size);   // 3
    constexpr unsigned H = unsigned(G::ple_conv_hist);    // 9

    float w[K];
#pragma unroll
    for (unsigned k = 0; k < K; ++k)
        w[k] = weight[std::size_t(c) * K + k];

    float ring[H];
#pragma unroll
    for (unsigned h = 0; h < H; ++h)
        ring[h] = hist[std::size_t(h) * G::hc_dim + c];

    for (unsigned t = 0; t < rows; ++t) {
        const float cur = conv_in[std::size_t(t) * G::hc_dim + c];
        // Taps: k=0 -> ring[0], k=1 -> ring[3], k=2 -> ring[6], k=3 -> cur.
        float acc = w[0] * ring[0] + w[1] * ring[D] + w[2] * ring[2 * D] + w[3] * cur;
        const std::size_t off = std::size_t(t) * G::hc_dim + c;
        res_hc[off] += gated[off] + q4_silu(acc);
        // Shift history left by 1 and push `cur` at H - 1.
#pragma unroll
        for (unsigned h = 0; h + 1 < H; ++h)
            ring[h] = ring[h + 1];
        ring[H - 1] = cur;
        if (snap_hist && t < snap_slots) {
            float* dst = snap_hist + std::size_t(t) * snap_stride_floats;
#pragma unroll
            for (unsigned h = 0; h < H; ++h)
                dst[std::size_t(h) * G::hc_dim + c] = ring[h];
        }
    }
#pragma unroll
    for (unsigned h = 0; h < H; ++h)
        hist[std::size_t(h) * G::hc_dim + c] = ring[h];
}

// DeltaNet causal depthwise conv1d (k=4, hist=3) + SiLU over qkv [rows, 8192].
// Also splits merged qkv_z [rows, 12288] when `qkv_stride == 12288`.
// Grid: (8192 + 255) / 256, Block: 256 threads.
__global__ void q4_deltanet_conv_silu_kernel(
    float* __restrict__ hist,          // [3, 8192]
    const float* __restrict__ qkv_in,  // [rows, qkv_stride]
    unsigned qkv_stride,
    const float* __restrict__ weight,  // [8192, 4]
    float* __restrict__ conv_out,      // [rows, 8192]
    unsigned rows,
    float* __restrict__ snap_hist,  // optional: snap[t] at snap_hist + t * snap_stride
    unsigned snap_slots,
    std::size_t snap_stride_floats
) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= G::ssm_conv_channels)
        return;
    const float w0 = weight[std::size_t(c) * 4u + 0u];
    const float w1 = weight[std::size_t(c) * 4u + 1u];
    const float w2 = weight[std::size_t(c) * 4u + 2u];
    const float w3 = weight[std::size_t(c) * 4u + 3u];

    float h0 = hist[0 * G::ssm_conv_channels + c];
    float h1 = hist[1 * G::ssm_conv_channels + c];
    float h2 = hist[2 * G::ssm_conv_channels + c];

    for (unsigned t = 0; t < rows; ++t) {
        const float cur = qkv_in[std::size_t(t) * qkv_stride + c];
        const float y = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * cur)));
        conv_out[std::size_t(t) * G::ssm_conv_channels + c] = q4_silu(y);
        h0 = h1;
        h1 = h2;
        h2 = cur;
        if (snap_hist && t < snap_slots) {
            float* dst = snap_hist + std::size_t(t) * snap_stride_floats;
            dst[0 * G::ssm_conv_channels + c] = h0;
            dst[1 * G::ssm_conv_channels + c] = h1;
            dst[2 * G::ssm_conv_channels + c] = h2;
        }
    }
    hist[0 * G::ssm_conv_channels + c] = h0;
    hist[1 * G::ssm_conv_channels + c] = h1;
    hist[2 * G::ssm_conv_channels + c] = h2;
}

// In-place L2 normalization of Q (16x128) and K (16x128) inside conv_out [rows, 8192].
// Grid: dim3(32, rows) (0..15 = Q heads, 16..31 = K heads), Block: 128 threads.
__global__ void q4_deltanet_l2_norm_kernel(float* __restrict__ conv_out) {
    const unsigned head = blockIdx.x;  // 0..31 (0..15 = Q, 16..31 = K)
    const unsigned t = blockIdx.y;
    const unsigned d = threadIdx.x;  // 0..127
    float* vec = conv_out + std::size_t(t) * G::ssm_conv_channels + head * 128u;
    const float v = vec[d];
    __shared__ float smem[4];
    const float sq = inkling_gpu_detail::block_sum_128(v * v, smem);
    vec[d] = v * rsqrtf(sq + G::rms_eps);
}

// 8x-SM-parallel register-resident Gated DeltaNet recurrence across all 32 value heads:
//   - Grid: dim3(32, 8) = 256 blocks (2 CTAs/SM on RTX 4090!), Block: 128 threads.
//   - Block (hv, v_blk) owns 16 value columns `j = v_blk * 16 + (tid & 15)`.
//   - Thread (j_local = tid & 15, oct = tid >> 4) holds 16 key rows of column j
//     in `s_reg[16]` (half register pressure, 2x occupancy) for the ENTIRE chunk!
//   - Modulo head mapping: `hk = hv % 16`.
__global__ void q4_deltanet_recurrent_kernel(
    float* __restrict__ ssm_state,       // [32, 128, 128]
    const float* __restrict__ conv_out,  // [rows, 8192]
    const float* __restrict__ ba_in,     // [rows, ba_stride] (beta)
    const float* __restrict__ alpha_in,  // [rows, alpha_stride] (alpha)
    unsigned ba_stride,
    unsigned alpha_stride,
    const float* __restrict__ ssm_dt,  // [32]
    const float* __restrict__ ssm_a,   // [32]
    float* __restrict__ out,           // [rows, 4096]
    unsigned rows,
    float* __restrict__ snap_ssm,  // optional: snap[t] at snap_ssm + t * snap_stride
    unsigned snap_slots,
    std::size_t snap_stride_floats
) {
    const unsigned hv = blockIdx.x;      // 0..31
    const unsigned v_blk = blockIdx.y;   // 0..7
    const unsigned hk = hv & 15u;        // hv % 16 (modulo mapping!)
    const unsigned tid = threadIdx.x;    // 0..127
    const unsigned j_local = tid & 15u;  // 0..15 within v_blk
    const unsigned j = v_blk * 16u + j_local;
    const unsigned oct = tid >> 4;  // 0..7 -> key rows [oct*16 .. oct*16+15]
    const unsigned i_base = oct * 16u;
    const float q_scale = rsqrtf(float(G::ssm_state_size));
    const float dt_b = ssm_dt[hv];
    const float a_val = ssm_a[hv];

    float* S_head = ssm_state + std::size_t(hv) * 128u * 128u;
    float s_reg[16];
#pragma unroll
    for (unsigned r = 0; r < 16; ++r)
        s_reg[r] = S_head[(i_base + r) * 128u + j];

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_v[16];
    __shared__ float sh_buf[8][16];
    __shared__ float sh_g;
    __shared__ float sh_beta;

    for (unsigned t = 0; t < rows; ++t) {
        const float* row = conv_out + std::size_t(t) * G::ssm_conv_channels;
        sh_q[tid] = row[hk * 128u + tid] * q_scale;
        sh_k[tid] = row[G::ssm_key_dim + hk * 128u + tid];
        if (oct == 0u)
            sh_v[j_local] = row[2u * G::ssm_key_dim + hv * 128u + j];
        if (tid == 0u) {
            const float beta_raw = ba_in[std::size_t(t) * ba_stride + hv];
            const float alpha_raw = alpha_in[std::size_t(t) * alpha_stride + hv];
            const float x = alpha_raw + dt_b;
            const float sp = x > 20.0f ? x : log1pf(expf(x));
            sh_g = expf(sp * a_val);
            sh_beta = q4_sigmoid(beta_raw);
        }
        __syncthreads();

        const float g = sh_g;
        const float beta = sh_beta;
        float proj_part = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < 16; ++r) {
            const float sv = s_reg[r] * g;
            s_reg[r] = sv;
            proj_part = fmaf(sv, sh_k[i_base + r], proj_part);
        }
        sh_buf[oct][j_local] = proj_part;
        __syncthreads();
        if (oct == 0u) {
            const float s01 = sh_buf[0][j_local] + sh_buf[1][j_local];
            const float s23 = sh_buf[2][j_local] + sh_buf[3][j_local];
            const float s45 = sh_buf[4][j_local] + sh_buf[5][j_local];
            const float s67 = sh_buf[6][j_local] + sh_buf[7][j_local];
            const float proj_sum = (s01 + s23) + (s45 + s67);
            sh_buf[0][j_local] = beta * (sh_v[j_local] - proj_sum);
        }
        __syncthreads();

        const float delta = sh_buf[0][j_local];
        float out_part = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < 16; ++r) {
            const float sv = fmaf(sh_k[i_base + r], delta, s_reg[r]);
            s_reg[r] = sv;
            out_part = fmaf(sv, sh_q[i_base + r], out_part);
        }
        sh_buf[oct][j_local] = out_part;
        __syncthreads();
        if (oct == 0u) {
            const float o01 = sh_buf[0][j_local] + sh_buf[1][j_local];
            const float o23 = sh_buf[2][j_local] + sh_buf[3][j_local];
            const float o45 = sh_buf[4][j_local] + sh_buf[5][j_local];
            const float o67 = sh_buf[6][j_local] + sh_buf[7][j_local];
            out[std::size_t(t) * G::ssm_value_dim + hv * 128u + j] =
                (o01 + o23) + (o45 + o67);
        }
        if (t + 1u < rows)
            __syncthreads();

        if (snap_ssm && t < snap_slots) {
            float* dst = snap_ssm + std::size_t(t) * snap_stride_floats
                         + std::size_t(hv) * 128u * 128u;
#pragma unroll
            for (unsigned r = 0; r < 16; ++r)
                dst[(i_base + r) * 128u + j] = s_reg[r];
        }
    }

#pragma unroll
    for (unsigned r = 0; r < 16; ++r)
        S_head[(i_base + r) * 128u + j] = s_reg[r];
}

// Per-head RMSNorm(out, ssm_norm) * sigmoid(z) (Qwen4 uses sigmoid, NOT SiLU!).
// Grid: dim3(32, rows), Block: 128 threads.
__global__ void q4_deltanet_norm_sigmoid_gate_kernel(
    float* __restrict__ out,
    const float* __restrict__ ssm_norm,
    const float* __restrict__ z_in,
    unsigned z_stride,
    unsigned z_offset
) {
    const unsigned hv = blockIdx.x;
    const unsigned t = blockIdx.y;
    const unsigned d = threadIdx.x;
    float* dst = out + std::size_t(t) * G::ssm_value_dim + hv * 128u;
    const float* z = z_in + std::size_t(t) * z_stride + z_offset + hv * 128u;
    const float v = dst[d];
    __shared__ float smem[4];
    const float sq = inkling_gpu_detail::block_sum_128(v * v, smem);
    const float scale = rsqrtf(sq * (1.0f / 128.0f) + G::rms_eps);
    dst[d] = (v * scale * ssm_norm[d]) * q4_sigmoid(z[d]);
}

// ============================================================================
// QSA (Qwen Sparse Attention) + Lightning Indexer + IMRoPE Kernels
// ============================================================================

// Interleaved M-RoPE (sections = [11, 11, 10, 0] over rotary_dim = 64 -> 32 pairs):
//   d % 3 == 0 -> t (11 pairs: 0, 3, ..., 30)
//   d % 3 == 1 -> h (11 pairs: 1, 4, ..., 31)
//   d % 3 == 2 -> w (10 pairs: 2, 5, ..., 29)
// Rotates pairs (d, d + 32) for d in 0..31; leaves dims 64..head_dim-1 intact.
__device__ inline void q4_apply_imrope_pair(
    float* vec, unsigned d, kadan::Qwen4MropePos mp, unsigned rotary_dim, float base
) {
    const unsigned half = rotary_dim >> 1;
    if (d >= half)
        return;
    const unsigned rem = d % 3u;
    const unsigned p = (rem == 1u) ? mp.h : ((rem == 2u) ? mp.w : mp.t);
    const float theta = float(p) * powf(base, -2.0f * float(d) / float(rotary_dim));
    float s, c;
    __sincosf(theta, &s, &c);
    const float x0 = vec[d];
    const float x1 = vec[d + half];
    vec[d] = x0 * c - x1 * s;
    vec[d + half] = x0 * s + x1 * c;
}

// Splits interleaved [q_h(256), gate_h(256)] from q_gate [rows, 8192], applies
// RMSNorm + IMRoPE(64) to Q, RMSNorm + IMRoPE(64) to K, writes FP16 K/V to mirror,
// applies RMSNorm + IMRoPE(64) to idx_q, and writes raw FP16 idx_k to mirror.
// Grid: dim3(22, rows) (0..15=Q, 16..17=KV, 18..21=idx_q; thread block 16 also
// stores raw idx_k), Block: 256 threads.
__global__ void q4_qsa_prep_qkv_idx_kernel(
    const float* __restrict__ q_gate_in,    // [rows, 8192]
    const float* __restrict__ k_in,         // [rows, 512]
    const float* __restrict__ v_in,         // [rows, 512]
    const float* __restrict__ idx_q_in,     // [rows, 512]
    const float* __restrict__ idx_k_in,     // [rows, 128]
    const float* __restrict__ q_norm,       // [256]
    const float* __restrict__ k_norm,       // [256]
    const float* __restrict__ idx_q_norm,   // [128]
    float* __restrict__ q_out,              // [rows, 4096]
    float* __restrict__ gate_out,           // [rows, 4096]
    float* __restrict__ idx_q_out,          // [rows, 512]
    __half* __restrict__ kv_k_mirror,       // [cap, 512]
    __half* __restrict__ kv_v_mirror,       // [cap, 512]
    __half* __restrict__ idx_k_raw_mirror,  // [cap, 128]
    const Q4StepParams* __restrict__ step_params,
    unsigned position_override,
    const kadan::Qwen4MropePos* __restrict__ mrope_pos,
    unsigned rope_pos_override
) {
    const unsigned kind = blockIdx.x;
    const unsigned t = blockIdx.y;
    const unsigned d = threadIdx.x;  // 0..255
    const unsigned pos = (step_params ? step_params->position : position_override) + t;
    const unsigned rp = (step_params ? step_params->rope_pos : rope_pos_override) + t;
    const kadan::Qwen4MropePos mp =
        mrope_pos ? mrope_pos[t] : kadan::Qwen4MropePos{rp, rp, rp};
    __shared__ float smem[8];

    if (kind < 16u) {
        const unsigned h = kind;
        const float* src_q = q_gate_in + std::size_t(t) * (2u * G::n_embd_q) + h * 512u;
        const float* src_g = src_q + 256u;
        const float v = src_q[d];
        const float sq = inkling_gpu_detail::block_sum_256(v * v, smem);
        const float scale = rsqrtf(sq * (1.0f / 256.0f) + G::rms_eps);
        float* dst_q = q_out + std::size_t(t) * G::n_embd_q + h * 256u;
        float* dst_g = gate_out + std::size_t(t) * G::n_embd_q + h * 256u;
        dst_q[d] = v * scale * q_norm[d];
        dst_g[d] = src_g[d];
        __syncthreads();
        q4_apply_imrope_pair(dst_q, d, mp, unsigned(G::rope_dim), G::rope_base);
    } else if (kind < 18u) {
        const unsigned h = kind - 16u;
        const float* src_k = k_in + std::size_t(t) * G::n_embd_kv + h * 256u;
        const float* src_v = v_in + std::size_t(t) * G::n_embd_kv + h * 256u;
        const float v = src_k[d];
        const float sq = inkling_gpu_detail::block_sum_256(v * v, smem);
        const float scale = rsqrtf(sq * (1.0f / 256.0f) + G::rms_eps);
        __shared__ float s_k[256];
        s_k[d] = v * scale * k_norm[d];
        __syncthreads();
        q4_apply_imrope_pair(s_k, d, mp, unsigned(G::rope_dim), G::rope_base);
        __syncthreads();
        kv_k_mirror[std::size_t(pos) * G::n_embd_kv + h * 256u + d] =
            __float2half_rn(s_k[d]);
        kv_v_mirror[std::size_t(pos) * G::n_embd_kv + h * 256u + d] =
            __float2half_rn(src_v[d]);
        if (h == 0u && d < G::idx_dim) {
            idx_k_raw_mirror[std::size_t(pos) * G::idx_dim + d] =
                __float2half_rn(idx_k_in[std::size_t(t) * G::idx_dim + d]);
        }
    } else {
        const unsigned h = kind - 18u;  // 0..3
        float v = 0.0f;
        float* dst = idx_q_out + std::size_t(t) * 512u + h * 128u;
        if (d < G::idx_dim) {
            const float* src = idx_q_in + std::size_t(t) * 512u + h * 128u;
            v = src[d];
        }
        // Full 256-thread block reduction (threads 128..255 contribute 0) so
        // every thread reaches every __syncthreads() cleanly.
        const float total_sq = inkling_gpu_detail::block_sum_256(v * v, smem);
        const float scale = rsqrtf(total_sq * (1.0f / 128.0f) + G::rms_eps);
        if (d < G::idx_dim)
            dst[d] = v * scale * idx_q_norm[d];
        __syncthreads();
        if (d < G::idx_dim)
            q4_apply_imrope_pair(dst, d, mp, unsigned(G::rope_dim), G::rope_base);
    }
}

// Pools newly completed 4-token blocks of raw idx_k -> RMSNorm -> IMRoPE(rep_pos) ->
// FP16 idx_k_pooled[b].
// Grid: num_blocks_to_pool (or 1 during single-token decode), Block: 128 threads.
__global__ void q4_qsa_pool_idx_k_kernel(
    const __half* __restrict__ idx_k_raw,
    const float* __restrict__ idx_k_norm,
    __half* __restrict__ idx_k_pooled,
    const Q4StepParams* __restrict__ step_params,
    unsigned first_pos_override,
    unsigned rows,
    const kadan::Qwen4MropePos* __restrict__ mrope_pos,
    unsigned rope_delta_override
) {
    const unsigned first_pos = step_params ? step_params->position : first_pos_override;
    const unsigned end_pos = first_pos + rows;
    const unsigned first_b = first_pos >> 2;
    const unsigned end_b = end_pos >> 2;  // exclusive (complete blocks only)
    const unsigned b = first_b + blockIdx.x;
    if (b >= end_b)
        return;
    const unsigned d = threadIdx.x;  // 0..127
    const unsigned p0 = b << 2;
    float mean = 0.25f
                 * (__half2float(idx_k_raw[std::size_t(p0 + 0u) * 128u + d])
                    + __half2float(idx_k_raw[std::size_t(p0 + 1u) * 128u + d])
                    + __half2float(idx_k_raw[std::size_t(p0 + 2u) * 128u + d])
                    + __half2float(idx_k_raw[std::size_t(p0 + 3u) * 128u + d]));
    __shared__ float smem[4];
    const float sq = inkling_gpu_detail::block_sum_128(mean * mean, smem);
    const float scale = rsqrtf(sq * (1.0f / 128.0f) + G::rms_eps);
    __shared__ float s_k[128];
    s_k[d] = mean * scale * idx_k_norm[d];
    __syncthreads();
    kadan::Qwen4MropePos mp{};
    if (!step_params && mrope_pos && p0 >= first_pos && (p0 - first_pos) < rows) {
        mp = mrope_pos[p0 - first_pos];
    } else {
        const unsigned delta = step_params
                                   ? (step_params->position - step_params->rope_pos)
                                   : rope_delta_override;
        const unsigned rp = p0 >= delta ? (p0 - delta) : 0u;
        mp = kadan::Qwen4MropePos{rp, rp, rp};
    }
    q4_apply_imrope_pair(s_k, d, mp, unsigned(G::rope_dim), G::rope_base);
    __syncthreads();
    idx_k_pooled[std::size_t(b) * 128u + d] = __float2half_rn(s_k[d]);
}

// Lightning Indexer block scoring for sparse QSA (`visible > 2048`):
// Computes score[t, b] = (1/sqrt(128)) * sum_{h=0..3} max(0, dot(idx_q[t, h],
// idx_k_pooled[b])) using vectorized uint2/float4 coalesced loads.
// Grid: dim3((n_pools + 3) / 4, rows), Block: 128 threads (4 warps = 4 blocks).
__global__ void q4_qsa_score_pools_kernel(
    const float* __restrict__ idx_q,        // [rows, 4, 128]
    const __half* __restrict__ idx_k_pool,  // [n_pools, 128]
    float* __restrict__ scores,             // [rows, n_pools]
    unsigned n_pools,
    const Q4StepParams* __restrict__ step_params,
    unsigned first_pos_override
) {
    const unsigned t = blockIdx.y;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned b = blockIdx.x * 4u + warp;
    if (b >= n_pools)
        return;
    const unsigned first_pos = step_params ? step_params->position : first_pos_override;
    const unsigned visible_pools = (first_pos + t + 1u) >> 2;
    if (b >= visible_pools) {
        if (lane == 0u)
            scores[std::size_t(t) * n_pools + b] = -1e38f;
        return;
    }
    // 128 FP16 = 32 lanes x 4 FP16 (one aligned uint2 per lane).
    const uint2 kpack =
        reinterpret_cast<const uint2*>(idx_k_pool + std::size_t(b) * 128u)[lane];
    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kpack.y));

    float total = 0.0f;
    const float* qt = idx_q + std::size_t(t) * 512u;
#pragma unroll
    for (unsigned h = 0; h < 4u; ++h) {
        const float4 qv = reinterpret_cast<const float4*>(qt + h * 128u)[lane];
        float d = fmaf(qv.x, k01.x, fmaf(qv.y, k01.y, fmaf(qv.z, k23.x, qv.w * k23.y)));
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            d += __shfl_down_sync(0xffffffffu, d, off);
        if (lane == 0u && d > 0.0f)
            total += d;
    }
    if (lane == 0u)
        scores[std::size_t(t) * n_pools + b] = total * rsqrtf(128.0f);
}

// 100%-GPU Exact Lightning Indexer Top-512 block selection via 4-pass 8-bit radix
// select + ascending-order ballot compaction (zero D2H, zero CPU sort, zero H2D,
// exact tie-breaking: smallest block index wins, CUDA Graph capturable!).
// Grid: rows, Block: 256 threads.
__global__ void q4_qsa_topk_pools_kernel(
    const float* __restrict__ scores,  // [rows, n_pools]
    unsigned n_pools,
    const Q4StepParams* __restrict__ step_params,
    unsigned first_pos_override,
    unsigned sel_stride,
    std::uint32_t* __restrict__ sel_pos,  // [rows, sel_stride]
    std::uint32_t* __restrict__ sel_cnt   // [rows]
) {
    const unsigned row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned first_pos = step_params ? step_params->position : first_pos_override;
    const unsigned vis = first_pos + row + 1u;
    const unsigned vis_pools = vis >> 2;
    constexpr unsigned K = unsigned(G::idx_top_k / G::idx_compress_ratio);  // 512
    std::uint32_t* dst = sel_pos + std::size_t(row) * sel_stride;

    if (vis_pools <= K) {
        for (unsigned p = tid; p < vis; p += 256u)
            dst[p] = p;
        if (tid == 0u)
            sel_cnt[row] = vis;
        return;
    }

    auto float_to_ord = [](float f) -> unsigned {
        const unsigned u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    const float* sr = scores + std::size_t(row) * n_pools;
    __shared__ unsigned s_hist[256];
    __shared__ unsigned s_prefix;
    __shared__ unsigned s_rem;
    __shared__ unsigned s_eq_w[8];
    __shared__ unsigned s_take_w[8];
    __shared__ unsigned s_out_idx;
    __shared__ unsigned s_eq_used;

    unsigned prefix = 0u;
    unsigned rem = K;
    for (unsigned pass = 0u; pass < 4u; ++pass) {
        const unsigned shift = 24u - pass * 8u;
        const unsigned mask = pass == 0u ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();
        for (unsigned b = tid; b < vis_pools; b += 256u) {
            const unsigned key = float_to_ord(sr[b]);
            if ((key & mask) == prefix)
                atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            for (int bin = 255; bin >= 0; --bin) {
                const unsigned c = s_hist[bin];
                if (c >= rem) {
                    prefix |= (unsigned(bin) << shift);
                    break;
                }
                rem -= c;
            }
            s_prefix = prefix;
            s_rem = rem;
        }
        __syncthreads();
        prefix = s_prefix;
        rem = s_rem;
    }

    const unsigned thresh = prefix;
    const unsigned eq_quota = rem;
    if (tid == 0u) {
        s_out_idx = 0u;
        s_eq_used = 0u;
    }
    __syncthreads();

    const unsigned lane_mask = (1u << lane) - 1u;
    for (unsigned b0 = 0u; b0 < vis_pools; b0 += 256u) {
        const unsigned b = b0 + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (b < vis_pools) {
            const unsigned key = float_to_ord(sr[b]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }
        const unsigned eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        const unsigned eq_l_off = __popc(eq_ballot & lane_mask);
        if (lane == 0u)
            s_eq_w[warp] = __popc(eq_ballot);
        __syncthreads();
        unsigned eq_before = 0u;
        unsigned eq_chunk = 0u;
#pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) {
            const unsigned c = s_eq_w[w];
            if (w < warp)
                eq_before += c;
            eq_chunk += c;
        }
        const unsigned eq_rank = s_eq_used + eq_before + eq_l_off;
        const bool take = is_gt || (is_eq && eq_rank < eq_quota);

        const unsigned take_ballot = __ballot_sync(0xffffffffu, take);
        const unsigned take_l_off = __popc(take_ballot & lane_mask);
        if (lane == 0u)
            s_take_w[warp] = __popc(take_ballot);
        __syncthreads();
        unsigned take_before = 0u;
        unsigned take_chunk = 0u;
#pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) {
            const unsigned c = s_take_w[w];
            if (w < warp)
                take_before += c;
            take_chunk += c;
        }
        if (take) {
            const unsigned out_b = s_out_idx + take_before + take_l_off;
            const unsigned p0 = b << 2;
            dst[out_b * 4u + 0u] = p0;
            dst[out_b * 4u + 1u] = p0 + 1u;
            dst[out_b * 4u + 2u] = p0 + 2u;
            dst[out_b * 4u + 3u] = p0 + 3u;
        }
        __syncthreads();
        if (tid == 0u) {
            s_eq_used += eq_chunk;
            s_out_idx += take_chunk;
        }
        __syncthreads();
    }

    const unsigned tail_base = vis_pools << 2;
    const unsigned tail_cnt = vis - tail_base;
    if (tid < tail_cnt)
        dst[K * 4u + tid] = tail_base + tid;
    if (tid == 0u)
        sel_cnt[row] = K * 4u + tail_cnt;
}

// 8x-GQA-Shared QSA Split-KV Decode Attention (rows <= 4):
//   - Grid: dim3(kQsaDecodeSplits, 2 * rows) (1 block per (split, row, hkv)).
//   - Block: 256 threads = 8 warps (1 warp per Q head sharing the same KV head!).
//   - Cooperatively loads TILE_K = 16 K/V rows into 16 KB shared memory using
//     128-bit uint4 transactions -> 8x less KV HBM traffic and 16x fewer barriers!
__global__ void q4_qsa_attend_stage1_kernel(
    const float* __restrict__ q_in,             // [rows, 16, 256]
    const __half* __restrict__ k_mirror,        // [cap, 2, 256]
    const __half* __restrict__ v_mirror,        // [cap, 2, 256]
    const std::uint32_t* __restrict__ sel_pos,  // optional [rows, max_sel]
    const std::uint32_t* __restrict__ sel_cnt,  // optional [rows]
    unsigned sel_stride,
    const Q4StepParams* __restrict__ step_params,
    unsigned first_pos_override,
    float* __restrict__ partials  // [rows, 16, kQsaDecodeSplits, 258]
) {
    constexpr unsigned kTileK = 16u;
    const unsigned split = blockIdx.x;
    const unsigned hkv_row = blockIdx.y;
    const unsigned row = hkv_row >> 1;
    const unsigned hkv = hkv_row & 1u;
    const unsigned warp = threadIdx.x >> 5;  // 0..7 (8 Q heads per KV head)
    const unsigned lane = threadIdx.x & 31u;
    const unsigned hq = hkv * 8u + warp;
    const unsigned hq_row = row * 16u + hq;

    const unsigned first_pos = step_params ? step_params->position : first_pos_override;
    const unsigned visible = first_pos + row + 1u;
    const unsigned n_kv = sel_pos ? sel_cnt[row] : visible;
    const unsigned chunk = (n_kv + kQsaDecodeSplits - 1u) / kQsaDecodeSplits;
    const unsigned p_beg = split * chunk;
    const unsigned p_end = min(n_kv, p_beg + chunk);

    const float scale = rsqrtf(float(G::head_dim));
    const float4* qh4 = reinterpret_cast<const float4*>(
        q_in + std::size_t(row) * G::n_embd_q + hq * 256u
    );
    const float4 qa = qh4[lane * 2u];
    const float4 qb = qh4[lane * 2u + 1u];
    const float qv[8] = {
        qa.x * scale,
        qa.y * scale,
        qa.z * scale,
        qa.w * scale,
        qb.x * scale,
        qb.y * scale,
        qb.z * scale,
        qb.w * scale
    };

    float m_max = -1e38f;
    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    __shared__ uint4 s_k[kTileK][32];
    __shared__ uint4 s_v[kTileK][32];

    for (unsigned idx0 = p_beg; idx0 < p_end; idx0 += kTileK) {
        const unsigned tile_n = min(kTileK, p_end - idx0);
        // 8 warps load 16 K and 16 V rows in 2 passes (32 lanes x 16B = 512B/row).
#pragma unroll
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            const unsigned rk = pass * 8u + warp;
            if (rk < tile_n) {
                const unsigned idx = idx0 + rk;
                const unsigned p =
                    sel_pos ? sel_pos[std::size_t(row) * sel_stride + idx] : idx;
                const std::size_t kv_off = std::size_t(p) * G::n_embd_kv + hkv * 256u;
                s_k[rk][lane] = reinterpret_cast<const uint4*>(k_mirror + kv_off)[lane];
                s_v[rk][lane] = reinterpret_cast<const uint4*>(v_mirror + kv_off)[lane];
            }
        }
        __syncthreads();

        for (unsigned rk = 0u; rk < tile_n; ++rk) {
            const uint4 ku = s_k[rk][lane];
            const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
            const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&ku.z));
            const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&ku.w));
            float dot = fmaf(
                qv[0],
                k0.x,
                fmaf(
                    qv[1],
                    k0.y,
                    fmaf(
                        qv[2],
                        k1.x,
                        fmaf(
                            qv[3],
                            k1.y,
                            fmaf(
                                qv[4],
                                k2.x,
                                fmaf(qv[5], k2.y, fmaf(qv[6], k3.x, qv[7] * k3.y))
                            )
                        )
                    )
                )
            );
#pragma unroll
            for (unsigned off = 16u; off; off >>= 1)
                dot += __shfl_xor_sync(0xffffffffu, dot, off);

            const float m_new = fmaxf(m_max, dot);
            const float alpha = l_sum > 0.0f ? expf(m_max - m_new) : 0.0f;
            const float prob = expf(dot - m_new);

            const uint4 vu = s_v[rk][lane];
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
            const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vu.z));
            const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vu.w));
            acc[0] = fmaf(acc[0], alpha, prob * v0.x);
            acc[1] = fmaf(acc[1], alpha, prob * v0.y);
            acc[2] = fmaf(acc[2], alpha, prob * v1.x);
            acc[3] = fmaf(acc[3], alpha, prob * v1.y);
            acc[4] = fmaf(acc[4], alpha, prob * v2.x);
            acc[5] = fmaf(acc[5], alpha, prob * v2.y);
            acc[6] = fmaf(acc[6], alpha, prob * v3.x);
            acc[7] = fmaf(acc[7], alpha, prob * v3.y);
            l_sum = fmaf(l_sum, alpha, prob);
            m_max = m_new;
        }
        __syncthreads();
    }

    float* out = partials + (std::size_t(hq_row) * kQsaDecodeSplits + split) * 258u;
#pragma unroll
    for (unsigned c = 0u; c < 8u; ++c)
        out[lane * 8u + c] = acc[c];
    if (lane == 0u) {
        out[256] = m_max;
        out[257] = l_sum;
    }
}

// Stage 2: Combine splits + apply Qwen4 sigmoid output gate -> out [rows, 4096].
// Grid: dim3(16, rows), Block: 256 threads.
__global__ void q4_qsa_attend_stage2_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ gate,
    float* __restrict__ out
) {
    const unsigned hq = blockIdx.x;
    const unsigned row = blockIdx.y;
    const unsigned d = threadIdx.x;  // 0..255
    const unsigned hq_row = row * 16u + hq;
    const float* base = partials + std::size_t(hq_row) * kQsaDecodeSplits * 258u;

    float m_max = -1e38f;
#pragma unroll
    for (unsigned s = 0; s < kQsaDecodeSplits; ++s) {
        const float l = base[s * 258u + 257u];
        if (l > 0.0f)
            m_max = fmaxf(m_max, base[s * 258u + 256u]);
    }
    float l_tot = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (unsigned s = 0; s < kQsaDecodeSplits; ++s) {
        const float l = base[s * 258u + 257u];
        if (l > 0.0f) {
            const float w = expf(base[s * 258u + 256u] - m_max);
            l_tot = fmaf(w, l, l_tot);
            acc = fmaf(w, base[s * 258u + d], acc);
        }
    }
    const float norm_val = l_tot > 0.0f ? (acc / l_tot) : 0.0f;
    const std::size_t off = std::size_t(row) * G::n_embd_q + hq * 256u + d;
    out[off] = norm_val * q4_sigmoid(gate[off]);
}

// 8x-GQA-Tiled Prefill QSA attention:
//   - Grid: dim3(2, rows) (1 block per (hkv, row)), Block: 256 threads = 8 warps
//     (all 8 Q heads per KV head share each 16-token KV tile in shared memory!).
//   - Handles both dense (`sel_pos == nullptr`) and sparse (`sel_pos != nullptr`).
__global__ void q4_qsa_attend_prefill_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate,
    const __half* __restrict__ k_mirror,
    const __half* __restrict__ v_mirror,
    const std::uint32_t* __restrict__ sel_pos,
    const std::uint32_t* __restrict__ sel_cnt,
    unsigned sel_stride,
    unsigned first_pos,
    float* __restrict__ out
) {
    constexpr unsigned kTileK = 16u;
    const unsigned hkv = blockIdx.x;  // 0..1
    const unsigned row = blockIdx.y;
    const unsigned warp = threadIdx.x >> 5;  // 0..7
    const unsigned lane = threadIdx.x & 31u;
    const unsigned hq = hkv * 8u + warp;
    const unsigned visible = first_pos + row + 1u;
    const unsigned n_kv = sel_pos ? sel_cnt[row] : visible;

    const float scale = rsqrtf(float(G::head_dim));
    const std::size_t q_off = std::size_t(row) * G::n_embd_q + hq * 256u;
    const float4* qh4 = reinterpret_cast<const float4*>(q_in + q_off);
    const float4 qa = qh4[lane * 2u];
    const float4 qb = qh4[lane * 2u + 1u];
    const float qv[8] = {
        qa.x * scale,
        qa.y * scale,
        qa.z * scale,
        qa.w * scale,
        qb.x * scale,
        qb.y * scale,
        qb.z * scale,
        qb.w * scale
    };

    float m_max = -1e38f;
    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    __shared__ uint4 s_k[kTileK][32];
    __shared__ uint4 s_v[kTileK][32];

    for (unsigned idx0 = 0u; idx0 < n_kv; idx0 += kTileK) {
        const unsigned tile_n = min(kTileK, n_kv - idx0);
#pragma unroll
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            const unsigned rk = pass * 8u + warp;
            if (rk < tile_n) {
                const unsigned idx = idx0 + rk;
                const unsigned p =
                    sel_pos ? sel_pos[std::size_t(row) * sel_stride + idx] : idx;
                const std::size_t kv_off = std::size_t(p) * G::n_embd_kv + hkv * 256u;
                s_k[rk][lane] = reinterpret_cast<const uint4*>(k_mirror + kv_off)[lane];
                s_v[rk][lane] = reinterpret_cast<const uint4*>(v_mirror + kv_off)[lane];
            }
        }
        __syncthreads();

        for (unsigned rk = 0u; rk < tile_n; ++rk) {
            const uint4 ku = s_k[rk][lane];
            const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
            const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&ku.z));
            const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&ku.w));
            float dot = fmaf(
                qv[0],
                k0.x,
                fmaf(
                    qv[1],
                    k0.y,
                    fmaf(
                        qv[2],
                        k1.x,
                        fmaf(
                            qv[3],
                            k1.y,
                            fmaf(
                                qv[4],
                                k2.x,
                                fmaf(qv[5], k2.y, fmaf(qv[6], k3.x, qv[7] * k3.y))
                            )
                        )
                    )
                )
            );
#pragma unroll
            for (unsigned off = 16u; off; off >>= 1)
                dot += __shfl_xor_sync(0xffffffffu, dot, off);

            const float m_new = fmaxf(m_max, dot);
            const float alpha = l_sum > 0.0f ? expf(m_max - m_new) : 0.0f;
            const float prob = expf(dot - m_new);

            const uint4 vu = s_v[rk][lane];
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
            const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vu.z));
            const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vu.w));
            acc[0] = fmaf(acc[0], alpha, prob * v0.x);
            acc[1] = fmaf(acc[1], alpha, prob * v0.y);
            acc[2] = fmaf(acc[2], alpha, prob * v1.x);
            acc[3] = fmaf(acc[3], alpha, prob * v1.y);
            acc[4] = fmaf(acc[4], alpha, prob * v2.x);
            acc[5] = fmaf(acc[5], alpha, prob * v2.y);
            acc[6] = fmaf(acc[6], alpha, prob * v3.x);
            acc[7] = fmaf(acc[7], alpha, prob * v3.y);
            l_sum = fmaf(l_sum, alpha, prob);
            m_max = m_new;
        }
        __syncthreads();
    }

    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    const float4* gh4 = reinterpret_cast<const float4*>(gate + q_off);
    const float4 ga = gh4[lane * 2u];
    const float4 gb = gh4[lane * 2u + 1u];
    float4 oa{
        (acc[0] * inv_l) * q4_sigmoid(ga.x),
        (acc[1] * inv_l) * q4_sigmoid(ga.y),
        (acc[2] * inv_l) * q4_sigmoid(ga.z),
        (acc[3] * inv_l) * q4_sigmoid(ga.w)
    };
    float4 ob{
        (acc[4] * inv_l) * q4_sigmoid(gb.x),
        (acc[5] * inv_l) * q4_sigmoid(gb.y),
        (acc[6] * inv_l) * q4_sigmoid(gb.z),
        (acc[7] * inv_l) * q4_sigmoid(gb.w)
    };
    auto* oh4 = reinterpret_cast<float4*>(out + q_off);
    oh4[lane * 2u] = oa;
    oh4[lane * 2u + 1u] = ob;
}

// ============================================================================
// MoE Router + Indirect Decode Kernels + Shared Expert + Scatter/Gather
// ============================================================================

// Softmax over 256 router logits + top-8 selection + renorm * weight_scale.
// Grid: rows, Block: 256 threads (1 thread per expert).
__global__ void q4_moe_router_topk_kernel(
    const float* __restrict__ logits,
    unsigned* __restrict__ top_idx,
    float* __restrict__ top_w,
    float weight_scale
) {
    const unsigned t = blockIdx.x;
    const unsigned e = threadIdx.x;
    const float v = logits[std::size_t(t) * G::n_experts + e];
    __shared__ float s_val[256];
    __shared__ float s_tmp[8];
    __shared__ float s_sum[8];
    s_val[e] = v;
    __syncthreads();

    // Max reduction
    float mx = v;
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if ((e & 31u) == 0u)
        s_tmp[e >> 5] = mx;
    __syncthreads();
    if (e < 32u) {
        float m = e < 8u ? s_tmp[e] : -1e38f;
#pragma unroll
        for (unsigned off = 4; off; off >>= 1)
            m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (e == 0u)
            s_tmp[0] = m;
    }
    __syncthreads();
    const float max_v = s_tmp[0];
    const float p = expf(v - max_v);
    const float sum_p = inkling_gpu_detail::block_sum_256(p, s_sum);
    s_val[e] = sum_p > 0.0f ? (p / sum_p) : 0.0f;
    __syncthreads();

    // Thread 0 picks top-8 deterministically (256 * 8 = 2048 comparisons, ~1 us).
    if (e == 0u) {
        float wsum = 0.0f;
        unsigned chosen[G::n_experts_used];
        float vals[G::n_experts_used];
        for (unsigned k = 0; k < G::n_experts_used; ++k) {
            float best = -1.0f;
            unsigned bi = 0u;
            for (unsigned i = 0; i < G::n_experts; ++i) {
                if (s_val[i] > best) {
                    best = s_val[i];
                    bi = i;
                }
            }
            chosen[k] = bi;
            vals[k] = best;
            wsum += best;
            s_val[bi] = -2.0f;
        }
        const float inv = wsum > 1e-20f ? (weight_scale / wsum) : 0.0f;
        for (unsigned k = 0; k < G::n_experts_used; ++k) {
            top_idx[std::size_t(t) * G::n_experts_used + k] = chosen[k];
            top_w[std::size_t(t) * G::n_experts_used + k] = vals[k] * inv;
        }
    }
}

// Indirect GPU MoE gate+up+SiLU for resident layers during decode (`rows <= 4`):
// Separate gate_exps + up_exps (Unsloth GGUF format).
// Grid: dim3(512 / 4, rows * 8), Block: 128 threads (4 warps = 4 hidden units).
template <int GateKind, int UpKind>
__global__ void q4_moe_gate_up_silu_indirect_kernel(
    const unsigned char* const* __restrict__ gate_ptrs,
    const unsigned char* const* __restrict__ up_ptrs,
    std::size_t gate_row_bytes,
    std::size_t up_row_bytes,
    const unsigned* __restrict__ top_idx,
    const Q4Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    float* __restrict__ mid,  // [rows * 8, 512]
    bool merged_gate_up,
    unsigned* __restrict__ expert_freq  // optional [256] counter for hybrid promotion
) {
    const unsigned slot = blockIdx.y;
    const unsigned row = slot / unsigned(G::n_experts_used);
    const unsigned exp_id = top_idx[slot];
    if (expert_freq && blockIdx.x == 0u && threadIdx.x == 0u)
        atomicAdd(&expert_freq[exp_id], 1u);
    const unsigned char* g_base = gate_ptrs[exp_id];
    if (!g_base)
        return;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned h = blockIdx.x * 4u + warp;
    if (h >= G::n_ff_exp)
        return;

    const unsigned n_blocks = unsigned(G::n_embd >> 5);
    const Q4Q8Block* xq = x_q8 + std::size_t(row) * n_blocks;
    const float* xf = x_f32 + std::size_t(row) * G::n_embd;

    float gsum[1], usum[1];
    q4_warp_dot_row<GateKind, 1>(
        g_base + std::size_t(h) * gate_row_bytes, xq, xf, unsigned(G::n_embd), 1u, gsum
    );
    const unsigned char* u_row =
        merged_gate_up ? (g_base + std::size_t(G::n_ff_exp + h) * gate_row_bytes)
                       : (up_ptrs[exp_id] + std::size_t(h) * up_row_bytes);
    q4_warp_dot_row<UpKind, 1>(u_row, xq, xf, unsigned(G::n_embd), 1u, usum);
    if (lane == 0u)
        mid[std::size_t(slot) * G::n_ff_exp + h] = q4_silu(gsum[0]) * usum[0];
}

// Indirect GPU MoE down + weighted sum across the 8 selected experts for each row.
// When DownKind uses Q8 (`n_ff_exp == 512` -> 16 blocks), each warp processes 2 output
// dims (16 lanes/row = 100% lane utilization, 8 cols/CTA, grid = dim3(2048/8, rows)).
// Otherwise falls back to 1 warp/col (4 cols/CTA, grid = dim3(2048/4, rows)).
template <int DownKind>
__global__ void q4_moe_down_reduce_indirect_kernel(
    const unsigned char* const* __restrict__ down_ptrs,
    std::size_t down_row_bytes,
    const unsigned* __restrict__ top_idx,
    const float* __restrict__ top_w,
    const Q4Q8Block* __restrict__ mid_q8,
    const float* __restrict__ mid_f32,
    float* __restrict__ out  // [rows, 2048]
) {
    const unsigned row = blockIdx.y;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    constexpr unsigned n_blocks = unsigned(G::n_ff_exp >> 5);  // 16

    if constexpr (q4_kind_uses_q8<DownKind>() && n_blocks == 16u) {
        const unsigned sub = lane >> 4;  // 0..1 -> 2 output cols per warp!
        const unsigned b = lane & 15u;   // 0..15 -> exact 1 block per lane!
        const unsigned col = blockIdx.x * 8u + warp * 2u + sub;
        if (col >= G::n_embd)
            return;

        float total = 0.0f;
        for (unsigned k = 0; k < G::n_experts_used; ++k) {
            const unsigned slot = row * unsigned(G::n_experts_used) + k;
            const unsigned exp_id = top_idx[slot];
            const unsigned char* d_base = down_ptrs[exp_id];
            if (!d_base)
                continue;
            float dsum[1] = {0.0f};
            q4_accum_q8_block<DownKind, 1>(
                d_base + std::size_t(col) * down_row_bytes,
                mid_q8 + std::size_t(slot) * n_blocks,
                n_blocks,
                b,
                1u,
                dsum
            );
#pragma unroll
            for (unsigned off = 8; off; off >>= 1)
                dsum[0] += __shfl_down_sync(0xffffffffu, dsum[0], off, 16);
            if (b == 0u)
                total = fmaf(top_w[slot], dsum[0], total);
        }
        if (b == 0u)
            out[std::size_t(row) * G::n_embd + col] = total;
    } else {
        const unsigned col = blockIdx.x * 4u + warp;
        if (col >= G::n_embd)
            return;

        float total = 0.0f;
        for (unsigned k = 0; k < G::n_experts_used; ++k) {
            const unsigned slot = row * unsigned(G::n_experts_used) + k;
            const unsigned exp_id = top_idx[slot];
            const unsigned char* d_base = down_ptrs[exp_id];
            if (!d_base)
                continue;
            float dsum[1];
            q4_warp_dot_row<DownKind, 1>(
                d_base + std::size_t(col) * down_row_bytes,
                mid_q8 + std::size_t(slot) * n_blocks,
                mid_f32 + std::size_t(slot) * G::n_ff_exp,
                unsigned(G::n_ff_exp),
                1u,
                dsum
            );
            if (lane == 0u)
                total = fmaf(top_w[slot], dsum[0], total);
        }
        if (lane == 0u)
            out[std::size_t(row) * G::n_embd + col] = total;
    }
}

__global__ void q4_silu_mul_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    std::size_t n
) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = q4_silu(gate[i]) * up[i];
}

// Shared expert sigmoid gate + add into block_out:
//   g = sigmoid(dot(ffn_h[t], ffn_gate_inp_shexp))
//   block_out[t, d] = moe_out[t, d] + g * shexp_out[t, d]
// Grid: rows, Block: 256 threads.
__global__ void q4_shexp_gate_add_kernel(
    const float* __restrict__ ffn_h,
    const float* __restrict__ gate_inp_shexp,
    const float* __restrict__ shexp_out,
    float* __restrict__ moe_out
) {
    const unsigned t = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const float* x = ffn_h + std::size_t(t) * G::n_embd;
    float dot = 0.0f;
    for (unsigned d = tid; d < G::n_embd; d += 256u)
        dot = fmaf(x[d], gate_inp_shexp[d], dot);
    __shared__ float smem[8];
    const float s = q4_sigmoid(inkling_gpu_detail::block_sum_256(dot, smem));
    const float* sh = shexp_out + std::size_t(t) * G::n_embd;
    float* dst = moe_out + std::size_t(t) * G::n_embd;
    for (unsigned d = tid; d < G::n_embd; d += 256u)
        dst[d] = fmaf(s, sh[d], dst[d]);
}

// Gather rows `src[tok_ids[i], :]` -> `dst[i, :]` for CSR MoE prefill.
__global__ void q4_gather_rows_kernel(
    const float* __restrict__ src,
    const unsigned* __restrict__ tok_ids,
    float* __restrict__ dst,
    unsigned count,
    unsigned dim
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(count) * dim;
    if (idx >= total)
        return;
    const unsigned r = unsigned(idx / dim);
    const unsigned d = unsigned(idx % dim);
    dst[idx] = src[std::size_t(tok_ids[r]) * dim + d];
}

// Scatter-add `dst[tok_ids[i], :] += weights[i] * src[i, :]` for CSR MoE prefill.
__global__ void q4_scatter_add_rows_kernel(
    const float* __restrict__ src,
    const unsigned* __restrict__ tok_ids,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    unsigned count,
    unsigned dim
) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t(count) * dim;
    if (idx >= total)
        return;
    const unsigned r = unsigned(idx / dim);
    const unsigned d = unsigned(idx % dim);
    atomicAdd(&dst[std::size_t(tok_ids[r]) * dim + d], weights[r] * src[idx]);
}

// ============================================================================
// MTP (`blk.40`) Input Prep Kernel: concat(rms_norm(emb, enorm), rms_norm(h, hnorm))
// per stream s in 0..3 -> [rows * 4, 4096] for eh_proj.
// Grid: dim3(4, rows), Block: 256 threads.
// ============================================================================

__global__ void q4_mtp_eh_concat_kernel(
    const float* __restrict__ emb,    // [rows, 2048]
    const float* __restrict__ h,      // [rows, 8192]
    const float* __restrict__ enorm,  // [2048]
    const float* __restrict__ hnorm,  // [8192]
    float* __restrict__ eh_out        // [rows * 4, 4096]
) {
    const unsigned s = blockIdx.x;
    const unsigned t = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const float* e_src = emb + std::size_t(t) * G::n_embd;
    const float* h_src = h + std::size_t(t) * G::hc_dim + std::size_t(s) * G::n_embd;
    const float* hw = hnorm + std::size_t(s) * G::n_embd;
    float* dst = eh_out + (std::size_t(t) * G::hc_mult + s) * (2u * G::n_embd);

    float esq = 0.0f, hsq = 0.0f;
    for (unsigned d = tid; d < G::n_embd; d += 256u) {
        const float ev = e_src[d];
        const float hv = h_src[d];
        esq = fmaf(ev, ev, esq);
        hsq = fmaf(hv, hv, hsq);
    }
    __shared__ float smem[2][8];
    const float e_scale = rsqrtf(
        inkling_gpu_detail::block_sum_256(esq, smem[0]) * (1.0f / 2048.0f) + G::rms_eps
    );
    const float h_scale = rsqrtf(
        inkling_gpu_detail::block_sum_256(hsq, smem[1]) * (1.0f / 2048.0f) + G::rms_eps
    );
    for (unsigned d = tid; d < G::n_embd; d += 256u) {
        dst[d] = e_src[d] * e_scale * enorm[d];
        dst[G::n_embd + d] = h_src[d] * h_scale * hw[d];
    }
}

// ============================================================================
// Runtime kind dispatch helpers
// ============================================================================

template <class F> void with_q4_kind(int kind, F&& f) {
    using kadan::gguf::Encoding;
    switch (kind) {
    case -1:
        return f(std::integral_constant<int, -1>{});
    case int(Encoding::f16):
        return f(std::integral_constant<int, int(Encoding::f16)>{});
    case int(Encoding::bf16):
        return f(std::integral_constant<int, int(Encoding::bf16)>{});
    case int(Encoding::q8_0):
        return f(std::integral_constant<int, int(Encoding::q8_0)>{});
    case int(Encoding::q4_k):
        return f(std::integral_constant<int, int(Encoding::q4_k)>{});
    case int(Encoding::q5_k):
        return f(std::integral_constant<int, int(Encoding::q5_k)>{});
    case int(Encoding::q6_k):
        return f(std::integral_constant<int, int(Encoding::q6_k)>{});
    case int(Encoding::iq4_nl):
        return f(std::integral_constant<int, int(Encoding::iq4_nl)>{});
    case int(Encoding::iq4_xs):
        return f(std::integral_constant<int, int(Encoding::iq4_xs)>{});
    case int(Encoding::q3_k):
        return f(std::integral_constant<int, int(Encoding::q3_k)>{});
    case int(Encoding::iq2_s):
        return f(std::integral_constant<int, int(Encoding::iq2_s)>{});
    case int(Encoding::iq3_xxs):
        return f(std::integral_constant<int, int(Encoding::iq3_xxs)>{});
    case int(Encoding::iq3_s):
        return f(std::integral_constant<int, int(Encoding::iq3_s)>{});
    }
    throw std::invalid_argument("qwen4_gpu_unsupported_kind");
}

// ============================================================================
// Qwen4GpuRunner: Single-GPU Fast Path + Entropy-Prioritized Hybrid Strata
// ============================================================================

struct Q4LayerGpu {
    bool recurrent = false;
    bool has_ple = false;
    bool merged_hc_attn = false;
    bool merged_hc_ffn = false;
    bool merged_qkv_gate = false;
    bool merged_beta_alpha = false;
    bool merged_gate_up_exps = false;
    bool all_experts_resident = false;
    bool all_experts_gpu_addressable = false;
    unsigned hot_cache_slots = 0;

    // Optional zero-copy pinned mapped host slab (`cudaHostAllocMapped`) holding all
    // 256 experts `[256, gate + up + down]` for spilled layers: enables zero-stall
    // GPU indirect decode + direct pinned H2D DMA during prefill + full CUDA Graphs!
    void* h_mapped_experts = nullptr;
    const unsigned char* d_mapped_experts = nullptr;
    std::size_t mapped_bytes = 0;
    unsigned* d_expert_freq = nullptr;
    std::array<std::uint64_t, G::n_experts> expert_score{};

    // Small immutable F32 parameters in `params_dev`.
    const float* hc_attn_norm = nullptr;
    const float* hc_ffn_norm = nullptr;
    const float* ffn_gate_inp_shexp = nullptr;
    const float* ssm_conv1d = nullptr;
    const float* ssm_dt = nullptr;
    const float* ssm_a = nullptr;
    const float* ssm_norm = nullptr;
    const float* attn_q_norm = nullptr;
    const float* attn_k_norm = nullptr;
    const float* idx_q_norm = nullptr;
    const float* idx_k_norm = nullptr;
    const float* ple_norm_key = nullptr;
    const float* ple_norm_query = nullptr;
    const float* ple_norm_conv = nullptr;
    const float* ple_conv1d = nullptr;

    // Dense weight matrices in `arena.weights`.
    Q4MatrixRef hc_attn_down_inject, hc_attn_down, hc_attn_inject, hc_attn_up;
    Q4MatrixRef hc_ffn_down_inject, hc_ffn_down, hc_ffn_inject, hc_ffn_up;
    Q4MatrixRef attn_qkv_gate, attn_qkv, attn_gate;
    Q4MatrixRef ssm_beta_alpha, ssm_beta, ssm_alpha, ssm_out;
    Q4MatrixRef attn_q, attn_k, attn_v, attn_output, idx_q_proj, idx_k_proj;
    Q4MatrixRef ple_key, ple_value;
    Q4MatrixRef ffn_gate_inp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    // MoE expert metadata + device pointer tables.
    int gate_kind = -1;
    int up_kind = -1;
    int down_kind = -1;
    std::size_t gate_row_bytes = 0;
    std::size_t up_row_bytes = 0;
    std::size_t down_row_bytes = 0;
    std::size_t gate_expert_bytes = 0;
    std::size_t up_expert_bytes = 0;
    std::size_t down_expert_bytes = 0;

    std::array<const unsigned char*, G::n_experts> gate_ptrs{};
    std::array<const unsigned char*, G::n_experts> up_ptrs{};
    std::array<const unsigned char*, G::n_experts> down_ptrs{};
    const unsigned char** d_gate_ptrs = nullptr;
    const unsigned char** d_up_ptrs = nullptr;
    const unsigned char** d_down_ptrs = nullptr;

    // Per-layer GPU hot-cache state (for spilled layers with hot_cache_slots > 0).
    std::vector<unsigned char*> hot_slot_ptrs;
    std::vector<int> slot_to_expert;
    std::array<int, G::n_experts> expert_to_slot{};
    std::vector<std::uint64_t> slot_last_use;
    std::uint64_t cache_clock = 0;
};

struct Q4MtpGpu {
    bool present = false;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    const float* hc_head_norm = nullptr;
    Q4MatrixRef eh_proj;
    Q4MatrixRef hc_head_down;
    Q4MatrixRef hc_head_up;
    Q4LayerGpu layer;
};

class Qwen4GpuRunner final : public kadan::Qwen4GpuExecutor {
public:
    using DeviceRunner = std::function<void(
        const std::atomic_bool&,
        std::function<void(DeviceWorkspace&, const std::atomic_bool&)>
    )>;

    Qwen4GpuRunner(DeviceRunner run_on_device, kadan::Qwen4GpuModelDesc desc)
        : run_on_device_(std::move(run_on_device)), desc_(std::move(desc)) {
    }

    ~Qwen4GpuRunner() override {
        try {
            std::atomic_bool no_cancel{false};
            run_on_device_(
                no_cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
                    ws.activate();
                    auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
                    destroy_graphs(arena);
                    for (auto& lg : layers_) {
                        if (lg.h_mapped_experts) {
                            checked(cudaFreeHost(lg.h_mapped_experts));
                            lg.h_mapped_experts = nullptr;
                            lg.d_mapped_experts = nullptr;
                            lg.mapped_bytes = 0;
                        }
                    }
                    if (h_pinned_stage_) {
                        checked(cudaFreeHost(h_pinned_stage_));
                        h_pinned_stage_ = nullptr;
                    }
                    if (h_pinned_meta_) {
                        checked(cudaFreeHost(h_pinned_meta_));
                        h_pinned_meta_ = nullptr;
                    }
                    if (h_pinned_ptrs_) {
                        checked(cudaFreeHost(h_pinned_ptrs_));
                        h_pinned_ptrs_ = nullptr;
                    }
                }
            );
        } catch (...) {
        }
    }

    bool initialize(const std::atomic_bool& cancel) {
        bool ok = false;
        run_on_device_(
            cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
                ok = initialize_on_device(ws, cancel, failed);
            }
        );
        return ok;
    }

    bool is_hybrid() const noexcept override {
        return !hybrid_plan_.full_resident;
    }

    const kadan::Qwen4HybridPlan& hybrid_plan() const noexcept override {
        return hybrid_plan_;
    }

    bool supports_mtp() const noexcept override {
        return mtp_.present && mtp_snap_slots_ >= 1u;
    }

    std::size_t mtp_draft_limit() const noexcept override {
        return mtp_.present ? std::size_t(mtp_snap_slots_) : 0u;
    }

    kadan::Qwen4MtpStats mtp_stats() const noexcept override {
        return mtp_stats_;
    }

    void prepare_prefill(
        std::size_t total_tokens, bool fresh_reset, const std::atomic_bool& cancel
    ) override {
        if (total_tokens == 0 || total_tokens > desc_.context)
            return;
        run_on_device_(
            cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
                ws.activate();
                auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
                stop(cancel, failed);
                require(ensure_runtime_state(arena), "qwen4_gpu_state_oom");
                if (ensure_qsa_mirrors(
                        arena, total_tokens, mtp_.present, false, fresh_reset
                    )) {
                    destroy_graphs(arena);
                }
            }
        );
    }

    unsigned prefill(
        std::span<const unsigned> tokens,
        std::span<const float> embeddings,
        std::span<const float> ple_emb,
        std::size_t position,
        std::span<float> out_logits,
        bool compute_argmax,
        const std::atomic_bool& cancel,
        std::span<const kadan::Qwen4MropePos> mrope_pos = {},
        std::uint32_t rope_delta = 0
    ) override {
        unsigned winner = 0;
        run_on_device_(
            cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
                winner = prefill_on_device(
                    ws,
                    tokens,
                    embeddings,
                    ple_emb,
                    position,
                    out_logits,
                    compute_argmax,
                    mrope_pos,
                    rope_delta,
                    cancel,
                    failed
                );
            }
        );
        return winner;
    }

    unsigned step_greedy(
        unsigned token,
        std::span<const float> embedding,
        std::span<const float> ple_emb,
        std::size_t position,
        const std::atomic_bool& cancel,
        std::uint32_t rope_delta = 0
    ) override {
        unsigned winner = 0;
        run_on_device_(
            cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
                winner = step_single_on_device(
                    ws,
                    token,
                    embedding,
                    ple_emb,
                    position,
                    rope_delta,
                    0u,
                    1.0f,
                    0ULL,
                    {},
                    cancel,
                    failed
                );
            }
        );
        return winner;
    }

    unsigned step_sample(
        unsigned token,
        std::span<const float> embedding,
        std::span<const float> ple_emb,
        std::size_t position,
        float temperature,
        std::uint64_t rng_seed,
        const std::atomic_bool& cancel,
        std::uint32_t rope_delta = 0,
        float top_p = 1.0f,
        std::size_t top_k = 0
    ) override {
        unsigned winner = 0;
        run_on_device_(
            cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
                const float inv_t = temperature > 0.0f ? (1.0f / temperature) : 1.0f;
                const bool use_topk =
                    temperature > 0.0f && top_k > 0 && top_k <= kMaxGpuTopK;
                const unsigned mode = temperature <= 0.0f ? 0u : (use_topk ? 2u : 1u);
                winner = step_single_on_device(
                    ws,
                    token,
                    embedding,
                    ple_emb,
                    position,
                    rope_delta,
                    mode,
                    inv_t,
                    rng_seed,
                    {},
                    cancel,
                    failed,
                    top_p,
                    unsigned(use_topk ? top_k : 0u)
                );
            }
        );
        return winner;
    }

    void step_logits(
        unsigned token,
        std::span<const float> embedding,
        std::span<const float> ple_emb,
        std::size_t position,
        std::span<float> out_logits,
        const std::atomic_bool& cancel,
        std::uint32_t rope_delta = 0
    ) override {
        run_on_device_(
            cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
                (void)step_single_on_device(
                    ws,
                    token,
                    embedding,
                    ple_emb,
                    position,
                    rope_delta,
                    0u,
                    1.0f,
                    0ULL,
                    out_logits,
                    cancel,
                    failed
                );
            }
        );
    }

    std::optional<kadan::Qwen4MtpStepResult> step_mtp(
        unsigned input_token,
        std::span<const float> input_embedding,
        std::span<const float> input_ple_emb,
        std::size_t position,
        std::size_t n_max,
        float temperature,
        std::uint64_t rng_seed,
        std::function<void(std::span<const unsigned>, std::span<float>)> ple_gather_fn,
        const std::atomic_bool& cancel,
        std::uint32_t rope_delta = 0,
        float top_p = 1.0f,
        std::size_t top_k = 0
    ) override {
        if (!supports_mtp() || !desc_.host_token_embedding || n_max == 0
            || n_max > mtp_snap_slots_ || position + 1 + n_max > desc_.context) {
            return std::nullopt;
        }
        std::optional<kadan::Qwen4MtpStepResult> out;
        run_on_device_(
            cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
                out = step_mtp_on_device(
                    ws,
                    input_token,
                    input_embedding,
                    input_ple_emb,
                    position,
                    rope_delta,
                    n_max,
                    temperature,
                    rng_seed,
                    top_p,
                    top_k,
                    ple_gather_fn,
                    cancel,
                    failed
                );
            }
        );
        return out;
    }

    std::optional<std::vector<std::vector<float>>> evaluate_decisions(
        std::span<const float> shared_emb,
        std::span<const float> shared_ple,
        std::span<const std::vector<float>> suffix_embs,
        std::span<const std::vector<float>> suffix_ples,
        std::span<const std::span<const std::uint32_t>> readout_ids,
        const std::atomic_bool& cancel
    ) override {
        std::optional<std::vector<std::vector<float>>> res;
        run_on_device_(
            cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
                res = evaluate_decisions_on_device(
                    ws,
                    shared_emb,
                    shared_ple,
                    suffix_embs,
                    suffix_ples,
                    readout_ids,
                    cancel,
                    failed
                );
            }
        );
        return res;
    }

    void sync_to_host(
        kadan::text::ModelState& host_state,
        std::size_t valid_tokens,
        const std::atomic_bool& cancel
    ) override {
        run_on_device_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
            sync_to_host_on_device(ws, host_state, valid_tokens);
        });
    }

    void sync_from_host(
        const kadan::text::ModelState& host_state,
        std::size_t valid_tokens,
        const std::atomic_bool& cancel
    ) override {
        run_on_device_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
            sync_from_host_on_device(ws, host_state, valid_tokens);
        });
    }

    void save_boundary(
        unsigned slot_idx,
        std::size_t valid_tokens,
        std::uint64_t cache_tag_id,
        const std::atomic_bool& cancel
    ) override {
        if (slot_idx >= 2u || !valid_tokens || is_hybrid())
            return;
        run_on_device_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
            ws.activate();
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            if (!ensure_runtime_state(arena))
                return;
            const std::size_t one_delta_floats = delta_state_floats();
            auto* brec = arena.recurrent_state(
                kQwen4BoundaryStateKey, 2u * one_delta_floats, true
            );
            if (!brec || !brec->data)
                return;
            delta_boundary_dev_ = brec->data;
            cudaStream_t stream = arena.ensure_inkling_stream();
            checked(cudaMemcpyAsync(
                delta_boundary_dev_ + slot_idx * one_delta_floats,
                delta_live_dev_,
                one_delta_floats * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            boundary_tokens_[slot_idx] = valid_tokens;
            boundary_tag_[slot_idx] = cache_tag_id;
        });
    }

    bool restore_boundary(
        unsigned slot_idx,
        std::size_t boundary_tokens,
        std::uint64_t cache_tag_id,
        const std::atomic_bool& cancel
    ) override {
        if (slot_idx >= 2u || !boundary_tokens || !delta_boundary_dev_
            || boundary_tokens_[slot_idx] != boundary_tokens
            || boundary_tag_[slot_idx] != cache_tag_id)
            return false;
        bool restored = false;
        run_on_device_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
            ws.activate();
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            if (!ensure_runtime_state(arena))
                return;
            const std::size_t one_delta_floats = delta_state_floats();
            auto* brec = arena.recurrent_state(
                kQwen4BoundaryStateKey, 2u * one_delta_floats, false
            );
            if (!brec || !brec->data) {
                delta_boundary_dev_ = nullptr;
                boundary_tokens_ = {0, 0};
                boundary_tag_ = {0, 0};
                return;
            }
            delta_boundary_dev_ = brec->data;
            cudaStream_t stream = arena.ensure_inkling_stream();
            checked(cudaMemcpyAsync(
                delta_live_dev_,
                delta_boundary_dev_ + slot_idx * one_delta_floats,
                one_delta_floats * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
            checked(cudaMemsetAsync(
                pending_h_nextn_dev_, 0, G::hc_dim * sizeof(float), stream
            ));
            set_qsa_mirrors_valid(arena, boundary_tokens, mtp_.present, false);
            checked(cudaStreamSynchronize(stream));
            restored = true;
        });
        return restored;
    }

    void reset(const std::atomic_bool& cancel) override {
        boundary_tokens_ = {0, 0};
        boundary_tag_ = {0, 0};
        run_on_device_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
            reset_on_device(ws);
        });
    }

private:
    struct ScratchLayout {
        std::size_t res_hc = 0;
        std::size_t ple_emb = 0;
        std::size_t emb_in = 0;
        std::size_t hc_inject = 0;
        std::size_t cur = 0;
        std::size_t block_out = 0;
        std::size_t x_q8 = 0;
        std::size_t x_fp16 = 0;
        std::size_t w_fp16 = 0;
        std::size_t work = 0;  // phase-aliased work area
        std::size_t step_params = 0;
        std::size_t mrope_pos = 0;
        std::size_t argmax_vals = 0;
        std::size_t argmax_ids = 0;
        std::size_t argmax_nf = 0;
        std::size_t argmax_out = 0;
        std::size_t topk_state = 0;
        std::size_t topk_out = 0;
        std::size_t total = 0;
    };

    static std::size_t align256(std::size_t x) {
        return (x + 255u) & ~std::size_t(255u);
    }

    ScratchLayout make_scratch(std::size_t rows, std::size_t max_expert_triple) const {
        ScratchLayout l{};
        std::size_t off = 0;
        auto alloc = [&](std::size_t bytes) {
            off = align256(off);
            const std::size_t r = off;
            off += bytes;
            return r;
        };
        l.res_hc = alloc(rows * G::hc_dim * sizeof(float));
        l.ple_emb = alloc(rows * G::ple_emb_dim * sizeof(float));
        l.emb_in = alloc(rows * G::n_embd * sizeof(float));
        l.hc_inject = alloc(rows * G::hc_mult * sizeof(float));
        l.cur = alloc(rows * G::n_embd * sizeof(float));
        l.block_out = alloc(rows * G::n_embd * sizeof(float));
        // x_q8 is only used for rows < 8 (and blk.40 eh_proj rows*4 when rows==1).
        l.x_q8 = alloc(
            std::max<std::size_t>(std::min<std::size_t>(rows, 8u) * 2u, 16u)
            * (G::hc_dim / 32u) * sizeof(Q4Q8Block)
        );
        l.x_fp16 = alloc(rows * 2u * G::hc_dim * sizeof(__half));
        l.w_fp16 = alloc(kGemmTileElems * sizeof(__half));
        l.step_params = alloc(sizeof(Q4StepParams));
        l.mrope_pos = alloc(rows * sizeof(kadan::Qwen4MropePos));
        l.argmax_vals = alloc(kMaxBatchArgmaxRows * kMaxArgmaxBlocks * sizeof(float));
        l.argmax_ids = alloc(kMaxBatchArgmaxRows * kMaxArgmaxBlocks * sizeof(unsigned));
        l.argmax_nf = alloc(sizeof(unsigned));
        l.argmax_out = alloc(kMaxBatchArgmaxRows * sizeof(Q4ArgmaxOut));
        l.topk_state = alloc(kMaxBatchArgmaxRows * sizeof(Q4TopKState));
        l.topk_out = alloc(kMaxBatchArgmaxRows * sizeof(Q4TopKRowOut));

        // Phase-aliased work region: take max across mHC, DeltaNet, QSA, PLE, MoE,
        // MTP prefill catch-up, and Logits.
        const std::size_t hc_bytes =
            align256(rows * G::hc_dim * sizeof(float)) * 2u
            + align256(rows * G::hc_low_rank * sizeof(float))
            + align256(rows * (G::hc_low_rank + G::hc_mult) * sizeof(float));
        const std::size_t dn_bytes =
            align256(rows * (G::ssm_conv_channels + G::ssm_value_dim) * sizeof(float))
            + align256(rows * G::ssm_conv_channels * sizeof(float))
            + align256(rows * 2u * G::ssm_v_heads * sizeof(float))
            + align256(rows * G::ssm_value_dim * sizeof(float));
        const std::size_t qsa_bytes =
            align256(
                rows * 2u * G::n_embd_q * sizeof(float)
            )  // q_gate (aliased with attn_out)
            + align256(rows * G::n_embd_q * sizeof(float))
            + align256(rows * G::n_embd_q * sizeof(float))
            + align256(rows * G::n_embd_kv * sizeof(float))
            + align256(rows * G::n_embd_kv * sizeof(float))
            + align256(rows * 512u * sizeof(float))
            + align256(rows * 512u * sizeof(float))
            + align256(rows * 128u * sizeof(float))
            + align256(
                std::min<std::size_t>(rows, 4u) * 16u * kQsaDecodeSplits * 258u
                * sizeof(float)
            )
            + align256(
                rows * (G::idx_top_k + G::idx_compress_ratio) * sizeof(std::uint32_t)
            )
            + align256(rows * sizeof(std::uint32_t))
            + align256(
                rows * ((desc_.context / G::idx_compress_ratio) + 1u) * sizeof(float)
            );
        const std::size_t ple_bytes = align256(rows * G::hc_dim * sizeof(float)) * 3u
                                      + align256(rows * G::n_embd * sizeof(float));
        const std::size_t mid_moe_elems = (rows <= 4u)
                                              ? (rows * G::n_experts_used * G::n_ff_exp)
                                              : (rows * G::n_ff_exp);
        const std::size_t mid_q8_blocks =
            (rows <= 4u) ? (rows * G::n_experts_used * (G::n_ff_exp / 32u)) : 1u;
        const std::size_t moe_bytes =
            align256(rows * G::n_experts * sizeof(float))
            + align256(rows * G::n_experts_used * sizeof(unsigned))
            + align256(rows * G::n_experts_used * sizeof(float))
            + align256(mid_moe_elems * sizeof(float))
            + align256(mid_q8_blocks * sizeof(Q4Q8Block))
            + align256(rows * G::n_ff_shexp * sizeof(float)) * 2u
            + align256(rows * G::n_embd * sizeof(float)) * 3u
            + align256(rows * G::n_experts_used * sizeof(unsigned))
            + align256(rows * G::n_experts_used * sizeof(float))
            + align256(2u * std::max<std::size_t>(max_expert_triple, 1u));
        const std::size_t mtp_prefill_bytes =
            align256(rows * G::hc_mult * (2u * G::n_embd) * sizeof(float))
            + align256(rows * G::hc_dim * sizeof(float));
        const std::size_t logits_bytes = align256(
            std::min<std::size_t>(rows, kMaxBatchArgmaxRows) * G::n_vocab
            * sizeof(float)
        );
        const std::size_t work_size = std::max(
            {hc_bytes,
             dn_bytes,
             qsa_bytes,
             ple_bytes,
             moe_bytes,
             mtp_prefill_bytes,
             logits_bytes}
        );
        l.work = alloc(work_size);
        l.total = align256(off);
        return l;
    }

    static std::size_t delta_state_floats() {
        return G::n_recr_layers
                   * (G::ssm_conv_hist * G::ssm_conv_channels
                      + G::ssm_v_heads * G::ssm_state_size * G::ssm_state_size)
               + G::ple_conv_hist * G::hc_dim;
    }

    float* delta_conv_ptr(float* base, std::size_t rslot) const {
        const std::size_t per_layer =
            G::ssm_conv_hist * G::ssm_conv_channels
            + G::ssm_v_heads * G::ssm_state_size * G::ssm_state_size;
        return base + rslot * per_layer;
    }

    float* delta_ssm_ptr(float* base, std::size_t rslot) const {
        return delta_conv_ptr(base, rslot) + G::ssm_conv_hist * G::ssm_conv_channels;
    }

    float* ple_conv_ptr(float* base) const {
        const std::size_t per_layer =
            G::ssm_conv_hist * G::ssm_conv_channels
            + G::ssm_v_heads * G::ssm_state_size * G::ssm_state_size;
        return base + G::n_recr_layers * per_layer;
    }

    const unsigned char* acquire_matrix_slice(
        DeviceWorkspace& ws,
        CudaDeviceOperations& arena,
        const kadan::Qwen4MatrixDesc& md,
        std::size_t first_row,
        std::size_t row_count,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        stop(cancel, failed);
        const kadan::DeviceWeights::Key key{
            md.identity, first_row, row_count, md.row_bytes
        };
        if (void* hit = arena.weights.find(key, true))
            return static_cast<const unsigned char*>(hit);

        const std::size_t total_bytes = row_count * md.row_bytes;
        void* ptr = nullptr;
        if (total_bytes <= DeviceWorkspace::host_staging_capacity) {
            auto stage = ws.host_staging(total_bytes);
            if (row_count >= 4 && total_bytes >= PackedReadTeam::parallel_threshold)
                ws.packed_read_team().read(md.source, first_row, md.row_bytes, stage);
            else
                md.source(first_row, stage);
            stop(cancel, failed);
            ptr = arena.weights.retain(key, stage, cancel);
        } else {
            std::vector<std::byte> tmp(total_bytes);
            if (row_count >= 4 && total_bytes >= PackedReadTeam::parallel_threshold)
                ws.packed_read_team().read(md.source, first_row, md.row_bytes, tmp);
            else
                md.source(first_row, tmp);
            stop(cancel, failed);
            ptr = arena.weights.retain(key, tmp, cancel);
        }
        return static_cast<const unsigned char*>(ptr);
    }

    bool acquire_matrix(
        DeviceWorkspace& ws,
        CudaDeviceOperations& arena,
        const kadan::Qwen4MatrixDesc& md,
        Q4MatrixRef& out,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        const auto* ptr =
            acquire_matrix_slice(ws, arena, md, 0, md.out, cancel, failed);
        if (!ptr)
            return false;
        out.data = ptr;
        out.row_bytes = md.row_bytes;
        out.in = unsigned(md.in);
        out.out = unsigned(md.out);
        out.kind = md.encoding ? int(*md.encoding) : -1;
        return true;
    }

    bool acquire_output_chunks(
        DeviceWorkspace& ws,
        CudaDeviceOperations& arena,
        const kadan::Qwen4MatrixDesc& md,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        output_chunk_ptrs_.clear();
        output_row_bytes_ = md.row_bytes;
        output_kind_ = md.encoding ? int(*md.encoding) : -1;
        const std::size_t n_chunks =
            (G::n_vocab + kOutputChunkRows - 1u) / kOutputChunkRows;
        output_chunk_ptrs_.reserve(n_chunks);
        for (std::size_t first = 0; first < G::n_vocab; first += kOutputChunkRows) {
            const std::size_t count =
                std::min<std::size_t>(kOutputChunkRows, G::n_vocab - first);
            const auto* ptr =
                acquire_matrix_slice(ws, arena, md, first, count, cancel, failed);
            if (!ptr)
                return false;
            output_chunk_ptrs_.push_back(ptr);
        }
        return true;
    }

    bool load_layer_dense(
        DeviceWorkspace& ws,
        CudaDeviceOperations& arena,
        const kadan::Qwen4LayerDesc& ld,
        Q4LayerGpu& lg,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        lg.recurrent = ld.recurrent;
        lg.has_ple = ld.has_ple;
        lg.merged_hc_attn = ld.merged_hc_attn;
        lg.merged_hc_ffn = ld.merged_hc_ffn;
        lg.merged_qkv_gate = ld.merged_qkv_gate;
        lg.merged_beta_alpha = ld.merged_beta_alpha;
        lg.merged_gate_up_exps = ld.merged_gate_up_exps;

        if (ld.merged_hc_attn) {
            if (!acquire_matrix(
                    ws,
                    arena,
                    ld.hc_attn_down_inject,
                    lg.hc_attn_down_inject,
                    cancel,
                    failed
                ))
                return false;
        } else {
            if (!acquire_matrix(
                    ws, arena, ld.hc_attn_down, lg.hc_attn_down, cancel, failed
                )
                || !acquire_matrix(
                    ws, arena, ld.hc_attn_inject, lg.hc_attn_inject, cancel, failed
                ))
                return false;
        }
        if (!acquire_matrix(ws, arena, ld.hc_attn_up, lg.hc_attn_up, cancel, failed))
            return false;

        if (ld.merged_hc_ffn) {
            if (!acquire_matrix(
                    ws,
                    arena,
                    ld.hc_ffn_down_inject,
                    lg.hc_ffn_down_inject,
                    cancel,
                    failed
                ))
                return false;
        } else {
            if (!acquire_matrix(
                    ws, arena, ld.hc_ffn_down, lg.hc_ffn_down, cancel, failed
                )
                || !acquire_matrix(
                    ws, arena, ld.hc_ffn_inject, lg.hc_ffn_inject, cancel, failed
                ))
                return false;
        }
        if (!acquire_matrix(ws, arena, ld.hc_ffn_up, lg.hc_ffn_up, cancel, failed))
            return false;

        if (ld.recurrent) {
            if (ld.merged_qkv_gate) {
                if (!acquire_matrix(
                        ws, arena, ld.attn_qkv_gate, lg.attn_qkv_gate, cancel, failed
                    ))
                    return false;
            } else {
                if (!acquire_matrix(ws, arena, ld.attn_qkv, lg.attn_qkv, cancel, failed)
                    || !acquire_matrix(
                        ws, arena, ld.attn_gate, lg.attn_gate, cancel, failed
                    ))
                    return false;
            }
            if (ld.merged_beta_alpha) {
                if (!acquire_matrix(
                        ws, arena, ld.ssm_beta_alpha, lg.ssm_beta_alpha, cancel, failed
                    ))
                    return false;
            } else {
                if (!acquire_matrix(ws, arena, ld.ssm_beta, lg.ssm_beta, cancel, failed)
                    || !acquire_matrix(
                        ws, arena, ld.ssm_alpha, lg.ssm_alpha, cancel, failed
                    ))
                    return false;
            }
            if (!acquire_matrix(ws, arena, ld.ssm_out, lg.ssm_out, cancel, failed))
                return false;
        } else {
            if (!acquire_matrix(ws, arena, ld.attn_q, lg.attn_q, cancel, failed)
                || !acquire_matrix(ws, arena, ld.attn_k, lg.attn_k, cancel, failed)
                || !acquire_matrix(ws, arena, ld.attn_v, lg.attn_v, cancel, failed)
                || !acquire_matrix(
                    ws, arena, ld.attn_output, lg.attn_output, cancel, failed
                )
                || !acquire_matrix(
                    ws, arena, ld.idx_q_proj, lg.idx_q_proj, cancel, failed
                )
                || !acquire_matrix(
                    ws, arena, ld.idx_k_proj, lg.idx_k_proj, cancel, failed
                ))
                return false;
        }

        if (ld.has_ple) {
            if (!acquire_matrix(ws, arena, ld.ple_key, lg.ple_key, cancel, failed)
                || !acquire_matrix(
                    ws, arena, ld.ple_value, lg.ple_value, cancel, failed
                ))
                return false;
        }

        if (!acquire_matrix(ws, arena, ld.ffn_gate_inp, lg.ffn_gate_inp, cancel, failed)
            || !acquire_matrix(
                ws, arena, ld.ffn_gate_shexp, lg.ffn_gate_shexp, cancel, failed
            )
            || !acquire_matrix(
                ws, arena, ld.ffn_up_shexp, lg.ffn_up_shexp, cancel, failed
            )
            || !acquire_matrix(
                ws, arena, ld.ffn_down_shexp, lg.ffn_down_shexp, cancel, failed
            ))
            return false;

        if (ld.merged_gate_up_exps) {
            lg.gate_kind = ld.ffn_gate_up_exps[0].encoding
                               ? int(*ld.ffn_gate_up_exps[0].encoding)
                               : -1;
            lg.up_kind = lg.gate_kind;
            lg.gate_row_bytes = ld.ffn_gate_up_exps[0].row_bytes;
            lg.up_row_bytes = lg.gate_row_bytes;
            lg.gate_expert_bytes = ld.ffn_gate_up_exps[0].out * lg.gate_row_bytes;
            lg.up_expert_bytes = 0;
        } else {
            lg.gate_kind =
                ld.ffn_gate_exps[0].encoding ? int(*ld.ffn_gate_exps[0].encoding) : -1;
            lg.up_kind =
                ld.ffn_up_exps[0].encoding ? int(*ld.ffn_up_exps[0].encoding) : -1;
            lg.gate_row_bytes = ld.ffn_gate_exps[0].row_bytes;
            lg.up_row_bytes = ld.ffn_up_exps[0].row_bytes;
            lg.gate_expert_bytes = ld.ffn_gate_exps[0].out * lg.gate_row_bytes;
            lg.up_expert_bytes = ld.ffn_up_exps[0].out * lg.up_row_bytes;
        }
        lg.down_kind =
            ld.ffn_down_exps[0].encoding ? int(*ld.ffn_down_exps[0].encoding) : -1;
        lg.down_row_bytes = ld.ffn_down_exps[0].row_bytes;
        lg.down_expert_bytes = ld.ffn_down_exps[0].out * lg.down_row_bytes;
        return true;
    }

    bool initialize_on_device(
        DeviceWorkspace& ws,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        ws.activate();
        auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
        const std::size_t bank_cap = arena.weights.capacity();
        hybrid_plan_ = kadan::plan_qwen4_hybrid_experts(
            bank_cap, desc_.non_expert_bytes, desc_.layer_expert_triple_bytes
        );
        if (!hybrid_plan_.feasible)
            return false;

        // 1. Pack all small F32 parameters + device pointer tables into one arena
        // allocation.
        param_blob_.clear();
        param_blob_.reserve(2ULL * 1024 * 1024);
        auto push_span = [&](std::span<const float> s) -> std::size_t {
            const std::size_t off = param_blob_.size();
            param_blob_.insert(param_blob_.end(), s.begin(), s.end());
            return off;
        };

        out_hc_norm_off_ = push_span(desc_.output_hc_norm);
        loffs_.assign(G::n_main_layers, LayerParamOffs{});
        for (std::size_t il = 0; il < G::n_main_layers; ++il) {
            const auto& ld = desc_.layers[il];
            auto& o = loffs_[il];
            o.hc_attn_norm = push_span(ld.hc_attn_norm);
            o.hc_ffn_norm = push_span(ld.hc_ffn_norm);
            o.ffn_gate_inp_shexp = push_span(ld.ffn_gate_inp_shexp);
            if (ld.recurrent) {
                o.ssm_conv1d = push_span(ld.ssm_conv1d);
                o.ssm_dt = push_span(ld.ssm_dt);
                o.ssm_a = push_span(ld.ssm_a);
                o.ssm_norm = push_span(ld.ssm_norm);
            } else {
                o.attn_q_norm = push_span(ld.attn_q_norm);
                o.attn_k_norm = push_span(ld.attn_k_norm);
                o.idx_q_norm = push_span(ld.idx_q_norm);
                o.idx_k_norm = push_span(ld.idx_k_norm);
            }
            if (ld.has_ple) {
                o.ple_norm_key = push_span(ld.ple_norm_key);
                o.ple_norm_query = push_span(ld.ple_norm_query);
                o.ple_norm_conv = push_span(ld.ple_norm_conv);
                o.ple_conv1d = push_span(ld.ple_conv1d);
            }
        }
        mtp_enorm_off_ = 0;
        mtp_hnorm_off_ = 0;
        mtp_head_norm_off_ = 0;
        mtp_loffs_ = {};
        if (desc_.mtp.present) {
            mtp_enorm_off_ = push_span(desc_.mtp.enorm);
            mtp_hnorm_off_ = push_span(desc_.mtp.hnorm);
            mtp_head_norm_off_ = push_span(desc_.mtp.hc_head_norm);
            const auto& ld = desc_.mtp.layer;
            mtp_loffs_.hc_attn_norm = push_span(ld.hc_attn_norm);
            mtp_loffs_.hc_ffn_norm = push_span(ld.hc_ffn_norm);
            mtp_loffs_.ffn_gate_inp_shexp = push_span(ld.ffn_gate_inp_shexp);
            mtp_loffs_.attn_q_norm = push_span(ld.attn_q_norm);
            mtp_loffs_.attn_k_norm = push_span(ld.attn_k_norm);
            mtp_loffs_.idx_q_norm = push_span(ld.idx_q_norm);
            mtp_loffs_.idx_k_norm = push_span(ld.idx_k_norm);
        }
        // Append pointer table space for 41 layers * 3 * 256 pointers + output chunk
        // table (8-byte aligned).
        while (param_blob_.size() % 2 != 0)
            param_blob_.push_back(0.0f);
        ptr_table_float_off_ = param_blob_.size();
        const std::size_t n_ptr_layers = desc_.mtp.present ? 41u : 40u;
        const std::size_t ptr_table_floats =
            (n_ptr_layers * 3u * G::n_experts * sizeof(const unsigned char*))
            / sizeof(float);
        param_blob_.resize(ptr_table_float_off_ + ptr_table_floats, 0.0f);
        output_chunk_ptrs_float_off_ = param_blob_.size();
        const std::size_t n_output_chunks =
            (G::n_vocab + kOutputChunkRows - 1u) / kOutputChunkRows;
        param_blob_.resize(
            output_chunk_ptrs_float_off_
                + (n_output_chunks * sizeof(const unsigned char*)) / sizeof(float),
            0.0f
        );
        expert_freq_float_off_ = param_blob_.size();
        param_blob_.resize(
            expert_freq_float_off_ + G::n_main_layers * G::n_experts, 0.0f
        );

        // 2. Pin non-MoE dense weights + chunked output.weight + blk.40 MTP weights
        // first.
        if (!acquire_matrix(
                ws, arena, desc_.output_hc_down, output_hc_down_, cancel, failed
            )
            || !acquire_matrix(
                ws, arena, desc_.output_hc_up, output_hc_up_, cancel, failed
            )
            || !acquire_output_chunks(ws, arena, desc_.output_weight, cancel, failed))
            return false;

        layers_.resize(G::n_main_layers);
        max_expert_triple_bytes_ = 0;
        for (std::size_t il = 0; il < G::n_main_layers; ++il) {
            const auto& ld = desc_.layers[il];
            auto& lg = layers_[il];
            if (!load_layer_dense(ws, arena, ld, lg, cancel, failed))
                return false;
            max_expert_triple_bytes_ = std::max(
                max_expert_triple_bytes_,
                lg.gate_expert_bytes + lg.up_expert_bytes + lg.down_expert_bytes
            );
        }

        if (desc_.mtp.present) {
            mtp_.present = true;
            bool mtp_ok =
                acquire_matrix(
                    ws, arena, desc_.mtp.eh_proj, mtp_.eh_proj, cancel, failed
                )
                && acquire_matrix(
                    ws, arena, desc_.mtp.hc_head_down, mtp_.hc_head_down, cancel, failed
                )
                && acquire_matrix(
                    ws, arena, desc_.mtp.hc_head_up, mtp_.hc_head_up, cancel, failed
                )
                && load_layer_dense(
                    ws, arena, desc_.mtp.layer, mtp_.layer, cancel, failed
                );
            if (mtp_ok) {
                for (std::size_t e = 0; e < G::n_experts; ++e) {
                    Q4MatrixRef gr, ur, dr;
                    if (desc_.mtp.layer.merged_gate_up_exps) {
                        if (!acquire_matrix(
                                ws,
                                arena,
                                desc_.mtp.layer.ffn_gate_up_exps[e],
                                gr,
                                cancel,
                                failed
                            )) {
                            mtp_ok = false;
                            break;
                        }
                    } else {
                        if (!acquire_matrix(
                                ws,
                                arena,
                                desc_.mtp.layer.ffn_gate_exps[e],
                                gr,
                                cancel,
                                failed
                            )
                            || !acquire_matrix(
                                ws,
                                arena,
                                desc_.mtp.layer.ffn_up_exps[e],
                                ur,
                                cancel,
                                failed
                            )) {
                            mtp_ok = false;
                            break;
                        }
                    }
                    if (!acquire_matrix(
                            ws,
                            arena,
                            desc_.mtp.layer.ffn_down_exps[e],
                            dr,
                            cancel,
                            failed
                        )) {
                        mtp_ok = false;
                        break;
                    }
                    mtp_.layer.gate_ptrs[e] = gr.data;
                    mtp_.layer.up_ptrs[e] = ur.data;
                    mtp_.layer.down_ptrs[e] = dr.data;
                }
            }
            if (mtp_ok) {
                mtp_.layer.all_experts_resident = true;
                mtp_.layer.all_experts_gpu_addressable = true;
            } else {
                mtp_.present = false;
            }
        }

        // 3. Load routed MoE experts according to the entropy-prioritized hybrid plan.
        if (max_expert_triple_bytes_ > 0)
            ws.ensure(std::max<std::size_t>(max_expert_triple_bytes_, 256u));

        int cur_dev = 0;
        cudaDeviceProp dev_prop{};
        const bool can_map_host =
            (cudaGetDevice(&cur_dev) == cudaSuccess
             && cudaGetDeviceProperties(&dev_prop, cur_dev) == cudaSuccess
             && dev_prop.canMapHostMemory != 0 && desc_.host_read_layer_experts_raw
             && desc_.host_pinned_moe_budget > 0);
        std::size_t mapped_used = 0;
        all_layers_gpu_addressable_ = true;

        for (const std::size_t il : G::kLayerEntropyOrder) {
            auto& lg = layers_[il];
            const auto& ld = desc_.layers[il];
            const std::size_t target = hybrid_plan_.layer_resident_experts[il];
            lg.expert_to_slot.fill(-1);
            lg.expert_score.fill(0);
            if (target == G::n_experts) {
                bool all_ok = true;
                for (std::size_t e = 0; e < G::n_experts; ++e) {
                    Q4MatrixRef gr, ur, dr;
                    if (ld.merged_gate_up_exps) {
                        if (!acquire_matrix(
                                ws, arena, ld.ffn_gate_up_exps[e], gr, cancel, failed
                            )) {
                            all_ok = false;
                            break;
                        }
                    } else {
                        if (!acquire_matrix(
                                ws, arena, ld.ffn_gate_exps[e], gr, cancel, failed
                            )
                            || !acquire_matrix(
                                ws, arena, ld.ffn_up_exps[e], ur, cancel, failed
                            )) {
                            all_ok = false;
                            break;
                        }
                    }
                    if (!acquire_matrix(
                            ws, arena, ld.ffn_down_exps[e], dr, cancel, failed
                        )) {
                        all_ok = false;
                        break;
                    }
                    lg.gate_ptrs[e] = gr.data;
                    lg.up_ptrs[e] = ur.data;
                    lg.down_ptrs[e] = dr.data;
                }
                if (all_ok) {
                    lg.all_experts_resident = true;
                    lg.all_experts_gpu_addressable = true;
                } else {
                    lg.all_experts_resident = false;
                    lg.gate_ptrs.fill(nullptr);
                    lg.up_ptrs.fill(nullptr);
                    lg.down_ptrs.fill(nullptr);
                }
            }
            if (!lg.all_experts_resident) {
                const std::size_t triple =
                    lg.gate_expert_bytes + lg.up_expert_bytes + lg.down_expert_bytes;
                if (target >= kadan::Qwen4HybridPlan::kMinHotCacheExpertsPerLayer
                    && target < G::n_experts) {
                    // Allocate per-slot hot-cache buffers inside arena.weights so they
                    // share the budgeted weight bank cleanly and stay warm across
                    // turns.
                    lg.hot_slot_ptrs.clear();
                    lg.hot_slot_ptrs.reserve(target);
                    for (std::size_t s = 0; s < target; ++s) {
                        stop(cancel, failed);
                        const kadan::DeviceWeights::Key slot_key{
                            kadan::WeightIdentity{
                                0x5134484300000000ULL | (std::uint64_t(il) << 16) | s, 0
                            },
                            0,
                            1,
                            triple
                        };
                        void* ptr = arena.weights.find(slot_key, true);
                        if (!ptr) {
                            ptr = arena.weights.retain_device(
                                slot_key, arena.at<void>(0), triple, cancel
                            );
                        }
                        if (!ptr)
                            break;
                        lg.hot_slot_ptrs.push_back(static_cast<unsigned char*>(ptr));
                    }
                    lg.hot_cache_slots = unsigned(lg.hot_slot_ptrs.size());
                    lg.slot_to_expert.assign(lg.hot_cache_slots, -1);
                    lg.slot_last_use.assign(lg.hot_cache_slots, 0ULL);
                }
                // Back spilled layers with a zero-copy pinned mapped host slab so the
                // GPU indirect decode kernels read hot hits from VRAM and rare misses
                // directly over PCIe with zero CPU sync and full CUDA Graph support!
                const std::size_t layer_bytes = triple * G::n_experts;
                if (can_map_host && layer_bytes > 0
                    && mapped_used + layer_bytes <= desc_.host_pinned_moe_budget) {
                    void* h_slab = nullptr;
                    const cudaError_t alloc_err = cudaHostAlloc(
                        &h_slab,
                        layer_bytes,
                        cudaHostAllocMapped | cudaHostAllocPortable
                    );
                    if (alloc_err == cudaSuccess && h_slab) {
                        void* d_slab = nullptr;
                        if (cudaHostGetDevicePointer(&d_slab, h_slab, 0) == cudaSuccess
                            && d_slab) {
                            desc_.host_read_layer_experts_raw(
                                il,
                                std::span(static_cast<std::byte*>(h_slab), layer_bytes),
                                lg.gate_expert_bytes,
                                lg.up_expert_bytes,
                                lg.down_expert_bytes,
                                cancel
                            );
                            lg.h_mapped_experts = h_slab;
                            lg.d_mapped_experts =
                                static_cast<const unsigned char*>(d_slab);
                            lg.mapped_bytes = layer_bytes;
                            mapped_used += layer_bytes;
                            for (std::size_t e = 0; e < G::n_experts; ++e) {
                                const unsigned char* eb =
                                    lg.d_mapped_experts + e * triple;
                                lg.gate_ptrs[e] = eb;
                                lg.up_ptrs[e] = lg.merged_gate_up_exps
                                                    ? nullptr
                                                    : (eb + lg.gate_expert_bytes);
                                lg.down_ptrs[e] =
                                    eb + lg.gate_expert_bytes + lg.up_expert_bytes;
                            }
                            lg.all_experts_gpu_addressable = true;
                        } else {
                            cudaGetLastError();
                            checked(cudaFreeHost(h_slab));
                        }
                    } else {
                        cudaGetLastError();
                    }
                }
                if (!lg.all_experts_gpu_addressable)
                    all_layers_gpu_addressable_ = false;
            }
        }

        // Return any unallocated weight-bank slack to the resource ledger so
        // KV/indexer mirrors and DeltaNet state can use every free byte.
        (void)arena.weights.shrink_to_allocated();

        // 4. Allocate small pinned host staging buffers BEFORE ensure_runtime_state so
        // upload_expert_ptrs can use pinned memory immediately.
        const std::size_t stage_bytes =
            std::max<std::size_t>(2u * max_expert_triple_bytes_, 256ULL * 1024);
        checked(cudaHostAlloc(&h_pinned_stage_, stage_bytes, cudaHostAllocPortable));
        h_pinned_stage_bytes_ = stage_bytes;
        checked(cudaHostAlloc(
            &h_pinned_meta_,
            kMaxChunkRows * (G::n_experts_used * 16u + 8u) + 131072u,
            cudaHostAllocPortable
        ));
        checked(cudaHostAlloc(
            &h_pinned_ptrs_,
            3u * G::n_experts * sizeof(const unsigned char*),
            cudaHostAllocPortable
        ));

        // 5. Allocate runtime params and DeltaNet state + MTP snapshots.
        // Full-resident GPUs (zero PCIe misses) use 3-step drafting to capture
        // the Dec 7 MTP draft-3 acceptance jump (~3.05 tok/round); hybrid GPUs
        // keep 2-step drafting to avoid extra PCIe miss amplification per verify
        // round and preserve +63 MiB of VRAM for hot-cache experts.
        mtp_snap_slots_ =
            mtp_.present ? unsigned(
                               hybrid_plan_.full_resident ? G::default_mtp_draft_len
                                                          : G::hybrid_mtp_draft_len
                           )
                         : 0u;
        if (!ensure_runtime_state(arena))
            return false;

        // 6. Verify 1-row scratch fits inside arena.scratch_limit.
        const auto s1 = make_scratch(1u, max_expert_triple_bytes_);
        if (s1.total > arena.scratch_limit)
            return false;

        return true;
    }

    // Re-ensures arena-owned params and DeltaNet/MTP state (restoring them
    // transparently if `release_scratch(false)` cleared mirrors; hot-cache slots live
    // in `arena.weights` and stay warm across turns).
    bool ensure_runtime_state(CudaDeviceOperations& arena) {
        bool rebuilt = false;
        auto* params_rec =
            arena.recurrent_state(kQwen4ParamsKey, param_blob_.size(), false);
        if (!params_rec) {
            rebuilt = true;
            params_rec =
                arena.recurrent_state(kQwen4ParamsKey, param_blob_.size(), true);
            if (!params_rec || !params_rec->data)
                return false;
            checked(
                cuda_trace::copy(
                    params_rec->data,
                    param_blob_.data(),
                    param_blob_.size() * sizeof(float),
                    cudaMemcpyHostToDevice
                )
            );
            const float* pdev = params_rec->data;
            output_hc_norm_ = pdev + out_hc_norm_off_;
            output_chunk_ptrs_dev_ = reinterpret_cast<const unsigned char**>(
                params_rec->data + output_chunk_ptrs_float_off_
            );
            checked(cudaMemcpyAsync(
                output_chunk_ptrs_dev_,
                output_chunk_ptrs_.data(),
                output_chunk_ptrs_.size() * sizeof(const unsigned char*),
                cudaMemcpyHostToDevice,
                cudaStreamLegacy
            ));
            auto ptr_slot = [&](std::size_t layer_i, std::size_t which) {
                auto* base = reinterpret_cast<const unsigned char**>(
                    params_rec->data + ptr_table_float_off_
                );
                return base + (layer_i * 3u + which) * G::n_experts;
            };
            for (std::size_t il = 0; il < G::n_main_layers; ++il) {
                auto& lg = layers_[il];
                const auto& o = loffs_[il];
                lg.hc_attn_norm = pdev + o.hc_attn_norm;
                lg.hc_ffn_norm = pdev + o.hc_ffn_norm;
                lg.ffn_gate_inp_shexp = pdev + o.ffn_gate_inp_shexp;
                if (lg.recurrent) {
                    lg.ssm_conv1d = pdev + o.ssm_conv1d;
                    lg.ssm_dt = pdev + o.ssm_dt;
                    lg.ssm_a = pdev + o.ssm_a;
                    lg.ssm_norm = pdev + o.ssm_norm;
                } else {
                    lg.attn_q_norm = pdev + o.attn_q_norm;
                    lg.attn_k_norm = pdev + o.attn_k_norm;
                    lg.idx_q_norm = pdev + o.idx_q_norm;
                    lg.idx_k_norm = pdev + o.idx_k_norm;
                }
                if (lg.has_ple) {
                    lg.ple_norm_key = pdev + o.ple_norm_key;
                    lg.ple_norm_query = pdev + o.ple_norm_query;
                    lg.ple_norm_conv = pdev + o.ple_norm_conv;
                    lg.ple_conv1d = pdev + o.ple_conv1d;
                }
                lg.d_gate_ptrs = ptr_slot(il, 0);
                lg.d_up_ptrs = ptr_slot(il, 1);
                lg.d_down_ptrs = ptr_slot(il, 2);
                lg.d_expert_freq = reinterpret_cast<unsigned*>(
                                       params_rec->data + expert_freq_float_off_
                                   )
                                   + il * G::n_experts;
                upload_expert_ptrs(lg, cudaStreamLegacy);
            }
            d_expert_freq_base_ =
                reinterpret_cast<unsigned*>(params_rec->data + expert_freq_float_off_);
            checked(cudaMemsetAsync(
                d_expert_freq_base_,
                0,
                G::n_main_layers * G::n_experts * sizeof(unsigned),
                cudaStreamLegacy
            ));
            if (mtp_.present) {
                mtp_.enorm = pdev + mtp_enorm_off_;
                mtp_.hnorm = pdev + mtp_hnorm_off_;
                mtp_.hc_head_norm = pdev + mtp_head_norm_off_;
                mtp_.layer.hc_attn_norm = pdev + mtp_loffs_.hc_attn_norm;
                mtp_.layer.hc_ffn_norm = pdev + mtp_loffs_.hc_ffn_norm;
                mtp_.layer.ffn_gate_inp_shexp = pdev + mtp_loffs_.ffn_gate_inp_shexp;
                mtp_.layer.attn_q_norm = pdev + mtp_loffs_.attn_q_norm;
                mtp_.layer.attn_k_norm = pdev + mtp_loffs_.attn_k_norm;
                mtp_.layer.idx_q_norm = pdev + mtp_loffs_.idx_q_norm;
                mtp_.layer.idx_k_norm = pdev + mtp_loffs_.idx_k_norm;
                mtp_.layer.d_gate_ptrs = ptr_slot(G::mtp_layer, 0);
                mtp_.layer.d_up_ptrs = ptr_slot(G::mtp_layer, 1);
                mtp_.layer.d_down_ptrs = ptr_slot(G::mtp_layer, 2);
                upload_expert_ptrs(mtp_.layer, cudaStreamLegacy);
            }
        }

        const std::size_t one_delta_floats = delta_state_floats();
        const std::size_t h_nextn_floats = (1u + G::max_mtp_draft_len + 1u) * G::hc_dim;
        std::size_t want_delta_floats =
            (1u + mtp_snap_slots_) * one_delta_floats + h_nextn_floats;
        auto* delta_rec =
            arena.recurrent_state(kQwen4DeltaStateKey, want_delta_floats, false);
        if (!delta_rec) {
            rebuilt = true;
            delta_rec =
                arena.recurrent_state(kQwen4DeltaStateKey, want_delta_floats, true);
            while ((!delta_rec || !delta_rec->data) && mtp_snap_slots_ > 0u) {
                --mtp_snap_slots_;
                want_delta_floats =
                    (1u + mtp_snap_slots_) * one_delta_floats + h_nextn_floats;
                delta_rec =
                    arena.recurrent_state(kQwen4DeltaStateKey, want_delta_floats, true);
            }
            if ((!delta_rec || !delta_rec->data)
                && reclaim_hot_cache_for_kv(
                    arena, want_delta_floats * sizeof(float) + (32ULL << 20)
                )) {
                delta_rec =
                    arena.recurrent_state(kQwen4DeltaStateKey, want_delta_floats, true);
            }
            if (!delta_rec || !delta_rec->data)
                return false;
            delta_live_dev_ = delta_rec->data;
            delta_snaps_dev_ =
                mtp_snap_slots_ > 0u ? (delta_live_dev_ + one_delta_floats) : nullptr;
            pending_h_nextn_dev_ =
                delta_live_dev_ + (1u + mtp_snap_slots_) * one_delta_floats;
            verify_h_nextn_dev_ = pending_h_nextn_dev_ + G::hc_dim;
        }
        if (rebuilt)
            destroy_graphs(arena);
        return true;
    }

    void upload_expert_ptrs(const Q4LayerGpu& lg, cudaStream_t stream) {
        const std::size_t one_bytes = G::n_experts * sizeof(const unsigned char*);
        if (h_pinned_ptrs_) {
            auto* dst = static_cast<unsigned char*>(h_pinned_ptrs_);
            std::memcpy(dst, lg.gate_ptrs.data(), one_bytes);
            std::memcpy(dst + one_bytes, lg.up_ptrs.data(), one_bytes);
            std::memcpy(dst + 2u * one_bytes, lg.down_ptrs.data(), one_bytes);
            checked(cudaMemcpyAsync(
                lg.d_gate_ptrs, dst, 3u * one_bytes, cudaMemcpyHostToDevice, stream
            ));
            // Pointer tables are contiguous (`ptr_slot(il, 0/1/2)`), so 1 copy covers
            // all 3; wait on stream before next caller reuses h_pinned_ptrs_.
            checked(cudaStreamSynchronize(stream));
            return;
        }
        checked(cudaMemcpyAsync(
            lg.d_gate_ptrs,
            lg.gate_ptrs.data(),
            one_bytes,
            cudaMemcpyHostToDevice,
            stream
        ));
        checked(cudaMemcpyAsync(
            lg.d_up_ptrs, lg.up_ptrs.data(), one_bytes, cudaMemcpyHostToDevice, stream
        ));
        checked(cudaMemcpyAsync(
            lg.d_down_ptrs,
            lg.down_ptrs.data(),
            one_bytes,
            cudaMemcpyHostToDevice,
            stream
        ));
    }

    // Promotes highest-frequency experts of mapped spilled layers into their VRAM
    // hot-cache slots via pinned async H2D without invalidating any CUDA Graph!
    void promote_hot_experts(
        CudaDeviceOperations& /*arena*/, cudaStream_t stream, bool read_gpu_freq
    ) {
        if (read_gpu_freq && d_expert_freq_base_) {
            std::array<unsigned, G::n_main_layers * G::n_experts> h_freq{};
            checked(cudaMemcpyAsync(
                h_freq.data(),
                d_expert_freq_base_,
                h_freq.size() * sizeof(unsigned),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaMemsetAsync(
                d_expert_freq_base_, 0, h_freq.size() * sizeof(unsigned), stream
            ));
            checked(cudaStreamSynchronize(stream));
            for (std::size_t il = 0; il < G::n_main_layers; ++il) {
                auto& lg = layers_[il];
                if (lg.all_experts_resident || lg.hot_cache_slots == 0u
                    || !lg.h_mapped_experts)
                    continue;
                const unsigned* fl = h_freq.data() + il * G::n_experts;
                for (std::size_t e = 0; e < G::n_experts; ++e) {
                    lg.expert_score[e] = ((lg.expert_score[e] * 3ULL) >> 2)
                                         + std::uint64_t(fl[e]) * 8ULL;
                }
            }
        }

        bool any_copied = false;
        for (std::size_t il = 0; il < G::n_main_layers; ++il) {
            auto& lg = layers_[il];
            if (lg.all_experts_resident || lg.hot_cache_slots == 0u
                || !lg.h_mapped_experts || !lg.d_mapped_experts)
                continue;
            std::array<std::pair<std::uint64_t, unsigned>, G::n_experts> ranked;
            std::size_t active_n = 0;
            for (unsigned e = 0; e < G::n_experts; ++e) {
                if (lg.expert_score[e] > 0)
                    ranked[active_n++] = {lg.expert_score[e], e};
            }
            if (active_n == 0)
                continue;
            const std::size_t want =
                std::min<std::size_t>(active_n, lg.hot_cache_slots);
            std::partial_sort(
                ranked.begin(),
                ranked.begin() + std::ptrdiff_t(want),
                ranked.begin() + std::ptrdiff_t(active_n),
                [](const auto& a, const auto& b) {
                    return a.first != b.first ? (a.first > b.first)
                                              : (a.second < b.second);
                }
            );
            std::array<std::uint8_t, G::n_experts> in_top{};
            for (std::size_t i = 0; i < want; ++i)
                in_top[ranked[i].second] = 1u;

            const std::size_t triple =
                lg.gate_expert_bytes + lg.up_expert_bytes + lg.down_expert_bytes;
            const auto* h_base = static_cast<const std::byte*>(lg.h_mapped_experts);
            bool dirty = false;
            for (std::size_t i = 0; i < want; ++i) {
                const unsigned e = ranked[i].second;
                if (lg.expert_to_slot[e] >= 0)
                    continue;
                // Find an empty slot or evict lowest-scoring slot not in `in_top`.
                int victim = -1;
                std::uint64_t worst = std::numeric_limits<std::uint64_t>::max();
                for (unsigned s = 0; s < lg.hot_cache_slots; ++s) {
                    const int cur_e = lg.slot_to_expert[s];
                    if (cur_e < 0) {
                        victim = int(s);
                        break;
                    }
                    if (!in_top[cur_e] && lg.expert_score[cur_e] < worst) {
                        worst = lg.expert_score[cur_e];
                        victim = int(s);
                    }
                }
                if (victim < 0)
                    break;
                const int old_e = lg.slot_to_expert[victim];
                if (old_e >= 0) {
                    // Demote old_e back to zero-copy mapped pinned host RAM!
                    const unsigned char* eb =
                        lg.d_mapped_experts + std::size_t(old_e) * triple;
                    lg.expert_to_slot[old_e] = -1;
                    lg.gate_ptrs[old_e] = eb;
                    lg.up_ptrs[old_e] =
                        lg.merged_gate_up_exps ? nullptr : (eb + lg.gate_expert_bytes);
                    lg.down_ptrs[old_e] =
                        eb + lg.gate_expert_bytes + lg.up_expert_bytes;
                }
                unsigned char* d_slot = lg.hot_slot_ptrs[victim];
                checked(cudaMemcpyAsync(
                    d_slot,
                    h_base + std::size_t(e) * triple,
                    triple,
                    cudaMemcpyHostToDevice,
                    stream
                ));
                lg.slot_to_expert[victim] = int(e);
                lg.expert_to_slot[e] = victim;
                lg.gate_ptrs[e] = d_slot;
                lg.up_ptrs[e] =
                    lg.merged_gate_up_exps ? nullptr : (d_slot + lg.gate_expert_bytes);
                lg.down_ptrs[e] = d_slot + lg.gate_expert_bytes + lg.up_expert_bytes;
                dirty = true;
                any_copied = true;
            }
            if (dirty)
                upload_expert_ptrs(lg, stream);
        }
        if (any_copied)
            checked(cudaStreamSynchronize(stream));
        bool all_warm = true;
        for (const auto& lg : layers_) {
            if (!lg.all_experts_resident && lg.hot_cache_slots > 0u
                && lg.h_mapped_experts) {
                unsigned filled = 0u;
                for (int s : lg.slot_to_expert)
                    if (s >= 0)
                        ++filled;
                if (filled * 5u < lg.hot_cache_slots * 4u) {
                    all_warm = false;
                    break;
                }
            }
        }
        hot_cache_warm_ = all_warm && (post_prefill_warmup_ == 0u);
        if (post_prefill_warmup_ > 0u)
            --post_prefill_warmup_;
    }

    void destroy_decode_graphs(CudaDeviceOperations& arena) {
        auto free_one = [&](cudaGraphExec_t& g) {
            if (g) {
                arena.sync_inkling_stream();
                checked(cudaGraphExecDestroy(g));
                g = nullptr;
            }
        };
        free_one(decode_graph_);
        free_one(decode_graph_sparse_);
        free_one(decode_graph_topk_);
        free_one(decode_graph_topk_sparse_);
        decode_graph_scratch_ = nullptr;
        decode_graph_kv_cap_ = 0;
    }

    void destroy_mtp_graphs(CudaDeviceOperations& arena) {
        auto free_one = [&](cudaGraphExec_t& g) {
            if (g) {
                arena.sync_inkling_stream();
                checked(cudaGraphExecDestroy(g));
                g = nullptr;
            }
        };
        free_one(mtp_draft_graph_);
        free_one(mtp_draft_graph_sparse_);
        free_one(mtp_verify_graph_);
        free_one(mtp_verify_graph_sparse_);
        free_one(mtp_draft_graph_topk_);
        free_one(mtp_draft_graph_topk_sparse_);
        free_one(mtp_verify_graph_topk_);
        free_one(mtp_verify_graph_topk_sparse_);
        mtp_graph_scratch_ = nullptr;
        mtp_graph_kv_cap_ = 0;
        mtp_graph_batch_m_ = 0;
    }

    void destroy_graphs(CudaDeviceOperations& arena) {
        destroy_decode_graphs(arena);
        destroy_mtp_graphs(arena);
    }

    void set_qsa_mirrors_valid(
        CudaDeviceOperations& arena,
        std::size_t valid_tokens,
        bool include_mtp,
        bool decision_overlay
    ) {
        const std::size_t n_qsa =
            include_mtp ? (G::n_qsa_layers + 1u) : G::n_qsa_layers;
        const std::uint64_t kv_base =
            decision_overlay ? kQwen4DecisionKvKeyBase : kQwen4QsaKvKeyBase;
        const std::uint64_t idx_base =
            decision_overlay ? kQwen4DecisionIdxKeyBase : kQwen4QsaIdxKeyBase;
        for (std::size_t q = 0; q < n_qsa; ++q) {
            if (auto it = arena.mirrors.find(kv_base + q); it != arena.mirrors.end())
                it->second.valid = std::min(valid_tokens, it->second.capacity);
            if (auto it = arena.mirrors.find(idx_base + q); it != arena.mirrors.end())
                it->second.valid = std::min(valid_tokens, it->second.capacity);
        }
    }

    // Reclaims optional GPU hot-expert cache slots from zero-copy-backed
    // spilled layers (in reverse routing-entropy order) when desktop VRAM
    // pressure shrinks available headroom below what long-context QSA KV/idx
    // mirrors require. Every reclaimed layer falls back seamlessly to its
    // already-mapped pinned host slab, preserving CUDA Graph decode and MTP.
    bool reclaim_hot_cache_for_kv(CudaDeviceOperations& arena, std::size_t need_bytes) {
        bool reclaimed_any = arena.weights.shrink_to_allocated() > 0;
        if (arena.spare_vram_bytes() >= need_bytes)
            return reclaimed_any;

        bool synced = false;
        for (std::size_t idx = G::n_main_layers; idx > 0; --idx) {
            const std::size_t il = G::kLayerEntropyOrder[idx - 1];
            auto& lg = layers_[il];
            if (lg.all_experts_resident || lg.hot_slot_ptrs.empty()
                || !lg.d_mapped_experts)
                continue;
            if (!synced) {
                destroy_graphs(arena);
                arena.sync_inkling_stream();
                synced = true;
            }
            const std::size_t triple =
                lg.gate_expert_bytes + lg.up_expert_bytes + lg.down_expert_bytes;
            for (std::size_t e = 0; e < G::n_experts; ++e) {
                const unsigned char* eb = lg.d_mapped_experts + e * triple;
                lg.gate_ptrs[e] = eb;
                lg.up_ptrs[e] =
                    lg.merged_gate_up_exps ? nullptr : (eb + lg.gate_expert_bytes);
                lg.down_ptrs[e] = eb + lg.gate_expert_bytes + lg.up_expert_bytes;
            }
            if (lg.d_gate_ptrs)
                upload_expert_ptrs(lg, cudaStreamLegacy);

            std::vector<kadan::WeightIdentity> slot_ids;
            slot_ids.reserve(lg.hot_slot_ptrs.size());
            for (std::size_t s = 0; s < lg.hot_slot_ptrs.size(); ++s) {
                slot_ids.push_back(
                    kadan::WeightIdentity{
                        0x5134484300000000ULL | (std::uint64_t(il) << 16) | s, 0
                    }
                );
            }
            lg.hot_slot_ptrs.clear();
            lg.hot_cache_slots = 0u;
            lg.slot_to_expert.clear();
            lg.slot_last_use.clear();
            lg.expert_to_slot.fill(-1);

            if (arena.weights.release_sources(slot_ids) > 0)
                reclaimed_any = true;
            if (arena.weights.shrink_to_allocated() > 0)
                reclaimed_any = true;
            if (arena.spare_vram_bytes() >= need_bytes)
                break;
        }
        return reclaimed_any;
    }

    // Ensures all QSA KV + indexer mirrors have capacity >= `need_pos`.
    // When `fresh_reset` is true (`position == 0`), releases any undersized mirror
    // BEFORE reallocating so growing to 16K ctx never incurs double-peak VRAM!
    bool ensure_qsa_mirrors(
        CudaDeviceOperations& arena,
        std::size_t need_pos,
        bool include_mtp,
        bool decision_overlay,
        bool fresh_reset = false
    ) {
        bool reallocated = false;
        const std::size_t n_qsa =
            include_mtp ? (G::n_qsa_layers + 1u) : G::n_qsa_layers;
        const std::uint64_t kv_base =
            decision_overlay ? kQwen4DecisionKvKeyBase : kQwen4QsaKvKeyBase;
        const std::uint64_t idx_base =
            decision_overlay ? kQwen4DecisionIdxKeyBase : kQwen4QsaIdxKeyBase;
        if (fresh_reset) {
            bool any_release = false;
            for (std::size_t q = 0; q < n_qsa; ++q) {
                if (auto it = arena.mirrors.find(kv_base + q);
                    it != arena.mirrors.end()) {
                    if (it->second.capacity < need_pos) {
                        if (!any_release) {
                            arena.sync_inkling_stream();
                            any_release = true;
                        }
                        arena.release_mirror(it->second);
                        arena.mirrors.erase(it);
                        reallocated = true;
                    } else {
                        it->second.valid = 0;
                    }
                }
                if (auto it = arena.mirrors.find(idx_base + q);
                    it != arena.mirrors.end()) {
                    if (it->second.capacity < need_pos) {
                        if (!any_release) {
                            arena.sync_inkling_stream();
                            any_release = true;
                        }
                        arena.release_mirror(it->second);
                        arena.mirrors.erase(it);
                        reallocated = true;
                    } else {
                        it->second.valid = 0;
                    }
                }
            }
        } else {
            // Ensure all in-flight KV / indexer writes on `inkling_stream` finish
            // before `arena.mirror()` copies `valid` rows on the default stream.
            bool need_sync = false;
            for (std::size_t q = 0; q < n_qsa && !need_sync; ++q) {
                if (auto it = arena.mirrors.find(kv_base + q);
                    it != arena.mirrors.end() && it->second.capacity < need_pos)
                    need_sync = true;
                if (auto it = arena.mirrors.find(idx_base + q);
                    it != arena.mirrors.end() && it->second.capacity < need_pos)
                    need_sync = true;
            }
            if (need_sync)
                arena.sync_inkling_stream();
        }
        auto estimate_remaining_bytes = [&](std::size_t from_q) -> std::size_t {
            const std::size_t target_cap =
                std::min(desc_.context, ((need_pos + 255u) / 256u) * 256u);
            const std::size_t kv_full =
                2u * target_cap * G::n_embd_kv * sizeof(std::uint16_t);
            const std::size_t idx_full =
                2u * target_cap * G::idx_dim * sizeof(std::uint16_t);
            std::size_t total =
                kv_full + (32ULL << 20);  // 1-mirror resize overlap + slab slack
            for (std::size_t r = from_q; r < n_qsa; ++r) {
                if (auto it = arena.mirrors.find(kv_base + r);
                    it == arena.mirrors.end()) {
                    total += kv_full;
                } else if (it->second.capacity < need_pos) {
                    const std::size_t old_b =
                        2u * it->second.capacity * G::n_embd_kv * sizeof(std::uint16_t);
                    total += kv_full > old_b ? (kv_full - old_b) : 0u;
                }
                if (auto it = arena.mirrors.find(idx_base + r);
                    it == arena.mirrors.end()) {
                    total += idx_full;
                } else if (it->second.capacity < need_pos) {
                    const std::size_t old_b =
                        2u * it->second.capacity * G::idx_dim * sizeof(std::uint16_t);
                    total += idx_full > old_b ? (idx_full - old_b) : 0u;
                }
            }
            return total;
        };
        for (std::size_t q = 0; q < n_qsa; ++q) {
            auto* prev_kv = arena.mirrors.contains(kv_base + q)
                                ? arena.mirrors[kv_base + q].data
                                : nullptr;
            auto* kv =
                arena.mirror(kv_base + q, need_pos, G::n_embd_kv, true, desc_.context);
            if (!kv && !decision_overlay
                && reclaim_hot_cache_for_kv(arena, estimate_remaining_bytes(q))) {
                kv = arena.mirror(
                    kv_base + q, need_pos, G::n_embd_kv, true, desc_.context
                );
            }
            require(kv != nullptr, "qwen4_gpu_kv_oom");
            if (kv->data != prev_kv)
                reallocated = true;
            auto* prev_idx = arena.mirrors.contains(idx_base + q)
                                 ? arena.mirrors[idx_base + q].data
                                 : nullptr;
            auto* idx =
                arena.mirror(idx_base + q, need_pos, G::idx_dim, true, desc_.context);
            if (!idx && !decision_overlay
                && reclaim_hot_cache_for_kv(arena, estimate_remaining_bytes(q))) {
                idx = arena.mirror(
                    idx_base + q, need_pos, G::idx_dim, true, desc_.context
                );
            }
            require(idx != nullptr, "qwen4_gpu_idx_oom");
            if (idx->data != prev_idx)
                reallocated = true;
        }
        return reallocated;
    }

    // Dispatches matmul `out = x @ W^T`:
    //   - m <= 8: Q8 __dp4a packed matvec (zero F32 weight expansion!)
    //   - m >= 16: FP16 tile dequant + cuBLAS Tensor Core GEMM (FP32 accum).
    void launch_project(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        const Q4MatrixRef& mat,
        const float* x_dev,
        bool x_q8_ready,
        bool x_fp16_ready,
        float* out_dev,
        unsigned rows,
        unsigned out_stride = 0u
    ) {
        if (out_stride == 0u)
            out_stride = mat.out;
        auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
        auto* x_fp16 = arena.at<__half>(sc.x_fp16);
        auto* w_fp16 = arena.at<__half>(sc.w_fp16);

        if (rows < 8u) {
            with_q4_kind(mat.kind, [&](auto K) {
                constexpr int Kind = decltype(K)::value;
                using kadan::gguf::Encoding;
                if constexpr (q4_kind_uses_q8<Kind>()) {
                    if (!x_q8_ready) {
                        q4_quantize_q8_kernel<<<
                            dim3(mat.in >> 5, rows),
                            32,
                            0,
                            stream>>>(x_dev, x_q8, mat.in);
                    }
                }
                constexpr bool can_splitk = q4_kind_uses_q8<Kind>() || Kind == -1
                                            || Kind == int(Encoding::bf16)
                                            || Kind == int(Encoding::f16);
                auto launch_chunk = [&](unsigned r0, unsigned rc) {
                    const Q4Q8Block* xq = x_q8 + std::size_t(r0) * (mat.in >> 5);
                    const float* xf = x_dev + std::size_t(r0) * mat.in;
                    float* od = out_dev + std::size_t(r0) * out_stride;
                    if constexpr (q4_kind_uses_q8<Kind>()) {
                        if (mat.in == 256u) {
                            const unsigned gx = (mat.out + 15u) >> 4;
                            if (rc == 1u) {
                                q4_matvec_shortk_kernel<Kind, 1, 8>
                                    <<<gx, 128, 0, stream>>>(
                                        mat.data,
                                        mat.row_bytes,
                                        xq,
                                        od,
                                        mat.out,
                                        1u,
                                        out_stride
                                    );
                            } else {
                                q4_matvec_shortk_kernel<Kind, 4, 8>
                                    <<<gx, 128, 0, stream>>>(
                                        mat.data,
                                        mat.row_bytes,
                                        xq,
                                        od,
                                        mat.out,
                                        rc,
                                        out_stride
                                    );
                            }
                            return;
                        }
                        if (mat.in == 512u) {
                            const unsigned gx = (mat.out + 7u) >> 3;
                            if (rc == 1u) {
                                q4_matvec_shortk_kernel<Kind, 1, 16>
                                    <<<gx, 128, 0, stream>>>(
                                        mat.data,
                                        mat.row_bytes,
                                        xq,
                                        od,
                                        mat.out,
                                        1u,
                                        out_stride
                                    );
                            } else {
                                q4_matvec_shortk_kernel<Kind, 4, 16>
                                    <<<gx, 128, 0, stream>>>(
                                        mat.data,
                                        mat.row_bytes,
                                        xq,
                                        od,
                                        mat.out,
                                        rc,
                                        out_stride
                                    );
                            }
                            return;
                        }
                    }
                    if constexpr (can_splitk) {
                        if (mat.out <= 512u && mat.in >= 2048u) {
                            if (rc == 1u) {
                                q4_matvec_splitk_kernel<Kind, 1>
                                    <<<mat.out, 128, 0, stream>>>(
                                        mat.data,
                                        mat.row_bytes,
                                        xq,
                                        xf,
                                        od,
                                        mat.in,
                                        1u,
                                        out_stride
                                    );
                            } else {
                                q4_matvec_splitk_kernel<Kind, 4>
                                    <<<mat.out, 128, 0, stream>>>(
                                        mat.data,
                                        mat.row_bytes,
                                        xq,
                                        xf,
                                        od,
                                        mat.in,
                                        rc,
                                        out_stride
                                    );
                            }
                            return;
                        }
                    }
                    const unsigned grid_x = (mat.out + 3u) >> 2;
                    if (rc == 1u) {
                        q4_matvec_kernel<Kind, 1><<<grid_x, 128, 0, stream>>>(
                            mat.data,
                            mat.row_bytes,
                            xq,
                            xf,
                            od,
                            mat.in,
                            mat.out,
                            1u,
                            out_stride
                        );
                    } else {
                        q4_matvec_kernel<Kind, 4><<<grid_x, 128, 0, stream>>>(
                            mat.data,
                            mat.row_bytes,
                            xq,
                            xf,
                            od,
                            mat.in,
                            mat.out,
                            rc,
                            out_stride
                        );
                    }
                };
                if (rows <= 4u) {
                    launch_chunk(0u, rows);
                } else {
                    for (unsigned r0 = 0; r0 < rows; r0 += 4u)
                        launch_chunk(r0, std::min(4u, rows - r0));
                }
            });
            return;
        }

        // Prefill Tensor Core FP16 GEMM (FP32 accumulation):
        if (!x_fp16_ready) {
            const std::size_t n = std::size_t(rows) * mat.in;
            q4_f32_to_fp16_kernel<<<unsigned((n + 255u) >> 8), 256, 0, stream>>>(
                x_dev, x_fp16, n
            );
        }
        checked(cublasSetStream(arena.blas, stream));
        const float one = 1.0f, zero = 0.0f;
        const unsigned tile_out = unsigned(kGemmTileElems / mat.in);
        for (unsigned o0 = 0; o0 < mat.out; o0 += tile_out) {
            const unsigned oc = std::min(tile_out, mat.out - o0);
            with_q4_kind(mat.kind, [&](auto K) {
                constexpr int Kind = decltype(K)::value;
                q4_dequant_to_fp16_kernel<Kind>
                    <<<dim3(mat.in >> 8, (oc + 3u) >> 2), 128, 0, stream>>>(
                        mat.data, mat.row_bytes, o0, oc, mat.in, w_fp16
                    );
            });
            checked(cublasGemmEx(
                arena.blas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                int(oc),
                int(rows),
                int(mat.in),
                &one,
                w_fp16,
                CUDA_R_16F,
                int(mat.in),
                x_fp16,
                CUDA_R_16F,
                int(mat.in),
                &zero,
                out_dev + o0,
                CUDA_R_32F,
                int(out_stride),
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
        }
    }

    // Runs `hc_mix`: res_hc -> cur [rows, 2048] + optional inject [rows, 4].
    void launch_hc_mix(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        const float* res_hc,
        const float* w_norm,
        bool merged_down_inject,
        const Q4MatrixRef& down_inject,
        const Q4MatrixRef& down,
        const Q4MatrixRef& inject_w,
        const Q4MatrixRef& up,
        bool compute_inject,
        float* cur_out,
        float* inject_out,
        unsigned rows
    ) {
        std::size_t off = sc.work;
        auto w_alloc = [&](std::size_t bytes) -> std::size_t {
            off = align256(off);
            const std::size_t r = off;
            off += bytes;
            return r;
        };
        auto* xn = arena.at<float>(w_alloc(rows * G::hc_dim * sizeof(float)));
        auto* lo = arena.at<float>(w_alloc(rows * G::hc_low_rank * sizeof(float)));
        auto* down_tmp = arena.at<float>(
            w_alloc(rows * (G::hc_low_rank + G::hc_mult) * sizeof(float))
        );
        auto* gate = arena.at<float>(w_alloc(rows * G::hc_dim * sizeof(float)));
        auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
        auto* x_fp16 = arena.at<__half>(sc.x_fp16);

        q4_hc_grouped_rms_norm_kernel<<<dim3(4u, rows), 256, 0, stream>>>(
            res_hc, w_norm, xn
        );

        const bool prep_q8 = rows < 8u;
        if (prep_q8) {
            q4_quantize_q8_kernel<<<dim3(G::hc_dim >> 5, rows), 32, 0, stream>>>(
                xn, x_q8, unsigned(G::hc_dim)
            );
        } else {
            const std::size_t n = std::size_t(rows) * G::hc_dim;
            q4_f32_to_fp16_kernel<<<unsigned((n + 255u) >> 8), 256, 0, stream>>>(
                xn, x_fp16, n
            );
        }

        if (compute_inject && merged_down_inject) {
            launch_project(
                arena, stream, sc, down_inject, xn, prep_q8, !prep_q8, down_tmp, rows
            );
            q4_hc_down_silu_split_kernel<<<dim3(1u, rows), 256, 0, stream>>>(
                down_tmp, lo, inject_out, rows, true
            );
        } else if (compute_inject) {
            launch_project(
                arena, stream, sc, down, xn, prep_q8, !prep_q8, down_tmp, rows
            );
            q4_hc_down_silu_split_kernel<<<dim3(1u, rows), 256, 0, stream>>>(
                down_tmp, lo, nullptr, rows, false
            );
            launch_project(
                arena, stream, sc, inject_w, xn, prep_q8, !prep_q8, inject_out, rows
            );
            q4_scale_inplace_kernel<<<
                unsigned((rows * G::hc_mult + 255u) >> 8),
                256,
                0,
                stream>>>(inject_out, 1.0f / float(G::hc_mult), rows * G::hc_mult);
        } else {
            launch_project(
                arena, stream, sc, down, xn, prep_q8, !prep_q8, down_tmp, rows
            );
            q4_hc_down_silu_split_kernel<<<dim3(1u, rows), 256, 0, stream>>>(
                down_tmp, lo, nullptr, rows, false
            );
        }

        launch_project(arena, stream, sc, up, lo, false, false, gate, rows);
        const std::size_t total = std::size_t(rows) * G::n_embd;
        q4_hc_mix_reduce_kernel<<<unsigned((total + 255u) >> 8), 256, 0, stream>>>(
            xn, gate, cur_out, rows
        );
    }

    // Runs one QSA attention block (used by main layers 3,7..39 and blk.40 MTP).
    void launch_qsa_block(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        const Q4LayerGpu& lg,
        std::size_t qsa_slot,
        bool decision_overlay,
        const float* cur,
        float* block_out,
        const Q4StepParams* step_params_dev,
        unsigned first_pos,
        unsigned rows,
        const kadan::Qwen4MropePos* mrope_pos_dev = nullptr,
        unsigned rope_delta = 0u
    ) {
        const std::uint64_t kv_key =
            (decision_overlay ? kQwen4DecisionKvKeyBase : kQwen4QsaKvKeyBase)
            + qsa_slot;
        const std::uint64_t idx_key =
            (decision_overlay ? kQwen4DecisionIdxKeyBase : kQwen4QsaIdxKeyBase)
            + qsa_slot;
        const auto& kv_m = arena.mirrors.at(kv_key);
        const auto& idx_m = arena.mirrors.at(idx_key);
        auto* k_mirror = reinterpret_cast<__half*>(kv_m.data);
        auto* v_mirror = k_mirror + kv_m.capacity * G::n_embd_kv;
        auto* idx_k_raw = reinterpret_cast<__half*>(idx_m.data);
        auto* idx_k_pooled = idx_k_raw + idx_m.capacity * G::idx_dim;

        // Carve QSA work buffers from phase-aliased `sc.work`.
        std::size_t off = sc.work;
        auto w_alloc = [&](std::size_t bytes) -> std::size_t {
            off = align256(off);
            const std::size_t r = off;
            off += bytes;
            return r;
        };
        auto* q_gate =
            arena.at<float>(w_alloc(rows * 2u * G::n_embd_q * sizeof(float)));
        auto* q_buf = arena.at<float>(w_alloc(rows * G::n_embd_q * sizeof(float)));
        auto* gate_buf = arena.at<float>(w_alloc(rows * G::n_embd_q * sizeof(float)));
        auto* k_new = arena.at<float>(w_alloc(rows * G::n_embd_kv * sizeof(float)));
        auto* v_new = arena.at<float>(w_alloc(rows * G::n_embd_kv * sizeof(float)));
        auto* idx_q_raw = arena.at<float>(w_alloc(rows * 512u * sizeof(float)));
        auto* idx_q = arena.at<float>(w_alloc(rows * 512u * sizeof(float)));
        auto* idx_k = arena.at<float>(w_alloc(rows * 128u * sizeof(float)));
        // q_gate is dead after q4_qsa_prep_qkv_idx_kernel; alias attn_out to save 16
        // MiB.
        auto* attn_out = q_gate;
        auto* partials = arena.at<float>(w_alloc(
            std::min<unsigned>(rows, 4u) * 16u * kQsaDecodeSplits * 258u * sizeof(float)
        ));
        const unsigned sel_stride = unsigned(G::idx_top_k + G::idx_compress_ratio);
        auto* sel_pos =
            arena.at<std::uint32_t>(w_alloc(rows * sel_stride * sizeof(std::uint32_t)));
        auto* sel_cnt = arena.at<std::uint32_t>(w_alloc(rows * sizeof(std::uint32_t)));
        auto* scores_dev = arena.at<float>(w_alloc(
            rows * ((desc_.context / G::idx_compress_ratio) + 1u) * sizeof(float)
        ));

        auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
        auto* x_fp16 = arena.at<__half>(sc.x_fp16);
        const bool prep_q8 = rows < 8u;
        if (prep_q8) {
            q4_quantize_q8_kernel<<<dim3(G::n_embd >> 5, rows), 32, 0, stream>>>(
                cur, x_q8, unsigned(G::n_embd)
            );
        } else {
            const std::size_t n = std::size_t(rows) * G::n_embd;
            q4_f32_to_fp16_kernel<<<unsigned((n + 255u) >> 8), 256, 0, stream>>>(
                cur, x_fp16, n
            );
        }

        launch_project(
            arena, stream, sc, lg.attn_q, cur, prep_q8, !prep_q8, q_gate, rows
        );
        launch_project(
            arena, stream, sc, lg.attn_k, cur, prep_q8, !prep_q8, k_new, rows
        );
        launch_project(
            arena, stream, sc, lg.attn_v, cur, prep_q8, !prep_q8, v_new, rows
        );
        launch_project(
            arena, stream, sc, lg.idx_q_proj, cur, prep_q8, !prep_q8, idx_q_raw, rows
        );
        launch_project(
            arena, stream, sc, lg.idx_k_proj, cur, prep_q8, !prep_q8, idx_k, rows
        );

        const unsigned first_rope_pos =
            first_pos >= rope_delta ? (first_pos - rope_delta) : 0u;
        q4_qsa_prep_qkv_idx_kernel<<<dim3(22u, rows), 256, 0, stream>>>(
            q_gate,
            k_new,
            v_new,
            idx_q_raw,
            idx_k,
            lg.attn_q_norm,
            lg.attn_k_norm,
            lg.idx_q_norm,
            q_buf,
            gate_buf,
            idx_q,
            k_mirror,
            v_mirror,
            idx_k_raw,
            step_params_dev,
            first_pos,
            mrope_pos_dev,
            first_rope_pos
        );

        // Pool any completed 4-token blocks into idx_k_pooled.
        const unsigned pool_grid = step_params_dev
                                       ? ((rows + 3u) >> 2)
                                       : (((first_pos + rows) >> 2) - (first_pos >> 2));
        if (pool_grid > 0u) {
            q4_qsa_pool_idx_k_kernel<<<pool_grid, 128, 0, stream>>>(
                idx_k_raw,
                lg.idx_k_norm,
                idx_k_pooled,
                step_params_dev,
                first_pos,
                rows,
                mrope_pos_dev,
                rope_delta
            );
        }

        // Sparse Lightning Indexer selection when visible tokens exceed top_k (2048).
        // 100% GPU radix Top-512 selection: zero D2H, zero CPU sort, zero H2D,
        // zero stream sync, and CUDA Graph capturable!
        const unsigned max_visible = first_pos + rows;
        const bool need_sparse = step_params_dev ? (kv_m.capacity > G::idx_top_k
                                                    && max_visible > G::idx_top_k)
                                                 : (max_visible > G::idx_top_k);
        const std::uint32_t* active_sel_pos = nullptr;
        const std::uint32_t* active_sel_cnt = nullptr;
        if (need_sparse) {
            const unsigned n_pools =
                step_params_dev ? unsigned(kv_m.capacity >> 2) : (max_visible >> 2);
            q4_qsa_score_pools_kernel<<<
                dim3((n_pools + 3u) >> 2, rows),
                128,
                0,
                stream>>>(
                idx_q, idx_k_pooled, scores_dev, n_pools, step_params_dev, first_pos
            );
            q4_qsa_topk_pools_kernel<<<rows, 256, 0, stream>>>(
                scores_dev,
                n_pools,
                step_params_dev,
                first_pos,
                sel_stride,
                sel_pos,
                sel_cnt
            );
            active_sel_pos = sel_pos;
            active_sel_cnt = sel_cnt;
        }

        if (rows <= 4u) {
            q4_qsa_attend_stage1_kernel<<<
                dim3(kQsaDecodeSplits, 2u * rows),
                256,
                0,
                stream>>>(
                q_buf,
                k_mirror,
                v_mirror,
                active_sel_pos,
                active_sel_cnt,
                sel_stride,
                step_params_dev,
                first_pos,
                partials
            );
            q4_qsa_attend_stage2_kernel<<<dim3(16u, rows), 256, 0, stream>>>(
                partials, gate_buf, attn_out
            );
        } else {
            q4_qsa_attend_prefill_kernel<<<dim3(2u, rows), 256, 0, stream>>>(
                q_buf,
                gate_buf,
                k_mirror,
                v_mirror,
                active_sel_pos,
                active_sel_cnt,
                sel_stride,
                first_pos,
                attn_out
            );
        }

        launch_project(
            arena, stream, sc, lg.attn_output, attn_out, false, false, block_out, rows
        );
    }

    // Loads a missed expert into a spilled layer's GPU hot-cache LRU slot via pinned
    // H2D.
    void ensure_hot_expert(
        Q4LayerGpu& lg,
        std::size_t il,
        unsigned exp_id,
        cudaStream_t stream,
        const std::atomic_bool& cancel
    ) {
        if (lg.expert_to_slot[exp_id] >= 0) {
            lg.slot_last_use[lg.expert_to_slot[exp_id]] = ++lg.cache_clock;
            return;
        }
        // Pick an empty slot or LRU victim.
        unsigned victim = 0u;
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        for (unsigned s = 0; s < lg.hot_cache_slots; ++s) {
            if (lg.slot_to_expert[s] < 0) {
                victim = s;
                break;
            }
            if (lg.slot_last_use[s] < oldest) {
                oldest = lg.slot_last_use[s];
                victim = s;
            }
        }
        if (lg.slot_to_expert[victim] >= 0) {
            const unsigned old_e = unsigned(lg.slot_to_expert[victim]);
            lg.expert_to_slot[old_e] = -1;
            lg.gate_ptrs[old_e] = nullptr;
            lg.up_ptrs[old_e] = nullptr;
            lg.down_ptrs[old_e] = nullptr;
        }

        const std::size_t triple =
            lg.gate_expert_bytes + lg.up_expert_bytes + lg.down_expert_bytes;
        auto* h_buf = static_cast<std::byte*>(h_pinned_stage_);
        desc_.host_read_expert(
            il, exp_id, 0, std::span(h_buf, lg.gate_expert_bytes), cancel
        );
        if (!lg.merged_gate_up_exps) {
            desc_.host_read_expert(
                il,
                exp_id,
                1,
                std::span(h_buf + lg.gate_expert_bytes, lg.up_expert_bytes),
                cancel
            );
        }
        desc_.host_read_expert(
            il,
            exp_id,
            2,
            std::span(
                h_buf + lg.gate_expert_bytes + lg.up_expert_bytes, lg.down_expert_bytes
            ),
            cancel
        );

        unsigned char* d_slot = lg.hot_slot_ptrs[victim];
        checked(cudaMemcpyAsync(d_slot, h_buf, triple, cudaMemcpyHostToDevice, stream));
        // Ensure H2D finishes before the next miss can reuse h_pinned_stage_.
        checked(cudaStreamSynchronize(stream));
        lg.slot_to_expert[victim] = int(exp_id);
        lg.expert_to_slot[exp_id] = int(victim);
        lg.slot_last_use[victim] = ++lg.cache_clock;
        lg.gate_ptrs[exp_id] = d_slot;
        lg.up_ptrs[exp_id] =
            lg.merged_gate_up_exps ? nullptr : (d_slot + lg.gate_expert_bytes);
        lg.down_ptrs[exp_id] = d_slot + lg.gate_expert_bytes + lg.up_expert_bytes;
    }

    // Runs MoE + sigmoid-gated shared expert for one layer.
    void launch_moe_block(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        Q4LayerGpu& lg,
        std::size_t il,
        const float* cur,
        float* block_out,
        unsigned rows,
        bool capturing_graph,
        const std::atomic_bool& cancel
    ) {
        std::size_t off = sc.work;
        auto w_alloc = [&](std::size_t bytes) -> std::size_t {
            off = align256(off);
            const std::size_t r = off;
            off += bytes;
            return r;
        };
        auto* router_logits =
            arena.at<float>(w_alloc(rows * G::n_experts * sizeof(float)));
        auto* top_idx =
            arena.at<unsigned>(w_alloc(rows * G::n_experts_used * sizeof(unsigned)));
        auto* top_w =
            arena.at<float>(w_alloc(rows * G::n_experts_used * sizeof(float)));
        const std::size_t mid_moe_elems = (rows <= 4u)
                                              ? (rows * G::n_experts_used * G::n_ff_exp)
                                              : (rows * G::n_ff_exp);
        const std::size_t mid_q8_blocks =
            (rows <= 4u) ? (rows * G::n_experts_used * (G::n_ff_exp / 32u)) : 1u;
        auto* mid_moe = arena.at<float>(w_alloc(mid_moe_elems * sizeof(float)));
        auto* mid_q8 = arena.at<Q4Q8Block>(w_alloc(mid_q8_blocks * sizeof(Q4Q8Block)));
        auto* sh_gate = arena.at<float>(w_alloc(rows * G::n_ff_shexp * sizeof(float)));
        auto* sh_up = arena.at<float>(w_alloc(rows * G::n_ff_shexp * sizeof(float)));
        auto* sh_out = arena.at<float>(w_alloc(rows * G::n_embd * sizeof(float)));
        auto* x_gath = arena.at<float>(w_alloc(rows * G::n_embd * sizeof(float)));
        auto* out_tmp = arena.at<float>(w_alloc(rows * G::n_embd * sizeof(float)));
        auto* tok_ids_dev =
            arena.at<unsigned>(w_alloc(rows * G::n_experts_used * sizeof(unsigned)));
        auto* tok_w_dev =
            arena.at<float>(w_alloc(rows * G::n_experts_used * sizeof(float)));
        const std::size_t triple =
            lg.gate_expert_bytes + lg.up_expert_bytes + lg.down_expert_bytes;
        auto* stage_dev0 =
            arena.at<unsigned char>(w_alloc(std::max<std::size_t>(triple, 256u)));
        auto* stage_dev1 =
            arena.at<unsigned char>(w_alloc(std::max<std::size_t>(triple, 256u)));

        auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
        auto* x_fp16 = arena.at<__half>(sc.x_fp16);
        const bool prep_q8 = rows < 8u;
        if (prep_q8) {
            q4_quantize_q8_kernel<<<dim3(G::n_embd >> 5, rows), 32, 0, stream>>>(
                cur, x_q8, unsigned(G::n_embd)
            );
        } else {
            const std::size_t n = std::size_t(rows) * G::n_embd;
            q4_f32_to_fp16_kernel<<<unsigned((n + 255u) >> 8), 256, 0, stream>>>(
                cur, x_fp16, n
            );
        }

        // 1. Router + Shared Expert (always VRAM-resident).
        {
            launch_project(
                arena,
                stream,
                sc,
                lg.ffn_gate_inp,
                cur,
                prep_q8,
                !prep_q8,
                router_logits,
                rows
            );
            q4_moe_router_topk_kernel<<<rows, 256, 0, stream>>>(
                router_logits, top_idx, top_w, desc_.expert_weight_scale
            );

            bool fused_sh = false;
            if (rows <= 4u) {
                with_q4_kind(lg.ffn_gate_shexp.kind, [&](auto GK) {
                    with_q4_kind(lg.ffn_up_shexp.kind, [&](auto UK) {
                        constexpr int GKind = decltype(GK)::value;
                        constexpr int UKind = decltype(UK)::value;
                        if constexpr (
                            q4_kind_uses_q8<GKind>() && q4_kind_uses_q8<UKind>()
                        ) {
                            if (rows == 1u) {
                                q4_shexp_gate_up_silu_kernel<GKind, UKind, 1>
                                    <<<unsigned(G::n_ff_shexp), 128, 0, stream>>>(
                                        lg.ffn_gate_shexp.data,
                                        lg.ffn_gate_shexp.row_bytes,
                                        lg.ffn_up_shexp.data,
                                        lg.ffn_up_shexp.row_bytes,
                                        x_q8,
                                        sh_gate,
                                        1u
                                    );
                            } else {
                                q4_shexp_gate_up_silu_kernel<GKind, UKind, 4>
                                    <<<unsigned(G::n_ff_shexp), 128, 0, stream>>>(
                                        lg.ffn_gate_shexp.data,
                                        lg.ffn_gate_shexp.row_bytes,
                                        lg.ffn_up_shexp.data,
                                        lg.ffn_up_shexp.row_bytes,
                                        x_q8,
                                        sh_gate,
                                        rows
                                    );
                            }
                            fused_sh = true;
                        }
                    });
                });
            }
            if (!fused_sh) {
                launch_project(
                    arena,
                    stream,
                    sc,
                    lg.ffn_gate_shexp,
                    cur,
                    prep_q8,
                    !prep_q8,
                    sh_gate,
                    rows
                );
                launch_project(
                    arena,
                    stream,
                    sc,
                    lg.ffn_up_shexp,
                    cur,
                    prep_q8,
                    !prep_q8,
                    sh_up,
                    rows
                );
                q4_silu_mul_kernel<<<
                    unsigned((rows * G::n_ff_shexp + 255u) >> 8),
                    256,
                    0,
                    stream>>>(sh_gate, sh_up, sh_gate, rows * G::n_ff_shexp);
            }
        }
        // NOTE: Defer `ffn_down_shexp` until after routed MoE so `sc.x_q8`
        // (holding quantized `cur [rows, 2048]`) stays intact for the indirect
        // MoE decode kernels below.

        // 2. Routed MoE execution:
        bool ran_moe = false;
        if (rows <= 4u && lg.all_experts_gpu_addressable) {
            // Fast 100%-GPU indirect decode path (works for BOTH full-resident AND
            // zero-copy mapped-hybrid layers; ZERO host sync, CUDA Graph capturable!).
            unsigned* freq_ptr = (!lg.all_experts_resident && lg.hot_cache_slots > 0u)
                                     ? lg.d_expert_freq
                                     : nullptr;
            const unsigned slots = rows * unsigned(G::n_experts_used);
            with_q4_kind(lg.gate_kind, [&](auto GK) {
                with_q4_kind(lg.up_kind, [&](auto UK) {
                    q4_moe_gate_up_silu_indirect_kernel<
                        decltype(GK)::value,
                        decltype(UK)::value>
                        <<<dim3(G::n_ff_exp >> 2, slots), 128, 0, stream>>>(
                            lg.d_gate_ptrs,
                            lg.d_up_ptrs,
                            lg.gate_row_bytes,
                            lg.up_row_bytes,
                            top_idx,
                            x_q8,
                            cur,
                            mid_moe,
                            lg.merged_gate_up_exps,
                            freq_ptr
                        );
                });
            });
            with_q4_kind(lg.down_kind, [&](auto DK) {
                constexpr int DKind = decltype(DK)::value;
                if constexpr (q4_kind_uses_q8<DKind>()) {
                    q4_quantize_q8_kernel<<<
                        dim3(G::n_ff_exp >> 5, slots),
                        32,
                        0,
                        stream>>>(mid_moe, mid_q8, unsigned(G::n_ff_exp));
                }
                constexpr unsigned dgx =
                    (q4_kind_uses_q8<DKind>() && (G::n_ff_exp >> 5) == 16u)
                        ? unsigned(G::n_embd >> 3)
                        : unsigned(G::n_embd >> 2);
                q4_moe_down_reduce_indirect_kernel<DKind>
                    <<<dim3(dgx, rows), 128, 0, stream>>>(
                        lg.d_down_ptrs,
                        lg.down_row_bytes,
                        top_idx,
                        top_w,
                        mid_q8,
                        mid_moe,
                        block_out
                    );
            });
            ran_moe = true;
        } else if (rows <= 4u && lg.hot_cache_slots > 0u && !capturing_graph) {
            // Spilled layer with GPU hot cache: touch hits first so no expert
            // needed by this batch can be evicted while loading misses.
            auto* h_idx = static_cast<unsigned*>(h_pinned_meta_);
            const unsigned slots = rows * unsigned(G::n_experts_used);
            checked(cudaMemcpyAsync(
                h_idx, top_idx, slots * sizeof(unsigned), cudaMemcpyDeviceToHost, stream
            ));
            checked(cudaStreamSynchronize(stream));
            std::array<std::uint8_t, G::n_experts> seen{};
            std::array<unsigned, 4u * G::n_experts_used> unique_e{};
            unsigned n_unique = 0u;
            for (unsigned s = 0; s < slots; ++s) {
                const unsigned eid = h_idx[s];
                if (!seen[eid]) {
                    seen[eid] = 1u;
                    unique_e[n_unique++] = eid;
                }
            }
            if (n_unique <= lg.hot_cache_slots) {
                // Bump LRU timestamps for all currently resident batch experts first.
                for (unsigned i = 0; i < n_unique; ++i) {
                    const int slot = lg.expert_to_slot[unique_e[i]];
                    if (slot >= 0)
                        lg.slot_last_use[slot] = ++lg.cache_clock;
                }
                bool dirty = false;
                for (unsigned i = 0; i < n_unique; ++i) {
                    const unsigned eid = unique_e[i];
                    if (lg.expert_to_slot[eid] < 0) {
                        dirty = true;
                        ensure_hot_expert(lg, il, eid, stream, cancel);
                    }
                }
                if (dirty)
                    upload_expert_ptrs(lg, stream);
                with_q4_kind(lg.gate_kind, [&](auto GK) {
                    with_q4_kind(lg.up_kind, [&](auto UK) {
                        q4_moe_gate_up_silu_indirect_kernel<
                            decltype(GK)::value,
                            decltype(UK)::value>
                            <<<dim3(G::n_ff_exp >> 2, slots), 128, 0, stream>>>(
                                lg.d_gate_ptrs,
                                lg.d_up_ptrs,
                                lg.gate_row_bytes,
                                lg.up_row_bytes,
                                top_idx,
                                x_q8,
                                cur,
                                mid_moe,
                                lg.merged_gate_up_exps,
                                nullptr
                            );
                    });
                });
                with_q4_kind(lg.down_kind, [&](auto DK) {
                    constexpr int DKind = decltype(DK)::value;
                    if constexpr (q4_kind_uses_q8<DKind>()) {
                        q4_quantize_q8_kernel<<<
                            dim3(G::n_ff_exp >> 5, slots),
                            32,
                            0,
                            stream>>>(mid_moe, mid_q8, unsigned(G::n_ff_exp));
                    }
                    constexpr unsigned dgx =
                        (q4_kind_uses_q8<DKind>() && (G::n_ff_exp >> 5) == 16u)
                            ? unsigned(G::n_embd >> 3)
                            : unsigned(G::n_embd >> 2);
                    q4_moe_down_reduce_indirect_kernel<DKind>
                        <<<dim3(dgx, rows), 128, 0, stream>>>(
                            lg.d_down_ptrs,
                            lg.down_row_bytes,
                            top_idx,
                            top_w,
                            mid_q8,
                            mid_moe,
                            block_out
                        );
                });
                ran_moe = true;
            } else {
                // Batch needs more unique experts than hot-cache slots: run 1 row at
                // a time through the exact same GPU hot-cache path so arithmetic
                // matches single-token decode bit-for-bit!
                for (unsigned r = 0; r < rows; ++r) {
                    const unsigned r_off = r * unsigned(G::n_experts_used);
                    for (unsigned k = 0; k < G::n_experts_used; ++k) {
                        const int slot = lg.expert_to_slot[h_idx[r_off + k]];
                        if (slot >= 0)
                            lg.slot_last_use[slot] = ++lg.cache_clock;
                    }
                    bool dirty = false;
                    for (unsigned k = 0; k < G::n_experts_used; ++k) {
                        const unsigned eid = h_idx[r_off + k];
                        if (lg.expert_to_slot[eid] < 0) {
                            dirty = true;
                            ensure_hot_expert(lg, il, eid, stream, cancel);
                        }
                    }
                    if (dirty)
                        upload_expert_ptrs(lg, stream);
                    const Q4Q8Block* xq_r = x_q8 + std::size_t(r) * (G::n_embd >> 5);
                    const float* xf_r = cur + std::size_t(r) * G::n_embd;
                    const unsigned* tidx_r = top_idx + r_off;
                    const float* tw_r = top_w + r_off;
                    with_q4_kind(lg.gate_kind, [&](auto GK) {
                        with_q4_kind(lg.up_kind, [&](auto UK) {
                            q4_moe_gate_up_silu_indirect_kernel<
                                decltype(GK)::value,
                                decltype(UK)::value>
                                <<<dim3(G::n_ff_exp >> 2, unsigned(G::n_experts_used)),
                                   128,
                                   0,
                                   stream>>>(
                                    lg.d_gate_ptrs,
                                    lg.d_up_ptrs,
                                    lg.gate_row_bytes,
                                    lg.up_row_bytes,
                                    tidx_r,
                                    xq_r,
                                    xf_r,
                                    mid_moe,
                                    lg.merged_gate_up_exps,
                                    nullptr
                                );
                        });
                    });
                    with_q4_kind(lg.down_kind, [&](auto DK) {
                        constexpr int DKind = decltype(DK)::value;
                        if constexpr (q4_kind_uses_q8<DKind>()) {
                            q4_quantize_q8_kernel<<<
                                dim3(G::n_ff_exp >> 5, unsigned(G::n_experts_used)),
                                32,
                                0,
                                stream>>>(mid_moe, mid_q8, unsigned(G::n_ff_exp));
                        }
                        constexpr unsigned dgx =
                            (q4_kind_uses_q8<DKind>() && (G::n_ff_exp >> 5) == 16u)
                                ? unsigned(G::n_embd >> 3)
                                : unsigned(G::n_embd >> 2);
                        q4_moe_down_reduce_indirect_kernel<DKind>
                            <<<dim3(dgx, 1u), 128, 0, stream>>>(
                                lg.d_down_ptrs,
                                lg.down_row_bytes,
                                tidx_r,
                                tw_r,
                                mid_q8,
                                mid_moe,
                                block_out + std::size_t(r) * G::n_embd
                            );
                    });
                    // Wait for this row's GPU kernels before next row can evict slots.
                    if (r + 1u < rows)
                        checked(cudaStreamSynchronize(stream));
                }
                ran_moe = true;
            }
        }
        if (!ran_moe && rows <= 4u && desc_.host_moe_decode && !capturing_graph) {
            // Pure-spilled layer during small-batch decode: execute directly on
            // pinned host RAM via ggml-cpu CpuMatvec (avoids PCIe weight transfers!).
            auto* h_idx = static_cast<unsigned*>(h_pinned_meta_);
            auto* h_w = reinterpret_cast<float*>(h_idx + rows * G::n_experts_used);
            auto* h_x = h_w + rows * G::n_experts_used;
            auto* h_out = h_x + rows * G::n_embd;
            checked(cudaMemcpyAsync(
                h_idx,
                top_idx,
                rows * G::n_experts_used * sizeof(unsigned),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaMemcpyAsync(
                h_w,
                top_w,
                rows * G::n_experts_used * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaMemcpyAsync(
                h_x,
                cur,
                rows * G::n_embd * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            bool host_ok = true;
            for (unsigned r = 0; r < rows; ++r) {
                std::span<float> dst_r(h_out + std::size_t(r) * G::n_embd, G::n_embd);
                if (!desc_.host_moe_decode(
                        il,
                        std::span<const unsigned>(
                            h_idx + r * G::n_experts_used, G::n_experts_used
                        ),
                        std::span<const float>(
                            h_w + r * G::n_experts_used, G::n_experts_used
                        ),
                        std::span<const float>(h_x + r * G::n_embd, G::n_embd),
                        dst_r,
                        cancel
                    )) {
                    host_ok = false;
                    break;
                }
            }
            if (host_ok) {
                checked(cudaMemcpyAsync(
                    block_out,
                    h_out,
                    rows * G::n_embd * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream
                ));
                ran_moe = true;
            }
        }
        if (!ran_moe) {
            // Prefill (`rows >= 5`) or fallback: CSR-grouped GPU expert dispatch
            // with Tensor Core GEMM (cnt >= 16) and double-buffered pinned H2D DMA.
            run_moe_csr_gpu(
                arena,
                stream,
                sc,
                lg,
                il,
                cur,
                top_idx,
                top_w,
                x_gath,
                mid_moe,
                sh_up,
                out_tmp,
                tok_ids_dev,
                tok_w_dev,
                stage_dev0,
                stage_dev1,
                block_out,
                rows,
                cancel
            );
        }

        // 3. Finish shared expert down projection and fuse sigmoid gate into block_out.
        launch_project(
            arena, stream, sc, lg.ffn_down_shexp, sh_gate, false, false, sh_out, rows
        );
        q4_shexp_gate_add_kernel<<<rows, 256, 0, stream>>>(
            cur, lg.ffn_gate_inp_shexp, sh_out, block_out
        );
    }

    // CSR-grouped MoE prefill on GPU with double-buffered pinned H2D DMA for spilled
    // experts (`copy_stream` overlapped with `compute_stream`).
    void run_moe_csr_gpu(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        Q4LayerGpu& lg,
        std::size_t il,
        const float* cur,
        const unsigned* top_idx,
        const float* top_w,
        float* x_gath,
        float* exp_gate,
        float* exp_up,
        float* out_tmp,
        unsigned* tok_ids_dev,
        float* tok_w_dev,
        unsigned char* stage_dev0,
        unsigned char* stage_dev1,
        float* block_out,
        unsigned rows,
        const std::atomic_bool& cancel
    ) {
        const std::size_t n_pairs = std::size_t(rows) * G::n_experts_used;
        auto* h_idx = static_cast<unsigned*>(h_pinned_meta_);
        auto* h_w = reinterpret_cast<float*>(h_idx + n_pairs);
        auto* h_pack_ids = reinterpret_cast<unsigned*>(h_w + n_pairs);
        auto* h_pack_w = reinterpret_cast<float*>(h_pack_ids + n_pairs);
        checked(cudaMemcpyAsync(
            h_idx, top_idx, n_pairs * sizeof(unsigned), cudaMemcpyDeviceToHost, stream
        ));
        checked(cudaMemcpyAsync(
            h_w, top_w, n_pairs * sizeof(float), cudaMemcpyDeviceToHost, stream
        ));
        checked(
            cudaMemsetAsync(block_out, 0, rows * G::n_embd * sizeof(float), stream)
        );
        checked(cudaStreamSynchronize(stream));

        std::array<unsigned, G::n_experts> counts{};
        std::array<unsigned, G::n_experts> offsets{};
        std::array<unsigned, G::n_experts> active_buf{};
        unsigned n_active = 0u;
        for (unsigned i = 0; i < n_pairs; ++i) {
            const unsigned e = h_idx[i];
            if (counts[e] == 0u)
                active_buf[n_active++] = e;
            ++counts[e];
        }
        unsigned cursor = 0u;
        for (unsigned ai = 0; ai < n_active; ++ai) {
            const unsigned e = active_buf[ai];
            offsets[e] = cursor;
            cursor += counts[e];
            if (!lg.all_experts_resident && lg.hot_cache_slots > 0u)
                lg.expert_score[e] += std::min<std::uint64_t>(counts[e], 4ULL);
        }
        std::array<unsigned, G::n_experts> write_pos = offsets;
        for (unsigned t = 0; t < rows; ++t) {
            for (unsigned k = 0; k < G::n_experts_used; ++k) {
                const unsigned e = h_idx[t * G::n_experts_used + k];
                const unsigned pos = write_pos[e]++;
                h_pack_ids[pos] = t;
                h_pack_w[pos] = h_w[t * G::n_experts_used + k];
            }
        }
        // Single pinned H2D upload of ALL token IDs and routing weights for this layer!
        checked(cudaMemcpyAsync(
            tok_ids_dev,
            h_pack_ids,
            n_pairs * sizeof(unsigned),
            cudaMemcpyHostToDevice,
            stream
        ));
        checked(cudaMemcpyAsync(
            tok_w_dev, h_pack_w, n_pairs * sizeof(float), cudaMemcpyHostToDevice, stream
        ));

        auto in_vram = [&](unsigned e) -> bool {
            return lg.all_experts_resident || (lg.expert_to_slot[e] >= 0);
        };

        // Collect spilled experts in deterministic `active_buf` order so
        // `eval_expert` always executes in exact `active_buf` order (making
        // FP32 accumulation in `block_out` bit-identical regardless of which
        // experts are currently in the GPU hot cache) while overlapping
        // `copy_stream` DMA with both resident and spilled compute.
        std::array<unsigned, G::n_experts> spilled_buf{};
        unsigned n_spilled = 0u;
        for (unsigned ai = 0; ai < n_active; ++ai) {
            const unsigned e = active_buf[ai];
            if (!in_vram(e))
                spilled_buf[n_spilled++] = e;
        }

        auto eval_expert = [&](unsigned e,
                               const unsigned char* g_ptr,
                               const unsigned char* u_ptr,
                               const unsigned char* d_ptr) {
            const unsigned cnt = counts[e];
            const unsigned* tids_e = tok_ids_dev + offsets[e];
            const float* tw_e = tok_w_dev + offsets[e];
            q4_gather_rows_kernel<<<
                unsigned((cnt * G::n_embd + 255u) >> 8),
                256,
                0,
                stream>>>(cur, tids_e, x_gath, cnt, unsigned(G::n_embd));

            Q4MatrixRef gm{
                g_ptr,
                lg.gate_row_bytes,
                unsigned(G::n_embd),
                unsigned(G::n_ff_exp),
                lg.gate_kind
            };
            Q4MatrixRef um{
                lg.merged_gate_up_exps ? (g_ptr + G::n_ff_exp * lg.gate_row_bytes)
                                       : u_ptr,
                lg.merged_gate_up_exps ? lg.gate_row_bytes : lg.up_row_bytes,
                unsigned(G::n_embd),
                unsigned(G::n_ff_exp),
                lg.up_kind
            };
            Q4MatrixRef dm{
                d_ptr,
                lg.down_row_bytes,
                unsigned(G::n_ff_exp),
                unsigned(G::n_embd),
                lg.down_kind
            };
            const bool q8_um = (cnt < 8u) && (lg.gate_kind == lg.up_kind);
            const bool fp16_um = (cnt >= 8u);
            launch_project(arena, stream, sc, gm, x_gath, false, false, exp_gate, cnt);
            launch_project(arena, stream, sc, um, x_gath, q8_um, fp16_um, exp_up, cnt);
            q4_silu_mul_kernel<<<
                unsigned((cnt * G::n_ff_exp + 255u) >> 8),
                256,
                0,
                stream>>>(exp_gate, exp_up, exp_gate, cnt * G::n_ff_exp);
            launch_project(arena, stream, sc, dm, exp_gate, false, false, out_tmp, cnt);
            q4_scatter_add_rows_kernel<<<
                unsigned((cnt * G::n_embd + 255u) >> 8),
                256,
                0,
                stream>>>(out_tmp, tids_e, tw_e, block_out, cnt, unsigned(G::n_embd));
        };

        if (n_spilled == 0u) {
            for (unsigned ai = 0; ai < n_active; ++ai) {
                const unsigned e = active_buf[ai];
                eval_expert(e, lg.gate_ptrs[e], lg.up_ptrs[e], lg.down_ptrs[e]);
            }
        } else {
            cudaStream_t copy_stream = arena.ensure_inkling_copy_stream();
            const std::size_t triple =
                lg.gate_expert_bytes + lg.up_expert_bytes + lg.down_expert_bytes;
            unsigned char* d_stages[2] = {stage_dev0, stage_dev1};
            auto* h_stages0 = static_cast<std::byte*>(h_pinned_stage_);
            std::byte* h_stages[2] = {h_stages0, h_stages0 + triple};
            const bool direct_pinned = (lg.h_mapped_experts != nullptr);
            const auto* h_mapped_base =
                static_cast<const std::byte*>(lg.h_mapped_experts);

            auto stage_to_gpu = [&](unsigned e, int buf_idx) {
                if (direct_pinned) {
                    checked(cudaMemcpyAsync(
                        d_stages[buf_idx],
                        h_mapped_base + std::size_t(e) * triple,
                        triple,
                        cudaMemcpyHostToDevice,
                        copy_stream
                    ));
                } else {
                    auto* hb = h_stages[buf_idx];
                    desc_.host_read_expert(
                        il, e, 0, std::span(hb, lg.gate_expert_bytes), cancel
                    );
                    if (!lg.merged_gate_up_exps) {
                        desc_.host_read_expert(
                            il,
                            e,
                            1,
                            std::span(hb + lg.gate_expert_bytes, lg.up_expert_bytes),
                            cancel
                        );
                    }
                    desc_.host_read_expert(
                        il,
                        e,
                        2,
                        std::span(
                            hb + lg.gate_expert_bytes + lg.up_expert_bytes,
                            lg.down_expert_bytes
                        ),
                        cancel
                    );
                    checked(cudaMemcpyAsync(
                        d_stages[buf_idx],
                        hb,
                        triple,
                        cudaMemcpyHostToDevice,
                        copy_stream
                    ));
                }
                checked(cudaEventRecord(arena.inkling_h2d_ev[buf_idx], copy_stream));
            };

            // Kick off the first spilled expert DMA immediately so it overlaps
            // with any leading resident experts too.
            stage_to_gpu(spilled_buf[0], 0);
            unsigned si = 0u;
            for (unsigned ai = 0; ai < n_active; ++ai) {
                const unsigned e = active_buf[ai];
                if (in_vram(e)) {
                    eval_expert(e, lg.gate_ptrs[e], lg.up_ptrs[e], lg.down_ptrs[e]);
                    continue;
                }
                const int cur_b = int(si & 1u);
                const int nxt_b = cur_b ^ 1;
                if (si + 1u < n_spilled) {
                    if (si >= 1u) {
                        if (!direct_pinned) {
                            // Only wait on HOST when CPU is reusing h_stages[nxt_b].
                            checked(cudaEventSynchronize(arena.inkling_h2d_ev[nxt_b]));
                        }
                        checked(cudaStreamWaitEvent(
                            copy_stream, arena.inkling_compute_ev[nxt_b], 0
                        ));
                    }
                    stage_to_gpu(spilled_buf[si + 1u], nxt_b);
                }
                checked(cudaStreamWaitEvent(stream, arena.inkling_h2d_ev[cur_b], 0));
                const unsigned char* base = d_stages[cur_b];
                eval_expert(
                    e,
                    base,
                    lg.merged_gate_up_exps ? nullptr : (base + lg.gate_expert_bytes),
                    base + lg.gate_expert_bytes + lg.up_expert_bytes
                );
                checked(cudaEventRecord(arena.inkling_compute_ev[cur_b], stream));
                ++si;
            }
            checked(cudaStreamWaitEvent(
                stream, arena.inkling_h2d_ev[(n_spilled - 1u) & 1u], 0
            ));
            if (!direct_pinned)
                checked(cudaStreamSynchronize(stream));
        }
    }

    // Runs all 40 main layers on GPU, leaving `res_hc [rows, 8192]` ready for the
    // final output_hc head AND optional `h_nextn` copy.
    void launch_main_trunk(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        float* delta_base,
        float* delta_snaps,
        unsigned snap_slots,
        bool decision_overlay,
        const Q4StepParams* step_params_dev,
        unsigned first_pos,
        unsigned rows,
        bool capturing_graph,
        const std::atomic_bool& cancel,
        const kadan::Qwen4MropePos* mrope_pos_dev = nullptr,
        unsigned rope_delta = 0u
    ) {
        auto* emb_in = arena.at<float>(sc.emb_in);
        auto* res_hc = arena.at<float>(sc.res_hc);
        auto* ple_emb = arena.at<float>(sc.ple_emb);
        auto* cur = arena.at<float>(sc.cur);
        auto* block_out = arena.at<float>(sc.block_out);
        auto* inject = arena.at<float>(sc.hc_inject);

        q4_init_hc_kernel<<<unsigned((rows * G::hc_dim + 255u) >> 8), 256, 0, stream>>>(
            emb_in, res_hc, rows
        );

        const std::size_t one_delta_floats = delta_state_floats();

        for (std::size_t il = 0; il < G::n_main_layers; ++il) {
            auto& lg = layers_[il];

            // 1. blk.1 Engram / PLE injection.
            if (lg.has_ple && desc_.has_ple_table) {
                std::size_t off = sc.work;
                auto w_alloc = [&](std::size_t bytes) -> std::size_t {
                    off = align256(off);
                    const std::size_t r = off;
                    off += bytes;
                    return r;
                };
                auto* ple_k =
                    arena.at<float>(w_alloc(rows * G::hc_dim * sizeof(float)));
                auto* ple_v =
                    arena.at<float>(w_alloc(rows * G::n_embd * sizeof(float)));
                auto* ple_kn =
                    arena.at<float>(w_alloc(rows * G::hc_dim * sizeof(float)));
                auto* ple_qn =
                    arena.at<float>(w_alloc(rows * G::hc_dim * sizeof(float)));
                launch_project(
                    arena, stream, sc, lg.ple_key, ple_emb, false, false, ple_k, rows
                );
                launch_project(
                    arena, stream, sc, lg.ple_value, ple_emb, false, false, ple_v, rows
                );
                q4_hc_grouped_rms_norm_kernel<<<dim3(4u, rows), 256, 0, stream>>>(
                    ple_k, lg.ple_norm_key, ple_kn
                );
                q4_hc_grouped_rms_norm_kernel<<<dim3(4u, rows), 256, 0, stream>>>(
                    res_hc, lg.ple_norm_query, ple_qn
                );
                // Reuse ple_k as gated value (ple_g), then reuse ple_kn as normed
                // conv_in.
                q4_ple_gate_kernel<<<dim3(4u, rows), 256, 0, stream>>>(
                    ple_kn, ple_qn, ple_v, ple_k
                );
                q4_hc_grouped_rms_norm_kernel<<<dim3(4u, rows), 256, 0, stream>>>(
                    ple_k, lg.ple_norm_conv, ple_kn
                );
                float* snap_ple = (delta_snaps && snap_slots > 0u)
                                      ? ple_conv_ptr(delta_snaps)
                                      : nullptr;
                q4_ple_dilated_conv_add_kernel<<<
                    unsigned((G::hc_dim + 255u) >> 8),
                    256,
                    0,
                    stream>>>(
                    ple_conv_ptr(delta_base),
                    ple_kn,
                    ple_k,
                    lg.ple_conv1d,
                    res_hc,
                    rows,
                    snap_ple,
                    snap_ple ? snap_slots : 0u,
                    one_delta_floats
                );
            }

            // 2. Attention / DeltaNet pre-mix.
            launch_hc_mix(
                arena,
                stream,
                sc,
                res_hc,
                lg.hc_attn_norm,
                lg.merged_hc_attn,
                lg.hc_attn_down_inject,
                lg.hc_attn_down,
                lg.hc_attn_inject,
                lg.hc_attn_up,
                true,
                cur,
                inject,
                rows
            );

            // 3. Token mixer (30 DeltaNet or 10 QSA).
            if (lg.recurrent) {
                const std::size_t rslot = G::recurrent_slot(il);
                std::size_t off = sc.work;
                auto w_alloc = [&](std::size_t bytes) -> std::size_t {
                    off = align256(off);
                    const std::size_t r = off;
                    off += bytes;
                    return r;
                };
                auto* qkvz = arena.at<float>(w_alloc(
                    rows * (G::ssm_conv_channels + G::ssm_value_dim) * sizeof(float)
                ));
                auto* conv_out = arena.at<float>(
                    w_alloc(rows * G::ssm_conv_channels * sizeof(float))
                );
                auto* ba = arena.at<float>(
                    w_alloc(rows * 2u * G::ssm_v_heads * sizeof(float))
                );
                auto* dn_out =
                    arena.at<float>(w_alloc(rows * G::ssm_value_dim * sizeof(float)));

                auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
                auto* x_fp16 = arena.at<__half>(sc.x_fp16);
                const bool prep_q8 = rows < 8u;
                if (prep_q8) {
                    q4_quantize_q8_kernel<<<
                        dim3(G::n_embd >> 5, rows),
                        32,
                        0,
                        stream>>>(cur, x_q8, unsigned(G::n_embd));
                } else {
                    const std::size_t n = std::size_t(rows) * G::n_embd;
                    q4_f32_to_fp16_kernel<<<
                        unsigned((n + 255u) >> 8),
                        256,
                        0,
                        stream>>>(cur, x_fp16, n);
                }

                unsigned qkv_stride = 0u, z_stride = 0u, z_offset = 0u;
                const float* z_ptr = nullptr;
                if (lg.merged_qkv_gate) {
                    launch_project(
                        arena,
                        stream,
                        sc,
                        lg.attn_qkv_gate,
                        cur,
                        prep_q8,
                        !prep_q8,
                        qkvz,
                        rows
                    );
                    qkv_stride = unsigned(G::ssm_conv_channels + G::ssm_value_dim);
                    z_ptr = qkvz;
                    z_stride = qkv_stride;
                    z_offset = unsigned(G::ssm_conv_channels);
                } else {
                    float* z_buf = qkvz + rows * G::ssm_conv_channels;
                    launch_project(
                        arena,
                        stream,
                        sc,
                        lg.attn_qkv,
                        cur,
                        prep_q8,
                        !prep_q8,
                        qkvz,
                        rows
                    );
                    launch_project(
                        arena,
                        stream,
                        sc,
                        lg.attn_gate,
                        cur,
                        prep_q8,
                        !prep_q8,
                        z_buf,
                        rows
                    );
                    qkv_stride = unsigned(G::ssm_conv_channels);
                    z_ptr = z_buf;
                    z_stride = unsigned(G::ssm_value_dim);
                    z_offset = 0u;
                }

                unsigned ba_stride = 0u, alpha_stride = 0u;
                const float* alpha_ptr = nullptr;
                if (lg.merged_beta_alpha) {
                    launch_project(
                        arena,
                        stream,
                        sc,
                        lg.ssm_beta_alpha,
                        cur,
                        prep_q8,
                        !prep_q8,
                        ba,
                        rows
                    );
                    ba_stride = unsigned(2u * G::ssm_v_heads);
                    alpha_ptr = ba + G::ssm_v_heads;
                    alpha_stride = ba_stride;
                } else {
                    float* a_buf = ba + rows * G::ssm_v_heads;
                    launch_project(
                        arena, stream, sc, lg.ssm_beta, cur, prep_q8, !prep_q8, ba, rows
                    );
                    launch_project(
                        arena,
                        stream,
                        sc,
                        lg.ssm_alpha,
                        cur,
                        prep_q8,
                        !prep_q8,
                        a_buf,
                        rows
                    );
                    ba_stride = unsigned(G::ssm_v_heads);
                    alpha_ptr = a_buf;
                    alpha_stride = unsigned(G::ssm_v_heads);
                }

                float* c_snap = (delta_snaps && snap_slots > 0u)
                                    ? delta_conv_ptr(delta_snaps, rslot)
                                    : nullptr;
                float* s_snap = (delta_snaps && snap_slots > 0u)
                                    ? delta_ssm_ptr(delta_snaps, rslot)
                                    : nullptr;
                const unsigned eff_snaps =
                    (delta_snaps && snap_slots > 0u) ? snap_slots : 0u;
                q4_deltanet_conv_silu_kernel<<<
                    unsigned((G::ssm_conv_channels + 63u) >> 6),
                    64,
                    0,
                    stream>>>(
                    delta_conv_ptr(delta_base, rslot),
                    qkvz,
                    qkv_stride,
                    lg.ssm_conv1d,
                    conv_out,
                    rows,
                    c_snap,
                    eff_snaps,
                    one_delta_floats
                );
                q4_deltanet_l2_norm_kernel<<<dim3(32u, rows), 128, 0, stream>>>(
                    conv_out
                );
                q4_deltanet_recurrent_kernel<<<dim3(32u, 8u), 128, 0, stream>>>(
                    delta_ssm_ptr(delta_base, rslot),
                    conv_out,
                    ba,
                    alpha_ptr,
                    ba_stride,
                    alpha_stride,
                    lg.ssm_dt,
                    lg.ssm_a,
                    dn_out,
                    rows,
                    s_snap,
                    eff_snaps,
                    one_delta_floats
                );

                q4_deltanet_norm_sigmoid_gate_kernel<<<
                    dim3(32u, rows),
                    128,
                    0,
                    stream>>>(dn_out, lg.ssm_norm, z_ptr, z_stride, z_offset);
                launch_project(
                    arena, stream, sc, lg.ssm_out, dn_out, false, false, block_out, rows
                );
            } else {
                launch_qsa_block(
                    arena,
                    stream,
                    sc,
                    lg,
                    G::qsa_slot(il),
                    decision_overlay,
                    cur,
                    block_out,
                    step_params_dev,
                    first_pos,
                    rows,
                    mrope_pos_dev,
                    rope_delta
                );
            }

            // 4. Residual combine after token mixer.
            q4_hc_combine_kernel<<<
                unsigned((rows * G::hc_dim + 255u) >> 8),
                256,
                0,
                stream>>>(res_hc, block_out, inject, rows);

            // 5. FFN / MoE pre-mix + MoE + shared expert + residual combine.
            launch_hc_mix(
                arena,
                stream,
                sc,
                res_hc,
                lg.hc_ffn_norm,
                lg.merged_hc_ffn,
                lg.hc_ffn_down_inject,
                lg.hc_ffn_down,
                lg.hc_ffn_inject,
                lg.hc_ffn_up,
                true,
                cur,
                inject,
                rows
            );
            launch_moe_block(
                arena, stream, sc, lg, il, cur, block_out, rows, capturing_graph, cancel
            );
            q4_hc_combine_kernel<<<
                unsigned((rows * G::hc_dim + 255u) >> 8),
                256,
                0,
                stream>>>(res_hc, block_out, inject, rows);
        }
    }

    // Runs `blk.40` MTP forward on `rows` tokens with paired `h_in [rows, 8192]`
    // starting at `first_pos`:
    //   - Writes post-blk.40 `res_hc` to `h_out [rows, 8192]` (if non-null)
    //   - Computes final MTP logits / argmax from the last row if requested.
    void launch_mtp_block(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        const float* emb_dev,
        const float* h_in_dev,
        float* h_out_dev,
        const Q4StepParams* step_params_dev,
        unsigned first_pos,
        unsigned rows,
        bool compute_head,
        float* out_head_cur,
        bool capturing_graph,
        const std::atomic_bool& cancel,
        const kadan::Qwen4MropePos* mrope_pos_dev = nullptr,
        unsigned rope_delta = 0u
    ) {
        auto* res_hc = arena.at<float>(sc.res_hc);
        auto* cur = arena.at<float>(sc.cur);
        auto* block_out = arena.at<float>(sc.block_out);
        auto* inject = arena.at<float>(sc.hc_inject);
        auto* eh_buf = arena.at<float>(sc.work);

        // 1. eh_concat [rows * 4, 4096] -> eh_proj -> res_hc [rows * 4, 2048]
        q4_mtp_eh_concat_kernel<<<dim3(4u, rows), 256, 0, stream>>>(
            emb_dev, h_in_dev, mtp_.enorm, mtp_.hnorm, eh_buf
        );
        launch_project(
            arena, stream, sc, mtp_.eh_proj, eh_buf, false, false, res_hc, rows * 4u
        );

        // 2. blk.40 QSA + MoE + shared expert.
        launch_hc_mix(
            arena,
            stream,
            sc,
            res_hc,
            mtp_.layer.hc_attn_norm,
            mtp_.layer.merged_hc_attn,
            mtp_.layer.hc_attn_down_inject,
            mtp_.layer.hc_attn_down,
            mtp_.layer.hc_attn_inject,
            mtp_.layer.hc_attn_up,
            true,
            cur,
            inject,
            rows
        );
        launch_qsa_block(
            arena,
            stream,
            sc,
            mtp_.layer,
            G::n_qsa_layers,
            false,
            cur,
            block_out,
            step_params_dev,
            first_pos,
            rows,
            mrope_pos_dev,
            rope_delta
        );
        q4_hc_combine_kernel<<<
            unsigned((rows * G::hc_dim + 255u) >> 8),
            256,
            0,
            stream>>>(res_hc, block_out, inject, rows);

        launch_hc_mix(
            arena,
            stream,
            sc,
            res_hc,
            mtp_.layer.hc_ffn_norm,
            mtp_.layer.merged_hc_ffn,
            mtp_.layer.hc_ffn_down_inject,
            mtp_.layer.hc_ffn_down,
            mtp_.layer.hc_ffn_inject,
            mtp_.layer.hc_ffn_up,
            true,
            cur,
            inject,
            rows
        );
        launch_moe_block(
            arena,
            stream,
            sc,
            mtp_.layer,
            G::mtp_layer,
            cur,
            block_out,
            rows,
            capturing_graph,
            cancel
        );
        q4_hc_combine_kernel<<<
            unsigned((rows * G::hc_dim + 255u) >> 8),
            256,
            0,
            stream>>>(res_hc, block_out, inject, rows);

        if (h_out_dev) {
            checked(cudaMemcpyAsync(
                h_out_dev,
                res_hc,
                rows * G::hc_dim * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
        }

        if (compute_head && out_head_cur) {
            Q4MatrixRef dummy{};
            launch_hc_mix(
                arena,
                stream,
                sc,
                res_hc + std::size_t(rows - 1u) * G::hc_dim,
                mtp_.hc_head_norm,
                false,
                dummy,
                mtp_.hc_head_down,
                dummy,
                mtp_.hc_head_up,
                false,
                out_head_cur,
                nullptr,
                1u
            );
        }
    }

    void launch_project_output_logits(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        const float* cur,
        float* logits_dev
    ) {
        bool q8_ready = false;
        bool fp16_ready = false;
        for (std::size_t ci = 0; ci < output_chunk_ptrs_.size(); ++ci) {
            const std::size_t first = ci * kOutputChunkRows;
            const unsigned count =
                unsigned(std::min<std::size_t>(kOutputChunkRows, G::n_vocab - first));
            Q4MatrixRef chunk_ref{};
            chunk_ref.data = output_chunk_ptrs_[ci];
            chunk_ref.row_bytes = output_row_bytes_;
            chunk_ref.in = unsigned(G::n_embd);
            chunk_ref.out = count;
            chunk_ref.kind = output_kind_;
            launch_project(
                arena,
                stream,
                sc,
                chunk_ref,
                cur,
                q8_ready,
                fp16_ready,
                logits_dev + first,
                1u
            );
            q8_ready = true;
            fp16_ready = true;
        }
    }

    // Runs final output_hc_mix + LM head argmax/sample OR full logits.
    unsigned launch_final_head(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        const float* last_res_hc,
        const Q4StepParams* step_params_dev,
        std::span<float> out_logits,
        bool compute_argmax
    ) {
        auto* cur = arena.at<float>(sc.cur);
        Q4MatrixRef dummy{};
        launch_hc_mix(
            arena,
            stream,
            sc,
            last_res_hc,
            output_hc_norm_,
            false,
            dummy,
            output_hc_down_,
            dummy,
            output_hc_up_,
            false,
            cur,
            nullptr,
            1u
        );

        if (!out_logits.empty()) {
            auto* logits_dev = arena.at<float>(sc.work);
            launch_project_output_logits(arena, stream, sc, cur, logits_dev);
            checked(cudaMemcpyAsync(
                out_logits.data(),
                logits_dev,
                G::n_vocab * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            unsigned best = 0;
            if (compute_argmax) {
                best = unsigned(
                    std::max_element(out_logits.begin(), out_logits.end())
                    - out_logits.begin()
                );
            }
            return best;
        }

        if (!compute_argmax)
            return 0u;

        auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
        auto* bvals = arena.at<float>(sc.argmax_vals);
        auto* bids = arena.at<unsigned>(sc.argmax_ids);
        auto* nf = arena.at<unsigned>(sc.argmax_nf);
        auto* aout = arena.at<Q4ArgmaxOut>(sc.argmax_out);

        checked(cudaMemsetAsync(nf, 0, sizeof(unsigned), stream));
        with_q4_kind(output_kind_, [&](auto K) {
            constexpr int Kind = decltype(K)::value;
            if constexpr (q4_kind_uses_q8<Kind>()) {
                q4_quantize_q8_kernel<<<dim3(G::n_embd >> 5, 1u), 32, 0, stream>>>(
                    cur, x_q8, unsigned(G::n_embd)
                );
            }
            q4_lm_head_argmax_stage1_kernel<Kind><<<kMaxArgmaxBlocks, 128, 0, stream>>>(
                output_chunk_ptrs_dev_,
                output_row_bytes_,
                x_q8,
                cur,
                step_params_dev,
                unsigned(G::n_vocab),
                bvals,
                bids,
                nf
            );
        });
        q4_lm_head_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
            bvals, bids, nf, kMaxArgmaxBlocks, aout
        );
        return 0u;
    }

    // Batched multi-row final output_hc_mix + 1-pass LM head greedy argmax for
    // `rows <= kMaxBatchArgmaxRows` (e.g. `batch_m = 3` in MTP verify: reads the
    // ~500 MB LM head ONCE instead of 3x!). Writes `rows` results into `sc.argmax_out`.
    void launch_final_head_batch(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        const float* res_hc_rows,
        unsigned rows
    ) {
        auto* cur = arena.at<float>(sc.cur);
        Q4MatrixRef dummy{};
        launch_hc_mix(
            arena,
            stream,
            sc,
            res_hc_rows,
            output_hc_norm_,
            false,
            dummy,
            output_hc_down_,
            dummy,
            output_hc_up_,
            false,
            cur,
            nullptr,
            rows
        );

        auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
        auto* bvals = arena.at<float>(sc.argmax_vals);
        auto* bids = arena.at<unsigned>(sc.argmax_ids);
        auto* nf = arena.at<unsigned>(sc.argmax_nf);
        auto* aout = arena.at<Q4ArgmaxOut>(sc.argmax_out);

        checked(cudaMemsetAsync(nf, 0, sizeof(unsigned), stream));
        with_q4_kind(output_kind_, [&](auto K) {
            constexpr int Kind = decltype(K)::value;
            if constexpr (q4_kind_uses_q8<Kind>()) {
                q4_quantize_q8_kernel<<<dim3(G::n_embd >> 5, rows), 32, 0, stream>>>(
                    cur, x_q8, unsigned(G::n_embd)
                );
            }
            if (rows <= 3u) {
                q4_lm_head_argmax_batch_stage1_kernel<Kind, 3>
                    <<<kMaxArgmaxBlocks, 128, 0, stream>>>(
                        output_chunk_ptrs_dev_,
                        output_row_bytes_,
                        x_q8,
                        cur,
                        rows,
                        unsigned(G::n_vocab),
                        bvals,
                        bids,
                        nf
                    );
            } else if (rows == 4u) {
                q4_lm_head_argmax_batch_stage1_kernel<Kind, 4>
                    <<<kMaxArgmaxBlocks, 128, 0, stream>>>(
                        output_chunk_ptrs_dev_,
                        output_row_bytes_,
                        x_q8,
                        cur,
                        rows,
                        unsigned(G::n_vocab),
                        bvals,
                        bids,
                        nf
                    );
            } else {
                q4_lm_head_argmax_batch_stage1_kernel<Kind, kMaxBatchArgmaxRows>
                    <<<kMaxArgmaxBlocks, 128, 0, stream>>>(
                        output_chunk_ptrs_dev_,
                        output_row_bytes_,
                        x_q8,
                        cur,
                        rows,
                        unsigned(G::n_vocab),
                        bvals,
                        bids,
                        nf
                    );
            }
        });
        q4_lm_head_argmax_batch_stage2_kernel<<<rows, 256, 0, stream>>>(
            bvals, bids, nf, kMaxArgmaxBlocks, aout
        );
    }

    // Batched 1-pass LM head logits + exact 3-pass GPU radix Top-K (`K <= 64`)
    // directly on `cur` (`[rows, G::n_embd]`). 100% CUDA-Graph capturable.
    // When `sample_out != nullptr`, also performs exact double-precision softmax +
    // top_p + deterministic draw into `sample_out[0..rows-1]` (8 bytes/row D2H).
    void launch_lm_head_topk_batch(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        const float* cur,
        const Q4StepParams* step_params_dev,
        unsigned rows,
        Q4ArgmaxOut* sample_out
    ) {
        auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
        auto* logits_dev = arena.at<float>(sc.work);
        auto* nf = arena.at<unsigned>(sc.argmax_nf);
        auto* states = arena.at<Q4TopKState>(sc.topk_state);
        auto* topk_out = arena.at<Q4TopKRowOut>(sc.topk_out);

        checked(cudaMemsetAsync(nf, 0, sizeof(unsigned), stream));
        with_q4_kind(output_kind_, [&](auto K) {
            constexpr int Kind = decltype(K)::value;
            if constexpr (q4_kind_uses_q8<Kind>()) {
                q4_quantize_q8_kernel<<<dim3(G::n_embd >> 5, rows), 32, 0, stream>>>(
                    cur, x_q8, unsigned(G::n_embd)
                );
            }
            if (rows == 1u) {
                q4_lm_head_logits_batch_kernel<Kind, 1>
                    <<<kMaxArgmaxBlocks, 128, 0, stream>>>(
                        output_chunk_ptrs_dev_,
                        output_row_bytes_,
                        x_q8,
                        cur,
                        1u,
                        unsigned(G::n_vocab),
                        logits_dev,
                        nf
                    );
            } else if (rows <= 3u) {
                q4_lm_head_logits_batch_kernel<Kind, 3>
                    <<<kMaxArgmaxBlocks, 128, 0, stream>>>(
                        output_chunk_ptrs_dev_,
                        output_row_bytes_,
                        x_q8,
                        cur,
                        rows,
                        unsigned(G::n_vocab),
                        logits_dev,
                        nf
                    );
            } else if (rows == 4u) {
                q4_lm_head_logits_batch_kernel<Kind, 4>
                    <<<kMaxArgmaxBlocks, 128, 0, stream>>>(
                        output_chunk_ptrs_dev_,
                        output_row_bytes_,
                        x_q8,
                        cur,
                        rows,
                        unsigned(G::n_vocab),
                        logits_dev,
                        nf
                    );
            } else {
                q4_lm_head_logits_batch_kernel<Kind, kMaxBatchArgmaxRows>
                    <<<kMaxArgmaxBlocks, 128, 0, stream>>>(
                        output_chunk_ptrs_dev_,
                        output_row_bytes_,
                        x_q8,
                        cur,
                        rows,
                        unsigned(G::n_vocab),
                        logits_dev,
                        nf
                    );
            }
        });
        constexpr unsigned kTopKGridX = 64u;
        q4_topk_reset_kernel<<<rows, 256, 0, stream>>>(
            states, step_params_dev, unsigned(G::n_vocab)
        );
        q4_topk_hist_kernel<21u, 2047u, false>
            <<<dim3(kTopKGridX, rows), 256, 0, stream>>>(
                logits_dev, states, unsigned(G::n_vocab)
            );
        q4_topk_select_bin_kernel<21u, 2047u, true><<<rows, 256, 0, stream>>>(states);
        q4_topk_hist_kernel<10u, 2047u, true>
            <<<dim3(kTopKGridX, rows), 256, 0, stream>>>(
                logits_dev, states, unsigned(G::n_vocab)
            );
        q4_topk_select_bin_kernel<10u, 2047u, true><<<rows, 256, 0, stream>>>(states);
        q4_topk_hist_kernel<0u, 1023u, true>
            <<<dim3(kTopKGridX, rows), 256, 0, stream>>>(
                logits_dev, states, unsigned(G::n_vocab)
            );
        q4_topk_select_bin_kernel<0u, 1023u, false><<<rows, 256, 0, stream>>>(states);
        q4_topk_gather_kernel<<<dim3(kTopKGridX, rows), 256, 0, stream>>>(
            logits_dev, states, unsigned(G::n_vocab), topk_out
        );
        q4_topk_finalize_kernel<<<rows, 256, 0, stream>>>(
            logits_dev,
            states,
            step_params_dev,
            nf,
            unsigned(G::n_vocab),
            topk_out,
            sample_out
        );
    }

    // Batched multi-row final output_hc_mix + 1-pass LM head + exact GPU Top-K.
    void launch_final_head_topk(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchLayout& sc,
        const float* res_hc_rows,
        const Q4StepParams* step_params_dev,
        unsigned rows,
        Q4ArgmaxOut* sample_out
    ) {
        auto* cur = arena.at<float>(sc.cur);
        Q4MatrixRef dummy{};
        launch_hc_mix(
            arena,
            stream,
            sc,
            res_hc_rows,
            output_hc_norm_,
            false,
            dummy,
            output_hc_down_,
            dummy,
            output_hc_up_,
            false,
            cur,
            nullptr,
            rows
        );
        launch_lm_head_topk_batch(
            arena, stream, sc, cur, step_params_dev, rows, sample_out
        );
    }

    unsigned prefill_on_device(
        DeviceWorkspace& ws,
        std::span<const unsigned> /*tokens*/,
        std::span<const float> embeddings,
        std::span<const float> ple_emb,
        std::size_t position,
        std::span<float> out_logits,
        bool compute_argmax,
        std::span<const kadan::Qwen4MropePos> mrope_pos,
        std::uint32_t rope_delta,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        ws.activate();
        auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
        require(ensure_runtime_state(arena), "qwen4_gpu_state_oom");
        const std::size_t total_rows = embeddings.size() / G::n_embd;
        require(
            total_rows > 0 && position + total_rows <= desc_.context, "qwen4_gpu_pos"
        );
        if (!mrope_pos.empty())
            require(mrope_pos.size() == total_rows, "qwen4_gpu_mrope_size");

        if (ensure_qsa_mirrors(
                arena, position + total_rows, mtp_.present, false, position == 0
            )) {
            destroy_graphs(arena);
        }

        cudaStream_t stream = arena.ensure_inkling_stream();

        // Pick largest chunk <= kMaxChunkRows whose scratch fits in
        // arena.scratch_limit.
        std::size_t chunk_cap = std::min<std::size_t>(total_rows, kMaxChunkRows);
        while (chunk_cap > 1
               && make_scratch(chunk_cap, max_expert_triple_bytes_).total
                      > arena.scratch_limit) {
            chunk_cap >>= 1;
        }
        const auto sc = make_scratch(chunk_cap, max_expert_triple_bytes_);
        require(sc.total <= arena.scratch_limit, "qwen4_gpu_scratch_limit");
        ws.ensure(sc.total);

        unsigned winner = 0;
        for (std::size_t off = 0; off < total_rows; off += chunk_cap) {
            stop(cancel, failed);
            const unsigned rc = unsigned(std::min(chunk_cap, total_rows - off));
            const unsigned cur_pos = unsigned(position + off);
            const bool is_last = (off + rc == total_rows);

            checked(cudaMemcpyAsync(
                arena.at<float>(sc.emb_in),
                embeddings.data() + off * G::n_embd,
                rc * G::n_embd * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ));
            if (desc_.has_ple_table && !ple_emb.empty()) {
                checked(cudaMemcpyAsync(
                    arena.at<float>(sc.ple_emb),
                    ple_emb.data() + off * G::ple_emb_dim,
                    rc * G::ple_emb_dim * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream
                ));
            }
            const kadan::Qwen4MropePos* mrope_dev = nullptr;
            unsigned chunk_rope_delta = rope_delta;
            if (!mrope_pos.empty()) {
                auto* dst_mp = arena.at<kadan::Qwen4MropePos>(sc.mrope_pos);
                checked(cudaMemcpyAsync(
                    dst_mp,
                    mrope_pos.data() + off,
                    rc * sizeof(kadan::Qwen4MropePos),
                    cudaMemcpyHostToDevice,
                    stream
                ));
                mrope_dev = dst_mp;
                chunk_rope_delta =
                    cur_pos >= mrope_pos[off].t ? (cur_pos - mrope_pos[off].t) : 0u;
            }

            launch_main_trunk(
                arena,
                stream,
                sc,
                delta_live_dev_,
                nullptr,
                0u,
                false,
                nullptr,
                cur_pos,
                rc,
                false,
                cancel,
                mrope_dev,
                chunk_rope_delta
            );

            // Capture shifted h_nextn for blk.40 MTP catch-up entirely on GPU (zero
            // D2H/H2D round-trip!).
            if (mtp_.present) {
                auto* res_hc = arena.at<float>(sc.res_hc);
                // Place shifted h_in right after eh_buf inside sc.work:
                // launch_mtp_block reads h_in_shift in step 1 (writing eh_buf), then
                // never touches it again before launch_hc_mix reuses sc.work.
                auto* h_in_shift = arena.at<float>(
                    sc.work
                    + align256(rc * G::hc_mult * (2u * G::n_embd) * sizeof(float))
                );
                if (cur_pos == 0u) {
                    checked(cudaMemsetAsync(
                        h_in_shift, 0, G::hc_dim * sizeof(float), stream
                    ));
                } else {
                    checked(cudaMemcpyAsync(
                        h_in_shift,
                        pending_h_nextn_dev_,
                        G::hc_dim * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                }
                if (rc > 1u) {
                    checked(cudaMemcpyAsync(
                        h_in_shift + G::hc_dim,
                        res_hc,
                        (rc - 1u) * G::hc_dim * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                }
                // Update pending_h_nextn_dev_ = res_hc[rc - 1].
                checked(cudaMemcpyAsync(
                    pending_h_nextn_dev_,
                    res_hc + std::size_t(rc - 1u) * G::hc_dim,
                    G::hc_dim * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream
                ));
                launch_mtp_block(
                    arena,
                    stream,
                    sc,
                    arena.at<float>(sc.emb_in),
                    h_in_shift,
                    nullptr,
                    nullptr,
                    cur_pos,
                    rc,
                    false,
                    nullptr,
                    false,
                    cancel,
                    mrope_dev,
                    chunk_rope_delta
                );
                if (is_last && (!out_logits.empty() || compute_argmax)) {
                    winner = launch_final_head(
                        arena,
                        stream,
                        sc,
                        pending_h_nextn_dev_,
                        nullptr,
                        out_logits,
                        compute_argmax
                    );
                    if (out_logits.empty() && compute_argmax) {
                        Q4ArgmaxOut host_res{};
                        checked(cudaMemcpyAsync(
                            &host_res,
                            arena.at<Q4ArgmaxOut>(sc.argmax_out),
                            sizeof(host_res),
                            cudaMemcpyDeviceToHost,
                            stream
                        ));
                        checked(cudaStreamSynchronize(stream));
                        require(!host_res.nonfinite, "qwen4_gpu_nonfinite_logits");
                        winner = host_res.token;
                    }
                }
            } else if (is_last && (!out_logits.empty() || compute_argmax)) {
                auto* res_hc = arena.at<float>(sc.res_hc);
                winner = launch_final_head(
                    arena,
                    stream,
                    sc,
                    res_hc + std::size_t(rc - 1u) * G::hc_dim,
                    nullptr,
                    out_logits,
                    compute_argmax
                );
                if (out_logits.empty() && compute_argmax) {
                    Q4ArgmaxOut host_res{};
                    checked(cudaMemcpyAsync(
                        &host_res,
                        arena.at<Q4ArgmaxOut>(sc.argmax_out),
                        sizeof(host_res),
                        cudaMemcpyDeviceToHost,
                        stream
                    ));
                    checked(cudaStreamSynchronize(stream));
                    require(!host_res.nonfinite, "qwen4_gpu_nonfinite_logits");
                    winner = host_res.token;
                }
            }
        }
        // Cap prefill-accumulated expert scores so decode-active experts can quickly
        // promote into VRAM hot slots without being blocked by large long-prompt
        // counts.
        for (std::size_t il = 0; il < G::n_main_layers; ++il) {
            auto& lg = layers_[il];
            if (lg.all_experts_resident || lg.hot_cache_slots == 0u)
                continue;
            for (std::size_t e = 0; e < G::n_experts; ++e)
                lg.expert_score[e] = std::min<std::uint64_t>(lg.expert_score[e], 12ULL);
        }
        post_prefill_warmup_ = 4u;
        promote_hot_experts(arena, stream, false);
        hot_cache_warm_ = false;
        decode_steps_since_promote_ = 0u;
        mtp_rounds_since_promote_ = 0u;
        set_qsa_mirrors_valid(arena, position + total_rows, mtp_.present, false);
        checked(cudaStreamSynchronize(stream));
        return winner;
    }

    unsigned step_single_on_device(
        DeviceWorkspace& ws,
        unsigned /*token*/,
        std::span<const float> embedding,
        std::span<const float> ple_emb,
        std::size_t position,
        std::uint32_t rope_delta,
        unsigned sample_mode,
        float inv_temp,
        std::uint64_t rng_seed,
        std::span<float> out_logits,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed,
        float top_p = 1.0f,
        unsigned top_k = 0u
    ) {
        ws.activate();
        auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
        stop(cancel, failed);
        require(ensure_runtime_state(arena), "qwen4_gpu_state_oom");
        require(position + 1 <= desc_.context, "qwen4_gpu_pos");

        if (ensure_qsa_mirrors(arena, position + 1, mtp_.present, false))
            destroy_graphs(arena);

        const auto sc = make_scratch(1u, max_expert_triple_bytes_);
        require(sc.total <= arena.scratch_limit, "qwen4_gpu_scratch_limit");
        ws.ensure(sc.total);

        cudaStream_t stream = arena.ensure_inkling_stream();
        const std::size_t kv_cap = arena.mirrors.at(kQwen4QsaKvKeyBase).capacity;

        // Upload embedding, PLE embedding, and StepParams.
        checked(cudaMemcpyAsync(
            arena.at<float>(sc.emb_in),
            embedding.data(),
            G::n_embd * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        ));
        if (desc_.has_ple_table && !ple_emb.empty()) {
            checked(cudaMemcpyAsync(
                arena.at<float>(sc.ple_emb),
                ple_emb.data(),
                G::ple_emb_dim * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ));
        }
        const unsigned rope_pos =
            position >= rope_delta ? unsigned(position - rope_delta) : 0u;
        const bool use_topk_head =
            (sample_mode == 2u) && (top_k > 0u) && (top_k <= kMaxGpuTopK);
        const Q4StepParams sp{
            unsigned(position),
            sample_mode,
            inv_temp,
            rope_pos,
            rng_seed,
            top_p,
            use_topk_head ? top_k : 0u
        };
        auto* sp_dev = arena.at<Q4StepParams>(sc.step_params);
        checked(
            cudaMemcpyAsync(sp_dev, &sp, sizeof(sp), cudaMemcpyHostToDevice, stream)
        );

        // Use CUDA Graph capture/replay whenever all 40 layers are GPU-addressable
        // (both full-resident AND zero-copy mapped-hybrid!), dense OR sparse QSA,
        // and returning argmax/sampled token without full D2H logits.
        const bool can_graph = all_layers_gpu_addressable_ && out_logits.empty();
        if (can_graph) {
            const bool sparse = (position + 1u > G::idx_top_k);
            const void* cur_scratch = arena.at<void>(0);
            if (decode_graph_scratch_ != cur_scratch
                || decode_graph_kv_cap_ != kv_cap) {
                destroy_decode_graphs(arena);
                decode_graph_scratch_ = cur_scratch;
                decode_graph_kv_cap_ = kv_cap;
            }
            cudaGraphExec_t& target_graph =
                use_topk_head
                    ? (sparse ? decode_graph_topk_sparse_ : decode_graph_topk_)
                    : (sparse ? decode_graph_sparse_ : decode_graph_);
            if (!target_graph) {
                checked(cudaStreamSynchronize(stream));
                cudaGraph_t graph = nullptr;
                checked(
                    cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)
                );
                launch_main_trunk(
                    arena,
                    stream,
                    sc,
                    delta_live_dev_,
                    nullptr,
                    0u,
                    false,
                    sp_dev,
                    unsigned(position),
                    1u,
                    true,
                    cancel
                );
                if (mtp_.present) {
                    checked(cudaMemcpyAsync(
                        verify_h_nextn_dev_,
                        arena.at<float>(sc.res_hc),
                        G::hc_dim * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                }
                if (use_topk_head) {
                    launch_final_head_topk(
                        arena,
                        stream,
                        sc,
                        arena.at<float>(sc.res_hc),
                        sp_dev,
                        1u,
                        arena.at<Q4ArgmaxOut>(sc.argmax_out)
                    );
                } else {
                    (void)launch_final_head(
                        arena, stream, sc, arena.at<float>(sc.res_hc), sp_dev, {}, true
                    );
                }
                if (mtp_.present) {
                    launch_mtp_block(
                        arena,
                        stream,
                        sc,
                        arena.at<float>(sc.emb_in),
                        pending_h_nextn_dev_,
                        nullptr,
                        sp_dev,
                        unsigned(position),
                        1u,
                        false,
                        nullptr,
                        true,
                        cancel
                    );
                    checked(cudaMemcpyAsync(
                        pending_h_nextn_dev_,
                        verify_h_nextn_dev_,
                        G::hc_dim * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                }
                checked(cudaStreamEndCapture(stream, &graph));
                checked(
                    cudaGraphInstantiate(&target_graph, graph, nullptr, nullptr, 0)
                );
                checked(cudaGraphDestroy(graph));
            }
            checked(cudaGraphLaunch(target_graph, stream));
            Q4ArgmaxOut host_res{};
            checked(cudaMemcpyAsync(
                &host_res,
                arena.at<Q4ArgmaxOut>(sc.argmax_out),
                sizeof(host_res),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            require(!host_res.nonfinite, "qwen4_gpu_nonfinite_logits");
            if (!hybrid_plan_.full_resident
                && (++decode_steps_since_promote_ >= (hot_cache_warm_ ? 32u : 4u))) {
                decode_steps_since_promote_ = 0u;
                promote_hot_experts(arena, stream, true);
            }
            set_qsa_mirrors_valid(arena, position + 1, mtp_.present, false);
            return host_res.token;
        }

        // Eager path (unmapped hybrid fallback, full logits, or profiling).
        launch_main_trunk(
            arena,
            stream,
            sc,
            delta_live_dev_,
            nullptr,
            0u,
            false,
            nullptr,
            unsigned(position),
            1u,
            false,
            cancel,
            nullptr,
            rope_delta
        );
        if (mtp_.present) {
            // Update blk.40 with (token, old pending_h) and advance pending_h to
            // res_hc.
            checked(cudaMemcpyAsync(
                verify_h_nextn_dev_,
                arena.at<float>(sc.res_hc),
                G::hc_dim * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
        }
        unsigned winner = 0u;
        if (out_logits.empty() && use_topk_head) {
            launch_final_head_topk(
                arena,
                stream,
                sc,
                arena.at<float>(sc.res_hc),
                sp_dev,
                1u,
                arena.at<Q4ArgmaxOut>(sc.argmax_out)
            );
        } else {
            winner = launch_final_head(
                arena,
                stream,
                sc,
                arena.at<float>(sc.res_hc),
                out_logits.empty() ? sp_dev : nullptr,
                out_logits,
                out_logits.empty()
            );
        }
        if (out_logits.empty()) {
            Q4ArgmaxOut host_res{};
            checked(cudaMemcpyAsync(
                &host_res,
                arena.at<Q4ArgmaxOut>(sc.argmax_out),
                sizeof(host_res),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            require(!host_res.nonfinite, "qwen4_gpu_nonfinite_logits");
            winner = host_res.token;
        }
        if (mtp_.present) {
            launch_mtp_block(
                arena,
                stream,
                sc,
                arena.at<float>(sc.emb_in),
                pending_h_nextn_dev_,
                nullptr,
                nullptr,
                unsigned(position),
                1u,
                false,
                nullptr,
                false,
                cancel,
                nullptr,
                rope_delta
            );
            checked(cudaMemcpyAsync(
                pending_h_nextn_dev_,
                verify_h_nextn_dev_,
                G::hc_dim * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
        }
        if (!hybrid_plan_.full_resident && all_layers_gpu_addressable_
            && (++decode_steps_since_promote_ >= 16u)) {
            decode_steps_since_promote_ = 0u;
            promote_hot_experts(arena, stream, true);
        }
        set_qsa_mirrors_valid(arena, position + 1, mtp_.present, false);
        return winner;
    }

    // Built-in `blk.40` MTP speculative decode round:
    //   1. Draft `n_max` tokens via `blk.40` starting from `(input_token, pending_h)`
    //      at `position`, advancing `h_dft` step by step.
    //   2. Gather embeddings + Engram PLE embeddings for `[input_token, d_1, ...,
    //   d_n]`.
    //   3. Run fixed-batch `m = 1 + n_max` main trunk WITH per-step DeltaNet + PLE
    //      snapshots (`snap[0]` after `input_token`, `snap[1]` after `d_1`, ...).
    //   4. Verify greedily (`temperature <= 0`) or with lossless stochastic rejection
    //      sampling (`temperature > 0`).
    //   5. Roll back DeltaNet + PLE conv state in ~0.065 ms via D2D memcpy if
    //      `accepted < n_max`, update `pending_h`, and refresh `blk.40` KV for any
    //      accepted drafts (`pos+1 .. pos+accepted`).
    std::optional<kadan::Qwen4MtpStepResult> step_mtp_on_device(
        DeviceWorkspace& ws,
        unsigned input_token,
        std::span<const float> input_embedding,
        std::span<const float> input_ple_emb,
        std::size_t position,
        std::uint32_t rope_delta,
        std::size_t n_max,
        float temperature,
        std::uint64_t rng_seed,
        float top_p,
        std::size_t top_k,
        std::function<void(std::span<const unsigned>, std::span<float>)>& ple_gather_fn,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        ws.activate();
        auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
        stop(cancel, failed);
        require(ensure_runtime_state(arena), "qwen4_gpu_state_oom");
        // `ensure_runtime_state()` may shrink `mtp_snap_slots_` under VRAM
        // pressure; fall back cleanly to single-token decode if snapshot storage
        // can no longer hold `n_max` rollback slots.
        if (!mtp_.present || mtp_snap_slots_ < n_max || !delta_snaps_dev_)
            return std::nullopt;
        const unsigned batch_m = unsigned(1u + n_max);
        if (ensure_qsa_mirrors(arena, position + batch_m, true, false))
            destroy_graphs(arena);

        const auto sc = make_scratch(batch_m, max_expert_triple_bytes_);
        require(sc.total <= arena.scratch_limit, "qwen4_gpu_scratch_limit");
        ws.ensure(sc.total);
        cudaStream_t stream = arena.ensure_inkling_stream();

        const bool stochastic = temperature > 0.0f;
        const bool use_gpu_topk = stochastic && top_k > 0 && top_k <= kMaxGpuTopK;
        const float inv_t = stochastic ? (1.0f / temperature) : 1.0f;
        auto next_u01 = [&]() -> float {
            rng_seed = (rng_seed + 0x9e3779b97f4a7c15ULL);
            std::uint64_t z = rng_seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            return float(z >> 40) * (1.0f / 16777216.0f);
        };
        auto row_topk_to_sparse = [&](const Q4TopKRowOut& row) {
            std::array<std::pair<float, unsigned>, kMaxGpuTopK> pairs{};
            const std::size_t cnt = std::min<std::size_t>(row.count, kMaxGpuTopK);
            for (std::size_t i = 0; i < cnt; ++i)
                pairs[i] = {row.items[i].logit, row.items[i].token};
            return kadan::qwen4_topk_to_sparse_probs(
                std::span<const std::pair<float, unsigned>>(pairs.data(), cnt),
                temperature,
                top_p
            );
        };
        auto softmax_probs = [&](const std::vector<float>& logits) {
            std::vector<float> p(logits.size());
            float mx = -1e38f;
            for (float v : logits)
                mx = std::max(mx, v * inv_t);
            double sum = 0.0;
            for (std::size_t i = 0; i < logits.size(); ++i) {
                const float e = std::exp(logits[i] * inv_t - mx);
                p[i] = e;
                sum += double(e);
            }
            const float inv = sum > 0.0 ? float(1.0 / sum) : 0.0f;
            for (float& v : p)
                v *= inv;
            return p;
        };

        // 1. Draft `n_max` tokens via blk.40.
        std::vector<unsigned> batch_tokens(batch_m);
        batch_tokens[0] = input_token;
        std::vector<float> batch_embs(batch_m * G::n_embd);
        std::memcpy(
            batch_embs.data(), input_embedding.data(), G::n_embd * sizeof(float)
        );
        std::vector<std::vector<float>> draft_probs;
        std::vector<std::vector<kadan::Qwen4SparseProb>> draft_sparse_probs;
        if (use_gpu_topk)
            draft_sparse_probs.reserve(n_max);
        else if (stochastic)
            draft_probs.reserve(n_max);

        // Current h_in for blk.40 starts at pending_h_nextn_dev_ (which is at pos - 1).
        float* d_h_cur = verify_h_nextn_dev_;
        checked(cudaMemcpyAsync(
            d_h_cur,
            pending_h_nextn_dev_,
            G::hc_dim * sizeof(float),
            cudaMemcpyDeviceToDevice,
            stream
        ));

        const std::size_t kv_cap = arena.mirrors.at(kQwen4QsaKvKeyBase).capacity;
        const void* cur_scratch = arena.at<void>(0);
        const bool can_mtp_graph = !stochastic || use_gpu_topk;
        if (can_mtp_graph
            && (mtp_graph_scratch_ != cur_scratch || mtp_graph_kv_cap_ != kv_cap
                || mtp_graph_batch_m_ != batch_m)) {
            destroy_mtp_graphs(arena);
            mtp_graph_scratch_ = cur_scratch;
            mtp_graph_kv_cap_ = kv_cap;
            mtp_graph_batch_m_ = batch_m;
        }
        auto* sp_dev = arena.at<Q4StepParams>(sc.step_params);

        for (std::size_t step = 0; step < n_max; ++step) {
            checked(cudaMemcpyAsync(
                arena.at<float>(sc.emb_in),
                batch_embs.data() + step * G::n_embd,
                G::n_embd * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ));

            unsigned drafted_tok = 0;
            const unsigned step_rope_pos =
                (position + step) >= rope_delta
                    ? unsigned((position + step) - rope_delta)
                    : 0u;
            if (!stochastic) {
                const Q4StepParams dsp{
                    unsigned(position + step), 0u, 1.0f, step_rope_pos, 0ULL, 1.0f, 0u
                };
                checked(cudaMemcpyAsync(
                    sp_dev, &dsp, sizeof(dsp), cudaMemcpyHostToDevice, stream
                ));
                if (can_mtp_graph) {
                    const bool sparse_d = (position + step + 1u > G::idx_top_k);
                    cudaGraphExec_t& dgraph =
                        sparse_d ? mtp_draft_graph_sparse_ : mtp_draft_graph_;
                    if (!dgraph) {
                        checked(cudaStreamSynchronize(stream));
                        cudaGraph_t graph = nullptr;
                        checked(cudaStreamBeginCapture(
                            stream, cudaStreamCaptureModeThreadLocal
                        ));
                        auto* cur_head = arena.at<float>(sc.cur);
                        launch_mtp_block(
                            arena,
                            stream,
                            sc,
                            arena.at<float>(sc.emb_in),
                            d_h_cur,
                            d_h_cur,
                            sp_dev,
                            unsigned(position + step),
                            1u,
                            true,
                            cur_head,
                            true,
                            cancel
                        );
                        auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
                        auto* bvals = arena.at<float>(sc.argmax_vals);
                        auto* bids = arena.at<unsigned>(sc.argmax_ids);
                        auto* nf = arena.at<unsigned>(sc.argmax_nf);
                        auto* aout = arena.at<Q4ArgmaxOut>(sc.argmax_out);
                        checked(cudaMemsetAsync(nf, 0, sizeof(unsigned), stream));
                        with_q4_kind(output_kind_, [&](auto K) {
                            constexpr int Kind = decltype(K)::value;
                            if constexpr (q4_kind_uses_q8<Kind>()) {
                                q4_quantize_q8_kernel<<<
                                    dim3(G::n_embd >> 5, 1u),
                                    32,
                                    0,
                                    stream>>>(cur_head, x_q8, unsigned(G::n_embd));
                            }
                            q4_lm_head_argmax_stage1_kernel<Kind>
                                <<<kMaxArgmaxBlocks, 128, 0, stream>>>(
                                    output_chunk_ptrs_dev_,
                                    output_row_bytes_,
                                    x_q8,
                                    cur_head,
                                    nullptr,
                                    unsigned(G::n_vocab),
                                    bvals,
                                    bids,
                                    nf
                                );
                        });
                        q4_lm_head_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
                            bvals, bids, nf, kMaxArgmaxBlocks, aout
                        );
                        checked(cudaStreamEndCapture(stream, &graph));
                        checked(
                            cudaGraphInstantiate(&dgraph, graph, nullptr, nullptr, 0)
                        );
                        checked(cudaGraphDestroy(graph));
                    }
                    checked(cudaGraphLaunch(dgraph, stream));
                } else {
                    auto* cur_head = arena.at<float>(sc.cur);
                    launch_mtp_block(
                        arena,
                        stream,
                        sc,
                        arena.at<float>(sc.emb_in),
                        d_h_cur,
                        d_h_cur,
                        nullptr,
                        unsigned(position + step),
                        1u,
                        true,
                        cur_head,
                        false,
                        cancel,
                        nullptr,
                        rope_delta
                    );
                    auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
                    auto* bvals = arena.at<float>(sc.argmax_vals);
                    auto* bids = arena.at<unsigned>(sc.argmax_ids);
                    auto* nf = arena.at<unsigned>(sc.argmax_nf);
                    auto* aout = arena.at<Q4ArgmaxOut>(sc.argmax_out);
                    checked(cudaMemsetAsync(nf, 0, sizeof(unsigned), stream));
                    with_q4_kind(output_kind_, [&](auto K) {
                        constexpr int Kind = decltype(K)::value;
                        if constexpr (q4_kind_uses_q8<Kind>()) {
                            q4_quantize_q8_kernel<<<
                                dim3(G::n_embd >> 5, 1u),
                                32,
                                0,
                                stream>>>(cur_head, x_q8, unsigned(G::n_embd));
                        }
                        q4_lm_head_argmax_stage1_kernel<Kind>
                            <<<kMaxArgmaxBlocks, 128, 0, stream>>>(
                                output_chunk_ptrs_dev_,
                                output_row_bytes_,
                                x_q8,
                                cur_head,
                                nullptr,
                                unsigned(G::n_vocab),
                                bvals,
                                bids,
                                nf
                            );
                    });
                    q4_lm_head_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
                        bvals, bids, nf, kMaxArgmaxBlocks, aout
                    );
                }
                Q4ArgmaxOut h_res{};
                checked(cudaMemcpyAsync(
                    &h_res,
                    arena.at<Q4ArgmaxOut>(sc.argmax_out),
                    sizeof(h_res),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
                checked(cudaStreamSynchronize(stream));
                require(!h_res.nonfinite, "qwen4_gpu_nonfinite_mtp_draft");
                drafted_tok = h_res.token;
            } else if (use_gpu_topk) {
                const Q4StepParams dsp{
                    unsigned(position + step),
                    2u,
                    inv_t,
                    step_rope_pos,
                    0ULL,
                    top_p,
                    unsigned(top_k)
                };
                checked(cudaMemcpyAsync(
                    sp_dev, &dsp, sizeof(dsp), cudaMemcpyHostToDevice, stream
                ));
                const bool sparse_d = (position + step + 1u > G::idx_top_k);
                cudaGraphExec_t& dgraph =
                    sparse_d ? mtp_draft_graph_topk_sparse_ : mtp_draft_graph_topk_;
                if (!dgraph) {
                    checked(cudaStreamSynchronize(stream));
                    cudaGraph_t graph = nullptr;
                    checked(
                        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)
                    );
                    auto* cur_head = arena.at<float>(sc.cur);
                    launch_mtp_block(
                        arena,
                        stream,
                        sc,
                        arena.at<float>(sc.emb_in),
                        d_h_cur,
                        d_h_cur,
                        sp_dev,
                        unsigned(position + step),
                        1u,
                        true,
                        cur_head,
                        true,
                        cancel
                    );
                    launch_lm_head_topk_batch(
                        arena, stream, sc, cur_head, sp_dev, 1u, nullptr
                    );
                    checked(cudaStreamEndCapture(stream, &graph));
                    checked(cudaGraphInstantiate(&dgraph, graph, nullptr, nullptr, 0));
                    checked(cudaGraphDestroy(graph));
                }
                checked(cudaGraphLaunch(dgraph, stream));
                Q4TopKRowOut h_topk{};
                checked(cudaMemcpyAsync(
                    &h_topk,
                    arena.at<Q4TopKRowOut>(sc.topk_out),
                    sizeof(h_topk),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
                checked(cudaStreamSynchronize(stream));
                require(!h_topk.nonfinite, "qwen4_gpu_nonfinite_mtp_draft");
                auto probs = row_topk_to_sparse(h_topk);
                drafted_tok = kadan::qwen4_sample_sparse_probs(probs, next_u01());
                draft_sparse_probs.push_back(std::move(probs));
            } else {
                auto* cur_head = arena.at<float>(sc.cur);
                launch_mtp_block(
                    arena,
                    stream,
                    sc,
                    arena.at<float>(sc.emb_in),
                    d_h_cur,
                    d_h_cur,
                    nullptr,
                    unsigned(position + step),
                    1u,
                    true,
                    cur_head,
                    false,
                    cancel,
                    nullptr,
                    rope_delta
                );
                auto* logits_dev = arena.at<float>(sc.work);
                launch_project_output_logits(arena, stream, sc, cur_head, logits_dev);
                std::vector<float> h_logits(G::n_vocab);
                checked(cudaMemcpyAsync(
                    h_logits.data(),
                    logits_dev,
                    G::n_vocab * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
                checked(cudaStreamSynchronize(stream));
                auto probs = softmax_probs(h_logits);
                const float u = next_u01();
                double acc = 0.0;
                for (std::size_t v = 0; v < probs.size(); ++v) {
                    acc += double(probs[v]);
                    drafted_tok = unsigned(v);
                    if (acc >= double(u))
                        break;
                }
                draft_probs.push_back(std::move(probs));
            }
            batch_tokens[1 + step] = drafted_tok;
            desc_.host_token_embedding(
                drafted_tok,
                std::span<float>(batch_embs).subspan((1 + step) * G::n_embd, G::n_embd)
            );
        }

        // 2. Gather Engram PLE embeddings for the full verify batch [input_token, d_1,
        // ...].
        std::vector<float> batch_ple;
        if (desc_.has_ple_table) {
            batch_ple.resize(batch_m * G::ple_emb_dim);
            if (ple_gather_fn) {
                ple_gather_fn(batch_tokens, batch_ple);
            } else if (!input_ple_emb.empty()) {
                std::memcpy(
                    batch_ple.data(),
                    input_ple_emb.data(),
                    G::ple_emb_dim * sizeof(float)
                );
            }
        }

        // 3. Run fixed-batch `m = 1 + n_max` main trunk with per-step snapshots
        //    + batched 1-pass LM head argmax (captured as ONE CUDA Graph when
        //    greedy and all 40 layers are GPU-addressable!).
        checked(cudaMemcpyAsync(
            arena.at<float>(sc.emb_in),
            batch_embs.data(),
            batch_embs.size() * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        ));
        if (!batch_ple.empty()) {
            checked(cudaMemcpyAsync(
                arena.at<float>(sc.ple_emb),
                batch_ple.data(),
                batch_ple.size() * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ));
        }

        kadan::Qwen4MtpStepResult result;
        const unsigned verify_rope_pos =
            position >= rope_delta ? unsigned(position - rope_delta) : 0u;
        if (!stochastic) {
            const bool can_verify_graph = can_mtp_graph && all_layers_gpu_addressable_;
            if (can_verify_graph) {
                const Q4StepParams vsp{
                    unsigned(position), 0u, 1.0f, verify_rope_pos, 0ULL, 1.0f, 0u
                };
                checked(cudaMemcpyAsync(
                    sp_dev, &vsp, sizeof(vsp), cudaMemcpyHostToDevice, stream
                ));
                const bool sparse_v = (position + batch_m > G::idx_top_k);
                cudaGraphExec_t& vgraph =
                    sparse_v ? mtp_verify_graph_sparse_ : mtp_verify_graph_;
                if (!vgraph) {
                    checked(cudaStreamSynchronize(stream));
                    cudaGraph_t graph = nullptr;
                    checked(
                        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)
                    );
                    launch_main_trunk(
                        arena,
                        stream,
                        sc,
                        delta_live_dev_,
                        delta_snaps_dev_,
                        unsigned(n_max),
                        false,
                        sp_dev,
                        unsigned(position),
                        batch_m,
                        true,
                        cancel
                    );
                    checked(cudaMemcpyAsync(
                        verify_h_nextn_dev_,
                        arena.at<float>(sc.res_hc),
                        batch_m * G::hc_dim * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                    launch_final_head_batch(
                        arena, stream, sc, verify_h_nextn_dev_, batch_m
                    );
                    checked(cudaStreamEndCapture(stream, &graph));
                    checked(cudaGraphInstantiate(&vgraph, graph, nullptr, nullptr, 0));
                    checked(cudaGraphDestroy(graph));
                }
                checked(cudaGraphLaunch(vgraph, stream));
            } else {
                launch_main_trunk(
                    arena,
                    stream,
                    sc,
                    delta_live_dev_,
                    delta_snaps_dev_,
                    unsigned(n_max),
                    false,
                    nullptr,
                    unsigned(position),
                    batch_m,
                    false,
                    cancel,
                    nullptr,
                    rope_delta
                );
                checked(cudaMemcpyAsync(
                    verify_h_nextn_dev_,
                    arena.at<float>(sc.res_hc),
                    batch_m * G::hc_dim * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream
                ));
                launch_final_head_batch(
                    arena, stream, sc, verify_h_nextn_dev_, batch_m
                );
            }
            std::array<Q4ArgmaxOut, kMaxBatchArgmaxRows> h_res{};
            checked(cudaMemcpyAsync(
                h_res.data(),
                arena.at<Q4ArgmaxOut>(sc.argmax_out),
                batch_m * sizeof(Q4ArgmaxOut),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            std::vector<unsigned> target_argmax(batch_m);
            for (unsigned r = 0; r < batch_m; ++r) {
                require(!h_res[r].nonfinite, "qwen4_gpu_nonfinite_mtp_verify");
                target_argmax[r] = h_res[r].token;
            }
            result = kadan::qwen4_mtp_verify_greedy(
                std::span<const unsigned>(batch_tokens).subspan(1, n_max), target_argmax
            );
        } else if (use_gpu_topk) {
            const Q4StepParams vsp{
                unsigned(position),
                2u,
                inv_t,
                verify_rope_pos,
                0ULL,
                top_p,
                unsigned(top_k)
            };
            checked(cudaMemcpyAsync(
                sp_dev, &vsp, sizeof(vsp), cudaMemcpyHostToDevice, stream
            ));
            const bool can_verify_graph = can_mtp_graph && all_layers_gpu_addressable_;
            if (can_verify_graph) {
                const bool sparse_v = (position + batch_m > G::idx_top_k);
                cudaGraphExec_t& vgraph =
                    sparse_v ? mtp_verify_graph_topk_sparse_ : mtp_verify_graph_topk_;
                if (!vgraph) {
                    checked(cudaStreamSynchronize(stream));
                    cudaGraph_t graph = nullptr;
                    checked(
                        cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)
                    );
                    launch_main_trunk(
                        arena,
                        stream,
                        sc,
                        delta_live_dev_,
                        delta_snaps_dev_,
                        unsigned(n_max),
                        false,
                        sp_dev,
                        unsigned(position),
                        batch_m,
                        true,
                        cancel
                    );
                    checked(cudaMemcpyAsync(
                        verify_h_nextn_dev_,
                        arena.at<float>(sc.res_hc),
                        batch_m * G::hc_dim * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                    launch_final_head_topk(
                        arena, stream, sc, verify_h_nextn_dev_, sp_dev, batch_m, nullptr
                    );
                    checked(cudaStreamEndCapture(stream, &graph));
                    checked(cudaGraphInstantiate(&vgraph, graph, nullptr, nullptr, 0));
                    checked(cudaGraphDestroy(graph));
                }
                checked(cudaGraphLaunch(vgraph, stream));
            } else {
                launch_main_trunk(
                    arena,
                    stream,
                    sc,
                    delta_live_dev_,
                    delta_snaps_dev_,
                    unsigned(n_max),
                    false,
                    nullptr,
                    unsigned(position),
                    batch_m,
                    false,
                    cancel,
                    nullptr,
                    rope_delta
                );
                checked(cudaMemcpyAsync(
                    verify_h_nextn_dev_,
                    arena.at<float>(sc.res_hc),
                    batch_m * G::hc_dim * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream
                ));
                launch_final_head_topk(
                    arena, stream, sc, verify_h_nextn_dev_, sp_dev, batch_m, nullptr
                );
            }
            std::array<Q4TopKRowOut, kMaxBatchArgmaxRows> h_topk{};
            checked(cudaMemcpyAsync(
                h_topk.data(),
                arena.at<Q4TopKRowOut>(sc.topk_out),
                batch_m * sizeof(Q4TopKRowOut),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            std::vector<std::vector<kadan::Qwen4SparseProb>> target_sparse_probs(
                batch_m
            );
            for (unsigned r = 0; r < batch_m; ++r) {
                require(!h_topk[r].nonfinite, "qwen4_gpu_nonfinite_mtp_verify");
                target_sparse_probs[r] = row_topk_to_sparse(h_topk[r]);
            }
            std::vector<float> u_draws(n_max);
            for (std::size_t r = 0; r < n_max; ++r)
                u_draws[r] = next_u01();
            const float bonus_u = next_u01();
            result = kadan::qwen4_mtp_verify_stochastic_sparse(
                std::span<const unsigned>(batch_tokens).subspan(1, n_max),
                draft_sparse_probs,
                target_sparse_probs,
                u_draws,
                bonus_u
            );
        } else {
            launch_main_trunk(
                arena,
                stream,
                sc,
                delta_live_dev_,
                delta_snaps_dev_,
                unsigned(n_max),
                false,
                nullptr,
                unsigned(position),
                batch_m,
                false,
                cancel,
                nullptr,
                rope_delta
            );
            checked(cudaMemcpyAsync(
                verify_h_nextn_dev_,
                arena.at<float>(sc.res_hc),
                batch_m * G::hc_dim * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
            std::vector<std::vector<float>> target_probs(batch_m);
            std::vector<float> h_logits(G::n_vocab);
            for (unsigned r = 0; r < batch_m; ++r) {
                (void)launch_final_head(
                    arena,
                    stream,
                    sc,
                    verify_h_nextn_dev_ + std::size_t(r) * G::hc_dim,
                    nullptr,
                    h_logits,
                    false
                );
                target_probs[r] = softmax_probs(h_logits);
            }
            std::vector<float> u_draws(batch_m);
            for (unsigned r = 0; r < batch_m; ++r)
                u_draws[r] = next_u01();
            const float bonus_u = next_u01();
            result = kadan::qwen4_mtp_verify_stochastic(
                std::span<const unsigned>(batch_tokens).subspan(1, n_max),
                draft_probs,
                target_probs,
                u_draws,
                bonus_u
            );
        }

        // 5. Roll back DeltaNet + PLE conv state if `accepted < n_max` (~0.065 ms
        // D2D!).
        const std::size_t one_delta_floats = delta_state_floats();
        if (result.accepted < n_max) {
            checked(cudaMemcpyAsync(
                delta_live_dev_,
                delta_snaps_dev_ + result.accepted * one_delta_floats,
                one_delta_floats * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
        }

        // Update `pending_h_nextn_dev_` to the last committed main-model `h_nextn` row
        // (index `result.accepted` in `verify_h_nextn_dev_`).
        checked(cudaMemcpyAsync(
            pending_h_nextn_dev_,
            verify_h_nextn_dev_ + result.accepted * G::hc_dim,
            G::hc_dim * sizeof(float),
            cudaMemcpyDeviceToDevice,
            stream
        ));

        // Catch up `blk.40` QSA KV cache for accepted drafts `1 .. result.accepted`
        // (pos `position + 0` was ALREADY computed with true `old pending_h` in draft
        // step 0; positions `position + 1 .. position + result.accepted` need true
        // main-model `h_nextn[0 .. result.accepted - 1]`!).
        if (result.accepted > 0) {
            const unsigned n_fix = unsigned(result.accepted);
            checked(cudaMemcpyAsync(
                arena.at<float>(sc.emb_in),
                batch_embs.data() + G::n_embd,
                n_fix * G::n_embd * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ));
            launch_mtp_block(
                arena,
                stream,
                sc,
                arena.at<float>(sc.emb_in),
                verify_h_nextn_dev_,  // rows 0 .. n_fix - 1
                nullptr,
                nullptr,
                unsigned(position + 1u),
                n_fix,
                false,
                nullptr,
                false,
                cancel,
                nullptr,
                rope_delta
            );
        }
        // Wait for rollback copies and blk.40 catch-up on non-blocking
        // `inkling_stream` before returning (protects stack H2D buffers, cuBLAS
        // handle teardown, and subsequent scratch/mirror reallocations).
        checked(cudaStreamSynchronize(stream));
        if (!hybrid_plan_.full_resident && all_layers_gpu_addressable_
            && (++mtp_rounds_since_promote_ >= (hot_cache_warm_ ? 16u : 2u))) {
            mtp_rounds_since_promote_ = 0u;
            promote_hot_experts(arena, stream, true);
        }

        ++mtp_stats_.rounds;
        mtp_stats_.drafted_tokens += result.drafted;
        mtp_stats_.accepted_tokens += result.accepted;
        set_qsa_mirrors_valid(
            arena, position + 1 + result.accepted, mtp_.present, false
        );
        return result;
    }

    std::optional<std::vector<std::vector<float>>> evaluate_decisions_on_device(
        DeviceWorkspace& ws,
        std::span<const float> shared_emb,
        std::span<const float> shared_ple,
        std::span<const std::vector<float>> suffix_embs,
        std::span<const std::vector<float>> suffix_ples,
        std::span<const std::span<const std::uint32_t>> readout_ids,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        ws.activate();
        auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
        stop(cancel, failed);
        if (!ensure_runtime_state(arena))
            return std::nullopt;
        const std::size_t shared_len = shared_emb.size() / G::n_embd;
        std::size_t max_len = shared_len;
        for (const auto& se : suffix_embs)
            max_len = std::max(max_len, shared_len + se.size() / G::n_embd);
        if (max_len == 0 || max_len > desc_.context)
            return std::nullopt;

        struct DecisionOverlayGuard {
            CudaDeviceOperations& arena;

            ~DecisionOverlayGuard() {
                try {
                    arena.sync_inkling_stream();
                    for (std::size_t q = 0; q < G::n_qsa_layers; ++q) {
                        if (auto it = arena.mirrors.find(kQwen4DecisionKvKeyBase + q);
                            it != arena.mirrors.end()) {
                            arena.release_mirror(it->second);
                            arena.mirrors.erase(it);
                        }
                        if (auto it = arena.mirrors.find(kQwen4DecisionIdxKeyBase + q);
                            it != arena.mirrors.end()) {
                            arena.release_mirror(it->second);
                            arena.mirrors.erase(it);
                        }
                    }
                    if (auto it = arena.recurrent.find(kQwen4DecisionStateKey);
                        it != arena.recurrent.end()) {
                        arena.release_recurrent(it->second);
                        arena.recurrent.erase(it);
                    }
                } catch (...) {
                }
            }
        } overlay_guard{arena};

        // Allocate transient decision overlay (leaves live chat state 100% untouched!).
        const std::size_t one_delta_floats = delta_state_floats();
        auto* dec_delta =
            arena.recurrent_state(kQwen4DecisionStateKey, 2u * one_delta_floats, true);
        if (!dec_delta || !dec_delta->data)
            return std::nullopt;
        try {
            (void)ensure_qsa_mirrors(arena, max_len, false, true);
        } catch (const std::exception&) {
            return std::nullopt;
        }

        float* dec_live = dec_delta->data;
        float* dec_snap = dec_live + one_delta_floats;
        cudaStream_t stream = arena.ensure_inkling_stream();
        checked(cudaMemsetAsync(dec_live, 0, one_delta_floats * sizeof(float), stream));

        std::size_t chunk_cap = std::min<std::size_t>(max_len, kMaxChunkRows);
        while (chunk_cap > 1
               && make_scratch(chunk_cap, max_expert_triple_bytes_).total
                      > arena.scratch_limit) {
            chunk_cap >>= 1;
        }
        const auto sc = make_scratch(chunk_cap, max_expert_triple_bytes_);
        if (sc.total > arena.scratch_limit)
            return std::nullopt;
        ws.ensure(sc.total);

        auto run_chunked = [&](std::span<const float> embs,
                               std::span<const float> ples,
                               std::size_t start_pos) {
            const std::size_t n_rows = embs.size() / G::n_embd;
            for (std::size_t off = 0; off < n_rows; off += chunk_cap) {
                stop(cancel, failed);
                const unsigned rc = unsigned(std::min(chunk_cap, n_rows - off));
                checked(cudaMemcpyAsync(
                    arena.at<float>(sc.emb_in),
                    embs.data() + off * G::n_embd,
                    rc * G::n_embd * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream
                ));
                if (desc_.has_ple_table && !ples.empty()) {
                    checked(cudaMemcpyAsync(
                        arena.at<float>(sc.ple_emb),
                        ples.data() + off * G::ple_emb_dim,
                        rc * G::ple_emb_dim * sizeof(float),
                        cudaMemcpyHostToDevice,
                        stream
                    ));
                }
                launch_main_trunk(
                    arena,
                    stream,
                    sc,
                    dec_live,
                    nullptr,
                    0u,
                    true,
                    nullptr,
                    unsigned(start_pos + off),
                    rc,
                    false,
                    cancel
                );
            }
        };

        if (shared_len > 0)
            run_chunked(shared_emb, shared_ple, 0);
        checked(cudaMemcpyAsync(
            dec_snap,
            dec_live,
            one_delta_floats * sizeof(float),
            cudaMemcpyDeviceToDevice,
            stream
        ));

        std::vector<std::vector<float>> results;
        results.reserve(suffix_embs.size());
        for (std::size_t i = 0; i < suffix_embs.size(); ++i) {
            if (i > 0) {
                checked(cudaMemcpyAsync(
                    dec_live,
                    dec_snap,
                    one_delta_floats * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream
                ));
            }
            const std::size_t slen = suffix_embs[i].size() / G::n_embd;
            run_chunked(
                suffix_embs[i],
                i < suffix_ples.size() ? std::span<const float>(suffix_ples[i])
                                       : std::span<const float>{},
                shared_len
            );
            const unsigned last_in_chunk = unsigned((slen - 1u) % chunk_cap);
            auto* cur = arena.at<float>(sc.cur);
            Q4MatrixRef dummy{};
            launch_hc_mix(
                arena,
                stream,
                sc,
                arena.at<float>(sc.res_hc) + std::size_t(last_in_chunk) * G::hc_dim,
                output_hc_norm_,
                false,
                dummy,
                output_hc_down_,
                dummy,
                output_hc_up_,
                false,
                cur,
                nullptr,
                1u
            );

            // Sparse readout-only projection for readout_ids[i].
            const auto ids = readout_ids[i];
            const unsigned n_ids = unsigned(ids.size());
            auto* d_ids = arena.at<std::uint32_t>(sc.work);
            auto* d_scores =
                arena.at<float>(sc.work + align256(n_ids * sizeof(std::uint32_t)));
            auto* x_q8 = arena.at<Q4Q8Block>(sc.x_q8);
            checked(cudaMemcpyAsync(
                d_ids,
                ids.data(),
                n_ids * sizeof(std::uint32_t),
                cudaMemcpyHostToDevice,
                stream
            ));
            with_q4_kind(output_kind_, [&](auto K) {
                constexpr int Kind = decltype(K)::value;
                if constexpr (q4_kind_uses_q8<Kind>()) {
                    q4_quantize_q8_kernel<<<dim3(G::n_embd >> 5, 1u), 32, 0, stream>>>(
                        cur, x_q8, unsigned(G::n_embd)
                    );
                }
                const unsigned readout_blocks = (n_ids + 3u) >> 2;
                q4_readout_rows_kernel<Kind><<<readout_blocks, 128, 0, stream>>>(
                    output_chunk_ptrs_dev_,
                    output_row_bytes_,
                    d_ids,
                    n_ids,
                    x_q8,
                    cur,
                    unsigned(G::n_embd),
                    d_scores
                );
            });
            std::vector<float> scores(n_ids);
            checked(cudaMemcpyAsync(
                scores.data(),
                d_scores,
                n_ids * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            results.push_back(std::move(scores));
        }

        return results;
    }

    void sync_to_host_on_device(
        DeviceWorkspace& ws,
        kadan::text::ModelState& host_state,
        std::size_t valid_tokens
    ) {
        ws.activate();
        auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
        require(ensure_runtime_state(arena), "qwen4_gpu_state_oom");
        cudaStream_t stream = arena.ensure_inkling_stream();
        const std::size_t n_pools = valid_tokens / G::idx_compress_ratio;

        for (std::size_t il = 0; il < G::n_main_layers; ++il) {
            if (G::is_recurrent_layer(il)) {
                const std::size_t rslot = G::recurrent_slot(il);
                auto& s =
                    std::get<kadan::text::Qwen4DeltaNetState>(host_state.layers[il]);
                checked(cudaMemcpyAsync(
                    s.conv.data(),
                    delta_conv_ptr(delta_live_dev_, rslot),
                    s.conv.size() * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
                checked(cudaMemcpyAsync(
                    s.ssm.data(),
                    delta_ssm_ptr(delta_live_dev_, rslot),
                    s.ssm.size() * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
                if (G::is_ple_layer(il) && !s.ple_conv.empty()) {
                    checked(cudaMemcpyAsync(
                        s.ple_conv.data(),
                        ple_conv_ptr(delta_live_dev_),
                        s.ple_conv.size() * sizeof(float),
                        cudaMemcpyDeviceToHost,
                        stream
                    ));
                }
            } else if (valid_tokens > 0) {
                const std::size_t qslot = G::qsa_slot(il);
                auto& s = std::get<kadan::text::Qwen4QsaState>(host_state.layers[il]);
                if (auto it = arena.mirrors.find(kQwen4QsaKvKeyBase + qslot);
                    it != arena.mirrors.end() && it->second.data) {
                    const auto* k_dev =
                        reinterpret_cast<const std::uint16_t*>(it->second.data);
                    const auto* v_dev = k_dev + it->second.capacity * G::n_embd_kv;
                    checked(cudaMemcpyAsync(
                        s.keys.data(),
                        k_dev,
                        valid_tokens * G::n_embd_kv * sizeof(std::uint16_t),
                        cudaMemcpyDeviceToHost,
                        stream
                    ));
                    checked(cudaMemcpyAsync(
                        s.values.data(),
                        v_dev,
                        valid_tokens * G::n_embd_kv * sizeof(std::uint16_t),
                        cudaMemcpyDeviceToHost,
                        stream
                    ));
                }
                if (auto it = arena.mirrors.find(kQwen4QsaIdxKeyBase + qslot);
                    it != arena.mirrors.end() && it->second.data) {
                    const auto* r_dev =
                        reinterpret_cast<const std::uint16_t*>(it->second.data);
                    const auto* p_dev = r_dev + it->second.capacity * G::idx_dim;
                    checked(cudaMemcpyAsync(
                        s.indexer_k_raw.data(),
                        r_dev,
                        valid_tokens * G::idx_dim * sizeof(std::uint16_t),
                        cudaMemcpyDeviceToHost,
                        stream
                    ));
                    if (n_pools > 0) {
                        checked(cudaMemcpyAsync(
                            s.indexer_k_pooled.data(),
                            p_dev,
                            n_pools * G::idx_dim * sizeof(std::uint16_t),
                            cudaMemcpyDeviceToHost,
                            stream
                        ));
                    }
                }
            }
        }
        checked(cudaStreamSynchronize(stream));
    }

    void sync_from_host_on_device(
        DeviceWorkspace& ws,
        const kadan::text::ModelState& host_state,
        std::size_t valid_tokens
    ) {
        ws.activate();
        auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
        require(ensure_runtime_state(arena), "qwen4_gpu_state_oom");
        if (valid_tokens > 0
            && ensure_qsa_mirrors(arena, valid_tokens, mtp_.present, false, true))
            destroy_graphs(arena);
        cudaStream_t stream = arena.ensure_inkling_stream();
        const std::size_t n_pools = valid_tokens / G::idx_compress_ratio;

        for (std::size_t il = 0; il < G::n_main_layers; ++il) {
            if (G::is_recurrent_layer(il)) {
                const std::size_t rslot = G::recurrent_slot(il);
                const auto& s =
                    std::get<kadan::text::Qwen4DeltaNetState>(host_state.layers[il]);
                checked(cudaMemcpyAsync(
                    delta_conv_ptr(delta_live_dev_, rslot),
                    s.conv.data(),
                    s.conv.size() * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream
                ));
                checked(cudaMemcpyAsync(
                    delta_ssm_ptr(delta_live_dev_, rslot),
                    s.ssm.data(),
                    s.ssm.size() * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream
                ));
                if (G::is_ple_layer(il) && !s.ple_conv.empty()) {
                    checked(cudaMemcpyAsync(
                        ple_conv_ptr(delta_live_dev_),
                        s.ple_conv.data(),
                        s.ple_conv.size() * sizeof(float),
                        cudaMemcpyHostToDevice,
                        stream
                    ));
                }
            } else if (valid_tokens > 0) {
                const std::size_t qslot = G::qsa_slot(il);
                const auto& s =
                    std::get<kadan::text::Qwen4QsaState>(host_state.layers[il]);
                auto& kv = arena.mirrors.at(kQwen4QsaKvKeyBase + qslot);
                auto* k_dev = reinterpret_cast<std::uint16_t*>(kv.data);
                auto* v_dev = k_dev + kv.capacity * G::n_embd_kv;
                checked(cudaMemcpyAsync(
                    k_dev,
                    s.keys.data(),
                    valid_tokens * G::n_embd_kv * sizeof(std::uint16_t),
                    cudaMemcpyHostToDevice,
                    stream
                ));
                checked(cudaMemcpyAsync(
                    v_dev,
                    s.values.data(),
                    valid_tokens * G::n_embd_kv * sizeof(std::uint16_t),
                    cudaMemcpyHostToDevice,
                    stream
                ));
                auto& idx = arena.mirrors.at(kQwen4QsaIdxKeyBase + qslot);
                auto* r_dev = reinterpret_cast<std::uint16_t*>(idx.data);
                auto* p_dev = r_dev + idx.capacity * G::idx_dim;
                checked(cudaMemcpyAsync(
                    r_dev,
                    s.indexer_k_raw.data(),
                    valid_tokens * G::idx_dim * sizeof(std::uint16_t),
                    cudaMemcpyHostToDevice,
                    stream
                ));
                if (n_pools > 0) {
                    checked(cudaMemcpyAsync(
                        p_dev,
                        s.indexer_k_pooled.data(),
                        n_pools * G::idx_dim * sizeof(std::uint16_t),
                        cudaMemcpyHostToDevice,
                        stream
                    ));
                }
            }
        }
        // Host checkpoints do not serialize MTP state (`pending_h_nextn_dev_`
        // or blk.40 QSA KV/indexer mirrors). Zero them so subsequent MTP steps
        // never read uninitialized VRAM or stale tokens from another request.
        checked(
            cudaMemsetAsync(pending_h_nextn_dev_, 0, G::hc_dim * sizeof(float), stream)
        );
        if (mtp_.present && valid_tokens > 0) {
            auto& mtp_kv = arena.mirrors.at(kQwen4QsaKvKeyBase + G::n_qsa_layers);
            auto* mtp_k_dev = reinterpret_cast<std::uint16_t*>(mtp_kv.data);
            auto* mtp_v_dev = mtp_k_dev + mtp_kv.capacity * G::n_embd_kv;
            const std::size_t kv_bytes =
                valid_tokens * G::n_embd_kv * sizeof(std::uint16_t);
            checked(cudaMemsetAsync(mtp_k_dev, 0, kv_bytes, stream));
            checked(cudaMemsetAsync(mtp_v_dev, 0, kv_bytes, stream));
            auto& mtp_idx = arena.mirrors.at(kQwen4QsaIdxKeyBase + G::n_qsa_layers);
            auto* mtp_r_dev = reinterpret_cast<std::uint16_t*>(mtp_idx.data);
            auto* mtp_p_dev = mtp_r_dev + mtp_idx.capacity * G::idx_dim;
            checked(cudaMemsetAsync(
                mtp_r_dev, 0, valid_tokens * G::idx_dim * sizeof(std::uint16_t), stream
            ));
            if (n_pools > 0) {
                checked(cudaMemsetAsync(
                    mtp_p_dev, 0, n_pools * G::idx_dim * sizeof(std::uint16_t), stream
                ));
            }
        }
        set_qsa_mirrors_valid(arena, valid_tokens, mtp_.present, false);
        checked(cudaStreamSynchronize(stream));
    }

    void reset_on_device(DeviceWorkspace& ws) {
        ws.activate();
        auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
        if (!ensure_runtime_state(arena))
            return;
        cudaStream_t stream = arena.ensure_inkling_stream();
        const std::size_t one_delta_floats = delta_state_floats();
        checked(cudaMemsetAsync(
            delta_live_dev_, 0, one_delta_floats * sizeof(float), stream
        ));
        checked(
            cudaMemsetAsync(pending_h_nextn_dev_, 0, G::hc_dim * sizeof(float), stream)
        );
        set_qsa_mirrors_valid(arena, 0, mtp_.present, false);
        checked(cudaStreamSynchronize(stream));
    }

    struct LayerParamOffs {
        std::size_t hc_attn_norm = 0, hc_ffn_norm = 0, ffn_gate_inp_shexp = 0;
        std::size_t ssm_conv1d = 0, ssm_dt = 0, ssm_a = 0, ssm_norm = 0;
        std::size_t attn_q_norm = 0, attn_k_norm = 0, idx_q_norm = 0, idx_k_norm = 0;
        std::size_t ple_norm_key = 0, ple_norm_query = 0, ple_norm_conv = 0,
                    ple_conv1d = 0;
    };

    DeviceRunner run_on_device_;
    kadan::Qwen4GpuModelDesc desc_;
    kadan::Qwen4HybridPlan hybrid_plan_{};
    kadan::Qwen4MtpStats mtp_stats_{};

    std::vector<float> param_blob_;
    std::size_t out_hc_norm_off_ = 0;
    std::vector<LayerParamOffs> loffs_;
    std::size_t mtp_enorm_off_ = 0, mtp_hnorm_off_ = 0, mtp_head_norm_off_ = 0;
    LayerParamOffs mtp_loffs_{};
    std::size_t ptr_table_float_off_ = 0;
    std::size_t output_chunk_ptrs_float_off_ = 0;
    std::size_t expert_freq_float_off_ = 0;
    unsigned* d_expert_freq_base_ = nullptr;
    bool all_layers_gpu_addressable_ = false;
    bool hot_cache_warm_ = false;
    unsigned post_prefill_warmup_ = 0;
    unsigned decode_steps_since_promote_ = 0;
    unsigned mtp_rounds_since_promote_ = 0;

    const float* output_hc_norm_ = nullptr;
    Q4MatrixRef output_hc_down_, output_hc_up_;
    std::vector<const unsigned char*> output_chunk_ptrs_;
    const unsigned char** output_chunk_ptrs_dev_ = nullptr;
    std::size_t output_row_bytes_ = 0;
    int output_kind_ = -1;
    std::vector<Q4LayerGpu> layers_;
    Q4MtpGpu mtp_{};

    float* delta_live_dev_ = nullptr;
    float* delta_snaps_dev_ = nullptr;
    float* delta_boundary_dev_ = nullptr;
    std::array<std::size_t, 2> boundary_tokens_{0, 0};
    std::array<std::uint64_t, 2> boundary_tag_{0, 0};
    float* pending_h_nextn_dev_ = nullptr;
    float* verify_h_nextn_dev_ = nullptr;
    unsigned mtp_snap_slots_ = 0;
    std::size_t max_expert_triple_bytes_ = 0;

    void* h_pinned_stage_ = nullptr;
    std::size_t h_pinned_stage_bytes_ = 0;
    void* h_pinned_meta_ = nullptr;
    void* h_pinned_ptrs_ = nullptr;

    cudaGraphExec_t decode_graph_ = nullptr;
    cudaGraphExec_t decode_graph_sparse_ = nullptr;
    cudaGraphExec_t decode_graph_topk_ = nullptr;
    cudaGraphExec_t decode_graph_topk_sparse_ = nullptr;
    const void* decode_graph_scratch_ = nullptr;
    std::size_t decode_graph_kv_cap_ = 0;

    cudaGraphExec_t mtp_draft_graph_ = nullptr;
    cudaGraphExec_t mtp_draft_graph_sparse_ = nullptr;
    cudaGraphExec_t mtp_verify_graph_ = nullptr;
    cudaGraphExec_t mtp_verify_graph_sparse_ = nullptr;
    cudaGraphExec_t mtp_draft_graph_topk_ = nullptr;
    cudaGraphExec_t mtp_draft_graph_topk_sparse_ = nullptr;
    cudaGraphExec_t mtp_verify_graph_topk_ = nullptr;
    cudaGraphExec_t mtp_verify_graph_topk_sparse_ = nullptr;
    const void* mtp_graph_scratch_ = nullptr;
    std::size_t mtp_graph_kv_cap_ = 0;
    unsigned mtp_graph_batch_m_ = 0;
};

}  // namespace qwen4_gpu_detail
