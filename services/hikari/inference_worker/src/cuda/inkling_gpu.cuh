#pragma once

// GPU-resident Inkling 2 Mini forward executor (Stages 2 & 3):
// - Keeps all activations across all 48 logical slots in VRAM on the single
//   state device, with FP16 KV caches in arena.mirrors and F32 short-conv
//   state + small layer params in arena.recurrent / arena.rel_biases so
//   WorkerCompute::idle() exact-byte accounting and cleanup stay intact.
// - Prefill (m >= 16): FP16 Tensor Core GEMM via cublasGemmEx (FP32 accum).
// - Decode & small-row experts (m < 16): Q8 quantized input + __dp4a packed
//   IQ4_NL / Q8_0 matvec (zero F32 weight expansion).
// - Fused Inkling kernels: mix_states+rms_norm, ctrl_blend+rms_norm,
//   qkvr_clip+tau+fp16_kv_store, attn_fp16+sigmoid_gate, post_conv+residual,
//   indirect-GPU MoE gate_up+SiTU and deterministic down+reduce, output+softcap.
// - CUDA Graph capture & replay for the complete 48-slot single-token decode pass.

namespace inkling_gpu_detail {

using G = kadan::InklingGeometry;

constexpr std::uint64_t kInklingConvKey = 0x494E4B0000000001ULL;
constexpr std::uint64_t kInklingDecisionConvKey = 0x494E4B0000000002ULL;
constexpr std::uint64_t kInklingDecisionConvSnapKey = 0x494E4B0000000003ULL;
constexpr std::uint64_t kInklingParamsKey = 0x494E4B0000000002ULL;
constexpr std::uint64_t kInklingStepKey = 0x494E4B0000000003ULL;
constexpr std::uint64_t kInklingBoundaryKeyBase = 0x494E4B0000000010ULL;

constexpr float kRmsEps = 1e-6f;
constexpr float kQkClip = 22.627416997969522f;  // 16 * sqrt(2)
constexpr float kRelClip = 8.0f;
constexpr float kLogScaleFloor = 8192.0f;
constexpr float kLogScaleAlpha = 0.1f;
constexpr float kExpertScale = 8.0f;
constexpr float kExpertNormEps = 1e-20f;
constexpr float kSituBeta = 4.0f;
constexpr float kSituLinearBeta = 25.0f;
constexpr float kFinalSoftcap = 30.0f;

constexpr std::size_t kAttnPartialBytes = 8ULL * 1024 * 1024;
constexpr std::size_t kBlasWorkspaceBytes = 4ULL * 1024 * 1024;
constexpr std::size_t kRoutingMetaBytes = 2ULL * 1024 * 1024;
constexpr unsigned kMaxOutputChunks = 64;
constexpr unsigned kDecodeSwaSplits = 8u;
constexpr unsigned kDecodeFullSplits = 32u;

// GPU Q8_0 <-> FP16 KV mirror conversion kernels for fast sync_to_host / sync_from_host
// (eliminates ~1s single-threaded host conversion on 4K+ context checkpoint restores).
// Grid: n_rows blocks, Block: 256 threads (8 warps).
__global__ void inkling_kv_q8_to_fp16_kernel(
    const unsigned char* __restrict__ src_q8, __half* __restrict__ dst_fp16
) {
    const unsigned row = blockIdx.x;
    const unsigned char* row_p = src_q8 + std::size_t(row) * G::kv_q8_row_bytes;
    const auto* qs = reinterpret_cast<const signed char*>(row_p);
    const auto* sc = reinterpret_cast<const __half*>(row_p + G::kv_q8_scales_offset);
    __half* out = dst_fp16 + std::size_t(row) * G::n_embd_k_gqa;
    for (unsigned d = threadIdx.x; d < G::n_embd_k_gqa; d += 256u) {
        const float scale = __half2float(sc[d >> 5]);
        out[d] = __float2half_rn(scale * float(qs[d]));
    }
}

__global__ void inkling_kv_fp16_to_q8_kernel(
    const __half* __restrict__ src_fp16, unsigned char* __restrict__ dst_q8
) {
    const unsigned row = blockIdx.x;
    const unsigned warp = threadIdx.x >> 5;  // 0..7
    const unsigned lane = threadIdx.x & 31u;
    const __half* in = src_fp16 + std::size_t(row) * G::n_embd_k_gqa;
    unsigned char* row_p = dst_q8 + std::size_t(row) * G::kv_q8_row_bytes;
    auto* qs = reinterpret_cast<signed char*>(row_p);
    auto* sc = reinterpret_cast<__half*>(row_p + G::kv_q8_scales_offset);
    for (unsigned b = warp; b < G::n_kv_q8_blocks; b += 8u) {
        const unsigned d = b * 32u + lane;
        const float val = __half2float(in[d]);
        float amax = fabsf(val);
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int qv = __float2int_rn(val * inv_s);
        qv = max(-127, min(127, qv));
        qs[d] = static_cast<signed char>(qv);
        if (lane == 0u)
            sc[b] = __float2half_rn(scale);
    }
}

enum WeightKind : int {
    kWKindF32 = 0,
    kWKindQ8_0 = 1,
    kWKindIQ4_NL = 2,
};

struct alignas(4) Q8Block {
    float d;
    std::int32_t qs[8];  // 32 signed int8 packed as 8 int32 for __dp4a
};

static_assert(sizeof(Q8Block) == 36);

struct StepParams {
    unsigned position;
    unsigned
        sample_mode;  // 0 = greedy argmax, 1 = Gumbel-Max softmax(logits * inv_temp)
    float inv_temp;
    unsigned pad;
    std::uint64_t rng_seed;
};

static_assert(sizeof(StepParams) <= 64);

struct ArgmaxResult {
    unsigned token;
    unsigned nonfinite;
};

struct OutputChunkDesc {
    const unsigned char* qs;
    const __half* scales;
    unsigned first_row;
    unsigned row_count;
};

struct MatrixRef {
    const unsigned char* qs = nullptr;
    const __half* scales = nullptr;
    std::size_t qs_row_bytes = 0;
    unsigned in = 0;
    unsigned out = 0;
    WeightKind kind = kWKindF32;
};

inline std::size_t soa_qs_row_bytes(std::size_t in, WeightKind kind) {
    if (kind == kWKindF32)
        return in * sizeof(float);
    return (in / 32u) * (kind == kWKindIQ4_NL ? 16u : 32u);
}

inline std::size_t
soa_scales_offset(std::size_t rows, std::size_t in, WeightKind kind) {
    if (kind == kWKindF32)
        return 0;
    return rows * soa_qs_row_bytes(in, kind);
}

struct PhysLayerGpu {
    bool is_swa = false;
    bool has_attn_res = false;
    bool has_exp_bias = false;
    bool all_experts_resident = true;
    unsigned resident_expert_count = G::n_experts;

    // Device pointers into immutable layer_params / rel_biases allocations
    const float* attn_norm = nullptr;
    const float* attn_q_inp_norm = nullptr;
    const float* attn_k_inp_norm = nullptr;
    const float* attn_v_inp_norm = nullptr;
    const float* attn_q_clip = nullptr;
    const float* attn_rel_bias = nullptr;
    const float* attn_rel_clip = nullptr;
    const float* attn_k_conv[G::n_conv]{};
    const float* attn_v_conv[G::n_conv]{};
    const float* attn_post_conv[G::n_conv]{};
    const float* ffn_post_conv[G::n_conv]{};
    const float* attn_res_query = nullptr;
    const float* ffn_res_query = nullptr;
    const float* ffn_norm = nullptr;
    const float* ffn_exp_probs_b = nullptr;

    MatrixRef wq, wk, wv, wo, wgate, wrel, wsink;
    MatrixRef wk_conv_proj, wv_conv_proj;
    MatrixRef wffn_router;

    WeightKind gate_up_kind = kWKindIQ4_NL;
    WeightKind down_kind = kWKindIQ4_NL;
    std::size_t gate_up_qs_row_bytes = 0;
    std::size_t gate_up_scales_offset = 0;
    std::size_t down_qs_row_bytes = 0;
    std::size_t down_scales_offset = 0;
    mutable std::array<const unsigned char*, G::n_experts> gate_up_ptrs{};
    mutable std::array<const unsigned char*, G::n_experts> down_ptrs{};
    const unsigned char* const* d_gate_up_ptrs = nullptr;
    const unsigned char* const* d_down_ptrs = nullptr;
    // Per-layer routing frequency counters for hot-expert VRAM swapping on partial
    // hybrid layers (unused when all_experts_resident == true or resident_expert_count
    // == 0).
    mutable std::array<std::uint32_t, G::n_experts> expert_hits{};
    mutable std::uint32_t routing_tokens = 0;
};

struct LoopLayerGpu {
    const float* msg_query = nullptr;
    std::array<MatrixRef, G::loop_ctrl_count> ctrl_down{};
    std::array<MatrixRef, G::loop_ctrl_count> ctrl_gain{};
    std::array<MatrixRef, G::loop_ctrl_count> ctrl_forget{};
};

// Branchless register-resident IQ4_NL LUT (zero constant-cache serialization!).
// 16 signed int8 values packed into 4 uint32 immediates:
//   0..3:   -127, -104, -83, -65  -> 0xbfad9881u
//   4..7:    -49,  -35, -22, -10  -> 0xf6eaddcfu
//   8..11:     1,   13,  25,  38  -> 0x26190d01u
//   12..15:   53,   69,  89, 113  -> 0x71594535u
__device__ inline unsigned iq4nl_u8(unsigned idx) {
    const unsigned w0 = (idx & 4u) ? 0xf6eaddcfu : 0xbfad9881u;
    const unsigned w1 = (idx & 4u) ? 0x71594535u : 0x26190d01u;
    const unsigned w = (idx & 8u) ? w1 : w0;
    return (w >> ((idx & 3u) << 3)) & 0xffu;
}

__device__ inline float block_sum_256(float v, float* shared) {
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31u) == 0u)
        shared[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32u) {
        float acc = threadIdx.x < 8u ? shared[threadIdx.x] : 0.0f;
#pragma unroll
        for (unsigned off = 4; off; off >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (threadIdx.x == 0u)
            shared[0] = acc;
    }
    __syncthreads();
    return shared[0];
}

__device__ inline float block_sum_128(float v, float* shared) {
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31u) == 0u)
        shared[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32u) {
        float acc = threadIdx.x < 4u ? shared[threadIdx.x] : 0.0f;
#pragma unroll
        for (unsigned off = 2; off; off >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (threadIdx.x == 0u)
            shared[0] = acc;
    }
    __syncthreads();
    return shared[0];
}

// ============================================================================
// Weight SoA repacking, validation & FP16 dequantization kernels
// ============================================================================

// Validates weight finiteness and (for IQ4_NL / Q8_0) repacks AoS blocks into
// 16B/32B-aligned SoA layout: [all contiguous qs] ++ [all contiguous __half scales].
__global__ void inkling_repack_soa_validate_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    std::size_t count,
    int kind,
    unsigned* __restrict__ status
) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    if (kind == kWKindF32) {
        const float v = reinterpret_cast<const float*>(src)[i];
        if (!isfinite(v))
            atomicOr(status, 1U);
    } else if (kind == kWKindIQ4_NL) {
        const unsigned char* blk = src + i * 18;
        const unsigned short bits = *reinterpret_cast<const unsigned short*>(blk);
        const __half h = __ushort_as_half(bits);
        if (!isfinite(__half2float(h)))
            atomicOr(status, 1U);
        dst_scales[i] = h;
        const auto* p = reinterpret_cast<const unsigned short*>(blk + 2);
        reinterpret_cast<uint4*>(dst_qs)[i] = make_uint4(
            unsigned(p[0]) | (unsigned(p[1]) << 16),
            unsigned(p[2]) | (unsigned(p[3]) << 16),
            unsigned(p[4]) | (unsigned(p[5]) << 16),
            unsigned(p[6]) | (unsigned(p[7]) << 16)
        );
    } else {
        // Q8_0: 2B half scale + 32B signed int8 qs -> 32B-aligned qs + contiguous half
        // scales
        const unsigned char* blk = src + i * 34;
        const unsigned short bits = *reinterpret_cast<const unsigned short*>(blk);
        const __half h = __ushort_as_half(bits);
        if (!isfinite(__half2float(h)))
            atomicOr(status, 1U);
        dst_scales[i] = h;
        const auto* p = reinterpret_cast<const unsigned short*>(blk + 2);
        auto* out4 = reinterpret_cast<uint4*>(dst_qs) + i * 2;
        out4[0] = make_uint4(
            unsigned(p[0]) | (unsigned(p[1]) << 16),
            unsigned(p[2]) | (unsigned(p[3]) << 16),
            unsigned(p[4]) | (unsigned(p[5]) << 16),
            unsigned(p[6]) | (unsigned(p[7]) << 16)
        );
        out4[1] = make_uint4(
            unsigned(p[8]) | (unsigned(p[9]) << 16),
            unsigned(p[10]) | (unsigned(p[11]) << 16),
            unsigned(p[12]) | (unsigned(p[13]) << 16),
            unsigned(p[14]) | (unsigned(p[15]) << 16)
        );
    }
}

__global__ void inkling_f32_to_fp16_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, std::size_t count
) {
    const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = __float2half_rn(src[i]);
}

__global__ void inkling_add_vec_kernel(
    float* __restrict__ dst, const float* __restrict__ src, unsigned n
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] += src[i];
}

// Dequantizes SoA packed weights [out, in] into __half [out, in] for FP16 Tensor Core
// GEMM. One warp (32 lanes) per 32-element quant block -> 8 blocks per 256-thread CTA.
template <int Kind>
__global__ void inkling_dequant_fp16_kernel(
    const unsigned char* __restrict__ qs,
    const __half* __restrict__ scales,
    __half* __restrict__ out,
    std::size_t total_blocks
) {
    const std::size_t blk_idx =
        (std::size_t(blockIdx.x) * (blockDim.x / 32u)) + (threadIdx.x >> 5);
    if (blk_idx >= total_blocks)
        return;
    const unsigned lane = threadIdx.x & 31u;
    if constexpr (Kind == kWKindF32) {
        const auto* f = reinterpret_cast<const float*>(qs) + blk_idx * 32 + lane;
        out[blk_idx * 32 + lane] = __float2half_rn(*f);
    } else if constexpr (Kind == kWKindQ8_0) {
        const float d = __half2float(scales[blk_idx]);
        const signed char q = static_cast<signed char>(qs[blk_idx * 32 + lane]);
        out[blk_idx * 32 + lane] = __float2half_rn(d * float(q));
    } else {
        // IQ4_NL SoA: 16B nibbles (low = 0..15, high = 16..31) + contiguous half scales
        const float d = __half2float(scales[blk_idx]);
        const unsigned byte = qs[blk_idx * 16 + (lane & 15u)];
        const unsigned idx = (lane < 16u) ? (byte & 15u) : (byte >> 4);
        out[blk_idx * 32 + lane] =
            __float2half_rn(d * float(static_cast<signed char>(iq4nl_u8(idx))));
    }
}

// ============================================================================
// Q8 input quantization + __dp4a GEMV & fused decode projection kernels
// ============================================================================

// One warp per 32-element block; 8 blocks per 256-thread CTA.
__global__ void inkling_quantize_q8_kernel(
    const float* __restrict__ src, Q8Block* __restrict__ dst, std::size_t total_blocks
) {
    const std::size_t blk_idx =
        (std::size_t(blockIdx.x) * (blockDim.x / 32u)) + (threadIdx.x >> 5);
    if (blk_idx >= total_blocks)
        return;
    const unsigned lane = threadIdx.x & 31u;
    const float v = src[blk_idx * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
    const unsigned byte_val = static_cast<unsigned>(qi) & 0xffu;
    // Pack 4 consecutive lanes into one int32 in lane (4*k)
    const unsigned b1 = __shfl_down_sync(0xffffffffu, byte_val, 1);
    const unsigned b2 = __shfl_down_sync(0xffffffffu, byte_val, 2);
    const unsigned b3 = __shfl_down_sync(0xffffffffu, byte_val, 3);
    if (lane == 0u)
        dst[blk_idx].d = d;
    if ((lane & 3u) == 0u) {
        const std::int32_t packed =
            static_cast<std::int32_t>(byte_val | (b1 << 8) | (b2 << 16) | (b3 << 24));
        dst[blk_idx].qs[lane >> 2] = packed;
    }
}

// Unpacks the low nibbles of 4 packed bytes into 4 signed int8 IQ4_NL LUT values
// via hardware PRMT (9 ALU ops for 4 weights vs ~40 for scalar nibble switches).
__device__ inline int32_t iq4nl_unpack4(unsigned p) {
    const unsigned q = p & 0x07070707u;
    const unsigned t = q | (q >> 4);
    const unsigned sel = (t & 0x00ffu) | ((t >> 8) & 0xff00u);
    const unsigned lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, sel);
    const unsigned hi = __byte_perm(0x26190d01u, 0x71594535u, sel);
    const unsigned mask = ((p & 0x08080808u) >> 3) * 0xffu;
    return static_cast<int32_t>((lo & ~mask) | (hi & mask));
}

// 4-lane-per-block coalesced SoA IQ4_NL quarter-block loader:
// Single 32-bit aligned LDG.32 per lane -> 16 contiguous bytes across 4 lanes!
__device__ inline float load_iq4nl_soa_quarter(
    const unsigned char* qs_row,
    const __half* sc_row,
    unsigned b,
    unsigned sub,
    int32_t& w_lo,
    int32_t& w_hi
) {
    const float d = __half2float(sc_row[b]);
    const unsigned p = reinterpret_cast<const unsigned*>(qs_row)[b * 4u + sub];
    w_lo = iq4nl_unpack4(p);
    w_hi = iq4nl_unpack4(p >> 4);
    return d;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// INT8 Tensor Core m16n8k32 multiply-accumulate (zero-initialized accumulator
// per 32-element quantized block so block scales apply exactly in FP32).
__device__ inline void mma_m16n8k32_s8(
    int32_t& d0,
    int32_t& d1,
    int32_t& d2,
    int32_t& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0, %1, %2, %3}, "
                 "{%4, %5, %6, %7}, "
                 "{%8, %9}, "
                 "{%10, %11, %12, %13};\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0),
                   "r"(a1),
                   "r"(a2),
                   "r"(a3),
                   "r"(b0),
                   "r"(b1),
                   "r"(0),
                   "r"(0),
                   "r"(0),
                   "r"(0));
}

__device__ inline uint32_t smem_u32_ptr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ inline void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    const uint32_t addr = smem_u32_ptr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ inline void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = smem_u32_ptr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ inline void
ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = smem_u32_ptr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ inline void mma_m16n8k16_f16_f32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, "
                 "{%4, %5, %6, %7}, "
                 "{%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// 4-lane-per-block coalesced SoA Q8_0 quarter-block loader:
// Single 64-bit aligned LDG.64 per lane -> 32 contiguous bytes across 4 lanes!
__device__ inline float load_q8_0_soa_quarter(
    const unsigned char* qs_row,
    const __half* sc_row,
    unsigned b,
    unsigned sub,
    int32_t& w0,
    int32_t& w1
) {
    const float d = __half2float(sc_row[b]);
    const uint2 p = reinterpret_cast<const uint2*>(qs_row)[b * 4u + sub];
    w0 = static_cast<int32_t>(p.x);
    w1 = static_cast<int32_t>(p.y);
    return d;
}

// Warp-local 32-element Q8_0 quantization & store (32 contiguous lanes -> 1 Q8Block).
__device__ inline void warp_quantize_q8_store(float v, Q8Block* dst_blk) {
    const unsigned lane = threadIdx.x & 31u;
    float amax = fabsf(v);
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
    const unsigned byte_val = static_cast<unsigned>(qi) & 0xffu;
    const unsigned b1 = __shfl_down_sync(0xffffffffu, byte_val, 1);
    const unsigned b2 = __shfl_down_sync(0xffffffffu, byte_val, 2);
    const unsigned b3 = __shfl_down_sync(0xffffffffu, byte_val, 3);
    if (lane == 0u)
        dst_blk->d = d;
    if ((lane & 3u) == 0u) {
        dst_blk->qs[lane >> 2] =
            static_cast<std::int32_t>(byte_val | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

// 1-lane-per-block LDG.128 (uint4) IQ4_NL dot product against 1 Q8Block:
// 16-byte coalesced load + 8 hardware PRMT unpacks + 8 __dp4a + 1 FP32 scale!
__device__ inline float iq4nl_dot_q8_blk(
    const unsigned char* qs_row, const __half* sc_row, unsigned b, const Q8Block& xb
) {
    const uint4 v = reinterpret_cast<const uint4*>(qs_row)[b];
    const float wd = __half2float(sc_row[b]);
    int32_t acc = __dp4a(iq4nl_unpack4(v.x), xb.qs[0], 0);
    acc = __dp4a(iq4nl_unpack4(v.x >> 4), xb.qs[4], acc);
    acc = __dp4a(iq4nl_unpack4(v.y), xb.qs[1], acc);
    acc = __dp4a(iq4nl_unpack4(v.y >> 4), xb.qs[5], acc);
    acc = __dp4a(iq4nl_unpack4(v.z), xb.qs[2], acc);
    acc = __dp4a(iq4nl_unpack4(v.z >> 4), xb.qs[6], acc);
    acc = __dp4a(iq4nl_unpack4(v.w), xb.qs[3], acc);
    acc = __dp4a(iq4nl_unpack4(v.w >> 4), xb.qs[7], acc);
    return (wd * xb.d) * float(acc);
}

// 1-lane-per-block LDG.128x2 (uint4) Q8_0 dot product against 1 Q8Block.
__device__ inline float q8_0_dot_q8_blk(
    const unsigned char* qs_row, const __half* sc_row, unsigned b, const Q8Block& xb
) {
    const auto* q4 = reinterpret_cast<const uint4*>(qs_row);
    const uint4 v0 = q4[b * 2u];
    const uint4 v1 = q4[b * 2u + 1u];
    const float wd = __half2float(sc_row[b]);
    int32_t acc = __dp4a(static_cast<int32_t>(v0.x), xb.qs[0], 0);
    acc = __dp4a(static_cast<int32_t>(v0.y), xb.qs[1], acc);
    acc = __dp4a(static_cast<int32_t>(v0.z), xb.qs[2], acc);
    acc = __dp4a(static_cast<int32_t>(v0.w), xb.qs[3], acc);
    acc = __dp4a(static_cast<int32_t>(v1.x), xb.qs[4], acc);
    acc = __dp4a(static_cast<int32_t>(v1.y), xb.qs[5], acc);
    acc = __dp4a(static_cast<int32_t>(v1.z), xb.qs[6], acc);
    acc = __dp4a(static_cast<int32_t>(v1.w), xb.qs[7], acc);
    return (wd * xb.d) * float(acc);
}

// Cache-streaming (LDG.CS) variants for 1-shot weights (e.g. 490 MB output.weight)
// so reading the LM head never evicts hot KV/looped-core weights from L2 cache.
__device__ inline float iq4nl_dot_q8_blk_cs(
    const unsigned char* qs_row, const __half* sc_row, unsigned b, const Q8Block& xb
) {
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(qs_row) + b);
    const float wd = __half2float(__ldcs(sc_row + b));
    int32_t acc = __dp4a(iq4nl_unpack4(v.x), xb.qs[0], 0);
    acc = __dp4a(iq4nl_unpack4(v.x >> 4), xb.qs[4], acc);
    acc = __dp4a(iq4nl_unpack4(v.y), xb.qs[1], acc);
    acc = __dp4a(iq4nl_unpack4(v.y >> 4), xb.qs[5], acc);
    acc = __dp4a(iq4nl_unpack4(v.z), xb.qs[2], acc);
    acc = __dp4a(iq4nl_unpack4(v.z >> 4), xb.qs[6], acc);
    acc = __dp4a(iq4nl_unpack4(v.w), xb.qs[3], acc);
    acc = __dp4a(iq4nl_unpack4(v.w >> 4), xb.qs[7], acc);
    return (wd * xb.d) * float(acc);
}

__device__ inline float q8_0_dot_q8_blk_cs(
    const unsigned char* qs_row, const __half* sc_row, unsigned b, const Q8Block& xb
) {
    const auto* q4 = reinterpret_cast<const uint4*>(qs_row);
    const uint4 v0 = __ldcs(q4 + b * 2u);
    const uint4 v1 = __ldcs(q4 + b * 2u + 1u);
    const float wd = __half2float(__ldcs(sc_row + b));
    int32_t acc = __dp4a(static_cast<int32_t>(v0.x), xb.qs[0], 0);
    acc = __dp4a(static_cast<int32_t>(v0.y), xb.qs[1], acc);
    acc = __dp4a(static_cast<int32_t>(v0.z), xb.qs[2], acc);
    acc = __dp4a(static_cast<int32_t>(v0.w), xb.qs[3], acc);
    acc = __dp4a(static_cast<int32_t>(v1.x), xb.qs[4], acc);
    acc = __dp4a(static_cast<int32_t>(v1.y), xb.qs[5], acc);
    acc = __dp4a(static_cast<int32_t>(v1.z), xb.qs[6], acc);
    acc = __dp4a(static_cast<int32_t>(v1.w), xb.qs[7], acc);
    return (wd * xb.d) * float(acc);
}

// Cooperatively loads `n_blocks` Q8Blocks into shared memory (9 int32/block).
__device__ inline void
load_q8_shared(const Q8Block* __restrict__ src, Q8Block* dst, unsigned n_blocks) {
    const auto* s = reinterpret_cast<const std::int32_t*>(src);
    auto* d = reinterpret_cast<std::int32_t*>(dst);
    const unsigned total_words = n_blocks * (sizeof(Q8Block) / sizeof(std::int32_t));
    for (unsigned i = threadIdx.x; i < total_words; i += blockDim.x)
        d[i] = s[i];
    __syncthreads();
}

// Single-row or small-multi-row (1..15) matvec on aligned SoA weights:
// 1 warp per output column, 4 warps/CTA (128 threads -> 2x SM occupancy).
template <int Kind, unsigned MaxRows>
__global__ void inkling_matvec_kernel(
    const unsigned char* __restrict__ qs,
    const __half* __restrict__ scales,
    const Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    float* __restrict__ out,
    std::size_t qs_row_bytes,
    unsigned in_dim,
    unsigned out_dim,
    unsigned rows
) {
    __shared__ Q8Block s_x[MaxRows == 1 && Kind != kWKindF32 ? 144 : 1];
    const unsigned n_blocks = in_dim >> 5;
    if constexpr (MaxRows == 1 && Kind != kWKindF32) {
        if (n_blocks <= 144u)
            load_q8_shared(x_q8, s_x, n_blocks);
    }

    const unsigned col = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (col >= out_dim)
        return;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned char* wrow = qs + std::size_t(col) * qs_row_bytes;
    float sums[MaxRows];
#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r)
        sums[r] = 0.0f;

    if constexpr (Kind == kWKindF32) {
        const auto* wf = reinterpret_cast<const float4*>(wrow);
        const unsigned n_vec = in_dim >> 2;
        for (unsigned v = lane; v < n_vec; v += 32u) {
            const float4 w = wf[v];
#pragma unroll
            for (unsigned r = 0; r < MaxRows; ++r) {
                if (MaxRows == 1 || r < rows) {
                    const float4 x = reinterpret_cast<const float4*>(
                        x_f32 + std::size_t(r) * in_dim
                    )[v];
                    sums[r] = fmaf(
                        w.x,
                        x.x,
                        fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, sums[r])))
                    );
                }
            }
        }
    } else {
        const __half* sc_row = scales + std::size_t(col) * n_blocks;
        const Q8Block* x_src = (MaxRows == 1 && n_blocks <= 144u)
                                   ? static_cast<const Q8Block*>(s_x)
                                   : x_q8;
        if (n_blocks >= 32u) {
            for (unsigned b = lane; b < n_blocks; b += 32u) {
                const float wd = __half2float(sc_row[b]);
                if constexpr (Kind == kWKindIQ4_NL) {
                    const uint4 v = reinterpret_cast<const uint4*>(wrow)[b];
                    const int32_t wl0 = iq4nl_unpack4(v.x);
                    const int32_t wl1 = iq4nl_unpack4(v.y);
                    const int32_t wl2 = iq4nl_unpack4(v.z);
                    const int32_t wl3 = iq4nl_unpack4(v.w);
                    const int32_t wh0 = iq4nl_unpack4(v.x >> 4);
                    const int32_t wh1 = iq4nl_unpack4(v.y >> 4);
                    const int32_t wh2 = iq4nl_unpack4(v.z >> 4);
                    const int32_t wh3 = iq4nl_unpack4(v.w >> 4);
#pragma unroll
                    for (unsigned r = 0; r < MaxRows; ++r) {
                        if (MaxRows == 1 || r < rows) {
                            const Q8Block& xb = x_src[std::size_t(r) * n_blocks + b];
                            int32_t acc = __dp4a(wl0, xb.qs[0], 0);
                            acc = __dp4a(wh0, xb.qs[4], acc);
                            acc = __dp4a(wl1, xb.qs[1], acc);
                            acc = __dp4a(wh1, xb.qs[5], acc);
                            acc = __dp4a(wl2, xb.qs[2], acc);
                            acc = __dp4a(wh2, xb.qs[6], acc);
                            acc = __dp4a(wl3, xb.qs[3], acc);
                            acc = __dp4a(wh3, xb.qs[7], acc);
                            sums[r] += (wd * xb.d) * float(acc);
                        }
                    }
                } else {
                    const auto* q4 = reinterpret_cast<const uint4*>(wrow);
                    const uint4 v0 = q4[b * 2u];
                    const uint4 v1 = q4[b * 2u + 1u];
#pragma unroll
                    for (unsigned r = 0; r < MaxRows; ++r) {
                        if (MaxRows == 1 || r < rows) {
                            const Q8Block& xb = x_src[std::size_t(r) * n_blocks + b];
                            int32_t acc =
                                __dp4a(static_cast<int32_t>(v0.x), xb.qs[0], 0);
                            acc = __dp4a(static_cast<int32_t>(v0.y), xb.qs[1], acc);
                            acc = __dp4a(static_cast<int32_t>(v0.z), xb.qs[2], acc);
                            acc = __dp4a(static_cast<int32_t>(v0.w), xb.qs[3], acc);
                            acc = __dp4a(static_cast<int32_t>(v1.x), xb.qs[4], acc);
                            acc = __dp4a(static_cast<int32_t>(v1.y), xb.qs[5], acc);
                            acc = __dp4a(static_cast<int32_t>(v1.z), xb.qs[6], acc);
                            acc = __dp4a(static_cast<int32_t>(v1.w), xb.qs[7], acc);
                            sums[r] += (wd * xb.d) * float(acc);
                        }
                    }
                }
            }
        } else {
            const unsigned grp = lane >> 2;  // 0..7
            const unsigned sub = lane & 3u;  // 0..3
            for (unsigned b = grp; b < n_blocks; b += 8u) {
                int32_t w0, w1;
                const float wd =
                    (Kind == kWKindIQ4_NL)
                        ? load_iq4nl_soa_quarter(wrow, sc_row, b, sub, w0, w1)
                        : load_q8_0_soa_quarter(wrow, sc_row, b, sub, w0, w1);
#pragma unroll
                for (unsigned r = 0; r < MaxRows; ++r) {
                    if (MaxRows == 1 || r < rows) {
                        const Q8Block& xb = x_src[std::size_t(r) * n_blocks + b];
                        int32_t acc;
                        if constexpr (Kind == kWKindIQ4_NL) {
                            acc = __dp4a(w0, xb.qs[sub], 0);
                            acc = __dp4a(w1, xb.qs[sub + 4u], acc);
                        } else {
                            acc = __dp4a(w0, xb.qs[sub * 2u], 0);
                            acc = __dp4a(w1, xb.qs[sub * 2u + 1u], acc);
                        }
                        sums[r] = fmaf(wd * xb.d, float(acc), sums[r]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r) {
        if (MaxRows > 1 && r >= rows)
            break;
        float s = sums[r];
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0u)
            out[std::size_t(r) * out_dim + col] = s;
    }
}

struct DecodeProjEntry {
    const unsigned char* qs;
    const __half* scales;
    float* out;
    std::size_t qs_row_bytes;
    unsigned out_dim;
    unsigned col_offset;
    int kind;
    unsigned x_slot;
};

struct FusedDecodeProjArgs {
    DecodeProjEntry entries[8];
    const Q8Block* x_q8[3];
    const float* x_f32[3];
    unsigned count;
    unsigned n_inputs;
    unsigned in_dim;
    unsigned total_cols;
};

// Fused multi-matrix single-row decode projection megakernel:
// Projects up to 8 matrices across 1..3 input vectors (e.g.
// Q/R/sink/gate/K/k_dyn/V/v_dyn) in ONE launch using LDG.128 (uint4) 1-lane-per-block
// IQ4_NL/Q8_0 dot products.
__global__ void inkling_fused_decode_proj_kernel(FusedDecodeProjArgs args) {
    __shared__ Q8Block s_x[216];
    const unsigned n_blocks = args.in_dim >> 5;
    const bool use_smem = (args.n_inputs * n_blocks <= 216u);
    if (use_smem) {
#pragma unroll
        for (unsigned inp = 0u; inp < 3u; ++inp) {
            if (inp < args.n_inputs && args.x_q8[inp]) {
                const auto* s = reinterpret_cast<const std::int32_t*>(args.x_q8[inp]);
                auto* d = reinterpret_cast<std::int32_t*>(s_x + inp * n_blocks);
                const unsigned total_words =
                    n_blocks * (sizeof(Q8Block) / sizeof(std::int32_t));
                for (unsigned i = threadIdx.x; i < total_words; i += blockDim.x)
                    d[i] = s[i];
            }
        }
        __syncthreads();
    }

    const unsigned pair_col = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    if (pair_col >= args.total_cols)
        return;

    DecodeProjEntry e = args.entries[0];
#pragma unroll
    for (unsigned i = 1u; i < 8u; ++i) {
        if (i < args.count && pair_col >= args.entries[i].col_offset)
            e = args.entries[i];
    }
    const unsigned col0 = pair_col - e.col_offset;
    const bool has1 = (col0 + 1u) < e.out_dim;
    const unsigned lane = threadIdx.x & 31u;
    float sum0 = 0.0f, sum1 = 0.0f;
    float tail_sum = 0.0f;
    bool has_grouped_tail = false;

    const float* x_f32_ptr = (e.x_slot == 0u)
                                 ? args.x_f32[0]
                                 : ((e.x_slot == 1u) ? args.x_f32[1] : args.x_f32[2]);
    const Q8Block* x_q8_ptr = (e.x_slot == 0u)
                                  ? args.x_q8[0]
                                  : ((e.x_slot == 1u) ? args.x_q8[1] : args.x_q8[2]);

    if (e.kind == kWKindF32) {
        const auto* xf = reinterpret_cast<const float4*>(x_f32_ptr);
        const unsigned n_vec = args.in_dim >> 2;
        const auto* w0 =
            reinterpret_cast<const float4*>(e.qs + std::size_t(col0) * e.qs_row_bytes);
        const auto* w1 = has1 ? reinterpret_cast<const float4*>(
                                    e.qs + std::size_t(col0 + 1u) * e.qs_row_bytes
                                )
                              : nullptr;
        for (unsigned v = lane; v < n_vec; v += 32u) {
            const float4 x = xf[v];
            const float4 a0 = w0[v];
            sum0 = fmaf(
                a0.x, x.x, fmaf(a0.y, x.y, fmaf(a0.z, x.z, fmaf(a0.w, x.w, sum0)))
            );
            if (w1) {
                const float4 a1 = w1[v];
                sum1 = fmaf(
                    a1.x, x.x, fmaf(a1.y, x.y, fmaf(a1.z, x.z, fmaf(a1.w, x.w, sum1)))
                );
            }
        }
    } else {
        const Q8Block* x_src = use_smem ? (s_x + e.x_slot * n_blocks) : x_q8_ptr;
        const unsigned char* w0 = e.qs + std::size_t(col0) * e.qs_row_bytes;
        const __half* s0 = e.scales + std::size_t(col0) * n_blocks;
        const unsigned char* w1 =
            has1 ? (e.qs + std::size_t(col0 + 1u) * e.qs_row_bytes) : nullptr;
        const __half* s1 =
            has1 ? (e.scales + std::size_t(col0 + 1u) * n_blocks) : nullptr;
        if (n_blocks == 72u && has1) {
            // 2 cols/warp for n_embd=2304 (72 blocks = 32 + 32 + 8): zero stack, low
            // registers, 2x s_x reuse, and 16-lane grouped tail pass across both cols.
            has_grouped_tail = true;
            if (e.kind == kWKindIQ4_NL) {
                const Q8Block xb0 = x_src[lane];
                sum0 = iq4nl_dot_q8_blk(w0, s0, lane, xb0);
                sum1 = iq4nl_dot_q8_blk(w1, s1, lane, xb0);
                const Q8Block xb1 = x_src[32u + lane];
                sum0 += iq4nl_dot_q8_blk(w0, s0, 32u + lane, xb1);
                sum1 += iq4nl_dot_q8_blk(w1, s1, 32u + lane, xb1);
                if (lane < 16u) {
                    const bool is1 = (lane >= 8u);
                    const unsigned bt = 64u + (lane & 7u);
                    tail_sum =
                        iq4nl_dot_q8_blk(is1 ? w1 : w0, is1 ? s1 : s0, bt, x_src[bt]);
                }
            } else {
                const Q8Block xb0 = x_src[lane];
                sum0 = q8_0_dot_q8_blk(w0, s0, lane, xb0);
                sum1 = q8_0_dot_q8_blk(w1, s1, lane, xb0);
                const Q8Block xb1 = x_src[32u + lane];
                sum0 += q8_0_dot_q8_blk(w0, s0, 32u + lane, xb1);
                sum1 += q8_0_dot_q8_blk(w1, s1, 32u + lane, xb1);
                if (lane < 16u) {
                    const bool is1 = (lane >= 8u);
                    const unsigned bt = 64u + (lane & 7u);
                    tail_sum =
                        q8_0_dot_q8_blk(is1 ? w1 : w0, is1 ? s1 : s0, bt, x_src[bt]);
                }
            }
#pragma unroll
            for (unsigned off = 4; off; off >>= 1)
                tail_sum += __shfl_down_sync(0xffffffffu, tail_sum, off);
        } else if (n_blocks >= 32u) {
            for (unsigned b = lane; b < n_blocks; b += 32u) {
                const Q8Block xb = x_src[b];
                sum0 += (e.kind == kWKindIQ4_NL) ? iq4nl_dot_q8_blk(w0, s0, b, xb)
                                                 : q8_0_dot_q8_blk(w0, s0, b, xb);
                if (w1) {
                    sum1 += (e.kind == kWKindIQ4_NL) ? iq4nl_dot_q8_blk(w1, s1, b, xb)
                                                     : q8_0_dot_q8_blk(w1, s1, b, xb);
                }
            }
        } else {
            const unsigned grp = lane >> 2;
            const unsigned sub = lane & 3u;
            for (unsigned b = grp; b < n_blocks; b += 8u) {
                const Q8Block xb = x_src[b];
                auto eval_row = [&](const unsigned char* wr,
                                    const __half* sr) -> float {
                    int32_t rw0, rw1;
                    const float wd =
                        (e.kind == kWKindIQ4_NL)
                            ? load_iq4nl_soa_quarter(wr, sr, b, sub, rw0, rw1)
                            : load_q8_0_soa_quarter(wr, sr, b, sub, rw0, rw1);
                    int32_t acc_i;
                    if (e.kind == kWKindIQ4_NL) {
                        acc_i = __dp4a(rw0, xb.qs[sub], 0);
                        acc_i = __dp4a(rw1, xb.qs[sub + 4u], acc_i);
                    } else {
                        acc_i = __dp4a(rw0, xb.qs[sub * 2u], 0);
                        acc_i = __dp4a(rw1, xb.qs[sub * 2u + 1u], acc_i);
                    }
                    return wd * xb.d * float(acc_i);
                };
                sum0 += eval_row(w0, s0);
                if (w1)
                    sum1 += eval_row(w1, s1);
            }
        }
    }

#pragma unroll
    for (unsigned off = 16; off; off >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, off);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, off);
    }
    if (has_grouped_tail) {
        const float t0 = __shfl_sync(0xffffffffu, tail_sum, 0u);
        const float t1 = __shfl_sync(0xffffffffu, tail_sum, 8u);
        if (lane == 0u) {
            sum0 += t0;
            sum1 += t1;
        }
    }
    if (lane == 0u) {
        e.out[col0] = sum0;
        if (has1)
            e.out[col0 + 1u] = sum1;
    }
}

// Fused multi-matrix small-batch (2 <= rows <= 8) projection megakernel:
// Projects up to 8 matrices across 1..3 input tensors in ONE launch, reading
// each packed weight block ONCE via LDG.128 across all `rows` tokens!
// Grid: (total_cols + 3) / 4, Block: 128 threads (4 warps = 4 cols).
__global__ void
inkling_fused_verify_proj_kernel(FusedDecodeProjArgs args, unsigned rows) {
    const unsigned col = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (col >= args.total_cols)
        return;

    DecodeProjEntry e = args.entries[0];
#pragma unroll
    for (unsigned i = 1u; i < 8u; ++i) {
        if (i < args.count && col >= args.entries[i].col_offset)
            e = args.entries[i];
    }
    const unsigned c = col - e.col_offset;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned n_blocks = args.in_dim >> 5;

    const float* x_f32_ptr = (e.x_slot == 0u)
                                 ? args.x_f32[0]
                                 : ((e.x_slot == 1u) ? args.x_f32[1] : args.x_f32[2]);
    const Q8Block* x_q8_ptr = (e.x_slot == 0u)
                                  ? args.x_q8[0]
                                  : ((e.x_slot == 1u) ? args.x_q8[1] : args.x_q8[2]);

    float sum[8];
#pragma unroll
    for (unsigned r = 0u; r < 8u; ++r)
        sum[r] = 0.0f;

    if (e.kind == kWKindF32) {
        const auto* w =
            reinterpret_cast<const float4*>(e.qs + std::size_t(c) * e.qs_row_bytes);
        const unsigned n_vec = args.in_dim >> 2;
        for (unsigned v = lane; v < n_vec; v += 32u) {
            const float4 a = __ldcs(w + v);
            for (unsigned r = 0u; r < rows; ++r) {
                const float4 x = reinterpret_cast<const float4*>(
                    x_f32_ptr + std::size_t(r) * args.in_dim
                )[v];
                sum[r] = fmaf(
                    a.x, x.x, fmaf(a.y, x.y, fmaf(a.z, x.z, fmaf(a.w, x.w, sum[r])))
                );
            }
        }
    } else if (e.kind == kWKindIQ4_NL) {
        const unsigned char* wrow = e.qs + std::size_t(c) * e.qs_row_bytes;
        const __half* sc = e.scales + std::size_t(c) * n_blocks;
        for (unsigned b = lane; b < n_blocks; b += 32u) {
            const float wd = __half2float(__ldcs(sc + b));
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
                const Q8Block& xb = x_q8_ptr[std::size_t(r) * n_blocks + b];
                int32_t a = __dp4a(wl0, xb.qs[0], 0);
                a = __dp4a(wh0, xb.qs[4], a);
                a = __dp4a(wl1, xb.qs[1], a);
                a = __dp4a(wh1, xb.qs[5], a);
                a = __dp4a(wl2, xb.qs[2], a);
                a = __dp4a(wh2, xb.qs[6], a);
                a = __dp4a(wl3, xb.qs[3], a);
                a = __dp4a(wh3, xb.qs[7], a);
                sum[r] += (wd * xb.d) * float(a);
            }
        }
    } else {
        const unsigned char* wrow = e.qs + std::size_t(c) * e.qs_row_bytes;
        const __half* sc = e.scales + std::size_t(c) * n_blocks;
        for (unsigned b = lane; b < n_blocks; b += 32u) {
            const float wd = __half2float(__ldcs(sc + b));
            const uint4 v0 = __ldcs(reinterpret_cast<const uint4*>(wrow) + b * 2u);
            const uint4 v1 = __ldcs(reinterpret_cast<const uint4*>(wrow) + b * 2u + 1u);
            for (unsigned r = 0u; r < rows; ++r) {
                const Q8Block& xb = x_q8_ptr[std::size_t(r) * n_blocks + b];
                int32_t a = __dp4a(static_cast<int32_t>(v0.x), xb.qs[0], 0);
                a = __dp4a(static_cast<int32_t>(v0.y), xb.qs[1], a);
                a = __dp4a(static_cast<int32_t>(v0.z), xb.qs[2], a);
                a = __dp4a(static_cast<int32_t>(v0.w), xb.qs[3], a);
                a = __dp4a(static_cast<int32_t>(v1.x), xb.qs[4], a);
                a = __dp4a(static_cast<int32_t>(v1.y), xb.qs[5], a);
                a = __dp4a(static_cast<int32_t>(v1.z), xb.qs[6], a);
                a = __dp4a(static_cast<int32_t>(v1.w), xb.qs[7], a);
                sum[r] += (wd * xb.d) * float(a);
            }
        }
    }

    for (unsigned r = 0u; r < rows; ++r) {
        float acc = sum[r];
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0u)
            e.out[std::size_t(r) * e.out_dim + c] = acc;
    }
}

// Fused decode wo (2304 x 3072) + attn_post_conv (+ optional residual add or
// 6-layer block push). 2 cols/warp (8 cols/CTA) for 2x LDG.128 ILP and 2x s_x reuse.
template <int Kind>
__global__ void inkling_wo_postconv_decode_kernel(
    const unsigned char* __restrict__ qs,
    const __half* __restrict__ scales,
    const Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    std::size_t qs_row_bytes,
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const float* __restrict__ w3,
    float* __restrict__ conv_state,
    const float* __restrict__ cur_in,
    float* __restrict__ block_push_dst,  // non-null when ip % 6 == 0
    float* __restrict__ ffn_inp,
    float post_conv_scale
) {
    constexpr unsigned n_blocks = G::n_embd_q >> 5;
    __shared__ Q8Block s_x[Kind != kWKindF32 ? n_blocks : 1];
    if constexpr (Kind != kWKindF32)
        load_q8_shared(x_q8, s_x, n_blocks);

    const unsigned col0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    if (col0 >= G::n_embd)
        return;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned char* wrow0 = qs + std::size_t(col0) * qs_row_bytes;
    const unsigned char* wrow1 = qs + std::size_t(col0 + 1u) * qs_row_bytes;
    float sum0 = 0.0f, sum1 = 0.0f;
    if constexpr (Kind == kWKindF32) {
        const auto* wf0 = reinterpret_cast<const float4*>(wrow0);
        const auto* wf1 = reinterpret_cast<const float4*>(wrow1);
        const auto* xf = reinterpret_cast<const float4*>(x_f32);
        for (unsigned v = lane; v < (G::n_embd_q >> 2); v += 32u) {
            const float4 x = xf[v], wa = wf0[v], wb = wf1[v];
            sum0 = fmaf(
                wa.x, x.x, fmaf(wa.y, x.y, fmaf(wa.z, x.z, fmaf(wa.w, x.w, sum0)))
            );
            sum1 = fmaf(
                wb.x, x.x, fmaf(wb.y, x.y, fmaf(wb.z, x.z, fmaf(wb.w, x.w, sum1)))
            );
        }
    } else {
        const __half* sc0 = scales + std::size_t(col0) * n_blocks;
        const __half* sc1 = scales + std::size_t(col0 + 1u) * n_blocks;
#pragma unroll
        for (unsigned b = lane; b < n_blocks; b += 32u) {
            const Q8Block xb = s_x[b];
            if constexpr (Kind == kWKindIQ4_NL) {
                sum0 += iq4nl_dot_q8_blk(wrow0, sc0, b, xb);
                sum1 += iq4nl_dot_q8_blk(wrow1, sc1, b, xb);
            } else {
                sum0 += q8_0_dot_q8_blk(wrow0, sc0, b, xb);
                sum1 += q8_0_dot_q8_blk(wrow1, sc1, b, xb);
            }
        }
    }
#pragma unroll
    for (unsigned off = 16; off; off >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, off);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, off);
    }
    if (lane == 0u) {
        auto commit = [&](unsigned col, float s) {
            float* hist = conv_state + std::size_t(col) * 3u;
            const float h0 = hist[0], h1 = hist[1], h2 = hist[2];
            const float acc = h0 * w0[col] + h1 * w1[col] + h2 * w2[col] + s * w3[col];
            const float y = (s + acc) * post_conv_scale;
            hist[0] = h1;
            hist[1] = h2;
            hist[2] = s;
            const float cin = cur_in[col];
            if (block_push_dst) {
                block_push_dst[col] = cin;
                ffn_inp[col] = y;
            } else {
                ffn_inp[col] = cin + y;
            }
        };
        commit(col0, sum0);
        commit(col0 + 1u, sum1);
    }
}

// Fused final output head (200058 x 2304, chunked across <=16 MiB SoA slices)
// + softcap 30 * tanh(x / 30), 4 warps/CTA (128 threads), 4 lanes/block + shared x_q8!
template <int Kind>
__global__ void inkling_output_softcap_kernel(
    const OutputChunkDesc* __restrict__ chunks,
    unsigned n_chunks,
    const Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    float* __restrict__ logits,
    std::size_t qs_row_bytes,
    unsigned out_dim,
    const unsigned* __restrict__ subset_ids = nullptr
) {
    constexpr unsigned n_blocks = G::n_embd >> 5;  // 72
    __shared__ Q8Block s_x[Kind != kWKindF32 ? n_blocks : 1];
    if constexpr (Kind != kWKindF32)
        load_q8_shared(x_q8, s_x, n_blocks);

    const unsigned idx0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    if (idx0 >= out_dim)
        return;
    const bool has1 = (idx0 + 1u) < out_dim;
    const unsigned col0 = subset_ids ? subset_ids[idx0] : idx0;
    const unsigned col1 =
        has1 ? (subset_ids ? subset_ids[idx0 + 1u] : (idx0 + 1u)) : col0;
    const unsigned lane = threadIdx.x & 31u;
    auto find_chunk = [&](unsigned col) -> OutputChunkDesc {
        unsigned lo = 0, hi = n_chunks;
        while (hi - lo > 1u) {
            const unsigned mid = (lo + hi) >> 1;
            if (chunks[mid].first_row <= col)
                lo = mid;
            else
                hi = mid;
        }
        return chunks[lo];
    };
    const OutputChunkDesc ch0 = find_chunk(col0);
    const OutputChunkDesc ch1 = has1 ? find_chunk(col1) : ch0;
    const unsigned lr0 = col0 - ch0.first_row;
    const unsigned lr1 = col1 - ch1.first_row;
    const unsigned char* wrow0 = ch0.qs + std::size_t(lr0) * qs_row_bytes;
    const unsigned char* wrow1 = ch1.qs + std::size_t(lr1) * qs_row_bytes;
    float sum0 = 0.0f, sum1 = 0.0f;
    if constexpr (Kind == kWKindF32) {
        const auto* wf0 = reinterpret_cast<const float4*>(wrow0);
        const auto* wf1 = reinterpret_cast<const float4*>(wrow1);
        const auto* xf = reinterpret_cast<const float4*>(x_f32);
        for (unsigned v = lane; v < (G::n_embd >> 2); v += 32u) {
            const float4 x = xf[v], w0 = wf0[v];
            sum0 = fmaf(
                w0.x, x.x, fmaf(w0.y, x.y, fmaf(w0.z, x.z, fmaf(w0.w, x.w, sum0)))
            );
            if (has1) {
                const float4 w1 = wf1[v];
                sum1 = fmaf(
                    w1.x, x.x, fmaf(w1.y, x.y, fmaf(w1.z, x.z, fmaf(w1.w, x.w, sum1)))
                );
            }
        }
    } else {
        const __half* sc0 = ch0.scales + std::size_t(lr0) * n_blocks;
        const __half* sc1 = ch1.scales + std::size_t(lr1) * n_blocks;
        for (unsigned b = lane; b < n_blocks; b += 32u) {
            const Q8Block xb = s_x[b];
            if constexpr (Kind == kWKindIQ4_NL) {
                sum0 += iq4nl_dot_q8_blk(wrow0, sc0, b, xb);
                if (has1)
                    sum1 += iq4nl_dot_q8_blk(wrow1, sc1, b, xb);
            } else {
                sum0 += q8_0_dot_q8_blk(wrow0, sc0, b, xb);
                if (has1)
                    sum1 += q8_0_dot_q8_blk(wrow1, sc1, b, xb);
            }
        }
    }
#pragma unroll
    for (unsigned off = 16; off; off >>= 1) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, off);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, off);
    }
    if (lane == 0u) {
        logits[idx0] = kFinalSoftcap * tanhf(sum0 * (1.0f / kFinalSoftcap));
        if (has1)
            logits[idx0 + 1u] = kFinalSoftcap * tanhf(sum1 * (1.0f / kFinalSoftcap));
    }
}

// 2-stage GPU argmax + finiteness check over logits[0..n-1] (lowest-index tie break).
// Eliminates 800 KB D2H copy + 2 host scans per token on greedy decode.
__device__ inline void argmax_merge(
    float& bv, unsigned& bi, unsigned& bad, float ov, unsigned oi, unsigned ob
) {
    bad |= ob;
    if (oi != 0xffffffffu && (bi == 0xffffffffu || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
    }
}

__global__ void inkling_argmax_stage1_kernel(
    const float* __restrict__ logits,
    unsigned n,
    const StepParams* __restrict__ sp,
    float* __restrict__ p_val,
    unsigned* __restrict__ p_idx,
    unsigned* __restrict__ p_bad
) {
    __shared__ float sv[8];
    __shared__ unsigned si[8];
    __shared__ unsigned sb[8];
    float bv = -INFINITY;
    unsigned bi = 0xffffffffu;
    unsigned bad = 0u;
    const unsigned sample_mode = sp ? sp->sample_mode : 0u;
    const float inv_temp = sp ? sp->inv_temp : 1.0f;
    const std::uint64_t rng_seed = sp ? sp->rng_seed : 0ULL;
    const unsigned stride = gridDim.x * blockDim.x;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = logits[i];
        if (!isfinite(v)) {
            bad = 1u;
        } else {
            float score = v;
            if (sample_mode == 1u) {
                std::uint64_t h = rng_seed ^ (std::uint64_t(i) * 0x9e3779b97f4a7c15ULL);
                h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
                h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
                h ^= (h >> 31);
                // 23-bit uniform strictly inside (0, 1) -> exact FP32 Gumbel noise.
                const float u = fminf(
                    fmaf(
                        float((h >> 41) & 0x7fffffu),
                        (1.0f / 8388608.0f),
                        (0.5f / 8388608.0f)
                    ),
                    0.99999988f
                );
                const float g = -logf(-logf(u));
                score = fmaf(v, inv_temp, g);
            }
            if (bi == 0xffffffffu || score > bv || (score == bv && i < bi)) {
                bv = score;
                bi = i;
            }
        }
    }
#pragma unroll
    for (unsigned off = 16; off; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const unsigned oi = __shfl_down_sync(0xffffffffu, bi, off);
        const unsigned ob = __shfl_down_sync(0xffffffffu, bad, off);
        argmax_merge(bv, bi, bad, ov, oi, ob);
    }
    if ((threadIdx.x & 31u) == 0u) {
        const unsigned w = threadIdx.x >> 5;
        sv[w] = bv;
        si[w] = bi;
        sb[w] = bad;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
        bv = threadIdx.x < 8u ? sv[threadIdx.x] : -INFINITY;
        bi = threadIdx.x < 8u ? si[threadIdx.x] : 0xffffffffu;
        bad = threadIdx.x < 8u ? sb[threadIdx.x] : 0u;
#pragma unroll
        for (unsigned off = 4; off; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const unsigned oi = __shfl_down_sync(0xffffffffu, bi, off);
            const unsigned ob = __shfl_down_sync(0xffffffffu, bad, off);
            argmax_merge(bv, bi, bad, ov, oi, ob);
        }
        if (threadIdx.x == 0u) {
            p_val[blockIdx.x] = bv;
            p_idx[blockIdx.x] = bi;
            p_bad[blockIdx.x] = bad;
        }
    }
}

__global__ void inkling_argmax_stage2_kernel(
    const float* __restrict__ p_val,
    const unsigned* __restrict__ p_idx,
    const unsigned* __restrict__ p_bad,
    ArgmaxResult* __restrict__ out
) {
    __shared__ float sv[8];
    __shared__ unsigned si[8];
    __shared__ unsigned sb[8];
    float bv = p_val[threadIdx.x];
    unsigned bi = p_idx[threadIdx.x];
    unsigned bad = p_bad[threadIdx.x];
#pragma unroll
    for (unsigned off = 16; off; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const unsigned oi = __shfl_down_sync(0xffffffffu, bi, off);
        const unsigned ob = __shfl_down_sync(0xffffffffu, bad, off);
        argmax_merge(bv, bi, bad, ov, oi, ob);
    }
    if ((threadIdx.x & 31u) == 0u) {
        const unsigned w = threadIdx.x >> 5;
        sv[w] = bv;
        si[w] = bi;
        sb[w] = bad;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
        bv = threadIdx.x < 8u ? sv[threadIdx.x] : -INFINITY;
        bi = threadIdx.x < 8u ? si[threadIdx.x] : 0xffffffffu;
        bad = threadIdx.x < 8u ? sb[threadIdx.x] : 0u;
#pragma unroll
        for (unsigned off = 4; off; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const unsigned oi = __shfl_down_sync(0xffffffffu, bi, off);
            const unsigned ob = __shfl_down_sync(0xffffffffu, bad, off);
            argmax_merge(bv, bi, bad, ov, oi, ob);
        }
        if (threadIdx.x == 0u) {
            out->token = (bi == 0xffffffffu) ? 0u : bi;
            out->nonfinite = bad;
        }
    }
}

// Persistent grid-stride fused LM head + argmax_stage1 (256 CTAs x 256 threads = 8
// warps). Eliminates 24,752 redundant CTA s_x SMEM reloads, 800 KB logit HBM
// write+read, 200k tanhf() calls on greedy decode, and 1 launch barrier, while using
// LDG.CS (__ldcs) so reading the 490 MB output.weight never flushes hot KV/looped-core
// weights from L2.
template <int Kind>
__global__ __launch_bounds__(256, 4) void inkling_output_argmax_fused_kernel(
    const OutputChunkDesc* __restrict__ chunks,
    unsigned n_chunks,
    const Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    std::size_t qs_row_bytes,
    unsigned out_dim,
    const StepParams* __restrict__ sp,
    float* __restrict__ p_val,
    unsigned* __restrict__ p_idx,
    unsigned* __restrict__ p_bad
) {
    constexpr unsigned n_blocks = G::n_embd >> 5;  // 72
    __shared__ Q8Block s_x[Kind != kWKindF32 ? n_blocks : 1];
    __shared__ float sv[8];
    __shared__ unsigned si[8];
    __shared__ unsigned sb[8];
    if constexpr (Kind != kWKindF32)
        load_q8_shared(x_q8, s_x, n_blocks);

    const unsigned warp = threadIdx.x >> 5;  // 0..7
    const unsigned lane = threadIdx.x & 31u;
    const unsigned sample_mode = sp ? sp->sample_mode : 0u;
    const float inv_temp = sp ? sp->inv_temp : 1.0f;
    const std::uint64_t rng_seed = sp ? sp->rng_seed : 0ULL;

    auto find_chunk_idx = [&](unsigned col) -> unsigned {
        unsigned lo = 0, hi = n_chunks;
        while (hi - lo > 1u) {
            const unsigned mid = (lo + hi) >> 1;
            if (chunks[mid].first_row <= col)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    };

    float bv = -INFINITY;
    unsigned bi = 0xffffffffu;
    unsigned bad = 0u;

    const unsigned stride = gridDim.x * 32u;  // 8 warps * 4 cols/warp = 32 cols/CTA
    for (unsigned base = (blockIdx.x * 8u + warp) * 4u; base < out_dim;
         base += stride) {
        const bool full4 = (base + 3u) < out_dim;
        const unsigned cidx0 = find_chunk_idx(base);
        const OutputChunkDesc ch0 = chunks[cidx0];
        const bool same_chunk = full4
                                && ((cidx0 + 1u >= n_chunks)
                                    || ((base + 3u) < chunks[cidx0 + 1u].first_row));

        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        float tail_sum = 0.0f;
        bool has_grouped_tail = false;

        if (same_chunk) {
            const unsigned lr0 = base - ch0.first_row;
            const unsigned char* w0 = ch0.qs + std::size_t(lr0) * qs_row_bytes;
            const unsigned char* w1 = ch0.qs + std::size_t(lr0 + 1u) * qs_row_bytes;
            const unsigned char* w2 = ch0.qs + std::size_t(lr0 + 2u) * qs_row_bytes;
            const unsigned char* w3 = ch0.qs + std::size_t(lr0 + 3u) * qs_row_bytes;
            if constexpr (Kind == kWKindF32) {
                const auto* xf = reinterpret_cast<const float4*>(x_f32);
                for (unsigned v = lane; v < (G::n_embd >> 2); v += 32u) {
                    const float4 x = xf[v];
                    const float4 a0 = __ldcs(reinterpret_cast<const float4*>(w0) + v);
                    const float4 a1 = __ldcs(reinterpret_cast<const float4*>(w1) + v);
                    const float4 a2 = __ldcs(reinterpret_cast<const float4*>(w2) + v);
                    const float4 a3 = __ldcs(reinterpret_cast<const float4*>(w3) + v);
                    sum0 = fmaf(
                        a0.x,
                        x.x,
                        fmaf(a0.y, x.y, fmaf(a0.z, x.z, fmaf(a0.w, x.w, sum0)))
                    );
                    sum1 = fmaf(
                        a1.x,
                        x.x,
                        fmaf(a1.y, x.y, fmaf(a1.z, x.z, fmaf(a1.w, x.w, sum1)))
                    );
                    sum2 = fmaf(
                        a2.x,
                        x.x,
                        fmaf(a2.y, x.y, fmaf(a2.z, x.z, fmaf(a2.w, x.w, sum2)))
                    );
                    sum3 = fmaf(
                        a3.x,
                        x.x,
                        fmaf(a3.y, x.y, fmaf(a3.z, x.z, fmaf(a3.w, x.w, sum3)))
                    );
                }
            } else {
                has_grouped_tail = true;
                const __half* s0 = ch0.scales + std::size_t(lr0) * n_blocks;
                const __half* s1 = ch0.scales + std::size_t(lr0 + 1u) * n_blocks;
                const __half* s2 = ch0.scales + std::size_t(lr0 + 2u) * n_blocks;
                const __half* s3 = ch0.scales + std::size_t(lr0 + 3u) * n_blocks;
                const Q8Block xb0 = s_x[lane];
                if constexpr (Kind == kWKindIQ4_NL) {
                    sum0 = iq4nl_dot_q8_blk_cs(w0, s0, lane, xb0);
                    sum1 = iq4nl_dot_q8_blk_cs(w1, s1, lane, xb0);
                    sum2 = iq4nl_dot_q8_blk_cs(w2, s2, lane, xb0);
                    sum3 = iq4nl_dot_q8_blk_cs(w3, s3, lane, xb0);
                } else {
                    sum0 = q8_0_dot_q8_blk_cs(w0, s0, lane, xb0);
                    sum1 = q8_0_dot_q8_blk_cs(w1, s1, lane, xb0);
                    sum2 = q8_0_dot_q8_blk_cs(w2, s2, lane, xb0);
                    sum3 = q8_0_dot_q8_blk_cs(w3, s3, lane, xb0);
                }
                const Q8Block xb1 = s_x[32u + lane];
                if constexpr (Kind == kWKindIQ4_NL) {
                    sum0 += iq4nl_dot_q8_blk_cs(w0, s0, 32u + lane, xb1);
                    sum1 += iq4nl_dot_q8_blk_cs(w1, s1, 32u + lane, xb1);
                    sum2 += iq4nl_dot_q8_blk_cs(w2, s2, 32u + lane, xb1);
                    sum3 += iq4nl_dot_q8_blk_cs(w3, s3, 32u + lane, xb1);
                } else {
                    sum0 += q8_0_dot_q8_blk_cs(w0, s0, 32u + lane, xb1);
                    sum1 += q8_0_dot_q8_blk_cs(w1, s1, 32u + lane, xb1);
                    sum2 += q8_0_dot_q8_blk_cs(w2, s2, 32u + lane, xb1);
                    sum3 += q8_0_dot_q8_blk_cs(w3, s3, 32u + lane, xb1);
                }
                const unsigned jt = lane >> 3;
                const unsigned bt = 64u + (lane & 7u);
                const unsigned char* wt = ch0.qs + std::size_t(lr0 + jt) * qs_row_bytes;
                const __half* st = ch0.scales + std::size_t(lr0 + jt) * n_blocks;
                if constexpr (Kind == kWKindIQ4_NL)
                    tail_sum = iq4nl_dot_q8_blk_cs(wt, st, bt, s_x[bt]);
                else
                    tail_sum = q8_0_dot_q8_blk_cs(wt, st, bt, s_x[bt]);
#pragma unroll
                for (unsigned off = 4; off; off >>= 1)
                    tail_sum += __shfl_down_sync(0xffffffffu, tail_sum, off);
            }
        } else {
            auto eval_boundary = [&](unsigned j) -> float {
                const unsigned col = base + j;
                if (col >= out_dim)
                    return 0.0f;
                const OutputChunkDesc ch = chunks[find_chunk_idx(col)];
                const unsigned lr = col - ch.first_row;
                const unsigned char* wr = ch.qs + std::size_t(lr) * qs_row_bytes;
                float s = 0.0f;
                if constexpr (Kind == kWKindF32) {
                    const auto* xf = reinterpret_cast<const float4*>(x_f32);
                    const auto* wf = reinterpret_cast<const float4*>(wr);
                    for (unsigned v = lane; v < (G::n_embd >> 2); v += 32u) {
                        const float4 x = xf[v], w = __ldcs(wf + v);
                        s = fmaf(
                            w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, s)))
                        );
                    }
                } else {
                    const __half* sr = ch.scales + std::size_t(lr) * n_blocks;
                    for (unsigned b = lane; b < n_blocks; b += 32u) {
                        if constexpr (Kind == kWKindIQ4_NL)
                            s += iq4nl_dot_q8_blk_cs(wr, sr, b, s_x[b]);
                        else
                            s += q8_0_dot_q8_blk_cs(wr, sr, b, s_x[b]);
                    }
                }
                return s;
            };
            sum0 = eval_boundary(0u);
            sum1 = eval_boundary(1u);
            sum2 = eval_boundary(2u);
            sum3 = eval_boundary(3u);
        }

        auto finish_col = [&](unsigned j, float raw) {
#pragma unroll
            for (unsigned off = 16; off; off >>= 1)
                raw += __shfl_down_sync(0xffffffffu, raw, off);
            if constexpr (Kind != kWKindF32) {
                if (has_grouped_tail) {
                    const float tj = __shfl_sync(0xffffffffu, tail_sum, j * 8u);
                    if (lane == 0u)
                        raw += tj;
                }
            }
            if (lane == 0u) {
                const unsigned col = base + j;
                if (col < out_dim) {
                    if (!isfinite(raw)) {
                        bad = 1u;
                    } else {
                        float score = raw;
                        if (sample_mode == 1u) {
                            const float v =
                                kFinalSoftcap * tanhf(raw * (1.0f / kFinalSoftcap));
                            std::uint64_t h =
                                rng_seed ^ (std::uint64_t(col) * 0x9e3779b97f4a7c15ULL);
                            h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
                            h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
                            h ^= (h >> 31);
                            const float u = fminf(
                                fmaf(
                                    float((h >> 41) & 0x7fffffu),
                                    (1.0f / 8388608.0f),
                                    (0.5f / 8388608.0f)
                                ),
                                0.99999988f
                            );
                            const float g = -logf(-logf(u));
                            score = fmaf(v, inv_temp, g);
                        }
                        if (bi == 0xffffffffu || score > bv
                            || (score == bv && col < bi)) {
                            bv = score;
                            bi = col;
                        }
                    }
                }
            }
        };
        finish_col(0u, sum0);
        finish_col(1u, sum1);
        finish_col(2u, sum2);
        finish_col(3u, sum3);
    }

    if (lane == 0u) {
        sv[warp] = bv;
        si[warp] = bi;
        sb[warp] = bad;
    }
    __syncthreads();
    if (threadIdx.x < 32u) {
        bv = threadIdx.x < 8u ? sv[threadIdx.x] : -INFINITY;
        bi = threadIdx.x < 8u ? si[threadIdx.x] : 0xffffffffu;
        bad = threadIdx.x < 8u ? sb[threadIdx.x] : 0u;
#pragma unroll
        for (unsigned off = 4; off; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const unsigned oi = __shfl_down_sync(0xffffffffu, bi, off);
            const unsigned ob = __shfl_down_sync(0xffffffffu, bad, off);
            argmax_merge(bv, bi, bad, ov, oi, ob);
        }
        if (threadIdx.x == 0u) {
            p_val[blockIdx.x] = bv;
            p_idx[blockIdx.x] = bi;
            p_bad[blockIdx.x] = bad;
        }
    }
}

// Persistent multi-row fused LM head + argmax_stage1 for lossless speculative
// verification (2 <= rows <= 8). Reads each vocab row of `output.weight` ONCE
// via __ldcs and computes exact argmax for all `rows` in registers.
// Grid: 256 CTAs, Block: 256 threads (8 warps = 8 vocab cols/step).
template <int Kind, unsigned kMaxRows = 8u>
__global__ void inkling_output_argmax_multi_kernel(
    const OutputChunkDesc* __restrict__ chunks,
    unsigned n_chunks,
    const Q8Block* __restrict__ x_q8,  // [rows, 72]
    const float* __restrict__ x_f32,   // [rows, 2304]
    std::size_t qs_row_bytes,
    unsigned out_dim,
    unsigned rows,
    float* __restrict__ p_val,     // [rows, 256]
    unsigned* __restrict__ p_idx,  // [rows, 256]
    unsigned* __restrict__ p_bad   // [rows, 256]
) {
    constexpr unsigned n_blocks = G::n_embd >> 5;  // 72
    __shared__ Q8Block s_x[Kind != kWKindF32 ? (kMaxRows * n_blocks) : 1];
    __shared__ float sv[8];
    __shared__ unsigned si[8];
    __shared__ unsigned sb[8];
    if constexpr (Kind != kWKindF32)
        load_q8_shared(x_q8, s_x, rows * n_blocks);

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;

    auto find_chunk_idx = [&](unsigned col) -> unsigned {
        unsigned lo = 0, hi = n_chunks;
        while (hi - lo > 1u) {
            const unsigned mid = (lo + hi) >> 1;
            if (chunks[mid].first_row <= col)
                lo = mid;
            else
                hi = mid;
        }
        return lo;
    };

    float bv[kMaxRows];
    unsigned bi[kMaxRows];
    unsigned bad[kMaxRows];
#pragma unroll
    for (unsigned r = 0u; r < kMaxRows; ++r) {
        bv[r] = -INFINITY;
        bi[r] = 0xffffffffu;
        bad[r] = 0u;
    }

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
                if (!isfinite(raw)) {
                    bad[r] = 1u;
                } else if (
                    bi[r] == 0xffffffffu || raw > bv[r] || (raw == bv[r] && col < bi[r])
                ) {
                    bv[r] = raw;
                    bi[r] = col;
                }
            }
        }
    }

    for (unsigned r = 0u; r < rows; ++r) {
        if (lane == 0u) {
            sv[warp] = bv[r];
            si[warp] = bi[r];
            sb[warp] = bad[r];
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
                p_val[r * 256u + blockIdx.x] = v;
                p_idx[r * 256u + blockIdx.x] = idx;
                p_bad[r * 256u + blockIdx.x] = b;
            }
        }
        __syncthreads();
    }
}

__global__ void inkling_argmax_stage2_multi_kernel(
    const float* __restrict__ p_val,
    const unsigned* __restrict__ p_idx,
    const unsigned* __restrict__ p_bad,
    ArgmaxResult* __restrict__ out
) {
    const unsigned r = blockIdx.x;
    const unsigned t = threadIdx.x;
    const unsigned off_r = r * 256u;
    float v = p_val[off_r + t];
    unsigned idx = p_idx[off_r + t];
    unsigned b = p_bad[off_r + t];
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
        if (t == 0u)
            out[r] = {idx, b};
    }
}

#include "inkling_mtp_gpu.cuh"

// ============================================================================
// Fused Inkling elementwise, residual-mixing, control, conv, and attention kernels
// ============================================================================

__global__ void inkling_rms_norm_2304_kernel(
    const float* __restrict__ src,
    const float* __restrict__ weight,
    float* __restrict__ dst,
    Q8Block* __restrict__ dst_q8 = nullptr
) {
    __shared__ float s_red[8];
    const unsigned row = blockIdx.x;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;
    const float* x = src + std::size_t(row) * G::n_embd;
    float* y = dst + std::size_t(row) * G::n_embd;
    Q8Block* yq = dst_q8 ? (dst_q8 + std::size_t(row) * (G::n_embd >> 5)) : nullptr;
    float reg[9];
    float sq = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 9; ++j) {
        const float v = x[t + j * 256u];
        reg[j] = v;
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(block_sum_256(sq, s_red) * (1.0f / 2304.0f) + kRmsEps);
#pragma unroll
    for (unsigned j = 0; j < 9; ++j) {
        const unsigned idx = t + j * 256u;
        const float outv = reg[j] * inv * weight[idx];
        y[idx] = outv;
        if (yq)
            warp_quantize_q8_store(outv, yq + j * 8u + warp);
    }
}

struct MixStatesArgs {
    const float* states[5];
    float* outputs[4];
    Q8Block* outputs_q8[4];
    const float* norm_w[4];
    const float* query;
    unsigned n_states;
    unsigned n_queries;
    unsigned row_offset;  // non-zero for final output head (last row only)
};

// Fused block-attention residual mixing + optional per-query RMSNorm + optional Q8
// store. Grid: rows blocks, Block: 256 threads (9 elements/thread = 2304 exact).
__global__ void inkling_mix_states_norm_kernel(MixStatesArgs args) {
    __shared__ float s_red[2][8];
    unsigned red_buf = 0u;
    auto bsum = [&](float v) -> float {
        const float r = block_sum_256(v, s_red[red_buf]);
        red_buf ^= 1u;
        return r;
    };
    const unsigned row = blockIdx.x;
    const unsigned src_row = args.row_offset + row;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;

    float ns[5][9];
    for (unsigned s = 0; s < args.n_states; ++s) {
        const float* src = args.states[s] + std::size_t(src_row) * G::n_embd;
        float sq = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 9; ++j) {
            const float v = src[t + j * 256u];
            ns[s][j] = v;
            sq = fmaf(v, v, sq);
        }
        const float inv = rsqrtf(bsum(sq) * (1.0f / 2304.0f) + kRmsEps);
#pragma unroll
        for (unsigned j = 0; j < 9; ++j)
            ns[s][j] *= inv;
    }

    for (unsigned q = 0; q < args.n_queries; ++q) {
        const float* qv = args.query + std::size_t(q) * G::n_embd;
        float qr[9];
#pragma unroll
        for (unsigned j = 0; j < 9; ++j)
            qr[j] = qv[t + j * 256u];

        float sc[5];
        float max_sc = -INFINITY;
        for (unsigned s = 0; s < args.n_states; ++s) {
            float dot = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 9; ++j)
                dot = fmaf(ns[s][j], qr[j], dot);
            // 1 / sqrt(2304) == 1 / 48 exact
            sc[s] = bsum(dot) * (1.0f / 48.0f);
            max_sc = fmaxf(max_sc, sc[s]);
        }
        float denom = 0.0f;
        for (unsigned s = 0; s < args.n_states; ++s) {
            sc[s] = expf(sc[s] - max_sc);
            denom += sc[s];
        }
        const float inv_d = 1.0f / denom;
        float outv[9];
        const float w0 = sc[0] * inv_d;
#pragma unroll
        for (unsigned j = 0; j < 9; ++j)
            outv[j] = w0 * ns[0][j];
        for (unsigned s = 1; s < args.n_states; ++s) {
            const float w = sc[s] * inv_d;
#pragma unroll
            for (unsigned j = 0; j < 9; ++j)
                outv[j] = fmaf(w, ns[s][j], outv[j]);
        }
        const float* nw = args.norm_w[q];
        if (nw) {
            float osq = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 9; ++j)
                osq = fmaf(outv[j], outv[j], osq);
            const float oinv = rsqrtf(bsum(osq) * (1.0f / 2304.0f) + kRmsEps);
#pragma unroll
            for (unsigned j = 0; j < 9; ++j) {
                const unsigned idx = t + j * 256u;
                outv[j] = outv[j] * oinv * nw[idx];
            }
        }
        float* dst = args.outputs[q] + std::size_t(row) * G::n_embd;
        Q8Block* dst_q8 =
            args.outputs_q8[q]
                ? (args.outputs_q8[q] + std::size_t(row) * (G::n_embd >> 5))
                : nullptr;
#pragma unroll
        for (unsigned j = 0; j < 9; ++j) {
            dst[t + j * 256u] = outv[j];
            if (dst_q8)
                warp_quantize_q8_store(outv[j], dst_q8 + j * 8u + warp);
        }
    }
}

struct CtrlDecodeArgs {
    const float* src[3];
    const float* msg[3];
    float* blended[3];
    float* dst[3];
    Q8Block* dst_q8[3];
    const float* norm_w[3];
    const unsigned char* down_qs[3];
    const __half* down_sc[3];
    std::size_t down_rb[3];
    int down_kind[3];
    const unsigned char* gain_qs[3];
    const __half* gain_sc[3];
    std::size_t gain_rb[3];
    int gain_kind[3];
    const unsigned char* forget_qs[3];
    const __half* forget_sc[3];
    std::size_t forget_rb[3];
    int forget_kind[3];
    float* gate_buf;  // [count, 64]
    unsigned count;
};

// Fused decode/verify loop-control stage 1: RMSNorm(src)||RMSNorm(msg) -> SMEM Q8 ->
// m_down! Processes all `count` targets (3 for Q/K/V, 1 for FFN) across `rows` (1..8)
// in ONE launch. Grid: dim3(64/8 = 8, count, rows), Block: 256 threads (8 warps = 8
// cols).
template <bool IsF32>
__global__ void inkling_ctrl_down_decode_kernel(CtrlDecodeArgs args) {
    __shared__ float s_red[2][8];
    __shared__ Q8Block s_x[IsF32 ? 1 : 144];
    __shared__ __align__(16) float s_f[IsF32 ? 4608 : 1];
    const unsigned k = blockIdx.y;
    const unsigned row = blockIdx.z;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31u;
    const unsigned col = blockIdx.x * 8u + warp;

    const float* a = args.src[k] + std::size_t(row) * G::n_embd;
    const float* b = args.msg[k] + std::size_t(row) * G::n_embd;
    float ra[9], rb[9];
    float sqa = 0.0f, sqb = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 9; ++j) {
        const unsigned idx = t + j * 256u;
        ra[j] = a[idx];
        rb[j] = b[idx];
        sqa = fmaf(ra[j], ra[j], sqa);
        sqb = fmaf(rb[j], rb[j], sqb);
    }
    const float inv_a =
        rsqrtf(block_sum_256(sqa, s_red[0]) * (1.0f / 2304.0f) + kRmsEps);
    const float inv_b =
        rsqrtf(block_sum_256(sqb, s_red[1]) * (1.0f / 2304.0f) + kRmsEps);
    const std::size_t gate_slot = std::size_t(row) * args.count + k;

    if constexpr (IsF32) {
#pragma unroll
        for (unsigned j = 0; j < 9; ++j) {
            const unsigned idx = t + j * 256u;
            s_f[idx] = ra[j] * inv_a;
            s_f[G::n_embd + idx] = rb[j] * inv_b;
        }
        __syncthreads();
        if (col >= G::loop_gate_rank)
            return;
        const auto* wf = reinterpret_cast<const float4*>(
            args.down_qs[k] + std::size_t(col) * args.down_rb[k]
        );
        const auto* xf = reinterpret_cast<const float4*>(s_f);
        float sum = 0.0f;
        for (unsigned v = lane; v < (2 * G::n_embd) >> 2; v += 32u) {
            const float4 w = wf[v], x = xf[v];
            sum = fmaf(w.x, x.x, sum);
            sum = fmaf(w.y, x.y, sum);
            sum = fmaf(w.z, x.z, sum);
            sum = fmaf(w.w, x.w, sum);
        }
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0u)
            args.gate_buf[gate_slot * G::loop_gate_rank + col] = sum;
    } else {
#pragma unroll
        for (unsigned j = 0; j < 9; ++j) {
            warp_quantize_q8_store(ra[j] * inv_a, s_x + j * 8u + warp);
            warp_quantize_q8_store(rb[j] * inv_b, s_x + 72u + j * 8u + warp);
        }
        __syncthreads();
        if (col >= G::loop_gate_rank)
            return;

        const unsigned char* wrow =
            args.down_qs[k] + std::size_t(col) * args.down_rb[k];
        const __half* sc_row = args.down_sc[k] + std::size_t(col) * 144u;
        float sum = 0.0f;
        if (args.down_kind[k] == kWKindIQ4_NL) {
            for (unsigned blk = lane; blk < 144u; blk += 32u)
                sum += iq4nl_dot_q8_blk(wrow, sc_row, blk, s_x[blk]);
        } else {
            for (unsigned blk = lane; blk < 144u; blk += 32u)
                sum += q8_0_dot_q8_blk(wrow, sc_row, blk, s_x[blk]);
        }
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0u)
            args.gate_buf[gate_slot * G::loop_gate_rank + col] = sum;
    }
}

// Fused decode/verify loop-control stage 2: quantize gate[row, k][0..63] in SMEM ->
// project gain & forget -> blend (1 - tanh(f))*src + tanh(g)*msg in ONE launch!
// Grid: dim3(2304/4 = 576, count, rows), Block: 128 threads (4 warps = 4 cols).
__global__ void inkling_ctrl_up_blend_decode_kernel(CtrlDecodeArgs args) {
    static_assert(G::loop_gate_rank == 64);
    constexpr unsigned kGateBlocks = unsigned(G::loop_gate_rank >> 5);  // 2
    __shared__ Q8Block s_gq[kGateBlocks];
    __shared__ __align__(16) float s_gf[G::loop_gate_rank];
    const unsigned k = blockIdx.y;
    const unsigned row = blockIdx.z;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31u;
    const std::size_t gate_slot = std::size_t(row) * args.count + k;
    if (t < G::loop_gate_rank) {
        const float gv = args.gate_buf[gate_slot * G::loop_gate_rank + t];
        s_gf[t] = gv;
        warp_quantize_q8_store(gv, s_gq + warp);
    }
    __syncthreads();

    const unsigned col = blockIdx.x * 4u + warp;
    if (col >= G::n_embd)
        return;

    auto dot_gate = [&](const unsigned char* qs,
                        const __half* sc,
                        std::size_t rb,
                        int kind) -> float {
        const unsigned char* wrow = qs + std::size_t(col) * rb;
        float sum = 0.0f;
        if (kind == kWKindF32) {
            if (lane < (G::loop_gate_rank >> 2)) {
                const auto* wf = reinterpret_cast<const float4*>(wrow);
                const auto* xf = reinterpret_cast<const float4*>(s_gf);
                const float4 w = wf[lane], x = xf[lane];
                sum = fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, w.w * x.w)));
            }
        } else {
            const unsigned grp = lane >> 2;
            const unsigned sub = lane & 3u;
            if (grp < kGateBlocks) {
                const __half* sc_row = sc + std::size_t(col) * kGateBlocks;
                int32_t w0, w1;
                const float wd =
                    (kind == kWKindIQ4_NL)
                        ? load_iq4nl_soa_quarter(wrow, sc_row, grp, sub, w0, w1)
                        : load_q8_0_soa_quarter(wrow, sc_row, grp, sub, w0, w1);
                const Q8Block& xb = s_gq[grp];
                int32_t acc;
                if (kind == kWKindIQ4_NL) {
                    acc = __dp4a(w0, xb.qs[sub], 0);
                    acc = __dp4a(w1, xb.qs[sub + 4u], acc);
                } else {
                    acc = __dp4a(w0, xb.qs[sub * 2u], 0);
                    acc = __dp4a(w1, xb.qs[sub * 2u + 1u], acc);
                }
                sum = wd * xb.d * float(acc);
            }
        }
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        return sum;
    };

    const float g_val =
        dot_gate(args.gain_qs[k], args.gain_sc[k], args.gain_rb[k], args.gain_kind[k]);
    const float f_val = dot_gate(
        args.forget_qs[k], args.forget_sc[k], args.forget_rb[k], args.forget_kind[k]
    );
    if (lane == 0u) {
        const std::size_t off = std::size_t(row) * G::n_embd + col;
        args.blended[k][off] =
            (1.0f - tanhf(f_val)) * args.src[k][off] + tanhf(g_val) * args.msg[k][off];
    }
}

// Fused decode/verify loop-control stage 3: RMSNorm + optional Q8 store across `count`
// targets and `rows` (1..8). Grid: dim3(count, rows), Block: 256 threads.
__global__ void inkling_rms_norm_multi_q8_kernel(CtrlDecodeArgs args) {
    __shared__ float s_red[8];
    const unsigned k = blockIdx.x;
    const unsigned row = blockIdx.y;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;
    const float* x = args.blended[k] + std::size_t(row) * G::n_embd;
    const float* w = args.norm_w[k];
    float* y = args.dst[k] + std::size_t(row) * G::n_embd;
    Q8Block* yq = args.dst_q8[k]
                      ? (args.dst_q8[k] + std::size_t(row) * (G::n_embd >> 5))
                      : nullptr;
    float reg[9];
    float sq = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 9; ++j) {
        const float v = x[t + j * 256u];
        reg[j] = v;
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(block_sum_256(sq, s_red) * (1.0f / 2304.0f) + kRmsEps);
#pragma unroll
    for (unsigned j = 0; j < 9; ++j) {
        const unsigned idx = t + j * 256u;
        const float outv = reg[j] * inv * w[idx];
        y[idx] = outv;
        if (yq)
            warp_quantize_q8_store(outv, yq + j * 8u + warp);
    }
}

// Packs unweighted RMSNorm(target) || unweighted RMSNorm(message) into [rows, 4608].
__global__ void inkling_ctrl_pack_kernel(
    const float* __restrict__ target,
    const float* __restrict__ msg,
    float* __restrict__ cat
) {
    __shared__ float s_red[2][8];
    const unsigned row = blockIdx.x;
    const unsigned t = threadIdx.x;
    const float* a = target + std::size_t(row) * G::n_embd;
    const float* b = msg + std::size_t(row) * G::n_embd;
    float* dst_a = cat + std::size_t(row) * (2 * G::n_embd);
    float* dst_b = dst_a + G::n_embd;

    float ra[9], rb[9];
    float sqa = 0.0f, sqb = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 9; ++j) {
        const unsigned idx = t + j * 256u;
        ra[j] = a[idx];
        rb[j] = b[idx];
        sqa = fmaf(ra[j], ra[j], sqa);
        sqb = fmaf(rb[j], rb[j], sqb);
    }
    const float inv_a =
        rsqrtf(block_sum_256(sqa, s_red[0]) * (1.0f / 2304.0f) + kRmsEps);
    const float inv_b =
        rsqrtf(block_sum_256(sqb, s_red[1]) * (1.0f / 2304.0f) + kRmsEps);
#pragma unroll
    for (unsigned j = 0; j < 9; ++j) {
        const unsigned idx = t + j * 256u;
        dst_a[idx] = ra[j] * inv_a;
        dst_b[idx] = rb[j] * inv_b;
    }
}

// Fused control blend + RMSNorm:
//   blended = (1 - tanh(f)) * src + tanh(g) * msg
//   dst = rms_norm(blended, norm_w)
__global__ void inkling_ctrl_blend_norm_kernel(
    const float* __restrict__ src,
    const float* __restrict__ msg,
    const float* __restrict__ g,
    const float* __restrict__ f,
    const float* __restrict__ norm_w,
    float* __restrict__ dst
) {
    __shared__ float s_red[8];
    const unsigned row = blockIdx.x;
    const unsigned t = threadIdx.x;
    const std::size_t base = std::size_t(row) * G::n_embd;
    float v[9];
    float sq = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 9; ++j) {
        const unsigned idx = t + j * 256u;
        const float gain = tanhf(g[base + idx]);
        const float forget = tanhf(f[base + idx]);
        const float blended =
            (1.0f - forget) * src[base + idx] + gain * msg[base + idx];
        v[j] = blended;
        sq = fmaf(blended, blended, sq);
    }
    const float inv = rsqrtf(block_sum_256(sq, s_red) * (1.0f / 2304.0f) + kRmsEps);
#pragma unroll
    for (unsigned j = 0; j < 9; ++j) {
        const unsigned idx = t + j * 256u;
        dst[base + idx] = v[j] * inv * norm_w[idx];
    }
}

// Single-row causal short convolution (+ optional residual add) + in-place history
// update.
__global__ void inkling_shortconv_single_kernel(
    const float* __restrict__ cur,
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const float* __restrict__ w3,
    const float* __restrict__ dynamic_taps,  // null for static; [8, 4] for full-attn
                                             // K/V
    const float* __restrict__ residual,      // optional residual add on store
    float* __restrict__ conv_state,          // [channels, 3]
    float* __restrict__ out,
    unsigned channels,
    unsigned head_width,
    float scale
) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    float* hist = conv_state + std::size_t(c) * 3;
    const float h0 = hist[0], h1 = hist[1], h2 = hist[2];
    const float x = cur[c];
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    if (dynamic_taps) {
        const unsigned dh = c / head_width;
        const float* tp = dynamic_taps + dh * 4u;
        t0 = tp[0];
        t1 = tp[1];
        t2 = tp[2];
        t3 = tp[3];
    }
    const float acc =
        h0 * (w0[c] + t3) + h1 * (w1[c] + t2) + h2 * (w2[c] + t1) + x * (w3[c] + t0);
    const float y = (x + acc) * scale;
    out[c] = residual ? (residual[c] + y) : y;
    hist[0] = h1;
    hist[1] = h2;
    hist[2] = x;
}

// Multi-row causal short convolution (read-only conv_state) + optional residual add.
__global__ void inkling_shortconv_multi_kernel(
    const float* __restrict__ cur,
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const float* __restrict__ w3,
    const float* __restrict__ dynamic_taps,
    const float* __restrict__ residual,
    const float* __restrict__ conv_state,
    float* __restrict__ out,
    unsigned rows,
    unsigned channels,
    unsigned dyn_heads,
    unsigned head_width,
    float scale
) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned r = blockIdx.y;
    if (c >= channels || r >= rows)
        return;
    const float* hist = conv_state + std::size_t(c) * 3;
    const float x0 = r >= 3u ? cur[std::size_t(r - 3u) * channels + c] : hist[r];
    const float x1 = r >= 2u ? cur[std::size_t(r - 2u) * channels + c] : hist[r + 1u];
    const float x2 = r >= 1u ? cur[std::size_t(r - 1u) * channels + c] : hist[r + 2u];
    const float x3 = cur[std::size_t(r) * channels + c];
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    if (dynamic_taps) {
        const unsigned dh = c / head_width;
        const float* tp = dynamic_taps + (std::size_t(r) * dyn_heads + dh) * 4u;
        t0 = tp[0];
        t1 = tp[1];
        t2 = tp[2];
        t3 = tp[3];
    }
    const float acc =
        x0 * (w0[c] + t3) + x1 * (w1[c] + t2) + x2 * (w2[c] + t1) + x3 * (w3[c] + t0);
    const float y = (x3 + acc) * scale;
    const std::size_t off = std::size_t(r) * channels + c;
    out[off] = residual ? (residual[off] + y) : y;
}

__global__ void inkling_shortconv_commit_kernel(
    const float* __restrict__ cur,
    float* __restrict__ conv_state,
    unsigned rows,
    unsigned channels,
    float* __restrict__ conv_snapshots = nullptr,
    std::size_t snap_stride_floats = 0,
    std::size_t slot_ch_offset = 0
) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    float* hist = conv_state + std::size_t(c) * 3;
    const float h1 = hist[1], h2 = hist[2];
    if (conv_snapshots) {
        const std::size_t ch_off3 = (slot_ch_offset + c) * 3;
        for (unsigned r = 0u; r < rows; ++r) {
            const unsigned r_len = r + 1u;
            const float sn0 = r_len >= 3u ? cur[std::size_t(r_len - 3u) * channels + c]
                                          : (r_len == 2u ? h2 : h1);
            const float sn1 =
                r_len >= 2u ? cur[std::size_t(r_len - 2u) * channels + c] : h2;
            const float sn2 = cur[std::size_t(r_len - 1u) * channels + c];
            float* dst = conv_snapshots + std::size_t(r) * snap_stride_floats + ch_off3;
            dst[0] = sn0;
            dst[1] = sn1;
            dst[2] = sn2;
        }
    }
    const float n0 = rows >= 3u ? cur[std::size_t(rows - 3u) * channels + c]
                                : (rows == 2u ? h2 : h1);
    const float n1 = rows >= 2u ? cur[std::size_t(rows - 2u) * channels + c] : h2;
    const float n2 = cur[std::size_t(rows - 1u) * channels + c];
    hist[0] = n0;
    hist[1] = n1;
    hist[2] = n2;
}

// Fused Q/R/K clip + V head RMSNorm + full-attn tau + Q8_0 KV mirror store.
// Grid: dim3(rows, 64), Block: 128 threads (4 warps = 4 Q8_0 blocks of 32 dims).
//   blockIdx.y in [0..23]:  Q head clip (+ *tau if !is_swa)
//   blockIdx.y in [24..47]: R head clip (+ *tau if !is_swa)
//   blockIdx.y in [48..55]: K head clip + quantize Q8_0 to kv_keys
//   blockIdx.y in [56..63]: V head RMSNorm + quantize Q8_0 to kv_vals
__global__ void inkling_qkvr_prep_kv_store_kernel(
    float* __restrict__ q,
    float* __restrict__ r_cur,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_clip,
    const float* __restrict__ rel_clip,
    unsigned char* __restrict__ kv_keys,
    unsigned char* __restrict__ kv_vals,
    const StepParams* __restrict__ step_params,
    unsigned base_position,
    unsigned ring_cap,
    unsigned ring_mask,
    bool is_swa
) {
    __shared__ float s_red[4];
    const unsigned row = blockIdx.x;
    const unsigned task = blockIdx.y;
    const unsigned d = threadIdx.x;  // 0..127
    const unsigned pos = (step_params ? step_params->position : base_position) + row;
    const float tau =
        is_swa ? 1.0f
               : (1.0f
                  + kLogScaleAlpha
                        * logf(fmaxf(1.0f, float(pos + 1u) * (1.0f / kLogScaleFloor))));

    if (task < 24u) {
        const unsigned h = task;
        float* ptr = q + (std::size_t(row) * G::n_heads + h) * G::head_dim;
        float val = ptr[d] * q_clip[h * G::head_dim + d];
        const float sum_sq = block_sum_128(val * val, s_red);
        const float norm = sqrtf(sum_sq);
        const float factor = (norm > kQkClip ? (kQkClip / norm) : 1.0f) * tau;
        ptr[d] = val * factor;
    } else if (task < 48u) {
        if (d < 16u) {
            const unsigned h = task - 24u;
            float* ptr = r_cur + (std::size_t(row) * G::n_heads + h) * G::n_rel;
            const float val =
                (d < G::n_rel) ? (ptr[d] * rel_clip[h * G::n_rel + d]) : 0.0f;
            float sq = val * val;
#pragma unroll
            for (unsigned off = 8; off; off >>= 1)
                sq += __shfl_xor_sync(0x0000ffffu, sq, off);
            if (d < G::n_rel) {
                const float norm = sqrtf(sq);
                const float factor = (norm > kRelClip ? (kRelClip / norm) : 1.0f) * tau;
                ptr[d] = val * factor;
            }
        }
    } else {
        const bool is_k = task < 56u;
        const unsigned kh = is_k ? (task - 48u) : (task - 56u);
        const float* src =
            (is_k ? k : v) + (std::size_t(row) * G::n_kv_heads + kh) * G::head_dim;
        const float raw = src[d];
        const float sum_sq = block_sum_128(raw * raw, s_red);
        float val;
        if (is_k) {
            const float norm = sqrtf(sum_sq);
            const float factor = norm > kQkClip ? (kQkClip / norm) : 1.0f;
            val = raw * factor;
        } else {
            const float inv = rsqrtf(sum_sq * (1.0f / float(G::head_dim)) + kRmsEps);
            val = raw * inv;
        }
        // Warp-local 32-element Q8_0 quantization (zero extra barriers).
        float amax = fabsf(val);
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int qv = __float2int_rn(val * inv_s);
        qv = max(-127, min(127, qv));

        const unsigned slot_k =
            ring_mask ? (pos & ring_mask) : (ring_cap ? (pos % ring_cap) : pos);
        unsigned char* dst_row =
            (is_k ? kv_keys : kv_vals) + std::size_t(slot_k) * G::kv_q8_row_bytes;
        reinterpret_cast<signed char*>(dst_row)[kh * G::head_dim + d] =
            static_cast<signed char>(qv);
        if ((d & 31u) == 0u) {
            reinterpret_cast<__half*>(
                dst_row + G::kv_q8_scales_offset
            )[kh * 4u + (d >> 5)] = __float2half_rn(scale);
        }
    }
}

// Single-row fused K shortconv + V shortconv + Q/R/K clip + V RMSNorm + tau + Q8_0 KV
// store. Replaces 3 sequential launches (k_conv + v_conv + qkvr_prep_kv_store) with
// ONE! Grid: 64 blocks, Block: 128 threads.
__global__ void inkling_kv_conv_qkvr_store_decode_kernel(
    float* __restrict__ q,
    float* __restrict__ r_cur,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ kw0,
    const float* __restrict__ kw1,
    const float* __restrict__ kw2,
    const float* __restrict__ kw3,
    const float* __restrict__ k_dyn,
    float* __restrict__ k_conv_state,
    const float* __restrict__ vw0,
    const float* __restrict__ vw1,
    const float* __restrict__ vw2,
    const float* __restrict__ vw3,
    const float* __restrict__ v_dyn,
    float* __restrict__ v_conv_state,
    float kv_conv_scale,
    const float* __restrict__ q_clip,
    const float* __restrict__ rel_clip,
    unsigned char* __restrict__ kv_keys,
    unsigned char* __restrict__ kv_vals,
    const StepParams* __restrict__ step_params,
    unsigned base_position,
    unsigned ring_cap,
    unsigned ring_mask,
    bool is_swa
) {
    __shared__ float s_red[4];
    const unsigned task = blockIdx.x;
    const unsigned d = threadIdx.x;
    const unsigned pos = step_params ? step_params->position : base_position;
    const float tau =
        is_swa ? 1.0f
               : (1.0f
                  + kLogScaleAlpha
                        * logf(fmaxf(1.0f, float(pos + 1u) * (1.0f / kLogScaleFloor))));

    if (task < 24u) {
        const unsigned h = task;
        float* ptr = q + std::size_t(h) * G::head_dim;
        const float val = ptr[d] * q_clip[h * G::head_dim + d];
        const float sum_sq = block_sum_128(val * val, s_red);
        const float norm = sqrtf(sum_sq);
        const float factor = (norm > kQkClip ? (kQkClip / norm) : 1.0f) * tau;
        ptr[d] = val * factor;
    } else if (task < 48u) {
        if (d < 16u) {
            const unsigned h = task - 24u;
            float* ptr = r_cur + std::size_t(h) * G::n_rel;
            const float val =
                (d < G::n_rel) ? (ptr[d] * rel_clip[h * G::n_rel + d]) : 0.0f;
            float sq = val * val;
#pragma unroll
            for (unsigned off = 8; off; off >>= 1)
                sq += __shfl_xor_sync(0x0000ffffu, sq, off);
            if (d < G::n_rel) {
                const float norm = sqrtf(sq);
                const float factor = (norm > kRelClip ? (kRelClip / norm) : 1.0f) * tau;
                ptr[d] = val * factor;
            }
        }
    } else {
        const bool is_k = task < 56u;
        const unsigned kh = is_k ? (task - 48u) : (task - 56u);
        const unsigned c = kh * G::head_dim + d;
        const float x = (is_k ? k_raw : v_raw)[c];
        float* hist = (is_k ? k_conv_state : v_conv_state) + std::size_t(c) * 3u;
        const float h0 = hist[0], h1 = hist[1], h2 = hist[2];
        const float* dyn = is_k ? k_dyn : v_dyn;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        if (dyn) {
            const float* tp = dyn + kh * 4u;
            t0 = tp[0];
            t1 = tp[1];
            t2 = tp[2];
            t3 = tp[3];
        }
        const float w0v = (is_k ? kw0 : vw0)[c];
        const float w1v = (is_k ? kw1 : vw1)[c];
        const float w2v = (is_k ? kw2 : vw2)[c];
        const float w3v = (is_k ? kw3 : vw3)[c];
        const float acc =
            h0 * (w0v + t3) + h1 * (w1v + t2) + h2 * (w2v + t1) + x * (w3v + t0);
        const float raw = (x + acc) * kv_conv_scale;
        hist[0] = h1;
        hist[1] = h2;
        hist[2] = x;

        const float sum_sq = block_sum_128(raw * raw, s_red);
        float val;
        if (is_k) {
            const float norm = sqrtf(sum_sq);
            const float factor = norm > kQkClip ? (kQkClip / norm) : 1.0f;
            val = raw * factor;
        } else {
            const float inv = rsqrtf(sum_sq * (1.0f / float(G::head_dim)) + kRmsEps);
            val = raw * inv;
        }
        float amax = fabsf(val);
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int qv = max(-127, min(127, __float2int_rn(val * inv_s)));

        const unsigned slot_k =
            ring_mask ? (pos & ring_mask) : (ring_cap ? (pos % ring_cap) : pos);
        unsigned char* dst_row =
            (is_k ? kv_keys : kv_vals) + std::size_t(slot_k) * G::kv_q8_row_bytes;
        reinterpret_cast<signed char*>(dst_row)[c] = static_cast<signed char>(qv);
        if ((d & 31u) == 0u) {
            reinterpret_cast<__half*>(
                dst_row + G::kv_q8_scales_offset
            )[kh * 4u + (d >> 5)] = __float2half_rn(scale);
        }
    }
}

// GQA-grouped vectorized Q8_0 decode attention stage 1 with fixed adaptive split-K.
// GQA-grouped INT8 __dp4a + 16-lane coalesced LDG.64 Q8_0 decode attention stage 1.
// Grid: dim3(n_kv_heads=8, num_splits, rows), Block: 128 threads (8 x 16-lane groups).
// Quantizes Q to Q8 in registers, uses __dp4a for Q.K, base-2 exp2f (MUFU.EX2) online
// softmax, 1-to-1 16-lane rel_bias (zero divergence), and reads each KV head ONCE for
// all 3 grouped Q heads across 8 concurrent KV tokens per CTA iteration.
__global__ void inkling_decode_attention_q8_kernel(
    const float* __restrict__ q,
    const float* __restrict__ rel_q,
    const float* __restrict__ rel_bias,
    const unsigned char* __restrict__ keys,
    const unsigned char* __restrict__ values,
    float* __restrict__ partial,
    const StepParams* __restrict__ step_params,
    unsigned base_position,
    unsigned window,
    unsigned ring_cap,
    unsigned ring_mask,
    float scale
) {
    constexpr unsigned GQA = G::n_heads / G::n_kv_heads;  // 3
    constexpr unsigned dim = G::head_dim;                 // 128
    constexpr unsigned groups = 8u;                       // 128 / 16 = 8 half-warps
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const unsigned kv = blockIdx.x;
    const unsigned split = blockIdx.y;
    const unsigned row = blockIdx.z;
    const unsigned num_splits = gridDim.y;
    const unsigned grp = threadIdx.x >> 4;   // 0..7
    const unsigned sub = threadIdx.x & 15u;  // 0..15

    const unsigned position = step_params ? step_params->position : base_position;
    const unsigned pos_q = position + row;
    const unsigned pos_k_min =
        (window && pos_q + 1u > window) ? (pos_q + 1u - window) : 0u;
    const unsigned visible = pos_q - pos_k_min + 1u;

    const unsigned per_split = max(32u, (visible + num_splits - 1u) / num_splits);
    const unsigned begin = split * per_split;
    if (begin >= visible) {
        if (threadIdx.x < GQA) {
            const unsigned head = kv * GQA + threadIdx.x;
            float* out = partial
                         + ((std::size_t(row) * G::n_heads + head) * num_splits + split)
                               * (dim + 2u);
            out[0] = -INFINITY;
            out[1] = 0.0f;
        }
        return;
    }
    const unsigned end = min(visible, begin + per_split);

    __shared__ float s_wm[GQA][groups];
    __shared__ float s_wl[GQA][groups];
    __shared__ __align__(16) float s_wacc[GQA][groups][dim];

    // Each lane `sub` (0..15) owns 8 contiguous dims [sub*8 .. sub*8+7] in Q8 block
    // (sub >> 2), plus exact 1-to-1 rel_q[sub] in registers (zero SMEM rel_q reads!).
    int32_t qi0[GQA], qi1[GQA];
    float q_scale_log2[GQA];
    float rq[GQA];
    float m[GQA];
    float l[GQA];
    float4 acc0[GQA], acc1[GQA];

    auto pack4_i8 = [](float a, float b, float c, float d, float inv_d) -> int32_t {
        const unsigned b0 =
            static_cast<unsigned>(max(-127, min(127, __float2int_rn(a * inv_d))))
            & 0xffu;
        const unsigned b1 =
            static_cast<unsigned>(max(-127, min(127, __float2int_rn(b * inv_d))))
            & 0xffu;
        const unsigned b2 =
            static_cast<unsigned>(max(-127, min(127, __float2int_rn(c * inv_d))))
            & 0xffu;
        const unsigned b3 =
            static_cast<unsigned>(max(-127, min(127, __float2int_rn(d * inv_d))))
            & 0xffu;
        return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    };

#pragma unroll
    for (unsigned g = 0; g < GQA; ++g) {
        const unsigned head = kv * GQA + g;
        const auto* q4 = reinterpret_cast<const float4*>(
            q + (std::size_t(row) * G::n_heads + head) * dim
        );
        const float4 raw0 = q4[sub * 2u];
        const float4 raw1 = q4[sub * 2u + 1u];
        float amax = fmaxf(
            fmaxf(
                fmaxf(fabsf(raw0.x), fabsf(raw0.y)), fmaxf(fabsf(raw0.z), fabsf(raw0.w))
            ),
            fmaxf(
                fmaxf(fabsf(raw1.x), fabsf(raw1.y)), fmaxf(fabsf(raw1.z), fabsf(raw1.w))
            )
        );
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float qd = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        qi0[g] = pack4_i8(raw0.x, raw0.y, raw0.z, raw0.w, inv_d);
        qi1[g] = pack4_i8(raw1.x, raw1.y, raw1.z, raw1.w, inv_d);
        q_scale_log2[g] = qd * scale * kLog2E;
        rq[g] = rel_q[(std::size_t(row) * G::n_heads + head) * G::n_rel + sub] * kLog2E;
        m[g] = -INFINITY;
        l[g] = 0.0f;
        acc0[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        acc1[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const unsigned blk = sub >> 2;  // 0..3
    const unsigned hmask = (threadIdx.x & 16u) ? 0xffff0000u : 0x0000ffffu;
    const std::size_t kv_off = std::size_t(kv) * dim;
    const std::size_t sc_off = std::size_t(kv) * 4u + blk;

    for (unsigned t = begin + grp; t < end; t += groups) {
        const unsigned pos_k = pos_k_min + t;
        const unsigned slot_k =
            ring_mask ? (pos_k & ring_mask) : (ring_cap ? (pos_k % ring_cap) : pos_k);
        const unsigned char* k_row = keys + std::size_t(slot_k) * G::kv_q8_row_bytes;
        const uint2 k2 = reinterpret_cast<const uint2*>(k_row + kv_off)[sub];
        const float ks = __half2float(
            reinterpret_cast<const __half*>(k_row + G::kv_q8_scales_offset)[sc_off]
        );

        float score[GQA];
#pragma unroll
        for (unsigned g = 0; g < GQA; ++g) {
            int32_t idot = __dp4a(qi0[g], static_cast<int32_t>(k2.x), 0);
            idot = __dp4a(qi1[g], static_cast<int32_t>(k2.y), idot);
            float dot = float(idot) * (q_scale_log2[g] * ks);
#pragma unroll
            for (unsigned off = 8; off; off >>= 1)
                dot += __shfl_xor_sync(hmask, dot, off);
            score[g] = dot;
        }

        const unsigned dist = pos_q - pos_k;
        if (dist < G::n_rel_extent) {
            const float rb = rel_bias[std::size_t(dist) * G::n_rel + sub];
#pragma unroll
            for (unsigned g = 0; g < GQA; ++g) {
                float rd = rq[g] * rb;
#pragma unroll
                for (unsigned off = 8; off; off >>= 1)
                    rd += __shfl_xor_sync(hmask, rd, off);
                score[g] += rd;
            }
        }

        const unsigned char* v_row = values + std::size_t(slot_k) * G::kv_q8_row_bytes;
        const uint2 v2 = reinterpret_cast<const uint2*>(v_row + kv_off)[sub];
        const float vs = __half2float(
            reinterpret_cast<const __half*>(v_row + G::kv_q8_scales_offset)[sc_off]
        );
        const float v0 = float(static_cast<signed char>(v2.x & 0xffu));
        const float v1 = float(static_cast<signed char>((v2.x >> 8) & 0xffu));
        const float v2f = float(static_cast<signed char>((v2.x >> 16) & 0xffu));
        const float v3 = float(static_cast<signed char>((v2.x >> 24) & 0xffu));
        const float v4 = float(static_cast<signed char>(v2.y & 0xffu));
        const float v5 = float(static_cast<signed char>((v2.y >> 8) & 0xffu));
        const float v6 = float(static_cast<signed char>((v2.y >> 16) & 0xffu));
        const float v7 = float(static_cast<signed char>((v2.y >> 24) & 0xffu));

#pragma unroll
        for (unsigned g = 0; g < GQA; ++g) {
            const float new_m = fmaxf(m[g], score[g]);
            const float corr = isfinite(m[g]) ? exp2f(m[g] - new_m) : 0.0f;
            const float p = exp2f(score[g] - new_m);
            const float pv = p * vs;
            m[g] = new_m;
            l[g] = fmaf(l[g], corr, p);
            acc0[g].x = fmaf(pv, v0, acc0[g].x * corr);
            acc0[g].y = fmaf(pv, v1, acc0[g].y * corr);
            acc0[g].z = fmaf(pv, v2f, acc0[g].z * corr);
            acc0[g].w = fmaf(pv, v3, acc0[g].w * corr);
            acc1[g].x = fmaf(pv, v4, acc1[g].x * corr);
            acc1[g].y = fmaf(pv, v5, acc1[g].y * corr);
            acc1[g].z = fmaf(pv, v6, acc1[g].z * corr);
            acc1[g].w = fmaf(pv, v7, acc1[g].w * corr);
        }
    }

    // Store each half-warp's partial (m in ln space, l, acc[128]) and merge across 8
    // groups.
#pragma unroll
    for (unsigned g = 0; g < GQA; ++g) {
        if (sub == 0u) {
            s_wm[g][grp] = isfinite(m[g]) ? (m[g] * kLn2) : -INFINITY;
            s_wl[g][grp] = l[g];
        }
        auto* dst4 = reinterpret_cast<float4*>(s_wacc[g][grp]);
        dst4[sub * 2u] = acc0[g];
        dst4[sub * 2u + 1u] = acc1[g];
    }
    __syncthreads();

    const unsigned d = threadIdx.x;  // 0..127
#pragma unroll
    for (unsigned g = 0; g < GQA; ++g) {
        float mg = -INFINITY;
#pragma unroll
        for (unsigned w = 0; w < groups; ++w)
            if (s_wl[g][w] > 0.0f)
                mg = fmaxf(mg, s_wm[g][w]);
        float lg = 0.0f;
        float og = 0.0f;
        if (isfinite(mg)) {
#pragma unroll
            for (unsigned w = 0; w < groups; ++w) {
                if (s_wl[g][w] > 0.0f) {
                    const float sc = expf(s_wm[g][w] - mg);
                    lg += s_wl[g][w] * sc;
                    og = fmaf(s_wacc[g][w][d], sc, og);
                }
            }
        }
        const unsigned head = kv * GQA + g;
        float* out = partial
                     + ((std::size_t(row) * G::n_heads + head) * num_splits + split)
                           * (dim + 2u);
        if (d == 0u) {
            out[0] = mg;
            out[1] = lg;
        }
        out[2u + d] = og;
    }
}

// Stage 2 combine + virtual sink + fused sigmoid output gate (+ optional Q8 store).
__global__ void inkling_res_attention_combine_gated_kernel(
    const float* __restrict__ partial,
    const float* __restrict__ sinks,
    const float* __restrict__ gate,
    float* __restrict__ out,
    const StepParams* __restrict__ step_params,
    unsigned base_position,
    unsigned window,
    unsigned max_segments,
    Q8Block* __restrict__ out_q8 = nullptr
) {
    constexpr unsigned dim = G::head_dim;
    const unsigned row = blockIdx.x, head = blockIdx.y;
    const unsigned d = threadIdx.x;  // 0..127
    const unsigned position = step_params ? step_params->position : base_position;
    const unsigned pos_q = position + row;
    const unsigned visible = (window && pos_q + 1u > window) ? window : (pos_q + 1u);
    const unsigned per_split = max(32u, (visible + max_segments - 1u) / max_segments);
    const unsigned active_segs =
        min(max_segments, (visible + per_split - 1u) / per_split);

    const float* in =
        partial + (std::size_t(row) * G::n_heads + head) * max_segments * (dim + 2u);
    const float sink_logit = sinks[std::size_t(row) * G::n_heads + head];
    float maximum = sink_logit;
    for (unsigned z = 0; z < active_segs; ++z)
        if (in[z * (dim + 2u) + 1u] > 0.0f)
            maximum = fmaxf(maximum, in[z * (dim + 2u)]);
    float total = expf(sink_logit - maximum);
    float sum = 0.0f;
    for (unsigned z = 0; z < active_segs; ++z) {
        const float seg_total = in[z * (dim + 2u) + 1u];
        if (seg_total > 0.0f) {
            const float scale = expf(in[z * (dim + 2u)] - maximum);
            total += seg_total * scale;
            sum = fmaf(in[z * (dim + 2u) + 2u + d], scale, sum);
        }
    }
    const std::size_t idx = (std::size_t(row) * G::n_heads + head) * dim + d;
    const float g = gate[idx];
    const float sig = 1.0f / (1.0f + expf(-g));
    const float y = (sum / total) * sig;
    out[idx] = y;
    if (out_q8) {
        warp_quantize_q8_store(
            y, out_q8 + (std::size_t(row) * G::n_heads + head) * 4u + (d >> 5)
        );
    }
}

// Single-pass Register-Accumulated FlashAttention-2 Tensor Core Prefill (Q8_0 KV,
// GQA-grouped, causal + SWA tile skipping, relative position bias, fused virtual sink +
// sigmoid gate). Grid: dim3(ceil(rows / 16), n_kv_heads=8), Block: 192 threads (6
// warps). Uses Ampere/Ada mma.sync.m16n8k16 + ldmatrix with Bc=64, LDG.128 KV dequant,
// padded bank-conflict-free SMEM (44.6 KB <= 48 KB), and persistent register O
// accumulators (zero Step E SMEM round-trips; 5 barriers per 64 KV tokens vs 24
// previously!).
__global__ __launch_bounds__(192, 2) void inkling_prefill_fa2_q8_kernel(
    const float* __restrict__ q,
    const float* __restrict__ rel_q,
    const float* __restrict__ rel_bias,
    const unsigned char* __restrict__ keys,
    const unsigned char* __restrict__ values,
    const float* __restrict__ sinks,
    const float* __restrict__ gate,
    float* __restrict__ out,
    unsigned rows,
    unsigned base_position,
    unsigned window,
    unsigned ring_cap,
    unsigned ring_mask,
    float qk_scale,
    Q8Block* __restrict__ out_q8 = nullptr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr unsigned Br = 16u;
    constexpr unsigned Bc = 64u;
    constexpr unsigned GQA = G::n_heads / G::n_kv_heads;  // 3
    constexpr unsigned M = Br * GQA;                      // 48
    constexpr unsigned dim = G::head_dim;                 // 128
    constexpr unsigned kDimPad =
        dim + 8u;                        // 136 (272 B, 16B-aligned, no bank conflict)
    constexpr unsigned kPPad = Bc + 8u;  // 72  (144 B, 16B-aligned, no bank conflict)

    const unsigned row_base = blockIdx.x * Br;
    const unsigned kv = blockIdx.y;
    const unsigned valid_rows = min(Br, rows - row_base);
    const unsigned tid = threadIdx.x;  // 0..191
    const unsigned warp = tid >> 5;    // 0..5
    const unsigned lane = tid & 31u;   // 0..31
    const unsigned grp = lane >> 2;    // 0..7
    const unsigned sub = lane & 3u;    // 0..3
    const unsigned w_g = warp >> 1;    // 0..2 (16 rows each)
    const unsigned w_c = warp & 1u;  // 0..1 (32 KV cols in QK^T, 64 output dims in PV)

    __shared__ __align__(16) __half s_Q[M][kDimPad];
    __shared__ __align__(16) __half s_KV[Bc][kDimPad];

    __shared__ __align__(16) union {
        float S[M][Bc];
        __half P[M][kPPad];
    } u_sp;

    __shared__ float s_rel_q[M][G::n_rel];
    __shared__ float s_m[M];
    __shared__ float s_l[M];
    __shared__ float s_corr[M];

    // 1. Preload Q [48, 128] -> FP16, rel_q [48, 12] -> F32, and virtual sinks -> (m,
    // l).
    for (unsigned idx = tid; idx < M * (dim / 4u); idx += 192u) {
        const unsigned r_idx = idx >> 5;
        const unsigned v4 = idx & 31u;
        const unsigned g = r_idx >> 4;
        const unsigned r_loc = r_idx & 15u;
        __half2* dst2 = reinterpret_cast<__half2*>(&s_Q[r_idx][v4 * 4u]);
        if (r_loc < valid_rows) {
            const unsigned h = kv * GQA + g;
            const float4 qf = reinterpret_cast<const float4*>(
                q + (std::size_t(row_base + r_loc) * G::n_heads + h) * dim
            )[v4];
            dst2[0] = __float22half2_rn(make_float2(qf.x, qf.y));
            dst2[1] = __float22half2_rn(make_float2(qf.z, qf.w));
        } else {
            const __half2 zero2 = __float2half2_rn(0.0f);
            dst2[0] = zero2;
            dst2[1] = zero2;
        }
    }
    for (unsigned idx = tid; idx < M * G::n_rel; idx += 192u) {
        const unsigned r_idx = idx / G::n_rel;
        const unsigned m_i = idx % G::n_rel;
        const unsigned g = r_idx >> 4;
        const unsigned r_loc = r_idx & 15u;
        if (r_loc < valid_rows) {
            const unsigned h = kv * GQA + g;
            s_rel_q[r_idx][m_i] = rel_q
                [(std::size_t(row_base + r_loc) * G::n_heads + h) * G::n_rel + m_i];
        } else {
            s_rel_q[r_idx][m_i] = 0.0f;
        }
    }
    if (tid < M) {
        const unsigned g = tid >> 4;
        const unsigned r_loc = tid & 15u;
        if (r_loc < valid_rows) {
            const unsigned h = kv * GQA + g;
            s_m[tid] = sinks[std::size_t(row_base + r_loc) * G::n_heads + h];
        } else {
            s_m[tid] = 0.0f;
        }
        s_l[tid] = 1.0f;
    }
    __syncthreads();

    // Persistent register O accumulators: each warp owns 16 rows x 64 output dims
    // (8 m16n8 tiles = 32 float registers, zero SMEM bounces!).
    float reg_O[8][4];
#pragma unroll
    for (unsigned ni = 0u; ni < 8u; ++ni) {
        reg_O[ni][0] = 0.0f;
        reg_O[ni][1] = 0.0f;
        reg_O[ni][2] = 0.0f;
        reg_O[ni][3] = 0.0f;
    }

    const unsigned min_pos_q = base_position + row_base;
    const unsigned max_pos_q = base_position + row_base + valid_rows - 1u;
    const unsigned k_start =
        (window && min_pos_q + 1u > window) ? (min_pos_q + 1u - window) : 0u;
    const unsigned k_end = max_pos_q + 1u;
    const std::size_t kv_off = std::size_t(kv) * dim;

    auto load_kv_tile = [&](const unsigned char* base_ptr,
                            unsigned tile_k,
                            unsigned tile_len) {
        // 64 rows x 8 uint4 (16 bytes = 16 int8 each) = 512 LDG.128 loads across 192
        // threads.
        for (unsigned idx = tid; idx < Bc * (dim / 16u); idx += 192u) {
            const unsigned j = idx >> 3;       // 0..63
            const unsigned pack16 = idx & 7u;  // 0..7 (half-Q8 block index)
            __half2* dst2 = reinterpret_cast<__half2*>(&s_KV[j][pack16 * 16u]);
            if (j < tile_len) {
                const unsigned pos_k = tile_k + j;
                const unsigned slot_k = ring_mask
                                            ? (pos_k & ring_mask)
                                            : (ring_cap ? (pos_k % ring_cap) : pos_k);
                const unsigned char* row_p =
                    base_ptr + std::size_t(slot_k) * G::kv_q8_row_bytes;
                const uint4 q4 = reinterpret_cast<const uint4*>(row_p + kv_off)[pack16];
                const float sc = __half2float(
                    reinterpret_cast<const __half*>(
                        row_p + G::kv_q8_scales_offset
                    )[kv * 4u + (pack16 >> 1)]
                );
                auto unpack4_h2 = [&](uint32_t w, __half2* out2) {
                    out2[0] = __float22half2_rn(make_float2(
                        float(static_cast<signed char>(w & 0xffu)) * sc,
                        float(static_cast<signed char>((w >> 8) & 0xffu)) * sc
                    ));
                    out2[1] = __float22half2_rn(make_float2(
                        float(static_cast<signed char>((w >> 16) & 0xffu)) * sc,
                        float(static_cast<signed char>((w >> 24) & 0xffu)) * sc
                    ));
                };
                unpack4_h2(q4.x, dst2 + 0);
                unpack4_h2(q4.y, dst2 + 2);
                unpack4_h2(q4.z, dst2 + 4);
                unpack4_h2(q4.w, dst2 + 6);
            } else {
                const __half2 zero2 = __float2half2_rn(0.0f);
#pragma unroll
                for (unsigned z = 0u; z < 8u; ++z)
                    dst2[z] = zero2;
            }
        }
    };

    for (unsigned tile_k = k_start; tile_k < k_end; tile_k += Bc) {
        const unsigned tile_len = min(Bc, k_end - tile_k);

        // Step A: LDG.128 dequantize K Q8_0 [tile_len, 128] -> s_KV [64, 136] FP16.
        load_kv_tile(keys, tile_k, tile_len);
        __syncthreads();

        // Step B: mma.sync.m16n8k16 Q * K^T -> u_sp.S [48, 64] (each warp = 16x32).
        {
            float s_acc[4][4];
#pragma unroll
            for (unsigned ni = 0u; ni < 4u; ++ni) {
                s_acc[ni][0] = 0.0f;
                s_acc[ni][1] = 0.0f;
                s_acc[ni][2] = 0.0f;
                s_acc[ni][3] = 0.0f;
            }
#pragma unroll
            for (unsigned k = 0u; k < dim; k += 16u) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(
                    a0, a1, a2, a3, &s_Q[w_g * 16u + (lane & 15u)][k + (lane >> 4) * 8u]
                );
#pragma unroll
                for (unsigned ni = 0u; ni < 4u; ++ni) {
                    const unsigned n_base = w_c * 32u + ni * 8u;
                    uint32_t b0, b1;
                    ldmatrix_x2(
                        b0, b1, &s_KV[n_base + (lane & 7u)][k + ((lane >> 3) & 1u) * 8u]
                    );
                    mma_m16n8k16_f16_f32(
                        s_acc[ni][0],
                        s_acc[ni][1],
                        s_acc[ni][2],
                        s_acc[ni][3],
                        a0,
                        a1,
                        a2,
                        a3,
                        b0,
                        b1
                    );
                }
            }
            const unsigned r_top = w_g * 16u + grp;
            const unsigned r_bot = r_top + 8u;
#pragma unroll
            for (unsigned ni = 0u; ni < 4u; ++ni) {
                const unsigned c_even = w_c * 32u + ni * 8u + sub * 2u;
                u_sp.S[r_top][c_even] = s_acc[ni][0];
                u_sp.S[r_top][c_even + 1u] = s_acc[ni][1];
                u_sp.S[r_bot][c_even] = s_acc[ni][2];
                u_sp.S[r_bot][c_even + 1u] = s_acc[ni][3];
            }
        }
        __syncthreads();

        // Step C: Causal + SWA + Rel-bias + Online Softmax over Bc=64 (2 cols/lane).
        // Buffer FP16 weights in registers so u_sp.P can reuse u_sp.S safely!
        __half p0_reg[8];
        __half p1_reg[8];
        const unsigned c0 = lane;
        const unsigned c1 = lane + 32u;
        const unsigned pos_k0 = tile_k + c0;
        const unsigned pos_k1 = tile_k + c1;
#pragma unroll
        for (unsigned ri = 0u; ri < 8u; ++ri) {
            const unsigned r_idx = warp * 8u + ri;
            const unsigned r_loc = r_idx & 15u;
            const unsigned pos_q = base_position + row_base + r_loc;
            const unsigned pos_k_min =
                (window && pos_q + 1u > window) ? (pos_q + 1u - window) : 0u;
            const bool v0 = (r_loc < valid_rows) && (c0 < tile_len) && (pos_k0 <= pos_q)
                            && (pos_k0 >= pos_k_min);
            const bool v1 = (r_loc < valid_rows) && (c1 < tile_len) && (pos_k1 <= pos_q)
                            && (pos_k1 >= pos_k_min);
            float sc0 = -INFINITY;
            if (v0) {
                sc0 = u_sp.S[r_idx][c0] * qk_scale;
                const unsigned dist = pos_q - pos_k0;
                if (dist < G::n_rel_extent) {
                    float rd = 0.0f;
                    const float* rb = rel_bias + std::size_t(dist) * G::n_rel;
#pragma unroll
                    for (unsigned mi = 0u; mi < G::n_rel; ++mi)
                        rd = fmaf(s_rel_q[r_idx][mi], rb[mi], rd);
                    sc0 += rd;
                }
            }
            float sc1 = -INFINITY;
            if (v1) {
                sc1 = u_sp.S[r_idx][c1] * qk_scale;
                const unsigned dist = pos_q - pos_k1;
                if (dist < G::n_rel_extent) {
                    float rd = 0.0f;
                    const float* rb = rel_bias + std::size_t(dist) * G::n_rel;
#pragma unroll
                    for (unsigned mi = 0u; mi < G::n_rel; ++mi)
                        rd = fmaf(s_rel_q[r_idx][mi], rb[mi], rd);
                    sc1 += rd;
                }
            }
            float row_max = fmaxf(sc0, sc1);
#pragma unroll
            for (unsigned off = 16u; off; off >>= 1)
                row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));

            const float m_old = s_m[r_idx];
            const float new_m = fmaxf(m_old, row_max);
            const float corr = expf(m_old - new_m);
            const float p0 = v0 ? expf(sc0 - new_m) : 0.0f;
            const float p1 = v1 ? expf(sc1 - new_m) : 0.0f;
            float row_sum = p0 + p1;
#pragma unroll
            for (unsigned off = 16u; off; off >>= 1)
                row_sum += __shfl_xor_sync(0xffffffffu, row_sum, off);

            p0_reg[ri] = __float2half_rn(p0);
            p1_reg[ri] = __float2half_rn(p1);
            if (lane == 0u) {
                s_m[r_idx] = new_m;
                s_l[r_idx] = s_l[r_idx] * corr + row_sum;
                s_corr[r_idx] = corr;
            }
        }
        __syncthreads();

        // Step C2 + D combined before ONE barrier: store s_P + LDG.128 dequantize V!
#pragma unroll
        for (unsigned ri = 0u; ri < 8u; ++ri) {
            const unsigned r_idx = warp * 8u + ri;
            u_sp.P[r_idx][c0] = p0_reg[ri];
            u_sp.P[r_idx][c1] = p1_reg[ri];
        }
        load_kv_tile(values, tile_k, tile_len);
        __syncthreads();

        // Step E: Rescale persistent reg_O in registers + mma.sync.m16n8k16 P * V
        // directly into reg_O (ZERO barriers, ZERO SMEM round-trips!).
        const float corr_top = s_corr[w_g * 16u + grp];
        const float corr_bot = s_corr[w_g * 16u + grp + 8u];
#pragma unroll
        for (unsigned ni = 0u; ni < 8u; ++ni) {
            reg_O[ni][0] *= corr_top;
            reg_O[ni][1] *= corr_top;
            reg_O[ni][2] *= corr_bot;
            reg_O[ni][3] *= corr_bot;
        }
#pragma unroll
        for (unsigned k = 0u; k < Bc; k += 16u) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(
                a0, a1, a2, a3, &u_sp.P[w_g * 16u + (lane & 15u)][k + (lane >> 4) * 8u]
            );
#pragma unroll
            for (unsigned ni = 0u; ni < 8u; ++ni) {
                const unsigned d_base = w_c * 64u + ni * 8u;
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, &s_KV[k + (lane & 15u)][d_base]);
                mma_m16n8k16_f16_f32(
                    reg_O[ni][0],
                    reg_O[ni][1],
                    reg_O[ni][2],
                    reg_O[ni][3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1
                );
            }
        }
        __syncthreads();
    }

    // 2. Epilogue: divide by s_l (includes virtual sink) and apply fused sigmoid gate.
    //    When `out_q8` is non-null (no active LoRA on wo), also quantize directly to
    //    Q8Block in dead `s_KV` SMEM so `wo` reads Q8 without an `attn_out` round-trip.
    const unsigned h = kv * GQA + w_g;
    const unsigned r_loc_top = grp;
    const unsigned r_loc_bot = grp + 8u;
    const float inv_l_top = 1.0f / s_l[w_g * 16u + r_loc_top];
    const float inv_l_bot = 1.0f / s_l[w_g * 16u + r_loc_bot];
    if (out_q8) {
        // Each warp owns 8 rows x 64 dims = 2048 B inside dead s_KV (6*2048 = 12288 <=
        // 17408 B).
        float* s_ep = reinterpret_cast<float*>(s_KV) + warp * (8u * 64u);
        constexpr unsigned kBlocksPerRow = (G::n_heads * dim) >> 5;  // 96
        const unsigned blk_base = h * (dim >> 5) + w_c * 2u;
        auto emit_half = [&](unsigned r_off, float inv_l, int reg_hi) {
            const unsigned r_loc = r_off + grp;
            if (r_loc < valid_rows) {
                const std::size_t base =
                    (std::size_t(row_base + r_loc) * G::n_heads + h) * dim;
#pragma unroll
                for (unsigned ni = 0u; ni < 8u; ++ni) {
                    const unsigned c_loc = ni * 8u + sub * 2u;
                    const std::size_t i0 = base + w_c * 64u + c_loc;
                    const std::size_t i1 = i0 + 1u;
                    const float v0 =
                        (reg_O[ni][reg_hi] * inv_l) * (1.0f / (1.0f + expf(-gate[i0])));
                    const float v1 = (reg_O[ni][reg_hi + 1] * inv_l)
                                     * (1.0f / (1.0f + expf(-gate[i1])));
                    s_ep[grp * 64u + c_loc] = v0;
                    s_ep[grp * 64u + c_loc + 1u] = v1;
                }
            }
            __syncwarp();
            const unsigned max_r =
                min(8u, valid_rows > r_off ? (valid_rows - r_off) : 0u);
            for (unsigned r = 0u; r < max_r; ++r) {
                Q8Block* dst_b = out_q8
                                 + std::size_t(row_base + r_off + r) * kBlocksPerRow
                                 + blk_base;
                warp_quantize_q8_store(s_ep[r * 64u + lane], dst_b);
                warp_quantize_q8_store(s_ep[r * 64u + 32u + lane], dst_b + 1u);
            }
            __syncwarp();
        };
        emit_half(0u, inv_l_top, 0);
        emit_half(8u, inv_l_bot, 2);
    } else {
        if (r_loc_top < valid_rows) {
            const std::size_t base_top =
                (std::size_t(row_base + r_loc_top) * G::n_heads + h) * dim;
#pragma unroll
            for (unsigned ni = 0u; ni < 8u; ++ni) {
                const unsigned c_even = w_c * 64u + ni * 8u + sub * 2u;
                const std::size_t i0 = base_top + c_even;
                const std::size_t i1 = i0 + 1u;
                out[i0] =
                    (reg_O[ni][0] * inv_l_top) * (1.0f / (1.0f + expf(-gate[i0])));
                out[i1] =
                    (reg_O[ni][1] * inv_l_top) * (1.0f / (1.0f + expf(-gate[i1])));
            }
        }
        if (r_loc_bot < valid_rows) {
            const std::size_t base_bot =
                (std::size_t(row_base + r_loc_bot) * G::n_heads + h) * dim;
#pragma unroll
            for (unsigned ni = 0u; ni < 8u; ++ni) {
                const unsigned c_even = w_c * 64u + ni * 8u + sub * 2u;
                const std::size_t i0 = base_bot + c_even;
                const std::size_t i1 = i0 + 1u;
                out[i0] =
                    (reg_O[ni][2] * inv_l_bot) * (1.0f / (1.0f + expf(-gate[i0])));
                out[i1] =
                    (reg_O[ni][3] * inv_l_bot) * (1.0f / (1.0f + expf(-gate[i1])));
            }
        }
    }
#endif
}

// ============================================================================
// MoE routing, fused decode gate_up+SiTU & down+reduce, and prefill gather/scatter
// ============================================================================

// Top-8 MoE routing on GPU (warp-parallel 8-round selection across 4 warps).
// Grid: rows blocks, Block: 128 threads (1 thread per expert).
__global__ void inkling_moe_route_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ exp_bias,  // nullable
    unsigned* __restrict__ out_experts,  // [rows, 8]
    float* __restrict__ out_weights      // [rows, 8]
) {
    __shared__ float s_probs[G::n_experts];
    __shared__ float s_wval[4];
    __shared__ unsigned s_widx[4];
    __shared__ unsigned s_top_e[G::n_experts_used];
    const unsigned row = blockIdx.x;
    const unsigned e = threadIdx.x;
    const unsigned warp = e >> 5;
    const unsigned lane = e & 31u;
    const float logit = router_logits[std::size_t(row) * G::n_experts + e];
    const float prob = 1.0f / (1.0f + expf(-logit));
    s_probs[e] = prob;
    float my_score = prob + (exp_bias ? exp_bias[e] : 0.0f);
    __syncthreads();

    for (unsigned k = 0; k < G::n_experts_used; ++k) {
        float bv = my_score;
        unsigned bi = e;
#pragma unroll
        for (unsigned off = 16; off; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const unsigned oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (e == 0u) {
            float best_v = s_wval[0];
            unsigned best_i = s_widx[0];
#pragma unroll
            for (unsigned w = 1; w < 4u; ++w) {
                if (s_wval[w] > best_v || (s_wval[w] == best_v && s_widx[w] < best_i)) {
                    best_v = s_wval[w];
                    best_i = s_widx[w];
                }
            }
            s_top_e[k] = best_i;
        }
        __syncthreads();
        if (e == s_top_e[k])
            my_score = -INFINITY;
    }

    if (e == 0u) {
        double sum = 0.0;
        for (unsigned k = 0; k < G::n_experts_used; ++k)
            sum += double(s_probs[s_top_e[k]]);
        const float inv = kExpertScale / float(sum + double(kExpertNormEps));
        for (unsigned k = 0; k < G::n_experts_used; ++k) {
            const unsigned ex = s_top_e[k];
            out_experts[std::size_t(row) * G::n_experts_used + k] = ex;
            out_weights[std::size_t(row) * G::n_experts_used + k] = s_probs[ex] * inv;
        }
    }
}

// Fused decode (rows == 1) MoE router projection + top-8 routing in ONE launch.
// Grid: 64 CTAs (2 warps = 2 experts/CTA -> all 128 experts across 64 SMs),
// Block: 64 threads. The last CTA to finish performs warp-parallel top-8 selection
// (each thread handles 2 experts) and resets *done_counter to 0 so CUDA Graph replays
// are self-cleaning.
template <int Kind>
__global__ void inkling_moe_router_route_decode_kernel(
    const unsigned char* __restrict__ qs,
    const __half* __restrict__ scales,
    const Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    std::size_t qs_row_bytes,
    const float* __restrict__ exp_bias,   // nullable
    float* __restrict__ router_logits,    // [128]
    unsigned* __restrict__ done_counter,  // [1], zero-initialized
    unsigned* __restrict__ out_experts,   // [8]
    float* __restrict__ out_weights       // [8]
) {
    constexpr unsigned n_blocks = G::n_embd >> 5;  // 72
    __shared__ Q8Block s_x[Kind != kWKindF32 ? n_blocks : 1];
    __shared__ bool s_is_last;
    __shared__ float s_probs[G::n_experts];
    __shared__ float s_wval[2];
    __shared__ unsigned s_widx[2];
    __shared__ unsigned s_top_e[G::n_experts_used];

    if constexpr (Kind != kWKindF32)
        load_q8_shared(x_q8, s_x, n_blocks);

    const unsigned warp = threadIdx.x >> 5;  // 0..1
    const unsigned lane = threadIdx.x & 31u;
    const unsigned col = blockIdx.x * 2u + warp;
    if (col < G::n_experts) {
        const unsigned char* wrow = qs + std::size_t(col) * qs_row_bytes;
        float sum = 0.0f;
        if constexpr (Kind == kWKindF32) {
            const auto* wf = reinterpret_cast<const float4*>(wrow);
            const auto* xf = reinterpret_cast<const float4*>(x_f32);
            for (unsigned v = lane; v < (G::n_embd >> 2); v += 32u) {
                const float4 w = wf[v], x = xf[v];
                sum =
                    fmaf(w.x, x.x, fmaf(w.y, x.y, fmaf(w.z, x.z, fmaf(w.w, x.w, sum))));
            }
        } else {
            const __half* sc = scales + std::size_t(col) * n_blocks;
            for (unsigned b = lane; b < n_blocks; b += 32u) {
                const Q8Block xb = s_x[b];
                if constexpr (Kind == kWKindIQ4_NL)
                    sum += iq4nl_dot_q8_blk(wrow, sc, b, xb);
                else
                    sum += q8_0_dot_q8_blk(wrow, sc, b, xb);
            }
        }
#pragma unroll
        for (unsigned off = 16; off; off >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0u)
            router_logits[col] = sum;
    }

    __syncthreads();
    if (threadIdx.x == 0u) {
        __threadfence();
        const unsigned finished = atomicAdd(done_counter, 1u) + 1u;
        s_is_last = (finished == gridDim.x);
    }
    __syncthreads();
    if (!s_is_last)
        return;

    const unsigned e0 = threadIdx.x;        // 0..63
    const unsigned e1 = threadIdx.x + 64u;  // 64..127
    const float p0 = 1.0f / (1.0f + expf(-router_logits[e0]));
    const float p1 = 1.0f / (1.0f + expf(-router_logits[e1]));
    s_probs[e0] = p0;
    s_probs[e1] = p1;
    float sc0 = p0 + (exp_bias ? exp_bias[e0] : 0.0f);
    float sc1 = p1 + (exp_bias ? exp_bias[e1] : 0.0f);
    __syncthreads();

    // Warp-parallel 8-round top-1 extraction across 64 threads (2 experts/thread,
    // preserving lowest-index tie).
    for (unsigned k = 0; k < G::n_experts_used; ++k) {
        float bv = (sc1 > sc0) ? sc1 : sc0;
        unsigned bi = (sc1 > sc0) ? e1 : e0;
#pragma unroll
        for (unsigned off = 16; off; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const unsigned oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            const bool take1 = (s_wval[1] > s_wval[0])
                               || (s_wval[1] == s_wval[0] && s_widx[1] < s_widx[0]);
            s_top_e[k] = take1 ? s_widx[1] : s_widx[0];
        }
        __syncthreads();
        const unsigned picked = s_top_e[k];
        if (e0 == picked)
            sc0 = -INFINITY;
        if (e1 == picked)
            sc1 = -INFINITY;
    }

    if (threadIdx.x == 0u) {
        double sum = 0.0;
        for (unsigned k = 0; k < G::n_experts_used; ++k)
            sum += double(s_probs[s_top_e[k]]);
        const float inv = kExpertScale / float(sum + double(kExpertNormEps));
        for (unsigned k = 0; k < G::n_experts_used; ++k) {
            const unsigned ex = s_top_e[k];
            out_experts[k] = ex;
            out_weights[k] = s_probs[ex] * inv;
        }
        *done_counter = 0u;
    }
}

__device__ inline float situ_act(float g, float u) {
    const float g_act =
        kSituBeta * tanhf(g * (1.0f / kSituBeta)) * (1.0f / (1.0f + expf(-g)));
    const float u_act = kSituLinearBeta * tanhf(u * (1.0f / kSituLinearBeta));
    return g_act * u_act;
}

// Fused decode (rows == 1) indirect-GPU MoE gate_up + SiTU (+ optional fused Q8
// store!):
//   - WriteQ8 == true: Grid dim3(1152/32 = 36, 8) = 288 CTAs (1 concurrent wave!),
//     Block 256 threads (8 warps x 4 cols = 32 cols/CTA), LDG.128 1-lane-per-block,
//     quantizes directly to act_q8_out in SMEM (zero act_out HBM round-trip!).
//   - WriteQ8 == false (F32 down fallback): Grid dim3(1152/4 = 288, 8), Block 128.
template <int Kind, bool CheckNull = false, bool WriteQ8 = false>
__global__ void inkling_moe_decode_gate_up_situ_kernel(
    const unsigned* __restrict__ experts,  // [8]
    const unsigned char* const* __restrict__ gate_up_ptrs,
    const Q8Block* __restrict__ x_q8,
    const float* __restrict__ x_f32,
    float* __restrict__ act_out,  // [8, 1152] (used when !WriteQ8)
    std::size_t qs_row_bytes,
    std::size_t scales_offset,
    Q8Block* __restrict__ act_q8_out = nullptr  // [8, 36] (used when WriteQ8)
) {
    constexpr unsigned n_blocks = G::n_embd >> 5;  // 72
    const unsigned k = blockIdx.y;
    const unsigned e = experts[k];
    const unsigned char* w_base = gate_up_ptrs[e];
    if constexpr (CheckNull) {
        if (!w_base)
            return;
    }

    __shared__ Q8Block s_x[Kind != kWKindF32 ? n_blocks : 1];
    if constexpr (Kind != kWKindF32)
        load_q8_shared(x_q8, s_x, n_blocks);

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const auto* sc_base = reinterpret_cast<const __half*>(w_base + scales_offset);

    auto compute_col = [&](unsigned col) -> float {
        const unsigned char* w_gate = w_base + std::size_t(col) * qs_row_bytes;
        const unsigned char* w_up =
            w_base + std::size_t(col + G::n_ff_exp) * qs_row_bytes;
        float g_sum = 0.0f, u_sum = 0.0f;
        if constexpr (Kind == kWKindF32) {
            const auto* wg = reinterpret_cast<const float4*>(w_gate);
            const auto* wu = reinterpret_cast<const float4*>(w_up);
            const auto* xf = reinterpret_cast<const float4*>(x_f32);
            for (unsigned v = lane; v < (G::n_embd >> 2); v += 32u) {
                const float4 x = xf[v], g = wg[v], u = wu[v];
                g_sum = fmaf(g.x, x.x, g_sum);
                g_sum = fmaf(g.y, x.y, g_sum);
                g_sum = fmaf(g.z, x.z, g_sum);
                g_sum = fmaf(g.w, x.w, g_sum);
                u_sum = fmaf(u.x, x.x, u_sum);
                u_sum = fmaf(u.y, x.y, u_sum);
                u_sum = fmaf(u.z, x.z, u_sum);
                u_sum = fmaf(u.w, x.w, u_sum);
            }
        } else {
            const __half* sc_gate = sc_base + std::size_t(col) * n_blocks;
            const __half* sc_up = sc_base + std::size_t(col + G::n_ff_exp) * n_blocks;
            for (unsigned b = lane; b < n_blocks; b += 32u) {
                const Q8Block& xb = s_x[b];
                if constexpr (Kind == kWKindIQ4_NL) {
                    g_sum += iq4nl_dot_q8_blk(w_gate, sc_gate, b, xb);
                    u_sum += iq4nl_dot_q8_blk(w_up, sc_up, b, xb);
                } else {
                    g_sum += q8_0_dot_q8_blk(w_gate, sc_gate, b, xb);
                    u_sum += q8_0_dot_q8_blk(w_up, sc_up, b, xb);
                }
            }
        }
#pragma unroll
        for (unsigned off = 16; off; off >>= 1) {
            g_sum += __shfl_down_sync(0xffffffffu, g_sum, off);
            u_sum += __shfl_down_sync(0xffffffffu, u_sum, off);
        }
        return situ_act(g_sum, u_sum);
    };

    if constexpr (WriteQ8) {
        __shared__ float s_act32[32];
        const unsigned col_base = blockIdx.x * 32u + warp * 4u;
        float g_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (Kind == kWKindF32) {
            const auto* xf = reinterpret_cast<const float4*>(x_f32);
            for (unsigned v = lane; v < (G::n_embd >> 2); v += 32u) {
                const float4 x = xf[v];
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    const unsigned c = col_base + j;
                    const float4 g = reinterpret_cast<const float4*>(
                        w_base + std::size_t(c) * qs_row_bytes
                    )[v];
                    const float4 u = reinterpret_cast<const float4*>(
                        w_base + std::size_t(c + G::n_ff_exp) * qs_row_bytes
                    )[v];
                    g_sum[j] = fmaf(
                        g.x,
                        x.x,
                        fmaf(g.y, x.y, fmaf(g.z, x.z, fmaf(g.w, x.w, g_sum[j])))
                    );
                    u_sum[j] = fmaf(
                        u.x,
                        x.x,
                        fmaf(u.y, x.y, fmaf(u.z, x.z, fmaf(u.w, x.w, u_sum[j])))
                    );
                }
            }
        } else {
            // 100%-active 72-block path: 2 full 32-lane passes (0..31, 32..63) hoisting
            // s_x[b] across all 4 cols + 1 grouped 32-lane tail pass covering blocks
            // 64..71 across all 4 cols simultaneously (zero 24-lane warp tail waste!).
            const Q8Block xb0 = s_x[lane];
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const unsigned c = col_base + j;
                const unsigned char* w_gate = w_base + std::size_t(c) * qs_row_bytes;
                const unsigned char* w_up =
                    w_base + std::size_t(c + G::n_ff_exp) * qs_row_bytes;
                const __half* sc_gate = sc_base + std::size_t(c) * n_blocks;
                const __half* sc_up = sc_base + std::size_t(c + G::n_ff_exp) * n_blocks;
                if constexpr (Kind == kWKindIQ4_NL) {
                    g_sum[j] += iq4nl_dot_q8_blk(w_gate, sc_gate, lane, xb0);
                    u_sum[j] += iq4nl_dot_q8_blk(w_up, sc_up, lane, xb0);
                } else {
                    g_sum[j] += q8_0_dot_q8_blk(w_gate, sc_gate, lane, xb0);
                    u_sum[j] += q8_0_dot_q8_blk(w_up, sc_up, lane, xb0);
                }
            }
            const Q8Block xb1 = s_x[32u + lane];
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const unsigned c = col_base + j;
                const unsigned char* w_gate = w_base + std::size_t(c) * qs_row_bytes;
                const unsigned char* w_up =
                    w_base + std::size_t(c + G::n_ff_exp) * qs_row_bytes;
                const __half* sc_gate = sc_base + std::size_t(c) * n_blocks;
                const __half* sc_up = sc_base + std::size_t(c + G::n_ff_exp) * n_blocks;
                if constexpr (Kind == kWKindIQ4_NL) {
                    g_sum[j] += iq4nl_dot_q8_blk(w_gate, sc_gate, 32u + lane, xb1);
                    u_sum[j] += iq4nl_dot_q8_blk(w_up, sc_up, 32u + lane, xb1);
                } else {
                    g_sum[j] += q8_0_dot_q8_blk(w_gate, sc_gate, 32u + lane, xb1);
                    u_sum[j] += q8_0_dot_q8_blk(w_up, sc_up, 32u + lane, xb1);
                }
            }
            const unsigned jt = lane >> 3;          // 0..3
            const unsigned bt = 64u + (lane & 7u);  // 64..71
            const unsigned ct = col_base + jt;
            const Q8Block xbt = s_x[bt];
            float tg, tu;
            if constexpr (Kind == kWKindIQ4_NL) {
                tg = iq4nl_dot_q8_blk(
                    w_base + std::size_t(ct) * qs_row_bytes,
                    sc_base + std::size_t(ct) * n_blocks,
                    bt,
                    xbt
                );
                tu = iq4nl_dot_q8_blk(
                    w_base + std::size_t(ct + G::n_ff_exp) * qs_row_bytes,
                    sc_base + std::size_t(ct + G::n_ff_exp) * n_blocks,
                    bt,
                    xbt
                );
            } else {
                tg = q8_0_dot_q8_blk(
                    w_base + std::size_t(ct) * qs_row_bytes,
                    sc_base + std::size_t(ct) * n_blocks,
                    bt,
                    xbt
                );
                tu = q8_0_dot_q8_blk(
                    w_base + std::size_t(ct + G::n_ff_exp) * qs_row_bytes,
                    sc_base + std::size_t(ct + G::n_ff_exp) * n_blocks,
                    bt,
                    xbt
                );
            }
#pragma unroll
            for (unsigned off = 4; off; off >>= 1) {
                tg += __shfl_down_sync(0xffffffffu, tg, off);
                tu += __shfl_down_sync(0xffffffffu, tu, off);
            }
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const float tgj = __shfl_sync(0xffffffffu, tg, j * 8u);
                const float tuj = __shfl_sync(0xffffffffu, tu, j * 8u);
                if (lane == 0u) {
                    g_sum[j] += tgj;
                    u_sum[j] += tuj;
                }
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
#pragma unroll
            for (unsigned off = 16; off; off >>= 1) {
                g_sum[j] += __shfl_down_sync(0xffffffffu, g_sum[j], off);
                u_sum[j] += __shfl_down_sync(0xffffffffu, u_sum[j], off);
            }
            if (lane == 0u)
                s_act32[warp * 4u + j] = situ_act(g_sum[j], u_sum[j]);
        }
        __syncthreads();
        if (warp == 0u) {
            warp_quantize_q8_store(
                s_act32[lane],
                act_q8_out + std::size_t(k) * (G::n_ff_exp >> 5) + blockIdx.x
            );
        }
    } else {
        const unsigned col = blockIdx.x * 4u + warp;
        if (col >= G::n_ff_exp)
            return;
        const float val = compute_col(col);
        if (lane == 0u)
            act_out[std::size_t(k) * G::n_ff_exp + col] = val;
    }
}

// Fused decode (rows == 1) deterministic MoE down + weighted reduce across all 8
// experts (+ optional fused ffn_post_conv + residual add!).
// Grid: 2304/8 = 288 blocks (1 concurrent wave!), Block: 256 threads (8 warps = 8
// cols). Uses LDG.128 1-lane-per-block with a 100%-active grouped 32-lane tail pass for
// blocks [32..35] across all 8 experts and ONE single warp reduction at the end!
template <int Kind, bool CheckNull = false>
__global__ void inkling_moe_decode_down_reduce_kernel(
    const unsigned* __restrict__ experts,   // [8]
    const float* __restrict__ exp_weights,  // [8]
    const unsigned char* const* __restrict__ down_ptrs,
    const Q8Block* __restrict__ act_q8,  // [8, 36]
    const float* __restrict__ act_f32,   // [8, 1152]
    float* __restrict__ dst_out,  // moe_out (if !conv_state) or cur_in (if conv_state)
    std::size_t qs_row_bytes,
    std::size_t scales_offset,
    const float* __restrict__ cw0 = nullptr,
    const float* __restrict__ cw1 = nullptr,
    const float* __restrict__ cw2 = nullptr,
    const float* __restrict__ cw3 = nullptr,
    float* __restrict__ conv_state = nullptr,
    const float* __restrict__ residual = nullptr,
    float post_conv_scale = 0.0f
) {
    constexpr unsigned n_blocks = G::n_ff_exp >> 5;  // 36
    __shared__ Q8Block s_act[Kind != kWKindF32 ? G::n_experts_used * n_blocks : 1];
    __shared__ const unsigned char* s_wbase[G::n_experts_used];
    __shared__ float s_wk[G::n_experts_used];
    if (threadIdx.x < G::n_experts_used) {
        const unsigned e = experts[threadIdx.x];
        s_wbase[threadIdx.x] = down_ptrs[e];
        s_wk[threadIdx.x] = exp_weights[threadIdx.x];
    }
    if constexpr (Kind != kWKindF32)
        load_q8_shared(act_q8, s_act, unsigned(G::n_experts_used * n_blocks));
    else
        __syncthreads();

    const unsigned col = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (col >= G::n_embd)
        return;
    const unsigned lane = threadIdx.x & 31u;
    float total = 0.0f;

    if constexpr (Kind == kWKindF32) {
        for (unsigned k = 0; k < G::n_experts_used; ++k) {
            const unsigned char* w_base = s_wbase[k];
            if constexpr (CheckNull) {
                if (!w_base)
                    continue;
            }
            const float wk = s_wk[k];
            const auto* wf = reinterpret_cast<const float4*>(
                w_base + std::size_t(col) * qs_row_bytes
            );
            const auto* xf =
                reinterpret_cast<const float4*>(act_f32 + std::size_t(k) * G::n_ff_exp);
            float sum = 0.0f;
            for (unsigned v = lane; v < (G::n_ff_exp >> 2); v += 32u) {
                const float4 w = wf[v], x = xf[v];
                sum = fmaf(w.x, x.x, sum);
                sum = fmaf(w.y, x.y, sum);
                sum = fmaf(w.z, x.z, sum);
                sum = fmaf(w.w, x.w, sum);
            }
            total = fmaf(wk, sum, total);
        }
    } else {
        // 8 experts x blocks 0..31: 100%-active 32-lane LDG.128 passes
#pragma unroll
        for (unsigned k = 0; k < G::n_experts_used; ++k) {
            const unsigned char* w_base = s_wbase[k];
            if constexpr (CheckNull) {
                if (!w_base)
                    continue;
            }
            const float wk = s_wk[k];
            const unsigned char* wrow = w_base + std::size_t(col) * qs_row_bytes;
            const __half* sc_row =
                reinterpret_cast<const __half*>(w_base + scales_offset)
                + std::size_t(col) * n_blocks;
            const Q8Block& xb = s_act[std::size_t(k) * n_blocks + lane];
            const float dot = (Kind == kWKindIQ4_NL)
                                  ? iq4nl_dot_q8_blk(wrow, sc_row, lane, xb)
                                  : q8_0_dot_q8_blk(wrow, sc_row, lane, xb);
            total = fmaf(wk, dot, total);
        }
        // Grouped tail pass: all 8 experts x final 4 blocks [32..35] in ONE 32-lane
        // pass!
        {
            const unsigned kt = lane >> 2;          // 0..7
            const unsigned bt = 32u + (lane & 3u);  // 32..35
            const unsigned char* w_base = s_wbase[kt];
            if (!CheckNull || w_base) {
                const float wk = s_wk[kt];
                const unsigned char* wrow = w_base + std::size_t(col) * qs_row_bytes;
                const __half* sc_row =
                    reinterpret_cast<const __half*>(w_base + scales_offset)
                    + std::size_t(col) * n_blocks;
                const Q8Block& xb = s_act[std::size_t(kt) * n_blocks + bt];
                const float dot = (Kind == kWKindIQ4_NL)
                                      ? iq4nl_dot_q8_blk(wrow, sc_row, bt, xb)
                                      : q8_0_dot_q8_blk(wrow, sc_row, bt, xb);
                total = fmaf(wk, dot, total);
            }
        }
    }

#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        total += __shfl_down_sync(0xffffffffu, total, off);

    if (lane == 0u) {
        if (conv_state) {
            float* hist = conv_state + std::size_t(col) * 3u;
            const float h0 = hist[0], h1 = hist[1], h2 = hist[2];
            const float acc =
                h0 * cw0[col] + h1 * cw1[col] + h2 * cw2[col] + total * cw3[col];
            const float y = (total + acc) * post_conv_scale;
            hist[0] = h1;
            hist[1] = h2;
            hist[2] = total;
            dst_out[col] = residual[col] + y;
        } else {
            dst_out[col] = total;
        }
    }
}

// GPU-side CSR expert bucketing (zero host syncs during prefill & verify!).
// 1 CTA (256 threads) counts 128 expert buckets, exclusive-scans offsets, and
// builds exp_token_idx[slot], exp_slot_for_rk[row * 8 + k], and optionally
// a compact active_experts[0..total_slots-1] padded with 0xffffffffu.
__global__ void inkling_moe_bucket_gpu_kernel(
    const unsigned* __restrict__ row_experts,  // [rows * 8]
    unsigned total_slots,
    unsigned* __restrict__ exp_offsets,      // [129]
    unsigned* __restrict__ exp_token_idx,    // [rows * 8]
    unsigned* __restrict__ exp_slot_for_rk,  // [rows * 8]
    unsigned* __restrict__ active_experts = nullptr
) {
    static_assert(G::n_experts == 128 && G::n_experts_used == 8);
    __shared__ unsigned s_count[G::n_experts];
    __shared__ unsigned s_cursor[G::n_experts];
    const unsigned t = threadIdx.x;
    if (t < G::n_experts)
        s_count[t] = 0u;
    __syncthreads();

    for (unsigned rk = t; rk < total_slots; rk += blockDim.x)
        atomicAdd(&s_count[row_experts[rk]], 1u);
    __syncthreads();

    if (t == 0u) {
        unsigned acc = 0u;
        unsigned n_act = 0u;
        for (unsigned e = 0u; e < G::n_experts; ++e) {
            s_cursor[e] = acc;
            exp_offsets[e] = acc;
            if (s_count[e] > 0u) {
                if (active_experts && n_act < G::n_experts)
                    active_experts[n_act] = e;
                ++n_act;
            }
            acc += s_count[e];
        }
        exp_offsets[G::n_experts] = acc;
        if (active_experts && total_slots <= G::n_experts) {
            for (unsigned i = n_act; i < total_slots; ++i)
                active_experts[i] = 0xffffffffu;
        }
    }
    __syncthreads();

    for (unsigned rk = t; rk < total_slots; rk += blockDim.x) {
        const unsigned e = row_experts[rk];
        const unsigned pos = atomicAdd(&s_cursor[e], 1u);
        exp_token_idx[pos] = rk >> 3;
        exp_slot_for_rk[rk] = pos;
    }
}

// Compact active-expert small-batch (2 <= rows <= 8) MoE gate_up + SiTU + fused
// Q8 epilogue! Launches ONLY `36 * total_slots` CTAs (vs `288 * 128` for prefill),
// reads every packed weight block ONCE via 1-lane-per-block LDG.128 across all m
// tokens sharing that expert, and writes `act_q8_out` directly (zero act_out HBM
// round-trip and zero separate quantize_q8 launch!).
// Both m == 1 and m >= 2 use identical FP32 reduction order matching rows == 1 decode.
template <int Kind, unsigned MaxM>
__global__ void inkling_moe_verify_gate_up_situ_q8_kernel(
    const unsigned* __restrict__ active_experts,  // [total_slots], 0xffffffffu padded
    const unsigned* __restrict__ exp_offsets,     // [129]
    const unsigned* __restrict__ exp_token_idx,   // [total_slots]
    const unsigned char* const* __restrict__ gate_up_ptrs,
    const Q8Block* __restrict__ ffn_q8,  // [rows, 72]
    std::size_t qs_row_bytes,
    std::size_t scales_offset,
    Q8Block* __restrict__ act_q8_out  // [total_slots, 36]
) {
    static_assert(Kind != kWKindF32 && (MaxM == 4u || MaxM == 8u));
    constexpr unsigned n_blocks = G::n_embd >> 5;  // 72
    const unsigned e = active_experts[blockIdx.y];
    if (e == 0xffffffffu)
        return;
    const unsigned off = exp_offsets[e];
    const unsigned m = exp_offsets[e + 1u] - off;
    if (m == 0u)
        return;

    __shared__ unsigned s_tok[MaxM];
    __shared__ Q8Block s_x[MaxM * n_blocks];
    __shared__ float s_act[MaxM][32];
    if (threadIdx.x < m)
        s_tok[threadIdx.x] = exp_token_idx[off + threadIdx.x];
    __syncthreads();

    constexpr unsigned row_words = n_blocks * (sizeof(Q8Block) / sizeof(std::int32_t));
    for (unsigned r = 0u; r < m; ++r) {
        const auto* src_w = reinterpret_cast<const std::int32_t*>(
            ffn_q8 + std::size_t(s_tok[r]) * n_blocks
        );
        auto* dst_w = reinterpret_cast<std::int32_t*>(s_x + std::size_t(r) * n_blocks);
        for (unsigned w = threadIdx.x; w < row_words; w += 256u)
            dst_w[w] = src_w[w];
    }
    __syncthreads();

    const unsigned char* w_base = gate_up_ptrs[e];
    const auto* sc_base = reinterpret_cast<const __half*>(w_base + scales_offset);
    const unsigned warp = threadIdx.x >> 5;  // 0..7
    const unsigned lane = threadIdx.x & 31u;
    const unsigned col_base = blockIdx.x * 32u + warp * 4u;

    if (m == 1u) {
        // Ultra-fast 4-cols/warp LDG.128 path matching m >= 2 FP32 reduction order
        // (b = lane, 32+lane, 64+lane) so greedy output is invariant to draft count B.
        float g_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const Q8Block xb0 = s_x[lane];
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            const unsigned c = col_base + j;
            const unsigned char* wg = w_base + std::size_t(c) * qs_row_bytes;
            const unsigned char* wu =
                w_base + std::size_t(c + G::n_ff_exp) * qs_row_bytes;
            const __half* sg = sc_base + std::size_t(c) * n_blocks;
            const __half* su = sc_base + std::size_t(c + G::n_ff_exp) * n_blocks;
            if constexpr (Kind == kWKindIQ4_NL) {
                g_sum[j] += iq4nl_dot_q8_blk(wg, sg, lane, xb0);
                u_sum[j] += iq4nl_dot_q8_blk(wu, su, lane, xb0);
            } else {
                g_sum[j] += q8_0_dot_q8_blk(wg, sg, lane, xb0);
                u_sum[j] += q8_0_dot_q8_blk(wu, su, lane, xb0);
            }
        }
        const Q8Block xb1 = s_x[32u + lane];
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
            const unsigned c = col_base + j;
            const unsigned char* wg = w_base + std::size_t(c) * qs_row_bytes;
            const unsigned char* wu =
                w_base + std::size_t(c + G::n_ff_exp) * qs_row_bytes;
            const __half* sg = sc_base + std::size_t(c) * n_blocks;
            const __half* su = sc_base + std::size_t(c + G::n_ff_exp) * n_blocks;
            if constexpr (Kind == kWKindIQ4_NL) {
                g_sum[j] += iq4nl_dot_q8_blk(wg, sg, 32u + lane, xb1);
                u_sum[j] += iq4nl_dot_q8_blk(wu, su, 32u + lane, xb1);
            } else {
                g_sum[j] += q8_0_dot_q8_blk(wg, sg, 32u + lane, xb1);
                u_sum[j] += q8_0_dot_q8_blk(wu, su, 32u + lane, xb1);
            }
        }
        if (lane < 8u) {
            const unsigned bt = 64u + lane;
            const Q8Block xbt = s_x[bt];
#pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) {
                const unsigned c = col_base + j;
                const unsigned char* wg = w_base + std::size_t(c) * qs_row_bytes;
                const unsigned char* wu =
                    w_base + std::size_t(c + G::n_ff_exp) * qs_row_bytes;
                const __half* sg = sc_base + std::size_t(c) * n_blocks;
                const __half* su = sc_base + std::size_t(c + G::n_ff_exp) * n_blocks;
                if constexpr (Kind == kWKindIQ4_NL) {
                    g_sum[j] += iq4nl_dot_q8_blk(wg, sg, bt, xbt);
                    u_sum[j] += iq4nl_dot_q8_blk(wu, su, bt, xbt);
                } else {
                    g_sum[j] += q8_0_dot_q8_blk(wg, sg, bt, xbt);
                    u_sum[j] += q8_0_dot_q8_blk(wu, su, bt, xbt);
                }
            }
        }
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
#pragma unroll
            for (unsigned sh = 16u; sh; sh >>= 1) {
                g_sum[j] += __shfl_down_sync(0xffffffffu, g_sum[j], sh);
                u_sum[j] += __shfl_down_sync(0xffffffffu, u_sum[j], sh);
            }
            if (lane == 0u)
                s_act[0][warp * 4u + j] = situ_act(g_sum[j], u_sum[j]);
        }
    } else {
        // Multi-token path (2 <= m <= MaxM): 1 col at a time, loading & unpacking
        // each weight block ONCE across all m tokens (zero register spill!).
        for (unsigned j = 0u; j < 4u; ++j) {
            const unsigned c = col_base + j;
            const unsigned char* wg = w_base + std::size_t(c) * qs_row_bytes;
            const unsigned char* wu =
                w_base + std::size_t(c + G::n_ff_exp) * qs_row_bytes;
            const __half* sg = sc_base + std::size_t(c) * n_blocks;
            const __half* su = sc_base + std::size_t(c + G::n_ff_exp) * n_blocks;

            float g_sum[MaxM], u_sum[MaxM];
#pragma unroll
            for (unsigned r = 0u; r < MaxM; ++r) {
                g_sum[r] = 0.0f;
                u_sum[r] = 0.0f;
            }
            for (unsigned b = lane; b < n_blocks; b += 32u) {
                const float dg = __half2float(__ldcs(sg + b));
                const float du = __half2float(__ldcs(su + b));
                if constexpr (Kind == kWKindIQ4_NL) {
                    const uint4 vg = __ldcs(reinterpret_cast<const uint4*>(wg) + b);
                    const uint4 vu = __ldcs(reinterpret_cast<const uint4*>(wu) + b);
                    const int32_t gl0 = iq4nl_unpack4(vg.x);
                    const int32_t gl1 = iq4nl_unpack4(vg.y);
                    const int32_t gl2 = iq4nl_unpack4(vg.z);
                    const int32_t gl3 = iq4nl_unpack4(vg.w);
                    const int32_t gh0 = iq4nl_unpack4(vg.x >> 4);
                    const int32_t gh1 = iq4nl_unpack4(vg.y >> 4);
                    const int32_t gh2 = iq4nl_unpack4(vg.z >> 4);
                    const int32_t gh3 = iq4nl_unpack4(vg.w >> 4);
                    const int32_t ul0 = iq4nl_unpack4(vu.x);
                    const int32_t ul1 = iq4nl_unpack4(vu.y);
                    const int32_t ul2 = iq4nl_unpack4(vu.z);
                    const int32_t ul3 = iq4nl_unpack4(vu.w);
                    const int32_t uh0 = iq4nl_unpack4(vu.x >> 4);
                    const int32_t uh1 = iq4nl_unpack4(vu.y >> 4);
                    const int32_t uh2 = iq4nl_unpack4(vu.z >> 4);
                    const int32_t uh3 = iq4nl_unpack4(vu.w >> 4);
                    for (unsigned r = 0u; r < m; ++r) {
                        const Q8Block& xb = s_x[r * n_blocks + b];
                        int32_t ag = __dp4a(gl0, xb.qs[0], 0);
                        ag = __dp4a(gh0, xb.qs[4], ag);
                        ag = __dp4a(gl1, xb.qs[1], ag);
                        ag = __dp4a(gh1, xb.qs[5], ag);
                        ag = __dp4a(gl2, xb.qs[2], ag);
                        ag = __dp4a(gh2, xb.qs[6], ag);
                        ag = __dp4a(gl3, xb.qs[3], ag);
                        ag = __dp4a(gh3, xb.qs[7], ag);
                        int32_t au = __dp4a(ul0, xb.qs[0], 0);
                        au = __dp4a(uh0, xb.qs[4], au);
                        au = __dp4a(ul1, xb.qs[1], au);
                        au = __dp4a(uh1, xb.qs[5], au);
                        au = __dp4a(ul2, xb.qs[2], au);
                        au = __dp4a(uh2, xb.qs[6], au);
                        au = __dp4a(ul3, xb.qs[3], au);
                        au = __dp4a(uh3, xb.qs[7], au);
                        g_sum[r] += (dg * xb.d) * float(ag);
                        u_sum[r] += (du * xb.d) * float(au);
                    }
                } else {
                    const uint4 g0 =
                        __ldcs(reinterpret_cast<const uint4*>(wg) + b * 2u);
                    const uint4 g1 =
                        __ldcs(reinterpret_cast<const uint4*>(wg) + b * 2u + 1u);
                    const uint4 u0 =
                        __ldcs(reinterpret_cast<const uint4*>(wu) + b * 2u);
                    const uint4 u1 =
                        __ldcs(reinterpret_cast<const uint4*>(wu) + b * 2u + 1u);
                    for (unsigned r = 0u; r < m; ++r) {
                        const Q8Block& xb = s_x[r * n_blocks + b];
                        int32_t ag = __dp4a(static_cast<int32_t>(g0.x), xb.qs[0], 0);
                        ag = __dp4a(static_cast<int32_t>(g0.y), xb.qs[1], ag);
                        ag = __dp4a(static_cast<int32_t>(g0.z), xb.qs[2], ag);
                        ag = __dp4a(static_cast<int32_t>(g0.w), xb.qs[3], ag);
                        ag = __dp4a(static_cast<int32_t>(g1.x), xb.qs[4], ag);
                        ag = __dp4a(static_cast<int32_t>(g1.y), xb.qs[5], ag);
                        ag = __dp4a(static_cast<int32_t>(g1.z), xb.qs[6], ag);
                        ag = __dp4a(static_cast<int32_t>(g1.w), xb.qs[7], ag);
                        int32_t au = __dp4a(static_cast<int32_t>(u0.x), xb.qs[0], 0);
                        au = __dp4a(static_cast<int32_t>(u0.y), xb.qs[1], au);
                        au = __dp4a(static_cast<int32_t>(u0.z), xb.qs[2], au);
                        au = __dp4a(static_cast<int32_t>(u0.w), xb.qs[3], au);
                        au = __dp4a(static_cast<int32_t>(u1.x), xb.qs[4], au);
                        au = __dp4a(static_cast<int32_t>(u1.y), xb.qs[5], au);
                        au = __dp4a(static_cast<int32_t>(u1.z), xb.qs[6], au);
                        au = __dp4a(static_cast<int32_t>(u1.w), xb.qs[7], au);
                        g_sum[r] += (dg * xb.d) * float(ag);
                        u_sum[r] += (du * xb.d) * float(au);
                    }
                }
            }
            for (unsigned r = 0u; r < m; ++r) {
                float gs = g_sum[r], us = u_sum[r];
#pragma unroll
                for (unsigned sh = 16u; sh; sh >>= 1) {
                    gs += __shfl_down_sync(0xffffffffu, gs, sh);
                    us += __shfl_down_sync(0xffffffffu, us, sh);
                }
                if (lane == 0u)
                    s_act[r][warp * 4u + j] = situ_act(gs, us);
            }
        }
    }

    __syncthreads();
    if (warp < m) {
        warp_quantize_q8_store(
            s_act[warp][lane],
            act_q8_out + std::size_t(off + warp) * (G::n_ff_exp >> 5) + blockIdx.x
        );
    }
}

// Compact active-expert small-batch (2 <= rows <= 8) MoE down projection!
// Launches ONLY `144 * total_slots` CTAs (2 cols/warp = 16 cols/CTA, halving
// s_x HBM copies vs 1 col/warp), reading each packed weight block ONCE across
// all m tokens with identical FP32 reduction order for m == 1 and m >= 2.
template <int Kind, unsigned MaxM>
__global__ void inkling_moe_verify_down_kernel(
    const unsigned* __restrict__ active_experts,  // [total_slots], 0xffffffffu padded
    const unsigned* __restrict__ exp_offsets,     // [129]
    const unsigned char* const* __restrict__ down_ptrs,
    const Q8Block* __restrict__ act_q8,  // [total_slots, 36]
    float* __restrict__ down_out,        // [total_slots, 2304]
    std::size_t qs_row_bytes,
    std::size_t scales_offset
) {
    static_assert(Kind != kWKindF32 && (MaxM == 4u || MaxM == 8u));
    constexpr unsigned n_blocks = G::n_ff_exp >> 5;  // 36
    const unsigned e = active_experts[blockIdx.y];
    if (e == 0xffffffffu)
        return;
    const unsigned off = exp_offsets[e];
    const unsigned m = exp_offsets[e + 1u] - off;
    if (m == 0u)
        return;

    __shared__ Q8Block s_x[MaxM * n_blocks];
    constexpr unsigned row_words = n_blocks * (sizeof(Q8Block) / sizeof(std::int32_t));
    const auto* src_w =
        reinterpret_cast<const std::int32_t*>(act_q8 + std::size_t(off) * n_blocks);
    auto* dst_w = reinterpret_cast<std::int32_t*>(s_x);
    const unsigned total_words = m * row_words;
    for (unsigned w = threadIdx.x; w < total_words; w += 256u)
        dst_w[w] = src_w[w];
    __syncthreads();

    const unsigned warp = threadIdx.x >> 5;  // 0..7
    const unsigned lane = threadIdx.x & 31u;
    const unsigned col = blockIdx.x * 8u + warp;
    if (col >= G::n_embd)
        return;

    const unsigned char* w_base = down_ptrs[e];
    const unsigned char* wrow = w_base + std::size_t(col) * qs_row_bytes;
    const __half* sc_row = reinterpret_cast<const __half*>(w_base + scales_offset)
                           + std::size_t(col) * n_blocks;

    if (m == 1u) {
        float sum = (Kind == kWKindIQ4_NL)
                        ? iq4nl_dot_q8_blk(wrow, sc_row, lane, s_x[lane])
                        : q8_0_dot_q8_blk(wrow, sc_row, lane, s_x[lane]);
        if (lane < 4u) {
            const unsigned bt = 32u + lane;
            sum += (Kind == kWKindIQ4_NL) ? iq4nl_dot_q8_blk(wrow, sc_row, bt, s_x[bt])
                                          : q8_0_dot_q8_blk(wrow, sc_row, bt, s_x[bt]);
        }
#pragma unroll
        for (unsigned sh = 16u; sh; sh >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, sh);
        if (lane == 0u)
            down_out[std::size_t(off) * G::n_embd + col] = sum;
        return;
    }

    float sums[MaxM];
#pragma unroll
    for (unsigned r = 0u; r < MaxM; ++r)
        sums[r] = 0.0f;

    auto accum_block = [&](unsigned b) {
        const float wd = __half2float(__ldcs(sc_row + b));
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
            for (unsigned r = 0u; r < m; ++r) {
                const Q8Block& xb = s_x[r * n_blocks + b];
                int32_t a = __dp4a(wl0, xb.qs[0], 0);
                a = __dp4a(wh0, xb.qs[4], a);
                a = __dp4a(wl1, xb.qs[1], a);
                a = __dp4a(wh1, xb.qs[5], a);
                a = __dp4a(wl2, xb.qs[2], a);
                a = __dp4a(wh2, xb.qs[6], a);
                a = __dp4a(wl3, xb.qs[3], a);
                a = __dp4a(wh3, xb.qs[7], a);
                sums[r] += (wd * xb.d) * float(a);
            }
        } else {
            const uint4 v0 = __ldcs(reinterpret_cast<const uint4*>(wrow) + b * 2u);
            const uint4 v1 = __ldcs(reinterpret_cast<const uint4*>(wrow) + b * 2u + 1u);
            for (unsigned r = 0u; r < m; ++r) {
                const Q8Block& xb = s_x[r * n_blocks + b];
                int32_t a = __dp4a(static_cast<int32_t>(v0.x), xb.qs[0], 0);
                a = __dp4a(static_cast<int32_t>(v0.y), xb.qs[1], a);
                a = __dp4a(static_cast<int32_t>(v0.z), xb.qs[2], a);
                a = __dp4a(static_cast<int32_t>(v0.w), xb.qs[3], a);
                a = __dp4a(static_cast<int32_t>(v1.x), xb.qs[4], a);
                a = __dp4a(static_cast<int32_t>(v1.y), xb.qs[5], a);
                a = __dp4a(static_cast<int32_t>(v1.z), xb.qs[6], a);
                a = __dp4a(static_cast<int32_t>(v1.w), xb.qs[7], a);
                sums[r] += (wd * xb.d) * float(a);
            }
        }
    };

    accum_block(lane);
    if (lane < 4u)
        accum_block(32u + lane);

    for (unsigned r = 0u; r < m; ++r) {
        float s = sums[r];
#pragma unroll
        for (unsigned sh = 16u; sh; sh >>= 1)
            s += __shfl_down_sync(0xffffffffu, s, sh);
        if (lane == 0u)
            down_out[std::size_t(off + r) * G::n_embd + col] = s;
    }
}

// Grouped tiled quantized MMQ prefill kernel: gate_up + SiTU across ALL 128 experts
// in ONE launch! Reads SoA weights directly (zero W_fp16 HBM round-trip) with 16-row
// tiling (16x weight reuse, 4.5 KB shared memory) and gathers ffn_q8 on the fly.
// Grid: dim3(1152/4 = 288, 128), Block: 128 threads (4 warps = 4 cols).
template <int Kind, bool CheckNull = false, bool Batched = false>
__global__ void inkling_moe_prefill_gate_up_situ_kernel(
    const unsigned* __restrict__ exp_offsets,    // [129]
    const unsigned* __restrict__ exp_token_idx,  // [total_slots]
    const unsigned char* const* __restrict__ gate_up_ptrs,
    const Q8Block* __restrict__ ffn_q8,  // [rows, 72]
    const float* __restrict__ ffn_f32,   // [rows, 2304]
    float* __restrict__ act_out,         // [total_slots, 1152]
    std::size_t qs_row_bytes,
    std::size_t scales_offset,
    const unsigned* __restrict__ batch_experts = nullptr
) {
    static_assert(G::n_ff_exp % 4 == 0 && (G::n_embd >> 5) % 8 == 0);
    constexpr unsigned n_blocks = G::n_embd >> 5;  // 72
    constexpr unsigned kTileM = 16u;

    const unsigned b_idx = blockIdx.y;
    const unsigned e = Batched ? batch_experts[b_idx] : b_idx;
    const unsigned off = exp_offsets[e];
    const unsigned m = exp_offsets[e + 1u] - off;
    if (m == 0u)
        return;

    const unsigned char* w_base = Batched ? gate_up_ptrs[b_idx] : gate_up_ptrs[e];
    if constexpr (CheckNull) {
        if (!w_base)
            return;
    }

    __shared__ unsigned s_tok[kTileM];
    __shared__ Q8Block s_x[Kind != kWKindF32 ? kTileM * 8u : 1];

    const unsigned col = blockIdx.x * 4u + (threadIdx.x >> 5);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned grp = lane >> 2;
    const unsigned sub = lane & 3u;

    const unsigned char* w_gate = w_base + std::size_t(col) * qs_row_bytes;
    const unsigned char* w_up = w_base + std::size_t(col + G::n_ff_exp) * qs_row_bytes;
    const __half* sc_gate =
        (Kind == kWKindF32) ? nullptr
                            : (reinterpret_cast<const __half*>(w_base + scales_offset)
                               + std::size_t(col) * n_blocks);
    const __half* sc_up = (Kind == kWKindF32)
                              ? nullptr
                              : (reinterpret_cast<const __half*>(w_base + scales_offset)
                                 + std::size_t(col + G::n_ff_exp) * n_blocks);

    for (unsigned r0 = 0u; r0 < m; r0 += kTileM) {
        const unsigned tile_rows = min(kTileM, m - r0);
        if (threadIdx.x < tile_rows)
            s_tok[threadIdx.x] = exp_token_idx[off + r0 + threadIdx.x];
        __syncthreads();

        float g_sum[kTileM];
        float u_sum[kTileM];
#pragma unroll
        for (unsigned r = 0u; r < kTileM; ++r) {
            g_sum[r] = 0.0f;
            u_sum[r] = 0.0f;
        }

        if constexpr (Kind == kWKindF32) {
            const auto* wg = reinterpret_cast<const float4*>(w_gate);
            const auto* wu = reinterpret_cast<const float4*>(w_up);
            for (unsigned v = lane; v < (G::n_embd >> 2); v += 32u) {
                const float4 g = wg[v], u = wu[v];
                for (unsigned r = 0u; r < tile_rows; ++r) {
                    const float4 x = reinterpret_cast<const float4*>(
                        ffn_f32 + std::size_t(s_tok[r]) * G::n_embd
                    )[v];
                    float gs = g_sum[r], us = u_sum[r];
                    gs = fmaf(g.x, x.x, gs);
                    gs = fmaf(g.y, x.y, gs);
                    gs = fmaf(g.z, x.z, gs);
                    gs = fmaf(g.w, x.w, gs);
                    us = fmaf(u.x, x.x, us);
                    us = fmaf(u.y, x.y, us);
                    us = fmaf(u.z, x.z, us);
                    us = fmaf(u.w, x.w, us);
                    g_sum[r] = gs;
                    u_sum[r] = us;
                }
            }
        } else {
            const unsigned lr = threadIdx.x >> 3;   // 0..15
            const unsigned lkb = threadIdx.x & 7u;  // 0..7
            for (unsigned b_base = 0u; b_base < n_blocks; b_base += 8u) {
                if (lr < tile_rows)
                    s_x[lr * 8u + lkb] =
                        ffn_q8[std::size_t(s_tok[lr]) * n_blocks + b_base + lkb];
                __syncthreads();

                const unsigned b = b_base + grp;
                int32_t wg0, wg1, wu0, wu1;
                const float dg =
                    (Kind == kWKindIQ4_NL)
                        ? load_iq4nl_soa_quarter(w_gate, sc_gate, b, sub, wg0, wg1)
                        : load_q8_0_soa_quarter(w_gate, sc_gate, b, sub, wg0, wg1);
                const float du =
                    (Kind == kWKindIQ4_NL)
                        ? load_iq4nl_soa_quarter(w_up, sc_up, b, sub, wu0, wu1)
                        : load_q8_0_soa_quarter(w_up, sc_up, b, sub, wu0, wu1);

                if (tile_rows == kTileM) {
#pragma unroll
                    for (unsigned r = 0u; r < kTileM; ++r) {
                        const Q8Block& xb = s_x[r * 8u + grp];
                        int32_t x0, x1;
                        if constexpr (Kind == kWKindIQ4_NL) {
                            x0 = xb.qs[sub];
                            x1 = xb.qs[sub + 4u];
                        } else {
                            x0 = xb.qs[sub * 2u];
                            x1 = xb.qs[sub * 2u + 1u];
                        }
                        const int32_t ag = __dp4a(wg1, x1, __dp4a(wg0, x0, 0));
                        const int32_t au = __dp4a(wu1, x1, __dp4a(wu0, x0, 0));
                        g_sum[r] = fmaf(dg * xb.d, float(ag), g_sum[r]);
                        u_sum[r] = fmaf(du * xb.d, float(au), u_sum[r]);
                    }
                } else {
                    for (unsigned r = 0u; r < tile_rows; ++r) {
                        const Q8Block& xb = s_x[r * 8u + grp];
                        int32_t x0, x1;
                        if constexpr (Kind == kWKindIQ4_NL) {
                            x0 = xb.qs[sub];
                            x1 = xb.qs[sub + 4u];
                        } else {
                            x0 = xb.qs[sub * 2u];
                            x1 = xb.qs[sub * 2u + 1u];
                        }
                        const int32_t ag = __dp4a(wg1, x1, __dp4a(wg0, x0, 0));
                        const int32_t au = __dp4a(wu1, x1, __dp4a(wu0, x0, 0));
                        g_sum[r] = fmaf(dg * xb.d, float(ag), g_sum[r]);
                        u_sum[r] = fmaf(du * xb.d, float(au), u_sum[r]);
                    }
                }
                __syncthreads();
            }
        }

        for (unsigned r = 0u; r < tile_rows; ++r) {
            float gs = g_sum[r], us = u_sum[r];
#pragma unroll
            for (unsigned sh = 16u; sh; sh >>= 1) {
                gs += __shfl_down_sync(0xffffffffu, gs, sh);
                us += __shfl_down_sync(0xffffffffu, us, sh);
            }
            if (lane == 0u)
                act_out[std::size_t(off + r0 + r) * G::n_ff_exp + col] =
                    situ_act(gs, us);
        }
        __syncthreads();
    }
}

// Grouped tiled quantized MMQ prefill kernel: down projection across ALL 128 experts
// in ONE launch! Reads SoA weights directly with 32-row tiling (32x weight reuse,
// 9 KB shared memory) — single weight pass per expert on typical 512-token chunks.
// Grid: dim3(2304/4 = 576, 128), Block: 128 threads (4 warps = 4 cols).
template <int Kind, bool CheckNull = false, bool Batched = false>
__global__ void inkling_moe_prefill_down_kernel(
    const unsigned* __restrict__ exp_offsets,  // [129]
    const unsigned char* const* __restrict__ down_ptrs,
    const Q8Block* __restrict__ act_q8,  // [total_slots, 36]
    const float* __restrict__ act_f32,   // [total_slots, 1152]
    float* __restrict__ down_out,        // [total_slots, 2304]
    std::size_t qs_row_bytes,
    std::size_t scales_offset,
    const unsigned* __restrict__ batch_experts = nullptr
) {
    static_assert(G::n_embd % 4 == 0);
    constexpr unsigned n_blocks = G::n_ff_exp >> 5;  // 36
    constexpr unsigned kTileM = 32u;

    const unsigned b_idx = blockIdx.y;
    const unsigned e = Batched ? batch_experts[b_idx] : b_idx;
    const unsigned off = exp_offsets[e];
    const unsigned m = exp_offsets[e + 1u] - off;
    if (m == 0u)
        return;

    const unsigned char* w_base = Batched ? down_ptrs[b_idx] : down_ptrs[e];
    if constexpr (CheckNull) {
        if (!w_base)
            return;
    }

    __shared__ Q8Block s_x[Kind != kWKindF32 ? kTileM * 8u : 1];

    const unsigned col = blockIdx.x * 4u + (threadIdx.x >> 5);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned grp = lane >> 2;
    const unsigned sub = lane & 3u;

    const unsigned char* wrow = w_base + std::size_t(col) * qs_row_bytes;
    const __half* sc_row =
        (Kind == kWKindF32) ? nullptr
                            : (reinterpret_cast<const __half*>(w_base + scales_offset)
                               + std::size_t(col) * n_blocks);

    for (unsigned r0 = 0u; r0 < m; r0 += kTileM) {
        const unsigned tile_rows = min(kTileM, m - r0);
        float sums[kTileM];
#pragma unroll
        for (unsigned r = 0u; r < kTileM; ++r)
            sums[r] = 0.0f;

        if constexpr (Kind == kWKindF32) {
            const auto* wf = reinterpret_cast<const float4*>(wrow);
            for (unsigned v = lane; v < (G::n_ff_exp >> 2); v += 32u) {
                const float4 w = wf[v];
                for (unsigned r = 0u; r < tile_rows; ++r) {
                    const float4 x = reinterpret_cast<const float4*>(
                        act_f32 + std::size_t(off + r0 + r) * G::n_ff_exp
                    )[v];
                    float s = sums[r];
                    s = fmaf(w.x, x.x, s);
                    s = fmaf(w.y, x.y, s);
                    s = fmaf(w.z, x.z, s);
                    s = fmaf(w.w, x.w, s);
                    sums[r] = s;
                }
            }
        } else {
            for (unsigned b_base = 0u; b_base < n_blocks; b_base += 8u) {
                for (unsigned idx = threadIdx.x; idx < tile_rows * 8u; idx += 128u) {
                    const unsigned lr = idx >> 3;
                    const unsigned lkb = idx & 7u;
                    if (b_base + lkb < n_blocks)
                        s_x[idx] = act_q8
                            [std::size_t(off + r0 + lr) * n_blocks + b_base + lkb];
                }
                __syncthreads();

                const unsigned b = b_base + grp;
                if (b < n_blocks) {
                    int32_t w0, w1;
                    const float wd =
                        (Kind == kWKindIQ4_NL)
                            ? load_iq4nl_soa_quarter(wrow, sc_row, b, sub, w0, w1)
                            : load_q8_0_soa_quarter(wrow, sc_row, b, sub, w0, w1);
                    if (tile_rows == kTileM) {
#pragma unroll
                        for (unsigned r = 0u; r < kTileM; ++r) {
                            const Q8Block& xb = s_x[r * 8u + grp];
                            int32_t acc;
                            if constexpr (Kind == kWKindIQ4_NL) {
                                acc = __dp4a(w0, xb.qs[sub], 0);
                                acc = __dp4a(w1, xb.qs[sub + 4u], acc);
                            } else {
                                acc = __dp4a(w0, xb.qs[sub * 2u], 0);
                                acc = __dp4a(w1, xb.qs[sub * 2u + 1u], acc);
                            }
                            sums[r] = fmaf(wd * xb.d, float(acc), sums[r]);
                        }
                    } else {
                        for (unsigned r = 0u; r < tile_rows; ++r) {
                            const Q8Block& xb = s_x[r * 8u + grp];
                            int32_t acc;
                            if constexpr (Kind == kWKindIQ4_NL) {
                                acc = __dp4a(w0, xb.qs[sub], 0);
                                acc = __dp4a(w1, xb.qs[sub + 4u], acc);
                            } else {
                                acc = __dp4a(w0, xb.qs[sub * 2u], 0);
                                acc = __dp4a(w1, xb.qs[sub * 2u + 1u], acc);
                            }
                            sums[r] = fmaf(wd * xb.d, float(acc), sums[r]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        for (unsigned r = 0u; r < tile_rows; ++r) {
            float s = sums[r];
#pragma unroll
            for (unsigned sh = 16u; sh; sh >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, sh);
            if (lane == 0u)
                down_out[std::size_t(off + r0 + r) * G::n_embd + col] = s;
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const unsigned smem_addr =
        static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
#endif

// Tensor Core INT8 (mma.sync.m16n8k32.s8) dense prefill GEMM directly on SoA
// IQ4_NL / Q8_0 weights with 2-stage cp.async.cg.shared.global (16-byte) double
// buffering and XOR-swizzled bank-conflict-free shared memory.
// Supports 2x2 warp tiling (TileM=64, TileN=64) for large prefills (2x higher
// arithmetic intensity, half the weight HBM traffic!) and 1x4 warp tiling
// (TileM=32/16, TileN=64/32) for small/medium turns to saturate SMs.
template <int Kind, unsigned kTileM = 64u, unsigned kTileN = 64u>
__global__ void inkling_dense_mma_q8_kernel(
    const unsigned char* __restrict__ qs,
    const __half* __restrict__ scales,
    const Q8Block* __restrict__ x_q8,
    float* __restrict__ out,
    std::size_t qs_row_bytes,
    unsigned in_dim,
    unsigned out_dim,
    unsigned rows
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr unsigned kChunkB = (Kind == kWKindIQ4_NL) ? 8u : 4u;  // 128 B/row!
    constexpr unsigned kVec4PerBlk = (Kind == kWKindIQ4_NL) ? 1u : 2u;
    constexpr unsigned kWarpsM = (kTileM >= 64u) ? 2u : 1u;
    constexpr unsigned kWarpsN = 4u / kWarpsM;     // 2 or 4
    constexpr unsigned kWarpM = kTileM / kWarpsM;  // 32 or 16
    constexpr unsigned kWarpN = kTileN / kWarpsN;  // 32, 16, or 8
    constexpr unsigned kNTiles = kWarpN / 8u;      // 4, 2, or 1 MMA N-tiles/warp
    constexpr unsigned kMTiles = kWarpM / 16u;     // 2 or 1 MMA M-tiles/warp
    const unsigned n_blocks = in_dim >> 5;
    const unsigned row_base = blockIdx.y * kTileM;
    const unsigned col_block = blockIdx.x * kTileN;
    if (row_base >= rows || col_block >= out_dim)
        return;
    const unsigned tile_rows = min(kTileM, rows - row_base);

    __shared__ Q8Block s_x[kChunkB][kTileM];
    __shared__ alignas(16) uint32_t s_w[2][kTileN][32];
    __shared__ __half s_sc[2][kTileN][kChunkB + 1];

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp_m = (kWarpsM > 1u) ? (warp >> 1) : 0u;
    const unsigned warp_n = (kWarpsM > 1u) ? (warp & 1u) : warp;
    const unsigned grp = lane >> 2;  // 0..7
    const unsigned sub = lane & 3u;  // 0..3
    const unsigned row_warp = warp_m * kWarpM;
    const unsigned col_warp_loc = warp_n * kWarpN;
    const unsigned col_warp = col_block + col_warp_loc;
    const unsigned t_row = threadIdx.x >> 3;  // 0..15
    const unsigned t_vec = threadIdx.x & 7u;  // 0..7

    float acc[kMTiles][kNTiles][4];
#pragma unroll
    for (unsigned mt = 0u; mt < kMTiles; ++mt)
#pragma unroll
        for (unsigned ni = 0u; ni < kNTiles; ++ni)
#pragma unroll
            for (unsigned j = 0u; j < 4u; ++j)
                acc[mt][ni][j] = 0.0f;

    auto issue_w_stage = [&](unsigned st_buf, unsigned b_base) {
        const unsigned kb_end = min(kChunkB, n_blocks - b_base);
        const unsigned valid_vecs = kb_end * kVec4PerBlk;
        if (t_vec < valid_vecs) {
            const unsigned voff = b_base * kVec4PerBlk + t_vec;
            constexpr unsigned kPasses = kTileN / 16u;  // 4 or 2
#pragma unroll
            for (unsigned pass = 0u; pass < kPasses; ++pass) {
                const unsigned rc = t_row + pass * 16u;
                const unsigned col = min(col_block + rc, out_dim - 1u);
                const unsigned sw = t_vec ^ (rc & 7u);
                const auto* gptr =
                    reinterpret_cast<const uint4*>(qs + std::size_t(col) * qs_row_bytes)
                    + voff;
                cp_async_cg_16(&s_w[st_buf][rc][sw * 4u], gptr);
            }
        }
        cp_async_commit();
        for (unsigned idx = threadIdx.x; idx < kTileN * kChunkB; idx += 128u) {
            const unsigned rc = idx / kChunkB;
            const unsigned sk = idx % kChunkB;
            if (sk < kb_end) {
                const unsigned col = min(col_block + rc, out_dim - 1u);
                s_sc[st_buf][rc][sk] =
                    scales[std::size_t(col) * n_blocks + b_base + sk];
            }
        }
    };

    const unsigned n_stages = (n_blocks + kChunkB - 1u) / kChunkB;
    const bool has_m0 = (tile_rows > row_warp);
    const bool has_m1 = (kMTiles > 1u) && (tile_rows > row_warp + 16u);
    if (n_stages > 0u)
        issue_w_stage(0u, 0u);

    for (unsigned st = 0u; st < n_stages; ++st) {
        const unsigned b_base = st * kChunkB;
        const unsigned kb_end = min(kChunkB, n_blocks - b_base);
        const unsigned cur_s = st & 1u;
        const unsigned nxt_s = cur_s ^ 1u;

        const unsigned total_x = kTileM * kChunkB;
        for (unsigned idx = threadIdx.x; idx < total_x; idx += 128u) {
            const unsigned lr = idx / kChunkB;
            const unsigned lkb = idx % kChunkB;
            if (lr < tile_rows && lkb < kb_end) {
                s_x[lkb][lr] =
                    x_q8[std::size_t(row_base + lr) * n_blocks + b_base + lkb];
            } else {
                s_x[lkb][lr].d = 0.0f;
            }
        }
        cp_async_wait<0>();
        __syncthreads();

        if (st + 1u < n_stages)
            issue_w_stage(nxt_s, b_base + kChunkB);

        if (has_m0) {
            for (unsigned kb = 0u; kb < kb_end; ++kb) {
                const Q8Block& xa0 = s_x[kb][row_warp + grp];
                const Q8Block& xa1 = s_x[kb][row_warp + grp + 8u];
                const uint32_t a0_0 = static_cast<uint32_t>(xa0.qs[sub]);
                const uint32_t a1_0 = static_cast<uint32_t>(xa1.qs[sub]);
                const uint32_t a2_0 = static_cast<uint32_t>(xa0.qs[sub + 4u]);
                const uint32_t a3_0 = static_cast<uint32_t>(xa1.qs[sub + 4u]);
                const float dA0_0 = xa0.d;
                const float dA0_1 = xa1.d;

                uint32_t a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
                float dA1_0 = 0.0f, dA1_1 = 0.0f;
                if constexpr (kMTiles > 1u) {
                    if (has_m1) {
                        const Q8Block& xb0 = s_x[kb][row_warp + 16u + grp];
                        const Q8Block& xb1 = s_x[kb][row_warp + 24u + grp];
                        a0_1 = static_cast<uint32_t>(xb0.qs[sub]);
                        a1_1 = static_cast<uint32_t>(xb1.qs[sub]);
                        a2_1 = static_cast<uint32_t>(xb0.qs[sub + 4u]);
                        a3_1 = static_cast<uint32_t>(xb1.qs[sub + 4u]);
                        dA1_0 = xb0.d;
                        dA1_1 = xb1.d;
                    }
                }

#pragma unroll
                for (unsigned ni = 0u; ni < kNTiles; ++ni) {
                    const unsigned c_loc = col_warp_loc + ni * 8u + grp;
                    uint32_t b0, b1;
                    if constexpr (Kind == kWKindIQ4_NL) {
                        const unsigned sw = kb ^ (c_loc & 7u);
                        const unsigned p = s_w[cur_s][c_loc][sw * 4u + sub];
                        b0 = static_cast<uint32_t>(iq4nl_unpack4(p));
                        b1 = static_cast<uint32_t>(iq4nl_unpack4(p >> 4));
                    } else {
                        const unsigned sw0 = (kb * 2u) ^ (c_loc & 7u);
                        const unsigned sw1 = (kb * 2u + 1u) ^ (c_loc & 7u);
                        b0 = s_w[cur_s][c_loc][sw0 * 4u + sub];
                        b1 = s_w[cur_s][c_loc][sw1 * 4u + sub];
                    }
                    const float dB = __half2float(s_sc[cur_s][c_loc][kb]);
                    const float dB_e = __shfl_sync(0xffffffffu, dB, sub * 8u);
                    const float dB_o = __shfl_sync(0xffffffffu, dB, sub * 8u + 4u);
                    int32_t c0, c1, c2, c3;
                    mma_m16n8k32_s8(c0, c1, c2, c3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                    acc[0][ni][0] = fmaf(dA0_0 * dB_e, float(c0), acc[0][ni][0]);
                    acc[0][ni][1] = fmaf(dA0_0 * dB_o, float(c1), acc[0][ni][1]);
                    acc[0][ni][2] = fmaf(dA0_1 * dB_e, float(c2), acc[0][ni][2]);
                    acc[0][ni][3] = fmaf(dA0_1 * dB_o, float(c3), acc[0][ni][3]);
                    if constexpr (kMTiles > 1u) {
                        if (has_m1) {
                            mma_m16n8k32_s8(
                                c0, c1, c2, c3, a0_1, a1_1, a2_1, a3_1, b0, b1
                            );
                            acc[1][ni][0] =
                                fmaf(dA1_0 * dB_e, float(c0), acc[1][ni][0]);
                            acc[1][ni][1] =
                                fmaf(dA1_0 * dB_o, float(c1), acc[1][ni][1]);
                            acc[1][ni][2] =
                                fmaf(dA1_1 * dB_e, float(c2), acc[1][ni][2]);
                            acc[1][ni][3] =
                                fmaf(dA1_1 * dB_o, float(c3), acc[1][ni][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (has_m0) {
#pragma unroll
        for (unsigned mt = 0u; mt < kMTiles; ++mt) {
            if (mt == 1u && !has_m1)
                break;
            const unsigned r_top = row_warp + mt * 16u + grp;
            const unsigned r_bot = r_top + 8u;
#pragma unroll
            for (unsigned ni = 0u; ni < kNTiles; ++ni) {
                const unsigned c_even = col_warp + ni * 8u + sub * 2u;
                const unsigned c_odd = c_even + 1u;
                if (r_top < tile_rows) {
                    float* dst = out + std::size_t(row_base + r_top) * out_dim;
                    if (c_even < out_dim)
                        dst[c_even] = acc[mt][ni][0];
                    if (c_odd < out_dim)
                        dst[c_odd] = acc[mt][ni][1];
                }
                if (r_bot < tile_rows) {
                    float* dst = out + std::size_t(row_base + r_bot) * out_dim;
                    if (c_even < out_dim)
                        dst[c_even] = acc[mt][ni][2];
                    if (c_odd < out_dim)
                        dst[c_odd] = acc[mt][ni][3];
                }
            }
        }
    }
#endif
}

// Tensor Core INT8 (mma.sync.m16n8k32.s8) grouped MoE prefill: gate_up + fused SiTU
// (+ optional fused Q8Block epilogue eliminating act_out FP32 HBM round-trips!).
// Uses 2-stage cp.async.cg.shared.global weight double-buffering with XOR-swizzled
// SMEM. When WriteQ8 == true, reuses weight SMEM via a union for the 64x33 epilogue
// staging buffer (0 extra SMEM!).
// Grid: dim3(1152/32 = 36, Batched ? batch_n : 128), Block: 128 threads (4 warps).
template <int Kind, bool CheckNull = false, bool Batched = false, bool WriteQ8 = false>
__global__ __launch_bounds__(128, 2) void inkling_moe_prefill_gate_up_situ_mma_kernel(
    const unsigned* __restrict__ exp_offsets,
    const unsigned* __restrict__ exp_token_idx,
    const unsigned char* const* __restrict__ gate_up_ptrs,
    const Q8Block* __restrict__ ffn_q8,
    float* __restrict__ act_out,
    std::size_t qs_row_bytes,
    std::size_t scales_offset,
    const unsigned* __restrict__ batch_experts = nullptr,
    Q8Block* __restrict__ act_q8_out = nullptr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(G::n_ff_exp % 32 == 0 && (G::n_embd >> 5) % 8 == 0);
    constexpr unsigned n_blocks = G::n_embd >> 5;  // 72
    constexpr unsigned kTileM = 64u;
    constexpr unsigned kChunkB = (Kind == kWKindIQ4_NL) ? 8u : 4u;
    constexpr unsigned kVec4PerBlk = (Kind == kWKindIQ4_NL) ? 1u : 2u;
    constexpr unsigned kStages = n_blocks / kChunkB;  // 9 or 18

    const unsigned b_idx = blockIdx.y;
    const unsigned e = Batched ? batch_experts[b_idx] : b_idx;
    const unsigned off = exp_offsets[e];
    const unsigned m = exp_offsets[e + 1u] - off;
    if (m == 0u)
        return;

    const unsigned char* w_base = Batched ? gate_up_ptrs[b_idx] : gate_up_ptrs[e];
    if constexpr (CheckNull) {
        if (!w_base)
            return;
    }

    __shared__ unsigned s_tok[kTileM];
    __shared__ Q8Block s_x[kChunkB][kTileM];

    union StageOrEpilogue {
        struct {
            alignas(16) uint32_t wg[2][32][32];
            alignas(16) uint32_t wu[2][32][32];
            __half scg[2][32][kChunkB + 1];
            __half scu[2][32][kChunkB + 1];
        } w;

        float ep[kTileM][33];
    };

    __shared__ StageOrEpilogue smem;

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp_m = warp >> 1;  // 0..1 -> rows 0..31 or 32..63
    const unsigned warp_n = warp & 1u;  // 0..1 -> cols 0..15 or 16..31
    const unsigned grp = lane >> 2;
    const unsigned sub = lane & 3u;
    const unsigned col_block = blockIdx.x * 32u;
    const unsigned col_warp = col_block + warp_n * 16u;
    const unsigned row_warp = warp_m * 32u;
    const unsigned t_row = threadIdx.x >> 3;  // 0..15
    const unsigned t_vec = threadIdx.x & 7u;  // 0..7
    const auto* sc_base = reinterpret_cast<const __half*>(w_base + scales_offset);

    auto issue_w_stage = [&](unsigned st_buf, unsigned b_base) {
        const unsigned voff = b_base * kVec4PerBlk + t_vec;
#pragma unroll
        for (unsigned pass = 0u; pass < 2u; ++pass) {
            const unsigned rc = t_row + pass * 16u;
            const unsigned col_g = col_block + rc;
            const unsigned col_u = col_g + unsigned(G::n_ff_exp);
            const unsigned sw = t_vec ^ (rc & 7u);
            cp_async_cg_16(
                &smem.w.wg[st_buf][rc][sw * 4u],
                reinterpret_cast<const uint4*>(
                    w_base + std::size_t(col_g) * qs_row_bytes
                ) + voff
            );
            cp_async_cg_16(
                &smem.w.wu[st_buf][rc][sw * 4u],
                reinterpret_cast<const uint4*>(
                    w_base + std::size_t(col_u) * qs_row_bytes
                ) + voff
            );
        }
        cp_async_commit();
        for (unsigned idx = threadIdx.x; idx < 32u * kChunkB; idx += 128u) {
            const unsigned rc = idx / kChunkB;
            const unsigned sk = idx % kChunkB;
            const unsigned col_g = col_block + rc;
            const unsigned col_u = col_g + unsigned(G::n_ff_exp);
            smem.w.scg[st_buf][rc][sk] =
                sc_base[std::size_t(col_g) * n_blocks + b_base + sk];
            smem.w.scu[st_buf][rc][sk] =
                sc_base[std::size_t(col_u) * n_blocks + b_base + sk];
        }
    };

    for (unsigned r0 = 0u; r0 < m; r0 += kTileM) {
        const unsigned tile_rows = min(kTileM, m - r0);
        if (threadIdx.x < tile_rows)
            s_tok[threadIdx.x] = exp_token_idx[off + r0 + threadIdx.x];
        issue_w_stage(0u, 0u);
        __syncthreads();

        float acc_g[2][2][4];
        float acc_u[2][2][4];
#pragma unroll
        for (unsigned mt = 0u; mt < 2u; ++mt)
#pragma unroll
            for (unsigned ni = 0u; ni < 2u; ++ni)
#pragma unroll
                for (unsigned j = 0u; j < 4u; ++j) {
                    acc_g[mt][ni][j] = 0.0f;
                    acc_u[mt][ni][j] = 0.0f;
                }

        const bool has_m0 = (tile_rows > row_warp);
        const bool has_m1 = (tile_rows > row_warp + 16u);

        for (unsigned st = 0u; st < kStages; ++st) {
            const unsigned b_base = st * kChunkB;
            const unsigned cur_s = st & 1u;
            const unsigned nxt_s = cur_s ^ 1u;

            for (unsigned idx = threadIdx.x; idx < kTileM * kChunkB; idx += 128u) {
                const unsigned lr = idx / kChunkB;
                const unsigned lkb = idx % kChunkB;
                if (lr < tile_rows) {
                    s_x[lkb][lr] =
                        ffn_q8[std::size_t(s_tok[lr]) * n_blocks + b_base + lkb];
                } else {
                    s_x[lkb][lr].d = 0.0f;
                }
            }
            cp_async_wait<0>();
            __syncthreads();

            if (st + 1u < kStages)
                issue_w_stage(nxt_s, b_base + kChunkB);

            if (has_m0) {
#pragma unroll
                for (unsigned kb = 0u; kb < kChunkB; ++kb) {
                    const Q8Block& xa0 = s_x[kb][row_warp + grp];
                    const Q8Block& xa1 = s_x[kb][row_warp + grp + 8u];
                    const uint32_t a0_0 = static_cast<uint32_t>(xa0.qs[sub]);
                    const uint32_t a1_0 = static_cast<uint32_t>(xa1.qs[sub]);
                    const uint32_t a2_0 = static_cast<uint32_t>(xa0.qs[sub + 4u]);
                    const uint32_t a3_0 = static_cast<uint32_t>(xa1.qs[sub + 4u]);
                    const float dA0_0 = xa0.d;
                    const float dA0_1 = xa1.d;

                    uint32_t a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
                    float dA1_0 = 0.0f, dA1_1 = 0.0f;
                    if (has_m1) {
                        const Q8Block& xb0 = s_x[kb][row_warp + 16u + grp];
                        const Q8Block& xb1 = s_x[kb][row_warp + 24u + grp];
                        a0_1 = static_cast<uint32_t>(xb0.qs[sub]);
                        a1_1 = static_cast<uint32_t>(xb1.qs[sub]);
                        a2_1 = static_cast<uint32_t>(xb0.qs[sub + 4u]);
                        a3_1 = static_cast<uint32_t>(xb1.qs[sub + 4u]);
                        dA1_0 = xb0.d;
                        dA1_1 = xb1.d;
                    }

#pragma unroll
                    for (unsigned ni = 0u; ni < 2u; ++ni) {
                        const unsigned c_loc = warp_n * 16u + ni * 8u + grp;
                        uint32_t b0, b1;
                        int32_t c0, c1, c2, c3;

                        // Gate
                        if constexpr (Kind == kWKindIQ4_NL) {
                            const unsigned sw = kb ^ (c_loc & 7u);
                            const unsigned p = smem.w.wg[cur_s][c_loc][sw * 4u + sub];
                            b0 = static_cast<uint32_t>(iq4nl_unpack4(p));
                            b1 = static_cast<uint32_t>(iq4nl_unpack4(p >> 4));
                        } else {
                            const unsigned sw0 = (kb * 2u) ^ (c_loc & 7u);
                            const unsigned sw1 = (kb * 2u + 1u) ^ (c_loc & 7u);
                            b0 = smem.w.wg[cur_s][c_loc][sw0 * 4u + sub];
                            b1 = smem.w.wg[cur_s][c_loc][sw1 * 4u + sub];
                        }
                        float dB = __half2float(smem.w.scg[cur_s][c_loc][kb]);
                        float dB_e = __shfl_sync(0xffffffffu, dB, sub * 8u);
                        float dB_o = __shfl_sync(0xffffffffu, dB, sub * 8u + 4u);
                        mma_m16n8k32_s8(c0, c1, c2, c3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                        acc_g[0][ni][0] =
                            fmaf(dA0_0 * dB_e, float(c0), acc_g[0][ni][0]);
                        acc_g[0][ni][1] =
                            fmaf(dA0_0 * dB_o, float(c1), acc_g[0][ni][1]);
                        acc_g[0][ni][2] =
                            fmaf(dA0_1 * dB_e, float(c2), acc_g[0][ni][2]);
                        acc_g[0][ni][3] =
                            fmaf(dA0_1 * dB_o, float(c3), acc_g[0][ni][3]);
                        if (has_m1) {
                            mma_m16n8k32_s8(
                                c0, c1, c2, c3, a0_1, a1_1, a2_1, a3_1, b0, b1
                            );
                            acc_g[1][ni][0] =
                                fmaf(dA1_0 * dB_e, float(c0), acc_g[1][ni][0]);
                            acc_g[1][ni][1] =
                                fmaf(dA1_0 * dB_o, float(c1), acc_g[1][ni][1]);
                            acc_g[1][ni][2] =
                                fmaf(dA1_1 * dB_e, float(c2), acc_g[1][ni][2]);
                            acc_g[1][ni][3] =
                                fmaf(dA1_1 * dB_o, float(c3), acc_g[1][ni][3]);
                        }

                        // Up
                        if constexpr (Kind == kWKindIQ4_NL) {
                            const unsigned sw = kb ^ (c_loc & 7u);
                            const unsigned p = smem.w.wu[cur_s][c_loc][sw * 4u + sub];
                            b0 = static_cast<uint32_t>(iq4nl_unpack4(p));
                            b1 = static_cast<uint32_t>(iq4nl_unpack4(p >> 4));
                        } else {
                            const unsigned sw0 = (kb * 2u) ^ (c_loc & 7u);
                            const unsigned sw1 = (kb * 2u + 1u) ^ (c_loc & 7u);
                            b0 = smem.w.wu[cur_s][c_loc][sw0 * 4u + sub];
                            b1 = smem.w.wu[cur_s][c_loc][sw1 * 4u + sub];
                        }
                        dB = __half2float(smem.w.scu[cur_s][c_loc][kb]);
                        dB_e = __shfl_sync(0xffffffffu, dB, sub * 8u);
                        dB_o = __shfl_sync(0xffffffffu, dB, sub * 8u + 4u);
                        mma_m16n8k32_s8(c0, c1, c2, c3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                        acc_u[0][ni][0] =
                            fmaf(dA0_0 * dB_e, float(c0), acc_u[0][ni][0]);
                        acc_u[0][ni][1] =
                            fmaf(dA0_0 * dB_o, float(c1), acc_u[0][ni][1]);
                        acc_u[0][ni][2] =
                            fmaf(dA0_1 * dB_e, float(c2), acc_u[0][ni][2]);
                        acc_u[0][ni][3] =
                            fmaf(dA0_1 * dB_o, float(c3), acc_u[0][ni][3]);
                        if (has_m1) {
                            mma_m16n8k32_s8(
                                c0, c1, c2, c3, a0_1, a1_1, a2_1, a3_1, b0, b1
                            );
                            acc_u[1][ni][0] =
                                fmaf(dA1_0 * dB_e, float(c0), acc_u[1][ni][0]);
                            acc_u[1][ni][1] =
                                fmaf(dA1_0 * dB_o, float(c1), acc_u[1][ni][1]);
                            acc_u[1][ni][2] =
                                fmaf(dA1_1 * dB_e, float(c2), acc_u[1][ni][2]);
                            acc_u[1][ni][3] =
                                fmaf(dA1_1 * dB_o, float(c3), acc_u[1][ni][3]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if constexpr (WriteQ8) {
            if (has_m0) {
#pragma unroll
                for (unsigned mt = 0u; mt < 2u; ++mt) {
                    if (mt == 1u && !has_m1)
                        break;
                    const unsigned r_top = row_warp + mt * 16u + grp;
                    const unsigned r_bot = r_top + 8u;
#pragma unroll
                    for (unsigned ni = 0u; ni < 2u; ++ni) {
                        const unsigned c_loc_even = warp_n * 16u + ni * 8u + sub * 2u;
                        const unsigned c_loc_odd = c_loc_even + 1u;
                        if (r_top < tile_rows) {
                            smem.ep[r_top][c_loc_even] =
                                situ_act(acc_g[mt][ni][0], acc_u[mt][ni][0]);
                            smem.ep[r_top][c_loc_odd] =
                                situ_act(acc_g[mt][ni][1], acc_u[mt][ni][1]);
                        }
                        if (r_bot < tile_rows) {
                            smem.ep[r_bot][c_loc_even] =
                                situ_act(acc_g[mt][ni][2], acc_u[mt][ni][2]);
                            smem.ep[r_bot][c_loc_odd] =
                                situ_act(acc_g[mt][ni][3], acc_u[mt][ni][3]);
                        }
                    }
                }
            }
            __syncthreads();
            constexpr unsigned kFfnBlocks = G::n_ff_exp >> 5;  // 36
            for (unsigned r = warp; r < tile_rows; r += 4u) {
                warp_quantize_q8_store(
                    smem.ep[r][lane],
                    act_q8_out + std::size_t(off + r0 + r) * kFfnBlocks + blockIdx.x
                );
            }
            __syncthreads();
        } else {
            if (has_m0) {
#pragma unroll
                for (unsigned mt = 0u; mt < 2u; ++mt) {
                    if (mt == 1u && !has_m1)
                        break;
                    const unsigned r_top = row_warp + mt * 16u + grp;
                    const unsigned r_bot = r_top + 8u;
#pragma unroll
                    for (unsigned ni = 0u; ni < 2u; ++ni) {
                        const unsigned c_even = col_warp + ni * 8u + sub * 2u;
                        const unsigned c_odd = c_even + 1u;
                        if (r_top < tile_rows) {
                            float* dst =
                                act_out + std::size_t(off + r0 + r_top) * G::n_ff_exp;
                            dst[c_even] = situ_act(acc_g[mt][ni][0], acc_u[mt][ni][0]);
                            dst[c_odd] = situ_act(acc_g[mt][ni][1], acc_u[mt][ni][1]);
                        }
                        if (r_bot < tile_rows) {
                            float* dst =
                                act_out + std::size_t(off + r0 + r_bot) * G::n_ff_exp;
                            dst[c_even] = situ_act(acc_g[mt][ni][2], acc_u[mt][ni][2]);
                            dst[c_odd] = situ_act(acc_g[mt][ni][3], acc_u[mt][ni][3]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}

// Tensor Core INT8 (mma.sync.m16n8k32.s8) grouped MoE prefill: down projection.
// Tile: M=64 (2x2 warp grid) x N=32 with 2-stage cp.async.cg.shared.global weight
// double-buffering and XOR-swizzled bank-conflict-free SMEM.
// Grid: dim3(2304/32 = 72, Batched ? batch_n : 128), Block: 128 threads (4 warps).
template <int Kind, bool CheckNull = false, bool Batched = false>
__global__ __launch_bounds__(128, 3) void inkling_moe_prefill_down_mma_kernel(
    const unsigned* __restrict__ exp_offsets,
    const unsigned char* const* __restrict__ down_ptrs,
    const Q8Block* __restrict__ act_q8,
    float* __restrict__ down_out,
    std::size_t qs_row_bytes,
    std::size_t scales_offset,
    const unsigned* __restrict__ batch_experts = nullptr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(G::n_embd % 32 == 0);
    constexpr unsigned n_blocks = G::n_ff_exp >> 5;  // 36
    constexpr unsigned kTileM = 64u;
    constexpr unsigned kChunkB = (Kind == kWKindIQ4_NL) ? 8u : 4u;
    constexpr unsigned kVec4PerBlk = (Kind == kWKindIQ4_NL) ? 1u : 2u;
    constexpr unsigned kStages = (n_blocks + kChunkB - 1u) / kChunkB;  // 5 or 9

    const unsigned b_idx = blockIdx.y;
    const unsigned e = Batched ? batch_experts[b_idx] : b_idx;
    const unsigned off = exp_offsets[e];
    const unsigned m = exp_offsets[e + 1u] - off;
    if (m == 0u)
        return;

    const unsigned char* w_base = Batched ? down_ptrs[b_idx] : down_ptrs[e];
    if constexpr (CheckNull) {
        if (!w_base)
            return;
    }

    __shared__ Q8Block s_x[kChunkB][kTileM];
    __shared__ alignas(16) uint32_t s_w[2][32][32];
    __shared__ __half s_sc[2][32][kChunkB + 1];

    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp_m = warp >> 1;
    const unsigned warp_n = warp & 1u;
    const unsigned grp = lane >> 2;
    const unsigned sub = lane & 3u;
    const unsigned col_block = blockIdx.x * 32u;
    const unsigned col_warp = col_block + warp_n * 16u;
    const unsigned row_warp = warp_m * 32u;
    const unsigned t_row = threadIdx.x >> 3;
    const unsigned t_vec = threadIdx.x & 7u;
    const auto* sc_base = reinterpret_cast<const __half*>(w_base + scales_offset);

    auto issue_w_stage = [&](unsigned st_buf, unsigned b_base) {
        const unsigned kb_end = min(kChunkB, n_blocks - b_base);
        const unsigned valid_vecs = kb_end * kVec4PerBlk;
        if (t_vec < valid_vecs) {
            const unsigned voff = b_base * kVec4PerBlk + t_vec;
#pragma unroll
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                const unsigned rc = t_row + pass * 16u;
                const unsigned sw = t_vec ^ (rc & 7u);
                cp_async_cg_16(
                    &s_w[st_buf][rc][sw * 4u],
                    reinterpret_cast<const uint4*>(
                        w_base + std::size_t(col_block + rc) * qs_row_bytes
                    ) + voff
                );
            }
        }
        cp_async_commit();
        for (unsigned idx = threadIdx.x; idx < 32u * kChunkB; idx += 128u) {
            const unsigned rc = idx / kChunkB;
            const unsigned sk = idx % kChunkB;
            if (sk < kb_end) {
                s_sc[st_buf][rc][sk] =
                    sc_base[std::size_t(col_block + rc) * n_blocks + b_base + sk];
            }
        }
    };

    for (unsigned r0 = 0u; r0 < m; r0 += kTileM) {
        const unsigned tile_rows = min(kTileM, m - r0);
        issue_w_stage(0u, 0u);
        float acc[2][2][4];
#pragma unroll
        for (unsigned mt = 0u; mt < 2u; ++mt)
#pragma unroll
            for (unsigned ni = 0u; ni < 2u; ++ni)
#pragma unroll
                for (unsigned j = 0u; j < 4u; ++j)
                    acc[mt][ni][j] = 0.0f;

        const bool has_m0 = (tile_rows > row_warp);
        const bool has_m1 = (tile_rows > row_warp + 16u);
        for (unsigned st = 0u; st < kStages; ++st) {
            const unsigned b_base = st * kChunkB;
            const unsigned kb_end = min(kChunkB, n_blocks - b_base);
            const unsigned cur_s = st & 1u;
            const unsigned nxt_s = cur_s ^ 1u;

            for (unsigned idx = threadIdx.x; idx < kTileM * kChunkB; idx += 128u) {
                const unsigned lr = idx / kChunkB;
                const unsigned lkb = idx % kChunkB;
                if (lr < tile_rows && lkb < kb_end) {
                    s_x[lkb][lr] =
                        act_q8[std::size_t(off + r0 + lr) * n_blocks + b_base + lkb];
                } else {
                    s_x[lkb][lr].d = 0.0f;
                }
            }
            cp_async_wait<0>();
            __syncthreads();

            if (st + 1u < kStages)
                issue_w_stage(nxt_s, b_base + kChunkB);

            if (has_m0) {
                for (unsigned kb = 0u; kb < kb_end; ++kb) {
                    const Q8Block& xa0 = s_x[kb][row_warp + grp];
                    const Q8Block& xa1 = s_x[kb][row_warp + grp + 8u];
                    const uint32_t a0_0 = static_cast<uint32_t>(xa0.qs[sub]);
                    const uint32_t a1_0 = static_cast<uint32_t>(xa1.qs[sub]);
                    const uint32_t a2_0 = static_cast<uint32_t>(xa0.qs[sub + 4u]);
                    const uint32_t a3_0 = static_cast<uint32_t>(xa1.qs[sub + 4u]);
                    const float dA0_0 = xa0.d;
                    const float dA0_1 = xa1.d;

                    uint32_t a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
                    float dA1_0 = 0.0f, dA1_1 = 0.0f;
                    if (has_m1) {
                        const Q8Block& xb0 = s_x[kb][row_warp + 16u + grp];
                        const Q8Block& xb1 = s_x[kb][row_warp + 24u + grp];
                        a0_1 = static_cast<uint32_t>(xb0.qs[sub]);
                        a1_1 = static_cast<uint32_t>(xb1.qs[sub]);
                        a2_1 = static_cast<uint32_t>(xb0.qs[sub + 4u]);
                        a3_1 = static_cast<uint32_t>(xb1.qs[sub + 4u]);
                        dA1_0 = xb0.d;
                        dA1_1 = xb1.d;
                    }

#pragma unroll
                    for (unsigned ni = 0u; ni < 2u; ++ni) {
                        const unsigned c_loc = warp_n * 16u + ni * 8u + grp;
                        uint32_t b0, b1;
                        if constexpr (Kind == kWKindIQ4_NL) {
                            const unsigned sw = kb ^ (c_loc & 7u);
                            const unsigned p = s_w[cur_s][c_loc][sw * 4u + sub];
                            b0 = static_cast<uint32_t>(iq4nl_unpack4(p));
                            b1 = static_cast<uint32_t>(iq4nl_unpack4(p >> 4));
                        } else {
                            const unsigned sw0 = (kb * 2u) ^ (c_loc & 7u);
                            const unsigned sw1 = (kb * 2u + 1u) ^ (c_loc & 7u);
                            b0 = s_w[cur_s][c_loc][sw0 * 4u + sub];
                            b1 = s_w[cur_s][c_loc][sw1 * 4u + sub];
                        }
                        const float dB = __half2float(s_sc[cur_s][c_loc][kb]);
                        const float dB_e = __shfl_sync(0xffffffffu, dB, sub * 8u);
                        const float dB_o = __shfl_sync(0xffffffffu, dB, sub * 8u + 4u);
                        int32_t c0, c1, c2, c3;
                        mma_m16n8k32_s8(c0, c1, c2, c3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                        acc[0][ni][0] = fmaf(dA0_0 * dB_e, float(c0), acc[0][ni][0]);
                        acc[0][ni][1] = fmaf(dA0_0 * dB_o, float(c1), acc[0][ni][1]);
                        acc[0][ni][2] = fmaf(dA0_1 * dB_e, float(c2), acc[0][ni][2]);
                        acc[0][ni][3] = fmaf(dA0_1 * dB_o, float(c3), acc[0][ni][3]);
                        if (has_m1) {
                            mma_m16n8k32_s8(
                                c0, c1, c2, c3, a0_1, a1_1, a2_1, a3_1, b0, b1
                            );
                            acc[1][ni][0] =
                                fmaf(dA1_0 * dB_e, float(c0), acc[1][ni][0]);
                            acc[1][ni][1] =
                                fmaf(dA1_0 * dB_o, float(c1), acc[1][ni][1]);
                            acc[1][ni][2] =
                                fmaf(dA1_1 * dB_e, float(c2), acc[1][ni][2]);
                            acc[1][ni][3] =
                                fmaf(dA1_1 * dB_o, float(c3), acc[1][ni][3]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (has_m0) {
#pragma unroll
            for (unsigned mt = 0u; mt < 2u; ++mt) {
                if (mt == 1u && !has_m1)
                    break;
                const unsigned r_top = row_warp + mt * 16u + grp;
                const unsigned r_bot = r_top + 8u;
#pragma unroll
                for (unsigned ni = 0u; ni < 2u; ++ni) {
                    const unsigned c_even = col_warp + ni * 8u + sub * 2u;
                    const unsigned c_odd = c_even + 1u;
                    if (r_top < tile_rows) {
                        float* dst =
                            down_out + std::size_t(off + r0 + r_top) * G::n_embd;
                        dst[c_even] = acc[mt][ni][0];
                        dst[c_odd] = acc[mt][ni][1];
                    }
                    if (r_bot < tile_rows) {
                        float* dst =
                            down_out + std::size_t(off + r0 + r_bot) * G::n_embd;
                        dst[c_even] = acc[mt][ni][2];
                        dst[c_odd] = acc[mt][ni][3];
                    }
                }
            }
        }
        __syncthreads();
    }
#endif
}

// Prefill MoE scatter: weighted sum of each token's 8 expert outputs into moe_out[rows,
// 2304].
__global__ void inkling_moe_scatter_kernel(
    const float* __restrict__ down_out,        // [rows*8, 2304]
    const unsigned* __restrict__ slot_for_rk,  // [rows, 8]
    const float* __restrict__ row_weights,     // [rows, 8]
    float* __restrict__ moe_out                // [rows, 2304]
) {
    const unsigned row = blockIdx.x;
    const unsigned t = threadIdx.x;
    float acc[9];
#pragma unroll
    for (unsigned j = 0; j < 9; ++j)
        acc[j] = 0.0f;
    for (unsigned k = 0; k < G::n_experts_used; ++k) {
        const unsigned slot = slot_for_rk[std::size_t(row) * G::n_experts_used + k];
        const float w = row_weights[std::size_t(row) * G::n_experts_used + k];
        const float* src = down_out + std::size_t(slot) * G::n_embd;
#pragma unroll
        for (unsigned j = 0; j < 9; ++j)
            acc[j] = fmaf(w, src[t + j * 256u], acc[j]);
    }
    float* dst = moe_out + std::size_t(row) * G::n_embd;
#pragma unroll
    for (unsigned j = 0; j < 9; ++j)
        dst[t + j * 256u] = acc[j];
}

// ============================================================================
// Helper dispatchers
// ============================================================================

inline std::optional<WeightKind> to_weight_kind(std::optional<gguf::Encoding> enc) {
    if (!enc)
        return kWKindF32;
    if (*enc == gguf::Encoding::q8_0)
        return kWKindQ8_0;
    if (*enc == gguf::Encoding::iq4_nl)
        return kWKindIQ4_NL;
    return std::nullopt;
}

inline void launch_dequant_fp16(const MatrixRef& m, __half* dst, cudaStream_t stream) {
    const std::size_t total_blocks = (std::size_t(m.out) * m.in) / 32u;
    const unsigned grid = unsigned((total_blocks + 7u) / 8u);
    if (m.kind == kWKindF32)
        inkling_dequant_fp16_kernel<kWKindF32>
            <<<grid, 256, 0, stream>>>(m.qs, m.scales, dst, total_blocks);
    else if (m.kind == kWKindQ8_0)
        inkling_dequant_fp16_kernel<kWKindQ8_0>
            <<<grid, 256, 0, stream>>>(m.qs, m.scales, dst, total_blocks);
    else
        inkling_dequant_fp16_kernel<kWKindIQ4_NL>
            <<<grid, 256, 0, stream>>>(m.qs, m.scales, dst, total_blocks);
    checked(cudaGetLastError());
}

inline void launch_quantize_q8(
    const float* src, Q8Block* dst, std::size_t floats, cudaStream_t stream
) {
    const std::size_t total_blocks = floats / 32u;
    const unsigned grid = unsigned((total_blocks + 7u) / 8u);
    inkling_quantize_q8_kernel<<<grid, 256, 0, stream>>>(src, dst, total_blocks);
    checked(cudaGetLastError());
}

inline void launch_matvec_dp4a(
    const MatrixRef& m,
    const Q8Block* x_q8,
    const float* x_f32,
    float* out,
    unsigned rows,
    cudaStream_t stream
) {
    const unsigned grid = (m.out + 3u) / 4u;
    auto dispatch = [&](auto kind_tag) {
        constexpr int K = decltype(kind_tag)::value;
        if (rows == 1u)
            inkling_matvec_kernel<K, 1><<<grid, 128, 0, stream>>>(
                m.qs, m.scales, x_q8, x_f32, out, m.qs_row_bytes, m.in, m.out, 1u
            );
        else if (rows <= 4u)
            inkling_matvec_kernel<K, 4><<<grid, 128, 0, stream>>>(
                m.qs, m.scales, x_q8, x_f32, out, m.qs_row_bytes, m.in, m.out, rows
            );
        else if (rows <= 8u)
            inkling_matvec_kernel<K, 8><<<grid, 128, 0, stream>>>(
                m.qs, m.scales, x_q8, x_f32, out, m.qs_row_bytes, m.in, m.out, rows
            );
        else
            inkling_matvec_kernel<K, 15><<<grid, 128, 0, stream>>>(
                m.qs, m.scales, x_q8, x_f32, out, m.qs_row_bytes, m.in, m.out, rows
            );
    };
    if (m.kind == kWKindF32)
        dispatch(std::integral_constant<int, kWKindF32>{});
    else if (m.kind == kWKindQ8_0)
        dispatch(std::integral_constant<int, kWKindQ8_0>{});
    else
        dispatch(std::integral_constant<int, kWKindIQ4_NL>{});
    checked(cudaGetLastError());
}

template <typename KernelFn> inline void prefer_max_shared_once(KernelFn fn) {
    static const bool configured = [&]() {
        cudaFuncSetAttribute(
            reinterpret_cast<const void*>(fn),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
        cudaGetLastError();  // ignore if device does not support carveout hint
        return true;
    }();
    (void)configured;
}

inline void launch_dense_mma_q8(
    const MatrixRef& m,
    const Q8Block* x_q8,
    float* out,
    unsigned rows,
    cudaStream_t stream
) {
    if (rows >= 128u && m.out >= 1024u) {
        const dim3 grid((m.out + 63u) / 64u, (rows + 31u) / 32u);
        if (m.kind == kWKindQ8_0) {
            prefer_max_shared_once(inkling_dense_mma_q8_kernel<kWKindQ8_0, 32u, 64u>);
            inkling_dense_mma_q8_kernel<kWKindQ8_0, 32u, 64u><<<grid, 128, 0, stream>>>(
                m.qs, m.scales, x_q8, out, m.qs_row_bytes, m.in, m.out, rows
            );
        } else {
            prefer_max_shared_once(inkling_dense_mma_q8_kernel<kWKindIQ4_NL, 32u, 64u>);
            inkling_dense_mma_q8_kernel<kWKindIQ4_NL, 32u, 64u>
                <<<grid, 128, 0, stream>>>(
                    m.qs, m.scales, x_q8, out, m.qs_row_bytes, m.in, m.out, rows
                );
        }
    } else {
        const dim3 grid((m.out + 31u) / 32u, (rows + 15u) / 16u);
        if (m.kind == kWKindQ8_0) {
            inkling_dense_mma_q8_kernel<kWKindQ8_0, 16u, 32u><<<grid, 128, 0, stream>>>(
                m.qs, m.scales, x_q8, out, m.qs_row_bytes, m.in, m.out, rows
            );
        } else {
            inkling_dense_mma_q8_kernel<kWKindIQ4_NL, 16u, 32u>
                <<<grid, 128, 0, stream>>>(
                    m.qs, m.scales, x_q8, out, m.qs_row_bytes, m.in, m.out, rows
                );
        }
    }
    checked(cudaGetLastError());
}

template <bool CheckNull, bool Batched>
inline bool launch_moe_prefill_gu(
    WeightKind kind,
    unsigned grid_y,
    unsigned rows,
    const unsigned* exp_offsets,
    const unsigned* exp_token_idx,
    const unsigned char* const* gate_up_ptrs,
    const Q8Block* ffn_q8,
    const float* ffn_f32,
    float* act_out,
    std::size_t qs_row_bytes,
    std::size_t scales_offset,
    const unsigned* batch_experts,
    cudaStream_t stream,
    Q8Block* act_q8_out = nullptr
) {
    if (kind == kWKindF32 || rows < 64u) {
        auto run_dp4a = [&](auto kind_tag) {
            constexpr int K = decltype(kind_tag)::value;
            inkling_moe_prefill_gate_up_situ_kernel<K, CheckNull, Batched>
                <<<dim3(G::n_ff_exp / 4u, grid_y), 128, 0, stream>>>(
                    exp_offsets,
                    exp_token_idx,
                    gate_up_ptrs,
                    ffn_q8,
                    ffn_f32,
                    act_out,
                    qs_row_bytes,
                    scales_offset,
                    batch_experts
                );
        };
        if (kind == kWKindF32)
            run_dp4a(std::integral_constant<int, kWKindF32>{});
        else if (kind == kWKindQ8_0)
            run_dp4a(std::integral_constant<int, kWKindQ8_0>{});
        else
            run_dp4a(std::integral_constant<int, kWKindIQ4_NL>{});
        checked(cudaGetLastError());
        return false;
    }
    const bool write_q8 = (act_q8_out != nullptr);
    auto run_mma = [&](auto kind_tag) {
        constexpr int K = decltype(kind_tag)::value;
        if (write_q8) {
            prefer_max_shared_once(
                inkling_moe_prefill_gate_up_situ_mma_kernel<K, CheckNull, Batched, true>
            );
            inkling_moe_prefill_gate_up_situ_mma_kernel<K, CheckNull, Batched, true>
                <<<dim3(G::n_ff_exp / 32u, grid_y), 128, 0, stream>>>(
                    exp_offsets,
                    exp_token_idx,
                    gate_up_ptrs,
                    ffn_q8,
                    act_out,
                    qs_row_bytes,
                    scales_offset,
                    batch_experts,
                    act_q8_out
                );
        } else {
            prefer_max_shared_once(
                inkling_moe_prefill_gate_up_situ_mma_kernel<
                    K,
                    CheckNull,
                    Batched,
                    false>
            );
            inkling_moe_prefill_gate_up_situ_mma_kernel<K, CheckNull, Batched, false>
                <<<dim3(G::n_ff_exp / 32u, grid_y), 128, 0, stream>>>(
                    exp_offsets,
                    exp_token_idx,
                    gate_up_ptrs,
                    ffn_q8,
                    act_out,
                    qs_row_bytes,
                    scales_offset,
                    batch_experts,
                    nullptr
                );
        }
    };
    if (kind == kWKindQ8_0)
        run_mma(std::integral_constant<int, kWKindQ8_0>{});
    else
        run_mma(std::integral_constant<int, kWKindIQ4_NL>{});
    checked(cudaGetLastError());
    return write_q8;
}

template <bool CheckNull, bool Batched>
inline void launch_moe_prefill_dn(
    WeightKind kind,
    unsigned grid_y,
    unsigned rows,
    const unsigned* exp_offsets,
    const unsigned char* const* down_ptrs,
    const Q8Block* act_q8,
    const float* act_f32,
    float* down_out,
    std::size_t qs_row_bytes,
    std::size_t scales_offset,
    const unsigned* batch_experts,
    cudaStream_t stream
) {
    if (kind == kWKindF32 || rows < 64u) {
        auto run_dp4a = [&](auto kind_tag) {
            constexpr int K = decltype(kind_tag)::value;
            inkling_moe_prefill_down_kernel<K, CheckNull, Batched>
                <<<dim3(G::n_embd / 4u, grid_y), 128, 0, stream>>>(
                    exp_offsets,
                    down_ptrs,
                    act_q8,
                    act_f32,
                    down_out,
                    qs_row_bytes,
                    scales_offset,
                    batch_experts
                );
        };
        if (kind == kWKindF32)
            run_dp4a(std::integral_constant<int, kWKindF32>{});
        else if (kind == kWKindQ8_0)
            run_dp4a(std::integral_constant<int, kWKindQ8_0>{});
        else
            run_dp4a(std::integral_constant<int, kWKindIQ4_NL>{});
    } else if (kind == kWKindQ8_0) {
        prefer_max_shared_once(
            inkling_moe_prefill_down_mma_kernel<kWKindQ8_0, CheckNull, Batched>
        );
        inkling_moe_prefill_down_mma_kernel<kWKindQ8_0, CheckNull, Batched>
            <<<dim3(G::n_embd / 32u, grid_y), 128, 0, stream>>>(
                exp_offsets,
                down_ptrs,
                act_q8,
                down_out,
                qs_row_bytes,
                scales_offset,
                batch_experts
            );
    } else {
        prefer_max_shared_once(
            inkling_moe_prefill_down_mma_kernel<kWKindIQ4_NL, CheckNull, Batched>
        );
        inkling_moe_prefill_down_mma_kernel<kWKindIQ4_NL, CheckNull, Batched>
            <<<dim3(G::n_embd / 32u, grid_y), 128, 0, stream>>>(
                exp_offsets,
                down_ptrs,
                act_q8,
                down_out,
                qs_row_bytes,
                scales_offset,
                batch_experts
            );
    }
    checked(cudaGetLastError());
}

struct DecodeProjSpec {
    const MatrixRef* m;
    float* out;
    unsigned x_slot = 0u;
};

inline void launch_fused_decode_proj_multi(
    std::initializer_list<DecodeProjSpec> specs,
    const Q8Block* const* x_q8_ptrs,
    const float* const* x_f32_ptrs,
    unsigned n_inputs,
    cudaStream_t stream
) {
    FusedDecodeProjArgs args{};
    args.n_inputs = n_inputs;
    for (unsigned i = 0; i < n_inputs; ++i) {
        args.x_q8[i] = x_q8_ptrs[i];
        args.x_f32[i] = x_f32_ptrs[i];
    }
    unsigned off = 0u;
    for (const auto& sp : specs) {
        if (!sp.m)
            continue;
        if (args.count == 0u)
            args.in_dim = sp.m->in;
        args.entries[args.count++] = {
            sp.m->qs,
            sp.m->scales,
            sp.out,
            sp.m->qs_row_bytes,
            sp.m->out,
            off,
            int(sp.m->kind),
            sp.x_slot
        };
        off += sp.m->out;
    }
    args.total_cols = off;
    const unsigned grid = (args.total_cols + 7u) / 8u;
    inkling_fused_decode_proj_kernel<<<grid, 128, 0, stream>>>(args);
    checked(cudaGetLastError());
}

inline void launch_fused_verify_proj_multi(
    std::initializer_list<DecodeProjSpec> specs,
    const Q8Block* const* x_q8_ptrs,
    const float* const* x_f32_ptrs,
    unsigned n_inputs,
    unsigned rows,
    cudaStream_t stream
) {
    FusedDecodeProjArgs args{};
    args.n_inputs = n_inputs;
    for (unsigned i = 0; i < n_inputs; ++i) {
        args.x_q8[i] = x_q8_ptrs[i];
        args.x_f32[i] = x_f32_ptrs[i];
    }
    unsigned off = 0u;
    for (const auto& sp : specs) {
        if (!sp.m)
            continue;
        if (args.count == 0u)
            args.in_dim = sp.m->in;
        args.entries[args.count++] = {
            sp.m->qs,
            sp.m->scales,
            sp.out,
            sp.m->qs_row_bytes,
            sp.m->out,
            off,
            int(sp.m->kind),
            sp.x_slot
        };
        off += sp.m->out;
    }
    args.total_cols = off;
    const unsigned grid = (args.total_cols + 3u) / 4u;
    inkling_fused_verify_proj_kernel<<<grid, 128, 0, stream>>>(args, rows);
    checked(cudaGetLastError());
}

inline void launch_fused_decode_proj(
    std::initializer_list<std::pair<const MatrixRef*, float*>> pairs,
    const Q8Block* x_q8,
    const float* x_f32,
    cudaStream_t stream
) {
    FusedDecodeProjArgs args{};
    args.n_inputs = 1u;
    args.x_q8[0] = nullptr;
    args.x_f32[0] = x_f32;
    unsigned off = 0u;
    for (const auto& [m, out] : pairs) {
        if (!m)
            continue;
        if (args.count == 0u)
            args.in_dim = m->in;
        if (m->kind != kWKindF32)
            args.x_q8[0] = x_q8;
        args.entries[args.count++] = {
            m->qs, m->scales, out, m->qs_row_bytes, m->out, off, int(m->kind), 0u
        };
        off += m->out;
    }
    args.total_cols = off;
    const unsigned grid = (args.total_cols + 7u) / 8u;
    inkling_fused_decode_proj_kernel<<<grid, 128, 0, stream>>>(args);
    checked(cudaGetLastError());
}

// ============================================================================
// GPU-resident Inkling 2 Mini Executor
// ============================================================================

struct ScratchViews {
    float* residual[9]{};
    float* inputs[3]{};
    float* messages[4]{};
    float* q = nullptr;
    float* gate = nullptr;
    float* attn_out = nullptr;
    float* k_raw = nullptr;
    float* v_raw = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* r_cur = nullptr;
    float* sinks = nullptr;
    float* k_dyn = nullptr;
    float* v_dyn = nullptr;
    float* ctrl_cat = nullptr;
    float* ctrl_gate = nullptr;
    float* ctrl_g = nullptr;
    float* ctrl_f = nullptr;
    float* router_logits = nullptr;
    float* moe_in = nullptr;  // also reused as down_out
    float* act_out = nullptr;
    Q8Block* x_q8 = nullptr;
    float* logits = nullptr;
    float* attn_partial = nullptr;
    void* blas_ws = nullptr;
    unsigned* row_experts = nullptr;      // [rows, 8]
    float* row_weights = nullptr;         // [rows, 8]
    unsigned* exp_offsets = nullptr;      // [129]
    unsigned* exp_token_idx = nullptr;    // [rows * 8]
    unsigned* exp_slot_for_rk = nullptr;  // [rows * 8]
    unsigned* active_experts = nullptr;   // [128] compact active list for rows <= 8
    float* argmax_p_val = nullptr;        // [256]
    unsigned* argmax_p_idx = nullptr;     // [256]
    unsigned* argmax_p_bad = nullptr;     // [256]
    ArgmaxResult* argmax_out = nullptr;   // [1]
    unsigned* router_done = nullptr;      // [1] atomic counter for fused decode router
    static constexpr std::size_t kHybridHalfBytes = gguf_projection_staging_bytes / 2;
    static constexpr unsigned kMaxHybridBatch = 8u;
    static constexpr unsigned kHostMoePrefillMaxRows = 48u;
    unsigned char* hybrid_raw[2]{};
    unsigned char* hybrid_soa[2]{};
    unsigned* hybrid_status = nullptr;
    unsigned* hybrid_batch_experts[2]{};
    const unsigned char** hybrid_batch_ptrs[2]{};
    float* hybrid_host_moe = nullptr;
    std::size_t total_bytes = 0;

    static ScratchViews plan(
        std::size_t rows,
        CudaDeviceOperations& arena,
        bool bind_ptrs,
        bool hybrid_mode = false,
        bool alias_moe_act = false
    ) {
        ScratchViews v{};
        Layout l;
        const std::size_t expert_rows = rows * G::n_experts_used;
        std::size_t off_res[9], off_inp[3], off_msg[4];
        for (int i = 0; i < 9; ++i)
            off_res[i] = l.add(rows * G::n_embd * sizeof(float));
        for (int i = 0; i < 3; ++i)
            off_inp[i] = l.add(rows * G::n_embd * sizeof(float));
        for (int i = 0; i < 4; ++i)
            off_msg[i] = l.add(rows * G::n_embd * sizeof(float));

        // Loop controls, Attention (Steps 2-6), and MoE (Step 8) have strictly
        // disjoint lifetimes within every layer; alias them in one shared union
        // so 1024-row prefill chunks fit inside the 240 MiB scratch cap!
        // Within Attention, k_raw/v_raw/k/v/k_dyn/v_dyn are dead once Step 4
        // stores KV into the mirror, so they alias with attn_out (Steps 5-6).
        // Within MoE, when down weights are quantized (IQ4_NL/Q8_0), act_out is
        // quantized into x_q8 before down_mma writes moe_in, so act_out aliases
        // with moe_in.
        Layout l_ctrl;
        const auto rel_ctrl_cat = l_ctrl.add(rows * 2 * G::n_embd * sizeof(float));
        const auto rel_ctrl_gate =
            l_ctrl.add(rows * 3 * G::loop_gate_rank * sizeof(float));
        const auto rel_ctrl_g = l_ctrl.add(rows * G::n_embd * sizeof(float));
        const auto rel_ctrl_f = l_ctrl.add(rows * G::n_embd * sizeof(float));

        Layout l_attn;
        const auto rel_q = l_attn.add(rows * G::n_embd_q * sizeof(float));
        const auto rel_gate = l_attn.add(rows * G::n_embd_q * sizeof(float));
        const auto rel_r_cur = l_attn.add(rows * G::n_heads * G::n_rel * sizeof(float));
        const auto rel_sinks = l_attn.add(rows * G::n_heads * sizeof(float));
        const std::size_t attn_tail_base = l_attn.bytes;

        Layout l_kv;
        const auto rel_k_raw = l_kv.add(rows * G::n_embd_k_gqa * sizeof(float));
        const auto rel_v_raw = l_kv.add(rows * G::n_embd_k_gqa * sizeof(float));
        const auto rel_k = l_kv.add(rows * G::n_embd_k_gqa * sizeof(float));
        const auto rel_v = l_kv.add(rows * G::n_embd_k_gqa * sizeof(float));
        const auto rel_k_dyn =
            l_kv.add(rows * G::n_conv * G::n_kv_heads * sizeof(float));
        const auto rel_v_dyn =
            l_kv.add(rows * G::n_conv * G::n_kv_heads * sizeof(float));

        Layout l_aout;
        const auto rel_attn_out = l_aout.add(rows * G::n_embd_q * sizeof(float));
        const auto rel_partial = l_aout.add(kAttnPartialBytes);

        const std::size_t attn_bytes =
            attn_tail_base + std::max(l_kv.bytes, l_aout.bytes);

        Layout l_moe;
        std::size_t rel_router = 0, rel_moe_in = 0, rel_act = 0;
        if (alias_moe_act) {
            const std::size_t router_b = rows * G::n_experts * sizeof(float);
            const std::size_t moe_in_b = expert_rows * G::n_embd * sizeof(float);
            const std::size_t act_b = expert_rows * G::n_ff_exp * sizeof(float);
            rel_router = 0;
            rel_moe_in = 0;
            rel_act = 0;
            l_moe.add(std::max({router_b, moe_in_b, act_b}));
        } else {
            rel_moe_in = l_moe.add(expert_rows * G::n_embd * sizeof(float));
            rel_act = l_moe.add(expert_rows * G::n_ff_exp * sizeof(float));
            rel_router = 0;
        }

        const std::size_t shared_phase_bytes =
            std::max({l_ctrl.bytes, attn_bytes, l_moe.bytes});
        const auto off_phase = l.add(shared_phase_bytes);

        const std::size_t q8_blocks_max = std::max<std::size_t>(
            rows * (G::n_embd / 32) + expert_rows * (G::n_ff_exp / 32),
            rows * (G::n_embd_q / 32)
        );
        const auto off_x_q8 = l.add(q8_blocks_max * sizeof(Q8Block));
        const auto off_logits = l.add(G::n_vocab_unpadded * sizeof(float));
        const auto off_blas = l.add(kBlasWorkspaceBytes);
        const auto off_meta = l.add(kRoutingMetaBytes);
        std::size_t off_hraw[2]{}, off_hsoa[2]{}, off_hstatus = 0, off_hbe[2]{},
                                                  off_hbp[2]{}, off_hmoe = 0;
        if (hybrid_mode) {
            off_hraw[0] = l.add(kHybridHalfBytes);
            off_hraw[1] = l.add(kHybridHalfBytes);
            off_hsoa[0] = l.add(kHybridHalfBytes);
            off_hsoa[1] = l.add(kHybridHalfBytes);
            off_hstatus = l.add(sizeof(unsigned));
            off_hbe[0] = l.add(kMaxHybridBatch * sizeof(unsigned));
            off_hbe[1] = l.add(kMaxHybridBatch * sizeof(unsigned));
            off_hbp[0] = l.add(kMaxHybridBatch * sizeof(const unsigned char*));
            off_hbp[1] = l.add(kMaxHybridBatch * sizeof(const unsigned char*));
            off_hmoe = l.add(
                std::min<std::size_t>(rows, kHostMoePrefillMaxRows) * G::n_embd
                * sizeof(float)
            );
        }
        v.total_bytes = l.bytes;
        if (!bind_ptrs)
            return v;
        for (int i = 0; i < 9; ++i)
            v.residual[i] = arena.at<float>(off_res[i]);
        for (int i = 0; i < 3; ++i)
            v.inputs[i] = arena.at<float>(off_inp[i]);
        for (int i = 0; i < 4; ++i)
            v.messages[i] = arena.at<float>(off_msg[i]);
        v.q = arena.at<float>(off_phase + rel_q);
        v.gate = arena.at<float>(off_phase + rel_gate);
        v.r_cur = arena.at<float>(off_phase + rel_r_cur);
        v.sinks = arena.at<float>(off_phase + rel_sinks);
        v.k_raw = arena.at<float>(off_phase + attn_tail_base + rel_k_raw);
        v.v_raw = arena.at<float>(off_phase + attn_tail_base + rel_v_raw);
        v.k = arena.at<float>(off_phase + attn_tail_base + rel_k);
        v.v = arena.at<float>(off_phase + attn_tail_base + rel_v);
        v.k_dyn = arena.at<float>(off_phase + attn_tail_base + rel_k_dyn);
        v.v_dyn = arena.at<float>(off_phase + attn_tail_base + rel_v_dyn);
        v.attn_out = arena.at<float>(off_phase + attn_tail_base + rel_attn_out);
        v.attn_partial = arena.at<float>(off_phase + attn_tail_base + rel_partial);
        v.ctrl_cat = arena.at<float>(off_phase + rel_ctrl_cat);
        v.ctrl_gate = arena.at<float>(off_phase + rel_ctrl_gate);
        v.ctrl_g = arena.at<float>(off_phase + rel_ctrl_g);
        v.ctrl_f = arena.at<float>(off_phase + rel_ctrl_f);
        v.router_logits = arena.at<float>(off_phase + rel_router);
        v.moe_in = arena.at<float>(off_phase + rel_moe_in);
        v.act_out = arena.at<float>(off_phase + rel_act);
        v.x_q8 = arena.at<Q8Block>(off_x_q8);
        v.logits = arena.at<float>(off_logits);
        v.blas_ws = arena.at<void>(off_blas);
        // Sub-slice routing & argmax metadata inside the 2 MiB block
        Layout ml;
        const auto off_re = ml.add(expert_rows * sizeof(unsigned));
        const auto off_rw = ml.add(expert_rows * sizeof(float));
        const auto off_eo = ml.add((G::n_experts + 1) * sizeof(unsigned));
        const auto off_ti = ml.add(expert_rows * sizeof(unsigned));
        const auto off_sr = ml.add(expert_rows * sizeof(unsigned));
        const auto off_ae = ml.add(G::n_experts * sizeof(unsigned));
        const auto off_apv = ml.add(256 * sizeof(float));
        const auto off_api = ml.add(256 * sizeof(unsigned));
        const auto off_apb = ml.add(256 * sizeof(unsigned));
        const auto off_ao = ml.add(sizeof(ArgmaxResult));
        const auto off_rd = ml.add(sizeof(unsigned));
        require(ml.bytes <= kRoutingMetaBytes, "inkling_gpu_meta_scratch");
        v.row_experts = arena.at<unsigned>(off_meta + off_re);
        v.row_weights = arena.at<float>(off_meta + off_rw);
        v.exp_offsets = arena.at<unsigned>(off_meta + off_eo);
        v.exp_token_idx = arena.at<unsigned>(off_meta + off_ti);
        v.exp_slot_for_rk = arena.at<unsigned>(off_meta + off_sr);
        v.active_experts = arena.at<unsigned>(off_meta + off_ae);
        v.argmax_p_val = arena.at<float>(off_meta + off_apv);
        v.argmax_p_idx = arena.at<unsigned>(off_meta + off_api);
        v.argmax_p_bad = arena.at<unsigned>(off_meta + off_apb);
        v.argmax_out = arena.at<ArgmaxResult>(off_meta + off_ao);
        v.router_done = arena.at<unsigned>(off_meta + off_rd);
        if (hybrid_mode) {
            for (int p = 0; p < 2; ++p) {
                v.hybrid_raw[p] = arena.at<unsigned char>(off_hraw[p]);
                v.hybrid_soa[p] = arena.at<unsigned char>(off_hsoa[p]);
                v.hybrid_batch_experts[p] = arena.at<unsigned>(off_hbe[p]);
                v.hybrid_batch_ptrs[p] = arena.at<const unsigned char*>(off_hbp[p]);
            }
            v.hybrid_status = arena.at<unsigned>(off_hstatus);
            v.hybrid_host_moe = arena.at<float>(off_hmoe);
        }
        return v;
    }
};

class InklingGpuRunner final : public kadan::InklingGpuExecutor {
public:
    using StateRunner = std::function<void(
        const std::atomic_bool&,
        std::function<void(DeviceWorkspace&, const std::atomic_bool&)>
    )>;

    InklingGpuRunner(StateRunner run_on_state, kadan::InklingGpuModelDesc desc)
        : run_on_state_(std::move(run_on_state)), desc_(std::move(desc)) {
        // Copy small host-side F32 parameter spans so desc_ remains self-contained
        // if re-uploaded after release_scratch(false) / release_devices().
        out_norm_.assign(desc_.out_norm.begin(), desc_.out_norm.end());
        out_res_query_.assign(desc_.out_res_query.begin(), desc_.out_res_query.end());
        host_layers_.resize(G::n_phys);
        for (std::size_t i = 0; i < G::n_phys; ++i) {
            const auto& src = desc_.layers[i];
            auto& dst = host_layers_[i];
            dst.is_swa = src.is_swa;
            dst.has_attn_res = src.has_attn_res;
            dst.has_exp_bias = src.has_exp_bias;
            dst.attn_norm.assign(src.attn_norm.begin(), src.attn_norm.end());
            dst.attn_q_inp_norm.assign(
                src.attn_q_inp_norm.begin(), src.attn_q_inp_norm.end()
            );
            dst.attn_k_inp_norm.assign(
                src.attn_k_inp_norm.begin(), src.attn_k_inp_norm.end()
            );
            dst.attn_v_inp_norm.assign(
                src.attn_v_inp_norm.begin(), src.attn_v_inp_norm.end()
            );
            dst.attn_q_clip.assign(src.attn_q_clip.begin(), src.attn_q_clip.end());
            dst.attn_rel_bias.assign(
                src.attn_rel_bias.begin(), src.attn_rel_bias.end()
            );
            dst.attn_rel_clip.assign(
                src.attn_rel_clip.begin(), src.attn_rel_clip.end()
            );
            for (std::size_t k = 0; k < G::n_conv; ++k) {
                dst.attn_k_conv[k].assign(
                    src.attn_k_conv[k].begin(), src.attn_k_conv[k].end()
                );
                dst.attn_v_conv[k].assign(
                    src.attn_v_conv[k].begin(), src.attn_v_conv[k].end()
                );
                dst.attn_post_conv[k].assign(
                    src.attn_post_conv[k].begin(), src.attn_post_conv[k].end()
                );
                dst.ffn_post_conv[k].assign(
                    src.ffn_post_conv[k].begin(), src.ffn_post_conv[k].end()
                );
            }
            dst.attn_res_query.assign(
                src.attn_res_query.begin(), src.attn_res_query.end()
            );
            dst.ffn_res_query.assign(
                src.ffn_res_query.begin(), src.ffn_res_query.end()
            );
            dst.ffn_norm.assign(src.ffn_norm.begin(), src.ffn_norm.end());
            dst.ffn_exp_probs_b.assign(
                src.ffn_exp_probs_b.begin(), src.ffn_exp_probs_b.end()
            );
        }
        host_loops_.resize(G::loop_core_len);
        for (std::size_t i = 0; i < G::loop_core_len; ++i) {
            host_loops_[i].msg_query.assign(
                desc_.loop_layers[i].msg_query.begin(),
                desc_.loop_layers[i].msg_query.end()
            );
        }
        if (desc_.mtp.has_value()) {
            const auto& m = *desc_.mtp;
            host_mtp_.present = true;
            host_mtp_.quantize_q8 = m.quantize_q8;
            host_mtp_.max_draft_tokens = m.max_draft_tokens;
            host_mtp_.fuse_alpha = m.fuse_alpha;
            host_mtp_.mask_embed.assign(m.mask_embed.begin(), m.mask_embed.end());
            host_mtp_.norm_weight.assign(m.norm_weight.begin(), m.norm_weight.end());
            host_mtp_.markov_dflare_norm.assign(
                m.markov_dflare_norm.begin(), m.markov_dflare_norm.end()
            );
            host_mtp_.rnn_proj_bias.assign(
                m.rnn_proj_bias.begin(), m.rnn_proj_bias.end()
            );
            host_mtp_.hidden_out_weight.assign(
                m.hidden_out_weight.begin(), m.hidden_out_weight.end()
            );
            host_mtp_.hidden_out_bias.assign(
                m.hidden_out_bias.begin(), m.hidden_out_bias.end()
            );
            for (std::size_t il = 0; il < M::n_layers; ++il) {
                const auto& sl = m.layers[il];
                auto& dl = host_mtp_.layers[il];
                dl.dflare_norm.assign(sl.dflare_norm.begin(), sl.dflare_norm.end());
                dl.input_layernorm.assign(
                    sl.input_layernorm.begin(), sl.input_layernorm.end()
                );
                dl.post_attention_layernorm.assign(
                    sl.post_attention_layernorm.begin(),
                    sl.post_attention_layernorm.end()
                );
                dl.q_norm.assign(sl.q_norm.begin(), sl.q_norm.end());
                dl.k_norm.assign(sl.k_norm.begin(), sl.k_norm.end());
                dl.k_norm_ctx.assign(sl.k_norm_ctx.begin(), sl.k_norm_ctx.end());
            }
        }
    }

    ~InklingGpuRunner() override {
        abort_decode_async();
        try {
            std::atomic_bool no_cancel{false};
            run_on_state_(no_cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
                auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
                release_decision_slot(arena);
                release_mtp_resources(arena);
            });
        } catch (...) {
        }
    }

    // Validates formats and eagerly admits all weights + small params on GPU.
    // Returns false if the GPU cannot hold the full model (clean Strata fallback).
    bool initialize(const std::atomic_bool& cancel) {
        if (desc_.layers.size() != G::n_phys
            || desc_.loop_layers.size() != G::loop_core_len)
            return false;
        if (!to_weight_kind(desc_.output_weight.encoding))
            return false;
        for (std::size_t i = 0; i < G::n_phys; ++i) {
            const auto& l = desc_.layers[i];
            for (const auto* m :
                 {&l.wq,
                  &l.wk,
                  &l.wv,
                  &l.wo,
                  &l.wgate,
                  &l.wrel,
                  &l.wsink,
                  &l.wffn_router})
                if (!to_weight_kind(m->encoding))
                    return false;
            if (!l.is_swa) {
                if (!to_weight_kind(l.wk_conv_proj.encoding)
                    || !to_weight_kind(l.wv_conv_proj.encoding))
                    return false;
            }
            const auto gk = to_weight_kind(l.wffn_gate_up[0].encoding);
            const auto dk = to_weight_kind(l.wffn_down[0].encoding);
            if (!gk || !dk)
                return false;
            for (std::size_t e = 0; e < G::n_experts; ++e) {
                if (to_weight_kind(l.wffn_gate_up[e].encoding) != gk
                    || to_weight_kind(l.wffn_down[e].encoding) != dk)
                    return false;
            }
        }
        for (std::size_t i = 0; i < G::loop_core_len; ++i) {
            const auto& ll = desc_.loop_layers[i];
            for (std::size_t c = 0; c < G::loop_ctrl_count; ++c) {
                if (!to_weight_kind(ll.ctrl_down[c].encoding)
                    || !to_weight_kind(ll.ctrl_gain[c].encoding)
                    || !to_weight_kind(ll.ctrl_forget[c].encoding))
                    return false;
            }
        }
        bool ok = false;
        run_on_state_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
            ok = ensure_weights_and_params(ws, cancel, failed);
        });
        return ok;
    }

    void reset() override {
        if (async_pending_)
            abort_decode_async();
        for (auto& b : gpu_boundaries_)
            b = {};
        mtp_.valid_tokens = ~std::size_t(0);
        for (unsigned i = 0; i < G::n_gpu_boundary_slots; ++i) {
            mtp_.boundary_valid[i] = false;
            mtp_.boundary_tokens[i] = 0;
        }
        std::atomic_bool no_cancel{false};
        run_on_state_(no_cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            arena.sync_inkling_stream();
            if (arena.decision_mirrors.empty())
                decision_slot_ = {};
            arena.invalidate_inkling_graph();
            if (auto it = arena.recurrent.find(kInklingConvKey);
                it != arena.recurrent.end() && it->second.data) {
                checked(
                    cudaMemset(it->second.data, 0, it->second.floats * sizeof(float))
                );
            }
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                if (auto it = arena.mirrors.find(s); it != arena.mirrors.end())
                    it->second.valid = 0;
            }
            for (std::size_t il = 0; il < M::n_layers; ++il) {
                if (auto it = arena.mirrors.find(kInklingMtpKvKeyBase + il);
                    it != arena.mirrors.end())
                    it->second.valid = 0;
            }
            if (arena.mtp_buffers.count(kInklingMtpWeightsKey) == 0
                || arena.mtp_buffers.count(kInklingMtpParamsKey) == 0) {
                const auto saved_stats = mtp_.stats;
                mtp_ = {};
                mtp_.stats = saved_stats;
                mtp_attempted_ = false;
            } else if (
                auto it = arena.recurrent.find(kInklingMtpStateKey);
                it != arena.recurrent.end() && it->second.data
            ) {
                checked(cudaMemset(it->second.data, 0, M::n_embd * sizeof(float)));
            } else {
                // Weights persisted across release_mirrors(); re-allocate tiny f_rnn
                // state on next ensure_weights_and_params().
                mtp_.d_f_rnn_last = nullptr;
                for (unsigned bi = 0; bi < G::n_gpu_boundary_slots; ++bi)
                    mtp_.d_f_rnn_boundary[bi] = nullptr;
                mtp_.ready = false;
                mtp_attempted_ = false;
            }
        });
    }

    void release_weights() override {
        if (async_pending_)
            abort_decode_async();
        for (auto& b : gpu_boundaries_)
            b = {};
        d_out_norm_ = nullptr;
        output_chunk_count_ = 0;
        mtp_attempted_ = false;
        std::atomic_bool no_cancel{false};
        run_on_state_(no_cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            release_decision_slot(arena);
            release_mtp_resources(arena);
            arena.release_weights();
        });
    }

    void save_boundary(
        unsigned slot_idx, std::size_t valid_tokens, const std::atomic_bool& cancel
    ) override {
        if (hybrid_mode_ || slot_idx >= G::n_gpu_boundary_slots || !valid_tokens)
            return;
        const std::size_t conv_floats =
            G::n_slots * G::n_conv_hist * G::n_conv_channels;
        const std::size_t swa_win = std::min(desc_.context, G::n_swa_window);
        const std::size_t ring_cap = 2 * swa_win;
        const std::size_t win_start =
            valid_tokens > swa_win ? valid_tokens - swa_win : 0;
        const std::size_t count = valid_tokens - win_start;
        const std::size_t boundary_bytes = kadan::inkling_gpu_boundary_bytes(count);
        const std::size_t boundary_floats = boundary_bytes / sizeof(float);
        const std::size_t src_start = win_start % ring_cap;
        const std::size_t part1 = std::min(count, ring_cap - src_start);
        const std::size_t part2 = count - part1;

        run_on_state_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
            stop(cancel, failed);
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            const auto conv_it = arena.recurrent.find(kInklingConvKey);
            if (conv_it == arena.recurrent.end() || !conv_it->second.data) {
                gpu_boundaries_[slot_idx] = {};
                return;
            }
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                if (!G::is_swa_phys(G::slot_phys(s)))
                    continue;
                const auto mit = arena.mirrors.find(s);
                if (mit == arena.mirrors.end() || !mit->second.data) {
                    gpu_boundaries_[slot_idx] = {};
                    return;
                }
            }
            const std::uint64_t bkey = kInklingBoundaryKeyBase + slot_idx;
            if (auto it = arena.recurrent.find(bkey);
                it != arena.recurrent.end() && it->second.floats != boundary_floats) {
                arena.sync_inkling_stream();
                arena.release_recurrent(it->second);
                arena.recurrent.erase(it);
            }
            auto* rec = arena.recurrent_state(bkey, boundary_floats, false);
            if (!rec)
                rec = arena.recurrent_state(bkey, boundary_floats, true);
            if (!rec || !rec->data) {
                gpu_boundaries_[slot_idx] = {};
                return;
            }
            cudaStream_t stream = arena.ensure_inkling_stream();
            checked(cudaMemcpyAsync(
                rec->data,
                conv_it->second.data,
                conv_floats * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
            auto* swa_dst = reinterpret_cast<unsigned char*>(rec->data + conv_floats);
            const std::size_t row_bytes = G::kv_q8_row_bytes;
            std::size_t swa_idx = 0;
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                if (!G::is_swa_phys(G::slot_phys(s)))
                    continue;
                const auto& m = arena.mirrors.at(s);
                const auto* m_keys = reinterpret_cast<const unsigned char*>(m.data);
                const auto* m_vals = m_keys + m.capacity * row_bytes;
                unsigned char* dst_k = swa_dst + (swa_idx * 2) * count * row_bytes;
                unsigned char* dst_v = dst_k + count * row_bytes;
                checked(cudaMemcpyAsync(
                    dst_k,
                    m_keys + src_start * row_bytes,
                    part1 * row_bytes,
                    cudaMemcpyDeviceToDevice,
                    stream
                ));
                checked(cudaMemcpyAsync(
                    dst_v,
                    m_vals + src_start * row_bytes,
                    part1 * row_bytes,
                    cudaMemcpyDeviceToDevice,
                    stream
                ));
                if (part2 > 0) {
                    checked(cudaMemcpyAsync(
                        dst_k + part1 * row_bytes,
                        m_keys,
                        part2 * row_bytes,
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                    checked(cudaMemcpyAsync(
                        dst_v + part1 * row_bytes,
                        m_vals,
                        part2 * row_bytes,
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                }
                ++swa_idx;
            }
            // Also snapshot DSpark MTP SWA KV (layers 0 & 2) + f_rnn state when warm.
            mtp_.boundary_valid[slot_idx] = false;
            mtp_.boundary_tokens[slot_idx] = 0;
            if (mtp_.ready && mtp_.valid_tokens == valid_tokens && mtp_.d_f_rnn_last
                && mtp_.d_f_rnn_boundary[slot_idx]) {
                const auto m0 = arena.mirrors.find(kInklingMtpKvKeyBase + 0u);
                const auto m2 = arena.mirrors.find(kInklingMtpKvKeyBase + 2u);
                if (m0 != arena.mirrors.end() && m0->second.data
                    && m2 != arena.mirrors.end() && m2->second.data) {
                    const std::size_t m_swa = std::min(desc_.context, M::swa_window);
                    const std::size_t m_ring = 2 * m_swa;
                    const std::size_t m_win_start =
                        valid_tokens > m_swa ? valid_tokens - m_swa : 0;
                    const std::size_t m_count = valid_tokens - m_win_start;
                    const std::size_t m_row_bytes = M::n_embd_k_gqa * sizeof(__half);
                    const std::size_t m_bnd_bytes = 4 * m_count * m_row_bytes;
                    const std::size_t m_bnd_floats =
                        (m_bnd_bytes + sizeof(float) - 1) / sizeof(float);
                    const std::uint64_t mbkey = kInklingMtpBoundaryKeyBase + slot_idx;
                    if (auto it = arena.recurrent.find(mbkey);
                        it != arena.recurrent.end()
                        && it->second.floats != m_bnd_floats) {
                        arena.sync_inkling_stream();
                        arena.release_recurrent(it->second);
                        arena.recurrent.erase(it);
                    }
                    auto* mrec = arena.recurrent_state(mbkey, m_bnd_floats, false);
                    if (!mrec)
                        mrec = arena.recurrent_state(mbkey, m_bnd_floats, true);
                    if (mrec && mrec->data) {
                        checked(cudaMemcpyAsync(
                            mtp_.d_f_rnn_boundary[slot_idx],
                            mtp_.d_f_rnn_last,
                            M::n_embd * sizeof(float),
                            cudaMemcpyDeviceToDevice,
                            stream
                        ));
                        const std::size_t m_src_start = m_win_start % m_ring;
                        const std::size_t m_p1 =
                            std::min(m_count, m_ring - m_src_start);
                        const std::size_t m_p2 = m_count - m_p1;
                        auto* m_dst = reinterpret_cast<unsigned char*>(mrec->data);
                        const std::size_t swa_layers[2] = {0u, 2u};
                        for (std::size_t si = 0; si < 2; ++si) {
                            const auto& mm =
                                arena.mirrors.at(kInklingMtpKvKeyBase + swa_layers[si]);
                            const auto* mk =
                                reinterpret_cast<const unsigned char*>(mm.data);
                            const auto* mv = mk + mm.capacity * m_row_bytes;
                            unsigned char* dk =
                                m_dst + (si * 2) * m_count * m_row_bytes;
                            unsigned char* dv = dk + m_count * m_row_bytes;
                            checked(cudaMemcpyAsync(
                                dk,
                                mk + m_src_start * m_row_bytes,
                                m_p1 * m_row_bytes,
                                cudaMemcpyDeviceToDevice,
                                stream
                            ));
                            checked(cudaMemcpyAsync(
                                dv,
                                mv + m_src_start * m_row_bytes,
                                m_p1 * m_row_bytes,
                                cudaMemcpyDeviceToDevice,
                                stream
                            ));
                            if (m_p2 > 0) {
                                checked(cudaMemcpyAsync(
                                    dk + m_p1 * m_row_bytes,
                                    mk,
                                    m_p2 * m_row_bytes,
                                    cudaMemcpyDeviceToDevice,
                                    stream
                                ));
                                checked(cudaMemcpyAsync(
                                    dv + m_p1 * m_row_bytes,
                                    mv,
                                    m_p2 * m_row_bytes,
                                    cudaMemcpyDeviceToDevice,
                                    stream
                                ));
                            }
                        }
                        mtp_.boundary_valid[slot_idx] = true;
                        mtp_.boundary_tokens[slot_idx] = valid_tokens;
                    }
                }
            }
            gpu_boundaries_[slot_idx] = {true, valid_tokens};
        });
    }

    bool restore_boundary(
        unsigned slot_idx, std::size_t boundary_tokens, const std::atomic_bool& cancel
    ) override {
        if (hybrid_mode_ || slot_idx >= G::n_gpu_boundary_slots || !boundary_tokens)
            return false;
        if (!gpu_boundaries_[slot_idx].valid
            || gpu_boundaries_[slot_idx].tokens != boundary_tokens)
            return false;

        const std::size_t conv_floats =
            G::n_slots * G::n_conv_hist * G::n_conv_channels;
        const std::size_t swa_win = std::min(desc_.context, G::n_swa_window);
        const std::size_t ring_cap = 2 * swa_win;
        const std::size_t win_start =
            boundary_tokens > swa_win ? boundary_tokens - swa_win : 0;
        const std::size_t count = boundary_tokens - win_start;
        const std::size_t boundary_bytes = kadan::inkling_gpu_boundary_bytes(count);
        const std::size_t boundary_floats = boundary_bytes / sizeof(float);
        const std::size_t dst_start = win_start % ring_cap;
        const std::size_t part1 = std::min(count, ring_cap - dst_start);
        const std::size_t part2 = count - part1;

        bool restored = false;
        run_on_state_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
            stop(cancel, failed);
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            const auto bnd_it =
                arena.recurrent.find(kInklingBoundaryKeyBase + slot_idx);
            const auto conv_it = arena.recurrent.find(kInklingConvKey);
            if (bnd_it == arena.recurrent.end() || !bnd_it->second.data
                || bnd_it->second.floats != boundary_floats
                || conv_it == arena.recurrent.end() || !conv_it->second.data) {
                gpu_boundaries_[slot_idx] = {};
                return;
            }
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                const auto mit = arena.mirrors.find(s);
                if (mit == arena.mirrors.end() || !mit->second.data) {
                    gpu_boundaries_[slot_idx] = {};
                    return;
                }
                if (!G::is_swa_phys(G::slot_phys(s))) {
                    if (mit->second.capacity < boundary_tokens
                        || mit->second.valid < boundary_tokens) {
                        gpu_boundaries_[slot_idx] = {};
                        return;
                    }
                }
            }

            cudaStream_t stream = arena.ensure_inkling_stream();
            checked(cudaMemcpyAsync(
                conv_it->second.data,
                bnd_it->second.data,
                conv_floats * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ));
            const auto* swa_src = reinterpret_cast<const unsigned char*>(
                bnd_it->second.data + conv_floats
            );
            const std::size_t row_bytes = G::kv_q8_row_bytes;
            std::size_t swa_idx = 0;
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                auto& m = arena.mirrors.at(s);
                if (G::is_swa_phys(G::slot_phys(s))) {
                    auto* m_keys = reinterpret_cast<unsigned char*>(m.data);
                    auto* m_vals = m_keys + m.capacity * row_bytes;
                    const unsigned char* src_k =
                        swa_src + (swa_idx * 2) * count * row_bytes;
                    const unsigned char* src_v = src_k + count * row_bytes;
                    checked(cudaMemcpyAsync(
                        m_keys + dst_start * row_bytes,
                        src_k,
                        part1 * row_bytes,
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                    checked(cudaMemcpyAsync(
                        m_vals + dst_start * row_bytes,
                        src_v,
                        part1 * row_bytes,
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                    if (part2 > 0) {
                        checked(cudaMemcpyAsync(
                            m_keys,
                            src_k + part1 * row_bytes,
                            part2 * row_bytes,
                            cudaMemcpyDeviceToDevice,
                            stream
                        ));
                        checked(cudaMemcpyAsync(
                            m_vals,
                            src_v + part1 * row_bytes,
                            part2 * row_bytes,
                            cudaMemcpyDeviceToDevice,
                            stream
                        ));
                    }
                    ++swa_idx;
                }
                // Full-attention mirrors stay untouched in place (0 bytes copied!).
                m.valid = boundary_tokens;
            }
            bool mtp_restored = false;
            if (mtp_.ready && mtp_.boundary_valid[slot_idx]
                && mtp_.boundary_tokens[slot_idx] == boundary_tokens
                && mtp_.d_f_rnn_last && mtp_.d_f_rnn_boundary[slot_idx]) {
                const std::size_t m_swa = std::min(desc_.context, M::swa_window);
                const std::size_t m_ring = 2 * m_swa;
                const std::size_t m_win_start =
                    boundary_tokens > m_swa ? boundary_tokens - m_swa : 0;
                const std::size_t m_count = boundary_tokens - m_win_start;
                const std::size_t m_row_bytes = M::n_embd_k_gqa * sizeof(__half);
                const std::size_t m_bnd_floats =
                    (4 * m_count * m_row_bytes + sizeof(float) - 1) / sizeof(float);
                const auto mb_it =
                    arena.recurrent.find(kInklingMtpBoundaryKeyBase + slot_idx);
                const auto m0 = arena.mirrors.find(kInklingMtpKvKeyBase + 0u);
                const auto m1 = arena.mirrors.find(kInklingMtpKvKeyBase + 1u);
                const auto m2 = arena.mirrors.find(kInklingMtpKvKeyBase + 2u);
                if (mb_it != arena.recurrent.end() && mb_it->second.data
                    && mb_it->second.floats == m_bnd_floats && m0 != arena.mirrors.end()
                    && m0->second.data && m1 != arena.mirrors.end() && m1->second.data
                    && m1->second.capacity >= boundary_tokens
                    && m1->second.valid >= boundary_tokens && m2 != arena.mirrors.end()
                    && m2->second.data) {
                    checked(cudaMemcpyAsync(
                        mtp_.d_f_rnn_last,
                        mtp_.d_f_rnn_boundary[slot_idx],
                        M::n_embd * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                    const std::size_t m_dst_start = m_win_start % m_ring;
                    const std::size_t m_p1 = std::min(m_count, m_ring - m_dst_start);
                    const std::size_t m_p2 = m_count - m_p1;
                    const auto* m_src =
                        reinterpret_cast<const unsigned char*>(mb_it->second.data);
                    const std::size_t swa_layers[2] = {0u, 2u};
                    for (std::size_t si = 0; si < 2; ++si) {
                        auto& mm =
                            arena.mirrors.at(kInklingMtpKvKeyBase + swa_layers[si]);
                        auto* mk = reinterpret_cast<unsigned char*>(mm.data);
                        auto* mv = mk + mm.capacity * m_row_bytes;
                        const unsigned char* sk =
                            m_src + (si * 2) * m_count * m_row_bytes;
                        const unsigned char* sv_p = sk + m_count * m_row_bytes;
                        checked(cudaMemcpyAsync(
                            mk + m_dst_start * m_row_bytes,
                            sk,
                            m_p1 * m_row_bytes,
                            cudaMemcpyDeviceToDevice,
                            stream
                        ));
                        checked(cudaMemcpyAsync(
                            mv + m_dst_start * m_row_bytes,
                            sv_p,
                            m_p1 * m_row_bytes,
                            cudaMemcpyDeviceToDevice,
                            stream
                        ));
                        if (m_p2 > 0) {
                            checked(cudaMemcpyAsync(
                                mk,
                                sk + m_p1 * m_row_bytes,
                                m_p2 * m_row_bytes,
                                cudaMemcpyDeviceToDevice,
                                stream
                            ));
                            checked(cudaMemcpyAsync(
                                mv,
                                sv_p + m_p1 * m_row_bytes,
                                m_p2 * m_row_bytes,
                                cudaMemcpyDeviceToDevice,
                                stream
                            ));
                        }
                    }
                    m0->second.valid = boundary_tokens;
                    m1->second.valid = boundary_tokens;
                    m2->second.valid = boundary_tokens;
                    mtp_.valid_tokens = boundary_tokens;
                    mtp_restored = true;
                }
            }
            if (!mtp_restored) {
                mtp_.valid_tokens = ~std::size_t(0);
                mtp_.boundary_valid[slot_idx] = false;
                mtp_.boundary_tokens[slot_idx] = 0;
            }
            checked(cudaStreamSynchronize(stream));
            for (unsigned i = 0; i < G::n_gpu_boundary_slots; ++i) {
                if (i != slot_idx && gpu_boundaries_[i].valid
                    && gpu_boundaries_[i].tokens > boundary_tokens)
                    gpu_boundaries_[i] = {};
                if (i != slot_idx && mtp_.boundary_valid[i]
                    && mtp_.boundary_tokens[i] > boundary_tokens) {
                    mtp_.boundary_valid[i] = false;
                    mtp_.boundary_tokens[i] = 0;
                }
            }
            restored = true;
        });
        return restored;
    }

    void sync_to_host(
        std::span<text::InklingLayerState> slots,
        std::size_t valid_tokens,
        const std::atomic_bool& cancel
    ) override {
        require(slots.size() == G::n_slots, "inkling_gpu_sync_slots");
        run_on_state_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            cudaStream_t stream = arena.ensure_inkling_stream();
            const auto conv_it = arena.recurrent.find(kInklingConvKey);
            if (conv_it == arena.recurrent.end() || !conv_it->second.data)
                return;

            // Double-buffered GPU scratch + pinned staging (2 x 8 MiB) overlaps GPU
            // Q8_0->FP16 unpack, PCIe DMA, and raw host memcpy across all 48 slots.
            constexpr std::size_t staging_bytes = gguf_projection_staging_bytes;
            constexpr std::size_t half_bytes = staging_bytes / 2;
            constexpr std::size_t half_vals = half_bytes / sizeof(std::uint16_t);
            static_assert(half_vals >= G::n_swa_window * G::n_embd_k_gqa);

            auto pinned = ws.host_staging(staging_bytes);
            std::uint16_t* pinned_half[2] = {
                reinterpret_cast<std::uint16_t*>(pinned.data()),
                reinterpret_cast<std::uint16_t*>(pinned.data() + half_bytes)
            };

            // 1. Download all 48 slots' F32 conv state (~3.83 MiB) in one pinned DMA.
            const std::size_t conv_slot_floats = G::n_conv_hist * G::n_conv_channels;
            const std::size_t total_conv_bytes =
                G::n_slots * conv_slot_floats * sizeof(float);
            require(total_conv_bytes <= half_bytes, "inkling_gpu_conv_staging");
            auto* pinned_conv = reinterpret_cast<float*>(pinned.data());
            checked(cudaMemcpyAsync(
                pinned_conv,
                conv_it->second.data,
                total_conv_bytes,
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                std::memcpy(
                    slots[s].conv.data(),
                    pinned_conv + s * conv_slot_floats,
                    conv_slot_floats * sizeof(float)
                );
            }
            if (!valid_tokens)
                return;

            ws.ensure(staging_bytes);
            __half* dev_half[2] = {
                reinterpret_cast<__half*>(arena.data),
                reinterpret_cast<__half*>(
                    reinterpret_cast<unsigned char*>(arena.data) + half_bytes
                )
            };

            struct Events {
                cudaEvent_t ev[2]{};
                ~Events() {
                    for (auto e : ev)
                        if (e)
                            cudaEventDestroy(e);
                }
            } events;
            for (auto& e : events.ev)
                checked(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));

            struct Pending {
                bool active = false;
                std::uint16_t* dst = nullptr;
                std::size_t rows = 0;
                bool is_swa = false;
                std::size_t swa_win = 0;
                std::size_t start_pos = 0;
            };
            Pending pending[2]{};

            auto drain_half = [&](unsigned p) {
                if (!pending[p].active)
                    return;
                checked(cudaEventSynchronize(events.ev[p]));
                const auto& job = pending[p];
                const std::uint16_t* src = pinned_half[p];
                if (job.is_swa) {
                    for (std::size_t i = 0; i < job.rows; ++i) {
                        const std::size_t dst_slot = (job.start_pos + i) % job.swa_win;
                        std::memcpy(
                            job.dst + dst_slot * G::n_embd_k_gqa,
                            src + i * G::n_embd_k_gqa,
                            G::n_embd_k_gqa * sizeof(std::uint16_t)
                        );
                    }
                } else {
                    std::memcpy(
                        job.dst, src, job.rows * G::n_embd_k_gqa * sizeof(std::uint16_t)
                    );
                }
                pending[p].active = false;
            };

            unsigned step = 0;
            auto enqueue_download = [&](const unsigned char* d_src,
                                        std::uint16_t* h_dst,
                                        std::size_t n_rows,
                                        bool is_swa,
                                        std::size_t swa_win,
                                        std::size_t start_pos) {
                constexpr std::size_t max_rows_per_half = half_vals / G::n_embd_k_gqa;
                for (std::size_t off = 0; off < n_rows; off += max_rows_per_half) {
                    stop(cancel, failed);
                    const std::size_t chunk_rows =
                        std::min(max_rows_per_half, n_rows - off);
                    const std::size_t n_vals = chunk_rows * G::n_embd_k_gqa;
                    const unsigned p = step++ & 1u;
                    drain_half(p);
                    inkling_kv_q8_to_fp16_kernel<<<
                        unsigned(chunk_rows),
                        256,
                        0,
                        stream>>>(d_src + off * G::kv_q8_row_bytes, dev_half[p]);
                    checked(cudaGetLastError());
                    checked(cudaMemcpyAsync(
                        pinned_half[p],
                        dev_half[p],
                        n_vals * sizeof(std::uint16_t),
                        cudaMemcpyDeviceToHost,
                        stream
                    ));
                    checked(cudaEventRecord(events.ev[p], stream));
                    pending[p] = {
                        true,
                        is_swa ? h_dst : (h_dst + off * G::n_embd_k_gqa),
                        chunk_rows,
                        is_swa,
                        swa_win,
                        start_pos + off
                    };
                }
            };

            for (std::size_t s = 0; s < G::n_slots; ++s) {
                const auto mit = arena.mirrors.find(s);
                if (mit == arena.mirrors.end() || !mit->second.data)
                    continue;
                const auto& m = mit->second;
                const auto* m_keys = reinterpret_cast<const unsigned char*>(m.data);
                const auto* m_vals = m_keys + m.capacity * G::kv_q8_row_bytes;
                const bool is_swa = G::is_swa_phys(G::slot_phys(s));
                if (is_swa) {
                    const std::size_t swa_win = G::slot_kv_capacity(s, desc_.context);
                    const std::size_t ring_cap = 2 * swa_win;
                    const std::size_t win_start =
                        valid_tokens > swa_win ? valid_tokens - swa_win : 0;
                    const std::size_t count = valid_tokens - win_start;
                    const std::size_t src_start = win_start % ring_cap;
                    const std::size_t part1 = std::min(count, ring_cap - src_start);
                    enqueue_download(
                        m_keys + src_start * G::kv_q8_row_bytes,
                        slots[s].attention.keys.data(),
                        part1,
                        true,
                        swa_win,
                        win_start
                    );
                    enqueue_download(
                        m_vals + src_start * G::kv_q8_row_bytes,
                        slots[s].attention.values.data(),
                        part1,
                        true,
                        swa_win,
                        win_start
                    );
                    if (part1 < count) {
                        const std::size_t part2 = count - part1;
                        enqueue_download(
                            m_keys,
                            slots[s].attention.keys.data(),
                            part2,
                            true,
                            swa_win,
                            win_start + part1
                        );
                        enqueue_download(
                            m_vals,
                            slots[s].attention.values.data(),
                            part2,
                            true,
                            swa_win,
                            win_start + part1
                        );
                    }
                } else {
                    enqueue_download(
                        m_keys,
                        slots[s].attention.keys.data(),
                        valid_tokens,
                        false,
                        0,
                        0
                    );
                    enqueue_download(
                        m_vals,
                        slots[s].attention.values.data(),
                        valid_tokens,
                        false,
                        0,
                        0
                    );
                }
            }
            drain_half(0);
            drain_half(1);
        });
    }

    void sync_from_host(
        std::span<const text::InklingLayerState> slots,
        std::size_t valid_tokens,
        const std::atomic_bool& cancel
    ) override {
        for (auto& b : gpu_boundaries_)
            b = {};
        mtp_.valid_tokens = ~std::size_t(0);
        for (unsigned i = 0; i < G::n_gpu_boundary_slots; ++i) {
            mtp_.boundary_valid[i] = false;
            mtp_.boundary_tokens[i] = 0;
        }
        require(slots.size() == G::n_slots, "inkling_gpu_sync_slots");
        run_on_state_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            arena.sync_inkling_stream();
            if (!ensure_weights_and_params(ws, cancel, failed))
                return;
            auto* conv_rec = ensure_conv_state(arena);
            if (!conv_rec)
                return;

            // Ensure all 48 Q8_0 KV mirrors exist before launching async stream
            // transfers.
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                const bool is_swa = G::is_swa_phys(G::slot_phys(s));
                const std::size_t swa_win = G::slot_kv_capacity(s, desc_.context);
                const std::size_t need_pos =
                    is_swa ? 2 * swa_win : std::max<std::size_t>(valid_tokens, 256);
                const std::size_t old_cap =
                    arena.mirrors.count(s) ? arena.mirrors[s].capacity : 0;
                auto* m = arena.mirror(
                    s,
                    need_pos,
                    G::n_embd_k_gqa,
                    false,
                    is_swa ? 2 * swa_win : desc_.context,
                    G::kv_q8_row_bytes
                );
                if (!m) {
                    // First reclaim optional persistent secondary Decisions KV slot
                    // (#621), then optional GPU boundary snapshots before ever falling
                    // back to slower Strata execution during primary KV mirror growth.
                    if (decision_slot_.allocated) {
                        release_decision_slot(arena);
                        m = arena.mirror(
                            s,
                            need_pos,
                            G::n_embd_k_gqa,
                            false,
                            is_swa ? 2 * swa_win : desc_.context,
                            G::kv_q8_row_bytes
                        );
                    }
                    for (unsigned bi = 0; bi < G::n_gpu_boundary_slots && !m; ++bi) {
                        const std::uint64_t bkey = kInklingBoundaryKeyBase + bi;
                        if (auto it = arena.recurrent.find(bkey);
                            it != arena.recurrent.end()) {
                            arena.sync_inkling_stream();
                            arena.release_recurrent(it->second);
                            arena.recurrent.erase(it);
                            gpu_boundaries_[bi] = {};
                            m = arena.mirror(
                                s,
                                need_pos,
                                G::n_embd_k_gqa,
                                false,
                                is_swa ? 2 * swa_win : desc_.context,
                                G::kv_q8_row_bytes
                            );
                        }
                    }
                    if (!m && mtp_.ready) {
                        release_mtp_resources(arena);
                        m = arena.mirror(
                            s,
                            need_pos,
                            G::n_embd_k_gqa,
                            false,
                            is_swa ? 2 * swa_win : desc_.context,
                            G::kv_q8_row_bytes
                        );
                    }
                }
                if (!m)
                    return;
                if (m->capacity != old_cap)
                    arena.invalidate_inkling_graph();
                m->valid = valid_tokens;
            }
            checked(cuda_trace::synchronize(cudaStreamLegacy));

            constexpr std::size_t staging_bytes = gguf_projection_staging_bytes;
            constexpr std::size_t half_bytes = staging_bytes / 2;
            constexpr std::size_t half_vals = half_bytes / sizeof(std::uint16_t);
            static_assert(half_vals >= G::n_swa_window * G::n_embd_k_gqa);

            auto pinned = ws.host_staging(staging_bytes);
            cudaStream_t stream = arena.ensure_inkling_stream();
            std::uint16_t* pinned_half[2] = {
                reinterpret_cast<std::uint16_t*>(pinned.data()),
                reinterpret_cast<std::uint16_t*>(pinned.data() + half_bytes)
            };

            struct Events {
                cudaEvent_t ev[2]{};
                ~Events() {
                    for (auto e : ev)
                        if (e)
                            cudaEventDestroy(e);
                }
            } events;
            for (auto& e : events.ev)
                checked(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            bool ev_busy[2] = {false, false};

            // 1. Pack all 48 slots' F32 conv state into pinned half 0 and DMA H2D once.
            const std::size_t conv_slot_floats = G::n_conv_hist * G::n_conv_channels;
            const std::size_t total_conv_bytes =
                G::n_slots * conv_slot_floats * sizeof(float);
            require(total_conv_bytes <= half_bytes, "inkling_gpu_conv_staging");
            auto* pinned_conv = reinterpret_cast<float*>(pinned.data());
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                std::memcpy(
                    pinned_conv + s * conv_slot_floats,
                    slots[s].conv.data(),
                    conv_slot_floats * sizeof(float)
                );
            }
            checked(cudaMemcpyAsync(
                conv_rec->data,
                pinned_conv,
                total_conv_bytes,
                cudaMemcpyHostToDevice,
                stream
            ));
            checked(cudaEventRecord(events.ev[0], stream));
            ev_busy[0] = true;

            if (!valid_tokens) {
                checked(cudaStreamSynchronize(stream));
                return;
            }

            ws.ensure(staging_bytes);
            __half* dev_half[2] = {
                reinterpret_cast<__half*>(arena.data),
                reinterpret_cast<__half*>(
                    reinterpret_cast<unsigned char*>(arena.data) + half_bytes
                )
            };

            // 2. Double-buffered direct pinned H2D of raw FP16 KV + GPU FP16->Q8_0
            // quantize across all 48 mirrors (~1 ms total for 4K context).
            unsigned step = 1;  // start on half 1 while half 0 DMAs conv_state!
            constexpr std::size_t max_rows_per_half = half_vals / G::n_embd_k_gqa;
            auto wait_half = [&](unsigned p) {
                if (ev_busy[p]) {
                    checked(cudaEventSynchronize(events.ev[p]));
                    ev_busy[p] = false;
                }
            };
            auto launch_upload =
                [&](unsigned p, unsigned char* d_dst, std::size_t n_rows) {
                    checked(cudaMemcpyAsync(
                        dev_half[p],
                        pinned_half[p],
                        n_rows * G::n_embd_k_gqa * sizeof(std::uint16_t),
                        cudaMemcpyHostToDevice,
                        stream
                    ));
                    inkling_kv_fp16_to_q8_kernel<<<unsigned(n_rows), 256, 0, stream>>>(
                        dev_half[p], d_dst
                    );
                    checked(cudaGetLastError());
                    checked(cudaEventRecord(events.ev[p], stream));
                    ev_busy[p] = true;
                };

            for (std::size_t s = 0; s < G::n_slots; ++s) {
                stop(cancel, failed);
                auto& m = arena.mirrors.at(s);
                auto* m_keys = reinterpret_cast<unsigned char*>(m.data);
                auto* m_vals = m_keys + m.capacity * G::kv_q8_row_bytes;
                const bool is_swa = G::is_swa_phys(G::slot_phys(s));
                if (is_swa) {
                    const std::size_t swa_win = G::slot_kv_capacity(s, desc_.context);
                    const std::size_t ring_cap = 2 * swa_win;
                    const std::size_t win_start =
                        valid_tokens > swa_win ? valid_tokens - swa_win : 0;
                    const std::size_t count = valid_tokens - win_start;
                    const std::size_t dst_start = win_start % ring_cap;
                    const std::size_t part1 = std::min(count, ring_cap - dst_start);
                    const std::size_t part2 = count - part1;

                    auto upload_swa_vec = [&](const std::uint16_t* h_src,
                                              unsigned char* d_ring) {
                        const unsigned p = step++ & 1u;
                        wait_half(p);
                        std::uint16_t* dst_p = pinned_half[p];
                        for (std::size_t i = 0; i < count; ++i) {
                            const std::size_t src_slot = (win_start + i) % swa_win;
                            std::memcpy(
                                dst_p + i * G::n_embd_k_gqa,
                                h_src + src_slot * G::n_embd_k_gqa,
                                G::n_embd_k_gqa * sizeof(std::uint16_t)
                            );
                        }
                        checked(cudaMemcpyAsync(
                            dev_half[p],
                            dst_p,
                            count * G::n_embd_k_gqa * sizeof(std::uint16_t),
                            cudaMemcpyHostToDevice,
                            stream
                        ));
                        inkling_kv_fp16_to_q8_kernel<<<
                            unsigned(part1),
                            256,
                            0,
                            stream>>>(
                            dev_half[p], d_ring + dst_start * G::kv_q8_row_bytes
                        );
                        checked(cudaGetLastError());
                        if (part2 > 0) {
                            inkling_kv_fp16_to_q8_kernel<<<
                                unsigned(part2),
                                256,
                                0,
                                stream>>>(
                                dev_half[p] + part1 * G::n_embd_k_gqa, d_ring
                            );
                            checked(cudaGetLastError());
                        }
                        checked(cudaEventRecord(events.ev[p], stream));
                        ev_busy[p] = true;
                    };
                    upload_swa_vec(slots[s].attention.keys.data(), m_keys);
                    upload_swa_vec(slots[s].attention.values.data(), m_vals);
                } else {
                    auto upload_full_vec = [&](const std::uint16_t* h_src,
                                               unsigned char* d_dst) {
                        for (std::size_t off = 0; off < valid_tokens;
                             off += max_rows_per_half) {
                            stop(cancel, failed);
                            const std::size_t chunk_rows =
                                std::min(max_rows_per_half, valid_tokens - off);
                            const unsigned p = step++ & 1u;
                            wait_half(p);
                            std::memcpy(
                                pinned_half[p],
                                h_src + off * G::n_embd_k_gqa,
                                chunk_rows * G::n_embd_k_gqa * sizeof(std::uint16_t)
                            );
                            launch_upload(
                                p, d_dst + off * G::kv_q8_row_bytes, chunk_rows
                            );
                        }
                    };
                    upload_full_vec(slots[s].attention.keys.data(), m_keys);
                    upload_full_vec(slots[s].attention.values.data(), m_vals);
                }
            }
            checked(cudaStreamSynchronize(stream));
        });
    }

    bool forward(
        std::span<const float> input_embeddings,
        std::size_t rows,
        std::size_t position,
        bool want_logits,
        std::vector<float>& logits_out,
        const std::function<void(const char*, std::size_t)>& progress,
        const std::atomic_bool& cancel,
        unsigned* argmax_out = nullptr,
        const InklingGpuSampleParams* sample_params = nullptr
    ) override {
        if (async_pending_)
            abort_decode_async();
        require(!cancel.load(), "h3_cuda_cancelled");
        require(
            rows > 0 && rows <= 1024 && input_embeddings.size() == rows * G::n_embd
                && position + rows <= desc_.context,
            "inkling_gpu_forward_shape"
        );
        for (float v : input_embeddings)
            require(std::isfinite(v), "h3_cuda_nonfinite_input");

        const bool want_argmax = (argmax_out != nullptr);
        const bool need_head = want_logits || want_argmax;

        if (want_logits)
            logits_out.resize(G::n_vocab_unpadded);
        else
            logits_out.clear();

        StepParams hp{};
        hp.position = unsigned(position);
        if (sample_params && sample_params->stochastic) {
            hp.sample_mode = 1u;
            hp.inv_temp = sample_params->inv_temp;
            hp.rng_seed = sample_params->rng_seed;
        } else {
            hp.sample_mode = 0u;
            hp.inv_temp = 1.0f;
            hp.rng_seed = 0ULL;
        }

        bool completed = false;
        ArgmaxResult host_argmax{0u, 0u};
        run_on_state_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            bool legacy_dirty = false;
            if (!ensure_weights_and_params(ws, cancel, failed, &legacy_dirty))
                return;
            const bool had_conv = arena.recurrent.count(kInklingConvKey) != 0;
            const bool had_step = arena.recurrent.count(kInklingStepKey) != 0;
            auto* conv_rec = ensure_conv_state(arena);
            auto* step_rec = ensure_step_params(arena);
            if (!conv_rec || !step_rec)
                return;
            if (!had_conv || !had_step)
                legacy_dirty = true;

            // Ensure all 48 Q8_0 KV mirrors have capacity for position + rows.
            std::size_t full_cap = 0;
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                const bool is_swa = G::is_swa_phys(G::slot_phys(s));
                const std::size_t swa_win = G::slot_kv_capacity(s, desc_.context);
                const std::size_t need_pos =
                    is_swa ? 2 * swa_win : std::min(desc_.context, position + rows);
                const std::size_t old_cap =
                    arena.mirrors.count(s) ? arena.mirrors[s].capacity : 0;
                if (old_cap < need_pos)
                    arena.sync_inkling_stream();
                auto* m = arena.mirror(
                    s,
                    need_pos,
                    G::n_embd_k_gqa,
                    false,
                    is_swa ? 2 * swa_win : desc_.context,
                    G::kv_q8_row_bytes
                );
                if (!m) {
                    // First reclaim optional persistent secondary Decisions KV slot
                    // (#621), then optional GPU boundary snapshots before ever falling
                    // back to slower Strata execution during primary KV mirror growth.
                    if (decision_slot_.allocated) {
                        release_decision_slot(arena);
                        m = arena.mirror(
                            s,
                            need_pos,
                            G::n_embd_k_gqa,
                            false,
                            is_swa ? 2 * swa_win : desc_.context,
                            G::kv_q8_row_bytes
                        );
                    }
                    for (unsigned bi = 0; bi < G::n_gpu_boundary_slots && !m; ++bi) {
                        const std::uint64_t bkey = kInklingBoundaryKeyBase + bi;
                        if (auto it = arena.recurrent.find(bkey);
                            it != arena.recurrent.end()) {
                            arena.sync_inkling_stream();
                            arena.release_recurrent(it->second);
                            arena.recurrent.erase(it);
                            gpu_boundaries_[bi] = {};
                            m = arena.mirror(
                                s,
                                need_pos,
                                G::n_embd_k_gqa,
                                false,
                                is_swa ? 2 * swa_win : desc_.context,
                                G::kv_q8_row_bytes
                            );
                        }
                    }
                    if (!m && mtp_.ready) {
                        release_mtp_resources(arena);
                        m = arena.mirror(
                            s,
                            need_pos,
                            G::n_embd_k_gqa,
                            false,
                            is_swa ? 2 * swa_win : desc_.context,
                            G::kv_q8_row_bytes
                        );
                    }
                }
                if (!m)
                    return;
                if (m->capacity != old_cap) {
                    arena.invalidate_inkling_graph();
                    legacy_dirty = true;
                }
                if (!is_swa)
                    full_cap = std::max(full_cap, m->capacity);
            }

            bool capture_mtp = mtp_.ready && !hybrid_mode_
                               && (position == 0 || mtp_.valid_tokens == position);
            if (capture_mtp) {
                if (position == 0) {
                    mtp_.valid_tokens = 0;
                    for (std::size_t il = 0; il < M::n_layers; ++il) {
                        if (auto it = arena.mirrors.find(kInklingMtpKvKeyBase + il);
                            it != arena.mirrors.end())
                            it->second.valid = 0;
                    }
                }
                if (!ensure_mtp_kv_mirrors(arena, position + rows, &legacy_dirty))
                    capture_mtp = false;
            } else if (mtp_.ready) {
                mtp_.valid_tokens = ~std::size_t(0);
            }

            // Choose the largest sub-chunk size (up to `rows`) whose scratch fits
            // inside `arena.scratch_limit` (1024 in full-resident quantized mode;
            // automatically splits to 512 in hybrid or F32-down modes).
            std::size_t sub_step = rows;
            auto plan_with_mtp = [&](std::size_t s, bool want_mtp) {
                auto d =
                    ScratchViews::plan(s, arena, false, hybrid_mode_, alias_moe_act_);
                std::size_t tap_off = (d.total_bytes + 255u) & ~std::size_t(255u);
                std::size_t total = want_mtp
                                        ? (tap_off + 4u * s * M::n_embd * sizeof(float))
                                        : d.total_bytes;
                return std::pair{d, total};
            };
            auto [dry, total_need] = plan_with_mtp(sub_step, capture_mtp);
            while (sub_step > 1 && total_need > arena.scratch_limit) {
                sub_step = (sub_step + 1) / 2;
                std::tie(dry, total_need) = plan_with_mtp(sub_step, capture_mtp);
            }
            if (total_need > arena.scratch_limit && capture_mtp) {
                capture_mtp = false;
                mtp_.valid_tokens = ~std::size_t(0);
                std::tie(dry, total_need) = plan_with_mtp(sub_step, false);
            }
            if (total_need > arena.scratch_limit)
                return;
            ws.ensure(total_need);
            const auto sv =
                ScratchViews::plan(sub_step, arena, true, hybrid_mode_, alias_moe_act_);
            float* mtp_taps[4]{};
            if (capture_mtp) {
                const std::size_t tap_off =
                    (sv.total_bytes + 255u) & ~std::size_t(255u);
                const std::size_t tap_stride = sub_step * M::n_embd;
                auto* tap_base = arena.at<float>(tap_off);
                for (unsigned ti = 0u; ti < 4u; ++ti)
                    mtp_taps[ti] = tap_base + ti * tap_stride;
            }

            cudaStream_t stream = arena.ensure_inkling_stream();
            // Only synchronize legacy stream when weights/mirrors/state actually
            // touched it; steady-state decode stays purely on `inkling_stream`.
            if (legacy_dirty)
                checked(cuda_trace::synchronize(cudaStreamLegacy));

            // Writing KV positions >= `position` invalidates any saved GPU boundary
            // whose full-attention KV suffix extends past `position`.
            for (unsigned bi = 0; bi < G::n_gpu_boundary_slots; ++bi) {
                if (gpu_boundaries_[bi].valid && gpu_boundaries_[bi].tokens > position)
                    gpu_boundaries_[bi] = {};
                if (mtp_.boundary_valid[bi] && mtp_.boundary_tokens[bi] > position) {
                    mtp_.boundary_valid[bi] = false;
                    mtp_.boundary_tokens[bi] = 0;
                }
            }

            if (rows == 1 && need_head && !capture_mtp) {
                // Stage 3: CUDA Graph capture & replay for single-token decode!
                // Full-GPU mode captures all 48 slots + output head in one graph.
                // Hybrid mode captures every pure-GPU segment (including the full
                // 36-slot looped core, every attention/conv/router block, and the
                // output head) as piecewise graphs split around offloaded MoE layers.
                const unsigned full_segs = kDecodeFullSplits;
                const std::size_t partial_need = std::size_t(G::n_heads) * full_segs
                                                 * (G::head_dim + 2) * sizeof(float);
                require(partial_need <= kAttnPartialBytes, "inkling_gpu_partial_limit");

                const bool fuse_argmax_only = want_argmax && !want_logits;
                const CudaDeviceOperations::InklingGraphKey key{
                    arena.data,
                    arena.inkling_kv_gen,
                    full_cap,
                    want_argmax,
                    fuse_argmax_only,
                    hybrid_mode_
                };
                const bool have_graph = hybrid_mode_
                                            ? !arena.inkling_hybrid_steps.empty()
                                            : (arena.inkling_graph != nullptr);
                if (!have_graph || arena.inkling_graph_key != key) {
                    arena.invalidate_inkling_graph();
                    checked(
                        cudaMemsetAsync(sv.router_done, 0, sizeof(unsigned), stream)
                    );
                    if (!hybrid_mode_) {
                        cudaGraph_t graph = nullptr;
                        checked(cudaStreamBeginCapture(
                            stream, cudaStreamCaptureModeThreadLocal
                        ));
                        try {
                            run_graph_body_decode(
                                arena,
                                sv,
                                conv_rec->data,
                                reinterpret_cast<const StepParams*>(step_rec->data),
                                full_segs,
                                want_argmax,
                                fuse_argmax_only,
                                stream
                            );
                            checked(cudaStreamEndCapture(stream, &graph));
                            checked(cudaGraphInstantiate(
                                &arena.inkling_graph, graph, nullptr, nullptr, 0
                            ));
                            cudaGraphDestroy(graph);
                            arena.inkling_graph_key = key;
                        } catch (...) {
                            cudaGraph_t discard = nullptr;
                            cudaStreamEndCapture(stream, &discard);
                            if (discard)
                                cudaGraphDestroy(discard);
                            if (graph)
                                cudaGraphDestroy(graph);
                            arena.invalidate_inkling_graph();
                            throw;
                        }
                    } else {
                        capture_hybrid_decode_graphs(
                            arena,
                            sv,
                            conv_rec->data,
                            reinterpret_cast<const StepParams*>(step_rec->data),
                            full_segs,
                            want_argmax,
                            fuse_argmax_only,
                            stream
                        );
                        arena.inkling_graph_key = key;
                    }
                }
                stop(cancel, failed);
                // Stage small decode H2D/D2H transfers through persistent pinned
                // staging so CUDA never blocks on pageable host buffers.
                auto pinned = ws.host_staging(gguf_projection_staging_bytes);
                auto* pinned_emb = reinterpret_cast<float*>(pinned.data());
                auto* pinned_sp = reinterpret_cast<StepParams*>(pinned.data() + 16384);
                auto* pinned_arg =
                    reinterpret_cast<ArgmaxResult*>(pinned.data() + 16640);
                std::memcpy(
                    pinned_emb, input_embeddings.data(), G::n_embd * sizeof(float)
                );
                *pinned_sp = hp;
                checked(cudaMemcpyAsync(
                    sv.residual[0],
                    pinned_emb,
                    G::n_embd * sizeof(float),
                    cudaMemcpyHostToDevice,
                    stream
                ));
                checked(cudaMemcpyAsync(
                    step_rec->data,
                    pinned_sp,
                    sizeof(hp),
                    cudaMemcpyHostToDevice,
                    stream
                ));
                if (!hybrid_mode_) {
                    checked(cudaGraphLaunch(arena.inkling_graph, stream));
                } else {
                    for (const auto& step : arena.inkling_hybrid_steps) {
                        stop(cancel, failed);
                        checked(cudaGraphLaunch(step.graph, stream));
                        if (step.has_moe) {
                            run_hybrid_layer_moe(
                                ws,
                                arena,
                                sv,
                                gpu_layers_[step.moe_ip],
                                step.moe_ip,
                                sv.inputs[0],
                                sv.inputs[1],
                                1u,
                                cancel,
                                failed,
                                stream
                            );
                        }
                    }
                }
                if (want_argmax) {
                    checked(cudaMemcpyAsync(
                        pinned_arg,
                        sv.argmax_out,
                        sizeof(host_argmax),
                        cudaMemcpyDeviceToHost,
                        stream
                    ));
                }
                float* pinned_logits = nullptr;
                if (want_logits) {
                    pinned_logits = reinterpret_cast<float*>(pinned.data() + 32768);
                    checked(cudaMemcpyAsync(
                        pinned_logits,
                        sv.logits,
                        G::n_vocab_unpadded * sizeof(float),
                        cudaMemcpyDeviceToHost,
                        stream
                    ));
                }
                checked(cudaStreamSynchronize(stream));
                if (want_argmax)
                    host_argmax = *pinned_arg;
                if (want_logits && pinned_logits) {
                    std::memcpy(
                        logits_out.data(),
                        pinned_logits,
                        G::n_vocab_unpadded * sizeof(float)
                    );
                }
                for (std::size_t s = 0; s < G::n_slots; ++s)
                    arena.mirrors[s].valid = position + 1;
                if (progress) {
                    for (std::size_t v = 1; v <= G::n_slots; ++v)
                        progress("layer", v);
                }
                completed = true;
                return;
            }

            // Multi-row prefill, hybrid single-GPU decode, or 1-row without head:
            // eager GPU-resident path using FP16 Tensor Core GEMM (m >= 16) + dp4a (m <
            // 16).
            struct BlasScope {
                cublasHandle_t h = nullptr;
                cublasMath_t prev_mode = CUBLAS_PEDANTIC_MATH;
                BlasScope(
                    cublasHandle_t handle, cudaStream_t s, void* ws_ptr, bool active
                ) {
                    if (!active)
                        return;
                    h = handle;
                    checked(cublasGetMathMode(h, &prev_mode));
                    checked(cublasSetStream(h, s));
                    checked(cublasSetWorkspace(h, ws_ptr, kBlasWorkspaceBytes));
                    checked(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
                }
                ~BlasScope() {
                    if (h) {
                        cublasSetMathMode(h, prev_mode);
                        cublasSetStream(h, cudaStreamLegacy);
                    }
                }
            } blas_scope(arena.blas, stream, sv.blas_ws, rows >= 16);

            auto pinned = ws.host_staging(gguf_projection_staging_bytes);
            if (want_argmax) {
                auto* pinned_sp = reinterpret_cast<StepParams*>(pinned.data() + 16384);
                *pinned_sp = hp;
                checked(cudaMemcpyAsync(
                    step_rec->data,
                    pinned_sp,
                    sizeof(hp),
                    cudaMemcpyHostToDevice,
                    stream
                ));
            }
            for (std::size_t off = 0; off < rows; off += sub_step) {
                const std::size_t sub = std::min(sub_step, rows - off);
                const bool sub_head = need_head && (off + sub == rows);
                const std::size_t emb_bytes = sub * G::n_embd * sizeof(float);
                const float* src_emb = input_embeddings.data() + off * G::n_embd;
                if (emb_bytes <= 16384) {
                    std::memcpy(pinned.data(), src_emb, emb_bytes);
                    checked(cudaMemcpyAsync(
                        sv.residual[0],
                        pinned.data(),
                        emb_bytes,
                        cudaMemcpyHostToDevice,
                        stream
                    ));
                } else {
                    checked(cudaMemcpyAsync(
                        sv.residual[0],
                        src_emb,
                        emb_bytes,
                        cudaMemcpyHostToDevice,
                        stream
                    ));
                }

                run_eager_forward(
                    ws,
                    arena,
                    sv,
                    conv_rec->data,
                    reinterpret_cast<const StepParams*>(step_rec->data),
                    sub,
                    position + off,
                    sub_head,
                    want_argmax && sub_head,
                    progress,
                    cancel,
                    failed,
                    stream,
                    nullptr,
                    0u,
                    nullptr,
                    0,
                    false,
                    capture_mtp ? mtp_taps : nullptr,
                    nullptr
                );
                if (capture_mtp) {
                    inject_mtp_context(
                        arena,
                        stream,
                        sv,
                        mtp_taps,
                        sub,
                        position + off,
                        off + sub == rows
                    );
                }
            }

            auto* pinned_arg = reinterpret_cast<ArgmaxResult*>(pinned.data() + 16640);
            if (want_argmax) {
                checked(cudaMemcpyAsync(
                    pinned_arg,
                    sv.argmax_out,
                    sizeof(host_argmax),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
            }
            float* pinned_logits = nullptr;
            if (want_logits) {
                pinned_logits = reinterpret_cast<float*>(pinned.data() + 32768);
                checked(cudaMemcpyAsync(
                    pinned_logits,
                    sv.logits,
                    G::n_vocab_unpadded * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
            }
            checked(cudaStreamSynchronize(stream));
            if (want_argmax)
                host_argmax = *pinned_arg;
            if (want_logits && pinned_logits) {
                std::memcpy(
                    logits_out.data(),
                    pinned_logits,
                    G::n_vocab_unpadded * sizeof(float)
                );
            }
            for (std::size_t s = 0; s < G::n_slots; ++s)
                arena.mirrors[s].valid = position + rows;
            completed = true;
        });

        if (completed) {
            if (want_argmax) {
                require(!host_argmax.nonfinite, "h3_cuda_nonfinite_output");
                *argmax_out = host_argmax.token;
            }
            if (want_logits && !want_argmax) {
                for (float v : logits_out)
                    require(std::isfinite(v), "h3_cuda_nonfinite_output");
            }
        }
        return completed;
    }

    bool begin_decode_async(
        std::span<const float> input_embedding,
        std::size_t position,
        const std::atomic_bool& cancel,
        const InklingGpuSampleParams* sample_params = nullptr
    ) override {
        if (async_pending_)
            abort_decode_async();
        if (hybrid_mode_ || cancel.load() || input_embedding.size() != G::n_embd
            || position + 1 > desc_.context)
            return false;
        if (mtp_.ready && (position == 0 || mtp_.valid_tokens == position))
            return false;
        for (float v : input_embedding)
            if (!std::isfinite(v))
                return false;

        StepParams hp{};
        hp.position = unsigned(position);
        if (sample_params && sample_params->stochastic) {
            hp.sample_mode = 1u;
            hp.inv_temp = sample_params->inv_temp;
            hp.rng_seed = sample_params->rng_seed;
        } else {
            hp.sample_mode = 0u;
            hp.inv_temp = 1.0f;
            hp.rng_seed = 0ULL;
        }

        bool launched = false;
        run_on_state_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
            if (cancel.load() || failed.load())
                return;
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            if (!d_out_norm_ || !arena.inkling_graph)
                return;
            auto step_it = arena.recurrent.find(kInklingStepKey);
            if (step_it == arena.recurrent.end()
                || arena.recurrent.find(kInklingConvKey) == arena.recurrent.end())
                return;

            std::size_t full_cap = 0;
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                auto mit = arena.mirrors.find(s);
                if (mit == arena.mirrors.end())
                    return;
                const bool is_swa = G::is_swa_phys(G::slot_phys(s));
                const std::size_t swa_win = G::slot_kv_capacity(s, desc_.context);
                const std::size_t need_pos =
                    is_swa ? 2 * swa_win : std::min(desc_.context, position + 1);
                if (mit->second.capacity < need_pos)
                    return;
                if (!is_swa)
                    full_cap = std::max(full_cap, mit->second.capacity);
            }

            const CudaDeviceOperations::InklingGraphKey key{
                arena.data, arena.inkling_kv_gen, full_cap, true, true, false
            };
            if (arena.inkling_graph_key != key)
                return;

            const auto dry =
                ScratchViews::plan(1u, arena, false, false, alias_moe_act_);
            if (dry.total_bytes > arena.scratch_limit)
                return;
            ws.ensure(dry.total_bytes);
            if (arena.data != key.scratch)
                return;
            const auto sv = ScratchViews::plan(1u, arena, true, false, alias_moe_act_);
            cudaStream_t stream = arena.ensure_inkling_stream();

            for (auto& b : gpu_boundaries_) {
                if (b.valid && b.tokens > position)
                    b = {};
            }

            auto pinned = ws.host_staging(gguf_projection_staging_bytes);
            auto* pinned_emb = reinterpret_cast<float*>(pinned.data());
            auto* pinned_sp = reinterpret_cast<StepParams*>(pinned.data() + 16384);
            auto* pinned_arg = reinterpret_cast<ArgmaxResult*>(pinned.data() + 16640);
            std::memcpy(pinned_emb, input_embedding.data(), G::n_embd * sizeof(float));
            *pinned_sp = hp;
            checked(cudaMemcpyAsync(
                sv.residual[0],
                pinned_emb,
                G::n_embd * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ));
            checked(cudaMemcpyAsync(
                step_it->second.data,
                pinned_sp,
                sizeof(hp),
                cudaMemcpyHostToDevice,
                stream
            ));
            checked(cudaGraphLaunch(arena.inkling_graph, stream));
            checked(cudaMemcpyAsync(
                pinned_arg,
                sv.argmax_out,
                sizeof(ArgmaxResult),
                cudaMemcpyDeviceToHost,
                stream
            ));
            async_pending_ = true;
            async_position_ = position;
            async_pinned_arg_ = pinned_arg;
            launched = true;
        });
        return launched;
    }

    unsigned finish_decode_async(
        const std::function<void(const char*, std::size_t)>& progress
    ) override {
        require(async_pending_, "inkling_gpu_no_async_decode");
        ArgmaxResult host_argmax{0u, 0u};
        const std::size_t pos = async_position_;
        const ArgmaxResult* pinned_arg = async_pinned_arg_;
        async_pending_ = false;
        async_pinned_arg_ = nullptr;
        std::atomic_bool no_cancel{false};
        run_on_state_(no_cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            arena.sync_inkling_stream();
            host_argmax = *pinned_arg;
            for (std::size_t s = 0; s < G::n_slots; ++s)
                arena.mirrors[s].valid = pos + 1;
        });
        require(
            !host_argmax.nonfinite && host_argmax.token < G::n_vocab_unpadded,
            "h3_cuda_nonfinite_output"
        );
        if (progress) {
            for (std::size_t v = 1; v <= G::n_slots; ++v)
                progress("layer", v);
        }
        return host_argmax.token;
    }

    void abort_decode_async() noexcept override {
        if (!async_pending_)
            return;
        async_pending_ = false;
        async_pinned_arg_ = nullptr;
        try {
            std::atomic_bool no_cancel{false};
            run_on_state_(no_cancel, [&](DeviceWorkspace& ws, const std::atomic_bool&) {
                auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
                arena.sync_inkling_stream();
            });
        } catch (...) {
        }
    }

    bool is_hybrid() const noexcept override {
        return hybrid_mode_;
    }

    bool verify_greedy(
        std::span<const float> input_embeddings,
        std::size_t position,
        std::span<const unsigned> tokens,
        kadan::InklingGpuVerifyResult& out,
        const std::atomic_bool& cancel
    ) override {
        if (async_pending_)
            abort_decode_async();
        const std::size_t rows = tokens.size();
        if (hybrid_mode_ || rows < 2 || rows > 8
            || input_embeddings.size() != rows * G::n_embd
            || position + rows > desc_.context)
            return false;
        require(!cancel.load(), "h3_cuda_cancelled");
        for (float v : input_embeddings)
            require(std::isfinite(v), "h3_cuda_nonfinite_input");

        bool completed = false;
        std::array<ArgmaxResult, 8> host_results{};
        std::size_t accepted_drafts = 0;

        run_on_state_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            bool legacy_dirty = false;
            if (!ensure_weights_and_params(ws, cancel, failed, &legacy_dirty))
                return;
            const bool had_conv = arena.recurrent.count(kInklingConvKey) != 0;
            const bool had_step = arena.recurrent.count(kInklingStepKey) != 0;
            auto* conv_rec = ensure_conv_state(arena);
            auto* step_rec = ensure_step_params(arena);
            if (!conv_rec || !step_rec)
                return;
            if (!had_conv || !had_step)
                legacy_dirty = true;

            for (std::size_t s = 0; s < G::n_slots; ++s) {
                const bool is_swa = G::is_swa_phys(G::slot_phys(s));
                const std::size_t swa_win = G::slot_kv_capacity(s, desc_.context);
                const std::size_t need_pos =
                    is_swa ? 2 * swa_win : std::min(desc_.context, position + rows);
                const std::size_t old_cap =
                    arena.mirrors.count(s) ? arena.mirrors[s].capacity : 0;
                if (old_cap < need_pos)
                    arena.sync_inkling_stream();
                auto* m = arena.mirror(
                    s,
                    need_pos,
                    G::n_embd_k_gqa,
                    false,
                    is_swa ? 2 * swa_win : desc_.context,
                    G::kv_q8_row_bytes
                );
                if (!m)
                    return;
                if (m->capacity != old_cap) {
                    arena.invalidate_inkling_graph();
                    legacy_dirty = true;
                }
            }

            const auto dry =
                ScratchViews::plan(rows, arena, false, false, alias_moe_act_);
            const std::size_t conv_floats =
                G::n_slots * G::n_conv_hist * G::n_conv_channels;
            const std::size_t snap_offset =
                (dry.total_bytes + 255u) & ~std::size_t(255u);
            const std::size_t snap_bytes = rows * conv_floats * sizeof(float);
            const std::size_t total_need = snap_offset + snap_bytes;
            if (total_need > arena.scratch_limit)
                return;
            ws.ensure(total_need);
            const auto sv =
                ScratchViews::plan(rows, arena, true, false, alias_moe_act_);
            auto* conv_snaps = arena.at<float>(snap_offset);

            cudaStream_t stream = arena.ensure_inkling_stream();
            if (legacy_dirty)
                checked(cuda_trace::synchronize(cudaStreamLegacy));

            for (auto& b : gpu_boundaries_) {
                if (b.valid && b.tokens > position)
                    b = {};
            }

            auto pinned = ws.host_staging(gguf_projection_staging_bytes);
            const std::size_t emb_bytes = rows * G::n_embd * sizeof(float);
            if (emb_bytes <= 16384 * 6) {
                std::memcpy(pinned.data(), input_embeddings.data(), emb_bytes);
                checked(cudaMemcpyAsync(
                    sv.residual[0],
                    pinned.data(),
                    emb_bytes,
                    cudaMemcpyHostToDevice,
                    stream
                ));
            } else {
                checked(cudaMemcpyAsync(
                    sv.residual[0],
                    input_embeddings.data(),
                    emb_bytes,
                    cudaMemcpyHostToDevice,
                    stream
                ));
            }

            run_eager_forward(
                ws,
                arena,
                sv,
                conv_rec->data,
                nullptr,
                rows,
                position,
                true,
                true,
                {},
                cancel,
                failed,
                stream,
                nullptr,
                0u,
                conv_snaps,
                conv_floats,
                true
            );

            // Multi-row argmax results live at the tail of sv.logits staging.
            const auto* d_multi_out = reinterpret_cast<const ArgmaxResult*>(
                reinterpret_cast<const std::byte*>(sv.logits) + 24576u
            );
            auto* pinned_res = reinterpret_cast<ArgmaxResult*>(pinned.data() + 131072);
            checked(cudaMemcpyAsync(
                pinned_res,
                d_multi_out,
                rows * sizeof(ArgmaxResult),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            for (std::size_t r = 0; r < rows; ++r)
                host_results[r] = pinned_res[r];

            // Determine exact greedy acceptance prefix.
            accepted_drafts = 0;
            for (std::size_t r = 0; r + 1 < rows; ++r) {
                require(
                    !host_results[r].nonfinite
                        && host_results[r].token < G::n_vocab_unpadded,
                    "h3_cuda_nonfinite_output"
                );
                if (host_results[r].token == tokens[r + 1]) {
                    ++accepted_drafts;
                } else {
                    break;
                }
            }
            require(
                !host_results[accepted_drafts].nonfinite
                    && host_results[accepted_drafts].token < G::n_vocab_unpadded,
                "h3_cuda_nonfinite_output"
            );

            // On partial rejection, restore exact short-conv state after row
            // `accepted_drafts` in ONE 3.66 MiB D2D copy (~4 us).
            if (accepted_drafts + 1 < rows) {
                checked(cudaMemcpyAsync(
                    conv_rec->data,
                    conv_snaps + accepted_drafts * conv_floats,
                    conv_floats * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream
                ));
                checked(cudaStreamSynchronize(stream));
            }
            for (std::size_t s = 0; s < G::n_slots; ++s)
                arena.mirrors[s].valid = position + accepted_drafts + 1;
            if (mtp_.ready)
                mtp_.valid_tokens = ~std::size_t(0);
            completed = true;
        });

        if (!completed)
            return false;
        out.accepted_drafts = accepted_drafts;
        out.next_token = host_results[accepted_drafts].token;
        return true;
    }

    bool supports_mtp() const noexcept override {
        return !hybrid_mode_ && mtp_.ready;
    }

    std::size_t max_mtp_draft_tokens() const noexcept override {
        return supports_mtp() ? mtp_.max_draft_tokens : 0u;
    }

    kadan::InklingMtpStats mtp_stats() const noexcept override {
        return mtp_.stats;
    }

    bool step_mtp(
        unsigned input_token,
        std::span<const float> input_embedding,
        std::size_t position,
        std::size_t n_max,
        float temperature,
        std::uint64_t rng_seed,
        float top_p,
        std::size_t top_k,
        const kadan::InklingMtpEmbedFn& embed_tokens,
        const kadan::InklingMtpHostVerifyFn* host_verify,
        kadan::InklingMtpStepResult& out,
        const std::atomic_bool& cancel
    ) override {
        if (async_pending_)
            abort_decode_async();
        if (hybrid_mode_ || !mtp_.ready || !embed_tokens || position == 0
            || mtp_.valid_tokens != position)
            return false;
        if (input_embedding.size() != G::n_embd || input_token >= G::n_vocab_unpadded)
            return false;
        std::size_t n_draft =
            std::min({n_max, mtp_.max_draft_tokens, M::max_draft_tokens});
        if (position + 1u >= desc_.context)
            return false;
        n_draft = std::min(n_draft, desc_.context - position - 1u);
        if (n_draft == 0u)
            return false;

        const bool greedy_gpu = (!host_verify && temperature <= 0.0f);
        const bool stochastic_gpu = (!host_verify && temperature > 0.0f);
        if (stochastic_gpu && (top_k > 0 || top_p < 1.0f))
            return false;
        const bool draft_stochastic = (temperature > 0.0f);
        const std::size_t B = 1u + n_draft;

        require(!cancel.load(), "h3_cuda_cancelled");
        for (float v : input_embedding)
            require(std::isfinite(v), "h3_cuda_nonfinite_input");

        MtpDrawUniforms uniforms{};
        if (draft_stochastic || stochastic_gpu) {
            std::uint64_t rng = rng_seed ? rng_seed : 0x9e3779b97f4a7c15ULL;
            auto draw_u = [&]() -> float {
                const float u = static_cast<float>(text::next_unit_double(rng));
                return std::min(u, std::nextafter(1.0f, 0.0f));
            };
            for (std::size_t d = 0; d < n_draft; ++d)
                uniforms.draft_u[d] = draw_u();
            for (std::size_t d = 0; d < n_draft; ++d)
                uniforms.accept_u[d] = draw_u();
            uniforms.bonus_u = draw_u();
        }

        bool completed = false;
        std::array<unsigned, M::max_draft_tokens> host_draft_tokens{};
        std::size_t accepted = 0;
        unsigned next_token = 0;

        run_on_state_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            bool legacy_dirty = false;
            if (!ensure_weights_and_params(ws, cancel, failed, &legacy_dirty))
                return;
            if (hybrid_mode_ || !mtp_.ready || mtp_.valid_tokens != position)
                return;

            const bool had_conv = arena.recurrent.count(kInklingConvKey) != 0;
            const bool had_step = arena.recurrent.count(kInklingStepKey) != 0;
            auto* conv_rec = ensure_conv_state(arena);
            auto* step_rec = ensure_step_params(arena);
            if (!conv_rec || !step_rec)
                return;
            if (!had_conv || !had_step)
                legacy_dirty = true;

            std::size_t full_cap = 0;
            for (std::size_t s = 0; s < G::n_slots; ++s) {
                const bool is_swa = G::is_swa_phys(G::slot_phys(s));
                const std::size_t swa_win = G::slot_kv_capacity(s, desc_.context);
                const std::size_t need_pos =
                    is_swa ? 2 * swa_win : std::min(desc_.context, position + B);
                const std::size_t old_cap =
                    arena.mirrors.count(s) ? arena.mirrors[s].capacity : 0;
                if (old_cap < need_pos)
                    arena.sync_inkling_stream();
                auto* m = arena.mirror(
                    s,
                    need_pos,
                    G::n_embd_k_gqa,
                    false,
                    is_swa ? 2 * swa_win : desc_.context,
                    G::kv_q8_row_bytes
                );
                if (!m)
                    return;
                if (m->capacity != old_cap) {
                    arena.invalidate_inkling_graph();
                    legacy_dirty = true;
                }
                if (!is_swa)
                    full_cap = std::max(full_cap, m->capacity);
            }
            if (!ensure_mtp_kv_mirrors(arena, position + B, &legacy_dirty))
                return;

            // Plan non-overlapping scratch layout for draft + target verify + rollback.
            const auto dry = ScratchViews::plan(B, arena, false, false, alias_moe_act_);
            const std::size_t conv_floats =
                G::n_slots * G::n_conv_hist * G::n_conv_channels;
            constexpr unsigned kMtpMaxAttnSplits = 16u;
            Layout ml;
            ml.bytes = (dry.total_bytes + 255u) & ~std::size_t(255u);
            const auto off_conv_snaps = ml.add(B * conv_floats * sizeof(float));
            const auto off_taps = ml.add(4u * B * M::n_embd * sizeof(float));
            const auto off_dx = ml.add(B * M::n_embd * sizeof(float));
            const auto off_dh = ml.add(B * M::n_embd * sizeof(float));
            const auto off_dq = ml.add(B * M::n_embd_q * sizeof(float));
            const auto off_dk = ml.add(B * M::n_embd_k_gqa * sizeof(float));
            const auto off_dv = ml.add(B * M::n_embd_k_gqa * sizeof(float));
            const auto off_daout = ml.add(B * M::n_embd_q * sizeof(float));
            const auto off_dpart = ml.add(
                B * M::n_heads * kMtpMaxAttnSplits * (M::head_dim + 4u) * sizeof(float)
            );
            const auto off_dgate = ml.add(B * M::n_ff * sizeof(float));
            const auto off_dup = ml.add(B * M::n_ff * sizeof(float));
            const auto off_dact =
                mtp_.quantize_q8 ? 0u : ml.add(B * M::n_ff * sizeof(float));
            const auto off_dact_q8 =
                mtp_.quantize_q8 ? ml.add(B * (M::n_ff / 32u) * sizeof(Q8Block)) : 0u;
            const auto off_base_logits =
                ml.add(n_draft * M::n_vocab_unpadded * sizeof(float));
            const auto off_draft_probs =
                draft_stochastic ? ml.add(n_draft * M::n_vocab_unpadded * sizeof(float))
                                 : 0u;
            const auto off_target_logits =
                !greedy_gpu ? ml.add(B * M::n_vocab_unpadded * sizeof(float)) : 0u;
            const auto off_tmp_logits =
                draft_stochastic ? ml.add(M::n_vocab_unpadded * sizeof(float)) : 0u;
            const auto off_rnn_state = ml.add(M::markov_rank * sizeof(float));
            const auto off_joint_in = ml.add(M::rnn_in_dim * sizeof(float));
            const auto off_joint_out = ml.add(M::rnn_out_dim * sizeof(float));
            const auto off_markov_f32 = ml.add(M::markov_rank * sizeof(float));
            const auto off_markov_q8 = ml.add((M::markov_rank / 32u) * sizeof(Q8Block));
            const auto off_prev_tok = ml.add(sizeof(unsigned));
            const auto off_draft_toks = ml.add(M::max_draft_tokens * sizeof(unsigned));
            const auto off_draft_qp = ml.add(M::max_draft_tokens * sizeof(float));
            const auto off_nonfinite = ml.add(sizeof(unsigned));
            const auto off_sctrl = ml.add(sizeof(MtpSampleControl));
            const auto off_cta_sums = ml.add(B * 256u * sizeof(float));
            const auto off_p_val = ml.add(B * 256u * sizeof(float));
            const auto off_p_idx = ml.add(256u * sizeof(unsigned));
            const auto off_p_bad = ml.add(B * 256u * sizeof(unsigned));
            const auto off_row_max = ml.add(B * sizeof(float));
            const auto off_lev_state = ml.add(sizeof(MtpLeviathanState));
            const auto off_vout = ml.add(sizeof(MtpVerifyOut));

            if (ml.bytes > arena.scratch_limit)
                return;
            ws.ensure(ml.bytes);
            const auto sv = ScratchViews::plan(B, arena, true, false, alias_moe_act_);

            auto* conv_snaps = arena.at<float>(off_conv_snaps);
            float* mtp_taps[4]{};
            for (unsigned ti = 0u; ti < 4u; ++ti)
                mtp_taps[ti] = arena.at<float>(off_taps) + ti * (B * M::n_embd);
            auto* draft_x = arena.at<float>(off_dx);
            auto* draft_h = arena.at<float>(off_dh);
            auto* draft_q = arena.at<float>(off_dq);
            auto* draft_k = arena.at<float>(off_dk);
            auto* draft_v = arena.at<float>(off_dv);
            auto* draft_attn_out = arena.at<float>(off_daout);
            auto* draft_attn_partials = arena.at<float>(off_dpart);
            auto* draft_gate = arena.at<float>(off_dgate);
            auto* draft_up = arena.at<float>(off_dup);
            auto* draft_act = mtp_.quantize_q8 ? nullptr : arena.at<float>(off_dact);
            auto* draft_act_q8 =
                mtp_.quantize_q8 ? arena.at<Q8Block>(off_dact_q8) : nullptr;
            auto* draft_base_logits = arena.at<float>(off_base_logits);
            auto* draft_probs =
                draft_stochastic ? arena.at<float>(off_draft_probs) : nullptr;
            auto* verify_target_logits =
                !greedy_gpu ? arena.at<float>(off_target_logits) : nullptr;
            auto* draft_tmp_logits =
                draft_stochastic ? arena.at<float>(off_tmp_logits) : nullptr;
            auto* d_rnn_state = arena.at<float>(off_rnn_state);
            auto* d_joint_in = arena.at<float>(off_joint_in);
            auto* d_joint_out = arena.at<float>(off_joint_out);
            auto* d_markov_f32 = arena.at<float>(off_markov_f32);
            auto* d_markov_q8 = arena.at<Q8Block>(off_markov_q8);
            auto* d_prev_tok = arena.at<unsigned>(off_prev_tok);
            auto* d_draft_tokens = arena.at<unsigned>(off_draft_toks);
            auto* d_draft_q_picked = arena.at<float>(off_draft_qp);
            auto* d_nonfinite = arena.at<unsigned>(off_nonfinite);
            auto* d_sample_ctrl = arena.at<MtpSampleControl>(off_sctrl);
            auto* d_cta_sums = arena.at<float>(off_cta_sums);
            auto* d_p_val = arena.at<float>(off_p_val);
            auto* d_p_idx = arena.at<unsigned>(off_p_idx);
            auto* d_p_bad = arena.at<unsigned>(off_p_bad);
            auto* d_row_max = arena.at<float>(off_row_max);
            auto* d_lev_state = arena.at<MtpLeviathanState>(off_lev_state);
            auto* d_verify_out = arena.at<MtpVerifyOut>(off_vout);

            cudaStream_t stream = arena.ensure_inkling_stream();
            if (legacy_dirty)
                checked(cuda_trace::synchronize(cudaStreamLegacy));

            for (unsigned bi = 0; bi < G::n_gpu_boundary_slots; ++bi) {
                if (gpu_boundaries_[bi].valid && gpu_boundaries_[bi].tokens > position)
                    gpu_boundaries_[bi] = {};
                if (mtp_.boundary_valid[bi] && mtp_.boundary_tokens[bi] > position) {
                    mtp_.boundary_valid[bi] = false;
                    mtp_.boundary_tokens[bi] = 0;
                }
            }

            // Pinned host staging layout (16 MiB total):
            //   [0 .. 8 MiB)   : host_verify target logits (<= 6.4 MiB)
            //   [8 .. 12 MiB)  : lazy single-row draft probs (800 KB)
            //   [12 .. 13 MiB) : verify embeddings (<= 74 KB) + tiny scalars
            auto pinned = ws.host_staging(gguf_projection_staging_bytes);
            auto* p_meta = pinned.data() + (12ULL << 20);
            auto* p_emb = reinterpret_cast<float*>(p_meta);
            auto* p_prev = reinterpret_cast<unsigned*>(p_meta + 131072u);
            auto* p_dtoks = reinterpret_cast<unsigned*>(p_meta + 131328u);
            auto* p_dq = reinterpret_cast<float*>(p_meta + 131584u);
            auto* p_nf = reinterpret_cast<unsigned*>(p_meta + 131840u);
            auto* p_vout = reinterpret_cast<MtpVerifyOut*>(p_meta + 132096u);
            auto* p_gout = reinterpret_cast<ArgmaxResult*>(p_meta + 132352u);

            // Stage A: DSpark 3-layer draft forward pass (B = 1 + n_draft rows).
            std::memcpy(p_emb, input_embedding.data(), G::n_embd * sizeof(float));
            *p_prev = input_token;
            checked(cudaMemcpyAsync(
                sv.inputs[0],
                p_emb,
                G::n_embd * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ));
            checked(cudaMemcpyAsync(
                d_prev_tok, p_prev, sizeof(unsigned), cudaMemcpyHostToDevice, stream
            ));
            checked(cudaMemsetAsync(d_nonfinite, 0, sizeof(unsigned), stream));
            checked(
                cudaMemsetAsync(d_rnn_state, 0, M::markov_rank * sizeof(float), stream)
            );

            mtp_build_block_input_kernel<<<unsigned(B), 256, 0, stream>>>(
                sv.inputs[0], mtp_.d_mask_embed, draft_x
            );
            checked(cudaGetLastError());

            for (std::size_t il = 0; il < M::n_layers; ++il) {
                const auto& ml_l = mtp_.layers[il];
                mtp_add_rmsnorm_2304_kernel<<<unsigned(B), 256, 0, stream>>>(
                    draft_x,
                    nullptr,
                    ml_l.input_layernorm,
                    draft_h,
                    mtp_.quantize_q8 ? sv.x_q8 : nullptr,
                    0u
                );
                checked(cudaGetLastError());

                project_mtp_matrix(
                    ml_l.wq_q8,
                    ml_l.wq_bf16,
                    draft_h,
                    sv.x_q8,
                    draft_q,
                    unsigned(M::n_embd),
                    unsigned(M::n_embd_q),
                    unsigned(B),
                    stream
                );
                project_mtp_matrix(
                    ml_l.wk_q8,
                    ml_l.wk_bf16,
                    draft_h,
                    sv.x_q8,
                    draft_k,
                    unsigned(M::n_embd),
                    unsigned(M::n_embd_k_gqa),
                    unsigned(B),
                    stream
                );
                project_mtp_matrix(
                    ml_l.wv_q8,
                    ml_l.wv_bf16,
                    draft_h,
                    sv.x_q8,
                    draft_v,
                    unsigned(M::n_embd),
                    unsigned(M::n_embd_k_gqa),
                    unsigned(B),
                    stream
                );

                mtp_block_qk_norm_rope_kernel<<<
                    dim3(unsigned(M::n_heads + M::n_kv_heads), unsigned(B)),
                    unsigned(M::head_dim),
                    0,
                    stream>>>(
                    draft_q, draft_k, ml_l.q_norm, ml_l.k_norm, unsigned(position)
                );
                checked(cudaGetLastError());

                const bool is_swa = M::is_swa_layer(il);
                const auto& km = arena.mirrors.at(kInklingMtpKvKeyBase + il);
                const auto* ctx_k = reinterpret_cast<const __half*>(km.data);
                const auto* ctx_v = ctx_k + km.capacity * M::n_embd_k_gqa;
                const unsigned ctx_begin = (is_swa && position > M::swa_window)
                                               ? unsigned(position - M::swa_window)
                                               : 0u;
                const unsigned n_ctx = unsigned(position) - ctx_begin;
                const unsigned splits =
                    (n_ctx >= 4096u)
                        ? 16u
                        : (n_ctx >= 1024u ? 8u : (n_ctx >= 256u ? 4u : 1u));
                mtp_block_attn_split_kernel<<<
                    dim3(unsigned(M::n_heads), unsigned(B), splits),
                    128,
                    0,
                    stream>>>(
                    draft_q,
                    ctx_k,
                    ctx_v,
                    draft_k,
                    draft_v,
                    unsigned(position),
                    ctx_begin,
                    is_swa,
                    unsigned(km.capacity),
                    unsigned(B),
                    splits,
                    draft_attn_out,
                    draft_attn_partials
                );
                checked(cudaGetLastError());
                if (splits > 1u) {
                    mtp_block_attn_reduce_kernel<<<
                        dim3(unsigned(M::n_heads), unsigned(B)),
                        128,
                        0,
                        stream>>>(draft_attn_partials, splits, draft_attn_out);
                    checked(cudaGetLastError());
                }

                if (mtp_.quantize_q8)
                    launch_quantize_q8(
                        draft_attn_out, sv.x_q8, B * M::n_embd_q, stream
                    );
                project_mtp_matrix(
                    ml_l.wo_q8,
                    ml_l.wo_bf16,
                    draft_attn_out,
                    sv.x_q8,
                    draft_h,
                    unsigned(M::n_embd_q),
                    unsigned(M::n_embd),
                    unsigned(B),
                    stream
                );

                // Fused residual add (draft_x += draft_h) + post_attention_layernorm ->
                // sv.inputs[0] (distinct from draft_h to avoid any aliasing).
                mtp_add_rmsnorm_2304_kernel<<<unsigned(B), 256, 0, stream>>>(
                    draft_x,
                    draft_h,
                    ml_l.post_attention_layernorm,
                    sv.inputs[0],
                    mtp_.quantize_q8 ? sv.x_q8 : nullptr,
                    0u
                );
                checked(cudaGetLastError());

                project_mtp_matrix(
                    ml_l.wgate_q8,
                    ml_l.wgate_bf16,
                    sv.inputs[0],
                    sv.x_q8,
                    draft_gate,
                    unsigned(M::n_embd),
                    unsigned(M::n_ff),
                    unsigned(B),
                    stream
                );
                project_mtp_matrix(
                    ml_l.wup_q8,
                    ml_l.wup_bf16,
                    sv.inputs[0],
                    sv.x_q8,
                    draft_up,
                    unsigned(M::n_embd),
                    unsigned(M::n_ff),
                    unsigned(B),
                    stream
                );
                const std::size_t ff_blocks = B * (M::n_ff / 32u);
                mtp_swiglu_q8_kernel<<<
                    unsigned((ff_blocks + 7u) / 8u),
                    256,
                    0,
                    stream>>>(draft_gate, draft_up, draft_act, draft_act_q8, ff_blocks);
                checked(cudaGetLastError());
                project_mtp_matrix(
                    ml_l.wdown_q8,
                    ml_l.wdown_bf16,
                    draft_act,
                    draft_act_q8,
                    draft_h,
                    unsigned(M::n_ff),
                    unsigned(M::n_embd),
                    unsigned(B),
                    stream
                );

                if (il + 1u < M::n_layers) {
                    mtp_add_rmsnorm_2304_kernel<<<unsigned(B), 256, 0, stream>>>(
                        draft_x, draft_h, nullptr, nullptr, nullptr, 0u
                    );
                } else {
                    // Final layer: fuse residual add + final `norm.weight` for draft
                    // slots 1..n_draft -> sv.inputs[0] (`draft_h_norm`), plus sv.x_q8.
                    mtp_add_rmsnorm_2304_kernel<<<unsigned(n_draft), 256, 0, stream>>>(
                        draft_x,
                        draft_h,
                        mtp_.d_norm_weight,
                        sv.inputs[0],
                        (output_kind_ != kWKindF32) ? sv.x_q8 : nullptr,
                        1u
                    );
                }
                checked(cudaGetLastError());
            }

            // Stage B: Shared `output.weight` UNCAPPED base logits for
            // slots 1..n_draft.
            float* draft_h_norm = sv.inputs[0];
            auto launch_base_logits = [&](auto kind_tag) {
                constexpr int K = decltype(kind_tag)::value;
                inkling_output_logits_multi_kernel<K, false, 8u>
                    <<<256, 256, 0, stream>>>(
                        d_output_chunks_,
                        output_chunk_count_,
                        sv.x_q8,
                        draft_h_norm,
                        output_qs_row_bytes_,
                        unsigned(M::n_vocab_unpadded),
                        unsigned(n_draft),
                        draft_base_logits
                    );
                checked(cudaGetLastError());
            };
            if (output_kind_ == kWKindF32)
                launch_base_logits(std::integral_constant<int, kWKindF32>{});
            else if (output_kind_ == kWKindQ8_0)
                launch_base_logits(std::integral_constant<int, kWKindQ8_0>{});
            else
                launch_base_logits(std::integral_constant<int, kWKindIQ4_NL>{});

            // Stage C: Autoregressive Rank-256 Markov RNN head (d = 0..n_draft-1).
            const float inv_temp = draft_stochastic ? (1.0f / temperature) : 1.0f;
            for (std::size_t d = 0; d < n_draft; ++d) {
                mtp_markov_pack_joint_kernel<<<1, 256, 0, stream>>>(
                    d_rnn_state,
                    mtp_.d_markov_w1_bf16,
                    d_prev_tok,
                    draft_h_norm + d * M::n_embd,
                    mtp_.d_f_rnn_last,
                    d_joint_in
                );
                checked(cudaGetLastError());

                mtp_matvec_bf16_kernel<1u>
                    <<<unsigned((M::rnn_out_dim + 3u) / 4u), 128, 0, stream>>>(
                        mtp_.d_rnn_proj_bf16,
                        mtp_.d_rnn_proj_bias,
                        d_joint_in,
                        d_joint_out,
                        unsigned(M::rnn_in_dim),
                        unsigned(M::rnn_out_dim),
                        1u
                    );
                checked(cudaGetLastError());

                mtp_markov_rnn_update_kernel<<<1, 256, 0, stream>>>(
                    d_joint_out,
                    d_rnn_state,
                    d_markov_f32,
                    mtp_.quantize_q8 ? d_markov_q8 : nullptr
                );
                checked(cudaGetLastError());

                const float* base_d = draft_base_logits + d * M::n_vocab_unpadded;
                if (!draft_stochastic) {
                    if (mtp_.quantize_q8) {
                        mtp_markov_logits_stage1_kernel<true, true>
                            <<<256, 256, 0, stream>>>(
                                mtp_.d_markov_w2_qs,
                                mtp_.d_markov_w2_scales,
                                mtp_.d_markov_w2_bias,
                                base_d,
                                d_markov_q8,
                                d_markov_f32,
                                unsigned(M::n_vocab_unpadded),
                                1.0f,
                                nullptr,
                                d_p_val,
                                d_p_idx,
                                d_p_bad
                            );
                    } else {
                        mtp_markov_logits_stage1_kernel<false, true>
                            <<<256, 256, 0, stream>>>(
                                mtp_.d_markov_w2_qs,
                                nullptr,
                                mtp_.d_markov_w2_bias,
                                base_d,
                                d_markov_q8,
                                d_markov_f32,
                                unsigned(M::n_vocab_unpadded),
                                1.0f,
                                nullptr,
                                d_p_val,
                                d_p_idx,
                                d_p_bad
                            );
                    }
                    checked(cudaGetLastError());
                    mtp_markov_greedy_stage2_kernel<<<1, 256, 0, stream>>>(
                        d_p_val,
                        d_p_idx,
                        d_p_bad,
                        d_draft_tokens,
                        d_prev_tok,
                        d_nonfinite,
                        unsigned(d)
                    );
                    checked(cudaGetLastError());
                } else {
                    if (mtp_.quantize_q8) {
                        mtp_markov_logits_stage1_kernel<true, false>
                            <<<256, 256, 0, stream>>>(
                                mtp_.d_markov_w2_qs,
                                mtp_.d_markov_w2_scales,
                                mtp_.d_markov_w2_bias,
                                base_d,
                                d_markov_q8,
                                d_markov_f32,
                                unsigned(M::n_vocab_unpadded),
                                inv_temp,
                                draft_tmp_logits,
                                d_p_val,
                                d_p_idx,
                                d_p_bad
                            );
                    } else {
                        mtp_markov_logits_stage1_kernel<false, false>
                            <<<256, 256, 0, stream>>>(
                                mtp_.d_markov_w2_qs,
                                nullptr,
                                mtp_.d_markov_w2_bias,
                                base_d,
                                d_markov_q8,
                                d_markov_f32,
                                unsigned(M::n_vocab_unpadded),
                                inv_temp,
                                draft_tmp_logits,
                                d_p_val,
                                d_p_idx,
                                d_p_bad
                            );
                    }
                    checked(cudaGetLastError());
                    mtp_reduce_max_256_kernel<<<1, 256, 0, stream>>>(
                        d_p_val, d_p_bad, d_sample_ctrl, d_nonfinite
                    );
                    checked(cudaGetLastError());
                    float* q_row_d = draft_probs + d * M::n_vocab_unpadded;
                    mtp_softmax_exp_part_kernel<<<256, 256, 0, stream>>>(
                        draft_tmp_logits,
                        d_sample_ctrl,
                        unsigned(M::n_vocab_unpadded),
                        q_row_d,
                        d_cta_sums
                    );
                    checked(cudaGetLastError());
                    mtp_pick_cta_256_kernel<<<1, 256, 0, stream>>>(
                        d_cta_sums, uniforms.draft_u[d], d_sample_ctrl
                    );
                    checked(cudaGetLastError());
                    mtp_normalize_and_sample_kernel<<<256, 256, 0, stream>>>(
                        q_row_d,
                        d_sample_ctrl,
                        unsigned(M::n_vocab_unpadded),
                        d_draft_tokens,
                        d_draft_q_picked,
                        d_prev_tok,
                        unsigned(d)
                    );
                    checked(cudaGetLastError());
                }
            }

            checked(cudaMemcpyAsync(
                p_dtoks,
                d_draft_tokens,
                n_draft * sizeof(unsigned),
                cudaMemcpyDeviceToHost,
                stream
            ));
            if (host_verify && draft_stochastic) {
                checked(cudaMemcpyAsync(
                    p_dq,
                    d_draft_q_picked,
                    n_draft * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
            }
            checked(cudaMemcpyAsync(
                p_nf, d_nonfinite, sizeof(unsigned), cudaMemcpyDeviceToHost, stream
            ));
            checked(cudaStreamSynchronize(stream));
            stop(cancel, failed);
            require(*p_nf == 0u, "h3_cuda_nonfinite_output");

            for (std::size_t d = 0; d < n_draft; ++d) {
                require(p_dtoks[d] < G::n_vocab_unpadded, "h3_cuda_nonfinite_output");
                host_draft_tokens[d] = p_dtoks[d];
            }

            // Stage D: Embed drafted tokens on host and upload B rows + StepParams.
            // Row 0 (`p_emb`) already holds `input_embedding`.
            embed_tokens(
                std::span<const unsigned>(host_draft_tokens.data(), n_draft),
                std::span<float>(p_emb + G::n_embd, n_draft * G::n_embd)
            );
            auto* p_sp = reinterpret_cast<StepParams*>(p_meta + 132608u);
            *p_sp = StepParams{unsigned(position), 0u, 1.0f, 0ULL};
            checked(cudaMemcpyAsync(
                sv.residual[0],
                p_emb,
                B * G::n_embd * sizeof(float),
                cudaMemcpyHostToDevice,
                stream
            ));
            checked(cudaMemcpyAsync(
                step_rec->data, p_sp, sizeof(StepParams), cudaMemcpyHostToDevice, stream
            ));

            // Stage E: Batched B-row target model forward pass (conv snaps + MTP taps),
            // captured & replayed as ONE CUDA Graph reading position from step_rec!
            const CudaDeviceOperations::InklingVerifyGraphKey vkey{
                arena.data,
                arena.inkling_kv_gen,
                full_cap,
                B,
                greedy_gpu,
                draft_stochastic
            };
            if (!arena.inkling_verify_graph || arena.inkling_verify_graph_key != vkey) {
                prefer_max_shared_once(
                    inkling_moe_verify_gate_up_situ_q8_kernel<kWKindIQ4_NL, 8u>
                );
                prefer_max_shared_once(
                    inkling_moe_verify_gate_up_situ_q8_kernel<kWKindQ8_0, 8u>
                );
                prefer_max_shared_once(
                    inkling_moe_verify_down_kernel<kWKindIQ4_NL, 8u>
                );
                prefer_max_shared_once(inkling_moe_verify_down_kernel<kWKindQ8_0, 8u>);
                if (arena.inkling_verify_graph) {
                    arena.sync_inkling_stream();
                    checked(cudaGraphExecDestroy(arena.inkling_verify_graph));
                    arena.inkling_verify_graph = nullptr;
                    arena.inkling_verify_graph_key = {};
                }
                cudaGraph_t vgraph = nullptr;
                checked(
                    cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)
                );
                try {
                    run_eager_forward(
                        ws,
                        arena,
                        sv,
                        conv_rec->data,
                        reinterpret_cast<const StepParams*>(step_rec->data),
                        B,
                        0,
                        true,
                        greedy_gpu,
                        {},
                        cancel,
                        failed,
                        stream,
                        nullptr,
                        0u,
                        conv_snaps,
                        conv_floats,
                        greedy_gpu,
                        mtp_taps,
                        greedy_gpu ? nullptr : verify_target_logits,
                        true
                    );
                    checked(cudaStreamEndCapture(stream, &vgraph));
                    checked(cudaGraphInstantiate(
                        &arena.inkling_verify_graph, vgraph, nullptr, nullptr, 0
                    ));
                    cudaGraphDestroy(vgraph);
                    arena.inkling_verify_graph_key = vkey;
                } catch (...) {
                    cudaGraph_t discard = nullptr;
                    cudaStreamEndCapture(stream, &discard);
                    if (discard)
                        cudaGraphDestroy(discard);
                    if (vgraph)
                        cudaGraphDestroy(vgraph);
                    if (arena.inkling_verify_graph) {
                        cudaGraphExecDestroy(arena.inkling_verify_graph);
                        arena.inkling_verify_graph = nullptr;
                    }
                    arena.inkling_verify_graph_key = {};
                    throw;
                }
            }
            checked(cudaGraphLaunch(arena.inkling_verify_graph, stream));

            // Stage F: Lossless verification.
            if (greedy_gpu) {
                const auto* d_multi_out = reinterpret_cast<const ArgmaxResult*>(
                    reinterpret_cast<const std::byte*>(sv.logits) + 24576u
                );
                checked(cudaMemcpyAsync(
                    p_gout,
                    d_multi_out,
                    B * sizeof(ArgmaxResult),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
                checked(cudaStreamSynchronize(stream));
                accepted = 0;
                for (std::size_t r = 0; r < n_draft; ++r) {
                    require(
                        !p_gout[r].nonfinite && p_gout[r].token < G::n_vocab_unpadded,
                        "h3_cuda_nonfinite_output"
                    );
                    if (p_gout[r].token == host_draft_tokens[r])
                        ++accepted;
                    else
                        break;
                }
                require(
                    !p_gout[accepted].nonfinite
                        && p_gout[accepted].token < G::n_vocab_unpadded,
                    "h3_cuda_nonfinite_output"
                );
                next_token = p_gout[accepted].token;
            } else if (stochastic_gpu) {
                mtp_target_max_multi_kernel<<<dim3(256, unsigned(B)), 256, 0, stream>>>(
                    verify_target_logits,
                    unsigned(M::n_vocab_unpadded),
                    inv_temp,
                    d_p_val,
                    d_p_bad
                );
                checked(cudaGetLastError());
                mtp_target_max_reduce_kernel<<<unsigned(B), 256, 0, stream>>>(
                    d_p_val, d_p_bad, d_row_max, d_nonfinite
                );
                checked(cudaGetLastError());
                mtp_target_exp_multi_kernel<<<dim3(256, unsigned(B)), 256, 0, stream>>>(
                    verify_target_logits,
                    d_row_max,
                    unsigned(M::n_vocab_unpadded),
                    inv_temp,
                    d_cta_sums
                );
                checked(cudaGetLastError());
                mtp_leviathan_accept_kernel<<<1, 256, 0, stream>>>(
                    verify_target_logits,
                    d_cta_sums,
                    d_draft_tokens,
                    d_draft_q_picked,
                    d_nonfinite,
                    unsigned(M::n_vocab_unpadded),
                    unsigned(n_draft),
                    uniforms,
                    d_lev_state
                );
                checked(cudaGetLastError());
                mtp_leviathan_residual_part_kernel<<<256, 256, 0, stream>>>(
                    verify_target_logits,
                    draft_probs,
                    d_lev_state,
                    unsigned(M::n_vocab_unpadded),
                    unsigned(n_draft),
                    draft_tmp_logits,
                    d_cta_sums
                );
                checked(cudaGetLastError());
                mtp_leviathan_sample_final_kernel<<<1, 256, 0, stream>>>(
                    draft_tmp_logits,
                    verify_target_logits,
                    d_cta_sums,
                    d_lev_state,
                    unsigned(M::n_vocab_unpadded),
                    uniforms.bonus_u,
                    d_verify_out
                );
                checked(cudaGetLastError());
                checked(cudaMemcpyAsync(
                    p_vout,
                    d_verify_out,
                    sizeof(MtpVerifyOut),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
                checked(cudaStreamSynchronize(stream));
                require(
                    !p_vout->nonfinite && p_vout->accepted <= n_draft
                        && p_vout->next_token < G::n_vocab_unpadded,
                    "h3_cuda_nonfinite_output"
                );
                accepted = p_vout->accepted;
                next_token = p_vout->next_token;
            } else {
                // Host-verified Leviathan (penalties / DRY / min_p / top_p / top_k).
                auto* host_tlogits = reinterpret_cast<float*>(pinned.data());
                const std::size_t tlogits_floats = B * M::n_vocab_unpadded;
                checked(cudaMemcpyAsync(
                    host_tlogits,
                    verify_target_logits,
                    tlogits_floats * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
                checked(cudaStreamSynchronize(stream));
                stop(cancel, failed);

                auto* host_qrow =
                    reinterpret_cast<float*>(pinned.data() + (8ULL << 20));
                auto fetch_q_row = [&](std::size_t row_idx) -> std::span<const float> {
                    if (!draft_stochastic || !draft_probs || row_idx >= n_draft)
                        return {};
                    checked(cudaMemcpyAsync(
                        host_qrow,
                        draft_probs + row_idx * M::n_vocab_unpadded,
                        M::n_vocab_unpadded * sizeof(float),
                        cudaMemcpyDeviceToHost,
                        stream
                    ));
                    checked(cudaStreamSynchronize(stream));
                    return std::span<const float>(host_qrow, M::n_vocab_unpadded);
                };
                std::array<float, M::max_draft_tokens> host_qp{};
                if (draft_stochastic) {
                    for (std::size_t d = 0; d < n_draft; ++d)
                        host_qp[d] = p_dq[d];
                }
                const auto outcome = (*host_verify)(
                    std::span<const unsigned>(host_draft_tokens.data(), n_draft),
                    std::span<const float>(host_qp.data(), n_draft),
                    std::span<float>(host_tlogits, tlogits_floats),
                    fetch_q_row
                );
                require(
                    outcome.accepted <= n_draft
                        && outcome.next_token < G::n_vocab_unpadded,
                    "h3_cuda_nonfinite_output"
                );
                accepted = outcome.accepted;
                next_token = outcome.next_token;
            }

            // Stage G: Exact target short-conv rollback + MTP KV injection for
            // committed rows [0 .. accepted] (1 + accepted rows).
            if (accepted < n_draft) {
                checked(cudaMemcpyAsync(
                    conv_rec->data,
                    conv_snaps + accepted * conv_floats,
                    conv_floats * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream
                ));
            }
            for (std::size_t s = 0; s < G::n_slots; ++s)
                arena.mirrors[s].valid = position + 1u + accepted;
            inject_mtp_context(
                arena, stream, sv, mtp_taps, 1u + accepted, position, true
            );
            completed = true;
        });

        if (!completed)
            return false;

        mtp_.stats.rounds += 1;
        mtp_.stats.drafted_tokens += n_draft;
        mtp_.stats.accepted_tokens += accepted;

        out.tokens.clear();
        out.tokens.reserve(accepted + 1u);
        for (std::size_t i = 0; i < accepted; ++i)
            out.tokens.push_back(host_draft_tokens[i]);
        out.tokens.push_back(next_token);
        out.drafted = n_draft;
        out.accepted = accepted;
        return true;
    }

    std::size_t decision_prefix_match(
        std::span<const unsigned> prefix_tokens, std::size_t max_total_tokens = 0
    ) const noexcept override {
        if (!decision_slot_.allocated || decision_slot_.prefix_tokens.empty())
            return 0;
        const std::size_t need_len = std::max(prefix_tokens.size(), max_total_tokens);
        if (need_len > decision_slot_.capacity)
            return 0;
        const auto& cached = decision_slot_.prefix_tokens;
        if (prefix_tokens.size() < cached.size())
            return 0;
        for (std::size_t i = 0; i < cached.size(); ++i) {
            if (prefix_tokens[i] != cached[i])
                return 0;
        }
        return cached.size();
    }

    bool evaluate_decisions(
        std::span<const unsigned> prefix_tokens,
        std::span<const float> prefix_embeddings,
        std::size_t prefix_rows,
        std::span<const InklingGpuDecisionSuffix> suffixes,
        std::vector<std::vector<float>>& readout_logits_out,
        const std::atomic_bool& cancel
    ) override {
        if (async_pending_)
            abort_decode_async();
        require(!cancel.load(), "h3_cuda_cancelled");
        if (suffixes.empty())
            return false;
        require(
            prefix_tokens.size() == prefix_rows, "inkling_gpu_decision_prefix_shape"
        );
        std::size_t max_len = prefix_rows;
        for (const auto& s : suffixes) {
            if (s.rows == 0 || s.embeddings.size() != s.rows * G::n_embd
                || s.readout_ids.empty() || s.readout_ids.size() > 256)
                return false;
            max_len = std::max(max_len, prefix_rows + s.rows);
        }
        // Keep isolated SWA mirrors non-wrapping across shared prefix + suffix
        // so only the 3.66 MiB conv state needs snapshotting between questions.
        if (max_len > 2 * G::n_swa_window || max_len > desc_.context)
            return false;

        const std::size_t hint_reuse = decision_prefix_match(prefix_tokens, max_len);
        const bool has_full_prefix_emb =
            (prefix_embeddings.size() == prefix_rows * G::n_embd);
        if (!has_full_prefix_emb) {
            require(
                prefix_embeddings.size() == (prefix_rows - hint_reuse) * G::n_embd,
                "inkling_gpu_decision_prefix_shape"
            );
        }

        for (float v : prefix_embeddings)
            require(std::isfinite(v), "h3_cuda_nonfinite_input");
        for (const auto& s : suffixes)
            for (float v : s.embeddings)
                require(std::isfinite(v), "h3_cuda_nonfinite_input");

        std::size_t dec_cap = 256;
        while (dec_cap < max_len)
            dec_cap <<= 1;

        readout_logits_out.assign(suffixes.size(), {});
        bool completed = false;
        run_on_state_(cancel, [&](DeviceWorkspace& ws, const std::atomic_bool& failed) {
            auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
            bool legacy_dirty = false;
            if (!ensure_weights_and_params(ws, cancel, failed, &legacy_dirty))
                return;
            const std::size_t conv_floats =
                G::n_slots * G::n_conv_hist * G::n_conv_channels;
            float* persist_conv = nullptr;
            float* persist_conv_snap = nullptr;
            auto bind_persistent_conv = [&]() -> bool {
                const auto it_c = arena.recurrent.find(kInklingDecisionConvKey);
                const auto it_s = arena.recurrent.find(kInklingDecisionConvSnapKey);
                if (it_c == arena.recurrent.end() || !it_c->second.data
                    || it_c->second.floats != conv_floats
                    || it_s == arena.recurrent.end() || !it_s->second.data
                    || it_s->second.floats != conv_floats)
                    return false;
                persist_conv = it_c->second.data;
                persist_conv_snap = it_s->second.data;
                return true;
            };

            const bool existing_slot_intact =
                !hybrid_mode_ && decision_slot_.allocated
                && decision_slot_.capacity >= max_len
                && arena.decision_mirrors.size() == G::n_slots
                && bind_persistent_conv();
            const std::size_t reuse_rows = existing_slot_intact ? hint_reuse : 0;
            if (reuse_rows == 0 && !has_full_prefix_emb && prefix_rows > 0)
                return;
            const std::size_t delta_rows = prefix_rows - reuse_rows;
            const std::span<const float> prefix_delta_emb =
                has_full_prefix_emb ? prefix_embeddings.subspan(reuse_rows * G::n_embd)
                                    : prefix_embeddings;

            std::size_t max_chunk = std::min<std::size_t>(delta_rows, 512);
            for (const auto& s : suffixes)
                max_chunk = std::max(max_chunk, std::min<std::size_t>(s.rows, 512));

            const auto dry = ScratchViews::plan(
                std::max<std::size_t>(max_chunk, 1),
                arena,
                false,
                hybrid_mode_,
                alias_moe_act_
            );
            if (dry.total_bytes > arena.scratch_limit)
                return;
            ws.ensure(dry.total_bytes);
            const auto sv = ScratchViews::plan(
                std::max<std::size_t>(max_chunk, 1),
                arena,
                true,
                hybrid_mode_,
                alias_moe_act_
            );

            // Transient fallback overlay used on tight VRAM / hybrid budgets so
            // low-VRAM users pay zero persistent VRAM overhead.
            struct DecisionOverlay {
                CudaDeviceOperations& arena;
                std::map<std::uint64_t, CudaDeviceOperations::KvMirror> mirrors;
                CudaDeviceOperations::Recurrent conv{};
                CudaDeviceOperations::Recurrent conv_snap{};

                ~DecisionOverlay() {
                    for (auto& [k, m] : mirrors)
                        arena.release_mirror(m);
                    arena.release_recurrent(conv);
                    arena.release_recurrent(conv_snap);
                }
            } overlay{arena};

            struct MirrorSwapGuard {
                std::map<std::uint64_t, CudaDeviceOperations::KvMirror>& a;
                std::map<std::uint64_t, CudaDeviceOperations::KvMirror>& b;
                bool active = false;
                void swap_in() {
                    std::swap(a, b);
                    active = true;
                }
                ~MirrorSwapGuard() {
                    if (active)
                        std::swap(a, b);
                }
            };

            bool use_persistent = existing_slot_intact;
            if (!use_persistent && !hybrid_mode_) {
                if (decision_slot_.allocated || !arena.decision_mirrors.empty())
                    release_decision_slot(arena);
                const std::size_t target_cap = std::min<std::size_t>(
                    2 * G::n_swa_window, std::max<std::size_t>(2048, dec_cap)
                );
                const Bytes kv_slot_bytes = Bytes(2) * target_cap * G::kv_q8_row_bytes;
                const Bytes slot_bytes = Bytes(G::n_slots) * kv_slot_bytes
                                         + Bytes(2) * conv_floats * sizeof(float);
                constexpr Bytes kPersistentDecisionHeadroom = Bytes(512) << 20;
                if (arena.spare_vram_bytes()
                    >= slot_bytes + kPersistentDecisionHeadroom) {
                    bool ok = true;
                    for (std::size_t s = 0; s < G::n_slots; ++s) {
                        float* ptr = nullptr;
                        Handle res = 0;
                        if (!arena.admit_state(kv_slot_bytes, ptr, res)) {
                            ok = false;
                            break;
                        }
                        arena.decision_mirrors[s] = {
                            ptr,
                            target_cap,
                            0,
                            G::n_embd_k_gqa,
                            res,
                            false,
                            G::kv_q8_row_bytes
                        };
                    }
                    if (ok) {
                        auto* c_rec = arena.recurrent_state(
                            kInklingDecisionConvKey, conv_floats, true
                        );
                        auto* s_rec =
                            c_rec ? arena.recurrent_state(
                                        kInklingDecisionConvSnapKey, conv_floats, true
                                    )
                                  : nullptr;
                        if (c_rec && c_rec->data && s_rec && s_rec->data) {
                            persist_conv = c_rec->data;
                            persist_conv_snap = s_rec->data;
                        } else {
                            ok = false;
                        }
                    }
                    if (ok) {
                        decision_slot_.allocated = true;
                        decision_slot_.capacity = target_cap;
                        use_persistent = true;
                    } else {
                        release_decision_slot(arena);
                    }
                }
            }

            if (!use_persistent) {
                const Bytes kv_slot_bytes = Bytes(2) * dec_cap * G::kv_q8_row_bytes;
                for (std::size_t s = 0; s < G::n_slots; ++s) {
                    float* ptr = nullptr;
                    Handle res = 0;
                    if (!arena.admit_state(kv_slot_bytes, ptr, res))
                        return;
                    overlay.mirrors[s] = {
                        ptr, dec_cap, 0, G::n_embd_k_gqa, res, false, G::kv_q8_row_bytes
                    };
                }
                if (!arena.admit_state(
                        conv_floats * sizeof(float),
                        overlay.conv.data,
                        overlay.conv.reservation
                    ))
                    return;
                overlay.conv.floats = conv_floats;
                if (prefix_rows > 0 && suffixes.size() > 1) {
                    if (!arena.admit_state(
                            conv_floats * sizeof(float),
                            overlay.conv_snap.data,
                            overlay.conv_snap.reservation
                        ))
                        return;
                    overlay.conv_snap.floats = conv_floats;
                }
            }

            auto& active_mirrors =
                use_persistent ? arena.decision_mirrors : overlay.mirrors;
            float* conv_ptr = use_persistent ? persist_conv : overlay.conv.data;
            float* conv_snap_ptr =
                use_persistent ? persist_conv_snap : overlay.conv_snap.data;

            cudaStream_t stream = arena.ensure_inkling_stream();
            arena.sync_inkling_stream();
            if (legacy_dirty)
                checked(cuda_trace::synchronize(cudaStreamLegacy));

            MirrorSwapGuard swap_guard{arena.mirrors, active_mirrors};
            swap_guard.swap_in();

            struct BlasScope {
                cublasHandle_t h = nullptr;
                cublasMath_t prev_mode = CUBLAS_PEDANTIC_MATH;
                BlasScope(
                    cublasHandle_t handle, cudaStream_t s, void* ws_ptr, bool active
                ) {
                    if (!active)
                        return;
                    h = handle;
                    checked(cublasGetMathMode(h, &prev_mode));
                    checked(cublasSetStream(h, s));
                    checked(cublasSetWorkspace(h, ws_ptr, kBlasWorkspaceBytes));
                    checked(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
                }
                ~BlasScope() {
                    if (h) {
                        cublasSetMathMode(h, prev_mode);
                        cublasSetStream(h, cudaStreamLegacy);
                    }
                }
            } blas_scope(arena.blas, stream, sv.blas_ws, max_chunk >= 16);

            auto pinned = ws.host_staging(gguf_projection_staging_bytes);

            auto run_chunks = [&](std::span<const float> embs,
                                  std::size_t total_rows,
                                  std::size_t start_pos,
                                  const std::span<const std::uint32_t>* subset_ids) {
                for (std::size_t done = 0; done < total_rows;) {
                    stop(cancel, failed);
                    const std::size_t chunk =
                        std::min<std::size_t>(512, total_rows - done);
                    const bool last = done + chunk == total_rows;
                    const std::size_t chunk_bytes = chunk * G::n_embd * sizeof(float);
                    const float* src = embs.data() + done * G::n_embd;
                    if (chunk_bytes <= 16384) {
                        std::memcpy(pinned.data(), src, chunk_bytes);
                        checked(cudaMemcpyAsync(
                            sv.residual[0],
                            pinned.data(),
                            chunk_bytes,
                            cudaMemcpyHostToDevice,
                            stream
                        ));
                    } else {
                        checked(cudaMemcpyAsync(
                            sv.residual[0],
                            src,
                            chunk_bytes,
                            cudaMemcpyHostToDevice,
                            stream
                        ));
                    }
                    const unsigned* d_sub = nullptr;
                    unsigned sub_n = 0u;
                    if (last && subset_ids && !subset_ids->empty()) {
                        sub_n = unsigned(subset_ids->size());
                        auto* p_ids =
                            reinterpret_cast<std::uint32_t*>(pinned.data() + 16384);
                        std::memcpy(
                            p_ids, subset_ids->data(), sub_n * sizeof(std::uint32_t)
                        );
                        checked(cudaMemcpyAsync(
                            sv.argmax_p_idx,
                            p_ids,
                            sub_n * sizeof(std::uint32_t),
                            cudaMemcpyHostToDevice,
                            stream
                        ));
                        d_sub = sv.argmax_p_idx;
                    }
                    run_eager_forward(
                        ws,
                        arena,
                        sv,
                        conv_ptr,
                        nullptr,
                        chunk,
                        start_pos + done,
                        d_sub != nullptr,
                        false,
                        {},
                        cancel,
                        failed,
                        stream,
                        d_sub,
                        sub_n
                    );
                    done += chunk;
                    for (std::size_t s = 0; s < G::n_slots; ++s)
                        arena.mirrors[s].valid = start_pos + done;
                }
            };

            const bool exact_prefix_hit =
                use_persistent && reuse_rows == prefix_rows && prefix_rows > 0;
            if (!exact_prefix_hit) {
                if (use_persistent)
                    decision_slot_.prefix_tokens.clear();
                if (reuse_rows > 0 && use_persistent) {
                    checked(cudaMemcpyAsync(
                        conv_ptr,
                        conv_snap_ptr,
                        conv_floats * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                    for (std::size_t s = 0; s < G::n_slots; ++s)
                        arena.mirrors[s].valid = reuse_rows;
                    if (delta_rows > 0)
                        run_chunks(prefix_delta_emb, delta_rows, reuse_rows, nullptr);
                } else {
                    checked(cudaMemsetAsync(
                        conv_ptr, 0, conv_floats * sizeof(float), stream
                    ));
                    for (std::size_t s = 0; s < G::n_slots; ++s)
                        arena.mirrors[s].valid = 0;
                    if (prefix_rows > 0)
                        run_chunks(prefix_delta_emb, prefix_rows, 0, nullptr);
                }
                if (prefix_rows > 0 && conv_snap_ptr) {
                    checked(cudaMemcpyAsync(
                        conv_snap_ptr,
                        conv_ptr,
                        conv_floats * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        stream
                    ));
                }
            }

            for (std::size_t qi = 0; qi < suffixes.size(); ++qi) {
                stop(cancel, failed);
                if (qi > 0 || exact_prefix_hit) {
                    if (prefix_rows > 0 && conv_snap_ptr) {
                        checked(cudaMemcpyAsync(
                            conv_ptr,
                            conv_snap_ptr,
                            conv_floats * sizeof(float),
                            cudaMemcpyDeviceToDevice,
                            stream
                        ));
                    } else {
                        checked(cudaMemsetAsync(
                            conv_ptr, 0, conv_floats * sizeof(float), stream
                        ));
                    }
                    for (std::size_t s = 0; s < G::n_slots; ++s)
                        arena.mirrors[s].valid = prefix_rows;
                }
                const auto& suf = suffixes[qi];
                run_chunks(suf.embeddings, suf.rows, prefix_rows, &suf.readout_ids);
                const std::size_t m = suf.readout_ids.size();
                auto* p_out = reinterpret_cast<float*>(pinned.data() + 20480);
                checked(cudaMemcpyAsync(
                    p_out, sv.logits, m * sizeof(float), cudaMemcpyDeviceToHost, stream
                ));
                checked(cudaStreamSynchronize(stream));
                readout_logits_out[qi].assign(p_out, p_out + m);
                for (float v : readout_logits_out[qi])
                    require(std::isfinite(v), "h3_cuda_nonfinite_output");
            }
            checked(cudaStreamSynchronize(stream));
            if (use_persistent) {
                decision_slot_.prefix_tokens.assign(
                    prefix_tokens.begin(), prefix_tokens.end()
                );
            }
            completed = true;
        });
        return completed;
    }

private:
    struct HostPhysParams {
        bool is_swa = false;
        bool has_attn_res = false;
        bool has_exp_bias = false;
        std::vector<float> attn_norm, attn_q_inp_norm, attn_k_inp_norm, attn_v_inp_norm;
        std::vector<float> attn_q_clip, attn_rel_bias, attn_rel_clip;
        std::array<std::vector<float>, G::n_conv> attn_k_conv, attn_v_conv,
            attn_post_conv, ffn_post_conv;
        std::vector<float> attn_res_query, ffn_res_query, ffn_norm, ffn_exp_probs_b;
    };

    struct HostLoopParams {
        std::vector<float> msg_query;
    };

    struct GpuBoundaryMeta {
        bool valid = false;
        std::size_t tokens = 0;
    };

    struct PersistentDecisionSlot {
        bool allocated = false;
        std::size_t capacity = 0;
        std::vector<unsigned> prefix_tokens;
    };

    struct HostMtpLayerParams {
        std::vector<float> dflare_norm;
        std::vector<float> input_layernorm;
        std::vector<float> post_attention_layernorm;
        std::vector<float> q_norm;
        std::vector<float> k_norm;
        std::vector<float> k_norm_ctx;
    };

    struct HostMtpParams {
        bool present = false;
        bool quantize_q8 = true;
        std::size_t max_draft_tokens = M::default_draft_tokens;
        std::array<std::array<float, M::n_target_layers>, M::n_layers + 1> fuse_alpha{};
        std::vector<float> mask_embed;
        std::vector<float> norm_weight;
        std::vector<float> markov_dflare_norm;
        std::vector<float> rnn_proj_bias;
        std::vector<float> hidden_out_weight;
        std::vector<float> hidden_out_bias;
        std::array<HostMtpLayerParams, M::n_layers> layers{};
    };

    void release_mtp_resources(CudaDeviceOperations& arena) {
        bool any = mtp_.ready || arena.mtp_buffers.count(kInklingMtpWeightsKey) != 0
                   || arena.mtp_buffers.count(kInklingMtpParamsKey) != 0
                   || arena.recurrent.count(kInklingMtpStateKey) != 0;
        for (std::size_t il = 0; il < M::n_layers && !any; ++il)
            any = arena.mirrors.count(kInklingMtpKvKeyBase + il) != 0;
        for (unsigned bi = 0; bi < G::n_gpu_boundary_slots && !any; ++bi)
            any = arena.recurrent.count(kInklingMtpBoundaryKeyBase + bi) != 0;
        if (any) {
            arena.sync_inkling_stream();
            for (std::size_t il = 0; il < M::n_layers; ++il) {
                if (auto it = arena.mirrors.find(kInklingMtpKvKeyBase + il);
                    it != arena.mirrors.end()) {
                    arena.release_mirror(it->second);
                    arena.mirrors.erase(it);
                }
            }
            for (const std::uint64_t key :
                 {kInklingMtpWeightsKey, kInklingMtpParamsKey}) {
                if (auto it = arena.mtp_buffers.find(key);
                    it != arena.mtp_buffers.end()) {
                    arena.release_recurrent(it->second);
                    arena.mtp_buffers.erase(it);
                }
            }
            if (auto it = arena.recurrent.find(kInklingMtpStateKey);
                it != arena.recurrent.end()) {
                arena.release_recurrent(it->second);
                arena.recurrent.erase(it);
            }
            for (unsigned bi = 0; bi < G::n_gpu_boundary_slots; ++bi) {
                if (auto it = arena.recurrent.find(kInklingMtpBoundaryKeyBase + bi);
                    it != arena.recurrent.end()) {
                    arena.release_recurrent(it->second);
                    arena.recurrent.erase(it);
                }
            }
        }
        const auto saved_stats = mtp_.stats;
        mtp_ = {};
        mtp_.stats = saved_stats;
    }

    void release_decision_slot(CudaDeviceOperations& arena) {
        const bool has_conv = arena.recurrent.count(kInklingDecisionConvKey) != 0;
        const bool has_snap = arena.recurrent.count(kInklingDecisionConvSnapKey) != 0;
        if (decision_slot_.allocated || !arena.decision_mirrors.empty() || has_conv
            || has_snap) {
            arena.sync_inkling_stream();
            for (auto& [k, m] : arena.decision_mirrors)
                arena.release_mirror(m);
            arena.decision_mirrors.clear();
            if (auto it = arena.recurrent.find(kInklingDecisionConvKey);
                it != arena.recurrent.end()) {
                arena.release_recurrent(it->second);
                arena.recurrent.erase(it);
            }
            if (auto it = arena.recurrent.find(kInklingDecisionConvSnapKey);
                it != arena.recurrent.end()) {
                arena.release_recurrent(it->second);
                arena.recurrent.erase(it);
            }
        }
        decision_slot_.allocated = false;
        decision_slot_.capacity = 0;
        decision_slot_.prefix_tokens.clear();
    }

    StateRunner run_on_state_;
    kadan::InklingGpuModelDesc desc_;
    bool hybrid_mode_ = false;
    bool alias_moe_act_ = false;
    std::vector<float> out_norm_, out_res_query_;
    std::vector<HostPhysParams> host_layers_;
    std::vector<HostLoopParams> host_loops_;
    std::array<GpuBoundaryMeta, G::n_gpu_boundary_slots> gpu_boundaries_{};
    PersistentDecisionSlot decision_slot_{};
    HostMtpParams host_mtp_{};
    MtpGpuState mtp_{};
    bool mtp_attempted_ = false;
    bool async_pending_ = false;
    std::size_t async_position_ = 0;
    const ArgmaxResult* async_pinned_arg_ = nullptr;

    // GPU-resolved handles (valid while kInklingParamsKey is present in
    // arena.rel_biases)
    const float* d_out_norm_ = nullptr;
    const float* d_out_res_query_ = nullptr;
    std::array<PhysLayerGpu, G::n_phys> gpu_layers_{};
    std::array<LoopLayerGpu, G::loop_core_len> gpu_loops_{};
    WeightKind output_kind_ = kWKindQ8_0;
    std::size_t output_qs_row_bytes_ = 0;
    unsigned output_chunk_count_ = 0;
    const OutputChunkDesc* d_output_chunks_ = nullptr;

    // Distinct key width for SoA-repacked quantized chunks (9 for IQ4_NL, 17 for Q8_0)
    // so retained SoA chunks never collide with AoS Strata keys while preserving
    // key.count * key.width == exact retained byte count.
    static DeviceWeights::Key matrix_key(
        const kadan::InklingMatrixDesc& m, std::size_t first_row, std::size_t row_count
    ) {
        if (!m.encoding) {
            return DeviceWeights::Key{
                m.identity, first_row * m.in, row_count * m.in, sizeof(float)
            };
        }
        const std::size_t values = gguf::block_values(*m.encoding);
        const std::size_t block = gguf::block_bytes(*m.encoding);
        // block is 18 (IQ4_NL) or 34 (Q8_0), both even -> half width (9 / 17) with 2x
        // count.
        return DeviceWeights::Key{
            m.identity,
            first_row * (m.in / values) * 2u,
            (row_count * m.in / values) * 2u,
            block / 2u
        };
    }

    // Admits a single matrix chunk (<= 16 MiB) into arena.weights with GPU finiteness
    // validation and (for IQ4_NL / Q8_0) on-GPU repacking into 16B/32B-aligned SoA
    // layout.
    const unsigned char* admit_chunk(
        DeviceWorkspace& ws,
        CudaDeviceOperations& arena,
        const kadan::InklingMatrixDesc& m,
        std::size_t first_row,
        std::size_t row_count,
        WeightKind kind,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        stop(cancel, failed);
        const auto key = matrix_key(m, first_row, row_count);
        if (auto* hit = arena.weights.find(key, true))
            return static_cast<const unsigned char*>(hit);

        const std::size_t bytes = row_count * m.row_bytes;
        require(bytes <= gguf_projection_staging_bytes, "inkling_gpu_chunk_staging");
        auto host_buf = ws.host_staging(bytes);
        if (row_count >= 4 && bytes >= PackedReadTeam::parallel_threshold)
            ws.packed_read_team().read(m.source, first_row, m.row_bytes, host_buf);
        else
            m.source(first_row, host_buf);
        stop(cancel, failed);

        Layout l;
        const auto off_status = l.add(sizeof(unsigned));
        const auto off_staged = l.add(bytes);
        const auto off_repacked = (kind == kWKindF32) ? off_staged : l.add(bytes);
        ws.ensure(l.bytes);
        checked(cudaMemsetAsync(
            arena.at<void>(off_status), 0, sizeof(unsigned), cudaStreamLegacy
        ));
        checked(
            cuda_trace::copy(
                arena.at<void>(off_staged),
                host_buf.data(),
                bytes,
                cudaMemcpyHostToDevice
            )
        );
        const std::size_t elem_count =
            (kind == kWKindF32) ? (row_count * m.in) : ((row_count * m.in) / 32u);
        unsigned char* dst_qs =
            (kind == kWKindF32) ? nullptr : arena.at<unsigned char>(off_repacked);
        __half* dst_scales = (kind == kWKindF32)
                                 ? nullptr
                                 : reinterpret_cast<__half*>(
                                       dst_qs + soa_scales_offset(row_count, m.in, kind)
                                   );
        inkling_repack_soa_validate_kernel<<<unsigned((elem_count + 255) / 256), 256>>>(
            arena.at<unsigned char>(off_staged),
            dst_qs,
            dst_scales,
            elem_count,
            int(kind),
            arena.at<unsigned>(off_status)
        );
        checked(cudaGetLastError());
        unsigned invalid = 0;
        checked(
            cuda_trace::copy(
                &invalid,
                arena.at<void>(off_status),
                sizeof(invalid),
                cudaMemcpyDeviceToHost
            )
        );
        require(!invalid, "h3_cuda_nonfinite_weight");
        stop(cancel, failed);

        auto* retained = arena.weights.retain_device(
            key, arena.at<void>(off_repacked), bytes, cancel
        );
        return static_cast<const unsigned char*>(retained);
    }

    bool admit_matrix(
        DeviceWorkspace& ws,
        CudaDeviceOperations& arena,
        const kadan::InklingMatrixDesc& m,
        MatrixRef& dst,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        const auto k = to_weight_kind(m.encoding);
        if (!k)
            return false;
        const std::size_t total_bytes = m.out * m.row_bytes;
        if (total_bytes > gguf_projection_staging_bytes)
            return false;
        const auto* ptr = admit_chunk(ws, arena, m, 0, m.out, *k, cancel, failed);
        if (!ptr)
            return false;
        const std::size_t sc_off = soa_scales_offset(m.out, m.in, *k);
        const __half* scales =
            (*k == kWKindF32) ? nullptr : reinterpret_cast<const __half*>(ptr + sc_off);
        dst = {
            ptr, scales, soa_qs_row_bytes(m.in, *k), unsigned(m.in), unsigned(m.out), *k
        };
        return true;
    }

    bool ensure_weights_and_params(
        DeviceWorkspace& ws,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed,
        bool* did_admit = nullptr
    ) {
        auto& arena = static_cast<CudaDeviceOperations&>(ws.operations());
        // Fast path: if immutable params AND first weight are still resident, pointers
        // are valid!
        if (arena.rel_biases.count(kInklingParamsKey) && d_out_norm_
            && output_chunk_count_) {
            const auto first_key =
                matrix_key(desc_.layers[0].wq, 0, desc_.layers[0].wq.out);
            if (arena.weights.find(first_key, true) == gpu_layers_[0].wq.qs) {
                if (mtp_.ready
                    && (!arena.mtp_buffers.count(kInklingMtpWeightsKey)
                        || !arena.mtp_buffers.count(kInklingMtpParamsKey)
                        || !arena.recurrent.count(kInklingMtpStateKey))) {
                    mtp_.ready = false;
                    mtp_attempted_ = false;
                }
                if (!mtp_attempted_ && host_mtp_.present && !hybrid_mode_) {
                    ensure_mtp_weights(ws, arena, cancel, failed);
                    if (mtp_.ready && did_admit)
                        *did_admit = true;
                }
                return true;
            }
        }
        if (did_admit)
            *did_admit = true;
        mtp_attempted_ = false;
        const bool target_weights_alive =
            d_out_norm_ && output_chunk_count_
            && arena.weights.find(
                   matrix_key(desc_.layers[0].wq, 0, desc_.layers[0].wq.out), true
               ) == gpu_layers_[0].wq.qs;
        if (!target_weights_alive)
            release_mtp_resources(arena);

        // Plan full-resident vs hybrid VRAM expert placement from bank capacity.
        ws.ensure(256);
        std::array<std::size_t, G::n_phys> layer_pair_bytes{};
        std::size_t computed_non_expert =
            G::n_vocab_unpadded * desc_.output_weight.row_bytes;
        for (std::size_t i = 0; i < G::n_phys; ++i) {
            const auto& src = desc_.layers[i];
            computed_non_expert +=
                src.wq.out * src.wq.row_bytes + src.wk.out * src.wk.row_bytes
                + src.wv.out * src.wv.row_bytes + src.wo.out * src.wo.row_bytes
                + src.wgate.out * src.wgate.row_bytes
                + src.wrel.out * src.wrel.row_bytes
                + src.wsink.out * src.wsink.row_bytes
                + src.wffn_router.out * src.wffn_router.row_bytes;
            if (!src.is_swa) {
                computed_non_expert +=
                    src.wk_conv_proj.out * src.wk_conv_proj.row_bytes
                    + src.wv_conv_proj.out * src.wv_conv_proj.row_bytes;
            }
            const std::size_t gu_bytes =
                src.wffn_gate_up[0].out * src.wffn_gate_up[0].row_bytes;
            const std::size_t dn_bytes =
                src.wffn_down[0].out * src.wffn_down[0].row_bytes;
            layer_pair_bytes[i] = gu_bytes + dn_bytes;
        }
        for (std::size_t i = 0; i < G::loop_core_len; ++i) {
            const auto& src = desc_.loop_layers[i];
            for (std::size_t c = 0; c < G::loop_ctrl_count; ++c) {
                computed_non_expert +=
                    src.ctrl_down[c].out * src.ctrl_down[c].row_bytes
                    + src.ctrl_gain[c].out * src.ctrl_gain[c].row_bytes
                    + src.ctrl_forget[c].out * src.ctrl_forget[c].row_bytes;
            }
        }
        const std::size_t non_expert_bytes =
            desc_.non_expert_bytes ? desc_.non_expert_bytes : computed_non_expert;
        const auto hplan = kadan::plan_inkling_hybrid_experts(
            arena.weights.capacity(), non_expert_bytes, layer_pair_bytes
        );
        if (!hplan.feasible)
            return false;
        // Hybrid streaming requires each offloaded expert slice to fit in one
        // ping-pong staging half (8 MiB; holds all IQ4_NL and Q8_0 experts).
        if (!hplan.full_resident) {
            for (std::size_t i = 0; i < G::n_phys; ++i) {
                const auto& src = desc_.layers[i];
                const std::size_t gu_bytes =
                    src.wffn_gate_up[0].out * src.wffn_gate_up[0].row_bytes;
                const std::size_t dn_bytes =
                    src.wffn_down[0].out * src.wffn_down[0].row_bytes;
                if (gu_bytes > ScratchViews::kHybridHalfBytes
                    || dn_bytes > ScratchViews::kHybridHalfBytes)
                    return false;
            }
        }

        // 1. Admit every non-expert dense matrix and loop controller matrix first
        //    so all 48 slots' attention/control/router/output stay pinned in VRAM.
        for (std::size_t i = 0; i < G::n_phys; ++i) {
            const auto& src = desc_.layers[i];
            auto& dst = gpu_layers_[i];
            dst.is_swa = src.is_swa;
            dst.has_attn_res = src.has_attn_res;
            dst.has_exp_bias = src.has_exp_bias;
            dst.all_experts_resident = false;
            dst.resident_expert_count = 0;
            dst.gate_up_ptrs.fill(nullptr);
            dst.down_ptrs.fill(nullptr);
            if (!admit_matrix(ws, arena, src.wq, dst.wq, cancel, failed)
                || !admit_matrix(ws, arena, src.wk, dst.wk, cancel, failed)
                || !admit_matrix(ws, arena, src.wv, dst.wv, cancel, failed)
                || !admit_matrix(ws, arena, src.wo, dst.wo, cancel, failed)
                || !admit_matrix(ws, arena, src.wgate, dst.wgate, cancel, failed)
                || !admit_matrix(ws, arena, src.wrel, dst.wrel, cancel, failed)
                || !admit_matrix(ws, arena, src.wsink, dst.wsink, cancel, failed)
                || !admit_matrix(
                    ws, arena, src.wffn_router, dst.wffn_router, cancel, failed
                ))
                return false;
            if (!src.is_swa) {
                if (!admit_matrix(
                        ws, arena, src.wk_conv_proj, dst.wk_conv_proj, cancel, failed
                    )
                    || !admit_matrix(
                        ws, arena, src.wv_conv_proj, dst.wv_conv_proj, cancel, failed
                    ))
                    return false;
            }
            dst.gate_up_kind = *to_weight_kind(src.wffn_gate_up[0].encoding);
            dst.down_kind = *to_weight_kind(src.wffn_down[0].encoding);
            dst.gate_up_qs_row_bytes = soa_qs_row_bytes(G::n_embd, dst.gate_up_kind);
            dst.gate_up_scales_offset =
                soa_scales_offset(2 * G::n_ff_exp, G::n_embd, dst.gate_up_kind);
            dst.down_qs_row_bytes = soa_qs_row_bytes(G::n_ff_exp, dst.down_kind);
            dst.down_scales_offset =
                soa_scales_offset(G::n_embd, G::n_ff_exp, dst.down_kind);
        }
        for (std::size_t i = 0; i < G::loop_core_len; ++i) {
            const auto& src = desc_.loop_layers[i];
            auto& dst = gpu_loops_[i];
            for (std::size_t c = 0; c < G::loop_ctrl_count; ++c) {
                if (!admit_matrix(
                        ws, arena, src.ctrl_down[c], dst.ctrl_down[c], cancel, failed
                    )
                    || !admit_matrix(
                        ws, arena, src.ctrl_gain[c], dst.ctrl_gain[c], cancel, failed
                    )
                    || !admit_matrix(
                        ws,
                        arena,
                        src.ctrl_forget[c],
                        dst.ctrl_forget[c],
                        cancel,
                        failed
                    ))
                    return false;
            }
        }

        // 2. Admit output.weight (only unpadded rows 0..200057!) in <= 16 MiB SoA
        //    chunks before filling remaining VRAM with routed experts.
        const auto& ow = desc_.output_weight;
        output_kind_ = *to_weight_kind(ow.encoding);
        output_qs_row_bytes_ = soa_qs_row_bytes(ow.in, output_kind_);
        const std::size_t max_chunk_rows =
            std::max<std::size_t>(1, gguf_projection_staging_bytes / ow.row_bytes);
        std::vector<OutputChunkDesc> host_chunks;
        for (std::size_t first = 0; first < G::n_vocab_unpadded;
             first += max_chunk_rows) {
            const std::size_t count =
                std::min(max_chunk_rows, G::n_vocab_unpadded - first);
            const auto* ptr =
                admit_chunk(ws, arena, ow, first, count, output_kind_, cancel, failed);
            if (!ptr)
                return false;
            const __half* scales =
                (output_kind_ == kWKindF32)
                    ? nullptr
                    : reinterpret_cast<const __half*>(
                          ptr + soa_scales_offset(count, ow.in, output_kind_)
                      );
            host_chunks.push_back({ptr, scales, unsigned(first), unsigned(count)});
        }
        require(host_chunks.size() <= kMaxOutputChunks, "inkling_gpu_output_chunks");
        output_chunk_count_ = unsigned(host_chunks.size());

        // 2b. Admit routed expert pairs in priority order (looped core 6..17 first,
        //     then prelude 0..5 and coda 18..23). On 24+ GiB GPUs all 3,072 experts
        //     are admitted (`hybrid_mode_ == false`); on 16 GiB GPUs all 12 looped
        //     layers + as many prelude/coda layers as physically fit stay in VRAM.
        std::array<std::size_t, G::n_phys> admit_order{};
        {
            std::size_t pos = 0;
            for (std::size_t ip = G::loop_start; ip < G::loop_end; ++ip)
                admit_order[pos++] = ip;
            for (std::size_t ip = 0; ip < G::loop_start; ++ip)
                admit_order[pos++] = ip;
            for (std::size_t ip = G::loop_end; ip < G::n_phys; ++ip)
                admit_order[pos++] = ip;
        }
        bool vram_full = false;
        bool all_layers_resident = true;
        for (const std::size_t ip : admit_order) {
            const auto& src = desc_.layers[ip];
            auto& dst = gpu_layers_[ip];
            const std::size_t target_count =
                vram_full ? 0 : hplan.layer_resident_experts[ip];
            std::size_t admitted = 0;
            for (std::size_t e = 0; e < target_count; ++e) {
                MatrixRef gu_ref, dn_ref;
                if (!admit_matrix(
                        ws, arena, src.wffn_gate_up[e], gu_ref, cancel, failed
                    )) {
                    vram_full = true;
                    break;
                }
                if (!admit_matrix(
                        ws, arena, src.wffn_down[e], dn_ref, cancel, failed
                    )) {
                    const std::array<kadan::WeightIdentity, 1> unpaired{
                        src.wffn_gate_up[e].identity
                    };
                    arena.weights.release_sources(unpaired);
                    vram_full = true;
                    break;
                }
                dst.gate_up_ptrs[e] = gu_ref.qs;
                dst.down_ptrs[e] = dn_ref.qs;
                ++admitted;
            }
            dst.resident_expert_count = unsigned(admitted);
            dst.all_experts_resident = (admitted == G::n_experts);
            if (!dst.all_experts_resident)
                all_layers_resident = false;
        }
        hybrid_mode_ = !all_layers_resident;
        alias_moe_act_ = true;
        for (std::size_t i = 0; i < G::n_phys; ++i) {
            if (gpu_layers_[i].down_kind == kWKindF32) {
                alias_moe_act_ = false;
                break;
            }
        }
        if (hybrid_mode_) {
            // Confirm hybrid staging fits if physical VRAM ran tighter than planned.
            for (std::size_t i = 0; i < G::n_phys; ++i) {
                if (gpu_layers_[i].all_experts_resident)
                    continue;
                const auto& src = desc_.layers[i];
                if (src.wffn_gate_up[0].out * src.wffn_gate_up[0].row_bytes
                        > ScratchViews::kHybridHalfBytes
                    || src.wffn_down[0].out * src.wffn_down[0].row_bytes
                           > ScratchViews::kHybridHalfBytes)
                    return false;
            }
        }

        // 3. Upload 24 per-layer relative-position bias tables (shared key space
        // 0..23).
        for (std::size_t i = 0; i < G::n_phys; ++i) {
            const float* rb = arena.rel_bias(i, host_layers_[i].attn_rel_bias);
            if (!rb)
                return false;
            gpu_layers_[i].attn_rel_bias = rb;
        }

        // 4. Pack all small F32 layer params + pointer tables + output chunk
        // descriptors
        //    into one flat float-aligned blob stored in
        //    arena.rel_biases[kInklingParamsKey].
        std::vector<float> blob;
        blob.reserve(600000);
        auto append_floats = [&](const std::vector<float>& vec) -> std::size_t {
            if (vec.empty())
                return ~std::size_t(0);
            while (blob.size() % 4 != 0)
                blob.push_back(0.0f);
            const std::size_t off = blob.size();
            blob.insert(blob.end(), vec.begin(), vec.end());
            return off;
        };
        auto append_raw = [&](const void* src_ptr, std::size_t bytes) -> std::size_t {
            while (blob.size() % 4 != 0)
                blob.push_back(0.0f);
            const std::size_t off = blob.size();
            const std::size_t n_floats = (bytes + sizeof(float) - 1) / sizeof(float);
            blob.resize(off + n_floats, 0.0f);
            std::memcpy(blob.data() + off, src_ptr, bytes);
            return off;
        };

        const auto off_out_norm = append_floats(out_norm_);
        const auto off_out_res_q = append_floats(out_res_query_);

        struct LayerOffsets {
            std::size_t attn_norm, q_norm, k_norm, v_norm, q_clip, rel_clip;
            std::size_t k_conv[G::n_conv], v_conv[G::n_conv], ap_conv[G::n_conv],
                fp_conv[G::n_conv];
            std::size_t attn_res_q, ffn_res_q, ffn_norm, exp_bias;
            std::size_t gu_ptrs, dn_ptrs;
        };

        std::array<LayerOffsets, G::n_phys> loffs{};
        for (std::size_t i = 0; i < G::n_phys; ++i) {
            const auto& hl = host_layers_[i];
            auto& o = loffs[i];
            o.attn_norm = append_floats(hl.attn_norm);
            o.q_norm = append_floats(hl.attn_q_inp_norm);
            o.k_norm = append_floats(hl.attn_k_inp_norm);
            o.v_norm = append_floats(hl.attn_v_inp_norm);
            o.q_clip = append_floats(hl.attn_q_clip);
            o.rel_clip = append_floats(hl.attn_rel_clip);
            for (std::size_t k = 0; k < G::n_conv; ++k) {
                o.k_conv[k] = append_floats(hl.attn_k_conv[k]);
                o.v_conv[k] = append_floats(hl.attn_v_conv[k]);
                o.ap_conv[k] = append_floats(hl.attn_post_conv[k]);
                o.fp_conv[k] = append_floats(hl.ffn_post_conv[k]);
            }
            o.attn_res_q = append_floats(hl.attn_res_query);
            o.ffn_res_q = append_floats(hl.ffn_res_query);
            o.ffn_norm = append_floats(hl.ffn_norm);
            o.exp_bias = append_floats(hl.ffn_exp_probs_b);
            o.gu_ptrs = append_raw(
                gpu_layers_[i].gate_up_ptrs.data(),
                gpu_layers_[i].gate_up_ptrs.size() * sizeof(const unsigned char*)
            );
            o.dn_ptrs = append_raw(
                gpu_layers_[i].down_ptrs.data(),
                gpu_layers_[i].down_ptrs.size() * sizeof(const unsigned char*)
            );
        }
        std::array<std::size_t, G::loop_core_len> loop_msg_offs{};
        for (std::size_t i = 0; i < G::loop_core_len; ++i)
            loop_msg_offs[i] = append_floats(host_loops_[i].msg_query);
        const auto off_chunks = append_raw(
            host_chunks.data(), host_chunks.size() * sizeof(OutputChunkDesc)
        );

        const float* base = arena.rel_bias(kInklingParamsKey, blob);
        if (!base)
            return false;
        auto ptr_at = [&](std::size_t off) -> const float* {
            return off == ~std::size_t(0) ? nullptr : (base + off);
        };
        d_out_norm_ = ptr_at(off_out_norm);
        d_out_res_query_ = ptr_at(off_out_res_q);
        for (std::size_t i = 0; i < G::n_phys; ++i) {
            auto& gl = gpu_layers_[i];
            const auto& o = loffs[i];
            gl.attn_norm = ptr_at(o.attn_norm);
            gl.attn_q_inp_norm = ptr_at(o.q_norm);
            gl.attn_k_inp_norm = ptr_at(o.k_norm);
            gl.attn_v_inp_norm = ptr_at(o.v_norm);
            gl.attn_q_clip = ptr_at(o.q_clip);
            gl.attn_rel_clip = ptr_at(o.rel_clip);
            for (std::size_t k = 0; k < G::n_conv; ++k) {
                gl.attn_k_conv[k] = ptr_at(o.k_conv[k]);
                gl.attn_v_conv[k] = ptr_at(o.v_conv[k]);
                gl.attn_post_conv[k] = ptr_at(o.ap_conv[k]);
                gl.ffn_post_conv[k] = ptr_at(o.fp_conv[k]);
            }
            gl.attn_res_query = ptr_at(o.attn_res_q);
            gl.ffn_res_query = ptr_at(o.ffn_res_q);
            gl.ffn_norm = ptr_at(o.ffn_norm);
            gl.ffn_exp_probs_b = ptr_at(o.exp_bias);
            gl.d_gate_up_ptrs =
                reinterpret_cast<const unsigned char* const*>(base + o.gu_ptrs);
            gl.d_down_ptrs =
                reinterpret_cast<const unsigned char* const*>(base + o.dn_ptrs);
        }
        for (std::size_t i = 0; i < G::loop_core_len; ++i)
            gpu_loops_[i].msg_query = ptr_at(loop_msg_offs[i]);
        d_output_chunks_ = reinterpret_cast<const OutputChunkDesc*>(base + off_chunks);
        arena.invalidate_inkling_graph();
        if (host_mtp_.present && !hybrid_mode_)
            ensure_mtp_weights(ws, arena, cancel, failed);
        return true;
    }

    void ensure_mtp_weights(
        DeviceWorkspace& ws,
        CudaDeviceOperations& arena,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed
    ) {
        mtp_attempted_ = true;
        if (!host_mtp_.present || !desc_.mtp || !desc_.mtp->read_raw_bf16
            || hybrid_mode_) {
            release_mtp_resources(arena);
            return;
        }
        const bool q8 = host_mtp_.quantize_q8;
        // Fast path: weights and F32 params persisted across release_mirrors().
        // Only re-allocate the 28 KB f_rnn recurrent state and mark ready!
        if (arena.mtp_buffers.count(kInklingMtpWeightsKey) != 0
            && arena.mtp_buffers.count(kInklingMtpParamsKey) != 0
            && mtp_.d_markov_w2_qs != nullptr && mtp_.quantize_q8 == q8) {
            const std::size_t state_floats = (1u + G::n_gpu_boundary_slots) * M::n_embd;
            auto* srec = arena.recurrent_state(kInklingMtpStateKey, state_floats, true);
            if (!srec || !srec->data) {
                release_mtp_resources(arena);
                return;
            }
            mtp_.d_f_rnn_last = srec->data;
            for (unsigned bi = 0; bi < G::n_gpu_boundary_slots; ++bi) {
                mtp_.d_f_rnn_boundary[bi] = srec->data + (1u + bi) * M::n_embd;
                mtp_.boundary_valid[bi] = false;
                mtp_.boundary_tokens[bi] = 0;
            }
            mtp_.valid_tokens = ~std::size_t(0);
            mtp_.ready = true;
            return;
        }
        if (!kadan::inkling_mtp_should_admit(
                arena.spare_vram_bytes(), desc_.context, hybrid_mode_, q8
            )) {
            release_mtp_resources(arena);
            return;
        }

        // 1. Plan single contiguous device allocation for all MTP linear weights,
        //    markov_w1, rnn_proj, and folded markov_w2 + bias.
        Layout wl;
        auto mat_bytes = [&](std::size_t out_dim, std::size_t in_dim, bool is_q8) {
            if (is_q8)
                return out_dim * (in_dim / 32u) * 34u;
            return out_dim * in_dim * sizeof(std::uint16_t);
        };

        struct LayerWeightOffs {
            std::size_t wq, wk, wv, wo, wk_ctx, wv_ctx, wgate, wup, wdown;
        };

        std::array<LayerWeightOffs, M::n_layers> loffs{};
        for (std::size_t il = 0; il < M::n_layers; ++il) {
            auto& o = loffs[il];
            o.wq = wl.add(mat_bytes(M::n_embd_q, M::n_embd, q8));
            o.wk = wl.add(mat_bytes(M::n_embd_k_gqa, M::n_embd, q8));
            o.wv = wl.add(mat_bytes(M::n_embd_k_gqa, M::n_embd, q8));
            o.wo = wl.add(mat_bytes(M::n_embd, M::n_embd_q, q8));
            o.wk_ctx = wl.add(mat_bytes(M::n_embd_k_gqa, M::n_embd, q8));
            o.wv_ctx = wl.add(mat_bytes(M::n_embd_k_gqa, M::n_embd, q8));
            o.wgate = wl.add(mat_bytes(M::n_ff, M::n_embd, q8));
            o.wup = wl.add(mat_bytes(M::n_ff, M::n_embd, q8));
            o.wdown = wl.add(mat_bytes(M::n_embd, M::n_ff, q8));
        }
        const auto off_w1 =
            wl.add(M::n_vocab_unpadded * M::markov_rank * sizeof(std::uint16_t));
        const auto off_rnn =
            wl.add(M::rnn_out_dim * M::rnn_in_dim * sizeof(std::uint16_t));
        const auto off_w2_qs = wl.add(
            q8 ? (M::n_vocab_unpadded * M::markov_rank)
               : (M::n_vocab_unpadded * M::markov_rank * sizeof(std::uint16_t))
        );
        const auto off_w2_sc =
            q8 ? wl.add(M::n_vocab_unpadded * (M::markov_rank / 32u) * sizeof(__half))
               : 0u;
        const auto off_w2_b = wl.add(M::n_vocab_unpadded * sizeof(float));

        auto& wrec = arena.mtp_buffers[kInklingMtpWeightsKey];
        arena.release_recurrent(wrec);
        if (!arena.admit_state(wl.bytes, wrec.data, wrec.reservation)) {
            arena.mtp_buffers.erase(kInklingMtpWeightsKey);
            release_mtp_resources(arena);
            return;
        }
        wrec.floats = wl.bytes / sizeof(float);
        auto* wbase = reinterpret_cast<unsigned char*>(wrec.data);

        // 2. Pack small F32 norms / mask_embed / rnn_proj_bias into
        // kInklingMtpParamsKey.
        std::vector<float> pblob;
        pblob.reserve(40000);
        auto append_f = [&](const std::vector<float>& vec) -> std::size_t {
            while (pblob.size() % 4 != 0)
                pblob.push_back(0.0f);
            const std::size_t off = pblob.size();
            pblob.insert(pblob.end(), vec.begin(), vec.end());
            return off;
        };
        const auto p_mask = append_f(host_mtp_.mask_embed);
        const auto p_norm = append_f(host_mtp_.norm_weight);
        const auto p_mdfl = append_f(host_mtp_.markov_dflare_norm);
        const auto p_rnnb = append_f(host_mtp_.rnn_proj_bias);

        struct LayerParamOffs {
            std::size_t dflare, in_ln, post_ln, qn, kn, knc;
        };

        std::array<LayerParamOffs, M::n_layers> p_loffs{};
        for (std::size_t il = 0; il < M::n_layers; ++il) {
            const auto& hl = host_mtp_.layers[il];
            auto& po = p_loffs[il];
            po.dflare = append_f(hl.dflare_norm);
            po.in_ln = append_f(hl.input_layernorm);
            po.post_ln = append_f(hl.post_attention_layernorm);
            po.qn = append_f(hl.q_norm);
            po.kn = append_f(hl.k_norm);
            po.knc = append_f(hl.k_norm_ctx);
        }
        auto& prec = arena.mtp_buffers[kInklingMtpParamsKey];
        arena.release_recurrent(prec);
        if (!arena.admit_state(
                pblob.size() * sizeof(float), prec.data, prec.reservation
            )) {
            arena.mtp_buffers.erase(kInklingMtpParamsKey);
            release_mtp_resources(arena);
            return;
        }
        prec.floats = pblob.size();
        checked(
            cuda_trace::copy(
                prec.data,
                pblob.data(),
                pblob.size() * sizeof(float),
                cudaMemcpyHostToDevice
            )
        );
        const float* pbase = prec.data;

        // 3. Allocate persistent f_rnn state + 2 boundary f_rnn slots.
        const std::size_t state_floats = (1u + G::n_gpu_boundary_slots) * M::n_embd;
        auto* srec = arena.recurrent_state(kInklingMtpStateKey, state_floats, true);
        if (!srec || !srec->data) {
            release_mtp_resources(arena);
            return;
        }

        try {
            // 4. Stream BF16 tensors from mtp.safetensors in <= 16 MiB chunks,
            //    validating finiteness and (when q8) quantizing to SoA Q8_0 on GPU.
            Layout sl;
            const auto off_status = sl.add(sizeof(unsigned));
            const auto off_stage = sl.add(gguf_projection_staging_bytes);
            if (sl.bytes > arena.scratch_limit) {
                release_mtp_resources(arena);
                return;
            }
            ws.ensure(sl.bytes);
            auto* d_status = arena.at<unsigned>(off_status);
            auto* d_stage = arena.at<std::uint16_t>(off_stage);
            checked(cudaMemsetAsync(d_status, 0, sizeof(unsigned), cudaStreamLegacy));

            auto stream_tensor = [&](std::string_view name,
                                     unsigned char* dst_bytes,
                                     std::size_t out_dim,
                                     std::size_t in_dim,
                                     bool quantize) {
                const std::size_t bf16_row = in_dim * sizeof(std::uint16_t);
                const std::size_t max_rows =
                    std::max<std::size_t>(1u, gguf_projection_staging_bytes / bf16_row);
                auto* dst_scales =
                    quantize ? reinterpret_cast<__half*>(dst_bytes + out_dim * in_dim)
                             : nullptr;
                for (std::size_t r0 = 0; r0 < out_dim; r0 += max_rows) {
                    stop(cancel, failed);
                    const std::size_t rc = std::min(max_rows, out_dim - r0);
                    const std::size_t chunk_bytes = rc * bf16_row;
                    auto host_buf = ws.host_staging(chunk_bytes);
                    desc_.mtp->read_raw_bf16(name, r0 * bf16_row, host_buf);
                    stop(cancel, failed);
                    if (quantize) {
                        checked(
                            cuda_trace::copy(
                                d_stage,
                                host_buf.data(),
                                chunk_bytes,
                                cudaMemcpyHostToDevice
                            )
                        );
                        const std::size_t blocks = (rc * in_dim) / 32u;
                        mtp_bf16_to_q8_soa_validate_kernel<<<
                            unsigned((blocks + 7u) / 8u),
                            256>>>(
                            d_stage,
                            dst_bytes + r0 * in_dim,
                            dst_scales + r0 * (in_dim / 32u),
                            blocks,
                            d_status
                        );
                    } else {
                        auto* dst_bf16 =
                            reinterpret_cast<std::uint16_t*>(dst_bytes + r0 * bf16_row);
                        checked(
                            cuda_trace::copy(
                                dst_bf16,
                                host_buf.data(),
                                chunk_bytes,
                                cudaMemcpyHostToDevice
                            )
                        );
                        const std::size_t elems = rc * in_dim;
                        mtp_bf16_validate_kernel<<<
                            unsigned((elems + 255u) / 256u),
                            256>>>(dst_bf16, elems, d_status);
                    }
                    checked(cudaGetLastError());
                }
            };

            auto bind_mat = [&](std::size_t off,
                                std::size_t out_dim,
                                std::size_t in_dim,
                                MatrixRef& out_q8,
                                const std::uint16_t*& out_bf16) {
                auto* ptr = wbase + off;
                if (q8) {
                    out_q8 = {
                        ptr,
                        reinterpret_cast<const __half*>(ptr + out_dim * in_dim),
                        in_dim,
                        unsigned(in_dim),
                        unsigned(out_dim),
                        kWKindQ8_0
                    };
                    out_bf16 = nullptr;
                } else {
                    out_q8 = {};
                    out_bf16 = reinterpret_cast<const std::uint16_t*>(ptr);
                }
            };

            for (std::size_t il = 0; il < M::n_layers; ++il) {
                const std::string pfx = "layers." + std::to_string(il) + ".";
                const auto& o = loffs[il];
                auto& dl = mtp_.layers[il];
                stream_tensor(
                    pfx + "self_attn.q_proj.weight",
                    wbase + o.wq,
                    M::n_embd_q,
                    M::n_embd,
                    q8
                );
                stream_tensor(
                    pfx + "self_attn.k_proj.weight",
                    wbase + o.wk,
                    M::n_embd_k_gqa,
                    M::n_embd,
                    q8
                );
                stream_tensor(
                    pfx + "self_attn.v_proj.weight",
                    wbase + o.wv,
                    M::n_embd_k_gqa,
                    M::n_embd,
                    q8
                );
                stream_tensor(
                    pfx + "self_attn.o_proj.weight",
                    wbase + o.wo,
                    M::n_embd,
                    M::n_embd_q,
                    q8
                );
                stream_tensor(
                    pfx + "self_attn.k_proj_ctx.weight",
                    wbase + o.wk_ctx,
                    M::n_embd_k_gqa,
                    M::n_embd,
                    q8
                );
                stream_tensor(
                    pfx + "self_attn.v_proj_ctx.weight",
                    wbase + o.wv_ctx,
                    M::n_embd_k_gqa,
                    M::n_embd,
                    q8
                );
                stream_tensor(
                    pfx + "mlp.gate_proj.weight",
                    wbase + o.wgate,
                    M::n_ff,
                    M::n_embd,
                    q8
                );
                stream_tensor(
                    pfx + "mlp.up_proj.weight", wbase + o.wup, M::n_ff, M::n_embd, q8
                );
                stream_tensor(
                    pfx + "mlp.down_proj.weight",
                    wbase + o.wdown,
                    M::n_embd,
                    M::n_ff,
                    q8
                );

                bind_mat(o.wq, M::n_embd_q, M::n_embd, dl.wq_q8, dl.wq_bf16);
                bind_mat(o.wk, M::n_embd_k_gqa, M::n_embd, dl.wk_q8, dl.wk_bf16);
                bind_mat(o.wv, M::n_embd_k_gqa, M::n_embd, dl.wv_q8, dl.wv_bf16);
                bind_mat(o.wo, M::n_embd, M::n_embd_q, dl.wo_q8, dl.wo_bf16);
                bind_mat(
                    o.wk_ctx, M::n_embd_k_gqa, M::n_embd, dl.wk_ctx_q8, dl.wk_ctx_bf16
                );
                bind_mat(
                    o.wv_ctx, M::n_embd_k_gqa, M::n_embd, dl.wv_ctx_q8, dl.wv_ctx_bf16
                );
                bind_mat(o.wgate, M::n_ff, M::n_embd, dl.wgate_q8, dl.wgate_bf16);
                bind_mat(o.wup, M::n_ff, M::n_embd, dl.wup_q8, dl.wup_bf16);
                bind_mat(o.wdown, M::n_embd, M::n_ff, dl.wdown_q8, dl.wdown_bf16);
            }

            stream_tensor(
                "markov_head.markov_w1.weight",
                wbase + off_w1,
                M::n_vocab_unpadded,
                M::markov_rank,
                false
            );
            stream_tensor(
                "markov_head.rnn_proj.weight",
                wbase + off_rnn,
                M::rnn_out_dim,
                M::rnn_in_dim,
                false
            );

            unsigned invalid = 0u;
            checked(
                cuda_trace::copy(
                    &invalid, d_status, sizeof(invalid), cudaMemcpyDeviceToHost
                )
            );
            require(!invalid, "h3_cuda_nonfinite_weight");

            // 5. Fold `markov_w2 = output.weight @ hidden_out.weight` and
            //    `markov_w2_b = output.weight @ hidden_out.bias` in row chunks on GPU.
            std::size_t fold_chunk = 4096u;
            auto plan_fold = [&](std::size_t cr) {
                Layout fl;
                const auto f_st = fl.add(sizeof(unsigned));
                const auto f_hw = fl.add(M::n_embd * M::markov_rank * sizeof(float));
                const auto f_hb = fl.add(M::n_embd * sizeof(float));
                const auto f_un = fl.add(cr * M::n_embd * sizeof(float));
                const auto f_w2 = fl.add(cr * M::markov_rank * sizeof(float));
                const auto f_ws = fl.add(kBlasWorkspaceBytes);
                return std::tuple{fl.bytes, f_st, f_hw, f_hb, f_un, f_w2, f_ws};
            };
            auto [f_bytes, f_st, f_hw, f_hb, f_un, f_w2, f_ws] = plan_fold(fold_chunk);
            while (fold_chunk > 256u && f_bytes > arena.scratch_limit) {
                fold_chunk /= 2u;
                std::tie(f_bytes, f_st, f_hw, f_hb, f_un, f_w2, f_ws) =
                    plan_fold(fold_chunk);
            }
            if (f_bytes > arena.scratch_limit) {
                release_mtp_resources(arena);
                return;
            }
            ws.ensure(f_bytes);
            auto* d_fst = arena.at<unsigned>(f_st);
            auto* d_hw = arena.at<float>(f_hw);
            auto* d_hb = arena.at<float>(f_hb);
            auto* d_un = arena.at<float>(f_un);
            auto* d_w2_tmp = arena.at<float>(f_w2);
            auto* d_fws = arena.at<void>(f_ws);
            checked(cudaMemsetAsync(d_fst, 0, sizeof(unsigned), cudaStreamLegacy));
            checked(
                cuda_trace::copy(
                    d_hw,
                    host_mtp_.hidden_out_weight.data(),
                    host_mtp_.hidden_out_weight.size() * sizeof(float),
                    cudaMemcpyHostToDevice
                )
            );
            checked(
                cuda_trace::copy(
                    d_hb,
                    host_mtp_.hidden_out_bias.data(),
                    host_mtp_.hidden_out_bias.size() * sizeof(float),
                    cudaMemcpyHostToDevice
                )
            );

            struct FoldBlasGuard {
                cublasHandle_t h = nullptr;
                cublasMath_t prev = CUBLAS_PEDANTIC_MATH;

                FoldBlasGuard(cublasHandle_t handle, void* ws_ptr) : h(handle) {
                    checked(cublasGetMathMode(h, &prev));
                    checked(cublasSetStream(h, cudaStreamLegacy));
                    checked(cublasSetWorkspace(h, ws_ptr, kBlasWorkspaceBytes));
                    checked(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));
                }

                ~FoldBlasGuard() {
                    if (h)
                        cublasSetMathMode(h, prev);
                }
            } blas_guard(arena.blas, d_fws);

            auto* dst_w2_qs = wbase + off_w2_qs;
            auto* dst_w2_sc =
                q8 ? reinterpret_cast<__half*>(wbase + off_w2_sc) : nullptr;
            auto* dst_w2_b = reinterpret_cast<float*>(wbase + off_w2_b);
            const float one = 1.0f, zero = 0.0f;

            for (std::size_t r0 = 0; r0 < M::n_vocab_unpadded; r0 += fold_chunk) {
                stop(cancel, failed);
                const std::size_t rc = std::min(fold_chunk, M::n_vocab_unpadded - r0);
                const std::size_t total_blocks = rc * (M::n_embd / 32u);
                const unsigned grid = unsigned((total_blocks + 7u) / 8u);
                if (output_kind_ == kWKindF32) {
                    mtp_dequant_output_slice_f32_kernel<kWKindF32><<<grid, 256>>>(
                        d_output_chunks_,
                        output_chunk_count_,
                        output_qs_row_bytes_,
                        unsigned(r0),
                        unsigned(rc),
                        d_un
                    );
                } else if (output_kind_ == kWKindQ8_0) {
                    mtp_dequant_output_slice_f32_kernel<kWKindQ8_0><<<grid, 256>>>(
                        d_output_chunks_,
                        output_chunk_count_,
                        output_qs_row_bytes_,
                        unsigned(r0),
                        unsigned(rc),
                        d_un
                    );
                } else {
                    mtp_dequant_output_slice_f32_kernel<kWKindIQ4_NL><<<grid, 256>>>(
                        d_output_chunks_,
                        output_chunk_count_,
                        output_qs_row_bytes_,
                        unsigned(r0),
                        unsigned(rc),
                        d_un
                    );
                }
                checked(cudaGetLastError());

                // Row-major C[rc, 256] = unembed[rc, 2304] @ hidden_out_w[2304, 256]
                checked(cublasSgemm(
                    arena.blas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    int(M::markov_rank),
                    int(rc),
                    int(M::n_embd),
                    &one,
                    d_hw,
                    int(M::markov_rank),
                    d_un,
                    int(M::n_embd),
                    &zero,
                    d_w2_tmp,
                    int(M::markov_rank)
                ));
                // bias[rc] = unembed[rc, 2304] @ hidden_out_b[2304]
                checked(cublasSgemv(
                    arena.blas,
                    CUBLAS_OP_T,
                    int(M::n_embd),
                    int(rc),
                    &one,
                    d_un,
                    int(M::n_embd),
                    d_hb,
                    1,
                    &zero,
                    dst_w2_b + r0,
                    1
                ));

                if (q8) {
                    const std::size_t w2_blocks = rc * (M::markov_rank / 32u);
                    mtp_f32_to_q8_soa_validate_kernel<<<
                        unsigned((w2_blocks + 7u) / 8u),
                        256>>>(
                        d_w2_tmp,
                        dst_w2_qs + r0 * M::markov_rank,
                        dst_w2_sc + r0 * (M::markov_rank / 32u),
                        w2_blocks,
                        d_fst
                    );
                } else {
                    const std::size_t elems = rc * M::markov_rank;
                    mtp_f32_to_bf16_validate_kernel<<<
                        unsigned((elems + 255u) / 256u),
                        256>>>(
                        d_w2_tmp,
                        reinterpret_cast<std::uint16_t*>(dst_w2_qs)
                            + r0 * M::markov_rank,
                        elems,
                        d_fst
                    );
                }
                checked(cudaGetLastError());
            }

            checked(
                cuda_trace::copy(
                    &invalid, d_fst, sizeof(invalid), cudaMemcpyDeviceToHost
                )
            );
            require(!invalid, "h3_cuda_nonfinite_weight");

            // 6. Bind runtime descriptors.
            mtp_.quantize_q8 = q8;
            mtp_.max_draft_tokens = host_mtp_.max_draft_tokens;
            mtp_.fuse_alpha = host_mtp_.fuse_alpha;
            mtp_.d_mask_embed = pbase + p_mask;
            mtp_.d_norm_weight = pbase + p_norm;
            mtp_.d_markov_dflare_norm = pbase + p_mdfl;
            mtp_.d_rnn_proj_bias = pbase + p_rnnb;
            for (std::size_t il = 0; il < M::n_layers; ++il) {
                auto& dl = mtp_.layers[il];
                const auto& po = p_loffs[il];
                dl.dflare_norm = pbase + po.dflare;
                dl.input_layernorm = pbase + po.in_ln;
                dl.post_attention_layernorm = pbase + po.post_ln;
                dl.q_norm = pbase + po.qn;
                dl.k_norm = pbase + po.kn;
                dl.k_norm_ctx = pbase + po.knc;
            }
            mtp_.d_markov_w1_bf16 =
                reinterpret_cast<const std::uint16_t*>(wbase + off_w1);
            mtp_.d_rnn_proj_bf16 =
                reinterpret_cast<const std::uint16_t*>(wbase + off_rnn);
            mtp_.d_markov_w2_qs = dst_w2_qs;
            mtp_.d_markov_w2_scales = dst_w2_sc;
            mtp_.d_markov_w2_bias = dst_w2_b;
            mtp_.d_f_rnn_last = srec->data;
            for (unsigned bi = 0; bi < G::n_gpu_boundary_slots; ++bi) {
                mtp_.d_f_rnn_boundary[bi] = srec->data + (1u + bi) * M::n_embd;
                mtp_.boundary_valid[bi] = false;
                mtp_.boundary_tokens[bi] = 0;
            }
            mtp_.valid_tokens = ~std::size_t(0);
            mtp_.ready = true;
        } catch (...) {
            release_mtp_resources(arena);
            throw;
        }
    }

    bool ensure_mtp_kv_mirrors(
        CudaDeviceOperations& arena, std::size_t need_full_pos, bool* legacy_dirty
    ) {
        if (!mtp_.ready)
            return false;
        for (std::size_t il = 0; il < M::n_layers; ++il) {
            const bool is_swa = M::is_swa_layer(il);
            const std::size_t ring_cap = M::layer_ring_capacity(il, desc_.context);
            const std::size_t need_pos =
                is_swa ? ring_cap : std::min(desc_.context, need_full_pos);
            const std::uint64_t key = kInklingMtpKvKeyBase + il;
            const std::size_t old_cap =
                arena.mirrors.count(key) ? arena.mirrors[key].capacity : 0;
            if (old_cap < need_pos)
                arena.sync_inkling_stream();
            auto* m = arena.mirror(key, need_pos, M::n_embd_k_gqa, true, ring_cap);
            if (!m) {
                release_mtp_resources(arena);
                return false;
            }
            if (m->capacity != old_cap && legacy_dirty)
                *legacy_dirty = true;
        }
        return true;
    }

    void project_mtp_matrix(
        const MatrixRef& m_q8,
        const std::uint16_t* w_bf16,
        const float* x_f32,
        const Q8Block* x_q8,
        float* out,
        unsigned in_dim,
        unsigned out_dim,
        unsigned rows,
        cudaStream_t stream
    ) const {
        if (mtp_.quantize_q8) {
            if (rows >= 16u)
                launch_dense_mma_q8(m_q8, x_q8, out, rows, stream);
            else
                launch_matvec_dp4a(m_q8, x_q8, x_f32, out, rows, stream);
        } else {
            const unsigned grid = (out_dim + 3u) / 4u;
            for (unsigned r0 = 0u; r0 < rows; r0 += 8u) {
                const unsigned rc = std::min(8u, rows - r0);
                const float* xr = x_f32 + std::size_t(r0) * in_dim;
                float* out_r = out + std::size_t(r0) * out_dim;
                if (rc == 1u) {
                    mtp_matvec_bf16_kernel<1u><<<grid, 128, 0, stream>>>(
                        w_bf16, nullptr, xr, out_r, in_dim, out_dim, 1u
                    );
                } else if (rc <= 4u) {
                    mtp_matvec_bf16_kernel<4u><<<grid, 128, 0, stream>>>(
                        w_bf16, nullptr, xr, out_r, in_dim, out_dim, rc
                    );
                } else {
                    mtp_matvec_bf16_kernel<8u><<<grid, 128, 0, stream>>>(
                        w_bf16, nullptr, xr, out_r, in_dim, out_dim, rc
                    );
                }
                checked(cudaGetLastError());
            }
        }
    }

    void inject_mtp_context(
        CudaDeviceOperations& arena,
        cudaStream_t stream,
        const ScratchViews& sv,
        float* const taps[4],
        std::size_t rows,
        std::size_t base_pos,
        bool update_f_rnn
    ) {
        if (!mtp_.ready || rows == 0u)
            return;
        for (std::size_t il = 0; il < M::n_layers; ++il) {
            const auto& alpha = mtp_.fuse_alpha[il];
            const auto& ml = mtp_.layers[il];
            mtp_fuse_rmsnorm_kernel<<<unsigned(rows), 256, 0, stream>>>(
                taps[0],
                taps[1],
                taps[2],
                taps[3],
                alpha[0],
                alpha[1],
                alpha[2],
                alpha[3],
                ml.dflare_norm,
                sv.inputs[0],
                mtp_.quantize_q8 ? sv.x_q8 : nullptr,
                0u
            );
            checked(cudaGetLastError());

            project_mtp_matrix(
                ml.wk_ctx_q8,
                ml.wk_ctx_bf16,
                sv.inputs[0],
                sv.x_q8,
                sv.k_raw,
                unsigned(M::n_embd),
                unsigned(M::n_embd_k_gqa),
                unsigned(rows),
                stream
            );
            project_mtp_matrix(
                ml.wv_ctx_q8,
                ml.wv_ctx_bf16,
                sv.inputs[0],
                sv.x_q8,
                sv.v_raw,
                unsigned(M::n_embd),
                unsigned(M::n_embd_k_gqa),
                unsigned(rows),
                stream
            );

            auto& km = arena.mirrors.at(kInklingMtpKvKeyBase + il);
            auto* dst_k = reinterpret_cast<__half*>(km.data);
            auto* dst_v = dst_k + km.capacity * M::n_embd_k_gqa;
            mtp_ctx_kv_norm_rope_store_kernel<<<
                dim3(unsigned(M::n_kv_heads), unsigned(rows)),
                unsigned(M::head_dim),
                0,
                stream>>>(
                sv.k_raw,
                sv.v_raw,
                ml.k_norm_ctx,
                unsigned(base_pos),
                M::is_swa_layer(il),
                unsigned(km.capacity),
                dst_k,
                dst_v
            );
            checked(cudaGetLastError());
            km.valid = base_pos + rows;
        }
        if (update_f_rnn && mtp_.d_f_rnn_last) {
            const auto& alpha = mtp_.fuse_alpha[M::n_layers];
            mtp_fuse_rmsnorm_kernel<<<1u, 256, 0, stream>>>(
                taps[0],
                taps[1],
                taps[2],
                taps[3],
                alpha[0],
                alpha[1],
                alpha[2],
                alpha[3],
                mtp_.d_markov_dflare_norm,
                mtp_.d_f_rnn_last,
                nullptr,
                unsigned(rows - 1u)
            );
            checked(cudaGetLastError());
        }
        mtp_.valid_tokens = base_pos + rows;
    }

    CudaDeviceOperations::Recurrent* ensure_conv_state(CudaDeviceOperations& arena) {
        const std::size_t floats = G::n_slots * G::n_conv_hist * G::n_conv_channels;
        if (auto* existing = arena.recurrent_state(kInklingConvKey, floats, false))
            return existing;
        arena.invalidate_inkling_graph();
        return arena.recurrent_state(kInklingConvKey, floats, true);
    }

    CudaDeviceOperations::Recurrent* ensure_step_params(CudaDeviceOperations& arena) {
        constexpr std::size_t floats = 16;  // 64 bytes
        if (auto* existing = arena.recurrent_state(kInklingStepKey, floats, false))
            return existing;
        arena.invalidate_inkling_graph();
        return arena.recurrent_state(kInklingStepKey, floats, true);
    }

    // Projects `x_f32` ([rows, m.in]) -> `out` ([rows, m.out]).
    // When rows >= 16:
    //   - IQ4_NL / Q8_0: INT8 Tensor Core mma.sync directly from packed SoA weights
    //     (zero FP16 weight dequantization or VRAM round-trip; expects `x_q8` ready).
    //   - F32: direct cuBLAS F32 GEMM (no FP16 staging).
    // When rows < 16: Q8 + __dp4a matvec.
    void project_matrix(
        cublasHandle_t blas,
        const MatrixRef& m,
        const float* x_f32,
        const Q8Block* x_q8,
        float* out,
        unsigned rows,
        cudaStream_t stream
    ) const {
        if (rows >= 16u) {
            if (m.kind != kWKindF32) {
                launch_dense_mma_q8(m, x_q8, out, rows, stream);
            } else {
                const float one = 1.0f, zero = 0.0f;
                checked(cublasGemmEx(
                    blas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    int(m.out),
                    int(rows),
                    int(m.in),
                    &one,
                    m.qs,
                    CUDA_R_32F,
                    int(m.in),
                    x_f32,
                    CUDA_R_32F,
                    int(m.in),
                    &zero,
                    out,
                    CUDA_R_32F,
                    int(m.out),
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT
                ));
            }
        } else {
            launch_matvec_dp4a(m, x_q8, x_f32, out, rows, stream);
        }
    }

    // Applies cross-pass loop controls + fused RMSNorm (+ optional Q8 store) for
    // `count` targets (3 for attn, 1 for FFN).
    // For rows == 1: fuses all `count` targets into 3 parallel launches (down ->
    // up+blend -> norm+q8) instead of 6*count serial launches!
    void apply_controls_gpu(
        cublasHandle_t blas,
        const ScratchViews& sv,
        const float* const* src_targets,  // [count] read buffers
        float* const* dst_targets,     // [count] write buffers (may alias src_targets)
        const float* const* messages,  // [count]
        const float* const* norm_w,    // [count]
        const LoopLayerGpu& loop,
        std::size_t ctrl_base,
        std::size_t count,
        unsigned rows,
        cudaStream_t stream,
        Q8Block* const* dst_q8 = nullptr
    ) const {
        if (rows <= 8u) {
            CtrlDecodeArgs args{};
            args.gate_buf = sv.ctrl_gate;
            args.count = unsigned(count);
            float* blended_ptrs[3] = {
                sv.ctrl_cat, sv.ctrl_cat + std::size_t(rows) * G::n_embd, sv.ctrl_g
            };
            for (std::size_t k = 0; k < count; ++k) {
                const auto& m_down = loop.ctrl_down[ctrl_base + k];
                const auto& m_gain = loop.ctrl_gain[ctrl_base + k];
                const auto& m_forget = loop.ctrl_forget[ctrl_base + k];
                args.src[k] = src_targets[k];
                args.msg[k] = messages[k];
                args.blended[k] = blended_ptrs[k];
                args.dst[k] = dst_targets[k];
                args.dst_q8[k] = dst_q8 ? dst_q8[k] : nullptr;
                args.norm_w[k] = norm_w[k];
                args.down_qs[k] = m_down.qs;
                args.down_sc[k] = m_down.scales;
                args.down_rb[k] = m_down.qs_row_bytes;
                args.down_kind[k] = int(m_down.kind);
                args.gain_qs[k] = m_gain.qs;
                args.gain_sc[k] = m_gain.scales;
                args.gain_rb[k] = m_gain.qs_row_bytes;
                args.gain_kind[k] = int(m_gain.kind);
                args.forget_qs[k] = m_forget.qs;
                args.forget_sc[k] = m_forget.scales;
                args.forget_rb[k] = m_forget.qs_row_bytes;
                args.forget_kind[k] = int(m_forget.kind);
            }
            if (args.down_kind[0] == kWKindF32) {
                inkling_ctrl_down_decode_kernel<true>
                    <<<dim3(unsigned(G::loop_gate_rank) / 8u, unsigned(count), rows),
                       256,
                       0,
                       stream>>>(args);
            } else {
                inkling_ctrl_down_decode_kernel<false>
                    <<<dim3(unsigned(G::loop_gate_rank) / 8u, unsigned(count), rows),
                       256,
                       0,
                       stream>>>(args);
            }
            checked(cudaGetLastError());
            inkling_ctrl_up_blend_decode_kernel<<<
                dim3(unsigned(G::n_embd) / 4u, unsigned(count), rows),
                128,
                0,
                stream>>>(args);
            checked(cudaGetLastError());
            inkling_rms_norm_multi_q8_kernel<<<
                dim3(unsigned(count), rows),
                256,
                0,
                stream>>>(args);
            checked(cudaGetLastError());
            return;
        }
        for (std::size_t k = 0; k < count; ++k) {
            inkling_ctrl_pack_kernel<<<rows, 256, 0, stream>>>(
                src_targets[k], messages[k], sv.ctrl_cat
            );
            checked(cudaGetLastError());

            const auto& m_down = loop.ctrl_down[ctrl_base + k];
            if (m_down.kind != kWKindF32) {
                launch_quantize_q8(
                    sv.ctrl_cat, sv.x_q8, std::size_t(rows) * 2 * G::n_embd, stream
                );
            }
            project_matrix(
                blas, m_down, sv.ctrl_cat, sv.x_q8, sv.ctrl_gate, rows, stream
            );

            const auto& m_gain = loop.ctrl_gain[ctrl_base + k];
            const auto& m_forget = loop.ctrl_forget[ctrl_base + k];
            if (m_gain.kind != kWKindF32 || m_forget.kind != kWKindF32) {
                launch_quantize_q8(
                    sv.ctrl_gate, sv.x_q8, std::size_t(rows) * G::loop_gate_rank, stream
                );
            }
            project_matrix(
                blas, m_gain, sv.ctrl_gate, sv.x_q8, sv.ctrl_g, rows, stream
            );
            project_matrix(
                blas, m_forget, sv.ctrl_gate, sv.x_q8, sv.ctrl_f, rows, stream
            );

            inkling_ctrl_blend_norm_kernel<<<rows, 256, 0, stream>>>(
                src_targets[k],
                messages[k],
                sv.ctrl_g,
                sv.ctrl_f,
                norm_w[k],
                dst_targets[k]
            );
            checked(cudaGetLastError());
        }
    }

    // Hybrid single-GPU MoE execution for layers with offloaded experts.
    // - Decode (`rows == 1`): runs VRAM-resident active experts on GPU concurrently
    //   with host-RAM-cached offloaded experts on CPU via ggml-cpu (`host_moe_decode`).
    // - Small/medium prefill (`1 < rows <= kHostMoePrefillMaxRows`): runs resident
    //   experts on GPU concurrently with batched CPU MoE (`host_moe_prefill`),
    //   avoiding PCIe weight streaming for short/medium chat turns.
    // - Large prefill (`rows > kHostMoePrefillMaxRows`) or unsupported CPU quant:
    //   runs resident experts via grouped MMQ and streams offloaded active experts
    //   over a dedicated copy stream overlapped with GPU repack + MMQ.
    void run_hybrid_layer_moe(
        DeviceWorkspace& ws,
        CudaDeviceOperations& arena,
        const ScratchViews& sv,
        const PhysLayerGpu& l,
        std::size_t ip,
        const float* ffn_h,
        float* moe_out,
        unsigned rows,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed,
        cudaStream_t stream
    ) const {
        if (rows == 1u) {
            auto pinned = ws.host_staging(gguf_projection_staging_bytes);
            auto* h_experts = reinterpret_cast<unsigned*>(pinned.data());
            auto* h_weights = reinterpret_cast<float*>(pinned.data() + 256);
            auto* h_ffn_h = reinterpret_cast<float*>(pinned.data() + 512);
            auto* h_moe_out = reinterpret_cast<float*>(
                pinned.data() + ScratchViews::kHybridHalfBytes
            );

            checked(cudaMemcpyAsync(
                h_experts,
                sv.row_experts,
                G::n_experts_used * sizeof(unsigned),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaMemcpyAsync(
                h_weights,
                sv.row_weights,
                G::n_experts_used * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaMemcpyAsync(
                h_ffn_h,
                ffn_h,
                G::n_embd * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            stop(cancel, failed);

            unsigned miss_experts[G::n_experts_used]{};
            float miss_weights[G::n_experts_used]{};
            unsigned miss_count = 0u;
            unsigned gpu_count = 0u;
            for (unsigned k = 0; k < G::n_experts_used; ++k) {
                const unsigned e = h_experts[k];
                if (l.resident_expert_count > 0u && e < G::n_experts)
                    ++l.expert_hits[e];
                if (e < G::n_experts && l.gate_up_ptrs[e] && l.down_ptrs[e]) {
                    ++gpu_count;
                } else {
                    miss_experts[miss_count] = e;
                    miss_weights[miss_count] = h_weights[k];
                    ++miss_count;
                }
            }

            // Periodic in-place hot-expert VRAM swapping on partial hybrid layers:
            // promotes frequently routed offloaded experts into the device buffers of
            // cold resident experts without reallocating VRAM or breaking CUDA Graphs.
            if (l.resident_expert_count > 0u && !l.all_experts_resident
                && desc_.host_read_expert && (++l.routing_tokens & 127u) == 0u) {
                unsigned hottest_off = G::n_experts;
                std::uint32_t hottest_hits = 0u;
                unsigned coldest_res = G::n_experts;
                std::uint32_t coldest_hits = ~std::uint32_t(0);
                for (unsigned e = 0; e < G::n_experts; ++e) {
                    const std::uint32_t hits = l.expert_hits[e];
                    if (l.gate_up_ptrs[e] && l.down_ptrs[e]) {
                        if (hits < coldest_hits) {
                            coldest_hits = hits;
                            coldest_res = e;
                        }
                    } else if (hits > hottest_hits) {
                        hottest_hits = hits;
                        hottest_off = e;
                    }
                }
                if (hottest_off < G::n_experts && coldest_res < G::n_experts
                    && hottest_hits >= coldest_hits * 2u + 16u) {
                    const auto& gu_desc = desc_.layers[ip].wffn_gate_up[hottest_off];
                    const auto& dn_desc = desc_.layers[ip].wffn_down[hottest_off];
                    const std::size_t gu_bytes = gu_desc.out * gu_desc.row_bytes;
                    const std::size_t dn_bytes = dn_desc.out * dn_desc.row_bytes;
                    const std::size_t gu_aligned =
                        (gu_bytes + 255u) & ~std::size_t(255u);
                    if (gu_aligned + dn_bytes <= ScratchViews::kHybridHalfBytes) {
                        auto* gu_stage = pinned.data() + ScratchViews::kHybridHalfBytes;
                        auto* dn_stage = gu_stage + gu_aligned;
                        auto swap_one = [&](bool is_down,
                                            std::byte* stage_buf,
                                            std::size_t bytes,
                                            WeightKind kind,
                                            std::size_t scales_off,
                                            const InklingMatrixDesc& mdesc,
                                            unsigned char* dst_buf) {
                            desc_.host_read_expert(
                                ip,
                                hottest_off,
                                is_down,
                                std::span<std::byte>(stage_buf, bytes),
                                cancel
                            );
                            if (kind == kWKindF32) {
                                checked(cudaMemcpyAsync(
                                    dst_buf,
                                    stage_buf,
                                    bytes,
                                    cudaMemcpyHostToDevice,
                                    stream
                                ));
                            } else {
                                checked(cudaMemcpyAsync(
                                    sv.hybrid_raw[0],
                                    stage_buf,
                                    bytes,
                                    cudaMemcpyHostToDevice,
                                    stream
                                ));
                                const std::size_t elem_count =
                                    (mdesc.out * mdesc.in) / 32u;
                                checked(cudaMemsetAsync(
                                    sv.hybrid_status, 0, sizeof(unsigned), stream
                                ));
                                inkling_repack_soa_validate_kernel<<<
                                    unsigned((elem_count + 255u) / 256u),
                                    256,
                                    0,
                                    stream>>>(
                                    sv.hybrid_raw[0],
                                    dst_buf,
                                    reinterpret_cast<__half*>(dst_buf + scales_off),
                                    elem_count,
                                    int(kind),
                                    sv.hybrid_status
                                );
                                checked(cudaGetLastError());
                            }
                        };
                        auto* old_gu =
                            const_cast<unsigned char*>(l.gate_up_ptrs[coldest_res]);
                        auto* old_dn =
                            const_cast<unsigned char*>(l.down_ptrs[coldest_res]);
                        swap_one(
                            false,
                            gu_stage,
                            gu_bytes,
                            l.gate_up_kind,
                            l.gate_up_scales_offset,
                            gu_desc,
                            old_gu
                        );
                        swap_one(
                            true,
                            dn_stage,
                            dn_bytes,
                            l.down_kind,
                            l.down_scales_offset,
                            dn_desc,
                            old_dn
                        );
                        l.gate_up_ptrs[coldest_res] = nullptr;
                        l.down_ptrs[coldest_res] = nullptr;
                        l.gate_up_ptrs[hottest_off] = old_gu;
                        l.down_ptrs[hottest_off] = old_dn;
                        checked(cudaMemcpyAsync(
                            const_cast<const unsigned char**>(l.d_gate_up_ptrs),
                            l.gate_up_ptrs.data(),
                            G::n_experts * sizeof(const unsigned char*),
                            cudaMemcpyHostToDevice,
                            stream
                        ));
                        checked(cudaMemcpyAsync(
                            const_cast<const unsigned char**>(l.d_down_ptrs),
                            l.down_ptrs.data(),
                            G::n_experts * sizeof(const unsigned char*),
                            cudaMemcpyHostToDevice,
                            stream
                        ));
                        // Ensure staged host buffers are consumed before `h_moe_out`
                        // reuses them.
                        checked(cudaStreamSynchronize(stream));
                        // Recompute gpu_count / miss_experts if hottest_off was in this
                        // token.
                        gpu_count = 0u;
                        miss_count = 0u;
                        for (unsigned k = 0; k < G::n_experts_used; ++k) {
                            const unsigned e = h_experts[k];
                            if (e < G::n_experts && l.gate_up_ptrs[e]
                                && l.down_ptrs[e]) {
                                ++gpu_count;
                            } else {
                                miss_experts[miss_count] = e;
                                miss_weights[miss_count] = h_weights[k];
                                ++miss_count;
                            }
                        }
                    }
                }
                for (auto& h : l.expert_hits)
                    h >>= 1u;
            }

            auto launch_gpu_decode = [&](bool check_null) {
                const bool write_q8 = (l.down_kind != kWKindF32);
                auto* act_q8_buf = reinterpret_cast<Q8Block*>(sv.act_out);
                auto launch_gu = [&](auto kind_tag) {
                    constexpr int K = decltype(kind_tag)::value;
                    if (write_q8) {
                        if (check_null) {
                            inkling_moe_decode_gate_up_situ_kernel<K, true, true>
                                <<<dim3(G::n_ff_exp / 32u, G::n_experts_used),
                                   256,
                                   0,
                                   stream>>>(
                                    sv.row_experts,
                                    l.d_gate_up_ptrs,
                                    sv.x_q8,
                                    ffn_h,
                                    sv.act_out,
                                    l.gate_up_qs_row_bytes,
                                    l.gate_up_scales_offset,
                                    act_q8_buf
                                );
                        } else {
                            inkling_moe_decode_gate_up_situ_kernel<K, false, true>
                                <<<dim3(G::n_ff_exp / 32u, G::n_experts_used),
                                   256,
                                   0,
                                   stream>>>(
                                    sv.row_experts,
                                    l.d_gate_up_ptrs,
                                    sv.x_q8,
                                    ffn_h,
                                    sv.act_out,
                                    l.gate_up_qs_row_bytes,
                                    l.gate_up_scales_offset,
                                    act_q8_buf
                                );
                        }
                    } else if (check_null) {
                        inkling_moe_decode_gate_up_situ_kernel<K, true, false>
                            <<<dim3((G::n_ff_exp + 3u) / 4u, G::n_experts_used),
                               128,
                               0,
                               stream>>>(
                                sv.row_experts,
                                l.d_gate_up_ptrs,
                                sv.x_q8,
                                ffn_h,
                                sv.act_out,
                                l.gate_up_qs_row_bytes,
                                l.gate_up_scales_offset
                            );
                    } else {
                        inkling_moe_decode_gate_up_situ_kernel<K, false, false>
                            <<<dim3((G::n_ff_exp + 3u) / 4u, G::n_experts_used),
                               128,
                               0,
                               stream>>>(
                                sv.row_experts,
                                l.d_gate_up_ptrs,
                                sv.x_q8,
                                ffn_h,
                                sv.act_out,
                                l.gate_up_qs_row_bytes,
                                l.gate_up_scales_offset
                            );
                    }
                    checked(cudaGetLastError());
                };
                if (l.gate_up_kind == kWKindF32)
                    launch_gu(std::integral_constant<int, kWKindF32>{});
                else if (l.gate_up_kind == kWKindQ8_0)
                    launch_gu(std::integral_constant<int, kWKindQ8_0>{});
                else
                    launch_gu(std::integral_constant<int, kWKindIQ4_NL>{});

                auto launch_dn = [&](auto kind_tag) {
                    constexpr int K = decltype(kind_tag)::value;
                    if (check_null) {
                        inkling_moe_decode_down_reduce_kernel<K, true>
                            <<<(G::n_embd + 7u) / 8u, 256, 0, stream>>>(
                                sv.row_experts,
                                sv.row_weights,
                                l.d_down_ptrs,
                                act_q8_buf,
                                sv.act_out,
                                moe_out,
                                l.down_qs_row_bytes,
                                l.down_scales_offset
                            );
                    } else {
                        inkling_moe_decode_down_reduce_kernel<K, false>
                            <<<(G::n_embd + 7u) / 8u, 256, 0, stream>>>(
                                sv.row_experts,
                                sv.row_weights,
                                l.d_down_ptrs,
                                act_q8_buf,
                                sv.act_out,
                                moe_out,
                                l.down_qs_row_bytes,
                                l.down_scales_offset
                            );
                    }
                    checked(cudaGetLastError());
                };
                if (l.down_kind == kWKindF32)
                    launch_dn(std::integral_constant<int, kWKindF32>{});
                else if (l.down_kind == kWKindQ8_0)
                    launch_dn(std::integral_constant<int, kWKindQ8_0>{});
                else
                    launch_dn(std::integral_constant<int, kWKindIQ4_NL>{});
            };

            if (miss_count == 0u) {
                launch_gpu_decode(false);
                return;
            }

            if (desc_.host_moe_decode) {
                if (gpu_count > 0u)
                    launch_gpu_decode(true);
                const bool host_ok = desc_.host_moe_decode(
                    ip,
                    std::span<const unsigned>(miss_experts, miss_count),
                    std::span<const float>(miss_weights, miss_count),
                    std::span<const float>(h_ffn_h, G::n_embd),
                    std::span<float>(h_moe_out, G::n_embd),
                    cancel
                );
                if (host_ok) {
                    if (gpu_count == 0u) {
                        checked(cudaMemcpyAsync(
                            moe_out,
                            h_moe_out,
                            G::n_embd * sizeof(float),
                            cudaMemcpyHostToDevice,
                            stream
                        ));
                    } else {
                        checked(cudaMemcpyAsync(
                            sv.hybrid_host_moe,
                            h_moe_out,
                            G::n_embd * sizeof(float),
                            cudaMemcpyHostToDevice,
                            stream
                        ));
                        inkling_add_vec_kernel<<<
                            unsigned((G::n_embd + 255u) / 256u),
                            256,
                            0,
                            stream>>>(moe_out, sv.hybrid_host_moe, unsigned(G::n_embd));
                        checked(cudaGetLastError());
                    }
                    return;
                }
                if (gpu_count > 0u)
                    checked(cudaStreamSynchronize(stream));
            }
        }

        // Small/medium prefill (`1 < rows <= kHostMoePrefillMaxRows`):
        // Batched CPU MoE reads each active offloaded expert ONCE from DDR5 RAM
        // cache across all CPU cores, running concurrently with any VRAM-resident
        // experts on GPU. Eliminates PCIe weight streaming on short chat turns.
        if (rows > 1u && rows <= ScratchViews::kHostMoePrefillMaxRows
            && desc_.host_moe_prefill) {
            const std::size_t total_slots = std::size_t(rows) * G::n_experts_used;
            const std::size_t ffn_floats = std::size_t(rows) * G::n_embd;
            auto pinned = ws.host_staging(gguf_projection_staging_bytes);
            auto* h_experts = reinterpret_cast<unsigned*>(pinned.data());
            auto* h_weights = reinterpret_cast<float*>(pinned.data() + 2048);
            auto* h_ffn_h = reinterpret_cast<float*>(pinned.data() + 4096);
            auto* h_moe_out = reinterpret_cast<float*>(
                pinned.data() + ScratchViews::kHybridHalfBytes
            );

            checked(cudaMemcpyAsync(
                h_experts,
                sv.row_experts,
                total_slots * sizeof(unsigned),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaMemcpyAsync(
                h_weights,
                sv.row_weights,
                total_slots * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaMemcpyAsync(
                h_ffn_h,
                ffn_h,
                ffn_floats * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            stop(cancel, failed);

            std::array<std::uint8_t, G::n_experts> is_offloaded{};
            for (unsigned e = 0; e < G::n_experts; ++e)
                is_offloaded[e] = (!l.gate_up_ptrs[e] || !l.down_ptrs[e]) ? 1u : 0u;

            std::size_t gpu_hits = 0;
            std::size_t cpu_misses = 0;
            for (std::size_t rk = 0; rk < total_slots; ++rk) {
                const unsigned e = h_experts[rk];
                if (e < G::n_experts && !is_offloaded[e])
                    ++gpu_hits;
                else
                    ++cpu_misses;
            }

            if (cpu_misses > 0) {
                if (gpu_hits > 0) {
                    // Launch VRAM-resident experts asynchronously on GPU so they
                    // overlap completely with CPU execution of offloaded experts.
                    inkling_moe_bucket_gpu_kernel<<<1, 256, 0, stream>>>(
                        sv.row_experts,
                        unsigned(total_slots),
                        sv.exp_offsets,
                        sv.exp_token_idx,
                        sv.exp_slot_for_rk
                    );
                    checked(cudaGetLastError());
                    checked(cudaMemsetAsync(
                        sv.moe_in, 0, total_slots * G::n_embd * sizeof(float), stream
                    ));
                    Q8Block* act_q8_buf =
                        sv.x_q8 + std::size_t(rows) * (G::n_embd >> 5);
                    const bool gu_wrote_q8 = launch_moe_prefill_gu<true, false>(
                        l.gate_up_kind,
                        unsigned(G::n_experts),
                        rows,
                        sv.exp_offsets,
                        sv.exp_token_idx,
                        l.d_gate_up_ptrs,
                        sv.x_q8,
                        ffn_h,
                        sv.act_out,
                        l.gate_up_qs_row_bytes,
                        l.gate_up_scales_offset,
                        nullptr,
                        stream,
                        l.down_kind != kWKindF32 ? act_q8_buf : nullptr
                    );

                    if (l.down_kind != kWKindF32 && !gu_wrote_q8) {
                        launch_quantize_q8(
                            sv.act_out, act_q8_buf, total_slots * G::n_ff_exp, stream
                        );
                    }
                    launch_moe_prefill_dn<true, false>(
                        l.down_kind,
                        unsigned(G::n_experts),
                        rows,
                        sv.exp_offsets,
                        l.d_down_ptrs,
                        act_q8_buf,
                        sv.act_out,
                        sv.moe_in,
                        l.down_qs_row_bytes,
                        l.down_scales_offset,
                        nullptr,
                        stream
                    );

                    inkling_moe_scatter_kernel<<<rows, 256, 0, stream>>>(
                        sv.moe_in, sv.exp_slot_for_rk, sv.row_weights, moe_out
                    );
                    checked(cudaGetLastError());
                }

                const bool host_ok = desc_.host_moe_prefill(
                    ip,
                    rows,
                    std::span<const unsigned>(h_experts, total_slots),
                    std::span<const float>(h_weights, total_slots),
                    is_offloaded,
                    std::span<const float>(h_ffn_h, ffn_floats),
                    std::span<float>(h_moe_out, ffn_floats),
                    cancel
                );
                if (host_ok) {
                    if (gpu_hits == 0) {
                        checked(cudaMemcpyAsync(
                            moe_out,
                            h_moe_out,
                            ffn_floats * sizeof(float),
                            cudaMemcpyHostToDevice,
                            stream
                        ));
                    } else {
                        checked(cudaMemcpyAsync(
                            sv.hybrid_host_moe,
                            h_moe_out,
                            ffn_floats * sizeof(float),
                            cudaMemcpyHostToDevice,
                            stream
                        ));
                        inkling_add_vec_kernel<<<
                            unsigned((ffn_floats + 255u) / 256u),
                            256,
                            0,
                            stream>>>(
                            moe_out, sv.hybrid_host_moe, unsigned(ffn_floats)
                        );
                        checked(cudaGetLastError());
                    }
                    return;
                }
                if (gpu_hits > 0)
                    checked(cudaStreamSynchronize(stream));
            }
        }

        // Prefill (rows > 1) or decode GPU streaming fallback:
        // 1. GPU CSR bucketing + read active expert offsets to host.
        const std::size_t total_slots = std::size_t(rows) * G::n_experts_used;
        inkling_moe_bucket_gpu_kernel<<<1, 256, 0, stream>>>(
            sv.row_experts,
            unsigned(total_slots),
            sv.exp_offsets,
            sv.exp_token_idx,
            sv.exp_slot_for_rk
        );
        checked(cudaGetLastError());

        if ((rows >= 16u || rows == 1u) && l.gate_up_kind != kWKindF32) {
            launch_quantize_q8(ffn_h, sv.x_q8, std::size_t(rows) * G::n_embd, stream);
        }

        std::array<unsigned, G::n_experts + 1> h_offsets{};
        checked(cudaMemcpyAsync(
            h_offsets.data(),
            sv.exp_offsets,
            h_offsets.size() * sizeof(unsigned),
            cudaMemcpyDeviceToHost,
            stream
        ));
        checked(cudaStreamSynchronize(stream));
        stop(cancel, failed);

        std::vector<unsigned> missed;
        missed.reserve(G::n_experts);
        for (unsigned e = 0; e < G::n_experts; ++e) {
            if ((!l.gate_up_ptrs[e] || !l.down_ptrs[e])
                && h_offsets[e + 1u] > h_offsets[e]) {
                missed.push_back(e);
            }
        }

        auto stream_offloaded_phase = [&](bool is_down) {
            if (missed.empty())
                return;
            const WeightKind kind = is_down ? l.down_kind : l.gate_up_kind;
            const auto& sample_desc = is_down ? desc_.layers[ip].wffn_down[0]
                                              : desc_.layers[ip].wffn_gate_up[0];
            const std::size_t expert_bytes = sample_desc.out * sample_desc.row_bytes;
            const std::size_t aligned_stride = (expert_bytes + 255u) / 256u * 256u;
            require(
                aligned_stride <= ScratchViews::kHybridHalfBytes,
                "inkling_hybrid_expert_staging"
            );
            constexpr std::size_t kHybridMetaPad = 256u;
            const std::size_t data_budget =
                (ScratchViews::kHybridHalfBytes > kHybridMetaPad
                 && aligned_stride <= ScratchViews::kHybridHalfBytes - kHybridMetaPad)
                    ? (ScratchViews::kHybridHalfBytes - kHybridMetaPad)
                    : ScratchViews::kHybridHalfBytes;
            const std::size_t max_batch = std::min<std::size_t>(
                ScratchViews::kMaxHybridBatch, data_budget / aligned_stride
            );
            const bool pinned_meta =
                (max_batch * aligned_stride + kHybridMetaPad
                 <= ScratchViews::kHybridHalfBytes);
            const std::size_t elem_count =
                (kind == kWKindF32) ? (sample_desc.out * sample_desc.in)
                                    : ((sample_desc.out * sample_desc.in) / 32u);
            const std::size_t scales_off =
                is_down ? l.down_scales_offset : l.gate_up_scales_offset;

            auto pinned = ws.host_staging(gguf_projection_staging_bytes);
            std::byte* pinned_half[2] = {
                pinned.data(), pinned.data() + ScratchViews::kHybridHalfBytes
            };
            checked(cudaMemsetAsync(sv.hybrid_status, 0, sizeof(unsigned), stream));

            // Declared before `copy_guard` so `copy_stream` always synchronizes before
            // pinned host expert slabs are released, even on early exit or
            // cancellation.
            std::shared_ptr<const void> batch_keep[2];
            // Dedicated non-blocking copy stream + persistent events overlap H2D
            // expert DMA with GPU SoA repack and MMQ compute on `stream`.
            cudaStream_t copy_stream = arena.ensure_inkling_copy_stream();
            struct CopySync {
                cudaStream_t s = nullptr;
                ~CopySync() {
                    if (s)
                        cudaStreamSynchronize(s);
                }
            } copy_guard{copy_stream};

            bool h2d_busy[2] = {false, false};
            bool compute_busy[2] = {false, false};
            unsigned stack_be[2][ScratchViews::kMaxHybridBatch]{};
            const unsigned char* stack_bp[2][ScratchViews::kMaxHybridBatch]{};
            unsigned* h_be[2] = {
                pinned_meta ? reinterpret_cast<unsigned*>(
                                  pinned_half[0] + ScratchViews::kHybridHalfBytes
                                  - kHybridMetaPad
                              )
                            : stack_be[0],
                pinned_meta ? reinterpret_cast<unsigned*>(
                                  pinned_half[1] + ScratchViews::kHybridHalfBytes
                                  - kHybridMetaPad
                              )
                            : stack_be[1],
            };
            const unsigned char** h_bp[2] = {
                pinned_meta ? reinterpret_cast<const unsigned char**>(
                                  pinned_half[0] + ScratchViews::kHybridHalfBytes
                                  - kHybridMetaPad + 128u
                              )
                            : stack_bp[0],
                pinned_meta ? reinterpret_cast<const unsigned char**>(
                                  pinned_half[1] + ScratchViews::kHybridHalfBytes
                                  - kHybridMetaPad + 128u
                              )
                            : stack_bp[1],
            };

            unsigned batch_idx = 0u;
            for (std::size_t start = 0; start < missed.size(); start += max_batch) {
                const unsigned p = batch_idx++ & 1u;
                // Wait only for previous H2D on `pinned_half[p]` / `batch_keep[p]` to
                // finish so CPU can refill staging while `stream` runs MMQ on the other
                // half.
                if (h2d_busy[p]) {
                    checked(cudaEventSynchronize(arena.inkling_h2d_ev[p]));
                    h2d_busy[p] = false;
                    batch_keep[p].reset();
                }
                stop(cancel, failed);
                const std::size_t batch_n = std::min(max_batch, missed.size() - start);
                const std::byte* direct_ptrs[ScratchViews::kMaxHybridBatch]{};
                std::uint8_t direct_pinned[ScratchViews::kMaxHybridBatch]{};
                bool used_pin_api = false;
                if (desc_.host_pin_experts_batch) {
                    batch_keep[p] = desc_.host_pin_experts_batch(
                        ip,
                        std::span<const unsigned>(missed.data() + start, batch_n),
                        is_down,
                        expert_bytes,
                        std::span<const std::byte*>(direct_ptrs, batch_n),
                        std::span<std::uint8_t>(direct_pinned, batch_n),
                        cancel
                    );
                    used_pin_api = true;
                    stop(cancel, failed);
                    // Only copy unpinned fallback slabs into pinned_half[p]; pinned
                    // slabs DMA straight from host cache with zero CPU memcpy.
                    for (std::size_t b = 0; b < batch_n; ++b) {
                        if (!direct_pinned[b]) {
                            std::memcpy(
                                pinned_half[p] + b * aligned_stride,
                                direct_ptrs[b],
                                expert_bytes
                            );
                        }
                    }
                } else if (desc_.host_read_experts_batch) {
                    desc_.host_read_experts_batch(
                        ip,
                        std::span<const unsigned>(missed.data() + start, batch_n),
                        is_down,
                        pinned_half[p],
                        aligned_stride,
                        expert_bytes,
                        cancel
                    );
                    stop(cancel, failed);
                } else {
                    for (std::size_t b = 0; b < batch_n; ++b) {
                        const unsigned e = missed[start + b];
                        std::span<std::byte> dst(
                            pinned_half[p] + b * aligned_stride, expert_bytes
                        );
                        if (desc_.host_read_expert) {
                            desc_.host_read_expert(ip, e, is_down, dst, cancel);
                        } else {
                            const auto& m = is_down ? desc_.layers[ip].wffn_down[e]
                                                    : desc_.layers[ip].wffn_gate_up[e];
                            m.source(0, dst);
                        }
                        stop(cancel, failed);
                    }
                }
                for (std::size_t b = 0; b < batch_n; ++b) {
                    unsigned char* raw_ptr = sv.hybrid_raw[p] + b * aligned_stride;
                    unsigned char* soa_ptr =
                        (kind == kWKindF32) ? raw_ptr
                                            : (sv.hybrid_soa[p] + b * aligned_stride);
                    h_be[p][b] = missed[start + b];
                    h_bp[p][b] = soa_ptr;
                }
                // GPU-side dependency: wait for previous compute on `hybrid_raw[p]`
                // before overwriting it via `copy_stream` (no host stall).
                if (compute_busy[p]) {
                    checked(
                        cudaStreamWaitEvent(copy_stream, arena.inkling_compute_ev[p], 0)
                    );
                }
                if (used_pin_api) {
                    for (std::size_t b = 0; b < batch_n; ++b) {
                        const std::byte* src_ptr =
                            direct_pinned[b] ? direct_ptrs[b]
                                             : (pinned_half[p] + b * aligned_stride);
                        checked(cudaMemcpyAsync(
                            sv.hybrid_raw[p] + b * aligned_stride,
                            src_ptr,
                            expert_bytes,
                            cudaMemcpyHostToDevice,
                            copy_stream
                        ));
                    }
                } else {
                    checked(cudaMemcpyAsync(
                        sv.hybrid_raw[p],
                        pinned_half[p],
                        batch_n * aligned_stride,
                        cudaMemcpyHostToDevice,
                        copy_stream
                    ));
                }
                checked(cudaMemcpyAsync(
                    sv.hybrid_batch_experts[p],
                    h_be[p],
                    batch_n * sizeof(unsigned),
                    cudaMemcpyHostToDevice,
                    copy_stream
                ));
                checked(cudaMemcpyAsync(
                    sv.hybrid_batch_ptrs[p],
                    h_bp[p],
                    batch_n * sizeof(const unsigned char*),
                    cudaMemcpyHostToDevice,
                    copy_stream
                ));
                checked(cudaEventRecord(arena.inkling_h2d_ev[p], copy_stream));
                h2d_busy[p] = true;

                // Wait on compute stream for this batch's H2D to arrive, then repack
                // + launch MMQ while the CPU prepares the next half.
                checked(cudaStreamWaitEvent(stream, arena.inkling_h2d_ev[p], 0));
                for (std::size_t b = 0; b < batch_n; ++b) {
                    unsigned char* raw_ptr = sv.hybrid_raw[p] + b * aligned_stride;
                    unsigned char* soa_ptr =
                        (kind == kWKindF32) ? raw_ptr
                                            : (sv.hybrid_soa[p] + b * aligned_stride);
                    unsigned char* dst_qs = (kind == kWKindF32) ? nullptr : soa_ptr;
                    __half* dst_scales =
                        (kind == kWKindF32)
                            ? nullptr
                            : reinterpret_cast<__half*>(soa_ptr + scales_off);
                    inkling_repack_soa_validate_kernel<<<
                        unsigned((elem_count + 255u) / 256u),
                        256,
                        0,
                        stream>>>(
                        raw_ptr,
                        dst_qs,
                        dst_scales,
                        elem_count,
                        int(kind),
                        sv.hybrid_status
                    );
                    checked(cudaGetLastError());
                }
                Q8Block* act_q8_buf = sv.x_q8 + std::size_t(rows) * (G::n_embd >> 5);
                if (!is_down) {
                    launch_moe_prefill_gu<false, true>(
                        kind,
                        unsigned(batch_n),
                        rows,
                        sv.exp_offsets,
                        sv.exp_token_idx,
                        sv.hybrid_batch_ptrs[p],
                        sv.x_q8,
                        ffn_h,
                        sv.act_out,
                        l.gate_up_qs_row_bytes,
                        l.gate_up_scales_offset,
                        sv.hybrid_batch_experts[p],
                        stream,
                        l.down_kind != kWKindF32 ? act_q8_buf : nullptr
                    );
                } else {
                    launch_moe_prefill_dn<false, true>(
                        kind,
                        unsigned(batch_n),
                        rows,
                        sv.exp_offsets,
                        sv.hybrid_batch_ptrs[p],
                        act_q8_buf,
                        sv.act_out,
                        sv.moe_in,
                        l.down_qs_row_bytes,
                        l.down_scales_offset,
                        sv.hybrid_batch_experts[p],
                        stream
                    );
                }
                checked(cudaEventRecord(arena.inkling_compute_ev[p], stream));
                compute_busy[p] = true;
            }
            unsigned invalid = 0u;
            checked(cudaMemcpyAsync(
                &invalid,
                sv.hybrid_status,
                sizeof(invalid),
                cudaMemcpyDeviceToHost,
                stream
            ));
            checked(cudaStreamSynchronize(stream));
            copy_guard.s = nullptr;
            require(!invalid, "h3_cuda_nonfinite_weight");
        };

        // 2. Resident gate_up (skipping nulls), then offloaded gate_up stream.
        Q8Block* act_q8_buf = sv.x_q8 + std::size_t(rows) * (G::n_embd >> 5);
        const bool gu_wrote_q8 =
            (l.down_kind != kWKindF32 && l.gate_up_kind != kWKindF32 && rows >= 64u);
        if (l.resident_expert_count > 0u) {
            launch_moe_prefill_gu<true, false>(
                l.gate_up_kind,
                unsigned(G::n_experts),
                rows,
                sv.exp_offsets,
                sv.exp_token_idx,
                l.d_gate_up_ptrs,
                sv.x_q8,
                ffn_h,
                sv.act_out,
                l.gate_up_qs_row_bytes,
                l.gate_up_scales_offset,
                nullptr,
                stream,
                l.down_kind != kWKindF32 ? act_q8_buf : nullptr
            );
        }
        stream_offloaded_phase(false);

        if (l.down_kind != kWKindF32 && !gu_wrote_q8) {
            launch_quantize_q8(
                sv.act_out, act_q8_buf, total_slots * G::n_ff_exp, stream
            );
        }

        // 3. Resident down (skipping nulls), then offloaded down stream.
        if (l.resident_expert_count > 0u) {
            launch_moe_prefill_dn<true, false>(
                l.down_kind,
                unsigned(G::n_experts),
                rows,
                sv.exp_offsets,
                l.d_down_ptrs,
                act_q8_buf,
                sv.act_out,
                sv.moe_in,
                l.down_qs_row_bytes,
                l.down_scales_offset,
                nullptr,
                stream
            );
        }
        stream_offloaded_phase(true);

        inkling_moe_scatter_kernel<<<rows, 256, 0, stream>>>(
            sv.moe_in, sv.exp_slot_for_rk, sv.row_weights, moe_out
        );
        checked(cudaGetLastError());
    }

    enum class LayerPhase {
        All,
        PreMoe,
        PostMoe
    };

    // Launches one logical slot (either graph-captured decode or eager prefill).
    // Returns updated `cur` pointer (alternating between residual[0] and residual[1]).
    float* run_layer_gpu(
        CudaDeviceOperations& arena,
        const ScratchViews& sv,
        float* conv_base,
        std::size_t slot,
        std::size_t ip,
        float* cur_in,
        float* cur_alt,
        float* blocks[4],
        unsigned& n_blocks,
        bool has_messages,
        const LoopLayerGpu* loop,
        const StepParams* d_step_params,  // non-null in decode graph mode
        unsigned base_position,
        unsigned rows,
        unsigned graph_full_segs,
        cudaStream_t stream,
        DeviceWorkspace* ws = nullptr,
        const std::atomic_bool* cancel = nullptr,
        const std::atomic_bool* failed = nullptr,
        LayerPhase phase = LayerPhase::All,
        float* cur_out = nullptr,
        float* conv_snapshots = nullptr,
        std::size_t snap_stride_floats = 0
    ) const {
        const auto& l = gpu_layers_[ip];
        float* const dst_cur = cur_out ? cur_out : cur_in;
        float* slot_conv = conv_base + slot * (G::n_conv_hist * G::n_conv_channels);
        if (phase == LayerPhase::PostMoe) {
            const float post_conv_scale = 1.0f / std::sqrt(5.0f);
            float* cstate =
                slot_conv + (2 * G::n_embd_k_gqa + G::n_embd) * G::n_conv_hist;
            const unsigned grid_x = (unsigned(G::n_embd) + 255u) / 256u;
            inkling_shortconv_single_kernel<<<grid_x, 256, 0, stream>>>(
                sv.inputs[1],
                l.ffn_post_conv[0],
                l.ffn_post_conv[1],
                l.ffn_post_conv[2],
                l.ffn_post_conv[3],
                nullptr,
                cur_alt,
                cstate,
                dst_cur,
                unsigned(G::n_embd),
                0u,
                post_conv_scale
            );
            checked(cudaGetLastError());
            return dst_cur;
        }
        const bool shared_swa = l.is_swa && !has_messages;

        // 1. Attention input mixing + optional loop controls + RMSNorm (+ fused Q8 for
        //    rows <= 8 so Step 2 needs zero separate quantize_q8 launches!)
        const float* in_q = nullptr;
        const float* in_k = nullptr;
        const float* in_v = nullptr;
        constexpr unsigned kEmbdBlocks = unsigned(G::n_embd >> 5);  // 72
        const bool fast_small = (rows <= 8u);
        const std::size_t q8_slot_stride = std::size_t(rows) * kEmbdBlocks;
        if (!l.has_attn_res) {
            // ip == 0: SWA, no attn_res, no messages -> direct rms_norm(cur_in,
            // attn_norm)
            inkling_rms_norm_2304_kernel<<<rows, 256, 0, stream>>>(
                cur_in, l.attn_norm, sv.inputs[0], fast_small ? sv.x_q8 : nullptr
            );
            checked(cudaGetLastError());
            in_q = in_k = in_v = sv.inputs[0];
        } else if (!has_messages) {
            MixStatesArgs margs{};
            for (unsigned b = 0; b < n_blocks; ++b)
                margs.states[b] = blocks[b];
            margs.states[n_blocks] = cur_in;
            margs.n_states = n_blocks + 1u;
            margs.query = l.attn_res_query;
            if (shared_swa) {
                margs.n_queries = 1u;
                margs.outputs[0] = sv.inputs[0];
                margs.outputs_q8[0] = fast_small ? sv.x_q8 : nullptr;
                margs.norm_w[0] = l.attn_norm;
                in_q = in_k = in_v = sv.inputs[0];
            } else {
                margs.n_queries = 3u;
                margs.outputs[0] = sv.inputs[0];
                margs.outputs[1] = sv.inputs[1];
                margs.outputs[2] = sv.inputs[2];
                if (fast_small) {
                    margs.outputs_q8[0] = sv.x_q8;
                    margs.outputs_q8[1] = sv.x_q8 + q8_slot_stride;
                    margs.outputs_q8[2] = sv.x_q8 + 2u * q8_slot_stride;
                }
                margs.norm_w[0] = l.attn_q_inp_norm;
                margs.norm_w[1] = l.attn_k_inp_norm;
                margs.norm_w[2] = l.attn_v_inp_norm;
                in_q = sv.inputs[0];
                in_k = sv.inputs[1];
                in_v = sv.inputs[2];
            }
            inkling_mix_states_norm_kernel<<<rows, 256, 0, stream>>>(margs);
            checked(cudaGetLastError());
        } else {
            // Cross-pass loop controls active: mix without norm, then ctrl_blend +
            // fused norm (+ fused Q8 for rows <= 8).
            MixStatesArgs margs{};
            for (unsigned b = 0; b < n_blocks; ++b)
                margs.states[b] = blocks[b];
            margs.states[n_blocks] = cur_in;
            margs.n_states = n_blocks + 1u;
            margs.query = l.attn_res_query;
            Q8Block* q8_dsts[3] = {
                sv.x_q8, sv.x_q8 + q8_slot_stride, sv.x_q8 + 2u * q8_slot_stride
            };
            if (l.is_swa) {
                margs.n_queries = 1u;
                margs.outputs[0] = sv.inputs[0];
                inkling_mix_states_norm_kernel<<<rows, 256, 0, stream>>>(margs);
                checked(cudaGetLastError());
                if (fast_small) {
                    const float* srcs[3] = {sv.inputs[0], sv.inputs[0], sv.inputs[0]};
                    float* dsts[3] = {sv.inputs[0], sv.inputs[1], sv.inputs[2]};
                    const float* msgs[3] = {
                        sv.messages[0], sv.messages[1], sv.messages[2]
                    };
                    const float* nws[3] = {l.attn_norm, l.attn_norm, l.attn_norm};
                    apply_controls_gpu(
                        arena.blas,
                        sv,
                        srcs,
                        dsts,
                        msgs,
                        nws,
                        *loop,
                        0,
                        3,
                        rows,
                        stream,
                        q8_dsts
                    );
                } else {
                    // Multi-row prefill path: apply ctrl 2, 1, 0 so sv.inputs[0] is
                    // overwritten last!
                    const float* srcs[3] = {sv.inputs[0], sv.inputs[0], sv.inputs[0]};
                    float* dsts[3] = {sv.inputs[2], sv.inputs[1], sv.inputs[0]};
                    const float* msgs[3] = {
                        sv.messages[2], sv.messages[1], sv.messages[0]
                    };
                    const float* nws[3] = {l.attn_norm, l.attn_norm, l.attn_norm};
                    for (int idx = 0; idx < 3; ++idx) {
                        const std::size_t ctrl_idx = std::size_t(2 - idx);
                        const float* s1[1] = {srcs[idx]};
                        float* d1[1] = {dsts[idx]};
                        const float* m1[1] = {msgs[idx]};
                        const float* n1[1] = {nws[idx]};
                        apply_controls_gpu(
                            arena.blas,
                            sv,
                            s1,
                            d1,
                            m1,
                            n1,
                            *loop,
                            ctrl_idx,
                            1,
                            rows,
                            stream
                        );
                    }
                }
            } else {
                margs.n_queries = 3u;
                margs.outputs[0] = sv.inputs[0];
                margs.outputs[1] = sv.inputs[1];
                margs.outputs[2] = sv.inputs[2];
                inkling_mix_states_norm_kernel<<<rows, 256, 0, stream>>>(margs);
                checked(cudaGetLastError());
                const float* srcs[3] = {sv.inputs[0], sv.inputs[1], sv.inputs[2]};
                float* dsts[3] = {sv.inputs[0], sv.inputs[1], sv.inputs[2]};
                const float* msgs[3] = {sv.messages[0], sv.messages[1], sv.messages[2]};
                const float* nws[3] = {
                    l.attn_q_inp_norm, l.attn_k_inp_norm, l.attn_v_inp_norm
                };
                apply_controls_gpu(
                    arena.blas,
                    sv,
                    srcs,
                    dsts,
                    msgs,
                    nws,
                    *loop,
                    0,
                    3,
                    rows,
                    stream,
                    fast_small ? q8_dsts : nullptr
                );
            }
            in_q = sv.inputs[0];
            in_k = sv.inputs[1];
            in_v = sv.inputs[2];
        }

        // 2. Q, K, V, R, sink, gate (+ dynamic conv taps on full-attn layers)
        auto prep_input = [&](const float* x_f32) {
            launch_quantize_q8(x_f32, sv.x_q8, std::size_t(rows) * G::n_embd, stream);
        };

        if (rows == 1u) {
            // All inputs already quantized in sv.x_q8 by Step 1 -> ONE fused launch!
            if (shared_swa) {
                const Q8Block* q8s[1] = {sv.x_q8};
                const float* f32s[1] = {in_q};
                launch_fused_decode_proj_multi(
                    {{&l.wq, sv.q, 0u},
                     {&l.wrel, sv.r_cur, 0u},
                     {&l.wsink, sv.sinks, 0u},
                     {&l.wgate, sv.gate, 0u},
                     {&l.wk, sv.k_raw, 0u},
                     {&l.wv, sv.v_raw, 0u}},
                    q8s,
                    f32s,
                    1u,
                    stream
                );
            } else {
                const Q8Block* q8s[3] = {
                    sv.x_q8, sv.x_q8 + kEmbdBlocks, sv.x_q8 + 2u * kEmbdBlocks
                };
                const float* f32s[3] = {in_q, in_k, in_v};
                if (!l.is_swa) {
                    launch_fused_decode_proj_multi(
                        {{&l.wq, sv.q, 0u},
                         {&l.wrel, sv.r_cur, 0u},
                         {&l.wsink, sv.sinks, 0u},
                         {&l.wgate, sv.gate, 0u},
                         {&l.wk, sv.k_raw, 1u},
                         {&l.wk_conv_proj, sv.k_dyn, 1u},
                         {&l.wv, sv.v_raw, 2u},
                         {&l.wv_conv_proj, sv.v_dyn, 2u}},
                        q8s,
                        f32s,
                        3u,
                        stream
                    );
                } else {
                    launch_fused_decode_proj_multi(
                        {{&l.wq, sv.q, 0u},
                         {&l.wrel, sv.r_cur, 0u},
                         {&l.wsink, sv.sinks, 0u},
                         {&l.wgate, sv.gate, 0u},
                         {&l.wk, sv.k_raw, 1u},
                         {&l.wv, sv.v_raw, 2u}},
                        q8s,
                        f32s,
                        3u,
                        stream
                    );
                }
            }
        } else if (fast_small) {
            // Small-batch verify (2 <= rows <= 8): all inputs already quantized in
            // sv.x_q8 by Step 1 -> ONE fused multi-row projection megakernel!
            if (shared_swa) {
                const Q8Block* q8s[1] = {sv.x_q8};
                const float* f32s[1] = {in_q};
                launch_fused_verify_proj_multi(
                    {{&l.wq, sv.q, 0u},
                     {&l.wrel, sv.r_cur, 0u},
                     {&l.wsink, sv.sinks, 0u},
                     {&l.wgate, sv.gate, 0u},
                     {&l.wk, sv.k_raw, 0u},
                     {&l.wv, sv.v_raw, 0u}},
                    q8s,
                    f32s,
                    1u,
                    rows,
                    stream
                );
            } else {
                const Q8Block* q8s[3] = {
                    sv.x_q8, sv.x_q8 + q8_slot_stride, sv.x_q8 + 2u * q8_slot_stride
                };
                const float* f32s[3] = {in_q, in_k, in_v};
                if (!l.is_swa) {
                    launch_fused_verify_proj_multi(
                        {{&l.wq, sv.q, 0u},
                         {&l.wrel, sv.r_cur, 0u},
                         {&l.wsink, sv.sinks, 0u},
                         {&l.wgate, sv.gate, 0u},
                         {&l.wk, sv.k_raw, 1u},
                         {&l.wk_conv_proj, sv.k_dyn, 1u},
                         {&l.wv, sv.v_raw, 2u},
                         {&l.wv_conv_proj, sv.v_dyn, 2u}},
                        q8s,
                        f32s,
                        3u,
                        rows,
                        stream
                    );
                } else {
                    launch_fused_verify_proj_multi(
                        {{&l.wq, sv.q, 0u},
                         {&l.wrel, sv.r_cur, 0u},
                         {&l.wsink, sv.sinks, 0u},
                         {&l.wgate, sv.gate, 0u},
                         {&l.wk, sv.k_raw, 1u},
                         {&l.wv, sv.v_raw, 2u}},
                        q8s,
                        f32s,
                        3u,
                        rows,
                        stream
                    );
                }
            }
        } else {
            prep_input(in_q);
            project_matrix(arena.blas, l.wq, in_q, sv.x_q8, sv.q, rows, stream);
            project_matrix(arena.blas, l.wrel, in_q, sv.x_q8, sv.r_cur, rows, stream);
            project_matrix(arena.blas, l.wsink, in_q, sv.x_q8, sv.sinks, rows, stream);
            project_matrix(arena.blas, l.wgate, in_q, sv.x_q8, sv.gate, rows, stream);
            if (shared_swa) {
                project_matrix(arena.blas, l.wk, in_k, sv.x_q8, sv.k_raw, rows, stream);
                project_matrix(arena.blas, l.wv, in_v, sv.x_q8, sv.v_raw, rows, stream);
            } else {
                prep_input(in_k);
                project_matrix(arena.blas, l.wk, in_k, sv.x_q8, sv.k_raw, rows, stream);
                if (!l.is_swa)
                    project_matrix(
                        arena.blas,
                        l.wk_conv_proj,
                        in_k,
                        sv.x_q8,
                        sv.k_dyn,
                        rows,
                        stream
                    );
                prep_input(in_v);
                project_matrix(arena.blas, l.wv, in_v, sv.x_q8, sv.v_raw, rows, stream);
                if (!l.is_swa)
                    project_matrix(
                        arena.blas,
                        l.wv_conv_proj,
                        in_v,
                        sv.x_q8,
                        sv.v_dyn,
                        rows,
                        stream
                    );
            }
        }

        // 3 & 4. K/V causal short convolutions + Q/K/R clip + V head RMSNorm + tau +
        // Q8_0 KV mirror store (fused into ONE launch for rows == 1!).
        const float kv_conv_scale = l.is_swa ? (1.0f / std::sqrt(5.0f)) : (1.0f / 3.0f);
        auto run_conv = [&](const float* src,
                            const float* const w[G::n_conv],
                            const float* dyn,
                            const float* residual,
                            std::size_t ch_offset,
                            unsigned channels,
                            float* dst,
                            float scale) {
            float* cstate = slot_conv + ch_offset * G::n_conv_hist;
            const unsigned grid_x = (channels + 255u) / 256u;
            const unsigned hw = dyn ? (channels / unsigned(G::n_kv_heads)) : 0u;
            if (rows == 1u) {
                inkling_shortconv_single_kernel<<<grid_x, 256, 0, stream>>>(
                    src,
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                    dyn,
                    residual,
                    cstate,
                    dst,
                    channels,
                    hw,
                    scale
                );
                checked(cudaGetLastError());
            } else {
                inkling_shortconv_multi_kernel<<<dim3(grid_x, rows), 256, 0, stream>>>(
                    src,
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                    dyn,
                    residual,
                    cstate,
                    dst,
                    rows,
                    channels,
                    dyn ? unsigned(G::n_kv_heads) : 0u,
                    hw,
                    scale
                );
                checked(cudaGetLastError());
                inkling_shortconv_commit_kernel<<<grid_x, 256, 0, stream>>>(
                    src,
                    cstate,
                    rows,
                    channels,
                    conv_snapshots,
                    snap_stride_floats,
                    slot * G::n_conv_channels + ch_offset
                );
                checked(cudaGetLastError());
            }
        };

        auto& mirror = arena.mirrors.at(slot);
        auto* m_keys = reinterpret_cast<unsigned char*>(mirror.data);
        auto* m_vals = m_keys + mirror.capacity * G::kv_q8_row_bytes;
        const std::size_t swa_win =
            l.is_swa ? G::slot_kv_capacity(slot, desc_.context) : 0;
        const unsigned ring_cap = l.is_swa ? unsigned(2 * swa_win) : 0u;
        const unsigned ring_mask =
            (ring_cap && (ring_cap & (ring_cap - 1u)) == 0u) ? (ring_cap - 1u) : 0u;

        if (rows == 1u) {
            inkling_kv_conv_qkvr_store_decode_kernel<<<64, 128, 0, stream>>>(
                sv.q,
                sv.r_cur,
                sv.k_raw,
                sv.v_raw,
                l.attn_k_conv[0],
                l.attn_k_conv[1],
                l.attn_k_conv[2],
                l.attn_k_conv[3],
                l.is_swa ? nullptr : sv.k_dyn,
                slot_conv,
                l.attn_v_conv[0],
                l.attn_v_conv[1],
                l.attn_v_conv[2],
                l.attn_v_conv[3],
                l.is_swa ? nullptr : sv.v_dyn,
                slot_conv + G::n_embd_k_gqa * G::n_conv_hist,
                kv_conv_scale,
                l.attn_q_clip,
                l.attn_rel_clip,
                m_keys,
                m_vals,
                d_step_params,
                base_position,
                ring_cap,
                ring_mask,
                l.is_swa
            );
            checked(cudaGetLastError());
        } else {
            run_conv(
                sv.k_raw,
                l.attn_k_conv,
                l.is_swa ? nullptr : sv.k_dyn,
                nullptr,
                0,
                unsigned(G::n_embd_k_gqa),
                sv.k,
                kv_conv_scale
            );
            run_conv(
                sv.v_raw,
                l.attn_v_conv,
                l.is_swa ? nullptr : sv.v_dyn,
                nullptr,
                G::n_embd_k_gqa,
                unsigned(G::n_embd_k_gqa),
                sv.v,
                kv_conv_scale
            );
            inkling_qkvr_prep_kv_store_kernel<<<dim3(rows, 64), 128, 0, stream>>>(
                sv.q,
                sv.r_cur,
                sv.k,
                sv.v,
                l.attn_q_clip,
                l.attn_rel_clip,
                m_keys,
                m_vals,
                d_step_params,
                base_position,
                ring_cap,
                ring_mask,
                l.is_swa
            );
            checked(cudaGetLastError());
        }

        // 5. Fused Inkling Q8_0 attention + virtual sink + sigmoid output gate
        //    (+ fused Q8 store into sv.x_q8 for decode / small turns!):
        const float qk_scale = 1.0f / std::sqrt(float(G::head_dim));
        bool wo_q8_ready = false;
        if (d_step_params) {
            const unsigned splits = l.is_swa ? kDecodeSwaSplits : graph_full_segs;
            inkling_decode_attention_q8_kernel<<<
                dim3(G::n_kv_heads, splits, rows),
                128,
                0,
                stream>>>(
                sv.q,
                sv.r_cur,
                l.attn_rel_bias,
                m_keys,
                m_vals,
                sv.attn_partial,
                d_step_params,
                0u,
                unsigned(swa_win),
                ring_cap,
                ring_mask,
                qk_scale
            );
            checked(cudaGetLastError());
            inkling_res_attention_combine_gated_kernel<<<
                dim3(rows, G::n_heads),
                128,
                0,
                stream>>>(
                sv.attn_partial,
                sv.sinks,
                sv.gate,
                sv.attn_out,
                d_step_params,
                0u,
                unsigned(swa_win),
                splits,
                l.wo.kind != kWKindF32 ? sv.x_q8 : nullptr
            );
            checked(cudaGetLastError());
            wo_q8_ready = true;
        } else if (rows >= 16u) {
            Q8Block* fa2_q8 = l.wo.kind != kWKindF32 ? sv.x_q8 : nullptr;
            inkling_prefill_fa2_q8_kernel<<<
                dim3((rows + 15u) / 16u, G::n_kv_heads),
                192,
                0,
                stream>>>(
                sv.q,
                sv.r_cur,
                l.attn_rel_bias,
                m_keys,
                m_vals,
                sv.sinks,
                sv.gate,
                sv.attn_out,
                rows,
                base_position,
                unsigned(swa_win),
                ring_cap,
                ring_mask,
                qk_scale,
                fa2_q8
            );
            checked(cudaGetLastError());
            wo_q8_ready = (fa2_q8 != nullptr);
        } else {
            const unsigned splits = l.is_swa ? kDecodeSwaSplits : kDecodeFullSplits;
            inkling_decode_attention_q8_kernel<<<
                dim3(G::n_kv_heads, splits, rows),
                128,
                0,
                stream>>>(
                sv.q,
                sv.r_cur,
                l.attn_rel_bias,
                m_keys,
                m_vals,
                sv.attn_partial,
                nullptr,
                base_position,
                unsigned(swa_win),
                ring_cap,
                ring_mask,
                qk_scale
            );
            checked(cudaGetLastError());
            inkling_res_attention_combine_gated_kernel<<<
                dim3(rows, G::n_heads),
                128,
                0,
                stream>>>(
                sv.attn_partial,
                sv.sinks,
                sv.gate,
                sv.attn_out,
                nullptr,
                base_position,
                unsigned(swa_win),
                splits,
                l.wo.kind != kWKindF32 ? sv.x_q8 : nullptr
            );
            checked(cudaGetLastError());
            wo_q8_ready = true;
        }

        // 6. attn_output projection -> attn_post_conv (+ fused residual add or 6-layer
        //    block push; fused into ONE launch for rows == 1!).
        const float post_conv_scale = 1.0f / std::sqrt(5.0f);
        float* ffn_inp = cur_alt;
        if (rows == 1u) {
            float* block_push_dst = nullptr;
            if (ip % G::n_block_size == 0) {
                block_push_dst = blocks[n_blocks];
                ++n_blocks;
            }
            float* attn_cstate = slot_conv + (2 * G::n_embd_k_gqa) * G::n_conv_hist;
            auto launch_wo_fused = [&](auto kind_tag) {
                constexpr int K = decltype(kind_tag)::value;
                inkling_wo_postconv_decode_kernel<K>
                    <<<unsigned(G::n_embd) / 8u, 128, 0, stream>>>(
                        l.wo.qs,
                        l.wo.scales,
                        sv.x_q8,
                        sv.attn_out,
                        l.wo.qs_row_bytes,
                        l.attn_post_conv[0],
                        l.attn_post_conv[1],
                        l.attn_post_conv[2],
                        l.attn_post_conv[3],
                        attn_cstate,
                        cur_in,
                        block_push_dst,
                        ffn_inp,
                        post_conv_scale
                    );
                checked(cudaGetLastError());
            };
            if (l.wo.kind == kWKindF32)
                launch_wo_fused(std::integral_constant<int, kWKindF32>{});
            else if (l.wo.kind == kWKindQ8_0)
                launch_wo_fused(std::integral_constant<int, kWKindQ8_0>{});
            else
                launch_wo_fused(std::integral_constant<int, kWKindIQ4_NL>{});
        } else {
            if (!wo_q8_ready && l.wo.kind != kWKindF32) {
                launch_quantize_q8(
                    sv.attn_out, sv.x_q8, std::size_t(rows) * G::n_embd_q, stream
                );
            }
            project_matrix(
                arena.blas, l.wo, sv.attn_out, sv.x_q8, sv.inputs[0], rows, stream
            );
            if (ip % G::n_block_size == 0) {
                checked(cudaMemcpyAsync(
                    blocks[n_blocks],
                    cur_in,
                    std::size_t(rows) * G::n_embd * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream
                ));
                ++n_blocks;
                run_conv(
                    sv.inputs[0],
                    l.attn_post_conv,
                    nullptr,
                    nullptr,
                    2 * G::n_embd_k_gqa,
                    unsigned(G::n_embd),
                    ffn_inp,
                    post_conv_scale
                );
            } else {
                run_conv(
                    sv.inputs[0],
                    l.attn_post_conv,
                    nullptr,
                    cur_in,
                    2 * G::n_embd_k_gqa,
                    unsigned(G::n_embd),
                    ffn_inp,
                    post_conv_scale
                );
            }
        }

        // 7. FFN input: mix(blocks, ffn_inp, ffn_res_query) -> optional loop ctrl ->
        // ffn_norm (+ fused Q8 store into sv.x_q8 for rows <= 8!)
        float* ffn_h = sv.inputs[0];
        {
            MixStatesArgs margs{};
            for (unsigned b = 0; b < n_blocks; ++b)
                margs.states[b] = blocks[b];
            margs.states[n_blocks] = ffn_inp;
            margs.n_states = n_blocks + 1u;
            margs.n_queries = 1u;
            margs.query = l.ffn_res_query;
            margs.outputs[0] = ffn_h;
            margs.outputs_q8[0] = (fast_small && !has_messages) ? sv.x_q8 : nullptr;
            margs.norm_w[0] = has_messages ? nullptr : l.ffn_norm;
            inkling_mix_states_norm_kernel<<<rows, 256, 0, stream>>>(margs);
            checked(cudaGetLastError());
            if (has_messages) {
                const float* s1[1] = {ffn_h};
                float* d1[1] = {ffn_h};
                const float* m1[1] = {sv.messages[3]};
                const float* n1[1] = {l.ffn_norm};
                Q8Block* q1[1] = {sv.x_q8};
                apply_controls_gpu(
                    arena.blas,
                    sv,
                    s1,
                    d1,
                    m1,
                    n1,
                    *loop,
                    3,
                    1,
                    rows,
                    stream,
                    fast_small ? q1 : nullptr
                );
            }
        }

        // 8. MoE Router + Expert execution (sv.x_q8 already populated for rows <= 8!)
        if (rows == 1u && d_step_params) {
            auto launch_router_fused = [&](auto kind_tag) {
                constexpr int K = decltype(kind_tag)::value;
                inkling_moe_router_route_decode_kernel<K><<<64, 64, 0, stream>>>(
                    l.wffn_router.qs,
                    l.wffn_router.scales,
                    sv.x_q8,
                    ffn_h,
                    l.wffn_router.qs_row_bytes,
                    l.has_exp_bias ? l.ffn_exp_probs_b : nullptr,
                    sv.router_logits,
                    sv.router_done,
                    sv.row_experts,
                    sv.row_weights
                );
                checked(cudaGetLastError());
            };
            if (l.wffn_router.kind == kWKindF32)
                launch_router_fused(std::integral_constant<int, kWKindF32>{});
            else if (l.wffn_router.kind == kWKindQ8_0)
                launch_router_fused(std::integral_constant<int, kWKindQ8_0>{});
            else
                launch_router_fused(std::integral_constant<int, kWKindIQ4_NL>{});
        } else {
            if (!fast_small)
                prep_input(ffn_h);
            project_matrix(
                arena.blas,
                l.wffn_router,
                ffn_h,
                sv.x_q8,
                sv.router_logits,
                rows,
                stream
            );
            inkling_moe_route_kernel<<<rows, G::n_experts, 0, stream>>>(
                sv.router_logits,
                l.has_exp_bias ? l.ffn_exp_probs_b : nullptr,
                sv.row_experts,
                sv.row_weights
            );
            checked(cudaGetLastError());
        }

        if (phase == LayerPhase::PreMoe)
            return cur_in;

        float* moe_out = sv.inputs[1];
        if (!l.all_experts_resident) {
            require(ws && cancel && failed, "inkling_hybrid_workspace");
            run_hybrid_layer_moe(
                *ws, arena, sv, l, ip, ffn_h, moe_out, rows, *cancel, *failed, stream
            );
        } else if (rows == 1u) {
            // Fused indirect-GPU decode path (100% CUDA Graph compatible, zero D2H!):
            // 2 launches total: gate_up_situ_q8 -> down_reduce + ffn_post_conv +
            // residual!
            const bool write_q8 = (l.down_kind != kWKindF32);
            auto* act_q8_buf = reinterpret_cast<Q8Block*>(sv.act_out);
            auto launch_gu = [&](auto kind_tag) {
                constexpr int K = decltype(kind_tag)::value;
                if (write_q8) {
                    inkling_moe_decode_gate_up_situ_kernel<K, false, true>
                        <<<dim3(G::n_ff_exp / 32u, G::n_experts_used),
                           256,
                           0,
                           stream>>>(
                            sv.row_experts,
                            l.d_gate_up_ptrs,
                            sv.x_q8,
                            ffn_h,
                            sv.act_out,
                            l.gate_up_qs_row_bytes,
                            l.gate_up_scales_offset,
                            act_q8_buf
                        );
                } else {
                    inkling_moe_decode_gate_up_situ_kernel<K, false, false>
                        <<<dim3((G::n_ff_exp + 3u) / 4u, G::n_experts_used),
                           128,
                           0,
                           stream>>>(
                            sv.row_experts,
                            l.d_gate_up_ptrs,
                            sv.x_q8,
                            ffn_h,
                            sv.act_out,
                            l.gate_up_qs_row_bytes,
                            l.gate_up_scales_offset
                        );
                }
                checked(cudaGetLastError());
            };
            if (l.gate_up_kind == kWKindF32)
                launch_gu(std::integral_constant<int, kWKindF32>{});
            else if (l.gate_up_kind == kWKindQ8_0)
                launch_gu(std::integral_constant<int, kWKindQ8_0>{});
            else
                launch_gu(std::integral_constant<int, kWKindIQ4_NL>{});

            float* ffn_cstate =
                slot_conv + (2 * G::n_embd_k_gqa + G::n_embd) * G::n_conv_hist;
            auto launch_dn = [&](auto kind_tag) {
                constexpr int K = decltype(kind_tag)::value;
                inkling_moe_decode_down_reduce_kernel<K, false>
                    <<<(G::n_embd + 7u) / 8u, 256, 0, stream>>>(
                        sv.row_experts,
                        sv.row_weights,
                        l.d_down_ptrs,
                        act_q8_buf,
                        sv.act_out,
                        dst_cur,
                        l.down_qs_row_bytes,
                        l.down_scales_offset,
                        l.ffn_post_conv[0],
                        l.ffn_post_conv[1],
                        l.ffn_post_conv[2],
                        l.ffn_post_conv[3],
                        ffn_cstate,
                        ffn_inp,
                        post_conv_scale
                    );
                checked(cudaGetLastError());
            };
            if (l.down_kind == kWKindF32)
                launch_dn(std::integral_constant<int, kWKindF32>{});
            else if (l.down_kind == kWKindQ8_0)
                launch_dn(std::integral_constant<int, kWKindQ8_0>{});
            else
                launch_dn(std::integral_constant<int, kWKindIQ4_NL>{});
            return dst_cur;
        } else if (
            rows <= 8u && l.gate_up_kind != kWKindF32 && l.down_kind != kWKindF32
        ) {
            // Compact active-expert small-batch verify MoE (2 <= rows <= 8):
            // 100% async GPU bucketing + LDG.128 fused gate_up_situ_q8 + down over
            // ONLY `total_slots` compact active-expert CTAs (reads each shared expert
            // weight ONCE across all m tokens, zero act_out HBM round-trip, zero
            // separate quantize_q8, CUDA Graph safe!).
            const std::size_t total_slots = std::size_t(rows) * G::n_experts_used;
            inkling_moe_bucket_gpu_kernel<<<1, 256, 0, stream>>>(
                sv.row_experts,
                unsigned(total_slots),
                sv.exp_offsets,
                sv.exp_token_idx,
                sv.exp_slot_for_rk,
                sv.active_experts
            );
            checked(cudaGetLastError());

            Q8Block* act_q8_buf = sv.x_q8 + std::size_t(rows) * (G::n_embd >> 5);
            auto launch_vgu = [&](auto kind_tag, auto maxm_tag) {
                constexpr int K = decltype(kind_tag)::value;
                constexpr unsigned M = decltype(maxm_tag)::value;
                inkling_moe_verify_gate_up_situ_q8_kernel<K, M>
                    <<<dim3(G::n_ff_exp / 32u, unsigned(total_slots)),
                       256,
                       0,
                       stream>>>(
                        sv.active_experts,
                        sv.exp_offsets,
                        sv.exp_token_idx,
                        l.d_gate_up_ptrs,
                        sv.x_q8,
                        l.gate_up_qs_row_bytes,
                        l.gate_up_scales_offset,
                        act_q8_buf
                    );
                checked(cudaGetLastError());
            };
            auto launch_vdn = [&](auto kind_tag, auto maxm_tag) {
                constexpr int K = decltype(kind_tag)::value;
                constexpr unsigned M = decltype(maxm_tag)::value;
                inkling_moe_verify_down_kernel<K, M>
                    <<<dim3(G::n_embd / 8u, unsigned(total_slots)), 256, 0, stream>>>(
                        sv.active_experts,
                        sv.exp_offsets,
                        l.d_down_ptrs,
                        act_q8_buf,
                        sv.moe_in,
                        l.down_qs_row_bytes,
                        l.down_scales_offset
                    );
                checked(cudaGetLastError());
            };
            if (rows <= 4u) {
                if (l.gate_up_kind == kWKindQ8_0)
                    launch_vgu(
                        std::integral_constant<int, kWKindQ8_0>{},
                        std::integral_constant<unsigned, 4u>{}
                    );
                else
                    launch_vgu(
                        std::integral_constant<int, kWKindIQ4_NL>{},
                        std::integral_constant<unsigned, 4u>{}
                    );
                if (l.down_kind == kWKindQ8_0)
                    launch_vdn(
                        std::integral_constant<int, kWKindQ8_0>{},
                        std::integral_constant<unsigned, 4u>{}
                    );
                else
                    launch_vdn(
                        std::integral_constant<int, kWKindIQ4_NL>{},
                        std::integral_constant<unsigned, 4u>{}
                    );
            } else {
                if (l.gate_up_kind == kWKindQ8_0)
                    launch_vgu(
                        std::integral_constant<int, kWKindQ8_0>{},
                        std::integral_constant<unsigned, 8u>{}
                    );
                else
                    launch_vgu(
                        std::integral_constant<int, kWKindIQ4_NL>{},
                        std::integral_constant<unsigned, 8u>{}
                    );
                if (l.down_kind == kWKindQ8_0)
                    launch_vdn(
                        std::integral_constant<int, kWKindQ8_0>{},
                        std::integral_constant<unsigned, 8u>{}
                    );
                else
                    launch_vdn(
                        std::integral_constant<int, kWKindIQ4_NL>{},
                        std::integral_constant<unsigned, 8u>{}
                    );
            }

            inkling_moe_scatter_kernel<<<rows, 256, 0, stream>>>(
                sv.moe_in, sv.exp_slot_for_rk, sv.row_weights, moe_out
            );
            checked(cudaGetLastError());
        } else {
            // Prefill MoE (rows > 8 or F32 fallback): 100% async GPU-side CSR bucketing
            // + grouped tiled quantized MMQ kernels.
            const std::size_t total_slots = std::size_t(rows) * G::n_experts_used;
            inkling_moe_bucket_gpu_kernel<<<1, 256, 0, stream>>>(
                sv.row_experts,
                unsigned(total_slots),
                sv.exp_offsets,
                sv.exp_token_idx,
                sv.exp_slot_for_rk
            );
            checked(cudaGetLastError());

            // Grouped gate_up + fused SiTU + fused Q8 epilogue across all 128 experts
            // via INT8 Tensor Cores (`sv.x_q8[0..rows*72)` holds `ffn_q8`, while
            // `act_q8_buf` sits right after it at `sv.x_q8 + rows*72`, eliminating
            // act_out FP32 HBM round-trips and 48 launch_quantize_q8 passes!).
            Q8Block* act_q8_buf = sv.x_q8 + std::size_t(rows) * (G::n_embd >> 5);
            const bool gu_wrote_q8 = launch_moe_prefill_gu<false, false>(
                l.gate_up_kind,
                unsigned(G::n_experts),
                rows,
                sv.exp_offsets,
                sv.exp_token_idx,
                l.d_gate_up_ptrs,
                sv.x_q8,
                ffn_h,
                sv.act_out,
                l.gate_up_qs_row_bytes,
                l.gate_up_scales_offset,
                nullptr,
                stream,
                l.down_kind != kWKindF32 ? act_q8_buf : nullptr
            );

            if (l.down_kind != kWKindF32 && !gu_wrote_q8) {
                launch_quantize_q8(
                    sv.act_out, act_q8_buf, total_slots * G::n_ff_exp, stream
                );
            }

            // Grouped down projection across all 128 experts via INT8 Tensor Cores.
            launch_moe_prefill_dn<false, false>(
                l.down_kind,
                unsigned(G::n_experts),
                rows,
                sv.exp_offsets,
                l.d_down_ptrs,
                act_q8_buf,
                sv.act_out,
                sv.moe_in,
                l.down_qs_row_bytes,
                l.down_scales_offset,
                nullptr,
                stream
            );

            inkling_moe_scatter_kernel<<<rows, 256, 0, stream>>>(
                sv.moe_in, sv.exp_slot_for_rk, sv.row_weights, moe_out
            );
            checked(cudaGetLastError());
        }

        // 9. ffn_post_conv + fused residual add with ffn_inp -> cur_in
        run_conv(
            moe_out,
            l.ffn_post_conv,
            nullptr,
            ffn_inp,
            2 * G::n_embd_k_gqa + G::n_embd,
            unsigned(G::n_embd),
            dst_cur,
            post_conv_scale
        );
        return dst_cur;
    }

    void run_output_head_gpu(
        const ScratchViews& sv,
        float* const blocks[4],
        unsigned n_blocks,
        const float* cur,
        unsigned rows,
        bool run_argmax,
        const StepParams* d_step_params,
        cudaStream_t stream,
        const unsigned* d_subset_ids = nullptr,
        unsigned subset_count = 0u,
        bool fuse_argmax_only = false,
        bool verify_multi_argmax = false
    ) const {
        if (verify_multi_argmax && rows > 1u && rows <= 8u && !d_subset_ids) {
            // All `rows` hidden states -> mix + rms_norm + Q8 -> single-pass multi-row
            // LM head argmax (reads output.weight ONCE for all rows!).
            MixStatesArgs margs{};
            for (unsigned b = 0; b < n_blocks; ++b)
                margs.states[b] = blocks[b];
            margs.states[n_blocks] = cur;
            margs.n_states = n_blocks + 1u;
            margs.n_queries = 1u;
            margs.query = d_out_res_query_;
            margs.outputs[0] = sv.inputs[0];
            margs.outputs_q8[0] = (output_kind_ != kWKindF32) ? sv.x_q8 : nullptr;
            margs.norm_w[0] = d_out_norm_;
            margs.row_offset = 0u;
            inkling_mix_states_norm_kernel<<<rows, 256, 0, stream>>>(margs);
            checked(cudaGetLastError());

            auto* scratch_b = reinterpret_cast<std::byte*>(sv.logits);
            auto* p_val = reinterpret_cast<float*>(scratch_b);
            auto* p_idx = reinterpret_cast<unsigned*>(scratch_b + 8192u);
            auto* p_bad = reinterpret_cast<unsigned*>(scratch_b + 16384u);
            auto* d_out = reinterpret_cast<ArgmaxResult*>(scratch_b + 24576u);
            const unsigned out_dim = unsigned(G::n_vocab_unpadded);
            auto launch_multi = [&](auto kind_tag) {
                constexpr int K = decltype(kind_tag)::value;
                inkling_output_argmax_multi_kernel<K, 8u><<<256, 256, 0, stream>>>(
                    d_output_chunks_,
                    output_chunk_count_,
                    sv.x_q8,
                    sv.inputs[0],
                    output_qs_row_bytes_,
                    out_dim,
                    rows,
                    p_val,
                    p_idx,
                    p_bad
                );
                checked(cudaGetLastError());
            };
            if (output_kind_ == kWKindF32)
                launch_multi(std::integral_constant<int, kWKindF32>{});
            else if (output_kind_ == kWKindQ8_0)
                launch_multi(std::integral_constant<int, kWKindQ8_0>{});
            else
                launch_multi(std::integral_constant<int, kWKindIQ4_NL>{});
            inkling_argmax_stage2_multi_kernel<<<rows, 256, 0, stream>>>(
                p_val, p_idx, p_bad, d_out
            );
            checked(cudaGetLastError());
            return;
        }

        // Last row only: mix(blocks, cur, out_res_query) + fused rms_norm(out_norm)
        MixStatesArgs margs{};
        for (unsigned b = 0; b < n_blocks; ++b)
            margs.states[b] = blocks[b];
        margs.states[n_blocks] = cur;
        margs.n_states = n_blocks + 1u;
        margs.n_queries = 1u;
        margs.query = d_out_res_query_;
        margs.outputs[0] = sv.inputs[0];
        margs.outputs_q8[0] = (output_kind_ != kWKindF32) ? sv.x_q8 : nullptr;
        margs.norm_w[0] = d_out_norm_;
        margs.row_offset = rows - 1u;
        inkling_mix_states_norm_kernel<<<1, 256, 0, stream>>>(margs);
        checked(cudaGetLastError());

        const unsigned out_dim = (d_subset_ids && subset_count > 0u)
                                     ? subset_count
                                     : unsigned(G::n_vocab_unpadded);
        if (run_argmax && fuse_argmax_only && !d_subset_ids) {
            auto launch_fused = [&](auto kind_tag) {
                constexpr int K = decltype(kind_tag)::value;
                inkling_output_argmax_fused_kernel<K><<<256, 256, 0, stream>>>(
                    d_output_chunks_,
                    output_chunk_count_,
                    sv.x_q8,
                    sv.inputs[0],
                    output_qs_row_bytes_,
                    out_dim,
                    d_step_params,
                    sv.argmax_p_val,
                    sv.argmax_p_idx,
                    sv.argmax_p_bad
                );
                checked(cudaGetLastError());
            };
            if (output_kind_ == kWKindF32)
                launch_fused(std::integral_constant<int, kWKindF32>{});
            else if (output_kind_ == kWKindQ8_0)
                launch_fused(std::integral_constant<int, kWKindQ8_0>{});
            else
                launch_fused(std::integral_constant<int, kWKindIQ4_NL>{});
            inkling_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
                sv.argmax_p_val, sv.argmax_p_idx, sv.argmax_p_bad, sv.argmax_out
            );
            checked(cudaGetLastError());
            return;
        }

        const unsigned grid = (out_dim + 7u) / 8u;
        if (output_kind_ == kWKindF32)
            inkling_output_softcap_kernel<kWKindF32><<<grid, 128, 0, stream>>>(
                d_output_chunks_,
                output_chunk_count_,
                sv.x_q8,
                sv.inputs[0],
                sv.logits,
                output_qs_row_bytes_,
                out_dim,
                d_subset_ids
            );
        else if (output_kind_ == kWKindQ8_0)
            inkling_output_softcap_kernel<kWKindQ8_0><<<grid, 128, 0, stream>>>(
                d_output_chunks_,
                output_chunk_count_,
                sv.x_q8,
                sv.inputs[0],
                sv.logits,
                output_qs_row_bytes_,
                out_dim,
                d_subset_ids
            );
        else
            inkling_output_softcap_kernel<kWKindIQ4_NL><<<grid, 128, 0, stream>>>(
                d_output_chunks_,
                output_chunk_count_,
                sv.x_q8,
                sv.inputs[0],
                sv.logits,
                output_qs_row_bytes_,
                out_dim,
                d_subset_ids
            );
        checked(cudaGetLastError());

        if (run_argmax) {
            inkling_argmax_stage1_kernel<<<256, 256, 0, stream>>>(
                sv.logits,
                unsigned(G::n_vocab_unpadded),
                d_step_params,
                sv.argmax_p_val,
                sv.argmax_p_idx,
                sv.argmax_p_bad
            );
            checked(cudaGetLastError());
            inkling_argmax_stage2_kernel<<<1, 256, 0, stream>>>(
                sv.argmax_p_val, sv.argmax_p_idx, sv.argmax_p_bad, sv.argmax_out
            );
            checked(cudaGetLastError());
        }
    }

    // Complete 48-slot decode + output head captured inside a single CUDA Graph.
    // Uses zero-copy residual buffer rotation across passes 0/1/2 (eliminating all
    // 7 loop-pass D2D cudaMemcpyAsync nodes!).
    void run_graph_body_decode(
        CudaDeviceOperations& arena,
        const ScratchViews& sv,
        float* conv_base,
        const StepParams* d_step_params,
        unsigned full_segs,
        bool run_argmax,
        bool fuse_argmax_only,
        cudaStream_t stream
    ) const {
        float* cur = sv.residual[0];
        float* cur_alt = sv.residual[1];
        float* prelude = nullptr;
        float* bank0 = nullptr;
        float* bank_out = nullptr;
        float* blocks[4] = {
            sv.residual[5], sv.residual[6], sv.residual[7], sv.residual[8]
        };
        unsigned n_blocks = 0;

        // Prelude: ip 0..5 (slots 0..5); ip=0 saves input in blocks[0] = r[5]
        for (std::size_t ip = 0; ip < G::loop_start; ++ip) {
            cur = run_layer_gpu(
                arena,
                sv,
                conv_base,
                ip,
                ip,
                cur,
                cur_alt,
                blocks,
                n_blocks,
                false,
                nullptr,
                d_step_params,
                0u,
                1u,
                full_segs,
                stream
            );
        }

        // Looped core: passes 0, 1, 2 over ip 6..17 (zero D2D copies via buffer
        // rotation) Pass 0: cur=r[0], blocks={r[5], r[6]=prelude, r[7]=bank0, r[8]}
        // Pass 1: bank0=r[7], bank_out=r[0], ip=6 reads r[6]->r[2], blocks={r[5], r[3],
        // r[4], r[8]} Pass 2: bank0=r[4], bank_out=r[2], ip=6 reads r[6]->r[0],
        // blocks={r[5], r[7], r[8], r[3]}
        for (std::size_t pass = 0; pass < G::loop_passes; ++pass) {
            float* pass_first_out = nullptr;
            if (pass == 1) {
                prelude = sv.residual[6];  // saved by pass 0 ip=6 block_push_dst
                bank0 = sv.residual[7];
                bank_out = sv.residual[0];
                cur = prelude;
                pass_first_out = sv.residual[2];
                blocks[1] = sv.residual[3];
                blocks[2] = sv.residual[4];
                blocks[3] = sv.residual[8];
                n_blocks = 1u;
            } else if (pass == 2) {
                bank0 = sv.residual[4];
                bank_out = sv.residual[2];
                cur = prelude;
                pass_first_out = sv.residual[0];
                blocks[1] = sv.residual[7];
                blocks[2] = sv.residual[8];
                blocks[3] = sv.residual[3];
                n_blocks = 1u;
            }
            for (std::size_t ip = G::loop_start; ip < G::loop_end; ++ip) {
                const std::size_t slot = pass == 0
                                             ? ip
                                             : G::n_phys + (pass - 1) * G::loop_core_len
                                                   + (ip - G::loop_start);
                const LoopLayerGpu* loop = nullptr;
                if (pass > 0) {
                    loop = &gpu_loops_[ip - G::loop_start];
                    MixStatesArgs margs{};
                    margs.states[0] = bank0;
                    margs.states[1] = bank_out;
                    margs.n_states = 2u;
                    margs.n_queries = G::loop_ctrl_count;
                    margs.query = loop->msg_query;
                    for (unsigned q = 0; q < G::loop_ctrl_count; ++q)
                        margs.outputs[q] = sv.messages[q];
                    inkling_mix_states_norm_kernel<<<1, 256, 0, stream>>>(margs);
                    checked(cudaGetLastError());
                }
                float* step_out = (ip == G::loop_start) ? pass_first_out : nullptr;
                cur = run_layer_gpu(
                    arena,
                    sv,
                    conv_base,
                    slot,
                    ip,
                    cur,
                    cur_alt,
                    blocks,
                    n_blocks,
                    pass > 0,
                    loop,
                    d_step_params,
                    0u,
                    1u,
                    full_segs,
                    stream,
                    nullptr,
                    nullptr,
                    nullptr,
                    LayerPhase::All,
                    step_out
                );
            }
        }

        // Coda: ip 18..23 (slots 18..23)
        for (std::size_t ip = G::loop_end; ip < G::n_phys; ++ip) {
            cur = run_layer_gpu(
                arena,
                sv,
                conv_base,
                ip,
                ip,
                cur,
                cur_alt,
                blocks,
                n_blocks,
                false,
                nullptr,
                d_step_params,
                0u,
                1u,
                full_segs,
                stream
            );
        }

        run_output_head_gpu(
            sv,
            blocks,
            n_blocks,
            cur,
            1u,
            run_argmax,
            d_step_params,
            stream,
            nullptr,
            0u,
            fuse_argmax_only
        );
    }

    // Captures piecewise CUDA Graphs for hybrid single-GPU decode, splitting
    // around each offloaded layer's MoE call so 100% of attention, conv, norm,
    // router, pure-GPU MoE (including the entire 36-slot looped core when
    // resident), and output head execute via CUDA Graphs.
    void capture_hybrid_decode_graphs(
        CudaDeviceOperations& arena,
        const ScratchViews& sv,
        float* conv_base,
        const StepParams* d_step_params,
        unsigned full_segs,
        bool run_argmax,
        bool fuse_argmax_only,
        cudaStream_t stream
    ) const {
        float* cur = sv.residual[0];
        float* cur_alt = sv.residual[1];
        float* prelude = nullptr;
        float* bank0 = nullptr;
        float* bank_out = nullptr;
        float* blocks[4] = {
            sv.residual[5], sv.residual[6], sv.residual[7], sv.residual[8]
        };
        unsigned n_blocks = 0;
        bool capturing = false;

        auto begin_piece = [&]() {
            checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            capturing = true;
        };
        auto end_piece = [&](bool has_moe, std::size_t moe_ip) {
            cudaGraph_t graph = nullptr;
            checked(cudaStreamEndCapture(stream, &graph));
            capturing = false;
            cudaGraphExec_t exec = nullptr;
            try {
                checked(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                cudaGraphDestroy(graph);
                graph = nullptr;
                arena.inkling_hybrid_steps.push_back({exec, moe_ip, has_moe});
            } catch (...) {
                if (graph)
                    cudaGraphDestroy(graph);
                if (exec)
                    cudaGraphExecDestroy(exec);
                throw;
            }
        };

        auto emit_slot = [&](std::size_t slot,
                             std::size_t ip,
                             bool has_messages,
                             const LoopLayerGpu* loop,
                             float* step_out = nullptr) {
            if (gpu_layers_[ip].all_experts_resident) {
                cur = run_layer_gpu(
                    arena,
                    sv,
                    conv_base,
                    slot,
                    ip,
                    cur,
                    cur_alt,
                    blocks,
                    n_blocks,
                    has_messages,
                    loop,
                    d_step_params,
                    0u,
                    1u,
                    full_segs,
                    stream,
                    nullptr,
                    nullptr,
                    nullptr,
                    LayerPhase::All,
                    step_out
                );
            } else {
                cur = run_layer_gpu(
                    arena,
                    sv,
                    conv_base,
                    slot,
                    ip,
                    cur,
                    cur_alt,
                    blocks,
                    n_blocks,
                    has_messages,
                    loop,
                    d_step_params,
                    0u,
                    1u,
                    full_segs,
                    stream,
                    nullptr,
                    nullptr,
                    nullptr,
                    LayerPhase::PreMoe,
                    step_out
                );
                end_piece(true, ip);
                begin_piece();
                cur = run_layer_gpu(
                    arena,
                    sv,
                    conv_base,
                    slot,
                    ip,
                    cur,
                    cur_alt,
                    blocks,
                    n_blocks,
                    has_messages,
                    loop,
                    d_step_params,
                    0u,
                    1u,
                    full_segs,
                    stream,
                    nullptr,
                    nullptr,
                    nullptr,
                    LayerPhase::PostMoe,
                    step_out
                );
            }
        };

        try {
            begin_piece();

            // Prelude: ip 0..5 (slots 0..5)
            for (std::size_t ip = 0; ip < G::loop_start; ++ip)
                emit_slot(ip, ip, false, nullptr);

            // Looped core: passes 0, 1, 2 over ip 6..17 (zero D2D copies via buffer
            // rotation)
            for (std::size_t pass = 0; pass < G::loop_passes; ++pass) {
                float* pass_first_out = nullptr;
                if (pass == 1) {
                    prelude = sv.residual[6];
                    bank0 = sv.residual[7];
                    bank_out = sv.residual[0];
                    cur = prelude;
                    pass_first_out = sv.residual[2];
                    blocks[1] = sv.residual[3];
                    blocks[2] = sv.residual[4];
                    blocks[3] = sv.residual[8];
                    n_blocks = 1u;
                } else if (pass == 2) {
                    bank0 = sv.residual[4];
                    bank_out = sv.residual[2];
                    cur = prelude;
                    pass_first_out = sv.residual[0];
                    blocks[1] = sv.residual[7];
                    blocks[2] = sv.residual[8];
                    blocks[3] = sv.residual[3];
                    n_blocks = 1u;
                }
                for (std::size_t ip = G::loop_start; ip < G::loop_end; ++ip) {
                    const std::size_t slot =
                        pass == 0 ? ip
                                  : G::n_phys + (pass - 1) * G::loop_core_len
                                        + (ip - G::loop_start);
                    const LoopLayerGpu* loop = nullptr;
                    if (pass > 0) {
                        loop = &gpu_loops_[ip - G::loop_start];
                        MixStatesArgs margs{};
                        margs.states[0] = bank0;
                        margs.states[1] = bank_out;
                        margs.n_states = 2u;
                        margs.n_queries = G::loop_ctrl_count;
                        margs.query = loop->msg_query;
                        for (unsigned q = 0; q < G::loop_ctrl_count; ++q)
                            margs.outputs[q] = sv.messages[q];
                        inkling_mix_states_norm_kernel<<<1, 256, 0, stream>>>(margs);
                        checked(cudaGetLastError());
                    }
                    emit_slot(
                        slot,
                        ip,
                        pass > 0,
                        loop,
                        (ip == G::loop_start) ? pass_first_out : nullptr
                    );
                }
            }

            // Coda: ip 18..23 (slots 18..23)
            for (std::size_t ip = G::loop_end; ip < G::n_phys; ++ip)
                emit_slot(ip, ip, false, nullptr);

            run_output_head_gpu(
                sv,
                blocks,
                n_blocks,
                cur,
                1u,
                run_argmax,
                d_step_params,
                stream,
                nullptr,
                0u,
                fuse_argmax_only
            );
            end_piece(false, 0);
        } catch (...) {
            if (capturing) {
                cudaGraph_t discard = nullptr;
                cudaStreamEndCapture(stream, &discard);
                if (discard)
                    cudaGraphDestroy(discard);
            }
            arena.invalidate_inkling_graph();
            throw;
        }
    }

    // Complete 48-slot eager prefill, or 1-row without logits.
    void run_eager_forward(
        DeviceWorkspace& ws,
        CudaDeviceOperations& arena,
        const ScratchViews& sv,
        float* conv_base,
        const StepParams* d_step_params,
        std::size_t rows,
        std::size_t position,
        bool need_head,
        bool run_argmax,
        const std::function<void(const char*, std::size_t)>& progress,
        const std::atomic_bool& cancel,
        const std::atomic_bool& failed,
        cudaStream_t stream,
        const unsigned* d_subset_ids = nullptr,
        unsigned subset_count = 0u,
        float* conv_snapshots = nullptr,
        std::size_t snap_stride_floats = 0,
        bool verify_multi_argmax = false,
        float* const* mtp_taps = nullptr,
        float* verify_multi_logits = nullptr,
        bool use_step_params_for_layers = false
    ) const {
        const StepParams* layer_sp =
            use_step_params_for_layers ? d_step_params : nullptr;
        const unsigned layer_full_segs = layer_sp ? kDecodeFullSplits : 0u;
        float* cur = sv.residual[0];
        float* cur_alt = sv.residual[1];
        float* prelude = sv.residual[2];
        float* bank0 = sv.residual[3];
        float* bank_out = sv.residual[4];
        float* blocks[4] = {
            sv.residual[5], sv.residual[6], sv.residual[7], sv.residual[8]
        };
        unsigned n_blocks = 0;
        std::size_t visit = 0;
        const std::size_t row_bytes = rows * G::n_embd * sizeof(float);

        // Prelude: ip 0..5
        for (std::size_t ip = 0; ip < G::loop_start; ++ip) {
            stop(cancel, failed);
            if (mtp_taps && ip == 5u) {
                checked(cudaMemcpyAsync(
                    mtp_taps[0], cur, row_bytes, cudaMemcpyDeviceToDevice, stream
                ));
            }
            cur = run_layer_gpu(
                arena,
                sv,
                conv_base,
                ip,
                ip,
                cur,
                cur_alt,
                blocks,
                n_blocks,
                false,
                nullptr,
                layer_sp,
                unsigned(position),
                unsigned(rows),
                layer_full_segs,
                stream,
                &ws,
                &cancel,
                &failed,
                LayerPhase::All,
                nullptr,
                conv_snapshots,
                snap_stride_floats
            );
            if (progress)
                progress("layer", ++visit);
        }

        checked(
            cudaMemcpyAsync(prelude, cur, row_bytes, cudaMemcpyDeviceToDevice, stream)
        );

        // Looped core: passes 0, 1, 2
        for (std::size_t pass = 0; pass < G::loop_passes; ++pass) {
            if (pass > 0) {
                checked(cudaMemcpyAsync(
                    bank0, blocks[2], row_bytes, cudaMemcpyDeviceToDevice, stream
                ));
                checked(cudaMemcpyAsync(
                    bank_out, cur, row_bytes, cudaMemcpyDeviceToDevice, stream
                ));
                checked(cudaMemcpyAsync(
                    cur, prelude, row_bytes, cudaMemcpyDeviceToDevice, stream
                ));
                n_blocks = 1u;
            }
            for (std::size_t ip = G::loop_start; ip < G::loop_end; ++ip) {
                stop(cancel, failed);
                if (mtp_taps) {
                    if (pass == 1u && ip == 11u) {
                        checked(cudaMemcpyAsync(
                            mtp_taps[1],
                            cur,
                            row_bytes,
                            cudaMemcpyDeviceToDevice,
                            stream
                        ));
                    } else if (pass == 2u && ip == 17u) {
                        checked(cudaMemcpyAsync(
                            mtp_taps[2],
                            cur,
                            row_bytes,
                            cudaMemcpyDeviceToDevice,
                            stream
                        ));
                    }
                }
                const std::size_t slot = pass == 0
                                             ? ip
                                             : G::n_phys + (pass - 1) * G::loop_core_len
                                                   + (ip - G::loop_start);
                const LoopLayerGpu* loop = nullptr;
                if (pass > 0) {
                    loop = &gpu_loops_[ip - G::loop_start];
                    MixStatesArgs margs{};
                    margs.states[0] = bank0;
                    margs.states[1] = bank_out;
                    margs.n_states = 2u;
                    margs.n_queries = G::loop_ctrl_count;
                    margs.query = loop->msg_query;
                    for (unsigned q = 0; q < G::loop_ctrl_count; ++q)
                        margs.outputs[q] = sv.messages[q];
                    inkling_mix_states_norm_kernel<<<unsigned(rows), 256, 0, stream>>>(
                        margs
                    );
                    checked(cudaGetLastError());
                }
                cur = run_layer_gpu(
                    arena,
                    sv,
                    conv_base,
                    slot,
                    ip,
                    cur,
                    cur_alt,
                    blocks,
                    n_blocks,
                    pass > 0,
                    loop,
                    layer_sp,
                    unsigned(position),
                    unsigned(rows),
                    layer_full_segs,
                    stream,
                    &ws,
                    &cancel,
                    &failed,
                    LayerPhase::All,
                    nullptr,
                    conv_snapshots,
                    snap_stride_floats
                );
                if (progress)
                    progress("layer", ++visit);
            }
        }

        // Coda: ip 18..23
        for (std::size_t ip = G::loop_end; ip < G::n_phys; ++ip) {
            stop(cancel, failed);
            cur = run_layer_gpu(
                arena,
                sv,
                conv_base,
                ip,
                ip,
                cur,
                cur_alt,
                blocks,
                n_blocks,
                false,
                nullptr,
                layer_sp,
                unsigned(position),
                unsigned(rows),
                layer_full_segs,
                stream,
                &ws,
                &cancel,
                &failed,
                LayerPhase::All,
                nullptr,
                conv_snapshots,
                snap_stride_floats
            );
            if (progress)
                progress("layer", ++visit);
        }

        if (mtp_taps) {
            // Logical visit 48: post-output_norm hidden state for ALL rows.
            MixStatesArgs margs{};
            for (unsigned b = 0; b < n_blocks; ++b)
                margs.states[b] = blocks[b];
            margs.states[n_blocks] = cur;
            margs.n_states = n_blocks + 1u;
            margs.n_queries = 1u;
            margs.query = d_out_res_query_;
            margs.outputs[0] = mtp_taps[3];
            margs.outputs_q8[0] =
                (verify_multi_logits && output_kind_ != kWKindF32) ? sv.x_q8 : nullptr;
            margs.norm_w[0] = d_out_norm_;
            margs.row_offset = 0u;
            inkling_mix_states_norm_kernel<<<unsigned(rows), 256, 0, stream>>>(margs);
            checked(cudaGetLastError());
        }

        if (need_head) {
            if (verify_multi_logits && rows >= 1u && rows <= 8u && !d_subset_ids) {
                const float* hidden_all = mtp_taps ? mtp_taps[3] : sv.inputs[0];
                if (!mtp_taps) {
                    MixStatesArgs margs{};
                    for (unsigned b = 0; b < n_blocks; ++b)
                        margs.states[b] = blocks[b];
                    margs.states[n_blocks] = cur;
                    margs.n_states = n_blocks + 1u;
                    margs.n_queries = 1u;
                    margs.query = d_out_res_query_;
                    margs.outputs[0] = sv.inputs[0];
                    margs.outputs_q8[0] =
                        (output_kind_ != kWKindF32) ? sv.x_q8 : nullptr;
                    margs.norm_w[0] = d_out_norm_;
                    margs.row_offset = 0u;
                    inkling_mix_states_norm_kernel<<<unsigned(rows), 256, 0, stream>>>(
                        margs
                    );
                    checked(cudaGetLastError());
                }
                auto launch_logits = [&](auto kind_tag) {
                    constexpr int K = decltype(kind_tag)::value;
                    inkling_output_logits_multi_kernel<K, true, 8u>
                        <<<256, 256, 0, stream>>>(
                            d_output_chunks_,
                            output_chunk_count_,
                            sv.x_q8,
                            hidden_all,
                            output_qs_row_bytes_,
                            unsigned(G::n_vocab_unpadded),
                            unsigned(rows),
                            verify_multi_logits
                        );
                    checked(cudaGetLastError());
                };
                if (output_kind_ == kWKindF32)
                    launch_logits(std::integral_constant<int, kWKindF32>{});
                else if (output_kind_ == kWKindQ8_0)
                    launch_logits(std::integral_constant<int, kWKindQ8_0>{});
                else
                    launch_logits(std::integral_constant<int, kWKindIQ4_NL>{});
            } else {
                run_output_head_gpu(
                    sv,
                    blocks,
                    n_blocks,
                    cur,
                    unsigned(rows),
                    run_argmax,
                    d_step_params,
                    stream,
                    d_subset_ids,
                    subset_count,
                    false,
                    verify_multi_argmax
                );
            }
        }
    }
};

}  // namespace inkling_gpu_detail
