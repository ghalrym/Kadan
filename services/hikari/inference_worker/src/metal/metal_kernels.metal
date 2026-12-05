#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Shared parameter structs (keep bit-identical with metal_compute.mm)
// ============================================================================

struct GgufTables {
    uint iq3xxs[256];
    ulong iq2s[1024];
    uint iq3s[512];
    int iq4nl[16];
};

// Encoding IDs matching kadan::gguf::Encoding order, plus 12 = F32.
enum : uint {
    ENC_Q3_K = 0,
    ENC_Q4_K = 1,
    ENC_Q5_K = 2,
    ENC_Q8_0 = 3,
    ENC_Q6_K = 4,
    ENC_IQ3_XXS = 5,
    ENC_IQ4_NL = 6,
    ENC_IQ4_XS = 7,
    ENC_IQ2_S = 8,
    ENC_IQ3_S = 9,
    ENC_BF16 = 10,
    ENC_F16 = 11,
    ENC_F32 = 12,
};

struct MatvecParams {
    uint encoding;
    uint rows;       // 1..8
    uint in_dim;
    uint out_dim;
    uint row_bytes;  // bytes per packed weight row
    uint has_bias;
};

struct DequantParams {
    uint encoding;
    uint in_dim;
    uint out_rows;
    uint row_bytes;
};

struct AddBiasParams {
    uint rows;
    uint cols;
};

struct AttendParams {
    uint rows;
    uint keys;
    uint heads;
    uint kv_heads;
    uint dim;
    uint causal_queries;
    uint window;
    uint query_offset;
    float scale;
};

struct CachedAttendParams {
    uint rows;
    uint position;
    uint heads;
    uint kv_heads;
    uint dim;
    uint segments;
    uint has_selected;
    float scale;
};

struct InklingAttendParams {
    uint rows;
    uint position;
    uint heads;
    uint kv_heads;
    uint dim;
    uint rel_dim;
    uint rel_extent;
    uint window;
    uint ring_cap;
    uint ring_mask;
    uint segments;
    float scale;
};

struct DeltaParams {
    uint rows;
    uint channels;
    uint key_heads;
    uint value_heads;
    uint dim;
    uint kernel_size;
    uint sigmoid_gate;
    float eps;
};

// ============================================================================
// Low-level unaligned byte & half/bf16 helpers matching gguf_quantization.hpp
// ============================================================================

inline float load_f16(const device uchar* b) {
    ushort bits = ushort(b[0]) | (ushort(b[1]) << 8);
    return float(as_type<half>(bits));
}

inline float load_bf16(const device uchar* b) {
    uint bits = (uint(b[0]) | (uint(b[1]) << 8)) << 16;
    return as_type<float>(bits);
}

inline uint load_u32(const device uchar* b) {
    return uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16) | (uint(b[3]) << 24);
}

inline float load_f32(const device uchar* b) {
    return as_type<float>(load_u32(b));
}

// Decode 8 consecutive values starting at `element` (multiple of 8) within one block.
inline void decode_run_8(
    uint encoding,
    const device uchar* block,
    uint element,
    constant GgufTables& tables,
    thread float out[8]
) {
    switch (encoding) {
    case ENC_F32: {
        for (uint i = 0; i < 8; ++i)
            out[i] = load_f32(block + 4u * i);
        break;
    }
    case ENC_F16: {
        for (uint i = 0; i < 8; ++i)
            out[i] = load_f16(block + 2u * i);
        break;
    }
    case ENC_BF16: {
        for (uint i = 0; i < 8; ++i)
            out[i] = load_bf16(block + 2u * i);
        break;
    }
    case ENC_Q8_0: {
        const float d = load_f16(block);
        for (uint i = 0; i < 8; ++i) {
            const uint byte = block[2u + element + i];
            const int code = byte < 128u ? int(byte) : int(byte) - 256;
            out[i] = d * float(code);
        }
        break;
    }
    case ENC_IQ4_NL: {
        const float d = load_f16(block);
        for (uint i = 0; i < 8; ++i) {
            const uint e = element + i;
            const uint packed = block[2u + (e & 15u)];
            const uint idx = e < 16u ? (packed & 15u) : (packed >> 4);
            out[i] = d * float(tables.iq4nl[idx]);
        }
        break;
    }
    case ENC_Q4_K: {
        const uint group = element >> 5;
        const device uchar* scales = block + 4u;
        const uint scale =
            group < 4u ? (scales[group] & 63u)
                       : ((scales[group + 4u] & 15u) | ((scales[group - 4u] >> 6) << 4));
        const uint minimum =
            group < 4u ? (scales[group + 4u] & 63u)
                       : ((scales[group + 4u] >> 4) | ((scales[group] >> 6) << 4));
        const float scaled = load_f16(block) * float(scale);
        const float offset = load_f16(block + 2u) * float(minimum);
        const device uchar* codes = block + 16u + (element >> 6) * 32u;
        for (uint i = 0; i < 8; ++i) {
            const uint packed = codes[(element + i) & 31u];
            const uint code = (group & 1u) ? (packed >> 4) : (packed & 15u);
            out[i] = scaled * float(code) - offset;
        }
        break;
    }
    case ENC_Q5_K: {
        const uint group = element >> 5;
        const device uchar* scales = block + 4u;
        const uint scale =
            group < 4u ? (scales[group] & 63u)
                       : ((scales[group + 4u] & 15u) | ((scales[group - 4u] >> 6) << 4));
        const uint minimum =
            group < 4u ? (scales[group + 4u] & 63u)
                       : ((scales[group + 4u] >> 4) | ((scales[group] >> 6) << 4));
        const float scaled = load_f16(block) * float(scale);
        const float offset = load_f16(block + 2u) * float(minimum);
        const uint high_mask = 1u << group;
        const device uchar* highs = block + 16u;
        const device uchar* codes = block + 48u + (element >> 6) * 32u;
        for (uint i = 0; i < 8; ++i) {
            const uint lane = (element + i) & 31u;
            const uint packed = codes[lane];
            const uint low = (group & 1u) ? (packed >> 4) : (packed & 15u);
            const uint code = low + ((highs[lane] & high_mask) ? 16u : 0u);
            out[i] = scaled * float(code) - offset;
        }
        break;
    }
    case ENC_Q6_K: {
        const uint half_idx = element >> 7;
        const uint off = element & 127u;
        const uint quarter = off >> 5;
        const uint scale_byte =
            block[192u + half_idx * 8u + ((off & 31u) >> 4) + 2u * quarter];
        const int scale = scale_byte < 128u ? int(scale_byte) : int(scale_byte) - 256;
        const float factor = load_f16(block + 208u) * float(scale);
        for (uint i = 0; i < 8; ++i) {
            const uint lane = (off + i) & 31u;
            const uint packed = block[half_idx * 64u + lane + (quarter & 1u) * 32u];
            const uint low = quarter < 2u ? (packed & 15u) : (packed >> 4);
            const uint high =
                (block[128u + half_idx * 32u + lane] >> (2u * quarter)) & 3u;
            out[i] = factor * float(int(low | (high << 4)) - 32);
        }
        break;
    }
    case ENC_Q3_K: {
        const uint group = element >> 4;
        const device uchar* scales = block + 96u;
        const uint low = group < 8u ? (scales[group] & 15u) : (scales[group - 8u] >> 4);
        const uint high = (scales[8u + (group & 3u)] >> (2u * (group >> 2))) & 3u;
        const float factor = load_f16(block + 108u) * float(int(low | (high << 4)) - 32);
        const uint shift = 2u * ((element & 127u) >> 5);
        const uint high_mask = 1u << (element >> 5);
        const device uchar* codes = block + 32u + (element >> 7) * 32u;
        for (uint i = 0; i < 8; ++i) {
            const uint lane = (element + i) & 31u;
            const int code =
                int((codes[lane] >> shift) & 3u) - ((block[lane] & high_mask) ? 0 : 4);
            out[i] = factor * float(code);
        }
        break;
    }
    case ENC_IQ3_XXS: {
        const uint group = element >> 5;
        const uint pair = (element & 31u) >> 3;
        const uint aux = load_u32(block + 66u + 4u * group);
        const float scale = (load_f16(block) * (0.5f + float(aux >> 28))) * 0.5f;
        uint signs = (aux >> (7u * pair)) & 127u;
        uint parity = signs;
        parity ^= parity >> 4;
        parity ^= parity >> 2;
        parity ^= parity >> 1;
        signs |= (parity & 1u) << 7;
        const uint g0 = tables.iq3xxs[block[2u + group * 8u + 2u * pair]];
        const uint g1 = tables.iq3xxs[block[2u + group * 8u + 2u * pair + 1u]];
        for (uint i = 0; i < 8; ++i) {
            const uint g = i < 4u ? g0 : g1;
            const float mag = scale * float((g >> (8u * (i & 3u))) & 255u);
            out[i] = ((signs >> i) & 1u) ? -mag : mag;
        }
        break;
    }
    case ENC_IQ4_XS: {
        const uint group = element >> 5;
        const uint within = element & 31u;
        const uint high_scales = uint(block[2]) | (uint(block[3]) << 8);
        const int scale = int(((block[4u + (group >> 1)] >> (4u * (group & 1u))) & 15u)
                              | (((high_scales >> (2u * group)) & 3u) << 4))
                          - 32;
        const float factor = load_f16(block) * float(scale);
        for (uint i = 0; i < 8; ++i) {
            const uint at = within + i;
            const uint packed = block[8u + group * 16u + (at & 15u)];
            const uint idx = at < 16u ? (packed & 15u) : (packed >> 4);
            out[i] = factor * float(tables.iq4nl[idx]);
        }
        break;
    }
    case ENC_IQ2_S: {
        const uint group = element >> 5;
        const uint quarter = (element & 31u) >> 3;
        const uint nibble = quarter < 2u ? (block[74u + group] & 15u)
                                         : (uint(block[74u + group]) >> 4);
        const float scale = (load_f16(block) * (0.5f + float(nibble))) * 0.25f;
        const uint index =
            uint(block[2u + group * 4u + quarter])
            | ((uint(block[66u + group]) << (8u - 2u * quarter)) & 0x300u);
        const uint signs = block[34u + group * 4u + quarter];
        const ulong grid = tables.iq2s[index];
        for (uint i = 0; i < 8; ++i) {
            const float mag = scale * float(uint(grid >> (8u * i)) & 255u);
            out[i] = ((signs >> i) & 1u) ? -mag : mag;
        }
        break;
    }
    case ENC_IQ3_S: {
        const uint group = element >> 5;
        const uint quarter = (element & 31u) >> 3;
        const uint nibble = (group & 1u) ? (uint(block[106u + (group >> 1)]) >> 4)
                                         : (block[106u + (group >> 1)] & 15u);
        const float scale = load_f16(block) * float(int(1u + 2u * nibble));
        const uint high = block[66u + group];
        const uint signs = block[74u + group * 4u + quarter];
        const uint idx0 =
            uint(block[2u + group * 8u + 2u * quarter])
            | ((high << (8u - 2u * quarter)) & 256u);
        const uint idx1 =
            uint(block[2u + group * 8u + 2u * quarter + 1u])
            | ((high << (7u - 2u * quarter)) & 256u);
        const uint g0 = tables.iq3s[idx0];
        const uint g1 = tables.iq3s[idx1];
        for (uint i = 0; i < 8; ++i) {
            const uint g = i < 4u ? g0 : g1;
            const float mag = scale * float((g >> (8u * (i & 3u))) & 255u);
            out[i] = ((signs >> i) & 1u) ? -mag : mag;
        }
        break;
    }
    default: {
        for (uint i = 0; i < 8; ++i)
            out[i] = 0.0f;
        break;
    }
    }
}

inline uint encoding_block_values(uint enc) {
    if (enc == ENC_F32 || enc == ENC_BF16 || enc == ENC_F16)
        return 1u;
    if (enc == ENC_Q8_0 || enc == ENC_IQ4_NL)
        return 32u;
    return 256u;
}

inline uint encoding_block_bytes(uint enc) {
    switch (enc) {
    case ENC_Q3_K:    return 110u;
    case ENC_Q4_K:    return 144u;
    case ENC_Q5_K:    return 176u;
    case ENC_Q8_0:    return 34u;
    case ENC_Q6_K:    return 210u;
    case ENC_IQ3_XXS: return 98u;
    case ENC_IQ4_NL:  return 18u;
    case ENC_IQ4_XS:  return 136u;
    case ENC_IQ2_S:   return 82u;
    case ENC_IQ3_S:   return 110u;
    case ENC_BF16:    return 2u;
    case ENC_F16:     return 2u;
    case ENC_F32:     return 4u;
    default:          return 0u;
    }
}

// ============================================================================
// Packed GGUF / BF16 / F32 multi-row decode matvec (rows 1..8)
// 4 simdgroups (128 threads) per threadgroup -> 4 output rows per threadgroup.
// Each simdgroup (32 lanes) reduces one output row across `in_dim`.
// ============================================================================

kernel void kadan_gguf_matvec(
    const device uchar* weights   [[buffer(0)]],
    const device float* input     [[buffer(1)]],
    const device float* bias      [[buffer(2)]],
    device float* output          [[buffer(3)]],
    constant GgufTables& tables   [[buffer(4)]],
    constant MatvecParams& p      [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sgitg                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint out_row = tgid * 4u + sgitg;
    if (out_row >= p.out_dim)
        return;

    const device uchar* wrow = weights + ulong(out_row) * ulong(p.row_bytes);
    float acc[8];
    for (uint r = 0; r < 8; ++r)
        acc[r] = 0.0f;

    const uint bvals = encoding_block_values(p.encoding);
    const uint bbytes = encoding_block_bytes(p.encoding);

    if (p.encoding == ENC_F32) {
        const device float* wf = reinterpret_cast<const device float*>(wrow);
        for (uint c = lane; c < p.in_dim; c += 32u) {
            const float w = wf[c];
            for (uint r = 0; r < p.rows; ++r)
                acc[r] = fma(w, input[ulong(r) * p.in_dim + c], acc[r]);
        }
    } else if (p.encoding == ENC_BF16) {
        const device ushort* wb = reinterpret_cast<const device ushort*>(wrow);
        for (uint c = lane; c < p.in_dim; c += 32u) {
            const float w = as_type<float>(uint(wb[c]) << 16);
            for (uint r = 0; r < p.rows; ++r)
                acc[r] = fma(w, input[ulong(r) * p.in_dim + c], acc[r]);
        }
    } else if (p.encoding == ENC_F16) {
        const device half* wh = reinterpret_cast<const device half*>(wrow);
        for (uint c = lane; c < p.in_dim; c += 32u) {
            const float w = float(wh[c]);
            for (uint r = 0; r < p.rows; ++r)
                acc[r] = fma(w, input[ulong(r) * p.in_dim + c], acc[r]);
        }
    } else {
        // Quantized block encodings: each lane decodes 8-element runs strided by 256.
        const uint runs = p.in_dim >> 3;
        const uint runs_per_block = bvals >> 3;
        for (uint run_idx = lane; run_idx < runs; run_idx += 32u) {
            const uint blk = run_idx / runs_per_block;
            const uint elem = (run_idx % runs_per_block) << 3;
            const device uchar* block = wrow + ulong(blk) * bbytes;
            float vals[8];
            decode_run_8(p.encoding, block, elem, tables, vals);
            const uint col = run_idx << 3;
            for (uint r = 0; r < p.rows; ++r) {
                const device float* x = input + ulong(r) * p.in_dim + col;
                float s = acc[r];
                for (uint i = 0; i < 8; ++i)
                    s = fma(vals[i], x[i], s);
                acc[r] = s;
            }
        }
    }

    const float b = p.has_bias ? bias[out_row] : 0.0f;
    for (uint r = 0; r < p.rows; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u)
            output[ulong(r) * p.out_dim + out_row] = sum + b;
    }
}

// ============================================================================
// Tile dequantization to F32 for MPSMatrixMultiplication prefill (rows > 8)
// Grid: ((in_dim / 8) * out_rows) threads (or in_dim * out_rows for scalar types)
// ============================================================================

kernel void kadan_gguf_dequant_f32(
    const device uchar* weights   [[buffer(0)]],
    device float* dst             [[buffer(1)]],
    constant GgufTables& tables   [[buffer(2)]],
    constant DequantParams& p     [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (p.encoding == ENC_BF16) {
        const ulong total = ulong(p.out_rows) * p.in_dim;
        if (ulong(gid) >= total)
            return;
        const uint row = gid / p.in_dim;
        const uint col = gid % p.in_dim;
        const device ushort* wb =
            reinterpret_cast<const device ushort*>(weights + ulong(row) * p.row_bytes);
        dst[gid] = as_type<float>(uint(wb[col]) << 16);
        return;
    }
    if (p.encoding == ENC_F16) {
        const ulong total = ulong(p.out_rows) * p.in_dim;
        if (ulong(gid) >= total)
            return;
        const uint row = gid / p.in_dim;
        const uint col = gid % p.in_dim;
        const device half* wh =
            reinterpret_cast<const device half*>(weights + ulong(row) * p.row_bytes);
        dst[gid] = float(wh[col]);
        return;
    }
    const uint runs_per_row = p.in_dim >> 3;
    const ulong total_runs = ulong(p.out_rows) * runs_per_row;
    if (ulong(gid) >= total_runs)
        return;
    const uint row = gid / runs_per_row;
    const uint run_idx = gid % runs_per_row;
    const uint bvals = encoding_block_values(p.encoding);
    const uint bbytes = encoding_block_bytes(p.encoding);
    const uint runs_per_block = bvals >> 3;
    const uint blk = run_idx / runs_per_block;
    const uint elem = (run_idx % runs_per_block) << 3;
    const device uchar* block =
        weights + ulong(row) * p.row_bytes + ulong(blk) * bbytes;
    float vals[8];
    decode_run_8(p.encoding, block, elem, tables, vals);
    device float* out = dst + ulong(row) * p.in_dim + (run_idx << 3);
    for (uint i = 0; i < 8; ++i)
        out[i] = vals[i];
}

kernel void kadan_add_bias_f32(
    device float* output          [[buffer(0)]],
    const device float* bias      [[buffer(1)]],
    constant AddBiasParams& p     [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    const ulong total = ulong(p.rows) * p.cols;
    if (ulong(gid) >= total)
        return;
    output[gid] += bias[gid % p.cols];
}

kernel void kadan_f32_to_f16(
    const device float* src       [[buffer(0)]],
    device half* dst              [[buffer(1)]],
    constant uint& count          [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid < count)
        dst[gid] = half(src[gid]);
}

// ============================================================================
// General multi-head / GQA attention (DenseCompute::attend)
// Grid: (rows, heads, 1), threadgroup: 128 threads (4 simdgroups)
// ============================================================================

kernel void kadan_attend(
    const device float* q         [[buffer(0)]],
    const device float* keys      [[buffer(1)]],
    const device float* values    [[buffer(2)]],
    device float* output          [[buffer(3)]],
    constant AttendParams& p      [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sgitg                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    constexpr uint kThreads = 128u;
    constexpr uint kWarps = 4u;
    threadgroup float query[256];
    threadgroup float scores[kWarps];

    const uint row = tgid.x;
    const uint head = tgid.y;
    const uint kv = head / (p.heads / p.kv_heads);
    const ulong kv_width = ulong(p.kv_heads) * p.dim;

    for (uint d = tid; d < p.dim; d += kThreads)
        query[d] = q[(ulong(row) * p.heads + head) * p.dim + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maximum = -INFINITY;
    float total = 0.0f;
    float acc[2] = {0.0f, 0.0f};

    for (uint first = 0; first < p.keys; first += kWarps) {
        const uint k = first + sgitg;
        const bool vis =
            (k < p.keys)
            && (row >= p.causal_queries || k <= row + p.query_offset)
            && (p.window == 0u || k + p.window > row + p.query_offset);
        if (vis) {
            const device float* kp = keys + ulong(k) * kv_width + ulong(kv) * p.dim;
            float dot = 0.0f;
            for (uint d = lane; d < p.dim; d += 32u)
                dot = fma(query[d], kp[d], dot);
            dot = simd_sum(dot);
            if (lane == 0u)
                scores[sgitg] = dot * p.scale;
        } else if (lane == 0u) {
            scores[sgitg] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tile = maximum;
        for (uint w = 0; w < kWarps; ++w)
            tile = max(tile, scores[w]);
        if (isfinite(tile)) {
            const float corr = isfinite(maximum) ? exp(maximum - tile) : 0.0f;
            total *= corr;
            acc[0] *= corr;
            acc[1] *= corr;
            for (uint w = 0; w < kWarps; ++w) {
                if (isfinite(scores[w])) {
                    const float prob = exp(scores[w] - tile);
                    total += prob;
                    const uint k_idx = first + w;
                    const device float* vp =
                        values + ulong(k_idx) * kv_width + ulong(kv) * p.dim;
                    for (uint i = 0; i < 2; ++i) {
                        const uint d = tid + i * kThreads;
                        if (d < p.dim)
                            acc[i] = fma(prob, vp[d], acc[i]);
                    }
                }
            }
            maximum = tile;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv = total > 0.0f ? (1.0f / total) : 0.0f;
    for (uint i = 0; i < 2; ++i) {
        const uint d = tid + i * kThreads;
        if (d < p.dim)
            output[(ulong(row) * p.heads + head) * p.dim + d] = acc[i] * inv;
    }
}

// ============================================================================
// Cached causal GQA attention (DenseCompute::attend_cached)
// ============================================================================

kernel void kadan_cached_attention(
    const device float* q         [[buffer(0)]],
    const device float* keys      [[buffer(1)]],
    const device float* values    [[buffer(2)]],
    device float* partial         [[buffer(3)]],
    const device uint* selected   [[buffer(4)]],
    const device uint* offsets    [[buffer(5)]],
    constant CachedAttendParams& p [[buffer(6)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sgitg                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    constexpr uint kThreads = 128u;
    constexpr uint kWarps = 4u;
    constexpr uint kSeg = 256u;
    threadgroup float query[256];
    threadgroup float scores[kWarps];

    const uint row = tgid.x;
    const uint head = tgid.y;
    const uint segment = tgid.z;
    const uint kv = head / (p.heads / p.kv_heads);
    const ulong width = ulong(p.kv_heads) * p.dim;
    const uint row_off = p.has_selected ? offsets[row] : 0u;
    const uint visible =
        p.has_selected ? (offsets[row + 1u] - row_off) : (p.position + row + 1u);
    const uint begin = segment * kSeg;
    const uint end = min(visible, begin + kSeg);

    for (uint d = tid; d < p.dim; d += kThreads)
        query[d] = q[(ulong(row) * p.heads + head) * p.dim + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maximum = -INFINITY;
    float total = 0.0f;
    float acc[2] = {0.0f, 0.0f};

    for (uint first = begin; first < end; first += kWarps) {
        const uint t = first + sgitg;
        if (t < end) {
            const uint k_pos = p.has_selected ? selected[row_off + t] : t;
            const device float* kp = keys + ulong(k_pos) * width + ulong(kv) * p.dim;
            float dot = 0.0f;
            for (uint d = lane; d < p.dim; d += 32u)
                dot = fma(query[d], kp[d], dot);
            dot = simd_sum(dot);
            if (lane == 0u)
                scores[sgitg] = dot * p.scale;
        } else if (lane == 0u) {
            scores[sgitg] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tile = maximum;
        for (uint w = 0; w < kWarps; ++w)
            tile = max(tile, scores[w]);
        const float corr = isfinite(maximum) ? exp(maximum - tile) : 0.0f;
        total *= corr;
        acc[0] *= corr;
        acc[1] *= corr;
        for (uint w = 0; w < kWarps && first + w < end; ++w) {
            const float prob = exp(scores[w] - tile);
            total += prob;
            const uint at = first + w;
            const uint v_pos = p.has_selected ? selected[row_off + at] : at;
            const device float* vp = values + ulong(v_pos) * width + ulong(kv) * p.dim;
            for (uint i = 0; i < 2; ++i) {
                const uint d = tid + i * kThreads;
                if (d < p.dim)
                    acc[i] = fma(prob, vp[d], acc[i]);
            }
        }
        maximum = tile;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* out =
        partial + ((ulong(row) * p.heads + head) * p.segments + segment) * (p.dim + 2u);
    if (tid == 0u) {
        out[0] = maximum;
        out[1] = total;
    }
    for (uint i = 0; i < 2; ++i) {
        const uint d = tid + i * kThreads;
        if (d < p.dim)
            out[2u + d] = acc[i];
    }
}

kernel void kadan_cached_attention_combine(
    const device float* partial   [[buffer(0)]],
    device float* out             [[buffer(1)]],
    constant CachedAttendParams& p [[buffer(2)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint2 tpg                     [[threads_per_threadgroup]]
) {
    const uint row = tgid.x;
    const uint head = tgid.y;
    const ulong stride = ulong(p.dim + 2u);
    const device float* in =
        partial + (ulong(row) * p.heads + head) * p.segments * stride;
    float maximum = -INFINITY;
    for (uint z = 0; z < p.segments; ++z)
        if (in[z * stride + 1u] > 0.0f)
            maximum = max(maximum, in[z * stride]);
    float total = 0.0f;
    for (uint z = 0; z < p.segments; ++z)
        if (in[z * stride + 1u] > 0.0f)
            total += in[z * stride + 1u] * exp(in[z * stride] - maximum);
    for (uint d = tid; d < p.dim; d += tpg.x) {
        float sum = 0.0f;
        for (uint z = 0; z < p.segments; ++z)
            if (in[z * stride + 1u] > 0.0f)
                sum += in[z * stride + 2u + d] * exp(in[z * stride] - maximum);
        out[(ulong(row) * p.heads + head) * p.dim + d] = sum / total;
    }
}

// ============================================================================
// Inkling 2 causal attention with FP16 KV mirror, relative bias & virtual sinks
// ============================================================================

kernel void kadan_inkling_attention(
    const device float* q          [[buffer(0)]],
    const device float* rel_q      [[buffer(1)]],
    const device float* rel_bias   [[buffer(2)]],
    const device half* keys        [[buffer(3)]],
    const device half* values      [[buffer(4)]],
    device float* partial          [[buffer(5)]],
    constant InklingAttendParams& p [[buffer(6)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr uint kThreads = 128u;
    constexpr uint kWarps = 4u;
    constexpr uint kSeg = 256u;
    threadgroup float query[256];
    threadgroup float rel_query[32];
    threadgroup float scores[kWarps];

    const uint row = tgid.x;
    const uint head = tgid.y;
    const uint segment = tgid.z;
    const uint kv = head / (p.heads / p.kv_heads);
    const uint pos_q = p.position + row;
    const uint pos_k_min =
        (p.window != 0u && pos_q + 1u > p.window) ? (pos_q + 1u - p.window) : 0u;
    const uint visible = pos_q - pos_k_min + 1u;
    const uint begin = segment * kSeg;
    const uint end = min(visible, begin + kSeg);
    const ulong width = ulong(p.kv_heads) * p.dim;

    for (uint d = tid; d < p.dim; d += kThreads)
        query[d] = q[(ulong(row) * p.heads + head) * p.dim + d];
    if (tid < p.rel_dim)
        rel_query[tid] = rel_q[(ulong(row) * p.heads + head) * p.rel_dim + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maximum = -INFINITY;
    float total = 0.0f;
    float acc[2] = {0.0f, 0.0f};

    for (uint first = begin; first < end; first += kWarps) {
        const uint t = first + sgitg;
        if (t < end) {
            const uint pos_k = pos_k_min + t;
            const uint slot_k = p.ring_mask != 0u ? (pos_k & p.ring_mask)
                                : (p.ring_cap != 0u ? (pos_k % p.ring_cap) : pos_k);
            const device half* kp = keys + ulong(slot_k) * width + ulong(kv) * p.dim;
            float dot = 0.0f;
            for (uint d = lane; d < p.dim; d += 32u)
                dot = fma(query[d], float(kp[d]), dot);
            dot = simd_sum(dot);
            const uint dist = pos_q - pos_k;
            float rel_dot = 0.0f;
            if (dist < p.rel_extent) {
                rel_dot = lane < p.rel_dim
                              ? rel_query[lane] * rel_bias[ulong(dist) * p.rel_dim + lane]
                              : 0.0f;
                rel_dot = simd_sum(rel_dot);
            }
            if (lane == 0u)
                scores[sgitg] = fma(dot, p.scale, rel_dot);
        } else if (lane == 0u) {
            scores[sgitg] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tile = maximum;
        for (uint w = 0; w < kWarps; ++w)
            tile = max(tile, scores[w]);
        const float corr = isfinite(maximum) ? exp(maximum - tile) : 0.0f;
        total *= corr;
        acc[0] *= corr;
        acc[1] *= corr;
        for (uint w = 0; w < kWarps && first + w < end; ++w) {
            const float prob = exp(scores[w] - tile);
            total += prob;
            const uint pos_k = pos_k_min + first + w;
            const uint slot_k = p.ring_mask != 0u ? (pos_k & p.ring_mask)
                                : (p.ring_cap != 0u ? (pos_k % p.ring_cap) : pos_k);
            const device half* vp = values + ulong(slot_k) * width + ulong(kv) * p.dim;
            for (uint i = 0; i < 2; ++i) {
                const uint d = tid + i * kThreads;
                if (d < p.dim)
                    acc[i] = fma(prob, float(vp[d]), acc[i]);
            }
        }
        maximum = tile;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* out =
        partial + ((ulong(row) * p.heads + head) * p.segments + segment) * (p.dim + 2u);
    if (tid == 0u) {
        out[0] = maximum;
        out[1] = total;
    }
    for (uint i = 0; i < 2; ++i) {
        const uint d = tid + i * kThreads;
        if (d < p.dim)
            out[2u + d] = acc[i];
    }
}

kernel void kadan_inkling_attention_combine(
    const device float* partial    [[buffer(0)]],
    const device float* sinks      [[buffer(1)]],
    device float* out              [[buffer(2)]],
    constant InklingAttendParams& p [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tpg                      [[threads_per_threadgroup]]
) {
    const uint row = tgid.x;
    const uint head = tgid.y;
    const ulong stride = ulong(p.dim + 2u);
    const device float* in =
        partial + (ulong(row) * p.heads + head) * p.segments * stride;
    const float sink_logit = sinks[ulong(row) * p.heads + head];
    float maximum = sink_logit;
    for (uint z = 0; z < p.segments; ++z)
        if (in[z * stride + 1u] > 0.0f)
            maximum = max(maximum, in[z * stride]);
    float total = exp(sink_logit - maximum);
    for (uint z = 0; z < p.segments; ++z)
        if (in[z * stride + 1u] > 0.0f)
            total += in[z * stride + 1u] * exp(in[z * stride] - maximum);
    for (uint d = tid; d < p.dim; d += tpg.x) {
        float sum = 0.0f;
        for (uint z = 0; z < p.segments; ++z)
            if (in[z * stride + 1u] > 0.0f)
                sum += in[z * stride + 2u + d] * exp(in[z * stride] - maximum);
        out[(ulong(row) * p.heads + head) * p.dim + d] = sum / total;
    }
}

// ============================================================================
// Gated Delta-Net recurrent kernels (Qwen 4 35B)
// ============================================================================

kernel void kadan_delta_conv(
    const device float* x          [[buffer(0)]],
    const device float* history    [[buffer(1)]],
    const device float* weights    [[buffer(2)]],
    device float* mixed            [[buffer(3)]],
    device float* next_history     [[buffer(4)]],
    constant DeltaParams& p        [[buffer(5)]],
    uint gid                       [[thread_position_in_grid]]
) {
    const uint past = p.kernel_size - 1u;
    if (ulong(gid) < ulong(past) * p.channels) {
        const uint k = gid / p.channels;
        const uint c = gid % p.channels;
        const uint source = p.rows + k;
        next_history[gid] =
            source < past ? history[ulong(source) * p.channels + c]
                          : x[ulong(source - past) * p.channels + c];
    }
    if (ulong(gid) >= ulong(p.rows) * p.channels)
        return;
    const uint r = gid / p.channels;
    const uint c = gid % p.channels;
    float sum = 0.0f;
    for (uint k = 0; k < past; ++k) {
        const int t = int(r) - int(past) + int(k);
        const float val = t < 0 ? history[ulong(int(past) + t) * p.channels + c]
                                : x[ulong(t) * p.channels + c];
        sum += val * weights[ulong(c) * p.kernel_size + k];
    }
    sum += x[gid] * weights[ulong(c) * p.kernel_size + past];
    mixed[gid] = sum / (1.0f + exp(-sum));
}

inline float tg_sum(
    float val,
    threadgroup float* shared,
    uint tid,
    uint sgitg,
    uint lane,
    uint num_warps
) {
    val = simd_sum(val);
    if (lane == 0u)
        shared[sgitg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint w = 0; w < num_warps; ++w)
        total += shared[w];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

kernel void kadan_delta_l2(
    device float* mixed            [[buffer(0)]],
    constant DeltaParams& p        [[buffer(1)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tpg                      [[threads_per_threadgroup]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup float shared[32];
    const uint row = tgid.x;
    const uint head = tgid.y;
    device float* x = mixed + ulong(row) * p.channels + ulong(head) * p.dim;
    float sum = 0.0f;
    for (uint d = tid; d < p.dim; d += tpg.x)
        sum += x[d] * x[d];
    sum = tg_sum(sum, shared, tid, sgitg, lane, (tpg.x + 31u) / 32u);
    const float scale = rsqrt(sum / float(p.dim) + p.eps / float(p.dim));
    const float width = rsqrt(float(p.dim));
    for (uint d = tid; d < p.dim; d += tpg.x)
        x[d] = x[d] * scale * width;
}

kernel void kadan_delta_heads(
    const device float* mixed      [[buffer(0)]],
    const device float* z          [[buffer(1)]],
    const device float* alpha      [[buffer(2)]],
    const device float* beta       [[buffer(3)]],
    const device float* dt         [[buffer(4)]],
    const device float* a          [[buffer(5)]],
    const device float* norm       [[buffer(6)]],
    device float* state            [[buffer(7)]],
    device float* output           [[buffer(8)]],
    constant DeltaParams& p        [[buffer(9)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tpg                       [[threads_per_threadgroup]],
    uint sgitg                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup float q[256];
    threadgroup float k[256];
    threadgroup float shared[32];
    const uint h = tgid;
    const uint j = tid;
    const uint kh = h % p.key_heads;
    const ulong inner = ulong(p.value_heads) * p.dim;
    device float* s = state + ulong(h) * p.dim * p.dim;
    const float scale = rsqrt(float(p.dim));
    const uint num_warps = (tpg + 31u) / 32u;

    for (uint r = 0; r < p.rows; ++r) {
        const device float* m = mixed + ulong(r) * p.channels;
        q[j] = m[kh * p.dim + j] * scale;
        k[j] = m[p.key_heads * p.dim + kh * p.dim + j];
        const float v = m[2u * p.key_heads * p.dim + h * p.dim + j];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float x = alpha[ulong(r) * p.value_heads + h] + dt[h];
        const float sp = x > 20.0f ? x : log(1.0f + exp(x));
        const float g = exp(sp * a[h]);
        const float b = 1.0f / (1.0f + exp(-beta[ulong(r) * p.value_heads + h]));

        float delta = v;
        for (uint i = 0; i < p.dim; ++i)
            delta -= s[i * p.dim + j] * g * k[i];
        delta *= b;

        float out = 0.0f;
        for (uint i = 0; i < p.dim; ++i) {
            const float val = s[i * p.dim + j] * g + k[i] * delta;
            s[i * p.dim + j] = val;
            out += val * q[i];
        }
        const float sum = tg_sum(out * out, shared, tid, sgitg, lane, num_warps);
        const float normalized = out * rsqrt(sum / float(p.dim) + p.eps) * norm[j];
        const float gate = z[ulong(r) * inner + ulong(h) * p.dim + j];
        output[ulong(r) * inner + ulong(h) * p.dim + j] =
            normalized
            * (p.sigmoid_gate ? (1.0f / (1.0f + exp(-gate)))
                              : (gate / (1.0f + exp(-gate))));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
