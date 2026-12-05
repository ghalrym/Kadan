#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort f32_to_bf16(float v) {
    uint bits = as_type<uint>(v);
    // Round-to-nearest-even to BF16 (matching IEEE/CUDA __float2bfloat16).
    uint rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return ushort((bits >> 16) | 0x0040u);  // quiet NaN
    return ushort((bits + rounding_bias) >> 16);
}

kernel void flux2_cast_bf16_to_f32(
    const device ushort* src [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant uint& n         [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid < n)
        dst[gid] = bf16_to_f32(src[gid]);
}

kernel void flux2_cast_f32_to_bf16(
    const device float* src  [[buffer(0)]],
    device ushort* dst       [[buffer(1)]],
    constant uint& n         [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid < n)
        dst[gid] = f32_to_bf16(src[gid]);
}

kernel void flux2_add_bias_f32(
    device float* out        [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    constant uint2& mn       [[buffer(2)]],  // (M, N)
    uint gid                 [[thread_position_in_grid]]
) {
    if (ulong(gid) < ulong(mn.x) * mn.y)
        out[gid] += bias[gid % mn.y];
}

kernel void flux2_add_bias_bf16(
    device ushort* out        [[buffer(0)]],
    const device ushort* bias [[buffer(1)]],
    constant uint2& mn        [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (ulong(gid) < ulong(mn.x) * mn.y)
        out[gid] = f32_to_bf16(bf16_to_f32(out[gid]) + bf16_to_f32(bias[gid % mn.y]));
}

kernel void flux2_add_f32(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* out     [[buffer(2)]],
    constant uint& n      [[buffer(3)]],
    uint gid              [[thread_position_in_grid]]
) {
    if (gid < n)
        out[gid] = a[gid] + b[gid];
}

kernel void flux2_add_bf16(
    const device ushort* a [[buffer(0)]],
    const device ushort* b [[buffer(1)]],
    device ushort* out     [[buffer(2)]],
    constant uint& n       [[buffer(3)]],
    uint gid               [[thread_position_in_grid]]
) {
    if (gid < n)
        out[gid] = f32_to_bf16(bf16_to_f32(a[gid]) + bf16_to_f32(b[gid]));
}

kernel void flux2_add_inplace_f32(
    device float* dst       [[buffer(0)]],
    const device float* src [[buffer(1)]],
    constant uint& n        [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid < n)
        dst[gid] += src[gid];
}

struct EmbedParams {
    uint vocab;
    uint dim;
    uint seq;
};

kernel void flux2_embed_bf16_to_f32(
    const device ushort* weight [[buffer(0)]],
    const device long* ids      [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant EmbedParams& p     [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (ulong(gid) >= ulong(p.seq) * p.dim)
        return;
    const uint s = gid / p.dim;
    const uint d = gid % p.dim;
    const long tok = ids[s];
    if (tok >= 0 && ulong(tok) < ulong(p.vocab))
        out[gid] = bf16_to_f32(weight[ulong(tok) * p.dim + d]);
    else
        out[gid] = 0.0f;
}

struct RmsParams {
    uint rows;
    uint dim;
    uint gamma_is_bf16;
    float eps;
};

kernel void flux2_rms_norm_f32(
    const device float* x      [[buffer(0)]],
    const device uchar* gamma  [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant RmsParams& p      [[buffer(3)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tpg                   [[threads_per_threadgroup]]
) {
    threadgroup float smem[256];
    if (row >= p.rows)
        return;
    const device float* xr = x + ulong(row) * p.dim;
    device float* yr = out + ulong(row) * p.dim;
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tpg)
        sum += xr[i] * xr[i];
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s)
            smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(smem[0] / float(p.dim) + p.eps);
    const device float* gf = reinterpret_cast<const device float*>(gamma);
    const device ushort* gb = reinterpret_cast<const device ushort*>(gamma);
    for (uint i = tid; i < p.dim; i += tpg) {
        const float g = p.gamma_is_bf16 ? bf16_to_f32(gb[i]) : gf[i];
        yr[i] = xr[i] * inv * g;
    }
}

kernel void flux2_rms_norm_bf16(
    const device ushort* x     [[buffer(0)]],
    const device ushort* gamma [[buffer(1)]],
    device ushort* out         [[buffer(2)]],
    constant RmsParams& p      [[buffer(3)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tpg                   [[threads_per_threadgroup]]
) {
    threadgroup float smem[256];
    if (row >= p.rows)
        return;
    const device ushort* xr = x + ulong(row) * p.dim;
    device ushort* yr = out + ulong(row) * p.dim;
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tpg) {
        const float v = bf16_to_f32(xr[i]);
        sum += v * v;
    }
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s)
            smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(smem[0] / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += tpg)
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv * bf16_to_f32(gamma[i]));
}

kernel void flux2_transpose_to_heads_f32(
    const device float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint4& bshd    [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    const ulong total = ulong(bshd.x) * bshd.y * bshd.z * bshd.w;
    if (ulong(gid) >= total)
        return;
    const uint d = gid % bshd.w;
    const uint t1 = gid / bshd.w;
    const uint h = t1 % bshd.z;
    const uint t2 = t1 / bshd.z;
    const uint s = t2 % bshd.y;
    const uint b = t2 / bshd.y;
    dst[((ulong(b) * bshd.z + h) * bshd.y + s) * bshd.w + d] = src[gid];
}

kernel void flux2_transpose_to_heads_bf16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst       [[buffer(1)]],
    constant uint4& bshd     [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    const ulong total = ulong(bshd.x) * bshd.y * bshd.z * bshd.w;
    if (ulong(gid) >= total)
        return;
    const uint d = gid % bshd.w;
    const uint t1 = gid / bshd.w;
    const uint h = t1 % bshd.z;
    const uint t2 = t1 / bshd.z;
    const uint s = t2 % bshd.y;
    const uint b = t2 / bshd.y;
    dst[((ulong(b) * bshd.z + h) * bshd.y + s) * bshd.w + d] = src[gid];
}

kernel void flux2_unheads_f32(
    const device float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant uint4& bhsd    [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    const ulong total = ulong(bhsd.x) * bhsd.y * bhsd.z * bhsd.w;
    if (ulong(gid) >= total)
        return;
    const uint d = gid % bhsd.w;
    const uint t1 = gid / bhsd.w;
    const uint s = t1 % bhsd.z;
    const uint t2 = t1 / bhsd.z;
    const uint h = t2 % bhsd.y;
    const uint b = t2 / bhsd.y;
    dst[((ulong(b) * bhsd.z + s) * bhsd.y + h) * bhsd.w + d] = src[gid];
}

kernel void flux2_unheads_bf16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst       [[buffer(1)]],
    constant uint4& bhsd     [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    const ulong total = ulong(bhsd.x) * bhsd.y * bhsd.z * bhsd.w;
    if (ulong(gid) >= total)
        return;
    const uint d = gid % bhsd.w;
    const uint t1 = gid / bhsd.w;
    const uint s = t1 % bhsd.z;
    const uint t2 = t1 / bhsd.z;
    const uint h = t2 % bhsd.y;
    const uint b = t2 / bhsd.y;
    dst[((ulong(b) * bhsd.z + s) * bhsd.y + h) * bhsd.w + d] = src[gid];
}

kernel void flux2_text_rope_f32(
    const device float* x     [[buffer(0)]],
    const device float* cos_t [[buffer(1)]],
    const device float* sin_t [[buffer(2)]],
    device float* out         [[buffer(3)]],
    constant uint2& hs        [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]]
) {
    constexpr uint kHalf = 64u;
    const ulong total = ulong(hs.x) * hs.y * kHalf;
    if (ulong(gid) >= total)
        return;
    const uint d = gid % kHalf;
    const uint t1 = gid / kHalf;
    const uint s = t1 % hs.y;
    const uint h = t1 / hs.y;
    const ulong base = (ulong(h) * hs.y + s) * 128u;
    const float a = x[base + d];
    const float b = x[base + d + kHalf];
    const float c = cos_t[ulong(s) * kHalf + d];
    const float sn = sin_t[ulong(s) * kHalf + d];
    out[base + d] = a * c - b * sn;
    out[base + d + kHalf] = b * c + a * sn;
}

kernel void flux2_silu_mul_f32(
    const device float* gate [[buffer(0)]],
    const device float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid < n) {
        const float g = gate[gid];
        out[gid] = (g / (1.0f + exp(-g))) * up[gid];
    }
}

kernel void flux2_concat_last_3_f32(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    const device float* c [[buffer(2)]],
    device float* out     [[buffer(3)]],
    constant uint2& rd    [[buffer(4)]],
    uint gid              [[thread_position_in_grid]]
) {
    const ulong total = ulong(rd.x) * rd.y * 3u;
    if (ulong(gid) >= total)
        return;
    const uint col = gid % (3u * rd.y);
    const uint row = gid / (3u * rd.y);
    if (col < rd.y)
        out[gid] = a[ulong(row) * rd.y + col];
    else if (col < 2u * rd.y)
        out[gid] = b[ulong(row) * rd.y + (col - rd.y)];
    else
        out[gid] = c[ulong(row) * rd.y + (col - 2u * rd.y)];
}

struct Qwen3SdpaParams {
    uint h_q;
    uint h_kv;
    uint seq;
    int active_count;
};

kernel void flux2_sdpa_qwen3_f32(
    const device float* Q     [[buffer(0)]],
    const device float* K     [[buffer(1)]],
    const device float* V     [[buffer(2)]],
    device float* O           [[buffer(3)]],
    constant Qwen3SdpaParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    constexpr uint kWarps = 4u;
    constexpr uint kBK = 16u;
    constexpr uint kD = 128u;
    const float scale = 0.08838834764831844f;

    threadgroup float k_smem[kBK][kD];
    threadgroup float v_smem[kBK][kD];

    const uint h_q = tgid.y;
    const uint h_kv = h_q / (p.h_q / p.h_kv);
    const uint q_row = tgid.x * kWarps + sgitg;

    float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
    if (q_row < p.seq) {
        const device float* qp = Q + (ulong(h_q) * p.seq + q_row) * kD + lane * 4u;
        q_reg[0] = qp[0];
        q_reg[1] = qp[1];
        q_reg[2] = qp[2];
        q_reg[3] = qp[3];
    }

    float o_reg[4] = {0.f, 0.f, 0.f, 0.f};
    float m_val = -INFINITY;
    float l_val = 0.0f;

    const ulong kv_base = ulong(h_kv) * p.seq * kD;
    const uint k_limit =
        p.active_count <= 0 ? 0u : min(p.seq, uint(p.active_count));

    for (uint k_start = 0; k_start < k_limit; k_start += kBK) {
        for (uint idx = tid; idx < kBK * kD; idx += 128u) {
            const uint r = idx / kD;
            const uint c = idx % kD;
            const uint k_row = k_start + r;
            if (k_row < k_limit) {
                k_smem[r][c] = K[kv_base + ulong(k_row) * kD + c];
                v_smem[r][c] = V[kv_base + ulong(k_row) * kD + c];
            } else {
                k_smem[r][c] = 0.0f;
                v_smem[r][c] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < p.seq) {
            const uint tile_end = min(kBK, k_limit - k_start);
            for (uint j = 0; j < tile_end; ++j) {
                const uint k_row = k_start + j;
                if (k_row > q_row)
                    break;
                float dot = q_reg[0] * k_smem[j][lane * 4u + 0u]
                            + q_reg[1] * k_smem[j][lane * 4u + 1u]
                            + q_reg[2] * k_smem[j][lane * 4u + 2u]
                            + q_reg[3] * k_smem[j][lane * 4u + 3u];
                dot = simd_sum(dot);
                const float score = dot * scale;
                const float m_new = max(m_val, score);
                const float alpha = m_val == -INFINITY ? 0.0f : exp(m_val - m_new);
                const float prob = exp(score - m_new);
                l_val = l_val * alpha + prob;
                m_val = m_new;
                o_reg[0] = o_reg[0] * alpha + prob * v_smem[j][lane * 4u + 0u];
                o_reg[1] = o_reg[1] * alpha + prob * v_smem[j][lane * 4u + 1u];
                o_reg[2] = o_reg[2] * alpha + prob * v_smem[j][lane * 4u + 2u];
                o_reg[3] = o_reg[3] * alpha + prob * v_smem[j][lane * 4u + 3u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_row < p.seq) {
        const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
        device float* op = O + (ulong(h_q) * p.seq + q_row) * kD + lane * 4u;
        op[0] = o_reg[0] * inv_l;
        op[1] = o_reg[1] * inv_l;
        op[2] = o_reg[2] * inv_l;
        op[3] = o_reg[3] * inv_l;
    }
}

kernel void flux2_silu_bf16(
    const device ushort* x [[buffer(0)]],
    device ushort* out     [[buffer(1)]],
    constant uint& n       [[buffer(2)]],
    uint gid               [[thread_position_in_grid]]
) {
    if (gid < n) {
        const float v = bf16_to_f32(x[gid]);
        out[gid] = f32_to_bf16(v / (1.0f + exp(-v)));
    }
}

kernel void flux2_split_mod(
    const device ushort* src [[buffer(0)]],
    device float* shift      [[buffer(1)]],
    device float* scale      [[buffer(2)]],
    device ushort* gate      [[buffer(3)]],
    constant uint2& doff     [[buffer(4)]],  // (d, offset)
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid < doff.x) {
        shift[gid] = bf16_to_f32(src[doff.y + gid]);
        scale[gid] = bf16_to_f32(src[doff.y + doff.x + gid]) + 1.0f;
        gate[gid] = src[doff.y + 2u * doff.x + gid];
    }
}

kernel void flux2_split_out_mod(
    const device ushort* src [[buffer(0)]],
    device float* scale      [[buffer(1)]],
    device float* shift      [[buffer(2)]],
    constant uint& d         [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid < d) {
        scale[gid] = bf16_to_f32(src[gid]) + 1.0f;
        shift[gid] = bf16_to_f32(src[d + gid]);
    }
}

struct ModNormParams {
    uint rows;
    uint d;
    float eps;
};

kernel void flux2_modulated_norm_bf16(
    const device ushort* x   [[buffer(0)]],
    const device float* shift [[buffer(1)]],
    const device float* scale [[buffer(2)]],
    device ushort* out       [[buffer(3)]],
    constant ModNormParams& p [[buffer(4)]],
    uint row                 [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint tpg                 [[threads_per_threadgroup]]
) {
    threadgroup float smem[256];
    if (row >= p.rows)
        return;
    const device ushort* xr = x + ulong(row) * p.d;
    device ushort* yr = out + ulong(row) * p.d;

    float sum = 0.0f;
    for (uint i = tid; i < p.d; i += tpg)
        sum += bf16_to_f32(xr[i]);
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s)
            smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = smem[0] / float(p.d);

    float var_sum = 0.0f;
    for (uint i = tid; i < p.d; i += tpg) {
        const float diff = bf16_to_f32(xr[i]) - mean;
        var_sum += diff * diff;
    }
    smem[tid] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s)
            smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_std = rsqrt(smem[0] / float(p.d) + p.eps);
    for (uint i = tid; i < p.d; i += tpg) {
        const float normed = (bf16_to_f32(xr[i]) - mean) * inv_std;
        yr[i] = f32_to_bf16(normed * scale[i] + shift[i]);
    }
}

kernel void flux2_gated_residual_bf16(
    device ushort* x          [[buffer(0)]],
    const device ushort* delta [[buffer(1)]],
    const device ushort* gate [[buffer(2)]],
    constant uint2& rd        [[buffer(3)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (ulong(gid) < ulong(rd.x) * rd.y) {
        const float xv = bf16_to_f32(x[gid]);
        const float dv = bf16_to_f32(delta[gid]);
        const float gv = bf16_to_f32(gate[gid % rd.y]);
        x[gid] = f32_to_bf16(xv + dv * gv);
    }
}

kernel void flux2_rope_bf16(
    const device ushort* x    [[buffer(0)]],
    const device float* cos_t [[buffer(1)]],
    const device float* sin_t [[buffer(2)]],
    device ushort* out        [[buffer(3)]],
    constant uint2& bhs       [[buffer(4)]],  // (BH, S)
    uint gid                  [[thread_position_in_grid]]
) {
    constexpr uint kHalf = 64u;
    const ulong total = ulong(bhs.x) * bhs.y * kHalf;
    if (ulong(gid) >= total)
        return;
    const uint k = gid % kHalf;
    const uint t1 = gid / kHalf;
    const uint s = t1 % bhs.y;
    const uint bh = t1 / bhs.y;
    const ulong base = (ulong(bh) * bhs.y + s) * 128u + 2u * k;
    const float a = bf16_to_f32(x[base]);
    const float b = bf16_to_f32(x[base + 1u]);
    const float c = cos_t[ulong(s) * kHalf + k];
    const float sn = sin_t[ulong(s) * kHalf + k];
    out[base] = f32_to_bf16(a * c - b * sn);
    out[base + 1u] = f32_to_bf16(b * c + a * sn);
}

kernel void flux2_sdpa_bf16(
    const device ushort* Q [[buffer(0)]],
    const device ushort* K [[buffer(1)]],
    const device ushort* V [[buffer(2)]],
    device ushort* O       [[buffer(3)]],
    constant uint2& bhs    [[buffer(4)]],  // (BH, S)
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint sgitg             [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    constexpr uint kWarps = 4u;
    constexpr uint kBK = 32u;
    constexpr uint kD = 128u;
    const float scale = 0.08838834764831844f;

    threadgroup ushort k_smem[kBK][kD];
    threadgroup ushort v_smem[kBK][kD];

    const uint bh = tgid.y;
    if (bh >= bhs.x)
        return;
    const uint S = bhs.y;
    const uint q_row = tgid.x * kWarps + sgitg;
    const ulong head_base = ulong(bh) * S * kD;

    float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
    if (q_row < S) {
        const device ushort* qp = Q + head_base + ulong(q_row) * kD + lane * 4u;
        q_reg[0] = bf16_to_f32(qp[0]);
        q_reg[1] = bf16_to_f32(qp[1]);
        q_reg[2] = bf16_to_f32(qp[2]);
        q_reg[3] = bf16_to_f32(qp[3]);
    }

    float o_reg[4] = {0.f, 0.f, 0.f, 0.f};
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint k_start = 0; k_start < S; k_start += kBK) {
        for (uint idx = tid; idx < kBK * kD; idx += 128u) {
            const uint r = idx / kD;
            const uint c = idx % kD;
            const uint k_row = k_start + r;
            if (k_row < S) {
                k_smem[r][c] = K[head_base + ulong(k_row) * kD + c];
                v_smem[r][c] = V[head_base + ulong(k_row) * kD + c];
            } else {
                k_smem[r][c] = 0u;
                v_smem[r][c] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < S) {
            const uint tile_end = min(kBK, S - k_start);
            for (uint j = 0; j < tile_end; ++j) {
                float dot = q_reg[0] * bf16_to_f32(k_smem[j][lane * 4u + 0u])
                            + q_reg[1] * bf16_to_f32(k_smem[j][lane * 4u + 1u])
                            + q_reg[2] * bf16_to_f32(k_smem[j][lane * 4u + 2u])
                            + q_reg[3] * bf16_to_f32(k_smem[j][lane * 4u + 3u]);
                dot = simd_sum(dot);
                const float score = dot * scale;
                const float m_new = max(m_val, score);
                const float alpha = m_val == -INFINITY ? 0.0f : exp(m_val - m_new);
                const float prob = exp(score - m_new);
                l_val = l_val * alpha + prob;
                m_val = m_new;
                o_reg[0] = o_reg[0] * alpha + prob * bf16_to_f32(v_smem[j][lane * 4u + 0u]);
                o_reg[1] = o_reg[1] * alpha + prob * bf16_to_f32(v_smem[j][lane * 4u + 1u]);
                o_reg[2] = o_reg[2] * alpha + prob * bf16_to_f32(v_smem[j][lane * 4u + 2u]);
                o_reg[3] = o_reg[3] * alpha + prob * bf16_to_f32(v_smem[j][lane * 4u + 3u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_row < S) {
        const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
        device ushort* op = O + head_base + ulong(q_row) * kD + lane * 4u;
        op[0] = f32_to_bf16(o_reg[0] * inv_l);
        op[1] = f32_to_bf16(o_reg[1] * inv_l);
        op[2] = f32_to_bf16(o_reg[2] * inv_l);
        op[3] = f32_to_bf16(o_reg[3] * inv_l);
    }
}

kernel void flux2_swiglu_bf16(
    const device ushort* x [[buffer(0)]],
    device ushort* out     [[buffer(1)]],
    constant uint2& rh     [[buffer(2)]],
    uint gid               [[thread_position_in_grid]]
) {
    if (ulong(gid) >= ulong(rh.x) * rh.y)
        return;
    const uint r = gid / rh.y;
    const uint c = gid % rh.y;
    const float g = bf16_to_f32(x[ulong(r) * (2u * rh.y) + c]);
    const float u = bf16_to_f32(x[ulong(r) * (2u * rh.y) + rh.y + c]);
    out[gid] = f32_to_bf16((g / (1.0f + exp(-g))) * u);
}

kernel void flux2_concat_axis1_bf16(
    const device ushort* a [[buffer(0)]],
    const device ushort* b [[buffer(1)]],
    device ushort* out     [[buffer(2)]],
    constant uint4& dims   [[buffer(3)]],  // (outer, la, lb, inner)
    uint gid               [[thread_position_in_grid]]
) {
    const uint lt = dims.y + dims.z;
    const ulong total = ulong(dims.x) * lt * dims.w;
    if (ulong(gid) >= total)
        return;
    const uint in_i = gid % dims.w;
    const uint t = gid / dims.w;
    const uint mid = t % lt;
    const uint out_i = t / lt;
    if (mid < dims.y)
        out[gid] = a[(ulong(out_i) * dims.y + mid) * dims.w + in_i];
    else
        out[gid] = b[(ulong(out_i) * dims.z + (mid - dims.y)) * dims.w + in_i];
}

struct SliceParams {
    uint outer;
    uint src_mid;
    uint start;
    uint len;
    uint inner;
};

kernel void flux2_slice_axis1_bf16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst       [[buffer(1)]],
    constant SliceParams& p  [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    const ulong total = ulong(p.outer) * p.len * p.inner;
    if (ulong(gid) >= total)
        return;
    const uint in_i = gid % p.inner;
    const uint t = gid / p.inner;
    const uint mid = t % p.len;
    const uint out_i = t / p.len;
    dst[gid] = src[(ulong(out_i) * p.src_mid + (p.start + mid)) * p.inner + in_i];
}

kernel void flux2_broadcast_batch_bf16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst       [[buffer(1)]],
    constant uint2& be       [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (ulong(gid) < ulong(be.x) * be.y)
        dst[gid] = src[gid % be.y];
}

struct EulerParams {
    uint n;
    float scalar;
};

kernel void flux2_euler_step_f32(
    device float* latent         [[buffer(0)]],
    const device float* velocity [[buffer(1)]],
    constant EulerParams& p      [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid < p.n)
        latent[gid] += velocity[gid] * p.scalar;
}

kernel void flux2_mix_source_noise_f32(
    device float* latent       [[buffer(0)]],
    const device float* source [[buffer(1)]],
    const device float* noise  [[buffer(2)]],
    constant EulerParams& p    [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid < p.n)
        latent[gid] = source[gid] * (1.0f - p.scalar) + noise[gid] * p.scalar;
}

struct MaskParams {
    uint points;
    uint channels;
    float next_sigma;
};

kernel void flux2_apply_latent_mask_f32(
    device float* latent       [[buffer(0)]],
    const device float* source [[buffer(1)]],
    const device float* noise  [[buffer(2)]],
    const device float* mask   [[buffer(3)]],
    constant MaskParams& p     [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (ulong(gid) >= ulong(p.points) * p.channels)
        return;
    const float m = mask[gid / p.channels];
    const float bg =
        source[gid] * (1.0f - p.next_sigma) + noise[gid] * p.next_sigma;
    latent[gid] = m * latent[gid] + (1.0f - m) * bg;
}

// ---------- VAE kernels (FP32) ----------

struct GroupNormParams {
    uint C;
    uint HW;
    uint apply_silu;
    float eps;
};

kernel void flux2_group_norm_32_f32(
    const device float* x      [[buffer(0)]],
    const device float* weight [[buffer(1)]],
    const device float* bias   [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant GroupNormParams& p [[buffer(4)]],
    uint g                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tpg                   [[threads_per_threadgroup]]
) {
    threadgroup float smem[256];
    const uint c_per_group = p.C / 32u;
    const ulong group_elems = ulong(c_per_group) * p.HW;
    const uint c_start = g * c_per_group;

    float sum = 0.0f;
    for (ulong i = tid; i < group_elems; i += tpg) {
        const uint c = c_start + uint(i / p.HW);
        const uint pos = uint(i % p.HW);
        sum += x[ulong(c) * p.HW + pos];
    }
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s)
            smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = smem[0] / float(group_elems);

    float var_sum = 0.0f;
    for (ulong i = tid; i < group_elems; i += tpg) {
        const uint c = c_start + uint(i / p.HW);
        const uint pos = uint(i % p.HW);
        const float diff = x[ulong(c) * p.HW + pos] - mean;
        var_sum += diff * diff;
    }
    smem[tid] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s)
            smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_std = rsqrt(smem[0] / float(group_elems) + p.eps);

    for (ulong i = tid; i < group_elems; i += tpg) {
        const uint c = c_start + uint(i / p.HW);
        const uint pos = uint(i % p.HW);
        float v = (x[ulong(c) * p.HW + pos] - mean) * inv_std * weight[c] + bias[c];
        if (p.apply_silu)
            v = v / (1.0f + exp(-v));
        out[ulong(c) * p.HW + pos] = v;
    }
}

struct Im2ColParams {
    uint C_in;
    uint H;
    uint W;
    uint H_out;
    uint W_out;
    uint p_start;
    uint chunk_p;
    int stride;
    int pad_top;
    int pad_left;
};

kernel void flux2_im2col_3x3(
    const device float* x   [[buffer(0)]],
    device float* col       [[buffer(1)]],
    constant Im2ColParams& p [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    const uint K = p.C_in * 9u;
    if (ulong(gid) >= ulong(K) * p.chunk_p)
        return;
    const uint p_local = gid % p.chunk_p;
    const uint k = gid / p.chunk_p;
    const uint pos = p.p_start + p_local;
    const uint oy = pos / p.W_out;
    const uint ox = pos % p.W_out;
    const uint c = k / 9u;
    const uint rem = k % 9u;
    const int ky = int(rem / 3u);
    const int kx = int(rem % 3u);
    const int iy = int(oy) * p.stride + ky - p.pad_top;
    const int ix = int(ox) * p.stride + kx - p.pad_left;
    if (iy >= 0 && iy < int(p.H) && ix >= 0 && ix < int(p.W))
        col[gid] = x[(ulong(c) * p.H + uint(iy)) * p.W + uint(ix)];
    else
        col[gid] = 0.0f;
}

kernel void flux2_add_channel_bias_nchw(
    device float* y          [[buffer(0)]],
    const device float* bias [[buffer(1)]],
    constant uint2& chw      [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (ulong(gid) < ulong(chw.x) * chw.y)
        y[gid] += bias[gid / chw.y];
}

kernel void flux2_upsample_nearest2d(
    const device float* x [[buffer(0)]],
    device float* out     [[buffer(1)]],
    constant uint3& chw   [[buffer(2)]],
    uint gid              [[thread_position_in_grid]]
) {
    const uint H2 = chw.y * 2u;
    const uint W2 = chw.z * 2u;
    if (ulong(gid) >= ulong(chw.x) * H2 * W2)
        return;
    const uint ox = gid % W2;
    const uint t = gid / W2;
    const uint oy = t % H2;
    const uint c = t / H2;
    out[gid] = x[(ulong(c) * chw.y + (oy >> 1)) * chw.z + (ox >> 1)];
}

struct VaeSdpaParams {
    uint points;
    uint q_offset;
    uint q_count;
};

kernel void flux2_vae_sdpa_f32(
    const device float* Q    [[buffer(0)]],
    const device float* K    [[buffer(1)]],
    const device float* V    [[buffer(2)]],
    device float* O          [[buffer(3)]],
    constant VaeSdpaParams& p [[buffer(4)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sgitg               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    constexpr uint kWarps = 4u;
    constexpr uint kBK = 8u;
    constexpr uint kD = 512u;
    constexpr uint kPerLane = 16u;
    const float scale = 0.04419417382415922f;

    threadgroup float k_smem[kBK][kD];
    threadgroup float v_smem[kBK][kD];

    const uint local_q = tgid * kWarps + sgitg;
    const bool valid_q = local_q < p.q_count;
    const uint q_row = p.q_offset + local_q;

    float q_reg[kPerLane];
    float o_reg[kPerLane];
    for (uint i = 0; i < kPerLane; ++i) {
        q_reg[i] = valid_q ? Q[ulong(q_row) * kD + lane * kPerLane + i] : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint k_start = 0; k_start < p.points; k_start += kBK) {
        for (uint idx = tid; idx < kBK * kD; idx += 128u) {
            const uint r = idx / kD;
            const uint c = idx % kD;
            const uint k_row = k_start + r;
            if (k_row < p.points) {
                k_smem[r][c] = K[ulong(k_row) * kD + c];
                v_smem[r][c] = V[ulong(k_row) * kD + c];
            } else {
                k_smem[r][c] = 0.0f;
                v_smem[r][c] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            const uint tile_end = min(kBK, p.points - k_start);
            for (uint j = 0; j < tile_end; ++j) {
                float dot = 0.0f;
                for (uint i = 0; i < kPerLane; ++i)
                    dot += q_reg[i] * k_smem[j][lane * kPerLane + i];
                dot = simd_sum(dot);
                const float score = dot * scale;
                const float m_new = max(m_val, score);
                const float alpha = m_val == -INFINITY ? 0.0f : exp(m_val - m_new);
                const float prob = exp(score - m_new);
                l_val = l_val * alpha + prob;
                m_val = m_new;
                for (uint i = 0; i < kPerLane; ++i)
                    o_reg[i] = o_reg[i] * alpha + prob * v_smem[j][lane * kPerLane + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
        device float* op = O + ulong(q_row) * kD + lane * kPerLane;
        for (uint i = 0; i < kPerLane; ++i)
            op[i] = o_reg[i] * inv_l;
    }
}

kernel void flux2_nchw_to_seq(
    const device float* x [[buffer(0)]],
    device float* out     [[buffer(1)]],
    constant uint2& chw   [[buffer(2)]],
    uint gid              [[thread_position_in_grid]]
) {
    if (ulong(gid) >= ulong(chw.x) * chw.y)
        return;
    const uint c = gid % chw.x;
    const uint pos = gid / chw.x;
    out[ulong(pos) * chw.x + c] = x[ulong(c) * chw.y + pos];
}

kernel void flux2_seq_to_nchw(
    const device float* x [[buffer(0)]],
    device float* out     [[buffer(1)]],
    constant uint2& chw   [[buffer(2)]],
    uint gid              [[thread_position_in_grid]]
) {
    if (ulong(gid) >= ulong(chw.x) * chw.y)
        return;
    const uint pos = gid % chw.y;
    const uint c = gid / chw.y;
    out[ulong(c) * chw.y + pos] = x[ulong(pos) * chw.x + c];
}

struct PatchParams {
    uint h;
    uint w;
    float bn_eps;
};

kernel void flux2_vae_patchify_bn_norm(
    const device float* x       [[buffer(0)]],
    const device float* bn_mean [[buffer(1)]],
    const device float* bn_var  [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant PatchParams& p     [[buffer(4)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (ulong(gid) >= ulong(p.h) * p.w * 128u)
        return;
    const uint ch128 = gid % 128u;
    const uint pos = gid / 128u;
    const uint y = pos / p.w;
    const uint xw = pos % p.w;
    const uint c32 = ch128 >> 2;
    const uint py = (ch128 >> 1) & 1u;
    const uint px = ch128 & 1u;
    const float v =
        x[(ulong(c32) * (p.h * 2u) + (y * 2u + py)) * (p.w * 2u) + (xw * 2u + px)];
    out[gid] = (v - bn_mean[ch128]) / sqrt(bn_var[ch128] + p.bn_eps);
}

kernel void flux2_vae_bn_denorm_unpatchify(
    const device float* latent  [[buffer(0)]],
    const device float* bn_mean [[buffer(1)]],
    const device float* bn_var  [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant PatchParams& p     [[buffer(4)]],
    uint gid                    [[thread_position_in_grid]]
) {
    const uint h2 = p.h * 2u;
    const uint w2 = p.w * 2u;
    if (ulong(gid) >= 32ul * h2 * w2)
        return;
    const uint x2 = gid % w2;
    const uint t = gid / w2;
    const uint y2 = t % h2;
    const uint c32 = t / h2;
    const uint y = y2 >> 1;
    const uint py = y2 & 1u;
    const uint xw = x2 >> 1;
    const uint px = x2 & 1u;
    const uint ch128 = (c32 << 2) | (py << 1) | px;
    const float v = latent[(ulong(y) * p.w + xw) * 128u + ch128];
    out[gid] = v * sqrt(bn_var[ch128] + p.bn_eps) + bn_mean[ch128];
}

kernel void flux2_vae_clamp_rgba(
    const device float* rgb [[buffer(0)]],
    device float* rgba      [[buffer(1)]],
    constant uint& hw       [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (ulong(gid) >= 4ul * hw)
        return;
    const uint c = gid / hw;
    rgba[gid] = c < 3u ? clamp(rgb[gid], -1.0f, 1.0f) : 1.0f;
}

struct CropParams {
    uint C;
    uint src_H;
    uint src_W;
    uint y0;
    uint y_len;
    uint x0;
    uint x_len;
};

kernel void flux2_crop_2d(
    const device float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant CropParams& p  [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (ulong(gid) >= ulong(p.C) * p.y_len * p.x_len)
        return;
    const uint dx = gid % p.x_len;
    const uint t = gid / p.x_len;
    const uint dy = t % p.y_len;
    const uint c = t / p.y_len;
    dst[gid] = src[(ulong(c) * p.src_H + (p.y0 + dy)) * p.src_W + (p.x0 + dx)];
}

struct PasteParams {
    uint C;
    uint dst_H;
    uint dst_W;
    uint src_H;
    uint src_W;
    uint dst_y;
    uint dst_x;
    uint src_y;
    uint src_x;
    uint h_len;
    uint w_len;
};

kernel void flux2_paste_2d(
    device float* dst       [[buffer(0)]],
    const device float* src [[buffer(1)]],
    constant PasteParams& p [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (ulong(gid) >= ulong(p.C) * p.h_len * p.w_len)
        return;
    const uint dx = gid % p.w_len;
    const uint t = gid / p.w_len;
    const uint dy = t % p.h_len;
    const uint c = t / p.h_len;
    dst[(ulong(c) * p.dst_H + (p.dst_y + dy)) * p.dst_W + (p.dst_x + dx)] =
        src[(ulong(c) * p.src_H + (p.src_y + dy)) * p.src_W + (p.src_x + dx)];
}
