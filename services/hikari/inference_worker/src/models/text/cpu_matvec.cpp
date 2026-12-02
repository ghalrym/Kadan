#include "cpu_matvec.hpp"

#include <cmath>
#include <cstring>
#include <ggml-cpu.h>
#include <ggml.h>
#include <mutex>
#include <stdexcept>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace kadan::text {
namespace {
const ggml_type_traits_cpu& traits(std::uint32_t type) {
    static std::once_flag initialized;
    std::call_once(initialized, [] { ggml_cpu_init(); });
    return *ggml_get_type_traits_cpu(ggml_type(type));
}

inline void prefetch_row(const std::byte* /*ptr*/, std::size_t /*bytes*/) {
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
struct alignas(2) BlockIq4Nl {
    std::uint16_t d;
    std::uint8_t qs[16];
};

static_assert(sizeof(BlockIq4Nl) == 18);

struct alignas(2) BlockQ8_0 {
    std::uint16_t d;
    std::int8_t qs[32];
};

static_assert(sizeof(BlockQ8_0) == 34);

__attribute__((target("avx2,fma,f16c"))) void dot_slice_iq4_nl_avx2_f16c(
    std::size_t in,
    const std::byte* weights,
    std::size_t row_bytes,
    std::size_t first,
    std::size_t end,
    const std::byte* q_input,
    float* output
) {
    alignas(16) static constexpr std::int8_t kIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const int nb = int(in / 32u);
    const auto* y = reinterpret_cast<const BlockQ8_0*>(q_input);
    // Pre-convert input block scales once across the entire slice.
    float yd_stack[256];
    std::vector<float> yd_heap;
    float* yd = yd_stack;
    if (nb > 256) {
        yd_heap.resize(std::size_t(nb));
        yd = yd_heap.data();
    }
    for (int ib = 0; ib < nb; ++ib)
        yd[ib] = _cvtsh_ss(y[ib].d);

    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4Nl));
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);

    for (std::size_t c = first; c < end; ++c) {
        if (c + 1 < end) {
            const char* next =
                reinterpret_cast<const char*>(weights + (c + 1) * row_bytes);
            _mm_prefetch(next, _MM_HINT_T0);
            if (row_bytes > 64)
                _mm_prefetch(next + 64, _MM_HINT_T0);
        }
        const auto* x = reinterpret_cast<const BlockIq4Nl*>(weights + c * row_bytes);
        __m256 accum1 = _mm256_setzero_ps();
        __m256 accum2 = _mm256_setzero_ps();
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            const __m128i q4bits_1 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[ib + 0].qs));
            const __m128i q4bits_2 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[ib + 1].qs));
            const __m256i q8b_1 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[ib + 0].qs));
            const __m256i q8b_2 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[ib + 1].qs));

            const __m128i lo_1 = _mm_shuffle_epi8(lut, _mm_and_si128(q4bits_1, m4b));
            const __m128i hi_1 =
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b));
            const __m256i q4b_1 = _mm256_set_m128i(hi_1, lo_1);

            const __m128i lo_2 = _mm_shuffle_epi8(lut, _mm_and_si128(q4bits_2, m4b));
            const __m128i hi_2 =
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b));
            const __m256i q4b_2 = _mm256_set_m128i(hi_2, lo_2);

            const __m256i ax_1 = _mm256_sign_epi8(q4b_1, q4b_1);
            const __m256i sy_1 = _mm256_sign_epi8(q8b_1, q4b_1);
            const __m256i p16_1 = _mm256_maddubs_epi16(ax_1, sy_1);
            const __m256i p_1 = _mm256_madd_epi16(p16_1, mone);

            const __m256i ax_2 = _mm256_sign_epi8(q4b_2, q4b_2);
            const __m256i sy_2 = _mm256_sign_epi8(q8b_2, q4b_2);
            const __m256i p16_2 = _mm256_maddubs_epi16(ax_2, sy_2);
            const __m256i p_2 = _mm256_madd_epi16(p16_2, mone);

            const float d1 = yd[ib + 0] * _cvtsh_ss(x[ib + 0].d);
            const float d2 = yd[ib + 1] * _cvtsh_ss(x[ib + 1].d);
            accum1 =
                _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p_1), accum1);
            accum2 =
                _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(p_2), accum2);
        }
        if (ib < nb) {
            const __m128i q4bits =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[ib].qs));
            const __m256i q8b =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[ib].qs));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q4bits, m4b));
            const __m128i hi =
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4b));
            const __m256i q4b = _mm256_set_m128i(hi, lo);
            const __m256i p16 = _mm256_maddubs_epi16(
                _mm256_sign_epi8(q4b, q4b), _mm256_sign_epi8(q8b, q4b)
            );
            const __m256i p = _mm256_madd_epi16(p16, mone);
            const float d = yd[ib] * _cvtsh_ss(x[ib].d);
            accum1 = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(p), accum1);
        }
        const __m256 sum8 = _mm256_add_ps(accum1, accum2);
        __m128 res =
            _mm_add_ps(_mm256_castps256_ps128(sum8), _mm256_extractf128_ps(sum8, 1));
        res = _mm_add_ps(res, _mm_movehl_ps(res, res));
        res = _mm_add_ss(res, _mm_movehdup_ps(res));
        output[c - first] = _mm_cvtss_f32(res);
    }
}

bool has_avx2_fma_f16c() {
    static const bool supported = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")
               && __builtin_cpu_supports("f16c");
    }();
    return supported;
}

__attribute__((target("avx2,fma"), always_inline)) inline __m256
fast_exp_neg_avx2(__m256 x) {
    // Computes exp(x) for x <= 0 with < 2e-7 relative error via 2^(k + f), |f| <= 0.5.
    const __m256 lo = _mm256_set1_ps(-87.33654475f);
    const __m256 hi = _mm256_set1_ps(0.0f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 z = _mm256_mul_ps(x, log2e);
    const __m256 kf = _mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // r = x - k * ln(2) in Cody-Waite split form (|r| <= ln(2)/2)
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 r2 = _mm256_mul_ps(r, r);
    p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127));
    const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    return _mm256_mul_ps(p, pow2k);
}

__attribute__((target("avx2,fma"), always_inline)) inline __m256
fast_tanh_avx2(__m256 t) {
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_neg2 = _mm256_set1_ps(-2.0f);
    const __m256 v_sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 sign = _mm256_and_ps(t, v_sign_mask);
    const __m256 absv = _mm256_andnot_ps(v_sign_mask, t);
    const __m256 e = fast_exp_neg_avx2(_mm256_mul_ps(v_neg2, absv));
    const __m256 mag = _mm256_div_ps(_mm256_sub_ps(v_one, e), _mm256_add_ps(v_one, e));
    return _mm256_or_ps(mag, sign);
}

__attribute__((target("avx2,fma"), always_inline)) inline __m256
fast_sigmoid_avx2(__m256 x) {
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 absv = _mm256_andnot_ps(v_sign_mask, x);
    const __m256 e = fast_exp_neg_avx2(_mm256_xor_ps(absv, v_sign_mask));
    const __m256 inv = _mm256_div_ps(v_one, _mm256_add_ps(v_one, e));
    // For x >= 0: 1 / (1 + exp(-x)); for x < 0: exp(x) / (1 + exp(x)) = e * inv
    const __m256 neg = _mm256_mul_ps(e, inv);
    return _mm256_blendv_ps(inv, neg, x);
}

__attribute__((target("avx2,fma"))) void situ_activate_avx2_fma(
    const float* gate,
    const float* up,
    std::size_t count,
    float beta,
    float linear_beta,
    float* out
) {
    const float inv_beta = 1.0f / beta;
    const float inv_lb = 1.0f / linear_beta;
    const __m256 v_beta = _mm256_set1_ps(beta);
    const __m256 v_lb = _mm256_set1_ps(linear_beta);
    const __m256 v_inv_b = _mm256_set1_ps(inv_beta);
    const __m256 v_inv_lb = _mm256_set1_ps(inv_lb);

    std::size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 u = _mm256_loadu_ps(up + i);
        const __m256 g_act = _mm256_mul_ps(
            _mm256_mul_ps(v_beta, fast_tanh_avx2(_mm256_mul_ps(g, v_inv_b))),
            fast_sigmoid_avx2(g)
        );
        const __m256 u_act =
            _mm256_mul_ps(v_lb, fast_tanh_avx2(_mm256_mul_ps(u, v_inv_lb)));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(g_act, u_act));
    }
    for (; i < count; ++i) {
        const float g = gate[i];
        const float u = up[i];
        const float sig = 1.0f / (1.0f + std::exp(-g));
        const float g_act = beta * std::tanh(g * inv_beta) * sig;
        const float u_act = linear_beta * std::tanh(u * inv_lb);
        out[i] = g_act * u_act;
    }
}
#endif
}  // namespace

bool CpuMatvec::supported(std::uint32_t type, std::size_t in) {
    if (type >= GGML_TYPE_COUNT || !ggml_get_type_traits(ggml_type(type))->blck_size)
        return false;
    const auto& t = traits(type);
    return t.vec_dot
           && (t.vec_dot_type == GGML_TYPE_F32 || traits(t.vec_dot_type).from_float)
           && in % ggml_blck_size(ggml_type(type)) == 0
           && in % ggml_blck_size(t.vec_dot_type) == 0;
}

std::size_t CpuMatvec::input_block_size(std::uint32_t type) {
    if (type >= GGML_TYPE_COUNT)
        throw std::invalid_argument("cpu_matvec_shape");
    return std::size_t(ggml_blck_size(traits(type).vec_dot_type));
}

std::size_t CpuMatvec::input_row_bytes(std::uint32_t type, std::size_t in) {
    if (!in || !supported(type, in))
        throw std::invalid_argument("cpu_matvec_shape");
    return ggml_row_size(traits(type).vec_dot_type, std::int64_t(in));
}

void CpuMatvec::quantize_input(
    std::uint32_t type, const float* input, std::size_t in, std::byte* out
) {
    const auto dot = traits(type).vec_dot_type;
    if (dot == GGML_TYPE_F32)
        std::memcpy(out, input, in * sizeof(float));
    else
        traits(dot).from_float(input, out, std::int64_t(in));
}

void CpuMatvec::dot_slice(
    std::uint32_t type,
    std::size_t in,
    const std::byte* weights,
    std::size_t row_bytes,
    std::size_t first,
    std::size_t end,
    const std::byte* q_input,
    float* output
) {
    if (first > end || row_bytes != ggml_row_size(ggml_type(type), std::int64_t(in)))
        throw std::invalid_argument("cpu_matvec_range");
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (type == GGML_TYPE_IQ4_NL && (in % 32u == 0)
        && traits(type).vec_dot_type == GGML_TYPE_Q8_0 && has_avx2_fma_f16c()) {
        dot_slice_iq4_nl_avx2_f16c(in, weights, row_bytes, first, end, q_input, output);
        return;
    }
#endif
    const auto dot = traits(type).vec_dot;
    for (std::size_t c = first; c < end; ++c) {
        if (c + 1 < end)
            prefetch_row(weights + (c + 1) * row_bytes, row_bytes);
        dot(
            int(in), output + (c - first), 0, weights + c * row_bytes, 0, q_input, 0, 1
        );
    }
}

void CpuMatvec::situ_activate(
    const float* gate,
    const float* up,
    std::size_t count,
    float beta,
    float linear_beta,
    float* out
) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (count >= 8 && has_avx2_fma_f16c()) {
        situ_activate_avx2_fma(gate, up, count, beta, linear_beta, out);
        return;
    }
#endif
    const float inv_beta = 1.0f / beta;
    const float inv_lb = 1.0f / linear_beta;
    for (std::size_t i = 0; i < count; ++i) {
        const float g = gate[i];
        const float u = up[i];
        const float sig = 1.0f / (1.0f + std::exp(-g));
        const float g_act = beta * std::tanh(g * inv_beta) * sig;
        const float u_act = linear_beta * std::tanh(u * inv_lb);
        out[i] = g_act * u_act;
    }
}

CpuMatvec::CpuMatvec(std::uint32_t type, std::span<const float> input, std::size_t in)
    : type_(type), in_(in), rows_(in ? input.size() / in : 0) {
    if (!in || !supported(type, in) || input.size() % in)
        throw std::invalid_argument("cpu_matvec_shape");
    const auto dot = traits(type).vec_dot_type;
    row_bytes_ = ggml_row_size(dot, std::int64_t(in));
    input_.resize(rows_ * row_bytes_);
    for (std::size_t r = 0; r < rows_; ++r) {
        auto* to = input_.data() + r * row_bytes_;
        if (dot == GGML_TYPE_F32)
            std::memcpy(to, input.data() + r * in, row_bytes_);
        else
            traits(dot).from_float(input.data() + r * in, to, std::int64_t(in));
    }
}

void CpuMatvec::run(
    const std::byte* weights,
    std::size_t row_bytes,
    std::size_t first,
    std::size_t end,
    std::span<float> output,
    std::size_t out
) const {
    if (end > out || first > end || output.size() != rows_ * out
        || row_bytes != ggml_row_size(ggml_type(type_), std::int64_t(in_)))
        throw std::invalid_argument("cpu_matvec_range");
    const auto dot = traits(type_).vec_dot;
    for (std::size_t c = first; c < end; ++c) {
        if (c + 1 < end)
            prefetch_row(weights + (c + 1) * row_bytes, row_bytes);
        for (std::size_t r = 0; r < rows_; ++r)
            dot(int(in_),
                output.data() + r * out + c,
                0,
                weights + c * row_bytes,
                0,
                input_.data() + r * row_bytes_,
                0,
                1);
    }
}

void CpuMatvec::run_slice(
    const std::byte* weights,
    std::size_t row_bytes,
    std::size_t first,
    std::size_t end,
    float* output
) const {
    if (rows_ != 1)
        throw std::invalid_argument("cpu_matvec_range");
    dot_slice(type_, in_, weights, row_bytes, first, end, input_.data(), output);
}

void CpuMatvec::run_rows(
    const std::byte* weights,
    std::size_t row_bytes,
    std::size_t first,
    std::size_t end,
    std::span<const unsigned> row_indices,
    float* output,
    std::size_t out_stride
) const {
    if (first > end || row_bytes != ggml_row_size(ggml_type(type_), std::int64_t(in_)))
        throw std::invalid_argument("cpu_matvec_range");
    const auto dot = traits(type_).vec_dot;
    for (std::size_t c = first; c < end; ++c) {
        if (c + 1 < end)
            prefetch_row(weights + (c + 1) * row_bytes, row_bytes);
        const std::byte* w = weights + c * row_bytes;
        const std::size_t col_off = c - first;
        for (std::size_t k = 0; k < row_indices.size(); ++k) {
            const std::size_t r = row_indices[k];
            if (r >= rows_)
                throw std::invalid_argument("cpu_matvec_range");
            dot(int(in_),
                output + k * out_stride + col_off,
                0,
                w,
                0,
                input_.data() + r * row_bytes_,
                0,
                1);
        }
    }
}
}  // namespace kadan::text
