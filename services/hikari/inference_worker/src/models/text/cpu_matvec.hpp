#pragma once
// Host products of packed GGUF rows using ggml-cpu's quantized dot kernels, for
// routed experts that live in host RAM. Each input row is quantized once to the
// format's dot type (as llama.cpp does on the CPU), so results differ from the
// device's F32 products by that activation rounding.
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kadan::text {
class CpuMatvec {
public:
    // False when ggml-cpu has no dot kernel for this GGML tensor type, or rows
    // of `in` values are not whole blocks of it and of its dot type.
    static bool supported(std::uint32_t type, std::size_t in = 0);

    // Block size and quantized row byte size of the activation dot type for
    // `type` (enables zero-allocation stack quantization in hot hybrid decode).
    static std::size_t input_block_size(std::uint32_t type);
    static std::size_t input_row_bytes(std::uint32_t type, std::size_t in);
    static void quantize_input(
        std::uint32_t type, const float* input, std::size_t in, std::byte* out
    );
    static void dot_slice(
        std::uint32_t type,
        std::size_t in,
        const std::byte* weights,
        std::size_t row_bytes,
        std::size_t first,
        std::size_t end,
        const std::byte* q_input,
        float* output
    );
    // Vectorized SiTU activation:
    //   out[i] = (beta * tanh(g[i] / beta) * sigmoid(g[i]))
    //            * (linear_beta * tanh(u[i] / linear_beta))
    static void situ_activate(
        const float* gate,
        const float* up,
        std::size_t count,
        float beta,
        float linear_beta,
        float* out
    );

    // Quantizes rows of `in` values once for every later run().
    CpuMatvec(std::uint32_t type, std::span<const float> input, std::size_t in);

    std::size_t rows() const {
        return rows_;
    }

    // output[r * out + c] for c in [first, end); `weights` holds out packed rows.
    void
    run(const std::byte* weights,
        std::size_t row_bytes,
        std::size_t first,
        std::size_t end,
        std::span<float> output,
        std::size_t out) const;

    // Single-row compact output: writes output[c - first] for c in [first, end).
    void run_slice(
        const std::byte* weights,
        std::size_t row_bytes,
        std::size_t first,
        std::size_t end,
        float* output
    ) const;

    // Indexed multi-row output: for each column c in [first, end), reads
    // weights[c] once and evaluates dot against every input row in
    // `row_indices`, writing output[k * out_stride + (c - first)].
    void run_rows(
        const std::byte* weights,
        std::size_t row_bytes,
        std::size_t first,
        std::size_t end,
        std::span<const unsigned> row_indices,
        float* output,
        std::size_t out_stride
    ) const;

private:
    std::uint32_t type_;
    std::size_t in_, rows_, row_bytes_;
    std::vector<std::byte> input_;
};
}  // namespace kadan::text
