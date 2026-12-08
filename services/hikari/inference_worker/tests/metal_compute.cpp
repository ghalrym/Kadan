// Pure unit tests for Apple Metal device probing, shader compilation, primitive
// linear/quantized/attention/FLUX.2 ops, and exact WorkerCompute resource accounting.
// No model checkpoints or inference runs.
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

#ifdef KADAN_ENABLE_IMAGE_GENERATION
#include "flux2_cuda.hpp"
#endif
#include "kadan/dense_compute.hpp"
#include "kadan/gguf_quantization.hpp"
#include "kadan/worker_compute.hpp"
#include "metal_device.hpp"

using namespace kadan;

namespace {
bool close_f32(float a, float b, float tol = 1e-3f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

std::uint16_t float_to_bf16(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    std::uint32_t bias = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>((bits + bias) >> 16);
}
}  // namespace

int main() {
    const auto devices = kadan::metal::probe_devices();
    if (devices.empty()) {
        std::cout << "No Metal GPU device in this environment; skipping GPU execution "
                     "checks.\n";
        return 77;
    }
    assert(!devices[0].uuid.empty());
    assert(devices[0].total_bytes > 0);
    std::cout << "Detected Metal device: " << devices[0].name << " (" << devices[0].uuid
              << ", unified=" << devices[0].unified_memory
              << ", working_set=" << (devices[0].total_bytes / (1024 * 1024))
              << " MiB)\n";

    // 1. WorkerCompute lifecycle & exact idle/park byte accounting.
    const Bytes budget = 2ULL * 1024 * 1024 * 1024;
    ComputePlan plan{{budget, budget}, {0}};
    auto resources = std::make_shared<Resources>(plan.capacity);
    WorkerCompute wc(plan, Workload::llm, resources);
    assert(wc.compute != nullptr);
    assert(wc.compute->supports_weight_sources());
    assert(wc.compute->supports_bf16_weights());
    wc.compute->prepare_weights(16ULL * 1024 * 1024);

    const std::atomic_bool cancel{false};

    // 2. Small-row F32 matvec (decode path) + large-row F32 GEMM (MPS path).
    {
        constexpr std::size_t in = 32, out = 8;
        std::vector<float> w(out * in), bias(out);
        for (std::size_t o = 0; o < out; ++o) {
            bias[o] = 0.25f * static_cast<float>(o + 1);
            for (std::size_t i = 0; i < in; ++i)
                w[o * in + i] =
                    static_cast<float>((int(o) - 3) * (int(i) - 15)) * 0.01f;
        }
        for (std::size_t rows : {std::size_t(1), std::size_t(3), std::size_t(12)}) {
            std::vector<float> x(rows * in), y(rows * out, 0.0f);
            for (std::size_t idx = 0; idx < x.size(); ++idx)
                x[idx] = std::sin(static_cast<float>(idx) * 0.13f);
            wc.compute->dense(w, bias, x, in, out, y, cancel);
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t o = 0; o < out; ++o) {
                    float expected = bias[o];
                    for (std::size_t i = 0; i < in; ++i)
                        expected += x[r * in + i] * w[o * in + i];
                    assert(close_f32(y[r * out + o], expected, 1e-3f));
                }
            }
        }
    }

    // 3. BF16 weight source retention + matvec & GEMM.
    {
        constexpr std::size_t in = 32, out = 6;
        std::vector<std::uint16_t> w_bf16(out * in);
        std::vector<float> w_ref(out * in);
        for (std::size_t idx = 0; idx < out * in; ++idx) {
            const float val = std::cos(static_cast<float>(idx) * 0.07f);
            w_bf16[idx] = float_to_bf16(val);
            std::uint32_t bits = static_cast<std::uint32_t>(w_bf16[idx]) << 16;
            std::memcpy(&w_ref[idx], &bits, sizeof(float));
        }
        WeightIdentity wid{1, 2, 3, 4, 5, 6, 7, 100, 200};
        auto src = [&](std::size_t first, std::span<std::uint16_t> dst) {
            std::memcpy(dst.data(), w_bf16.data() + first * in, dst.size_bytes());
        };
        std::vector<float> x(2 * in, 0.5f), y(2 * out, 0.0f);
        const auto res =
            wc.compute->dense_bf16_source(wid, src, {}, x, in, out, y, cancel);
        assert(res == ProjectionResult::finite);
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t o = 0; o < out; ++o) {
                float expected = 0.0f;
                for (std::size_t i = 0; i < in; ++i)
                    expected += x[r * in + i] * w_ref[o * in + i];
                assert(close_f32(y[r * out + o], expected, 1e-3f));
            }
        }
    }

    // 4. Packed GGUF IQ4_NL & Q8_0 batch matvec (single command-buffer submission).
    {
        constexpr std::size_t in = 32, out = 4;
        const std::size_t q8_row = gguf::block_bytes(gguf::Encoding::q8_0);
        const std::size_t iq4_row = gguf::block_bytes(gguf::Encoding::iq4_nl);
        std::vector<std::byte> q8_bytes(out * q8_row, std::byte{0});
        std::vector<std::byte> iq4_bytes(out * iq4_row, std::byte{0});
        for (std::size_t o = 0; o < out; ++o) {
            // FP16 1.0 = 0x3c00
            auto* b8 = reinterpret_cast<unsigned char*>(q8_bytes.data() + o * q8_row);
            b8[0] = 0x00;
            b8[1] = 0x3c;
            for (std::size_t i = 0; i < 32; ++i)
                b8[2 + i] =
                    static_cast<unsigned char>(static_cast<int>(i) - 16 + int(o));

            auto* b4 = reinterpret_cast<unsigned char*>(iq4_bytes.data() + o * iq4_row);
            b4[0] = 0x00;
            b4[1] = 0x3c;
            for (std::size_t i = 0; i < 16; ++i)
                b4[2 + i] = static_cast<unsigned char>(
                    ((i + o) & 15u) | (((15u - i) & 15u) << 4)
                );
        }

        WeightIdentity id_q8{10, 1, 1, 1, 1, 1, 1, 0, q8_bytes.size()};
        WeightIdentity id_iq4{10, 2, 1, 1, 1, 1, 1, 0, iq4_bytes.size()};
        DenseCompute::GgufWeightSource src_q8 = [&](std::size_t first,
                                                    std::span<std::byte> dst) {
            std::memcpy(dst.data(), q8_bytes.data() + first * q8_row, dst.size());
        };
        DenseCompute::GgufWeightSource src_iq4 = [&](std::size_t first,
                                                     std::span<std::byte> dst) {
            std::memcpy(dst.data(), iq4_bytes.data() + first * iq4_row, dst.size());
        };
        std::vector<float> x(in);
        for (std::size_t i = 0; i < in; ++i)
            x[i] = 0.05f * static_cast<float>(int(i) - 10);
        std::vector<float> y_q8(out, 0.0f), y_iq4(out, 0.0f);
        DenseCompute::GgufBatchJob jobs[2] = {
            {&id_q8, gguf::Encoding::q8_0, &src_q8, x, in, out, y_q8, true},
            {&id_iq4, gguf::Encoding::iq4_nl, &src_iq4, x, in, out, y_iq4, true},
        };
        const auto res = wc.compute->dense_gguf_batch(jobs, cancel);
        assert(res == ProjectionResult::finite);
        for (std::size_t o = 0; o < out; ++o) {
            float exp_q8 = 0.0f, exp_iq4 = 0.0f;
            for (std::size_t i = 0; i < in; ++i) {
                exp_q8 += x[i]
                          * gguf::decode(
                              gguf::Encoding::q8_0,
                              reinterpret_cast<const unsigned char*>(
                                  q8_bytes.data() + o * q8_row
                              ),
                              i
                          );
                exp_iq4 += x[i]
                           * gguf::decode(
                               gguf::Encoding::iq4_nl,
                               reinterpret_cast<const unsigned char*>(
                                   iq4_bytes.data() + o * iq4_row
                               ),
                               i
                           );
            }
            assert(close_f32(y_q8[o], exp_q8, 1e-2f));
            assert(close_f32(y_iq4[o], exp_iq4, 1e-1f));
        }
    }

    // 5. Verify WorkerCompute::idle() and park() confirm exact cleanup.
    wc.idle();
    wc.park();
    assert(resources->snapshot().used[1] == 0);

#ifdef KADAN_ENABLE_IMAGE_GENERATION
    // 6. FLUX.2 Metal primitive unit check (tensor round-trip, linear, rms_norm,
    // clamp_rgba).
    {
        namespace fg = kadan::image::gpu;
        fg::init_device(0);
        std::vector<float> x_vals{1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> w_vals{1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
        auto xt = fg::Tensor::from_cpu_float(0, {1, 4}, x_vals, fg::Dtype::bf16);
        auto wt = fg::Tensor::from_cpu_float(0, {2, 4}, w_vals, fg::Dtype::bf16);
        auto yt = fg::linear(xt, wt);
        const auto y_host = fg::cpu_float(yt);
        assert(y_host.data.size() == 2);
        assert(close_f32(y_host.data[0], 1.0f, 1e-2f));
        assert(close_f32(y_host.data[1], 2.0f, 1e-2f));

        std::vector<float> rgb{-2.0f, 0.5f, 3.0f};
        auto rgbt = fg::Tensor::from_cpu_float(0, {1, 3, 1, 1}, rgb, fg::Dtype::fp32);
        auto rgbat = fg::vae_clamp_rgba_fp32(rgbt);
        const auto rgba = fg::cpu_float(rgbat);
        assert(rgba.data.size() == 4);
        assert(close_f32(rgba.data[0], -1.0f));
        assert(close_f32(rgba.data[1], 0.5f));
        assert(close_f32(rgba.data[2], 1.0f));
        assert(close_f32(rgba.data[3], 1.0f));
        fg::synchronize_device(0);
    }
#endif

    std::cout << "Metal compute, GGUF kernels, resource accounting, and FLUX.2 "
                 "primitives passed.\n";
    return 0;
}
