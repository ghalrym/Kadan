// Component units for the GGUF text layer math against independent naive
// formulas. No checkpoint is opened and no model runs.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ggml.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/models/text/cpu_matvec.hpp"
#include "../src/models/text/gguf_model.hpp"

namespace {
using kadan::text::Vec;

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void near(float actual, float expected, const char* message, float tolerance = 1e-5f) {
    check(
        std::abs(actual - expected) <= tolerance * std::max(1.f, std::abs(expected)),
        message
    );
}

// Declines device attention so the host reference path runs.
struct HostCompute final : kadan::DenseCompute {
    void dense(
        std::span<const float>,
        std::span<const float>,
        std::span<const float>,
        std::size_t,
        std::size_t,
        std::span<float>,
        const std::atomic_bool&,
        bool
    ) override {
        throw std::runtime_error("unexpected_projection");
    }
};

void norms() {
    Vec x{3, 4, 6, 8};
    const Vec weight{1, 2};
    kadan::text::rms_norm(x, weight, 0);
    const float a = 1 / std::sqrt(12.5f), b = 1 / std::sqrt(50.f);
    near(x[0], 3 * a, "rms_norm_group0");
    near(x[1], 8 * a, "rms_norm_weight");
    near(x[2], 6 * b, "rms_norm_group1");
    Vec y{3, 4};
    kadan::text::l2_norm(y, 2, 0);
    near(y[0], .6f, "l2_norm");
    near(y[1], .8f, "l2_norm");
}

void rotation() {
    // Width 6 with four rotary values: pairs (0, 2) and (1, 3); 4 and 5 stay.
    Vec x{1, 2, 3, 4, 5, 6};
    kadan::text::rope(x, 6, 4, 3, 10000);
    const float t0 = 3, t1 = 3 * std::pow(10000.f, -.5f);
    near(x[0], 1 * std::cos(t0) - 3 * std::sin(t0), "rope_pair0");
    near(x[2], 1 * std::sin(t0) + 3 * std::cos(t0), "rope_pair0");
    near(x[1], 2 * std::cos(t1) - 4 * std::sin(t1), "rope_pair1");
    near(x[3], 2 * std::sin(t1) + 4 * std::cos(t1), "rope_pair1");
    check(x[4] == 5 && x[5] == 6, "rope_partial");
    Vec origin{1, 2, 3, 4};
    kadan::text::rope(origin, 4, 4, 0, 10000);
    check(origin == Vec({1, 2, 3, 4}), "rope_position_zero");
}

void delta() {
    constexpr std::size_t dim = 3;
    for (const bool per_key : {false, true}) {
        Vec state(dim * dim), naive(dim * dim);
        const std::array<Vec, 2> q{Vec{.5f, -.25f, 1}, Vec{.1f, .2f, -.3f}},
            k{Vec{.3f, .4f, -.2f}, Vec{-.6f, .1f, .5f}},
            v{Vec{1, -2, .5f}, Vec{.25f, .75f, -1}};
        const Vec decay = per_key ? Vec{.9f, .8f, .7f} : Vec{.95f};
        const float beta = .6f;
        for (std::size_t t = 0; t < 2; ++t) {
            Vec out(dim);
            kadan::text::delta_rule(state, q[t], k[t], v[t], decay, beta, out);
            // S[i][j] = g_i S[i][j]; S += k (beta (v - S^T k))^T; o = S^T q.
            for (std::size_t i = 0; i < dim; ++i)
                for (std::size_t j = 0; j < dim; ++j)
                    naive[i * dim + j] *= decay[per_key ? i : 0];
            Vec update(dim);
            for (std::size_t j = 0; j < dim; ++j) {
                float projected = 0;
                for (std::size_t i = 0; i < dim; ++i)
                    projected += naive[i * dim + j] * k[t][i];
                update[j] = beta * (v[t][j] - projected);
            }
            for (std::size_t i = 0; i < dim; ++i)
                for (std::size_t j = 0; j < dim; ++j)
                    naive[i * dim + j] += k[t][i] * update[j];
            for (std::size_t j = 0; j < dim; ++j) {
                float expected = 0;
                for (std::size_t i = 0; i < dim; ++i)
                    expected += naive[i * dim + j] * q[t][i];
                near(out[j], expected, "delta_output");
            }
        }
        for (std::size_t i = 0; i < state.size(); ++i)
            near(state[i], naive[i], "delta_state");
    }
}

// The fused two-pass recurrence equals the three-pass form bit for bit.
void delta_passes() {
    constexpr std::size_t dim = 128;
    std::uint32_t seed = 12345;
    auto next = [&] {
        seed = seed * 1664525u + 1013904223u;
        return float(int(seed >> 8) - (1 << 23)) / float(1 << 23);
    };
    for (const bool per_key : {false, true}) {
        Vec state(dim * dim), reference(dim * dim);
        for (std::size_t i = 0; i < state.size(); ++i)
            state[i] = reference[i] = next();
        for (int t = 0; t < 4; ++t) {
            Vec q(dim), k(dim), v(dim), decay(per_key ? dim : 1), out(dim),
                expected(dim);
            for (auto* x : {&q, &k, &v})
                for (auto& value : *x)
                    value = next();
            for (auto& g : decay)
                g = .5f + .5f * std::abs(next());
            const float beta = .5f + .25f * next();
            kadan::text::delta_rule(state, q, k, v, decay, beta, out);
            for (std::size_t i = 0; i < dim; ++i)
                for (std::size_t j = 0; j < dim; ++j)
                    reference[i * dim + j] *= decay[per_key ? i : 0];
            Vec delta(v);
            for (std::size_t i = 0; i < dim; ++i)
                for (std::size_t j = 0; j < dim; ++j)
                    delta[j] -= reference[i * dim + j] * k[i];
            for (auto& d : delta)
                d *= beta;
            for (std::size_t i = 0; i < dim; ++i)
                for (std::size_t j = 0; j < dim; ++j) {
                    reference[i * dim + j] += k[i] * delta[j];
                    expected[j] += reference[i * dim + j] * q[i];
                }
            check(out == expected && state == reference, "delta_passes");
        }
    }
}

void workers() {
    kadan::text::Workers pool(3);
    for (int round = 0; round < 50; ++round) {
        std::vector<int> seen(37);
        pool.run(seen.size(), [&](std::size_t i) { ++seen[i]; });
        check(
            std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }),
            "workers_once"
        );
    }
    bool thrown = false;
    try {
        pool.run(9, [](std::size_t i) {
            if (i == 4)
                throw std::runtime_error("workers_error");
        });
    } catch (const std::runtime_error& error) {
        thrown = std::string(error.what()) == "workers_error";
    }
    check(thrown, "workers_rethrow");
    int total = 0;
    pool.run(1, [&](std::size_t) { ++total; });
    check(total == 1, "workers_after_error");
    // start() leaves the caller free until wait().
    std::vector<int> later(23);
    pool.start(later.size(), [&](std::size_t i) { ++later[i]; });
    pool.wait();
    check(
        std::all_of(later.begin(), later.end(), [](int n) { return n == 1; }),
        "workers_async"
    );
    pool.start(3, [](std::size_t i) {
        if (i == 1)
            throw std::runtime_error("workers_async_error");
    });
    thrown = false;
    try {
        pool.wait();
    } catch (const std::runtime_error&) {
        thrown = true;
    }
    check(thrown, "workers_async_rethrow");
}

// ggml-cpu products of packed rows against double-precision dot products of
// the same rows decoded by ggml.
void cpu_matvec() {
    using kadan::text::CpuMatvec;
    constexpr std::size_t in = 512, out = 37, rows = 3;
    std::uint32_t seed = 99;
    auto next = [&] {
        seed = seed * 1664525u + 1013904223u;
        return float(int(seed >> 8) - (1 << 23)) / float(1 << 23);
    };
    Vec input(rows * in);
    for (auto& v : input)
        v = next();
    for (const auto type :
         {GGML_TYPE_F32,
          GGML_TYPE_F16,
          GGML_TYPE_Q8_0,
          GGML_TYPE_Q4_K,
          GGML_TYPE_Q5_K,
          GGML_TYPE_Q6_K,
          GGML_TYPE_IQ4_NL,
          GGML_TYPE_IQ4_XS}) {
        check(CpuMatvec::supported(type, in), "cpu_matvec_supported");
        Vec values(out * in);
        for (auto& v : values)
            v = next() * .1f;
        const auto row_bytes = ggml_row_size(type, in);
        std::vector<std::byte> packed(out * row_bytes);
        if (type == GGML_TYPE_F32)
            std::memcpy(packed.data(), values.data(), packed.size());
        else
            ggml_quantize_chunk(
                type, values.data(), packed.data(), 0, out, in, nullptr
            );
        Vec decoded(values);
        if (type != GGML_TYPE_F32)
            ggml_get_type_traits(type)->to_float(
                packed.data(), decoded.data(), out * in
            );
        const CpuMatvec product(type, input, in);
        Vec output(rows * out);
        product.run(packed.data(), row_bytes, 0, 20, output, out);
        product.run(packed.data(), row_bytes, 20, out, output, out);
        double worst = 0, scale = 0;
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < out; ++c) {
                double expected = 0;
                for (std::size_t i = 0; i < in; ++i)
                    expected += double(decoded[c * in + i]) * input[r * in + i];
                scale = std::max(scale, std::abs(expected));
                worst = std::max(worst, std::abs(output[r * out + c] - expected));
            }
        // Activations are rounded to the 8-bit dot type, as llama.cpp does.
        check(
            worst <= (type == GGML_TYPE_F32 ? 1e-5 : 2e-2) * std::max(scale, 1.0),
            "cpu_matvec_value"
        );

        // Zero-alloc chunked quantization + dot_slice must match full-row
        // CpuMatvec::run_slice bit-for-bit on row 0.
        const std::size_t blck = CpuMatvec::input_block_size(type);
        if (64 % blck == 0) {
            const std::size_t row_in_bytes = CpuMatvec::input_row_bytes(type, in);
            const std::size_t chunk_bytes = CpuMatvec::input_row_bytes(type, 64);
            std::vector<std::byte> q_in(row_in_bytes);
            for (std::size_t off = 0; off < in; off += 64) {
                CpuMatvec::quantize_input(
                    type, input.data() + off, 64, q_in.data() + (off / 64) * chunk_bytes
                );
            }
            Vec slice_out(out);
            CpuMatvec::dot_slice(
                type,
                in,
                packed.data(),
                row_bytes,
                0,
                out,
                q_in.data(),
                slice_out.data()
            );
            for (std::size_t c = 0; c < out; ++c)
                check(slice_out[c] == output[c], "cpu_matvec_chunked_exact");
        }
    }

    // Verify vectorized AVX2+FMA SiTU activation matches scalar reference within 1e-5.
    constexpr float beta = 3.0f;
    constexpr float linear_beta = 10.0f;
    std::vector<float> gate(67), up(67), got(67);
    for (std::size_t i = 0; i < gate.size(); ++i) {
        gate[i] = -25.0f + float(i) * 0.75f;
        up[i] = 20.0f - float(i) * 0.6f;
    }
    CpuMatvec::situ_activate(
        gate.data(), up.data(), gate.size(), beta, linear_beta, got.data()
    );
    for (std::size_t i = 0; i < gate.size(); ++i) {
        const float g = gate[i], u = up[i];
        const float ref = (beta * std::tanh(g / beta) / (1.0f + std::exp(-g)))
                          * (linear_beta * std::tanh(u / linear_beta));
        const float err = std::abs(got[i] - ref);
        check(err <= 1e-4f * std::max(1.0f, std::abs(ref)), "cpu_matvec_situ_parity");
    }
}

// Rows must be whole blocks of the weight type and of its dot type.
void cpu_matvec_blocks() {
    using kadan::text::CpuMatvec;
    check(CpuMatvec::supported(GGML_TYPE_IQ4_NL, 640), "cpu_matvec_iq4nl_640");
    check(CpuMatvec::supported(GGML_TYPE_Q5_K, 512), "cpu_matvec_q5k_512");
    check(!CpuMatvec::supported(GGML_TYPE_Q5_K, 640), "cpu_matvec_q5k_640");
    check(CpuMatvec::supported(GGML_TYPE_F16, 640), "cpu_matvec_f16_640");
    check(!CpuMatvec::supported(GGML_TYPE_Q4_K, 640), "cpu_matvec_q4k_640");
    check(!CpuMatvec::supported(GGML_TYPE_COUNT, 256), "cpu_matvec_type_range");
}

void attention() {
    // Two query rows at positions 1 and 2, two heads sharing one KV head.
    constexpr std::size_t heads = 2, dim = 2, keys = 3;
    const Vec q{1, 0, 0, 1, .5f, .5f, -1, 2};
    const Vec k{1, 0, 0, 1, 1, 1};
    const Vec v{1, 2, 3, 4, 5, 6};
    Vec out(q.size());
    HostCompute compute;
    const std::atomic_bool cancel{false};
    const float scale = .7f;
    kadan::text::attend(
        compute, q, k, v, 2, keys, heads, 1, dim, 1, scale, out, cancel
    );
    for (std::size_t row = 0; row < 2; ++row)
        for (std::size_t h = 0; h < heads; ++h) {
            const auto visible = row + 2;
            Vec weight(visible);
            float total = 0;
            for (std::size_t t = 0; t < visible; ++t) {
                const float dot = q[(row * heads + h) * dim] * k[t * dim]
                                  + q[(row * heads + h) * dim + 1] * k[t * dim + 1];
                total += weight[t] = std::exp(dot * scale);
            }
            for (std::size_t d = 0; d < dim; ++d) {
                float expected = 0;
                for (std::size_t t = 0; t < visible; ++t)
                    expected += weight[t] / total * v[t * dim + d];
                near(out[(row * heads + h) * dim + d], expected, "attention_causal");
            }
        }
    bool rejected = false;
    try {
        kadan::text::attend(
            compute, q, k, v, 2, keys, heads, 1, dim, 0, scale, out, cancel
        );
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "attention_offset_contract");
}

void placement() {
    using kadan::text::Placement;
    using kadan::text::SliceKey;
    const SliceKey a{"experts", 0}, b{"experts", 1}, c{"experts", 2},
        big{"embedding", 0};
    Placement tiers(8);
    tiers.budgets(100, 100);
    // Slices fill VRAM, then spill to RAM; one larger than both reads from disk.
    auto first = tiers.use(a, 60);
    check(first.device && !first.ram, "placement_device_fill");
    auto second = tiers.use(b, 60);
    check(!second.device && second.ram, "placement_ram_spill");
    auto oversized = tiers.use(big, 200);
    check(!oversized.device && !oversized.ram, "placement_disk_stream");
    // Equally used slices never displace each other.
    for (int i = 0; i < 4; ++i) {
        tiers.use(a, 60);
        check(!tiers.use(b, 60).device, "placement_no_thrash");
    }
    // A routinely routed slice displaces one that stopped being used.
    tiers.advance(64);
    Placement::Decision promoted;
    for (int i = 0; i < 4 && !promoted.device; ++i)
        promoted = tiers.use(b, 60);
    check(promoted.device && !promoted.ram, "placement_hot_promotion");
    check(
        promoted.device_evicted == std::vector<SliceKey>{a}, "placement_cold_eviction"
    );
    check(
        promoted.ram_evicted == std::vector<SliceKey>{b},
        "placement_promotion_frees_ram"
    );
    // The displaced slice returns through RAM on its next use.
    const auto returned = tiers.use(a, 60);
    check(!returned.device && returned.ram, "placement_cold_to_ram");
    tiers.use(c, 30);
    const auto stats = tiers.stats();
    check(stats.device == 90 && stats.ram == 60, "placement_accounting");
    check(stats.device_slices == 2 && stats.ram_slices == 1, "placement_slices");

    // Pinned slices displace any expert and are never displaced by one.
    Placement pinned(8);
    pinned.budgets(100, 100);
    for (int i = 0; i < 8; ++i)
        pinned.use(a, 60);
    const auto dense = pinned.use(big, 50, true);
    check(
        dense.device && dense.device_evicted == std::vector<SliceKey>{a},
        "placement_pin"
    );
    for (int i = 0; i < 16; ++i)
        check(!pinned.use(b, 60).device, "placement_pin_kept");
    check(pinned.use(c, 40).device, "placement_pin_room");

    // Admission cost does not grow with the number of cold slices.
    Placement many(8);
    many.budgets(1000, 0);
    for (std::size_t e = 0; e < 200000; ++e)
        many.use({"experts", e}, 10);
    const auto large = many.stats();
    check(large.device == 1000 && large.device_slices == 100, "placement_many");

    // Strata variant swap evicts only differing tensors while keeping shared
    // matrices and experts resident across both VRAM and RAM tiers.
    Placement swap(8);
    swap.budgets(100, 100);
    check(swap.use({"blk.8.attn_output.weight", 0}, 30, true).device, "swap_ao");
    check(swap.use({"blk.8.attn_q.weight", 0}, 30, true).device, "swap_shared_q");
    check(swap.use({"blk.6.ffn_down_exps.weight", 0}, 40, false).device, "swap_dn0");
    check(swap.use({"blk.6.ffn_down_exps.weight", 1}, 40, false).ram, "swap_dn1");
    check(swap.use({"blk.6.ffn_gate_up_exps.weight", 0}, 40, false).ram, "swap_gu0");
    const auto ev_ao = swap.evict_tensor("blk.8.attn_output.weight");
    check(
        ev_ao.device_evicted.size() == 1 && ev_ao.ram_evicted.empty(), "swap_evict_ao"
    );
    const auto ev_dn = swap.evict_tensor("blk.6.ffn_down_exps.weight");
    check(
        ev_dn.device_evicted.size() == 1 && ev_dn.ram_evicted.size() == 1,
        "swap_evict_dn"
    );
    const auto after_swap = swap.stats();
    check(
        after_swap.device == 30 && after_swap.device_slices == 1 && after_swap.ram == 40
            && after_swap.ram_slices == 1,
        "swap_shared_retained"
    );

    // Full eviction (used on GPU executor fallback/recovery) clears both pinned
    // and non-pinned slices across VRAM and RAM so the other tier can re-admit.
    const auto all_evicted = swap.evict_all();
    check(
        all_evicted.device_evicted.size() == 1 && all_evicted.ram_evicted.size() == 1,
        "evict_all_counts"
    );
    const auto empty = swap.stats();
    check(
        empty.device == 0 && empty.device_slices == 0 && empty.ram == 0
            && empty.ram_slices == 0,
        "evict_all_zeroed"
    );
    check(swap.use({"blk.0.attn_q.weight", 0}, 100, true).device, "evict_all_readmit");
}

void activations() {
    near(kadan::text::softplus(30), 30, "softplus_linear");
    near(kadan::text::softplus(0), std::log(2.f), "softplus");
    near(kadan::text::silu(1), 1 / (1 + std::exp(-1.f)), "silu");
    near(kadan::text::sigmoid(0), .5f, "sigmoid");
}

void companion_ple_table_weights() {
    using Raw = std::vector<std::uint8_t>;
    auto append = [](Raw& b, std::uint64_t v, unsigned w) {
        for (unsigned i = 0; i < w; ++i)
            b.push_back(std::uint8_t(v >> (8 * i)));
    };
    auto str = [&](Raw& b, std::string_view s) {
        append(b, s.size(), 8);
        b.insert(b.end(), s.begin(), s.end());
    };
    auto write_gguf = [&](const std::filesystem::path& path,
                          std::string_view tname,
                          std::uint32_t ttype,
                          std::uint64_t cols,
                          std::uint64_t rows,
                          const Raw& payload,
                          std::uint32_t split_count,
                          std::uint32_t split_total) {
        Raw b;
        append(b, 0x46554747, 4);
        append(b, 3, 4);
        append(b, 1, 8);
        append(b, 4, 8);
        auto kv_u32 = [&](std::string_view k, std::uint32_t v) {
            str(b, k);
            append(b, 4, 4);
            append(b, v, 4);
        };
        kv_u32("split.no", 0);
        kv_u32("split.count", split_count);
        kv_u32("split.tensors.count", split_total);
        kv_u32("general.alignment", 32);
        str(b, tname);
        append(b, 2, 4);
        append(b, cols, 8);
        append(b, rows, 8);
        append(b, ttype, 4);
        append(b, 0, 8);
        while (b.size() % 32)
            b.push_back(0);
        b.insert(b.end(), payload.begin(), payload.end());
        while (b.size() % 32)
            b.push_back(0);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
        check(bool(out), "ple_table_write");
    };

    const auto dir =
        std::filesystem::temp_directory_path() / "kadan-gguf-text-ple-unit-test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);

    struct Cleanup {
        std::filesystem::path p;

        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove_all(p, e);
        }
    } cleanup{dir};

    // Backbone holds a small F16 2D table (4x2); companion holds a Q8_0 PLE
    // table (128x6).
    Raw conv_f16;
    for (unsigned bits :
         {0x3c00u, 0x4000u, 0xc000u, 0x3800u, 0xbc00u, 0x4200u, 0x4400u, 0x0000u})
        append(conv_f16, bits, 2);
    write_gguf(
        dir / "qwen4-00001-of-00002.gguf",
        "blk.1.ple_conv1d.weight",
        GGML_TYPE_F16,
        4,
        2,
        conv_f16,
        2,
        2
    );
    Raw ple_q8;
    for (unsigned row = 0; row < 6; ++row) {
        for (unsigned blk = 0; blk < 4; ++blk) {
            append(ple_q8, 0x3800, 2);  // d = 0.5
            for (unsigned j = 0; j < 32; ++j)
                ple_q8.push_back(std::uint8_t(int(row * 8 + blk + 1)));
        }
    }
    write_gguf(
        dir / "qwen4-engram-Q8_0.gguf_file",
        "per_layer_token_embd.weight",
        GGML_TYPE_Q8_0,
        128,
        6,
        ple_q8,
        1,
        882
    );

    const std::atomic_bool cancel{false};
    kadan::text::GgufWeights weights(dir.string().c_str(), &cancel);
    weights.table("blk.1.ple_conv1d.weight", 2, 4);
    weights.table("per_layer_token_embd.weight", 6, 128);
    weights.finish();
    // Tables never contribute to GPU execution_bytes().
    check(weights.execution_bytes() == 0, "ple_table_no_gpu_exec_bytes");
    check(
        weights.table_bytes("per_layer_token_embd.weight") == 6 * 136, "ple_table_bytes"
    );
    const Vec conv = weights.decode("blk.1.ple_conv1d.weight");
    check(
        conv.size() == 8 && conv[0] == 1.f && conv[2] == -2.f && conv[5] == 3.f,
        "ple_conv_f16_decode"
    );

    const std::array<std::uint64_t, 3> indices{5, 0, 2};
    Vec disk_gather(indices.size() * 128), disk_rows(2 * 128);
    check(!weights.table_in_ram("per_layer_token_embd.weight"), "ple_initially_disk");
    weights.gather_rows("per_layer_token_embd.weight", indices, disk_gather);
    weights.rows("per_layer_token_embd.weight", 2, disk_rows);

    // Budget smaller than table refuses pinning and stays on disk.
    check(
        !weights.pin_table_in_ram("per_layer_token_embd.weight", 6 * 136 - 1),
        "ple_budget_too_small"
    );
    check(!weights.table_in_ram("per_layer_token_embd.weight"), "ple_still_disk");

    // Exact budget pins the table in host RAM and produces bit-identical reads.
    check(
        weights.pin_table_in_ram("per_layer_token_embd.weight", 6 * 136),
        "ple_pin_in_ram"
    );
    check(weights.table_in_ram("per_layer_token_embd.weight"), "ple_resident");
    Vec ram_gather(indices.size() * 128), ram_rows(2 * 128);
    weights.gather_rows("per_layer_token_embd.weight", indices, ram_gather);
    weights.rows("per_layer_token_embd.weight", 2, ram_rows);
    check(ram_gather == disk_gather, "ple_ram_gather_parity");
    check(ram_rows == disk_rows, "ple_ram_rows_parity");
    check(ram_gather[0] == 0.5f * float(5 * 8 + 1), "ple_value_check");
    check(ram_gather[128 + 32] == 0.5f * float(0 * 8 + 2), "ple_value_check2");

    weights.release_table_ram("per_layer_token_embd.weight");
    check(!weights.table_in_ram("per_layer_token_embd.weight"), "ple_released");
}
}  // namespace

void projection_timing_aggregates() {
    kadan::text::ProjectionTiming timing;
    using Path = kadan::text::ProjectionTiming::Path;
    timing.add(8, Path::packed);
    timing.add(1, Path::host);
    timing.add(9, Path::large_rows, .25);
    timing.add(64, Path::large_rows, .75);
    timing.add(8, Path::batch_unsupported, .5);
    check(
        timing.rows == 90 && timing.packed_calls == 1 && timing.host_calls == 1,
        "projection_rows_and_completed_paths"
    );
    check(
        timing.large_row_calls == 2 && timing.large_row_seconds == 1,
        "projection_large_row_cost"
    );
    check(
        timing.unsupported_calls == 1 && timing.unsupported_seconds == .5,
        "projection_eligible_batch_rejection_cost"
    );
}

int main() {
    projection_timing_aggregates();
    try {
        norms();
        rotation();
        delta();
        delta_passes();
        workers();
        cpu_matvec();
        cpu_matvec_blocks();
        attention();
        placement();
        activations();
        companion_ple_table_weights();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
