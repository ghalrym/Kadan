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
    // Tables never contribute to GPU execution_bytes(); companion PLE shards are
    // also excluded from backbone packed_bytes() so VRAM/offload planning never
    // reserves GPU or hybrid cache space for the host-RAM/disk Engram table.
    check(weights.execution_bytes() == 0, "ple_table_no_gpu_exec_bytes");
    check(
        weights.table_bytes("per_layer_token_embd.weight") == 6 * 136, "ple_table_bytes"
    );
    check(weights.packed_bytes() == 4 * 2 * 2, "ple_excluded_from_backbone_packed");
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

void qwen4_imrope() {
    // 1. Text-only parity: identical {pos, pos, pos, 0} matches standard rope.
    constexpr std::size_t width = 256, rotary = 64;
    constexpr float base = 10000000.0f;
    constexpr std::array<int, 4> sections{11, 11, 10, 0};
    Vec x_ref(width), x_im(width);
    for (std::size_t i = 0; i < width; ++i)
        x_ref[i] = x_im[i] = std::sin(0.13f * float(i + 1));
    kadan::text::rope(x_ref, width, rotary, 17, base);
    kadan::text::imrope(x_im, width, rotary, 17, 17, 17, 0, sections, base);
    for (std::size_t i = 0; i < width; ++i)
        near(x_im[i], x_ref[i], "imrope_text_parity", 1e-5f);

    // 2. Multimodal 3D interleaved M-RoPE: pairs i % 3 == 1 (i < 33) use p_h,
    //    i % 3 == 2 (i < 30) use p_w, remaining pairs use p_t; dims >= 64 untouched.
    Vec m(width);
    for (std::size_t i = 0; i < width; ++i)
        m[i] = std::cos(0.07f * float(i + 1));
    const Vec orig = m;
    const std::array<int, 4> pos3d{5, 11, 23, 0};
    kadan::text::imrope(
        m, width, rotary, pos3d[0], pos3d[1], pos3d[2], pos3d[3], sections, base
    );
    const std::size_t half = rotary / 2;
    for (std::size_t i = 0; i < half; ++i) {
        int p = pos3d[0];
        if (i % 3 == 1 && i < 3ULL * std::size_t(sections[1]))
            p = pos3d[1];
        else if (i % 3 == 2 && i < 3ULL * std::size_t(sections[2]))
            p = pos3d[2];
        const float theta = float(p) * std::pow(base, -2.0f * float(i) / float(rotary));
        const float c = std::cos(theta), s = std::sin(theta);
        near(m[i], orig[i] * c - orig[i + half] * s, "imrope_3d_lo", 1e-5f);
        near(m[i + half], orig[i] * s + orig[i + half] * c, "imrope_3d_hi", 1e-5f);
    }
    for (std::size_t i = rotary; i < width; ++i)
        check(m[i] == orig[i], "imrope_partial_untouched");
}

void qwen4_engram_hashing() {
    kadan::text::Qwen4PleHashSpec spec;
    spec.ngram_size = 3;
    spec.heads_per_ngram = 8;
    spec.eos_token_id = 248044;
    spec.image_token_id = 248056;
    spec.multipliers = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    spec.head_offsets = {
        0u,
        10000019u,
        20000098u,
        30000201u,
        40000322u,
        50000461u,
        60000602u,
        70000771u,
        80000960u,
        90001183u,
        100001412u,
        110001659u,
        120001912u,
        130002173u,
        140002444u,
        150002747u
    };
    spec.head_vocab_sizes = {
        10000019u,
        10000079u,
        10000103u,
        10000121u,
        10000139u,
        10000141u,
        10000169u,
        10000189u,
        10000223u,
        10000229u,
        10000247u,
        10000253u,
        10000261u,
        10000271u,
        10000303u,
        10000339u
    };

    const std::vector<unsigned> toks{100u, 248044u, 200u, 300u, 999u};
    const std::vector<std::uint8_t> is_img{0, 0, 0, 1, 0};
    const auto full = kadan::text::qwen4exp_ple_row_indices(spec, toks, is_img);
    check(full.size() == toks.size() * 16, "ple_hash_count");

    // Verify independent reference hash at each position:
    // effective tokens: [100, EOS, 200, IMG(248056), 999]
    // pos 0: ctx = [100, EOS, EOS]
    // pos 1: ctx = [EOS, 100, EOS] (EOS cuts predecessors, not ctx[0])
    // pos 2: ctx = [200, EOS, EOS] (pos 1 was EOS -> cuts pos 0 too)
    // pos 3: ctx = [248056, 200, EOS]
    // pos 4: ctx = [999, 248056, 200]
    const std::array<std::array<std::uint64_t, 3>, 5> expected_ctx{
        {{100ULL, 248044ULL, 248044ULL},
         {248044ULL, 100ULL, 248044ULL},
         {200ULL, 248044ULL, 248044ULL},
         {248056ULL, 200ULL, 248044ULL},
         {999ULL, 248056ULL, 200ULL}}
    };
    for (std::size_t i = 0; i < 5; ++i) {
        const std::uint64_t m2 = (expected_ctx[i][0] * spec.multipliers[0])
                                 ^ (expected_ctx[i][1] * spec.multipliers[1]);
        const std::uint64_t m3 = m2 ^ (expected_ctx[i][2] * spec.multipliers[2]);
        for (std::size_t g = 0; g < 8; ++g) {
            check(
                full[i * 16 + g]
                    == (m2 % spec.head_vocab_sizes[g]) + spec.head_offsets[g],
                "ple_hash_2gram"
            );
            check(
                full[i * 16 + 8 + g]
                    == (m3 % spec.head_vocab_sizes[8 + g]) + spec.head_offsets[8 + g],
                "ple_hash_3gram"
            );
        }
    }

    // Verify incremental chunked hashing matches full-sequence hashing bit-for-bit.
    kadan::text::Qwen4TokenHistoryState hist{};
    const auto c0 = kadan::text::qwen4exp_ple_row_indices(
        spec,
        std::span<const unsigned>(toks).subspan(0, 2),
        std::span<const std::uint8_t>(is_img).subspan(0, 2),
        &hist
    );
    const auto c1 = kadan::text::qwen4exp_ple_row_indices(
        spec,
        std::span<const unsigned>(toks).subspan(2, 1),
        std::span<const std::uint8_t>(is_img).subspan(2, 1),
        &hist
    );
    const auto c2 = kadan::text::qwen4exp_ple_row_indices(
        spec,
        std::span<const unsigned>(toks).subspan(3, 2),
        std::span<const std::uint8_t>(is_img).subspan(3, 2),
        &hist
    );
    std::vector<std::uint64_t> stitched;
    stitched.insert(stitched.end(), c0.begin(), c0.end());
    stitched.insert(stitched.end(), c1.begin(), c1.end());
    stitched.insert(stitched.end(), c2.begin(), c2.end());
    check(stitched == full, "ple_hash_chunked_continuity");
}

void qwen4_qsa_block_selection() {
    // 1. Dense regime: visible=10, compress=4 -> 2 complete blocks <= top_k/4 = 2.
    const Vec q_small(4 * 4, 1.0f);
    const Vec k_small(2 * 4, 1.0f);
    const auto dense_pos =
        kadan::text::qwen4exp_qsa_select_positions(q_small, k_small, 10, 4, 4, 4, 8);
    check(
        dense_pos == std::vector<std::size_t>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}),
        "qsa_dense_all"
    );

    // 2. Sparse regime: visible=22, compress=4 -> 5 complete blocks + 2 tail tokens.
    //    top_k=8 -> selects top 2 blocks + tail {20, 21}.
    //    Block 0: negative dot (clamped to 0 by ReLU)
    //    Block 1: score = 3.0
    //    Block 2: score = 1.0
    //    Block 3: score = 5.0
    //    Block 4: score = 0.5
    Vec q(2 * 4, 0.0f);
    q[0] = 1.0f;  // head 0 reads dim 0
    q[5] = 1.0f;  // head 1 reads dim 1
    Vec k_pool(5 * 4, 0.0f);
    k_pool[0 * 4 + 0] = -10.0f;
    k_pool[0 * 4 + 1] = -10.0f;  // ReLU -> 0
    k_pool[1 * 4 + 0] = 2.0f;
    k_pool[1 * 4 + 1] = 1.0f;  // ReLU sum -> 3
    k_pool[2 * 4 + 0] = 1.0f;
    k_pool[2 * 4 + 1] = -5.0f;  // ReLU sum -> 1
    k_pool[3 * 4 + 0] = 2.0f;
    k_pool[3 * 4 + 1] = 3.0f;  // ReLU sum -> 5
    k_pool[4 * 4 + 0] = 0.5f;
    k_pool[4 * 4 + 1] = 0.0f;  // ReLU sum -> 0.5

    const auto sparse_pos =
        kadan::text::qwen4exp_qsa_select_positions(q, k_pool, 22, 2, 4, 4, 8);
    const std::vector<std::size_t> expected{4, 5, 6, 7, 12, 13, 14, 15, 20, 21};
    check(sparse_pos == expected, "qsa_sparse_topk_plus_tail");
}

void qwen4_moe_routing() {
    Vec logits(256, -5.0f);
    const std::array<std::size_t, 8> winners{17, 42, 99, 128, 150, 201, 233, 255};
    for (std::size_t i = 0; i < winners.size(); ++i)
        logits[winners[i]] = 1.0f + float(i) * 0.5f;

    const auto routed = kadan::text::qwen4exp_moe_route_topk(logits, 8, 1.0f);
    check(routed.size() == 8, "moe_route_k");
    float sum = 0.0f;
    for (std::size_t i = 0; i < 8; ++i) {
        check(routed[i].first == winners[7 - i], "moe_route_order");
        check(routed[i].second > 0.0f, "moe_route_pos");
        if (i > 0)
            check(routed[i - 1].second > routed[i].second, "moe_route_monotonic");
        sum += routed[i].second;
    }
    near(sum, 1.0f, "moe_route_renorm", 1e-5f);

    const auto scaled = kadan::text::qwen4exp_moe_route_topk(logits, 8, 2.5f);
    float scaled_sum = 0.0f;
    for (const auto& [idx, w] : scaled)
        scaled_sum += w;
    near(scaled_sum, 2.5f, "moe_route_scale", 1e-5f);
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
        qwen4_imrope();
        qwen4_engram_hashing();
        qwen4_qsa_block_selection();
        qwen4_moe_routing();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
