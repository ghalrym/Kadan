// State ownership only: constructor parameters are scalar placeholders and no
// projection tensors exist. No forward pass, generation or device execution.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <ggml.h>
#include <gguf.h>
#include <iostream>
#include <limits>
#include <numeric>
#include <type_traits>

#include "../src/models/text/gguf_model.hpp"
#include "kadan/gguf_text.hpp"
#include "kadan/inkling_gpu.hpp"
#include "kadan/platform.hpp"
#include "kadan/qwen4_gpu.hpp"

namespace {
using namespace kadan::text;

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class Parameters {
public:
    std::filesystem::path root;
    std::vector<std::string> vectors;
    std::vector<std::string> tables;

    Parameters() {
        static std::atomic<std::uint64_t> counter{0};
        root = std::filesystem::temp_directory_path()
               / ("kadan-text-state-" + std::to_string(kadan::platform::process_id())
                  + "-" + std::to_string(++counter));
        std::filesystem::create_directories(root);
        const std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(
            ggml_init({4 << 20, nullptr, false}), ggml_free
        );
        const std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(
            gguf_init_empty(), gguf_free
        );
        const auto add_vec = [&](const std::string& name) {
            auto* tensor = ggml_new_tensor_1d(tensors.get(), GGML_TYPE_F32, 1);
            ggml_set_name(tensor, name.c_str());
            *static_cast<float*>(tensor->data) = 0;
            gguf_add_tensor(metadata.get(), tensor);
            vectors.push_back(name);
        };
        const auto add_table = [&](const std::string& name) {
            auto* tensor = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F32, 2, 2);
            ggml_set_name(tensor, name.c_str());
            std::fill_n(static_cast<float*>(tensor->data), 4, 0.f);
            gguf_add_tensor(metadata.get(), tensor);
            tables.push_back(name);
        };
        add_vec("token_embd_norm.weight");
        add_vec("output_norm.weight");
        add_vec("output_res_query.weight");
        for (std::size_t i = 0; i < 24; ++i) {
            const auto prefix = "blk." + std::to_string(i) + ".";
            const bool is_swa = (i % 6) != 5;
            if (is_swa) {
                add_vec(prefix + "attn_norm.weight");
            } else {
                add_vec(prefix + "attn_q_inp_norm.weight");
                add_vec(prefix + "attn_k_inp_norm.weight");
                add_vec(prefix + "attn_v_inp_norm.weight");
            }
            add_table(prefix + "attn_q_clip.weight");
            add_table(prefix + "attn_rel_bias.weight");
            add_table(prefix + "attn_rel_clip.weight");
            add_table(prefix + "attn_k_conv.weight");
            add_table(prefix + "attn_v_conv.weight");
            add_table(prefix + "attn_post_conv.weight");
            add_table(prefix + "ffn_post_conv.weight");
            if (i > 0) {
                if (is_swa)
                    add_vec(prefix + "attn_res_query.weight");
                else
                    add_table(prefix + "attn_res_query.weight");
            }
            add_vec(prefix + "ffn_res_query.weight");
            add_vec(prefix + "ffn_norm.weight");
            add_vec(prefix + "exp_probs_b.bias");
            if (i >= 6 && i < 18)
                add_table(prefix + "loop_msg_query.weight");
        }
        check(
            gguf_write_to_file(
                metadata.get(), (root / "state.gguf").string().c_str(), false
            ),
            "state_parameters_write"
        );
    }

    ~Parameters() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }
};

struct NoCompute final : kadan::DenseCompute {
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
        throw std::runtime_error("unexpected_state_projection");
    }

    void
    copy_recurrent_state(std::uint64_t, std::span<float>, std::span<float>) override {
        throw std::runtime_error("unexpected_state_device_copy");
    }
};

template <class F> void buffers(ModelState& state, F fn) {
    for (auto& layer : state.layers)
        std::visit(
            [&](auto& saved) {
                using T = std::decay_t<decltype(saved)>;
                if constexpr (std::is_same_v<T, AttentionState>) {
                    fn(saved.keys);
                    fn(saved.values);
                } else if constexpr (std::is_same_v<T, InklingLayerState>) {
                    fn(saved.attention.keys);
                    fn(saved.attention.values);
                    fn(saved.conv);
                } else if constexpr (std::is_same_v<T, Qwen4DeltaNetState>) {
                    fn(saved.conv);
                    fn(saved.ssm);
                    if (!saved.ple_conv.empty())
                        fn(saved.ple_conv);
                } else if constexpr (std::is_same_v<T, Qwen4QsaState>) {
                    fn(saved.keys);
                    fn(saved.values);
                    fn(saved.indexer_k_raw);
                    fn(saved.indexer_k_pooled);
                }
            },
            layer
        );
}

void fp16_conversion_round_trip() {
    check(fp32_to_fp16(0.0f) == 0x0000u && fp16_to_fp32(0x0000u) == 0.0f, "fp16_zero");
    check(fp32_to_fp16(-0.0f) == 0x8000u, "fp16_neg_zero");
    check(fp32_to_fp16(1.0f) == 0x3c00u && fp16_to_fp32(0x3c00u) == 1.0f, "fp16_one");
    check(
        fp32_to_fp16(-2.5f) == 0xc100u && fp16_to_fp32(0xc100u) == -2.5f,
        "fp16_neg_normal"
    );
    check(
        fp32_to_fp16(65504.0f) == 0x7bffu && fp16_to_fp32(0x7bffu) == 65504.0f,
        "fp16_max"
    );
    check(
        fp32_to_fp16(1e5f) == 0x7c00u && !fp16_is_finite(0x7c00u), "fp16_overflow_inf"
    );
    check(
        !fp16_is_finite(fp32_to_fp16(std::numeric_limits<float>::quiet_NaN())),
        "fp16_nan"
    );
    // Subnormal round-trip: smallest positive binary16 is 2^-24.
    const std::uint16_t min_sub = fp32_to_fp16(std::ldexp(1.0f, -24));
    check(
        min_sub == 0x0001u && fp16_to_fp32(min_sub) == std::ldexp(1.0f, -24),
        "fp16_subnormal"
    );
    check(fp16_is_finite(min_sub) && fp16_is_finite(0x7bffu), "fp16_finite");
}

void round_trip() {
    Parameters parameters;
    GgufWeights weights(parameters.root.string().c_str(), nullptr);
    for (const auto& name : parameters.vectors)
        weights.vector(name, {1});
    for (const auto& name : parameters.tables)
        weights.table(name, 2, 2);
    NoCompute compute;
    // Context 1026 > SWA window 1024 verifies 40 ring-buffered SWA slots and
    // 8 full-context slots across the 48 logical Inkling 2 passes without allocating
    // unnecessary extra full-context slots under Debug+ASan.
    auto model = inkling2_loop_model(weights, compute, 1026);
    const std::size_t expected_device_state =
        (40ULL * 2 * (2 * 1024) + 8ULL * 2 * 1026)
            * kadan::InklingGeometry::kv_q8_row_bytes
        + 48ULL * 3 * 6656 * sizeof(float)
        + 2ULL * kadan::inkling_gpu_boundary_bytes(1026)
        + 24ULL * 1024 * 16 * sizeof(float) + (16ULL * 1024 * 1024);
    check(
        model->device_state_bytes() == expected_device_state,
        "inkling_device_state_bytes"
    );
    auto state = model->take_state();
    check(state.layers.size() == 48, "inkling_slot_count");
    std::size_t swa_slots = 0, full_slots = 0;
    for (const auto& layer : state.layers) {
        const auto& slot = std::get<InklingLayerState>(layer);
        if (slot.sliding_window) {
            ++swa_slots;
            check(slot.attention.keys.size() == 1024 * 1024, "swa_kv_capacity");
            check(slot.attention.values.size() == 1024 * 1024, "swa_v_capacity");
        } else {
            ++full_slots;
            check(slot.attention.keys.size() == 1026 * 1024, "full_kv_capacity");
            check(slot.attention.values.size() == 1026 * 1024, "full_v_capacity");
        }
        check(slot.conv.size() == 6656 * 3, "conv_state_size");
    }
    check(swa_slots == 40 && full_slots == 8, "swa_full_partition");

    std::vector<std::size_t> sizes;
    std::size_t value = 0;
    buffers(state, [&](auto& buffer) {
        using Elem = std::decay_t<decltype(buffer)>::value_type;
        sizes.push_back(buffer.size());
        const auto fill_val = static_cast<Elem>(++value);
        std::fill(buffer.begin(), buffer.end(), fill_val);
    });
    // Repeat on the same emptied instance, as checkpoint save/restore do.
    for (int round = 0; round < 2; ++round) {
        model->restore_state(std::move(state));
        state = model->take_state();
        check(state.layers.size() == 48, "state_layer_count");
        std::size_t index = 0;
        buffers(state, [&](auto& buffer) {
            using Elem = std::decay_t<decltype(buffer)>::value_type;
            check(buffer.size() == sizes.at(index++), "state_buffer_size");
            const auto expected = static_cast<Elem>(index);
            check(
                std::all_of(
                    buffer.begin(), buffer.end(), [&](Elem v) { return v == expected; }
                ),
                "state_buffer_values"
            );
        });
        check(index == sizes.size(), "state_buffer_count");
    }
}

void checkpoint_copy() {
    using HalfVec = std::vector<std::uint16_t>;
    const std::uint16_t h1 = fp32_to_fp16(1.f), h2 = fp32_to_fp16(2.f),
                        h3 = fp32_to_fp16(3.f), h4 = fp32_to_fp16(4.f),
                        hm1 = fp32_to_fp16(-1.f);
    ModelState state;
    // Full-attention slot: 9 positions, 2 values/position -> prefix 8 compacts to 16
    // FP16 values.
    state.layers.emplace_back(
        InklingLayerState{{HalfVec(18, h1), HalfVec(18, h2)}, Vec{10.f, 11.f}, false}
    );
    // Sliding-window slot: ring-buffered, copies whole FP16 KV + F32 conv.
    state.layers.emplace_back(
        InklingLayerState{{HalfVec(8, h3), HalfVec(8, h4)}, Vec{12.f, 13.f}, true}
    );
    const auto full_bytes = state_memory_bytes(state);
    auto compact = compact_state(state, 8, 9);
    check(state_memory_bytes(compact) < full_bytes, "compact_reduces_bytes");
    const auto& c_full = std::get<InklingLayerState>(compact.layers[0]);
    check(!c_full.sliding_window, "checkpoint_full_flag");
    check(
        c_full.attention.keys.size() == 16 && c_full.attention.values.size() == 16,
        "checkpoint_full_compact_size"
    );
    check(c_full.attention.keys[15] == h1, "checkpoint_full_key_prefix");
    check(c_full.attention.values[15] == h2, "checkpoint_full_value_prefix");
    check(c_full.conv == Vec({10.f, 11.f}), "checkpoint_full_conv");
    const auto& c_swa = std::get<InklingLayerState>(compact.layers[1]);
    check(c_swa.sliding_window, "checkpoint_swa_flag");
    check(c_swa.attention.keys == HalfVec(8, h3), "checkpoint_swa_keys");
    check(c_swa.attention.values == HalfVec(8, h4), "checkpoint_swa_values");
    check(c_swa.conv == Vec({12.f, 13.f}), "checkpoint_swa_conv");

    ModelState target;
    target.layers.emplace_back(
        InklingLayerState{{HalfVec(18, hm1), HalfVec(18, hm1)}, Vec{0.f, 0.f}, false}
    );
    target.layers.emplace_back(
        InklingLayerState{{HalfVec(8, hm1), HalfVec(8, hm1)}, Vec{0.f, 0.f}, true}
    );
    restore_compact_state(compact, target, 8, 9);
    const auto& restored_full = std::get<InklingLayerState>(target.layers[0]);
    check(restored_full.attention.keys[15] == h1, "restored_full_key_prefix");
    check(restored_full.attention.values[15] == h2, "restored_full_value_prefix");
    check(
        restored_full.attention.keys.back() == hm1
            && restored_full.attention.values.back() == hm1,
        "checkpoint_suffix_not_copied"
    );
    check(restored_full.conv == Vec({10.f, 11.f}), "restored_full_conv");
    const auto& restored_swa = std::get<InklingLayerState>(target.layers[1]);
    check(restored_swa.attention.keys == HalfVec(8, h3), "restored_swa_keys");
    check(restored_swa.attention.values == HalfVec(8, h4), "restored_swa_values");
    check(restored_swa.conv == Vec({12.f, 13.f}), "restored_swa_conv");
}

void inkling_gpu_geometry_and_scratch() {
    using G = kadan::InklingGeometry;
    static_assert(G::n_phys == 24);
    static_assert(G::n_slots == 48);
    static_assert(G::n_embd == 2304 && G::n_embd % 256 == 0);
    static_assert(G::n_ff_exp == 1152 && G::n_ff_exp % 32 == 0);
    std::size_t swa = 0, full = 0;
    for (std::size_t s = 0; s < G::n_slots; ++s) {
        if (G::is_swa_phys(G::slot_phys(s)))
            ++swa;
        else
            ++full;
    }
    check(swa == 40 && full == 8, "inkling_geometry_slot_split");
    // At 65,536 context, FP16 host KV + F32 conv stays ~2.16 GiB (half of FP32),
    // and FP16 GPU mirrors + boundaries stay well below 3 GiB.
    const std::size_t bnd_2k = kadan::inkling_gpu_boundary_bytes(2048);
    const std::size_t bnd_65k = kadan::inkling_gpu_boundary_bytes(65536);
    check(
        bnd_2k == bnd_65k && bnd_2k % sizeof(float) == 0, "inkling_gpu_boundary_bytes"
    );
    const std::size_t dev_65k = inkling2_loop_device_state_bytes(65536);
    const std::size_t dev_65k_hybrid = inkling2_loop_device_state_bytes(65536, false);
    const std::size_t host_65k = inkling2_loop_state_bytes(65536);
    check(dev_65k < (1600ULL << 20), "inkling_65k_device_state_q8_compact");
    check(dev_65k_hybrid < (1400ULL << 20), "inkling_65k_hybrid_device_state_q8");
    check(host_65k < (2300ULL << 20), "inkling_65k_host_state_fp16");

    // Hybrid expert placement planner tests (IQ4_NL and Q8_0 footprints).
    constexpr std::size_t gib = 1024ULL << 20;
    constexpr std::size_t iq4_pair = 2985984ULL + 1492992ULL;  // 4.27 MiB
    constexpr std::size_t q8_pair = 5640192ULL + 2820096ULL;   // 8.07 MiB
    std::array<std::size_t, G::n_phys> iq4_layers{};
    iq4_layers.fill(iq4_pair);
    std::array<std::size_t, G::n_phys> q8_layers{};
    q8_layers.fill(q8_pair);

    // 1. High-VRAM 24 GiB GPU running IQ4_NL: 100% full-resident fast path.
    const auto full_24g =
        kadan::plan_inkling_hybrid_experts(18ULL * gib, 1500ULL << 20, iq4_layers);
    check(
        full_24g.feasible && full_24g.full_resident
            && full_24g.full_resident_layers == G::n_phys
            && full_24g.total_resident_experts == G::n_phys * G::n_experts,
        "inkling_hybrid_24g_stays_full_resident"
    );

    // 2. 16 GiB GPU running IQ4_NL (~10 GiB weight bank): hybrid mode keeps ALL
    //    12 looped core layers (6..17, 36 of 48 slots) 100% VRAM-resident plus
    //    additional prelude layers.
    const auto hybrid_16g =
        kadan::plan_inkling_hybrid_experts(10ULL * gib, 1500ULL << 20, iq4_layers);
    check(hybrid_16g.feasible && !hybrid_16g.full_resident, "inkling_hybrid_16g_mode");
    for (std::size_t ip = G::loop_start; ip < G::loop_end; ++ip)
        check(
            hybrid_16g.layer_resident_experts[ip] == G::n_experts,
            "inkling_hybrid_16g_all_loop_layers_resident"
        );
    check(
        hybrid_16g.full_resident_layers >= 15
            && hybrid_16g.resident_expert_bytes
                   <= 10ULL * gib - (1500ULL << 20) - (32ULL << 20),
        "inkling_hybrid_16g_budget_and_layers"
    );

    // 3. 24 GiB GPU running Q8_0 (~18 GiB weight bank): all 12 looped layers
    //    stay 100% VRAM-resident in hybrid mode.
    const auto hybrid_q8 =
        kadan::plan_inkling_hybrid_experts(18ULL * gib, 2ULL * gib, q8_layers);
    check(hybrid_q8.feasible && !hybrid_q8.full_resident, "inkling_hybrid_24g_q8_mode");
    for (std::size_t ip = G::loop_start; ip < G::loop_end; ++ip)
        check(
            hybrid_q8.layer_resident_experts[ip] == G::n_experts,
            "inkling_hybrid_24g_q8_all_loop_layers_resident"
        );

    // 4. Tiny VRAM (< non-experts + 32 MiB): infeasible -> clean Strata fallback.
    const auto tiny =
        kadan::plan_inkling_hybrid_experts(1ULL * gib, 1500ULL << 20, iq4_layers);
    check(!tiny.feasible && !tiny.full_resident, "inkling_hybrid_tiny_infeasible");
}

void hybrid_host_cache_lru_and_variant_eviction() {
    auto write_expert_gguf = [](const std::filesystem::path& dir, float down_scale) {
        std::filesystem::create_directories(dir);
        const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({4 << 20, nullptr, false}), ggml_free
        );
        const std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
            gguf_init_empty(), gguf_free
        );
        // 3 experts of 4x4 F32 (64 bytes each): one shared gate_up, one variant down.
        auto* gu = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 4, 4, 3);
        ggml_set_name(gu, "blk.6.ffn_gate_up_exps.weight");
        auto* gu_data = static_cast<float*>(gu->data);
        for (std::size_t i = 0; i < 4 * 4 * 3; ++i)
            gu_data[i] = float(i + 1);
        gguf_add_tensor(meta.get(), gu);

        auto* dn = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 4, 4, 3);
        ggml_set_name(dn, "blk.6.ffn_down_exps.weight");
        auto* dn_data = static_cast<float*>(dn->data);
        for (std::size_t i = 0; i < 4 * 4 * 3; ++i)
            dn_data[i] = down_scale * float(i + 1);
        gguf_add_tensor(meta.get(), dn);

        check(
            gguf_write_to_file(
                meta.get(), (dir / "experts.gguf").string().c_str(), false
            ),
            "hybrid_cache_write_gguf"
        );
    };

    static std::atomic<std::uint64_t> cache_counter{0};
    const std::filesystem::path root =
        std::filesystem::temp_directory_path()
        / ("kadan-hybrid-cache-" + std::to_string(kadan::platform::process_id()) + "-"
           + std::to_string(++cache_counter));
    std::filesystem::create_directories(root);

    struct Cleanup {
        std::filesystem::path path;

        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } cleanup{root};

    write_expert_gguf(root / "base", 1.0f);

    const std::atomic_bool cancel{false};
    GgufWeights weights((root / "base").string().c_str(), &cancel);
    weights.matrix("blk.6.ffn_gate_up_exps.weight", 4, 4, 3);
    weights.matrix("blk.6.ffn_down_exps.weight", 4, 4, 3);
    weights.finish();

    // Budget for 2 slices (128 bytes): 3rd slice evicts oldest LRU while keeping
    // returned shared_ptr alive.
    weights.set_ram_budget(128);
    auto gu0 =
        weights.read_or_cache_host_slice("blk.6.ffn_gate_up_exps.weight", 0, cancel);
    auto dn0 =
        weights.read_or_cache_host_slice("blk.6.ffn_down_exps.weight", 0, cancel);
    check(
        weights.hybrid_host_cache_stats()
            == std::pair<kadan::Bytes, std::size_t>{128, 2},
        "hybrid_cache_fill"
    );
    // Touch gu0 so dn0 becomes LRU; reading dn1 evicts dn0 while keeping gu0.
    auto gu0_hit =
        weights.read_or_cache_host_slice("blk.6.ffn_gate_up_exps.weight", 0, cancel);
    check(gu0_hit.get() == gu0.get(), "hybrid_cache_hit_same_buffer");
    auto dn1 =
        weights.read_or_cache_host_slice("blk.6.ffn_down_exps.weight", 1, cancel);
    check(
        weights.hybrid_host_cache_stats()
            == std::pair<kadan::Bytes, std::size_t>{128, 2},
        "hybrid_cache_lru_cap"
    );
    // Previously returned dn0 shared_ptr remains valid even after eviction.
    check(
        reinterpret_cast<const float*>(dn0->data())[0] == 1.0f,
        "hybrid_cache_evicted_ptr_alive"
    );

    // Zero budget reads directly without caching, and clear frees everything.
    weights.clear_hybrid_host_cache();
    check(
        weights.hybrid_host_cache_stats() == std::pair<kadan::Bytes, std::size_t>{0, 0},
        "hybrid_cache_cleared"
    );
    // reset_placement() clears both hybrid host cache and Strata placement cleanly.
    weights.set_ram_budget(128);
    (void)weights.read_or_cache_host_slice("blk.6.ffn_gate_up_exps.weight", 0, cancel);
    check(weights.hybrid_host_cache_stats().second == 1, "reset_placement_seeded");
    weights.reset_placement(nullptr);
    check(
        weights.hybrid_host_cache_stats() == std::pair<kadan::Bytes, std::size_t>{0, 0},
        "reset_placement_cleared"
    );
    weights.set_ram_budget(0);
    auto uncached =
        weights.read_or_cache_host_slice("blk.6.ffn_gate_up_exps.weight", 2, cancel);
    check(uncached->size() == 64, "hybrid_cache_zero_budget_read");
    check(
        weights.hybrid_host_cache_stats() == std::pair<kadan::Bytes, std::size_t>{0, 0},
        "hybrid_cache_zero_budget_empty"
    );
}

void chat_host_memory_plan_scales_checkpoint_pool_and_swap_headroom() {
    constexpr std::size_t gib = 1024ULL * 1024 * 1024;
    // Representative Inkling 2 Mini IQ4_NL 65K-context plan figures.
    const std::size_t one_slot = 2212ULL << 20;       // ~2.16 GiB
    const std::size_t base_host = 5450ULL << 20;      // ~5.32 GiB
    const std::size_t packed = 20170ULL << 20;        // ~19.70 GiB
    const std::size_t device_state = 1350ULL << 20;   // ~1.32 GiB (Q8_0 KV)
    const std::size_t variant_delta = 4064ULL << 20;  // ~3.97 GiB (34 tensors)

    auto make_plan = [&]() {
        return Plan{
            65536,
            base_host,
            packed,
            704,
            packed,
            0,
            device_state,
            one_slot,
            variant_delta
        };
    };

    // 1. Roomy host RAM (48 GiB) + 24 GiB full-resident GPU:
    //    expands CheckpointPool to 4 slots AND leaves >= 2*delta + 2 GiB spare
    //    so variant hot-swap chooses pinned_host_ram (~200 ms) over stream_repack.
    {
        auto p = make_plan();
        const std::size_t avail_host = 48ULL * gib;
        plan_chat_host_memory(p, avail_host, 24ULL * gib);
        check(p.checkpoint_pool == kMaxCheckpointPoolSlots * one_slot, "roomy_pool_4x");
        check(
            p.host == base_host + (kMaxCheckpointPoolSlots - 1) * one_slot,
            "roomy_host_expanded"
        );
        check(p.host + p.cache <= avail_host, "roomy_within_budget");
    }

    // 2. Moderate host RAM (28 GiB) + 24 GiB full-resident GPU:
    //    prioritizes 4-slot baseline CheckpointPool ahead of unneeded host weight
    //    cache.
    {
        auto p = make_plan();
        const std::size_t avail_host = 28ULL * gib;
        plan_chat_host_memory(p, avail_host, 24ULL * gib);
        check(
            p.checkpoint_pool >= kBaselineCheckpointPoolSlots * one_slot
                && p.checkpoint_pool <= kMaxCheckpointPoolSlots * one_slot,
            "moderate_pool_4x"
        );
    }

    // 3. Hybrid 12 GiB GPU + 28 GiB host RAM:
    //    protects offloaded hybrid expert weight cache first, then expands pool.
    {
        auto p = make_plan();
        const std::size_t avail_host = 28ULL * gib;
        const std::size_t avail_gpu = 12ULL * gib;
        plan_chat_host_memory(p, avail_host, avail_gpu);
        const std::size_t expected_offload =
            packed - (avail_gpu - (device_state + kFullGpuResidencyCushionBytes));
        check(p.cache >= expected_offload, "hybrid_protects_weight_cache");
        check(p.checkpoint_pool > one_slot, "hybrid_still_expands_pool");
        check(
            p.host + p.cache + kChatHostHeadroomBytes <= avail_host,
            "hybrid_keeps_headroom"
        );
    }

    // 4. Tight 14 GiB host RAM + 12 GiB GPU:
    //    gives all excess to hybrid weight cache and keeps 1-slot pool unchanged.
    {
        auto p = make_plan();
        const std::size_t avail_host = 14ULL * gib;
        plan_chat_host_memory(p, avail_host, 12ULL * gib);
        check(p.checkpoint_pool == one_slot, "tight_keeps_1x_pool");
        check(p.host == base_host, "tight_host_unchanged");
        check(
            p.cache == avail_host - base_host - kChatHostHeadroomBytes,
            "tight_all_excess_to_hybrid_cache"
        );
    }

    // 5. Below headroom: zeroes cache without mutating base host/pool.
    {
        auto p = make_plan();
        plan_chat_host_memory(p, base_host + gib, 24ULL * gib);
        check(
            p.cache == 0 && p.host == base_host && p.checkpoint_pool == one_slot,
            "below_headroom_safe"
        );
    }
}

void qwen4_state_memory_and_compact() {
    // Verify exact Qwen4-35B-A3B state memory accounting (30 DeltaNet + 10 QSA + PLE).
    const std::size_t ctx = 4096;
    const std::size_t expected_deltanet =
        30ULL * (3ULL * 8192 + 32ULL * 128 * 128) * sizeof(float)
        + 9ULL * 8192 * sizeof(float);
    const std::size_t expected_qsa_layer =
        (2ULL * ctx * 512 + ctx * 128 + (ctx / 4) * 128) * sizeof(std::uint16_t);
    const std::size_t expected_host =
        expected_deltanet + 10ULL * expected_qsa_layer + sizeof(Qwen4TokenHistoryState);
    check(qwen4exp_state_bytes(ctx) == expected_host, "qwen4_state_bytes");
    const std::size_t expected_dev_qsa_layer =
        (2ULL * ctx * 512 + 2ULL * ctx * 128) * sizeof(std::uint16_t);
    const std::size_t expected_dev_qsa_extra =
        (10ULL * ctx * 128 * 3 / 4) * sizeof(std::uint16_t) + expected_dev_qsa_layer;
    const std::size_t dev_with_mtp = qwen4exp_device_state_bytes(ctx, true);
    const std::size_t dev_with_hybrid_mtp = qwen4exp_device_state_bytes(
        ctx, true, kadan::Qwen4Geometry::hybrid_mtp_draft_len
    );
    const std::size_t dev_no_mtp = qwen4exp_device_state_bytes(ctx, false);
    check(
        dev_with_mtp
            == dev_no_mtp + expected_dev_qsa_layer
                   + kadan::Qwen4Geometry::default_mtp_draft_len * expected_deltanet,
        "qwen4_device_state_mtp"
    );
    check(
        dev_with_hybrid_mtp
            == dev_no_mtp + expected_dev_qsa_layer
                   + kadan::Qwen4Geometry::hybrid_mtp_draft_len * expected_deltanet,
        "qwen4_device_state_hybrid_mtp"
    );
    check(
        dev_no_mtp == expected_host + expected_dev_qsa_extra + 32ULL * 1024 * 1024,
        "qwen4_device_state_base"
    );

    // Verify compact_state + restore_compact_state round-trip for Qwen4 state variants.
    using HalfVec = std::vector<std::uint16_t>;
    const std::uint16_t h1 = fp32_to_fp16(1.0f);
    const std::uint16_t h2 = fp32_to_fp16(2.0f);
    const std::uint16_t h3 = fp32_to_fp16(3.0f);
    const std::uint16_t h4 = fp32_to_fp16(4.0f);
    const std::uint16_t hm1 = fp32_to_fp16(-1.0f);

    ModelState state;
    state.layers.emplace_back(
        Qwen4DeltaNetState{Vec{1.0f, 2.0f}, Vec{3.0f, 4.0f, 5.0f}, Vec{6.0f, 7.0f}}
    );
    // QSA layer: capacity=16 positions, kv_dim=2, idx_dim=2, compress_ratio=4 -> 4
    // pools. Prefix length = 9 -> 9 raw positions and 9/4 = 2 complete pooled blocks.
    state.layers.emplace_back(
        Qwen4QsaState{
            HalfVec(16 * 2, h1),
            HalfVec(16 * 2, h2),
            HalfVec(16 * 2, h3),
            HalfVec(4 * 2, h4),
            4
        }
    );
    state.layers.emplace_back(Qwen4TokenHistoryState{{42u, 99u}, 2u});

    const std::size_t full_bytes = state_memory_bytes(state);
    auto compact = compact_state(state, 9, 16);
    check(state_memory_bytes(compact) < full_bytes, "qwen4_compact_smaller");

    const auto& c_dn = std::get<Qwen4DeltaNetState>(compact.layers[0]);
    check(
        c_dn.conv == Vec({1.0f, 2.0f}) && c_dn.ssm == Vec({3.0f, 4.0f, 5.0f})
            && c_dn.ple_conv == Vec({6.0f, 7.0f}),
        "qwen4_compact_deltanet"
    );
    const auto& c_qsa = std::get<Qwen4QsaState>(compact.layers[1]);
    check(
        c_qsa.keys.size() == 18 && c_qsa.values.size() == 18
            && c_qsa.indexer_k_raw.size() == 18 && c_qsa.indexer_k_pooled.size() == 4
            && c_qsa.compress_ratio == 4,
        "qwen4_compact_qsa_sizes"
    );
    const auto& c_hist = std::get<Qwen4TokenHistoryState>(compact.layers[2]);
    check(
        c_hist.recent_count == 2u && c_hist.recent_tokens[0] == 42u
            && c_hist.recent_tokens[1] == 99u,
        "qwen4_compact_history"
    );

    ModelState target;
    target.layers.emplace_back(
        Qwen4DeltaNetState{Vec(2, 0.0f), Vec(3, 0.0f), Vec(2, 0.0f)}
    );
    target.layers.emplace_back(
        Qwen4QsaState{
            HalfVec(16 * 2, hm1),
            HalfVec(16 * 2, hm1),
            HalfVec(16 * 2, hm1),
            HalfVec(4 * 2, hm1),
            4
        }
    );
    target.layers.emplace_back(Qwen4TokenHistoryState{{0u, 0u}, 0u});

    restore_compact_state(compact, target, 9, 16);
    const auto& r_dn = std::get<Qwen4DeltaNetState>(target.layers[0]);
    check(
        r_dn.conv == Vec({1.0f, 2.0f}) && r_dn.ssm == Vec({3.0f, 4.0f, 5.0f})
            && r_dn.ple_conv == Vec({6.0f, 7.0f}),
        "qwen4_restore_deltanet"
    );
    const auto& r_qsa = std::get<Qwen4QsaState>(target.layers[1]);
    check(
        r_qsa.keys[17] == h1 && r_qsa.keys[18] == hm1 && r_qsa.values[17] == h2
            && r_qsa.values[18] == hm1 && r_qsa.indexer_k_raw[17] == h3
            && r_qsa.indexer_k_raw[18] == hm1 && r_qsa.indexer_k_pooled[3] == h4
            && r_qsa.indexer_k_pooled[4] == hm1,
        "qwen4_restore_qsa_prefix"
    );
    const auto& r_hist = std::get<Qwen4TokenHistoryState>(target.layers[2]);
    check(
        r_hist.recent_count == 2u && r_hist.recent_tokens[0] == 42u
            && r_hist.recent_tokens[1] == 99u,
        "qwen4_restore_history"
    );
}

void qwen4_hybrid_strata_planner() {
    using G = kadan::Qwen4Geometry;

    // 1. Empirical entropy order must be a complete permutation of 0..39 with
    //    highest-entropy thrashers first and most-skewed layers last.
    std::array<bool, G::n_main_layers> seen{};
    for (std::size_t il : G::kLayerEntropyOrder) {
        check(il < G::n_main_layers && !seen[il], "qwen4_entropy_order_permutation");
        seen[il] = true;
    }
    check(
        G::kLayerEntropyOrder[0] == 14 && G::kLayerEntropyOrder[1] == 0
            && G::kLayerEntropyOrder[2] == 18 && G::kLayerEntropyOrder[3] == 39,
        "qwen4_entropy_top_thrashers"
    );
    check(
        G::kLayerEntropyOrder[39] == 19 && G::kLayerEntropyOrder[38] == 24
            && G::kLayerEntropyOrder[37] == 6 && G::kLayerEntropyOrder[36] == 20,
        "qwen4_entropy_most_skewed_last"
    );

    // Verify recurrent/QSA slot indexing across all 40 main layers.
    std::size_t recr_count = 0;
    std::size_t qsa_count = 0;
    for (std::size_t il = 0; il < G::n_main_layers; ++il) {
        if (G::is_recurrent_layer(il)) {
            check(G::recurrent_slot(il) == recr_count++, "qwen4_recurrent_slot");
        } else {
            check(G::qsa_slot(il) == qsa_count++, "qwen4_qsa_slot");
        }
    }
    check(
        recr_count == G::n_recr_layers && qsa_count == G::n_qsa_layers,
        "qwen4_layer_counts"
    );

    // 2. 48 GB+ GPU with UD-Q8_K_XL (~41.5 GiB backbone): 100% resident.
    {
        const std::size_t non_exp = 5200ULL << 20;  // ~5.2 GiB dense + output + blk.40
        std::array<std::size_t, G::n_main_layers> triples{};
        triples.fill(3500ULL * 1024);  // ~3.5 MiB/expert -> ~896 MiB/layer
        const auto plan =
            kadan::plan_qwen4_hybrid_experts(44ULL << 30, non_exp, triples);
        check(plan.feasible && plan.full_resident, "qwen4_plan_48gb_full_resident");
        check(
            plan.full_resident_layers == G::n_main_layers && plan.hot_cached_layers == 0
                && plan.total_resident_experts == G::n_main_layers * G::n_experts,
            "qwen4_plan_48gb_counts"
        );
    }

    // 3. 24 GB RTX 4090 with UD-Q4_K_XL (~19.5 GiB weight bank):
    //    pins highest-entropy layers fully resident while reserving balanced GPU
    //    hot-cache slots across all remaining skewed layers (blk.19, 24, 6, 20, ...).
    {
        const std::size_t non_exp = 4050ULL << 20;  // ~4.05 GiB dense + output + blk.40
        std::array<std::size_t, G::n_main_layers> triples{};
        triples.fill(2040ULL * 1024);  // ~510 MiB/layer (256 experts)
        const std::size_t bank = 19500ULL << 20;
        const auto plan = kadan::plan_qwen4_hybrid_experts(bank, non_exp, triples);
        check(plan.feasible && !plan.full_resident, "qwen4_plan_24gb_hybrid");
        check(
            plan.full_resident_layers >= 20 && plan.full_resident_layers <= 28,
            "qwen4_plan_24gb_resident_layers"
        );
        check(
            plan.hot_cached_layers == G::n_main_layers - plan.full_resident_layers,
            "qwen4_plan_24gb_all_spilled_hot_cached"
        );
        // Top thrashers must be 256/256 resident.
        check(
            plan.layer_resident_experts[14] == G::n_experts
                && plan.layer_resident_experts[0] == G::n_experts
                && plan.layer_resident_experts[18] == G::n_experts
                && plan.layer_resident_experts[39] == G::n_experts,
            "qwen4_plan_24gb_thrashers_pinned"
        );
        // Most skewed layer (blk.19) must spill first and get a generous hot cache.
        check(
            plan.layer_resident_experts[19] >= 64
                && plan.layer_resident_experts[19] < G::n_experts,
            "qwen4_plan_24gb_skewed_spills_with_hot_cache"
        );
        check(
            plan.non_expert_bytes + plan.resident_expert_bytes <= bank,
            "qwen4_plan_24gb_within_budget"
        );
    }

    // 4. 8 GB GPU with UD-IQ2_S (~6.5 GiB weight bank, ~3.4 GiB non-expert + MTP,
    //    ~260 MiB/layer MoE): pins top thrashers and distributes hot-cache slots across
    //    all spilled layers.
    {
        const std::size_t non_exp = 3400ULL << 20;
        std::array<std::size_t, G::n_main_layers> triples{};
        triples.fill(1040ULL * 1024);  // ~260 MiB/layer
        const std::size_t bank = 6600ULL << 20;
        const auto plan = kadan::plan_qwen4_hybrid_experts(bank, non_exp, triples);
        check(plan.feasible && !plan.full_resident, "qwen4_plan_8gb_hybrid");
        check(
            plan.full_resident_layers >= 4 && plan.full_resident_layers <= 12,
            "qwen4_plan_8gb_resident_layers"
        );
        check(
            plan.hot_cached_layers == G::n_main_layers - plan.full_resident_layers,
            "qwen4_plan_8gb_all_spilled_hot_cached"
        );
        check(
            plan.layer_resident_experts[14] == G::n_experts
                && plan.layer_resident_experts[0] == G::n_experts,
            "qwen4_plan_8gb_top_thrashers"
        );
        check(
            plan.layer_resident_experts[19]
                    >= kadan::Qwen4HybridPlan::kMinHotCacheExpertsPerLayer
                && plan.layer_resident_experts[19] < G::n_experts,
            "qwen4_plan_8gb_skewed_spills"
        );
        check(
            plan.non_expert_bytes + plan.resident_expert_bytes <= bank,
            "qwen4_plan_8gb_within_budget"
        );
    }

    // 5. Infeasible VRAM budget (smaller than non-expert + headroom) fails cleanly.
    {
        const std::size_t non_exp = 4050ULL << 20;
        std::array<std::size_t, G::n_main_layers> triples{};
        triples.fill(2040ULL * 1024);
        const auto plan =
            kadan::plan_qwen4_hybrid_experts(3000ULL << 20, non_exp, triples);
        check(!plan.feasible, "qwen4_plan_infeasible_tiny_vram");
    }
}

void qwen4_mtp_speculative_verification_and_rollback() {
    // 1. Greedy verification: full accept, partial accept, zero accept.
    {
        const std::array<unsigned, 2> drafts{10u, 20u};
        const std::array<unsigned, 3> target_all{10u, 20u, 30u};
        const auto r_all = kadan::qwen4_mtp_verify_greedy(drafts, target_all);
        check(
            r_all.drafted == 2 && r_all.accepted == 2
                && r_all.tokens == std::vector<unsigned>({10u, 20u, 30u}),
            "qwen4_mtp_greedy_full_accept"
        );

        const std::array<unsigned, 3> target_one{10u, 99u, 30u};
        const auto r_one = kadan::qwen4_mtp_verify_greedy(drafts, target_one);
        check(
            r_one.drafted == 2 && r_one.accepted == 1
                && r_one.tokens == std::vector<unsigned>({10u, 99u}),
            "qwen4_mtp_greedy_partial_accept"
        );

        const std::array<unsigned, 3> target_zero{77u, 20u, 30u};
        const auto r_zero = kadan::qwen4_mtp_verify_greedy(drafts, target_zero);
        check(
            r_zero.drafted == 2 && r_zero.accepted == 0
                && r_zero.tokens == std::vector<unsigned>({77u}),
            "qwen4_mtp_greedy_zero_accept"
        );
    }

    // 2. Stochastic Leviathan rejection sampling: exact accept, residual,
    //    multi-step prefix, and bonus paths (dense and sparse).
    {
        const std::vector<float> q0{0.50f, 0.30f, 0.15f, 0.05f};
        const std::vector<float> p0{0.20f, 0.45f, 0.25f, 0.10f};
        const std::vector<float> p_bonus{0.10f, 0.20f, 0.30f, 0.40f};

        // Deterministic check on rejection: draft = 0 (p0=0.20 < q0=0.50 -> accept prob
        // 0.40). With u = 0.50 > 0.40, must reject and sample from residual
        // max(0, p0 - q0) = [0, 0.15, 0.10, 0.05] -> normalized [0, 0.50, 0.333,
        // 0.167].
        {
            const std::array<unsigned, 1> d{0u};
            const std::vector<std::vector<float>> dp{q0};
            const std::vector<std::vector<float>> tp{p0, p_bonus};
            const std::array<float, 1> u_reject{0.50f};
            const auto r1 =
                kadan::qwen4_mtp_verify_stochastic(d, dp, tp, u_reject, 0.25f);
            check(
                r1.accepted == 0 && r1.tokens == std::vector<unsigned>({1u}),
                "qwen4_mtp_stochastic_residual_tok1"
            );
            const auto r2 =
                kadan::qwen4_mtp_verify_stochastic(d, dp, tp, u_reject, 0.70f);
            check(
                r2.accepted == 0 && r2.tokens == std::vector<unsigned>({2u}),
                "qwen4_mtp_stochastic_residual_tok2"
            );
            // With u = 0.39 < 0.40, must accept draft 0 and draw bonus from p_bonus.
            const std::array<float, 1> u_accept{0.39f};
            const auto r3 =
                kadan::qwen4_mtp_verify_stochastic(d, dp, tp, u_accept, 0.65f);
            check(
                r3.accepted == 1 && r3.tokens == std::vector<unsigned>({0u, 3u}),
                "qwen4_mtp_stochastic_accept_bonus"
            );
            // Multi-step dense accept-first / reject-second checks exact prefix +
            // residual.
            const std::array<unsigned, 2> d2{1u, 0u};
            const std::vector<std::vector<float>> dp2{q0, q0};
            const std::vector<std::vector<float>> tp2{p0, p0, p_bonus};
            const std::array<float, 2> u_partial{0.99f, 0.41f};
            const auto r4 =
                kadan::qwen4_mtp_verify_stochastic(d2, dp2, tp2, u_partial, 0.30f);
            check(
                r4.accepted == 1 && r4.tokens == std::vector<unsigned>({1u, 1u}),
                "qwen4_mtp_stochastic_partial_accept_residual"
            );
        }

        // Top-K / Top-P nucleus truncation preserves exact token IDs and normalized
        // weights.
        {
            const std::vector<std::pair<float, unsigned>> topk{
                {3.0f, 100u}, {2.0f, 200u}, {1.0f, 300u}, {-10.0f, 400u}
            };
            // Raw softmax at temp=1.0: p(100)~0.6652, p(200)~0.2447 (cum 0.91 >= 0.85).
            // Nucleus top_p=0.85 keeps {100, 200} and drops {300, 400}.
            const auto sp = kadan::qwen4_topk_to_sparse_probs(topk, 1.0f, 0.85f);
            check(
                sp.size() == 2 && sp[0].token == 100u && sp[1].token == 200u,
                "qwen4_sparse_top_p_tokens"
            );
            const double w0 = 1.0 / (1.0 + std::exp(-1.0));
            const double w1 = 1.0 - w0;
            check(
                std::abs(double(sp[0].prob) - w0) < 1e-4
                    && std::abs(double(sp[1].prob) - w1) < 1e-4,
                "qwen4_sparse_top_p_weights"
            );
            check(
                kadan::qwen4_sample_sparse_probs(sp, 0.70f) == 100u
                    && kadan::qwen4_sample_sparse_probs(sp, 0.80f) == 200u,
                "qwen4_sparse_sample_thresholds"
            );
        }

        // Deterministic sparse Leviathan verification on hand-specified distributions
        // across reject-residual, accept+bonus, out-of-support draft, and p>=q accept.
        {
            const std::vector<kadan::Qwen4SparseProb> sp_q{
                {100u, 0.5f}, {200u, 0.3f}, {300u, 0.2f}
            };
            const std::vector<kadan::Qwen4SparseProb> sp_p{
                {100u, 0.2f}, {200u, 0.5f}, {400u, 0.3f}
            };
            const std::vector<kadan::Qwen4SparseProb> sp_bonus{
                {500u, 0.4f}, {600u, 0.6f}
            };
            const std::vector<std::vector<kadan::Qwen4SparseProb>> sp_dp{sp_q};
            const std::vector<std::vector<kadan::Qwen4SparseProb>> sp_tp{
                sp_p, sp_bonus
            };
            // Draft 100: accept_prob = 0.2 / 0.5 = 0.40.
            // Residual max(0, p - q): 200 -> 0.2 (0.4 norm), 400 -> 0.3 (0.6 norm).
            const std::array<unsigned, 1> d100{100u};
            const std::array<float, 1> u_reject{0.41f};
            const auto sr1 = kadan::qwen4_mtp_verify_stochastic_sparse(
                d100, sp_dp, sp_tp, u_reject, 0.30f
            );
            check(
                sr1.accepted == 0 && sr1.tokens == std::vector<unsigned>({200u}),
                "qwen4_sparse_reject_residual_first"
            );
            const auto sr2 = kadan::qwen4_mtp_verify_stochastic_sparse(
                d100, sp_dp, sp_tp, u_reject, 0.70f
            );
            check(
                sr2.accepted == 0 && sr2.tokens == std::vector<unsigned>({400u}),
                "qwen4_sparse_reject_residual_second"
            );
            const std::array<float, 1> u_accept{0.39f};
            const auto sr3 = kadan::qwen4_mtp_verify_stochastic_sparse(
                d100, sp_dp, sp_tp, u_accept, 0.30f
            );
            check(
                sr3.accepted == 1 && sr3.tokens == std::vector<unsigned>({100u, 500u}),
                "qwen4_sparse_accept_bonus_first"
            );
            const auto sr4 = kadan::qwen4_mtp_verify_stochastic_sparse(
                d100, sp_dp, sp_tp, u_accept, 0.70f
            );
            check(
                sr4.accepted == 1 && sr4.tokens == std::vector<unsigned>({100u, 600u}),
                "qwen4_sparse_accept_bonus_second"
            );
            // Draft 300 has p = 0 in target -> must reject even for tiny u > 0.
            const std::array<unsigned, 1> d300{300u};
            const std::array<float, 1> u_tiny{0.01f};
            const auto sr5 = kadan::qwen4_mtp_verify_stochastic_sparse(
                d300, sp_dp, sp_tp, u_tiny, 0.70f
            );
            check(
                sr5.accepted == 0 && sr5.tokens == std::vector<unsigned>({400u}),
                "qwen4_sparse_zero_target_rejects"
            );
            // Draft 200 has p = 0.5 >= q = 0.3 -> accept_prob = 1.0 even for u = 0.99.
            const std::array<unsigned, 1> d200{200u};
            const std::array<float, 1> u_high{0.99f};
            const auto sr6 = kadan::qwen4_mtp_verify_stochastic_sparse(
                d200, sp_dp, sp_tp, u_high, 0.30f
            );
            check(
                sr6.accepted == 1 && sr6.tokens == std::vector<unsigned>({200u, 500u}),
                "qwen4_sparse_high_target_accepts"
            );
        }
    }

    // 3. Engram 3-gram Qwen4TokenHistoryState batched-vs-sequential parity
    // (including replaying a shorter prefix from a saved history snapshot).
    {
        Qwen4PleHashSpec spec{};
        spec.ngram_size = 3;
        spec.heads_per_ngram = 8;
        spec.eos_token_id = 248044;
        spec.image_token_id = 248056;
        spec.multipliers = {131ULL, 137ULL, 149ULL};
        for (std::size_t h = 0; h < 16; ++h) {
            spec.head_offsets[h] = std::uint32_t(h * 1000);
            spec.head_vocab_sizes[h] = 997;
        }
        const std::array<unsigned, 3> prefix{11u, 22u, 33u};
        Qwen4TokenHistoryState saved_hist{};
        (void)qwen4exp_ple_row_indices(spec, prefix, {}, &saved_hist);

        // Batched 3-token advance: [44, 55, 66].
        const std::array<unsigned, 3> batch{44u, 55u, 66u};
        Qwen4TokenHistoryState batch_hist = saved_hist;
        const auto batch_rows = qwen4exp_ple_row_indices(spec, batch, {}, &batch_hist);

        // Sequential single-token reference for the same 3 tokens.
        Qwen4TokenHistoryState seq_hist = saved_hist;
        std::vector<std::uint64_t> seq_rows;
        for (unsigned tok : batch) {
            const std::array<unsigned, 1> one{tok};
            const auto r = qwen4exp_ple_row_indices(spec, one, {}, &seq_hist);
            seq_rows.insert(seq_rows.end(), r.begin(), r.end());
        }
        check(batch_rows == seq_rows, "qwen4_ple_batch_matches_sequential");

        // Replaying a shorter prefix [44, 55] from saved_hist before feeding 77
        // must match advancing sequentially through 44, 55, 77 (note: forward_mtp
        // itself selects which tokens are committed).
        Qwen4TokenHistoryState committed_hist = saved_hist;
        const std::array<unsigned, 2> committed{44u, 55u};
        (void)qwen4exp_ple_row_indices(spec, committed, {}, &committed_hist);

        Qwen4TokenHistoryState ref_hist = saved_hist;
        const std::array<unsigned, 1> t0{44u}, t1{55u}, t2{77u};
        (void)qwen4exp_ple_row_indices(spec, t0, {}, &ref_hist);
        (void)qwen4exp_ple_row_indices(spec, t1, {}, &ref_hist);
        const auto rows_after_prefix =
            qwen4exp_ple_row_indices(spec, t2, {}, &committed_hist);
        const auto rows_ref = qwen4exp_ple_row_indices(spec, t2, {}, &ref_hist);
        check(
            rows_after_prefix == rows_ref,
            "qwen4_ple_saved_history_prefix_matches_sequential"
        );
    }
}

void qwen4_vision_mrope_ple_and_fallback() {
    using VG = kadan::Qwen4VisionGeometry;

    // 1. Smart resize: factor-32 alignment, min/max token bounds, degenerate guard.
    {
        const auto s640 = kadan::qwen4_vision_smart_resize(640, 480);
        check(
            s640.width == 640 && s640.height == 480 && s640.grid_w == 20
                && s640.grid_h == 15 && s640.n_tokens() == 300,
            "qwen4_vision_resize_640x480"
        );

        const auto tiny = kadan::qwen4_vision_smart_resize(16, 16);
        check(
            tiny.width % VG::align == 0 && tiny.height % VG::align == 0
                && tiny.n_tokens() >= VG::min_merged_tokens
                && tiny.n_tokens() == tiny.grid_w * tiny.grid_h,
            "qwen4_vision_resize_tiny_upscale"
        );

        const auto huge = kadan::qwen4_vision_smart_resize(4096, 4096);
        check(
            huge.width % VG::align == 0 && huge.height % VG::align == 0
                && huge.n_tokens() >= VG::min_merged_tokens
                && huge.n_tokens() <= VG::max_merged_tokens
                && huge.n_tokens() == huge.grid_w * huge.grid_h,
            "qwen4_vision_resize_4k_downscale"
        );

        const auto zero = kadan::qwen4_vision_smart_resize(0, 100);
        check(
            zero.n_tokens() == 0 && zero.width == 0 && zero.height == 0,
            "qwen4_vision_zero"
        );
    }

    // 2. M-RoPE 3D `(t, h, w)` layout, rope_delta compression, and chunk-split parity.
    {
        // Prompt: 3 text tokens, then 4x3 image (12 tokens) at offset 3, then 2 text
        // tokens at offsets 15..16 -> total 17 tokens.
        const std::array<kadan::Qwen4ImageGridSpan, 1> imgs{{{3, 12, 4, 3}}};
        std::uint32_t delta_full = 0;
        const auto full =
            kadan::qwen4_build_mrope_positions(0, 17, 0, imgs, delta_full);
        check(full.size() == 17, "qwen4_mrope_full_len");
        // Prefix text 0..2
        for (std::uint32_t i = 0; i < 3; ++i) {
            check(
                full[i].t == i && full[i].h == i && full[i].w == i,
                "qwen4_mrope_prefix_text"
            );
        }
        // Image 4x3 at rp = 3
        for (std::uint32_t r = 0; r < 3; ++r) {
            for (std::uint32_t c = 0; c < 4; ++c) {
                const auto& mp = full[3 + r * 4 + c];
                check(
                    mp.t == 3 && mp.h == 3 + r && mp.w == 3 + c,
                    "qwen4_mrope_image_grid"
                );
            }
        }
        // Suffix text advances by max(grid_w=4, grid_h=3) = 4 -> rp = 7, 8.
        check(
            full[15].t == 7 && full[15].h == 7 && full[15].w == 7 && full[16].t == 8
                && full[16].h == 8 && full[16].w == 8,
            "qwen4_mrope_suffix_text"
        );
        // Cumulative compression: 17 linear tokens - 9 RoPE positions = 8 (12 - 4).
        check(delta_full == 8u, "qwen4_mrope_delta");

        // Split right in the middle of the image span (chunk 1: [0..8), chunk 2:
        // [8..17)).
        std::uint32_t delta_c1 = 0;
        const auto c1 = kadan::qwen4_build_mrope_positions(0, 8, 0, imgs, delta_c1);
        std::uint32_t delta_c2 = 0;
        const auto c2 =
            kadan::qwen4_build_mrope_positions(8, 9, delta_c1, imgs, delta_c2);
        check(delta_c2 == delta_full, "qwen4_mrope_split_delta_exact");
        for (std::size_t i = 0; i < 8; ++i) {
            check(
                c1[i].t == full[i].t && c1[i].h == full[i].h && c1[i].w == full[i].w,
                "qwen4_mrope_split_c1_exact"
            );
        }
        for (std::size_t i = 0; i < 9; ++i) {
            check(
                c2[i].t == full[8 + i].t && c2[i].h == full[8 + i].h
                    && c2[i].w == full[8 + i].w,
                "qwen4_mrope_split_c2_exact"
            );
        }

        // Subsequent decode token at linear position 17 must get rp = 17 - 8 = 9.
        std::uint32_t delta_dec = 0;
        const auto dec =
            kadan::qwen4_build_mrope_positions(17, 1, delta_full, {}, delta_dec);
        check(
            dec.size() == 1 && dec[0].t == 9 && dec[0].h == 9 && dec[0].w == 9
                && delta_dec == delta_full,
            "qwen4_mrope_decode_after_image"
        );

        // Verify rope_delta survives compact_state / restore_compact_state round-trip.
        ModelState st{};
        Qwen4TokenHistoryState hist{};
        hist.recent_tokens = {11u, 22u};
        hist.recent_count = 2;
        hist.rope_delta = delta_full;
        st.layers.emplace_back(hist);
        const auto compacted = compact_state(st, 17, 64);
        ModelState restored{};
        restored.layers.emplace_back(Qwen4TokenHistoryState{});
        restore_compact_state(compacted, restored, 17, 64);
        const auto& rh = std::get<Qwen4TokenHistoryState>(restored.layers[0]);
        check(
            rh.rope_delta == delta_full && rh.recent_count == 2
                && rh.recent_tokens[0] == 11u && rh.recent_tokens[1] == 22u,
            "qwen4_rope_delta_compact_roundtrip"
        );
    }

    // 3. `ple_image_token_id` masking in blk.1 Engram PLE n-gram hashing.
    {
        Qwen4PleHashSpec spec{};
        spec.ngram_size = 3;
        spec.heads_per_ngram = 8;
        spec.eos_token_id = 248044;
        spec.image_token_id = 248056;
        spec.multipliers = {131ULL, 137ULL, 149ULL};
        for (std::size_t h = 0; h < 16; ++h) {
            spec.head_offsets[h] = std::uint32_t(h * 1000);
            spec.head_vocab_sizes[h] = 997;
        }
        // Raw placeholder token ID differs (99999 vs 248056), but when marked as
        // `is_image_token = 1`, both must hash identically to `spec.image_token_id`
        // AND push `spec.image_token_id` into history for the following text token!
        const std::array<unsigned, 3> seq_masked{10u, 99999u, 20u};
        const std::array<std::uint8_t, 3> img_flags{0u, 1u, 0u};
        const std::array<unsigned, 3> seq_explicit{10u, 248056u, 20u};
        Qwen4TokenHistoryState h1{}, h2{};
        const auto r1 = qwen4exp_ple_row_indices(spec, seq_masked, img_flags, &h1);
        const auto r2 = qwen4exp_ple_row_indices(spec, seq_explicit, {}, &h2);
        check(r1 == r2, "qwen4_ple_image_token_masking_exact");
        check(h1.recent_tokens == h2.recent_tokens, "qwen4_ple_image_history_exact");
    }

    // 4. VRAM-pressure automatic CPU fallback decision logic.
    {
        const std::size_t scratch_300 =
            kadan::qwen4_vision_scratch_bytes(300 * 4, true);
        check(scratch_300 > 0 && scratch_300 < (256ULL << 20), "qwen4_vision_scratch");
        check(
            kadan::qwen4_vision_should_use_gpu(
                scratch_300 + (256ULL << 20), 512ULL << 20, 300 * 4, true
            ),
            "qwen4_vision_gpu_with_headroom"
        );
        check(
            !kadan::qwen4_vision_should_use_gpu(
                scratch_300, 512ULL << 20, 300 * 4, true
            ),
            "qwen4_vision_cpu_fallback_when_tight"
        );
        check(
            !kadan::qwen4_vision_should_use_gpu(
                scratch_300 + (256ULL << 20), scratch_300 - 1, 300 * 4, true
            ),
            "qwen4_vision_cpu_fallback_scratch_limit"
        );
        check(
            !kadan::qwen4_vision_should_use_gpu(0, 512ULL << 20, 300 * 4, true),
            "qwen4_vision_cpu_fallback_zero_vram"
        );
        check(
            !kadan::qwen4_vision_should_use_gpu(1ULL << 40, 1ULL << 40, 0, true),
            "qwen4_vision_zero_patches_false"
        );
    }
}

void inkling_mtp_descriptor_and_admission_units() {
    using M = kadan::InklingMtpGeometry;
    // 1. Official Thinking Machines mtp.safetensors requires exactly 54 BF16 tensors.
    const auto specs = kadan::inkling_mtp_required_tensors();
    check(specs.size() == 54u, "inkling_mtp_54_tensors");
    std::size_t total_params = 0;
    for (const auto& s : specs) {
        check(s.rank >= 1u && s.rank <= 2u, "inkling_mtp_tensor_rank");
        const std::size_t elems =
            (s.rank == 1u) ? s.shape[0] : (s.shape[0] * s.shape[1]);
        check(elems > 0u, "inkling_mtp_tensor_nonempty");
        total_params += elems;
    }
    // Official mtp.safetensors has 317,897,872 BF16 elements (635,795,744 bytes
    // of tensor payloads + 5,672-byte safetensors header = 635,801,416 bytes).
    check(total_params == 317897872ULL, "inkling_mtp_param_count");
    check(
        total_params * sizeof(std::uint16_t) + 5672ULL == 635801416ULL,
        "inkling_mtp_file_size_match"
    );
    check(
        M::is_swa_layer(0) && !M::is_swa_layer(1) && M::is_swa_layer(2),
        "inkling_mtp_swa"
    );
    check(M::layer_ring_capacity(0, 65536) == 2048u, "inkling_mtp_swa_ring");
    check(M::layer_ring_capacity(1, 65536) == 65536u, "inkling_mtp_full_ring");

    // 2. fuse_weight [4, 4] row-wise softmax (including large-logit stability).
    const std::array<float, 16> raw_fuse = {
        100.0f,
        100.0f,
        100.0f,
        100.0f,
        -10.0f,
        0.0f,
        10.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        1000.0f,
        1.0f,
        2.0f,
        3.0f,
        4.0f,
    };
    const auto alpha = kadan::inkling_mtp_softmax_fuse_weights(raw_fuse);
    for (std::size_t r = 0; r < 4; ++r) {
        double sum = 0.0;
        for (std::size_t c = 0; c < 4; ++c) {
            check(
                alpha[r][c] >= 0.0f && alpha[r][c] <= 1.0f, "inkling_mtp_alpha_range"
            );
            sum += double(alpha[r][c]);
        }
        check(std::abs(sum - 1.0) < 1e-5, "inkling_mtp_alpha_sum");
    }
    check(std::abs(alpha[0][0] - 0.25f) < 1e-5f, "inkling_mtp_alpha_uniform");
    check(alpha[2][3] > 0.9999f, "inkling_mtp_alpha_dominant");

    // Reject wrong size or non-finite fuse_weight cleanly.
    bool threw_short = false;
    try {
        (void)kadan::inkling_mtp_softmax_fuse_weights(
            std::span<const float>(raw_fuse.data(), 12)
        );
    } catch (const std::exception&) {
        threw_short = true;
    }
    check(threw_short, "inkling_mtp_fuse_reject_short");

    // 3. VRAM footprint sizing & graceful admission fallback.
    const std::size_t w_q8 = kadan::inkling_mtp_weight_bytes(true);
    const std::size_t w_bf16 = kadan::inkling_mtp_weight_bytes(false);
    check(w_q8 > (350ULL << 20) && w_q8 < (480ULL << 20), "inkling_mtp_q8_size");
    check(w_bf16 > (680ULL << 20) && w_bf16 < (820ULL << 20), "inkling_mtp_bf16_size");
    const std::size_t kv_64k = kadan::inkling_mtp_kv_bytes(65536);
    check(kv_64k > (256ULL << 20) && kv_64k < (320ULL << 20), "inkling_mtp_kv_64k");

    // Full-resident with comfortable spare VRAM admits; hybrid or tight VRAM declines.
    check(
        kadan::inkling_mtp_should_admit(2ULL << 30, 65536, false, true),
        "inkling_mtp_admit_roomy"
    );
    check(
        !kadan::inkling_mtp_should_admit(2ULL << 30, 65536, true, true),
        "inkling_mtp_decline_hybrid"
    );
    check(
        !kadan::inkling_mtp_should_admit(300ULL << 20, 65536, false, true),
        "inkling_mtp_decline_tight_vram"
    );
}
}  // namespace

int main() {
    try {
        fp16_conversion_round_trip();
        checkpoint_copy();
        round_trip();
        inkling_gpu_geometry_and_scratch();
        inkling_mtp_descriptor_and_admission_units();
        hybrid_host_cache_lru_and_variant_eviction();
        chat_host_memory_plan_scales_checkpoint_pool_and_swap_headroom();
        qwen4_state_memory_and_compact();
        qwen4_hybrid_strata_planner();
        qwen4_mtp_speculative_verification_and_rollback();
        qwen4_vision_mrope_ple_and_fallback();
        std::cout << "Same-instance text state round trips passed; no inference\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
