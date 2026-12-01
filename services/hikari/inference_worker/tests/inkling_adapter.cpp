#include "kadan/inkling_adapter.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "kadan/text_prefix.hpp"

namespace {

using namespace kadan;

float max_abs_diff(std::span<const float> a, std::span<const float> b) {
    assert(a.size() == b.size());
    float worst = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i)
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
}

template <class Fn> void expect_throws(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    assert(threw);
}

void fill_pattern_fp16(std::vector<std::uint16_t>& dst, float scale, int seed) {
    for (std::size_t i = 0; i < dst.size(); ++i) {
        const int v = int((i * 37u + std::size_t(seed) * 13u) % 29u) - 14;
        dst[i] = f32_to_fp16(float(v) * scale);
    }
}

void test_target_geometry_and_fp16() {
    assert(kTotalAttnLoraTargets == 120u);
    assert(kTotalLoopLoraTargets == 144u);
    assert(kTotalLoraTargets == 264u);

    for (std::size_t idx = 0; idx < kTotalLoraTargets; ++idx) {
        const LoraTargetKey key = lora_target_from_index(idx);
        assert(is_valid_lora_target(key));
        assert(lora_target_index(key) == idx);
        const auto dims = lora_target_dims(key);
        assert(dims.in > 0 && dims.out > 0);
    }

    assert(!is_valid_lora_target(LoraTargetKey{24, 0, LoraTargetKind::attn_q}));
    assert(!is_valid_lora_target(LoraTargetKey{0, 1, LoraTargetKind::attn_q}));
    assert(!is_valid_lora_target(LoraTargetKey{5, 0, LoraTargetKind::loop_ctrl_down}));
    assert(!is_valid_lora_target(LoraTargetKey{18, 0, LoraTargetKind::loop_ctrl_gain}));
    assert(
        !is_valid_lora_target(LoraTargetKey{6, 4, LoraTargetKind::loop_ctrl_forget})
    );

    // Portable FP16 round-trip checks
    for (float v : {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.125f, 3.25f, -15.5f, 1e-4f}) {
        const std::uint16_t h = f32_to_fp16(v);
        const float back = fp16_to_f32(h);
        assert(std::isfinite(back));
        assert(std::fabs(back - v) <= std::max(1e-3f, std::fabs(v) * 2e-3f));
    }
}

void test_binary_serialization_and_validation() {
    AdapterMetadata cog_meta;
    cog_meta.adapter_kind = AdapterKind::lora;
    cog_meta.domain = AdapterDomain::cognitive;
    cog_meta.rank = 4;
    cog_meta.alpha = 8.0f;
    cog_meta.adapter_id = "cog-v1";
    cog_meta.base_model_id = "inkling-2-mini-iq4-nl";
    cog_meta.weight_variant = "base";
    cog_meta.quant = "iq4-nl";

    InklingAdapter cog;
    cog.meta = cog_meta;
    {
        LoraMatrixPair pair;
        pair.key = LoraTargetKey{0, 0, LoraTargetKind::attn_q};
        const auto dims = lora_target_dims(pair.key);
        pair.in = dims.in;
        pair.out = dims.out;
        pair.rank = 4;
        pair.a_fp16.resize(pair.rank * pair.in);
        pair.b_fp16.resize(pair.out * pair.rank);
        fill_pattern_fp16(pair.a_fp16, 0.01f, 3);
        fill_pattern_fp16(pair.b_fp16, 0.02f, 7);
        cog.lora_layers.push_back(std::move(pair));
    }
    validate_inkling_adapter(cog);

    const auto bytes = serialize_inkling_adapter(cog);
    const auto parsed = parse_inkling_adapter(bytes);
    assert(parsed.meta.adapter_kind == AdapterKind::lora);
    assert(parsed.meta.domain == AdapterDomain::cognitive);
    assert(parsed.meta.rank == 4);
    assert(parsed.meta.alpha == 8.0f);
    assert(parsed.meta.adapter_id == "cog-v1");
    assert(parsed.meta.quant == "iq4-nl");
    assert(parsed.lora_layers.size() == 1);
    assert(parsed.lora_layers[0].a_fp16 == cog.lora_layers[0].a_fp16);
    assert(parsed.lora_layers[0].b_fp16 == cog.lora_layers[0].b_fp16);

    // Bundle with both LoRA and Shared Residual FFN + file save/load round-trip
    AdapterMetadata chat_meta;
    chat_meta.adapter_kind = AdapterKind::bundle;
    chat_meta.domain = AdapterDomain::chat;
    chat_meta.rank = 4;
    chat_meta.alpha = 8.0f;
    chat_meta.hidden_dim = 128;
    chat_meta.ffn_scale = 0.75f;
    chat_meta.adapter_id = "chat-v3";
    chat_meta.base_model_id = "inkling-2-mini-abliterated-iq4-nl";
    chat_meta.weight_variant = "abliterated";
    chat_meta.quant = "iq4-nl";

    InklingAdapter bundle;
    bundle.meta = chat_meta;
    {
        LoraMatrixPair pair;
        pair.key = LoraTargetKey{6, 2, LoraTargetKind::loop_ctrl_gain};
        const auto dims = lora_target_dims(pair.key);
        pair.in = dims.in;
        pair.out = dims.out;
        pair.rank = 4;
        pair.a_fp16.resize(pair.rank * pair.in);
        pair.b_fp16.resize(pair.out * pair.rank);
        fill_pattern_fp16(pair.a_fp16, 0.01f, 11);
        fill_pattern_fp16(pair.b_fp16, 0.01f, 13);
        bundle.lora_layers.push_back(std::move(pair));
    }
    {
        ResidualFfnLayer fl;
        fl.phys_layer = 5;
        fl.hidden_dim = 128;
        fl.w_gate_fp16.resize(fl.hidden_dim * InklingGeometry::n_embd);
        fl.w_up_fp16.resize(fl.hidden_dim * InklingGeometry::n_embd);
        fl.w_down_fp16.resize(
            InklingGeometry::n_embd * fl.hidden_dim, std::uint16_t(0)
        );
        fill_pattern_fp16(fl.w_gate_fp16, 0.005f, 19);
        fill_pattern_fp16(fl.w_up_fp16, 0.005f, 23);
        bundle.residual_ffn_layers.push_back(std::move(fl));
    }

    const auto tmp_path =
        std::filesystem::temp_directory_path() / "kadan_inkling_adapter_test.kadp";
    save_inkling_adapter_file(tmp_path, bundle);
    const auto loaded = load_inkling_adapter_file(tmp_path);
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);

    assert(loaded.meta.adapter_kind == AdapterKind::bundle);
    assert(loaded.meta.domain == AdapterDomain::chat);
    assert(loaded.meta.hidden_dim == 128);
    assert(loaded.meta.ffn_scale == 0.75f);
    assert(loaded.lora_layers.size() == 1);
    assert(loaded.residual_ffn_layers.size() == 1);
    assert(
        loaded.residual_ffn_layers[0].w_gate_fp16
        == bundle.residual_ffn_layers[0].w_gate_fp16
    );

    // Corruption and invariant rejection
    auto bad_magic = bytes;
    bad_magic[0] = std::byte{'X'};
    expect_throws([&]() { (void)parse_inkling_adapter(bad_magic); });

    auto truncated = bytes;
    truncated.resize(bytes.size() / 2);
    expect_throws([&]() { (void)parse_inkling_adapter(truncated); });

    auto bad_nan = cog;
    bad_nan.lora_layers[0].a_fp16[0] = 0x7e00u;  // FP16 qNaN
    expect_throws([&]() { validate_inkling_adapter(bad_nan); });

    auto bad_cog_ffn = bundle;
    bad_cog_ffn.meta.domain = AdapterDomain::cognitive;
    expect_throws([&]() { validate_inkling_adapter(bad_cog_ffn); });
}

void test_stacked_lora_math_and_bypass() {
    auto make_lora = [](AdapterDomain dom,
                        std::string id,
                        std::uint16_t rank,
                        float alpha,
                        int seed) {
        InklingAdapter adp;
        adp.meta.adapter_kind = AdapterKind::lora;
        adp.meta.domain = dom;
        adp.meta.rank = rank;
        adp.meta.alpha = alpha;
        adp.meta.adapter_id = std::move(id);
        adp.meta.weight_variant = dom == AdapterDomain::chat ? "abliterated" : "base";
        adp.meta.quant = "iq4-nl";

        for (LoraTargetKey key :
             {LoraTargetKey{2, 0, LoraTargetKind::attn_q},
              LoraTargetKey{2, 0, LoraTargetKind::attn_o},
              LoraTargetKey{7, 1, LoraTargetKind::loop_ctrl_down},
              LoraTargetKey{7, 1, LoraTargetKind::loop_ctrl_gain},
              LoraTargetKey{7, 1, LoraTargetKind::loop_ctrl_forget}}) {
            LoraMatrixPair pair;
            pair.key = key;
            const auto dims = lora_target_dims(key);
            pair.in = dims.in;
            pair.out = dims.out;
            pair.rank = rank;
            pair.a_fp16.resize(pair.rank * pair.in);
            pair.b_fp16.resize(pair.out * pair.rank);
            fill_pattern_fp16(pair.a_fp16, 0.005f, seed + int(lora_target_index(key)));
            fill_pattern_fp16(
                pair.b_fp16, 0.005f, seed + 100 + int(lora_target_index(key))
            );
            adp.lora_layers.push_back(std::move(pair));
        }
        return adp;
    };

    const auto cog = make_lora(AdapterDomain::cognitive, "cog-1", 8, 16.0f, 1);
    const auto chat = make_lora(AdapterDomain::chat, "chat-1", 4, 8.0f, 50);

    const auto slot_cog = compose_stacked_adapter(&cog, nullptr);
    const auto slot_chat = compose_stacked_adapter(nullptr, &chat);
    const auto slot_both = compose_stacked_adapter(&cog, &chat);
    assert(slot_both.max_lora_rank == 12);
    assert(slot_both.cognitive_adapter_id == "cog-1");
    assert(slot_both.domain_adapter_id == "chat-1");

    const std::size_t rows = 3;
    for (LoraTargetKey key :
         {LoraTargetKey{2, 0, LoraTargetKind::attn_q},
          LoraTargetKey{2, 0, LoraTargetKind::attn_o},
          LoraTargetKey{7, 1, LoraTargetKind::loop_ctrl_down},
          LoraTargetKey{7, 1, LoraTargetKind::loop_ctrl_gain},
          LoraTargetKey{7, 1, LoraTargetKind::loop_ctrl_forget}}) {
        const std::size_t tid = lora_target_index(key);
        const auto dims = lora_target_dims(key);
        std::vector<float> x(rows * dims.in);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = float(int(i % 17u) - 8) * 0.05f;

        std::vector<float> y_separate(rows * dims.out, 0.25f);
        apply_lora_fp16_f32(slot_cog.lora[tid], x, y_separate, rows, 1.0f);
        apply_lora_fp16_f32(slot_chat.lora[tid], x, y_separate, rows, 1.0f);

        std::vector<float> y_stacked(rows * dims.out, 0.25f);
        apply_lora_fp16_f32(slot_both.lora[tid], x, y_stacked, rows, 1.0f);

        assert(max_abs_diff(y_separate, y_stacked) < 2e-3f);

        // Zero-scale bypass must leave output bit-identical
        std::vector<float> y_bypass(rows * dims.out, 0.25f);
        apply_lora_fp16_f32(slot_both.lora[tid], x, y_bypass, rows, 0.0f);
        for (float v : y_bypass)
            assert(v == 0.25f);
    }
}

void test_residual_ffn_identity_and_math() {
    for (std::uint16_t d_ff : {std::uint16_t(128), std::uint16_t(256)}) {
        ResidualFfnLayer fl;
        fl.phys_layer = 3;
        fl.hidden_dim = d_ff;
        fl.w_gate_fp16.resize(std::size_t(d_ff) * InklingGeometry::n_embd);
        fl.w_up_fp16.resize(std::size_t(d_ff) * InklingGeometry::n_embd);
        fl.w_down_fp16.resize(
            InklingGeometry::n_embd * std::size_t(d_ff), std::uint16_t(0)
        );
        fill_pattern_fp16(fl.w_gate_fp16, 0.005f, 5);
        fill_pattern_fp16(fl.w_up_fp16, 0.005f, 9);

        const std::size_t rows = 2;
        std::vector<float> x(rows * InklingGeometry::n_embd);
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = float(int(i % 13u) - 6) * 0.04f;

        // Zero-init W_down must produce exact zero delta (exact identity at start)
        std::vector<float> y_zero(rows * InklingGeometry::n_embd, 1.5f);
        apply_residual_ffn_fp16_f32(fl, x, y_zero, rows, 1.0f);
        for (float v : y_zero)
            assert(v == 1.5f);

        // Non-zero W_down matches explicit SiLU(W_gate x) * (W_up x) -> W_down
        fill_pattern_fp16(fl.w_down_fp16, 0.005f, 17);
        std::vector<float> y_actual(rows * InklingGeometry::n_embd, 0.0f);
        apply_residual_ffn_fp16_f32(fl, x, y_actual, rows, 0.5f);

        std::vector<float> y_ref(rows * InklingGeometry::n_embd, 0.0f);
        for (std::size_t r = 0; r < rows; ++r) {
            std::vector<float> mid(d_ff, 0.0f);
            for (std::size_t h = 0; h < d_ff; ++h) {
                double g = 0.0;
                double u = 0.0;
                for (std::size_t i = 0; i < InklingGeometry::n_embd; ++i) {
                    const double xv = x[r * InklingGeometry::n_embd + i];
                    g +=
                        double(
                            fp16_to_f32(fl.w_gate_fp16[h * InklingGeometry::n_embd + i])
                        )
                        * xv;
                    u += double(
                             fp16_to_f32(fl.w_up_fp16[h * InklingGeometry::n_embd + i])
                         )
                         * xv;
                }
                const double silu = g / (1.0 + std::exp(-g));
                mid[h] = float(0.5 * silu * u);
            }
            for (std::size_t o = 0; o < InklingGeometry::n_embd; ++o) {
                double sum = 0.0;
                for (std::size_t h = 0; h < d_ff; ++h) {
                    sum += double(fp16_to_f32(fl.w_down_fp16[o * d_ff + h]))
                           * double(mid[h]);
                }
                y_ref[r * InklingGeometry::n_embd + o] = float(sum);
            }
        }
        assert(max_abs_diff(y_actual, y_ref) < 1e-4f);

        // ffn_scale = 0.0f bypass leaves output bit-identical
        std::vector<float> y_bypass(rows * InklingGeometry::n_embd, -2.0f);
        apply_residual_ffn_fp16_f32(fl, x, y_bypass, rows, 0.0f);
        for (float v : y_bypass)
            assert(v == -2.0f);
    }
}

void test_vram_accounting_and_slot_bank() {
    const std::size_t lora_48 = inkling_stacked_lora_vram_bytes(48);
    const std::size_t ffn_128 = inkling_residual_ffn_vram_bytes(128);
    const std::size_t ffn_256 = inkling_residual_ffn_vram_bytes(256);

    // ~91.4 MiB for stacked rank 48 (32 cog + 16 domain)
    assert(lora_48 > 88ULL * 1024 * 1024 && lora_48 < 96ULL * 1024 * 1024);
    // Exact 24 * 3 * 2304 * 128 * 2 = 42,467,328 bytes (~40.5 MiB)
    assert(ffn_128 == 24ULL * 3ULL * 2304ULL * 128ULL * 2ULL);
    assert(ffn_256 == 24ULL * 3ULL * 2304ULL * 256ULL * 2ULL);

    const std::size_t total_128 = inkling_adapter_vram_bytes(48, 128, 512);
    const std::size_t total_256 = inkling_adapter_vram_bytes(48, 256, 512);
    assert(total_128 > 130ULL * 1024 * 1024 && total_128 < 145ULL * 1024 * 1024);
    assert(total_256 > 170ULL * 1024 * 1024 && total_256 < 190ULL * 1024 * 1024);

    // Slot bank instant switching
    AdapterSlotBank bank;
    assert(bank.active_slot_index() == 0u);
    assert(bank.active_slot() == nullptr);

    StackedAdapterSlot chat_slot;
    chat_slot.domain_adapter_id = "chat-1";
    chat_slot.max_lora_rank = 16;
    bank.mount(1u, "chat", chat_slot);

    StackedAdapterSlot harness_slot;
    harness_slot.domain_adapter_id = "harness-1";
    harness_slot.max_lora_rank = 16;
    bank.mount(2u, "harness", harness_slot);

    StackedAdapterSlot cand_slot;
    cand_slot.domain_adapter_id = "cand-1";
    cand_slot.max_lora_rank = 32;
    bank.mount(3u, "candidate", cand_slot);

    assert(bank.select(1u, 1.0f, 1.0f));
    assert(bank.active_slot()->domain_adapter_id == "chat-1");
    assert(bank.select(2u, 1.0f, 0.5f));
    assert(bank.active_slot()->domain_adapter_id == "harness-1");
    assert(bank.select(3u, 1.0f, 1.0f));
    assert(bank.active_slot()->domain_adapter_id == "cand-1");
    bank.bypass();
    assert(bank.active_slot_index() == 0u);
    assert(bank.active_slot() == nullptr);

    bank.clear();
    assert(!bank.slot_state(1u).mounted);
    assert(!bank.slot_state(3u).mounted);
}

void test_routing_and_cache_fencing() {
    // 1. Persona chat on abliterated with cognitive + chat
    {
        AdapterRoutingInput in;
        in.active_model_id = "inkling-2-mini-abliterated-iq4-nl";
        in.active_variant = InklingVariant::abliterated;
        in.task_class = AdapterTaskClass::persona_chat;
        in.slot_mode = AdapterSlotMode::active;
        in.requested_domain = AdapterDomain::chat;
        in.cognitive_adapter_id = "cog-v2";
        in.cognitive_quant = "iq4-nl";
        in.domain_adapter_id = "chat-v5";
        in.domain_weight_variant = "abliterated";
        in.domain_quant = "iq4-nl";
        const auto decision = resolve_adapter_routing(in);
        assert(decision.allowed);
        assert(!decision.bypassed);
        assert(decision.use_cognitive);
        assert(decision.use_domain);
        assert(decision.lora_scale == 1.0f);
        assert(decision.ffn_scale == 1.0f);
        assert(decision.cache_tag == "abliterated|cog:cog-v2|dom:chat-v5");
    }

    // 2. Harness on base with cognitive + harness
    {
        AdapterRoutingInput in;
        in.active_model_id = "inkling-2-mini-iq4-nl";
        in.active_variant = InklingVariant::base;
        in.task_class = AdapterTaskClass::harness;
        in.slot_mode = AdapterSlotMode::active;
        in.requested_domain = AdapterDomain::harness;
        in.cognitive_adapter_id = "cog-v2";
        in.cognitive_quant = "iq4-nl";
        in.domain_adapter_id = "harness-v3";
        in.domain_weight_variant = "base";
        in.domain_quant = "iq4-nl";
        const auto decision = resolve_adapter_routing(in);
        assert(decision.allowed);
        assert(!decision.bypassed);
        assert(decision.use_cognitive);
        assert(decision.use_domain);
        assert(decision.cache_tag == "base|cog:cog-v2|dom:harness-v3");
    }

    // 3. Web search mode forces zero-scale bypass on base (ignores configured adapters)
    {
        AdapterRoutingInput in;
        in.active_model_id = "inkling-2-mini-iq4-nl";
        in.active_variant = InklingVariant::base;
        in.task_class = AdapterTaskClass::harness;
        in.slot_mode = AdapterSlotMode::active;
        in.web_search_mode = true;
        in.requested_domain = AdapterDomain::harness;
        in.cognitive_adapter_id = "cog-v2";
        in.domain_adapter_id = "harness-v3";
        const auto decision = resolve_adapter_routing(in);
        assert(decision.allowed);
        assert(decision.bypassed);
        assert(!decision.use_cognitive);
        assert(!decision.use_domain);
        assert(decision.lora_scale == 0.0f);
        assert(decision.ffn_scale == 0.0f);
        assert(decision.cache_tag == "base");
    }

    // 4. Web search on abliterated is strictly rejected
    {
        AdapterRoutingInput in;
        in.active_model_id = "inkling-2-mini-abliterated-iq4-nl";
        in.active_variant = InklingVariant::abliterated;
        in.task_class = AdapterTaskClass::web_search;
        const auto decision = resolve_adapter_routing(in);
        assert(!decision.allowed);
        assert(!decision.error.empty());
    }

    // 5. Harness adapter on abliterated is strictly rejected
    {
        AdapterRoutingInput in;
        in.active_model_id = "inkling-2-mini-abliterated-iq4-nl";
        in.active_variant = InklingVariant::abliterated;
        in.task_class = AdapterTaskClass::harness;
        in.requested_domain = AdapterDomain::harness;
        in.domain_adapter_id = "harness-v1";
        in.domain_weight_variant = "base";
        const auto decision = resolve_adapter_routing(in);
        assert(!decision.allowed);
        assert(!decision.error.empty());
    }

    // 6. Chat adapter on harness task_class is strictly rejected
    {
        AdapterRoutingInput in;
        in.active_model_id = "inkling-2-mini-iq4-nl";
        in.active_variant = InklingVariant::base;
        in.task_class = AdapterTaskClass::harness;
        in.requested_domain = AdapterDomain::chat;
        in.domain_adapter_id = "chat-v1";
        in.domain_weight_variant = "base";
        const auto decision = resolve_adapter_routing(in);
        assert(!decision.allowed);
        assert(!decision.error.empty());
    }

    // 7. Judge candidate slot vs trusted off/old slot
    {
        AdapterRoutingInput cand_in;
        cand_in.active_model_id = "inkling-2-mini-iq4-nl";
        cand_in.active_variant = InklingVariant::base;
        cand_in.task_class = AdapterTaskClass::judge_eval;
        cand_in.slot_mode = AdapterSlotMode::candidate;
        cand_in.cognitive_adapter_id = "cog-cand";
        cand_in.cognitive_quant = "iq4-nl";
        const auto cand = resolve_adapter_routing(cand_in);
        assert(cand.allowed);
        assert(!cand.bypassed);
        assert(cand.use_cognitive);
        assert(cand.lora_scale == 1.0f);

        AdapterRoutingInput old_in = cand_in;
        old_in.slot_mode = AdapterSlotMode::off;
        const auto old_d = resolve_adapter_routing(old_in);
        assert(old_d.allowed);
        assert(old_d.bypassed);
        assert(old_d.lora_scale == 0.0f);
        assert(old_d.ffn_scale == 0.0f);
        assert(old_d.cache_tag == "base");
    }

    // 8. Prefix & CheckpointPool cache fencing across adapter tags
    const std::string tag_off = format_adapter_cache_tag("base");
    const std::string tag_chat =
        format_adapter_cache_tag("abliterated", "cog-1", "chat-1");
    const std::string tag_harness =
        format_adapter_cache_tag("base", "cog-1", "harness-1");
    const std::string tag_cand = format_adapter_cache_tag("base", "cog-2", "harness-1");
    assert(tag_off == "base");
    assert(hash_adapter_cache_tag(tag_off) != hash_adapter_cache_tag(tag_harness));
    assert(hash_adapter_cache_tag(tag_harness) != hash_adapter_cache_tag(tag_cand));
    assert(hash_adapter_cache_tag(tag_chat) != hash_adapter_cache_tag(tag_harness));

    text::Prefix prefix(64);
    const std::vector<unsigned> prompt = {10u, 20u, 30u, 40u, 50u};
    const std::vector<unsigned> prompt_next = {10u, 20u, 30u, 40u, 50u, 60u};
    assert(prefix.begin(prompt, "conv-1", true, tag_harness) == 0u);
    prefix.commit(prompt);
    prefix.complete();
    assert(prefix.begin(prompt_next, "conv-1", true, tag_harness) == 5u);
    prefix.commit(std::span<const unsigned>(prompt_next).subspan(5));
    prefix.complete();
    assert(prefix.begin(prompt_next, "conv-1", true, tag_off) == 0u);
    assert(prefix.begin(prompt_next, "conv-1", true, tag_cand) == 0u);
    assert(prefix.begin(prompt_next, "conv-1", true, tag_chat) == 0u);

    text::CheckpointPool pool(1024u * 1024u);
    text::ModelState dummy_state;
    assert(pool.save("", true, prompt, {}, dummy_state, tag_harness));
    assert(pool.find_best(prompt_next, "conv-2", {}, tag_harness) != nullptr);
    assert(pool.find_best(prompt_next, "conv-2", {}, tag_off) == nullptr);
    assert(pool.find_best(prompt_next, "conv-2", {}, tag_cand) == nullptr);
    assert(pool.find_best(prompt_next, "conv-2", {}, tag_chat) == nullptr);
}

}  // namespace

int main() {
    test_target_geometry_and_fp16();
    test_binary_serialization_and_validation();
    test_stacked_lora_math_and_bypass();
    test_residual_ffn_identity_and_math();
    test_vram_accounting_and_slot_bank();
    test_routing_and_cache_fencing();
    return 0;
}
