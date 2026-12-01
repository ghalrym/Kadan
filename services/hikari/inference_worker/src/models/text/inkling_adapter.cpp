#include "kadan/inkling_adapter.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace kadan {
namespace {

template <class T> void append_le(std::vector<std::byte>& out, T value) {
    using U = std::make_unsigned_t<T>;
    U u = static_cast<U>(value);
    for (std::size_t i = 0; i < sizeof(U); ++i) {
        out.push_back(static_cast<std::byte>((u >> (i * 8)) & 0xffu));
    }
}

void append_f32_le(std::vector<std::byte>& out, float value) {
    append_le<std::uint32_t>(out, std::bit_cast<std::uint32_t>(value));
}

void append_string(std::vector<std::byte>& out, std::string_view s) {
    if (s.size() > 65535u)
        throw std::invalid_argument("inkling_adapter_string_too_long");
    append_le<std::uint16_t>(out, static_cast<std::uint16_t>(s.size()));
    for (char ch : s)
        out.push_back(static_cast<std::byte>(static_cast<unsigned char>(ch)));
}

class ByteReader {
public:
    explicit ByteReader(std::span<const std::byte> data) : data_(data) {
    }

    template <class T> T read_le() {
        using U = std::make_unsigned_t<T>;
        if (pos_ + sizeof(U) > data_.size())
            throw std::runtime_error("inkling_adapter_truncated");
        U u = 0;
        for (std::size_t i = 0; i < sizeof(U); ++i) {
            u |= static_cast<U>(std::to_integer<std::uint8_t>(data_[pos_ + i]))
                 << (i * 8);
        }
        pos_ += sizeof(U);
        return static_cast<T>(u);
    }

    float read_f32() {
        return std::bit_cast<float>(read_le<std::uint32_t>());
    }

    std::string read_string() {
        const auto len = read_le<std::uint16_t>();
        if (pos_ + len > data_.size())
            throw std::runtime_error("inkling_adapter_truncated");
        std::string out(len, '\0');
        for (std::size_t i = 0; i < len; ++i)
            out[i] = static_cast<char>(std::to_integer<unsigned char>(data_[pos_ + i]));
        pos_ += len;
        return out;
    }

    std::vector<std::uint16_t> read_fp16_vec(std::size_t count) {
        if (count > (data_.size() - pos_) / sizeof(std::uint16_t))
            throw std::runtime_error("inkling_adapter_truncated");
        std::vector<std::uint16_t> out(count);
        for (std::size_t i = 0; i < count; ++i)
            out[i] = read_le<std::uint16_t>();
        return out;
    }

    std::size_t remaining() const {
        return data_.size() - pos_;
    }

    void skip(std::size_t n) {
        if (n > remaining())
            throw std::runtime_error("inkling_adapter_truncated");
        pos_ += n;
    }

private:
    std::span<const std::byte> data_;
    std::size_t pos_ = 0;
};

void check_fp16_finite(std::span<const std::uint16_t> values, const char* err) {
    for (std::uint16_t bits : values) {
        if ((bits & 0x7c00u) == 0x7c00u)
            throw std::invalid_argument(err);
    }
}

float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

}  // namespace

std::optional<AdapterKind> parse_adapter_kind(std::string_view value) {
    if (value == "lora")
        return AdapterKind::lora;
    if (value == "residual_ffn")
        return AdapterKind::residual_ffn;
    if (value == "bundle")
        return AdapterKind::bundle;
    return std::nullopt;
}

std::string_view adapter_kind_name(AdapterKind kind) {
    switch (kind) {
    case AdapterKind::lora:
        return "lora";
    case AdapterKind::residual_ffn:
        return "residual_ffn";
    case AdapterKind::bundle:
        return "bundle";
    }
    return "lora";
}

std::optional<AdapterDomain> parse_adapter_domain(std::string_view value) {
    if (value == "cognitive")
        return AdapterDomain::cognitive;
    if (value == "chat")
        return AdapterDomain::chat;
    if (value == "harness")
        return AdapterDomain::harness;
    return std::nullopt;
}

std::string_view adapter_domain_name(AdapterDomain domain) {
    switch (domain) {
    case AdapterDomain::cognitive:
        return "cognitive";
    case AdapterDomain::chat:
        return "chat";
    case AdapterDomain::harness:
        return "harness";
    }
    return "cognitive";
}

std::optional<AdapterSlotMode> parse_adapter_slot_mode(std::string_view value) {
    if (value == "off")
        return AdapterSlotMode::off;
    if (value == "active")
        return AdapterSlotMode::active;
    if (value == "candidate")
        return AdapterSlotMode::candidate;
    return std::nullopt;
}

std::string_view adapter_slot_mode_name(AdapterSlotMode mode) {
    switch (mode) {
    case AdapterSlotMode::off:
        return "off";
    case AdapterSlotMode::active:
        return "active";
    case AdapterSlotMode::candidate:
        return "candidate";
    }
    return "off";
}

std::optional<AdapterTaskClass> parse_adapter_task_class(std::string_view value) {
    if (value == "persona_chat")
        return AdapterTaskClass::persona_chat;
    if (value == "harness")
        return AdapterTaskClass::harness;
    if (value == "web_search")
        return AdapterTaskClass::web_search;
    if (value == "judge_eval")
        return AdapterTaskClass::judge_eval;
    return std::nullopt;
}

std::string_view adapter_task_class_name(AdapterTaskClass task_class) {
    switch (task_class) {
    case AdapterTaskClass::persona_chat:
        return "persona_chat";
    case AdapterTaskClass::harness:
        return "harness";
    case AdapterTaskClass::web_search:
        return "web_search";
    case AdapterTaskClass::judge_eval:
        return "judge_eval";
    }
    return "persona_chat";
}

std::uint16_t f32_to_fp16(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xffu) - 127;
    const std::uint32_t mant = bits & 0x7fffffu;

    if (exp == 128) {
        if (mant != 0)
            return static_cast<std::uint16_t>(sign | 0x7e00u | (mant >> 13));
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    if (exp > 15)
        return static_cast<std::uint16_t>(sign | 0x7bffu);
    if (exp >= -14) {
        const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15);
        const std::uint32_t round_bit = 0x1000u;
        const std::uint32_t sticky = mant & 0x1fffu;
        std::uint32_t h_mant = mant >> 13;
        if (sticky > round_bit || (sticky == round_bit && (h_mant & 1u) != 0u)) {
            ++h_mant;
            if (h_mant == 0x400u) {
                h_mant = 0;
                if (h_exp + 1 >= 31u)
                    return static_cast<std::uint16_t>(sign | 0x7bffu);
                return static_cast<std::uint16_t>(sign | ((h_exp + 1u) << 10));
            }
        }
        return static_cast<std::uint16_t>(sign | (h_exp << 10) | h_mant);
    }
    if (exp < -24)
        return static_cast<std::uint16_t>(sign);
    const std::uint32_t full_mant = mant | 0x800000u;
    const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
    const std::uint32_t half = 1u << (shift - 1u);
    const std::uint32_t mask = (1u << shift) - 1u;
    std::uint32_t h_mant = full_mant >> shift;
    const std::uint32_t rem = full_mant & mask;
    if (rem > half || (rem == half && (h_mant & 1u) != 0u))
        ++h_mant;
    return static_cast<std::uint16_t>(sign | h_mant);
}

float fp16_to_f32(std::uint16_t bits) {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const std::uint32_t exp = (bits >> 10) & 0x1fu;
    const std::uint32_t mant = bits & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u)
            return std::bit_cast<float>(sign);
        float sub = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -sub : sub;
    }
    if (exp == 31u) {
        const std::uint32_t f_bits =
            sign | 0x7f800000u | (mant ? (mant << 13) | 0x400000u : 0u);
        return std::bit_cast<float>(f_bits);
    }
    const std::uint32_t f_exp = (exp + 112u) << 23;
    const std::uint32_t f_mant = mant << 13;
    return std::bit_cast<float>(sign | f_exp | f_mant);
}

InklingAdapter make_zero_inkling_adapter(const AdapterMetadata& meta) {
    InklingAdapter adapter;
    adapter.meta = meta;
    adapter.meta.format_version = kInklingAdapterFormatVersion;

    const bool has_lora = (meta.adapter_kind == AdapterKind::lora
                           || meta.adapter_kind == AdapterKind::bundle)
                          && meta.rank > 0;
    const bool has_ffn = (meta.adapter_kind == AdapterKind::residual_ffn
                          || meta.adapter_kind == AdapterKind::bundle)
                         && meta.hidden_dim > 0;

    if (has_lora) {
        adapter.lora_layers.reserve(kTotalLoraTargets);
        for (std::size_t idx = 0; idx < kTotalLoraTargets; ++idx) {
            const auto key = lora_target_from_index(idx);
            const auto dims = lora_target_dims(key);
            LoraMatrixPair pair;
            pair.key = key;
            pair.in = dims.in;
            pair.out = dims.out;
            pair.rank = meta.rank;
            pair.a_fp16.assign(pair.rank * pair.in, 0u);
            pair.b_fp16.assign(pair.out * pair.rank, 0u);
            adapter.lora_layers.push_back(std::move(pair));
        }
    }
    if (has_ffn) {
        adapter.residual_ffn_layers.reserve(InklingGeometry::n_phys);
        for (std::size_t ip = 0; ip < InklingGeometry::n_phys; ++ip) {
            ResidualFfnLayer layer;
            layer.phys_layer = static_cast<std::uint8_t>(ip);
            layer.hidden_dim = meta.hidden_dim;
            layer.w_gate_fp16.assign(meta.hidden_dim * InklingGeometry::n_embd, 0u);
            layer.w_up_fp16.assign(meta.hidden_dim * InklingGeometry::n_embd, 0u);
            layer.w_down_fp16.assign(InklingGeometry::n_embd * meta.hidden_dim, 0u);
            adapter.residual_ffn_layers.push_back(std::move(layer));
        }
    }
    return adapter;
}

void validate_inkling_adapter(const InklingAdapter& adapter) {
    const auto& m = adapter.meta;
    if (m.format_version != kInklingAdapterFormatVersion)
        throw std::invalid_argument("inkling_adapter_unsupported_version");
    if (!std::isfinite(m.alpha) || m.alpha < 0.0f)
        throw std::invalid_argument("inkling_adapter_invalid_alpha");
    if (!std::isfinite(m.ffn_scale) || m.ffn_scale < 0.0f)
        throw std::invalid_argument("inkling_adapter_invalid_ffn_scale");
    if (m.rank > kMaxStackedLoraRank)
        throw std::invalid_argument("inkling_adapter_rank_exceeded");
    if (m.hidden_dim > kMaxResidualFfnDim)
        throw std::invalid_argument("inkling_adapter_ffn_dim_exceeded");
    if (!m.weight_variant.empty() && !parse_inkling_variant(m.weight_variant))
        throw std::invalid_argument("inkling_adapter_invalid_variant");
    if (!m.quant.empty() && m.quant != "iq4-nl" && m.quant != "q8-0")
        throw std::invalid_argument("inkling_adapter_invalid_quant");
    if (m.domain == AdapterDomain::cognitive && !adapter.residual_ffn_layers.empty())
        throw std::invalid_argument("inkling_adapter_cognitive_no_residual_ffn");
    if (m.domain == AdapterDomain::cognitive && !m.weight_variant.empty()
        && m.weight_variant != "base")
        throw std::invalid_argument("inkling_adapter_cognitive_requires_base");
    if (m.domain == AdapterDomain::harness && !m.weight_variant.empty()
        && m.weight_variant != "base")
        throw std::invalid_argument("inkling_adapter_harness_requires_base");

    std::array<bool, kTotalLoraTargets> seen_lora{};
    for (const auto& pair : adapter.lora_layers) {
        if (m.adapter_kind == AdapterKind::residual_ffn)
            throw std::invalid_argument("inkling_adapter_unexpected_lora");
        if (!is_valid_lora_target(pair.key))
            throw std::invalid_argument("inkling_adapter_invalid_lora_target");
        const std::size_t idx = lora_target_index(pair.key);
        if (seen_lora[idx])
            throw std::invalid_argument("inkling_adapter_duplicate_lora_target");
        seen_lora[idx] = true;
        const auto dims = lora_target_dims(pair.key);
        if (pair.in != dims.in || pair.out != dims.out)
            throw std::invalid_argument("inkling_adapter_lora_shape_mismatch");
        if (pair.rank == 0 || pair.rank > kMaxStackedLoraRank
            || (m.rank > 0 && pair.rank != m.rank))
            throw std::invalid_argument("inkling_adapter_lora_rank_mismatch");
        if (pair.a_fp16.size() != pair.rank * pair.in
            || pair.b_fp16.size() != pair.out * pair.rank)
            throw std::invalid_argument("inkling_adapter_lora_buffer_mismatch");
        check_fp16_finite(pair.a_fp16, "inkling_adapter_nonfinite_lora_a");
        check_fp16_finite(pair.b_fp16, "inkling_adapter_nonfinite_lora_b");
    }

    std::array<bool, InklingGeometry::n_phys> seen_ffn{};
    for (const auto& layer : adapter.residual_ffn_layers) {
        if (m.adapter_kind == AdapterKind::lora)
            throw std::invalid_argument("inkling_adapter_unexpected_ffn");
        if (layer.phys_layer >= InklingGeometry::n_phys)
            throw std::invalid_argument("inkling_adapter_invalid_ffn_layer");
        if (seen_ffn[layer.phys_layer])
            throw std::invalid_argument("inkling_adapter_duplicate_ffn_layer");
        seen_ffn[layer.phys_layer] = true;
        if (layer.hidden_dim == 0 || layer.hidden_dim > kMaxResidualFfnDim
            || (m.hidden_dim > 0 && layer.hidden_dim != m.hidden_dim))
            throw std::invalid_argument("inkling_adapter_ffn_dim_mismatch");
        const std::size_t expected = layer.hidden_dim * InklingGeometry::n_embd;
        if (layer.w_gate_fp16.size() != expected || layer.w_up_fp16.size() != expected
            || layer.w_down_fp16.size() != expected)
            throw std::invalid_argument("inkling_adapter_ffn_buffer_mismatch");
        check_fp16_finite(layer.w_gate_fp16, "inkling_adapter_nonfinite_ffn_gate");
        check_fp16_finite(layer.w_up_fp16, "inkling_adapter_nonfinite_ffn_up");
        check_fp16_finite(layer.w_down_fp16, "inkling_adapter_nonfinite_ffn_down");
    }
}

std::vector<std::byte> serialize_inkling_adapter(const InklingAdapter& adapter) {
    validate_inkling_adapter(adapter);
    std::vector<std::byte> out;
    out.reserve(4096);
    for (char ch : kInklingAdapterMagic)
        out.push_back(static_cast<std::byte>(ch));
    append_le<std::uint32_t>(out, adapter.meta.format_version);
    append_le<std::uint8_t>(out, static_cast<std::uint8_t>(adapter.meta.adapter_kind));
    append_le<std::uint8_t>(out, static_cast<std::uint8_t>(adapter.meta.domain));
    append_le<std::uint16_t>(out, adapter.meta.rank);
    append_f32_le(out, adapter.meta.alpha);
    append_le<std::uint16_t>(out, adapter.meta.hidden_dim);
    append_le<std::uint16_t>(out, 0u);  // reserved alignment padding
    append_f32_le(out, adapter.meta.ffn_scale);
    append_le<std::uint32_t>(out, adapter.meta.flags);
    append_le<std::uint32_t>(out, 0u);  // reserved for v3+ extensions
    append_string(out, adapter.meta.adapter_id);
    append_string(out, adapter.meta.base_model_id);
    append_string(out, adapter.meta.weight_variant);
    append_string(out, adapter.meta.quant);

    append_le<std::uint32_t>(
        out, static_cast<std::uint32_t>(adapter.lora_layers.size())
    );
    for (const auto& pair : adapter.lora_layers) {
        append_le<std::uint8_t>(out, pair.key.phys_layer);
        append_le<std::uint8_t>(out, pair.key.ctrl_index);
        append_le<std::uint8_t>(out, static_cast<std::uint8_t>(pair.key.kind));
        append_le<std::uint8_t>(out, 0u);
        append_le<std::uint32_t>(out, static_cast<std::uint32_t>(pair.in));
        append_le<std::uint32_t>(out, static_cast<std::uint32_t>(pair.out));
        append_le<std::uint16_t>(out, static_cast<std::uint16_t>(pair.rank));
        append_le<std::uint16_t>(out, 0u);
        for (std::uint16_t h : pair.a_fp16)
            append_le<std::uint16_t>(out, h);
        for (std::uint16_t h : pair.b_fp16)
            append_le<std::uint16_t>(out, h);
    }

    append_le<std::uint32_t>(
        out, static_cast<std::uint32_t>(adapter.residual_ffn_layers.size())
    );
    for (const auto& layer : adapter.residual_ffn_layers) {
        append_le<std::uint8_t>(out, layer.phys_layer);
        append_le<std::uint8_t>(out, 0u);
        append_le<std::uint16_t>(out, static_cast<std::uint16_t>(layer.hidden_dim));
        for (std::uint16_t h : layer.w_gate_fp16)
            append_le<std::uint16_t>(out, h);
        for (std::uint16_t h : layer.w_up_fp16)
            append_le<std::uint16_t>(out, h);
        for (std::uint16_t h : layer.w_down_fp16)
            append_le<std::uint16_t>(out, h);
    }
    return out;
}

InklingAdapter parse_inkling_adapter(std::span<const std::byte> bytes) {
    if (bytes.size() < kInklingAdapterMagic.size()
        || bytes.size() > kMaxAdapterFileBytes)
        throw std::runtime_error("inkling_adapter_invalid_size");
    for (std::size_t i = 0; i < kInklingAdapterMagic.size(); ++i) {
        if (bytes[i] != static_cast<std::byte>(kInklingAdapterMagic[i]))
            throw std::runtime_error("inkling_adapter_bad_magic");
    }
    ByteReader r(bytes.subspan(kInklingAdapterMagic.size()));
    InklingAdapter adapter;
    adapter.meta.format_version = r.read_le<std::uint32_t>();
    if (adapter.meta.format_version != kInklingAdapterFormatVersion)
        throw std::runtime_error("inkling_adapter_unsupported_version");
    const auto kind_raw = r.read_le<std::uint8_t>();
    const auto domain_raw = r.read_le<std::uint8_t>();
    if (kind_raw > static_cast<std::uint8_t>(AdapterKind::bundle))
        throw std::runtime_error("inkling_adapter_invalid_kind");
    if (domain_raw > static_cast<std::uint8_t>(AdapterDomain::harness))
        throw std::runtime_error("inkling_adapter_invalid_domain");
    adapter.meta.adapter_kind = static_cast<AdapterKind>(kind_raw);
    adapter.meta.domain = static_cast<AdapterDomain>(domain_raw);
    adapter.meta.rank = r.read_le<std::uint16_t>();
    adapter.meta.alpha = r.read_f32();
    adapter.meta.hidden_dim = r.read_le<std::uint16_t>();
    (void)r.read_le<std::uint16_t>();  // reserved padding
    adapter.meta.ffn_scale = r.read_f32();
    adapter.meta.flags = r.read_le<std::uint32_t>();
    (void)r.read_le<std::uint32_t>();  // reserved extension slot
    adapter.meta.adapter_id = r.read_string();
    adapter.meta.base_model_id = r.read_string();
    adapter.meta.weight_variant = r.read_string();
    adapter.meta.quant = r.read_string();

    const auto lora_count = r.read_le<std::uint32_t>();
    if (lora_count > kTotalLoraTargets)
        throw std::runtime_error("inkling_adapter_too_many_lora_layers");
    adapter.lora_layers.reserve(lora_count);
    for (std::uint32_t i = 0; i < lora_count; ++i) {
        LoraMatrixPair pair;
        pair.key.phys_layer = r.read_le<std::uint8_t>();
        pair.key.ctrl_index = r.read_le<std::uint8_t>();
        const auto target_raw = r.read_le<std::uint8_t>();
        (void)r.read_le<std::uint8_t>();
        if (target_raw > static_cast<std::uint8_t>(LoraTargetKind::loop_ctrl_forget))
            throw std::runtime_error("inkling_adapter_invalid_lora_target");
        pair.key.kind = static_cast<LoraTargetKind>(target_raw);
        pair.in = r.read_le<std::uint32_t>();
        pair.out = r.read_le<std::uint32_t>();
        pair.rank = r.read_le<std::uint16_t>();
        (void)r.read_le<std::uint16_t>();
        if (pair.rank > kMaxStackedLoraRank || pair.in > 2 * InklingGeometry::n_embd
            || pair.out > InklingGeometry::n_embd_q)
            throw std::runtime_error("inkling_adapter_lora_shape_mismatch");
        pair.a_fp16 = r.read_fp16_vec(pair.rank * pair.in);
        pair.b_fp16 = r.read_fp16_vec(pair.out * pair.rank);
        adapter.lora_layers.push_back(std::move(pair));
    }

    const auto ffn_count = r.read_le<std::uint32_t>();
    if (ffn_count > InklingGeometry::n_phys)
        throw std::runtime_error("inkling_adapter_too_many_ffn_layers");
    adapter.residual_ffn_layers.reserve(ffn_count);
    for (std::uint32_t i = 0; i < ffn_count; ++i) {
        ResidualFfnLayer layer;
        layer.phys_layer = r.read_le<std::uint8_t>();
        (void)r.read_le<std::uint8_t>();
        layer.hidden_dim = r.read_le<std::uint16_t>();
        if (layer.hidden_dim > kMaxResidualFfnDim)
            throw std::runtime_error("inkling_adapter_ffn_dim_exceeded");
        const std::size_t elems = layer.hidden_dim * InklingGeometry::n_embd;
        layer.w_gate_fp16 = r.read_fp16_vec(elems);
        layer.w_up_fp16 = r.read_fp16_vec(elems);
        layer.w_down_fp16 = r.read_fp16_vec(elems);
        adapter.residual_ffn_layers.push_back(std::move(layer));
    }
    if (r.remaining() != 0)
        throw std::runtime_error("inkling_adapter_trailing_bytes");
    validate_inkling_adapter(adapter);
    return adapter;
}

void save_inkling_adapter_file(
    const std::filesystem::path& path, const InklingAdapter& adapter
) {
    const auto bytes = serialize_inkling_adapter(adapter);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file)
        throw std::runtime_error("inkling_adapter_write_open_failed");
    file.write(
        reinterpret_cast<const char*>(bytes.data()),
        static_cast<std::streamsize>(bytes.size())
    );
    if (!file.good())
        throw std::runtime_error("inkling_adapter_write_failed");
}

InklingAdapter load_inkling_adapter_file(const std::filesystem::path& path) {
    std::error_code ec;
    const auto file_size = std::filesystem::file_size(path, ec);
    if (ec || file_size == 0 || file_size > kMaxAdapterFileBytes)
        throw std::runtime_error("inkling_adapter_read_invalid_size");
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("inkling_adapter_read_open_failed");
    std::vector<std::byte> buf(static_cast<std::size_t>(file_size));
    file.read(
        reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size())
    );
    if (!file.good())
        throw std::runtime_error("inkling_adapter_read_failed");
    return parse_inkling_adapter(buf);
}

StackedAdapterSlot
compose_stacked_adapter(const InklingAdapter* cognitive, const InklingAdapter* domain) {
    StackedAdapterSlot slot;
    if (cognitive) {
        validate_inkling_adapter(*cognitive);
        if (cognitive->meta.domain != AdapterDomain::cognitive)
            throw std::invalid_argument("inkling_adapter_expected_cognitive");
        slot.cognitive_adapter_id = cognitive->meta.adapter_id;
    }
    if (domain) {
        validate_inkling_adapter(*domain);
        if (domain->meta.domain == AdapterDomain::cognitive)
            throw std::invalid_argument("inkling_adapter_expected_personal_domain");
        slot.domain_adapter_id = domain->meta.adapter_id;
        slot.active_domain = domain->meta.domain;
    }

    std::array<const LoraMatrixPair*, kTotalLoraTargets> cog_map{};
    std::array<const LoraMatrixPair*, kTotalLoraTargets> dom_map{};
    if (cognitive) {
        for (const auto& pair : cognitive->lora_layers)
            cog_map[lora_target_index(pair.key)] = &pair;
    }
    if (domain) {
        for (const auto& pair : domain->lora_layers)
            dom_map[lora_target_index(pair.key)] = &pair;
    }

    const float cog_scale =
        (cognitive && cognitive->meta.rank > 0)
            ? (cognitive->meta.alpha / static_cast<float>(cognitive->meta.rank))
            : 0.0f;
    const float dom_scale =
        (domain && domain->meta.rank > 0)
            ? (domain->meta.alpha / static_cast<float>(domain->meta.rank))
            : 0.0f;

    std::size_t max_rank = 0;
    for (std::size_t idx = 0; idx < kTotalLoraTargets; ++idx) {
        const auto* cp = cog_map[idx];
        const auto* dp = dom_map[idx];
        if (!cp && !dp)
            continue;
        const auto key = lora_target_from_index(idx);
        const auto dims = lora_target_dims(key);
        const std::size_t r_cog = cp ? cp->rank : 0;
        const std::size_t r_dom = dp ? dp->rank : 0;
        const std::size_t r_tot = r_cog + r_dom;
        if (r_tot > kMaxStackedLoraRank)
            throw std::invalid_argument("inkling_adapter_stacked_rank_exceeded");

        StackedLoraEntry entry;
        entry.in = dims.in;
        entry.out = dims.out;
        entry.rank = r_tot;
        // Concatenate A along rows: [A_cog; A_dom] -> [r_tot, in].
        entry.a_fp16.resize(r_tot * dims.in, 0u);
        if (cp) {
            std::copy(cp->a_fp16.begin(), cp->a_fp16.end(), entry.a_fp16.begin());
        }
        if (dp) {
            std::copy(
                dp->a_fp16.begin(),
                dp->a_fp16.end(),
                entry.a_fp16.begin() + static_cast<std::ptrdiff_t>(r_cog * dims.in)
            );
        }
        // Concatenate B along columns with each tier's (alpha / r) folded in:
        //   B_eff[o, 0..r_cog)     = (alpha_cog / r_cog) * B_cog[o, :]
        //   B_eff[o, r_cog..r_tot) = (alpha_dom / r_dom) * B_dom[o, :]
        entry.b_fp16.resize(dims.out * r_tot, 0u);
        for (std::size_t o = 0; o < dims.out; ++o) {
            auto* row_dst = entry.b_fp16.data() + o * r_tot;
            if (cp) {
                const auto* row_src = cp->b_fp16.data() + o * r_cog;
                for (std::size_t r = 0; r < r_cog; ++r) {
                    row_dst[r] = f32_to_fp16(fp16_to_f32(row_src[r]) * cog_scale);
                }
            }
            if (dp) {
                const auto* row_src = dp->b_fp16.data() + o * r_dom;
                for (std::size_t r = 0; r < r_dom; ++r) {
                    row_dst[r_cog + r] =
                        f32_to_fp16(fp16_to_f32(row_src[r]) * dom_scale);
                }
            }
        }
        max_rank = std::max(max_rank, r_tot);
        slot.lora[idx] = std::move(entry);
    }

    slot.max_lora_rank = static_cast<std::uint16_t>(max_rank);
    slot.default_lora_scale = max_rank > 0 ? 1.0f : 0.0f;

    if (domain && !domain->residual_ffn_layers.empty()) {
        std::size_t ffn_dim = 0;
        for (const auto& layer : domain->residual_ffn_layers) {
            ffn_dim = std::max(ffn_dim, layer.hidden_dim);
            slot.residual_ffn[layer.phys_layer] = layer;
        }
        slot.ffn_hidden_dim = static_cast<std::uint16_t>(ffn_dim);
        slot.default_ffn_scale = ffn_dim > 0 ? domain->meta.ffn_scale : 0.0f;
    }
    return slot;
}

void apply_lora_fp16_f32(
    const StackedLoraEntry& entry,
    std::span<const float> x,
    std::span<float> dst,
    std::size_t rows,
    float scale
) {
    if (scale == 0.0f || entry.rank == 0 || rows == 0)
        return;
    if (x.size() < rows * entry.in || dst.size() < rows * entry.out)
        throw std::invalid_argument("inkling_adapter_lora_span_mismatch");
    std::vector<float> mid(entry.rank, 0.0f);
    for (std::size_t row = 0; row < rows; ++row) {
        const float* xr = x.data() + row * entry.in;
        float* yr = dst.data() + row * entry.out;
        for (std::size_t r = 0; r < entry.rank; ++r) {
            const auto* a_row = entry.a_fp16.data() + r * entry.in;
            float acc = 0.0f;
            for (std::size_t i = 0; i < entry.in; ++i)
                acc += fp16_to_f32(a_row[i]) * xr[i];
            mid[r] = acc;
        }
        for (std::size_t o = 0; o < entry.out; ++o) {
            const auto* b_row = entry.b_fp16.data() + o * entry.rank;
            float acc = 0.0f;
            for (std::size_t r = 0; r < entry.rank; ++r)
                acc += fp16_to_f32(b_row[r]) * mid[r];
            yr[o] += scale * acc;
        }
    }
}

void apply_residual_ffn_fp16_f32(
    const ResidualFfnLayer& layer,
    std::span<const float> x,
    std::span<float> dst,
    std::size_t rows,
    float scale
) {
    if (scale == 0.0f || layer.hidden_dim == 0 || rows == 0)
        return;
    constexpr std::size_t embd = InklingGeometry::n_embd;
    if (x.size() < rows * embd || dst.size() < rows * embd)
        throw std::invalid_argument("inkling_adapter_ffn_span_mismatch");
    std::vector<float> hidden(layer.hidden_dim, 0.0f);
    for (std::size_t row = 0; row < rows; ++row) {
        const float* xr = x.data() + row * embd;
        float* yr = dst.data() + row * embd;
        for (std::size_t h = 0; h < layer.hidden_dim; ++h) {
            const auto* g_row = layer.w_gate_fp16.data() + h * embd;
            const auto* u_row = layer.w_up_fp16.data() + h * embd;
            float g = 0.0f;
            float u = 0.0f;
            for (std::size_t i = 0; i < embd; ++i) {
                const float xv = xr[i];
                g += fp16_to_f32(g_row[i]) * xv;
                u += fp16_to_f32(u_row[i]) * xv;
            }
            hidden[h] = silu_f32(g) * u;
        }
        for (std::size_t d = 0; d < embd; ++d) {
            const auto* d_row = layer.w_down_fp16.data() + d * layer.hidden_dim;
            float acc = 0.0f;
            for (std::size_t h = 0; h < layer.hidden_dim; ++h)
                acc += fp16_to_f32(d_row[h]) * hidden[h];
            yr[d] += scale * acc;
        }
    }
}

std::size_t inkling_stacked_lora_vram_bytes(std::size_t stacked_rank) {
    if (stacked_rank == 0)
        return 0;
    std::size_t params = 0;
    for (std::size_t idx = 0; idx < kTotalLoraTargets; ++idx) {
        const auto dims = lora_target_dims(lora_target_from_index(idx));
        params += stacked_rank * (dims.in + dims.out);
    }
    return params * sizeof(std::uint16_t);
}

std::size_t inkling_residual_ffn_vram_bytes(std::size_t hidden_dim) {
    if (hidden_dim == 0)
        return 0;
    return InklingGeometry::n_phys * 3u * hidden_dim * InklingGeometry::n_embd
           * sizeof(std::uint16_t);
}

std::size_t inkling_adapter_scratch_bytes(
    std::size_t max_rows, std::size_t stacked_rank, std::size_t hidden_dim
) {
    if (stacked_rank == 0 && hidden_dim == 0)
        return 0;
    constexpr std::size_t align = 256;
    auto up = [](std::size_t n) {
        return (n + align - 1) / align * align;
    };
    const std::size_t rows = std::max<std::size_t>(max_rows, 1);
    const std::size_t lora_mid = up(rows * stacked_rank * sizeof(float));
    const std::size_t ffn_mid = up(rows * hidden_dim * sizeof(float));
    // Extra output buffers for fused wo_postconv, moe_down_reduce, and ctrl up deltas.
    const std::size_t decode_deltas = up(6u * InklingGeometry::n_embd * sizeof(float));
    return lora_mid + ffn_mid + decode_deltas;
}

std::size_t inkling_adapter_vram_bytes(
    std::size_t stacked_rank, std::size_t hidden_dim, std::size_t max_rows
) {
    return inkling_stacked_lora_vram_bytes(stacked_rank)
           + inkling_residual_ffn_vram_bytes(hidden_dim)
           + inkling_adapter_scratch_bytes(max_rows, stacked_rank, hidden_dim);
}

std::string format_adapter_cache_tag(
    std::string_view weight_variant,
    std::string_view cognitive_adapter_id,
    std::string_view domain_adapter_id
) {
    std::string tag(weight_variant);
    if (cognitive_adapter_id.empty() && domain_adapter_id.empty())
        return tag;
    tag += "|cog:";
    tag += cognitive_adapter_id;
    tag += "|dom:";
    tag += domain_adapter_id;
    return tag;
}

std::uint64_t hash_adapter_cache_tag(std::string_view cache_tag) {
    // 64-bit FNV-1a; never returns 0 so 0 can represent an unset boundary tag.
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : cache_tag) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h == 0 ? 1ULL : h;
}

AdapterRoutingDecision resolve_adapter_routing(const AdapterRoutingInput& input) {
    AdapterRoutingDecision decision;
    const std::string_view active_var_name = inkling_variant_name(input.active_variant);
    const auto active_quant = inkling_model_quant(input.active_model_id);

    // Outbound web search or explicit adapter-off strictly bypasses all adapters
    // on clean `base` weights.
    if (input.web_search_mode || input.task_class == AdapterTaskClass::web_search
        || input.slot_mode == AdapterSlotMode::off) {
        if ((input.web_search_mode || input.task_class == AdapterTaskClass::web_search)
            && input.active_variant != InklingVariant::base) {
            decision.allowed = false;
            decision.error =
                "Web search requires clean 'base' weights with all adapters bypassed.";
            return decision;
        }
        decision.allowed = true;
        decision.bypassed = true;
        decision.lora_scale = 0.0f;
        decision.ffn_scale = 0.0f;
        decision.cache_tag = format_adapter_cache_tag(active_var_name);
        decision.cache_tag_hash = hash_adapter_cache_tag(decision.cache_tag);
        return decision;
    }

    const bool has_cog = !input.cognitive_adapter_id.empty();
    const bool has_dom = !input.domain_adapter_id.empty();

    if (has_cog) {
        if (!input.cognitive_quant.empty() && active_quant
            && input.cognitive_quant != *active_quant) {
            decision.allowed = false;
            decision.error =
                "Cognitive adapter quant does not match active Inkling checkpoint.";
            return decision;
        }
        decision.use_cognitive = true;
        decision.effective_cognitive_id = input.cognitive_adapter_id;
    }

    if (has_dom) {
        if (!input.requested_domain.has_value()) {
            decision.allowed = false;
            decision.error =
                "Domain adapter requires an explicit domain ('chat' or 'harness').";
            return decision;
        }
        const AdapterDomain dom = *input.requested_domain;
        if (dom == AdapterDomain::cognitive) {
            decision.allowed = false;
            decision.error =
                "Cognitive adapter must be supplied in cognitive_adapter_id.";
            return decision;
        }
        if (dom == AdapterDomain::chat) {
            if (input.task_class != AdapterTaskClass::persona_chat
                && input.task_class != AdapterTaskClass::judge_eval) {
                decision.allowed = false;
                decision.error = "Chat adapter activates only on persona_chat or chat "
                                 "judge evaluation.";
                return decision;
            }
        } else if (dom == AdapterDomain::harness) {
            if (input.task_class != AdapterTaskClass::harness
                && input.task_class != AdapterTaskClass::judge_eval) {
                decision.allowed = false;
                decision.error = "Harness adapter activates only on harness or harness "
                                 "judge evaluation.";
                return decision;
            }
            if (input.active_variant != InklingVariant::base) {
                decision.allowed = false;
                decision.error = "Harness adapter requires 'base' weights.";
                return decision;
            }
        }
        if (!input.domain_weight_variant.empty()
            && input.domain_weight_variant != active_var_name) {
            decision.allowed = false;
            decision.error =
                "Domain adapter weight_variant does not match active Inkling variant.";
            return decision;
        }
        if (!input.domain_quant.empty() && active_quant
            && input.domain_quant != *active_quant) {
            decision.allowed = false;
            decision.error =
                "Domain adapter quant does not match active Inkling checkpoint.";
            return decision;
        }
        decision.use_domain = true;
        decision.effective_domain = dom;
        decision.effective_domain_id = input.domain_adapter_id;
    }

    decision.allowed = true;
    decision.bypassed = !decision.use_cognitive && !decision.use_domain;
    decision.lora_scale = (decision.use_cognitive || decision.use_domain) ? 1.0f : 0.0f;
    decision.ffn_scale = decision.use_domain ? 1.0f : 0.0f;
    decision.cache_tag = format_adapter_cache_tag(
        active_var_name, decision.effective_cognitive_id, decision.effective_domain_id
    );
    decision.cache_tag_hash = hash_adapter_cache_tag(decision.cache_tag);
    return decision;
}

AdapterSlotBank::AdapterSlotBank() {
    slots_[0].label = "off";
}

void AdapterSlotBank::mount(
    unsigned slot_idx, std::string label, StackedAdapterSlot slot
) {
    if (slot_idx >= kMaxAdapterSlots)
        throw std::out_of_range("inkling_adapter_slot_index");
    SlotState state;
    state.mounted = !slot.empty();
    state.label = std::move(label);
    state.vram_bytes =
        inkling_adapter_vram_bytes(slot.max_lora_rank, slot.ffn_hidden_dim);
    state.slot = std::move(slot);
    slots_[slot_idx] = std::move(state);
}

void AdapterSlotBank::unmount(unsigned slot_idx) {
    if (slot_idx >= kMaxAdapterSlots)
        throw std::out_of_range("inkling_adapter_slot_index");
    slots_[slot_idx] = {};
    if (active_slot_ == slot_idx)
        bypass();
}

void AdapterSlotBank::clear() {
    for (auto& s : slots_)
        s = {};
    slots_[0].label = "off";
    bypass();
}

bool AdapterSlotBank::select(unsigned slot_idx, float lora_scale, float ffn_scale) {
    if (slot_idx >= kMaxAdapterSlots)
        return false;
    if (slot_idx == 0u || !slots_[slot_idx].mounted) {
        active_slot_ = 0u;
        active_lora_scale_ = 0.0f;
        active_ffn_scale_ = 0.0f;
        return slot_idx == 0u;
    }
    active_slot_ = slot_idx;
    active_lora_scale_ =
        slots_[slot_idx].slot.has_lora() ? std::max(0.0f, lora_scale) : 0.0f;
    active_ffn_scale_ =
        slots_[slot_idx].slot.has_residual_ffn() ? std::max(0.0f, ffn_scale) : 0.0f;
    return true;
}

void AdapterSlotBank::bypass() {
    active_slot_ = 0u;
    active_lora_scale_ = 0.0f;
    active_ffn_scale_ = 0.0f;
}

const StackedAdapterSlot* AdapterSlotBank::active_slot() const {
    if (active_slot_ >= kMaxAdapterSlots || !slots_[active_slot_].mounted)
        return nullptr;
    if (active_lora_scale_ == 0.0f && active_ffn_scale_ == 0.0f)
        return nullptr;
    return &slots_[active_slot_].slot;
}

const AdapterSlotBank::SlotState& AdapterSlotBank::slot_state(unsigned slot_idx) const {
    if (slot_idx >= kMaxAdapterSlots)
        throw std::out_of_range("inkling_adapter_slot_index");
    return slots_[slot_idx];
}

std::size_t AdapterSlotBank::total_vram_bytes() const {
    std::size_t total = 0;
    for (const auto& s : slots_) {
        if (s.mounted)
            total += s.vram_bytes;
    }
    return total;
}

}  // namespace kadan
