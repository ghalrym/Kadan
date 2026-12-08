#include "kadan/quantization.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace kadan::quantization;

namespace {
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("check_failed");
}

void finite_spans() {
    check(all_finite({}));
    const auto reference = [](std::span<const float> values) {
        return std::all_of(values.begin(), values.end(), [](float value) {
            return std::isfinite(value);
        });
    };
    const std::array<std::uint32_t, 12> finite_bits{
        0u,
        0x80000000u,
        1u,
        0x80000001u,
        0x007fffffu,
        0x807fffffu,
        0x00800000u,
        0x80800000u,
        0x3f800000u,
        0xbf800000u,
        0x7f7fffffu,
        0xff7fffffu
    };
    const std::array<std::uint32_t, 8> nonfinite_bits{
        0x7f800000u,
        0xff800000u,
        0x7fc00000u,
        0xffc00000u,
        0x7f800001u,
        0xff800001u,
        0x7fffffffu,
        0xffffffffu
    };
    for (auto bits : finite_bits) {
        const std::array value{std::bit_cast<float>(bits)};
        check(all_finite(value));
    }
    for (auto bits : nonfinite_bits) {
        const std::array value{std::bit_cast<float>(bits)};
        check(!all_finite(value));
    }
    alignas(64) std::array<float, 36> storage{};
    for (std::size_t i = 0; i < storage.size(); ++i)
        storage[i] = std::bit_cast<float>(finite_bits[i % finite_bits.size()]);
    // Offset one float from alignment; exercise vector boundaries and short tails.
    for (std::size_t length = 0; length < storage.size(); ++length) {
        auto values = std::span(storage).subspan(1, length);
        check(all_finite(values) == reference(values));
        for (std::size_t i = 0; i < length; ++i) {
            const auto saved = std::bit_cast<std::uint32_t>(values[i]);
            for (auto bits : nonfinite_bits) {
                values[i] = std::bit_cast<float>(bits);
                check(all_finite(values) == reference(values));
                check(std::bit_cast<std::uint32_t>(values[i]) == bits);
            }
            values[i] = std::bit_cast<float>(saved);
        }
    }
}
}  // namespace

int main() {
    try {
        finite_spans();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
