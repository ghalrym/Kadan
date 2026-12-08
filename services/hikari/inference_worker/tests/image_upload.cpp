// PNG transport and scalar pixel conversion only; no model or inference.
#include "kadan/image_upload.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <png.h>
#include <source_location>
#include <string_view>

#include "kadan/preparation.hpp"

using namespace kadan::serving;

namespace {
void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok)
        throw std::runtime_error("image_upload_test:" + std::to_string(at.line()));
}

template <class F> void rejects(F action, std::string_view message = {}) {
    try {
        action();
    } catch (const RequestError& error) {
        check(error.status == 422);
        check(message.empty() || error.what() == message);
        return;
    }
    check(false);
}

std::string png(unsigned width, unsigned height, std::array<unsigned char, 4> pixel) {
    std::vector<unsigned char> rgba(std::size_t(width) * height * 4);
    for (std::size_t i = 0; i < rgba.size(); ++i)
        rgba[i] = pixel[i % 4];
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = width;
    image.height = height;
    image.format = PNG_FORMAT_RGBA;
    png_alloc_size_t length = 0;
    check(
        png_image_write_to_memory(&image, nullptr, &length, 0, rgba.data(), 0, nullptr)
    );
    std::string bytes(length, '\0');
    check(png_image_write_to_memory(
        &image, bytes.data(), &length, 0, rgba.data(), 0, nullptr
    ));
    bytes.resize(length);
    png_image_free(&image);
    return "data:image/png;base64," + base64_encode(bytes);
}

std::string png_header(unsigned width, unsigned height) {
    auto append_be = [](std::string& out, std::uint32_t value) {
        for (int shift = 24; shift >= 0; shift -= 8)
            out.push_back(static_cast<char>((value >> shift) & 0xffu));
    };
    auto crc32 = [](std::string_view data) -> std::uint32_t {
        std::uint32_t crc = 0xffffffffu;
        for (const char ch : data) {
            crc ^= static_cast<unsigned char>(ch);
            for (int bit = 0; bit < 8; ++bit)
                crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
        return ~crc;
    };
    auto append_chunk = [&](std::string& out,
                            std::string_view type,
                            std::string_view payload) {
        append_be(out, static_cast<std::uint32_t>(payload.size()));
        const auto start = out.size();
        out.append(type);
        out.append(payload);
        append_be(
            out,
            crc32(std::string_view(out.data() + start, type.size() + payload.size()))
        );
    };

    std::string bytes("\x89PNG\r\n\x1a\n", 8);
    std::string ihdr;
    append_be(ihdr, width);
    append_be(ihdr, height);
    ihdr.append("\x08\x06\x00\x00\x00", 5);
    append_chunk(bytes, "IHDR", ihdr);
    append_chunk(bytes, "IDAT", std::string_view("\x78\x01", 2));
    append_chunk(bytes, "IEND", {});
    return "data:image/png;base64," + base64_encode(bytes);
}

void transport_bounds() {
    auto source = prepare_image_upload(png(64, 32, {255, 0, 127, 255}));
    check(source.width == 64 && source.height == 32);
    rejects([] { prepare_image_upload("https://example.com/source.png"); });
    rejects([] { prepare_image_upload("data:image/jpeg;base64,AAAA"); });
    rejects([] { prepare_image_upload("data:image/png;base64,@@@@"); });
    rejects([] { prepare_image_upload("data:image/png;base64,AAAA"); });
    constexpr std::size_t kDecodedMaximum = 20 * 1024 * 1024;
    constexpr std::string_view kPrefix = "data:image/png;base64,";
    constexpr std::size_t kEncodedMaximum =
        4 * ((kDecodedMaximum + 2) / 3) + kPrefix.size();
    std::string oversized;
    oversized.reserve(kEncodedMaximum + 1);
    oversized.append(kPrefix);
    oversized.append(kEncodedMaximum - kPrefix.size(), 'A');
    rejects([&] { prepare_image_upload(oversized); }, "PNG image exceeds 20 MiB");
    oversized.push_back('A');
    rejects(
        [&] { prepare_image_upload(oversized); }, "Expected a PNG data URL up to 20 MiB"
    );
    constexpr std::string_view kDimensionError =
        "PNG dimensions must be multiples of 32 between 32 and 3072, up to 4718592 "
        "pixels";
    for (const auto& size : std::array{
             std::array{31u, 32u},
             std::array{32u, 33u},
             std::array{3104u, 32u},
             std::array{32u, 3104u},
             std::array{3072u, 1568u}
         })
        rejects(
            [&] { prepare_image_upload(png_header(size[0], size[1])); }, kDimensionError
        );
    check(base64_decode("YWJj", 4) == "abc");
    rejects([] { base64_decode("YWJj", 3); });
    const std::string large(3 * 1024 * 1024 + 4, 'A');
    rejects([&] { base64_decode(large); });
    check(base64_decode(large, large.size()).size() == large.size() / 4 * 3);
}

void transparent_source_pixels() {
    auto source = prepare_image_upload(png(32, 32, {255, 0, 127, 64}));
    std::vector<std::uint8_t> scratch(32 * 32 * 4);
    std::vector<float> planar(scratch.size());
    decode_image_upload(source, scratch, planar);
    check(planar[0] == 1.f);
    check(planar[1024] == -1.f);
    check(std::abs(planar[2048] - (254.f / 255.f - 1.f)) < 1e-6f);
    check(std::abs(planar[3072] - (128.f / 255.f - 1.f)) < 1e-6f);
}

void mask_pixels() {
    std::vector<std::uint8_t> scratch(32 * 32 * 4);
    std::vector<float> mask(32 * 32);
    for (const auto& [pixel, expected] : std::array{
             std::pair{std::array<unsigned char, 4>{0, 0, 0, 255}, 0.f},
             std::pair{std::array<unsigned char, 4>{255, 255, 255, 255}, 1.f},
             std::pair{std::array<unsigned char, 4>{255, 0, 0, 255}, 54.f / 255.f}
         }) {
        auto source = prepare_image_upload(png(32, 32, pixel));
        decode_image_mask(source, scratch, mask);
        check(std::abs(mask[0] - expected) < 1e-6f);
    }
    auto transparent = prepare_image_upload(png(32, 32, {255, 255, 255, 254}));
    rejects(
        [&] { decode_image_mask(transparent, scratch, mask); },
        "Image mask must be opaque"
    );
}

void corrupt_pixels() {
    auto source = prepare_image_upload(png(32, 32, {255, 255, 255, 255}));
    source.png.resize(source.png.size() / 2);
    std::vector<std::uint8_t> scratch(32 * 32 * 4);
    std::vector<float> planar(scratch.size());
    rejects([&] { decode_image_upload(source, scratch, planar); });
}
}  // namespace

int main() {
    transport_bounds();
    transparent_source_pixels();
    mask_pixels();
    corrupt_pixels();
    std::cout << "image upload units passed\n";
}
