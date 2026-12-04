#include "qwen4_vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <png.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu_matvec.hpp"
#include "kadan/qwen4_gpu.hpp"

namespace kadan::text {
namespace {
using V = kadan::Qwen4VisionGeometry;

std::string vblk(std::size_t i, const char* suffix) {
    return "v.blk." + std::to_string(i) + "." + suffix;
}

struct PngReader {
    png_image image{};

    explicit PngReader(std::span<const std::uint8_t> bytes) {
        image.version = PNG_IMAGE_VERSION;
        if (bytes.empty()
            || !png_image_begin_read_from_memory(&image, bytes.data(), bytes.size())) {
            png_image_free(&image);
            throw std::runtime_error("qwen4v_invalid_png");
        }
    }

    ~PngReader() {
        png_image_free(&image);
    }
};

struct RgbImage {
    std::size_t width = 0;
    std::size_t height = 0;
    std::vector<std::uint8_t> rgb;  // [height * width * 3]
};

RgbImage decode_png_rgb(std::span<const std::uint8_t> png_bytes) {
    PngReader reader(png_bytes);
    auto& image = reader.image;
    need(
        image.width >= 1 && image.height >= 1 && image.width <= 16384
            && image.height <= 16384,
        "qwen4v_png_dimensions"
    );
    image.format = PNG_FORMAT_RGB;
    RgbImage out;
    out.width = image.width;
    out.height = image.height;
    out.rgb.resize(out.width * out.height * 3);
    need(
        png_image_finish_read(&image, nullptr, out.rgb.data(), 0, nullptr) != 0,
        "qwen4v_png_decode"
    );
    return out;
}

// Catmull-Rom / Keys bicubic kernel (a = -0.5), matching PIL / llama.cpp
// `RESIZE_ALGO_BICUBIC`.
float bicubic_weight(float x) {
    const float ax = std::abs(x);
    if (ax < 1.0f)
        return ((1.5f * ax - 2.5f) * ax) * ax + 1.0f;
    if (ax < 2.0f)
        return (((-0.5f * ax + 2.5f) * ax) - 4.0f) * ax + 2.0f;
    return 0.0f;
}

RgbImage resize_bicubic_rgb(const RgbImage& src, std::size_t dst_w, std::size_t dst_h) {
    if (src.width == dst_w && src.height == dst_h)
        return src;
    // Separable horizontal then vertical bicubic pass in FP32.
    std::vector<float> horiz(src.height * dst_w * 3, 0.0f);
    const float scale_x = float(src.width) / float(dst_w);
    for (std::size_t x = 0; x < dst_w; ++x) {
        const float cx = (float(x) + 0.5f) * scale_x - 0.5f;
        const int ix = int(std::floor(cx));
        float w[4];
        int xs[4];
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int sx = ix - 1 + k;
            w[k] = bicubic_weight(cx - float(sx));
            wsum += w[k];
            xs[k] = std::clamp(sx, 0, int(src.width) - 1);
        }
        const float inv = wsum != 0.0f ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 4; ++k)
            w[k] *= inv;
        for (std::size_t y = 0; y < src.height; ++y) {
            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int k = 0; k < 4; ++k) {
                const std::uint8_t* px =
                    src.rgb.data() + (y * src.width + std::size_t(xs[k])) * 3;
                acc[0] += w[k] * float(px[0]);
                acc[1] += w[k] * float(px[1]);
                acc[2] += w[k] * float(px[2]);
            }
            float* out = horiz.data() + (y * dst_w + x) * 3;
            out[0] = acc[0];
            out[1] = acc[1];
            out[2] = acc[2];
        }
    }

    RgbImage dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.rgb.resize(dst_w * dst_h * 3);
    const float scale_y = float(src.height) / float(dst_h);
    for (std::size_t y = 0; y < dst_h; ++y) {
        const float cy = (float(y) + 0.5f) * scale_y - 0.5f;
        const int iy = int(std::floor(cy));
        float w[4];
        int ys[4];
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int sy = iy - 1 + k;
            w[k] = bicubic_weight(cy - float(sy));
            wsum += w[k];
            ys[k] = std::clamp(sy, 0, int(src.height) - 1);
        }
        const float inv = wsum != 0.0f ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 4; ++k)
            w[k] *= inv;
        for (std::size_t x = 0; x < dst_w; ++x) {
            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int k = 0; k < 4; ++k) {
                const float* px = horiz.data() + (std::size_t(ys[k]) * dst_w + x) * 3;
                acc[0] += w[k] * px[0];
                acc[1] += w[k] * px[1];
                acc[2] += w[k] * px[2];
            }
            std::uint8_t* out = dst.rgb.data() + (y * dst_w + x) * 3;
            out[0] = std::uint8_t(std::clamp(std::lround(acc[0]), 0L, 255L));
            out[1] = std::uint8_t(std::clamp(std::lround(acc[1]), 0L, 255L));
            out[2] = std::uint8_t(std::clamp(std::lround(acc[2]), 0L, 255L));
        }
    }
    return dst;
}

void layer_norm(
    std::span<float> x,
    std::span<const float> weight,
    std::span<const float> bias,
    float eps
) {
    const std::size_t width = weight.size();
    need(width && bias.size() == width && x.size() % width == 0, "qwen4v_ln_shape");
    for (std::size_t at = 0; at < x.size(); at += width) {
        double mean = 0.0;
        for (std::size_t i = 0; i < width; ++i)
            mean += double(x[at + i]);
        mean /= double(width);
        double var = 0.0;
        for (std::size_t i = 0; i < width; ++i) {
            const double d = double(x[at + i]) - mean;
            var += d * d;
        }
        const float inv = 1.0f / std::sqrt(float(var / double(width)) + eps);
        const float m = float(mean);
        for (std::size_t i = 0; i < width; ++i)
            x[at + i] = (x[at + i] - m) * inv * weight[i] + bias[i];
    }
}

void add_bias(std::span<float> x, std::span<const float> bias) {
    const std::size_t width = bias.size();
    for (std::size_t at = 0; at < x.size(); at += width)
        for (std::size_t i = 0; i < width; ++i)
            x[at + i] += bias[i];
}

// Tanh-approximation GELU matching ggml `FFN_GELU` (`clip.use_gelu = true`).
float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535588f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

// 2D Vision RoPE matching llama.cpp `GGML_ROPE_TYPE_VISION` in `qwen3vl.cpp`:
//   - `d_head = 72`, `n_dims = 36`, `mrope_sections = {18, 18, 18, 18}`, `theta =
//   10000`
//   - `theta_scale = 10000^(-2/36) = 10000^(-1/18)`
//   - Pairs `(pair, pair + 36)` for `pair` in `0..35`:
//       - `pair` in `0..17`: angle = `pos_y * 10000^(-pair / 18)`
//       - `pair` in `18..35`: angle = `pos_x * 10000^(-(pair - 18) / 18)`
void apply_vision_rope_2d(
    float* vec, std::size_t n_heads, std::size_t pos_y, std::size_t pos_x
) {
    constexpr std::size_t half = V::rope_dims;  // 36
    constexpr std::size_t sect = half / 2;      // 18
    float cos_tab[half];
    float sin_tab[half];
    for (std::size_t p = 0; p < sect; ++p) {
        const float freq = std::pow(V::rope_theta, -float(p) / float(sect));
        const float ay = float(pos_y) * freq;
        const float ax = float(pos_x) * freq;
        cos_tab[p] = std::cos(ay);
        sin_tab[p] = std::sin(ay);
        cos_tab[sect + p] = std::cos(ax);
        sin_tab[sect + p] = std::sin(ax);
    }
    for (std::size_t hd = 0; hd < n_heads; ++hd) {
        float* h = vec + hd * V::head_dim;
        for (std::size_t p = 0; p < half; ++p) {
            const float x0 = h[p];
            const float x1 = h[p + half];
            h[p] = x0 * cos_tab[p] - x1 * sin_tab[p];
            h[p + half] = x0 * sin_tab[p] + x1 * cos_tab[p];
        }
    }
}

struct BlockWeights {
    Vec ln1_w, ln1_b, ln2_w, ln2_b;
    Vec qkv_b, out_b, up_b, down_b;
    std::string qkv_w, out_w, up_w, down_w;
};
}  // namespace

struct Qwen4Vision::Impl {
    std::unique_ptr<GgufWeights> weights;
    std::array<float, 3> mean{V::image_mean, V::image_mean, V::image_mean};
    std::array<float, 3> std_dev{V::image_std, V::image_std, V::image_std};
    float ln_eps = V::ln_eps;
    std::size_t min_pixels = V::min_pixels;
    std::size_t max_pixels = V::max_pixels;

    Vec patch_embd_sum;  // [1152, 3, 16, 16] F32 = w0 + w1
    Vec patch_bias;      // [1152] F32
    Vec position_embd;   // [48*48, 1152] F32
    Vec post_ln_w;       // [1152] F32
    Vec post_ln_b;       // [1152] F32
    Vec mm0_b;           // [4608] F32
    Vec mm2_b;           // [2048] F32
    std::vector<BlockWeights> blocks;

    Impl(const std::string& mmproj_path, const std::atomic_bool* cancel) {
        weights = std::make_unique<GgufWeights>(mmproj_path.c_str(), cancel);
        weights->set_ram_budget(0);
        const auto& g = weights->gguf();

        need(
            g.string("general.architecture") == "clip"
                && g.boolean("clip.has_vision_encoder")
                && g.string("clip.projector_type") == "qwen3vl_merger"
                && g.integer("clip.vision.block_count") == V::layers
                && g.integer("clip.vision.embedding_length") == V::n_embd
                && g.integer("clip.vision.feed_forward_length") == V::n_ff
                && g.integer("clip.vision.attention.head_count") == V::n_heads
                && g.integer("clip.vision.patch_size") == V::patch_size
                && g.integer("clip.vision.spatial_merge_size") == V::spatial_merge_size
                && g.integer("clip.vision.projection_dim") == V::proj_dim
                && g.integer("clip.vision.image_size") == V::image_size,
            "qwen4v_metadata"
        );
        if (g.has("clip.use_gelu"))
            need(g.boolean("clip.use_gelu"), "qwen4v_gelu_required");
        if (g.has("clip.vision.attention.layer_norm_epsilon")) {
            ln_eps = float(g.number("clip.vision.attention.layer_norm_epsilon"));
            need(ln_eps > 0.0f && std::isfinite(ln_eps), "qwen4v_ln_eps");
        }
        if (g.has("clip.vision.image_mean")) {
            const auto m = g.numbers("clip.vision.image_mean");
            need(m.size() == 3, "qwen4v_image_mean");
            for (std::size_t c = 0; c < 3; ++c) {
                need(std::isfinite(m[c]), "qwen4v_image_mean");
                mean[c] = float(m[c]);
            }
        }
        if (g.has("clip.vision.image_std")) {
            const auto s = g.numbers("clip.vision.image_std");
            need(s.size() == 3, "qwen4v_image_std");
            for (std::size_t c = 0; c < 3; ++c) {
                need(std::isfinite(s[c]) && s[c] > 0.0, "qwen4v_image_std");
                std_dev[c] = float(s[c]);
            }
        }
        if (g.has("clip.vision.image_min_pixels"))
            min_pixels = std::max<std::size_t>(
                V::align * V::align,
                std::size_t(g.integer("clip.vision.image_min_pixels"))
            );
        if (g.has("clip.vision.image_max_pixels"))
            max_pixels = std::max<std::size_t>(
                min_pixels, std::size_t(g.integer("clip.vision.image_max_pixels"))
            );

        weights->vector(
            "v.patch_embd.weight", {V::patch_size, V::patch_size, 3, V::n_embd}
        );
        if (g.has_tensor("v.patch_embd.weight.1")) {
            weights->vector(
                "v.patch_embd.weight.1", {V::patch_size, V::patch_size, 3, V::n_embd}
            );
        }
        weights->vector("v.patch_embd.bias", {V::n_embd});
        weights->table(
            "v.position_embd.weight", V::grid_base * V::grid_base, V::n_embd
        );
        weights->vector("v.post_ln.weight", {V::n_embd});
        weights->vector("v.post_ln.bias", {V::n_embd});
        weights->vector("mm.0.bias", {V::merged_dim});
        weights->vector("mm.2.bias", {V::proj_dim});

        blocks.resize(V::layers);
        for (std::size_t i = 0; i < V::layers; ++i) {
            auto& b = blocks[i];
            weights->vector(vblk(i, "ln1.weight"), {V::n_embd});
            weights->vector(vblk(i, "ln1.bias"), {V::n_embd});
            weights->vector(vblk(i, "ln2.weight"), {V::n_embd});
            weights->vector(vblk(i, "ln2.bias"), {V::n_embd});

            b.qkv_w = vblk(i, "attn_qkv.weight");
            b.out_w = vblk(i, "attn_out.weight");
            b.up_w = vblk(i, "ffn_up.weight");
            b.down_w = vblk(i, "ffn_down.weight");

            weights->matrix(b.qkv_w, 3 * V::n_embd, V::n_embd);
            weights->matrix(b.out_w, V::n_embd, V::n_embd);
            weights->matrix(b.up_w, V::n_ff, V::n_embd);
            weights->matrix(b.down_w, V::n_embd, V::n_ff);

            weights->vector(vblk(i, "attn_qkv.bias"), {3 * V::n_embd});
            weights->vector(vblk(i, "attn_out.bias"), {V::n_embd});
            weights->vector(vblk(i, "ffn_up.bias"), {V::n_ff});
            weights->vector(vblk(i, "ffn_down.bias"), {V::n_embd});
        }
        weights->matrix("mm.0.weight", V::merged_dim, V::merged_dim);
        weights->matrix("mm.2.weight", V::proj_dim, V::merged_dim);
        weights->finish();

        patch_embd_sum = weights->read("v.patch_embd.weight");
        if (g.has_tensor("v.patch_embd.weight.1")) {
            const Vec w1 = weights->read("v.patch_embd.weight.1");
            need(w1.size() == patch_embd_sum.size(), "qwen4v_patch_embd_1_size");
            for (std::size_t i = 0; i < patch_embd_sum.size(); ++i)
                patch_embd_sum[i] += w1[i];
        }
        patch_bias = weights->read("v.patch_embd.bias");
        position_embd = weights->decode("v.position_embd.weight");
        post_ln_w = weights->read("v.post_ln.weight");
        post_ln_b = weights->read("v.post_ln.bias");
        mm0_b = weights->read("mm.0.bias");
        mm2_b = weights->read("mm.2.bias");

        for (std::size_t i = 0; i < V::layers; ++i) {
            auto& b = blocks[i];
            b.ln1_w = weights->read(vblk(i, "ln1.weight"));
            b.ln1_b = weights->read(vblk(i, "ln1.bias"));
            b.ln2_w = weights->read(vblk(i, "ln2.weight"));
            b.ln2_b = weights->read(vblk(i, "ln2.bias"));
            b.qkv_b = weights->read(vblk(i, "attn_qkv.bias"));
            b.out_b = weights->read(vblk(i, "attn_out.bias"));
            b.up_b = weights->read(vblk(i, "ffn_up.bias"));
            b.down_b = weights->read(vblk(i, "ffn_down.bias"));
        }
    }

    // Zero-VRAM pure-CPU projection for a packed GGUF matrix [out, in] against
    // input [rows, in], returning [rows, out]. Uses ggml-cpu SIMD kernels via
    // CpuMatvec whenever supported (BF16/F16/Q8_0/F32) and never touches VRAM.
    Vec host_project(
        const std::string& name, std::span<const float> input, std::size_t rows
    ) {
        weights->check_cancel();
        const auto& t = weights->gguf().tensor(name);
        need(t.rank == 2, "qwen4v_mat_rank");
        const std::size_t in = std::size_t(t.shape[0]);
        const std::size_t out = std::size_t(t.shape[1]);
        need(input.size() == rows * in, "qwen4v_mat_input");
        const std::size_t row_bytes = std::size_t(t.bytes) / out;
        std::vector<std::byte> raw(std::size_t(t.bytes));
        weights->gguf().read_packed_rows(name, 0, 0, raw, weights->cancel());

        Vec result(rows * out, 0.0f);
        if (CpuMatvec::supported(t.type, in)) {
            CpuMatvec mv(t.type, input, in);
            const std::size_t grain = 32;
            const std::size_t chunks = (out + grain - 1) / grain;
            weights->parallel(chunks, [&](std::size_t ci) {
                const std::size_t c0 = ci * grain;
                const std::size_t c1 = std::min(out, c0 + grain);
                mv.run(raw.data(), row_bytes, c0, c1, result, out);
            });
            return result;
        }

        // Fallback decoded-row dot product for any non-CpuMatvec encoding.
        const Vec decoded = weights->decode(name);
        weights->parallel(out, [&](std::size_t c) {
            const float* w_row = decoded.data() + c * in;
            for (std::size_t r = 0; r < rows; ++r) {
                const float* x_row = input.data() + r * in;
                float acc = 0.0f;
                for (std::size_t k = 0; k < in; ++k)
                    acc += w_row[k] * x_row[k];
                result[r * out + c] = acc;
            }
        });
        return result;
    }

    ImageSpan encode(
        std::span<const std::uint8_t> png_bytes, DenseCompute& compute, bool allow_gpu
    ) {
        weights->check_cancel();
        RgbImage src = decode_png_rgb(png_bytes);
        const auto sz = kadan::qwen4_vision_smart_resize(
            src.width, src.height, min_pixels, max_pixels
        );
        src = resize_bicubic_rgb(src, sz.width, sz.height);

        // Normalize RGB pixels to `(u / 255.0f - mean[c]) / std[c]`.
        std::vector<float> pixels(sz.width * sz.height * 3);
        const float inv_std[3] = {
            1.0f / std_dev[0], 1.0f / std_dev[1], 1.0f / std_dev[2]
        };
        for (std::size_t i = 0; i < sz.width * sz.height; ++i) {
            for (std::size_t c = 0; c < 3; ++c) {
                const float u = float(src.rgb[i * 3 + c]) / 255.0f;
                pixels[i * 3 + c] = (u - mean[c]) * inv_std[c];
            }
        }

        const std::size_t n_patches = sz.n_patches();
        const std::size_t n_tokens = sz.n_tokens();

        // 1. Fast GPU path (bounded DeviceWorkspace scratch, zero persistent VRAM,
        //    automatic CPU fallback if VRAM/scratch is tight).
        if (allow_gpu) {
            const auto& g = weights->gguf();
            auto make_mat = [&](const std::string& name) -> Qwen4VisionMatrixDesc {
                const auto& t = g.tensor(name);
                Qwen4VisionMatrixDesc d;
                d.ggml_type = t.type;
                d.in = std::size_t(t.shape[0]);
                d.out = std::size_t(t.shape[1]);
                d.bytes = std::size_t(t.bytes);
                d.read_raw = [this, name](std::span<std::byte> dst) {
                    const auto& tensor = weights->gguf().tensor(name);
                    need(dst.size() == std::size_t(tensor.bytes), "qwen4v_raw_size");
                    weights->gguf().read_packed_rows(
                        name, 0, 0, dst, weights->cancel()
                    );
                };
                return d;
            };
            std::vector<Qwen4VisionBlockDesc> gpu_blocks(V::layers);
            for (std::size_t i = 0; i < V::layers; ++i) {
                const auto& b = blocks[i];
                auto& gb = gpu_blocks[i];
                gb.ln1_w = b.ln1_w;
                gb.ln1_b = b.ln1_b;
                gb.ln2_w = b.ln2_w;
                gb.ln2_b = b.ln2_b;
                gb.qkv_b = b.qkv_b;
                gb.out_b = b.out_b;
                gb.up_b = b.up_b;
                gb.down_b = b.down_b;
                gb.qkv_w = make_mat(b.qkv_w);
                gb.out_w = make_mat(b.out_w);
                gb.up_w = make_mat(b.up_w);
                gb.down_w = make_mat(b.down_w);
            }
            Vec gpu_out(n_tokens * V::proj_dim);
            Qwen4VisionEncodeDesc desc{};
            desc.patches_x = sz.patches_x;
            desc.patches_y = sz.patches_y;
            desc.pixels = pixels;
            desc.patch_embd_sum = patch_embd_sum;
            desc.patch_bias = patch_bias;
            desc.position_embd = position_embd;
            desc.blocks = gpu_blocks;
            desc.post_ln_w = post_ln_w;
            desc.post_ln_b = post_ln_b;
            desc.mm0_w = make_mat("mm.0.weight");
            desc.mm0_b = mm0_b;
            desc.mm2_w = make_mat("mm.2.weight");
            desc.mm2_b = mm2_b;
            desc.output = gpu_out;
            if (compute.encode_qwen4_vision(desc, weights->cancel())) {
                ImageSpan span;
                span.tokens = n_tokens;
                span.grid_w = sz.grid_w;
                span.grid_h = sz.grid_h;
                span.embeddings = std::move(gpu_out);
                return span;
            }
        }

        // 2. Zero-VRAM host CPU fallback path (matches GPU path numerically).
        // Extract patches directly in 2x2 spatial-merge block order:
        //   p = ((ty * grid_w + tx) * 2 + dy) * 2 + dx
        //   spatial coords: y = ty * 2 + dy, x = tx * 2 + dx
        Vec cur(n_patches * V::n_embd, 0.0f);
        std::vector<std::size_t> patch_y(n_patches);
        std::vector<std::size_t> patch_x(n_patches);
        for (std::size_t ty = 0; ty < sz.grid_h; ++ty) {
            for (std::size_t tx = 0; tx < sz.grid_w; ++tx) {
                for (std::size_t dy = 0; dy < V::spatial_merge_size; ++dy) {
                    for (std::size_t dx = 0; dx < V::spatial_merge_size; ++dx) {
                        const std::size_t p =
                            ((ty * sz.grid_w + tx) * V::spatial_merge_size + dy)
                                * V::spatial_merge_size
                            + dx;
                        patch_y[p] = ty * V::spatial_merge_size + dy;
                        patch_x[p] = tx * V::spatial_merge_size + dx;
                    }
                }
            }
        }

        // Patch conv2d (w0 + w1) + patch bias + align_corners bilinear 48x48 pos_emb.
        weights->parallel(n_patches, [&](std::size_t p) {
            const std::size_t py = patch_y[p];
            const std::size_t px = patch_x[p];
            float patch_in[V::patch_dim];
            for (std::size_t c = 0; c < 3; ++c) {
                for (std::size_t ky = 0; ky < V::patch_size; ++ky) {
                    const std::size_t iy = py * V::patch_size + ky;
                    for (std::size_t kx = 0; kx < V::patch_size; ++kx) {
                        const std::size_t ix = px * V::patch_size + kx;
                        patch_in[(c * V::patch_size + ky) * V::patch_size + kx] =
                            pixels[(iy * sz.width + ix) * 3 + c];
                    }
                }
            }
            // align_corners = true bilinear coordinates on the 48x48 position grid.
            const float sy = sz.patches_y > 1 ? float(py) * float(V::grid_base - 1)
                                                    / float(sz.patches_y - 1)
                                              : 0.0f;
            const float sx = sz.patches_x > 1 ? float(px) * float(V::grid_base - 1)
                                                    / float(sz.patches_x - 1)
                                              : 0.0f;
            const std::size_t y0 = std::size_t(std::floor(sy));
            const std::size_t y1 = std::min(y0 + 1, V::grid_base - 1);
            const std::size_t x0 = std::size_t(std::floor(sx));
            const std::size_t x1 = std::min(x0 + 1, V::grid_base - 1);
            const float wy = sy - float(y0);
            const float wx = sx - float(x0);
            const float* p00 =
                position_embd.data() + (y0 * V::grid_base + x0) * V::n_embd;
            const float* p01 =
                position_embd.data() + (y0 * V::grid_base + x1) * V::n_embd;
            const float* p10 =
                position_embd.data() + (y1 * V::grid_base + x0) * V::n_embd;
            const float* p11 =
                position_embd.data() + (y1 * V::grid_base + x1) * V::n_embd;

            float* dst = cur.data() + p * V::n_embd;
            for (std::size_t oc = 0; oc < V::n_embd; ++oc) {
                const float* w = patch_embd_sum.data() + oc * V::patch_dim;
                float acc = patch_bias[oc];
                for (std::size_t k = 0; k < V::patch_dim; ++k)
                    acc += w[k] * patch_in[k];
                const float pos_val =
                    (1.0f - wy) * ((1.0f - wx) * p00[oc] + wx * p01[oc])
                    + wy * ((1.0f - wx) * p10[oc] + wx * p11[oc]);
                dst[oc] = acc + pos_val;
            }
        });

        // 27 ViT transformer blocks.
        const float attn_scale = 1.0f / std::sqrt(float(V::head_dim));
        for (std::size_t i = 0; i < V::layers; ++i) {
            weights->check_cancel();
            const auto& b = blocks[i];

            Vec h = cur;
            layer_norm(h, b.ln1_w, b.ln1_b, ln_eps);

            Vec qkv = host_project(b.qkv_w, h, n_patches);
            add_bias(qkv, b.qkv_b);

            // Split interleaved [n_patches, 3 * 1152] into Q/K/V and apply 2D Vision
            // RoPE.
            weights->parallel(n_patches, [&](std::size_t p) {
                float* row = qkv.data() + p * (3 * V::n_embd);
                apply_vision_rope_2d(row, V::n_heads, patch_y[p], patch_x[p]);
                apply_vision_rope_2d(
                    row + V::n_embd, V::n_heads, patch_y[p], patch_x[p]
                );
            });

            // Bidirectional full multi-head self-attention across all patches.
            Vec attn_out(n_patches * V::n_embd, 0.0f);
            weights->parallel(n_patches * V::n_heads, [&](std::size_t work) {
                const std::size_t r = work / V::n_heads;
                const std::size_t hd = work % V::n_heads;
                const float* qv = qkv.data() + r * (3 * V::n_embd) + hd * V::head_dim;
                std::vector<float> scores(n_patches);
                float max_score = -INFINITY;
                for (std::size_t t = 0; t < n_patches; ++t) {
                    const float* kv =
                        qkv.data() + t * (3 * V::n_embd) + V::n_embd + hd * V::head_dim;
                    float dot = 0.0f;
                    for (std::size_t d = 0; d < V::head_dim; ++d)
                        dot += qv[d] * kv[d];
                    const float s = dot * attn_scale;
                    scores[t] = s;
                    max_score = std::max(max_score, s);
                }
                double denom = 0.0;
                for (std::size_t t = 0; t < n_patches; ++t) {
                    scores[t] = std::exp(scores[t] - max_score);
                    denom += double(scores[t]);
                }
                float* dst = attn_out.data() + (r * V::n_heads + hd) * V::head_dim;
                for (std::size_t t = 0; t < n_patches; ++t) {
                    const float prob = float(double(scores[t]) / denom);
                    const float* vv = qkv.data() + t * (3 * V::n_embd) + 2 * V::n_embd
                                      + hd * V::head_dim;
                    for (std::size_t d = 0; d < V::head_dim; ++d)
                        dst[d] += prob * vv[d];
                }
            });

            Vec proj_out = host_project(b.out_w, attn_out, n_patches);
            add_bias(proj_out, b.out_b);
            for (std::size_t k = 0; k < cur.size(); ++k)
                cur[k] += proj_out[k];

            Vec ffn_in = cur;
            layer_norm(ffn_in, b.ln2_w, b.ln2_b, ln_eps);
            Vec up = host_project(b.up_w, ffn_in, n_patches);
            add_bias(up, b.up_b);
            for (auto& v : up)
                v = gelu_tanh(v);
            Vec down = host_project(b.down_w, up, n_patches);
            add_bias(down, b.down_b);
            for (std::size_t k = 0; k < cur.size(); ++k)
                cur[k] += down[k];
        }

        // Post-LayerNorm on [n_patches, 1152], then direct reshape to [n_tokens, 4608]
        // (patches are already in 2x2 block order) -> mm.0 -> GELU -> mm.2.
        layer_norm(cur, post_ln_w, post_ln_b, ln_eps);
        Vec mm0 = host_project("mm.0.weight", cur, n_tokens);
        add_bias(mm0, mm0_b);
        for (auto& v : mm0)
            v = gelu_tanh(v);
        Vec projected = host_project("mm.2.weight", mm0, n_tokens);
        add_bias(projected, mm2_b);
        need(projected.size() == n_tokens * V::proj_dim, "qwen4v_projected_shape");

        ImageSpan span;
        span.tokens = n_tokens;
        span.grid_w = sz.grid_w;
        span.grid_h = sz.grid_h;
        span.embeddings = std::move(projected);
        return span;
    }
};

std::string Qwen4Vision::find_mmproj(const char* root) {
    if (!root || !*root)
        return {};
    std::string found;
    for (const auto& entry : std::filesystem::directory_iterator(root)) {
        if (!entry.is_regular_file())
            continue;
        const auto name = entry.path().filename().string();
        if (name.rfind("mmproj", 0) == 0 && name.size() > 5
            && name.compare(name.size() - 5, 5, ".gguf") == 0) {
            need(found.empty(), "qwen4v_multiple_mmproj");
            found = entry.path().string();
        }
    }
    return found;
}

Qwen4Vision::Qwen4Vision(const std::string& mmproj_path, const std::atomic_bool* cancel)
    : impl_(std::make_unique<Impl>(mmproj_path, cancel)) {
}

Qwen4Vision::~Qwen4Vision() = default;

void Qwen4Vision::set_cancel(const std::atomic_bool& cancel) {
    impl_->weights->set_cancel(cancel);
}

ImageSpan Qwen4Vision::encode(
    std::span<const std::uint8_t> png_bytes, DenseCompute& compute, bool allow_gpu
) {
    return impl_->encode(png_bytes, compute, allow_gpu);
}

std::size_t qwen4_image_token_count(std::span<const std::uint8_t> png_bytes) {
    PngReader reader(png_bytes);
    const auto& image = reader.image;
    need(
        image.width >= 1 && image.height >= 1 && image.width <= 16384
            && image.height <= 16384,
        "qwen4v_png_dimensions"
    );
    return kadan::qwen4_vision_smart_resize(image.width, image.height).n_tokens();
}
}  // namespace kadan::text
