#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "gguf_model.hpp"
#include "kadan/dense_compute.hpp"
#include "kadan/gguf_text.hpp"

namespace kadan::text {
// Companion Qwen 4 vision encoder (`mmproj-BF16.gguf` / `qwen3vl_merger`).
// Loads metadata lazily when an image is encoded, runs the 27-layer ViT +
// 2x2 spatial merger MLP on GPU inside bounded DeviceWorkspace scratch when
// VRAM headroom permits, and falls back cleanly to zero-VRAM host CPU execution
// under VRAM pressure without evicting pinned text weights.
class Qwen4Vision {
public:
    // Finds the unique mmproj*.gguf companion file in `root`, if present.
    static std::string find_mmproj(const char* root);

    Qwen4Vision(const std::string& mmproj_path, const std::atomic_bool* cancel);
    ~Qwen4Vision();
    Qwen4Vision(const Qwen4Vision&) = delete;
    Qwen4Vision& operator=(const Qwen4Vision&) = delete;

    void set_cancel(const std::atomic_bool& cancel);

    // Decodes a PNG image and returns [tokens * 2048] projected embeddings with
    // `grid_w` / `grid_h` set for 2D M-RoPE positioning.
    ImageSpan encode(
        std::span<const std::uint8_t> png_bytes,
        DenseCompute& compute,
        bool allow_gpu = true
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace kadan::text
