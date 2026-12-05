# macOS Apple Silicon (Metal) worker builds

The arm64 macOS native worker runs all four Hikari workloads (`llm`, `speech`, `tts`, and `image`) on Metal using Apple Silicon unified memory, feeding the existing Tauri desktop supervisor. User behavior is described in [Install and use](../../user-expectations/install-and-use.md).

## Architecture

- **GPU discovery and unified memory**: `src/metal/metal_device.mm` queries `MTLCopyAllDevices()` / `MTLCreateSystemDefaultDevice()`, reports each Metal device with its `recommendedMaxWorkingSetSize` and `currentAllocatedSize`, and sets `unified_memory: true` in machine telemetry. Hikari's `MemoryScheduler` (`services/hikari/api/services/memory_scheduler.py`) accounts for unified-memory machines from one shared physical pool so RAM and Metal allocations are not double-counted while leaving discrete CUDA machines unchanged.
- **DenseCompute backend**: `src/metal/metal_compute.mm` implements `DenseCompute` for Inkling 2 Mini, Qwen 4 35B (text, vision, and Decisions), Qwen3-ASR 1.7B, and Qwen3-TTS 1.7B. Packed GGUF decode projections execute directly in Metal Shading Language kernels (`src/metal/metal_kernels.metal`) with batched single-command-buffer submission; multi-row prefill projections use `MPSMatrixMultiplication` with bounded tiled dequantization.
- **Image generation backend**: `src/metal/flux2_metal.mm` and `src/metal/flux2_kernels.metal` implement the `kadan::image::gpu` interface (`src/cuda/flux2_cuda.hpp`) for FLUX.2 Klein 4B using Metal compute kernels and `MPSMatrixMultiplication`.
- **Runtime shader compilation**: `.metal` sources are embedded at build time via `src/metal/embed_metal.cmake` and compiled on device initialization with `[MTLDevice newLibraryWithSource:options:error:]`, so shipped `Kadan.app` bundles do not require Xcode or the Metal Toolchain CLI on user machines.
- **ARM64 CPU fallback**: `third_party/ggml/src/ggml-cpu/arch/arm/quants.c` provides ARM64 NEON/dot-product host kernels for host-resident MoE experts and CPU fallback paths.

## Maintainer build

Install Homebrew dependencies:

```sh
brew install cmake ninja nlohmann-json libarchive libpng icu4c openssl@3 pcre2
```

Build and run the unit test suite (no inference runs):

```sh
cmake -S services/hikari/inference_worker -B build/kadan-worker-mac -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON \
  -DKADAN_ENABLE_CUDA=OFF \
  -DKADAN_ENABLE_METAL=ON \
  -DKADAN_ENABLE_TTS_WORKER=ON \
  -DKADAN_ENABLE_IMAGE_GENERATION=ON
cmake --build build/kadan-worker-mac --parallel
ctest --test-dir build/kadan-worker-mac --output-on-failure
```

Stage the complete desktop runtime (relocating bundled `.dylib` install names to `@rpath` and ad-hoc signing for distribution):

```sh
bash scripts/bundle-kadan-runtime.sh
```
