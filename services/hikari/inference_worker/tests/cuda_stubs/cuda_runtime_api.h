#pragma once
// Minimal CUDA runtime API declarations used only by cuda-telemetry-tests
// when built without KADAN_ENABLE_CUDA (all symbols are faked in the test).

#include <cstddef>
#include <cstdint>

#define CUDARTAPI

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};

typedef struct CUstream_st* cudaStream_t;

inline const auto cudaStreamLegacy = reinterpret_cast<cudaStream_t>(std::uintptr_t{1});

extern "C" {
cudaError_t CUDARTAPI
cudaMemcpy(void* dst, const void* src, std::size_t count, cudaMemcpyKind kind);
cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream);
cudaError_t CUDARTAPI cudaSetDevice(int device);
}
