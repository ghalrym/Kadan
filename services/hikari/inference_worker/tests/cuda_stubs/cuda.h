#pragma once
// Minimal CUDA driver API declarations used only by cuda-telemetry-tests
// when built without KADAN_ENABLE_CUDA (all symbols are faked in the test).

#define CUDAAPI

enum CUresult {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_INVALID_HANDLE = 400,
    CUDA_ERROR_NOT_READY = 600,
};

enum CUevent_flags {
    CU_EVENT_DEFAULT = 0,
};

typedef int CUdevice;
typedef struct CUctx_st* CUcontext;
typedef struct CUevent_st* CUevent;
typedef struct CUstream_st* CUstream;

extern "C" {
CUresult CUDAAPI cuCtxGetCurrent(CUcontext* context);
CUresult CUDAAPI cuCtxGetDevice(CUdevice* device);
CUresult CUDAAPI cuEventCreate(CUevent* event, unsigned int flags);
CUresult CUDAAPI cuEventRecord(CUevent event, CUstream stream);
CUresult CUDAAPI cuEventQuery(CUevent event);
CUresult CUDAAPI cuEventElapsedTime(float* milliseconds, CUevent start, CUevent end);
CUresult CUDAAPI cuEventDestroy(CUevent event);
}
