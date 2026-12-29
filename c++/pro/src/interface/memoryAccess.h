#pragma once

#include <cuda_runtime.h>

// 连续访问
cudaError_t sequentialAccess(
    const float* d_input,
    float* d_output,
    int n,
    cudaStream_t stream = nullptr
);

// 跨步访问
cudaError_t stridedAccess(
    const float* d_input,
    float* d_output,
    int n,
    int stride,
    cudaStream_t stream = nullptr
);

