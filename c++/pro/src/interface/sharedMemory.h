#pragma once

#include <cuda_runtime.h>

// 普通 Global Memory 矩阵乘法
// A: M x K
// B: K x N
// C: M x N
cudaError_t matrixMultiplyGlobal(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr
);

// Shared Memory Tiling 矩阵乘法
cudaError_t matrixMultiplyShared(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr
);
