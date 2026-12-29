#include "memoryAccess.h"

constexpr int BLOCK_SIZE = 256;

// 连续访问
__global__ void sequentialAccessKernel(
    const float* input,
    float* output,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        output[idx] = input[idx] * 2.0f;
    }
}

// 跨步访问
__global__ void stridedAccessKernel(
    const float* input,
    float* output,
    int n,
    int stride)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        int inputIdx = idx * stride;

        output[idx] = input[inputIdx] * 2.0f;
    }
}

// Host 端调用接口
cudaError_t sequentialAccess(
    const float* d_input,
    float* d_output,
    int n,
    cudaStream_t stream)
{
    int gridSize = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    sequentialAccessKernel<<<gridSize, BLOCK_SIZE, 0, stream>>>(
        d_input, d_output, n);

    return cudaGetLastError();
}

cudaError_t stridedAccess(
    const float* d_input,
    float* d_output,
    int n,
    int stride,
    cudaStream_t stream)
{
    if (stride <= 0)
        return cudaErrorInvalidValue;

    int gridSize = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    stridedAccessKernel<<<gridSize, BLOCK_SIZE, 0, stream>>>(
        d_input, d_output, n, stride);

    return cudaGetLastError();
}

