#include "matrixKernal.h"

#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>


__global__ void matrixAddKernel(const float* a, const float* b, float* c, int n)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx <n)
    {
        c[idx] = a[idx] + b[idx];
    }

}

__global__ void matrixAdd2DKernel(const float* a, const float* b, float* c, int rows, int cols)
{
    int col = threadIdx.x + blockIdx.x * blockDim.x;
    int row = threadIdx.y + blockIdx.y * blockDim.y;

    if(row < rows && col < cols)
    {
        int idx = row + col * rows;

        c[idx] = a[idx] + b[idx];
    }

}


// 向量逐元素乘法 Kernel
__global__ void vectorMultiplyKernel(
    const float* A,
    const float* B,
    float* C,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        C[idx] = A[idx] * B[idx];
    }
}


// 二维矩阵转置 Kernel
__global__ void matrixTranspose2DKernel(
    const float* A,
    float* B,
    int rows,
    int cols)
{
    // x 方向对应原矩阵的 row
    // y 方向对应原矩阵的 col
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols)
    {
        // 原矩阵 A(row, col)，列主序
        int inputIdx = col * rows + row;

        // 转置矩阵 B(col, row)，尺寸为 cols × rows
        // 列主序
        int outputIdx = row * cols + col;

        B[outputIdx] = A[inputIdx];
    }
}



void matrixAdd(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int n)
{
    int threadsPerBlock = 256;

    int blocksPerGrid =
        (n + threadsPerBlock - 1) / threadsPerBlock;

    matrixAddKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_A,
        d_B,
        d_C,
        n
    );

    // 检查 Kernel 启动错误
    cudaError_t status = cudaGetLastError();

    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }

}


void matrixAdd2D(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int rows,
    int cols)
{
    if (rows <= 0 || cols <= 0)
        throw std::invalid_argument("Matrix dimensions must be positive");

    // 每个 Block 使用 16 × 16 个线程
    dim3 threadsPerBlock(16, 16);

    // 根据矩阵尺寸计算 Grid
    dim3 blocksPerGrid(
        (cols + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (rows + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    // 启动 Kernel
    matrixAdd2DKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_A,
        d_B,
        d_C,
        rows,
        cols
    );

    // 检查 Kernel 启动错误
    cudaError_t status = cudaGetLastError();

    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}


// 对外接口
void vectorMultiply(const float* d_A,const float* d_B, float* d_C,int n)
{
    if (n <= 0)
        throw std::invalid_argument("Vector size must be positive");

    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    vectorMultiplyKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_A, d_B, d_C, n
    );

    cudaError_t status = cudaGetLastError();

    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}


// 对外接口
void matrixTranspose2D(const float* d_A, float* d_B,int rows,int cols)
{
    if (rows <= 0 || cols <= 0)
        throw std::invalid_argument("Matrix dimensions must be positive");

    dim3 threadsPerBlock(16, 16);

    dim3 blocksPerGrid(
        (rows + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (cols + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    matrixTranspose2DKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_A, d_B, rows, cols
    );

    cudaError_t status = cudaGetLastError();

    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}