#include "sharedMemory.h"

constexpr int TILE_SIZE = 16;
// 普通矩阵乘法
__global__ void matrixMultiplyGlobalKernel(const float* A, const float* B,float* C,int M,int N,int K)
{
    int col = threadIdx.x + blockIdx.x* blockDim.x;
    int row = threadIdx.y + blockIdx.y* blockDim.y;

    if(row < M && col <N)
    {
        float sum = 0.0f;
        for(int k=0;k<K;k++)
        {
            // 列优先
            float a = A[k*M+row];
            float b = B[col * K + k];
            sum += a*b;
        }
        C[col * M + row] = sum;

    }

}


// 用上共享内存的矩阵乘法
__global__ void matrixMultiplySharedKernel(const float* A, const float* B,float* C,int M,int N, int K)
{
    int row = threadIdx.x + blockIdx.x * TILE_SIZE;
    int col = threadIdx.y+blockIdx.y * TILE_SIZE;

    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    float sum = 0.0f;

    int tileCount = (K + TILE_SIZE - 1) / TILE_SIZE;

    for(int i=0;i<tileCount;++i)
    {
        int ak = i*TILE_SIZE + threadIdx.y;
        int bk = i*TILE_SIZE + threadIdx.x;

        if(row < M && ak < K)
        {
            tileA[threadIdx.y][threadIdx.x] = A[ak * M + row];
        }
        else
        {
            tileA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if(bk < K && col < N)
        {
            tileB[threadIdx.y][threadIdx.x] = B[col*K + bk];
        }
        else
        {
            tileB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // 使用 Shared Memory 中的数据计算
        #pragma unroll
        for (int j = 0; j < TILE_SIZE; ++j)
        {
            sum += tileA[j][threadIdx.x] * tileB[threadIdx.y][j];
        }

        // 等待所有线程完成读取，再加载下一块
        __syncthreads();

        if (row < M && col < N)
        {
            C[col * M + row] = sum;
        }

    }


}


// ======================================================
// Host 端接口
// ======================================================
cudaError_t matrixMultiplyGlobal(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int M,
    int N,
    int K,
    cudaStream_t stream)
{
    if (!d_A || !d_B || !d_C ||
        M <= 0 || N <= 0 || K <= 0)
    {
        return cudaErrorInvalidValue;
    }

    dim3 block(TILE_SIZE, TILE_SIZE);

    dim3 grid(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE
    );

    matrixMultiplyGlobalKernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, M, N, K
    );

    return cudaGetLastError();
    
}


cudaError_t matrixMultiplyShared(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int M,
    int N,
    int K,
    cudaStream_t stream)
{
    if (!d_A || !d_B || !d_C ||
        M <= 0 || N <= 0 || K <= 0)
    {
        return cudaErrorInvalidValue;
    }

    dim3 block(TILE_SIZE, TILE_SIZE);

    dim3 grid(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (M + TILE_SIZE - 1) / TILE_SIZE
    );

    matrixMultiplySharedKernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, M, N, K
    );


    return cudaGetLastError();


}