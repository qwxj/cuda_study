#pragma once


#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cufft.h>
#include <cusolverDn.h>

class CudaMath
{
public:
    CudaMath();
    ~CudaMath();


    CudaMath(const CudaMath&) = delete;
    CudaMath& operator=(const CudaMath&) = delete;

    // 矩阵乘法：C = A * B
    void matrixMultiply(
        const float* A,
        const float* B,
        float* C,
        int M,
        int N,
        int K
    );


    // 初始化 FFT Plan
    void initializeFFT(int fftSize, int batchSize = 1);

    // FFT
    void fft(
        cufftComplex* input,
        cufftComplex* output
    );

    // 逆 FFT
    void inverseFFT(
        cufftComplex* input,
        cufftComplex* output
    );

    // 矩阵加法：C = alpha * A + beta * B
    void matrixAdd(
        const float* A,
        const float* B,
        float* C,
        int rows,
        int cols,
        float alpha = 1.0f,
        float beta = 1.0f
    );

    // 矩阵转置：C = A^T
    // A: rows × cols
    // C: cols × rows
    void matrixTranspose(
        const float* A,
        float* C,
        int rows,
        int cols
    );


    // 向量点积：result = x · y
    void vectorDot(
        const float* x,
        const float* y,
        float* result,
        int n
    );

    // 求解线性方程组：A * X = B
    // A: n × n，B: n × nrhs，X: n × nrhs
    // 注意：A 和 B 都会被覆盖，B 最终保存解 X
    void solveLinearSystem(
        float* A,
        float* B,
        int n,
        int nrhs = 1
    );


    // 实对称矩阵特征值分解
    // A: n × n，必须是实对称矩阵
    // A 最终保存特征向量，eigenvalues 保存特征值
    void eigenDecomposition(
        float* A,
        float* eigenvalues,
        int n
    );


    // 奇异值分解：A = U * S * VT
    // A: m × n
    // U: m × min(m,n)
    // S: min(m,n) 个奇异值
    // VT: min(m,n) × n
    // A 会被覆盖
    void svd(
        float* A,
        float* U,
        float* S,
        float* VT,
        int m,
        int n
    );


    cudaStream_t getStream() const;

private:

    // CUDA Stream
    cudaStream_t m_stream = nullptr;

    // cuBLAS Handle
    cublasHandle_t m_blasHandle = nullptr;

    // cuFFT Plan
    cufftHandle m_fftPlan = 0;
    bool m_fftInitialized = false;

    // cuSOLVER Handle
    cusolverDnHandle_t m_solverHandle = nullptr;


};