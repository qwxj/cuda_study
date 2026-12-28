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