#include "cudaMath.h"


#include <stdexcept>
#include <string>

// CUDA Runtime 错误检查
static void checkCuda(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

// cuBLAS 错误检查
static void checkCublas(cublasStatus_t status)
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error("cuBLAS operation failed");
    }
}

// cuFFT 错误检查
static void checkCufft(cufftResult status)
{
    if (status != CUFFT_SUCCESS)
    {
        throw std::runtime_error("cuFFT operation failed");
    }
}

// cuSOLVER 错误检查
static void checkCusolver(cusolverStatus_t status)
{
    if (status != CUSOLVER_STATUS_SUCCESS)
    {
        throw std::runtime_error("cuSOLVER operation failed");
    }
}


CudaMath::CudaMath()
{

    try
    {
        // 1. 创建 Stream
        checkCuda(cudaStreamCreate(&m_stream));

        // 2. 创建 cuBLAS Handle
        checkCublas(cublasCreate(&m_blasHandle));

        // 3. cuBLAS 绑定 Stream
        checkCublas(cublasSetStream(m_blasHandle, m_stream));

        // 4. 创建 cuSOLVER Handle
        checkCusolver(cusolverDnCreate(&m_solverHandle));

        // 5. cuSOLVER 绑定 Stream
        checkCusolver(cusolverDnSetStream(m_solverHandle, m_stream));
    }
    catch (...)
    {
        // 构造失败时，释放已经成功创建的资源
        if (m_solverHandle)
            cusolverDnDestroy(m_solverHandle);

        if (m_blasHandle)
            cublasDestroy(m_blasHandle);

        if (m_stream)
            cudaStreamDestroy(m_stream);

        throw;
    }



}


CudaMath::~CudaMath()
{

    if (m_stream)
        cudaStreamSynchronize(m_stream);

    if (m_fftInitialized)
        cufftDestroy(m_fftPlan);

    if (m_solverHandle)
        cusolverDnDestroy(m_solverHandle);

    if (m_blasHandle)
        cublasDestroy(m_blasHandle);

    if (m_stream)
        cudaStreamDestroy(m_stream);

}


void CudaMath::initializeFFT(int fftSize, int batchSize)
{
    if (fftSize <= 0 || batchSize <= 0)
        throw std::invalid_argument("Invalid FFT size or batch size");

    // 先创建新 Plan，避免创建失败后丢失旧 Plan
    cufftHandle newPlan = 0;

    checkCufft(
        cufftPlan1d(
            &newPlan,
            fftSize,
            CUFFT_C2C,
            batchSize
        )
    );

    try
    {
        // 将 FFT Plan 绑定到当前 Stream
        checkCufft(cufftSetStream(newPlan, m_stream));
    }
    catch (...)
    {
        cufftDestroy(newPlan);
        throw;
    }

    // 替换旧 Plan
    if (m_fftInitialized)
    {
        checkCuda(cudaStreamSynchronize(m_stream));
        cufftDestroy(m_fftPlan);
    }

    m_fftPlan = newPlan;
    m_fftInitialized = true;
}


void CudaMath::fft(
    cufftComplex* input,
    cufftComplex* output)
{
    if (!m_fftInitialized)
        throw std::runtime_error("FFT Plan has not been initialized");

    checkCufft(
        cufftExecC2C(
            m_fftPlan,
            input,
            output,
            CUFFT_FORWARD
        )
    );
}

void CudaMath::inverseFFT(
    cufftComplex* input,
    cufftComplex* output)
{
    if (!m_fftInitialized)
        throw std::runtime_error("FFT Plan has not been initialized");

    checkCufft(
        cufftExecC2C(
            m_fftPlan,
            input,
            output,
            CUFFT_INVERSE
        )
    );
}


void CudaMath::matrixMultiply(
        const float* A,
        const float* B,
        float* C,
        int M,
        int N,
        int K
    )
    {

    }