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
        const float alpha = 1.0f;
    const float beta = 0.0f;

    checkCublas(
        cublasSgemm(
            m_blasHandle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            M,
            N,
            K,
            &alpha,
            A,
            M,
            B,
            K,
            &beta,
            C,
            M
        )
    );

}


// 矩阵加法
void CudaMath::matrixAdd(
    const float* A,
    const float* B,
    float* C,
    int rows,
    int cols,
    float alpha,
    float beta)
{
    checkCublas(cublasSgeam(
        m_blasHandle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        rows,
        cols,
        &alpha,
        A,
        rows,
        &beta,
        B,
        rows,
        C,
        rows
    ));
}


// 矩阵转置
void CudaMath::matrixTranspose(
    const float* A,
    float* C,
    int rows,
    int cols)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;

    checkCublas(cublasSgeam(
        m_blasHandle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        cols,
        rows,
        &alpha,
        A,
        rows,
        &beta,
        A,
        cols,
        C,
        cols
    ));
}



// 向量点积
void CudaMath::vectorDot(
    const float* x,
    const float* y,
    float* result,
    int n)
{
    checkCublas(cublasSdot(
        m_blasHandle,
        n,
        x,
        1,
        y,
        1,
        result
    ));
}


// 求解方程组
void CudaMath::solveLinearSystem(
    float* A,
    float* B,
    int n,
    int nrhs)
{
    int workspaceSize = 0;
    int* devInfo = nullptr;
    int* pivots = nullptr;
    float* workspace = nullptr;

    checkCusolver(cusolverDnSgetrf_bufferSize(
        m_solverHandle,
        n,
        n,
        A,
        n,
        &workspaceSize
    ));

    checkCuda(cudaMalloc(
        reinterpret_cast<void**>(&workspace),
        workspaceSize * sizeof(float)
    ));

    checkCuda(cudaMalloc(
        reinterpret_cast<void**>(&pivots),
        n * sizeof(int)
    ));

    checkCuda(cudaMalloc(
        reinterpret_cast<void**>(&devInfo),
        sizeof(int)
    ));

    // 第一步：LU 分解
    checkCusolver(cusolverDnSgetrf(
        m_solverHandle,
        n,
        n,
        A,
        n,
        workspace,
        pivots,
        devInfo
    ));

    // 检查 LU 分解是否成功
    int info = 0;

    checkCuda(cudaMemcpy(
        &info,
        devInfo,
        sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    if (info != 0)
    {
        cudaFree(workspace);
        cudaFree(pivots);
        cudaFree(devInfo);

        throw std::runtime_error("LU decomposition failed");
    }

    // 第二步：利用 LU 分解结果求解 AX = B
    checkCusolver(cusolverDnSgetrs(
        m_solverHandle,
        CUBLAS_OP_N,
        n,
        nrhs,
        A,
        n,
        pivots,
        B,
        n,
        devInfo
    ));

    checkCuda(cudaMemcpy(
        &info,
        devInfo,
        sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    cudaFree(workspace);
    cudaFree(pivots);
    cudaFree(devInfo);

    if (info != 0)
    {
        throw std::runtime_error("Linear system solve failed");
    }
}


// 特征值分解
void CudaMath::eigenDecomposition(
    float* A,
    float* eigenvalues,
    int n)
{
    int workspaceSize = 0;
    int* devInfo = nullptr;
    float* workspace = nullptr;

    checkCusolver(cusolverDnSsyevd_bufferSize(
        m_solverHandle,
        CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_UPPER,
        n,
        A,
        n,
        eigenvalues,
        &workspaceSize
    ));

    checkCuda(cudaMalloc(
        reinterpret_cast<void**>(&workspace),
        workspaceSize * sizeof(float)
    ));

    checkCuda(cudaMalloc(
        reinterpret_cast<void**>(&devInfo),
        sizeof(int)
    ));

    checkCusolver(cusolverDnSsyevd(
        m_solverHandle,
        CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_UPPER,
        n,
        A,
        n,
        eigenvalues,
        workspace,
        workspaceSize,
        devInfo
    ));

    int info = 0;

    checkCuda(cudaMemcpy(
        &info,
        devInfo,
        sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    cudaFree(workspace);
    cudaFree(devInfo);

    if (info != 0)
    {
        throw std::runtime_error("Eigen decomposition failed");
    }
}



// 奇异值分解
void CudaMath::svd(
    float* A,
    float* U,
    float* S,
    float* VT,
    int m,
    int n)
{
    int minMN = std::min(m, n);

    int workspaceSize = 0;
    int* devInfo = nullptr;
    float* workspace = nullptr;

    checkCusolver(cusolverDnSgesvd_bufferSize(
        m_solverHandle,
        m,
        n,
        &workspaceSize
    ));

    checkCuda(cudaMalloc(
        reinterpret_cast<void**>(&workspace),
        workspaceSize * sizeof(float)
    ));

    checkCuda(cudaMalloc(
        reinterpret_cast<void**>(&devInfo),
        sizeof(int)
    ));

    checkCusolver(cusolverDnSgesvd(
        m_solverHandle,
        'S',
        'S',
        m,
        n,
        A,
        m,
        S,
        U,
        m,
        VT,
        minMN,
        workspace,
        workspaceSize,
        nullptr,       // rwork
        devInfo
    ));

    int info = 0;

    checkCuda(cudaMemcpy(
        &info,
        devInfo,
        sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    cudaFree(workspace);
    cudaFree(devInfo);

    if (info != 0)
    {
        throw std::runtime_error("SVD failed");
    }
}


cudaStream_t CudaMath::getStream() const
{
    return m_stream;
}