
#include <iostream>
#include <iomanip>
#include <cuda_runtime.h>
#include "CudaMemoryTransfer.h"
#include "interface/cudaMath.h"
#include <armadillo>

CudaMemoryTransfer* pCudaMemoryTransfer_ = nullptr;
CudaMath* pCudaMath_ = nullptr;




#define CHECK_CUDA(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA Error: "                       \
                      << cudaGetErrorString(err) << std::endl;\
            return -1;                                        \
        }                                                     \
    } while (0)


// 统一释放 GPU 内存
void freeDeviceMemory(void* ptr)
{
    if (ptr != nullptr)
    {
        cudaFree(ptr);
    }
}

int sync()
{
    CHECK_CUDA(cudaStreamSynchronize(pCudaMath_->getStream()));
    return 0;
}

int test_fft()
{
    constexpr int N = 16;

    arma::cx_fmat input(N, 1);
    arma::cx_fmat output(N, 1, arma::fill::zeros);
    float values[N] = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
        13, 14, 15, 16
    };

    for(int i=0;i<16;i++)
    {
        input(i,0) = values[i];
    }

    cufftComplex* d_input = nullptr;
    cufftComplex* d_output = nullptr;

    const size_t bytes = N * sizeof(cufftComplex);

    CHECK_CUDA(cudaMalloc(&d_input, bytes));
    CHECK_CUDA(cudaMalloc(&d_output, bytes));

    pCudaMath_->initializeFFT(N, 1);

    pCudaMemoryTransfer_->cp_to_gpu(d_input, input.memptr(), bytes);

    pCudaMath_->fft(d_input, d_output);

    pCudaMemoryTransfer_->cp_to_cpu(output.memptr(), d_output, bytes);

    sync();

    std::cout << std::fixed << std::setprecision(4);

    for (int i = 0; i < N; ++i)
    {
        std::cout
            << "X[" << i << "] = "
            << output(i, 0).real()
            << " + "
            << output(i, 0).imag()
            << "i\n";
    }

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}


int test_matrix()
{

    constexpr int M = 3;
    constexpr int N = 3;
    constexpr int K = 3;

    arma::fmat A(M, K);
    arma::fmat B(K, N);

    A << 1 << 2 << 3 << arma::endr
      << 4 << 5 << 6 << arma::endr
      << 7 << 8 << 9 << arma::endr;

    B << 9 << 8 << 7 << arma::endr
      << 6 << 5 << 4 << arma::endr
      << 3 << 2 << 1 << arma::endr;

    arma::fmat C_cpu = A * B;

    std::cout << "Matrix A:\n" << A << std::endl;
    std::cout << "Matrix B:\n" << B << std::endl;
    std::cout << "CPU Result:\n" << C_cpu << std::endl;


    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    const size_t bytesA = A.n_elem * sizeof(float);
    const size_t bytesB = B.n_elem * sizeof(float);
    const size_t bytesC = M * N * sizeof(float);

    cudaMalloc(reinterpret_cast<void**>(&d_A), bytesA);
    cudaMalloc(reinterpret_cast<void**>(&d_B), bytesB);
    cudaMalloc(reinterpret_cast<void**>(&d_C), bytesC);

    pCudaMemoryTransfer_->cp_to_gpu(d_A, A.memptr(), bytesA);
    pCudaMemoryTransfer_->cp_to_gpu(d_B, B.memptr(), bytesB);

    pCudaMath_->matrixMultiply(
        d_A,
        d_B,
        d_C,
        M,
        N,
        K
    );

    arma::fmat C_gpu(M, N);

    pCudaMemoryTransfer_->cp_to_cpu(
        C_gpu.memptr(),
        d_C,
        bytesC
    );

    sync();

    std::cout << "GPU Result:\n" << C_gpu << std::endl;

    float error = arma::abs(C_cpu - C_gpu).max();

    std::cout << "Max Error: " << error << std::endl;

    if (error < 1e-4f)
        std::cout << "Matrix Multiply Test Passed!" << std::endl;
    else
        std::cout << "Matrix Multiply Test Failed!" << std::endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;

}


// 测试矩阵加法
int testMatrixAdd(CudaMath& math)
{
    std::cout << "\n========== Matrix Add ==========\n";

    arma::fmat A = {
        {1, 2, 3},
        {4, 5, 6}
    };

    arma::fmat B = {
        {10, 20, 30},
        {40, 50, 60}
    };

    arma::fmat C(2, 3, arma::fill::zeros);

    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;

    size_t bytes = A.n_elem * sizeof(float);

    CHECK_CUDA(cudaMalloc(&d_A, bytes));
    CHECK_CUDA(cudaMalloc(&d_B, bytes));
    CHECK_CUDA(cudaMalloc(&d_C, bytes));

    CHECK_CUDA(cudaMemcpy(d_A, A.memptr(), bytes,
                         cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMemcpy(d_B, B.memptr(), bytes,
                         cudaMemcpyHostToDevice));

    math.matrixAdd(d_A, d_B, d_C, 2, 3);

    sync();

    CHECK_CUDA(cudaMemcpy(C.memptr(), d_C, bytes,
                         cudaMemcpyDeviceToHost));

    std::cout << "A:\n" << A;
    std::cout << "B:\n" << B;
    std::cout << "A + B:\n" << C;

    freeDeviceMemory(d_A);
    freeDeviceMemory(d_B);
    freeDeviceMemory(d_C);

    return 0;
}


// 测试矩阵转置
int testMatrixTranspose(CudaMath& math)
{
    std::cout << "\n========== Matrix Transpose ==========\n";

    arma::fmat A = {
        {1, 2, 3},
        {4, 5, 6}
    };

    arma::fmat T(3, 2, arma::fill::zeros);

    float *d_A = nullptr;
    float *d_T = nullptr;

    CHECK_CUDA(cudaMalloc(&d_A, A.n_elem * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_T, T.n_elem * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_A, A.memptr(),
                         A.n_elem * sizeof(float),
                         cudaMemcpyHostToDevice));

    math.matrixTranspose(d_A, d_T, 2, 3);

    sync();

    CHECK_CUDA(cudaMemcpy(T.memptr(), d_T,
                         T.n_elem * sizeof(float),
                         cudaMemcpyDeviceToHost));

    std::cout << "A:\n" << A;
    std::cout << "Transpose A:\n" << T;

    freeDeviceMemory(d_A);
    freeDeviceMemory(d_T);

    return 0;
}


// 测试向量点积
int testVectorDot(CudaMath& math)
{
    std::cout << "\n========== Vector Dot ==========\n";

    arma::fvec x = {1, 2, 3};
    arma::fvec y = {4, 5, 6};

    float result = 0.0f;

    float *d_x = nullptr;
    float *d_y = nullptr;
    float *d_result = nullptr;

    CHECK_CUDA(cudaMalloc(&d_x, x.n_elem * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, y.n_elem * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_result, sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_x, x.memptr(),
                         x.n_elem * sizeof(float),
                         cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMemcpy(d_y, y.memptr(),
                         y.n_elem * sizeof(float),
                         cudaMemcpyHostToDevice));

    math.vectorDot(d_x, d_y, d_result, x.n_elem);

    sync();

    CHECK_CUDA(cudaMemcpy(&result, d_result, sizeof(float),
                         cudaMemcpyDeviceToHost));

    std::cout << "x: " << x.t();
    std::cout << "y: " << y.t();
    std::cout << "Dot result: " << result << "\n";

    freeDeviceMemory(d_x);
    freeDeviceMemory(d_y);
    freeDeviceMemory(d_result);

    return 0;
}

// 测试线性方程组求解
int testLinearSystem(CudaMath& math)
{
    std::cout << "\n========== Linear System ==========\n";

    // 2x + y = 5
    // x + 3y = 7
    arma::fmat A = {
        {2, 1},
        {1, 3}
    };

    arma::fmat B = {
        {5},
        {7}
    };

    float *d_A = nullptr;
    float *d_B = nullptr;

    CHECK_CUDA(cudaMalloc(&d_A, A.n_elem * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_B, B.n_elem * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_A, A.memptr(),
                         A.n_elem * sizeof(float),
                         cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMemcpy(d_B, B.memptr(),
                         B.n_elem * sizeof(float),
                         cudaMemcpyHostToDevice));

    math.solveLinearSystem(d_A, d_B, 2);

    sync();

    CHECK_CUDA(cudaMemcpy(B.memptr(), d_B,
                         B.n_elem * sizeof(float),
                         cudaMemcpyDeviceToHost));

    std::cout << "Solution X:\n" << B;

    freeDeviceMemory(d_A);
    freeDeviceMemory(d_B);

    return 0;
}

// 测试特征值分解
int testEigenDecomposition(CudaMath& math)
{
    std::cout << "\n========== Eigen Decomposition ==========\n";

    arma::fmat A = {
        {2, 1},
        {1, 2}
    };

    arma::fvec eigenvalues(2);

    float *d_A = nullptr;
    float *d_eigenvalues = nullptr;

    CHECK_CUDA(cudaMalloc(&d_A, A.n_elem * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_eigenvalues,
                         eigenvalues.n_elem * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_A, A.memptr(),
                         A.n_elem * sizeof(float),
                         cudaMemcpyHostToDevice));

    math.eigenDecomposition(d_A, d_eigenvalues, 2);

    sync();

    CHECK_CUDA(cudaMemcpy(A.memptr(), d_A,
                         A.n_elem * sizeof(float),
                         cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaMemcpy(eigenvalues.memptr(), d_eigenvalues,
                         eigenvalues.n_elem * sizeof(float),
                         cudaMemcpyDeviceToHost));

    std::cout << "Eigenvalues:\n" << eigenvalues;
    std::cout << "Eigenvectors:\n" << A;

    freeDeviceMemory(d_A);
    freeDeviceMemory(d_eigenvalues);

    return 0;

}

// 测试奇异值分解
int testSVD(CudaMath& math)
{
    std::cout << "\n========== SVD ==========\n";

    arma::fmat A = {
        {1, 2},
        {3, 4},
        {5, 6}
    };

    int m = 3;
    int n = 2;
    int k = std::min(m, n);

    arma::fmat U(m, k);
    arma::fvec S(k);
    arma::fmat VT(k, n);

    float *d_A = nullptr;
    float *d_U = nullptr;
    float *d_S = nullptr;
    float *d_VT = nullptr;

    CHECK_CUDA(cudaMalloc(&d_A, A.n_elem * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_U, U.n_elem * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_S, S.n_elem * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_VT, VT.n_elem * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_A, A.memptr(),
                         A.n_elem * sizeof(float),
                         cudaMemcpyHostToDevice));

    math.svd(d_A, d_U, d_S, d_VT, m, n);

    sync();

    CHECK_CUDA(cudaMemcpy(U.memptr(), d_U,
                         U.n_elem * sizeof(float),
                         cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaMemcpy(S.memptr(), d_S,
                         S.n_elem * sizeof(float),
                         cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaMemcpy(VT.memptr(), d_VT,
                         VT.n_elem * sizeof(float),
                         cudaMemcpyDeviceToHost));

    std::cout << "U:\n" << U;
    std::cout << "Singular Values:\n" << S;
    std::cout << "VT:\n" << VT;

    arma::fmat Sigma(k, k, arma::fill::zeros);
    Sigma.diag() = S;

    arma::fmat reconstructed = U * Sigma * VT;

    std::cout << "Reconstructed A:\n" << reconstructed;
    std::cout << "Reconstruction error: "
              << arma::abs(A - reconstructed).max() << "\n";

    freeDeviceMemory(d_A);
    freeDeviceMemory(d_U);
    freeDeviceMemory(d_S);
    freeDeviceMemory(d_VT);

    return 0;

}


int main()
{

    CudaMath cudaMath;
    pCudaMath_ = &cudaMath;

    CudaMemoryTransfer cudaMemoryTransfer(pCudaMath_->getStream());
    pCudaMemoryTransfer_ = &cudaMemoryTransfer;

    
    // test_matrix();  // 测试矩阵乘法
    // testMatrixAdd(cudaMath);   // 测试矩阵加法
    // testMatrixTranspose(cudaMath); // 测试矩阵转置
    // testVectorDot(cudaMath);  // 测试向量点积
    // testLinearSystem(cudaMath);  // 测试线性方程求解
    // testEigenDecomposition(cudaMath);  // 测试特征值分解
    testSVD(cudaMath);  // 测试奇异值分解


    return 0;
}
