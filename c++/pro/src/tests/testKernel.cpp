#include "testKernel.h"
#include "testCommon.h"

// 测试核函数实现的向量逐元素乘法
void testVectorMultiply()
{
    int n = 10;

    arma::fvec A = arma::randu<arma::fvec>(n);
    arma::fvec B = arma::randu<arma::fvec>(n);

    arma::fvec C(n, arma::fill::zeros);
    arma::fvec C_cpu = A % B;

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    size_t bytes = n * sizeof(float);

    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, A.memptr(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.memptr(), bytes, cudaMemcpyHostToDevice);

    vectorMultiply(d_A, d_B, d_C, n);

    cudaError_t status = cudaDeviceSynchronize();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));

    cudaMemcpy(C.memptr(), d_C, bytes, cudaMemcpyDeviceToHost);

    std::cout << "\n========== Vector Multiply ==========\n";

    A.t().raw_print(std::cout, "Vector A:");
    B.t().raw_print(std::cout, "Vector B:");
    C.t().raw_print(std::cout, "GPU Result:");
    C_cpu.t().raw_print(std::cout, "CPU Result:");

    float error = arma::abs(C - C_cpu).max();

    std::cout << "Max Error: " << error << '\n';
    std::cout << (error < 1e-5f ? "PASS" : "FAIL") << '\n';

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

// 测试手写核函数的矩阵加法（一维索引）
int testKernalMatrixAdd()
{
    std::cout << "\n========== CUDA Matrix Add ==========\n";

    arma::fmat A = {
        {1, 2, 3},
        {4, 5, 6},
        {7, 8, 9}
    };

    arma::fmat B = {
        {9, 8, 7},
        {6, 5, 4},
        {3, 2, 1}
    };

    arma::fmat C_cpu = A + B;
    arma::fmat C_gpu(3, 3, arma::fill::zeros);

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    size_t bytes = A.n_elem * sizeof(float);

    CHECK_CUDA(cudaMalloc(&d_A, bytes));
    CHECK_CUDA(cudaMalloc(&d_B, bytes));
    CHECK_CUDA(cudaMalloc(&d_C, bytes));

    CHECK_CUDA(cudaMemcpy(d_A, A.memptr(), bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, B.memptr(), bytes, cudaMemcpyHostToDevice));

    matrixAdd(d_A, d_B, d_C, A.n_elem);

    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(C_gpu.memptr(), d_C, bytes, cudaMemcpyDeviceToHost));

    std::cout << "Matrix A:\n" << A;
    std::cout << "Matrix B:\n" << B;

    std::cout << "CPU Result:\n" << C_cpu;
    std::cout << "GPU Result:\n" << C_gpu;

    float error = arma::abs(C_cpu - C_gpu).max();

    std::cout << "Max Error: " << error << "\n";

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    if (error < 1e-6f)
    {
        std::cout << "Matrix Add Test PASSED!\n";
    }
    else
    {
        std::cout << "Matrix Add Test FAILED!\n";
    }

    return 0;
}

// 测试手写核函数的矩阵加法（二维索引）
int testKernalMatrixAdd2D()
{
    int rows = 10;
    int cols = 12;

    arma::fmat A = arma::randu<arma::fmat>(rows, cols);
    arma::fmat B = arma::randu<arma::fmat>(rows, cols);

    arma::fmat C(rows, cols, arma::fill::zeros);
    arma::fmat C_cpu = A + B;

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    size_t bytes = rows * cols * sizeof(float);

    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    // CPU -> GPU
    cudaMemcpy(d_A, A.memptr(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.memptr(), bytes, cudaMemcpyHostToDevice);

    matrixAdd2D(d_A, d_B, d_C, rows, cols);

    cudaDeviceSynchronize();

    cudaMemcpy(C.memptr(), d_C, bytes, cudaMemcpyDeviceToHost);

    float error = arma::abs(C - C_cpu).max();

    std::cout << "Matrix Add 2D Error: " << error << std::endl;

    if (error < 1e-5f)
        std::cout << "Matrix Add 2D: PASS" << std::endl;
    else
        std::cout << "Matrix Add 2D: FAIL" << std::endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    printMatrix("Matrix A", A);
    printMatrix("Matrix B", B);
    printMatrix("GPU Result C", C);
    printMatrix("CPU Result C_cpu", C_cpu);

    return 0;
}

// 测试手写核函数的二维矩阵转置
void testMatrixTranspose2D()
{
    int rows = 5;
    int cols = 3;

    arma::fmat A = arma::randu<arma::fmat>(rows, cols);

    arma::fmat B(cols, rows, arma::fill::zeros);
    arma::fmat B_cpu = A.t();

    float* d_A = nullptr;
    float* d_B = nullptr;

    size_t inputBytes = rows * cols * sizeof(float);
    size_t outputBytes = cols * rows * sizeof(float);

    cudaMalloc(&d_A, inputBytes);
    cudaMalloc(&d_B, outputBytes);

    cudaMemcpy(d_A, A.memptr(), inputBytes, cudaMemcpyHostToDevice);

    matrixTranspose2D(d_A, d_B, rows, cols);

    cudaError_t status = cudaDeviceSynchronize();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));

    cudaMemcpy(B.memptr(), d_B, outputBytes, cudaMemcpyDeviceToHost);

    std::cout << "\n========== Matrix Transpose ==========\n";

    printMatrix("Original A", A);
    printMatrix("GPU Transpose B", B);
    printMatrix("CPU Transpose B_cpu", B_cpu);

    float error = arma::abs(B - B_cpu).max();

    std::cout << "Max Error: " << error << '\n';
    std::cout << (error < 1e-5f ? "PASS" : "FAIL") << '\n';

    cudaFree(d_A);
    cudaFree(d_B);
}
