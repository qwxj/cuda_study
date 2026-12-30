#include "testFp32Compute.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>

#define CHECK_CUDA(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            std::cerr << "CUDA Error: "                       \
                      << cudaGetErrorString(err) << '\n';     \
            return;                                           \
        }                                                     \
    } while (0)

#define CHECK_CUBLAS(call)                                    \
    do {                                                      \
        cublasStatus_t status = (call);                       \
        if (status != CUBLAS_STATUS_SUCCESS) {                \
            std::cerr << "cuBLAS Error: "                     \
                      << static_cast<int>(status) << '\n';    \
            return;                                           \
        }                                                     \
    } while (0)

void testFp32Compute()
{
    // 测试不同矩阵规模
    const std::vector<int> sizes = {
        512,
        1024,
        2048,
        3072
    };

    cublasHandle_t handle;

    CHECK_CUBLAS(cublasCreate(&handle));

    cudaEvent_t start, stop;

    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    std::cout << "\n========== FP32 SGEMM Benchmark ==========\n";

    std::cout << std::fixed << std::setprecision(3);

    for (int N : sizes)
    {
        size_t bytes = static_cast<size_t>(N) * N * sizeof(float);

        float* d_A = nullptr;
        float* d_B = nullptr;
        float* d_C = nullptr;

        CHECK_CUDA(cudaMalloc(&d_A, bytes));
        CHECK_CUDA(cudaMalloc(&d_B, bytes));
        CHECK_CUDA(cudaMalloc(&d_C, bytes));

        // 初始化矩阵
        CHECK_CUDA(cudaMemset(d_A, 0, bytes));
        CHECK_CUDA(cudaMemset(d_B, 0, bytes));
        CHECK_CUDA(cudaMemset(d_C, 0, bytes));

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // 预热
        CHECK_CUBLAS(cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N, N, N,
            &alpha,
            d_A, N,
            d_B, N,
            &beta,
            d_C, N
        ));

        CHECK_CUDA(cudaDeviceSynchronize());

        // 正式计时
        const int repeat = 10;

        CHECK_CUDA(cudaEventRecord(start));

        for (int i = 0; i < repeat; ++i)
        {
            CHECK_CUBLAS(cublasSgemm(
                handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                N, N, N,
                &alpha,
                d_A, N,
                d_B, N,
                &beta,
                d_C, N
            ));
        }

        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float elapsedMs = 0.0f;

        CHECK_CUDA(cudaEventElapsedTime(
            &elapsedMs, start, stop
        ));

        double flops =
            2.0 * N * N * N * repeat;

        double gflops =
            flops / (elapsedMs * 1e6);

        std::cout << "\nMatrix Size: "
                  << N << " x " << N << '\n';

        std::cout << "Average Time: "
                  << elapsedMs / repeat << " ms\n";

        std::cout << "Performance: "
                  << gflops << " GFLOPS\n";

        // 释放当前矩阵
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cublasDestroy(handle);

    std::cout << "\n=========================================\n";
}

