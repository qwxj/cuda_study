#include "testSharedMemory.h"
#include "../interface/sharedMemory.h"

#include <cuda_runtime.h>

#include <iostream>
#include <vector>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#include <string>

static void checkCuda(
    cudaError_t status,
    const char* message)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string(message) + ": " +
            cudaGetErrorString(status)
        );
    }
}



void testSharedMemory()
{
    const std::vector<int> sizes = {
        256, 512, 1024, 2048
    };

    const int repeat = 5;

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    try
    {
        checkCuda(cudaEventCreate(&start), "Create start event");
        checkCuda(cudaEventCreate(&stop), "Create stop event");

        std::cout << "\n========== Shared Memory Benchmark ==========\n";

        for (int size : sizes)
        {
            const int M = size;
            const int N = size;
            const int K = size;

            const size_t count =
                static_cast<size_t>(size) * size;

            const size_t bytes = count * sizeof(float);

            std::vector<float> h_A(count);
            std::vector<float> h_B(count);
            std::vector<float> h_C_Global(count);
            std::vector<float> h_C_Shared(count);

            // 初始化数据，列主序
            for (size_t i = 0; i < count; ++i)
            {
                h_A[i] = static_cast<float>(i % 17) / 17.0f;
                h_B[i] = static_cast<float>(i % 13) / 13.0f;
            }

            checkCuda(cudaMalloc(&d_A, bytes), "Malloc A");
            checkCuda(cudaMalloc(&d_B, bytes), "Malloc B");
            checkCuda(cudaMalloc(&d_C, bytes), "Malloc C");

            checkCuda(
                cudaMemcpy(d_A, h_A.data(), bytes,
                           cudaMemcpyHostToDevice),
                "Copy A"
            );

            checkCuda(
                cudaMemcpy(d_B, h_B.data(), bytes,
                           cudaMemcpyHostToDevice),
                "Copy B"
            );

            // 预热
            checkCuda(
                matrixMultiplyGlobal(d_A, d_B, d_C, M, N, K),
                "Global warmup"
            );

            checkCuda(
                matrixMultiplyShared(d_A, d_B, d_C, M, N, K),
                "Shared warmup"
            );

            checkCuda(cudaDeviceSynchronize(), "Warmup synchronize");

            float globalTime = 0.0f;
            float sharedTime = 0.0f;

            // Global Memory 计时
            checkCuda(cudaEventRecord(start), "Record start");

            for (int i = 0; i < repeat; ++i)
            {
                checkCuda(
                    matrixMultiplyGlobal(
                        d_A, d_B, d_C, M, N, K),
                    "Global kernel"
                );
            }

            checkCuda(cudaEventRecord(stop), "Record stop");
            checkCuda(cudaEventSynchronize(stop), "Wait global");

            checkCuda(
                cudaEventElapsedTime(&globalTime, start, stop),
                "Global elapsed time"
            );

            // Shared Memory 计时
            checkCuda(cudaEventRecord(start), "Record start");

            for (int i = 0; i < repeat; ++i)
            {
                checkCuda(
                    matrixMultiplyShared(
                        d_A, d_B, d_C, M, N, K),
                    "Shared kernel"
                );
            }

            checkCuda(cudaEventRecord(stop), "Record stop");
            checkCuda(cudaEventSynchronize(stop), "Wait shared");

            checkCuda(
                cudaEventElapsedTime(&sharedTime, start, stop),
                "Shared elapsed time"
            );

            // 取回 Global Memory 结果
            checkCuda(
                matrixMultiplyGlobal(d_A, d_B, d_C, M, N, K),
                "Global result"
            );

            checkCuda(
                cudaMemcpy(
                    h_C_Global.data(),
                    d_C,
                    bytes,
                    cudaMemcpyDeviceToHost),
                "Copy global result"
            );

            // 取回 Shared Memory 结果
            checkCuda(
                matrixMultiplyShared(d_A, d_B, d_C, M, N, K),
                "Shared result"
            );

            checkCuda(
                cudaMemcpy(
                    h_C_Shared.data(),
                    d_C,
                    bytes,
                    cudaMemcpyDeviceToHost),
                "Copy shared result"
            );

            // 正确性检查
            bool correct = true;
            float maxError = 0.0f;

            for (size_t i = 0; i < count; ++i)
            {
                float error = std::abs(
                    h_C_Global[i] - h_C_Shared[i]);

                maxError = std::max(maxError, error);

                if (error > 1e-3f)
                {
                    correct = false;
                }
            }

            // 计算 GFLOPS
            const double flops =
                2.0 * M * N * K * repeat;

            const double globalGflops =
                flops / (globalTime * 1e6);

            const double sharedGflops =
                flops / (sharedTime * 1e6);

            std::cout << std::fixed << std::setprecision(3);

            std::cout << "\nMatrix: "
                      << M << " x " << N << '\n';

            std::cout << "Global Memory:\n";
            std::cout << "  Time: "
                      << globalTime / repeat << " ms\n";
            std::cout << "  Performance: "
                      << globalGflops << " GFLOPS\n";

            std::cout << "Shared Memory:\n";
            std::cout << "  Time: "
                      << sharedTime / repeat << " ms\n";
            std::cout << "  Performance: "
                      << sharedGflops << " GFLOPS\n";

            std::cout << "Speedup: "
                      << globalTime / sharedTime << "x\n";

            std::cout << "Max Error: "
                      << maxError << '\n';

            std::cout << "Correct: "
                      << (correct ? "PASS" : "FAIL") << '\n';

            cudaFree(d_A);
            cudaFree(d_B);
            cudaFree(d_C);

            d_A = nullptr;
            d_B = nullptr;
            d_C = nullptr;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "Test failed: " << e.what() << '\n';
    }

    if (d_A) cudaFree(d_A);
    if (d_B) cudaFree(d_B);
    if (d_C) cudaFree(d_C);

    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);

    std::cout << "\n=============================================\n";

}

