#include "testMemoryAccess.h"
#include "../interface/memoryAccess.h"

#include <cuda_runtime.h>

#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>

void testGlobalMemoryAccess()
{
    const int n = 1024 * 1024;
    const int stride = 32;
    const int blockSize = 256;

    // 输入数组长度
    const size_t inputSize = static_cast<size_t>(n) * stride;

    // Host 内存
    std::vector<float> h_input(inputSize, 1.0f);
    std::vector<float> h_output(n, 0.0f);

    // Device 内存
    float* d_input = nullptr;
    float* d_output = nullptr;

    cudaMalloc(&d_input, inputSize * sizeof(float));
    cudaMalloc(&d_output, n * sizeof(float));

    cudaMemcpy(
        d_input,
        h_input.data(),
        inputSize * sizeof(float),
        cudaMemcpyHostToDevice);

    // 创建 CUDA Event
    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    constexpr int repeat = 100;

    std::cout << "\n========== Global Memory Test ==========\n";
    std::cout << "Array Size: " << n << '\n';
    std::cout << "Stride: " << stride << '\n';

    // 连续访问测试
    cudaEventRecord(start);

    for (int i = 0; i < repeat; ++i)
    {
        sequentialAccess(d_input, d_output, n);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float sequentialTime = 0.0f;
    cudaEventElapsedTime(&sequentialTime, start, stop);

    // 跨步访问测试
    cudaEventRecord(start);

    for (int i = 0; i < repeat; ++i)
    {
        stridedAccess(d_input, d_output, n, stride);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float stridedTime = 0.0f;
    cudaEventElapsedTime(&stridedTime, start, stop);

    // 计算结果拷贝回来
    cudaMemcpy(
        h_output.data(),
        d_output,
        n * sizeof(float),
        cudaMemcpyDeviceToHost);

    // 检查结果
    bool correct = true;

    for (int i = 0; i < n; ++i)
    {
        if (std::abs(h_output[i] - 2.0f) > 1e-5f)
        {
            correct = false;
            break;
        }
    }

    // 计算带宽
    // 每个元素读取 4 字节，写入 4 字节
    const double bytes = static_cast<double>(n) *
                         sizeof(float) * 2.0;

    const double sequentialBandwidth =
        bytes * repeat / (sequentialTime * 1e6);

    const double stridedBandwidth =
        bytes * repeat / (stridedTime * 1e6);

    std::cout << std::fixed << std::setprecision(3);

    std::cout << "\n[Sequential Access]\n";
    std::cout << "Time: "
              << sequentialTime / repeat << " ms\n";
    std::cout << "Bandwidth: "
              << sequentialBandwidth << " GB/s\n";

    std::cout << "\n[Strided Access]\n";
    std::cout << "Time: "
              << stridedTime / repeat << " ms\n";
    std::cout << "Bandwidth: "
              << stridedBandwidth << " GB/s\n";

    std::cout << "\nResult: "
              << (correct ? "PASS" : "FAIL") << '\n';

    // 释放资源
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_input);
    cudaFree(d_output);
}

