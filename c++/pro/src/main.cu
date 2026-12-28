
#include <iostream>
#include <cuda_runtime.h>

// GPU Kernel
__global__ void helloCUDA()
{
    int tid = threadIdx.x;

    printf("Hello CUDA! Thread ID: %d\n", tid);
}

int main()
{
    int deviceCount = 0;

    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    if (err != cudaSuccess || deviceCount == 0)
    {
        std::cerr << "CUDA device unavailable: "
                  << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    cudaDeviceProp prop{};

    cudaGetDeviceProperties(&prop, 0);

    std::cout << "GPU: " << prop.name << std::endl;

    std::cout << "Compute Capability: "
              << prop.major << "."
              << prop.minor << std::endl;

    // 启动 GPU Kernel
    helloCUDA<<<1, 5>>>();

    // 等待 GPU 执行完成
    err = cudaDeviceSynchronize();

    if (err != cudaSuccess)
    {
        std::cerr << "Kernel error: "
                  << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    return 0;
}
