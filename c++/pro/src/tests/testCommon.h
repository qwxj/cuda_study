#pragma once

#include <cuda_runtime.h>

#include <armadillo>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../CudaMemoryTransfer.h"
#include "../interface/cudaMath.h"
#include "../interface/matrixKernal.h"

// CUDA 错误检查：只能在返回 int 的函数里使用
#define CHECK_CUDA(call)                                       \
    do {                                                       \
        cudaError_t err = (call);                              \
        if (err != cudaSuccess) {                              \
            std::cerr << "CUDA Error: "                        \
                      << cudaGetErrorString(err) << std::endl; \
            return -1;                                         \
        }                                                      \
    } while (0)

// 统一释放 GPU 内存
void freeDeviceMemory(void* ptr);

// 等待 math 使用的 CUDA stream 完成
int sync(CudaMath& math);

// 按名字打印矩阵
void printMatrix(const std::string& name, const arma::fmat& mat);
