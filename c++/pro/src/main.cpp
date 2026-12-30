#include "CudaMemoryTransfer.h"
#include "interface/cudaMath.h"
#include "tests/testCudaMath.h"
#include "tests/testKernel.h"
#include "tests/testMemoryAccess.h"
#include "tests/testFp32Compute.h"
#include "tests/testSharedMemory.h"


int main()
{
    CudaMath cudaMath;
    CudaMemoryTransfer cudaMemoryTransfer(cudaMath.getStream());

    // ===== 测试入口：按需取消注释调用 =====
    // ---- CudaMath 测试 ----
    // test_fft(cudaMath, cudaMemoryTransfer);          // FFT
    // test_matrix(cudaMath, cudaMemoryTransfer);       // 矩阵乘法
    // testMatrixAdd(cudaMath);                         // 矩阵加法
    // testMatrixTranspose(cudaMath);                   // 矩阵转置
    // testVectorDot(cudaMath);                         // 向量点积
    // testLinearSystem(cudaMath);                      // 线性方程求解
    // testEigenDecomposition(cudaMath);                // 特征值分解
    // testSVD(cudaMath);                               // 奇异值分解

    // ---- 手写 CUDA Kernel 测试 ----
    // testKernalMatrixAdd();                           // 核函数矩阵加（一维索引）
    // testKernalMatrixAdd2D();                         // 核函数矩阵加（二维索引）
    // testVectorMultiply();                            // 核函数向量逐元素乘
    // testMatrixTranspose2D();                           // 核函数二维矩阵转置
    // testGlobalMemoryAccess();                          // 测试数据连读读取与跨指定长度读取性能
    // testFp32Compute();                                  // 测试当前显卡性能
    testSharedMemory();                                 // 测试共享内存对性能的影响


    return 0;
}
