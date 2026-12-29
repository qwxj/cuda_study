#pragma once

class CudaMath;
class CudaMemoryTransfer;

// ===== cuBLAS / cuFFT（通过 CudaMath + CudaMemoryTransfer） =====
int test_fft(CudaMath& math, CudaMemoryTransfer& transfer);
int test_matrix(CudaMath& math, CudaMemoryTransfer& transfer);

// ===== cuBLAS / cuSOLVER 线性代数 =====
int testMatrixAdd(CudaMath& math);
int testMatrixTranspose(CudaMath& math);
int testVectorDot(CudaMath& math);
int testLinearSystem(CudaMath& math);
int testEigenDecomposition(CudaMath& math);
int testSVD(CudaMath& math);
