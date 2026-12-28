
#include <iostream>
#include <cuda_runtime.h>
#include "CudaMemoryTransfer.h"



CudaMemoryTransfer* pCudaMemoryTransfer_ = nullptr;


int main()
{
    CudaMemoryTransfer cudaMemoryTransfer;
    pCudaMemoryTransfer_ = &cudaMemoryTransfer;





    return 0;
}
