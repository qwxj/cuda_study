#include "testCommon.h"

#include <iostream>

void freeDeviceMemory(void* ptr)
{
    if (ptr != nullptr)
        cudaFree(ptr);
}

int sync(CudaMath& math)
{
    CHECK_CUDA(cudaStreamSynchronize(math.getStream()));
    return 0;
}

void printMatrix(const std::string& name, const arma::fmat& mat)
{
    std::cout << "\n" << name << ":\n";
    mat.raw_print(std::cout);
}
