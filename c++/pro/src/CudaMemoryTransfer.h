#pragma once

#include <cuda_runtime.h>
#include <cstddef>

class CudaMemoryTransfer
{
public:
    explicit CudaMemoryTransfer(cudaStream_t stream);
    CudaMemoryTransfer();
    ~CudaMemoryTransfer();

    CudaMemoryTransfer(const CudaMemoryTransfer&) = delete;
    CudaMemoryTransfer& operator=(const CudaMemoryTransfer&) = delete;

    void cp_to_gpu(void* dst,
                   const void* src,
                   size_t bytes);
    void cp_to_cpu(void* dst,
                   const void* src,
                   size_t bytes);


private:
    
    cudaStream_t m_stream = nullptr;
    
    bool m_ownsStream = true;

};
