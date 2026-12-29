#include "CudaMemoryTransfer.h"

#include <stdexcept>
#include <string>


static void checkCuda(cudaError_t err)
{
    if (err != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(err));
    }
}

CudaMemoryTransfer::CudaMemoryTransfer(cudaStream_t stream)
    : m_stream(stream), m_ownsStream(false)
{
    if (m_stream == nullptr)
        throw std::invalid_argument("Invalid CUDA stream");
}



CudaMemoryTransfer::CudaMemoryTransfer()
{
    checkCuda(cudaStreamCreate(&m_stream));
    m_ownsStream = true;
}

CudaMemoryTransfer::~CudaMemoryTransfer()
{
    if (m_stream != nullptr && m_ownsStream)
    {
        cudaStreamSynchronize(m_stream);
        cudaStreamDestroy(m_stream);
    }
}


void CudaMemoryTransfer::cp_to_gpu(
    void* dst,
    const void* src,
    size_t bytes)
{
    checkCuda(cudaMemcpyAsync(
        dst,
        src,
        bytes,
        cudaMemcpyHostToDevice,
        m_stream
    ));
}


void CudaMemoryTransfer::cp_to_cpu(
    void* dst,
    const void* src,
    size_t bytes)
{
    checkCuda(cudaMemcpyAsync(
        dst,
        src,
        bytes,
        cudaMemcpyDeviceToHost,
        m_stream
    ));
}
