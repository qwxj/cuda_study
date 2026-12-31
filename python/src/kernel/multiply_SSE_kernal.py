import cupy as cp

multiply_SSE_code = r'''
extern "C" __global__
void miltiply_SSE(
    const float* a,
    const float* b,
    float* c,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        c[idx] = a[idx] * a[idx] + b[idx] * b[idx];
    }
}
'''


miltiply_SSE = cp.RawKernel(
    multiply_SSE_code,
    "miltiply_SSE"
)

