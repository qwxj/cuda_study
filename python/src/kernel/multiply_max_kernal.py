import cupy as cp


multiply_max_code = r'''
extern "C" __global__
void miltiply_max(
    const float* a,
    const float* b,
    float* c,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        c[idx] = fmax(a[idx], b[idx]);
    }
}
'''


miltiply_SSE = cp.RawKernel(
    multiply_max_code,
    "miltiply_max"
)