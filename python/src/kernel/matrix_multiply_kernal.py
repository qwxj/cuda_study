import cupy as cp

matrix_multi_code = r'''
extern "C" __global__
void matrix_multi(
    const float* a,
    const float* b,
    float* c,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        c[idx] = a[idx] * b[idx];
    }
}
'''

matrix_multi = cp.RawKernel(
    matrix_multi_code,
    "matrix_multi"
)

