import cupy as cp

# CUDA C++ Kernel
add_code = r'''
extern "C" __global__
void vector_add(
    const float* a,
    const float* b,
    float* c,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        c[idx] = a[idx] + b[idx];
    }
}
'''


# 创建 RawKernel
vector_add = cp.RawKernel(
    add_code,
    "vector_add"
)




def main():
    n = 1000

    a = cp.arange(n, dtype=cp.float32)
    b = cp.arange(n, dtype=cp.float32) * 2

    c = cp.empty_like(a)

    # Block 中线程数量
    threads = 256

    # Grid 中 Block 数量
    blocks = (n + threads - 1) // threads

    # 启动 Kernel
    vector_add(
        (blocks,),
        (threads,),
        (a, b, c, cp.int32(n))
    )

    print("a:", cp.asnumpy(a[:10]))
    print("b:", cp.asnumpy(b[:10]))
    print("c:", cp.asnumpy(c[:10]))


if __name__ == "__main__":
    main()

