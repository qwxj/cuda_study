
import cupy as cp


# 定义逐元素 Kernel
multiply_add = cp.ElementwiseKernel(
    'float32 a, float32 b, float32 c',
    'float32 y',
    'y = a * b + c',
    'multiply_add'
)



multiply_SSE = cp.ElementwiseKernel(
    'float32 a, float b',
    'float c',
    'c = a*a + b*b',
    'multiply_SSE'
)


multiply_add2 = cp.ElementwiseKernel(
    'float a, float b',
    'float c',
    'c = sin(a) + cos(b)',
    'multiply_add2'
)

multiply_max = cp.ElementwiseKernel(
    'float a, float b',
    'float c',
    'c = a>b?a:b',
    'multiply_max'
)



kernel1 = cp.ElementwiseKernel(
    'float32 a, float32 b',
    'float32 c',
    'c = a > b ? a : b',
    'kernel1'
)

kernel2 = cp.ElementwiseKernel(
    'float32 a, float32 b',
    'float32 c',
    'c = fmaxf(a, b)',
    'kernel2'
)



def main():
    a = cp.arange(10, dtype=cp.float32)
    b = cp.arange(10, dtype=cp.float32) * 2
    c = cp.ones(10, dtype=cp.float32) * 3

    y = multiply_add(a, b, c)

    print("a:", cp.asnumpy(a))
    print("b:", cp.asnumpy(b))
    print("c:", cp.asnumpy(c))
    print("y:", cp.asnumpy(y))

if __name__ == "__main__":
    main()
