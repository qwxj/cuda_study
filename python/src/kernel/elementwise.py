
import cupy as cp


# 定义逐元素 Kernel
multiply_add = cp.ElementwiseKernel(
    'float32 a, float32 b, float32 c',
    'float32 y',
    'y = a * b + c',
    'multiply_add'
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
