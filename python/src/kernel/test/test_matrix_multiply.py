
import cupy as cp
from python.src.kernel.matrix_multiply_kernal import matrix_multi

def main():
    n = 1000

    a = cp.arange(n, dtype=cp.float32)
    b = cp.arange(n, dtype=cp.float32) * 2

    c = cp.empty_like(a)

    threads = 256
    blocks = (n + threads - 1) // threads

    matrix_multi(
        (blocks,),
        (threads,),
        (a, b, c, cp.int32(n))
    )

    print("a:", cp.asnumpy(a[:10]))
    print("b:", cp.asnumpy(b[:10]))
    print("c:", cp.asnumpy(c[:10]))


if __name__ == "__main__":
    main()

