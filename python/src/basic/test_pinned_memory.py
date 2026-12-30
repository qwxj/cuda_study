import cupy as cp
import numpy as np

# 分配 Pinned Memory
size = 1024 * 1024

pinned_mem = cp.cuda.alloc_pinned_memory(
    size * np.dtype(np.float32).itemsize
)

# 将 Pinned Memory 包装成 NumPy 数组
a_cpu = np.frombuffer(
    pinned_mem,
    dtype=np.float32,
    count=size
)

# 填充数据
a_cpu[:] = np.random.rand(size)

# 分配 GPU 显存
a_gpu = cp.empty(size, dtype=cp.float32)

# 异步 H2D
stream = cp.cuda.Stream(non_blocking=True)

with stream:
    a_gpu.set(a_cpu, stream=stream)

# 等待传输完成
stream.synchronize()

print("CPU 数据:", a_cpu[:5])
print("GPU 数据:", a_gpu[:5].get())

