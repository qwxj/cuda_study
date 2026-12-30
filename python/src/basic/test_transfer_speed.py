# import cupy as cp
# import numpy as np
# import time

# SIZE = 128 * 1024 * 1024
# REPEAT = 10

# # 准备普通 CPU 内存
# normal_cpu = np.random.rand(SIZE).astype(np.float32)

# # 准备 Pinned Memory
# pinned_mem = cp.cuda.alloc_pinned_memory(
#     SIZE * np.dtype(np.float32).itemsize
# )

# pinned_cpu = np.frombuffer(
#     pinned_mem,
#     dtype=np.float32,
#     count=SIZE
# )

# pinned_cpu[:] = normal_cpu

# # GPU 内存
# gpu_data = cp.empty(SIZE, dtype=cp.float32)

# stream = cp.cuda.Stream(non_blocking=True)


# # 普通内存传输测试
# start = time.perf_counter()

# for _ in range(REPEAT):
#     gpu_data.set(normal_cpu)

# cp.cuda.Stream.null.synchronize()

# normal_time = time.perf_counter() - start


# # Pinned Memory 异步传输测试
# start = time.perf_counter()

# for _ in range(REPEAT):
#     gpu_data.set(pinned_cpu, stream=stream)

# stream.synchronize()

# pinned_time = time.perf_counter() - start


# total_bytes = SIZE * 4 * REPEAT

# print("普通内存传输耗时:", normal_time * 1000, "ms")
# print("Pinned Memory 传输耗时:", pinned_time * 1000, "ms")

# print("普通内存带宽:",
#       total_bytes / normal_time / 1024**3, "GB/s")

# print("Pinned Memory 带宽:",
#       total_bytes / pinned_time / 1024**3, "GB/s")


import cupy as cp

props = cp.cuda.runtime.getDeviceProperties(
    cp.cuda.runtime.getDevice()
)

keys = [
    "name",
    "asyncEngineCount",
    "deviceOverlap",
    "concurrentKernels",
    "memoryBusWidth",
    "memoryClockRate",
]

for key in keys:
    print(f"{key}: {props.get(key, 'N/A')}")