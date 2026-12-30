import cupy as cp

# 创建两个 Stream
stream1 = cp.cuda.Stream()
stream2 = cp.cuda.Stream()

# 创建 GPU 数据
a = cp.arange(1000000, dtype=cp.float32)

# Stream 1 中执行
with stream1:
    b = a * 2.0
    c = b + 10.0

# Stream 2 中执行
with stream2:
    d = a * 3.0
    e = d + 20.0

# 等待两个 Stream 完成
stream1.synchronize()
stream2.synchronize()

print("Stream1:", c[:5].get())
print("Stream2:", e[:5].get())

