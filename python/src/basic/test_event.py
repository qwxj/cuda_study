# import cupy as cp

# # 创建 GPU 数据
# a = cp.random.rand(2048, 2048).astype(cp.float32)
# b = cp.random.rand(2048, 2048).astype(cp.float32)

# # 创建 Event
# start = cp.cuda.Event()
# end = cp.cuda.Event()

# # 记录开始时间
# start.record()

# # GPU 矩阵乘法
# c = cp.matmul(a, b)

# # 记录结束时间
# end.record()

# # 等待 GPU 完成
# end.synchronize()

# # 计算耗时
# elapsed = cp.cuda.get_elapsed_time(start, end)

# print("GPU 矩阵乘法耗时:", elapsed, "ms")
# print("计算结果:", c[0, 0].item())


import cupy as cp

a = cp.random.rand(1024, 1024).astype(cp.float32)

start3 = cp.cuda.Event()
end3 = cp.cuda.Event()
start1 = cp.cuda.Event()
end1 = cp.cuda.Event()
start2 = cp.cuda.Event()
end2 = cp.cuda.Event()

stream1 = cp.cuda.Stream()
stream2 = cp.cuda.Stream()
stream3 = cp.cuda.Stream()

with stream1:
    start1.record()
    b1 = a * 2

    end1.record()

with stream2:
    start2.record()
    b2 = a * 3

    end2.record()

with stream3:
    start3.record()

    b3 = a * 4

    end3.record()


stream1.synchronize()
stream2.synchronize()
stream3.synchronize()

# 计算耗时
print("Stream1:", cp.cuda.get_elapsed_time(start1, end1), "ms")
print("Stream2:", cp.cuda.get_elapsed_time(start2, end2), "ms")
print("Stream3:", cp.cuda.get_elapsed_time(start3, end3), "ms")

# 获取结果
print("计算结果1:", b1[0, 0].item())
print("计算结果2:", b2[0, 0].item())
print("计算结果3:", b3[0, 0].item())

print("end")

