# import cupy as cp
# import time

# # 查看 GPU 信息
# device = cp.cuda.Device(0)

# print("GPU:", device)

# # 创建数组
# a = cp.zeros((4096, 4096), dtype=cp.float64)
# b = cp.ones((4096, 4096), dtype=cp.float64)

# # 查看数组信息
# print("shape:", a.shape)
# print("dtype:", a.dtype)
# print("size:", a.size)
# print("nbytes:", a.nbytes)

# # 执行 GPU 运算
# c = a + b


# print("结果:", c[0, 0].item())

# # 查看内存池
# pool = cp.get_default_memory_pool()

# print("已使用显存:", pool.used_bytes() / 1024**2, "MB")
# print("内存池总量:", pool.total_bytes() / 1024**2, "MB")

# # 删除数组
# del a
# del b
# del c

# # 清理未使用的内存块
# pool.free_all_blocks()

# print("清理后已使用:", pool.used_bytes() / 1024**2, "MB")
# print("清理后内存池:", pool.total_bytes() / 1024**2, "MB")





import cupy as cp

c1 = cp.random.random((2048, 2048), dtype=cp.float32)
c2 = cp.random.random((2048, 2048), dtype=cp.float32)


pool = cp.get_default_memory_pool()

print("已使用显存:", pool.used_bytes() / 1024**2, "MB")
print("内存池总量:", pool.total_bytes() / 1024**2, "MB")

c3 = c1 + c2
print("清理后已使用:", pool.used_bytes() / 1024**2, "MB")
print("清理后内存池:", pool.total_bytes() / 1024**2, "MB")