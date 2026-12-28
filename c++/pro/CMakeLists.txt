cmake_minimum_required(VERSION 3.24)

project(pro LANGUAGES CXX CUDA)

# C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CUDA 标准
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# MX250，Compute Capability 6.1
set(CMAKE_CUDA_ARCHITECTURES 61)

# 第三方库路径
set(ARMADILLO_ROOT "F:/armadillo_15_8_1")

# CUDA Toolkit
find_package(CUDAToolkit REQUIRED)

# 自动收集 C++ 文件
file(GLOB_RECURSE CPP_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

# 自动收集 CUDA 文件
file(GLOB_RECURSE CUDA_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)

# 创建项目
add_executable(cuda_demo
    ${CPP_FILES}
    ${CUDA_FILES}
)

# CUDA Runtime 使用动态链接
set_property(TARGET cuda_demo
    PROPERTY CUDA_RUNTIME_LIBRARY Shared
)

# 引入 Armadillo
target_include_directories(cuda_demo PRIVATE
    "${ARMADILLO_ROOT}/include"
)

# 链接 CUDA Runtime
target_link_libraries(cuda_demo PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::cufft
    CUDA::cusolver
)