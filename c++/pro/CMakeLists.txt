
cmake_minimum_required(VERSION 3.24)

project(pro LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# MX250，Compute Capability 6.1
set(CMAKE_CUDA_ARCHITECTURES 61)

add_executable(cuda_demo
    src/main.cu
)
