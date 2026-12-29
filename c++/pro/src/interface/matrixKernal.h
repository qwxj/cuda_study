#pragma once

void matrixAdd(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int n
);


// 二维矩阵加法
// A、B、C 均为 GPU Device Pointer
// 矩阵采用列主序存储（兼容 Armadillo）
void matrixAdd2D(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int rows,
    int cols
);


// GPU 向量逐元素乘法
// C[i] = A[i] * B[i]
void vectorMultiply(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int n
);


// GPU 二维矩阵转置
// 输入矩阵：rows × cols
// 输出矩阵：cols × rows
// 输入、输出均采用列主序存储
void matrixTranspose2D(
    const float* d_A,
    float* d_B,
    int rows,
    int cols
);