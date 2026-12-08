#pragma once

__global__ void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y; // row C
    int j = blockIdx.x * blockDim.x + threadIdx.x; // collumn C

    if (i >= M || j >= N) return;
    
    float sum = 0.0f;
    for (int k = 0; k < K; ++k)
    {
        sum += A[i * K + k] * B[k * N + j];
    }
    C[i * N + j] = sum;
}