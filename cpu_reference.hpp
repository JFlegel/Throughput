#pragma once

// CPU Reference Implementation of GEMM (General Matrix Multiply)
// M, N, K are the dimensions of the matrices
// A is an MxK matrix, B is a KxN matrix, and C is an MxN matrix
inline void cpu_gemm(const float* A, const float* B, float* C, int M, int N, int K) 
{
    for (int i = 0; i < M; ++i) 
    {
        for (int j = 0; j < N; ++j) 
        {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) 
            {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}