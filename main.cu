#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include "cpu_reference.hpp"
#include "GEMM.hpp"

// Fills a matrix with random values in [-1, 1] (fixed seed -> reproducible)
void fill_random(std::vector<float>& X, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& x : X) x = dist(rng);
}

// Largest absolute difference between two results
float max_error(const std::vector<float>& X, const std::vector<float>& Y)
{
    float err = 0.0f;
    for (size_t i = 0; i < X.size(); ++i) err = std::fmax(err, std::fabs(X[i] - Y[i]));
    return err;
}

int main()
{
    const int M = 256, N = 256, K = 256;

    // ---- host data ----
    std::vector<float> A(M * K), B(K * N), C(M * N), C_ref(M * N);
    fill_random(A, 1);
    fill_random(B, 2);

    size_t bytes_A = (size_t)M * K * sizeof(float);
    size_t bytes_B = (size_t)K * N * sizeof(float);
    size_t bytes_C = (size_t)M * N * sizeof(float);

    // ---- device memory + copy inputs ----
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes_A);
    cudaMalloc(&d_B, bytes_B);
    cudaMalloc(&d_C, bytes_C);
    cudaMemcpy(d_A, A.data(), bytes_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), bytes_B, cudaMemcpyHostToDevice);

    // ---- launch configuration: one thread per element of C ----
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);   // x -> columns (N), y -> rows (M)

    // ---- timed kernel run ----
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    gemm_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    double gflops = 2.0 * M * N * K / (ms / 1000.0) / 1e9;
    printf("naive: %.3f ms, %.1f GFLOP/s\n", ms, gflops);

    // ---- copy result back + free ----
    cudaMemcpy(C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    // ---- correctness check ----
    cpu_gemm(A.data(), B.data(), C_ref.data(), M, N, K);
    printf("max error vs CPU: %g\n", max_error(C, C_ref));
    return 0;
}