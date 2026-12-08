#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <cuda_fp16.h>        // half, __float2half, __half2float
#include "cpu_reference.hpp"
#include "GEMM.hpp"

// ---------- helpers ----------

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

// Smallest multiple of m that is >= x  (e.g. round_up(100, 16) = 112)
int round_up(int x, int m) { return (x + m - 1) / m * m; }

// Copies a rows x cols float matrix into a zero-padded prows x pcols half matrix
std::vector<half> to_half_padded(const std::vector<float>& X, int rows, int cols, int prows, int pcols)
{
    std::vector<half> P((size_t)prows * pcols, __float2half(0.0f));
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            P[(size_t)r * pcols + c] = __float2half(X[(size_t)r * cols + c]);
    return P;
}

// Rounds every value to fp16 and back, so the CPU sees the same inputs as the tensor cores
std::vector<float> round_to_half(const std::vector<float>& X)
{
    std::vector<float> R(X.size());
    for (size_t i = 0; i < X.size(); ++i) R[i] = __half2float(__float2half(X[i]));
    return R;
}

// Runs `launch` (a kernel launch) between two CUDA events and returns the GPU time in ms
template <typename Launch>
float time_ms(Launch launch)
{
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    launch();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms;
}

double gflops(int M, int N, int K, float ms) { return 2.0 * M * N * K / (ms / 1000.0) / 1e9; }

// float or half -> float, so spot_check works for both result types
float to_float(float x) { return x; }
float to_float(half x)  { return __half2float(x); }
float to_float(int x) { return (float)x; }   // third overload, for int8 results

// Random int8 values in [-8, 8]: small enough that every sum stays exact in float,
// so the float CPU reference (cpu_gemm, spot_check) can check the result exactly
void fill_random_int8(std::vector<signed char>& X, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-8, 8);
    for (signed char& x : X) x = (signed char)dist(rng);
}

// Copies a rows x cols matrix into a zero-padded prows x pcols matrix (same type)
template <typename T>
std::vector<T> pad_matrix(const std::vector<T>& X, int rows, int cols, int prows, int pcols)
{
    std::vector<T> P((size_t)prows * pcols, T(0));
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            P[(size_t)r * pcols + c] = X[(size_t)r * cols + c];
    return P;
}

// Compares `samples` random entries of C (M x N, row-major) with a CPU dot product
template <typename T>
float spot_check(const std::vector<T>& C, const std::vector<float>& A, const std::vector<float>& B,
                 int M, int N, int K, int samples = 64)
{
    std::mt19937 rng(7);
    float err = 0.0f;
    for (int s = 0; s < samples; ++s)
    {
        int i = rng() % M, j = rng() % N;
        float ref = 0.0f;
        for (int k = 0; k < K; ++k) ref += A[(size_t)i * K + k] * B[(size_t)k * N + j];
        err = std::fmax(err, std::fabs(to_float(C[(size_t)i * N + j]) - ref));
    }
    return err;
}

// Times all three kernels on an S x S x S problem: warm-up, then the average of `reps` runs
void benchmark(int S, int reps = 5)
{
    const int M = S, N = S, K = S;   // S is a multiple of 16 here, so no padding needed

    std::vector<float> A((size_t)M * K), B((size_t)K * N);
    fill_random(A, 3);
    fill_random(B, 4);
    std::vector<float> A_r = round_to_half(A), B_r = round_to_half(B);   // for checking the WMMA results
    std::vector<half> A_h = to_half_padded(A, M, K, M, K);
    std::vector<half> B_h = to_half_padded(B, K, N, K, N);
    size_t nC = (size_t)M * N;

    // device buffers: fp32 inputs for naive, fp16 inputs for WMMA, one output per kernel
    float *d_Af, *d_Bf, *d_Cn, *d_Cw32;
    half  *d_Ah, *d_Bh, *d_Cw16;
    cudaMalloc(&d_Af, A.size() * sizeof(float));
    cudaMalloc(&d_Bf, B.size() * sizeof(float));
    cudaMalloc(&d_Ah, A_h.size() * sizeof(half));
    cudaMalloc(&d_Bh, B_h.size() * sizeof(half));
    cudaMalloc(&d_Cn,   nC * sizeof(float));
    cudaMalloc(&d_Cw32, nC * sizeof(float));
    cudaMalloc(&d_Cw16, nC * sizeof(half));
    cudaMemcpy(d_Af, A.data(),   A.size()   * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Bf, B.data(),   B.size()   * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ah, A_h.data(), A_h.size() * sizeof(half),  cudaMemcpyHostToDevice);
    cudaMemcpy(d_Bh, B_h.data(), B_h.size() * sizeof(half),  cudaMemcpyHostToDevice);

    dim3 nblock(16, 16), ngrid((N + 15) / 16, (M + 15) / 16);
    dim3 wblock(32, WARPS_PER_BLOCK), wgrid(N / 16, (M / 16 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

    // warm-up once, then average over `reps` back-to-back runs
    auto measure = [&](auto launch) {
        launch();
        cudaDeviceSynchronize();
        return time_ms([&] { for (int r = 0; r < reps; ++r) launch(); }) / reps;
    };

    float t_naive = measure([&] { gemm_naive<<<ngrid, nblock>>>(d_Af, d_Bf, d_Cn, M, N, K); });
    float t_w32   = measure([&] { gemm_wmma_f32acc<<<wgrid, wblock>>>(d_Ah, d_Bh, d_Cw32, M, N, K); });
    float t_w16   = measure([&] { gemm_wmma_f16acc<<<wgrid, wblock>>>(d_Ah, d_Bh, d_Cw16, M, N, K); });

    std::vector<float> C_n(nC), C_w32(nC);
    std::vector<half>  C_w16(nC);
    cudaMemcpy(C_n.data(),   d_Cn,   nC * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(C_w32.data(), d_Cw32, nC * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(C_w16.data(), d_Cw16, nC * sizeof(half),  cudaMemcpyDeviceToHost);
    cudaFree(d_Af); cudaFree(d_Bf); cudaFree(d_Ah); cudaFree(d_Bh);
    cudaFree(d_Cn); cudaFree(d_Cw32); cudaFree(d_Cw16);

    printf("=== %d x %d x %d ===\n", M, N, K);
    printf("  naive        %9.3f ms %9.1f GFLOP/s  speedup 1.0x   spot error %g\n",
           t_naive, gflops(M, N, K, t_naive), spot_check(C_n, A, B, M, N, K));
    printf("  wmma f32 acc %9.3f ms %9.1f GFLOP/s  speedup %.1fx  spot error %g\n",
           t_w32, gflops(M, N, K, t_w32), t_naive / t_w32, spot_check(C_w32, A_r, B_r, M, N, K));
    printf("  wmma f16 acc %9.3f ms %9.1f GFLOP/s  speedup %.1fx  spot error %g\n",
           t_w16, gflops(M, N, K, t_w16), t_naive / t_w16, spot_check(C_w16, A_r, B_r, M, N, K));

    // ---- int8 tensor cores ----
    {
        std::vector<signed char> A8((size_t)M * K), B8((size_t)K * N);
        fill_random_int8(A8, 8);
        fill_random_int8(B8, 9);

        signed char *d_A8, *d_B8;
        int* d_C8;
        cudaMalloc(&d_A8, A8.size());
        cudaMalloc(&d_B8, B8.size());
        cudaMalloc(&d_C8, nC * sizeof(int));
        cudaMemcpy(d_A8, A8.data(), A8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B8, B8.data(), B8.size(), cudaMemcpyHostToDevice);

        float t_i8 = measure([&] { gemm_wmma_int8<<<wgrid, wblock>>>(d_A8, d_B8, d_C8, M, N, K); });

        std::vector<int> C8(nC);
        cudaMemcpy(C8.data(), d_C8, nC * sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(d_A8); cudaFree(d_B8); cudaFree(d_C8);

        std::vector<float> A8f(A8.begin(), A8.end()), B8f(B8.begin(), B8.end());
        printf("  wmma int8    %9.3f ms %9.1f GOP/s    speedup %.1fx  spot error %g\n",
               t_i8, gflops(M, N, K, t_i8), t_naive / t_i8, spot_check(C8, A8f, B8f, M, N, K));
    }
}

// ---------- main ----------

int main()
{
    const int M = 200, N = 136, K = 100;   // deliberately NOT multiples of 16 -> tests padding

    std::vector<float> A((size_t)M * K), B((size_t)K * N);
    fill_random(A, 1);
    fill_random(B, 2);

    // CPU reference (fp32 inputs)
    std::vector<float> C_ref((size_t)M * N);
    cpu_gemm(A.data(), B.data(), C_ref.data(), M, N, K);

    // ===== 1) naive kernel (fp32, CUDA cores) =====
    {
        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, A.size() * sizeof(float));
        cudaMalloc(&d_B, B.size() * sizeof(float));
        cudaMalloc(&d_C, C_ref.size() * sizeof(float));
        cudaMemcpy(d_A, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice);

        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        float ms = time_ms([&] { gemm_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K); });

        std::vector<float> C((size_t)M * N);
        cudaMemcpy(C.data(), d_C, C.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

        printf("naive        : %8.3f ms %8.1f GFLOP/s  max error %g\n",
               ms, gflops(M, N, K, ms), max_error(C, C_ref));
    }

    // ===== 2) WMMA kernel (fp16 in, fp32 accumulate, tensor cores) =====
    {
        // pad every dimension up to a multiple of 16
        const int Mp = round_up(M, 16), Np = round_up(N, 16), Kp = round_up(K, 16);
        std::vector<half> A_h = to_half_padded(A, M, K, Mp, Kp);
        std::vector<half> B_h = to_half_padded(B, K, N, Kp, Np);

        half *d_A, *d_B;
        float* d_C;
        cudaMalloc(&d_A, A_h.size() * sizeof(half));
        cudaMalloc(&d_B, B_h.size() * sizeof(half));
        cudaMalloc(&d_C, (size_t)Mp * Np * sizeof(float));
        cudaMemcpy(d_A, A_h.data(), A_h.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B_h.data(), B_h.size() * sizeof(half), cudaMemcpyHostToDevice);

        // one warp per 16x16 tile of C; a block holds WARPS_PER_BLOCK warps stacked vertically
        dim3 block(32, WARPS_PER_BLOCK);
        dim3 grid(Np / 16, (Mp / 16 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        float ms = time_ms([&] { gemm_wmma_f32acc<<<grid, block>>>(d_A, d_B, d_C, Mp, Np, Kp); });

        std::vector<float> C_pad((size_t)Mp * Np);
        cudaMemcpy(C_pad.data(), d_C, C_pad.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

        // cut the real M x N result out of the padded Mp x Np one
        std::vector<float> C((size_t)M * N);
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c)
                C[(size_t)r * N + c] = C_pad[(size_t)r * Np + c];

        // fair reference: CPU with the same fp16-rounded inputs
        std::vector<float> A_r = round_to_half(A), B_r = round_to_half(B), C_ref_h((size_t)M * N);
        cpu_gemm(A_r.data(), B_r.data(), C_ref_h.data(), M, N, K);

        printf("wmma f32 acc : %8.3f ms %8.1f GFLOP/s  max error %g (vs fp32 ref: %g)\n",
               ms, gflops(M, N, K, ms), max_error(C, C_ref_h), max_error(C, C_ref));
    }

        // ===== 3) WMMA kernel (fp16 in, fp16 accumulate) =====
    {
        const int Mp = round_up(M, 16), Np = round_up(N, 16), Kp = round_up(K, 16);
        std::vector<half> A_h = to_half_padded(A, M, K, Mp, Kp);
        std::vector<half> B_h = to_half_padded(B, K, N, Kp, Np);

        half *d_A, *d_B, *d_C;                                      // C is half now
        cudaMalloc(&d_A, A_h.size() * sizeof(half));
        cudaMalloc(&d_B, B_h.size() * sizeof(half));
        cudaMalloc(&d_C, (size_t)Mp * Np * sizeof(half));
        cudaMemcpy(d_A, A_h.data(), A_h.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B_h.data(), B_h.size() * sizeof(half), cudaMemcpyHostToDevice);

        dim3 block(32, WARPS_PER_BLOCK);
        dim3 grid(Np / 16, (Mp / 16 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        float ms = time_ms([&] { gemm_wmma_f16acc<<<grid, block>>>(d_A, d_B, d_C, Mp, Np, Kp); });

        std::vector<half> C_pad((size_t)Mp * Np);
        cudaMemcpy(C_pad.data(), d_C, C_pad.size() * sizeof(half), cudaMemcpyDeviceToHost);
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

        // crop to M x N and convert half -> float for the comparison
        std::vector<float> C((size_t)M * N);
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c)
                C[(size_t)r * N + c] = __half2float(C_pad[(size_t)r * Np + c]);

        std::vector<float> A_r = round_to_half(A), B_r = round_to_half(B), C_ref_h((size_t)M * N);
        cpu_gemm(A_r.data(), B_r.data(), C_ref_h.data(), M, N, K);

        printf("wmma f16 acc : %8.3f ms %8.1f GFLOP/s  max error %g (vs fp32 ref: %g)\n",
               ms, gflops(M, N, K, ms), max_error(C, C_ref_h), max_error(C, C_ref));
    }

        // ===== 4) WMMA kernel (int8 in, int32 accumulate) =====
    {
        std::vector<signed char> A8((size_t)M * K), B8((size_t)K * N);
        fill_random_int8(A8, 5);
        fill_random_int8(B8, 6);

        const int Mp = round_up(M, 16), Np = round_up(N, 16), Kp = round_up(K, 16);
        std::vector<signed char> A8p = pad_matrix(A8, M, K, Mp, Kp);
        std::vector<signed char> B8p = pad_matrix(B8, K, N, Kp, Np);

        signed char *d_A, *d_B;
        int* d_C;
        cudaMalloc(&d_A, A8p.size());                       // sizeof(signed char) == 1
        cudaMalloc(&d_B, B8p.size());
        cudaMalloc(&d_C, (size_t)Mp * Np * sizeof(int));
        cudaMemcpy(d_A, A8p.data(), A8p.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, B8p.data(), B8p.size(), cudaMemcpyHostToDevice);

        dim3 block(32, WARPS_PER_BLOCK);
        dim3 grid(Np / 16, (Mp / 16 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        float ms = time_ms([&] { gemm_wmma_int8<<<grid, block>>>(d_A, d_B, d_C, Mp, Np, Kp); });

        std::vector<int> C_pad((size_t)Mp * Np);
        cudaMemcpy(C_pad.data(), d_C, C_pad.size() * sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

        std::vector<float> C((size_t)M * N);
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c)
                C[(size_t)r * N + c] = (float)C_pad[(size_t)r * Np + c];

        // CPU reference on the same integers (as float; exact for values in [-8, 8])
        std::vector<float> A8f(A8.begin(), A8.end()), B8f(B8.begin(), B8.end()), C_ref8((size_t)M * N);
        cpu_gemm(A8f.data(), B8f.data(), C_ref8.data(), M, N, K);

        printf("wmma int8    : %8.3f ms %8.1f GOP/s    max error %g (must be exactly 0)\n",
               ms, gflops(M, N, K, ms), max_error(C, C_ref8));
    }

    printf("\n--- benchmark: average of 5 runs after warm-up, 64 entries spot-checked ---\n");
    for (int S : {1024, 2048, 4096}) benchmark(S);

    return 0;
}