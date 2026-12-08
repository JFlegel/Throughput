#pragma once

#include <mma.h>        // WMMA API (nvcuda::wmma)
#include <cuda_fp16.h>  // half (fp16) type
using namespace nvcuda;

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


// WMMA tile size: one warp computes a 16x16 tile of C per mma_sync, K in steps of 16
constexpr int WMMA_M = 16, WMMA_N = 16, WMMA_K = 16;
constexpr int WARPS_PER_BLOCK = 4;   // block = 32 x 4 threads = 4 warps

// Tensor-core GEMM: fp16 inputs, fp32 accumulator. C = A * B, row-major.
// M, N, K must be multiples of 16 (main.cu pads the matrices with zeros).
// Each warp computes one 16x16 tile of C.
__global__ void gemm_wmma_f32acc(const half* A, const half* B, float* C, int M, int N, int K)
{
    int tileRow = blockIdx.y * WARPS_PER_BLOCK + threadIdx.y;  // which 16-row tile of C
    int tileCol = blockIdx.x;                                  // which 16-column tile of C
    if (tileRow * WMMA_M >= M) return;   // the whole warp leaves together

    // Fragments: pieces of a 16x16 matrix, spread over the registers of the 32 threads
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);   // sum = 0

    for (int k = 0; k < K; k += WMMA_K)
    {
        // top-left corner of the 16x16 pieces of A and B for this step
        const half* a_tile = A + (tileRow * WMMA_M) * K + k;
        const half* b_tile = B + k * N + tileCol * WMMA_N;

        wmma::load_matrix_sync(a_frag, a_tile, K);   // last arg: row length of A
        wmma::load_matrix_sync(b_frag, b_tile, N);   // row length of B
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);  // c += a * b on tensor cores
    }

    float* c_tile = C + (tileRow * WMMA_M) * N + tileCol * WMMA_N;
    wmma::store_matrix_sync(c_tile, c_frag, N, wmma::mem_row_major);
}

// Tensor-core GEMM: fp16 inputs, fp16 accumulator, fp16 output.
// Same structure as gemm_wmma_f32acc; only the accumulator type changes.
__global__ void gemm_wmma_f16acc(const half* A, const half* B, half* C, int M, int N, int K)   // <-- half* C
{
    int tileRow = blockIdx.y * WARPS_PER_BLOCK + threadIdx.y;
    int tileCol = blockIdx.x;
    if (tileRow * WMMA_M >= M) return;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_frag;           // <-- half accumulator

    wmma::fill_fragment(c_frag, __float2half(0.0f));                                     // <-- zero as half

    for (int k = 0; k < K; k += WMMA_K)
    {
        const half* a_tile = A + (tileRow * WMMA_M) * K + k;
        const half* b_tile = B + k * N + tileCol * WMMA_N;
        wmma::load_matrix_sync(a_frag, a_tile, K);
        wmma::load_matrix_sync(b_frag, b_tile, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    half* c_tile = C + (tileRow * WMMA_M) * N + tileCol * WMMA_N;
    wmma::store_matrix_sync(c_tile, c_frag, N, wmma::mem_row_major);
}

// Tensor-core GEMM: int8 inputs, int32 accumulator and output. Exact integer arithmetic.
// Same tiling as the fp16 kernels. Requires compute capability >= 7.2 (T4 = 7.5).
__global__ void gemm_wmma_int8(const signed char* A, const signed char* B, int* C, int M, int N, int K)  // <--
{
    int tileRow = blockIdx.y * WARPS_PER_BLOCK + threadIdx.y;
    int tileCol = blockIdx.x;
    if (tileRow * WMMA_M >= M) return;

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, signed char, wmma::row_major> a_frag;  // <--
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, signed char, wmma::row_major> b_frag;  // <--
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, int> c_frag;                        // <--

    wmma::fill_fragment(c_frag, 0);                                                               // <--

    for (int k = 0; k < K; k += WMMA_K)
    {
        const signed char* a_tile = A + (tileRow * WMMA_M) * K + k;                               // <--
        const signed char* b_tile = B + k * N + tileCol * WMMA_N;                                 // <--
        wmma::load_matrix_sync(a_frag, a_tile, K);
        wmma::load_matrix_sync(b_frag, b_tile, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    int* c_tile = C + (tileRow * WMMA_M) * N + tileCol * WMMA_N;                                  // <--
    wmma::store_matrix_sync(c_tile, c_frag, N, wmma::mem_row_major);
}