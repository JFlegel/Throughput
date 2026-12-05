#include <cstdio>
#include "cpu_reference.hpp"

void print_matrix(const float* C, int rows, int cols)
{
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            printf("%g ", C[i * cols + j]);
        }
        printf("\n");
    } 
}

int main()
{
    // ---- Test 1: 2x2 ----
    float A1[] = { 1,2,
                    3,4 };
    float B1[] = { 5,6,
                    7,8 };
    float C1[4];
    cpu_gemm(A1, B1, C1, 2, 2, 2);
    print_matrix(C1, 2, 2);

    // ---- Test 2: A ist 2x3, B ist 3x4 ----
    float A2[] = { 1,2,3,
                    4,5,6 };
    float B2[] = { 1,2,3,4,
                    5,6,7,8,
                    9,10,11,12 };
    float C2[8];
    cpu_gemm(A2, B2, C2, 2, 4, 3);
    print_matrix(C2, 2, 4);

    return 0;
}