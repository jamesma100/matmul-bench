#include <iostream>
#include <chrono>
#include <algorithm>
#include <thread>
#include <cassert>
#include <math.h>
#include <thread>
#include <vector>
#include <simd/simd.h>

// single register stores 8 floats
typedef float vec8 __attribute__ (( vector_size(32) ));
// single register stores 16 floats
typedef float vec16 __attribute__ (( vector_size(64) ));

float *randmat(int rows, int cols) {
    float *mat = new float[rows * cols];
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            mat[row * cols + col] = (float)rand() / RAND_MAX; } }
    return mat;
}

void printmat(float *mat, int rows, int cols) {
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            std::cout << mat[row * cols + col] << " ";
        }
        std::cout << std::endl;
    }
}

template <int M, int N>
void test_equals(
        float*(*f0)(float*, float*),
        float*(*f1)(float*, float*),
        float*(*f2)(float*, float*),
        float*(*f3)(float*, float*),
        vec8*(*f4)(float*, float*),
        vec16*(*f5)(float*, float*)
) {
    float *A = randmat(M, N);
    float *B = randmat(M, N);
    float *C0 = f0(A, B);
    float *C1 = f1(A, B);
    float *C2 = f2(A, B);
    float *C3 = f3(A, B);
    vec8 *C4 = f4(A, B);
    vec16 *C5 = f5(A, B);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            assert(C0[i * N + j] == C1[i * N + j]);
            assert(C1[i * N + j] == C2[i * N + j]);
            assert(C2[i * N + j] == C3[i * N + j]);
            assert(C3[i * N + j] == C4[i * N / 8 + j / 8][j % 8]);
            assert(C4[i * N / 8 + j / 8][j % 8] == C5[i * N / 16 + j / 16][j % 16]);
        }
    }
}

/*
 * Timing wrapper function around a matrix multiplication
 *
 * Params:
 * f: function that does multiplication on two float* matrices
 * A, B: arguments to function f()
 *
 * Returns: output matrix of f()
 */
float *run_and_time(float*(*f)(float*, float*), float *A, float *B) {
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    float *C = f(A, B);
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    std::cout << "time = " << \
        std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count() << \
        "µs" << std::endl;
    return C;
}

vec8 *run_and_time_simd8(vec8*(*f)(float*, float*), float *A, float *B) {
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    vec8 *C = f(A, B);
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    std::cout << "time = " << \
        std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count() << \
        "µs" << std::endl;
    return C;
}

vec16 *run_and_time_simd16(vec16*(*f)(float*, float*), float *A, float *B) {
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    vec16 *C = f(A, B);
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    std::cout << "time = " << \
        std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count() << \
        "µs" << std::endl;
    return C;
}

template <int rowsA, int colsA, int colsB>
float *matmul_naive(float *A, float *B) {
    float *C = new float[rowsA * colsB];
    float tmp;
    for (int rowA = 0; rowA < rowsA; ++rowA) {
        for (int colB = 0; colB < colsB; ++colB) {
            tmp = 0.0;
            for (int colA = 0; colA < colsA; ++colA) {
                tmp += A[rowA * colsA + colA] * B[colA * colsB + colB];
            }
            C[rowA * colsA + colB] = tmp;
        }
    }
    return C;
}

template <int rowsA, int colsA, int colsB>
float *matmul_loop_reordered(float *A, float *B) {
    float *C = new float[rowsA * colsB];
    for (int rowA = 0; rowA < rowsA; ++rowA) {
        for (int colA = 0; colA < colsA; ++colA) {
            for (int colB = 0; colB < colsB; ++colB) {
                C[rowA * colsA + colB] += A[rowA * colsA + colA] * B[colA * colsB + colB];
            }
        }
    }
    return C;
}

template <int rowsA, int colsA, int colsB, int tile_size>
float *matmul_tiled(float *A, float *B) {
    float *C = new float[rowsA * colsB];
    // multiply A[:, tile * tile_size : (tile + 1) * tile_size]
    // and B[ tile * tile_size : (tile + 1) * tile_size ,:]
    for (int tile = 0; tile < colsA / tile_size; ++tile) {
        for (int rowA = 0; rowA < rowsA; ++rowA) {
            for (int colA = tile * tile_size; colA < (tile + 1) * tile_size; ++colA) {
                for (int colB = 0; colB < colsB; ++colB) {
                    C[rowA * colsA + colB] += 
                        A[rowA * colsA + colA] * B[colA * colsB + colB];
                }
            }
        }
    }
    return C;
}

template <int rowsA, int colsA, int colsB, int tile_size>
void kernel(float *A, float *B, float *C, int start_row, int end_row, int start_col, int end_col) {
    for (int tile = 0; tile < colsA / tile_size; ++tile) {
        for (int rowA = start_row; rowA < end_row; ++rowA) {
            for (int colA = tile * tile_size; colA < (tile + 1) * tile_size; ++colA) {
                for (int colB = start_col; colB < end_col; ++colB) {
                    C[rowA * colsA + colB] += 
                        A[rowA * colsA + colA] * B[colA * colsB + colB];
                }
            }
        }
    }
}

template <int rowsA, int colsA, int colsB, int tile_size, int num_threads>
float *matmul_multithreaded(float *A, float *B) {
    float *C = new float[rowsA * colsB];
    int start, end;
    int block_size = rowsA / sqrt(num_threads);

    std::vector<std::thread> threads;
    int start_row, end_row, start_col, end_col;
    for (int row = 0; row < sqrt(num_threads); ++row) {
        start_row = row * block_size;
        end_row = row * block_size + block_size;
        for (int col = 0; col < sqrt(num_threads); ++col) {
            start_col = col * block_size;
            end_col = col * block_size + block_size;
            threads.push_back(
                std::thread(kernel<rowsA, colsA, colsB, tile_size>, A, B, C,
                    start_row, end_row, start_col, end_col)
            );
        }
    }
    for (auto &thread: threads) {
        thread.join();
    }
    return C;
}

template <int rowsA, int colsA, int colsB>
vec8 *matmul_simd8(float *A, float *B) {
    // original: rowsB * colsB = colsA * colsB
    // new: colsA * colsB / 8
    vec8 *B_vec8 = new vec8[colsA * colsB / 8];
    vec8 tmp;
    for (int row = 0; row < colsA; ++row) {
        for (int col = 0; col < colsB / 8; ++col) {
            tmp = {
                B[row * colsB + col*8],
                B[row * colsB + col*8 + 1],
                B[row * colsB + col*8 + 2],
                B[row * colsB + col*8 + 3],
                B[row * colsB + col*8 + 4],
                B[row * colsB + col*8 + 5],
                B[row * colsB + col*8 + 6],
                B[row * colsB + col*8 + 7],
            };
            B_vec8[row * colsB / 8 + col] = tmp;
        }
    }

    vec8 *C_vec8 = new vec8[rowsA * colsB / 8];
    for (int rowA = 0; rowA < rowsA; ++rowA) {
        // for each row of B
        for (int colA = 0; colA < colsA; ++colA) {
            // each iteration here is a 8 floats
            for (int colB = 0; colB < colsB / 8; ++colB) {
                C_vec8[rowA * colsB / 8 + colB] += A[rowA * colsA + colA] * B_vec8[colA * colsB / 8 + colB]; 
            }
        }
    }
    return C_vec8;
}

template <int rowsA, int colsA, int colsB>
vec16 *matmul_simd16(float *A, float *B) {
    // original: rowsB * colsB = colsA * colsB
    // new: colsA * colsB / 8
    vec16 *B_vec16 = new vec16[colsA * colsB / 16];
    vec16 tmp;
    for (int row = 0; row < colsA; ++row) {
        for (int col = 0; col < colsB / 16; ++col) {
            tmp = {
                B[row * colsB + col*16],
                B[row * colsB + col*16 + 1],
                B[row * colsB + col*16 + 2],
                B[row * colsB + col*16 + 3],
                B[row * colsB + col*16 + 4],
                B[row * colsB + col*16 + 5],
                B[row * colsB + col*16 + 6],
                B[row * colsB + col*16 + 7],
                B[row * colsB + col*16 + 8],
                B[row * colsB + col*16 + 9],
                B[row * colsB + col*16 + 10],
                B[row * colsB + col*16 + 11],
                B[row * colsB + col*16 + 12],
                B[row * colsB + col*16 + 13],
                B[row * colsB + col*16 + 14],
                B[row * colsB + col*16 + 15],
            };
            B_vec16[row * colsB / 16 + col] = tmp;
        }
    }

    vec16 *C_vec16 = new vec16[rowsA * colsB / 16];
    for (int rowA = 0; rowA < rowsA; ++rowA) {
        // for each row of B
        for (int colA = 0; colA < colsA; ++colA) {
            // each iteration here is a 8 floats
            for (int colB = 0; colB < colsB / 16; ++colB) {
                C_vec16[rowA * colsB / 16 + colB] += A[rowA * colsA + colA] * B_vec16[colA * colsB / 16 + colB]; 
            }
        }
    }
    return C_vec16;
}

int main() {
    srand (2025);
    test_equals<256, 256>(
        matmul_naive<256, 256, 256>,
        matmul_loop_reordered<256, 256, 256>,
        matmul_tiled<256, 256, 256, 8>,
        matmul_multithreaded<256, 256, 256, 1, 16>,
        matmul_simd8<256, 256, 256>,
        matmul_simd16<256, 256, 256>
    );

    int dim = 1024;
    float *A = randmat(dim, dim);
    float *B = randmat(dim, dim);

    std::cout << "naive: \n\t";
    float *C0 = run_and_time(matmul_naive<1024, 1024, 1024>, A, B);

    std::cout << "loop-reordered: \n\t";
    float *C1 = run_and_time(matmul_loop_reordered<1024, 1024, 1024>, A, B);

    // tile size = 4
    std::cout << "tile size 4: \n\t";
    float *C2 = run_and_time(matmul_tiled<1024, 1024, 1024, 16>, A, B);

    // tile size = 4, 4 threads
    std::cout << "tile size 4, 32 threads: \n\t";
    float *C3 = run_and_time(matmul_multithreaded<1024, 1024, 1024, 4, 4>, A, B);

    std::cout << "loop reordered, simd8: \n\t";
    vec8 *C4 = run_and_time_simd8(matmul_simd8<1024, 1024, 1024>, A, B);

    std::cout << "loop reordered, simd16: \n\t";
    vec16 *C5 = run_and_time_simd16(matmul_simd16<1024, 1024, 1024>, A, B);

    return 0;
}
