#include <stdio.h>
#include <math.h>
#include "error.cuh"

#ifdef USE_DP
    typedef double real;
#else
    typedef float real;
#endif

const int NUM_REPEATS = 10;
const int TILE_DIM = 32;

__global__ void copy(const real *A, real *B, const int N);
__global__ void transpose1(const real *A, real *B, const int N);
__global__ void transpose2(const real *A, real *B, const int N);
__global__ void transpose3(const real *A, real *B, const int N);
__global__ void transpose_shared1(const real *A, real *B, const int N);
__global__ void transpose_shared2(const real *A, real *B, const int N);
__global__ void transpose_shared3(const real *A, real *B, const int N);
void timing(const real *d_A, real *d_B, const int N, const int task);
void print_matrix(const int N, const real *A);
void check_copy(const real *A, const real *B, const int N);
void check_transpose(const real *A, const real *B, const int N);

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        printf("usage: %s N\n", argv[0]);
        exit(1);
    }

    const int N = atoi(argv[1]);
    if (N > 10000)
    {
        printf("N should <=10000");
        exit(1);
    }
    const int N2 = N * N;
    const int M = N2 * sizeof(real);
    real *h_A = (real *)malloc(M);
    real *h_B = (real *)malloc(M);
    for(int n = 0; n < N2; ++n){
        h_A[n] = n;
    }
    real* d_A, *d_B;
    CHECK(cudaMalloc(&d_A, M));
    CHECK(cudaMalloc(&d_B, M));
    CHECK(cudaMemcpy(d_A, h_A, M, cudaMemcpyHostToDevice));

    printf("\ncopy:\n");
    timing(d_A, d_B, N, 0);
    CHECK(cudaMemcpy(h_B, d_B, M, cudaMemcpyDeviceToHost));
    check_copy(h_A, h_B, N);

    printf("\ntranspose with coalesced read:\n");
    timing(d_A, d_B, N, 1);
    CHECK(cudaMemcpy(h_B, d_B, M, cudaMemcpyDeviceToHost));
    check_transpose(h_A, h_B, N);

    printf("\ntranspose with coalesced write:\n");
    timing(d_A, d_B, N, 2);
    CHECK(cudaMemcpy(h_B, d_B, M, cudaMemcpyDeviceToHost));
    check_transpose(h_A, h_B, N);

    printf("\ntranspose with coalesced write and __ldg read:\n");
    timing(d_A, d_B, N, 3);
    CHECK(cudaMemcpy(h_B, d_B, M, cudaMemcpyDeviceToHost));
    check_transpose(h_A, h_B, N);

    printf("\ntranspose with shared memory bank conflict:\n");
    timing(d_A, d_B, N, 4);
    CHECK(cudaMemcpy(h_B, d_B, M, cudaMemcpyDeviceToHost));
    check_transpose(h_A, h_B, N);

    printf("\ntranspose with shared memory padding:\n");
    timing(d_A, d_B, N, 5);
    CHECK(cudaMemcpy(h_B, d_B, M, cudaMemcpyDeviceToHost));
    check_transpose(h_A, h_B, N);

    printf("\ntranspose with shared memory XOR swizzle:\n");
    CHECK(cudaMemset(d_B, 0, M));
    timing(d_A, d_B, N, 6);
    CHECK(cudaMemcpy(h_B, d_B, M, cudaMemcpyDeviceToHost));
    check_transpose(h_A, h_B, N);

    free(h_A);
    free(h_B);
    CHECK(cudaFree(d_A));
    CHECK(cudaFree(d_B));
    return 0;
}

void check_copy(const real *A, const real *B, const int N){
    const int N2 = N * N;
    for (int n = 0; n < N2; ++n)
    {
        if (fabs(A[n] - B[n]) > 1e-5)
        {
            printf("copy check FAILED");
            return;
        }
    }
    printf("copy check pass\n");
    // if (N <= 10)
    // {
    //     printf("A =\n");
    //     print_matrix(N, A);
    //     printf("\nB =\n");
    //     print_matrix(N, B);
    // }
}

void check_transpose(const real *A, const real *B, const int N){
    for (int ny = 0; ny < N; ++ny)
    {
        for (int nx = 0; nx < N; ++nx)
        {
            real expected = A[nx * N + ny];
            real got      = B[ny * N + nx];
            if (fabs(expected - got) > 1e-5)
            {
                printf("transpose check FAILED");
                return;
            }
        }
    }
    printf("transpose check pass\n");
    // if (N <= 10)
    // {
    //     printf("A =\n");
    //     print_matrix(N, A);
    //     printf("B =\n");
    //     print_matrix(N, B);
    // }
}

void print_matrix(const int N, const real *A){
    for (int ny = 0; ny < N; ny++)
    {
        for (int nx = 0; nx < N; nx++)
        {
            printf("%g\t", A[ny * N + nx]);
        }
        printf("\n");
    }
}

void timing(const real *d_A, real *d_B, const int N, const int task){
    const int grid_size_x = (N + TILE_DIM - 1) / TILE_DIM;
    const int grid_size_y = grid_size_x;
    const dim3 block_size(TILE_DIM, TILE_DIM);
    const dim3 grid_size(grid_size_x,grid_size_y);

    float t_sum = 0;
    float t2_sum = 0;
    for (int repeat = 0; repeat <= NUM_REPEATS; ++repeat)
    {
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        CHECK(cudaEventRecord(start));
        cudaEventQuery(start);

        switch(task){
            case 0:
                copy<<<grid_size, block_size>>>(d_A, d_B, N);
                break;
            case 1:
                transpose1<<<grid_size, block_size>>>(d_A, d_B, N);
                break;
            case 2:
                transpose2<<<grid_size, block_size>>>(d_A, d_B, N);
                break;
            case 3:
                transpose3<<<grid_size, block_size>>>(d_A, d_B, N);
                break;
            case 4:
                transpose_shared1<<<grid_size, block_size>>>(d_A, d_B, N);
                break;
            case 5:
                transpose_shared2<<<grid_size, block_size>>>(d_A, d_B, N);
                break;
            case 6:
                transpose_shared3<<<grid_size, block_size>>>(d_A, d_B, N);
                break;
            default:
                printf("Error: wrong task\n");
                exit(1);
                break;
        }

        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        
        float elapsed_time;
        CHECK(cudaEventElapsedTime(&elapsed_time, start, stop));
        // printf("Time = %g ms.\n", elapsed_time);

        if (repeat > 0)
        {
            t_sum += elapsed_time;
            t2_sum += elapsed_time * elapsed_time;
        }

        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
    }

    float t_ave = t_sum / NUM_REPEATS;
    float t_err = sqrt(t2_sum / NUM_REPEATS - t_ave * t_ave);
    printf("Time = %g +- %g ms.\n", t_ave, t_err);
}

__global__ void copy(const real *A, real *B, const int N){
    // 读A合并 写B合并
    int nx = blockIdx.x * blockDim.x + threadIdx.x;
    int ny = blockIdx.y * blockDim.y + threadIdx.y;
    int idx = ny * N + nx;
    if(nx < N && ny < N){
        B[idx] = A[idx];
    }
}

__global__ void transpose1(const real *A, real *B, const int N){
    // 读A合并 写B非合并
    int nx = blockIdx.x * blockDim.x + threadIdx.x;
    int ny = blockIdx.y * blockDim.y + threadIdx.y;
    int idxA = ny * N + nx;
    int idxB = nx * N + ny;
    if(nx < N && ny < N){
        B[idxB] = A[idxA];
    }
}

__global__ void transpose2(const real *A, real *B, const int N){
    // 读A非合并 写B合并
    int nx = blockIdx.x * blockDim.x + threadIdx.x;
    int ny = blockIdx.y * blockDim.y + threadIdx.y;
    int idxA = nx * N + ny;
    int idxB = ny * N + nx;
    if(nx < N && ny < N){
        B[idxB] = A[idxA];
    }
}

__global__ void transpose3(const real *A, real *B, const int N){
    // 读A非合并 写B合并
    int nx = blockIdx.x * blockDim.x + threadIdx.x;
    int ny = blockIdx.y * blockDim.y + threadIdx.y;
    int idxA = nx * N + ny;
    int idxB = ny * N + nx;
    if(nx < N && ny < N){
        B[idxB] = __ldg(&A[idxA]);
    }
}

__global__ void transpose_shared1(const real *A, real *B, const int N){
    // 这里TILE_DIM=32，写B的时候同一个warp访问S + (tidx * 32 + tidy)间隔32，属于同一个bank，有32-way bank conflict
    __shared__ real S[TILE_DIM][TILE_DIM];
    int bx = blockIdx.x * blockDim.x;
    int by = blockIdx.y * blockDim.y;
    int tidx = threadIdx.x;
    int tidy = threadIdx.y;
    int nx = bx + tidx;
    int ny = by + tidy;
    int idx = ny * N + nx;
    if(nx < N && ny < N){
        S[tidy][tidx] = A[idx];
    }
    __syncthreads();

    nx = by + tidx;
    ny = bx + tidy;
    idx = ny * N + nx;
    if(nx < N && ny < N){
        B[idx] = S[tidx][tidy];
    }
}

__global__ void transpose_shared2(const real *A, real *B, const int N){
    // 加上padding之后，同一个warp访问S + (tidx * 33 + tidy)间隔33，分到不同bank里面，没有冲突
    __shared__ real S[TILE_DIM][TILE_DIM + 1];
    int bx = blockIdx.x * blockDim.x;
    int by = blockIdx.y * blockDim.y;
    int tidx = threadIdx.x;
    int tidy = threadIdx.y;
    int nx = bx + tidx;
    int ny = by + tidy;
    int idx = ny * N + nx;
    if(nx < N && ny < N){
        S[tidy][tidx] = A[idx];
    }
    __syncthreads();

    nx = by + tidx;
    ny = bx + tidy;
    idx = ny * N + nx;
    if(nx < N && ny < N){
        B[idx] = S[tidx][tidy];
    }
}

__global__ void transpose_shared3(const real *A, real *B, const int N){
    // swizzle：逻辑位置 (row, col) 存在 S[row][col ^ row]，无需 padding。
    __shared__ real S[TILE_DIM][TILE_DIM];
    const int bx = blockIdx.x * blockDim.x;
    const int by = blockIdx.y * blockDim.y;
    const int tidx = threadIdx.x;
    const int tidy = threadIdx.y;
    const int col = tidx ^ tidy;  // 交换行列后，tidy ^ tidx 仍是同一个物理列

    if (bx + tidx < N && by + tidy < N){
        S[tidy][col] = A[(by + tidy) * N + bx + tidx];
    }
    __syncthreads();

    if (by + tidx < N && bx + tidy < N){
        B[(bx + tidy) * N + by + tidx] = S[tidx][col];
    }
}
