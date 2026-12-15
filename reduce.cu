#include <stdio.h>
#include <math.h>
#include "error.cuh"

#ifdef USE_DP
    typedef double real;
#else
    typedef float real;
#endif

const int NUM_REPEATS = 10;
const int N = 100000000;
const int M = sizeof(real) * N;
const int BLOCK_SIZE = 256;
const int GRID_SIZE = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
void timing_cpu(const real *x, const int N);
real reduce_cpu(const real *x, const int N);
void timing_gpu(real *h_x, real *d_x, const int method);
void timing_gpu_kernel(const real *h_x, real *d_x, const int method);
void launch_reduce(real *d_x, real *d_y, int method);
real reduce(real *d_x, const int method);
void __global__ reduce_global(real *d_x, real *d_y);
void __global__ reduce_shared(real *d_x, real *d_y);
void __global__ reduce_dynamic(real *d_x, real *d_y);
void __global__ reduce_shared_register(const real *d_x, real *d_y);

int main(void)
{
    real *h_x = (real *) malloc(M);
    for (int n = 0; n < N; ++n)
    {
        h_x[n] = 1.23;
    }
    real *d_x;
    CHECK(cudaMalloc(&d_x, M));

    // printf("Timing CPU:\n");
    // timing_cpu(h_x, N);

    // printf("\nTiming GPU:\n");
    // printf("\nUsing global memory only:\n");
    // timing_gpu(h_x, d_x, 0);
    // printf("\nUsing static shared memory:\n");
    // timing_gpu(h_x, d_x, 1);
    // printf("\nUsing dynamic shared memory:\n");
    // timing_gpu(h_x, d_x, 2);
    // printf("\nUsing shared memory + registers:\n");
    // timing_gpu(h_x, d_x, 3);

    printf("\nTiming GPU kernels only:\n");
    printf("\nUsing global memory only:\n");
    timing_gpu_kernel(h_x, d_x, 0);
    printf("\nUsing static shared memory:\n");
    timing_gpu_kernel(h_x, d_x, 1);
    printf("\nUsing dynamic shared memory:\n");
    timing_gpu_kernel(h_x, d_x, 2);
    printf("\nUsing shared memory + registers:\n");
    timing_gpu_kernel(h_x, d_x, 3);

    free(h_x);
    CHECK(cudaFree(d_x));
    return 0;
}

void timing_cpu(const real *x, const int N){
    real sum = 0;
    float t_sum = 0;
    float t2_sum = 0;
    for (int repeat = 0; repeat <= NUM_REPEATS; ++repeat)
    {
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        CHECK(cudaEventRecord(start));
        cudaEventQuery(start);

        sum = reduce_cpu(x, N);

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

    printf("sum = %f.\n", sum);
    float t_ave = t_sum / NUM_REPEATS;
    float t_err = sqrt(t2_sum / NUM_REPEATS - t_ave * t_ave);
    printf("Time = %g +- %g ms.\n", t_ave, t_err);
}

real reduce_cpu(const real *x, const int N){
    real sum = 0.0;
    for (int n = 0; n < N; ++n)
    {
        sum += x[n];
    }
    return sum;
}

void __global__ reduce_global(real *d_x, real *d_y){
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int start = bid * blockDim.x;
    real *x = d_x + start;

    for(int offset = blockDim.x >> 1; offset > 0; offset >>= 1){
        if(tid < offset){
            int idx = start + tid + offset;
            if(idx < N){
                x[tid] += x[tid + offset];
            }
        }
        __syncthreads();
    }

    if(tid == 0){
        d_y[bid] = x[0];
    }
}

void __global__ reduce_shared(real *d_x, real *d_y){
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int start = bid * blockDim.x;
    int idx = start + tid;
    __shared__ real s_y[BLOCK_SIZE];
    s_y[tid] = (idx < N) ? d_x[idx] : 0.0;
    __syncthreads();

    for(int offset = blockDim.x >> 1; offset > 0; offset >>= 1){
        if(tid < offset){
            s_y[tid] += s_y[tid + offset];
        }
        __syncthreads();
    }

    if(tid == 0){
        d_y[bid] = s_y[0];
    }
}

void __global__ reduce_dynamic(real *d_x, real *d_y){
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int start = bid * blockDim.x;
    int idx = start + tid;
    extern __shared__ real s_y[];
    s_y[tid] = (idx < N) ? d_x[idx] : 0.0;
    __syncthreads();

    for(int offset = blockDim.x >> 1; offset > 0; offset >>= 1){
        if(tid < offset){
            s_y[tid] += s_y[tid + offset];
        }
        __syncthreads();
    }

    if(tid == 0){
        d_y[bid] = s_y[0];
    }
}

void __global__ reduce_shared_register(const real *d_x, real *d_y){
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;
    __shared__ real s_y[BLOCK_SIZE];

    // Keep our partial sum in a register and share it with other threads.
    real val = (idx < N) ? d_x[idx] : 0.0;
    s_y[tid] = val;
    __syncthreads();

    for(int offset = blockDim.x >> 1; offset > 0; offset >>= 1){
        if(tid < offset){
            val += s_y[tid + offset];
            s_y[tid] = val;
        }
        __syncthreads();
    }

    if(tid == 0){
        d_y[bid] = val;
    }
}

void timing_gpu(real *h_x, real *d_x, const int method){
    real sum = 0;
    float t_sum = 0;
    float t2_sum = 0;
    for(int repeat = 0; repeat <= NUM_REPEATS; repeat++){
        CHECK(cudaMemcpy(d_x, h_x, M, cudaMemcpyHostToDevice));

        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        CHECK(cudaEventRecord(start));
        cudaEventQuery(start);

        sum = reduce(d_x, method);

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

    printf("sum = %f.\n", sum);
    float t_ave = t_sum / NUM_REPEATS;
    float t_err = sqrt(t2_sum / NUM_REPEATS - t_ave * t_ave);
    printf("Time = %g +- %g ms.\n", t_ave, t_err);
}

void launch_reduce(real *d_x, real *d_y, int method){
    switch(method){
        case 0:
            reduce_global<<<GRID_SIZE, BLOCK_SIZE>>>(d_x, d_y);
            break;
        case 1:
            reduce_shared<<<GRID_SIZE, BLOCK_SIZE>>>(d_x, d_y);
            break;
        case 2:
            reduce_dynamic<<<GRID_SIZE, BLOCK_SIZE, BLOCK_SIZE * sizeof(real)>>>(d_x, d_y);
            break;
        case 3:
            reduce_shared_register<<<GRID_SIZE, BLOCK_SIZE>>>(d_x, d_y);
            break;
        default:
            printf("Error: wrong method\n");
            exit(1);
    }
}

void timing_gpu_kernel(const real *h_x, real *d_x, const int method){
    const size_t ymem = GRID_SIZE * sizeof(real);
    real *d_y;
    CHECK(cudaMalloc(&d_y, ymem));
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    double t_sum = 0.0, t2_sum = 0.0;
    for(int repeat = 0; repeat <= NUM_REPEATS; ++repeat){
        // reduce_global modifies d_x in place. Restore the input before timing.
        CHECK(cudaMemcpy(d_x, h_x, M, cudaMemcpyHostToDevice));

        CHECK(cudaEventRecord(start));
        launch_reduce(d_x, d_y, method);
        CHECK(cudaEventRecord(stop));

        CHECK(cudaGetLastError());
        CHECK(cudaEventSynchronize(stop));
        if(repeat == 0) continue;  // Warm-up

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        t_sum += ms;
        t2_sum += (double)ms * ms;
    }

    // Read back only the last run, outside the timed region.
    real *h_y = (real *)malloc(ymem);
    CHECK(cudaMemcpy(h_y, d_y, ymem, cudaMemcpyDeviceToHost));
    double sum = 0.0;
    for(int n = 0; n < GRID_SIZE; ++n){
        sum += h_y[n];
    }

    const double avg = t_sum / NUM_REPEATS;
    const double stddev = sqrt(fmax(0.0, t2_sum / NUM_REPEATS - avg * avg));
    printf("sum = %f.\n", sum);
    printf("Kernel time = %g +- %g ms.\n", avg, stddev);

    free(h_y);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(d_y));
}

real reduce(real *d_x, const int method){
    const size_t ymem = GRID_SIZE * sizeof(real);
    real *h_y = (real *)malloc(ymem);
    real *d_y;
    CHECK(cudaMalloc(&d_y, ymem));

    launch_reduce(d_x, d_y, method);
    CHECK(cudaGetLastError());

    CHECK(cudaMemcpy(h_y, d_y, ymem, cudaMemcpyDeviceToHost));
    real result = 0.0;
    for(int n = 0; n < GRID_SIZE; n++){
        result += h_y[n];
    }

    free(h_y);
    CHECK(cudaFree(d_y));
    return result;
}
