#include <stdio.h>
#include <math.h>
#include "error.cuh"
#include <cooperative_groups.h>
using namespace cooperative_groups;

#ifdef USE_DP
    typedef double real;
    #define VEC_SIZE 2
    typedef double2 Vec;
#else
    typedef float real;
    #define VEC_SIZE 4
    typedef float4 Vec;
#endif

const int NUM_REPEATS = 10;
const int N = 100000000;
const int M = sizeof(real) * N;
const int BLOCK_SIZE = 128;
const int GRID_SIZE = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
void timing_cpu(const real *x, const int N);
real reduce_cpu(const real *x, const int N);
void timing_gpu(real *h_x, real *d_x, const int N, const int method);
void timing_gpu_kernel(const real *h_x, real *d_x, const int N, const int method);
void launch_reduce(real *d_x, real *d_y, const int N, int method);
real reduce(real *d_x, const int N, const int method);
real reduce_1(real *d_x, const int N, const int method);
void __global__ reduce_global(real *d_x, real *d_y, const int N);
void __global__ reduce_shared(real *d_x, real *d_y, const int N);
void __global__ reduce_dynamic(real *d_x, real *d_y, const int N);
void __global__ reduce_shared_register(const real *d_x, real *d_y, const int N);
void __global__ reduce_atomic(const real *d_x, real *d_y, const int N);
void __global__ reduce_syncwarp(const real *d_x, real *d_y, const int N);
void __global__ reduce_shfl(const real *d_x, real *d_y, const int N);
void __global__ reduce_shfl2(const real *d_x, real *d_y, const int N);
void __global__ reduce_cp(const real *d_x, real *d_y, const int N);
void __global__ reduce_para(const real *d_x, real *d_y, const int N);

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
    // timing_gpu(h_x, d_x, N, 0);
    // printf("\nUsing static shared memory:\n");
    // timing_gpu(h_x, d_x, N, 1);
    // printf("\nUsing dynamic shared memory:\n");
    // timing_gpu(h_x, d_x, N, 2);
    // printf("\nUsing shared memory + registers:\n");
    // timing_gpu(h_x, d_x, N, 3);
    // printf("\nUsing atomic add:\n");
    // timing_gpu(h_x, d_x, N, 4);
    // printf("\nusing syncwarp:\n");
    // timing_gpu(h_x, d_x, N, 5);
    printf("\nusing shuffle:\n");
    timing_gpu(h_x, d_x, N, 6);
    // printf("\nusing shuffle 2:\n");
    // timing_gpu(h_x, d_x, N, 7);
    // printf("\nusing cooperative group:\n");
    // timing_gpu(h_x, d_x, N, 8);
    printf("\nparallelism:\n");
    timing_gpu(h_x, d_x, N, 9);
    printf("\nstatic:\n");
    timing_gpu(h_x, d_x, N, 10);
    printf("\nvectorized:\n");
    timing_gpu(h_x, d_x, N, 11);

    // printf("\nTiming GPU kernels only:\n");
    // printf("\nUsing global memory only:\n");
    // timing_gpu_kernel(h_x, d_x, N, 0);
    // printf("\nUsing static shared memory:\n");
    // timing_gpu_kernel(h_x, d_x, N, 1);
    // printf("\nUsing dynamic shared memory:\n");
    // timing_gpu_kernel(h_x, d_x, N, 2);
    // printf("\nUsing shared memory + registers:\n");
    // timing_gpu_kernel(h_x, d_x, N, 3);
    // printf("\nUsing atomic add:\n");
    // timing_gpu_kernel(h_x, d_x, N, 4);
    // printf("\nusing syncwarp:\n");
    // timing_gpu_kernel(h_x, d_x, N, 5);
    // printf("\nusing shuffle:\n");
    // timing_gpu_kernel(h_x, d_x, N, 6);
    // printf("\nusing shuffle 2:\n");
    // timing_gpu_kernel(h_x, d_x, N, 7);
    // printf("\nusing cooperative group:\n");
    // timing_gpu_kernel(h_x, d_x, N, 8);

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
    float t_err = sqrt(fmaxf(0.0f, t2_sum / NUM_REPEATS - t_ave * t_ave));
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

void __global__ reduce_global(real *d_x, real *d_y, const int N){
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

void __global__ reduce_shared(real *d_x, real *d_y, const int N){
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
        // LDS    // 读取 s_y[tid]
        // LDS    // 读取 s_y[tid + offset]
        // FADD   // 加法
        // STS    // 写回 s_y[tid]
        // BAR    // 同步
    }

    if(tid == 0){
        d_y[bid] = s_y[0];
    }
}

void __global__ reduce_dynamic(real *d_x, real *d_y, const int N){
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

void __global__ reduce_shared_register(const real *d_x, real *d_y, const int N){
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
        // 利用寄存器 val 省去读取 s_y[tid] 这一步
        // LDS    // 读取 s_y[tid + offset]
        // FADD   // 加法
        // STS    // 写回 s_y[tid]
        // BAR    // 同步
    }

    if(tid == 0){
        d_y[bid] = val;
    }
}

void __global__ reduce_atomic(const real *d_x, real *d_y, const int N){
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int start = bid * blockDim.x;
    int idx = start + tid;
    extern __shared__ real s_y[];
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
        atomicAdd(d_y, val);
    }
}

void __global__ reduce_syncwarp(const real *d_x, real *d_y, const int N){
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int start = bid * blockDim.x;
    int idx = start + tid;
    extern __shared__ real s_y[];
    real val = (idx < N) ? d_x[idx] : 0.0;
    s_y[tid] = val;
    __syncthreads();

    for(int offset = blockDim.x >> 1; offset >= 32; offset >>= 1){
        if(tid < offset){
            val += s_y[tid + offset];
            s_y[tid] = val;
        }
        __syncthreads();
    }
    if(tid < 32){
        for(int offset = 16; offset > 0; offset >>= 1){
            if(tid < offset){
                val += s_y[tid + offset];
                s_y[tid] = val;
            }
            __syncwarp(); // unsigned mask = 0xffffffff
        }
    }
    if(tid == 0){
        atomicAdd(d_y, val);
    }
}

void __global__ reduce_shfl(const real *d_x, real *d_y, const int N){
    const unsigned FULL_MASK = 0xffffffff;
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int start = bid * blockDim.x;
    int idx = start + tid;
    extern __shared__ real s_y[];
    real val = (idx < N) ? d_x[idx] : 0.0;
    s_y[tid] = val;
    __syncthreads();

    for(int offset = blockDim.x >> 1; offset >= 32; offset >>= 1){
        if(tid < offset){
            val += s_y[tid + offset];
            s_y[tid] = val;
        }
        __syncthreads();
    }
    if(tid < 32){
        for(int offset = 16; offset > 0; offset >>= 1){
            val += __shfl_down_sync(FULL_MASK, val, offset);
        }
    }
    if(tid == 0){
        atomicAdd(d_y, val);
    }
}

__device__ real warp_sum(real val){
    const unsigned FULL_MASK = 0xffffffff;
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(FULL_MASK, val, offset);
    return val;  // 只有 lane 0 持有整个 warp 的和
}
void __global__ reduce_shfl2(const real *d_x, real *d_y, const int N){
    static_assert(BLOCK_SIZE % 32 == 0, "full warps required");
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int start = bid * blockDim.x;
    int idx = start + tid;
    real val = (idx < N) ? d_x[idx] : real(0);

    int lane = tid % 32;
    int warp = tid / 32;
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    __shared__ real partial[NUM_WARPS];

    val = warp_sum(val);
    if (lane == 0) partial[warp] = val;
    __syncthreads();

    if (warp == 0) {
        val = (lane < NUM_WARPS) ? partial[lane] : real(0);
        val = warp_sum(val);
        if (lane == 0) atomicAdd(d_y, val);
    }
}

void __global__ reduce_cp(const real *d_x, real *d_y, const int N){
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int start = bid * blockDim.x;
    int idx = start + tid;
    extern __shared__ real s_y[];
    real val = (idx < N) ? d_x[idx] : 0.0;
    s_y[tid] = val;
    __syncthreads();

    for(int offset = blockDim.x >> 1; offset >= 32; offset >>= 1){
        if(tid < offset){
            val += s_y[tid + offset];
            s_y[tid] = val;
        }
        __syncthreads();
    }
    thread_block_tile<32> group = tiled_partition<32>(this_thread_block());
    if(tid < 32){
        for(int offset = group.size() >> 1; offset > 0; offset >>= 1){
            val += group.shfl_down(val, offset);
        }
    }
    if(tid == 0){
        atomicAdd(d_y, val);
    }
}

void timing_gpu(real *h_x, real *d_x, const int N, const int method){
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

        if(method >= 9){
            sum = reduce_1(d_x, N, method);
        }
        else{
            sum = reduce(d_x, N, method);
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

    printf("sum = %f.\n", sum);
    float t_ave = t_sum / NUM_REPEATS;
    float t_err = sqrt(fmaxf(0.0f, t2_sum / NUM_REPEATS - t_ave * t_ave));
    printf("Time = %g +- %g ms.\n", t_ave, t_err);
}

void timing_gpu_kernel(const real *h_x, real *d_x, const int N, const int method){
    int ymem;
    if(method >= 4){ //atomic
        ymem = sizeof(real);
    }
    else{
        ymem = GRID_SIZE * sizeof(real);
    }
    real *h_y = (real *)malloc(ymem);
    real *d_y;
    CHECK(cudaMalloc(&d_y, ymem));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaMemcpy(d_x, h_x, M, cudaMemcpyHostToDevice));

    float t_sum = 0.0, t2_sum = 0.0;
    for(int repeat = 0; repeat <= NUM_REPEATS; ++repeat){
        // reduce_global modifies d_x in place. Restore the input before timing.
        if(method == 0 && repeat > 0){
            CHECK(cudaMemcpy(d_x, h_x, M, cudaMemcpyHostToDevice));
        }
        if(method >= 4){
            CHECK(cudaMemset(d_y, 0, sizeof(real)));
        }

        CHECK(cudaEventRecord(start));
        launch_reduce(d_x, d_y, N, method);
        CHECK(cudaEventRecord(stop));

        CHECK(cudaGetLastError());
        CHECK(cudaEventSynchronize(stop));
        if(repeat == 0) continue;  // Warm-up

        float elapsed_time;
        CHECK(cudaEventElapsedTime(&elapsed_time, start, stop));
        // printf("Time = %g ms.\n", elapsed_time);
        t_sum += elapsed_time;
        t2_sum += elapsed_time * elapsed_time;
    }

    // Read back only the last run, outside the timed region.
    CHECK(cudaMemcpy(h_y, d_y, ymem, cudaMemcpyDeviceToHost));
    real sum = 0.0;
    if(method >= 4){
        sum = h_y[0];
    }
    else{
        for(int n = 0; n < GRID_SIZE; ++n){
            sum += h_y[n];
        }
    }

    printf("sum = %f.\n", sum);
    float t_ave = t_sum / NUM_REPEATS;
    float t_err = sqrt(fmaxf(0.0f, t2_sum / NUM_REPEATS - t_ave * t_ave));
    printf("Kernel time = %g +- %g ms.\n", t_ave, t_err);

    free(h_y);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(d_y));
}

void launch_reduce(real *d_x, real *d_y, const int N, int method){
    switch(method){
        case 0:
            reduce_global<<<GRID_SIZE, BLOCK_SIZE>>>(d_x, d_y, N);
            break;
        case 1:
            reduce_shared<<<GRID_SIZE, BLOCK_SIZE>>>(d_x, d_y, N);
            break;
        case 2:
            reduce_dynamic<<<GRID_SIZE, BLOCK_SIZE, BLOCK_SIZE * sizeof(real)>>>(d_x, d_y, N);
            break;
        case 3:
            reduce_shared_register<<<GRID_SIZE, BLOCK_SIZE>>>(d_x, d_y, N);
            break;
        case 4:
            reduce_atomic<<<GRID_SIZE, BLOCK_SIZE, BLOCK_SIZE * sizeof(real)>>>(d_x, d_y, N);
            break;
        case 5:
            reduce_syncwarp<<<GRID_SIZE, BLOCK_SIZE, BLOCK_SIZE * sizeof(real)>>>(d_x, d_y, N);
            break;
        case 6:
            reduce_shfl<<<GRID_SIZE, BLOCK_SIZE, BLOCK_SIZE * sizeof(real)>>>(d_x, d_y, N);
            break;
        case 7:
            reduce_shfl2<<<GRID_SIZE, BLOCK_SIZE>>>(d_x, d_y, N);
            break;
        case 8:
            reduce_cp<<<GRID_SIZE, BLOCK_SIZE, BLOCK_SIZE * sizeof(real)>>>(d_x, d_y, N);
            break;
        default:
            printf("Error: wrong method\n");
            exit(1);
    }
}

real reduce(real *d_x, const int N, const int method){
    int ymem;
    if(method >= 4){ //atomic
        ymem = sizeof(real);
    }
    else{
        ymem = GRID_SIZE * sizeof(real);
    }
    real *h_y = (real *)malloc(ymem);
    real *d_y;
    CHECK(cudaMalloc(&d_y, ymem));
    if(method >= 4){
        CHECK(cudaMemset(d_y, 0, sizeof(real)));
    }

    launch_reduce(d_x, d_y, N, method);
    CHECK(cudaGetLastError());

    CHECK(cudaMemcpy(h_y, d_y, ymem, cudaMemcpyDeviceToHost));
    real result = 0.0;
    if(method >= 4){
        result = h_y[0];
    }
    else{
        for(int n = 0; n < GRID_SIZE; n++){
            result += h_y[n];
        }
    }

    free(h_y);
    CHECK(cudaFree(d_y));
    return result;
}

void __global__ reduce_para(const real *d_x, real *d_y, const int N){
    const unsigned FULL_MASK = 0xffffffff;
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int start = bid * blockDim.x;
    int stride = gridDim.x * blockDim.x;
    extern __shared__ real s_y[];
    real val = 0.0;
    for(int idx = start + tid; idx < N; idx += stride){
        val += d_x[idx];
    }
    s_y[tid] = val;
    __syncthreads();

    for(int offset = blockDim.x >> 1; offset >= 32; offset >>= 1){
        if(tid < offset){
            val += s_y[tid + offset];
            s_y[tid] = val;
        }
        __syncthreads();
    }
    if(tid < 32){
        for(int offset = 16; offset > 0; offset >>= 1){
            val += __shfl_down_sync(FULL_MASK, val, offset);
        }
    }
    if(tid == 0){
        d_y[bid] = val;
    }
}

__device__ __forceinline__ real vec_sum(const Vec& v){
#ifdef USE_DP
    return v.x + v.y;
#else
    return v.x + v.y + v.z + v.w;
#endif
}
__global__ void reduce_vec(const real *d_x, real *d_y, const int N){
    const unsigned FULL_MASK = 0xffffffff;
    int tid   = threadIdx.x;
    int bid   = blockIdx.x;
    int start = bid * blockDim.x;
    int stride = gridDim.x * blockDim.x;
    int gtid   = start + tid;

    extern __shared__ real s_y[];
    real val = 0.0;

    // 向量化主循环
    const Vec *vec_x = reinterpret_cast<const Vec*>(d_x);
    int vec_N = N / VEC_SIZE;

    for (int i = gtid; i < vec_N; i += stride){
        Vec v = vec_x[i];
        val += vec_sum(v);
    }

    // 尾部不足一个 Vec 的元素
    int tail_start = vec_N * VEC_SIZE;
    if (gtid < N - tail_start){
        val += d_x[tail_start + gtid];
    }

    // 后续 block 内归约不变
    s_y[tid] = val;
    __syncthreads();

    for(int offset = blockDim.x >> 1; offset >= 32; offset >>= 1){
        if(tid < offset){
            val += s_y[tid + offset];
            s_y[tid] = val;
        }
        __syncthreads();
    }

    if(tid < 32){
        for(int offset = 16; offset > 0; offset >>= 1){
            val += __shfl_down_sync(FULL_MASK, val, offset);
        }
    }

    if(tid == 0){
        d_y[bid] = val;
    }
}

const int grid_size = 5120;
__device__ __align__(16) real static_y[grid_size]; 

real reduce_1(real *d_x, const int N, const int method){
    int ymem = grid_size * sizeof(real);
    int smem = BLOCK_SIZE * sizeof(real);

    real h_y[1] = {0};
    real *d_y;
    if(method == 9){
        CHECK(cudaMalloc(&d_y, ymem));
    }
    if(method >= 10){
        CHECK(cudaGetSymbolAddress((void**)&d_y, static_y));
    }

    if(method == 11){
        reduce_vec<<<grid_size, BLOCK_SIZE, smem>>>(d_x, d_y, N);
        reduce_vec<<<1, BLOCK_SIZE, smem>>>(d_y, d_y, grid_size);
    }
    else{
        reduce_para<<<grid_size, BLOCK_SIZE, smem>>>(d_x, d_y, N);
        reduce_para<<<1, BLOCK_SIZE, smem>>>(d_y, d_y, grid_size);
    }

    CHECK(cudaMemcpy(h_y, d_y, sizeof(real), cudaMemcpyDeviceToHost));
    // CHECK(cudaMemcpyFromSymbol(h_y, static_y, sizeof(real)); // also ok
    if(method == 9){
        CHECK(cudaFree(d_y));
    }

    return h_y[0];
}
