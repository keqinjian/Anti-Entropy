#include "greedy.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace ae::cuda {
namespace {
constexpr int parts = 128;

struct Pick {
    float value;
    int id;
};

__device__ Pick reduce(Pick a) {
    #pragma unroll
    for (int step = 16; step; step /= 2) {
        float b = __shfl_down_sync(0xffffffffu, a.value, step);
        int id = __shfl_down_sync(0xffffffffu, a.id, step);
        if (b > a.value || (b == a.value && id < a.id)) a = {b, id};
    }
    return a;
}

__device__ Pick block_max(Pick best) {
    __shared__ Pick partial[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    best = reduce(best);
    if (!lane) partial[warp] = best;
    __syncthreads();
    if (warp == 0)
        best = reduce(lane < blockDim.x / 32 ? partial[lane] : Pick{-CUDART_INF_F, -1});
    return best;
}

template<int groups, int threads>
__global__ void scan(const float* logits, int* ids, int cols, float* scratch) {
    const int row = blockIdx.y;
    logits += size_t(row) * cols;
    Pick best{-CUDART_INF_F, -1};
    // Visit IDs in increasing order. A NaN must win the reduction like +Inf
    // so the caller sees the sampler error even in a non-winning tile.
    #pragma unroll 8
    for (int i = blockIdx.x * threads + threadIdx.x; i < cols; i += groups * threads) {
        const float x = logits[i];
        const float value = isnan(x) ? CUDART_INF_F : x;
        if (value > best.value) best = {value, i};
    }
    best = block_max(best);
    if (threadIdx.x != 0) return;
    if constexpr (groups == 1) {
        ids[row] = best.value == CUDART_INF_F ? -2 : best.id;
    } else {
        float* dst = scratch + row * (2 * parts) + blockIdx.x;
        dst[0] = best.value;
        dst[parts] = __int_as_float(best.id);
    }
}

__global__ void finish(const float* scratch, int* ids, float* upper) {
    const float* src = scratch + blockIdx.x * (2 * parts) + threadIdx.x;
    Pick best = block_max({src[0], __float_as_int(src[parts])});
    if (threadIdx.x == 0) ids[blockIdx.x] = best.value == CUDART_INF_F ? -2 : best.id;
    if (upper && threadIdx.x < 32) {
        const float peak = __shfl_sync(0xffffffffu, best.value, 0);
        float mass = 0;
        #pragma unroll
        for (int i=0;i<parts;i+=32) mass += expf(src[i]-peak);
        #pragma unroll
        for (int i=16;i;i/=2) mass += __shfl_down_sync(0xffffffffu,mass,i);
        if (!threadIdx.x) upper[blockIdx.x] = 1.f / mass;
    }
}
}

cudaError_t check_kernel_image() {
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, finish);
}

void greedy(const float* logits, int* ids, int cols, int n, cudaStream_t stream, float* scratch, float* upper) {
    if (!n) return;
    if (scratch && cols >= greedy_parallel_min) {
        scan<parts, 256><<<dim3(parts, n), 256, 0, stream>>>(logits, ids, cols, scratch);
        finish<<<n, parts, 0, stream>>>(scratch, ids, upper);
    } else {
        scan<1, 512><<<dim3(1, n), 512, 0, stream>>>(logits, ids, cols, nullptr);
    }
}
}
