#pragma once
#include "backends/qwen_ops.cuh"

namespace ae::cuda::detail {
// Locate the containing bucket in two ballots. For long gate/up batches
// bucket e starts at e + floor(offset[e]/width), reserving enough tiles
// even for unaligned groups. Short batches use the original route offsets.
template<bool split, int width = 8>
__device__ __forceinline__ int bucket(const int* offsets, int key) {
    const int lane = threadIdx.x;
    int j = (lane + 1) * 8;
    int boundary = split ? j + offsets[j] / width : offsets[j];
    int e = 8 * __popc(__ballot_sync(0xffffffffu, boundary <= key));
    j = e + lane + 1;
    if (lane < 8) boundary = split ? j + offsets[j] / width : offsets[j];
    return e + __popc(__ballot_sync(0xffffffffu, lane < 8 && boundary <= key));
}

// Up to four tokens fit in one warp. Only the first route for each expert
// computes, preserving token/rank order across hits. Top-8 IDs are distinct.
__device__ __forceinline__ int direct_order(const Routes* top, int& expert, int (&order)[4]) {
    const int lane = threadIdx.x, first = blockIdx.y;
    const int id = lane < gridDim.y ? top[lane / 8].ids[lane % 8] : -1;
    expert = __shfl_sync(0xffffffffu, id, first);
    unsigned mask = __ballot_sync(0xffffffffu, id == expert);
    if (__ffs(mask) - 1 != first) return 0;
    const int n = __popc(mask);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        order[i] = __ffs(mask) - 1;
        mask &= mask - 1;
    }
    return n;
}

template<bool direct>
__device__ __forceinline__ int short_group(const Routes* top, const int* offsets, const int*& order,
                                           int& expert, int (&local)[4]) {
    if constexpr (direct) {
        order = local;
        return direct_order(top, expert, local);
    } else {
        const int first = blockIdx.y;
        expert = bucket<false>(offsets, first);
        if ((first - offsets[expert]) % 4) return 0;
        order += first;
        return offsets[expert + 1] - first;
    }
}
} // namespace ae::cuda::detail
