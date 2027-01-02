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

// Each warp groups four tokens' top-8 routes. Tiles are independent and
// write absolute token/rank slots, so a partial last tile needs no padding.
__device__ __forceinline__ int direct_order(const Routes* top, int& expert, int (&order)[4], int base=0) {
    const int first = blockIdx.y - base;
    const int lane = base + threadIdx.x;
    const int id = lane < gridDim.y ? top[lane / 8].ids[lane % 8] : -1;
    expert = __shfl_sync(0xffffffffu, id, first);
    unsigned mask = __ballot_sync(0xffffffffu, id == expert);
    if (__ffs(mask) - 1 != first) return 0;
    const int n = __popc(mask);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        order[i] = base + __ffs(mask) - 1;
        mask &= mask - 1;
    }
    return n;
}

// Join the two halves of an eight-token window when all hits fit the
// four-dot microkernel. Hot experts keep one owner per half. No sorting,
// cross-CTA coordination or additional workspace.
__device__ __forceinline__ int window_order(const Routes* top, int& expert, int (&order)[4]) {
    const int base = blockIdx.y & ~63u, first = blockIdx.y - base;
    const int lane = base + threadIdx.x;
    const int a = lane < gridDim.y ? top[lane / 8].ids[lane % 8] : -1;
    const int b = lane + 32 < gridDim.y ? top[lane / 8 + 4].ids[lane % 8] : -1;
    expert = __shfl_sync(~0u, first < 32 ? a : b, first & 31);
    const unsigned lo = __ballot_sync(~0u, a == expert);
    const unsigned hi = __ballot_sync(~0u, b == expert);
    unsigned long long mask = lo | (static_cast<unsigned long long>(hi) << 32);
    if (__popcll(mask) > 4)
        mask &= first < 32 ? 0xffffffffull : 0xffffffff00000000ull;
    if (__ffsll(mask) - 1 != first) return 0;
    const int n = __popcll(mask);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        order[i] = base + __ffsll(mask) - 1;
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
