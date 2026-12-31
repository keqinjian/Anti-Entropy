#pragma once
#include <cuda_runtime.h>

namespace ae::cuda {
// A butterfly reduction leaves sum i with lane i. Each round splits
// ownership of the partial sums while preserving the FP32 addition tree.
template<int step = 16, int count>
__device__ __forceinline__ float transpose_sum(float (&sums)[count], int lane) {
    static_assert(count <= 32 && (count & (count - 1)) == 0);
    if constexpr (step >= count) {
        #pragma unroll
        for (int i = 0; i < count; ++i)
            sums[i] += __shfl_down_sync(0xffffffffu, sums[i], step);
    } else {
        #pragma unroll
        for (int i = 0; i < step; ++i) {
            float a = sums[i], b = sums[i + step];
            const float send = (lane & step) ? a : b;
            sums[i] = ((lane & step) ? b : a) + __shfl_xor_sync(0xffffffffu, send, step);
        }
    }
    if constexpr (step > 1) return transpose_sum<step / 2>(sums, lane);
    else return sums[0];
}

} // namespace ae::cuda
