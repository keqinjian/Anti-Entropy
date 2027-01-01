#pragma once
#include <cuda_runtime.h>

namespace ae::cuda {
// GP100 (SM60) has no packed signed-byte dot instruction. Unpack only on
// that target; GP10x and all later architectures keep their native DP4A.
__device__ __forceinline__ int signed_byte_dot(int a,int b,int sum=0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a,b,sum);
#else
    unsigned accumulator=unsigned(sum);
    #pragma unroll
    for (int shift=0;shift<32;shift+=8) {
        const int x=int(((unsigned(a)>>shift)&255u)^128u)-128;
        const int y=int(((unsigned(b)>>shift)&255u)^128u)-128;
        accumulator+=unsigned(x*y);
    }
    return int(accumulator);
#endif
}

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
