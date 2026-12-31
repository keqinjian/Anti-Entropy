#pragma once
#include "matvec.detail.cuh"
#include "backends/warp.cuh"

namespace ae::cuda::detail {

// One warp per output channel. Reuse each decoded quartet across tokens
// and preserve the scalar matvec FMA sequence within each lane.
template<int N, int Cols, int Warps, int Cached = N>
__device__ __forceinline__ void verify_channels(const Q8x4* __restrict__ weights,
                                               const float4* __restrict__ input,
                                               float* __restrict__ out, int pitch, float4* cache) {
    static_assert(Cols % 2048 == 0 && N >= 2 && N <= 4 && Cached <= N);
    const int lane = threadIdx.x, warp = threadIdx.y, row = blockIdx.x * Warps + warp;
    #pragma unroll
    for (int j = warp * 32 + lane; j < Cached * Cols / 4; j += Warps * 32) cache[j] = input[j];
    __syncthreads();
    const auto* x = reinterpret_cast<const float*>(cache);
    float sums[N == 3 ? 4 : N] = {};
    #pragma unroll 4
    for (int g = 0; g < Cols / 128; ++g) {
        const auto& tile = weights[row * (Cols / 2048) + g / 16];
        const char4 q = tile.code[g % 16][lane];
        const uint2 scale = reinterpret_cast<const uint2*>(tile.scale)[g % 16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned bits = (i < 2 ? scale.x : scale.y) >> ((i & 1) * 16);
            const float weight = __half2float(__ushort_as_half(bits)) * reinterpret_cast<const i8*>(&q)[i];
            #pragma unroll
            for (int t = 0; t < N; ++t) {
                const float* src = t < Cached ? x : reinterpret_cast<const float*>(input);
                sums[t] = fmaf(weight, src[t * Cols + g * 128 + i * 32 + lane], sums[t]);
            }
        }
    }
    const float result = transpose_sum(sums, lane);
    if (lane < N) out[lane * pitch + row] = result;
}

} // namespace ae::cuda::detail
