#pragma once
#include "codec/hc_packed.cuh"

namespace ae::cuda {

// The developer build specializes only the number of packed K groups
// unrolled at a time. Two output rows reuse each activation load.
inline void hc_local(const void* down, const float* normal, float* low, cudaStream_t stream, int n) {
    constexpr int depth = AE_BUNNY_HC_LOCAL;
    static_assert(depth == 4 || depth == 8);
    detail::hc_transpose<2, depth><<<130, dim3(32, 16), 0, stream>>>(
        static_cast<const detail::Q8*>(down), reinterpret_cast<const float4*>(normal), low, n);
}

} // namespace ae::cuda
