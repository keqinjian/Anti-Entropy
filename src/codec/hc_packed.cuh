#pragma once
#include "matvec.detail.cuh"
#include "backends/warp.cuh"

namespace ae::cuda::detail {

// Sixteen warps transpose the codes to match norm4_packed. One warp per
// token then consumes the shared codes and scales in original FMA order.
template<int Rows, int Unroll>
__global__ __launch_bounds__(512)
void hc_transpose(const Q8* __restrict__ down, const float4* __restrict__ normal,
                  float* __restrict__ low, int n) {
    static_assert(Rows == 1 || Rows == 2);
    __shared__ char4 codes[Rows * 64][32];
    __shared__ float4 scales[Rows * 64];
    const int lane = threadIdx.x, warp = threadIdx.y, first = blockIdx.x * Rows;
    down += first * 256;
    #pragma unroll
    for (int k = warp; k < Rows * 64; k += 16) {
        const auto* w = down + k * 4;
        codes[k][lane] = make_char4(w[0].q[lane], w[1].q[lane], w[2].q[lane], w[3].q[lane]);
        if (!lane) scales[k] = make_float4(__half2float(w[0].d), __half2float(w[1].d),
                                          __half2float(w[2].d), __half2float(w[3].d));
    }
    __syncthreads();
    if (warp >= n) return;
    normal += warp * 2048 + lane;
    float dots[Rows] = {};
    #pragma unroll Unroll
    for (int k = 0; k < 64; ++k) {
        const auto a = normal[k * 32];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto q = codes[r * 64 + k][lane];
            const auto d = scales[r * 64 + k];
            dots[r] = fmaf(d.x * q.x, a.x, dots[r]);
            dots[r] = fmaf(d.y * q.y, a.y, dots[r]);
            dots[r] = fmaf(d.z * q.z, a.z, dots[r]);
            dots[r] = fmaf(d.w * q.w, a.w, dots[r]);
        }
    }
    const float z = transpose_sum(dots, lane) * .25f;
    if (lane < Rows) {
        const int row = first + lane;
        low[warp * 260 + row] = (row < 256 ? z : 2.f) * (1.f / (1.f + expf(-z)));
    }
}

} // namespace ae::cuda::detail
