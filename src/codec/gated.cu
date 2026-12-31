#include "gated.cuh"
#include "matvec.detail.cuh"
#include "route_groups.cuh"
#include "routed_iq.cuh"

namespace ae::cuda {
namespace {
using detail::Q6;
constexpr int warps = 4, rows = 512, cols = 2048, pitch = cols / 256;

__device__ __forceinline__ float reduce(float x) {
    #pragma unroll
    for (int s = 16; s; s /= 2) x += __shfl_down_sync(0xffffffffu, x, s);
    return x;
}

// One warp reads both Q6 rows once for N hits. Preserve the plane order
// and shuffle tree of matvec before applying the original FP32 SwiGLU.
template<int N>
__device__ __forceinline__ void pair(const Q6* gate, const Q6* up, const float* x,
                                     float* hidden, const int* order) {
    float a[N] = {}, b[N] = {};
    const int lane = threadIdx.x;
    #pragma unroll 1
    for (int k = 0; k < pitch; ++k) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float g = detail::q6(gate[k], p, lane);
            const float u = detail::q6(up[k], p, lane);
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                const float v = x[(order[i] / 8) * cols + k * 256 + p * 32 + lane];
                a[i] = fmaf(g, v, a[i]);
                b[i] = fmaf(u, v, b[i]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const float g = reduce(a[i]), u = reduce(b[i]);
        if (!lane) hidden[order[i] * rows] = g * (1.f / (1.f + expf(-g))) * u;
    }
}

// Locate the expert by its prefix counts. Only the first route in each
// four-hit span computes, the others retire before reading any weights.
template<bool many, bool direct = false>
__global__ void grouped_pairs(const Q6* __restrict__ gate, const Q6* __restrict__ up,
                              const float* __restrict__ x, float* __restrict__ hidden,
                              const int* offsets, const int* order, const int* slots, const Routes* top = nullptr) {
    int expert, local[4];
    const int count = detail::short_group<direct>(top, offsets, order, expert, local);
    if (!count) return;
    const int slot = slots ? slots[expert] : expert;
    if (slot < 0) return;
    const int row = blockIdx.x * warps + threadIdx.y;
    const int offset = (slot * rows + row) * pitch;
    if (many && count >= 4)
        pair<4>(gate + offset, up + offset, x, hidden + row, order);
    else if (many && count == 3)
        pair<3>(gate + offset, up + offset, x, hidden + row, order);
    else if (count == 2)
        pair<2>(gate + offset, up + offset, x, hidden + row, order);
    else
        pair<1>(gate + offset, up + offset, x, hidden + row, order);
}
}

void gated_q6(const void* gate, const void* up, const float* x, float* hidden,
              int n, const int* offsets, const int* order, const int* slots, cudaStream_t stream,
              const Routes* top) {
    dim3 grid(rows / warps, n * 8), block(32, warps);
    auto* g = static_cast<const Q6*>(gate);
    auto* u = static_cast<const Q6*>(up);
    // Specialize the common MTP window to keep register pressure low.
    if (top)
        grouped_pairs<true, true><<<grid, block, 0, stream>>>(g, u, x, hidden, nullptr, nullptr, slots, top);
    else if (n <= 2)
        grouped_pairs<false><<<grid, block, 0, stream>>>(g, u, x, hidden, offsets, order, slots);
    else
        grouped_pairs<true><<<grid, block, 0, stream>>>(g, u, x, hidden, offsets, order, slots);
}
}
