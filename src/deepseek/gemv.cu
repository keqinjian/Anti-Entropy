#include "gemv.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace ae::ds {
namespace {
__device__ __forceinline__ float e4m3(unsigned b) {
    // E4M3 is a subset of binary16 after moving the sign and shifting the bias.
    const unsigned h = ((b & 127) << 7) | ((b & 128) << 8);
    return __half2float(__ushort_as_half(h)) * 256.f;
}

template<bool fp8>
__device__ __forceinline__ float4 decode(Projection m, int i, int j) {
    const int off = i * (m.cols / 4) + j;
    if constexpr (fp8) {
        const unsigned w = static_cast<const unsigned*>(m.data)[off];
        const unsigned s = m.scale[(i / 32) * (m.cols / 32) + j / 8];
        const float scale = __uint_as_float(s ? s << 23 : 0x00400000u);
        return {e4m3(w) * scale, e4m3(w >> 8) * scale,
                e4m3(w >> 16) * scale, e4m3(w >> 24) * scale};
    } else {
        const uint2 w = static_cast<const uint2*>(m.data)[off];
        return {__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u)};
    }
}

__device__ __forceinline__ void accumulate(float4& a, float4 w, float4 v) {
    a.x = fmaf(w.x, v.x, a.x);
    a.y = fmaf(w.y, v.y, a.y);
    a.z = fmaf(w.z, v.z, a.z);
    a.w = fmaf(w.w, v.w, a.w);
}

__device__ __forceinline__ float reduce(float4 a) {
    float sum = (a.x + a.y) + (a.z + a.w);
    for (int step = 16; step; step >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, step);
    return sum;
}

// One warp still owns the same output channel and the same four partial
// sums per lane. Tiling across tokens reuses decoded weights without
// changing the arithmetic tree. The paired path also shares input loads.
template<int tile, bool fp8, bool paired>
__global__ void rows_kernel(Projection m, const float4* x, float* y, int batch,
                            int per_group, int stride, Projection second) {
    const int i = blockIdx.x * 8 + threadIdx.x / 32;
    if (i >= m.rows) return;
    const int lane = threadIdx.x & 31;
    const int first = blockIdx.y * tile;
    x += first * stride + (i / per_group) * (m.cols / 4);
    float4 a[tile]{};
    [[maybe_unused]] float4 b[paired ? tile : 1]{};
    for (int j = lane; j < m.cols / 4; j += 32) {
        const float4 w = decode<fp8>(m, i, j);
        [[maybe_unused]] float4 u;
        if constexpr (paired) u = decode<fp8>(second, i, j);
        #pragma unroll
        for (int t = 0; t < tile; ++t) {
            if (first + t >= batch) continue;
            const float4 v = x[t * stride + j];
            accumulate(a[t], w, v);
            if constexpr (paired) accumulate(b[t], u, v);
        }
    }
    #pragma unroll
    for (int t = 0; t < tile; ++t) {
        if (first + t >= batch) continue;
        const int dst = (first + t) * m.rows + i;
        const float sum = reduce(a[t]);
        if (!lane) y[dst] = sum;
        if constexpr (paired) {
            const float up = reduce(b[t]);
            if (!lane) y[dst + batch * m.rows] = up;
        }
    }
}

template<bool fp8, bool paired>
void dispatch(Projection m, const float* x, float* y, int batch, int groups,
              cudaStream_t stream, Projection second) {
    auto launch = [&](auto size) {
        constexpr int tile = decltype(size)::value;
        const dim3 grid((m.rows + 7) / 8, (batch + tile - 1) / tile);
        rows_kernel<tile, fp8, paired><<<grid,256,0,stream>>>(
            m, reinterpret_cast<const float4*>(x), y, batch, m.rows / groups,
            groups * (m.cols / 4), second);
    };
    if (batch == 1) launch(std::integral_constant<int, 1>{});
    else if (batch == 2) launch(std::integral_constant<int, 2>{});
    else if (paired || batch <= 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 8>{});
}
} // namespace

void gemv(Projection m, const float* x, float* y, int batch, int groups,
          cudaStream_t stream, Projection second) {
    if (second.data) {
        if (m.scale) dispatch<true, true>(m, x, y, batch, groups, stream, second);
        else dispatch<false, true>(m, x, y, batch, groups, stream, second);
    } else {
        if (m.scale) dispatch<true, false>(m, x, y, batch, groups, stream, second);
        else dispatch<false, false>(m, x, y, batch, groups, stream, second);
    }
}
} // namespace ae::ds
