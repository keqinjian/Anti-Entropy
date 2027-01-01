#pragma once
#include "quant_k.detail.cuh"
#include "signed_digits.cuh"
#include "backends/warp.cuh"

namespace ae::cuda::detail::q5_dot {

// A warp follows four octets across all eight groups in each of eight Q5_K
// blocks. Each lane uses one radix scale for its 64 inputs, so the six-bit
// group gains can be folded into integer accumulators before reconstruction.
constexpr int digits = 3;
struct Input {
    int2 q[8][digits][32];
    float sum[8][32], scale[32];
};
static_assert(sizeof(Input) <= 2048 * sizeof(float));

__global__ void encode(const float4* x, Input* dst) {
    const int lane = threadIdx.x, block = blockIdx.x;
    const int group = lane / 8, col = 4 * block + (lane % 8) / 2;
    auto& out = dst[blockIdx.y];
    x += (blockIdx.y * 8 + block) * 64 + lane;
    float4 a = x[0], b = x[32];
    auto peak = [](float4 v) {
        return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    };
    float s = fmaxf(peak(a), peak(b));
    s = fmaxf(s, __shfl_xor_sync(~0u, s, 1));
    s = fmaxf(s, __shfl_xor_sync(~0u, s, 8));
    s = fmaxf(s, __shfl_xor_sync(~0u, s, 16)) / 127.f;
    if (group == 0 && !(lane & 1)) out.scale[col] = s;
    auto pack = [&](float4 v, int g) {
        float sum = (v.x + v.y) + (v.z + v.w);
        sum += __shfl_xor_sync(~0u, sum, 1);
        if (!(lane & 1)) out.sum[g][col] = sum;
        float scale = s;
        #pragma unroll
        for (int d = 0; d < digits; ++d) {
            auto* p = reinterpret_cast<char4*>(out.q[g][d]);
            p[8 * block + lane % 8] = take_digit(v, scale, scale == 0 ? 0 : 1.f / scale);
            scale *= inverse_radix;
        }
    };
    pack(a, group);
    pack(b, group + 4);
}

// Each byte is code - 16. Its high nibble is 0xf exactly when bit 4 is
// clear. The affine correction uses the original, unquantized input sum.
__device__ __forceinline__ int centered(unsigned lo, unsigned hi, int g) {
    return int(((lo >> (4 * (g & 1))) & 0x0f0f0f0fu) | (((~hi >> g) & 0x01010101u) * 240u));
}

template<int N>
__global__ void project(const Q5* __restrict__ w, const Input* __restrict__ x,
                        float* __restrict__ y) {
    const int lane = threadIdx.x, row = 2 * (blockIdx.x * blockDim.y + threadIdx.y);
    w += row * 8 + lane / 4;
    int dot[N][2][digits]{};
    float correction[N][2]{};
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int2 codes[2];
        int gain[2];
        float offset[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto& b = w[r * 8];
            const auto* q = reinterpret_cast<const uint2*>(b.qs) + lane % 4;
            const uint2 hi = q[0], lo = q[4 + 4 * (g / 2)];
            codes[r] = make_int2(centered(lo.x, hi.x, g), centered(lo.y, hi.y, g));
            // Read three aligned words instead of twelve individual bytes.
            const auto* s = reinterpret_cast<const unsigned*>(b.scales);
            const int shift = 8 * (g & 3);
            const unsigned a = s[0] >> shift, bmin = s[1] >> shift, pair = s[2] >> shift;
            gain[r] = g < 4 ? a & 63 : (pair & 15) | ((a >> 2) & 48);
            const int m = g < 4 ? bmin & 63 : ((pair >> 4) & 15) | ((bmin >> 2) & 48);
            offset[r] = 16.f * __half2float(b.d) * gain[r] - __half2float(b.m) * m;
        }
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                correction[t][r] = fmaf(offset[r], x[t].sum[g][lane], correction[t][r]);
                #pragma unroll
                for (int d = 0; d < digits; ++d) {
                    const int2 a = x[t].q[g][d][lane];
                    dot[t][r][d] += gain[r] * __dp4a(codes[r].y, a.y, __dp4a(codes[r].x, a.x, 0));
                }
            }
        }
    }
    // 64 * 16 * 127 * 63 < 2^24. Each digit reaches FP32 exactly.
    #pragma unroll
    for (int t = 0; t < N; ++t) {
        float v[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int* p = dot[t][r];
            const float low = fmaf(float(p[2]), inverse_radix, float(p[1]));
            const float acc = fmaf(low, inverse_radix, float(p[0]));
            v[r] = fmaf(acc, __half2float(w[r * 8].d) * x[t].scale[lane], correction[t][r]);
        }
        const float result = transpose_sum(v, lane);
        if (lane < 2) y[t * 12288 + row + lane] = result;
    }
}

} // namespace ae::cuda::detail::q5_dot
