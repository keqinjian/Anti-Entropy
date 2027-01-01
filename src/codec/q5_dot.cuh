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

// Column-major octets give each warp five contiguous reads per output.
// Keep five bits per weight and expand only the group coefficients.
struct Panel {
    uint2 codes[5][32];
    uint2 gain[8], bias[8];
    float2 dm[8];
};

__device__ __forceinline__ int2 factors(const Q5& b, int g) {
    const auto* s = reinterpret_cast<const unsigned*>(b.scales);
    const int shift = 8 * (g & 3);
    const unsigned a = s[0] >> shift, bmin = s[1] >> shift, pair = s[2] >> shift;
    return make_int2(g < 4 ? a & 63 : (pair & 15) | ((a >> 2) & 48),
                     g < 4 ? bmin & 63 : ((pair >> 4) & 15) | ((bmin >> 2) & 48));
}

__global__ void prepare(const Q5* w, Panel* panel) {
    const int row = blockIdx.x, lane = threadIdx.x, g = threadIdx.y, block = lane / 4;
    const auto& b = w[row * 8 + block];
    auto& p = panel[row];
    if (g < 5) p.codes[g][lane] = reinterpret_cast<const uint2*>(b.qs)[4*g + lane%4];
    if (lane % 4 == 0) {
        const int2 f = factors(b,g);
        reinterpret_cast<unsigned char*>(&p.gain[block])[g] = f.x;
        reinterpret_cast<unsigned char*>(&p.bias[block])[g] = f.y;
        if (!g) p.dm[block] = make_float2(__half2float(b.d),__half2float(b.m));
    }
}

template<int N, bool cached>
__global__ void project(const void* __restrict__ weights, const Input* __restrict__ x,
                        float* __restrict__ y) {
    const int lane = threadIdx.x, row = 2 * (blockIdx.x * blockDim.y + threadIdx.y);
    const auto* w = cached ? nullptr : static_cast<const Q5*>(weights) + row * 8 + lane / 4;
    const auto* panel = cached ? static_cast<const Panel*>(weights) + row : nullptr;
    int dot[N][2][digits]{};
    float correction[N][2]{};
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int2 codes[2];
        int gain[2];
        float offset[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            uint2 hi,lo;
            if constexpr (cached) {
                const auto& p=panel[r];
                hi=p.codes[0][lane];
                lo=p.codes[1+g/2][lane];
                const auto dm=p.dm[lane/4];
                const auto a=p.gain[lane/4], b=p.bias[lane/4];
                gain[r]=((g<4 ? a.x : a.y)>>(8*(g%4)))&255;
                const int m=((g<4 ? b.x : b.y)>>(8*(g%4)))&255;
                offset[r]=16.f*dm.x*gain[r]-dm.y*m;
            } else {
                const auto& b=w[r*8];
                const auto* q=reinterpret_cast<const uint2*>(b.qs)+lane%4;
                hi=q[0];
                lo=q[4+4*(g/2)];
                const auto f=factors(b,g);
                gain[r]=f.x;
                offset[r]=16.f*__half2float(b.d)*f.x-__half2float(b.m)*f.y;
            }
            codes[r]=make_int2(centered(lo.x,hi.x,g),centered(lo.y,hi.y,g));
        }
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                correction[t][r] = fmaf(offset[r], x[t].sum[g][lane], correction[t][r]);
                #pragma unroll
                for (int d = 0; d < digits; ++d) {
                    const int2 a = x[t].q[g][d][lane];
                    dot[t][r][d] += gain[r] * signed_byte_dot(codes[r].y, a.y, signed_byte_dot(codes[r].x, a.x, 0));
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
            const float d = cached ? panel[r].dm[lane / 4].x : __half2float(w[r * 8].d);
            v[r] = fmaf(acc, d * x[t].scale[lane], correction[t][r]);
        }
        const float result = transpose_sum(v, lane);
        if (lane < 2) y[t * 12288 + row + lane] = result;
    }
}

} // namespace ae::cuda::detail::q5_dot
