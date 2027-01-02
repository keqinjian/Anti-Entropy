#pragma once

// Private to matvec.cu. One 8704-byte stripe holds one Down row or eight
// Up outputs across all four streams. Keep the warp's 512-byte code
// reads aligned by collecting all the FP16 scales at the end.
namespace hc_verify {
struct alignas(16) Codes { char4 q[4]; };
struct Stripe {
    Codes code[16][32];
    __half scale[16][16];
};
constexpr int down_rows = 260, stripes = down_rows + 2048 / 8;
static_assert(sizeof(Stripe) == 256 * sizeof(Q8));
static_assert(down_rows * sizeof(Stripe) == hc_verify_down_bytes);
static_assert(stripes * sizeof(Stripe) == hc_verify_bytes);

__global__ void pack(const Q8* down, const Q8* up, Stripe* panel) {
    const int id = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
    const bool gate = id >= down_rows * 16;
    const Q8* src = gate ? up + (id - down_rows * 16) * 4 : down + id * 16;
    const int step = gate ? 2048 * 8 : 4;
    Codes code;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const Q8* w = src + g * step;
        code.q[g] = make_char4(w[0].q[lane], w[1].q[lane], w[2].q[lane], w[3].q[lane]);
    }
    panel[id / 16].code[id % 16][lane] = code;
    if (lane < 16) panel[id / 16].scale[id % 16][lane] = src[(lane / 4) * step + lane % 4].d;
}

// A lane fetches sixteen successive codes from Down or four K steps
// for each Up stream. The two scale loads are uniform across the warp.
struct Packet {
    int4 code;
    uint4 scales[2];
    __device__ __forceinline__ Packet(const Stripe& row, int k) {
        code = __ldg(reinterpret_cast<const int4*>(row.code[k]) + threadIdx.x);
        const auto* d = reinterpret_cast<const uint4*>(row.scale[k]);
        scales[0] = __ldg(d);
        scales[1] = __ldg(d + 1);
    }
    __device__ __forceinline__ float4 group(int g) const {
        const char4 q = reinterpret_cast<const char4*>(&code)[g];
        const auto d = scales[g / 2];
        const unsigned a = (g & 1) ? d.z : d.x, b = (g & 1) ? d.w : d.y;
        return make_float4(__half2float(__ushort_as_half(a)) * q.x,
                           __half2float(__ushort_as_half(a >> 16)) * q.y,
                           __half2float(__ushort_as_half(b)) * q.z,
                           __half2float(__ushort_as_half(b >> 16)) * q.w);
    }
};

__device__ __forceinline__ float dot4(float s, float4 w, float4 x) {
    s = fmaf(w.x, x.x, s);
    s = fmaf(w.y, x.y, s);
    s = fmaf(w.z, x.z, s);
    return fmaf(w.w, x.w, s);
}

// No row staging or block barrier. Warps for adjacent tokens request
// identical cache lines. The last warp warms eight Up outputs per block.
template<int N>
__global__ __launch_bounds__(32 * (N + 1), 3)
void down(const Stripe* __restrict__ panel, const float4* __restrict__ normal,
          float* __restrict__ low, float* __restrict__ packed) {
    const int row = blockIdx.x, token = threadIdx.y, lane = threadIdx.x;
    if (token == N) {
        if (row < 256) {
            const auto* next = reinterpret_cast<const char*>(panel + down_rows + row);
            #pragma unroll
            for (int i = lane * 128; i < sizeof(Stripe); i += 32 * 128)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(next + i));
        }
        return;
    }
    normal += token * 2048 + lane;
    float sum = 0;
    #pragma unroll 4
    for (int k = 0; k < 16; ++k) {
        const Packet w(panel[row], k);
        #pragma unroll
        for (int g = 0; g < 4; ++g) sum = dot4(sum, w.group(g), normal[(4 * k + g) * 32]);
    }
    const float z = warp_sum(sum) * .25f;
    if (!lane) {
        const float result = (row < 256 ? z : 2.f) * sigmoid(z);
        low[token * 260 + row] = result;
        // Keep the original low row intact and let Up read four K steps
        // per instruction from the retired mixer gate buffer.
        if (row < 256) packed[token * 256 + packed_column(row)] = result;
    }
}

// Boost splits one 8192-element dot product across warps. This changes
// the FP32 addition order, so the reference path keeps down() above.
template<int N, int Parts>
__global__ void parallel_down(const Stripe* __restrict__ panel, const float4* __restrict__ normal,
                              float* __restrict__ low, float* __restrict__ packed) {
    __shared__ float partial[N][Parts];
    const int row = blockIdx.x, lane = threadIdx.x;
    const int token = threadIdx.y / Parts, part = threadIdx.y % Parts;
    if (row < 256 && threadIdx.y == 0) {
        const auto* next = reinterpret_cast<const char*>(panel + down_rows + row);
        #pragma unroll
        for (int i = lane * 128; i < sizeof(Stripe); i += 32 * 128)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(next + i));
    }
    normal += token * 2048 + lane;
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 16 / Parts; ++j) {
        const int k = part * (16 / Parts) + j;
        const Packet w(panel[row], k);
        #pragma unroll
        for (int g = 0; g < 4; ++g) sum = dot4(sum, w.group(g), normal[(4 * k + g) * 32]);
    }
    sum = warp_sum(sum);
    if (!lane) partial[token][part] = sum;
    __syncthreads();
    if (threadIdx.y == 0 && lane < N) {
        float z = 0;
        #pragma unroll
        for (int i = 0; i < Parts; ++i) z += partial[lane][i];
        z *= .25f;
        const float result = (row < 256 ? z : 2.f) * sigmoid(z);
        low[lane * 260 + row] = result;
        if (row < 256) packed[lane * 256 + packed_column(row)] = result;
    }
}

template<int N>
__global__ void up(const Stripe* __restrict__ panel, const float* __restrict__ normal,
                   const float4* __restrict__ packed, float* __restrict__ x) {
    constexpr int slots = N == 3 ? 4 : N;
    const int row = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
    float gate[4 * slots] = {};
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const Packet w(panel[row / 8], 2 * (row % 8) + k);
        float4 input[N];
        #pragma unroll
        for (int t = 0; t < N; ++t) input[t] = packed[t * 64 + k * 32 + lane];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 v = w.group(g);
            #pragma unroll
            for (int t = 0; t < N; ++t) gate[g * slots + t] = dot4(gate[g * slots + t], v, input[t]);
        }
    }
    mix_gates<slots, true>(gate, normal, x, row, N);
}
} // namespace hc_verify
