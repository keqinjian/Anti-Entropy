#include "nextn.hpp"
#include "shape.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ae::bonsai::nextn::detail {
namespace {

constexpr int threads = 256, warps = 4;

// A pair of CTAs independently normalizes E and H directly into adjacent
// halves of the projection input. The two branches have distinct weights.
__global__ void normalize(const float* embedding, const float* prior,
                          const float* enorm, const float* hnorm, float* out) {
    constexpr int h = large.hidden;
    const int tid = threadIdx.x, row = blockIdx.x / 2;
    const bool second = blockIdx.x % 2;
    const float* x = (second ? prior : embedding) + row * h;
    const float* gamma = second ? hnorm : enorm;
    float v[h / threads], sum = 0;
    #pragma unroll
    for (int j = 0; j < h / threads; ++j) {
        v[j] = x[tid + j * threads];
        sum = fmaf(v[j], v[j], sum);
    }
    __shared__ float partial[threads / 32];
    #pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (!(tid % 32)) partial[tid / 32] = sum;
    __syncthreads();
    sum = partial[tid % (threads / 32)];
    #pragma unroll
    for (int d = threads / 64; d; d /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    const float inv = rsqrtf(sum / h + 1e-6f);
    #pragma unroll
    for (int j = 0; j < h / threads; ++j) {
        const int i = tid + j * threads;
        out[blockIdx.x * h + i] = v[j] * inv * gamma[i];
    }
}

struct Block {
    __half scale;
    unsigned short codes[8];
};
static_assert(sizeof(Block) == 18);

// Q4_0 stores columns 0..15 in the low nibbles and 16..31 in the high
// nibbles. Eight lanes read one block using naturally aligned 16-bit loads.
__device__ __forceinline__ float4 decode(const Block& block, int pair) {
    const float d = __half2float(block.scale);
    const int bits = block.codes[pair];
    return {d * ((bits & 15) - 8), d * (((bits >> 8) & 15) - 8),
            d * (((bits >> 4) & 15) - 8), d * ((bits >> 12) - 8)};
}

// FP32 values beginning at 2^23 are exactly one unit apart. Inserting
// four mantissa bits and subtracting 2^23 + 8 gives integers -8..7.
__device__ __forceinline__ float nibble(unsigned bits) {
    return __uint_as_float(0x4b000000u | (bits & 15u)) - 8388616.f;
}

__device__ __forceinline__ float4 unpack(const Block& block, int pair) {
    const float d = __half2float(block.scale);
    const unsigned bits = block.codes[pair];
    return {d * nibble(bits), d * nibble(bits >> 8),
            d * nibble(bits >> 4), d * nibble(bits >> 12)};
}

// The five one-token projections each span whole 1024-column tiles.
// One warp owns one output and keeps the same FMA order as the tiled path.
__global__ void single(const Block* __restrict__ matrix, const float* __restrict__ x,
                       float* __restrict__ y, int cols) {
    const int lane = threadIdx.x, pair = lane % 8;
    const int row = blockIdx.x * warps + threadIdx.y;
    matrix += row * (cols / 32) + lane / 8;
    x += (lane / 8) * 32 + pair * 2;
    float sum = 0;
    for (int k = 0; k < cols; k += 1024) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto w = unpack(matrix[4 * i], pair);
            const auto lo = *reinterpret_cast<const float2*>(x + i * 128);
            const auto hi = *reinterpret_cast<const float2*>(x + i * 128 + 16);
            sum = fmaf(w.x, lo.x, sum);
            sum = fmaf(w.y, lo.y, sum);
            sum = fmaf(w.z, hi.x, sum);
            sum = fmaf(w.w, hi.y, sum);
        }
        matrix += 32;
        x += 1024;
    }
    #pragma unroll
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) y[row] = sum;
}

template<int tile, int channels>
__global__ void multiply(const Block* matrix, const float* x, float* y,
                         int cols, int rows, int n) {
    const int lane = threadIdx.x, pair = lane % 8;
    const int row = (blockIdx.x * warps + threadIdx.y) * channels;
    const int first = blockIdx.y * tile, count = min(tile, n - first);
    const int stride = cols / 32;
    matrix += row * stride + lane / 8;
    x += first * cols + (lane / 8) * 32 + pair * 2;
    float acc[channels][tile] = {};
    #pragma unroll 2
    for (int k = 0; k < cols; k += 128, matrix += 4, x += 128) {
        float4 weight[channels];
        #pragma unroll
        for (int c = 0; c < channels; ++c) weight[c] = decode(matrix[c * stride], pair);
        #pragma unroll
        for (int t = 0; t < tile; ++t) {
            const auto* src = x + (t < count ? t : 0) * cols;
            const auto lo = *reinterpret_cast<const float2*>(src);
            const auto hi = *reinterpret_cast<const float2*>(src + 16);
            #pragma unroll
            for (int c = 0; c < channels; ++c) {
                float& z = acc[c][t];
                z = fmaf(weight[c].x, lo.x, z);
                z = fmaf(weight[c].y, lo.y, z);
                z = fmaf(weight[c].z, hi.x, z);
                z = fmaf(weight[c].w, hi.y, z);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < channels; ++c) {
        #pragma unroll
        for (int t = 0; t < tile; ++t) {
            float z = acc[c][t];
            #pragma unroll
            for (int d = 16; d; d /= 2) z += __shfl_down_sync(0xffffffffu, z, d);
            if (!lane && t < count) y[(first + t) * rows + row + c] = z;
        }
    }
}

template<int tile, int channels>
void launch(const void* matrix, const float* x, float* y, int cols, int rows,
            int n, cudaStream_t stream) {
    const dim3 grid(rows / (warps * channels), (n + tile - 1) / tile);
    multiply<tile, channels><<<grid, dim3(32, warps), 0, stream>>>(
        static_cast<const Block*>(matrix), x, y, cols, rows, n);
}

__global__ void activate(const float* pair, float* out) {
    const int i = blockIdx.x * threads + threadIdx.x;
    const float a = pair[i];
    out[i] = a * (1.f / (1.f + expf(-a))) * pair[i + large.intermediate];
}

} // namespace

void pair_norm(const float* embedding, const float* prior, const float* enorm,
               const float* hnorm, float* out, int n, cudaStream_t stream) {
    normalize<<<2 * n, threads, 0, stream>>>(embedding, prior, enorm, hnorm, out);
}

void project(const void* matrix, const float* x, float* y, int cols, int rows,
             int n, cudaStream_t stream) {
    if (n == 1) {
        if (rows >= large.hidden && cols % 1024 == 0) {
            single<<<rows / warps, dim3(32, warps), 0, stream>>>(
                static_cast<const Block*>(matrix), x, y, cols);
            return;
        }
        return launch<1, 1>(matrix, x, y, cols, rows, n, stream);
    }
    if (n == 2) return launch<2, 1>(matrix, x, y, cols, rows, n, stream);
    if (n <= 4) return launch<4, 2>(matrix, x, y, cols, rows, n, stream);
    launch<8, 4>(matrix, x, y, cols, rows, n, stream);
}

void swiglu(const float* pair, float* out, cudaStream_t stream) {
    activate<<<large.intermediate / threads, threads, 0, stream>>>(pair, out);
}

} // namespace ae::bonsai::nextn::detail
