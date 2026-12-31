#include "verify_input.cuh"
#include "backends/memory.hpp"
#include "backends/warp.cuh"
#include "codec/short_panels.cuh"

namespace ae::cuda::verify_input {
namespace {
using namespace detail;

// Only the reduction is rounded up. Every input read and output write
// belongs to a real token.
template<int N, class T>
__device__ __forceinline__ void skinny(const T* w, const float* x, float* y, int row, int rows) {
    const int lane = threadIdx.x;
    w += row * (2048 / width<T>);
    constexpr int depth = N <= 3 ? 16 : 4;
    float sums[N <= 2 ? 2 : N <= 4 ? 4 : N <= 8 ? 8 : 16] = {};
    #pragma unroll depth
    for (int col = lane; col < 2048; col += 32) {
        const float weight = value(w, col);
        #pragma unroll
        for (int j = 0; j < N; ++j)
            sums[j] = fmaf(weight, x[j * 2048 + col], sums[j]);
    }
    const float result = transpose_sum(sums, lane);
    if (lane < N) y[lane * rows + row] = result;
}

template<int N, int M>
__device__ __forceinline__ void wide(const Q8x4* w, const float* x, float* y, int row, int rows) {
    const int lane = threadIdx.x;
    float sums[M * (N == 3 ? 4 : N)] = {};
    constexpr int depth = N == 4 ? 1 : 2;
    #pragma unroll depth
    for (int b = 0; b < 16; ++b) {
        char4 code[M];
        uint2 scale[M];
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            code[r] = w[row + r].code[b][lane];
            scale[r] = reinterpret_cast<const uint2*>(w[row + r].scale)[b];
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float input[N];
            #pragma unroll
            for (int j = 0; j < N; ++j)
                input[j] = x[j * 2048 + b * 128 + p * 32 + lane];
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                const unsigned bits = (p < 2 ? scale[r].x : scale[r].y) >> ((p & 1) * 16);
                const float weight = __half2float(__ushort_as_half(bits)) * reinterpret_cast<const i8*>(&code[r])[p];
                #pragma unroll
                for (int j = 0; j < N; ++j)
                    sums[j * M + r] = fmaf(weight, input[j], sums[j * M + r]);
            }
        }
    }
    const float result = transpose_sum(sums, lane);
    if (lane < N * M) y[(lane / M) * rows + row + lane % M] = result;
}

// Each CTA owns one projection. Issue the short tails first, so that
// neither the 64-row BA nor the 128-row IK can become an isolated wave.
template<int N, int M, bool qsa>
__global__ void joined(Weights w, const float* x, Outputs y) {
    if constexpr (!qsa && N == 2) {
        // Eight warps reuse both FP32 inputs. The triple keeps its
        // four-output register tile without this extra barrier.
        __shared__ float4 cache[1024];
        #pragma unroll
        for (int i = threadIdx.y * 32 + threadIdx.x; i < 1024; i += 256)
            cache[i] = reinterpret_cast<const float4*>(x)[i];
        __syncthreads();
        x = reinterpret_cast<const float*>(cache);
    }
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    constexpr int aux = qsa ? 1664 : 64, rows = qsa ? 8192 : 12288;
    if (row >= aux) {
        const auto* q = static_cast<const Q8x4*>(w.q);
        const int col = (row - aux) * M;
        if constexpr (N >= 6)
            short_q8::panel_rows<Q8x4, N>(q, x, y.q, rows, col);
        else
            wide<N, M>(q, x, y.q, col, rows);
    } else if constexpr (!qsa) {
        skinny<N>(static_cast<const Q8*>(w.k), x, y.k, row, 64);
    } else if (row < 640) {
        const bool iq = row >= 128;
        skinny<N>(static_cast<const BF*>(iq ? w.iq : w.ik), x, iq ? y.iq : y.ik,
                  iq ? row - 128 : row, iq ? 512 : 128);
    } else {
        const bool k = row < 1152;
        skinny<N>(static_cast<const Q8*>(k ? w.k : w.v), x, k ? y.k : y.v,
                  row - (k ? 640 : 1152), 512);
    }
}

template<int N, bool qsa>
struct Tile {
    static constexpr bool pair = !qsa && N == 2;
    static constexpr int M = pair ? 1 : N == 2 ? 2 : 4, warps = pair || N >= 6 ? 8 : 4;

    static void launch(Weights w, const float* x, Outputs y, cudaStream_t s) {
        constexpr int aux = qsa ? 1664 : 64, rows = qsa ? 8192 : 12288;
        static_assert(aux % warps == 0); // A shared panel always gets a complete CTA.
        joined<N, M, qsa><<<(aux + rows / M) / warps, dim3(32, warps), 0, s>>>(w, x, y);
    }

    static unsigned eligible(int sm) {
        constexpr unsigned bit = 1u << N;
        if (sm == 89) return bit;
        if (sm == 70) return N == 3 || (qsa && N == 2) ? bit : 0;
        if (sm < 80) return 0;
        // A wide register tile is useful only while the compiler keeps
        // its sums on chip and a second block can hide the load latency.
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, joined<N, M, qsa>));
        if (attr.ptxVersion < 80 || attr.localSizeBytes) return 0;
        int blocks;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, joined<N, M, qsa>, 32 * warps, 0));
        return blocks >= 2 ? bit : 0;
    }
};

template<bool qsa>
unsigned eligible_rows(int sm) {
    return Tile<2, qsa>::eligible(sm) | Tile<3, qsa>::eligible(sm) | Tile<4, qsa>::eligible(sm) |
           Tile<6, qsa>::eligible(sm) | Tile<8, qsa>::eligible(sm) | Tile<12, qsa>::eligible(sm);
}

template<int N>
void route(Weights w, const float* x, Outputs y, cudaStream_t s) {
    (w.v ? Tile<N,true>::launch : Tile<N,false>::launch)(w, x, y, s);
}
}

Plan plan(int sm) { return {eligible_rows<true>(sm), eligible_rows<false>(sm)}; }

bool project(Weights w, const float* x, Outputs y, int n, cudaStream_t s) {
    auto emit = n == 2 ? route<2> : n == 3 ? route<3> :
                n == 4 ? route<4> : n == 6 ? route<6> :
                n == 8 ? route<8> : n == 12 ? route<12> : nullptr;
    if (!emit || (reinterpret_cast<std::uintptr_t>(w.q) |
                  reinterpret_cast<std::uintptr_t>(x)) % 16) return false;
    emit(w, x, y, s);
    return true;
}
}
