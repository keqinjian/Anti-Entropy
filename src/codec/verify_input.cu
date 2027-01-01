#include "verify_input.cuh"
#include "codec/bunny_ops.hpp"
#include <cstdio>
#include <cstdlib>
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
    if constexpr (!qsa && N == 2 && M == 1) {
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

    static void launch(Weights w, const float* x, Outputs y, cudaStream_t s, bool wide_pair) {
        constexpr int aux = qsa ? 1664 : 64, rows = qsa ? 8192 : 12288;
        static_assert(aux % warps == 0); // A shared panel always gets a complete CTA.
        constexpr int grid = (aux + rows / M) / warps;
        if constexpr (N == 2) {
            if (wide_pair) {
                joined<N, 4, qsa><<<(aux + rows / 4) / 4, dim3(32, 4), 0, s>>>(w, x, y);
                return;
            }
        }
        joined<N, M, qsa><<<grid, dim3(32, warps), 0, s>>>(w, x, y);
    }

    template<bool wide_pair>
    static int occupancy(int min_ptx) {
        auto kernel = joined<N, wide_pair ? 4 : M, qsa>;
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr, kernel));
        if (attr.ptxVersion < min_ptx || attr.localSizeBytes) return 0;
        int blocks;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 32 * (wide_pair ? 4 : warps), 0));
        return blocks;
    }

    static void select(Plan& result, int sm, bool trial) {
        if (sm < 70 || (sm == 75 && N > 3)) return;
        // Measurements are specific to a matrix and a verification width.
        // Compile capability and register pressure still gate every override.
        const int measured = !trial && N <= 3 ? bunny::verify_input(qsa ? 8192 : 12288, N) : -1;
        if (!trial && (measured == 0 || (sm == 75 && measured < 0))) return;
        if (!trial && measured < 0 && sm == 70 && !qsa && N != 2 && N != 3 && N != 12) return;
        const int ptx = sm >= 80 ? 80 : sm;
        if (sm != 89 && occupancy<false>(ptx) < 2) return;
        constexpr unsigned bit = 1u << N;
        (qsa ? result.qsa : result.gdn) |= bit;
        if constexpr (N == 2) {
            if ((trial || measured == 2) && occupancy<true>(ptx) >= 2)
                (qsa ? result.wide_qsa : result.wide_gdn) |= bit;
        }
    }
};

template<int... N>
void qualify(Plan& result, int sm, bool trial) {
    (Tile<N,true>::select(result, sm, trial), ...);
    (Tile<N,false>::select(result, sm, trial), ...);
}

template<int N>
void route(Weights w, const float* x, Outputs y, cudaStream_t s, Plan p) {
    const bool wide_pair = (w.v ? p.wide_qsa : p.wide_gdn) & (1u << N);
    (w.v ? Tile<N,true>::launch : Tile<N,false>::launch)(w, x, y, s, wide_pair);
}
}

Plan trial_plan(int sm) {
    Plan result{};
    result.batch = sm >= 80 || sm == 70;
    qualify<2,3,4,6,8,12>(result, sm, true);
    return result;
}

Plan plan(int sm) {
    Plan result{};
    result.batch = sm >= 80 || sm == 70;
    qualify<2,3,4,6,8,12>(result, sm, false);
    if (std::getenv("AE_BUNNY_TRACE"))
        std::fprintf(stderr, "ae.bunny sm=%d op=verify_input qsa=%x gdn=%x wide_qsa=%x wide_gdn=%x\n",
                     sm, result.qsa, result.gdn, result.wide_qsa, result.wide_gdn);
    return result;
}

bool project(Weights w, const float* x, Outputs y, int n, cudaStream_t s, Plan p) {
    auto emit = n == 2 ? route<2> : n == 3 ? route<3> :
                n == 4 ? route<4> : n == 6 ? route<6> :
                n == 8 ? route<8> : n == 12 ? route<12> : nullptr;
    if (!emit || (reinterpret_cast<std::uintptr_t>(w.q) |
                  reinterpret_cast<std::uintptr_t>(x)) % 16) return false;
    emit(w, x, y, s, p);
    return true;
}
}
