#pragma once
#include "matvec.detail.cuh"
#include "route_groups.cuh"
#include "backends/warp.cuh"
#include <type_traits>

namespace ae::cuda::detail {
namespace q6x4 {
// Four adjacent output channels share a 32-bit word at each K position.
// Group eight such quartets so the six bit planes remain sector aligned.
// There are no padding bytes, expanded scales or rounded activations.
struct Tile {
    uint2 bits[8][6][16];
    char4 scales[8][16];
    ushort4 factors[8];
};
static_assert(sizeof(Tile) == 32 * sizeof(Q6));

template<int pitch>
__device__ __forceinline__ int native_group(int g) {
    return (g / pitch) * pitch * 4 + g % pitch;
}

template<int pitch>
__device__ __forceinline__ void interleave_tile(const Q6* tile, Tile& dst) {
    const int g = threadIdx.x / 16, lane = threadIdx.x % 16;
    const auto* src = tile + native_group<pitch>(g);
    uint2 bits[6];
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        unsigned a = 0, b = 0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const auto* bytes = reinterpret_cast<const u8*>(src + r * pitch);
            const int j = 32 * p + 2 * lane;
            a |= unsigned(bytes[j]) << (8 * r);
            b |= unsigned(bytes[j + 1]) << (8 * r);
        }
        bits[p] = make_uint2(a, b);
    }
    const auto scales = make_char4(src[0].scales[lane], src[pitch].scales[lane],
                                   src[2 * pitch].scales[lane], src[3 * pitch].scales[lane]);
    const auto factors = make_ushort4(__half_as_ushort(src[0].d), __half_as_ushort(src[pitch].d),
                                      __half_as_ushort(src[2 * pitch].d), __half_as_ushort(src[3 * pitch].d));
    __syncthreads();  // All original bytes must be in registers before any lane overwrites them.
    #pragma unroll
    for (int p = 0; p < 6; ++p) dst.bits[g][p][lane] = bits[p];
    dst.scales[g][lane] = scales;
    if (!lane) dst.factors[g] = factors;
}

template<int pitch>
__global__ void interleave(void* arena) {
    const auto* src = static_cast<const Q6*>(arena) + size_t(blockIdx.x) * 32;
    interleave_tile<pitch>(src, static_cast<Tile*>(arena)[blockIdx.x]);
}

template<int pitch>
__device__ __forceinline__ void restore(const Tile& src, Q6* tile) {
    const int g = threadIdx.x / 16, lane = threadIdx.x % 16;
    uint2 bits[6];
    #pragma unroll
    for (int p = 0; p < 6; ++p) bits[p] = src.bits[g][p][lane];
    const auto s = src.scales[g][lane];
    const auto d = src.factors[g];
    __syncthreads();

    auto* dst = tile + native_group<pitch>(g);
    const i8 scales[4] = {s.x, s.y, s.z, s.w};
    const unsigned short factors[4] = {d.x, d.y, d.z, d.w};
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        auto& block = dst[r * pitch];
        auto* pairs = reinterpret_cast<unsigned short*>(&block);
        // Byte r from each word restores two consecutive bytes of this channel.
        #pragma unroll
        for (int p = 0; p < 6; ++p)
            pairs[16 * p + lane] = __byte_perm(bits[p].x, bits[p].y, 0x40 + 0x11 * r);
        block.scales[lane] = scales[r];
        if (!lane) block.d = __ushort_as_half(factors[r]);
    }
}

template<int pitch>
__global__ void deinterleave(void* arena) {
    restore<pitch>(static_cast<const Tile*>(arena)[blockIdx.x],
                   static_cast<Q6*>(arena) + size_t(blockIdx.x) * 32);
}

// Gather the low nibble and upper two bits of four independent Q6 codes.
__device__ __forceinline__ unsigned codes(unsigned lo, unsigned hi, int p) {
    return ((lo >> (4 * (p / 2 % 2))) & 0x0f0f0f0fu) |
           (((hi >> (2 * (p % 4))) & 0x03030303u) << 4);
}

template<bool tiled = false>
__device__ __forceinline__ float weight(unsigned bits, int r, float scale) {
    // 0x43QQ0000 represents 128+QQ exactly. Multiplication by 160 is
    // exact for a binary16 factor times an int8 scale, so the FMA gives
    // the original FP32 (QQ-32)*scale with no integer-to-float conversion.
    // With many codes in flight, keep the selector immediate and reuse
    // one 0x4300 register for the whole tile. Leave short dots unchanged.
    const float q = __uint_as_float(tiled ? __byte_perm(0x4300, bits, 0x1400 + 256 * r)
                                         : __byte_perm(bits, 0x4300, 0x5044 + 256 * r));
    return fmaf(q, scale, -160.f * scale);
}

// Native Q6_K cache slots store each channel separately. The two bytes
// from a neighboring column pair use the same scale and bit-plane shifts.
__device__ __forceinline__ float2 paired_q6(const Q6& w, int p, int lane) {
    const auto* lo = reinterpret_cast<const unsigned short*>(w.lo);
    const auto* hi = reinterpret_cast<const unsigned short*>(w.hi);
    const int low = lo[(p / 4) * 32 + (p % 2) * 16 + lane];
    const int high = hi[(p / 4) * 16 + lane];
    const unsigned pair = codes(low, high, p);
    const float scale = __half2float(w.d) * w.scales[2 * p + lane / 8];
    return make_float2(scale * (int(pair & 63) - 32), scale * (int(pair >> 8) - 32));
}

__device__ __forceinline__ float scale(ushort4 d, char4 s, int r) {
    const unsigned short h[4] = {d.x, d.y, d.z, d.w};
    const int a[4] = {s.x, s.y, s.z, s.w};
    return __half2float(__ushort_as_half(h[r])) * a[r];
}

template<int N>
__device__ __forceinline__ void accumulate(float (&sum)[N][4], const Tile& w, int g, int p,
                                           int lane, const float (&x)[N], const float* scales = nullptr) {
    const auto* bits = w.bits[g];
    const auto lo = reinterpret_cast<const unsigned*>(bits[2 * (p / 4) + p % 2])[lane];
    const auto hi = reinterpret_cast<const unsigned*>(bits[4 + p / 4])[lane];
    const auto four = codes(lo, hi, p);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float s = scales ? __shfl_sync(0xffffffffu, scales[r], p, 16)
                               : scale(w.factors[g], w.scales[g][2 * p + lane / 16], r);
        const float v = weight(four, r, s);
        #pragma unroll
        for (int i = 0; i < N; ++i) sum[i][r] = fmaf(v, x[i], sum[i][r]);
    }
}

// Single-token decode, short verification and tails of large expert buckets
// all use the same four-channel FP32 lane order. Fuse gate and up for decode.
template<int K, int N, bool fused>
__device__ __forceinline__ void dot(const Tile* a, const Tile* b, const float* x, float* y,
                                     int bank, const int* order, int count) {
    constexpr int rows = 2048 * 512 / K, divisor = K == 2048 ? 8 : 1;
    const int lane = threadIdx.x;
    float gate[N][4] = {};
    [[maybe_unused]] float up[N][4] = {};
    int idx[N];
    #pragma unroll
    for (int i = 0; i < N; ++i)
        idx[i] = N == 1 && !order ? int(blockIdx.y) : order[i < count ? i : 0];
    #pragma unroll 1
    for (int k = 0; k < K / 256; ++k) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            float xv[N];
            #pragma unroll
            for (int i = 0; i < N; ++i)
                xv[i] = x[(idx[i] / divisor) * K + 256 * k + 32 * p + lane];
            accumulate(gate, a[bank / 8], bank % 8 + k, p, lane, xv);
            if constexpr (fused) accumulate(up, b[bank / 8], bank % 8 + k, p, lane, xv);
        }
    }
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const float g = transpose_sum(gate[i], lane);
        float result = g;
        if constexpr (fused) result = g * (1.f / (1.f + expf(-g))) * transpose_sum(up[i], lane);
        if (lane < 4 && i < count) y[idx[i] * rows + lane] = result;
    }
}

// One warp per quartet. Gate and Up run independently, exchanging only
// their reduced values. Down uses all four quartets in one 512-wide tile.
template<int K, bool broadcast, int N>
__device__ __forceinline__ void project_routes(const Tile& w, const float* x, float* y,
                                                unsigned matches, float (*up)[8]) {
    constexpr int divisor = K == 2048 ? 8 : 1;
    const int lane = threadIdx.x, warp = threadIdx.y;
    int order[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        order[i] = __ffs(matches) - 1;
        matches &= matches - 1;
    }
    float sum[N][4] = {};
    #pragma unroll 1
    for (int k = 0; k < K / 256; ++k) {
        const int g = K == 2048 ? k : 2 * warp + k;
        // Plane p uses the same scale for all 16 lanes in each half.
        // Decode all eight planes together, then broadcast from lane p.
        float scales[4];
        if constexpr (broadcast) {
            const auto s = w.scales[g][2 * (lane % 8) + lane / 16];
            #pragma unroll
            for (int r = 0; r < 4; ++r) scales[r] = scale(w.factors[g], s, r);
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            float xv[N];
            #pragma unroll
            for (int i = 0; i < N; ++i)
                xv[i] = x[(order[i] / divisor) * K + k * 256 + p * 32 + lane];
            accumulate(sum, w, g, p, lane, xv, broadcast ? scales : nullptr);
        }
    }
    if constexpr (K == 512) {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            const float value = transpose_sum(sum[i], lane);
            if (lane < 4) y[order[i] * 2048 + 4 * warp + lane] = value;
        }
        return;
    }
    const int col = 4 * (warp % 2) + lane;
    float value[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        value[i] = transpose_sum(sum[i], lane);
        if (warp >= 2 && lane < 4) up[i][col] = value[i];
    }
    __syncthreads();
    if (warp < 2 && lane < 4) {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            const float g = value[i];
            y[order[i] * 512 + col] = g * (1.f / (1.f + expf(-g))) * up[i][col];
        }
    }
}

template<int K, bool broadcast>
__global__ __launch_bounds__(128, 4) void short_routes(
    const Tile* weights, const Tile* up, const float* x, float* y, const Routes* top) {
    const int lane = threadIdx.x, warp = threadIdx.y, first = blockIdx.y;
    const int id = lane < gridDim.y ? top[lane / 8].ids[lane % 8] : -1;
    const int expert = __shfl_sync(0xffffffffu, id, first);
    const unsigned matches = __ballot_sync(0xffffffffu, id == expert);
    if (__ffs(matches) - 1 != first) return;

    // Top-8 IDs are distinct within each input row.
    const int n = __popc(matches);
    const auto* bank = K == 2048 && warp >= 2 ? up : weights;
    const auto& w = bank[128 * expert + (K == 2048 ? 2 * blockIdx.x + warp % 2 : blockIdx.x)];
    __shared__ float exchange[3][8];
    y += (K == 2048 ? 8 : 16) * blockIdx.x;
    if (n == 1) project_routes<K, broadcast, 1>(w, x, y, matches, exchange);
    else if (n == 2) project_routes<K, broadcast, 2>(w, x, y, matches, exchange);
    else project_routes<K, broadcast, 3>(w, x, y, matches, exchange);
}

template<int K>
__global__ void short_window(const Tile* a, const Tile* b, const float* x, float* y,
                             const Routes* top, const int* offsets, const int* order) {
    constexpr int rows = 2048 * 512 / K, pitch = K / 256;
    const int first = blockIdx.y, row = blockIdx.x * 4 + threadIdx.y;
    int expert, n;
    if (top) {
        expert = top->ids[first];
        n = 1;
        order = nullptr;
    } else {
        expert = bucket<false>(offsets, first);
        if ((first - offsets[expert]) % 4) return;
        n = offsets[expert + 1] - first;
        order += first;
    }
    const int bank = (expert * (rows / 4) + row) * pitch;
    y += 4 * row;
    if (n == 1) dot<K, 1, K == 2048>(a, b, x, y, bank, order, n);
    else if (n == 2) dot<K, 2, K == 2048>(a, b, x, y, bank, order, n);
    else dot<K, 4, K == 2048>(a, b, x, y, bank, order, n);
}

// Keep the compressed tile for the next 32 output channels in flight
// while FP32 multiplies the current one. Each half-warp copies four
// channels. One stage adds exactly 6,720 bytes, no expanded weights.
template<int offset = 0>
__device__ __forceinline__ void copy16(void* to, const void* from) {
#if __CUDA_ARCH__ >= 800
    const unsigned addr = unsigned(__cvta_generic_to_shared(to));
    asm volatile("cp.async.cg.shared.global [%0+%2],[%1+%2],16;"
                 :: "r"(addr), "l"(from), "n"(16 * offset) : "memory");
#else
    static_cast<uint4*>(to)[offset] = static_cast<const uint4*>(from)[offset];
#endif
}

__device__ __forceinline__ void stage_codes(Tile& dst, int d, const Tile& src, int k) {
    const int lane = threadIdx.x % 16;
    #pragma unroll
    for (int j = 0; j < 6; j += 2) {
        const int plane = j + lane / 8, col = (lane % 8) * 2;
        copy16(&dst.bits[d][plane][col], &src.bits[k][plane][col]);
    }
    if (lane < 4) copy16(&dst.scales[d][4 * lane], &src.scales[k][4 * lane]);
    if (!lane) {
#if __CUDA_ARCH__ >= 800
        const unsigned addr = unsigned(__cvta_generic_to_shared(&dst.factors[d]));
        asm volatile("cp.async.ca.shared.global [%0],[%1],8;" :: "r"(addr), "l"(&src.factors[k]) : "memory");
#else
        dst.factors[d] = src.factors[k];
#endif
    }
}

// One address pair per lane. Encode each subsequent 16-byte transfer
// as an immediate offset from that pair, then commit the whole stage.
template<int N, int offset = 0>
__device__ __forceinline__ void stage(float2* dst, const float4* src) {
    constexpr int stride = 128 / N;
    const int lane = threadIdx.x % stride;
    copy16<offset>(dst + 2 * lane, src + lane);
    if constexpr (offset + stride < 64) stage<N, offset + stride>(dst, src);
#if __CUDA_ARCH__ >= 800
    else asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

// The entire 512-value activation fits into the two 256-value stages.
// Reuse it across eight output panels, reducing repeated gathers by 8x.
// Longer activations stream through those same stages one panel at a time.
template<int K> inline constexpr int panels = K == 512 ? 8 : 1;

__device__ __forceinline__ void wait_tile() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

// A half-warp reduces four channels in the original 32-way FP32 tree.
// XOR each four-route group with lane / 4. The partners at distances 8
// and 4 then hold the same route in opposite halves of the register tile.
template<int N>
struct Product {
    float even[4 * N] = {}, odd[4 * N] = {};

    // Native rows need their channel pitch. Interleaved tiles already
    // hold all four channels together at each column pair.
    template<int pitch = 0, class T>
    __device__ __forceinline__ void add(const T& w, int g, const float2 (*cache)[128]) {
        const int lane = threadIdx.x % 16;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            float2 xv[N];
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                const int row = (i & ~3) + ((i & 3) ^ (lane / 4));
                xv[i] = cache[row][lane + p * 16];
            }
            auto apply = [&](int r, float u, float v) {
                #pragma unroll
                for (int i = 0; i < N; ++i) {
                    even[4 * i + r] = fmaf(u, xv[i].x, even[4 * i + r]);
                    odd [4 * i + r] = fmaf(v, xv[i].y, odd [4 * i + r]);
                }
            };
            if constexpr (std::is_same_v<T, Tile>) {
                const uint2 lo = w.bits[g][2 * (p / 4) + p % 2][lane];
                const uint2 hi = w.bits[g][4 + p / 4][lane];
                const unsigned a = codes(lo.x, hi.x, p), b = codes(lo.y, hi.y, p);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float s = scale(w.factors[g], w.scales[g][2 * p + lane / 8], r);
                    apply(r, weight<true>(a, r, s), weight<true>(b, r, s));
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float2 v = paired_q6(w[r * pitch + g], p, lane);
                    apply(r, v.x, v.y);
                }
            }
        }
    }

    // The first two rounds need no lane-dependent selects. Each group
    // now owns its final route, with four channels left to transpose.
    __device__ __forceinline__ static float reduce(const float* v, int lane) {
        float sums[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float a = v[r]     + __shfl_xor_sync(0xffffffffu, v[r + 8], 8);
            const float b = v[r + 4] + __shfl_xor_sync(0xffffffffu, v[r + 12], 8);
            sums[r] = a + __shfl_xor_sync(0xffffffffu, b, 4);
        }
        return transpose_sum<2>(sums, lane);
    }

    template<class Write>
    __device__ __forceinline__ void finish(Write write) {
        const int lane = threadIdx.x % 16;
        #pragma unroll
        for (int t = 0; t < 4 * N; t += 16) {
            const float sum = reduce(even + t, lane) + reduce(odd + t, lane);
            write((t + lane) / 4, lane % 4, sum);
        }
    }
};

// The first two warps compute gates, the last two compute up. They share
// the same activation stream. After the final K step, reuse it as a
// padded 16-by-32 exchange so only the fused SwiGLU result leaves the CTA.
template<int N>
__device__ __forceinline__ void pair(const Tile& w, const float* x, float* y, const int* order, int n,
                                     float2 (&cache)[2][16][128], Tile (&weights)[2]) {
    // Keep power-of-two copy groups for the 12-route tail. Only the
    // register product shrinks. The same group reads and writes each row.
    constexpr int rows = N == 12 ? 16 : N, lanes = 128 / rows;
    const int thread = 32 * threadIdx.y + threadIdx.x;
    const int route = thread / lanes, id = thread / 16;
    const int dst = order[route < n ? route : 0];
    const auto* src = reinterpret_cast<const float4*>(x) + (dst / 8) * 512;
    auto queue = [&](int k) {
#if __CUDA_ARCH__ != 700
        stage_codes(weights[k & 1], id, w, k);
#endif
        stage<rows>(cache[k & 1][route], src + k * 64);
    };
    queue(0);
    Product<N> result;
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        wait_tile();
        if (k < 7) queue(k + 1);
#if __CUDA_ARCH__ == 700
        // Volta copies synchronously. Only this half warp consumes the
        // quartet, so read it directly and stage just the shared input.
        result.add(w, k, cache[k & 1]);
#else
        result.add(weights[k & 1], id, cache[k & 1]);
#endif
    }
    // The last wait retired all readers of stage 0. Stage 1 holds K=7.
    auto* tmp = reinterpret_cast<float*>(cache[0]);
    result.finish([&](int i, int r, float value) { tmp[i * 40 + id * 4 + r] = value; });
    __syncthreads();
    if (route < n) {
        #pragma unroll
        for (int j = thread % lanes; j < 16; j += lanes) {
            const float g = tmp[route * 40 + j], u = tmp[route * 40 + j + 16];
            y[dst * 512 + j] = g * (1.f / (1.f + expf(-g))) * u;
        }
    }
}

static __global__ __launch_bounds__(128, 2) void gated(const Tile* gate, const Tile* up, const float* x,
                                                float* y, const int* offsets, const int* order) {
    constexpr int Width = 16;
    const int expert = bucket<true, Width>(offsets, blockIdx.y);
    const int start = offsets[expert];
    const int first = start + Width * (int(blockIdx.y) - expert - start / Width);
    const int n = offsets[expert + 1] - first;
    if (n <= 0) return;
    order += first;
    y += blockIdx.x * 16;
    const int base = expert * 128 + blockIdx.x * 4;
    const int id = threadIdx.y * 2 + threadIdx.x / 16;
    const auto& w = (id < 4 ? gate : up)[base + id % 4];
    __shared__ __align__(16) float2 cache[2][16][128];
    __shared__ __align__(16) Tile weights[2];
    if (n > 12) pair<16>(w, x, y, order, n, cache, weights);
    else if (n > 8) pair<12>(w, x, y, order, n, cache, weights);
    else if (n > 4) pair<8>(w, x, y, order, n, cache, weights);
    else pair<4>(w, x, y, order, n, cache, weights);
}

#if __CUDA_ARCH__ >= 800
// Share the two compressed stages across the 4/8/16-route specializations.
__device__ __forceinline__ Tile* down_stages() {
    __shared__ __align__(16) Tile buffer[2];
    return buffer;
}

// A half warp owns four output channels. It stages the next 256 columns
// while multiplying the current 256, including across panel boundaries.
// Only the initial activation gather needs a block-wide barrier.
template<int N, int width>
__device__ __forceinline__ void staged_down(const Tile* weights, float* y, const int* order, int n,
                                            const float2 (&cache)[2][width][128]) {
    const int id = threadIdx.y * 2 + threadIdx.x / 16;
    Tile* buffer = down_stages();
    auto queue = [&](int panel, int k) {
        // A 32-channel panel uses two tiles, each with four pairs of K blocks.
        stage_codes(buffer[k], id, weights[2 * panel + id / 4], 2 * (id % 4) + k);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto ready = [] {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
    };
    queue(0, 0);
    // Each lane writes one channel for every four routes. Resolve those
    // destinations once while the first panel is in flight.
    const int lane = threadIdx.x % 16, channel = id * 4 + lane % 4;
    int dst[N / 4];
    #pragma unroll
    for (int i = 0; i < N / 4; ++i) {
        const int route = i * 4 + lane / 4;
        dst[i] = route < n ? order[route] * 2048 + channel : -1;
    }
    wait_tile();
    #pragma unroll 1
    for (int panel = 0; panel < panels<512>; ++panel) {
        Product<N> result;
        queue(panel, 1);
        result.add(buffer[0], id, cache[0]);
        ready();
        if (panel + 1 < panels<512>) queue(panel + 1, 0);
        result.add(buffer[1], id, cache[1]);
        result.finish([&](int i, int, float value) {
            if (dst[i / 4] >= 0) y[dst[i / 4] + panel * 32] = value;
        });
        ready();
    }
}
#endif

template<int K, int N, int width, class T>
__device__ __forceinline__ void stripe(const T* weights, const float* x, float* y, int expert,
                                       const int* order, int n, float2 (&cache)[2][width][128]) {
    constexpr int rows = 2048 * 512 / K, pitch = K / 256, divisor = K == 2048 ? 8 : 1;
    const int base = 8 * (blockIdx.x * 4 * panels<K> + threadIdx.y);
    const int route = (32 * threadIdx.y + threadIdx.x) / (128 / N);
    const auto* src = reinterpret_cast<const float4*>(x) + (order[route < n ? route : 0] / divisor) * (K / 4);
    stage<N>(cache[0][route], src);
    if constexpr (panels<K> > 1) {
        static_assert(pitch == 2);
        stage<N>(cache[1][route], src + 64);
#if __CUDA_ARCH__ >= 800
        if constexpr (std::is_same_v<T, Tile>) {
            constexpr int channels = 32 * panels<K>;
            const int row = blockIdx.x * channels;
            return staged_down<N>(weights + (expert * rows + row) / 16, y + row, order, n, cache);
        }
#endif
        wait_tile();
    }

    #pragma unroll 1
    for (int panel = 0; panel < panels<K>; ++panel) {
        const int row = base + 4 * (threadIdx.x / 16) + panel * 32;
        const int bank = (expert * rows + row) / 4 * pitch;
        Product<N> result;
        constexpr int depth = pitch == 2 ? 2 : 1;
        #pragma unroll depth
        for (int k = 0; k < pitch; ++k) {
            if constexpr (panels<K> == 1) {
                wait_tile();
                if (k + 1 < pitch) stage<N>(cache[1 - (k & 1)][route], src + 64 * (k + 1));
            }
            if constexpr (std::is_same_v<T, Tile>) {
                result.add(weights[bank / 8], bank % 8 + k, cache[k & 1]);
            } else {
                result.template add<pitch>(weights + 4 * bank, k, cache[k & 1]);
            }
        }
        result.finish([&](int i, int r, float value) {
            if (i < n) y[order[i] * rows + row + r] = value;
        });
    }
}

// The 8-row stripe fits three blocks per SM with both code stages.
// The 16-row stripe doubles the register tile and fits two.
template<int K, int width, class T, int blocks = width == 16 ? 2 : 3>
__global__ __launch_bounds__(128, blocks) void prefill(
    const T* weights, const float* x, float* y, const int* offsets, const int* order, const int* slots) {
    const int e = bucket<true, width>(offsets, blockIdx.y);
    const int start = offsets[e];
    const int first = start + width * (int(blockIdx.y) - e - start / width);
    const int n = offsets[e + 1] - first;
    if (n <= 0) return;
    order += first;

    int expert = e;
    if constexpr (std::is_same_v<T, Q6>) {
        if (slots) expert = slots[e];
        if (expert < 0) return;
    }
    __shared__ __align__(16) float2 cache[2][width][128];
    if (width == 16 && n > 8)
        stripe<K, 16>(weights, x, y, expert, order, n, cache);
    else if (n <= 4)
        stripe<K, 4>(weights, x, y, expert, order, n, cache);
    else
        stripe<K, 8>(weights, x, y, expert, order, n, cache);
}

template<int K, class T>
inline void launch(const T* weights, const float* x, float* y, int routes,
                   const int* offsets, const int* order, cudaStream_t stream, const int* slots = nullptr) {
    constexpr int channels = (2048 * 512 / K) / (32 * panels<K>);
    const dim3 block(32, 4);
    if (routes >= 4096)
        prefill<K, 16><<<dim3(channels, 256 + routes / 16), block, 0, stream>>>(weights, x, y, offsets, order, slots);
    else
        prefill<K, 8><<<dim3(channels, 256 + routes / 8), block, 0, stream>>>(weights, x, y, offsets, order, slots);
}
} // namespace q6x4
} // namespace ae::cuda::detail
