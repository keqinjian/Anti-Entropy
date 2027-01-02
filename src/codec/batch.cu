#include "backends/kernel_params.cuh"
#include "batch.cuh"
#include "verify_input.cuh"
#include "quant_k.detail.cuh"
#include "q5_dot.cuh"
#include "gated.cuh"
#include "q6x4.detail.cuh"
#include "q6_rows.cuh"
#include "backends/warp.cuh"
#include <cstdint>
#include <type_traits>
#include "matvec.detail.cuh"

namespace ae::cuda {

void cache_q5_dot(const void* w, void* dst, int rows, cudaStream_t s) {
    using namespace detail::q5_dot;
    static_assert(sizeof(Panel)==q5_dot_row);
    prepare<<<rows,dim3(32,8),0,s>>>(static_cast<const detail::Q5*>(w),static_cast<Panel*>(dst));
}

void volta_q5_qkvz(const void* w, const float* x, float* y, int n, float* scratch, cudaStream_t stream, bool cached) {
    using namespace detail::q5_dot;
    auto* packed = reinterpret_cast<Input*>(scratch);
    encode<<<dim3(8, n), 32, 0, stream>>>(reinterpret_cast<const float4*>(x), packed);
    auto kernel = cached ? (n == 2 ? project<2,true> : n == 3 ? project<3,true> : project<1,true>)
                         : (n == 2 ? project<2,false> : n == 3 ? project<3,false> : project<1,false>);
    kernel<<<12288 / 8, dim3(32, 4), 0, stream>>>(w, packed, y);
}

namespace {
using namespace detail;

constexpr int warps = 4;

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int s = 16; s; s /= 2) x += __shfl_down_sync(0xffffffff, x, s);
    return x;
}

// Keep the original 32-lane FP32 dots while fetching several columns ahead.
template<int N>
__device__ __forceinline__ void score_rows(const float* w, const float* x, float* y) {
    const int lane = threadIdx.x;
    float scores[N] = {};
    #pragma unroll 32
    for (int col = lane; col < 2048; col += 32) {
        const float weight = w[col];
        #pragma unroll
        for (int j = 0; j < N; ++j) scores[j] = fmaf(weight, x[j * 2048 + col], scores[j]);
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const float score = warp_sum(scores[j]);
        if (!lane) y[j * 256] = score;
    }
}

template<int N, bool shared = false>
__global__ void router_scores(const float* __restrict__ w, const float* __restrict__ x,
                              float* __restrict__ y, int n) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if constexpr (shared) {
        if (row >= n) return;
        x += row * 2048;
    } else w += row * 2048;
    score_rows<N>(w, x, y + row);
}

// One CTA per expert, one warp per token. The extra CTA writes the
// shared score separately so top-8 still sees exactly 256 columns.
__global__ void joint_scores(const float* __restrict__ router, const float* __restrict__ gate,
                             const float* __restrict__ x, float* __restrict__ scores,
                             float* __restrict__ shared_score) {
    const int row = blockIdx.x, token = threadIdx.y;
    const bool shared = row == 256;
    score_rows<1>(shared ? gate : router + row * 2048, x + token * 2048,
                  shared ? shared_score + token : scores + token * 256 + row);
}

// A CTA reads one expert. Two tokens per warp keep the 32-lane FP32 dot
// order and provide enough warps to overlap the 2048-column loads.
__global__ __launch_bounds__(256, 2)
void verify_scores(const float* __restrict__ w, const float* __restrict__ x,
                   float* __restrict__ y) {
    const int lane = threadIdx.x, row = blockIdx.x, first = threadIdx.y * 2;
    w += row * 2048;
    x += first * 2048;
    float scores[2] = {};
    #pragma unroll 16
    for (int col = lane; col < 2048; col += 32) {
        const float weight = w[col];
        scores[0] = fmaf(weight, x[col], scores[0]);
        scores[1] = fmaf(weight, x[2048 + col], scores[1]);
    }
    const float score = transpose_sum(scores, lane);
    if (lane < 2) y[(first + lane) * 256 + row] = score;
}

// Two to four tokens fit all top-8 IDs in one warp. Only the first route
// to an expert computes its dots, in the original token/rank order.
template<int K>
__global__ void direct_window(const q6x4::Tile* a, const q6x4::Tile* b, const float* x,
                              float* y, const Routes* top) {
    constexpr int rows = 2048 * 512 / K, pitch = K / 256;
    const int row = blockIdx.x * 4 + threadIdx.y;
    int expert, order[4];
    const int n = direct_order(top, expert, order);
    if (!n) return;
    const int bank = (expert * (rows / 4) + row) * pitch;
    y += 4 * row;
    if (n == 1) q6x4::dot<K, 1, K == 2048>(a, b, x, y, bank, order, 1);
    else if (n == 2) q6x4::dot<K, 2, K == 2048>(a, b, x, y, bank, order, 2);
    else if (n == 3) q6x4::dot<K, 3, K == 2048>(a, b, x, y, bank, order, 3);
    else q6x4::dot<K, 4, K == 2048>(a, b, x, y, bank, order, 4);
}

// Load all 64 blocks before touching the destination. Each CTA owns one
// independent tile of the weight arena, so the conversion needs no scratch.
__global__ void pack_tile(Q8* src) {
    const int lane = threadIdx.x, j = threadIdx.y;
    src += blockIdx.x * 64;
    Q8x4* dst = reinterpret_cast<Q8x4*>(src);
    const auto* group = src + j * 4;
    const char4 code = make_char4(group[0].q[lane], group[1].q[lane],
                                  group[2].q[lane], group[3].q[lane]);
    const __half scale = group[lane & 3].d;
    __syncthreads();
    dst->code[j][lane] = code;
    if (lane < 4) dst->scale[j * 4 + lane] = scale;
}

template<int pitch>
__global__ void promote_panel(void* bank, const void* panel,
                              const AE_GRID_CONSTANT Q6Promotions batch) {
    const auto step = batch.moves[blockIdx.y];
    const size_t src = size_t(step.id) * gridDim.x + blockIdx.x;
    const size_t dst = size_t(step.slot) * gridDim.x + blockIdx.x;
    q6x4::restore<pitch>(static_cast<const q6x4::Tile*>(panel)[src],
                         static_cast<Q6*>(bank) + dst * 32);
}

template<int pitch>
__global__ void gather_panel(void* dst, const void* bank,
                             const AE_GRID_CONSTANT Q6PanelSlots slots) {
    const size_t id = blockIdx.y, tile = id * gridDim.x + blockIdx.x;
    const int slot = slots.index[id];
    const size_t from = slot < 0 ? tile : size_t(slot) * gridDim.x + blockIdx.x;
    const auto* src = static_cast<const Q6*>(slot >= 0 ? bank : dst) + from * 32;
    q6x4::interleave_tile<pitch>(src, static_cast<q6x4::Tile*>(dst)[tile]);
}

template<int N, int M>
__global__ void packed_q8(const Q8x4* w, const float* x, float* y, int cols, int rows, int n) {
    const int lane = threadIdx.x;
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * M;
    if (row >= rows) return;
    const int first = blockIdx.y * N, tiles = cols / 2048;
    float sums[(N == 3 ? 4 : N) * M] = {};
    int base[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) base[i] = (first + i < n ? first + i : 0) * cols + lane;
    constexpr int depth = M == 1 ? 4 : 8 / N;
    #pragma unroll depth
    for (int k = 0; k < cols; k += 128) {
        char4 code[M];
        uint2 scale[M];
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const Q8x4& q = w[(row + j) * tiles + k / 2048];
            const int group = k / 128 % 16;
            code[j] = q.code[group][lane];
            scale[j] = reinterpret_cast<const uint2*>(q.scale)[group];
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float v[N];
            #pragma unroll
            for (int i = 0; i < N; ++i) v[i] = x[base[i] + k + 32 * p];
            #pragma unroll
            for (int j = 0; j < M; ++j) {
                const unsigned bits = (p < 2 ? scale[j].x : scale[j].y) >> ((p & 1) * 16);
                const float d = __half2float(__ushort_as_half(bits));
                const float weight = d * reinterpret_cast<const i8*>(&code[j])[p];
                #pragma unroll
                for (int i = 0; i < N; ++i)
                    sums[i * M + j] = fmaf(weight, v[i], sums[i * M + j]);
            }
        }
    }
    const float result = transpose_sum(sums, lane);
    const int token = first + lane / M;
    if (lane < N * M && token < n) y[token * rows + row + lane % M] = result;
}

template<int N, int M>
void launch_packed(const Q8x4* w, const float* x, float* y, int cols, int rows, int n, cudaStream_t stream) {
    const dim3 grid((rows + M * warps - 1) / (M * warps), (n + N - 1) / N);
    packed_q8<N, M><<<grid, dim3(32, warps), 0, stream>>>(w, x, y, cols, rows, n);
}

// One weight pass for a full verification batch. Eight warps share a
// 16 x 256 input stripe, each warp computing two adjacent output rows.
// Stage raw Q8 in aligned 272-byte strips. Q8x4 already supports direct
// word loads, so its codes can be read while the input stripe is in flight.
template<class T>
__global__ __launch_bounds__(256, 2)
void verify16(const T* weights, const float* x, float* y, int rows) {
    constexpr int cols = 2048, stripe = 256, width = 16;
    constexpr bool raw = std::is_same_v<T, Q8>;
    __shared__ __align__(16) float input[2][width][stripe];
    [[maybe_unused]] __shared__ __align__(16) Q8 blocks[2][width][stripe / 32];
    const int lane = threadIdx.x, pair = 2 * threadIdx.y;
    const int token = pair + lane / 16, first = width * blockIdx.x;
    auto queue = [&](int k) {
        if constexpr (raw) {
            const auto* src = reinterpret_cast<const uint4*>(
                weights + (first + token) * (cols / 32) + k * (stripe / 32));
            auto* dst = reinterpret_cast<uint4*>(blocks[k & 1][token]);
            const int j = lane % 16;
            q6x4::copy16(dst + j, src + j);
            if (!j) q6x4::copy16<16>(dst, src);
        }
        // One half warp per token, four 16-byte transfers per lane.
        q6x4::stage<8>(reinterpret_cast<float2*>(input[k & 1][token]),
                        reinterpret_cast<const float4*>(x + token * cols + k * stripe));
    };
    queue(0);
    float sums[2 * width] = {};
    #pragma unroll 1
    for (int k = 0; k < cols / stripe; ++k) {
        float w[2][stripe / 32];
        if constexpr (!raw) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const Q8x4& tile = weights[first + pair + r];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int group = 2 * k + j;
                    const auto code = tile.code[group][lane];
                    const auto scales = reinterpret_cast<const uint2*>(tile.scale)[group];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const unsigned bits = (p < 2 ? scales.x : scales.y) >> ((p & 1) * 16);
                        w[r][4 * j + p] = __half2float(__ushort_as_half(bits)) *
                                          reinterpret_cast<const i8*>(&code)[p];
                    }
                }
            }
        }
        q6x4::wait_tile();
        if (k + 1 < cols / stripe) queue(k + 1);
        #pragma unroll
        for (int p = 0; p < stripe / 32; ++p) {
            if constexpr (raw) {
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                    w[r][p] = value(blocks[k & 1][pair + r], 32 * p + lane);
            }
            #pragma unroll
            for (int i = 0; i < width; ++i) {
                const float v = input[k & 1][i][32 * p + lane];
                sums[2 * i]     = fmaf(w[0][p], v, sums[2 * i]);
                sums[2 * i + 1] = fmaf(w[1][p], v, sums[2 * i + 1]);
            }
        }
    }
    y[(lane / 2) * rows + first + pair + lane % 2] = transpose_sum(sums, lane);
}

// A warp reuses each weight for N tokens and each activation for M output
// channels. Keeping K in matvec order gives the same FP32 reduction tree.
template<int M, int N, bool exchange = false, class T>
__device__ __forceinline__ void tile(const T* w, const float* x, float* y,
                                     int cols, int rows, int pitch, int valid,
                                     const int* order, int divisor) {
    const int lane = threadIdx.x;
    int base[N];
    float sums[M * N] = {};
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        int j = i < valid ? i : 0;
        base[i] = (order ? order[j] / divisor : j) * cols + lane;
    }
    constexpr int span = width<T> == 256 ? 256 : 32;
    // Only the single-channel fallback can have an incomplete last warp.
    const int limit = cols - (M == 1 && !exchange ? lane : 0);
    auto step = [&](int k) {
        #pragma unroll
        for (int p = 0; p < span / 32; ++p) {
            float xv[N];
            #pragma unroll
            for (int i = 0; i < N; ++i) xv[i] = x[base[i] + k + 32 * p];
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                float v;
                if constexpr (span == 256) v = plane_value(w[r * pitch + k / 256], p, lane);
                else v = value(w + r * pitch, k + lane);
                #pragma unroll
                for (int i = 0; i < N; ++i) sums[i * M + r] = fmaf(v, xv[i], sums[i * M + r]);
            }
        }
    };
    if constexpr (exchange && std::is_same_v<T, Q8>) {
        // Keep multiple independent loads outstanding. Skinny projections
        // have fewer output accumulators, leaving room for a deeper pipeline.
        constexpr int depth = M == 1 ? 16 : 4;
        #pragma unroll depth
        for (int k = 0; k < limit; k += span) step(k);
    } else if constexpr (std::is_same_v<T,Q6> && M==1) {
        #pragma unroll 2
        for (int k = 0; k < limit; k += span) step(k);
    } else {
        for (int k = 0; k < limit; k += span) step(k);
    }
    if constexpr (exchange) {
        const float sum = transpose_sum(sums, lane);
        const int i = lane / M;
        if (i < N && i < valid) y[(order ? order[i] : i) * rows + lane % M] = sum;
    } else {
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                float sum = warp_sum(sums[i * M + r]);
                if (!lane && i < valid) y[(order ? order[i] : i) * rows + r] = sum;
            }
        }
    }
}

template<int K>
__device__ __forceinline__ float q8_dot(const Q8* w, const float* x) {
    float sum = 0;
    #pragma unroll 8
    for (int i = threadIdx.x; i < K; i += 32)
        sum = fmaf(value(w, i), x[i], sum);
    return warp_sum(sum);
}

// Coalesce a short projection into one read per Q8 row. Each warp
// replays the same reduction for one token, avoiding a padded fourth dot.
template<int K, int Channels>
__global__ void short_q8(const Q8* w, const float* x, float* y, int rows) {
    constexpr int width = Channels * (K / 32) * sizeof(Q8) / sizeof(int4);
    __shared__ int4 cache[width];
    const int lane = threadIdx.x, warp = threadIdx.y;
    const auto* src = reinterpret_cast<const int4*>(w) + blockIdx.x * width;
    for (int i = warp * 32 + lane; i < width; i += 32 * blockDim.y) cache[i] = src[i];
    __syncthreads();
    const int token = warp / Channels, j = warp % Channels;
    const auto* b = reinterpret_cast<const Q8*>(cache) + j * (K / 32);
    const float sum = q8_dot<K>(b, x + token * K);
    if (!lane) y[token * rows + blockIdx.x * Channels + j] = sum;
}

// Tile across tokens as well as output channels. Qwen4's 8192 -> 260
// projection otherwise launches just 17 blocks for a verification batch.
template<int M, int N>
__global__ __launch_bounds__(warps * 32, 4)
void q8_rows(const Q8* w, const float* x, float* y, int cols, int rows, int n) {
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * M;
    if (row >= rows) return;
    const int first = blockIdx.y * N;
    const int pitch = cols / 32;
    tile<M, N, true>(w + row * pitch, x + first * cols, y + first * rows + row,
                     cols, rows, pitch, n - first, nullptr, 1);
}

template<int M, int N>
void launch_q8(const Q8* w, const float* x, float* y, int cols, int rows, int n, cudaStream_t stream) {
    constexpr int group = M == 1 ? 2 : warps;
    const dim3 grid((rows + M * group - 1) / (M * group), (n + N - 1) / N);
    q8_rows<M, N><<<grid, dim3(32, group), 0, stream>>>(w, x, y, cols, rows, n);
}

// In short verification windows, tiling eight tokens wastes most of the
// register file. Use the actual count and two channels per warp.
template<int N, class T, bool fixed = false>
__global__ void small_dense(const T* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                            int cols, int rows, int pitch) {
    const int row = 2 * (blockIdx.x * warps + threadIdx.y);
    if constexpr (fixed) {
        tile<2, N>(w + row * 8, x, y + row, 2048, rows, 8, N, nullptr, 1);
    } else if (row < rows) {
        tile<2, N>(w + row * pitch, x, y + row, cols, rows, pitch, N, nullptr, 1);
    }
}

// All vocabulary rows use the same few hidden vectors. Reuse them across
// a larger block and spend the available memory bandwidth on Q8 weights.
template<int N>
__global__ void vocabulary(const Q8* w, const float* x, float* y, int rows) {
    constexpr int cols = 2048, pitch = cols / 32;
    __shared__ float cache[N * cols];
    for (int i = threadIdx.y * 32 + threadIdx.x; i < N * cols; i += blockDim.y * 32)
        cache[i] = x[i];
    __syncthreads();
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    w += row * pitch;
    const int lane = threadIdx.x & 31;
    float sums[N] = {};
    #pragma unroll 4
    for (int b = 0; b < pitch; ++b) {
        float weight = value(w, b * 32 + lane);
        #pragma unroll
        for (int j = 0; j < N; ++j)
            sums[j] = fmaf(weight, cache[j * cols + b * 32 + lane], sums[j]);
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float sum = warp_sum(sums[j]);
        if (!lane) y[j * rows + row] = sum;
    }
}

template<int N, class T>
void launch_small(const T* w, const float* x, float* y, int cols, int rows, cudaStream_t stream) {
    if constexpr (std::is_same_v<T, Q8>) {
        if (cols == 2048 && rows >= 65536) {
            vocabulary<N><<<(rows + 15) / 16, dim3(32, 16), 0, stream>>>(w, x, y, rows);
            return;
        }
    }
    const int count = (rows + 2 * warps - 1) / (2 * warps);
    small_dense<N><<<count, dim3(32, warps), 0, stream>>>(w, x, y, cols, rows, blocks(w, cols));
}

// For short verification batches there are far more expert IDs than routes.
// Invert offsets cooperatively in two ballot rounds, then assign one CTA
// stripe to the first route of each group of up to four.
template<int M, bool direct = false, class T>
__global__ void short_routed(const T* w, const float* x, float* y,
                             int cols, int rows, int pitch, const int* offsets,
                             const int* order, const int* slots, int divisor, const Routes* top = nullptr) {
    int e, local[4];
    const int n = short_group<direct>(top, offsets, order, e, local);
    if (!n) return;
    const int slot = slots ? slots[e] : e;
    const int row = (blockIdx.x * warps + threadIdx.y) * M;
    if (slot < 0 || row >= rows) return;
    w += (std::size_t(slot) * rows + row) * pitch;
    if (n == 1) tile<M, 1, true>(w, x, y + row, cols, rows, pitch, n, order, divisor);
    else if (n == 2) tile<M, 2, true>(w, x, y + row, cols, rows, pitch, n, order, divisor);
    else tile<M, 4, true>(w, x, y + row, cols, rows, pitch, n, order, divisor);
}

template<int M, int N = 8, class T>
__global__ void packed_dense(const T* w, const float* x, float* y,
                             int cols, int rows, int pitch, int n) {
    // For wide prefill tiles keep two neighboring token stripes on each SM.
    constexpr int stripes = N / 8, parallel = warps / stripes;
    const int row = (blockIdx.x * parallel + threadIdx.y % parallel) * M;
    const int first = (blockIdx.y * stripes + threadIdx.y / parallel) * N;
    if (row >= rows || first >= n) return;
    tile<M, N>(w + row * pitch, x + first * cols, y + first * rows + row,
               cols, rows, pitch, n - first, nullptr, 1);
}

template<int M, bool split = false, class T>
__global__ void packed_routed(const T* w, const float* x, float* y,
                              int cols, int rows, int pitch, const int* offsets,
                              const int* order, const int* slots, int divisor) {
    constexpr bool transpose = !split && M == 4 && std::is_same_v<T, Q6>;
    const int key = blockIdx.y;
    const int e = split ? bucket<true>(offsets, key) : key;
    const int t = split ? key - e - offsets[e] / 8 : int(blockIdx.z);
    int first = offsets[e] + t * 8;
    const int end = offsets[e + 1];
    if (first >= end) return;
    const int slot = slots ? slots[e] : e;
    const int row = (blockIdx.x * warps + threadIdx.y) * M;
    if (slot < 0 || row >= rows) return;
    w += (std::size_t(slot) * rows + row) * pitch;
    for (; first < end; first += gridDim.z * 8) {
        int n = end - first;
        if (n <= 2) tile<M, 2, transpose>(w, x, y + row, cols, rows, pitch, n, order + first, divisor);
        else if (n <= 4) tile<M, 4, transpose>(w, x, y + row, cols, rows, pitch, n, order + first, divisor);
        else tile<M, 8, transpose>(w, x, y + row, cols, rows, pitch, n, order + first, divisor);
        if constexpr (split) break;
    }
}

template<class T>
__global__ void read_rows(const T* weights, float* y, int cols, int pitch,
                          const int* ids, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols) return;
    const int token = blockIdx.y;
    // A chained draft may have encountered an invalid logit. The host
    // rejects the whole chain after the graph finishes, before verification.
    const float v = ids[token] < 0 ? 0.f : value(weights + std::size_t(ids[token]) * pitch, i);
    for (int j = i; j < stride; j += cols) y[token * stride + j] = v;
}

template<int M, class T>
void launch(const T* w, const float* x, float* y, int cols, int rows, int n,
            const int* offsets, const int* order, const int* slots, int divisor,
            cudaStream_t stream) {
    const int blocks_x = (rows + warps * M - 1) / (warps * M);
    const int pitch = blocks(w, cols);
    if (offsets) {
        // Cover average expert occupancy. Hotter buckets loop over extra tiles.
        constexpr int pass = 256 * 8;
        if constexpr (M == 4 && std::is_same_v<T, Q6>) {
            if (rows < cols && n >= 1024) {
                const dim3 split(blocks_x, 256 + n / 8);
                packed_routed<M, true><<<split, dim3(32, warps), 0, stream>>>(
                    w, x, y, cols, rows, pitch, offsets, order, slots, divisor);
                return;
            }
        }
        const dim3 grid(blocks_x, 256, (n + pass - 1) / pass);
        packed_routed<M><<<grid, dim3(32, warps), 0, stream>>>(
            w, x, y, cols, rows, pitch, offsets, order, slots, divisor);
    } else {
        if constexpr (M == 4 && std::is_same_v<T, Q8>) {
            if (n >= 128 && rows >= 1024) {
                const dim3 wide((rows + 7) / 8, (n + 31) / 32);
                packed_dense<M, 16><<<wide, dim3(32, warps), 0, stream>>>(w, x, y, cols, rows, pitch, n);
                return;
            }
        }
        const dim3 grid(blocks_x, (n + 7) / 8);
        packed_dense<M><<<grid, dim3(32, warps), 0, stream>>>(w, x, y, cols, rows, pitch, n);
    }
}

void multiply(Encoding type, const void* weights, const float* x, float* y,
              int cols, int rows, int n, const int* offsets, const int* order,
              const int* slots, int divisor, cudaStream_t stream) {
    // For short verification, let each warp focus on one output channel.
    // The vocabulary already has its own shared-input kernel below.
    if (!offsets && type == Encoding::Q8_0 && n >= 2 && n <= 32 &&
        (n >= 4 || rows < 65536) && rows % 4 == 0 && cols % 32 == 0) {
        const auto* w = static_cast<const Q8*>(weights);
        if (n == 2) return launch_q8<1, 2>(w, x, y, cols, rows, n, stream);
        if (n == 3 || rows <= 512) return launch_q8<1, 4>(w, x, y, cols, rows, n, stream);
        if (n == 4 && rows < 65536) return launch_q8<4, 4>(w, x, y, cols, rows, n, stream);
        return launch_q8<4, 8>(w, x, y, cols, rows, n, stream);
    }
    detail::dispatch(type, [=](auto p) {
        const auto* w = static_cast<decltype(p)>(weights);
        using T = std::decay_t<decltype(*p)>;
        constexpr bool q6 = std::is_same_v<T, Q6>;
        // Four channels of affine/IQ planes raise live state to 168 registers
        // per lane on Ada. Two channels still share every activation load.
        constexpr int channels = width<T> == 256 && !q6 ? 2 : 4;
        if constexpr (q6) {
            // n counts routes, eight per input token. Keep the short-window
            // path below for decode and small verification batches.
            if (offsets && n >= 128 && reinterpret_cast<std::uintptr_t>(x) % alignof(float4) == 0) {
                if (cols == 2048 && rows == 512 && divisor == 8)
                    return q6x4::launch<2048>(w, x, y, n, offsets, order, stream, slots);
                if (cols == 512 && rows == 2048 && divisor == 1)
                    return q6x4::launch<512>(w, x, y, n, offsets, order, stream, slots);
            }
        }
        if constexpr (q6 || std::is_same_v<T,Q5>) {
            // Eight native blocks per channel. Fixed K lets short MTP
            // projections fold every activation offset at compile time.
            if (!offsets && cols == 2048 && rows >= 8192 && rows < 65536 &&
                rows % (2 * warps) == 0 && n >= 2 && n <= 4) {
                auto kernel = n == 2 ? small_dense<2,T,true> : n == 3 ? small_dense<3,T,true> : small_dense<4,T,true>;
                kernel<<<rows / (2 * warps),dim3(32,warps),0,stream>>>(w,x,y,cols,rows,8);
                return;
            }
        }
        if constexpr (q6 || std::is_same_v<T, Q4>) {
            if (offsets && n <= 64 && rows % channels == 0) {
                const int blocks_x = (rows + warps * channels - 1) / (warps * channels);
                short_routed<channels><<<dim3(blocks_x, n), dim3(32, warps), 0, stream>>>(
                    w, x, y, cols, rows, detail::blocks(p, cols), offsets, order, slots, divisor);
                return;
            }
        }
        if (!offsets && n <= 4 && rows % 2 == 0 && cols % 32 == 0 &&
            (!q6 || (cols == 2048 && rows >= 65536) ||
             (cols == 4096 && rows == 2048 && n >= 2))) {
            if (n == 2) return launch_small<2>(w, x, y, cols, rows, stream);
            if (n == 3) return launch_small<3>(w, x, y, cols, rows, stream);
            return launch_small<4>(w, x, y, cols, rows, stream);
        }
        if (rows % channels == 0 && cols % 32 == 0)
            launch<channels>(w, x, y, cols, rows, n, offsets, order, slots, divisor, stream);
        else
            launch<1>(w, x, y, cols, rows, n, offsets, order, slots, divisor, stream);
    });
}
// A 4096-wide attention row has exactly 16 Q6 blocks. Each lane pair reads
// one header, separating the even/odd gains used by the two half-warps.
template<int N>
__global__ void q6_output(const Q6* __restrict__ w,const float* __restrict__ x,float* y) {
#if __CUDA_ARCH__ == 700
    const int row=blockIdx.x*warps+threadIdx.y,lane=threadIdx.x;
    w+=row*16;
    const auto& header=w[lane/2];
    // Native blocks are 210 bytes apart, so only 16-bit loads are aligned.
    const auto* g=reinterpret_cast<const unsigned short*>(header.scales)+4*(lane&1);
    const unsigned a=g[0]|unsigned(g[1])<<16,b=g[2]|unsigned(g[3])<<16;
    const unsigned even=__byte_perm(a,b,0x6420),odd=__byte_perm(a,b,0x7531);
    const unsigned peer=__shfl_xor_sync(~0u,lane&1 ? even : odd,1);
    const unsigned low=lane&1 ? peer : even,high=lane&1 ? odd : peer;
    const float scale=__half2float(header.d);
    float sums[N==3 ? 4 : N]={};
    #pragma unroll 2
    for (int i=0;i<16;++i) {
        const auto& q=w[i];
        const int owner=2*i+lane/16;
        q6_rows::Block8 block;
        block.d=__shfl_sync(~0u,scale,owner);
        block.gains[0]=__shfl_sync(~0u,low,owner);
        block.gains[1]=__shfl_sync(~0u,high,owner);
        block.lo=q.lo[lane]|q.lo[lane+32]<<8|q.lo[lane+64]<<16|unsigned(q.lo[lane+96])<<24;
        block.hi=q.hi[lane]|q.hi[lane+32]<<8;
        #pragma unroll
        for (int p=0;p<8;++p) {
            const float v=block.at(p);
            #pragma unroll
            for (int t=0;t<N;++t) sums[t]=fmaf(v,x[t*4096+i*256+32*p+lane],sums[t]);
        }
    }
    const float result=transpose_sum(sums,lane);
    if (lane<N) y[lane*2048+row]=result;
#else
    const int row=blockIdx.x*warps+threadIdx.y;
    tile<1,N>(w+row*16,x,y+row,4096,2048,16,N,nullptr,1);
#endif
}

struct alignas(32) Q5Panel {
    unsigned lo[32];
    unsigned char hi[32];
    float2 factors[8];
};

static_assert(sizeof(Q5Panel)==q5_panel_bytes);

__global__ void k_panel(const Q5* w,Q5Panel* panel) {
    const int lane=threadIdx.x;
    const int i=blockIdx.x*blockDim.y+threadIdx.y;
    const auto& b=w[i];
    auto& t=panel[i];
    unsigned lo=0;
    #pragma unroll
    for (int p=0;p<4;++p) lo|=unsigned(b.qs[(p+1)*32+lane])<<(8*p);
    t.lo[lane]=lo;
    t.hi[lane]=b.qs[lane];
    if (lane<8) {
        const auto* s=b.scales;
        const int g=lane;
        int gain=g<4 ? s[g]&63 : (s[g+4]&15)+16*(s[g-4]>>6);
        int bias=g<4 ? s[g+4]&63 : (s[g+4]>>4)+16*(s[g]>>6);
        t.factors[g]={__half2float(b.d)*gain,-__half2float(b.m)*bias};
    }
}

// Reuse each activation across adjacent channels as well as draft rows.
// Keep the original affine codes, K order and FP32 accumulation. A binary16
// scale times a six-bit gain and a five-bit code fits the FP32 significand.
template<int N,bool Paired=false>
__global__ void k_verify(const Q5Panel* __restrict__ w,const float* __restrict__ x,
                         float* __restrict__ y,int rows,const Q8* ba,float* scales) {
    const int lane=threadIdx.x;
    // Start all 64 beta/alpha projections before the main QKVZ wave.
    // Each active warp follows the same lane order as short_q8<2048>.
    constexpr int aux=Paired ? (N==8 ? 128 : 64) : 0;
    if (Paired && blockIdx.x<aux) {
        const int token=threadIdx.y+4*(blockIdx.x/64);
        if (token>=N) return;
        const int row=blockIdx.x%64;
        const float sum=q8_dot<2048>(ba+row*64,x+token*2048);
        if (!lane) scales[token*64+row]=sum;
        return;
    }
    const int row=((blockIdx.x-aux)*blockDim.y+threadIdx.y)*2;
    float sums[N][2]={};
    #pragma unroll 1
    for (int b=0;b<8;++b) {
        unsigned lo[2],hi[2];
        #pragma unroll
        for (int j=0;j<2;++j) {
            const auto& t=w[(row+j)*8+b];
            lo[j]=t.lo[lane]; hi[j]=t.hi[lane];
        }
        #pragma unroll
        for (int p=0;p<8;++p) {
            float v[N];
            #pragma unroll
            for (int i=0;i<N;++i) v[i]=x[i*2048+b*256+32*p+lane];
            #pragma unroll
            for (int j=0;j<2;++j) {
                const float2 f=w[(row+j)*8+b].factors[p];
                const unsigned code=((lo[j]>>(p*4))&15)+16*((hi[j]>>p)&1);
                const float weight=fmaf(float(code),f.x,f.y);
                #pragma unroll
                for (int i=0;i<N;++i) sums[i][j]=fmaf(v[i],weight,sums[i][j]);
            }
        }
    }
    #pragma unroll
    for (int i=0;i<N;++i) {
        #pragma unroll
        for (int j=0;j<2;++j) {
            const float value=warp_sum(sums[i][j]);
            if (!lane) y[i*rows+row+j]=value;
        }
    }
}

// All five QSA projections consume the same 2048 activations. Keep the
// two-channel short GEMV tile and queue narrow projections ahead of Q.
template<int N>
__global__ void qsa_q6(verify_input::Weights w, const float* x, verify_input::Outputs y) {
    const int row = 2 * (blockIdx.x * warps + threadIdx.y);
    if (row < 640) {
        const bool iq = row >= 128;
        const int offset = iq ? row - 128 : row;
        const auto* b = static_cast<const BF*>(iq ? w.iq : w.ik);
        tile<2, N>(b + offset * 2048, x, (iq ? y.iq : y.ik) + offset,
                   2048, iq ? 512 : 128, 2048, N, nullptr, 1);
    } else if (row < 1664) {
        const bool k = row < 1152;
        const int offset = row - (k ? 640 : 1152);
        const auto* b = static_cast<const Q8*>(k ? w.k : w.v);
        tile<2, N>(b + offset * 64, x, (k ? y.k : y.v) + offset, 2048, 512, 64, N, nullptr, 1);
    } else {
        const int offset = row - 1664;
        tile<2, N>(static_cast<const Q6*>(w.q) + offset * 8, x, y.q + offset,
                   2048, 8192, 8, N, nullptr, 1);
    }
}
} // namespace

bool verify_input::project_q6(Weights w, const float* x, Outputs y, int n, cudaStream_t s) {
    if (n < 2 || (n > 4 && n != 8)) return false;
    auto kernel = n == 8 ? qsa_q6<8> : n == 2 ? qsa_q6<2> : n == 3 ? qsa_q6<3> : qsa_q6<4>;
    kernel<<<(1664 + 8192) / (2 * warps), dim3(32, warps), 0, s>>>(w, x, y);
    return true;
}

void verify_q6_output(const void* w,const float* x,float* y,int n,cudaStream_t stream) {
    auto kernel=n==2 ? q6_output<2> : n==3 ? q6_output<3> : q6_output<4>;
    kernel<<<2048/warps,dim3(32,warps),0,stream>>>(static_cast<const Q6*>(w),x,y);
}

void cache_q5(const void* w,void* dst,int rows,cudaStream_t stream) {
    k_panel<<<rows,dim3(32,8),0,stream>>>(static_cast<const Q5*>(w),static_cast<Q5Panel*>(dst));
}

void verify_q5(const void* panel,const float* x,float* y,int rows,int n,cudaStream_t stream,
               const void* ba,float* scales) {
    const auto kernel=ba ? (n==8 ? k_verify<8,true> : n==4 ? k_verify<4,true> :
                            n==3 ? k_verify<3,true> : k_verify<2,true>)
                         : (n==8 ? k_verify<8> : n==4 ? k_verify<4> : n==3 ? k_verify<3> :
                            n==2 ? k_verify<2> : k_verify<1>);
    const int aux=ba ? (n==8 ? 128 : 64) : 0;
    kernel<<<rows/8+aux,dim3(32,4),0,stream>>>(
        static_cast<const Q5Panel*>(panel),x,y,rows,static_cast<const Q8*>(ba),scales);
}

void pack_q8_tiles(void* weights, int count, cudaStream_t stream) {
    pack_tile<<<count, dim3(32, 16), 0, stream>>>(static_cast<Q8*>(weights));
}

// Every warp converts one block. The odd magnitudes and the original
// per-group scales are unchanged. No dequantization or fitting is needed.
static __global__ void lift_iq3s(const IQ3S* src,IQ3P* dst) {
    const int i=blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    const auto& b=src[i];
    auto& t=dst[i];
    if (lane==0) t.d=b.d;
    if (lane<4) t.scales[lane]=b.scales[lane];
    #pragma unroll
    for (int h=0;h<2;++h) {
        const int p=h*32+lane;
        float gain;
        unsigned signs;
        const unsigned word=iq3_word(b,p/8,p%8,gain,signs);
        unsigned packed=0;
        #pragma unroll
        for (int j=0;j<4;++j) {
            const int mag=(word>>(8*j))&255;
            const int v=(signs>>j)&1 ? -mag : mag;
            packed|=((v+15)/2)<<(4*j);
        }
        reinterpret_cast<std::uint16_t*>(t.qs)[p]=packed;
    }
}

void pack_iq3s_tiles(const void* src,void* dst,int blocks,cudaStream_t stream) {
    lift_iq3s<<<blocks/8,dim3(32,8),0,stream>>>(static_cast<const IQ3S*>(src),static_cast<IQ3P*>(dst));
}

void pack_q6_tiles(void* weights, int count, int cols, cudaStream_t stream) {
    if (cols == 2048) q6x4::interleave<8><<<count, 128, 0, stream>>>(weights);
    else q6x4::interleave<2><<<count, 128, 0, stream>>>(weights);
}

void unpack_q6_tiles(void* weights, int count, int cols, cudaStream_t stream) {
    if (cols == 2048) q6x4::deinterleave<8><<<count, 128, 0, stream>>>(weights);
    else q6x4::deinterleave<2><<<count, 128, 0, stream>>>(weights);
}

void promote_q6_tiles(void* bank, const void* panel, Q6Promotions batch, int count,
                      int tiles_per_expert, int cols, cudaStream_t stream) {
    const dim3 grid(tiles_per_expert, count);
    if (cols == 2048) promote_panel<8><<<grid, 128, 0, stream>>>(bank, panel, batch);
    else promote_panel<2><<<grid, 128, 0, stream>>>(bank, panel, batch);
}

void gather_q6_tiles(void* dst, const void* bank, Q6PanelSlots slots,
                     int tiles_per_expert, int cols, cudaStream_t stream) {
    const dim3 grid(tiles_per_expert, 256);
    if (cols == 2048) gather_panel<8><<<grid, 128, 0, stream>>>(dst, bank, slots);
    else gather_panel<2><<<grid, 128, 0, stream>>>(dst, bank, slots);
}

void down_slots_q6(const void* down, const float* hidden, float* y, int n,
                   const Routes* top, const int* slots, cudaStream_t stream) {
    short_routed<4, true><<<dim3(2048 / (4 * warps), n * 8), dim3(32, warps), 0, stream>>>(
        static_cast<const Q6*>(down), hidden, y, 512, 2048, 2, nullptr, nullptr, slots, 1, top);
}

void volta_q6x4(const void* weights, const void* up, const float* x, float* y,
                int n, const Routes* top, cudaStream_t stream) {
    const auto run = up ? q6x4::short_routes<2048, true> : q6x4::short_routes<512, true>;
    run<<<dim3(up ? 64 : 128, n * 8), dim3(32, 4), 0, stream>>>(
        static_cast<const q6x4::Tile*>(weights), static_cast<const q6x4::Tile*>(up), x, y, top);
}

void gated_q6x4(const void* gate, const void* up, const float* x, float* hidden,
                float*, int n, const Routes* top, const int* offsets,
                const int* order, cudaStream_t stream) {
    const auto* g = static_cast<const q6x4::Tile*>(gate);
    const auto* u = static_cast<const q6x4::Tile*>(up);
    if (!offsets && n > 1 && n <= 4) {
        direct_window<2048><<<dim3(32, n * 8), dim3(32, 4), 0, stream>>>(g, u, x, hidden, top);
        return;
    }
    if (n <= 16) {
        q6x4::short_window<2048><<<dim3(32, n * 8), dim3(32, 4), 0, stream>>>(
            g, u, x, hidden, n == 1 ? top : nullptr, offsets, order);
        return;
    }
    q6x4::gated<<<dim3(32, 256 + n / 2), dim3(32, 4), 0, stream>>>(g, u, x, hidden, offsets, order);
}

void down_q6x4(const void* down, const float* hidden, float* y, int n,
               const Routes* top, const int* offsets, const int* order, cudaStream_t stream) {
    const auto* d = static_cast<const q6x4::Tile*>(down);
    if (!offsets && n > 1 && n <= 4) {
        direct_window<512><<<dim3(128, n * 8), dim3(32, 4), 0, stream>>>(d, nullptr, hidden, y, top);
        return;
    }
    if (n <= 16) {
        q6x4::short_window<512><<<dim3(128, n * 8), dim3(32, 4), 0, stream>>>(
            d, nullptr, hidden, y, n == 1 ? top : nullptr, offsets, order);
        return;
    }
    q6x4::launch<512>(d, hidden, y, n * 8, offsets, order, stream);
}

void joint_router(const void* router, const void* gate, const float* x, float* scores,
                  float* shared_score, int n, cudaStream_t stream) {
    joint_scores<<<257, dim3(32, n), 0, stream>>>(static_cast<const float*>(router),
        static_cast<const float*>(gate), x, scores, shared_score);
}

void verify_q8(const void* weights, const float* x, float* y,
               int cols, int rows, int n, cudaStream_t stream) {
    const auto* w = static_cast<const Q8*>(weights);
    if (cols == 2048)
        short_q8<2048, 1><<<rows, dim3(32, n), 0, stream>>>(w, x, y, rows);
    else
        short_q8<512, 2><<<rows / 2, dim3(32, 2 * n), 0, stream>>>(w, x, y, rows);
}

void matmul(Encoding type, const void* weights, const float* x, float* y,
            int cols, int rows, int n, cudaStream_t stream) {
    if (n == 0) return;
    if (n == 16 && cols == 2048 && rows >= 8192 && rows % 16 == 0 &&
        (type == Encoding::Q8_0 || type == Encoding::Q8x4) &&
        (reinterpret_cast<std::uintptr_t>(weights) | reinterpret_cast<std::uintptr_t>(x)) % 16 == 0) {
        if (type == Encoding::Q8_0)
            verify16<<<rows / 16, dim3(32, 8), 0, stream>>>(static_cast<const Q8*>(weights), x, y, rows);
        else
            verify16<<<rows / 16, dim3(32, 8), 0, stream>>>(static_cast<const Q8x4*>(weights), x, y, rows);
        return;
    }
    if (type == Encoding::F32 && cols == 2048) {
        const auto* w = static_cast<const float*>(weights);
        if (rows == 1) {
            router_scores<1, true><<<(n + 3) / 4, dim3(32, 4), 0, stream>>>(w, x, y, n);
            return;
        }
        if (rows == 256 && n <= 4) {
            const auto kernel = n == 1 ? router_scores<1> : n == 2 ? router_scores<2> :
                                n == 3 ? router_scores<3> : router_scores<4>;
            kernel<<<128, dim3(32, 2), 0, stream>>>(w, x, y, n);
            return;
        }
        if (rows == 256 && n <= 16 && n % 2 == 0) {
            verify_scores<<<256, dim3(32, n / 2), 0, stream>>>(w, x, y);
            return;
        }
    }
    if (type == Encoding::Q8x4 && n <= 32 && rows % 2 == 0) {
        const auto* w = static_cast<const Q8x4*>(weights);
        if (n == 1) return launch_packed<1, 1>(w, x, y, cols, rows, n, stream);
        // Fill the 32 warp accumulators with channels as well as tokens.
        // Keep one channel for narrow grids where CTA count limits occupancy.
        if (rows >= 8192 && rows % 8 == 0) {
            if (n == 2) return launch_packed<2, 2>(w, x, y, cols, rows, n, stream);
            if (n == 3 && rows >= 65536) return launch_packed<3, 4>(w, x, y, cols, rows, n, stream);
            if (n <= 4) return launch_packed<4, 8>(w, x, y, cols, rows, n, stream);
            return launch_packed<8, 4>(w, x, y, cols, rows, n, stream);
        }
        if (n == 2) return launch_packed<2, 1>(w, x, y, cols, rows, n, stream);
        if (n <= 4) return launch_packed<4, 1>(w, x, y, cols, rows, n, stream);
        if (cols == 4096) return launch_packed<4, 2>(w, x, y, cols, rows, n, stream);
        return launch_packed<8, 2>(w, x, y, cols, rows, n, stream);
    }
    if (n == 1) return matvec(type, weights, x, y, cols, rows, stream);
    multiply(type, weights, x, y, cols, rows, n, nullptr, nullptr, nullptr, 1, stream);
}

void decode_rows(Encoding type, const void* weights, float* y, int cols,
                 const int* device_ids, int n, int stride, cudaStream_t stream) {
    if (n == 0) return;
    if (cols <= 0 || stride <= 0 || stride % cols)
        throw std::invalid_argument("embedding stride must be a multiple of row width");
    const dim3 grid((cols + 255) / 256, n);
    detail::dispatch(type, [=](auto p) {
        read_rows<<<grid, 256, 0, stream>>>(
            static_cast<decltype(p)>(weights), y, cols, detail::blocks(p, cols),
            device_ids, stride);
    });
}

void grouped(Encoding type, const void* weights, const float* x, float* y,
             int cols, int rows, int n, const int* offsets, const int* order,
             const int* slots, int input_divisor, cudaStream_t stream) {
    if (n == 0) return;
    multiply(type, weights, x, y, cols, rows, n, offsets, order, slots, input_divisor, stream);
}
} // namespace ae::cuda
