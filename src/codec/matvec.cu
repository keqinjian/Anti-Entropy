#include "backends/kernel_params.cuh"
#include "matvec.detail.cuh"
#include "draft_rows.cuh"
#include "q6_rows.cuh"
#include "winner.detail.cuh"
#include "batch.cuh"
#include "bunny_ops.hpp"
#include "hc_packed.cuh"
#include "verify_output.cuh"
#include "backends/qwen_ops.cuh"
#include "backends/warp.cuh"
#if defined(AE_BUNNY_HC_LOCAL)
#include "../../tools/bunny_local/hc.cuh"
#endif

namespace ae::cuda {
using namespace detail;
namespace {

template<class T>
__device__ __forceinline__ float dot_lane(const T* w, const float* x, int cols, int lane) {
    float sum = 0;
    if constexpr (width<T> == 256) {
        for (int b = 0; b < cols / 256; ++b) {
            #pragma unroll
            for (int plane = 0; plane < 8; ++plane) {
                const int k = plane * 32 + lane;
                sum = fmaf(plane_value(w[b], plane, lane), x[b * 256 + k], sum);
            }
        }
    } else {
        #pragma unroll 4
        for (int i = lane; i < cols; i += 32)
            sum = fmaf(value(w, i), x[i], sum);
    }
    return sum;
}

constexpr int warps = 4;

__device__ __forceinline__ float warp_sum(float sum) {
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    return sum;
}

template<class T>
__global__ void multiply(const T* weights, const float* x, float* y, int cols,
                         int rows, int pitch, const int* indices, int sx, int sy, std::size_t stride) {
    const int row = blockIdx.x * warps + threadIdx.y;
    if (row >= rows) return;
    const int lane = threadIdx.x, group = blockIdx.y;
    const int expert = indices ? indices[group] : group;
    if (expert<0) {
        if (!lane) y[std::size_t(group)*sy+row]=0;
        return;
    }
    const auto* bank = reinterpret_cast<const char*>(weights) + expert * stride;
    const T* w = reinterpret_cast<const T*>(bank) + std::size_t(row) * pitch;
    const float sum = warp_sum(dot_lane(w, x + std::size_t(group) * sx, cols, lane));
    if (!lane) y[std::size_t(group) * sy + row] = sum;
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

// Only 260 rows, each containing 8,704 bytes. A block gathers one whole
// row, then up to four warps each consume it for one token in FP32 order.
template<bool packed, int depth = 8>
__global__ void hc_low(const Q8* down, const float* normal, float* low, int n,
                       const void* up = nullptr) {
    constexpr int width = 256 * sizeof(Q8) / sizeof(int4);
    __shared__ int4 cache[width];
    const int row = blockIdx.x, lane = threadIdx.x;
    const auto* src = reinterpret_cast<const int4*>(down + row * 256);
    for (int i = lane; i < width; i += warps * 32) cache[i] = src[i];
    __syncthreads();
    const int token = lane / 32;
    if (token >= n) {
        // The fourth warp can fetch Up while the other warps finish 256 FMAs.
        // The first 256 CTAs cover the 8192 x 256 projection exactly once.
        if constexpr (packed) {
            if (token == 3 && row < 256) {
                constexpr int line = 128, bytes = 256 * sizeof(Q8);
                const auto* p = static_cast<const char*>(up) + row * bytes;
                #pragma unroll
                for (int i = (lane & 31) * line; i < bytes; i += 32 * line) {
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(p + i));
                }
            }
        }
        return;
    }
    normal += token * 8192;
    low += token * gridDim.x;
    const auto* w = reinterpret_cast<const Q8*>(cache);
    float sum = 0;
    if constexpr (packed) {
        const auto* vectors = reinterpret_cast<const float4*>(normal);
        #pragma unroll depth
        for (int k = 0; k < 64; ++k) {
            const auto a = vectors[k * 32 + (lane & 31)];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = k * 128 + j * 32 + (lane & 31);
                sum = fmaf(value(w, i), reinterpret_cast<const float*>(&a)[j], sum);
            }
        }
    } else {
        #pragma unroll 32
        for (int b = 0; b < 256; ++b) {
            const int i = b * 32 + (lane & 31);
            sum = fmaf(value(w, i), normal[i], sum);
        }
    }
    sum = warp_sum(sum);
    if (!(lane & 31)) {
        const float z = sum * .25f;
        low[row] = (row < 256 ? z : 2.f) * sigmoid(z);
    }
}

// Each warp owns 1,024 consecutive columns for all N tokens. The first
// N warps fold the eight partial dots in order, then reduce across lanes.
template<int N>
__global__ void hc_low_split8(const Q8* __restrict__ down, const float4* __restrict__ normal,
                              float* __restrict__ low) {
    const int row = blockIdx.x, lane = threadIdx.x, part = threadIdx.y;
    down += row * 256 + part * 32;
    normal += part * 256 + lane;
    float sums[N] = {};
    constexpr int depth = N == 8 ? 2 : 8;
    #pragma unroll depth
    for (int k = 0; k < 8; ++k) {
        float4 a[N];
        #pragma unroll
        for (int t = 0; t < N; ++t) a[t] = normal[t * 2048 + k * 32];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w = value(down, k * 128 + j * 32 + lane);
            #pragma unroll
            for (int t = 0; t < N; ++t)
                sums[t] = fmaf(w, reinterpret_cast<const float*>(&a[t])[j], sums[t]);
        }
    }
    __shared__ float tile[N][8][32];
    #pragma unroll
    for (int t = 0; t < N; ++t) tile[t][part][lane] = sums[t];
    __syncthreads();
    if (part >= N) return;
    float sum = tile[part][0][lane];
    #pragma unroll
    for (int i = 1; i < 8; ++i) sum += tile[part][i][lane];
    const float z = warp_sum(sum) * .25f;
    if (!lane) low[part * gridDim.x + row] = (row < 256 ? z : 2.f) * sigmoid(z);
}

// One CTA owns a Q8 row. Each warp processes two whole tokens so that
// K still advances by 32 in every lane, with four steps per vector load.
__global__ __launch_bounds__(256, 2)
void hc_low_packed8(const Q8* __restrict__ down, const float4* __restrict__ normal,
                    float* __restrict__ low) {
    const int row = blockIdx.x, lane = threadIdx.x, first = 2 * threadIdx.y;
    const auto* weights = down + row * 256;
    normal += first * 2048 + lane;
    float sums[2] = {};
    #pragma unroll 4
    for (int k = 0; k < 64; ++k) {
        const auto a = normal[k * 32], b = normal[k * 32 + 2048];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = value(weights, k * 128 + j * 32 + lane);
            sums[0] = fmaf(v, reinterpret_cast<const float*>(&a)[j], sums[0]);
            sums[1] = fmaf(v, reinterpret_cast<const float*>(&b)[j], sums[1]);
        }
    }
    const float z = transpose_sum(sums, lane) * .25f;
    if (lane < 2) low[(first + lane) * gridDim.x + row] = (row < 256 ? z : 2.f) * sigmoid(z);
}

enum class HcInput { normal, tiled, packed };

// norm4_packed stores each 4 x 32 group in lane-major order.
__device__ __forceinline__ int packed_column(int row) {
    return (row / 128) * 128 + (row % 32) * 4 + (row / 32) % 4;
}

template<int N, bool packed>
__device__ __forceinline__ void mix_gates(float (&gate)[4 * N], const float* normal, float* x, int row, int n) {
    const int lane = threadIdx.x, token = lane % N, channel = (lane / N) % 4;
    const int col = packed ? packed_column(row) : row;
    const float v = normal[(token < n ? token : 0) * 8192 + col + channel * 2048];
    const float z = sigmoid(transpose_sum(gate, lane));
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int src = j * N + token;
        sum += __shfl_sync(0xffffffffu, v, src) * __shfl_sync(0xffffffffu, z, src);
    }
    if (lane < n) x[lane * 2048 + row] = sum * .25f;
}

// A warp shares each up weight across N requests and each activation
// across the four gates. Lane j*N+t gets the gate for request t after
// reduction. Shuffle values in channel order to preserve the FP32 FMAs.
// Three packed tokens use four shuffle slots but only three dot products.
template<int N, HcInput layout = HcInput::normal, int active = N>
__global__ void hc_mix(const Q8* up, const float* normal, const float* low, float* x,
                       int pitch, int n) {
    if constexpr (layout == HcInput::tiled) {
        const int first = blockIdx.y * N;
        normal += first * 8192;
        low += first * pitch;
        x += first * 2048;
        n = min(N, n - first);
    }
    if constexpr (layout == HcInput::packed) n = active;
    constexpr bool short_up = layout == HcInput::packed && (N == 2 || N == 4);
    const int row = blockIdx.x * warps + threadIdx.y, lane = threadIdx.x;
    if constexpr (short_up) {
        const int id = threadIdx.y * 32 + lane;
        // Eight Q8_0 blocks per output share exactly 17 aligned int4s.
        constexpr int vectors = 8 * sizeof(Q8) / sizeof(int4);
        constexpr int tile = warps * vectors;
        __shared__ int4 bank[4 * tile];
        const auto* src = reinterpret_cast<const int4*>(up) + blockIdx.x * tile;
        if (id < tile) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) bank[j * tile + id] = src[j * 2048 * vectors + id];
        }
        up = reinterpret_cast<const Q8*>(bank);
        __syncthreads();
    }
    float gate[4 * N] = {};
    constexpr int depth = active == 4 ? 4 : 8;
    #pragma unroll depth
    for (int b = 0; b < 8; ++b) {
        const int i = b * 32 + lane;
        float v[active];
        #pragma unroll
        for (int t = 0; t < active; ++t) v[t] = low[(t < n ? t : 0) * pitch + i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int at = short_up ? threadIdx.y + j * warps : row + j * 2048;
            const float w = value(up + at * 8, i);
            #pragma unroll
            for (int t = 0; t < active; ++t) gate[j * N + t] = fmaf(w, v[t], gate[j * N + t]);
        }
    }
    mix_gates<N, layout == HcInput::packed>(gate, normal, x, row, n);
}

#include "verify_hc.cuh"

// Keep three rows in 48 KiB. With four inputs load the final row directly.
template<int N>
__global__ void verify_output(const Q8x4* __restrict__ w, const float4* __restrict__ input,
                              float* __restrict__ y) {
    constexpr int cached = N == 4 ? 3 : N;
    __shared__ float4 cache[cached * 1024];
    verify_channels<N, 4096, 16, cached>(w, input, y, 2048, cache);
}

// Each pair of rows is read once, then shared by all verification tokens.
// Preserve the GGUF row pitch and the original 32-lane reduction.
template<int N>
__global__ void shared_pair(const Q8* gate, const Q8* up, const float* x, float* hidden) {
    constexpr int vectors = 2 * 64 * sizeof(Q8) / sizeof(int4);
    __shared__ int4 g[vectors], u[vectors];
    const int lane = threadIdx.x, warp = threadIdx.y;
    const auto* left = reinterpret_cast<const int4*>(gate) + blockIdx.x * vectors;
    const auto* right = reinterpret_cast<const int4*>(up) + blockIdx.x * vectors;
    for (int i = 32 * warp + lane; i < vectors; i += 64 * N) {
        g[i] = left[i];
        u[i] = right[i];
    }
    __syncthreads();
    const int token = warp / 2, side = warp % 2;
    const auto* a = reinterpret_cast<const Q8*>(g) + side * 64;
    const auto* b = reinterpret_cast<const Q8*>(u) + side * 64;
    float l = 0, r = 0;
    #pragma unroll 8
    for (int j = 0; j < 64; ++j) {
        const int i = j * 32 + lane;
        const float v = x[token * 2048 + i];
        l = fmaf(value(a, i), v, l);
        r = fmaf(value(b, i), v, r);
    }
    l = warp_sum(l);
    r = warp_sum(r);
    if (!lane) hidden[token * 512 + 2 * blockIdx.x + side] = l * sigmoid(l) * r;
}

__global__ void shared_swiglu(const Q8* gate, const Q8* up, const float* x, float* hidden) {
    x += blockIdx.y * 2048;
    hidden += blockIdx.y * 512;
    const int row = blockIdx.x * warps + threadIdx.y, lane = threadIdx.x;
    float a = 0, b = 0;
    #pragma unroll 4
    for (int j = 0; j < 64; ++j) {
        const int i = j * 32 + lane;
        const float v = x[i];
        a = fmaf(value(gate + row * 64, i), v, a);
        b = fmaf(value(up + row * 64, i), v, b);
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (!lane) hidden[row] = a * sigmoid(a) * b;
}

template<class T>
__global__ void expand(const T* w, float* y, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols) y[i] = value(w, i);
}

} // namespace

Encoding encoding(std::string_view type) {
    if (type == "IQ3_XXS") return Encoding::IQ3_XXS;
    if (type == "IQ3_S") return Encoding::IQ3_S;
    if (type == "IQ4_XS") return Encoding::IQ4_XS;
    if (type == "IQ4_NL") return Encoding::IQ4_NL;
    if (type == "Q4_K") return Encoding::Q4_K;
    if (type == "Q5_K") return Encoding::Q5_K;
    if (type == "Q6_K") return Encoding::Q6_K;
    if (type == "Q8_0") return Encoding::Q8_0;
    if (type == "F32") return Encoding::F32;
    if (type == "F16") return Encoding::F16;
    if (type == "BF16") return Encoding::BF16;
    throw std::invalid_argument("unsupported GGUF encoding: " + std::string(type));
}

std::size_t row_bytes(Encoding type, int cols) {
    if (type == Encoding::Q6x4) type = Encoding::Q6_K;
    return dispatch(type, [=](auto p) { return sizeof(*p) * blocks(p, cols); });
}

void matvec(Encoding type, const void* weights, const float* x, float* y,
            int cols, int rows, cudaStream_t stream, int count,
            const int* indices, int x_stride, int y_stride, int slot_bytes) {
    const dim3 grid((rows + warps - 1) / warps, count);
    dispatch(type, [=](auto p) {
        const auto w = static_cast<decltype(p)>(weights);
        const int pitch = blocks(p, cols);
        const auto stride = slot_bytes ? std::size_t(slot_bytes) : sizeof(*w) * pitch * rows;
        multiply<<<grid, dim3(32, warps), 0, stream>>>(
            w, x, y, cols, rows, pitch, indices, x_stride, y_stride ? y_stride : rows, stride);
    });
}

namespace {
template<class T>
struct DraftRows {
    const T* w;
    __device__ __forceinline__ float dot(int row, const float* x, int lane) const {
        constexpr int stride = 2048 / width<T>;
        return warp_sum(dot_lane(w + size_t(row) * stride, x, 2048, lane));
    }
};

// Keep common punctuation and short pieces. For every other group of
// widely separated IDs use the preceding target scores to predict which
// row is worth fetching. This mask is only used by the draft head.
template<class Weights>
__global__ void draft_head(Weights w, const float* x, const AE_GRID_CONSTANT DraftGuides guides,
                           float* logits, int stride) {
    constexpr int prefix = DraftGuides::prefix, ways = DraftGuides::ways;
    const int lane = threadIdx.x, row = blockIdx.y * warps + threadIdx.y;
    if (row >= prefix + stride) return;
    const float* scores = guides.previous[blockIdx.x];
    x += blockIdx.x * 2048;
    logits += blockIdx.x * (prefix + ways * stride);
    const int best = row < prefix ? row : draft_row<ways>(row, stride, scores, logits);
    const float sum = w.dot(best, x, lane);
    if (!lane) logits[best] = sum;
}

template<class Weights>
void launch_draft(Weights w, const float* x, DraftGuides guides, float* logits,
                  int rows, int n, cudaStream_t stream) {
    const int stride = (rows - DraftGuides::prefix) / DraftGuides::ways;
    // Run the same vocabulary tile on adjacent lanes while its rows are hot.
    const dim3 grid(n, (DraftGuides::prefix + stride + warps - 1) / warps);
    draft_head<<<grid, dim3(32, warps), 0, stream>>>(w, x, guides, logits, stride);
}
} // namespace

namespace q6_rows {
namespace {
using Panel = Tile<8>;

// Read each vocabulary row once for all positions in a verification window.
// Preserve the native plane order, FP32 accumulators and warp reduction.
template<int M, int N, bool vectorized = false>
__device__ __forceinline__ float dot(const Panel* w, int row, const float* x, int lane, int n) {
    constexpr int active = vectorized && N == 4 ? 3 : N;
    float sum[M * N]{};
    #pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        Block8 blocks[M];
        if constexpr (vectorized) {
            #pragma unroll
            for (int m = 0; m < M; ++m)
                blocks[m].load(w[row / 8], row % 8 + m, b, lane);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = 256 * b + 32 * j + lane;
            float input[active];
            #pragma unroll
            for (int t = 0; t < active; ++t) input[t] = x[(!vectorized && N >= 4 && t >= n ? 0 : t) * 2048 + k];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float v = vectorized ? blocks[m].at(j) : weight(w, row + m, b, j, lane);
                #pragma unroll
                for (int t = 0; t < active; ++t) sum[m * N + t] = fmaf(v, input[t], sum[m * N + t]);
            }
        }
    }
    return transpose_sum(sum, lane);
}

struct Guided {
    const Panel* w;
    __device__ __forceinline__ float dot(int row, const float* x, int lane) const {
        return q6_rows::dot<1, 1>(w, row, x, lane, 1);
    }
};

template<int N, int M, bool vectorized = false>
__global__ void score(const Panel* w, const float* __restrict__ x, float* __restrict__ logits, int rows, int n) {
    // Wider windows share each input read among four vocabulary rows.
    const int row = (blockIdx.x * warps + threadIdx.y) * M, lane = threadIdx.x;
    const int first = blockIdx.y * N, t = lane % N;
    const float v = dot<M, N, vectorized>(w, row, x + 2048 * first, lane, n - first);
    if (lane < M * N && first + t < n)
        logits[(first + t) * rows + row + lane / N] = v;
}
} // namespace

void pack(void* w, int rows, cudaStream_t s) {
    pack_tiles<<<rows / 8, dim3(32, 8), 0, s>>>(static_cast<Panel*>(w));
}

void project(const void* w, const float* x, float* logits, int rows, int n, cudaStream_t s) {
    if (n == 2 || n == 3) {
        auto kernel = n == 2 ? score<2, 2, true> : score<4, 2, true>;
        kernel<<<rows / (warps * 2), dim3(32, warps), 0, s>>>(static_cast<const Panel*>(w), x, logits, rows, n);
        return;
    }
    auto launch = [&](auto window) {
        constexpr int N = decltype(window)::value, M = N <= 2 ? 2 : 4;
        const dim3 grid(rows / (warps * M), (n + N - 1) / N);
        score<N, M><<<grid, dim3(32, warps), 0, s>>>(static_cast<const Panel*>(w), x, logits, rows, n);
    };
    if (n == 1) return launch(std::integral_constant<int, 1>{});
    if (n == 2) return launch(std::integral_constant<int, 2>{});
    if (n <= 4) return launch(std::integral_constant<int, 4>{});
    launch(std::integral_constant<int, 8>{});
}

void draft(const void* w, const float* x, DraftGuides guides, float* logits,
           int rows, int n, cudaStream_t s) {
    launch_draft(Guided{static_cast<const Panel*>(w)}, x, guides, logits, rows, n, s);
}
} // namespace q6_rows

void draft_projection(Encoding type, const void* w, const float* x, DraftGuides guides, float* logits,
                      int rows, int n, cudaStream_t stream) {
    if (type == Encoding::Q6_K)
        launch_draft(DraftRows<Q6>{static_cast<const Q6*>(w)}, x, guides, logits, rows, n, stream);
    else if (type == Encoding::Q8x4)
        launch_draft(DraftRows<Q8x4>{static_cast<const Q8x4*>(w)}, x, guides, logits, rows, n, stream);
    else if (type == Encoding::Q8_0)
        launch_draft(DraftRows<Q8>{static_cast<const Q8*>(w)}, x, guides, logits, rows, n, stream);
    else throw std::invalid_argument("unsupported guided vocabulary encoding");
}

void draft_split_q8(const void* w, const float* x, DraftGuides guides, float* logits,
                    int rows, int n, cudaStream_t stream) {
    launch_draft(bounded::Panel(w, rows), x, guides, logits, rows, n, stream);
}

void mix_q8(const void* down, const void* up, const float* normal, float* low,
            float* x, int rows, cudaStream_t stream, int n) {
    if (n <= 4) {
        hc_low<false><<<rows, 32 * warps, 0, stream>>>(static_cast<const Q8*>(down), normal, low, n);
    } else {
        matmul(Encoding::Q8_0, down, normal, low, 8192, rows, n, stream);
        activate_hc(low, stream, n, nullptr, rows);
    }
    // Each warp has 32 accumulators for four gates across eight tokens.
    if (n > 8) {
        hc_mix<8, HcInput::tiled><<<dim3(2048 / warps, 2), dim3(32, warps), 0, stream>>>(
            static_cast<const Q8*>(up), normal, low, x, rows, n);
        return;
    }
    auto launch = n == 1 ? hc_mix<1> : n == 2 ? hc_mix<2> : n <= 4 ? hc_mix<4> : hc_mix<8>;
    launch<<<2048 / warps, dim3(32, warps), 0, stream>>>(
        static_cast<const Q8*>(up), normal, low, x, rows, n);
}

int hc_local() {
#if defined(AE_BUNNY_HC_LOCAL)
    return AE_BUNNY_HC_LOCAL;
#else
    return 0;
#endif
}

void pack_hc_verify(const void* down, const void* up, void* panel, cudaStream_t stream) {
    hc_verify::pack<<<hc_verify::stripes * 16 / warps, dim3(32, warps), 0, stream>>>(
        static_cast<const Q8*>(down), static_cast<const Q8*>(up), static_cast<hc_verify::Stripe*>(panel));
}

void mix_q8_packed(const void* down, const void* up, const float* normal, float* low,
                   float* x, int rows, cudaStream_t stream, int n, int candidate, const void* panel, float* packed) {
    const bool short_hc = rows == 260 && (n == 2 || n == 3);
    const bool split_k = candidate == hc_candidate::split8 && (short_hc || (n == 8 && rows == 260));
    const bool striped = candidate == hc_candidate::striped;
    const bool shape = (n >= 2 && n <= 4) || (striped && n == 8);
    if (rows == 260 && shape && panel && packed && (striped || candidate == hc_candidate::automatic)) {
        const auto* bank = static_cast<const hc_verify::Stripe*>(panel);
        auto project = striped ? (n == 2 ? hc_verify::parallel_down<2,4> : n == 3 ? hc_verify::parallel_down<3,4> :
                                  n == 4 ? hc_verify::parallel_down<4,4> : hc_verify::parallel_down<8,2>)
                               : (n == 2 ? hc_verify::down<2> : n == 3 ? hc_verify::down<3> : hc_verify::down<4>);
        const int groups = striped ? (n == 8 ? 16 : n * 4) : n + 1;
        project<<<rows, dim3(32, groups), 0, stream>>>(bank, reinterpret_cast<const float4*>(normal), low, packed);
        auto mix = n == 2 ? hc_verify::up<2> : n == 3 ? hc_verify::up<3> : n == 4 ? hc_verify::up<4> : hc_verify::up<8>;
        mix<<<2048 / warps, dim3(32, warps), 0, stream>>>(
            bank + hc_verify::down_rows, normal, reinterpret_cast<const float4*>(packed), x);
        return;
    }
    // The calibrated kernels consume the original Q8 planes. A prepacked
    // verification panel has its own layout and was never a sweep candidate.
    if (short_hc && candidate == hc_candidate::automatic) candidate = bunny::hc(n, stream);
    if (split_k) {
        auto split = n == 2 ? hc_low_split8<2> : n == 3 ? hc_low_split8<3> : hc_low_split8<8>;
        split<<<rows, dim3(32, 8), 0, stream>>>(
            static_cast<const Q8*>(down), reinterpret_cast<const float4*>(normal), low);
    } else if (short_hc && candidate == hc_candidate::transpose) {
        hc_transpose<1, 8><<<rows, dim3(32, 16), 0, stream>>>(
            static_cast<const Q8*>(down), reinterpret_cast<const float4*>(normal), low, n);
#if defined(AE_BUNNY_HC_LOCAL)
    } else if (short_hc && candidate == hc_candidate::local) {
        hc_local(down, normal, low, stream, n);
#endif
    } else if (n == 8) {
        hc_low_packed8<<<rows, dim3(32, 4), 0, stream>>>(
            static_cast<const Q8*>(down), reinterpret_cast<const float4*>(normal), low);
    } else {
        auto project = short_hc && candidate == hc_candidate::unrolled ? hc_low<true, 16> : hc_low<true>;
        project<<<rows, 32 * warps, 0, stream>>>(static_cast<const Q8*>(down), normal, low, n, up);
    }
    auto launch = n == 2 ? hc_mix<2, HcInput::packed> : n == 3 ? hc_mix<4, HcInput::packed, 3>
                : n == 4 ? hc_mix<4, HcInput::packed> : hc_mix<8, HcInput::packed>;
    launch<<<2048 / warps, dim3(32, warps), 0, stream>>>(
        static_cast<const Q8*>(up), normal, low, x, rows, n);
}

bool verify_q8_output(const void* weights, const float* x, float* y, cudaStream_t s, int n) {
    if (reinterpret_cast<std::uintptr_t>(x) % alignof(float4)) return false;
    auto project = n == 2 ? verify_output<2> : n == 3 ? verify_output<3> : verify_output<4>;
    project<<<128, dim3(32, 16), 0, s>>>(
        static_cast<const Q8x4*>(weights), reinterpret_cast<const float4*>(x), y);
    return true;
}

void gate_up_q8(const void* gate, const void* up, const float* x, float* hidden,
                cudaStream_t stream, int n) {
    if (n >= 2 && n <= 4) {
        auto kernel = n == 2 ? shared_pair<2> : n == 3 ? shared_pair<3> : shared_pair<4>;
        kernel<<<256, dim3(32, 2 * n), 0, stream>>>(
            static_cast<const Q8*>(gate), static_cast<const Q8*>(up), x, hidden);
        return;
    }
    shared_swiglu<<<dim3(512 / warps, n), dim3(32, warps), 0, stream>>>(
        static_cast<const Q8*>(gate), static_cast<const Q8*>(up), x, hidden);
}

void decode_row(Encoding type, const void* weights, float* y,
                int cols, int row, cudaStream_t stream) {
    dispatch(type, [=](auto p) {
        const auto w = static_cast<decltype(p)>(weights);
        const auto offset = std::size_t(row) * blocks(p, cols);
        expand<<<(cols + 255) / 256, 256, 0, stream>>>(w + offset, y, cols);
    });
}

} // namespace ae::cuda
