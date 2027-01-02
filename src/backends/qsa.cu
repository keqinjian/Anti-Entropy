#include "backends/kernel_params.cuh"
#include "qsa.cuh"
#include "backends/kv_i8.cuh"
#include "warp.cuh"
#include <type_traits>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ae::cuda {
namespace {

constexpr int dim = 256, queries = 16, kv_heads = 2;
constexpr int stride = kv_heads * dim;

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        x += __shfl_down_sync(0xffffffffu, x, delta);
    return x;
}

__device__ __forceinline__ float2 rotated(int i, float a, float b, int pos, const RotaryGrid& grid) {
    if (i < 32) {
        if (grid.count) pos = grid.position(pos, i);
        float s, c;
        sincosf(pos * powf(1e7f, -float(i) / 32), &s, &c);
        return {a * c - b * s, a * s + b * c};
    }
    return {a, b};
}

// Each warp owns two complete 32-channel groups. Keep offsets in logical
// channels until the storage accessor accounts for the per-row scales.
template<class KV>
__device__ __forceinline__ void store_pair(float* bank, int i, float2 x) {
    if constexpr (kv_i8::packed<KV>) {
        kv_i8::store<KV>(bank, i, x.x);
        kv_i8::store<KV>(bank, i + 32, x.y);
    } else {
        auto* dst = reinterpret_cast<KV*>(bank);
        dst[i] = x.x;
        dst[i + 32] = x.y;
    }
}

template<class KV>
__device__ __forceinline__ float load_channel(const float* bank, int i) {
    if constexpr (kv_i8::packed<KV>) return kv_i8::load<KV>(bank, i);
    else return reinterpret_cast<const KV*>(bank)[i];
}

__device__ __forceinline__ int slot(int logical, const int* pages) {
    return pages ? pages[logical / qsa_page_tokens] * qsa_page_tokens + logical % qsa_page_tokens
                 : logical;
}

struct Step {
    const QsaLane& cache;
    int start, row, count;
    __device__ int position() const { return start + row; }
};

__device__ __forceinline__ Step at(const QsaLane& span) {
    const int start = span.cursor ? *span.cursor : span.position;
    return {span, start, int(blockIdx.y), int(gridDim.y)};
}

__device__ __forceinline__ Step at(const QsaLanes& lanes) {
    const unsigned steps = lanes.steps;
    const unsigned cell = steps == 1 ? blockIdx.y : blockIdx.y / steps;
    const auto& lane = lanes.rows[cell];
    return {lane, lane.cursor ? *lane.cursor : lane.position, int(blockIdx.y - cell * steps), int(steps)};
}

constexpr int idx_width = qsa_pool_width, idx_heads = 4;
constexpr int select_threads = 256, select_warps = select_threads / 32;

__device__ __forceinline__ void index_head(const Step& step, int h);

// One warp covers a pair of 32-wide strips. Only the first pair rotates.
// For plain text all IMRoPE axes use the same position.
template<bool cache_only, class KV, class Rows>
__global__ void prepare(float* q_gate, const float* raw_k, const float* raw_v,
                        const float* qnorm, const float* knorm,
                        const AE_GRID_CONSTANT Rows rows) {
    const Step step = at(rows);
    const int row = blockIdx.y, pos = step.position();
    const auto& cache = step.cache;
    const int head = blockIdx.x + (cache_only ? queries : 0);
    // Appending skips the queries of both the main and the index heads.
    // An index head uses two whole warps, half the width of a main head.
    if (head >= queries + kv_heads) {
        if (threadIdx.x >= idx_width / 2) return;
        index_head(step, cache_only || !cache.index.q ? idx_heads : head - queries - kv_heads);
        return;
    }
    if constexpr (!cache_only) q_gate += row * queries * dim * 2;
    raw_k += row * stride;
    raw_v += row * stride;
    const bool key = head >= queries;
    const int offset = key ? (head - queries) * dim : head * dim * 2;
    const int physical = key ? slot(pos, cache.index.pages) : pos;
    const float* src = (key ? raw_k : q_gate) + offset;
    const float* norm = key ? knorm : qnorm;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int i = warp * 64 + lane;

    float a = src[i], b = src[i + 32];
    __shared__ float ss[4];
    const float part = warp_sum(a * a + b * b);
    if (!lane) ss[warp] = part;
    if (key)
        store_pair<KV>(cache.values, physical * stride + offset + i, {raw_v[offset + i], raw_v[offset + i + 32]});
    __syncthreads();
    const float inv = rsqrtf(((ss[0] + ss[1]) + (ss[2] + ss[3])) / dim + 1e-6f);
    a = a * inv * norm[i];
    b = b * inv * norm[i + 32];
    const auto x = rotated(i, a, b, pos, cache.index.grid);
    if (key) store_pair<KV>(cache.keys, physical * stride + offset + i, x);
    else store_pair<float>(q_gate, offset + i, x);
}

// Pool raw keys first. A group spanning the boundary reads its prefix from
// tail. Later queries in the batch cannot see the group until it completes.
__device__ __forceinline__ void index_head(const Step& step, int h) {
    const auto& idx = step.cache.index;
    const int row = step.row, pos = step.position();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const bool pooling = h == idx_heads;
    const int i = warp * 64 + lane;
    const float* gamma = pooling ? idx.knorm : idx.qnorm;
    float* dst = pooling ? idx.pools + (pos / 4) * idx_width
                         : idx.q + (row * idx_heads + h) * idx_width;
    float a = 0.f, b = 0.f;
    if (pooling) {
        const bool complete = pos % 4 == 3;
        if (complete) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = row - 3 + j;
                const float* k = r < 0 ? idx.tail + j * idx_width : idx.k + r * idx_width;
                a += k[i];
                b += k[i + 32];
            }
        }
        // Only the first group can read the old tail. Its threads replace
        // their own columns after reading them. Leave old slots untouched
        // when no new key lands there, as rollback can still need them.
        const int first_end = min(3 - step.start % 4, step.count - 1);
        if (row == first_end) {
            const int live = (step.start + step.count) % 4;
            for (int j = max(0, live - step.count); j < live; ++j) {
                const auto* src = idx.k + (step.count - live + j) * idx_width;
                idx.tail[j * idx_width + i] = src[i];
                idx.tail[j * idx_width + i + 32] = src[i + 32];
            }
        }
        if (!complete) return;
        a *= .25f;
        b *= .25f;
    } else {
        a = dst[i];
        b = dst[i + 32];
    }
    __shared__ float ss[2];
    const float partial = warp_sum(a * a + b * b);
    if (!lane) ss[warp] = partial;
    __syncthreads();
    const float inv = rsqrtf((ss[0] + ss[1]) / idx_width + 1e-6f);
    a = a * inv * gamma[i];
    b = b * inv * gamma[i + 32];
    store_pair<float>(dst, i, rotated(i, a, b, pooling ? pos - 3 : pos, idx.grid));
}

__global__ void prepare_index(const AE_GRID_CONSTANT QsaLane rows) {
    index_head(at(rows), blockIdx.x);
}

// Each warp reuses one group key across all four query heads.
template<class Rows>
__global__ void score_groups(const AE_GRID_CONSTANT Rows rows) {
    const Step step = at(rows);
    const auto& idx = step.cache.index;
    const int row = step.row, groups = (step.position() + 1) / 4;
    const int tid = threadIdx.x;
    if (groups <= qsa_selected) return;
    const int lane = tid % 32;
    for (int g = blockIdx.x * select_warps + tid / 32; g < groups; g += gridDim.x * select_warps) {
        const float* q = idx.q + row * idx_heads * idx_width;
        const float* k = idx.pools + g * idx_width;
        float sums[idx_heads] = {};
        #pragma unroll
        for (int i = 0; i < idx_width; i += 32) {
            const float key = k[i + lane];
            #pragma unroll
            for (int h = 0; h < idx_heads; ++h)
                sums[h] = fmaf(q[h * idx_width + i + lane], key, sums[h]);
        }
        float score = 0;
        #pragma unroll
        for (int h = 0; h < idx_heads; ++h)
            score += fmaxf(0.f, warp_sum(sums[h])) * 0.08838834764831844f;
        if (!lane) idx.scores[size_t(row) * ((idx.capacity + 3) / 4) + g] = score;
    }
}

// Reuse a stripe of keys across adjacent query blocks before moving on.
// Keeping the pool page hot matters when the index stops fitting in L2.
constexpr int stripe_blocks = 8;

// Score two adjacent queries against four keys. One warp owns all 32
// dot products, including the four heads. The reduction over 128 features
// and the final four ReLUs stay in the same order as the single-row path.
__global__ void score_pairs(const AE_GRID_CONSTANT QsaLane span, int begin, int n) {
    const auto& idx = span.index;
    const int lane = threadIdx.x % 32;
    const int first = begin + (blockIdx.z * stripe_blocks + blockIdx.x) * 2;
    const int base = (blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    if (first >= n) return;
    const int start = span.cursor ? *span.cursor : span.position;
    const int valid = (start + n) / 4;
    if (base >= valid || (start + first + 2) / 4 <= qsa_selected) return;
    float sums[32] = {};
    #pragma unroll
    for (int i = lane; i < idx_width; i += 32) {
        float keys[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            keys[j] = idx.pools[min(base + j, valid - 1) * idx_width + i];
        #pragma unroll
        for (int h = 0; h < 2 * idx_heads; ++h) {
            float q = idx.q[min(first * idx_heads + h, n * idx_heads - 1) * idx_width + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                sums[4 * h + j] = fmaf(q, keys[j], sums[4 * h + j]);
        }
    }
    const float v = fmaxf(0.f, transpose_sum(sums, lane));
    const int head0 = lane / 16 * 16 + lane % 4;
    float score = 0;
    #pragma unroll
    for (int h = 0; h < idx_heads; ++h)
        score += __shfl_sync(0xffffffffu, v, head0 + h * 4) * 0.08838834764831844f;
    const int row = first + lane / 16, g = base + lane % 4;
    const int groups = (start + row + 1) / 4;
    if (lane % 16 < 4 && row < n && groups > qsa_selected && g < groups)
        idx.scores[size_t(row - begin) * ((idx.capacity + 3) / 4) + g] = score;
}

// A lane pair scores two keys 16 pools apart. It folds even and odd
// features separately before the final shuffle, in decode's FP32 order.
constexpr int pool_rows = 12, pool_cols = 32, pool_pitch = pool_cols + 2;
constexpr int stripe_rows = 16, stripe_cols = 128;

struct PoolDots {
    float4 a, b;
};

__device__ __forceinline__ float4 add_heads(float4 a, float4 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}

__device__ __forceinline__ float4 add_key(float4 q, float k, float4 acc) {
    return {fmaf(q.x, k, acc.x), fmaf(q.y, k, acc.y), fmaf(q.z, k, acc.z), fmaf(q.w, k, acc.w)};
}

// The same tree serves transposed shared keys and register-resident
// pairs. Static feature offsets keep the latter directly addressable.
template<int pitch, int delta = 2, int offset = 0>
__device__ __forceinline__ PoolDots pool_dots(const float4* query, const float2* keys) {
    if constexpr (delta == 32) {
        PoolDots dot{};
        #pragma unroll
        for (int j = offset; j < idx_width; j += 32) {
            const float4 q = query[j];
            const float2 k = keys[(j / 2) * pitch];
            dot.a = add_key(q, k.x, dot.a);
            dot.b = add_key(q, k.y, dot.b);
        }
        return dot;
    } else {
        const auto lo = pool_dots<pitch, 2 * delta, offset>(query, keys);
        const auto hi = pool_dots<pitch, 2 * delta, offset + delta>(query, keys);
        return {add_heads(lo.a, hi.a), add_heads(lo.b, hi.b)};
    }
}

__device__ __forceinline__ float pool_score(PoolDots dot, int lane) {
    const auto keep = lane % 2 ? dot.b : dot.a;
    const auto send = lane % 2 ? dot.a : dot.b;
    const float4 v = add_heads(keep, {__shfl_xor_sync(0xffffffffu, send.x, 1),
                                     __shfl_xor_sync(0xffffffffu, send.y, 1),
                                     __shfl_xor_sync(0xffffffffu, send.z, 1),
                                     __shfl_xor_sync(0xffffffffu, send.w, 1)});
    // Explicit FMAs keep the first product rounded in head order even
    // when the compiler could otherwise contract either of two products.
    constexpr float scale = 0.08838834764831844f;
    float score = fmaf(fmaxf(0.f, v.x), scale, 0.f);
    score = fmaf(fmaxf(0.f, v.y), scale, score);
    score = fmaf(fmaxf(0.f, v.z), scale, score);
    score = fmaf(fmaxf(0.f, v.w), scale, score);
    return score;
}

template<int threads, int height>
__device__ __forceinline__ void stage_queries(float4 (&query)[height][idx_width],
                                              const QsaIndex& idx, int first, int n) {
    #pragma unroll
    for (int i = threadIdx.x; i < height * idx_width; i += threads) {
        const int r = i / idx_width, f = i % idx_width;
        const auto* q = idx.q + min(first + r, n - 1) * idx_heads * idx_width + f;
        query[r][f] = {q[0], q[idx_width], q[2 * idx_width], q[3 * idx_width]};
    }
}

// A small tile keeps more blocks in flight for short prefixes and batches.
// Each warp scores one row, sharing the same 32 keys with the other warps.
__global__ __launch_bounds__(pool_rows * 32)
void score_tile(const AE_GRID_CONSTANT QsaLane span, int begin, int n) {
    const auto& idx = span.index;
    const int start = span.cursor ? *span.cursor : span.position;
    const int first = begin + (blockIdx.z * stripe_blocks + blockIdx.x) * pool_rows;
    const int base = blockIdx.y * pool_cols;
    const int valid = (start + min(first + pool_rows, n)) / 4;
    if (first >= n || base >= valid || valid <= qsa_selected) return;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    __shared__ float4 query[pool_rows][idx_width];
    __shared__ float2 keys[idx_width / 2 * pool_pitch]; // padding for transposed stores
    stage_queries<pool_rows * 32>(query, idx, first, n);
    #pragma unroll
    for (int i = t; i < 16 * idx_width; i += 32 * pool_rows) {
        const int k = i / idx_width, f = i % idx_width;
        const auto* pool = idx.pools + f;
        keys[f / 2 * pool_pitch + 2 * k + f % 2] = {pool[min(base + k, valid - 1) * idx_width],
                                                     pool[min(base + k + 16, valid - 1) * idx_width]};
    }
    __syncthreads();

    const int row = first + warp, groups = (start + row + 1) / 4;
    if (row >= n || groups <= qsa_selected) return;
    const auto dot = pool_dots<pool_pitch>(query[warp] + lane % 2, keys + lane);
    const float score = pool_score(dot, lane);
    const int g = base + lane / 2 + (lane % 2) * 16;
    if (g < groups) idx.scores[size_t(row - begin) * ((idx.capacity + 3) / 4) + g] = score;
}

// For large prefills, four warps share 16 queries. Each warp keeps its
// own 32 keys in registers across all rows, avoiding the key transpose.
__device__ __forceinline__ void score_stripe_block(const QsaLane& span, int begin, int n) {
    const auto& idx = span.index;
    const int start = span.cursor ? *span.cursor : span.position;
    const int first = begin + (blockIdx.z * stripe_blocks + blockIdx.x) * stripe_rows;
    const int end = min(first + stripe_rows, n);
    const int valid = (start + end) / 4;
    if (first >= n || valid <= qsa_selected) return;
    __shared__ float4 query[stripe_rows][idx_width];
    stage_queries<stripe_cols>(query, idx, first, n);
    __syncthreads();

    const int lane = threadIdx.x % 32;
    const int base = blockIdx.y * stripe_cols + threadIdx.x / 32 * 32;
    if (base >= valid) return;
    const int g = base + lane / 2;
    const auto a = idx.pools + min(g, valid - 1) * idx_width + lane % 2;
    const auto b = idx.pools + min(g + 16, valid - 1) * idx_width + lane % 2;
    float2 keys[idx_width / 2];
    #pragma unroll
    for (int j = 0; j < idx_width; j += 2) keys[j / 2] = {a[j], b[j]};

    #pragma unroll 1
    for (int r = 0; r < end - first; ++r) {
        const int row = first + r, groups = (start + row + 1) / 4;
        if (groups <= qsa_selected || base >= groups) continue;
        const auto dot = pool_dots<1>(query[r] + lane % 2, keys);
        const float score = pool_score(dot, lane);
        const int col = g + (lane % 2) * 16;
        if (col < groups) idx.scores[size_t(row - begin) * ((idx.capacity + 3) / 4) + col] = score;
    }
}

__global__ __launch_bounds__(stripe_cols, 2)
void score_stripe(const AE_GRID_CONSTANT QsaLane span, int begin, int n) {
    score_stripe_block(span, begin, n);
}

__device__ __forceinline__ int prefix_sum(int count, int* shared) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int sum = count;
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        const int add = __shfl_up_sync(0xffffffffu, sum, step);
        if (lane >= step) sum += add;
    }
    if (lane == 31) shared[warp] = sum;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < select_warps; ++i)
        if (warp > i) sum += shared[i];
    __syncthreads();
    return sum - count;
}

// A coarse histogram supplies a lower bound on the winning score. The
// final radix selection always sees original FP32 scores, including every
// tie at the lower bound. Concentrated bins fall back to the full scan.
constexpr int shortlist_limit = 4 * qsa_selected;
constexpr int shortlist_rows = 4 * qsa_split_rows;
constexpr int shortlist_min = 8192;
constexpr int range_size = 4 * select_threads, max_ranges = 64;
enum class Filter { none, local, parallel, interval };

struct Candidates {
    int count;
    int group[shortlist_limit];
    float scores[shortlist_limit];
};

// Small batches have too few rows to fill the device. Split each row
// across blocks and borrow the split-merge scratch until attention starts.
struct RangeScratch {
    unsigned short cumulative[max_ranges][select_threads];
    Candidates list;
};
static_assert(sizeof(RangeScratch) * shortlist_rows <=
              sizeof(float) * qsa_partial_floats * qsa_split_rows);

// Eight bins per binary exponent from 2^-16 to 2^16. The extreme bins
// also include all values outside that range.
constexpr unsigned first_interval = (127 - 16) * 8;

__device__ unsigned score_floor(int bin) {
    return bin == 255 ? 0u : (first_interval + 255 - bin) << 20;
}

template<int threads>
__device__ int histogram(const float* scores, int groups, int* bins) {
    const int tid = threadIdx.x;
    if (tid < 256) bins[tid] = 0;
    __syncthreads();
    #pragma unroll 4
    for (int g = tid; g < groups; g += threads) {
        const unsigned x = __float_as_uint(scores[g]) >> 20;
        const int bin = 255 - min(255u, max(first_interval, x) - first_interval);
        atomicAdd(bins + bin, 1);
    }
    __syncthreads();
    return tid < 256 ? bins[tid] : 0;
}

// Every lane counts the same ballot. Scan only the warp totals, then
// broadcast the offset of this warp and the number of selected elements.
template<int threads>
__device__ int warp_offsets(int count, int* warps, int& total) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (!lane) warps[warp] = count;
    __syncthreads();
    int prefix = lane < threads / 32 ? warps[lane] : 0;
    #pragma unroll
    for (int d = 1; d < threads / 32; d *= 2) {
        const int x = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += x;
    }
    const int offset = __shfl_sync(0xffffffffu, prefix, warp) - count;
    total = __shfl_sync(0xffffffffu, prefix, threads / 32 - 1);
    __syncthreads();
    return offset;
}

// Compact in logical order. Each warp keeps four 32-bit masks.
template<int threads>
__device__ int pack_chunk(const float* scores, int groups, int begin, int base,
                          unsigned floor, Candidates& list, int* warps) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first = begin + warp * 128 + lane;
    const unsigned bit = 1u << lane;
    unsigned masks[4];
    float values[4];
    int count = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int g = first + 32 * j;
        values[j] = g < groups ? scores[g] : 0.f;
        masks[j] = __ballot_sync(0xffffffffu, g < groups && __float_as_uint(values[j]) >= floor);
        count += __popc(masks[j]);
    }
    int total;
    int offset = base + warp_offsets<threads>(count, warps, total);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (masks[j] & bit) {
            const int i = offset + __popc(masks[j] & (bit - 1));
            list.group[i] = first + j * 32;
            list.scores[i] = values[j];
        }
        offset += __popc(masks[j]);
    }
    return base + total;
}

template<class Rows>
__global__ void rank_ranges(const AE_GRID_CONSTANT Rows rows) {
    const Step step = at(rows);
    const auto& idx = step.cache.index;
    const int groups = (step.position() + 1) / 4;
    const int range = blockIdx.x, begin = range * range_size;
    if (groups < shortlist_min || begin >= groups) return;
    auto& scratch = reinterpret_cast<RangeScratch*>(idx.partials)[step.row];
    const auto scores = idx.scores + size_t(step.row) * ((idx.capacity + 3) / 4);
    __shared__ int bins[256], warps[select_warps];
    const int count = histogram<select_threads>(scores + begin, min(groups - begin, range_size), bins);
    scratch.cumulative[range][threadIdx.x] = prefix_sum(count, warps) + count;
}

template<class Rows>
__global__ void pack_ranges(const AE_GRID_CONSTANT Rows rows) {
    const Step step = at(rows);
    const auto& idx = step.cache.index;
    const int groups = (step.position() + 1) / 4;
    const int range = blockIdx.x, tid = threadIdx.x;
    if (groups < shortlist_min || range * range_size >= groups) return;
    auto& scratch = reinterpret_cast<RangeScratch*>(idx.partials)[step.row];
    const auto scores = idx.scores + size_t(step.row) * ((idx.capacity + 3) / 4);

    // Every block resolves the same first interval covering all winners.
    // Its cumulative count in earlier ranges is this block's output offset.
    const int ranges = (groups + range_size - 1) / range_size;
    __shared__ int totals[select_threads], cutoff, size, prior[2], warps[select_warps];
    int count = 0;
    #pragma unroll 8
    for (int i = 0; i < ranges; ++i) count += scratch.cumulative[i][tid];
    totals[tid] = count;
    __syncthreads();
    if (count >= qsa_selected && (!tid || totals[tid - 1] < qsa_selected)) {
        cutoff = tid;
        size = count;
        if (!range) scratch.list.count = count;
    }
    __syncthreads();
    if (size > shortlist_limit) return;
    if (tid < max_ranges) {
        int sum = tid < range ? scratch.cumulative[tid][cutoff] : 0;
        #pragma unroll
        for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (tid % 32 == 0) prior[tid / 32] = sum;
    }
    __syncthreads();
    pack_chunk<select_threads>(scores, groups, range * range_size, prior[0] + prior[1],
                               score_floor(cutoff), scratch.list, warps);
}

// For nonnegative FP32 scores the bit pattern is ordered. Four radix passes
// find the exact cut score. A stable scan resolves ties by earlier group ID
// and emits groups in chronological order, preserving the attention sum order.
template<int threads, Filter filter = Filter::none, class Rows>
__global__ __launch_bounds__(threads) void select_groups(const AE_GRID_CONSTANT Rows rows, int begin) {
    const Step step = at(rows);
    const auto& idx = step.cache.index;
    const int row = step.row, tid = threadIdx.x;
    int groups = (step.position() + begin + 1) / 4;
    if (groups <= qsa_selected) return;
    const float* scores = idx.scores + size_t(row) * ((idx.capacity + 3) / 4);
    const int* mapping = nullptr;
    int* ids = idx.selected + (begin + row) * qsa_selected;
    __shared__ int bins[256], warps[threads / 32], rank;
    __shared__ unsigned cut;
    if constexpr (filter == Filter::parallel || filter == Filter::interval) {
        const auto& list = filter == Filter::parallel
            ? reinterpret_cast<const RangeScratch*>(idx.partials)[row].list
            : reinterpret_cast<const Candidates*>(idx.partials)[row];
        // Only the parallel decode filter skips short rows.
        if ((filter == Filter::interval || groups >= shortlist_min) && list.count <= shortlist_limit) {
            groups = list.count;
            scores = list.scores;
            mapping = list.group;
        }
    } else if constexpr (filter == Filter::local) {
        // A large prefill supplies enough parallel rows to keep both
        // the histogram and shortlist on chip.
        __shared__ Candidates list;
        const int count = histogram<threads>(scores, groups, bins);
        const int before = prefix_sum(count, warps);
        if (before < qsa_selected && before + count >= qsa_selected) {
            list.count = before + count;
            cut = score_floor(tid);
        }
        __syncthreads();
        if (list.count <= shortlist_limit) {
            int base = 0;
            for (int i = 0; i < groups; i += threads * 4)
                base = pack_chunk<threads>(scores, groups, i, base, cut, list, warps);
            __syncthreads();
            groups = list.count;
            scores = list.scores;
            mapping = list.group;
        }
    }
    if (!tid) {
        cut = 0;
        rank = qsa_selected - 1;
    }
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) bins[tid] = 0;
        __syncthreads();
        const unsigned prefix = cut;
        for (int i = tid; i < groups; i += threads) {
            const unsigned bits = __float_as_uint(scores[i]);
            if ((bits & mask) != prefix) continue;
            int bin = 255 - ((bits >> shift) & 255);
#if __CUDA_ARCH__ >= 700
            // Similar exponents otherwise serialize on the same bin.
            unsigned peers = __match_any_sync(__activemask(), bin);
            if (tid % 32 == __ffs(peers) - 1) atomicAdd(bins + bin, __popc(peers));
#else
            atomicAdd(bins + bin, 1);
#endif
        }
        __syncthreads();
        const int count = tid < 256 ? bins[tid] : 0, target = rank;
        const int before = prefix_sum(count, warps);
        if (before <= target && target < before + count) {
            cut = prefix | ((255u - tid) << shift);
            rank = target - before;
        }
        mask |= 255u << shift;
    }
    __syncthreads();
    // Each warp counts four consecutive 32-entry runs. Pack two counters
    // into one integer: even a full block contains just 4096 entries.
    int ties = rank + 1, base = 0;
    const int lane = tid % 32, warp = tid / 32;
    constexpr int runs = 4;
    const unsigned bit = 1u << lane;
    for (int offset = 0; offset < groups && base < qsa_selected; offset += threads * runs) {
        const int first = offset + warp * 32 * runs + lane;
        unsigned gt[runs], eq[runs];
        int count = 0;
        #pragma unroll
        for (int j = 0; j < runs; ++j) {
            int g = first + j * 32;
            unsigned score = g < groups ? __float_as_uint(scores[g]) : 0;
            gt[j] = __ballot_sync(0xffffffffu, score > cut);
            eq[j] = __ballot_sync(0xffffffffu, g < groups && score == cut);
            count += __popc(gt[j]) + (__popc(eq[j]) << 16);
        }
        int total;
        int prior = warp_offsets<threads>(count, warps, total);
        #pragma unroll
        for (int j = 0; j < runs; ++j) {
            int high = (prior & 65535) + __popc(gt[j] & (bit - 1));
            int equal = (prior >> 16) + __popc(eq[j] & (bit - 1));
            if ((gt[j] & bit) || ((eq[j] & bit) && equal < ties))
                ids[base + high + min(equal, ties)] = mapping ? mapping[first + j * 32] : first + j * 32;
            prior += __popc(gt[j]) + (__popc(eq[j]) << 16);
        }
        const int take = min(total >> 16, ties);
        base += (total & 65535) + take;
        ties -= take;
    }
}

// A selected block is four consecutive cells in one page. Only their base
// address needs to be shared across the K and V reads for this head.
template<bool indexed, class KV, class Rows>
__global__ void attend(const float* q_gate, float* out, const AE_GRID_CONSTANT Rows rows) {
    const Step step = at(rows);
    const auto& cache = step.cache;
    const int row = blockIdx.y, context = step.position() + 1;
    const int groups = context / 4;
    const int length = indexed ? min(groups, qsa_selected) * 4 + context % 4 : context;
    __shared__ int slots[indexed ? qsa_selected + 1 : 1];
    if constexpr (indexed) {
        for (int b = threadIdx.x; b < (length + 3) / 4; b += dim) {
            const int logical = groups <= qsa_selected ? b :
                                b == qsa_selected ? groups : cache.index.selected[step.row * qsa_selected + b];
            slots[b] = slot(logical * 4, cache.index.pages);
        }
        __syncthreads();
    }
    q_gate += row * queries * dim * 2;
    out += row * queries * dim;
    constexpr int warps = dim / 32;
    __shared__ float scores[qsa_dense_limit + 3], peaks[warps], sums[warps];
    const int head = blockIdx.x, d = threadIdx.x;
    const int lane = d % 32, warp = d / 32;
    const auto q = q_gate + head * 2 * dim;
    const int kv = (head / (queries / kv_heads)) * dim;

    float query[dim / 32];
    #pragma unroll
    for (int j = 0; j < dim / 32; ++j) query[j] = q[lane + 32 * j];

    float peak = -CUDART_INF_F;
    for (int t = warp; t < length; t += warps) {
        const int token = indexed ? slots[t / 4] + (t & 3) : t;
        const int key = token * stride + kv + lane;
        float dot = 0;
        #pragma unroll
        for (int j = 0; j < dim / 32; ++j)
            dot = fmaf(query[j], load_channel<KV>(cache.keys, key + 32 * j), dot);
        const float score = warp_sum(dot) * (1.f / 16);
        if (!lane) {
            scores[t] = score;
            peak = fmaxf(peak, score);
        }
    }
    if (!lane) peaks[warp] = peak;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < warps; ++i) peak = fmaxf(peak, peaks[i]);

    float denom = 0;
    for (int t = d; t < length; t += dim) {
        const float a = expf(scores[t] - peak);
        scores[t] = a;
        denom += a;
    }
    const float partial = warp_sum(denom);
    if (!lane) sums[warp] = partial;
    __syncthreads();
    denom = 0;
    #pragma unroll
    for (int i = 0; i < warps; ++i) denom += sums[i];

    float acc = 0;
    #pragma unroll 16
    for (int t = 0; t < length; ++t) {
        const int token = indexed ? slots[t / 4] + (t & 3) : t;
        acc = fmaf(scores[t], load_channel<KV>(cache.values, token * stride + kv + d), acc);
    }
    out[head * dim + d] = (acc / denom) / (1.f + expf(-q[dim + d]));
}

// Partition a head into 16 independently normalized intervals. The final
// interval also carries up to three trailing tokens. At small batch sizes
// intervals occupy different SMs. At larger sizes a CTA folds its intervals
// locally, using the same arithmetic without staging the partial outputs.
constexpr int partitions = 16, segment = qsa_dense_limit / partitions;
constexpr int chunk = segment + 4;
struct Partial {
    float v[dim];
    float peak, denominator;
};
static_assert(sizeof(Partial) * queries * partitions == sizeof(float) * qsa_partial_floats);

// The value and denominator use the same two partition weights. The
// four-channel tile computes them once per head to free registers for Q.
__device__ __forceinline__ float2 rescale(float& peak, float& sum, float maximum, float weight) {
    const float m = fmaxf(peak, maximum);
    const float a = expf(peak - m), b = expf(maximum - m);
    sum = fmaf(sum, a, weight * b);
    peak = m;
    return {a, b};
}

struct Accumulator {
    float value, peak, sum;
    __device__ __forceinline__ void add(int part, float x, float maximum, float weight) {
        if (part == 0) {
            value = x;
            peak = maximum;
            sum = weight;
        } else {
            const auto scale = rescale(peak, sum, maximum, weight);
            value = fmaf(value, scale.x, x * scale.y);
        }
    }
    __device__ __forceinline__ float finish(float gate) const {
        return (value / sum) / (1.f + expf(-gate));
    }
};

__device__ __forceinline__ int kept(int context) {
    return min(context / 4, qsa_selected) * 4 + context % 4;
}

__device__ __forceinline__ int partition_count(int length) {
    return min(partitions, (length + segment - 1) / segment);
}

// QSA pages are multiples of four. All four keys in a selected group have
// consecutive addresses, even when groups belong to unrelated physical pages.
template<int heads>
struct AttentionTile {
    int slots[chunk / 4];
    float weights[heads][chunk], peaks[heads], sums[heads];

    __device__ void map(const Step& step, int part, int count) {
        const int i = threadIdx.x;
        if (i * 4 < count) {
            const int b = part * (segment / 4) + i, groups = (step.position() + 1) / 4;
            const auto& index = step.cache.index;
            const int g = groups <= qsa_selected ? b : b == qsa_selected ? groups :
                          index.selected[step.row * qsa_selected + b];
            slots[i] = slot(g * 4, index.pages);
        }
        __syncthreads();
    }

    __device__ int token(int t) const { return slots[t / 4] + t % 4; }

    // One warp per softmax row, always folding lanes in the decode order.
    template<int warps>
    __device__ void normalize(int count, int part, float2* scale) {
        __syncthreads();
        const int lane = threadIdx.x % 32;
        #pragma unroll
        for (int h = threadIdx.x / 32; h < heads; h += warps) {
            float high = -CUDART_INF_F;
            #pragma unroll
            for (int t = lane; t < chunk; t += 32)
                if (t < count) high = fmaxf(high, weights[h][t]);
            #pragma unroll
            for (int delta = 16; delta; delta /= 2)
                high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, delta));
            float sum = 0.f;
            #pragma unroll
            for (int t = lane; t < chunk; t += 32) if (t < count) {
                const float x = expf(weights[h][t] - high);
                weights[h][t] = x;
                sum += x;
            }
            sum = warp_sum(sum);
            if (!lane) {
                if (part) scale[h] = rescale(peaks[h], sums[h], high, sum);
                else {
                    peaks[h] = high;
                    sums[h] = sum;
                }
            }
        }
        __syncthreads();
    }
};

__device__ __forceinline__ int tile_count(int length, int part) {
    const int left = length - part * segment;
    return part == partitions - 1 ? left : min(segment, left);
}

// Keep the aligned value loads. Only the channels consumed by this thread
// are widened, once for all of the query heads sharing the value.
template<class KV, int cols>
__device__ __forceinline__ void load_values(const float* bank, int offset, float (&v)[cols]) {
    if constexpr (kv_i8::packed<KV>) kv_i8::load<KV>(bank, offset, v);
    else if constexpr (cols == 1) v[0] = load_channel<KV>(bank, offset);
    else if constexpr (std::is_same_v<KV, __half>) {
        struct alignas(cols * sizeof(__half)) Packed { __half2 pairs[cols / 2]; };
        const auto* src = reinterpret_cast<const __half*>(bank) + offset;
        const auto packed = *reinterpret_cast<const Packed*>(src);
        #pragma unroll
        for (int i = 0; i < cols / 2; ++i) {
            const auto pair = __half22float2(packed.pairs[i]);
            v[2 * i] = pair.x;
            v[2 * i + 1] = pair.y;
        }
    } else if constexpr (cols == 2) {
        const auto pair = *reinterpret_cast<const float2*>(bank + offset);
        v[0] = pair.x;
        v[1] = pair.y;
    } else {
        const auto quad = *reinterpret_cast<const float4*>(bank + offset);
        v[0] = quad.x;
        v[1] = quad.y;
        v[2] = quad.z;
        v[3] = quad.w;
    }
}

// All four tokens belong to the same page and the same storage format.
// Resolve the protected prefix once per group, outside the channel loop.
template<class KV> constexpr bool grouped_prefix = std::is_same_v<KV, kv_i8::Prefix>;

template<class KV>
struct KvGroup {
    const float* bank;
    int offset;

    template<int N, class Query>
    __device__ __forceinline__ void score(int count, int d, float (&dot)[N], Query query) const {
        #pragma unroll
        for (int j = 0; j < dim / 32; ++j) {
            float x[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t)
                x[t] = load_channel<KV>(bank, offset + min(t, count - 1) * stride + d + j * 32);
            #pragma unroll
            for (int h = 0; h < N / 4; ++h) {
                const float a = query(h, j);
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    dot[h * 4 + t] = fmaf(a, x[t], dot[h * 4 + t]);
            }
        }
    }

    __device__ __forceinline__ void values(int d, float (&vec)[4][4]) const {
        #pragma unroll
        for (int t = 0; t < 4; ++t) load_values<KV>(bank, offset + t * stride + d, vec[t]);
    }
};

template<class KV, bool grouped = grouped_prefix<KV>, class Read>
__device__ __forceinline__ void read_group(const float* bank, int offset, Read read) {
    if constexpr (grouped) {
        static_assert(kv_prefix % 4 == 0 && qsa_page_tokens % 4 == 0);
        constexpr int end = kv_prefix * stride;
        if (offset < end) read(KvGroup<float>{bank, offset});
        else read(KvGroup<kv_i8::Row>{bank + end, offset - end});
    } else {
        read(KvGroup<KV>{bank, offset});
    }
}

// A warp scores four adjacent keys against all query heads in the tile.
// Decode splits the 16 intervals across CTAs. Prefill folds them locally.
// Keep the queries in registers for four heads or two warps. Wider
// blocks stage eight query heads in shared memory to sustain occupancy.
template<int heads, int cols, bool split, class KV, class Rows>
__global__ __launch_bounds__(dim / cols, cols == 1 ? 2 + split : cols == 2 ? 4 : 5)
void attend_tiles(const float* q_gate, float* out, const AE_GRID_CONSTANT Rows rows) {
    constexpr int threads = dim / cols, warps = threads / 32;
    static_assert((heads == 4 || heads == 8) && (cols == 1 || cols == 2 || cols == 4));
    constexpr bool by_head = !split && cols > 1;
    constexpr bool register_q = heads == 4 || cols == 4;
    Step step = at(rows);
    if constexpr (by_head) {
        step.row = blockIdx.x;
        step.count = gridDim.x;
    }
    const int length = kept(step.position() + 1), last = partition_count(length);
    const int part = split ? int(blockIdx.z) : 0;
    if (part >= last) return;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int head = (by_head ? blockIdx.y : blockIdx.x) * heads;
    const int kv = head / (queries / kv_heads) * dim;
    const int first = (by_head ? blockIdx.x : blockIdx.y) * queries + head;
    const auto q = q_gate + first * 2 * dim;
    __shared__ AttentionTile<heads> tile;
    __shared__ float shared_q[register_q ? 1 : heads][dim];
    float query[heads][dim / 32];
    if constexpr (register_q) {
        #pragma unroll
        for (int h = 0; h < heads; ++h)
            #pragma unroll
            for (int j = 0; j < dim / 32; ++j)
                query[h][j] = q[h * 2 * dim + lane + j * 32];
    } else {
        #pragma unroll
        for (int i = tid; i < heads * dim; i += threads)
            shared_q[i / dim][i % dim] = q[(i / dim) * 2 * dim + i % dim];
    }

    __shared__ float2 scale[cols == 4 ? heads : 1];
    [[maybe_unused]] Accumulator result[heads][cols];
    for (int p = part; p < (split ? part + 1 : last); ++p) {
        const int count = tile_count(length, p);
        if (p != part) __syncthreads();
        tile.map(step, p, count);
        // The shared-query decode and one-column prefill tiles already
        // fit their register budget with the scalar prefix reader.
        constexpr bool grouped = grouped_prefix<KV> && (register_q || (!split && cols == 2));
        constexpr int key_unroll = split && !grouped ? 2 : 1;
        #pragma unroll key_unroll
        for (int t = warp * 4; t < count; t += warps * 4) {
            float dot[heads * 4] = {};
            read_group<KV, grouped>(step.cache.keys, tile.token(t) * stride, [&](auto group) {
                group.score(count - t, kv + lane, dot, [&](int h, int j) {
                    return register_q ? query[h][j] : shared_q[h][lane + j * 32];
                });
            });
            const float score = transpose_sum(dot, lane) * (1.f / 16);
            if (lane < heads * 4) tile.weights[lane / 4][t + lane % 4] = score;
        }
        tile.template normalize<warps>(count, cols == 4 ? p : 0, scale);

        // With enough rows in flight, adjacent value channels can share
        // the same stream of attention weights.
        float value[heads][cols] = {};
        constexpr int value_unroll = register_q ? 8 : 4;
        #pragma unroll value_unroll
        for (int t = 0; t < count; ++t) {
            float v[cols];
            load_values<KV>(step.cache.values, tile.token(t) * stride + kv + tid * cols, v);
            #pragma unroll
            for (int h = 0; h < heads; ++h)
                #pragma unroll
                for (int c = 0; c < cols; ++c)
                    value[h][c] = fmaf(tile.weights[h][t], v[c], value[h][c]);
        }
        #pragma unroll
        for (int h = 0; h < heads; ++h) {
            if constexpr (split) {
                auto work = reinterpret_cast<Partial*>(step.cache.index.partials);
                auto& dst = work[(step.row * queries + head + h) * partitions + p];
                #pragma unroll
                for (int c = 0; c < cols; ++c) dst.v[tid * cols + c] = value[h][c];
                if (!tid) {
                    dst.peak = tile.peaks[h];
                    dst.denominator = tile.sums[h];
                }
            } else if constexpr (cols == 4) {
                #pragma unroll
                for (int c = 0; c < cols; ++c) {
                    float& x = result[h][c].value;
                    x = p ? fmaf(x, scale[h].x, value[h][c] * scale[h].y) : value[h][c];
                }
            } else {
                #pragma unroll
                for (int c = 0; c < cols; ++c)
                    result[h][c].add(p, value[h][c], tile.peaks[h], tile.sums[h]);
            }
        }
    }
    if constexpr (!split) {
        #pragma unroll
        for (int h = 0; h < heads; ++h)
            #pragma unroll
            for (int c = 0; c < cols; ++c) {
                const int d = tid * cols + c;
                if constexpr (cols == 4) result[h][c].sum = tile.sums[h];
                out[(first + h) * dim + d] = result[h][c].finish(q[h * 2 * dim + dim + d]);
            }
    }
}

// The 513th complete group is the first to require a selected list.
constexpr int first_sparse_position = 4 * (qsa_selected + 1) - 1;
constexpr int min_window_rows = 512;

// A full index gives every row 16 complete partitions and at most three
// extra tokens. Stage all selected addresses once and keep the tail out of
// the unrolled K/V loops. Neighboring rows walk their own chronological
// lists together so common groups can be served from the same L1 cache.
constexpr int sparse_rows = 6;
template<class KV>
__global__ __launch_bounds__(sparse_rows * dim / 4, 1)
void attend_sparse(const float* q_gate, float* out, const AE_GRID_CONSTANT QsaLane rows, int begin, int n) {
    constexpr int heads = queries / kv_heads, threads = dim / 4, warps = threads / 32;
    static_assert(heads * 4 == 32);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row = begin + blockIdx.x * sparse_rows + threadIdx.y, kv = blockIdx.y * dim;
    if (row >= n) return;
    const int first = row * queries + blockIdx.y * heads;
    const float* q = q_gate + first * 2 * dim;
    const int context = rows.position + row + 1, extra = context % 4;
    __shared__ int addresses[sparse_rows][qsa_selected + 1];
    __shared__ AttentionTile<heads> tiles[sparse_rows];
    __shared__ float2 scales[sparse_rows][heads];
    auto& offsets = addresses[threadIdx.y];
    auto& tile = tiles[threadIdx.y];
    auto& scale = scales[threadIdx.y];
    #pragma unroll
    for (int i = tid; i < qsa_selected; i += threads) {
        const int group = rows.index.selected[row * qsa_selected + i];
        offsets[i] = slot(group * 4, rows.index.pages) * stride;
    }
    if (!tid && extra) offsets[qsa_selected] = slot(context - extra, rows.index.pages) * stride;

    // Rotate heads by the upper lane bits. Four neighbors load adjacent
    // query channels. Only the last two stages swap token ownership.
    float query[heads][dim / 32], result[heads][4];
    #pragma unroll
    for (int h = 0; h < heads; ++h)
        #pragma unroll
        for (int j = 0; j < dim / 32; ++j)
            query[h][j] = q[(h ^ (lane / 4)) * 2 * dim + lane + j * 32];
    const int key = kv + lane, val = kv + tid * 4;
    for (int p = 0; p < partitions; ++p) {
        const int tail = p == partitions - 1 ? extra : 0;
        __syncthreads();
        auto score = [&](int g, int count) {
            float dot[heads * 4] = {};
            read_group<KV>(rows.keys, offsets[p * (segment / 4) + g], [&](auto group) {
                group.score(count, key, dot, [&](int h, int j) { return query[h][j]; });
            });
            tile.weights[lane / 4][4 * g + lane % 4] = transpose_sum(dot, lane % 4) * (1.f / 16);
        };
        #pragma unroll 1
        for (int g = warp; g < segment / 4; g += warps) score(g, 4);
        if (tail && !warp) score(segment / 4, tail);
        tile.normalize<warps>(segment + tail, p, scale);

        float value[heads][4] = {};
        #pragma unroll 1
        for (int g = 0; g < segment / 4; ++g) {
            float vec[4][4];
            read_group<KV>(rows.values, offsets[p * (segment / 4) + g], [&](auto group) {
                group.values(val, vec);
            });
            #pragma unroll
            for (int h = 0; h < heads; ++h)
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c)
                        value[h][c] = fmaf(tile.weights[h][4 * g + t], vec[t][c], value[h][c]);
        }
        for (int t = 0; t < tail; ++t) {
            float v[4];
            load_values<KV>(rows.values, val + offsets[qsa_selected] + t * stride, v);
            #pragma unroll
            for (int h = 0; h < heads; ++h)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    value[h][c] = fmaf(tile.weights[h][segment + t], v[c], value[h][c]);
        }
        #pragma unroll
        for (int h = 0; h < heads; ++h)
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                result[h][c] = p ? fmaf(result[h][c], scale[h].x, value[h][c] * scale[h].y) : value[h][c];
    }
    #pragma unroll
    for (int h = 0; h < heads; ++h)
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = tid * 4 + c;
            out[(first + h) * dim + d] = (result[h][c] / tile.sums[h]) / (1.f + expf(-q[h * 2 * dim + dim + d]));
        }
}

template<class Rows>
__global__ void merge_tiles(const float* q_gate, float* out, const AE_GRID_CONSTANT Rows rows) {
    const Step step = at(rows);
    const auto* work = reinterpret_cast<const Partial*>(step.cache.index.partials);
    const int index = blockIdx.y * queries + blockIdx.x;
    const int length = kept(step.position() + 1);
    const int count = partition_count(length), tid = threadIdx.x;
    Accumulator result;
    #pragma unroll 4
    for (int p = 0; p < count; ++p) {
        const auto& tile = work[(step.row * queries + blockIdx.x) * partitions + p];
        result.add(p, tile.v[tid], tile.peak, tile.denominator);
    }
    out[index * dim + tid] = result.finish(q_gate[index * 2 * dim + dim + tid]);
}

#ifdef AE_QSA_INTERVAL
#include "qsa_interval.cuh"
#endif
#include "qsa_join.cuh"
#include "qsa_decode.cuh"

// Indexing has its own geometry, independent of the number of query heads.
template<class Rows>
unsigned select_pools(const Rows& rows, int n, int groups, bool split, cudaStream_t stream) {
    // Scores live only until selection. The compact IDs for every row
    // survive until attention.
    if constexpr (std::is_same_v<Rows, QsaLane>) {
        if (n <= 3 && groups > qsa_selected) {
            decode_index::score_rows(rows, n, groups, stream);
            if (groups <= decode_index::max_groups) {
                decode_index::select<<<dim3(1, n), decode_index::threads, 0, stream>>>(rows);
                return 0;
            }
        }
    } else if (groups > qsa_selected) {
        // During graph replay only the capacity is known. Bound empty
        // blocks on short prompts and let each warp stride the pools.
        const int blocks = std::min((groups + select_warps - 1) / select_warps, 512 / n);
        score_groups<<<dim3(blocks, n), select_threads, 0, stream>>>(rows);
    }
#ifdef AE_QSA_INTERVAL
    constexpr int full_screen_min = 6144;
    static_assert(interval::batch_size(qsa_score_rows, full_screen_min) >= interval::tile_q);
    [[maybe_unused]] int encoded = 0;
    [[maybe_unused]] bool screen = false;
    if constexpr (std::is_same_v<Rows, QsaLane>)
        screen = !rows.cursor && n >= interval::min_rows && groups >= full_screen_min &&
                 interval::supported(rows.index);
#endif
    unsigned screened = 0;
    for (int begin = 0; begin < n && groups > qsa_selected; begin += qsa_score_rows) {
        const int count = std::min(n - begin, qsa_score_rows);
        int end_groups = groups;
        bool compact = false;
        if constexpr (std::is_same_v<Rows, QsaLane>) {
            if (!rows.cursor) end_groups = (rows.position + begin + count) / 4;
            if (end_groups <= qsa_selected) continue;
            if (n > 3) {
#ifdef AE_QSA_INTERVAL
                // Small batches need a longer prefix to repay key packing.
                const int first_groups = (rows.position + begin + 1) / 4;
                const int threshold = count == qsa_score_rows ? full_screen_min
                                    : count >= 256 ? shortlist_min : 2 * shortlist_min;
                if (screen && count >= interval::min_rows && first_groups >= threshold) {
                    interval::select(rows, begin, count, std::min(n, qsa_score_rows), encoded, stream);
                    screened += count;
                    continue;
                }
#endif
                const auto grid = [&](int height, int width) {
                    const int blocks = (count + height - 1) / height;
                    return dim3(std::min(blocks, stripe_blocks), (end_groups + width - 1) / width,
                                (blocks + stripe_blocks - 1) / stripe_blocks);
                };
                // Long prefixes have enough independent key tiles even for
                // short appends. A replay cursor only gives a capacity.
                const int local_min = count == qsa_score_rows ? 2048 : 4096;
                compact = !rows.cursor && count >= 256 && end_groups >= local_min;
                if (!rows.cursor && (compact || (count == qsa_score_rows && end_groups > 15 * stripe_cols) ||
                                     (count >= 32 && end_groups >= shortlist_min)))
                    score_stripe<<<grid(stripe_rows, stripe_cols), stripe_cols, 0, stream>>>(rows, begin, begin + count);
                else if (count >= 64)
                    score_tile<<<grid(pool_rows, pool_cols), pool_rows * 32, 0, stream>>>(rows, begin, begin + count);
                else
                    score_pairs<<<grid(2, 16), 128, 0, stream>>>(rows, begin, begin + count);
            }
        }
        if (split && n <= shortlist_rows && groups >= shortlist_min && groups <= max_ranges * range_size) {
            const dim3 ranges((groups + range_size - 1) / range_size, n);
            rank_ranges<<<ranges, select_threads, 0, stream>>>(rows);
            pack_ranges<<<ranges, select_threads, 0, stream>>>(rows);
            select_groups<1024, Filter::parallel><<<dim3(1, n), 1024, 0, stream>>>(rows, 0);
        } else if (compact || end_groups >= shortlist_min)
            select_groups<512, Filter::local><<<dim3(1, count), 512, 0, stream>>>(rows, begin);
        else
            select_groups<256><<<dim3(1, count), 256, 0, stream>>>(rows, begin);
    }
    return screened;
}

// Rows can be one sequence or equal-length spans from independent lanes.
// All kernels use the same physical batch row for activations, and the
// lane-local offset for pool updates, selection and split accumulation.
template<bool indexed, class KV = float, class Rows>
unsigned execute(float* q_gate, const float* raw_k, const float* raw_v,
                 const float* qnorm, const float* knorm, float* out,
                 const Rows& rows, int n, int groups, bool split, cudaStream_t stream,
                 QsaPrefill prefill = {}) {
    int heads = queries + kv_heads + (indexed ? idx_heads + 1 : 0);
    if constexpr (indexed && std::is_same_v<Rows, QsaLane>)
        if (!rows.index.q) heads -= idx_heads;
    prepare<false, KV><<<dim3(heads, n), dim / 2, 0, stream>>>(
        q_gate, raw_k, raw_v, qnorm, knorm, rows);
    unsigned screened = 0;
    if constexpr (indexed) screened = select_pools(rows, n, groups, split, stream);
    if (!split) {
        attend<indexed, KV><<<dim3(queries, n), dim, 0, stream>>>(q_gate, out, rows);
    } else if (n <= (std::is_same_v<Rows, QsaLanes> ? qsa_lane_rows : qsa_split_rows)) {
        if (n <= 3)
            attend_tiles<4, 1, true, KV><<<dim3(queries / 4, n, partitions), dim, 0, stream>>>(q_gate, out, rows);
        else
            attend_tiles<8, 2, true, KV><<<dim3(kv_heads, n, partitions), dim / 2, 0, stream>>>(q_gate, out, rows);
        merge_tiles<<<dim3(queries, n), dim, 0, stream>>>(q_gate, out, rows);
    } else if constexpr (std::is_same_v<Rows, QsaLane>) {
        if (n <= 64)
            attend_tiles<8, 1, false, KV><<<dim3(kv_heads, n), dim, 0, stream>>>(q_gate, out, rows);
        else if (!rows.cursor && n >= min_window_rows) {
            // A first window may already have a long fully indexed suffix.
            const int prefix = std::max(0, first_sparse_position - rows.position);
            const int begin = indexed && n - prefix >= min_window_rows ? prefix : n;
            if (begin)
                attend_tiles<8, 4, false, KV><<<dim3(begin, kv_heads), dim / 4, 0, stream>>>(q_gate, out, rows);
            if (begin < n && !sparse_join::try_launch<KV>(q_gate, out, rows, prefill, begin, n, stream))
                attend_sparse<KV><<<dim3((n - begin + sparse_rows - 1) / sparse_rows, kv_heads),
                                    dim3(dim / 4, sparse_rows), 0, stream>>>(q_gate, out, rows, begin, n);
        } else
            attend_tiles<8, 2, false, KV><<<dim3(n, kv_heads), dim / 2, 0, stream>>>(q_gate, out, rows);
    }
    return screened;
}

} // namespace

void qsa(float* q_gate, const float* raw_k, const float* raw_v,
         const float* qnorm, const float* knorm, float* keys, float* values,
         float* out, const int* position, cudaStream_t stream, float* partials, RotaryGrid grid) {
    qsa_batch(q_gate, raw_k, raw_v, qnorm, knorm, keys, values, out, 0, 1, stream, partials, position, grid);
}

void qsa_batch(float* q_gate, const float* raw_k, const float* raw_v,
               const float* qnorm, const float* knorm, float* keys, float* values,
               float* out, int start, int n, cudaStream_t stream, float* partials, const int* position, RotaryGrid grid) {
    QsaLane rows{keys, values, start, {}, position};
    rows.index.partials = partials;
    rows.index.grid = grid;
    execute<false>(q_gate, raw_k, raw_v, qnorm, knorm, out, rows, n, 0, partials, stream);
}

template<class KV = float, class Rows>
static void append_keys(const float* raw_k, const float* raw_v, const float* knorm,
                        const Rows& rows, int n, bool indexed, cudaStream_t stream) {
    prepare<true, KV><<<dim3(kv_heads + indexed, n), dim / 2, 0, stream>>>(
        nullptr, raw_k, raw_v, nullptr, knorm, rows);
}

void qsa_append(const float* raw_k, const float* raw_v, const float* knorm,
                float* keys, float* values, QsaIndex idx, int start, int n,
                cudaStream_t stream, KvStorage storage) {
    QsaLane rows{keys, values, start, idx, nullptr, storage};
    static_assert(kv_prefix == qsa_dense_limit);
    if (storage == KvStorage::prefix8) append_keys<kv_i8::Prefix>(raw_k, raw_v, knorm, rows, n, idx.pools, stream);
    else if (storage == KvStorage::i8) append_keys<kv_i8::Row>(raw_k, raw_v, knorm, rows, n, idx.pools, stream);
    else if (storage == KvStorage::f16) append_keys<__half>(raw_k, raw_v, knorm, rows, n, idx.pools, stream);
    else append_keys(raw_k, raw_v, knorm, rows, n, idx.pools, stream);
}

void qsa_append_lanes(const float* raw_k, const float* raw_v, const float* knorm,
                      const QsaLanes& lanes, int n, cudaStream_t stream) {
    append_keys(raw_k, raw_v, knorm, lanes, n * lanes.steps, lanes.rows[0].index.pools, stream);
}

void qsa_select(QsaIndex idx, int start, int n, cudaStream_t stream) {
    qsa_select(idx, start, n, stream, nullptr);
}

void qsa_select(QsaIndex idx, int start, int n, cudaStream_t stream, const int* position) {
    QsaLane rows{nullptr, nullptr, start, idx, position};
    const int groups = (position ? idx.capacity : start + n) / 4;
    prepare_index<<<dim3(idx_heads + 1, n), idx_width / 2, 0, stream>>>(rows);
    select_pools(rows, n, groups, idx.partials != nullptr, stream);
}

unsigned qsa_indexed(float* q_gate, const float* raw_k, const float* raw_v,
                     const float* qnorm, const float* knorm, float* out,
                     const QsaLane& rows, int n, cudaStream_t stream, QsaPrefill prefill) {
    const int groups = (rows.cursor ? rows.index.capacity : rows.position + n) / 4;
    if (rows.storage == KvStorage::prefix8)
        return execute<true, kv_i8::Prefix>(q_gate, raw_k, raw_v, qnorm, knorm, out, rows, n, groups,
                                          rows.index.partials, stream, prefill);
    if (rows.storage == KvStorage::i8)
        return execute<true, kv_i8::Row>(q_gate, raw_k, raw_v, qnorm, knorm, out, rows, n, groups,
                                          rows.index.partials, stream, prefill);
    if (rows.storage == KvStorage::f16)
        return execute<true, __half>(q_gate, raw_k, raw_v, qnorm, knorm, out, rows, n, groups,
                                     rows.index.partials, stream, prefill);
    return execute<true>(q_gate, raw_k, raw_v, qnorm, knorm, out, rows, n, groups,
                         rows.index.partials, stream, prefill);
}

unsigned qsa_indexed(float* q_gate, const float* raw_k, const float* raw_v,
                     const float* qnorm, const float* knorm, float* keys, float* values,
                     float* out, QsaIndex idx, int start, int n, const int* position,
                     cudaStream_t stream) {
    QsaLane rows{keys, values, start, idx, position};
    return qsa_indexed(q_gate, raw_k, raw_v, qnorm, knorm, out, rows, n, stream);
}

void qsa_lanes(float* q_gate, const float* raw_k, const float* raw_v,
               const float* qnorm, const float* knorm, float* out,
               const QsaLanes& lanes, int n, cudaStream_t stream) {
    const int count = n * lanes.steps;
    if (n < 1 || n > 8 || count < 1 || count > qsa_lane_rows)
        throw std::invalid_argument("invalid QSA lane or row count");
    const auto& index = lanes.rows[0].index;
    if (!index.pools) {
        execute<false>(q_gate, raw_k, raw_v, qnorm, knorm, out, lanes, count, 0, index.partials, stream);
        return;
    }
    int groups = 0;
    for (int i = 0; i < n; ++i) {
        const auto& lane = lanes.rows[i];
        const int end = lane.cursor ? lane.index.capacity : lane.position + lanes.steps;
        groups = std::max(groups, end / 4);
    }
    execute<true>(q_gate, raw_k, raw_v, qnorm, knorm, out, lanes, count, groups, index.partials, stream);
}

} // namespace ae::cuda
