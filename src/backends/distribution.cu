#include "distribution.cuh"
#include "greedy.cuh"
#include "memory.hpp"
#include <cub/block/block_exchange.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>

namespace ae::cuda {
namespace {
constexpr int threads = 256;
constexpr int items = 4;
constexpr int tile = threads * items;
using Scan = cub::BlockScan<double, threads>;

using Key = unsigned long long;
constexpr int rank_items = 8;
static_assert(sizeof(Key) == sizeof(RankedToken));
static_assert((rank_vocab + rank_tile - 1) / rank_tile * (rank_limit + 1) <= rank_tile);

// Canonicalize signed zero for ranking only. NaNs must reach the host
// even when the affected tile contains no other winning token.
__device__ Key rank_key(float x, unsigned id) {
    unsigned bits = __float_as_uint(isnan(x) ? CUDART_INF_F : x);
    if ((bits << 1) == 0) bits = 0;
    const unsigned score = bits ^ (bits >> 31 ? ~0u : 0x80000000u);
    return (Key(score) << 32) | ~id;
}

// A global winner is necessarily in its tile's prefix. The final block
// merges only those prefixes, ordered by score and then by smaller ID.
template<bool merge, int block>
__global__ void rank_tiles(const float* logits, int cols, int groups, int count, Key* partial, RankedToken* out) {
    using Exchange = cub::BlockExchange<Key, block, rank_items>;
    using Sort = cub::BlockRadixSort<Key, block, rank_items>;
    __shared__ union {
        typename Exchange::TempStorage exchange;
        typename Sort::TempStorage sort;
    } storage;
    logits += blockIdx.y * cols;
    partial += blockIdx.y * groups * count;
    const int n = merge ? groups * count : cols;
    Key keys[rank_items];
    #pragma unroll
    for (int j = 0; j < rank_items; ++j) {
        const int i = blockIdx.x * rank_tile + j * block + threadIdx.x;
        keys[j] = i < n ? (merge ? partial[i] : rank_key(logits[i], i)) : 0;
    }
    // Restore input order after coalesced loads. Equal scores arrive in ID
    // order in both passes, since tile prefixes are concatenated in order.
    // Stable radix sort therefore only needs the 32 score bits.
    Exchange(storage.exchange).StripedToBlocked(keys, keys);
    __syncthreads();
    Sort(storage.sort).SortDescendingBlockedToStriped(keys, 32, 64);
    if (threadIdx.x >= count) return;
    if constexpr (merge) {
        const int id = int(~unsigned(keys[0]));
        out[blockIdx.y * count + threadIdx.x] = {id < 0 ? -CUDART_INF_F : logits[id], id};
    } else {
        partial[blockIdx.x * count + threadIdx.x] = keys[0];
    }
}

// Keep the extra entry at k. If it is masked, temperature-only
// sampling must still walk the original vocabulary in its original order.
__global__ void unpack_rank(const RankedToken* prefix,int k,float* keys,int* ids,int* winner) {
    const int i=threadIdx.x;
    if (i>k) return;
    const auto t=prefix[i];
    keys[i]=t.logit;
    ids[i]=t.id;
    if (!i) *winner=isfinite(t.logit) ? t.id : (t.logit==-CUDART_INF_F ? -1 : -2);
}

__global__ void sequence(int* ids, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[i] = i;
}

struct Row {
    const float* raw;
    const float* sorted;
    const int* order;
    int size;
    int limit;
    Draw draw;

    // Top-k is a no-op when at most k tokens are unmasked. In that case
    // pure temperature sampling must preserve the original vocabulary order.
    __device__ bool ranked() const {
        return draw.top_p < 1 || (limit < size && isfinite(sorted[limit]));
    }
    __device__ void masses(int group, float peak, double (&out)[items]) const {
        const bool rank = ranked();
        const float* scores = rank ? sorted : raw;
        const int n = rank ? limit : size;
        #pragma unroll
        for (int j = 0; j < items; ++j) {
            int i = group * tile + threadIdx.x * items + j;
            out[j] = i < n ? exp((double(scores[i]) - peak) / draw.temperature) : 0.;
        }
    }
};

__global__ void sum_tiles(Row row, const int* winner, double* partials) {
    if (*winner < 0) return;
    __shared__ Scan::TempStorage temp;
    double values[items], total;
    row.masses(blockIdx.x, row.raw[*winner], values);
    Scan(temp).InclusiveSum(values, values, total);
    if (!threadIdx.x) partials[blockIdx.x] = total;
}

// Scan only two individual tiles after the reduction. First include the
// nucleus boundary token, then select by the original host RNG variate.
__global__ void choose(Row row, int* winner, const double* partials, int groups) {
    const int t = threadIdx.x;
    __shared__ Scan::TempStorage temp;
    __shared__ double cdf[threads];
    __shared__ double total, base;
    __shared__ int group, chosen;
    int best = *winner;
    if (best < 0) return;
    const float peak = row.raw[best];
    double c;
    Scan(temp).InclusiveSum(t < groups ? partials[t] : 0., c);
    cdf[t] = c;
    if (t == threads-1) total = c;
    __syncthreads();
    for (int pass = row.draw.top_p == 1 ? 1 : 0; pass < 2; ++pass) {
        const double target = total * (pass ? row.draw.uniform : row.draw.top_p);
        if (!t) {
            int k = 0;
            while (k + 1 < groups && (pass ? cdf[k] <= target : cdf[k] < target)) ++k;
            group = k;
            base = k ? cdf[k-1] : 0.;
            chosen = tile;
        }
        __syncthreads();
        double values[items];
        row.masses(group, peak, values);
        Scan(temp).InclusiveSum(values, values);
        #pragma unroll
        for (int j = 0; j < items; ++j) {
            double v = base + values[j];
            if (pass ? v > target : v >= target) {
                atomicMin(&chosen, t * items + j);
                break;
            }
        }
        __syncthreads();
        if (chosen / items == t) {
            if (pass) {
                const int i = group * tile + chosen;
                *winner = row.ranked() ? row.order[i] : i;
            } else total = base + values[chosen % items];
        }
        __syncthreads();
    }
}
}

RankedToken* rank_logits(const float* logits, int cols, int count, void* scratch, cudaStream_t stream,
                         int rows) {
    if (cols <= 0 || cols > rank_vocab || count <= 0 || count > int(rank_limit + 1) || rows <= 0)
        throw std::invalid_argument("unsupported ranked sampling shape");
    const int groups = (cols + rank_tile - 1) / rank_tile;
    auto* partial = static_cast<Key*>(scratch);
    auto* out = reinterpret_cast<RankedToken*>(partial + rows * groups * count);
    constexpr int block = rank_tile / rank_items;
    rank_tiles<false,block><<<dim3(groups,rows),block,0,stream>>>(logits,cols,groups,count,partial,nullptr);
    if (groups * count <= 256 * rank_items)
        rank_tiles<true,256><<<dim3(1,rows),256,0,stream>>>(logits,cols,groups,count,partial,out);
    else
        rank_tiles<true,block><<<dim3(1,rows),block,0,stream>>>(logits,cols,groups,count,partial,out);
    return out;
}

void sample_logits(const float* logits, int* result, int cols, Draw draw,
                   void* scratch, cudaStream_t stream) {
    if (cols <= 0 || cols > tile * threads) throw std::invalid_argument("unsupported sampling width");
    auto* space = static_cast<std::byte*>(scratch);
    auto* partials = reinterpret_cast<double*>(space);
    auto* keys = reinterpret_cast<float*>(space + 4096);
    const int stride = (cols + 63) & ~63;
    auto* ids = reinterpret_cast<int*>(keys + stride);
    auto* order = ids + stride;
    auto* temp = reinterpret_cast<std::byte*>(order + stride);
    auto bytes = draw_bytes - std::size_t(temp - space);

    const int k = draw.top_k && draw.top_k < unsigned(cols) ? int(draw.top_k) : cols;
    if (!draw.greedy() && k<cols && k<=int(rank_limit) && cols<=rank_vocab) {
        // Reuse the exact prefix used by constrained generation. Neither
        // the vocabulary-sized permutation nor a separate argmax is needed.
        const auto* prefix=rank_logits(logits,cols,k+1,temp,stream);
        unpack_rank<<<1,128,0,stream>>>(prefix,k,keys,order,result);
    } else {
        greedy(logits, result, cols, 1, stream, reinterpret_cast<float*>(space));
        if (draw.greedy()) return;
        if (k < cols || draw.top_p < 1) {
            sequence<<<(cols+threads-1)/threads,threads,0,stream>>>(ids,cols);
            check(cub::DeviceRadixSort::SortPairsDescending(
                temp,bytes,logits,keys,ids,order,cols,0,32,stream));
        }
    }
    const Row row{logits,keys,order,cols,k,draw};
    const int groups = (cols+tile-1)/tile;
    sum_tiles<<<groups,threads,0,stream>>>(row,result,partials);
    choose<<<1,threads,0,stream>>>(row,result,partials,groups);
}
}
