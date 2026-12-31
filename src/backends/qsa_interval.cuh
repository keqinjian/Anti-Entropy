#pragma once

// Private to qsa.cu. Integer MMA screens the candidates. The exact selector
// always receives the original FP32 scores in logical pool order.
namespace interval {
static_assert(idx_heads == 4 && idx_width == 128);
using Bucket = unsigned short;
constexpr int batch_rows = qsa_score_rows / 2, vecs = idx_width / 16;
struct Digits { int4 plane[2][vecs]; };
struct Pack { Digits* digits; float* scale; };

// One power of two for 128 features of a key, or for all four heads of
// a query. With max|x| <= 127*s the signed digits never saturate. A zero
// scale marks values outside the envelope and forces exact evaluation.
template<int heads>
__global__ void encode_vectors(const float* input, Pack dst, int rows) {
    const int id = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (id >= rows) return;
    const auto x = reinterpret_cast<const uint4*>(input) + (id * heads) * 32 + lane;
    uint4 value[heads];
    unsigned top = 0;
    #pragma unroll
    for (int h = 0; h < heads; ++h) {
        const auto f = x[h * 32];
        value[h] = f;
        top = max(top, max(max(f.x & 0x7fffffffu, f.y & 0x7fffffffu),
                           max(f.z & 0x7fffffffu, f.w & 0x7fffffffu)));
    }
    #pragma unroll
    for (int d = 16; d; d /= 2) top = max(top, __shfl_xor_sync(0xffffffffu, top, d));
    const int exponent = max(int(top >> 23) - 6, 127 - 44);
    float s = __uint_as_float(unsigned(exponent) << 23);
    if (__uint_as_float(top) > 127.f * s) s += s;
    const bool valid = top < 0x7f800000u && s <= 0x1p40f;
    if (!lane) dst.scale[id] = valid ? s : 0.f;
    const float inv = 256.f / s;
    #pragma unroll
    for (int h = 0; h < heads; ++h) {
        auto quantize = [&](unsigned bits) {
            const unsigned z = valid ? unsigned(__float2int_rn(__uint_as_float(bits) * inv)) : 0u;
            // H = floor((z + 128) / 256), L = z - 256 H, both signed.
            return (z + 128u) ^ 128u;
        };
        const auto v = value[h];
        const auto a = quantize(v.x), b = quantize(v.y), c = quantize(v.z), d = quantize(v.w);
        auto& code = dst.digits[id * heads + h];
        const auto ab = __byte_perm(a, b, 0x5140), cd = __byte_perm(c, d, 0x5140);
        reinterpret_cast<unsigned*>(code.plane[0])[lane] = __byte_perm(ab, cd, 0x7632);
        reinterpret_cast<unsigned*>(code.plane[1])[lane] = __byte_perm(ab, cd, 0x5410);
    }
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ int4 read_a(const int4* p) {
    int4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
        : "r"(unsigned(__cvta_generic_to_shared(p))) : "memory");
    return a;
}

__device__ __forceinline__ int2 read_b(const int4* p) {
    int2 b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
        : "=r"(b.x), "=r"(b.y)
        : "r"(unsigned(__cvta_generic_to_shared(p))) : "memory");
    return b;
}

__device__ __forceinline__ void mma(int4& d, int4 a, int2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// In units of s_q*s_k, one head loses at most 128*(254/512 + 1/4)
// from rounding both operands and omitting Lq*Lk. The strict FP32 tree
// adds <1.61 (see docs/matrix.md). The fixed-point result must enclose
// 256*score/alpha, where alpha is the exact stored FP32 head multiplier.
constexpr int radius = idx_heads * 256 * 98;
static_assert(idx_heads * idx_width * (256 * 127 * 127 + 2 * 127 * 128) + radius < 0x7fffffff);

// Round-to-nearest followed by a saturated exponent/mantissa bin is
// monotone. Multiplication by the power of two is exact at both ends.
__device__ __forceinline__ unsigned bucket_id(int x, float unit) {
    return min(255, max(0, int(__float_as_uint(float(x) * unit) >> 18) - (127 + 10) * 32));
}

__device__ __forceinline__ Bucket enclosure(int p, float unit) {
    if (unit == 0.f) return 255u << 8;
    const unsigned lo = bucket_id(max(0, p - radius), unit);
    const unsigned hi = bucket_id(p + radius, unit);
    return (hi << 8) | lo;
}
#endif

// One warp covers 32 keys x 8 queries. Its MMA columns contain the four
// consecutive query heads. Neighboring lanes own halves of the same score.
constexpr int tile_k = 64, tile_q = 16;
static_assert(batch_rows % tile_q == 0 && batch_rows % (stripe_rows * stripe_blocks) == 0);
__global__ __launch_bounds__(128, 2)
void screen(Pack q, Pack k, Bucket* bounds, int pitch, int pos, int count) {
#if __CUDA_ARCH__ >= 800
    const int row0 = blockIdx.y * tile_q, key0 = blockIdx.x * tile_k;
    const int valid = (pos + min(row0 + tile_q, count)) / 4;
    if (key0 >= valid) return;
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    __shared__ Digits keys[tile_k], queries[tile_q * 4];
    #pragma unroll
    for (int j = t; j < tile_k * 2 * vecs; j += 128) {
        const int i = j / (2 * vecs), part = j / vecs % 2, v = j % vecs;
        const int a = min(key0 + i, valid - 1);
        const int b = min(4 * row0 + i, 4 * count - 1);
        keys[i].plane[part][v ^ (i % 8)] = k.digits[a].plane[part][v];
        queries[i].plane[part][v ^ (i % 8)] = q.digits[b].plane[part][v];
    }
    __syncthreads();

    const int kr = warp % 2 * 32, qr = warp / 2 * 32;
    int4 lead[2][4] = {}, cross[2][4] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int4 a[2][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int row = kr + i * 16 + lane % 16, v = (j * 2 + lane / 16) ^ (lane % 8);
            a[i][0] = read_a(&keys[row].plane[0][v]);
            a[i][1] = read_a(&keys[row].plane[1][v]);
        }
        #pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int row = qr + z * 8 + lane % 8, v = (j * 2 + lane / 8 % 2) ^ (lane % 8);
            const auto h = read_b(&queries[row].plane[0][v]);
            const auto l = read_b(&queries[row].plane[1][v]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                mma(lead[i][z], a[i][0], h);
                mma(cross[i][z], a[i][0], l);
                mma(cross[i][z], a[i][1], h);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = key0 + kr + i * 16 + lane / 4 + 8 * (lane % 2);
        const float ks = k.scale[min(col, valid - 1)];
        #pragma unroll
        for (int z = 0; z < 4; ++z) {
            const auto a = lead[i][z], b = cross[i][z];
            const int p0 = max(0, a.x * 256 + b.x) + max(0, a.y * 256 + b.y);
            const int p1 = max(0, a.z * 256 + b.z) + max(0, a.w * 256 + b.w);
            const int send = lane % 2 ? p0 : p1;
            const int p = (lane % 2 ? p1 : p0) + __shfl_xor_sync(0xffffffffu, send, 1);
            const int row = row0 + qr / 4 + z * 2 + lane / 2 % 2;
            if (row < count && col < (pos + row + 1) / 4)
                bounds[size_t(row) * 2 * pitch + col] = enclosure(p, ks * q.scale[row]);
        }
    }
#endif
}

// The exact radix selector breaks ties by candidate order. Keep the list
// stable and mark any overflow for full FP32 scoring.
template<int threads>
__device__ __forceinline__ int compact(const Bucket* bounds, int groups, unsigned floor,
                                      int* ids, int* warps) {
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    int base = 0;
    constexpr int runs = 4;
    for (int off = 0; off < groups; off += threads * runs) {
        unsigned masks[runs];
        const int first = off + w * (32 * runs) + lane;
        int count = 0;
        #pragma unroll
        for (int j = 0; j < runs; ++j) {
            const int g = first + 32 * j;
            const bool take = g < groups && bounds[g] >= floor;
            masks[j] = __ballot_sync(0xffffffffu, take);
            count += __popc(masks[j]);
        }
        int total;
        int at = base + warp_offsets<threads>(count, warps, total);
        base += total;
        if (base > shortlist_limit) return groups;
        #pragma unroll
        for (int j = 0; j < runs; ++j) {
            if (masks[j] & (1u << lane))
                ids[at + __popc(masks[j] & ((1u << lane) - 1))] = first + 32 * j;
            at += __popc(masks[j]);
        }
    }
    return base;
}

template<int threads>
__global__ __launch_bounds__(threads) void refine(const __grid_constant__ QsaLane span, int begin) {
    const int row = blockIdx.x, t = threadIdx.x, lane = t % 32;
    const int groups = (span.position + begin + row + 1) / 4;
    const auto& idx = span.index;
    auto& list = reinterpret_cast<Candidates*>(idx.partials)[row];
    auto scores = idx.scores + size_t(row) * ((idx.capacity + 3) / 4);
    const auto bounds = reinterpret_cast<const Bucket*>(scores);
    __shared__ int bins[256], warps[threads / 32];
    __shared__ unsigned floor;
    if (t < 256) bins[t] = 0;
    if (!t) floor = 0;
    __syncthreads();
    #pragma unroll 4
    for (int g = t; g < groups; g += threads) {
        const unsigned lo = bounds[g] & 255;
        if (lo) atomicAdd(bins + 255 - lo, 1);
    }
    __syncthreads();
    const int count = t < 256 ? bins[t] : 0;
    const int before = prefix_sum(count, warps);
    if (before < qsa_selected && before + count >= qsa_selected)
        floor = (255u - t) << 8;
    __syncthreads();

    // Discard only when upper < the 512th largest lower bound. Ties
    // stay, including every element when the threshold bin is zero.
    const int n = compact<threads>(bounds, groups, floor, list.group, warps);
    if (!t) list.count = n;
    if (n > shortlist_limit) return;
    __syncthreads();
    const auto q = idx.q + (begin + row) * idx_heads * idx_width;
    float query[4][4];
    #pragma unroll
    for (int h = 0; h < 4; ++h)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            query[h][j] = q[h * idx_width + j * 32 + lane];

    for (int first = t / 32 * 4; first < n; first += threads / 32 * 4) {
        const float* pool[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = min(first + k, n - 1);
            const int g = list.group[i];
            pool[k] = idx.pools + g * idx_width + lane;
        }
        float sums[16] = {};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float key = pool[k][j * 32];
                #pragma unroll
                for (int h = 0; h < 4; ++h)
                    sums[4 * h + k] = fmaf(query[h][j], key, sums[4 * h + k]);
            }
        }
        const float v = fmaxf(0.f, transpose_sum(sums, lane));
        float score = 0;
        #pragma unroll
        for (int h = 0; h < 4; ++h)
            score = fmaf(__shfl_sync(0xffffffffu, v, lane % 4 + 4 * h), 0.08838834764831844f, score);
        if (lane < 4 && first + lane < n) list.scores[first + lane] = score;
    }
}

// Reuse the original tile scorer only for stripes containing an overflow.
// Shortlists are separate from scores and survive a neighboring row's retry.
__global__ __launch_bounds__(stripe_cols, 2)
void retry(const __grid_constant__ QsaLane span, int begin, int count) {
    const auto* lists = reinterpret_cast<const Candidates*>(span.index.partials);
    const int row = (blockIdx.z * stripe_blocks + blockIdx.x) * stripe_rows;
    if (!__syncthreads_or(threadIdx.x < stripe_rows && row + threadIdx.x < count &&
                          lists[row + threadIdx.x].count > shortlist_limit))
        return;
    score_stripe_block(span, begin, begin + count);
}

bool supported(const QsaIndex& idx) {
    const auto address = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p); };
    if ((address(idx.scores) | address(idx.pools) | address(idx.q)) % alignof(int4)) return false;
    // Check the kernel image itself. An older PTX fallback on a newer card
    // does not contain the integer MMA instructions either.
    cudaFuncAttributes attr{};
    const auto result = cudaFuncGetAttributes(&attr, screen);
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
    return attr.ptxVersion >= 80;
}

// Keep a common pitch and packed-key address across the whole call.
// Short spans reserve fewer score rows, so screen a smaller batch before
// reusing its bounds and candidate lists for the next rows.
constexpr size_t pack_bytes = sizeof(Digits) + sizeof(float);
constexpr size_t query_bytes = idx_heads * sizeof(Digits) + sizeof(float);
constexpr int min_rows = 128;
constexpr int batch_size(int rows, int pitch) {
    const size_t available = size_t(rows) * (pitch * sizeof(float) - query_bytes);
    const size_t fixed = size_t(pitch) * pack_bytes;
    const size_t per_row = pitch * sizeof(float) + sizeof(Candidates);
    const int tiles = int((available - fixed) / per_row / tile_q);
    return std::min(batch_rows, tiles * tile_q);
}
static_assert(batch_size(min_rows, shortlist_min) >= tile_q);
static_assert(batch_size(qsa_score_rows, shortlist_min) == batch_rows);

void select(QsaLane span, int begin, int count, int scratch_rows, int& encoded, cudaStream_t stream) {
    auto& idx = span.index;
    const int pitch = (idx.capacity + 3) / 4;
    const int batch = batch_size(scratch_rows, pitch);
    auto* queries = reinterpret_cast<Digits*>(idx.scores + size_t(batch) * pitch);
    auto* keys = queries + scratch_rows * idx_heads;
    auto* scales = reinterpret_cast<float*>(keys + pitch);
    const Pack k{keys, scales};
    const Pack q{queries, scales + pitch};
    idx.partials = q.scale + scratch_rows;
    const int groups = (span.position + begin + count) / 4;
    // The contiguous blocks share the same scratch. Only the newly
    // completed groups need encoding after the first such block.
    const int add = groups - encoded;
    const Pack tail{k.digits + encoded, k.scale + encoded};
    encode_vectors<1><<<(add + 3) / 4, 128, 0, stream>>>(idx.pools + encoded * idx_width, tail, add);
    encoded = groups;
    encode_vectors<idx_heads><<<(count + 3) / 4, 128, 0, stream>>>(
        idx.q + begin * idx_heads * idx_width, q, count);
    for (int off = 0; off < count; off += batch) {
        const int rows = std::min(batch, count - off);
        const int row = begin + off;
        const int pos = span.position + row;
        const int end = (pos + rows) / 4;
        const dim3 grid((end + tile_k - 1) / tile_k, (rows + tile_q - 1) / tile_q);
        const Pack chunk{q.digits + off * idx_heads, q.scale + off};
        screen<<<grid, 128, 0, stream>>>(chunk, k, reinterpret_cast<Bucket*>(idx.scores), pitch, pos, rows);
        refine<512><<<rows, 512, 0, stream>>>(span, row);
        const int blocks = (rows + stripe_rows - 1) / stripe_rows;
        const dim3 stripes(std::min(stripe_blocks, blocks), (end + stripe_cols - 1) / stripe_cols,
                           (blocks + stripe_blocks - 1) / stripe_blocks);
        retry<<<stripes, stripe_cols, 0, stream>>>(span, row, rows);
        select_groups<256, Filter::interval><<<dim3(1, rows), 256, 0, stream>>>(span, row);
    }
}
} // namespace interval
