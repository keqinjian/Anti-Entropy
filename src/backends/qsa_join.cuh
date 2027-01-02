#pragma once

// A warp handles the eight Q heads sharing one KV head. Adjacent warps
// visit common groups together while keeping independent FP32 softmax state.
namespace sparse_join {
constexpr int heads = queries / kv_heads, strips = dim / 16, warps = 4;
static_assert(heads == 8 && strips == 16);

// Scaling keeps small residuals representable. The scaled K/V must fit
// FP16, so the 64x factor assumes Qwen4 K/V magnitudes below 1023.5.
constexpr float scale = 64, gain = 2048;

struct Order {
    unsigned ids[qsa_selected];
};

__device__ __forceinline__ bool contains(int x, const int* sorted) {
    int i = 0;
    #pragma unroll
    for (int delta = qsa_selected / 2; delta; delta /= 2)
        if (sorted[i + delta] <= x) i += delta;
    return sorted[i] == x;
}

// Anchor every pair at its first row's chronological order. Place common
// IDs at the same offsets in the second row and fill gaps with its unique
// IDs. Future selections must not change an earlier row's summation order.
__global__ void match(const int* ids, Order* order, int begin, int end) {
    const int r = begin + 2 * blockIdx.x, i = threadIdx.x;
    __shared__ int a[qsa_selected], b[qsa_selected], counts[qsa_selected / 32];
    const int x = ids[r * qsa_selected + i];
    const int y = ids[min(r + 1, end - 1) * qsa_selected + i];
    a[i] = x; b[i] = y;
    __syncthreads();
    const unsigned lhs = __ballot_sync(0xffffffffu, contains(x, b));
    const unsigned rhs = __ballot_sync(0xffffffffu, contains(y, a));
    const unsigned bit = 1u << (i % 32);
    int total;
    const int prior = warp_offsets<qsa_selected>(__popc(lhs) + (__popc(rhs) << 16), counts, total);
    const int lx = (prior & 65535) + __popc(lhs & (bit - 1)), ly = (prior >> 16) + __popc(rhs & (bit - 1));
    if (!(rhs & bit)) b[i - ly] = y;
    __syncthreads();
    const int second = (lhs & bit) ? x : b[i - lx];
    order[blockIdx.x].ids[i] = x | (unsigned(second) << 16);
}

// One transient group of four tokens. Each lane reads eight FP16 values
// and their eight four-bit residuals. The persistent KV cache stays FP32.
struct Block {
    uint4 keys[strips][8], values[strips][8];
    unsigned key_low[strips][8], value_low[strips][8];
};
static_assert(sizeof(Block) == 5120);

// Long late-layer prefill can borrow the retired score array in addition
// to the recurrence scratch. Keep each four-token group contiguous.
struct HalfBlock {
    uint4 keys[strips][8], values[strips][8];
};
static_assert(sizeof(HalfBlock) == 4096);

struct HalfCache {
    HalfBlock *first, *second;
    int split;
    __device__ __forceinline__ HalfBlock& operator[](int id) const {
        return id < split ? first[id] : second[id - split];
    }
};

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned pair(float a, float b) {
    unsigned x;
    asm("cvt.rn.f16x2.f32 %0,%2,%1;" : "=r"(x) : "f"(a), "f"(b));
    return x;
}

__device__ __forceinline__ unsigned transpose(unsigned x) {
    unsigned y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0,%1;" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ void product(uint4 a, uint2 b, float4& c) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ unsigned residual(float a, float b) {
    return pair(a - __half2float(__float2half_rn(a)), b - __half2float(__float2half_rn(b)));
}

// Store a magnitude one ulp below its truncated value. For normal inputs
// the residual then spans one to two ulps, with implicit sign and exponent.
struct Parts { unsigned high, low; };

__device__ __forceinline__ Parts split(float x) {
    const unsigned rounded = __float_as_uint(x * scale) + 256u;
    const unsigned h = __half_as_ushort(__float2half_rz(__uint_as_float(rounded)));
    unsigned m = (rounded >> 9) & 15;
    // Below 2^-4 the residual would be subnormal. At a power of
    // two the predecessor belongs to the previous exponent bin.
    if ((h & 0x7c00) < 0x2c00) return {h, 0};
    if (!(h & 1023)) {
        if (m >= 12) return {h, 0};
        m = (h & 0x7fff) == 0x2c00 ? min(m + 8, 15u) : min(m * 2, 15u);
    }
    return {h - 1, m};
}

__device__ __forceinline__ void encode(float a, float b, float c, float d, float e, float f, float g, float h,
                                       uint4& high, unsigned& low) {
    const auto z0 = split(a), z1 = split(b), z2 = split(c), z3 = split(d);
    const auto z4 = split(e), z5 = split(f), z6 = split(g), z7 = split(h);
    high = {z0.high | (z1.high << 16), z2.high | (z3.high << 16),
            z4.high | (z5.high << 16), z6.high | (z7.high << 16)};
    low = z0.low | (z2.low << 4) | (z4.low << 8) | (z6.low << 12) |
          (z1.low << 16) | (z3.low << 20) | (z5.low << 24) | (z7.low << 28);
}

__device__ __forceinline__ unsigned expand(unsigned h, unsigned m) {
    unsigned e = h & 0x7c007c00u;
    asm("max.f16x2 %0,%1,%2;" : "=r"(e) : "r"(e), "r"(0x28002800u));
    return (h & 0x80008000u) | (e - 0x28002800u) | (m & 0x03c003c0u);
}

// K x Q and V^T x P use the same first-order correction. Q and P keep
// a complete FP16 residual. Shift each nibble into its FP16 mantissa.
__device__ __forceinline__ void accumulate(uint4 a, unsigned low, uint2 b, uint2 b_low, float4& sum) {
    const uint4 a_low{expand(a.x, low << 6), expand(a.y, low << 2),
                      expand(a.z, low >> 2), expand(a.w, low >> 6)};
    product(a_low, b, sum);
    product(a, b_low, sum);
    product(a, b, sum);
}
#endif

// Group t fills positions 2t, 2t+1, 2t+8 and 2t+9 of a 16-token product.
// This layout makes both K and V^T contiguous reads per selected group.
template<class KV, class Cache>
__global__ void pack(Cache packed, const float* keys, const float* values, const int* pages, int kv) {
#if __CUDA_ARCH__ >= 800
    const int g = blockIdx.x, d = threadIdx.x / 8, i = threadIdx.x % 8;
    const int base = slot(4 * g, pages) * stride + kv * dim + d * 16;
    auto k = [&](int j) { return load_channel<KV>(keys, base + (i / 4) * stride + (i % 4) * 2 + j); };
    auto v = [&](int j) { return load_channel<KV>(values, base + i + j); };
    auto& dst = packed[g];
    if constexpr (std::is_same_v<Cache, HalfCache>) {
        auto two = [](float a, float b) { return pair(a * scale, b * scale); };
        dst.keys[d][i] = {two(k(0), k(1)), two(k(2 * stride), k(2 * stride + 1)),
                          two(k(8), k(9)), two(k(2 * stride + 8), k(2 * stride + 9))};
        dst.values[d][i] = {two(v(0), v(stride)), two(v(8), v(stride + 8)),
                            two(v(2 * stride), v(3 * stride)), two(v(2 * stride + 8), v(3 * stride + 8))};
    } else {
        encode(k(0), k(1), k(2 * stride), k(2 * stride + 1), k(8), k(9), k(2 * stride + 8), k(2 * stride + 9),
               dst.keys[d][i], dst.key_low[d][i]);
        encode(v(0), v(stride), v(8), v(stride + 8), v(2 * stride), v(3 * stride), v(2 * stride + 8), v(3 * stride + 8),
               dst.values[d][i], dst.value_low[d][i]);
    }
#endif
}

template<class KV, class Cache>
__global__ __launch_bounds__(32 * warps, std::is_same_v<Cache, HalfCache> ? 3 : 2)
void run(Cache packed, const float* __restrict__ query, float* __restrict__ output,
         const AE_GRID_CONSTANT QsaLane rows, int begin, int end, int kv, const Order* order) {
#if __CUDA_ARCH__ >= 800
    const int row = begin + blockIdx.x * warps + threadIdx.x / 32;
    if (row >= end) return;
    const int lane = threadIdx.x % 32, d = lane / 4, h = (lane % 4) * 2;
    const int first = row * queries + kv * heads;
    const float* q = query + first * 2 * dim;
    constexpr bool plain = std::is_same_v<Cache, HalfCache>;
    const int shift = (row - begin) % 2 * 16;
    uint2 b[strips], b_low[strips];
    #pragma unroll
    for (int j = 0; j < strips; ++j) {
        const auto* src = q + d * 2 * dim + 16 * j + h;
        b[j] = {pair(src[0], src[1]), pair(src[8], src[9])};
        if constexpr (!plain) b_low[j] = {residual(src[0], src[1]), residual(src[8], src[9])};
    }

    float2 high = {-CUDART_INF_F, -CUDART_INF_F}, mass{};
    float4 acc[strips] = {};
    constexpr int width = 2, groups = width * 4;
    int id = 0;
    for (int base = 0; base < qsa_selected; base += groups) {
        // Chronological IDs already live in a contiguous array. One
        // coalesced warp load supplies the next four 32-token products.
        if constexpr (plain) {
            if (!(base % 32)) id = rows.index.selected[row * qsa_selected + base + lane];
        } else {
            const auto& selected = order[(row - begin) / 2];
            id = (selected.ids[base + lane % groups] >> shift) & 65535u;
        }
        const int first_id = plain ? base % 32 : 0;
        float4 score[width] = {};
        #pragma unroll
        for (int u = 0; u < width; ++u) {
            const auto& g = packed[__shfl_sync(0xffffffffu, id, first_id + 4 * u + lane / 8)];
            #pragma unroll
            for (int j = 0; j < strips; ++j) {
                if constexpr (plain) product(g.keys[j][lane % 8], b[j], score[u]);
                else accumulate(g.keys[j][lane % 8], g.key_low[j][lane % 8], b[j], b_low[j], score[u]);
            }
        }
        float2 peak = high;
        #pragma unroll
        for (auto& s : score) {
            s.x *= 1.f / (scale * 16); s.y *= 1.f / (scale * 16);
            s.z *= 1.f / (scale * 16); s.w *= 1.f / (scale * 16);
            peak.x = fmaxf(peak.x, fmaxf(s.x, s.z));
            peak.y = fmaxf(peak.y, fmaxf(s.y, s.w));
        }
        #pragma unroll
        for (int delta = 16; delta >= 4; delta /= 2) {
            peak.x = fmaxf(peak.x, __shfl_xor_sync(0xffffffffu, peak.x, delta));
            peak.y = fmaxf(peak.y, __shfl_xor_sync(0xffffffffu, peak.y, delta));
        }
        const float2 alpha = {__expf(high.x - peak.x), __expf(high.y - peak.y)};
        mass.x *= alpha.x; mass.y *= alpha.y;
        high = peak;
        uint2 p[width], r[width];
        int vg[width];
        #pragma unroll
        for (int u = 0; u < width; ++u) {
            vg[u] = __shfl_sync(0xffffffffu, id, first_id + 4 * u + lane % 4);
            const auto& s = score[u];
            const float x = __expf(s.x - high.x), y = __expf(s.y - high.y);
            const float z = __expf(s.z - high.x), w = __expf(s.w - high.y);
            mass.x += x + z; mass.y += y + w;
            p[u] = {transpose(pair(x * gain, y * gain)), transpose(pair(z * gain, w * gain))};
            if constexpr (!plain)
                r[u] = {transpose(residual(x * gain, y * gain)), transpose(residual(z * gain, w * gain))};
        }
        // Fold just 32 positions inside HMMA. Let FP32 FMA update the
        // cross-tile state so repeated truncated accumulations do not drift.
        #pragma unroll
        for (int j = 0; j < strips; ++j) {
            float4 v{};
            #pragma unroll
            for (int u = 0; u < width; ++u) {
                const auto& g = packed[vg[u]];
                if constexpr (plain) product(g.values[j][d], p[u], v);
                else accumulate(g.values[j][d], g.value_low[j][d], p[u], r[u], v);
            }
            auto& sum = acc[j];
            sum.x = fmaf(sum.x, alpha.x, v.x); sum.y = fmaf(sum.y, alpha.y, v.y);
            sum.z = fmaf(sum.z, alpha.x, v.z); sum.w = fmaf(sum.w, alpha.y, v.w);
        }
    }
    #pragma unroll
    for (auto& x : acc) {
        x.x *= 1.f / (scale * gain); x.y *= 1.f / (scale * gain);
        x.z *= 1.f / (scale * gain); x.w *= 1.f / (scale * gain);
    }
    #pragma unroll
    for (int delta = 16; delta >= 4; delta /= 2) {
        mass.x += __shfl_xor_sync(0xffffffffu, mass.x, delta);
        mass.y += __shfl_xor_sync(0xffffffffu, mass.y, delta);
    }

    // A query may precede the end of its final group. Read only the
    // visible 0..3 positions directly, without looking into a packed group.
    const int context = rows.position + row + 1, tail = context % 4;
    for (int t = 0; t < tail; ++t) {
        const int token = slot(context - tail + t, rows.index.pages);
        const int offset = token * stride + kv * dim;
        float dot = 0;
        #pragma unroll 8
        for (int j = lane % 4; j < dim; j += 4)
            dot = fmaf(q[d * 2 * dim + j], load_channel<KV>(rows.keys, offset + j), dot);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        const float x = __shfl_sync(0xffffffffu, dot, h * 4) * (1.f / 16);
        const float y = __shfl_sync(0xffffffffu, dot, h * 4 + 4) * (1.f / 16);
        const float2 a = rescale(high.x, mass.x, x, 1);
        const float2 b = rescale(high.y, mass.y, y, 1);
        #pragma unroll
        for (int j = 0; j < strips; ++j) {
            const float lo = load_channel<KV>(rows.values, offset + j * 16 + d);
            const float hi = load_channel<KV>(rows.values, offset + j * 16 + d + 8);
            auto& c = acc[j];
            c.x = fmaf(c.x, a.x, lo * a.y); c.y = fmaf(c.y, b.x, lo * b.y);
            c.z = fmaf(c.z, a.x, hi * a.y); c.w = fmaf(c.w, b.x, hi * b.y);
        }
    }
    #pragma unroll
    for (int j = 0; j < strips; ++j) {
        const int c = j * 16 + d;
        auto* dst = output + (first + h) * dim + c;
        const auto* gate = q + (2 * h + 1) * dim + c;
        dst[0] = (acc[j].x / mass.x) / (1.f + expf(-gate[0]));
        dst[dim] = (acc[j].y / mass.y) / (1.f + expf(-gate[2 * dim]));
        dst[8] = (acc[j].z / mass.x) / (1.f + expf(-gate[8]));
        dst[dim + 8] = (acc[j].w / mass.y) / (1.f + expf(-gate[2 * dim + 8]));
    }
#endif
}

template<class KV>
bool try_launch(const float* query, float* out, const QsaLane& rows, QsaPrefill prefill,
                int begin, int n, cudaStream_t stream) {
    if (!prefill.late || (!prefill.fast && rows.storage != KvStorage::f32)) return false;
    const int groups = (rows.position + n) / 4, pairs = (n - begin + 1) / 2;
    // Each pair uses 16-bit logical IDs. Selection leaves the score arena
    // idle, and the caller lends a separate packed buffer for one KV head.
    const auto& index = rows.index;
    const size_t score_bytes = size_t((index.capacity + 3) / 4) * qsa_score_rows * sizeof(float);
    if (groups > 65536 || !prefill.scratch || !index.scores ||
        reinterpret_cast<std::uintptr_t>(prefill.scratch) % alignof(Block))
        return false;
    cudaFuncAttributes attr{};
    const auto status = cudaFuncGetAttributes(&attr, run<KV, HalfCache>);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    if (attr.ptxVersion < 80) return false;

    const int blocks = (n - begin + warps - 1) / warps;
    const int split = int(score_bytes / sizeof(HalfBlock));
    if (prefill.fast &&
        !(reinterpret_cast<std::uintptr_t>(index.scores) % alignof(HalfBlock)) &&
        groups <= split + int(prefill.bytes / sizeof(HalfBlock))) {
        // The selector is complete. Neither the selected IDs nor the
        // persistent FP32 bank is touched by the temporary conversion.
        HalfCache cache{reinterpret_cast<HalfBlock*>(index.scores),
                        reinterpret_cast<HalfBlock*>(prefill.scratch), split};
        for (int kv = 0; kv < kv_heads; ++kv) {
            pack<KV><<<groups, strips * 8, 0, stream>>>(cache, rows.keys, rows.values, index.pages, kv);
            run<KV><<<blocks, 32 * warps, 0, stream>>>(cache, query, out, rows, begin, n, kv, nullptr);
        }
        return true;
    }
    if constexpr (!std::is_same_v<KV, float>) return false;
    else {
        if (prefill.fast || groups * sizeof(Block) > prefill.bytes || pairs * sizeof(Order) > score_bytes) return false;
        auto* packed = reinterpret_cast<Block*>(prefill.scratch);
        auto* order = reinterpret_cast<Order*>(index.scores);
        match<<<pairs, qsa_selected, 0, stream>>>(index.selected, order, begin, n);
        for (int kv = 0; kv < kv_heads; ++kv) {
            pack<KV><<<groups, strips * 8, 0, stream>>>(packed, rows.keys, rows.values, index.pages, kv);
            run<KV><<<blocks, 32 * warps, 0, stream>>>(packed, query, out, rows, begin, n, kv, order);
        }
        return true;
    }
}
} // namespace sparse_join
