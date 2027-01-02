#pragma once
#include "q6x4.detail.cuh"
#include <cstdlib>

namespace ae::cuda {
namespace {
namespace iq {
using namespace detail;

// A packed IQ3_S nibble u represents the signed odd value 2*u-15.
// Insert 2*u at 2^23 (ULP = 1) to convert it without an integer cast.
__device__ __forceinline__ float packed_value(unsigned u, float gain) {
    const unsigned bits = 0x4b000000u | ((u & 15u) << 1);
    return (__uint_as_float(bits) - 8388623.f) * gain;
}

// Keep matvec's 32-lane dot order. Four IQ3 planes have 32 quartets:
// look each one up once and move its four codes to their consuming lanes.
template<class T>
__device__ __forceinline__ void expand(const T& block, float (&w)[8]) {
    const int lane = threadIdx.x;
    if constexpr (std::is_same_v<T, IQ3XXS> || std::is_same_v<T, IQ3S>) {
        #pragma unroll
        for (int first = 0; first < 8; first += 4) {
            float gain;
            unsigned signs;
            const auto word = iq3_word(block, first + lane / 8, lane % 8, gain, signs);
            // All magnitudes fit in seven bits. Spread the sign nibble to
            // the free high bit of each byte before the warp exchange.
            const unsigned codes = word | (((signs & 15) * 0x10204080u) & 0x80808080u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned q = __shfl_sync(~0u, codes, 8 * j + lane / 4) >> (8 * (lane % 4));
                const float scale = __shfl_sync(~0u, gain, 8 * j);
                w[first + j] = iq3_value(q & 127, scale, q >> 7, 0);
            }
        }
    } else if constexpr (std::is_same_v<T, IQ3P>) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned u = block.qs[16 * j + lane / 2] >> (4 * (lane & 1));
            w[j] = packed_value(u, iq3_gain(block, j));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = plane_value(block, j, lane);
    }
}

// A short verification step fits its entire route table in a single warp.
// The first hit owns each expert. It broadcasts each decoded weight plane
// to one, two or four dots without reordering the FP32 sum of any row.
template<class T, bool gate, int hits>
__device__ __forceinline__ void apply(const T* w, const T* up, const float* x, float* y,
                                      const int (&order)[4], int count) {
    constexpr int cols = gate ? 2048 : 512, rows = gate ? 512 : 2048;
    const int lane = threadIdx.x;
    float a[hits] = {};
    [[maybe_unused]] float b[hits] = {};
    #pragma unroll 1
    for (int j = 0; j < cols / 256; ++j) {
        float g[8];
        [[maybe_unused]] float u[8];
        expand(w[j], g);
        if constexpr (gate) expand(up[j], u);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            #pragma unroll
            for (int i = 0; i < hits; ++i) {
                const int key = order[i] < 0 ? order[0] : order[i];
                const float v = x[(gate ? key / 8 : key) * cols + j * 256 + p * 32 + lane];
                a[i] = fmaf(g[p], v, a[i]);
                if constexpr (gate) b[i] = fmaf(u[p], v, b[i]);
            }
        }
    }
    float h = transpose_sum(a, lane);
    if constexpr (gate) h = h * (1.f / (1.f + expf(-h))) * transpose_sum(b, lane);
    #pragma unroll
    for (int i = 0; i < hits; ++i)
        if (lane == i && i < count) y[order[i] * rows] = h;
}

// A codebook entry corresponds to four adjacent values. Boost follows the
// native quartet order, sharing a float4 input across two output channels.
// This changes the FP32 sum order only. Strict uses the plane order above.
__device__ __forceinline__ float4 decode_quartet(unsigned biased, float gain) {
    auto value = [&](int j) {
        const auto code = __byte_perm(biased, 0x4b000000, 0x7440 + j);
        return (__uint_as_float(code) - 8388736.f) * gain;
    };
    return make_float4(value(0),value(1),value(2),value(3));
}

template<class T>
__device__ __forceinline__ float4 quartet(const T& block, int half) {
    const int lane = threadIdx.x;
    float gain;
    unsigned signs;
    const auto word = iq3_word(block, 4 * half + lane / 8, lane % 8, gain, signs);
    // Bias each signed byte by 128, without carries between lanes.
    // Place it in the low mantissa bits at 2^23 where the ULP is one.
    const unsigned sign = ((signs & 15) * 0x10204080u & 0x80808080u) >> 7;
    const unsigned biased = ((word | 0x80808080u) ^ (sign * 255u)) + sign;
    return decode_quartet(biased, gain);
}

__device__ __forceinline__ float4 quartet(const IQ3P& block, int half) {
    const int lane = threadIdx.x;
    const int group = 4 * half + lane / 8;
    // The same four biased bytes feed integer prefill and floating-point verification.
    return decode_quartet(iq3_bytes(block, group, lane % 8), iq3_gain(block, group));
}

__device__ __forceinline__ float accumulate4(float dot, float4 c, float4 x) {
    dot = fmaf(c.x, x.x, dot);
    dot = fmaf(c.y, x.y, dot);
    dot = fmaf(c.z, x.z, dot);
    return fmaf(c.w, x.w, dot);
}

#if __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 860
#include "codec/routed_iq_verify.cuh"
#endif

template<class T, bool gate, int hits, bool resident>
__device__ __forceinline__ void pair(const T* w, const T* up, const float* x, float* y,
                                     const int (&order)[4], int count) {
    constexpr int cols = gate ? 2048 : 512, rows = gate ? 512 : 2048;
    const int lane = threadIdx.x;
#if __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 860
    [[maybe_unused]] uint2 headers;
    if constexpr (resident) {
        const int offset = 16 * threadIdx.y;
        auto& stripe = VerifyStripe::storage();
        stripe.fetch(w - offset, up - offset);
        headers = stripe.header();
    }
#endif
    float a[hits][2] = {};
    [[maybe_unused]] float b[hits][2] = {};
    #pragma unroll 1
    for (int j = 0; j < cols / 256; ++j) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float4 g[2];
            [[maybe_unused]] float4 u[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int k = j + r * (cols / 256);
#if __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 860
                if constexpr (resident) {
                    const auto& stripe = VerifyStripe::storage();
                    g[r] = stripe.read(0,k,h,headers);
                    u[r] = stripe.read(1,k,h,headers);
                } else
#endif
                {
                    g[r] = quartet(w[k], h);
                    if constexpr (gate) u[r] = quartet(up[k], h);
                }
            }
            #pragma unroll
            for (int i = 0; i < hits; ++i) {
                const int key = order[i] < 0 ? order[0] : order[i];
                const auto* xp = reinterpret_cast<const float4*>(x + (gate ? key / 8 : key) * cols);
                const float4 v = xp[j * 64 + 32 * h + lane];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    a[i][r] = accumulate4(a[i][r], g[r], v);
                    if constexpr (gate) b[i][r] = accumulate4(b[i][r], u[r], v);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < hits; ++i) {
        float h = transpose_sum(a[i], lane);
        if constexpr (gate) h = h * (1.f / (1.f + expf(-h))) * transpose_sum(b[i], lane);
        if (lane < 2 && i < count) y[order[i] * rows + lane] = h;
    }
}

// Two 512-column down rows contain exactly 32 scale groups. Decode one
// header per lane, then broadcast it to the original FP32 plane order.
template<class T, int hits>
__device__ __forceinline__ void down_pair(const T* w, const float* x, float* y,
                                          const int (&order)[4], int count) {
    const int lane = threadIdx.x, g = lane % 8;
    const T& b = w[lane / 8];
    float gain;
    [[maybe_unused]] float offset, codebook;
    if constexpr (std::is_same_v<T, IQ4XS>) {
        const int lo = (b.low[g / 2] >> (4 * (g & 1))) & 15;
        gain = __half2float(b.d) * (lo + 16 * ((b.high >> (2 * g)) & 3) - 32);
        codebook = float(__ldg(iq_grid.iq4 + lane % 16));
    } else {
        const auto* s = b.scales;
        gain = __half2float(b.d) * (g < 4 ? s[g] & 63 : (s[g + 4] & 15) + 16 * (s[g - 4] >> 6));
        offset = __half2float(b.m) * (g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) + 16 * (s[g] >> 6));
    }
    float sums[hits][2] = {};
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        float value[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int src = 16 * r + p;
            const auto* qs = w[src / 8].qs;
            const float scale = __shfl_sync(~0u, gain, src);
            if constexpr (std::is_same_v<T, IQ4XS>) {
                const int key = (qs[16 * (p % 8) + lane % 16] >> (4 * (lane / 16))) & 15;
                value[r] = scale * __shfl_sync(~0u, codebook, key);
            } else {
                const int code = (qs[32 * (p % 8 / 2) + lane] >> (4 * (p & 1))) & 15;
                value[r] = __fmul_rn(scale, float(code)) - __shfl_sync(~0u, offset, src);
            }
        }
        #pragma unroll
        for (int i = 0; i < hits; ++i) {
            const int key = order[i] < 0 ? order[0] : order[i];
            const float v = x[key * 512 + p * 32 + lane];
            sums[i][0] = fmaf(value[0], v, sums[i][0]);
            sums[i][1] = fmaf(value[1], v, sums[i][1]);
        }
    }
    #pragma unroll
    for (int i = 0; i < hits; ++i) {
        const float out = transpose_sum(sums[i], lane);
        if (lane < 2 && i < count) y[order[i] * 2048 + lane] = out;
    }
}

// The four-hit path sets register usage even for a single hit. Keep six
// 128-thread blocks resident per SM for paired Gate + Up. IQ3_S needs
// room for the sign and high-bit gathers and spills at six blocks.
template<class T, bool gate, bool pairs, bool resident = false>
__global__
#if __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890
__launch_bounds__(gate && pairs ? 128 : 0, gate && pairs ? (std::is_same_v<T, IQ3S> ? 5 : 6) : 0)
#elif __CUDA_ARCH__ == 1200
__launch_bounds__(resident ? 128 : 0, resident ? 5 : 0)
#endif
void verify(const unsigned char* w, const unsigned char* u, const float* x, float* y,
            const Routes* top, const int* slots, int stride, bool join) {
    int expert, order[4];
    const int count = !resident && join ? window_order(top, expert, order)
                           : direct_order(top, expert, order, blockIdx.y & ~31u);
    if (!count) return;
    // The one-row cache uploads eight slots in rank order. Batches use
    // the reverse map indexed by the original expert id.
    const int slot = !resident && slots ? slots[gridDim.y == 8 ? blockIdx.y : expert] : expert;
    if (slot < 0) return;
    const int row = (pairs ? 2 : 1) * (blockIdx.x * blockDim.y + threadIdx.y);
    const size_t offset = size_t(slot) * stride + row * (gate ? 8 : 2) * sizeof(T);
    const T* bank = reinterpret_cast<const T*>(w + offset);
    [[maybe_unused]] const T* up = gate ? reinterpret_cast<const T*>(u + offset) : nullptr;
    auto dot = [&](auto hits) {
        constexpr int n = decltype(hits)::value;
        if constexpr (!pairs) apply<T,gate,n>(bank, up, x, y + row, order, count);
        else if constexpr (std::is_same_v<T,IQ4XS> || std::is_same_v<T,Q4>)
            down_pair<T,n>(bank, x, y + row, order, count);
        else pair<T,gate,n,resident>(bank, up, x, y + row, order, count);
    };
    if (count == 1) dot(std::integral_constant<int,1>{});
    else if (count == 2) dot(std::integral_constant<int,2>{});
    else dot(std::integral_constant<int,4>{});
}

// Sparse verification windows read just the selected routes. On full
// windows eight warps share sixteen gathered vectors and double buffer
// their 256-column stripes. Each warp produces two adjacent channels.
template<class T, bool wide, int panels = 1>
__global__ void project(const unsigned char* weights, const float* x, float* y,
                        int cols, int rows, int stride, const int* offsets,
                        const int* order, const int* slots, int divisor) {
    constexpr int width = wide ? 16 : 1, channels = wide ? 2 : 1;
    const int lane = threadIdx.x, warp = threadIdx.y, key = blockIdx.y;
    const int expert = bucket<wide, width>(offsets, key);
    const int slot = slots ? slots[expert] : expert;
    const int begin = offsets[expert];
    const int first = wide ? begin + width * (key - expert - begin / width) : key;
    const int count = min(width, offsets[expert + 1] - first);
    if (slot < 0 || count <= 0) return;
    order += first;
    const int row = channels * (blockDim.y * blockIdx.x * panels + warp);
    const int pitch = panels > 1 ? 2 : cols / 256;
    const auto* w = reinterpret_cast<const T*>(weights + size_t(slot) * stride) + row * pitch;
    const int token = wide ? min(2 * warp + lane / 16, count - 1) : 0;
    x += (order[token] / divisor) * cols;
    auto store = [&](float (&sums)[width * channels], int out) {
        const float result = transpose_sum(sums, lane);
        const int i = lane / channels;
        if (i < count) y[order[i] * rows + out + lane % channels] = result;
    };
    if constexpr (wide) {
        __shared__ __align__(16) float panel[2][width][256];
        auto stage = [&](int index) {
            auto* dst = reinterpret_cast<float2*>(panel[index & 1][2 * warp + lane / 16]);
            q6x4::stage<8>(dst, reinterpret_cast<const float4*>(x + 256 * index));
        };
        stage(0);
        // Down's two stripes fill the same 32 KiB as a streaming tile.
        // Gather once, then keep them immutable across adjacent panels.
        if constexpr (panels > 1) {
            stage(1);
            q6x4::wait_tile();
        }
        #pragma unroll 1
        for (int j = 0; j < panels; ++j) {
            float sums[width * channels] = {};
            const auto* tile = w + j * 16 * pitch;
            #pragma unroll 1
            for (int b = 0; b < pitch; ++b) {
                float a[8], d[8];
                expand(tile[b], a);
                expand(tile[pitch + b], d);
                if constexpr (panels == 1) {
                    q6x4::wait_tile();
                    if (b + 1 < pitch) stage(b + 1);
                }
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    #pragma unroll
                    for (int i = 0; i < width; ++i) {
                        const float v = panel[b & 1][i][32 * p + lane];
                        sums[2 * i] = fmaf(a[p], v, sums[2 * i]);
                        sums[2 * i + 1] = fmaf(d[p], v, sums[2 * i + 1]);
                    }
                }
            }
            store(sums, row + j * 16);
        }
    } else {
        float sums[1] = {};
        for (int b = 0; b < pitch; ++b) {
            float a[8];
            expand(w[b], a);
            #pragma unroll
            for (int p = 0; p < 8; ++p)
                sums[0] = fmaf(a[p], x[b * 256 + 32 * p + lane], sums[0]);
        }
        store(sums, row);
    }
}
} // namespace iq
} // namespace

void direct_iq(Encoding type, const void* weights, const void* up, const float* x, float* y,
               int n, const Routes* top, const int* slots, cudaStream_t stream, int slot_bytes, bool quartets) {
    if (n < 1 || n > 16) throw std::invalid_argument("direct IQ needs 1 to 16 tokens");
    static const bool join = [] {
        const char* mode = std::getenv("AE_IQ_WINDOW");
        return !mode || *mode != '4';
    }();
    auto run = [&](auto block, auto fused) {
        using T = decltype(block);
        constexpr bool gate = decltype(fused)::value;
        const int stride = slot_bytes ? slot_bytes : 4096 * int(sizeof(T));
        auto kernel = quartets ? iq::verify<T,gate,true> : iq::verify<T,gate,false>;
        if constexpr (gate && std::is_same_v<T,detail::IQ3S>)
            if (quartets && n>=2 && n<=4 && !slots && !slot_bytes)
                kernel = iq::verify<T,true,true,true>;
        const int channels = quartets ? 8 : 4;
        const dim3 grid((gate ? 512 : 2048) / channels, 8 * n);
        kernel<<<grid, dim3(32,4), 0, stream>>>(
            static_cast<const unsigned char*>(weights), static_cast<const unsigned char*>(up),
            x, y, top, slots, stride, n > 4 && join);
    };
    if (up) {
        if (type == Encoding::IQ3_XXS) return run(detail::IQ3XXS{}, std::true_type{});
        if (type == Encoding::IQ3_S) return run(detail::IQ3S{}, std::true_type{});
        if (type == Encoding::IQ3_P) return run(detail::IQ3P{}, std::true_type{});
        throw std::invalid_argument("unexpected IQ gate/up encoding");
    }
    switch (type) {
        case Encoding::IQ3_S: return run(detail::IQ3S{}, std::false_type{});
        case Encoding::IQ3_P: return run(detail::IQ3P{}, std::false_type{});
        case Encoding::IQ4_XS: return run(detail::IQ4XS{}, std::false_type{});
        case Encoding::Q4_K: return run(detail::Q4{}, std::false_type{});
        default: throw std::invalid_argument("unexpected short IQ expert format");
    }
}

void grouped_iq(Encoding type, const void* weights, const float* x, float* y,
                int cols, int rows, int routes, const int* offsets, const int* order,
                const int* slots, int divisor, cudaStream_t stream, int slot_bytes, bool reuse) {
    const bool wide = routes >= 1024;
    constexpr int panels = detail::q6x4::panels<512>;
    const bool keep = reuse && wide && cols == 512 && rows % (16 * panels) == 0;
    const dim3 grid(rows / (wide ? 16 : 4) / (keep ? panels : 1), wide ? 256 + routes / 16 : routes);
    const dim3 block(32, wide ? 8 : 4);
    auto launch = [&](auto block_type) {
        using T = decltype(block_type);
        const int stride = slot_bytes ? slot_bytes : rows * (cols / 256) * int(sizeof(T));
        auto run = keep ? iq::project<T, true, panels> : wide ? iq::project<T, true> : iq::project<T, false>;
        run<<<grid, block, 0, stream>>>(static_cast<const unsigned char*>(weights), x, y,
                                       cols, rows, stride, offsets, order, slots, divisor);
    };
    switch (type) {
        case Encoding::IQ3_XXS: return launch(detail::IQ3XXS{});
        case Encoding::IQ3_S:   return launch(detail::IQ3S{});
        case Encoding::IQ3_P:   return launch(detail::IQ3P{});
        case Encoding::IQ4_XS:  return launch(detail::IQ4XS{});
        case Encoding::Q4_K:    return launch(detail::Q4{});
        default: throw std::invalid_argument("unsupported mixed Qwen4 expert encoding");
    }
}
} // namespace ae::cuda
