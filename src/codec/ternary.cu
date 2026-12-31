#include "ternary.cuh"
#include "draft_rows.cuh"
#include "backends/memory.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <cmath>
#include <stdexcept>

namespace ae::cuda {
namespace {
using ternary::Packing;
using u8 = std::uint8_t;
constexpr int warps = 4;

template<bool gated = false>
__global__ void rotate(const float* x, const std::int32_t* signs, float* out,
                       float norm, bool inverse) {
    extern __shared__ float tile[];
    const int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
    const int index = blockIdx.y * gridDim.x * blockDim.x + i;
    float v;
    if constexpr (gated) {
        const int cols = gridDim.x * blockDim.x;
        const int j = 2 * blockIdx.y * cols + i;
        const float a = x[j];
        v = a * (1.f / (1.f + expf(-a))) * x[j + cols] * signs[i];
    } else v = inverse ? x[index] : x[index] * signs[i];
    #pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, v, s);
        v = tid & s ? other - v : v + other;
    }
    // Exchange the low lane bits with the warp index once. The remaining
    // butterfly stages now fit in a warp, in the same FP32 addition order.
    // XOR the column with the warp to keep both orientations conflict-free.
    if (blockDim.x > 32) {
        const int group = tid / 32, mask = blockDim.x / 32 - 1;
        const int swap = (tid ^ group) & mask;
        const int own = tid ^ group, peer = own ^ (swap << 5);
        tile[own] = v;
        __syncthreads();
        v = tile[peer];
        for (int s = 1; s <= mask; s *= 2) {
            const float other = __shfl_xor_sync(0xffffffffu, v, s);
            v = tid & s ? other - v : v + other;
        }
        tile[peer + blockDim.x] = v;
        __syncthreads();
        v = tile[own + blockDim.x];
    }
    out[index] = v * (inverse ? norm * signs[i] : norm);
}

__device__ __forceinline__ float scale(const u8* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ __forceinline__ int trit(unsigned v, unsigned factor) {
    return int((((v * factor) & 255) * 3) >> 8) - 1;
}

__device__ __forceinline__ int ptq_column(int lane) {
    return lane < 20 ? lane % 4 : lane < 30 ? 4 + lane % 2 : 6;
}

__device__ __forceinline__ unsigned ptq_factor(int lane) {
    constexpr unsigned powers = 0x1b090301u;
    const int digit = lane < 20 ? lane / 4 : lane < 30 ? (lane - 20) / 2 : (lane - 30) * 2;
    return digit == 4 ? 81 : (powers >> ((digit & 3) * 8)) & 255;
}

// All selector nibbles here are in [0, 7]. PRMT needs no extra per-byte mask.
__device__ __forceinline__ unsigned select_bytes(unsigned a, unsigned b, unsigned control) {
    unsigned result;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(control));
    return result;
}

// Extract four trits in parallel as bytes 0/1/2. Products of the two
// even (or odd) bytes fit in separate halfwords. The final pair of lanes
// consumes two digits from each of bytes 24 and 25.
__device__ __forceinline__ unsigned ptq_codes(unsigned v, int lane) {
    constexpr unsigned mask = 0x00ff00ffu;
    const unsigned a = ptq_factor(lane);
    const unsigned factor = lane >= 30 ? a * 0x30001u : a;
    const unsigned e = select_bytes(v, 0, lane < 30 ? 0x4240 : 0x4440);
    const unsigned o = select_bytes(v, 0, lane < 30 ? 0x4341 : 0x4441);
    const unsigned even = (e * factor) & mask;
    const unsigned odd = (o * factor) & mask;
    return __byte_perm(even * 3, odd * 3, 0x7351u);
}

__device__ __forceinline__ float4 scaled_trits(unsigned q, unsigned d) {
    // PRMT selects halfwords [-d, 0, d] with byte pairs 0x10, 0x32, 0x54.
    // The scale is the original FP16 bit pattern. All products use FP32.
    const unsigned ctl = 0x10101010u + q * 0x22u;
    union Pair { unsigned bits; __half2 halves; };
    Pair lo{select_bytes(d ^ 0x8000u, d, ctl)};
    Pair hi{select_bytes(d ^ 0x8000u, d, ctl >> 16)};
    const auto a = __half22float2(lo.halves), b = __half22float2(hi.halves);
    return {a.x, a.y, b.x, b.y};
}

__global__ void interleave(const u8* src, unsigned* codes, unsigned* scales, int groups) {
    const int i = blockIdx.x * warps + threadIdx.y, lane = threadIdx.x;
    if (i >= groups) return;
    src += i * 112;
    const auto* words = reinterpret_cast<const unsigned*>(src);
    unsigned q = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) q |= ptq_codes(words[k * 7 + ptq_column(lane)], lane) << (k * 2);
    codes[i * 32 + lane] = q;
    if (lane < 2) {
        const auto a = *reinterpret_cast<const unsigned short*>(src + lane * 56 + 26);
        const auto b = *reinterpret_cast<const unsigned short*>(src + lane * 56 + 54);
        scales[i * 2 + lane] = a | (unsigned(b) << 16);
    }
}

// One lane decodes columns [4*l, 4*l+4) for one aligned float4 load.
// PTQ1_0 stripes its first 80 trits over 16 bytes, the next 40 over
// eight, and the last eight over two. The tail word also holds the scale.
template<Packing pack>
__device__ __forceinline__ float4 decode(const u8* w, int l) {
    if constexpr (pack == Packing::PTQ1_0) {
        const float d = scale(w + 26);
        const unsigned a = ptq_factor(l);
        const unsigned b = l >= 30 ? 3 * a : a;
        unsigned val = reinterpret_cast<const unsigned*>(w)[ptq_column(l)];
        if (l >= 30) val = (val & 0xffff) * 0x10001u; // reuse bytes 24/25 at digit+1
        return {d * trit(val, a), d * trit(val >> 8, a),
                d * trit(val >> 16, b), d * trit(val >> 24, b)};
    } else {
        w += l / 16 * 18;
        const float d = scale(w);
        const int v = w[2 + l % 16];
        return {d * ((v & 3) - 1), d * (((v >> 2) & 3) - 1),
                d * (((v >> 4) & 3) - 1), d * ((v >> 6) - 1)};
    }
}

template<Packing pack, int pitch = ternary::bytes(pack)>
__global__ void gather(const u8* weights, const int* ids, float* out, int blocks) {
    const int token = blockIdx.y, b = blockIdx.x * warps + threadIdx.y, lane = threadIdx.x;
    if (b >= blocks) return;
    // A speculative graph can consume a GPU argmax before the host checks
    // its error sentinel. Never address an embedding through a negative ID.
    if (ids[token] < 0) {
        reinterpret_cast<float4*>(out)[(token * blocks + b) * 32 + lane] = {};
        return;
    }
    const auto w = weights + (std::size_t(ids[token]) * blocks + b) * pitch;
    const auto v = decode<pack>(w, lane);
    reinterpret_cast<float4*>(out)[(token * blocks + b) * 32 + lane] = v;
}

constexpr int draft_prefix = 8192, draft_tail = 512, draft_vocab = 248320;
constexpr int draft_groups = 8;
constexpr int draft_stride = (draft_vocab - draft_prefix - draft_tail) / draft_groups;
constexpr int draft_rows = draft_prefix + draft_stride + draft_tail;

__device__ __forceinline__ int draft_id(int row, const float* previous, float* out) {
    if (row < draft_prefix) return row;
    if (row >= draft_prefix + draft_stride) return row + (draft_groups - 1) * draft_stride;
    return draft_row<draft_groups>(row, draft_stride, previous, out);
}

// Two channels by eight PTQ blocks fill 28 consecutive uint4s.
// Each lane reads two sets of four blocks with a single aligned load.
__global__ void group_words(const unsigned* src, uint4* dst, int blocks, int count) {
    const int idx = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
    if (idx >= count || lane >= 28) return;
    const int row = idx / (blocks / 8), g = idx % (blocks / 8);
    const auto* w = src + (row * 2 * blocks + g * 8) * 7 + lane;
    dst[idx * 28 + lane] = make_uint4(w[0], w[7 * blocks], w[28], w[7 * blocks + 28]);
}

// Share the early stages of a 32-lane ordered reduction between outputs.
// At each stage the low half owns the first half of the outputs, the
// high half the others. Preserve the low-lane + high-lane operand order.
template<int size, int step = 16>
__device__ __forceinline__ void reduce_outputs(float* v, int lane) {
    if constexpr (size > 1) {
        const bool high = (lane & step) != 0;
        #pragma unroll
        for (int i = 0; i < size / 2; ++i) {
            const float a = v[i], b = v[i + size / 2];
            const float peer = __shfl_xor_sync(0xffffffffu, high ? a : b, step);
            v[i] = high ? peer + b : a + peer;
        }
        reduce_outputs<size / 2, step / 2>(v, lane);
    } else {
        #pragma unroll
        for (int bit = step; bit > 0; bit /= 2)
            v[0] += __shfl_down_sync(0xffffffffu, v[0], bit);
    }
}

template<int first = 0, int channels, int n>
__device__ __forceinline__ void short_store(float (&accum)[channels][n], int lane,
                                           float* out, int rows) {
    constexpr int left = channels * n - first;
    constexpr int count = left >= 32 ? 32 : left >= 16 ? 16 : left >= 8 ? 8 :
                          left >= 4 ? 4 : left >= 2 ? 2 : 1;
    float v[count];
    #pragma unroll
    for (int i = 0; i < count; ++i)
        v[i] = accum[(i + first) % channels][(i + first) / channels];
    reduce_outputs<count>(v, lane);
    constexpr int stride = 32 / count;
    const int id = first + lane / stride;
    if (!(lane % stride)) out[(id / channels) * rows + id % channels] = v[0];
    if constexpr (left > count) short_store<first + count>(accum, lane, out, rows);
}

#include "ternary_five.detail.cuh"

// Each warp reuses a decoded block across a tile of activation rows.
// Keep the same accumulation order for single steps and prompt chunks.
enum class Read { native, permute, grouped, interleaved };

template<Read mode, int blocks, int tile>
constexpr int panel_warps = tile == 16 && blocks && mode != Read::permute ? 8 : warps;

template<Packing pack, int tile, int channels, bool guided = false, Read mode = Read::native,
         int fixed_blocks = 0, int pitch = ternary::bytes(pack)>
__global__ void project(const u8* weights, const float* x, float* out, int blocks,
                        int rows, int n, const float* previous) {
    constexpr int width = panel_warps<mode, fixed_blocks, tile>;
    constexpr bool stage = width == 8;
    const int row = (blockIdx.x * width + threadIdx.y) * channels, lane = threadIdx.x;
    if (row >= rows) return;
    if constexpr (fixed_blocks) blocks = fixed_blocks;
    const int begin = blockIdx.y * tile;
    // The full-width path shifts its last tile back into the input and
    // only stores rows from begin onward, avoiding per-load masks.
    const int first = fixed_blocks ? min(begin, n - tile) : begin;
    const int count = min(tile, n - first);
    const int cols = blocks * 128;
    int id[channels];
    #pragma unroll
    for (int c = 0; c < channels; ++c)
        id[c] = guided ? draft_id(row + c, previous, out) : row + c;
    x += first * cols + 4 * lane;
    // Eight warps use the same activation tile. Stage the next two K
    // blocks in a four-slot ring. A free slot separates DMA from the last
    // consumers, so each block needs just the ready barrier.
    __shared__ float4 ring[stage ? 4 * tile * 32 : 1];
    [[maybe_unused]] auto prefetch = [&](int k) {
        if (k < blocks) {
            #pragma unroll
            for (int t = 0; t < tile; t += width) {
                const int token = t + threadIdx.y;
                auto* to = ring + ((k % 4) * tile + token) * 32 + lane;
                __pipeline_memcpy_async(to, x + token * cols + k * 128, sizeof(float4));
            }
        }
        __pipeline_commit();
    };
    if constexpr (stage) {
        prefetch(0);
        prefetch(1);
    }
    float accum[channels][tile] = {};
    constexpr int group = mode == Read::native ? 1 : 4;
    constexpr bool compressed = mode == Read::permute || mode == Read::grouped;
    constexpr int sections = mode == Read::grouped ? 2 : 1;
    constexpr int unroll = group == 1 || (mode == Read::permute && tile <= 2) ? 2 : 1;
    #pragma unroll unroll
    for (int b = 0; b < blocks; b += group * sections) {
        [[maybe_unused]] unsigned codes[sections][channels];
        [[maybe_unused]] uint2 scales[channels];
        if constexpr (mode == Read::interleaved) {
            const auto* words = reinterpret_cast<const unsigned*>(weights);
            const auto* scale_plane = reinterpret_cast<const uint2*>(words + rows * blocks * 8);
            #pragma unroll
            for (int c = 0; c < channels; ++c) {
                const int i = (id[c] * blocks + b) / 4;
                codes[0][c] = words[i * 32 + lane];
                scales[c] = scale_plane[i];
            }
        } else if constexpr (mode == Read::grouped) {
            static_assert(channels % 2 == 0);
            const auto* words = reinterpret_cast<const uint4*>(weights);
            #pragma unroll
            for (int c = 0; c < channels; c += 2) {
                const int index = id[c] * (blocks / 8) + b / 4;
                const auto v = words[index * 14 + min(lane, 27)];
                codes[0][c] = v.x; codes[0][c + 1] = v.y;
                codes[1][c] = v.z; codes[1][c + 1] = v.w;
            }
        } else if constexpr (mode == Read::permute) {
            // One coalesced read of four native 28-byte blocks. Every
            // requested word (including each scale) is now in this warp.
            const auto* words = reinterpret_cast<const unsigned*>(weights);
            #pragma unroll
            for (int c = 0; c < channels; ++c)
                codes[0][c] = words[(id[c] * blocks + b) * 7 + min(lane, 27)];
        }
        #pragma unroll
        for (int part = 0; part < sections; ++part) {
            // Larger tiles already have enough independent FMAs. Decoding
            // one block at a time limits register pressure during prefill.
            constexpr int factor = tile >= 16 || (compressed && tile == 8) ? 1 : group;
            #pragma unroll factor
            for (int k = 0; k < group; ++k) {
                if constexpr (stage) prefetch(b + part * group + k + 2);
                float4 packed[channels];
                #pragma unroll
                for (int c = 0; c < channels; ++c) {
                    if constexpr (mode == Read::interleaved) {
                        const unsigned d = (k < 2 ? scales[c].x : scales[c].y) >> (16 * (k % 2));
                        packed[c] = scaled_trits((codes[0][c] >> (2 * k)) & 0x03030303u, d & 65535u);
                    } else if constexpr (compressed) {
                        const unsigned v = __shfl_sync(0xffffffffu, codes[part][c], 7 * k + ptq_column(lane));
                        const unsigned d = __shfl_sync(0xffffffffu, codes[part][c], 7 * k + 6) >> 16;
                        packed[c] = scaled_trits(ptq_codes(v, lane), d);
                    } else {
                        const auto* w = weights + (std::size_t(id[c]) * blocks + b) * pitch;
                        packed[c] = decode<pack>(w, lane);
                    }
                }
                if constexpr (stage) {
                    __pipeline_wait_prior(2);
                    __syncthreads();
                }
                #pragma unroll
                for (int t = 0; t < tile; ++t) {
                    // Short, incomplete tiles duplicate row zero for inactive lanes.
                    constexpr bool full = fixed_blocks || (mode != Read::native && tile <= 5);
                    const int input = full || t < count ? t : 0;
                    const auto v = stage ? ring[(k * tile + t) * 32 + lane] :
                        *reinterpret_cast<const float4*>(x + input * cols + (b + part * group + k) * 128);
                    #pragma unroll
                    for (int c = 0; c < channels; ++c) {
                        float& z = accum[c][t];
                        z = fmaf(packed[c].x, v.x, z);
                        z = fmaf(packed[c].y, v.y, z);
                        z = fmaf(packed[c].z, v.z, z);
                        z = fmaf(packed[c].w, v.w, z);
                    }
                }
            }
        }
    }
    if constexpr (fixed_blocks && tile != 16) {
        static_assert(!guided && tile <= 8);
        short_store(accum, lane, out + row, rows);
    } else if constexpr (tile == 16 && channels == 4 && !guided) {
        // Transpose the partial sums inside the warp. The 32 lanes now
        // write different outputs in the same FP32 reduction order.
        #pragma unroll
        for (int base = 0; base < tile; base += 8) {
            float v[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = accum[i % 4][base + i / 4];
            reduce_outputs<32>(v, lane);
            const int t = first + base + lane / 4;
            if (fixed_blocks ? t >= begin : t < n) out[t * rows + row + lane % 4] = v[0];
        }
    } else {
        #pragma unroll
        for (int c = 0; c < channels; ++c) {
            #pragma unroll
            for (int t = 0; t < tile; ++t) {
                float sum = accum[c][t];
                #pragma unroll
                for (int s = 16; s; s /= 2) sum += __shfl_down_sync(0xffffffffu, sum, s);
                if (!lane && t < count) out[(first + t) * rows + id[c]] = sum;
            }
        }
    }
}

template<Packing pack, int tile, int channels, Read mode = Read::native, int fixed_blocks = 0>
void launch(const u8* w, const float* x, float* y, int blocks, int rows, int n,
            cudaStream_t stream) {
    constexpr int width = panel_warps<mode, fixed_blocks, tile>;
    constexpr int group = width * channels;
    const dim3 grid((rows + group - 1) / group, (n + tile - 1) / tile);
    project<pack, tile, channels, false, mode, fixed_blocks><<<grid, dim3(32, width), 0, stream>>>(
        w, x, y, blocks, rows, n, nullptr);
}

// Only the larger PTQ panels on SM89 use this schedule. Query the
// current device so a thread can switch between models on different GPUs.
bool ada_panels() {
    int device, major, minor;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    return major == 8 && minor == 9;
}

template<Read mode>
void grouped(const u8* w, const float* x, float* y, int blocks, int rows, int n, cudaStream_t s) {
    constexpr auto p = Packing::PTQ1_0;
    constexpr int single = mode == Read::interleaved ? 1 : 2;
    if (mode != Read::interleaved && n == 5 && rows < 16384)
        return launch<p, 5, 2, mode>(w, x, y, blocks, rows, n, s);
    if (n == 4 && rows < 16384)
        return launch<p, 4, 2, mode>(w, x, y, blocks, rows, n, s);
    switch (n) {
        case 1: return launch<p, 1, single, mode>(w, x, y, blocks, rows, n, s);
        case 2: return launch<p, 2, 2, mode>(w, x, y, blocks, rows, n, s);
        case 3: return launch<p, 3, 2, mode>(w, x, y, blocks, rows, n, s);
        case 4: return launch<p, 4, 4, mode>(w, x, y, blocks, rows, n, s);
        case 5: return launch<p, 5, 4, mode>(w, x, y, blocks, rows, n, s);
    }
    if (mode == Read::interleaved && n <= 8 && rows < 16384)
        return launch<p, 8, 2, mode>(w, x, y, blocks, rows, n, s);
    if (n <= 8) return launch<p, 8, 4, mode>(w, x, y, blocks, rows, n, s);
    // 2B and 27B use 2048, 5120, 6144 and 17408 input columns. Static strides let
    // the compiler issue the tile loads directly from a shared base.
    if (n >= 16 && rows % 32 == 0 && ada_panels()) {
        switch (blocks) {
            case 16:
                if constexpr (mode == Read::permute)
                    return launch<p, 16, 4, mode, 16>(w, x, y, blocks, rows, n, s);
                break;
            case 40: return launch<p, 16, 4, mode, 40>(w, x, y, blocks, rows, n, s);
            case 48: return launch<p, 16, 4, mode, 48>(w, x, y, blocks, rows, n, s);
            case 136: return launch<p, 16, 4, mode, 136>(w, x, y, blocks, rows, n, s);
        }
    }
    launch<p, 16, 4, mode>(w, x, y, blocks, rows, n, s);
}

// Avoid duplicate activation rows for short verification. Narrow output
// projections need extra independent warps with the expanded layout.
template<Read mode, int blocks>
void short_panel(const u8* w, const float* x, float* y, int rows, int n, cudaStream_t s) {
    constexpr auto p = Packing::PTQ1_0;
    constexpr int three = mode == Read::grouped && blocks == 136 ? 4 : 2;
    constexpr int four = mode == Read::interleaved ? 2 : 4;
    if (n == 3) return launch<p, 3, three, mode, blocks>(w, x, y, blocks, rows, n, s);
    if (n == 4) return launch<p, 4, four, mode, blocks>(w, x, y, blocks, rows, n, s);
    if constexpr (mode == Read::permute)
        if (n == 2) return launch<p, 2, 4, mode, blocks>(w, x, y, blocks, rows, n, s);
    if constexpr (mode != Read::interleaved) {
        if (n == 5) return launch<p, 5, 4, mode, blocks>(w, x, y, blocks, rows, n, s);
        if (n == 8) return launch<p, 8, 4, mode, blocks>(w, x, y, blocks, rows, n, s);
    }
    grouped<mode>(w, x, y, blocks, rows, n, s);
}

template<Packing pack>
void multiply(const u8* w, const float* x, float* y, int blocks, int rows, int n,
              cudaStream_t stream) {
    if (n == 1) {
        // Sharing an activation across two channels pays off only with
        // enough independent outputs to fill the device.
        if (rows >= 8192 && !(rows % 2))
            return launch<pack, 1, 2>(w, x, y, blocks, rows, n, stream);
        return launch<pack, 1, 1>(w, x, y, blocks, rows, n, stream);
    }
    if (rows % 4) return launch<pack, 4, 1>(w, x, y, blocks, rows, n, stream);
    // Two rows fit two channels per warp. Larger batches amortize the
    // decoder over four channels without starving the narrow projections.
    if (n == 2) return launch<pack, 2, 2>(w, x, y, blocks, rows, n, stream);
    if (n <= 4) return launch<pack, 4, 4>(w, x, y, blocks, rows, n, stream);
    if (n <= 8) return launch<pack, 8, 4>(w, x, y, blocks, rows, n, stream);
    launch<pack, 16, 4>(w, x, y, blocks, rows, n, stream);
}
} // namespace

void ternary_rotate(const float* x, const std::int32_t* signs, float* out, int cols,
                    int block, bool inverse, cudaStream_t stream, int n) {
    if (block < 32 || block > 1024 || (block & (block - 1)) || cols % block)
        throw std::invalid_argument("invalid CUDA Hadamard geometry");
    rotate<<<dim3(cols / block, n), block, 2 * block * sizeof(float), stream>>>(
        x, signs, out, 1.f / std::sqrt(float(block)), inverse);
}

void ternary_swiglu(const float* gate_up, const std::int32_t* signs, float* out, int cols,
                    int block, cudaStream_t stream, int n) {
    rotate<true><<<dim3(cols / block, n), block, 2 * block * sizeof(float), stream>>>(
        gate_up, signs, out, 1.f / std::sqrt(float(block)), false);
}

void ternary_rows(Packing pack, const void* weights, const int* ids, float* out,
                  int cols, int n, cudaStream_t stream) {
    const int blocks = cols / ternary::width;
    const dim3 grid((blocks + warps - 1) / warps, n);
    const auto* w = static_cast<const u8*>(weights);
    if (pack == Packing::PTQ1_0)
        gather<Packing::PTQ1_0><<<grid, dim3(32, warps), 0, stream>>>(w, ids, out, blocks);
    else
        gather<Packing::Q2_0><<<grid, dim3(32, warps), 0, stream>>>(w, ids, out, blocks);
}

void ternary_project(Packing pack, const void* weights, const float* rotated,
                     float* out, int cols, int rows, cudaStream_t stream, int n,
                     TernaryLayout layout, bool short_tiles) {
    if (cols % ternary::width) throw std::invalid_argument("partial ternary block");
    const int blocks = cols / ternary::width;
    const auto* w = static_cast<const u8*>(weights);
    if (layout == TernaryLayout::five)
        return launch_five(w, rotated, out, cols, rows, n, stream);
    if (short_tiles && n <= 8 && pack == Packing::PTQ1_0 && rows % 4 == 0) {
        if (layout == TernaryLayout::native && blocks == 40)
            return short_panel<Read::permute, 40>(w, rotated, out, rows, n, stream);
        if (layout == TernaryLayout::grouped) {
            if (blocks == 48) return short_panel<Read::grouped, 48>(w, rotated, out, rows, n, stream);
            if (blocks == 136) return short_panel<Read::grouped, 136>(w, rotated, out, rows, n, stream);
        }
        if (layout == TernaryLayout::expanded) {
            if (blocks == 48) return short_panel<Read::interleaved, 48>(w, rotated, out, rows, n, stream);
            if (blocks == 136) return short_panel<Read::interleaved, 136>(w, rotated, out, rows, n, stream);
        }
    }
    if (layout == TernaryLayout::grouped)
        return grouped<Read::grouped>(w, rotated, out, blocks, rows, n, stream);
    if (layout == TernaryLayout::expanded)
        return grouped<Read::interleaved>(w, rotated, out, blocks, rows, n, stream);
    if (pack == Packing::PTQ1_0 && !(blocks % 4) && !(rows % 4) &&
        ((cols >= 5120 && rows >= 5120) || (n >= 16 && rows >= 2048 && (blocks == 16 || blocks == 48))))
        return grouped<Read::permute>(w, rotated, out, blocks, rows, n, stream);
    if (pack == Packing::PTQ1_0)
        multiply<Packing::PTQ1_0>(w, rotated, out, blocks, rows, n, stream);
    else
        multiply<Packing::Q2_0>(w, rotated, out, blocks, rows, n, stream);
}

void ternary_group(const void* ptq, void* dst, int blocks, int rows, cudaStream_t stream) {
    const int count = rows * blocks / 16;
    group_words<<<(count + warps - 1) / warps, dim3(32, warps), 0, stream>>>(
        static_cast<const unsigned*>(ptq), static_cast<uint4*>(dst), blocks, count);
}

void ternary_pack_five(const void* ptq, void* dst, int rows, cudaStream_t stream) {
    pack_five<<<rows / 2, dim3(32, radix_groups), 0, stream>>>(
        static_cast<const unsigned*>(ptq), static_cast<Five*>(dst));
}

void ternary_interleave(const void* ptq, void* codes, void* scales, int groups, cudaStream_t stream) {
    interleave<<<(groups + warps - 1) / warps, dim3(32, warps), 0, stream>>>(
        static_cast<const u8*>(ptq), static_cast<unsigned*>(codes), static_cast<unsigned*>(scales), groups);
}

void ternary_draft(Packing pack, const void* weights, const float* rotated,
                   float* out, const float* previous, cudaStream_t stream) {
    constexpr int cols = 5120, blocks = cols / ternary::width;
    if (pack != Packing::PTQ1_0)
        return ternary_project(pack, weights, rotated, out, cols, draft_vocab, stream);
    static_assert(draft_rows % (warps * 2) == 0);
    project<Packing::PTQ1_0, 1, 2, true><<<draft_rows / (warps * 2), dim3(32, warps), 0, stream>>>(
        static_cast<const u8*>(weights), rotated, out, blocks, draft_rows, 1, previous);
}

} // namespace ae::cuda
