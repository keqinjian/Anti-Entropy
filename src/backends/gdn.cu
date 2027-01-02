#include "backends/kernel_params.cuh"
#include "gdn.cuh"
#include "memory.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <type_traits>

namespace ae::cuda {
namespace {

constexpr int width = 128, groups = 16;
constexpr int warps = 8, tile = 2 * warps;
constexpr float epsilon = 1e-6f;

__device__ __forceinline__ float sum(float x) {
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

// First fold the high bit of two reductions in one exchange. The lower
// half-warp finishes row a, the upper finishes row b, both in FP32 order.
__device__ __forceinline__ float paired_sum(float a, float b) {
    const bool odd = (threadIdx.x & 16) != 0;
    float keep = odd ? b : a;
    const float share = odd ? a : b;
    keep += __shfl_xor_sync(0xffffffffu, share, 16);
    #pragma unroll
    for (int mask = 8; mask; mask >>= 1) keep += __shfl_xor_sync(0xffffffffu, keep, mask);
    return keep;
}

__device__ __forceinline__ float total(const float* parts) {
    return (parts[0] + parts[1]) + (parts[2] + parts[3]);
}

template<int Heads, bool Silu>
struct Layout {
    static constexpr int heads = Heads, values = heads * width;
    static constexpr int channels = 2 * groups * width + values;
    static constexpr int input_width = channels + values;
    static constexpr bool silu = Silu;

    // Keep state, convolution and gates in the file's tiled V order.
    // Bonsai 27B's ssm_out was folded in grouped order before rotation.
    static __device__ __forceinline__ int output_row(int i) {
        if constexpr (Silu && Heads > groups) {
            const int h = i / width;
            return (h % groups * (Heads / groups) + h / groups) * width + i % width;
        }
        return i;
    }
};
using Qwen4 = Layout<32, false>;
using Qwen35 = Layout<16, true>;
using Bonsai27 = Layout<48, true>;
using Flash = Layout<48, false>;

// The convolution advances locally. The global three-row history stays
// read-only until all tiles have consumed the complete sequence.
template<int channels>
struct Channel {
    float h0, h1, h2;
    float4 w;
    __device__ void init(int c, const float* history, const float* weights) {
        h0 = history[c];
        h1 = history[c + channels];
        h2 = history[c + 2 * channels];
        w = reinterpret_cast<const float4*>(weights)[c];
    }

    __device__ float next(float x) {
        float a = h0 * w.x;
        a = fmaf(h1, w.y, a);
        a = fmaf(h2, w.z, a);
        a = fmaf(x, w.w, a);
        h0 = h1;
        h1 = h2;
        h2 = x;
        return a / (1.f + expf(-a));
    }
};

struct Sequence {
    float* history;
    float* state;
};

// The z axis selects a sequence. The y axis in finish remains the
// token index within that sequence, including the final history update.
__device__ __forceinline__ Sequence select(Sequence one) { return one; }
__device__ __forceinline__ Sequence select(const GdnLanes& lanes) {
    return {lanes.history[blockIdx.z], lanes.state[blockIdx.z]};
}

// After consuming a pair's convolution input, reuse it for a copy of
// key, delta and decay. The next verification writes fresh factors into
// their normal fields before finish replaces this copy.
constexpr int pair_delta = groups * width, pair_decay = pair_delta + Qwen4::values;
static_assert(pair_decay + Qwen4::heads <= Qwen4::channels);

template<class Shape>
struct Verification {
    using Record = GdnRecord<Shape::heads>;
    GdnLanes lanes;
    Record* updates;
    const int* mask = nullptr;
    __device__ Record& update(int step, int steps) const {
        return updates[blockIdx.z * (steps - 1) + step - 1];
    }
};

template<class Shape>
__device__ __forceinline__ Sequence select(const Verification<Shape>& memory) {
    return select(memory.lanes);
}

struct Indexed {
    Sequence first;
    const int* slots;
    std::size_t stride;
};

__device__ __forceinline__ Sequence select(Indexed memory) {
    const auto offset = memory.slots[blockIdx.z] * memory.stride;
    return {memory.first.history + offset, memory.first.state + offset};
}

// One warp owns two complete state rows. Read once per contiguous sequence,
// keep all 256 values in registers and commit only the final rows.
template<bool single, class Shape, int resume, class Memory>
__global__ void recur(const float* x, const float* ba, const float* conv,
                      const float* decay_w, const float* bias, const AE_GRID_CONSTANT Memory memory,
                      float* out, int n) {
    constexpr int heads = Shape::heads, values = Shape::values, input_width = Shape::input_width;
    const Sequence seq = select(memory);
    const float* history = seq.history;
    const int start = blockIdx.z * n;
    x += start * input_width;
    ba += start * 2 * heads;
    out += start * values;
    __shared__ float qk[2 * width], parts[warps], v[tile], beta, decay;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int base = blockIdx.x * tile, head = base / width;
    const int group = head % groups + (t / width) * groups;
    const int cq = group * width + t % width, cv = 2 * groups * width + base + t;
    Channel<Shape::channels> qkc, vc;
    qkc.init(cq, history, conv);
    if (t < tile) vc.init(cv, history, conv);

    float* row = seq.state + (base + warp) * width + lane;
    float cells[2][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) cells[r][j] = row[r * warps * width + j * 32];
    }
    if constexpr (resume != 0) {
        const int count = resume == 1 ? ((*memory.mask >> blockIdx.z) & 1) : *memory.mask;
        for (int r0 = 0; r0 < count; ++r0) {
            const float* prior = memory.updates[resume == 1 ? blockIdx.z : r0].input;
            const float d = prior[pair_decay + head];
            float k[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) k[j] = prior[head % groups * width + lane + j * 32];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float delta = prior[pair_delta + base + warp + r * warps];
                #pragma unroll
                for (int j = 0; j < 4; ++j) cells[r][j] = fmaf(k[j], delta, d * cells[r][j]);
            }
        }
    }
    for (int step = 0; step < (single ? 1 : n); ++step) {
        const float a = qkc.next(x[cq]);
        const float part = sum(a * a);
        if (!single && step) __syncthreads();
        qk[t] = a;
        if (!lane) parts[warp] = part;
        if (t < tile) v[t] = vc.next(x[cv]);
        if (t == 32) beta = 1.f / (1.f + expf(-ba[head]));
        if (t == 64) {
            const float alpha = ba[heads + head] + bias[head];
            decay = expf(decay_w[head] * (alpha > 20.f ? alpha : log1pf(expf(alpha))));
        }
        __syncthreads();
        const float iq = rsqrtf(total(parts) + epsilon);
        const float ik = rsqrtf(total(parts + 4) + epsilon);
        float q[4], k[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[j] = qk[lane + j * 32] * iq;
            k[j] = qk[width + lane + j * 32] * ik;
        }
        float p[2] = {}, y[2] = {};
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            #pragma unroll
            for (int j = 0; j < 4; ++j) p[r] = fmaf(k[j], cells[r][j], p[r]);
        const int i = warp + (lane / 16) * warps;
        const float delta = (v[i] - decay * paired_sum(p[0], p[1])) * beta;
        if constexpr (std::is_same_v<Memory, Verification<Shape>>) {
            if (step) {
                auto& rec = memory.update(step, n);
                if (!(lane % 16)) rec.delta[base + i] = delta;
                if (!(base % width) && !warp) {
                    if (!lane) rec.decay[head] = decay;
                    if (head < groups) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) rec.key[head * width + lane + j * 32] = k[j];
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float d = __shfl_sync(0xffffffffu, delta, 16 * r);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                cells[r][j] = fmaf(k[j], d, decay * cells[r][j]);
                if constexpr (std::is_same_v<Memory, Verification<Shape>>) {
                    if (!step) row[r * warps * width + j * 32] = cells[r][j];
                }
                y[r] = fmaf(cells[r][j], q[j], y[r]);
            }
        }
        const float z = paired_sum(y[0], y[1]);
        if (!(lane % 16)) out[Shape::output_row(base + i)] = z * rsqrtf(float(width));
        x += input_width;
        out += values;
        ba += heads * 2;
    }
    if constexpr (!std::is_same_v<Memory, Verification<Shape>>) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) row[r * warps * width + j * 32] = cells[r][j];
        }
    }
}

template<class Shape, class Memory>
__global__ void finish(const float* x, const float* norm, const AE_GRID_CONSTANT Memory memory,
                       float* out, __half* packed) {
    constexpr int values = Shape::values, input_width = Shape::input_width, channels = Shape::channels;
    float* history = select(memory).history;
    __shared__ float parts[4];
    const int t = threadIdx.x, i = blockIdx.x * width + t;
    const int step = blockIdx.y, index = blockIdx.z * gridDim.y + step;
    out += index * values;
    x += index * input_width;
    const int dest = Shape::output_row(i);
    const float y = out[dest];
    const float part = sum(y * y);
    if (t % 32 == 0) parts[t / 32] = part;
    if constexpr (std::is_same_v<Memory, Verification<Shape>>) {
        #pragma unroll
        for (int c = i; c < channels; c += values) {
            if (step) {
                memory.update(step, gridDim.y).input[c] = x[c];
            } else {
                history[c] = history[c + channels];
                history[c + channels] = history[c + 2 * channels];
                history[c + 2 * channels] = x[c];
            }
        }
    } else if (step + 1 == gridDim.y) {
        #pragma unroll
        for (int c = i; c < channels; c += values) {
            history[c] = step >= 2 ? x[c - 2 * input_width] : history[c + (step+1) * channels];
            history[c + channels] = step >= 1 ? x[c - input_width] : history[c + 2 * channels];
            history[c + 2 * channels] = x[c];
        }
    }
    __syncthreads();
    const float inv = rsqrtf(total(parts) / width + epsilon);
    const float z = x[channels + i], val = y * inv * norm[t];
    const float gate = 1.f + expf(-z);
    const float result = Shape::silu ? val * (z / gate) : val / gate;
    if (packed) packed[index * values + dest] = __float2half_rn(result);
    else out[dest] = result;
}

// One launch covers all layers and accepted draft lengths. The recurrence
// state is contiguous after the three history rows of each layer.
template<class Shape, bool matrix_only = false, bool dynamic = false>
__global__ void commit_updates(const AE_GRID_CONSTANT GdnPrefix prefix,
                               const GdnRecord<Shape::heads>* updates, int steps, const int* pending = nullptr) {
    constexpr int channels = Shape::channels, cells = Shape::values * width;
    const int id = blockIdx.z, count = dynamic ? *pending : prefix.accepted[id];
    if (!count) return;
    const int layer = blockIdx.y;
    updates += (layer * gridDim.z + id) * (steps - 1);
    float* history = prefix.history[id] + layer * (3 * channels + cells);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = 4 * i / width, head = v / width;
    auto& cell = reinterpret_cast<float4*>(history + 3 * channels)[i];
    auto a = cell;
    for (int t = 0; t < count; ++t) {
        const auto& rec = updates[t];
        const auto key = reinterpret_cast<const float4*>(rec.key)[head % groups * (width / 4) + i % (width / 4)];
        const float delta = rec.delta[v], decay = rec.decay[head];
        a.x = fmaf(key.x, delta, decay * a.x);
        a.y = fmaf(key.y, delta, decay * a.y);
        a.z = fmaf(key.z, delta, decay * a.z);
        a.w = fmaf(key.w, delta, decay * a.w);
    }
    cell = a;
    if (!matrix_only && i < channels) {
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int j = count + t - 3;
            history[t * channels + i] = j >= 0 ? updates[j].input[i] : history[(count + t) * channels + i];
        }
    }
}

// Each thread consumes its sample before recycling the same element.
// The original factors remain available for a matrix-only drain.
__global__ void defer_pair(const AE_GRID_CONSTANT GdnPrefix prefix, GdnUpdate* updates) {
    constexpr int channels = Qwen4::channels;
    const int id = blockIdx.z, layer = blockIdx.y;
    if (!prefix.accepted[id]) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float* history = prefix.history[id] + layer * (3 * channels + Qwen4::values * width);
    auto& rec = updates[layer * gridDim.z + id];
    history[i] = history[i + channels];
    history[i + channels] = history[i + 2 * channels];
    history[i + 2 * channels] = rec.input[i];
    if (i < pair_delta) rec.input[i] = rec.key[i];
    else if (i < pair_decay) rec.input[i] = rec.delta[i - pair_delta];
    else if (i < pair_decay + Qwen4::heads) rec.input[i] = rec.decay[i - pair_decay];
}

// History and factors for one channel have the same owner. Consume the
// accepted convolution inputs first, then reuse them for the next recur.
__global__ void defer_window(float* history, GdnCarry carry, int count) {
    constexpr int channels = Qwen4::channels;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i && !blockIdx.y) *carry.pending = count;
    auto* updates = carry.records + blockIdx.y * carry.pitch;
    history += blockIdx.y * (3 * channels + Qwen4::values * width);
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        const int j = count + t - 3;
        history[t * channels + i] = j >= 0 ? updates[j].input[i] : history[(count + t) * channels + i];
    }
    for (int t = 0; t < count; ++t) {
        auto& rec = updates[t];
        if (i < pair_delta) rec.input[i] = rec.key[i];
        else if (i < pair_decay) rec.input[i] = rec.delta[i - pair_delta];
        else if (i < pair_decay + Qwen4::heads) rec.input[i] = rec.decay[i - pair_decay];
    }
}

// A group shares one normalized Q/K pair across all value heads.
// Prepare convolution and gates once, then reuse them across state rows.
template<class Shape>
struct alignas(128) GroupStep {
    static constexpr int sides = Shape::heads / groups;
    float4 q[32], k[32];
    float v[sides][width];
    float2 gates[sides];
};
static_assert(sizeof(GroupStep<Qwen35>) * groups == gdn_compact_prefill_floats * sizeof(float));
static_assert(sizeof(GroupStep<Qwen4>) * groups == gdn_prefill_floats * sizeof(float));
static_assert(sizeof(GroupStep<Flash>) * groups == gdn_flash_prefill_floats * sizeof(float));

template<class Shape>
__device__ __forceinline__ float convolve(const float* x, const float* history,
                                          const float* weights, int i, int c) {
    constexpr int stride = Shape::input_width, channels = Shape::channels;
    Channel<channels> a;
    a.h0 = i >= 3 ? x[(i - 3) * stride + c] : history[i * channels + c];
    a.h1 = i >= 2 ? x[(i - 2) * stride + c] : history[(i + 1) * channels + c];
    a.h2 = i >= 1 ? x[(i - 1) * stride + c] : history[(i + 2) * channels + c];
    a.w = reinterpret_cast<const float4*>(weights)[c];
    return a.next(x[i * stride + c]);
}

template<class Shape>
__device__ __forceinline__ float2 gates(const float* ba, const float* decay, const float* bias, int h) {
    const float beta = 1.f / (1.f + expf(-ba[h]));
    const float alpha = ba[Shape::heads + h] + bias[h];
    const float d = expf(decay[h] * (alpha > 20.f ? alpha : log1pf(expf(alpha))));
    return make_float2(beta, d);
}

// Each CTA follows one Q, K or V head through eight adjacent positions.
// Retain the four coefficients and the sliding history in registers.
constexpr int span = 8;
template<class Shape>
__global__ void prepare_span(const float* __restrict__ x, const float* __restrict__ ba,
                             const float* __restrict__ conv, const float* __restrict__ decay,
                             const float* __restrict__ bias, const float* __restrict__ history,
                             GroupStep<Shape>* __restrict__ workspace) {
    constexpr int stride = Shape::input_width;
    const int first = blockIdx.y * span, g = blockIdx.x % groups, part = blockIdx.x / groups;
    const int t = threadIdx.x, lane = t % 32, c = blockIdx.x * width + t;
    Channel<Shape::channels> a;
    if (!first) a.init(c, history, conv);
    else {
        a.h0 = x[(first - 3) * stride + c];
        a.h1 = x[(first - 2) * stride + c];
        a.h2 = x[(first - 1) * stride + c];
        a.w = reinterpret_cast<const float4*>(conv)[c];
    }
    auto* rows = workspace + g * (gridDim.y * span) + first;
    float values[span];
    #pragma unroll
    for (int i = 0; i < span; ++i) values[i] = a.next(x[(first + i) * stride + c]);
    if (part >= 2) {
        #pragma unroll
        for (int i = 0; i < span; ++i) rows[i].v[part - 2][t] = values[i];
        if (t < span) {
            const int h = g + (part - 2) * groups;
            rows[t].gates[part - 2] = gates<Shape>(ba + (first + t) * 2 * Shape::heads, decay, bias, h);
        }
        return;
    }
    __shared__ float parts[span][4], data[span][width];
    #pragma unroll
    for (int i = 0; i < span; ++i) data[i][t] = values[i];
    #pragma unroll
    for (int i = 0; i < span; i += 2) {
        const float u = values[i], v = values[i + 1];
        const float sq = paired_sum(u * u, v * v);
        if (!(lane & 15)) parts[i + lane / 16][t / 32] = sq;
    }
    __syncthreads();
    #pragma unroll
    for (int i = t / 32; i < span; i += 4) {
        const float norm = rsqrtf(total(parts[i]) + epsilon);
        const float* v = data[i] + lane;
        auto* dst = part ? rows[i].k : rows[i].q;
        dst[lane] = make_float4(v[0] * norm, v[32] * norm, v[64] * norm, v[96] * norm);
    }
}

template<class Shape>
__global__ void prepare_groups(const float* x, const float* ba, const float* conv,
                               const float* decay, const float* bias, const float* history,
                               GroupStep<Shape>* workspace) {
    constexpr int plane = groups * width;
    const int i = blockIdx.y, g = blockIdx.x, t = threadIdx.x, lane = t % 32;
    const int c = g * width + t;
    auto& row = workspace[g * gridDim.y + i];
    __shared__ float qk[2][width], parts[8];
    const float q = convolve<Shape>(x, history, conv, i, c);
    const float k = convolve<Shape>(x, history, conv, i, c + plane);
    qk[0][t] = q;
    qk[1][t] = k;
    const float dot = paired_sum(q * q, k * k);
    if (!(lane & 15)) parts[t / 32 + (lane / 16) * 4] = dot;
    #pragma unroll
    for (int j = 0; j < GroupStep<Shape>::sides; ++j)
        row.v[j][t] = convolve<Shape>(x, history, conv, i, c + (2 + j) * plane);
    if (t < GroupStep<Shape>::sides) {
        const int h = g + t * groups;
        row.gates[t] = gates<Shape>(ba + i * 2 * Shape::heads, decay, bias, h);
    }
    __syncthreads();
    if (t < 64) {
        // Preserve the original four products in each lane's FP32 dot.
        const int part = t / 32;
        const float norm = rsqrtf(total(parts + 4 * part) + epsilon);
        const float* v = qk[part] + lane;
        const float4 vec = make_float4(v[0] * norm, v[32] * norm, v[64] * norm, v[96] * norm);
        if (part) row.k[lane] = vec;
        else row.q[lane] = vec;
    }
}

__device__ __forceinline__ float component(float4 x, int j) {
    return j == 0 ? x.x : j == 1 ? x.y : j == 2 ? x.z : x.w;
}

__device__ __forceinline__ float fold_rows(float (&x)[4]) {
    x[0] += __shfl_xor_sync(0xffffffffu, x[2], 16);
    x[1] += __shfl_xor_sync(0xffffffffu, x[3], 16);
    return x[0] + __shfl_xor_sync(0xffffffffu, x[1], 8);
}

// For a quartet, each eight-lane segment holds its own row first and
// the other rows in XOR order. The 16 and 8 exchanges fold those rows
// without changing the reduction tree of the individual FP32 dots.
template<int rows>
__device__ __forceinline__ float row_sum(float (&part)[rows]) {
    if constexpr (rows == 2) return paired_sum(part[0], part[1]);
    else {
        part[0] = fold_rows(part);
        #pragma unroll
        for (int d = 4; d; d >>= 1) part[0] += __shfl_xor_sync(0xffffffffu, part[0], d);
        return part[0];
    }
}

// After updating a row, dot it with this query and the next key together.
// Only complete convolution spans reach this loop.
template<class Shape>
__global__ void advance_span(const GroupStep<Shape>* __restrict__ steps, float* __restrict__ state,
                             float* __restrict__ out, int n) {
    const int lane = threadIdx.x, own = lane / 8;
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * 4;
    const int head = row / width, side = head / groups;
    steps += (head % groups) * n;
    state += row * width + lane;
    float cells[4][4], first[4] = {};
    float4 key = steps[0].k[lane];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            cells[r][j] = state[(own ^ r) * width + j * 32];
            first[r] = fmaf(component(key, j), cells[r][j], first[r]);
        }
    float prediction = row_sum(first);
    struct Input { float4 query, next; float2 gate; float value; };
    auto read = [&](int i) {
        const auto& step = steps[i];
        return Input{step.q[lane], steps[min(i + 1, n - 1)].k[lane],
                     step.gates[side], step.v[side][row % width + own]};
    };
#if __CUDA_ARCH__ >= 890
    constexpr bool pipeline = Shape::heads <= 32;
#else
    constexpr bool pipeline = false;
#endif
    constexpr int distance = 4, unroll = pipeline ? span : 4;
    static_assert(span % unroll == 0 && unroll % distance == 0);
    [[maybe_unused]] Input queued[distance];
    if constexpr (pipeline) {
        #pragma unroll
        for (int j = 0; j < distance; ++j) queued[j] = read(j);
    }
    for (int base = 0; base < n; base += unroll) {
        #pragma unroll
        for (int offset = 0; offset < unroll; ++offset) {
            const int i = base + offset;
            // Refill one register slot four steps ahead without crossing the tile.
            Input step;
            if constexpr (pipeline) {
                step = queued[offset % distance];
                queued[offset % distance] = read(min(i + distance, n - 1));
            } else step = read(i);
            const float4 q = step.query, k = key;
            key = step.next;
            const float2 gate = step.gate;
            const float v = step.value;
            const float delta = (v - gate.y * prediction) * gate.x;
            float p[4] = {}, y[4] = {};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                // The first lane of each group holds the prediction. Broadcast
                // its delta directly, avoiding a shuffle before computing delta.
                const float d = pipeline ? __shfl_sync(0xffffffffu, delta, (own ^ r) * 8)
                                         : (r ? __shfl_xor_sync(0xffffffffu, delta, r * 8) : delta);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    cells[r][j] = fmaf(component(k, j), d, gate.y * cells[r][j]);
                    y[r] = fmaf(cells[r][j], component(q, j), y[r]);
                    p[r] = fmaf(cells[r][j], component(key, j), p[r]);
                }
            }

            // Within each eight-lane group, lanes 0..3 finish the prediction
            // and 4..7 finish the output in the same 4, 2, 1 XOR order.
            const float a = fold_rows(y), b = fold_rows(p);
            const bool emit = (lane & 4) != 0;
            float z = (emit ? a : b) + __shfl_xor_sync(0xffffffffu, emit ? b : a, 4);
            z += __shfl_xor_sync(0xffffffffu, z, 2);
            z += __shfl_xor_sync(0xffffffffu, z, 1);
            prediction = pipeline ? z : __shfl_sync(0xffffffffu, z, lane & 24);
            if (lane % 8 == 4) out[i * Shape::values + Shape::output_row(row + own)] = z * rsqrtf(float(width));
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int j = 0; j < 4; ++j) state[(own ^ r) * width + j * 32] = cells[r][j];
}

template<class Shape>
constexpr int state_rows = std::is_same_v<Shape, Qwen4> ? 4 : 2;

template<class Shape>
__global__ void advance_groups(const GroupStep<Shape>* __restrict__ steps, float* __restrict__ state,
                               float* __restrict__ out, int n) {
    constexpr int rows = state_rows<Shape>, lanes = 32 / rows;
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * rows, lane = threadIdx.x;
    const int own = lane / lanes, order = rows == 4 ? own : 0;
    const int head = row / width, side = head / groups;
    steps += (head % groups) * n;
    state += row * width + lane;
    float cells[rows][4];
    #pragma unroll
    for (int r = 0; r < rows; ++r)
        #pragma unroll
        for (int j = 0; j < 4; ++j) cells[r][j] = state[(order ^ r) * width + j * 32];
    #pragma unroll 2
    for (int i = 0; i < n; ++i) {
        const auto& step = steps[i];
        const float4 qv = step.q[lane], kv = step.k[lane];
        const float q[] = {qv.x, qv.y, qv.z, qv.w};
        const float k[] = {kv.x, kv.y, kv.z, kv.w};
        const float2 gate = step.gates[side];
        const float v = step.v[side][row % width + own];
        float p[rows] = {}, y[rows] = {};
        #pragma unroll
        for (int r = 0; r < rows; ++r)
            #pragma unroll
            for (int j = 0; j < 4; ++j) p[r] = fmaf(k[j], cells[r][j], p[r]);

        const float delta = (v - gate.y * row_sum(p)) * gate.x;
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            const float d = rows == 4 ? (r ? __shfl_xor_sync(0xffffffffu, delta, r * lanes) : delta)
                                      : __shfl_sync(0xffffffffu, delta, r * lanes);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                cells[r][j] = fmaf(k[j], d, gate.y * cells[r][j]);
                y[r] = fmaf(cells[r][j], q[j], y[r]);
            }
        }

        const float z = row_sum(y);
        if (!(lane % lanes)) out[i * Shape::values + Shape::output_row(row + own)] = z * rsqrtf(float(width));
    }
    #pragma unroll
    for (int r = 0; r < rows; ++r)
        #pragma unroll
        for (int j = 0; j < 4; ++j) state[(order ^ r) * width + j * 32] = cells[r][j];
}

template<class Shape>
void grouped_gdn(const float* x, const float* ba, const float* conv, const float* decay,
                 const float* bias, const float* norm, float* history, float* state,
                 float* out, int n, cudaStream_t stream, float* scratch, __half* packed) {
    auto* prepared = reinterpret_cast<GroupStep<Shape>*>(scratch);
    auto prepare = [&] {
        prepare_groups<<<dim3(groups, n), width, 0, stream>>>(x, ba, conv, decay, bias, history, prepared);
    };
    auto advance = [&] {
        constexpr int blocks = Shape::values / (warps * state_rows<Shape>);
        advance_groups<<<blocks, dim3(32, warps), 0, stream>>>(prepared, state, out, n);
    };
    const bool complete = n >= 64 && n % span == 0;
    if (complete)
        prepare_span<<<dim3(Shape::channels / width, n / span), width, 0, stream>>>(
            x, ba, conv, decay, bias, history, prepared);
    else prepare();
    if (complete && n <= gdn_tile_rows) {
        constexpr int block_warps = 4, blocks = Shape::values / (block_warps * 4);
        advance_span<<<blocks, dim3(32, block_warps), 0, stream>>>(prepared, state, out, n);
    } else advance();
    finish<Shape><<<dim3(Shape::heads, n), width, 0, stream>>>(x, norm, Sequence{history, state}, out, packed);
}

// One scratch tile serves the whole sequence. Each finish writes the three
// history rows and recurrent matrix consumed by the next tile on this stream.
template<class Shape>
void prefill(const float* x, const float* ba, const float* conv, const float* decay,
             const float* bias, const float* norm, float* history, float* state,
             float* out, int n, cudaStream_t stream, float* scratch, int capacity, __half* packed = nullptr) {
    for (int first = 0; first < n;) {
        int rows = n - first;
        if (rows > capacity) rows = rows - capacity < capacity / 2 ? capacity / 2 : capacity;
        // Keep all but the last 8..15 positions eligible for span processing.
        if (rows >= 256 && rows <= gdn_tile_rows && rows % span)
            rows -= span + rows % span;
        grouped_gdn<Shape>(x + first * Shape::input_width, ba + first * (2 * Shape::heads),
                           conv, decay, bias, norm, history, state, out + first * Shape::values,
                           rows, stream, scratch, packed ? packed + first * Shape::values : nullptr);
        first += rows;
    }
}

#include "gdn_block.cuh"

template<bool single, class Shape = Qwen4, int resume = 0, class Memory>
void apply_gdn(const float* x, const float* ba, const float* conv, const float* decay,
               const float* bias, const float* norm, Memory memory, float* out,
               int steps, int lanes, cudaStream_t stream, __half* packed = nullptr) {
    recur<single, Shape, resume><<<dim3(Shape::values / tile, 1, lanes), warps * 32, 0, stream>>>(
        x, ba, conv, decay, bias, memory, out, steps);
    finish<Shape><<<dim3(Shape::heads, steps, lanes), width, 0, stream>>>(x, norm, memory, out, packed);
}

// Flash and Bonsai share the same Q/K groups. Only 48-head models
// record drafts, and only Bonsai supports slots in a contiguous arena.
template<class Shape>
void run_35(const float* x, const float* ba, const float* conv, const float* decay,
            const float* bias, const float* norm, float* history, float* state,
            float* out, int n, cudaStream_t stream, float* scratch, GdnUpdate35* proposals,
            const int* slots = nullptr, std::size_t stride = 0) {
    const Sequence seq{history, state};
    if constexpr (Shape::heads == 48) {
        if (proposals)
            return apply_gdn<false, Shape>(x, ba, conv, decay, bias, norm,
                Verification<Shape>{{{history}, {state}}, proposals}, out, n, 1, stream);
    }
    if constexpr (!std::is_same_v<Shape, Flash>) {
        if (slots)
            return apply_gdn<true, Shape>(x, ba, conv, decay, bias, norm,
                                          Indexed{seq, slots, stride}, out, 1, n, stream);
    }
    if (n == 1)
        return apply_gdn<true, Shape>(x, ba, conv, decay, bias, norm, seq, out, n, 1, stream);
    if (scratch && n >= 8)
        return prefill<Shape>(x, ba, conv, decay, bias, norm, history, state, out, n,
                              stream, scratch, int(gdn_scratch_rows(n)));
    apply_gdn<false, Shape>(x, ba, conv, decay, bias, norm, seq, out, n, 1, stream);
}

} // namespace

void gdn(const float* qkvz, const float* beta_alpha, const float* conv_w,
         const float* decay_w, const float* dt_bias, const float* norm,
         float* history, float* state, float* out, cudaStream_t stream) {
    apply_gdn<true>(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm,
                    Sequence{history, state}, out, 1, 1, stream);
}

void gdn_batch(const float* qkvz, const float* beta_alpha, const float* conv_w,
               const float* decay_w, const float* dt_bias, const float* norm,
               float* history, float* state, float* out, int n, cudaStream_t stream,
               float* scratch) {
    gdn_prefill(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm, history, state, out,
                n, stream, scratch, int(gdn_scratch_rows(n)));
}

bool gdn_block_supported() {
    int device, major;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 8) return false;
    // A newer GPU may still be running code JIT-compiled from pre-Ampere PTX.
    cudaFuncAttributes attrs{};
    check(cudaFuncGetAttributes(&attrs, block_gdn::advance));
    return attrs.ptxVersion >= 80;
}

void gdn_prefill(const float* qkvz, const float* beta_alpha, const float* conv_w,
                 const float* decay_w, const float* dt_bias, const float* norm,
                 float* history, float* state, float* out, int n, cudaStream_t stream,
                 float* scratch, int capacity, void* half_out, bool block) {
    auto* packed = static_cast<__half*>(half_out);
    if (scratch && capacity > 0 && n >= 8) {
        if (block && packed && n >= 256)
            return block_gdn::run(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm, history, state,
                                  out, n, stream, scratch, capacity, packed);
        return prefill<Qwen4>(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm, history, state,
                              out, n, stream, scratch, capacity, packed);
    }
    apply_gdn<false>(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm,
                     Sequence{history, state}, out, n, 1, stream, packed);
}

void gdn_lanes(const float* qkvz, const float* beta_alpha, const float* conv_w,
               const float* decay_w, const float* dt_bias, const float* norm,
               GdnLanes lanes, float* out, int n, cudaStream_t stream) {
    if (n < 1 || n > 8) throw std::invalid_argument("GDN requires 1 to 8 lanes");
    apply_gdn<true>(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm,
                    lanes, out, 1, n, stream);
}

void gdn_verify(const float* qkvz, const float* beta_alpha, const float* conv_w,
                const float* decay_w, const float* dt_bias, const float* norm,
                GdnLanes lanes, float* out, int n, int steps, GdnUpdate* updates, cudaStream_t stream) {
    apply_gdn<false>(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm,
                     Verification<Qwen4>{lanes, updates}, out, steps, n, stream);
}

void gdn_resume(const float* qkvz, const float* beta_alpha, const float* conv_w,
                const float* decay_w, const float* dt_bias, const float* norm,
                GdnLanes lanes, float* out, int n, GdnUpdate* updates, const int* mask, cudaStream_t stream) {
    apply_gdn<false, Qwen4, true>(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm,
                                 Verification<Qwen4>{lanes, updates, mask}, out, 2, n, stream);
}

void gdn_defer(const GdnPrefix& prefix, GdnUpdate* updates, int layers, int n, cudaStream_t stream) {
    defer_pair<<<dim3(Qwen4::channels / 256, layers, n), 256, 0, stream>>>(prefix, updates);
}

void gdn_carry(const float* x, const float* ba, const float* conv, const float* decay,
               const float* bias, const float* norm, float* history, float* state,
               float* out, int steps, GdnCarry carry, cudaStream_t stream) {
    Verification<Qwen4> memory{{{history}, {state}}, carry.records, carry.pending};
    if (steps == 1)
        apply_gdn<true, Qwen4, 2>(x, ba, conv, decay, bias, norm, memory, out, steps, 1, stream);
    else
        apply_gdn<false, Qwen4, 2>(x, ba, conv, decay, bias, norm, memory, out, steps, 1, stream);
}

void gdn_defer_window(float* history, GdnCarry carry, int layers, int accepted, cudaStream_t stream) {
    if (accepted)
        defer_window<<<dim3(Qwen4::channels / 256, layers), 256, 0, stream>>>(history, carry, accepted);
    else check(cudaMemsetAsync(carry.pending, 0, sizeof(int), stream));
}

void gdn_drain_window(float* history, GdnCarry carry, int layers, cudaStream_t stream) {
    constexpr int blocks = Qwen4::values * width / (256 * 4);
    GdnPrefix prefix{};
    prefix.history[0] = history;
    commit_updates<Qwen4, true, true><<<dim3(blocks, layers), 256, 0, stream>>>(
        prefix, carry.records, carry.pitch + 1, carry.pending);
    check(cudaMemsetAsync(carry.pending, 0, sizeof(int), stream));
}

void gdn_drain(const GdnPrefix& prefix, const GdnUpdate* updates, int layers, int n, cudaStream_t stream) {
    constexpr int blocks = Qwen4::values * width / (256 * 4);
    commit_updates<Qwen4, true><<<dim3(blocks, layers, n), 256, 0, stream>>>(prefix, updates, 2);
}

void gdn_commit(const GdnPrefix& prefix, const GdnUpdate* updates, int layers, int n, int steps,
                cudaStream_t stream) {
    constexpr int blocks = Qwen4::values * width / (256 * 4);
    commit_updates<Qwen4><<<dim3(blocks, layers, n), 256, 0, stream>>>(prefix, updates, steps);
}

void gdn_commit(const GdnPrefix& prefix, const GdnUpdate35* updates, int layers, int n, int steps,
                cudaStream_t stream) {
    constexpr int blocks = Bonsai27::values * width / (256 * 4);
    commit_updates<Bonsai27><<<dim3(blocks, layers, n), 256, 0, stream>>>(prefix, updates, steps);
}

void gdn_35(const float* qkvz, const float* beta_alpha, const float* conv_w,
            const float* decay_w, const float* dt_bias, const float* norm,
            float* history, float* state, float* out, int n, cudaStream_t stream,
            const int* slots, std::size_t stride, int heads, float* scratch, GdnUpdate35* proposals) {
    const auto run = heads == Bonsai27::heads ? run_35<Bonsai27> : run_35<Qwen35>;
    run(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm, history, state,
        out, n, stream, scratch, proposals, slots, stride);
}

void gdn_flash(const float* qkvz, const float* beta_alpha, const float* conv_w,
               const float* decay_w, const float* dt_bias, const float* norm,
               float* history, float* state, float* out, int n, cudaStream_t stream,
               float* scratch) {
    gdn_flash(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm,
              history, state, out, n, stream, scratch, nullptr);
}

void gdn_flash(const float* qkvz, const float* beta_alpha, const float* conv_w,
               const float* decay_w, const float* dt_bias, const float* norm,
               float* history, float* state, float* out, int n, cudaStream_t stream,
               float* scratch, GdnUpdate35* proposals) {
    run_35<Flash>(qkvz, beta_alpha, conv_w, decay_w, dt_bias, norm,
                  history, state, out, n, stream, scratch, proposals);
}

} // namespace ae::cuda
