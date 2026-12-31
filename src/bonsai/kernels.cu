#include "kernels.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

namespace ae::bonsai::kernels {
namespace {

constexpr int threads = 256;
constexpr float eps = 1e-6f;

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}

template<int count>
__device__ __forceinline__ float block_sum(float x) {
    __shared__ float partial[count / 32];
    x = warp_sum(x);
    const int lane = threadIdx.x % 32;
    if (!lane) partial[threadIdx.x / 32] = x;
    __syncthreads();
    x = partial[lane % (count / 32)];
    #pragma unroll
    for (int d = count / 64; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}

template<int hidden>
__global__ void rms(float* h, const float* update, const float* gamma, float* out) {
    const int first = blockIdx.x * hidden + threadIdx.x;
    float row[hidden / threads], ss = 0;
    #pragma unroll
    for (int j = 0; j < hidden / threads; ++j) {
        const int i = first + j * threads;
        float v = h[i];
        if (update) {
            v += update[i];
            h[i] = v;
        }
        row[j] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum<threads>(ss) / hidden + eps);
    #pragma unroll
    for (int j = 0; j < hidden / threads; ++j)
        out[first + j * threads] = row[j] * inv * gamma[threadIdx.x + j * threads];
}

__device__ __forceinline__ int position(Sessions sessions, int row) {
    return sessions.slots ? sessions.positions[row] : sessions.positions[0] + row;
}

__device__ __forceinline__ std::size_t lane_offset(Sessions sessions, int row) {
    return sessions.slots ? sessions.stride * sessions.slots[row] : 0;
}

// In GGUF the Q projection interleaves a 256-wide query and its output
// gate. Only the first 64 coordinates of Q and K participate in RoPE.
template<int heads, int kv_heads>
__global__ void prepare(float* q, const float* kv, const float* qnorm,
                        const float* knorm, float* keys, float* values, Sessions sessions) {
    constexpr int kv_width = kv_heads * head_dim;
    constexpr int projection = 2 * (heads * head_dim + kv_width);
    const int row = blockIdx.y, head = blockIdx.x, pos = position(sessions, row);
    keys += lane_offset(sessions, row);
    values += lane_offset(sessions, row);
    const int lane = threadIdx.x % 32, i = threadIdx.x / 32 * 64 + lane;
    const bool key = head >= heads;
    const int offset = key ? (head - heads) * head_dim : head * (2 * head_dim);
    kv += row * projection;
    const float* src = (key ? kv : q + row * projection) + offset;
    float* dst = (key ? keys + pos * kv_width : q + row * projection) + offset;
    const auto* norm = key ? knorm : qnorm;
    if (key) {
        const float* v = kv + kv_width;
        const int from = offset + i, to = pos * kv_width + offset + i;
        values[to] = v[from];
        values[to + 32] = v[from + 32];
    }
    float a = src[i], b = src[i + 32];
    const float inv = rsqrtf(block_sum<head_dim / 2>(a * a + b * b) / head_dim + eps);
    a *= inv;
    b *= inv;
    a *= norm[i];
    b *= norm[i + 32];
    if (i < 32) {
        float s, c;
        sincosf(pos * powf(1e7f, -float(i) / 32), &s, &c);
        dst[i] = a * c - b * s;
        dst[i + 32] = a * s + b * c;
    } else {
        dst[i] = a;
        dst[i + 32] = b;
    }
}

struct Partial {
    float values[head_dim], peak, sum;
};
static_assert(sizeof(Partial) == (head_dim + 2) * sizeof(float));

// One CTA folds 128-token tiles of the same KV head for a group of
// queries. Each query keeps its own reduction order and online softmax.
template<int heads, int kv_heads, int group>
__global__ void attend(const float* q_gate, const float* keys, const float* values,
                       Sessions sessions, Partial* scratch, int start) {
    static_assert(heads % (kv_heads * group) == 0);
    constexpr int kv_width = kv_heads * head_dim;
    constexpr int projection = 2 * (heads * head_dim + kv_width);
    const int row = blockIdx.y, head = group * blockIdx.x, part = blockIdx.z;
    const int length = position(sessions, start + row) + 1;
    if (part * segment >= length) return;
    keys += lane_offset(sessions, start + row);
    values += lane_offset(sessions, start + row);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int index = row * heads + head, kv = (head / (heads / kv_heads)) * head_dim;
    const float* q = q_gate + (start + row) * projection + head * 2 * head_dim;
    __shared__ float weights[group][segment], peak[group], denom[group], rescale[group];
    float query[group][head_dim / 32];
    #pragma unroll
    for (int j = 0; j < group; ++j) {
        #pragma unroll
        for (int d = 0; d < head_dim / 32; ++d)
            query[j][d] = q[j * 2 * head_dim + lane + d * 32];
    }
    float acc[group] = {};
    for (int first = part * segment; first < length; first += segment * gridDim.z) {
        const int count = min(segment, length - first);
        if (first != part * segment) __syncthreads();
        for (int t = warp; t < count; t += threads / 32) {
            const auto* k = keys + (first + t) * kv_width + kv + lane;
            float z[group] = {};
            #pragma unroll
            for (int d = 0; d < head_dim / 32; ++d) {
                const float key = k[d * 32];
                #pragma unroll
                for (int j = 0; j < group; ++j)
                    z[j] = fmaf(query[j][d], key, z[j]);
            }
            #pragma unroll
            for (int j = 0; j < group; ++j) {
                z[j] = warp_sum(z[j]);
                if (!lane) weights[j][t] = z[j] * (1.f / 16.f);
            }
        }
        __syncthreads();
        if (warp < group) {
            float hi = first == part * segment ? -CUDART_INF_F : peak[warp];
            const float old = hi;
            for (int t = lane; t < count; t += 32) hi = fmaxf(hi, weights[warp][t]);
            #pragma unroll
            for (int d = 16; d; d >>= 1) hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, d));
            float sum = 0;
            for (int t = lane; t < count; t += 32) {
                weights[warp][t] = expf(weights[warp][t] - hi);
                sum += weights[warp][t];
            }
            sum = warp_sum(sum);
            if (!lane) {
                rescale[warp] = expf(old - hi);
                denom[warp] = first == part * segment ? sum : fmaf(denom[warp], rescale[warp], sum);
                peak[warp] = hi;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < group; ++j) acc[j] *= rescale[j];
        const auto* value = values + first * kv_width + kv + tid;
        #pragma unroll 8
        for (int t = 0; t < count; ++t) {
            const float v = value[t * kv_width];
            #pragma unroll
            for (int j = 0; j < group; ++j) acc[j] = fmaf(weights[j][t], v, acc[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < group; ++j) {
        auto& dst = scratch[(index + j) * gridDim.z + part];
        dst.values[tid] = acc[j];
        if (!tid) {
            dst.peak = peak[j];
            dst.sum = denom[j];
        }
    }
}

template<int heads, int kv_heads>
__global__ void merge(const Partial* scratch, const float* q_gate, Sessions sessions,
                      int parts, float* out, int start) {
    constexpr int width = heads * head_dim, projection = 2 * (width + kv_heads * head_dim);
    const int row = blockIdx.y, index = row * heads + blockIdx.x, tid = threadIdx.x;
    const int count = min(parts, (position(sessions, start + row) + segment) / segment);
    const auto* data = scratch + index * parts;
    __shared__ float weight[32], inv;
    if (tid < 32) {
        float value = tid < count ? data[tid].peak : -CUDART_INF_F;
        float hi = value;
        #pragma unroll
        for (int d = 16; d; d >>= 1) hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, d));
        const float w = expf(value - hi);
        weight[tid] = w;
        const float sum = warp_sum(tid < count ? w * data[tid].sum : 0.f);
        if (!tid) inv = 1.f / sum;
    }
    __syncthreads();
    float value = 0;
    for (int p = 0; p < count; ++p) value = fmaf(data[p].values[tid], weight[p], value);
    const float gate = q_gate[(start + row) * projection + blockIdx.x * 2 * head_dim + head_dim + tid];
    out[start * width + index * head_dim + tid] = value * inv / (1.f + expf(-gate));
}

template<int heads, int kv_heads>
void run_attention(float* qkv, const float* qnorm, const float* knorm, float* keys, float* values,
                   Sessions sessions, float* scratch, float* out, int parts, int n, cudaStream_t stream) {
    prepare<heads, kv_heads><<<dim3(heads + kv_heads, n), head_dim / 2, 0, stream>>>(
        qkv, qkv + 2 * heads * head_dim, qnorm, knorm, keys, values, sessions);
    auto* work = reinterpret_cast<Partial*>(scratch);
    // Limit partial storage even when both the context and window are large.
    const int step = scratch_limit / parts;
    for (int first = 0; first < n; first += step) {
        const int rows = n - first < step ? n - first : step;
        // 27B has six queries per KV head. Keep independent CTAs for
        // short verification windows where there is less parallel work.
        constexpr int group = heads == large.heads ? 3 : 1;
        if (group > 1 && rows >= 32)
            attend<heads, kv_heads, group><<<dim3(heads / group, rows, parts), threads, 0, stream>>>(
                qkv, keys, values, sessions, work, first);
        else
            attend<heads, kv_heads, 1><<<dim3(heads, rows, parts), threads, 0, stream>>>(
                qkv, keys, values, sessions, work, first);
        merge<heads, kv_heads><<<dim3(heads, rows), threads, 0, stream>>>(
            work, qkv, sessions, parts, out, first);
    }
}

} // namespace

void residual_norm(Shape shape, float* h, const float* update, const float* weight, float* out,
                   int n, cudaStream_t stream) {
    if (shape.hidden == compact.hidden) rms<compact.hidden><<<n, threads, 0, stream>>>(h, update, weight, out);
    else rms<large.hidden><<<n, threads, 0, stream>>>(h, update, weight, out);
}

void attention(Shape shape, float* qkv, const float* qnorm,
               const float* knorm, float* keys, float* values, Sessions sessions,
               float* scratch, float* out, int parts, int n, cudaStream_t stream) {
    const auto run = shape.heads == compact.heads ? run_attention<compact.heads, compact.kv_heads>
                                                 : run_attention<large.heads, large.kv_heads>;
    run(qkv, qnorm, knorm, keys, values, sessions, scratch, out, parts, n, stream);
}

void append_kv(Shape shape, const float* kv, const float* knorm, float* keys, float* values,
               const int* cursor, int n, cudaStream_t stream) {
    const Sessions sessions{cursor, nullptr, 0};
    const dim3 grid(shape.kv_heads, n);
    if (shape.kv_heads == large.kv_heads)
        prepare<0, large.kv_heads><<<grid, head_dim / 2, 0, stream>>>(nullptr, kv, nullptr, knorm, keys, values, sessions);
    else
        prepare<0, compact.kv_heads><<<grid, head_dim / 2, 0, stream>>>(nullptr, kv, nullptr, knorm, keys, values, sessions);
}

} // namespace ae::bonsai::kernels
