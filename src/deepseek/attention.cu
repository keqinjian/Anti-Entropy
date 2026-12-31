#include "attention.cuh"
#include <cuda_runtime.h>
#include <cmath>

namespace ae::ds {
namespace {
// One CTA per query head. Eight adjacent lanes own the eight independent
// FP64 partial sums used by the CPU reference for a single key.
__global__ void sparse_heads(SparseInput* batch, const float* kv) {
    constexpr int width = SparseInput::width;
    const int h = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int count = batch->count[row];
    const auto ids = batch->ids[row];
    auto q = batch->query[row][h];
    __shared__ float query[width];
    __shared__ double score[SparseInput::limit], maxima[8], denom;
    query[tid] = q[tid];
    query[tid+256] = q[tid+256];
    __syncthreads();

    const double sink = batch->sink[h];
    double peak = sink;
    const int lane = tid % 8;
    for (int t = tid / 8; t < count; t += 32) {
        const float* key = kv + ids[t] * width;
        double acc = 0;
        #pragma unroll 8
        for (int j = lane; j < width; j += 8)
            acc = fma(double(query[j]), double(key[j]), acc);
        double sum = acc;
        const unsigned mask = 0xffu << (tid % 32 / 8 * 8);
        #pragma unroll
        for (int j = 1; j < 8; ++j)
            sum += __shfl_sync(mask, acc, j, 8);
        if (lane == 0) {
            const double value = sum * (1.0 / sqrt(512.0));
            peak = fmax(peak, value);
            score[t] = value;
        }
    }
    for (int step = 16; step >= 8; step /= 2)
        peak = fmax(peak, __shfl_down_sync(0xffffffffu, peak, step));
    if (tid%32 == 0) maxima[tid/32] = peak;
    __syncthreads();
    peak = sink;
    for (int j = 0; j < 8; ++j) peak = fmax(peak, maxima[j]);
    for (int t = tid; t < count; t += 256) score[t] = exp(score[t]-peak);
    __syncthreads();
    if (tid == 0) {
        double sum = exp(sink-peak);
        for (int t = 0; t < count; ++t) sum += score[t];
        denom = sum;
    }
    double a = 0, b = 0;
    for (int t = 0; t < count; ++t) {
        const float* v = kv + ids[t]*width + tid;
        a += __dmul_rn(score[t], double(v[0]));
        b += __dmul_rn(score[t], double(v[256]));
    }
    __syncthreads();
    q[tid] = float(a/denom);
    q[tid+256] = float(b/denom);
}
}

void sparse_attention(SparseInput* batch, const float* kv, int rows, cudaStream_t stream) {
    sparse_heads<<<dim3(SparseInput::heads, rows), 256, 0, stream>>>(batch, kv);
}
} // namespace ae::ds
