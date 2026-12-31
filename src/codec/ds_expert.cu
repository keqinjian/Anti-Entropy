#include "ds_expert.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <type_traits>

namespace ae::cuda::ds {
namespace {

using Byte = std::uint8_t;
constexpr int warps = 8;

__device__ __forceinline__ float e2m1(unsigned c) {
    // Twice the E2M1 magnitudes, selected without a divergent table read.
    const int v = __byte_perm(0x03020100u, 0x0c080604u, c & 7u) & 255;
    return float(c & 8 ? -v : v) * .5f;
}

__device__ __forceinline__ float e8m0(Byte b) {
    return __uint_as_float(b ? unsigned(b) << 23 : 0x00400000u);
}

// One warp per output feature. Two half-warps consume two consecutive
// scale groups. Both layouts stream directly from the supplied byte ranges.
template<int k, Layout layout, int plane, int n>
__device__ __forceinline__ void dots(const Byte* w, const float* const (&x)[n],
                                     int row, float (&result)[n]) {
    float a[n]{}, b[n]{};
    constexpr int groups = k / 32;
    #pragma unroll 4
    for (int i = threadIdx.x % 32; i < k / 2; i += 32) {
        const int group = row * groups + i / 16;
        const int code = layout == Layout::official ? w[row * (k / 2) + i]
                                                    : w[group * 17 + 1 + i % 16];
        const float scale = e8m0(w[layout == Layout::official ? plane + group : group * 17]);
        const float first = e2m1(code) * scale, second = e2m1(code >> 4) * scale;
        #pragma unroll
        for (int t = 0; t < n; ++t) {
            float2 v;
            if constexpr (layout == Layout::official) v = reinterpret_cast<const float2*>(x[t])[i];
            else {
                const int j = i / 16 * 32 + i % 16;
                v = make_float2(x[t][j], x[t][j + 16]);
            }
            a[t] = fmaf(first, v.x, a[t]);
            b[t] = fmaf(second, v.y, b[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < n; ++t) {
        float y = a[t] + b[t];
        #pragma unroll
        for (int i = 16; i; i /= 2) y += __shfl_down_sync(0xffffffffu, y, i);
        result[t] = y;
    }
}

template<int k, Layout layout, int plane>
__device__ __forceinline__ float row_dot(const Byte* w, const float* x, int row) {
    const float* inputs[]{x};
    float out[1];
    dots<k, layout, plane>(w, inputs, row, out);
    return out[0];
}

__device__ __forceinline__ float activate(float g, float u) {
    const float gate = fminf(g, 10.f);
    return gate / (1.f + expf(-gate)) * fminf(10.f, fmaxf(-10.f, u));
}

template<Layout layout, int rows = hidden>
__global__ void gate_up(Route route, const float* input, float* mid) {
    const int e = blockIdx.y, i = blockIdx.x * warps + threadIdx.x / 32;
    const auto w = route.expert[e];
    constexpr int plane = width * rows / 2;
    const float g = row_dot<width, layout, plane>(w, input, i);
    const float u = row_dot<width, layout, plane>(w + plane / 16 * 17, input, i);
    if (threadIdx.x % 32 == 0) {
        mid[e * hidden + i] = activate(g, u);
    }
}

template<Layout layout, int rows = width, int offset = 2 * matrix_bytes>
__global__ void down(Route route, const float* mid, float* y) {
    const int e = blockIdx.y, i = blockIdx.x * warps + threadIdx.x / 32;
    const auto w = route.expert[e] + offset;
    const float v = row_dot<hidden, layout, hidden * rows / 2>(w, mid + e * hidden, i);
    if (threadIdx.x % 32 == 0) y[e * width + i] = v;
}

__global__ void reduce(Route route, const float* y, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0;
    #pragma unroll
    for (int e = 0; e < picks; ++e)
        v = fmaf(route.weight[e], y[e * width + i], v);
    output[i] = v;
}

template<Layout layout>
void run(Route route, const float* input, float* scratch, float* output, cudaStream_t stream) {
    auto y = scratch + picks * hidden;
    gate_up<layout><<<dim3(hidden / warps, picks), warps * 32, 0, stream>>>(route, input, scratch);
    down<layout><<<dim3(width / warps, picks), warps * 32, 0, stream>>>(route, scratch, y);
    reduce<<<width / 256, 256, 0, stream>>>(route, y, output);
}

template<int n, Layout layout, bool down_projection>
__global__ void project_tile(const Tile* tiles, const float* input, float* output) {
    const auto& tile = tiles[blockIdx.y];
    const int i = blockIdx.x * warps + threadIdx.x / 32;
    constexpr int k = down_projection ? hidden : width;
    constexpr int size = down_projection ? width : hidden;
    constexpr int plane = width * hidden / 2;
    const float* rows[n];
    #pragma unroll
    for (int t = 0; t < n; ++t)
        rows[t] = input + k * (down_projection ? tile.index[t] : tile.index[t] / picks);
    float v[n], u[n];
    const auto w = tile.expert + (down_projection ? 2 * matrix_bytes : 0);
    dots<k, layout, plane>(w, rows, i, v);
    if constexpr (!down_projection) dots<k, layout, plane>(w + matrix_bytes, rows, i, u);
    if (threadIdx.x % 32 == 0) {
        #pragma unroll
        for (int t = 0; t < n; ++t)
            output[(down_projection ? tile.dst[t] : tile.index[t]) * size + i] = down_projection ? v[t] : activate(v[t], u[t]);
    }
}

template<int n, Layout layout>
void launch(const Tile* jobs, int count, const float* x, float* mid, float* y, cudaStream_t s) {
    if (!count) return;
    project_tile<n, layout, false><<<dim3(hidden/warps,count),warps*32,0,s>>>(jobs,x,mid);
    project_tile<n, layout, true><<<dim3(width/warps,count),warps*32,0,s>>>(jobs,mid,y);
}

__global__ void mix(const float* weights, const float* y, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = blockIdx.y * picks;
    float v = 0;
    #pragma unroll
    for (int e = first; e < first + picks; ++e)
        v = fmaf(weights[e], y[e * width + i], v);
    output[blockIdx.y * width + i] = v;
}
} // namespace

void grouped(const Tile* jobs, int singles, int pairs, int quads, Layout layout,
             const float* x, float* mid, float* y, cudaStream_t s) {
    auto submit = [&](auto tag) {
        constexpr auto l = decltype(tag)::value;
        launch<1,l>(jobs, singles, x, mid, y, s);
        launch<2,l>(jobs + singles, pairs, x, mid, y, s);
        launch<4,l>(jobs + singles + pairs, quads, x, mid, y, s);
    };
    if (layout == Layout::official) submit(std::integral_constant<Layout, Layout::official>{});
    else submit(std::integral_constant<Layout, Layout::interleaved>{});
}

void combine(const float* weights, const float* partial, float* output, int rows, cudaStream_t s) {
    mix<<<dim3(width/256,rows),256,0,s>>>(weights,partial,output);
}

namespace {
template<int rows>
void pipeline(Route route, int resident, TileStage stage, const float* input,
              float* mid, float* output, cudaStream_t stream) {
    constexpr Layout raw = Layout::official;
    constexpr int slot_bytes = stage_bytes(rows, 0) / 2;
    static constexpr int down_rows = slot_bytes / (hidden / 32 * 17) / warps * warps;
    static_assert(hidden % rows == 0 && rows % warps == 0);
    auto y = mid + picks * hidden;
    stage.available[0].record(stream);
    if (resident) {
        gate_up<raw><<<dim3(hidden / warps, resident), warps * 32, 0, stream>>>(route, input, mid);
        down<raw><<<dim3(width / warps, resident), warps * 32, 0, stream>>>(route, mid, y);
    }

    int slot = 0;
    [[maybe_unused]] auto copy = [&](Byte* dst, const Byte* src, int first, int count, int k) {
        const int bytes = count * k / 2;
        check(cudaMemcpyAsync(dst, src + first * k / 2, bytes, cudaMemcpyHostToDevice, stage.copy));
        // A short last Down tile still reads its scales at the full tile stride.
        const int plane = k == hidden ? down_rows * k / 2 : bytes;
        check(cudaMemcpyAsync(dst + plane, src + width * hidden / 2 + first * k / 32,
                              bytes / 16, cudaMemcpyHostToDevice, stage.copy));
    };
    for (int e = resident; e < picks; ++e) {
        const auto w = route.expert[e];
        auto tile = [&](int first, int count, bool gate) {
            auto dst = stage.data + slot * slot_bytes;
            stage.available[slot].after(stage.copy);
            if constexpr (rows == hidden) {
                check(cudaMemcpyAsync(dst, w, expert_bytes, cudaMemcpyHostToDevice, stage.copy));
            } else if (gate) {
                copy(dst, w, first, count, width);
                copy(dst + slot_bytes / 2, w + matrix_bytes, first, count, width);
            } else {
                copy(dst, w + 2 * matrix_bytes, first, count, hidden);
            }
            stage.ready[slot].record(stage.copy);
            stage.ready[slot].after(stream);
            Route one{};
            one.expert[0] = dst;
            auto activation = mid + e * hidden;
            if constexpr (rows == hidden) {
                gate_up<raw><<<hidden / warps, warps * 32, 0, stream>>>(one, input, activation);
                down<raw><<<width / warps, warps * 32, 0, stream>>>(one, activation, y + e * width);
            } else if (gate)
                gate_up<raw, rows><<<count / warps, warps * 32, 0, stream>>>(one, input, activation + first);
            else
                down<raw, down_rows, 0><<<count / warps, warps * 32, 0, stream>>>(
                    one, activation, y + e * width + first);
            stage.available[slot].record(stream);
            slot ^= 1;
        };
        for (int i = 0; i < hidden; i += rows) tile(i, rows, true);
        if constexpr (rows != hidden)
            for (int i = 0; i < width; i += down_rows) tile(i, std::min(down_rows, width - i), false);
    }
    reduce<<<width / 256, 256, 0, stream>>>(route, y, output);
}
} // namespace

void tiled_experts(Route route, int resident, int rows, TileStage stage, const float* input,
                   float* scratch, float* output, cudaStream_t stream) {
    if (rows == hidden) pipeline<hidden>(route, resident, stage, input, scratch, output, stream);
    else if (rows == 1152) pipeline<1152>(route, resident, stage, input, scratch, output, stream);
    else if (rows == 192) pipeline<192>(route, resident, stage, input, scratch, output, stream);
    else throw std::invalid_argument("unsupported Gate/Up tile");
}

void experts(Route route, Layout layout, const float* input, float* scratch,
             float* output, cudaStream_t stream) {
    if (layout == Layout::official)
        run<Layout::official>(route, input, scratch, output, stream);
    else
        run<Layout::interleaved>(route, input, scratch, output, stream);
}

} // namespace ae::cuda::ds
