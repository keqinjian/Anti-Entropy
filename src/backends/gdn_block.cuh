// Included by gdn.cu in its private namespace. Qwen4 prefill only.
// A 16-token block transforms the incoming K-by-V state S as follows.
// R[i,j] = product of decays on (j,i], zero for j > i. P is the prefix
// product including i. F solves (I + beta * tril(R * KK',-1)) F = beta,
// with beta diagonal. G = R * QK' (elementwise time weights).
//   U = F (V - P K S)          Y = P Q S + G U
//   S' = P_last S + K' (R_last U)
// Prefix products can underflow, so form each interval without division.
namespace block_gdn {

constexpr int length = 16;
constexpr float residual_scale = 1024.f;

template<class T> struct Terms { T hi, lo; };
using Left = Terms<uint4>;
using Right = Terms<uint2>;

struct alignas(128) Factors {
    Left f[32], g[32];
    float2 weights[length];
    float v[length][width];
};

struct alignas(128) Block {
    Left q[8][32], k[8][32];
    Factors side[2];
};

__device__ __forceinline__ unsigned half_bits(__half2 x) {
    const __half2_raw raw = x;
    return unsigned(raw.x) | unsigned(raw.y) << 16;
}

__device__ __forceinline__ Terms<unsigned> pack(float x, float y) {
    const __half2 high = __floats2half2_rn(x, y);
    const float2 h = __half22float2(high);
    // Raise small residuals out of the FP16 subnormal range before the second cast.
    const __half2 low = __floats2half2_rn((x - h.x) * residual_scale, (y - h.y) * residual_scale);
    return {half_bits(high), half_bits(low)};
}

// Fragment order matches m16n8k16 row-major A. Four lanes own a row.
__device__ __forceinline__ Left left(const float* p, int stride, float a = 1, float b = 1) {
    auto x = pack(p[0] * a, p[1] * a);
    auto z = pack(p[8] * a, p[9] * a);
    p += 8 * stride;
    auto y = pack(p[0] * b, p[1] * b);
    auto w = pack(p[8] * b, p[9] * b);
    return {make_uint4(x.hi, y.hi, z.hi, w.hi), make_uint4(x.lo, y.lo, z.lo, w.lo)};
}

__device__ __forceinline__ unsigned turn(unsigned x) {
#if __CUDA_ARCH__ >= 800
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(x) : "r"(x));
#endif
    return x;
}

__device__ __forceinline__ uint4 transpose(uint4 x) {
    return make_uint4(turn(x.x), turn(x.z), turn(x.y), turn(x.w));
}

__device__ __forceinline__ Left transpose(Left x) {
    return {transpose(x.hi), transpose(x.lo)};
}

__device__ __forceinline__ Right columns(Left a, bool high) {
    return {high ? make_uint2(a.hi.y, a.hi.w) : make_uint2(a.hi.x, a.hi.z),
            high ? make_uint2(a.lo.y, a.lo.w) : make_uint2(a.lo.x, a.lo.z)};
}

// An accumulator fragment is row-major. Transpose its 8x8 halves in
// registers to consume the same matrix as a column-major right operand.
__device__ __forceinline__ Right right(float4 c, float a = 1, float b = 1) {
    auto x = pack(c.x * a, c.y * a);
    auto y = pack(c.z * b, c.w * b);
    return {make_uint2(turn(x.hi), turn(y.hi)), make_uint2(turn(x.lo), turn(y.lo))};
}

__device__ __forceinline__ void multiply(float4& c, uint4 a, uint2 b) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
#endif
}

// Add the scaled corrections once, after all K tiles. Keeping them out
// of the main chain also avoids re-rounding the partial sum for each one.
struct Dot {
    float4 hi{}, lo{};

    __device__ __forceinline__ void add(Left a, Right b) {
        multiply(lo, a.lo, b.hi);
        multiply(lo, a.hi, b.lo);
        multiply(hi, a.hi, b.hi);
    }

    __device__ __forceinline__ float4 value() const {
        constexpr float inv = 1.f / residual_scale;
        return make_float4(fmaf(inv, lo.x, hi.x), fmaf(inv, lo.y, hi.y),
                           fmaf(inv, lo.z, hi.z), fmaf(inv, lo.w, hi.w));
    }
};

__device__ __forceinline__ void dot(float4& c, Left a, Right b) {
    Dot acc;
    acc.hi = c;
    acc.add(a, b);
    c = acc.value();
}

// Convolve each channel once per block. Sharing each Q/K tile across
// both V heads avoids doubling the work and the temporary traffic.
__global__ void prepare(const float* __restrict__ x, const float* __restrict__ ba,
                        const float* __restrict__ conv, const float* __restrict__ decay,
                        const float* __restrict__ bias, const float* __restrict__ history,
                        Block* __restrict__ blocks) {
    constexpr int stride = Qwen4::input_width;
    const int first = blockIdx.y * length, group = blockIdx.x % groups, part = blockIdx.x / groups;
    const int t = threadIdx.x, lane = t % 32, c = blockIdx.x * width + t;
    auto& block = blocks[group * gridDim.y + blockIdx.y];
    Channel<Qwen4::channels> channel;
    if (!first) channel.init(c, history, conv);
    else {
        channel.h0 = x[(first - 3) * stride + c];
        channel.h1 = x[(first - 2) * stride + c];
        channel.h2 = x[(first - 1) * stride + c];
        channel.w = reinterpret_cast<const float4*>(conv)[c];
    }
    if (part >= 2) {
        auto& dst = block.side[part - 2];
        #pragma unroll
        for (int i = 0; i < length; ++i) dst.v[i][t] = channel.next(x[(first + i) * stride + c]);
        if (t < length)
            dst.weights[t] = gates<Qwen4>(ba + (first + t) * 64, decay, bias, group + (part - 2) * groups);
        return;
    }

    constexpr int pitch = width + 8;
    __shared__ float values[length][pitch], parts[length][4];
    #pragma unroll
    for (int i = 0; i < length; i += 2) {
        const float a = channel.next(x[(first + i) * stride + c]);
        const float b = channel.next(x[(first + i + 1) * stride + c]);
        values[i][t] = a;
        values[i + 1][t] = b;
        const float squared = paired_sum(a * a, b * b);
        if (!(lane % 16)) parts[i + lane / 16][t / 32] = squared;
    }
    __syncthreads();
    const int row = lane / 4;
    const float lo = rsqrtf(total(parts[row]) + epsilon);
    const float hi = rsqrtf(total(parts[row + 8]) + epsilon);
    #pragma unroll
    for (int j = t / 32; j < 8; j += 4) {
        auto a = left(&values[row][j * 16 + lane % 4 * 2], pitch, lo, hi);
        if (part) block.k[j][lane] = a;
        else block.q[j][lane] = a;
    }
}

__global__ void factors(Block* __restrict__ blocks) {
    auto& block = blocks[blockIdx.x];
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int row = lane / 4, col = lane % 4 * 2 + (warp % 2) * 8;
    __shared__ float gram[2][length][length], solve[2][length][length], readout[2][length][length];
    __shared__ float beta[2][length];
    Dot gram_acc;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        auto k = block.k[j][lane];
        gram_acc.add(warp < 2 ? k : block.q[j][lane], columns(k, warp % 2));
    }
    const auto gram_tile = gram_acc.value();
    auto& xy = gram[warp / 2];
    xy[row][col] = gram_tile.x;
    xy[row][col + 1] = gram_tile.y;
    xy[row + 8][col] = gram_tile.z;
    xy[row + 8][col + 1] = gram_tile.w;
    __syncthreads();

    // One lane per source time j builds column j of the two lower
    // triangles. The diagonal of the prediction system is implicit.
    const int side = lane / length, t = lane % length;
    auto& head = block.side[side];
    if (warp == 0) {
        const float2 gate = head.weights[t];
        beta[side][t] = gate.x;
        float p = 1, r = 1;
        #pragma unroll
        for (int i = 0; i < length; ++i) {
            const float d = __shfl_sync(0xffffffffu, gate.y, i, length);
            if (i <= t) p *= d;
            else r *= d;
            solve[side][i][t] = -r * gram[0][i][t];
            readout[side][i][t] = i < t ? 0.f : r * gram[1][i][t];
        }
        head.weights[t] = make_float2(p, r);
        __syncwarp();
        float f[length];
        #pragma unroll
        for (int i = 0; i < length; ++i) {
            float a = i == t ? 1.f : 0.f;
            #pragma unroll
            for (int j = 0; j < i; ++j) a = fmaf(solve[side][i][j], f[j], a);
            f[i] = beta[side][i] * a;
        }
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < length; ++i) solve[side][i][t] = f[i];
    }
    __syncthreads();
    auto& dst = block.side[warp / 2];
    if (warp % 2) dst.g[lane] = left(&readout[warp / 2][row][col % 8], length);
    else dst.f[lane] = left(&solve[warp / 2][row][col], length);
}

// A warp owns eight value channels and all their K columns. Only the
// FP32 state crosses time blocks. Each dot uses three FP16 products
// with FP32 accumulation and skips the product of the two residuals.
__global__ void advance(const Block* __restrict__ blocks, float* __restrict__ state,
                        float* __restrict__ output, int count) {
    const int lane = threadIdx.x;
    const int head = blockIdx.y, start = (blockIdx.x * blockDim.y + threadIdx.y) * 8;
    const int r = lane / 4, v = start + lane % 4 * 2;
    const int channel = head * width + v;
    state += channel * width + r;
    output += channel + r * Qwen4::values;
    blocks += head % groups * count;
    float4 s[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float* p = state + 16 * i;
        s[i] = make_float4(p[0], p[width], p[8], p[width + 8]);
    }

    #pragma unroll 1
    for (int t = 0; t < count; ++t) {
        const auto& block = blocks[t];
        const auto& side = block.side[head / groups];
        const float2 a = side.weights[r], b = side.weights[r + 8];
        const float carry = side.weights[length - 1].x;
        const float2 va = *reinterpret_cast<const float2*>(&side.v[r][v]);
        const float2 vb = *reinterpret_cast<const float2*>(&side.v[r + 8][v]);
        auto f = side.f[lane], g = side.g[lane];
        Dot pred, read;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            auto prev = right(s[i]);
            pred.add(block.k[i][lane], prev);
            read.add(block.q[i][lane], prev);
        }
        float4 p = pred.value(), y = read.value();
        float4 error = make_float4(va.x - a.x * p.x, va.y - a.x * p.y,
                                   vb.x - b.x * p.z, vb.y - b.x * p.w);
        float4 u{};
        dot(u, f, right(error));
        y = make_float4(y.x * a.x, y.y * a.x, y.z * b.x, y.w * b.x);
        dot(y, g, right(u));
        constexpr int high = 8 * Qwen4::values;
        const float scale = rsqrtf(float(width));
        *reinterpret_cast<float2*>(output) = make_float2(y.x * scale, y.y * scale);
        *reinterpret_cast<float2*>(output + high) = make_float2(y.z * scale, y.w * scale);
        output += length * Qwen4::values;

        const auto update = right(u, a.y, b.y);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            auto& c = s[i];
            auto key = transpose(block.k[i][lane]);
            // Commit the corrected update to the long-lived state with one FP32 FMA.
            float4 d{};
            dot(d, key, update);
            c = make_float4(fmaf(carry, c.x, d.x), fmaf(carry, c.y, d.y),
                            fmaf(carry, c.z, d.z), fmaf(carry, c.w, d.w));
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float* p = state + 16 * i;
        p[0] = s[i].x;
        p[width] = s[i].y;
        p[8] = s[i].z;
        p[width + 8] = s[i].w;
    }
}

void run(const float* x, const float* ba, const float* conv, const float* decay,
         const float* bias, const float* norm, float* history, float* state,
         float* out, int n, cudaStream_t stream, float* scratch, int capacity, __half* packed) {
    auto* blocks = reinterpret_cast<Block*>(scratch);
    // Keep only complete 16-row blocks in the original scratch allocation.
    const int limit = int(size_t(capacity) * gdn_prefill_floats * sizeof(float) / (groups * sizeof(Block)));
    while (limit && n >= length) {
        const int count = n / length < limit ? n / length : limit;
        const int rows = count * length;
        prepare<<<dim3(64, count), width, 0, stream>>>(x, ba, conv, decay, bias, history, blocks);
        factors<<<groups * count, dim3(32, 4), 0, stream>>>(blocks);
        advance<<<dim3(4, Qwen4::heads), dim3(32, 4), 0, stream>>>(blocks, state, out, count);
        finish<Qwen4><<<dim3(Qwen4::heads, rows), width, 0, stream>>>(
            x, norm, Sequence{history, state}, out, packed);
        x += rows * Qwen4::input_width;
        ba += rows * 2 * Qwen4::heads;
        out += rows * Qwen4::values;
        packed += rows * Qwen4::values;
        n -= rows;
    }
    if (n) prefill<Qwen4>(x, ba, conv, decay, bias, norm, history, state, out, n,
                         stream, scratch, capacity, packed);
}

} // namespace block_gdn
