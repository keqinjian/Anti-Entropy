constexpr int radix_blocks = 40;
constexpr int radix_groups = radix_blocks / 5;

// Pair two matrix rows. Each lane receives four independent base-three
// integers spanning the same four column positions in five K blocks.
struct Five {
    uint2 codes[radix_groups][32];
    uint4 first[radix_groups];
    unsigned last[radix_groups];
    unsigned unused[radix_groups];
};
static_assert(sizeof(Five) == 2 * radix_blocks * 28);

// ceil(256*v/243) lies in the interval whose first five ternary
// fractional digits encode v. All 243 possible values round-trip.
__device__ __forceinline__ unsigned encode_five(const unsigned* p, int lane) {
    unsigned v = 0;
    #pragma unroll
    for (int k = 0; k < 5; ++k)
        v = 3 * v + ptq_codes(p[k * 7 + ptq_column(lane)], lane);
    unsigned word = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned digit = (v >> (8 * j)) & 255u;
        word |= ((digit * 256u + 242u) / 243u) << (8 * j);
    }
    return word;
}

__global__ void pack_five(const unsigned* w, Five* out) {
    const int lane = threadIdx.x, g = threadIdx.y;
    const auto* a = w + blockIdx.x * 2 * radix_blocks * 7 + 35 * g;
    const auto* b = a + radix_blocks * 7;
    auto& dst = out[blockIdx.x];
    dst.codes[g][lane] = make_uint2(encode_five(a, lane), encode_five(b, lane));
    if (!lane) {
        auto pair = [](const unsigned* p) { return (p[6] >> 16) | (p[13] & 0xffff0000u); };
        dst.first[g] = make_uint4(pair(a), pair(a + 14), pair(b), pair(b + 14));
        dst.last[g] = (a[34] >> 16) | (b[34] & 0xffff0000u);
    }
}

// A byte multiplication by three yields the next digit in the high
// byte. Keep even and odd bytes in separate halfwords to avoid carries.
struct Digits {
    unsigned evens, odds;
    __device__ void reset(unsigned w) {
        evens = w;
        odds = w >> 8;
    }
    __device__ __forceinline__ float4 pop(unsigned d) {
        evens = (evens & 0x00ff00ffu) * 3;
        odds = (odds & 0x00ff00ffu) * 3;
        return scaled_trits(__byte_perm(evens, odds, 0x7351u), d & 65535u);
    }
};

template<int tile>
__global__ void project_five(const Five* __restrict__ weights, const float4* __restrict__ x,
                             float* __restrict__ y, int rows, int n) {
    constexpr int channels = 4, cols = radix_blocks * 32;
    constexpr bool stage = tile == 16;
    constexpr int width = stage ? 8 : 4;
    constexpr int pairs = channels / 2;
    const int row = (blockIdx.x * width + threadIdx.y) * channels;
    const int lane = threadIdx.x;
    const int begin = blockIdx.y * tile;
    const int first = tile >= 8 ? min(begin, n - tile) : 0;
    x += first * cols + lane;
    weights += row / 2;
    __shared__ float4 ring[stage ? 4 * tile * 32 : 1];
    [[maybe_unused]] auto prefetch = [&](int b) {
        if (b < radix_blocks) {
            #pragma unroll
            for (int t = 0; t < tile; t += width) {
                const int token = t + threadIdx.y;
                auto* dst = ring + ((b % 4) * tile + token) * 32 + lane;
                __pipeline_memcpy_async(dst, x + token * cols + b * 32, sizeof(float4));
            }
        }
        __pipeline_commit();
    };
    if constexpr (stage) {
        prefetch(0);
        prefetch(1);
    }
    float accum[channels][tile] = {};
    #pragma unroll 1
    for (int g = 0; g < radix_groups; ++g) {
        uint4 first4[pairs];
        unsigned last[pairs];
        Digits digits[channels];
        #pragma unroll
        for (int c = 0; c < pairs; ++c) {
            const auto q = weights[c].codes[g][lane];
            digits[c*2].reset(q.x);
            digits[c*2+1].reset(q.y);
            first4[c] = weights[c].first[g];
            last[c] = weights[c].last[g];
        }
        constexpr int factor = tile >= 8 ? 1 : 5;
        #pragma unroll factor
        for (int k = 0; k < 5; ++k) {
            const int b = 5 * g + k;
            if constexpr (stage) prefetch(b + 2);
            float4 packed[channels];
            #pragma unroll
            for (int c = 0; c < pairs; ++c) {
                const auto s = first4[c];
                const auto a = (k < 2 ? s.x : s.y) >> ((k & 1) * 16);
                const auto d = (k < 2 ? s.z : s.w) >> ((k & 1) * 16);
                packed[2*c] = digits[2*c].pop(k == 4 ? last[c] : a);
                packed[2*c+1] = digits[2*c+1].pop(k == 4 ? last[c] >> 16 : d);
            }
            if constexpr (stage) {
                __pipeline_wait_prior(2);
                __syncthreads();
            }
            #pragma unroll
            for (int t = 0; t < tile; ++t) {
                const auto v = stage ? ring[((b % 4) * tile + t) * 32 + lane] : x[t * cols + b * 32];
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
    if constexpr (tile >= 8) {
        #pragma unroll
        for (int base = 0; base < tile; base += 8) {
            float v[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = accum[i % 4][base + i / 4];
            reduce_outputs<32>(v, lane);
            const int t = first + base + lane / 4;
            if (t >= begin) y[t * rows + row + lane % 4] = v[0];
        }
    } else short_store(accum, lane, y + row, rows);
}

template<int tile>
void five_tile(const void* w, const float* x, float* y, int rows, int n, cudaStream_t stream) {
    constexpr int channels = 4, width = tile == 16 ? 8 : 4;
    const dim3 grid(rows / (channels * width), (n + tile - 1) / tile);
    project_five<tile><<<grid, dim3(32, width), 0, stream>>>(
        static_cast<const Five*>(w), reinterpret_cast<const float4*>(x), y, rows, n);
}

void launch_five(const void* w, const float* x, float* y, int cols, int rows, int n, cudaStream_t stream) {
    if (cols != radix_blocks * 128 || rows % 32)
        throw std::invalid_argument("invalid five-block PTQ1_0 shape");
    switch (n) {
        case 1: return five_tile<1>(w, x, y, rows, n, stream);
        case 2: return five_tile<2>(w, x, y, rows, n, stream);
        case 3: return five_tile<3>(w, x, y, rows, n, stream);
        case 4: return five_tile<4>(w, x, y, rows, n, stream);
        case 5: return five_tile<5>(w, x, y, rows, n, stream);
        case 6: return five_tile<6>(w, x, y, rows, n, stream);
        case 7: return five_tile<7>(w, x, y, rows, n, stream);
    }
    if (n < 16) five_tile<8>(w, x, y, rows, n, stream);
    else five_tile<16>(w, x, y, rows, n, stream);
}
