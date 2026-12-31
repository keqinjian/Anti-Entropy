// One to three consecutive verification rows share each group load.
// The device cursor bounds the work on replay, even for a large graph.
namespace decode_index {

template<int rows>
__global__ void score(const __grid_constant__ QsaLane span) {
    const int start = span.cursor ? *span.cursor : span.position;
    const int valid = (start + rows) / 4;
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 4;
    if (valid <= qsa_selected || first >= valid) return;

    const auto& idx = span.index;
    const int lane = threadIdx.x % 32;
    constexpr int batches = (rows + 1) / 2, dots = rows == 1 ? 16 : 32;
    for (int base = first; base < valid; base += gridDim.x * blockDim.x / 32 * 4) {
        // One butterfly reduces up to two rows of four heads by four
        // groups. The third row uses the same keys and its own butterfly.
        float sums[batches][dots] = {};
        #pragma unroll
        for (int i = lane; i < idx_width; i += 32) {
            float keys[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                keys[j] = idx.pools[min(base + j, valid - 1) * idx_width + i];
            #pragma unroll
            for (int h = 0; h < rows * idx_heads; ++h) {
                const float q = idx.q[h * idx_width + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    auto& acc = sums[h / 8][(h % 8) * 4 + j];
                    acc = fmaf(q, keys[j], acc);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < batches; ++b) {
            const float v = fmaxf(0.f, transpose_sum(sums[b], lane));
            const int head0 = lane / 16 * 16 + lane % 4;
            float sum = 0.f;
            #pragma unroll
            for (int h = 0; h < idx_heads; ++h)
                sum = fmaf(__shfl_sync(0xffffffffu, v, head0 + h * 4), 0.08838834764831844f, sum);
            const int row = b * 2 + lane / 16, g = base + lane % 4;
            const int groups = (start + row + 1) / 4;
            if (lane % 16 < 4 && row < rows && groups > qsa_selected && g < groups)
                idx.scores[size_t(row) * ((idx.capacity + 3) / 4) + g] = sum;
        }
    }
}

void score_rows(const QsaLane& span, int n, int groups, cudaStream_t stream) {
    const int threads = n == 2 ? 128 : 64;
    const int width = threads / 32 * 4;
    const int blocks = std::min(n == 1 ? 512 : 768, (groups + width - 1) / width);
    if (n == 1) score<1><<<blocks, threads, 0, stream>>>(span);
    if (n == 2) score<2><<<blocks, threads, 0, stream>>>(span);
    if (n == 3) score<3><<<blocks, threads, 0, stream>>>(span);
}

constexpr int threads = 1024, max_groups = 16 * threads;

// Keep each score in a register through selection and stable compaction.
// A 256-bin histogram covers the central exponents with four mantissa
// bits. A clipped bin retries all 32 bits. Zero has its own implicit bin.
template<int runs>
__device__ __forceinline__ void rank(const float* scores, int groups, int* ids) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int first = warp * runs * 32 + lane;
    __shared__ int bins[256], warps[threads / 32], target, remaining;
    __shared__ unsigned cut;
    if (tid < 256) bins[tid] = 0;
    __syncthreads();
    constexpr unsigned low = (127 - 8) * 16;
    unsigned bits[runs];
    #pragma unroll
    for (int j = 0; j < runs; ++j) {
        const int g = first + j * 32;
        bits[j] = g < groups ? __float_as_uint(scores[g]) : 0;
        if (bits[j]) {
            const unsigned bin = 255 - min(255u, max(low + 1, bits[j] >> 19) - low);
            atomicAdd(bins + bin, 1);
        }
    }
    __syncthreads();
    const int count = tid < 256 ? bins[tid] : 0;
    const int before = prefix_sum(count, warps);
    if (before < qsa_selected && (before + count >= qsa_selected || tid == 255)) {
        const bool clipped = tid == 0 || tid == 254;
        cut = clipped || tid == 255 ? 0 : (low + 255 - tid) << 19;
        target = qsa_selected - 1 - (clipped ? 0 : before);
        remaining = tid == 255 ? 1 : clipped ? groups : count;
    }
    __syncthreads();

    // A unique prefix is sufficient. Its lower edge separates the same
    // winners even if the last score has nonzero low bits.
    unsigned mask = cut ? ~0u << 19 : 0;
    for (int shift = cut ? 11 : 24; remaining > 1; shift = max(shift - 8, 0)) {
        if (tid < 256) bins[tid] = 0;
        __syncthreads();
        const unsigned prefix = cut;
        #pragma unroll
        for (int j = 0; j < runs; ++j)
            if ((bits[j] & mask) == prefix)
                atomicAdd(bins + 255 - ((bits[j] >> shift) & 255), 1);
        __syncthreads();
        const int hits = tid < 256 ? bins[tid] : 0, wanted = target;
        const int prior = prefix_sum(hits, warps);
        if (prior <= wanted && wanted < prior + hits) {
            cut = prefix | ((255u - tid) << shift);
            target = wanted - prior;
            remaining = hits;
        }
        mask |= 255u << shift;
        __syncthreads();
        if (!shift) break;
    }

    // Inactive lanes and missing scores form a trailing run of zeros.
    // The running tie quota is exhausted before any of them can win.
    const unsigned edge = cut, bit = 1u << lane;
    const int ties = target + 1;
    unsigned gt[runs], eq[runs];
    int tally = 0;
    #pragma unroll
    for (int j = 0; j < runs; ++j) {
        gt[j] = __ballot_sync(0xffffffffu, bits[j] > edge);
        eq[j] = __ballot_sync(0xffffffffu, bits[j] == edge);
        tally += __popc(gt[j]) + (__popc(eq[j]) << 16);
    }
    int total;
    int prior = warp_offsets<threads>(tally, warps, total);
    #pragma unroll
    for (int j = 0; j < runs; ++j) {
        const int high = (prior & 65535) + __popc(gt[j] & (bit - 1));
        const int equal = (prior >> 16) + __popc(eq[j] & (bit - 1));
        if ((gt[j] & bit) || ((eq[j] & bit) && equal < ties))
            ids[high + min(equal, ties)] = first + j * 32;
        prior += __popc(gt[j]) + (__popc(eq[j]) << 16);
    }
}

__global__ __launch_bounds__(threads) void select(const __grid_constant__ QsaLane span) {
    const Step step = at(span);
    const int groups = (step.position() + 1) / 4;
    if (groups <= qsa_selected) return;
    const auto& idx = span.index;
    const auto* scores = idx.scores + size_t(step.row) * ((idx.capacity + 3) / 4);
    int* ids = idx.selected + step.row * qsa_selected;
    if (groups <= 2 * threads) rank<2>(scores, groups, ids);
    else if (groups <= 4 * threads) rank<4>(scores, groups, ids);
    else if (groups <= 8 * threads) rank<8>(scores, groups, ids);
    else rank<16>(scores, groups, ids);
}

} // namespace decode_index
