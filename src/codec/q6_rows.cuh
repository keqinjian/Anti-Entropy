#pragma once
#include "matvec.cuh"

namespace ae::cuda::q6_rows {
// Qwen4 uses eight Q6_K blocks per row. Both target and guided draft
// consume the same in-place layout. Rows must be a multiple of sixteen.
void pack(void* weights, int rows, cudaStream_t stream);
void project(const void* weights, const float* x, float* logits, int rows, int n, cudaStream_t stream);
void draft(const void* weights, const float* x, DraftGuides guides, float* logits,
           int rows, int n, cudaStream_t stream);
} // namespace ae::cuda::q6_rows

#ifdef __CUDACC__
#include "matvec.detail.cuh"

namespace ae::cuda::q6_rows {
// Keep sparse reads contiguous. Pack four low bytes and two high
// bytes per lane, moving the half factors to the end of the tile.
// Flash has ten blocks per row, Qwen4 has eight.
template<int Blocks>
struct Tile {
    struct Row {
        struct Plane { unsigned lo[32]; unsigned short hi[32]; };
        Plane bits[Blocks];
        signed char scales[Blocks][16];
    } rows[8];
    __half d[8][Blocks];
};

template<int Blocks>
__global__ void pack_tiles(Tile<Blocks>* tiles) {
    static_assert(sizeof(Tile<Blocks>) == 8 * Blocks * sizeof(detail::Q6));
    const int row = threadIdx.y, lane = threadIdx.x;
    constexpr int words = sizeof(Tile<Blocks>) / sizeof(unsigned);
    __shared__ unsigned raw[words];
    auto& tile = tiles[blockIdx.x];
    for (int i = 32 * row + lane; i < words; i += 256)
        raw[i] = reinterpret_cast<const unsigned*>(&tile)[i];
    __syncthreads();
    auto& dst = tile.rows[row];
    for (int b = 0; b < Blocks; ++b) {
        const auto& src = reinterpret_cast<const detail::Q6*>(raw)[row * Blocks + b];
        dst.bits[b].lo[lane] = src.lo[lane] | src.lo[32 + lane] << 8 |
                               src.lo[64 + lane] << 16 | unsigned(src.lo[96 + lane]) << 24;
        dst.bits[b].hi[lane] = src.hi[lane] | src.hi[32 + lane] << 8;
        if (lane < 16) dst.scales[b][lane] = src.scales[lane];
        if (!lane) tile.d[row][b] = src.d;
    }
}

template<int Blocks>
__device__ __forceinline__ float weight(const Tile<Blocks>* tiles, int id, int b, int plane, int lane) {
    const auto& tile = tiles[id / 8];
    const auto& row = tile.rows[id % 8];
    const auto lo = row.bits[b].lo[lane] >> ((plane / 4 * 2 + plane % 2) * 8 + plane / 2 % 2 * 4);
    const auto hi = row.bits[b].hi[lane] >> (2 * plane);
    const float d = __half2float(tile.d[id % 8][b]) * row.scales[b][plane * 2 + lane / 16];
    return d * (int((lo & 15) | ((hi & 3) << 4)) - 32);
}
} // namespace ae::cuda::q6_rows
#endif
