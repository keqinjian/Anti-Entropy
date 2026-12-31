#pragma once
#include "execution/ranked.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>

namespace ae::cuda {
struct Draw {
    float temperature, top_p;
    unsigned top_k;
    double uniform;
    bool greedy() const { return temperature == 0 || top_k == 1; }
};

// One row at a time, sharing the MoE scratch after the final projection.
// Includes space for the stable radix sort and block sums; no allocator on decode.
inline constexpr std::size_t draw_bytes = 8ull << 20;
void sample_logits(const float* logits, int* result, int cols, Draw draw,
                   void* scratch, cudaStream_t stream);

// Keep one extra token to distinguish truncation from an exhausted row.
inline constexpr int rank_tile = 4096, rank_vocab = 248320;
inline constexpr std::size_t rank_bytes =
    (1 + (rank_vocab + rank_tile - 1) / rank_tile) * (rank_limit + 1) * sizeof(RankedToken);
// Reserve rank_bytes per row. The result is a contiguous [rows,count]
// prefix in scratch, valid until the next use of this workspace.
RankedToken* rank_logits(const float* logits, int cols, int count, void* scratch, cudaStream_t stream,
                         int rows = 1);
}
