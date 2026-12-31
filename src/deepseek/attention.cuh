#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ae::ds {
// Dense sliding rows and the causally selected compressed rows occupy
// disjoint offsets in a single KV strip shared by all heads and queries.
struct SparseInput {
    static constexpr int rows = 8, heads = 64, width = 512, limit = 128 + 512;
    float sink[heads];
    int count[rows];
    std::uint16_t ids[rows][limit];
    float query[rows][heads][width];
};

void sparse_attention(SparseInput* batch, const float* kv, int rows, cudaStream_t stream);
}
