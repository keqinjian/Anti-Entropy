#pragma once
#include "shape.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>

namespace ae::bonsai::kernels {

void residual_norm(Shape, float* h, const float* update, const float* weight, float* out,
                   int n, cudaStream_t stream);

// Scratch for deterministic FP32 causal attention. The partitioning is
// independent of the prompt tile size, including one-row decode.
inline constexpr int segment = 128;
inline constexpr int partitions(int context) {
    const int blocks = (context + segment - 1) / segment;
    return blocks < 32 ? blocks : 32;
}
inline constexpr int scratch_limit = 1024;
inline constexpr int scratch_size(Shape shape, int window, int context) {
    const int size = window * partitions(context);
    return (size < scratch_limit ? size : scratch_limit) * shape.heads * (head_dim + 2);
}

struct Sessions {
    const int* positions;
    const int* slots; // null when all rows belong to one sequence
    std::size_t stride; // distance between lane states in floats
};

void attention(Shape, float* qkv, const float* qnorm,
               const float* knorm, float* keys, float* values, Sessions sessions,
               float* scratch, float* out, int parts, int n, cudaStream_t stream);

// Teacher forcing for the draft head: append compact K|V rows only.
void append_kv(Shape, const float* kv, const float* knorm, float* keys, float* values,
               const int* position, int n, cudaStream_t stream);

} // namespace ae::bonsai::kernels
