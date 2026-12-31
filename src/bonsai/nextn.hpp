#pragma once

#include <cuda_runtime_api.h>

namespace ae::bonsai {
struct Weights;

namespace nextn {

struct Workspace {
    float *residual, *x, *update, *a, *partial, *logits;
    const float* guide = nullptr; // previous target distribution for adaptive proposals
};

// At position i pair token[i] with H[i-1], or zero at the sequence start.
// H is the normalized hidden row before the vocabulary rotation. A prediction
// consumes one pair and leaves the next H in residual, reusable as prior.
void forward(const Weights&, Workspace, const float* prior, const int* ids,
             const int* position, float* keys, float* values, int parts,
             int n, bool predict, cudaStream_t stream);

namespace detail {
void pair_norm(const float* embedding, const float* prior, const float* enorm,
               const float* hnorm, float* out, int n, cudaStream_t stream);
void project(const void* matrix, const float* x, float* y, int cols, int rows,
             int n, cudaStream_t stream);
void swiglu(const float* pair, float* out, cudaStream_t stream);
} // namespace detail

} // namespace nextn
} // namespace ae::bonsai
