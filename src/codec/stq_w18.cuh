#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include "backends/qwen_ops.cuh"

namespace ae::cuda::w18 {

// PAIR1 type 227. Each tile is 32 little-endian words. Scales are binary16
// bit patterns kept separately from the expert's three trellis matrices.
struct Matrix {
    const std::uint32_t* tiles;
    const std::uint16_t* input_scale;
    const std::uint16_t* output_scale;
    int inputs, outputs;
};

inline constexpr int splits=8;
inline constexpr int scratch_floats(int k,int n,int rows=1) { return rows*(k+splits*n); }

// Both dimensions must be multiples of 128. No intermediate weight buffer.
void matvec(Matrix w,const float* x,float* y,float* scratch,cudaStream_t stream);

// A short verification window with the same expert. Each row is contiguous.
void project(Matrix w,const float* x,float* y,int rows,float* scratch,cudaStream_t stream);

// Qwen4 STQ4 layer, packed gate/up/down followed by their FP16 scales.
inline constexpr int width=2048, hidden=512, top_k=8;
inline constexpr int expert_words=3*(width*hidden/8+(width+hidden)/2);
inline constexpr int layer_words=256*expert_words;
std::size_t routed_scratch_bytes(int rows);
void routed(const std::uint32_t* layer,const float* x,const Routes* top,float* out,
            int rows,float* scratch,cudaStream_t stream);
}
