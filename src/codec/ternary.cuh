#pragma once
#include "ternary_format.hpp"
#include <cuda_runtime_api.h>
#include <cstdint>

namespace ae::cuda {

// Prism v2 normalized Sylvester blocks. Sign first for projections, last
// for embeddings. One activation row may be reused across several matrices.
void ternary_rotate(const float* x, const std::int32_t* signs, float* out, int cols,
                    int block, bool inverse, cudaStream_t stream, int n = 1);

// Interleaved [n,2,cols] projections. Apply the activation and rotate it
// directly, without storing or reloading the intermediate SwiGLU output.
void ternary_swiglu(const float* gate_up, const std::int32_t* signs, float* out, int cols,
                    int block, cudaStream_t stream, int n);

// Gather rows by device ID. The result is still in the stored basis.
void ternary_rows(ternary::Packing pack, const void* weights, const int* ids, float* out,
                  int cols, int n, cudaStream_t stream);

// Grouped keeps each original PTQ block at 28 bytes. Expanded stores
// 32 bytes of explicit codes and the source scale in a separate plane.
enum class TernaryLayout : std::uint8_t { native, grouped, expanded, five };

void ternary_project(ternary::Packing pack, const void* weights, const float* rotated,
                     float* out, int cols, int rows, cudaStream_t stream, int n = 1,
                     TernaryLayout layout = TernaryLayout::native, bool short_tiles = false);

void ternary_group(const void* ptq, void* grouped, int blocks, int rows, cudaStream_t stream);

// A row pair of 40 blocks retains the 28-byte budget and all original scales.
void ternary_pack_five(const void* ptq, void* dst, int rows, cudaStream_t stream);

// Four PTQ1_0 blocks become one 128-byte warp read and four original FP16 scales.
void ternary_interleave(const void* ptq, void* codes, void* scales, int groups,
                        cudaStream_t stream);

// Adaptive 27B draft only. Keep the common prefix and control-token tail,
// then select one of each eight remaining rows using prior target scores.
void ternary_draft(ternary::Packing pack, const void* weights, const float* rotated,
                   float* out, const float* previous, cudaStream_t stream);

} // namespace ae::cuda
