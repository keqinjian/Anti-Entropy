#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include "backends/memory.hpp"

namespace ae::cuda::ds {

inline constexpr int width = 5120, hidden = 2304, picks = 6;
inline constexpr int matrix_bytes = width * hidden / 32 * 17;
inline constexpr int expert_bytes = 3 * matrix_bytes;
inline constexpr int scratch_floats = picks * (hidden + width);

// Official: adjacent E2M1 pairs, then the separate E8M0 scale plane.
// Interleaved: one scale followed by 16 pairs (i, i+16) per 32 values.
enum class Layout { official, interleaved };

struct Route {
    const std::uint8_t* expert[picks]; // w1, w3, w2 in route order, resident or mapped
    float weight[picks];
};

// Single-token routed FFN. Input and output are 5120 FP32 values each.
// The shared FP8 expert and residual are outside this operation.
void experts(Route route, Layout layout, const float* input, float* scratch,
             float* output, cudaStream_t stream);

// A tile shares the decoding of one MXFP4 expert across up to four
// assignments. The index is the original token * picks + router position.
struct Tile {
    const std::uint8_t* expert;
    int index[4];
    int dst[4]; // Compact local rows for returning only this device's contributions.
};
void grouped(const Tile* tiles, int singles, int pairs, int quads, Layout layout,
             const float* input, float* mid, float* partial, cudaStream_t stream);
void combine(const float* weights, const float* partial, float* output, int rows, cudaStream_t stream);

// The first resident entries point to device memory. The rest are pinned
// host pointers into the original MXFP4 code and scale planes.
struct TileStage {
    std::uint8_t* data;
    cudaStream_t copy;
    Event *ready, *available;
};

// One cold expert needs only one slot for the whole-expert control.
// Tiled copies ping-pong between Gate/Up pairs and independent Down rows.
constexpr int stage_bytes(int rows, int hot) {
    if (rows == hidden) return (hot == picks - 1 ? 1 : 2) * expert_bytes;
    return 2 * 2 * rows * width / 32 * 17;
}

void tiled_experts(Route route, int resident, int rows, TileStage stage, const float* input,
                   float* scratch, float* output, cudaStream_t stream);

} // namespace ae::cuda::ds
