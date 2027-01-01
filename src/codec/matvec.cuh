#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <string_view>

namespace ae::cuda {

enum class Encoding { Q6_K, Q8_0, F32, F16, BF16, Q8x4, Q6x4, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q4_K, Q5_K, IQ3_P };

Encoding encoding(std::string_view type);
std::size_t row_bytes(Encoding type, int cols);

// GGUF rows are packed with no padding. The optional device index maps
// each output group to one expert. slot_bytes overrides the distance
// between expert matrices for a padded bank. X and Y strides count floats.
// A zero x stride broadcasts one input; a zero y stride packs outputs.
void matvec(Encoding type, const void* weights, const float* x, float* y,
            int cols, int rows, cudaStream_t stream, int count = 1,
            const int* indices = nullptr, int x_stride = 0, int y_stride = 0,
            int slot_bytes = 0);

// Qwen4 MTP proposals only. One verified score row per active lane.
struct DraftGuides {
    static constexpr int prefix = 8192, ways = 8, capacity = 4;
    const float* previous[capacity];
};
void draft_projection(Encoding, const void* weights, const float* x, DraftGuides, float* logits,
                      int rows, int n, cudaStream_t stream);
// Same guide mask with the two lossless Q8 planes produced by bounded::pack.
void draft_split_q8(const void* panel, const float* x, DraftGuides, float* logits,
                    int rows, int n, cudaStream_t stream);

// Qwen4 HC with Q8_0 weights. n counts tokens. Each low row holds 256
// activations plus four injection coefficients when rows == 260.
inline constexpr int mix_q8_rows = 16;
void mix_q8(const void* down, const void* up, const float* normal, float* low,
            float* x, int rows, cudaStream_t stream, int n = 1);

// Split-K changes the FP32 reduction tree and is never a Bunny candidate.
namespace hc_candidate {
inline constexpr int automatic = -1, shared = 0, unrolled = 1, transpose = 2, local = 3, split8 = 4;
}
int hc_local();

// Optional Qwen4 verification copy. Each group of 32 codes keeps its
// two-byte scale. The Down bank precedes all four streams of Up.
inline constexpr int hc_verify_down_bytes = 260 * 8192 / 32 * 34;
inline constexpr int hc_verify_bytes = hc_verify_down_bytes + 8192 * 256 / 32 * 34;
void pack_hc_verify(const void* down, const void* up, void* panel, cudaStream_t stream);

// Two, three or eight tokens in the layout emitted by norm4_packed.
// With a verification panel, packed holds n * 256 temporary floats.
void mix_q8_packed(const void* down, const void* up, const float* normal, float* low,
                   float* x, int rows, cudaStream_t stream, int n, int candidate = hc_candidate::automatic,
                   const void* panel = nullptr, float* packed = nullptr);

// Q8x4 output projection, 4096 inputs to 2048 outputs, two to four tokens.
bool verify_q8_output(const void* weights, const float* x, float* y, cudaStream_t, int n);

// Shared expert, 2048 inputs to 512 outputs, including SwiGLU.
void gate_up_q8(const void* gate, const void* up, const float* x, float* hidden,
                cudaStream_t stream, int n = 1);

void decode_row(Encoding type, const void* weights, float* y,
                int cols, int row, cudaStream_t stream);

} // namespace ae::cuda
