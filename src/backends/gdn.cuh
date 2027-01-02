#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

namespace ae::cuda {

// Qwen4-35B GGUF order: Q16 | K16 | V32 | Z32 (width 128), beta32 | alpha32.
// Each layer starts with zero history [3,8192] and state [32,128 V,128 K].
// One step advances both in place and emits 4096 floats for ssm_out.
void gdn(const float* qkvz, const float* beta_alpha, const float* conv_w,
         const float* decay_w, const float* dt_bias, const float* norm,
         float* history, float* state, float* out, cudaStream_t stream);

// Grouped prefill may borrow this many floats per token, aligned to 128 bytes.
inline constexpr int gdn_prefill_floats = 8704;
inline constexpr int gdn_compact_prefill_floats = 6656;
inline constexpr int gdn_flash_prefill_floats = 10752;

// Bound the working set of a single recurrent sequence. Volta runs
// faster with the whole window. Callers without a stage keep the tile cap.
inline constexpr int gdn_tile_rows = 512;
inline constexpr std::size_t gdn_scratch_rows(std::size_t n, int sm = 0) {
#ifdef AE_GDN_TILING
    if ((!sm || sm >= 80) && n > gdn_tile_rows) return gdn_tile_rows;
#endif
    return n;
}

inline constexpr unsigned gdn_35_scratch_floats(unsigned n, int heads) {
    const auto pitch = heads == 48 ? gdn_flash_prefill_floats : gdn_compact_prefill_floats;
    return n < 8 ? 0 : unsigned(gdn_scratch_rows(n)) * pitch;
}

// n contiguous rows per input/output, sharing one recurrent sequence.
// The updated history and state describe the end of the span.
void gdn_batch(const float* qkvz, const float* beta_alpha, const float* conv_w,
               const float* decay_w, const float* dt_bias, const float* norm,
               float* history, float* state, float* out, int n, cudaStream_t stream,
               float* scratch = nullptr);

// Check once on the stage's current device before enabling block prefill.
bool gdn_block_supported();

// With half_out, out is scratch and the projection consumes half_out directly.
// Block prefill uses compensated FP16 products and FP32 state and normalization.
void gdn_prefill(const float* qkvz, const float* beta_alpha, const float* conv_w,
                 const float* decay_w, const float* dt_bias, const float* norm,
                 float* history, float* state, float* out, int n, cudaStream_t stream,
                 float* scratch, int capacity, void* half_out = nullptr, bool block = false);

// One token per independent sequence. Inputs and output remain dense,
// but each lane advances only its own convolution history and state.
struct GdnLanes {
    float* history[8];
    float* state[8];
};

void gdn_lanes(const float* qkvz, const float* beta_alpha, const float* conv_w,
               const float* decay_w, const float* dt_bias, const float* norm,
               GdnLanes lanes, float* out, int n, cudaStream_t stream);

// Every draft row transforms S into decay*S + outer(delta,key).
// Store just those factors and the raw convolution input. The first row
// is already committed. Rejected suffixes never touch the final state.
template<int heads>
struct GdnRecord {
    float input[(32 + heads) * 128], key[2048], delta[heads * 128], decay[heads];
};
using GdnUpdate = GdnRecord<32>;
using GdnUpdate35 = GdnRecord<48>;

// Contiguous [lane,step] rows. Each layer owns [n,steps-1] update records.
void gdn_verify(const float* qkvz, const float* beta_alpha, const float* conv_w,
                const float* decay_w, const float* dt_bias, const float* norm,
                GdnLanes lanes, float* out, int n, int steps, GdnUpdate* updates, cudaStream_t);

// State pointers point to layer zero. The accepted counts exclude the
// unconditional first row. Apply the chosen prefix in original FMA order.
struct GdnPrefix {
    float* history[8];
    int accepted[8];
};
void gdn_commit(const GdnPrefix&, const GdnUpdate*, int layers, int n, int steps, cudaStream_t);
void gdn_commit(const GdnPrefix&, const GdnUpdate35*, int layers, int n, int steps, cudaStream_t);

// Two-row verification. Defer advances the accepted convolution history.
// Apply its matrix update exactly once, either in the next resume with the
// same lane order and a device acceptance mask, or by draining first.
void gdn_resume(const float* qkvz, const float* beta_alpha, const float* conv_w,
                const float* decay_w, const float* dt_bias, const float* norm,
                GdnLanes lanes, float* out, int n, GdnUpdate* updates, const int* mask, cudaStream_t);
void gdn_defer(const GdnPrefix&, GdnUpdate*, int layers, int n, cudaStream_t);
void gdn_drain(const GdnPrefix&, const GdnUpdate*, int layers, int n, cudaStream_t);

// Single sequence, variable verification width. Each layer reserves a fixed
// pitch of records across windows. The pending count lives on the device.
struct GdnCarry {
    GdnUpdate* records;
    int* pending;
    int pitch;
};
void gdn_carry(const float* qkvz, const float* beta_alpha, const float* conv_w,
               const float* decay_w, const float* dt_bias, const float* norm,
               float* history, float* state, float* out, int steps, GdnCarry, cudaStream_t);
void gdn_defer_window(float* history, GdnCarry, int layers, int accepted, cudaStream_t);
void gdn_drain_window(float* history, GdnCarry, int layers, cudaStream_t);

// Qwen3.5 2B uses Q16 | K16 | V16 | Z16 and beta16 | alpha16.
// This variant multiplies the normalized state by SiLU(Z), with history
// [3,6144] and state [16,128 V,128 K]. Without slots the rows form one
// sequence. With slots, row j advances state at slots[j] * stride floats.
// Bonsai 27B uses V48 | Z48 and emits grouped heads for folded ssm_out.
void gdn_35(const float* qkvz, const float* beta_alpha, const float* conv_w,
            const float* decay_w, const float* dt_bias, const float* norm,
            float* history, float* state, float* out, int n, cudaStream_t stream,
            const int* slots = nullptr, std::size_t stride = 0, int heads = 16,
            float* scratch = nullptr, GdnUpdate35* proposals = nullptr);

// Qwen3.8 Flash Next: Q16 | K16 | V48 | Z48 and beta48 | alpha48.
// History [3,10240] and recurrent state [48,128,128] belong to one sequence.
void gdn_flash(const float* qkvz, const float* beta_alpha, const float* conv_w,
               const float* decay_w, const float* dt_bias, const float* norm,
               float* history, float* state, float* out, int n, cudaStream_t stream,
               float* scratch = nullptr);
// A non-null tape records a speculative segment without committing its state.
void gdn_flash(const float* qkvz, const float* beta_alpha, const float* conv_w,
               const float* decay_w, const float* dt_bias, const float* norm,
               float* history, float* state, float* out, int n, cudaStream_t stream,
               float* scratch, GdnUpdate35* proposals);

} // namespace ae::cuda
