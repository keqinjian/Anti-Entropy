#pragma once
#include "matvec.cuh"
#include <cuda_runtime_api.h>

namespace ae::cuda {
struct Routes;
// Up to four tokens. Equal expert ids share one unpack, across tokens.
// Supplying up fuses the two input projections and SwiGLU.
void direct_iq(Encoding type, const void* weights, const void* up, const float* x, float* y,
               int n, const Routes* top, const int* slots, cudaStream_t stream, int slot_bytes = 0,
               bool quartets = false);
// Unpacked Qwen4 IQ3 / IQ4 / Q4_K banks. A cache may pad all expert
// slots to the largest format. A zero stride selects the native GGUF size.
void grouped_iq(Encoding type, const void* weights, const float* x, float* y,
                int cols, int rows, int routes, const int* offsets, const int* order,
                const int* slots, int divisor, cudaStream_t stream, int slot_bytes = 0);

// Qwen4 Q6_K gate/up for short verification windows. X[n,2048] to
// hidden[n*8,512]. Supplying top for 2-4 rows bypasses offsets and order.
void gated_q6(const void* gate, const void* up, const float* x, float* hidden,
              int n, const int* offsets, const int* order, const int* slots,
              cudaStream_t stream, const Routes* top = nullptr);
void down_slots_q6(const void* down, const float* hidden, float* y, int n,
                   const Routes* top, const int* slots, cudaStream_t stream);

// Resident Qwen4 expert banks. One token reads top directly. Passing null
// offsets for 2-4 tokens groups top in a warp. Other batches use grouped()'s
// offsets and order.
void gated_q6x4(const void* gate, const void* up, const float* x, float* hidden,
                float* tmp, int n, const Routes* top, const int* offsets,
                const int* order, cudaStream_t stream);
void down_q6x4(const void* down, const float* hidden, float* y, int n,
               const Routes* top, const int* offsets, const int* order, cudaStream_t stream);

// Volta direct routes for 1-3 rows. A null Up selects the Down projection.
void volta_q6x4(const void* weights, const void* up, const float* x, float* y,
                int n, const Routes* top, cudaStream_t stream);
}
