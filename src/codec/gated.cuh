#pragma once
#include <cuda_runtime_api.h>

namespace ae::cuda {
struct Routes;
// Qwen4 Q6_K gate/up for short verification windows. X[n,2048] to
// hidden[n*8,512], using the same expert offsets and order as grouped().
void gated_q6(const void* gate, const void* up, const float* x, float* hidden,
              int n, const int* offsets, const int* order, const int* slots,
              cudaStream_t stream);

// Resident Qwen4 expert banks. One token reads top directly. Passing null
// offsets for 2-4 tokens groups top in a warp. Other batches use grouped()'s
// offsets and order.
void gated_q6x4(const void* gate, const void* up, const float* x, float* hidden,
                float* tmp, int n, const Routes* top, const int* offsets,
                const int* order, cudaStream_t stream);
void down_q6x4(const void* down, const float* hidden, float* y, int n,
               const Routes* top, const int* offsets, const int* order, cudaStream_t stream);
}
