#pragma once
#include <cuda_runtime_api.h>

namespace ae::ds {
// Scale is null for BF16 matrices. FP8 tiles have one exponent per 32x32.
struct Projection {
    const void* data;
    const unsigned char* scale;
    int rows, cols;
};

// The optional second projection shares input rows and produces a second
// contiguous output plane (gate and up in the shared expert).
void gemv(Projection matrix, const float* x, float* y, int batch, int groups,
          cudaStream_t stream, Projection second = {});
}
