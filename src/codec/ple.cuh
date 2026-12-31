#pragma once
#include <cuda_runtime_api.h>

namespace ae::cuda {
void expand_ple(const void* packed, float* expanded, cudaStream_t stream, int n=1);
}
