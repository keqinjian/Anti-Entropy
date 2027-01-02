#pragma once
#include <cuda_runtime_api.h>

namespace ae::cuda {
// Resolve a kernel common to every CUDA build without submitting work.
cudaError_t check_kernel_image();
inline constexpr int greedy_parallel_min=32768;
// Device rows [n,cols] -> device token IDs [n], with ties broken by lower ID.
// -Inf masks a token. An all-masked row returns -1, NaN or +Inf returns -2.
// Optional scratch[n,256] enables a parallel reduction across large rows.
// For that path upper[n] estimates a ceiling on each winner's unit-temperature
// probability using one representative per partition. Never used for sampling.
void greedy(const float* logits, int* ids, int cols, int n, cudaStream_t stream,
            float* scratch = nullptr, float* upper = nullptr);
}
