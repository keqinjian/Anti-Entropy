#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <string>

namespace ae::cuda::bunny {

// Optional local measurements. The caller owns arithmetic and resource checks.
// A miss leaves its existing heuristic in charge.
void load();
std::string binding(int device);
int hc(int n,cudaStream_t stream);
int q8(int m,int n,bool retained,std::size_t scratch,cudaStream_t stream);

} // namespace ae::cuda::bunny
