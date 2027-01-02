#pragma once
#include <cuda_runtime_api.h>

namespace ae::stq::fusion {
// The packed prefill path already rounds at GEMM entry. Produce that
// representation in the preceding pointwise operation instead.
void activate(float* low,void* packed,int pitch,int n,cudaStream_t stream);
void mix(const float* norm,const float* gates,float* x,void* packed,int n,cudaStream_t stream);
void swiglu(const float* gate,const float* up,void* packed,int n,cudaStream_t stream);
void project_mix(const void* codes,const void* scales,const float* low,const float* norm,
                 float* x,int n,cudaStream_t stream);
}
