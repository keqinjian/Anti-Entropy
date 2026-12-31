#include "codec/ple.cuh"
#include <cuda_fp16.h>

namespace ae::cuda {
namespace {
__global__ void unpack(const signed char* q, float* result) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const auto* block = q + (i>>5)*34;
    const float scale = __half2float(*reinterpret_cast<const __half*>(block));
    result[i] = scale * block[2+(i&31)];
}
}

void expand_ple(const void* packed, float* expanded, cudaStream_t stream, int n) {
    unpack<<<16*n,128,0,stream>>>(static_cast<const signed char*>(packed),expanded);
}
}
