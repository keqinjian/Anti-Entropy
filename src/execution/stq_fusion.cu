#include "execution/stq_fusion.cuh"
#include <cuda_fp16.h>

namespace ae::stq::fusion {
namespace {
constexpr int width=2048, block=256;

__device__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

__global__ void activate_half(float* low,half* packed,int pitch) {
    auto* row=low+blockIdx.x*pitch;
    const int i=threadIdx.x;
    const float x=row[i]*.25f;
    packed[blockIdx.x*block+i]=__float2half_rn(x*sigmoid(x));
    if (pitch==260 && i<4) row[256+i]=2.f*sigmoid(row[256+i]*.25f);
}

__global__ void mix_half(const float* norm,const float* gates,float* x,half* packed) {
    const int i=blockIdx.x*block+threadIdx.x;
    float acc=0;
    #pragma unroll
    for (int c=0;c<4;++c) {
        const int j=(blockIdx.y*4+c)*width+i;
        acc+=norm[j]*sigmoid(gates[j]);
    }
    // Routing and selected experts still read the unrounded mixture.
    const int out=blockIdx.y*width+i;
    x[out]=acc*.25f;
    packed[out]=__float2half_rn(acc*.25f);
}

__global__ void swiglu_half(const float* gate,const float* up,half* packed) {
    const int i=blockIdx.x*block+threadIdx.x;
    const float x=gate[i];
    packed[i]=__float2half_rn(x*sigmoid(x)*up[i]);
}
}

void activate(float* low,void* packed,int pitch,int n,cudaStream_t s) {
    activate_half<<<n,block,0,s>>>(low,static_cast<half*>(packed),pitch);
}
void mix(const float* norm,const float* gates,float* x,void* packed,int n,cudaStream_t s) {
    mix_half<<<dim3(width/block,n),block,0,s>>>(norm,gates,x,static_cast<half*>(packed));
}
void swiglu(const float* gate,const float* up,void* packed,int n,cudaStream_t s) {
    swiglu_half<<<n*512/block,block,0,s>>>(gate,up,static_cast<half*>(packed));
}
} // namespace ae::stq::fusion
