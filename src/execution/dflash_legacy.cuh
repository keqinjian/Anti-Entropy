#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ae::draft::df {
namespace legacy {

// One warp reads a column of W^T once for up to eight draft positions.
// DFlash projections have K divisible by 128. Expand packed BF16 pairs by
// shifting the exponent into place, retaining values outside FP16 range.
template<int Batch>
__global__ void project(const uint2* weights,const uint2* x,__nv_bfloat16* y,
                        int rows,int pitch,int cols) {
    const int lane=threadIdx.x, col=blockIdx.x*blockDim.y+threadIdx.y;
    const int first=blockIdx.y*Batch;
    if (col>=cols) return;
    float sums[Batch]={};
    for (int i=lane;i<pitch;i+=32) {
        const uint2 w=weights[col*pitch+i];
        const float a=__uint_as_float(w.x<<16), b=__uint_as_float(w.x&0xffff0000u);
        const float c=__uint_as_float(w.y<<16), d=__uint_as_float(w.y&0xffff0000u);
        #pragma unroll
        for (int j=0;j<Batch;++j) {
            if (first+j>=rows) continue;
            const uint2 v=x[(first+j)*pitch+i];
            sums[j]+=a*__uint_as_float(v.x<<16);
            sums[j]+=b*__uint_as_float(v.x&0xffff0000u);
            sums[j]+=c*__uint_as_float(v.y<<16);
            sums[j]+=d*__uint_as_float(v.y&0xffff0000u);
        }
    }
    #pragma unroll
    for (int j=0;j<Batch;++j) {
        if (first+j>=rows) break;
        float total=sums[j];
        for (int step=16;step;step/=2)
            total+=__shfl_down_sync(0xffffffff,total,step);
        if (!lane) y[(first+j)*cols+col]=__float2bfloat16(total);
    }
}

template<int Batch>
inline void run(const __nv_bfloat16* weights,const __nv_bfloat16* x,__nv_bfloat16* y,
                int rows,int in,int cols,cudaStream_t stream) {
    constexpr int warps=4;
    dim3 grid((cols+warps-1)/warps,(rows+Batch-1)/Batch);
    project<Batch><<<grid,dim3(32,warps),0,stream>>>(
        reinterpret_cast<const uint2*>(weights),reinterpret_cast<const uint2*>(x),
        y,rows,in/4,cols);
}
} // namespace legacy

inline void legacy_mm(const __nv_bfloat16* w,const __nv_bfloat16* input,__nv_bfloat16* out,
                      int rows,int in,int cols,cudaStream_t stream) {
    const auto run=rows==1 ? legacy::run<1> : rows<=4 ? legacy::run<4> : legacy::run<8>;
    run(w,input,out,rows,in,cols,stream);
}
} // namespace ae::draft::df
