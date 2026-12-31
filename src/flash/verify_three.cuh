#pragma once

#include "codec/matvec.detail.cuh"
#include "codec/verify_output.cuh"
#include "kernels.cuh"
#include <type_traits>

namespace ae::flash::gpu::triple {
using cuda::detail::Q6;
using cuda::detail::Q8;
using cuda::detail::Q8x4;
using cuda::detail::BF;

__global__ void interleave(const float* x,float4* out,int cols) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    out[k]=make_float4(x[k],x[cols+k],x[2*cols+k],0);
}

// On wide matrices one warp reuses each decoded weight across all tokens.
// On narrow projections, give each token a warp in the same thread block.
template<class T,int cols,bool wide,int depth>
__global__ void multiply(const T* __restrict__ weights,const float* __restrict__ x,
                         float* out,int pitch) {
    constexpr int n=wide ? 3 : 1;
    const int row=wide ? blockIdx.x*4+threadIdx.y : blockIdx.x;
    const int lane=threadIdx.x,first=wide ? 0 : threadIdx.y;
    constexpr int blocks=cols/cuda::detail::width<T>;
    const auto* w=weights+row*blocks;
    float z[n]{};
    constexpr int planes=std::is_same_v<T,Q6> ? 8 : 1;
    #pragma unroll depth
    for (int b=0;b<cols/(32*planes);++b) {
        #pragma unroll
        for (int j=0;j<planes;++j) {
            const int k=(b*planes+j)*32+lane;
            float v;
            if constexpr (std::is_same_v<T,Q6>) v=cuda::detail::q6(w[b],j,lane);
            else v=cuda::detail::value(w,k);
            if constexpr (wide) {
                const auto a=reinterpret_cast<const float4*>(x)[k];
                z[0]=fmaf(v,a.x,z[0]);
                z[1]=fmaf(v,a.y,z[1]);
                z[2]=fmaf(v,a.z,z[2]);
            } else z[0]=fmaf(v,x[first*cols+k],z[0]);
        }
    }
    #pragma unroll
    for (int t=0;t<n;++t) {
        float sum=z[t];
        #pragma unroll
        for (int j=16;j;j/=2) sum+=__shfl_down_sync(0xffffffffu,sum,j);
        if (!lane) out[(first+t)*pitch+row]=sum;
    }
}

// All three rows stay in shared memory for the full 6144-column dot.
inline constexpr int output_bytes=3*6144*sizeof(float);
__global__ __launch_bounds__(1024) void packed_output(const Q8x4* w,const float4* x,float* out,int pitch) {
    extern __shared__ float4 cache[];
    cuda::detail::verify_channels<3,6144,32>(w,x,out,pitch,cache);
}

inline bool run(cudaStream_t s,Matrix m,const float* x,float* out,int pitch,float* scratch) {
    pitch=pitch ? pitch : m.out;
    if (m.code==Code::Q8x4 && m.cols==6144 && m.out==2560 && reinterpret_cast<std::uintptr_t>(x)%16==0) {
        packed_output<<<m.out/32,dim3(32,32),output_bytes,s>>>(reinterpret_cast<const Q8x4*>(m.weights),
            reinterpret_cast<const float4*>(x),out,pitch);
        return true;
    }
    if (m.cols==2560 && m.out>=48 && m.out<=512) {
        const dim3 threads(32,3);
        if (m.code==Code::BF16)
            multiply<BF,2560,false,16><<<m.out,threads,0,s>>>(reinterpret_cast<const BF*>(m.weights),x,out,pitch);
        else if (m.code==Code::Q6)
            multiply<Q6,2560,false,1><<<m.out,threads,0,s>>>(reinterpret_cast<const Q6*>(m.weights),x,out,pitch);
        else return false;
        return true;
    }
    // The caller lends the retired low-rank or QKV buffer, distinct
    // from both the input and the destination for the entire projection.
    const bool q6=m.code==Code::Q6 && m.cols==2560 && m.out>=4096;
    const bool q8=m.code==Code::Q8 && m.cols==6144 && m.out==2560;
    if (!(q6 || q8) || m.out%4) return false;
    interleave<<<m.cols/256,256,0,s>>>(x,reinterpret_cast<float4*>(scratch),m.cols);
    const dim3 threads(32,4);
    if (q8)
        multiply<Q8,6144,true,8><<<m.out/4,threads,0,s>>>(reinterpret_cast<const Q8*>(m.weights),scratch,out,pitch);
    else if (m.out>65536)
        multiply<Q6,2560,true,2><<<m.out/4,threads,0,s>>>(reinterpret_cast<const Q6*>(m.weights),scratch,out,pitch);
    else
        multiply<Q6,2560,true,1><<<m.out/4,threads,0,s>>>(reinterpret_cast<const Q6*>(m.weights),scratch,out,pitch);
    return true;
}
} // namespace ae::flash::gpu::triple
