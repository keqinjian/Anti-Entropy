#pragma once
#include "matvec.detail.cuh"
#include <cublas_v2.h>

namespace ae::cuda::detail {
// The low term is stored 2^11 times larger to preserve small residuals.
// Pair mode uses the same four bytes per coefficient as retained FP32.
constexpr float residual_gain=2048.f;
// A warp owns a complete K block. Unrolled 32-value planes reuse scale
// and code bytes in registers, writing each output plane contiguously.
template<class T>
constexpr int planes_per_lane=width<T> == 256 ? 8 : 1;

template<bool pair,class T,class Out>
__global__ void expand_planes(const T* __restrict__ src,Out* __restrict__ out,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr int planes=planes_per_lane<T>;
    if (i>=count/planes) return;
    #pragma unroll
    for (int p=0;p<planes;++p) {
        int j=i;
        float v;
        if constexpr (planes==8) {
            j=i/32*256+p*32+i%32;
            v=plane_value(src[i/32],p,i%32);
        } else v=value(src,i);
        if constexpr (std::is_same_v<Out,float>) out[j]=v;
        else {
            const auto h=__float2half_rn(v);
            out[j]=h;
            if constexpr (pair) out[j+count]=__float2half_rn((v-__half2float(h))*residual_gain);
        }
    }
}

template<bool pair,class T,class Out>
inline void expand(const T* src,Out* out,int count,cudaStream_t s) {
    constexpr int step=256*planes_per_lane<T>;
    expand_planes<pair><<<(count+step-1)/step,256,0,s>>>(src,out,count);
}

__global__ void half4(const float4* src,__half2* out,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const auto v=src[i];
    out[2*i]=__floats2half2_rn(v.x,v.y);
    out[2*i+1]=__floats2half2_rn(v.z,v.w);
}

inline void split_half(Encoding enc,const void* raw,__half* out,int count,bool pair,cudaStream_t s) {
    if (!pair && enc==Encoding::F32 && count%4==0 && reinterpret_cast<std::uintptr_t>(raw)%16==0) {
        half4<<<(count+1023)/1024,256,0,s>>>(static_cast<const float4*>(raw),reinterpret_cast<__half2*>(out),count/4);
        return;
    }
    dispatch(enc,[=](auto tag) {
        auto p=static_cast<decltype(tag)>(raw);
        if (pair) expand<true>(p,out,count,s);
        else expand<false>(p,out,count,s);
    });
}

// All three products accumulate into FP32. Add the leading term last so
// small corrections do not traverse the reduction of the largest term.
inline cublasStatus_t tensor_dot(cublasHandle_t h,const __half* w,const __half* x,float* y,
                                 int m,int n,int k,int pitch,bool pair) {
    auto dot=[&](const __half* a,const __half* b,float alpha,float beta) {
        return cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&alpha,a,CUDA_R_16F,k,
                           b,CUDA_R_16F,k,&beta,y,CUDA_R_32F,pitch,CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };
    if (pair) {
        auto rc=dot(w+m*k,x,1.f/residual_gain,0.f);
        if (rc!=CUBLAS_STATUS_SUCCESS) return rc;
        rc=dot(w,x+n*k,1.f/residual_gain,1.f);
        if (rc!=CUBLAS_STATUS_SUCCESS) return rc;
    }
    return dot(w,x,1.f,pair?1.f:0.f);
}
}
