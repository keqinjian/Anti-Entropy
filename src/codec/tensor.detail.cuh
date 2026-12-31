#pragma once
#include "matvec.detail.cuh"
#include <cublas_v2.h>

namespace ae::cuda::detail {
// The low term is stored 2^11 times larger to preserve small residuals.
// Pair mode uses the same four bytes per coefficient as retained FP32.
constexpr float residual_gain=2048.f;
template<bool pair,class T>
__global__ void half_planes(const T* src,__half* out,int count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const float v=value(src,i);
    const __half h=__float2half_rn(v);
    out[i]=h;
    if constexpr (pair) out[i+count]=__float2half_rn((v-__half2float(h))*residual_gain);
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
        if (pair) half_planes<true><<<(count+255)/256,256,0,s>>>(p,out,count);
        else half_planes<false><<<(count+255)/256,256,0,s>>>(p,out,count);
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
