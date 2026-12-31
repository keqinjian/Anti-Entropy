#pragma once
#include <cuda_runtime.h>

namespace ae::cuda::detail {
// Residuals stay within half a step. Base 252 leaves one signed
// code in reserve on either side for FP32 rounding.
constexpr float inverse_radix=1.f/252;

__device__ __forceinline__ char4 take_digit(float4& x,float scale,float inv) {
    const auto q=make_char4(__float2int_rn(x.x*inv),__float2int_rn(x.y*inv),
                            __float2int_rn(x.z*inv),__float2int_rn(x.w*inv));
    x.x=fmaf(-float(q.x),scale,x.x);
    x.y=fmaf(-float(q.y),scale,x.y);
    x.z=fmaf(-float(q.z),scale,x.z);
    x.w=fmaf(-float(q.w),scale,x.w);
    return q;
}

__device__ __forceinline__ unsigned transpose4(uint4 u,int r) {
    const int sel=0x40+r*17;
    return __byte_perm(__byte_perm(u.x,u.y,sel),__byte_perm(u.z,u.w,sel),0x5410);
}
}
