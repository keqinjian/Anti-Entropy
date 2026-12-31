#pragma once
#include "backends/qwen_ops.cuh"
#include "dense_panels.cuh"
#include "q8_product.cuh"

namespace ae::cuda::detail::q8_product::block32 {
struct Mixer {
    using Shape=ProjectionSlices<false>;
    static constexpr int k=Shape::k, m=Shape::m, n=Shape::n, slices=Shape::count;
    static constexpr int padded=(m+31)/32*32, groups=k/32, tokens=2;
    static constexpr int weights=padded*k/512, inputs=n*k/256;
    static constexpr size_t bytes=weights*(sizeof(Weight)+8*sizeof(float2))+
        inputs*(sizeof(Activation)+8*sizeof(float))+slices*n*m*sizeof(float);
};

// Native Q8_0 has the same codes and per-group scales as Q8x4. Pad only
// the last tile containing the four injection coefficients.
__global__ void pack_hc(const Q8* src,Weight* weights,float2* scales) {
    const int lane=threadIdx.x, row=blockIdx.y*16+lane/4;
    const int g=blockIdx.x*8+threadIdx.y, p=blockIdx.y*Mixer::groups+g;
    auto read=[&](int r,int& a,int& b) {
        if (r>=Mixer::m) return 0.f;
        const auto& w=src[r*Mixer::groups+g];
        memcpy(&a,w.q+4*(lane%4),4);
        memcpy(&b,w.q+4*(lane%4)+16,4);
        return __half2float(w.d);
    };
    int4 v{};
    const float a=read(row,v.x,v.z), b=read(row+8,v.y,v.w);
    weights[p].q[lane]=v;
    if (!(lane%4)) scales[p*8+lane/4]=make_float2(a,b);
}

__global__ __launch_bounds__(256,2)
void project_mixer(const Weight* w,const Activation* x,const float2* sw,const float* sx,float* out) {
    using S=Mixer;
    product<2,S::tokens,Q8Kernel::block32,S::slices>(w,x,sw,sx,out,S::m,S::groups,S::n);
}

// The retained up projection never touches this slab. Reuse the packed
// weights across all full panels, then let the old activation add the
// five partials in order before applying SiLU and the injection sigmoid.
inline void mixer(const void* src,const float* x,float* y,void* scratch,cudaStream_t stream,float* packed) {
    using S=Mixer;
    auto* w=static_cast<Weight*>(scratch);
    auto* sw=reinterpret_cast<float2*>(w+S::weights);
    auto* a=reinterpret_cast<Activation*>(sw+8*S::weights);
    auto* sx=reinterpret_cast<float*>(a+S::inputs);
    auto* out=sx+8*S::inputs;
    const dim3 threads(32,8);
    if (src) pack_hc<<<dim3(S::groups/8,S::padded/16),threads,0,stream>>>(
        static_cast<const Q8*>(src),w,sw);
    split<S::k,true><<<dim3(S::groups/8,S::n/8),threads,0,stream>>>(reinterpret_cast<const float4*>(x),a,sx,S::n);
    constexpr int tiles=S::padded/32*(S::n/8)/S::tokens/8;
    project_mixer<<<dim3(tiles,S::slices),threads,0,stream>>>(w,a,sw,sx,out);
    activate_hc(y,stream,S::n,packed,S::m,out);
}
}
