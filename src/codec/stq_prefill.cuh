#pragma once

// Included beside the W18 transform and dot kernels. One group spans the
// entire prefill chunk, even when hits are far apart in token order.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void multiply(uint4 w,__half2 x,__half2 y,float4& sum) {
    multiply(w,as_bits(x),as_bits(y),sum);
}

// The W18 tile is already in MMA A-fragment order after swapping its
// middle pairs. A lane reads both activation pairs for one token. Keep
// two independent FP32 accumulators so small residuals survive the dot.
template<int parts>
__device__ void mma_group(Matrix m,const float* input,float* partial,int part,
                          const int* order,int count) {
    const int lane=threadIdx.x, token=lane/4, pair=lane%4;
    const int tile=blockIdx.x*blockDim.y+threadIdx.y;
    const auto* row=input+order[min(token,count-1)]*m.inputs;
    float4 hi{},lo{};
    for (int k=part*16;k<m.inputs;k+=16*parts) {
        const auto z=reinterpret_cast<const float4*>(row+k)[pair];
        const auto w=fragment(m.tiles+(tile/2*m.inputs+k)*4+(tile%2)*32,lane);
        const auto a=__floats2half2_rn(z.x,z.y), b=__floats2half2_rn(z.z,z.w);
        multiply(w,a,b,hi);
        const auto ax=__half22float2(a), bx=__half22float2(b);
        multiply(w,__floats2half2_rn((z.x-ax.x)*1024.f,(z.y-ax.y)*1024.f),
                   __floats2half2_rn((z.z-bx.x)*1024.f,(z.w-bx.y)*1024.f),lo);
    }
    // The result fragment inverts the lane roles. Two token columns,
    // eight output channels per half, no cross-warp exchange.
    const int col=16*tile+lane/4;
    if (2*pair<count) {
        auto* dst=partial+(order[2*pair]*parts+part)*m.outputs+col;
        dst[0]=hi.x+lo.x/1024.f;
        dst[8]=hi.z+lo.z/1024.f;
    }
    if (2*pair+1<count) {
        auto* dst=partial+(order[2*pair+1]*parts+part)*m.outputs+col;
        dst[0]=hi.y+lo.y/1024.f;
        dst[8]=hi.w+lo.w/1024.f;
    }
}
#endif

template<bool down,bool tc>
__global__ void grouped_projection(const uint32_t* layer,const int* offsets,const int* order,
                                   const float* input,float* partial,int routes) {
    constexpr int batch=8, parts=down?1:gate_parts;
    const int key=blockIdx.y;
    const int expert=detail::bucket<true,batch>(offsets,key);
    const int start=offsets[expert];
    const int first=start+batch*(key-expert-start/batch);
    const int count=min(batch,offsets[expert+1]-first);
    if (count<=0) return;

    const int p=down?2:blockIdx.z/parts;
    const auto m=projection(layer,expert,p);
    if constexpr (!down) {
        input+=p*routes*width;
        partial+=p*routes*parts*hidden;
    }
    const int part=blockIdx.z%parts;
    order+=first;
#if __CUDA_ARCH__ >= 800
    if (tc && count>=3) {
        mma_group<parts>(m,input,partial,part,order,count);
        return;
    }
#endif
    // Specialize the common full tile. A tail reads exactly its live
    // route slots, preserving the same FP32 reduction as short windows.
    if (count==batch) dot<batch,parts,true,true>(m,input,partial,part,order);
    else if (count==1) dot<1,parts,true,true>(m,input,partial,part,order);
    else if (count<=4) dot<4,parts,true,true>(m,input,partial,part,order,count);
    else dot<batch,parts,true,true>(m,input,partial,part,order,count);
}

template<bool tc>
void prefill_impl(const uint32_t* layer,const float* x,const Routes* top,float* out,
             int rows,float* scratch,cudaStream_t s) {
    constexpr int warps=4;
    const int n=rows*top_k, groups=256+n/8;
    const dim3 threads(32,warps);
    auto* partial=scratch+n*2*width;
    auto* offsets=reinterpret_cast<int*>(scratch+route_width*n);
    auto* order=offsets+257;
    // Reuse the input buffer for temporary ranks before prepare runs.
    group_routes(top,rows,offsets,order,scratch,s);
    prepare<true><<<dim3(width/128,n,2),128,0,s>>>(layer,x,top,scratch);
    grouped_projection<false,tc><<<dim3(hidden/16/warps,groups,2*gate_parts),threads,0,s>>>(
        layer,offsets,order,scratch,partial,n);
    activate<true><<<dim3(hidden/128,n),128,0,s>>>(layer,top,partial,scratch);
    grouped_projection<true,tc><<<dim3(width/16/warps,groups),threads,0,s>>>(
        layer,offsets,order,scratch,partial,n);
    finish<<<dim3(width/128,n),128,0,s>>>(layer,top,partial,out);
}

void prefill(const uint32_t* layer,const float* x,const Routes* top,float* out,
             int rows,float* scratch,cudaStream_t s) {
    static const bool tc=[] {
        const auto* v=std::getenv("AE_W18_TC");
        return v && *v=='1';
    }();
    (tc?prefill_impl<true>:prefill_impl<false>)(layer,x,top,out,rows,scratch,s);
}
