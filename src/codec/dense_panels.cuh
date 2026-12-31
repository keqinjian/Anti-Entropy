#pragma once
#include "matvec.detail.cuh"

namespace ae::cuda::detail {

// For each original split-K interval, choose a slightly wider aligned
// window into X. Only the matching weights are nonzero in that window.
// This lets cuBLAS read X in place, with one stride between intervals.
template<bool Pair> struct ProjectionSlices {
    static constexpr int k=Pair ? 2048 : 8192, m=Pair ? 1024 : 260;
    static constexpr int n=Pair ? 4096 : 1024, count=Pair ? 3 : 5;
    // The larger result fits in L2 when accumulated in one buffer.
    static constexpr int batches=Pair ? 1 : count;
    static constexpr int split=(k+count-1)/count;
    static constexpr int stride=Pair ? 672 : 1632;
    static constexpr int width=k-(count-1)*stride;
    static_assert(width%32==0 && stride<=split && (count-2)*stride+width>=(count-1)*split);
};

template<bool Pair>
__global__ void sliced_weights(const Q8* first,const Q8* second,float* out) {
    using P=ProjectionSlices<Pair>;
    __shared__ float tile[32][33];
    const int lane=threadIdx.x, stripe=blockIdx.z;
    const int row=blockIdx.y*32, col=blockIdx.x*32;
    const int j=stripe*P::stride+col+lane;
    const int lo=stripe*P::split;
    const bool valid=j>=lo && j<lo+P::split;
    const bool up=Pair && row>=P::m/2;
    const auto* src=up?second:first;
    const int base=up?row-P::m/2:row;
    #pragma unroll
    for (int i=threadIdx.y;i<32;i+=8)
        tile[i][lane]=valid && row+i<P::m ? value(src,(base+i)*P::k+j) : 0.f;
    __syncthreads();
    if (row+lane<P::m) {
        #pragma unroll
        for (int i=threadIdx.y;i<32;i+=8)
            out[(stripe*P::width+col+i)*P::m+row+lane]=tile[lane][i];
    }
}

// Preserve the in-place reference's left-to-right FP32 additions. For
// the two shared projections consume both halves before writing a row.
template<bool Pair>
__global__ void reduce_slices(const float* parts,float* out) {
    using P=ProjectionSlices<Pair>;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto sum=[&](int index) {
        float v=parts[index];
        #pragma unroll
        for (int d=1;d<P::batches;++d) v+=parts[d*P::m*P::n+index];
        return v;
    };
    if constexpr (Pair) {
        const int j=i/(P::m/2)*P::m+i%(P::m/2);
        const float a=sum(j),b=sum(j+P::m/2);
        out[i]=a*(1.f/(1.f+expf(-a)))*b;
    } else out[i]=sum(i);
}
}
