#pragma once
#include "q6x4.detail.cuh"

namespace ae::cuda::detail::short_q8 {

// Four GGUF blocks span 136 bytes. Odd strips require 8-byte copies.
template<int offset=0>
__device__ __forceinline__ void copy8(uint2* dst,const uint2* src) {
#if __CUDA_ARCH__ >= 800
    const auto addr=unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0+%2],[%1+%2],8;"
                 :: "r"(addr),"l"(src),"n"(8*offset) : "memory");
#else
    dst[offset]=src[offset];
#endif
}

// Up to 64 partial dots per lane. Reduce each power-of-two group with
// the original 16,8,4,2,1 butterfly and let the same lanes write the tail.
template<int Count>
__device__ __forceinline__ void finish(float (&sums)[Count],float* y,int rows) {
    constexpr int group=Count>=32 ? 32 : Count>=16 ? 16 : 8;
    const int lane=threadIdx.x;
    float v[group];
    #pragma unroll
    for (int i=0;i<group;++i) v[i]=sums[i];
    const float answer=transpose_sum(v,lane);
    if (lane<group) y[lane/4*rows+lane%4]=answer;
    if constexpr (Count>group) {
        float tail[Count-group];
        #pragma unroll
        for (int i=group;i<Count;++i) tail[i-group]=sums[i];
        finish(tail,y+group/4*rows,rows);
    }
}

// Each warp owns four adjacent channels and consumes every token.
// Stream 128 columns at a time, preserving the 32-lane FP32 dot order.
template<class Weight,int N>
__device__ __forceinline__ void panel_rows(const Weight* __restrict__ weights,
                                            const float* __restrict__ x,
                                            float* __restrict__ y,int rows,int col) {
    constexpr bool raw=std::is_same_v<Weight,Q8>;
    __shared__ float4 input[2][N][32];
    [[maybe_unused]] __shared__ __align__(8) Q8 blocks[2][32][4];
    const int lane=threadIdx.x,warp=threadIdx.y;
    auto queue=[&](int k) {
        if constexpr (raw) {
            #pragma unroll
            for (int j=0;j<4;j+=2) {
                const int r=j+lane/16;
                auto* dst=reinterpret_cast<uint2*>(blocks[k&1][warp*4+r]);
                const auto* src=reinterpret_cast<const uint2*>(weights+(col+r)*64+4*k);
                copy8(dst+lane%16,src+lane%16);
                if (!(lane%16)) copy8<16>(dst,src);
            }
        }
        #pragma unroll
        for (int t=warp;t<N;t+=8)
            q6x4::copy16(&input[k&1][t][lane],reinterpret_cast<const float4*>(x+t*2048+k*128)+lane);
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };
    queue(0);
    float sums[N*4]={};
    #pragma unroll 1
    for (int k=0;k<16;++k) {
        [[maybe_unused]] char4 codes[4];
        [[maybe_unused]] uint2 scales[4];
        if constexpr (!raw) {
            #pragma unroll
            for (int r=0;r<4;++r) {
                const auto& tile=weights[col+r];
                codes[r]=tile.code[k][lane];
                scales[r]=reinterpret_cast<const uint2*>(tile.scale)[k];
            }
        }
        q6x4::wait_tile();
        if (k+1<16) queue(k+1);
        #pragma unroll
        for (int p=0;p<4;++p) {
            float w[4];
            #pragma unroll
            for (int r=0;r<4;++r) {
                if constexpr (raw) w[r]=value(blocks[k&1][warp*4+r],p*32+lane);
                else {
                    const auto bits=(p<2 ? scales[r].x : scales[r].y)>>(16*(p&1));
                    w[r]=__half2float(__ushort_as_half(bits))*reinterpret_cast<const i8*>(&codes[r])[p];
                }
            }
            #pragma unroll
            for (int t=0;t<N;++t) {
                const float v=reinterpret_cast<const float*>(input[k&1][t])[p*32+lane];
                #pragma unroll
                for (int r=0;r<4;++r) sums[t*4+r]=fmaf(w[r],v,sums[t*4+r]);
            }
        }
    }
    finish(sums,y+col,rows);
}

template<class Weight,int N>
__global__ __launch_bounds__(256,2)
void panel(const Weight* __restrict__ weights,const float* __restrict__ x,
           float* __restrict__ y,int rows) {
    panel_rows<Weight,N>(weights,x,y,rows,blockIdx.x*32+threadIdx.y*4);
}

template<class Weight>
inline bool launch(const void* weights,const float* x,float* y,int rows,int n,cudaStream_t stream) {
    auto run=[&](auto kernel) {
        kernel<<<rows/32,dim3(32,8),0,stream>>>(static_cast<const Weight*>(weights),x,y,rows);
        return true;
    };
    if (n==16) return run(panel<Weight,16>);
    if (n==12) return run(panel<Weight,12>);
    if constexpr (std::is_same_v<Weight,Q8>) {
        if (n==8) return run(panel<Weight,8>);
        if (n==6) return run(panel<Weight,6>);
        if (n==4) return run(panel<Weight,4>);
    }
    return false;
}
} // namespace ae::cuda::detail::short_q8
