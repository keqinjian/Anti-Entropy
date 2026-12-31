#pragma once
#include "winner.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ae::cuda::bounded {
constexpr int cols=2048, groups=cols/32;

// For either plane, byte i of q[g] holds lanes i and i+16 (MSB first).
// Keep scales next to the high nibbles so screening reads one plane.
struct Row {
    int4 q[groups];
    __half scale[groups];
};
struct Low { int4 q[groups]; };
static_assert(sizeof(Row)==1152 && sizeof(Low)==1024);
static_assert(sizeof(Row)+sizeof(Low)+sizeof(float2)==storage(1));

__device__ __forceinline__ float add(float x) {
    #pragma unroll
    for (int i=16;i;i>>=1) x+=__shfl_down_sync(0xffffffffu,x,i);
    return x;
}

struct Panel {
    const Row* hi;
    const Low* lo;
    const float2* norms;

    __host__ __device__ Panel(const void* data,int rows)
        : hi(static_cast<const Row*>(data)), lo(reinterpret_cast<const Low*>(hi+rows)),
          norms(reinterpret_cast<const float2*>(lo+rows)) {}

    // Fetch two consecutive groups with one aligned 32-byte load per
    // plane per warp. Lanes 0..15 fetch the even group, 16..31 the odd.
    // Exchange halves, then rotate to place each lane's two nibble pairs
    // at bits (0,8) and (16,24), always even group first.
    __device__ __forceinline__ float2 pair(int row,int k,int lane) const {
        const int i=32*k+lane;
        const unsigned h=reinterpret_cast<const unsigned char*>(hi[row].q)[i];
        const unsigned l=reinterpret_cast<const unsigned char*>(lo[row].q)[i];
        const unsigned own=(h<<8)|l;
        const unsigned both=own|(__shfl_xor_sync(0xffffffffu,own,16)<<16);
        const unsigned v=__funnelshift_r(both,both,lane<16 ? 4 : 16);
        const unsigned q=(v&0x000f000fu)|((v>>4)&0x00f000f0u);
        const float2 d=__half22float2(reinterpret_cast<const __half2*>(hi[row].scale)[k]);
        return make_float2(d.x*static_cast<signed char>(q),d.y*static_cast<signed char>(q>>16));
    }

    // One warp per vocabulary row. Preserve all 64 ordered FMAs per
    // lane in the full, draft and candidate dots, including partial tiles.
    template<int N>
    __device__ __forceinline__ void product(int row,const float* x,int lane,
                                            float (&sums)[N],int valid=N) const {
        #pragma unroll 4
        for (int k=0;k<groups/2;++k) {
            const auto w=pair(row,k,lane);
            #pragma unroll
            for (int j=0;j<N;++j) {
                const auto* a=x+(j<valid ? j : 0)*cols+64*k+lane;
                sums[j]=fmaf(w.x,a[0],sums[j]);
                sums[j]=fmaf(w.y,a[32],sums[j]);
            }
        }
    }

    __device__ __forceinline__ float dot(int row,const float* x,int lane) const {
        float sum[1]{};
        product(row,x,lane,sum);
        return add(sum[0]);
    }
};
} // namespace ae::cuda::bounded
