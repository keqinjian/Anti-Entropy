#pragma once

// Private to qwen_ops.cu. A tile covers 128 tokens and the same 16
// channels of each stream. Only the mixed result leaves the registers.
namespace hc_half {
constexpr int rows=128, channels=16, warps=rows/32;

#if __CUDA_ARCH__ >= 800
struct Tile {
    int4 x[rows][4], w[streams*channels][4];
};

__device__ __forceinline__ void copy(int4* dst,const int4* src) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
                 "r"(unsigned(__cvta_generic_to_shared(dst))),"l"(src) : "memory");
}

// XOR the high two row bits of each eight-row group into the K index
// so ldmatrix reads all 32 banks without padding.
__device__ __forceinline__ int4 fragment(const int4 (*tile)[4],int row,int k) {
    const auto* src=&tile[row+threadIdx.x%16][(k+threadIdx.x/16)^((threadIdx.x/2)%4)];
    int4 v;
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
        : "r"(unsigned(__cvta_generic_to_shared(src))) : "memory");
    return v;
}

__device__ __forceinline__ void dot(int4 a,int b0,int b1,float2& lo,float2& hi) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(lo.x),"+f"(lo.y),"+f"(hi.x),"+f"(hi.y)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
#endif

__global__ __launch_bounds__(32*warps,4)
void project(const int4* __restrict__ weights,const int4* __restrict__ packed,
             const float2* __restrict__ residual,const float2* __restrict__ gamma,
             const float* __restrict__ scales,float2* __restrict__ out) {
#if __CUDA_ARCH__ >= 800
    const int lane=threadIdx.x, warp=threadIdx.y;
    const int first=blockIdx.y*rows, channel=blockIdx.x*channels;
    const int r=32*warp;
    __shared__ Tile tile[2];
    auto queue=[&](int step) {
        auto& dst=tile[step%2];
        const int k=step*4+lane%4;
        #pragma unroll
        for (int i=8*warp+lane/4;i<rows;i+=8*warps) {
            const int j=(lane%4)^((i/2)%4);
            copy(&dst.x[i][j],packed+(first+i)*32+k);
            if (i<channels*streams) {
                const int w=(i/channels)*width+channel+i%channels;
                copy(&dst.w[i][j],weights+w*32+k);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // A warp covers 32 rows x 16 channels x 4 streams. Keep all four
    // dot products in the same lane, accumulated in ascending K order.
    float2 acc[4][2][streams]={};
    queue(0);
    #pragma unroll
    for (int step=0;step<8;++step) {
        if (step<7) {
            queue(step+1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const auto& src=tile[step%2];
        #pragma unroll
        for (int k=0;k<4;k+=2) {
            const int4 a[2]={fragment(src.x,r,k),fragment(src.x,r+16,k)};
            #pragma unroll
            for (int s=0;s<streams;++s) {
                const int4 b=fragment(src.w,s*channels,k);
                #pragma unroll
                for (int i=0;i<2;++i) {
                    dot(a[i],b.x,b.z,acc[2*i][0][s],acc[2*i+1][0][s]);
                    dot(a[i],b.y,b.w,acc[2*i][1][s],acc[2*i+1][1][s]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<4;++i) {
        const int row=first+r+8*i+lane/4;
        #pragma unroll
        for (int j=0;j<2;++j) {
            const int col=channel/2+4*j+lane%4;
            auto& gate=acc[i][j];
            activate_gates(gate);
            float2 y={};
            #pragma unroll
            for (int s=0;s<streams;++s) {
                const float2 h=residual[(row*streams+s)*(width/2)+col];
                const float2 g=gamma[s*(width/2)+col];
                const float scale=scales[row*streams+s];
                y.x+=(h.x*scale*g.x)*gate[s].x;
                y.y+=(h.y*scale*g.y)*gate[s].y;
            }
            out[row*(width/2)+col]=make_float2(y.x*.25f,y.y*.25f);
        }
    }
#endif
}
}
