#pragma once
#include "draft_ops.cuh"
#include "backends/warp.cuh"
#include "codec/winner_filter.cuh"
#include "codec/matvec.detail.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace ae::flash::gpu::screen {
constexpr int cols=2560, groups=cols/32, blocks=cols/256;
constexpr unsigned all=0xffffffffu;

// Eight rows occupy exactly the original 16,800 bytes. The quick scan
// streams the offset-binary high nibbles, scales and d. The two residual bits
// stay cold until a candidate needs an exact dot or an RT projection.
struct Tile {
    struct Row {
        int4 q[groups];
        char2 scale[groups];
    } rows[8];
    __half d[8][blocks];
    unsigned short low[8][blocks][32];
};
static_assert(sizeof(Tile)==8*blocks*sizeof(cuda::detail::Q6));

__device__ __forceinline__ float weight(const Tile* tiles,int id,int b,int p,int lane) {
    const auto& tile=tiles[id/8];
    const auto& row=tile.rows[id%8];
    const auto hi=reinterpret_cast<const unsigned*>(row.q)[32*b+lane]>>(4*p);
    const auto lo=tile.low[id%8][b][lane]>>(p*2);
    const int code=int(((hi&15)<<2)|(lo&3))-32;
    const auto scale=row.scale[8*b+p];
    const float d=__half2float(tile.d[id%8][b])*(lane<16 ? scale.x : scale.y);
    return d*code;
}

struct alignas(16) Input {
    int q[cols/4];
    float factor[groups];
    float2 error;
    float seed;
};
__device__ __forceinline__ float sum(float x) {
    #pragma unroll
    for (int i=16;i;i>>=1) x+=__shfl_down_sync(all,x,i);
    return x;
}
__device__ __forceinline__ float max32(float x) {
    #pragma unroll
    for (int i=16;i;i>>=1) x=fmaxf(x,__shfl_xor_sync(all,x,i));
    return x;
}
__device__ __forceinline__ int quant(float v,float d,int lo,int hi) {
    return d==0 ? 0 : min(hi,max(lo,__float2int_rn(v/d)));
}
__global__ void pack(Tile* tiles,float2* norms) {
    const int r=threadIdx.y,lane=threadIdx.x;
    constexpr int words=sizeof(Tile)/sizeof(unsigned);
    __shared__ unsigned raw[words];
    auto& tile=tiles[blockIdx.x];
    auto& dst=tile.rows[r];
    for (int i=32*r+lane;i<words;i+=256) raw[i]=reinterpret_cast<const unsigned*>(&tile)[i];
    __syncthreads();
    float h2=0,e2=0;
    for (int b=0;b<blocks;++b) {
        const auto& src=reinterpret_cast<const cuda::detail::Q6*>(raw)[r*blocks+b];
        if (!lane) tile.d[r][b]=src.d;
        unsigned low=0,high=0;
        #pragma unroll
        for (int p=0;p<8;++p) {
            const int g=b*8+p;
            const unsigned l=src.lo[p/4*64+p%2*32+lane]>>(p/2%2*4);
            const unsigned u=src.hi[p/4*32+lane]>>(p%4*2);
            const int code=int((l&15)|((u&3)<<4))-32;
            const int q=code>>2;
            const auto* s=src.scales+2*p;
            const float d=__half2float(src.d)*s[lane/16];
            const float h=d*(4*q+1.5f), e=d*code-h;
            h2=fmaf(h,h,h2);
            e2=fmaf(e,e,e2);
            low|=(code&3)<<(2*p);
            if (!lane) dst.scale[g]=make_char2(s[0],s[1]);
            high|=unsigned(q+8)<<(4*p);
        }
        reinterpret_cast<unsigned*>(dst.q)[32*b+lane]=high;
        tile.low[r][b][lane]=static_cast<unsigned short>(low);
    }
    const float h=sum(h2), e=sum(e2);
    if (!lane) norms[blockIdx.x*8+r]=make_float2(sqrtf(h),sqrtf(e));
}

__global__ void prepare(const float* __restrict__ input,Input* __restrict__ scratch) {
    const int t=blockIdx.x,lane=threadIdx.x,warp=threadIdx.y;
    auto& dst=scratch[t];
    float x2=0,e2=0;
    #pragma unroll
    for (int g=warp;g<groups;g+=8) {
        const float v=input[t*cols+g*32+lane];
        const bool valid=isfinite(v) && fabsf(v)<=0x1p40f;
        const float x=valid ? v : 0.f;
        const float peak=max32(fabsf(x));
        const float a=peak<0x1p-40f ? 0.f : peak/127.f;
        const int q=quant(x,a,-127,127);
        const float e=fmaf(-float(q),a,x);
        x2=valid ? fmaf(x,x,x2) : CUDART_INF_F;
        e2=fmaf(e,e,e2);
        if (!lane) dst.factor[g]=a;
        reinterpret_cast<signed char*>(dst.q)[g*32+lane]=static_cast<signed char>(q);
    }
    __shared__ float2 part[8];
    x2=sum(x2); e2=sum(e2);
    if (!lane) part[warp]=make_float2(x2,e2);
    __syncthreads();
    if (!warp) {
        const float2 v=lane<8 ? part[lane] : make_float2(0,0);
        const float norm=sqrtf(sum(v.x)), err=sqrtf(sum(v.y));
        if (!lane) {
            // ||w-h||*||x|| + ||h||*||x-xq||. The dense dot has 80
            // FMAs + 5 adds, screen <=24 scaled groups + 5 adds per lane.
            // 1e-4 covers roundoff in both dots; inflate measured norms.
            const float pad=1.e-4f*norm;
            dst.error=!isfinite(norm) || norm<0x1p-40f ? make_float2(CUDART_INF_F,CUDART_INF_F) :
                make_float2(1.001f*(err+pad),1.001f*(norm+pad));
        }
    }
}

// The dense kernel wants all eight nibbles of one lane in a word.
// Transpose a 4x4 byte tile in registers for the approximate dot instead
// of slowing down full projection and indexed draft reads.
__device__ __forceinline__ int4 transpose(int4 v) {
    int a=__byte_perm(v.x,v.y,0x5140), b=__byte_perm(v.z,v.w,0x5140);
    int c=__byte_perm(v.x,v.y,0x7362), d=__byte_perm(v.z,v.w,0x7362);
    return make_int4(__byte_perm(a,b,0x5410),__byte_perm(a,b,0x7632),
                     __byte_perm(c,d,0x5410),__byte_perm(c,d,0x7632));
}

template<int n>
__global__ void estimate(const Tile* bank,const Input* x,float* y,int vocab) {
    const int id=blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    const auto& tile=bank[id/8];
    const auto& row=tile.rows[id%8];
    float scores[n]{};
    #pragma unroll 1
    for (int i=lane;i<groups;i+=32) {
        const int b=i/8, j=i%8;
        const int4 q=transpose(row.q[i]);
        const float d=__half2float(tile.d[id%8][b])*.25f;
        #pragma unroll
        for (int p=0;p<8;++p) {
            const int g=b*8+p;
            const auto s=row.scale[g];
            const int a=p<2 ? q.x : p<4 ? q.y : p<6 ? q.z : q.w;
            const int w=((unsigned(a)<<(4-4*(p%2)))&0xf0f0f0f0u)^0x86868686u;
            const float scale=d*(j<4 ? s.x : s.y);
            #pragma unroll
            for (int t=0;t<n;++t) {
                const int v=cuda::signed_byte_dot(w,x[t].q[g*8+j],0);
                scores[t]=fmaf(scale*x[t].factor[g],float(v),scores[t]);
            }
        }
    }
    #pragma unroll
    for (int t=0;t<n;++t) {
        const float v=sum(scores[t]);
        if (!lane) y[t*vocab+id]=v;
    }
}

// The same 80 FMAs and warp reduction as the full Q6 projection.
struct Panel {
    const Tile* bank;
    const float2* norms;
    __device__ __forceinline__ float dot(int id,const float* x,int lane) const {
        float v=0;
        #pragma unroll 1
        for (int b=0;b<blocks;++b) {
            #pragma unroll
            for (int p=0;p<8;++p)
                v=fmaf(weight(bank,id,b,p,lane),x[256*b+32*p+lane],v);
        }
        return sum(v);
    }
};
} // namespace ae::flash::gpu::screen

namespace ae::flash::gpu {
void split_head(cudaStream_t s,Byte* weights,int count,float2* norms) {
    screen::pack<<<count/8,dim3(32,8),0,s>>>(reinterpret_cast<screen::Tile*>(weights),norms);
}

void screen_head(cudaStream_t s,Matrix m,const float2* norms,const float* x,float* scores,
                 int n,int* ids,float* temp,float* scratch,int keep) {
    const auto* bank=reinterpret_cast<const screen::Tile*>(m.weights);
    auto a=reinterpret_cast<screen::Input*>(temp);
    static_assert(sizeof(screen::Input)*3<=2560*sizeof(float));
    screen::prepare<<<n,dim3(32,8),0,s>>>(x,a);
    const dim3 threads(32,8);
    if (n==3) screen::estimate<3><<<m.out/8,threads,0,s>>>(bank,a,scores,m.out);
    else screen::estimate<2><<<m.out/8,threads,0,s>>>(bank,a,scores,m.out);
    cuda::bounded::filter<screen::cols>(screen::Panel{bank,norms},x,a,m.out,n,ids,scores,scratch,s,keep);
}
} // namespace ae::flash::gpu
