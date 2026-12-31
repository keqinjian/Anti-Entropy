#pragma once
#include "q8_product.cuh"

// Flash attention inputs. Keep the original Q6_K block's 256-value scale
// through all eight K32 products, including its signed 16-value subscales.
namespace ae::cuda::detail::q6_binary {
using q8_product::Activation;
using q8_product::dot;
constexpr int cols=2560, blocks=cols/256;
struct Weight { int4 lo[32],hi[32]; };

__device__ __forceinline__ int2 digits(const Q6& b,int plane,int first) {
    const int s=b.scales[plane*2+first/16];
    auto part=[&](int i) {
        const unsigned lo=b.lo[(plane/4)*64+(plane%2)*32+first+i];
        const unsigned hi=b.hi[(plane/4)*32+first+i];
        const int q=int(((lo>>((plane/2%2)*4))&15)|(((hi>>(2*(plane%4)))&3)<<4))-32;
        // q*s lies in [-4064,4096]. Carry the low byte's sign into
        // the high one so both operands can use signed INT8 MMA.
        return (unsigned(q*s)+128u)^128u;
    };
    const uint4 v=make_uint4(part(0),part(1),part(2),part(3));
    return make_int2(transpose4(v,0),transpose4(v,1));
}

__global__ void pack(const Q6* src,Weight* w,float2* sw) {
    const int l=threadIdx.x,g=threadIdx.y,j=(blockIdx.y*16+l/4)*blocks+blockIdx.x;
    const auto& a=src[j];
    const auto& b=src[j+8*blocks];
    const int p=blockIdx.y*blocks+blockIdx.x,c=4*(l%4);
    const int2 x=digits(a,g,c),y=digits(b,g,c),z=digits(a,g,c+16),t=digits(b,g,c+16);
    w[p*8+g].lo[l]=make_int4(x.x,y.x,z.x,t.x);
    w[p*8+g].hi[l]=make_int4(x.y,y.y,z.y,t.y);
    if (!g && !(l%4)) sw[p*8+l/4]=make_float2(__half2float(a.d),__half2float(b.d));
}

// Match the weight scale's span. One CTA encodes eight rows of a single
// 256-column block. The exponent is independent of the other seven rows.
__global__ void split(const float4* x,Activation* out,float* sx,int n) {
    const int l=threadIdx.x,g=threadIdx.y,r=l/4;
    const int row=min(int(blockIdx.y)*8+r,n-1);
    const int col=row*(cols/4)+blockIdx.x*64+g*8+l%4;
    const float4 a=x[col],b=x[col+4];
    auto largest=[](float4 v) {
        return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    };
    float mx=fmaxf(largest(a),largest(b));
    for (int d=2;d;d/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
    __shared__ float maxima[8][8];
    if (!(l%4)) maxima[g][r]=mx;
    __syncthreads();
    #pragma unroll
    for (int i=0;i<8;++i) mx=fmaxf(mx,maxima[i][r]);
    const int e=max(23,(__float_as_int(mx)+0x10200)>>23);
    const float inv=__int_as_float((276-e)<<23);
    const int p=blockIdx.y*blocks+blockIdx.x;
    if (!g && !(l%4)) sx[p*8+r]=__int_as_float((e-6)<<23);
    const auto lo=q8_product::block32::encode(a,inv),hi=q8_product::block32::encode(b,inv);
    #pragma unroll
    for (int j=0;j<3;++j)
        out[p*8+g].x[j][l]=make_int2(transpose4(lo,j),transpose4(hi,j));
}

// Four coefficients of (W1*256+W0)*(X2*65536+X1*256+X0). No cross term
// is dropped. At most 256*128*(128+16) accumulates into a coefficient,
// so even combining two adjacent coefficients fits in signed INT32.
struct Sum {
    int4 a,b,c,d;
    __device__ __forceinline__ void add(int4 hi,int4 lo,int2 x2,int2 x1,int2 x0) {
        a=dot(hi,x2,a);
        b=dot(lo,x2,b);
        c=dot(hi,x0,c);
        d=dot(lo,x0,d);
        b=dot(hi,x1,b);
        c=dot(lo,x1,c);
    }
    __device__ __forceinline__ void finish(float (&acc)[4],float2 sw,float2 sx) const {
        #pragma unroll
        for (int u=0;u<4;++u) {
            auto at=[&](const int4& v) {return reinterpret_cast<const int*>(&v)[u];};
            const int hi=at(a)*256+at(b),lo=at(c)*256+at(d);
            const float v=fmaf(float(lo),0x1p-16f,float(hi));
            const float scale=(u<2 ? sw.x : sw.y)*(u%2 ? sx.y : sx.x);
            acc[u]=fmaf(v,scale,acc[u]);
        }
    }
};

// Each warp computes 32 channels x 16 tokens. Neighboring warps share
// weight rows and keep each 256-column integer reduction in registers.
__global__ __launch_bounds__(256,2)
void product(const Weight* __restrict__ w,const float2* __restrict__ sw,
             const Activation* __restrict__ x,const float2* __restrict__ sx,
             float* __restrict__ y,int n,int pitch) {
    const int lane=threadIdx.x,r=blockIdx.x*4+(threadIdx.y/4)*2;
    const int t=blockIdx.y*8+(threadIdx.y%4)*2;
    float acc[2][2][4]={};
    #pragma unroll 1
    for (int k=0;k<blocks;++k) {
        Sum sums[2][2]={};
        #pragma unroll 2
        for (int g=0;g<8;++g) {
            int4 hi[2],lo[2];
            #pragma unroll
            for (int j=0;j<2;++j) {
                const auto& a=w[((r+j)*blocks+k)*8+g];
                hi[j]=a.hi[lane];
                lo[j]=a.lo[lane];
            }
            #pragma unroll
            for (int i=0;i<2;++i) {
                const auto& b=x[((t+i)*blocks+k)*8+g];
                #pragma unroll
                for (int j=0;j<2;++j)
                    sums[i][j].add(hi[j],lo[j],b.x[2][lane],b.x[1][lane],b.x[0][lane]);
            }
        }
        #pragma unroll
        for (int i=0;i<2;++i)
            #pragma unroll
            for (int j=0;j<2;++j)
                sums[i][j].finish(acc[i][j],sw[((r+j)*blocks+k)*8+lane/4],sx[((t+i)*blocks+k)*4+lane%4]);
    }
    #pragma unroll
    for (int i=0;i<2;++i)
        #pragma unroll
        for (int j=0;j<2;++j)
            #pragma unroll
            for (int u=0;u<4;++u) {
                const int row=(t+i)*8+2*(lane%4)+u%2;
                const int col=(r+j)*16+lane/4+8*(u/2);
                if (row<n) y[row*pitch+col]=acc[i][j][u];
            }
}

constexpr size_t bytes(int m,int n) {
    return size_t(blocks)*(q8_padded(n)/8*(8*sizeof(Activation)+8*sizeof(float))+
                           m/16*(8*sizeof(Weight)+8*sizeof(float2)));
}

inline void execute(const void* weights,const float* x,float* y,int m,int n,int pitch,
                    void* scratch,void* wide,cudaStream_t stream) {
    const int padded=q8_padded(n);
    auto* a=static_cast<Activation*>(wide ? wide : scratch);
    auto* sx=reinterpret_cast<float*>(a+padded*blocks);
    auto* w=wide ? static_cast<Weight*>(scratch) : reinterpret_cast<Weight*>(sx+padded*blocks);
    auto* sw=reinterpret_cast<float2*>(w+(m/2)*blocks);
    const dim3 threads(32,8);
    if (x) split<<<dim3(blocks,padded/8),threads,0,stream>>>(reinterpret_cast<const float4*>(x),a,sx,n);
    pack<<<dim3(blocks,m/16),threads,0,stream>>>(static_cast<const Q6*>(weights),w,sw);
    product<<<dim3(m/64,padded/64),threads,0,stream>>>(w,sw,a,reinterpret_cast<const float2*>(sx),y,n,pitch);
}
}
