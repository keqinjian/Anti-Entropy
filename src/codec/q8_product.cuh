#pragma once
#include "backends/memory.hpp"
#include "matrix_path.cuh"
#include "matvec.detail.cuh"
#include "signed_digits.cuh"

namespace ae::cuda::detail::q8_product {
// The two operands are already in MMA lane order. Keep the Q8 values
// intact and widen their block scales once. A digit plane is shared
// across all channels, with a single final rescaling per output.
constexpr int digits=3;
struct Weight { int4 q[32]; };
struct Activation { int2 x[digits][32]; };

__global__ void pack(const Q8x4* src,Weight* w,float2* scales,int k) {
    const int i=blockIdx.x,r=16*i+threadIdx.y,g=blockIdx.y;
    const int q=threadIdx.x%4;
    const int f=threadIdx.x/4;
    const auto& lo=src[r*(k/2048)+g/16];
    const auto& hi=src[(r+8)*(k/2048)+g/16];
    const int lane=threadIdx.y*4+q;
    const auto* l=reinterpret_cast<const uint4*>(lo.code[g%16]);
    const auto* h=reinterpret_cast<const uint4*>(hi.code[g%16]);
    const int offset=i*(k/32)+4*g+f;
    w[offset].q[lane]=make_int4(transpose4(l[q],f),transpose4(h[q],f),transpose4(l[q+4],f),transpose4(h[q+4],f));
    if (!q) scales[offset*8+threadIdx.y]=make_float2(__half2float(lo.scale[4*(g%16)+f]),
                                                      __half2float(hi.scale[4*(g%16)+f]));
}

// Each 32-value group has both a gain and an offset. Use the same
// signed-byte MMA layout as Q8, plus a second scale plane. Centering
// the code at 16 keeps the FP32 group correction small.
__global__ void pack_affine5(const Q5* src,Weight* w,float2* scales,float2* offsets) {
    const int g=threadIdx.y,lane=threadIdx.x;
    const int r=blockIdx.y*16+lane/4;
    const int p=(blockIdx.y*8+blockIdx.x)*8+g;
    auto row=[&](int channel,int& a,int& b) {
        const auto& block=src[channel*8+blockIdx.x];
        auto four=[&](int j) {
            const auto* data=reinterpret_cast<const unsigned*>(block.qs);
            const unsigned lo=(data[8+8*(g/2)+j]>>(4*(g&1)))&0x0f0f0f0fu;
            const unsigned hi=((data[j]>>g)&0x01010101u)<<4;
            return int(((lo|hi)+0x70707070u)^0x80808080u);
        };
        a=four(lane%4);
        b=four(lane%4+4);
        const auto* s=block.scales;
        const int gain=g<4 ? s[g]&63 : (s[g+4]&15)+16*(s[g-4]>>6);
        const int bias=g<4 ? s[g+4]&63 : (s[g+4]>>4)+16*(s[g]>>6);
        const float d=__half2float(block.d)*gain;
        return make_float2(d,16.f*d-__half2float(block.m)*bias);
    };
    int4 v;
    const auto a=row(r,v.x,v.z),b=row(r+8,v.y,v.w);
    w[p].q[lane]=v;
    if (!(lane%4)) {
        scales[8*p+lane/4]=make_float2(a.x,b.x);
        offsets[8*p+lane/4]=make_float2(a.y,b.y);
    }
}

inline void prepare_affine5(const void* src,void* dest,int m,cudaStream_t s) {
    auto* w=static_cast<Weight*>(dest);
    auto* scales=reinterpret_cast<float2*>(w+m*4);
    pack_affine5<<<dim3(8,m/16),dim3(32,8),0,s>>>(static_cast<const Q5*>(src),w,scales,scales+m*32);
}

__device__ __forceinline__ void encode(Activation& out,int slot,float4 a,float4 b,float s) {
    #pragma unroll
    for (int d=0;d<digits;++d) {
        const float inv=s==0 ? 0 : 1.f/s;
        const char4 pair[]={take_digit(a,s,inv),take_digit(b,s,inv)};
        int2 packed;
        memcpy(&packed,pair,sizeof(packed));
        out.x[d][slot]=packed;
        s*=inverse_radix;
    }
}

// A warp owns a token, so the scale never depends on a padding row.
template<bool Tail>
__global__ void split(const float* x,Activation* dst,float* scales,int k,int rows) {
    const int lane=threadIdx.x;
    const int row=blockIdx.x*8+threadIdx.y;
    if (Tail && row>=rows) {
        for (int j=lane;j<k/8;j+=32)
            for (int d=0;d<digits;++d)
                dst[blockIdx.x*(k/32)+j/4].x[d][threadIdx.y*4+j%4]={};
        return;
    }
    x+=row*k;
    float mx=0;
    for (int j=lane;j<k;j+=32) mx=fmaxf(mx,fabsf(x[j]));
    for (int b=16;b;b/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,b));
    const float scale=mx/127.f;
    if (lane==0) scales[row]=scale;
    for (int j=lane;j<k/8;j+=32) {
        const int u=j%4;
        float4 a=reinterpret_cast<const float4*>(x)[j/4*8+u];
        float4 b=reinterpret_cast<const float4*>(x)[j/4*8+u+4];
        encode(dst[blockIdx.x*(k/32)+j/4],threadIdx.y*4+u,a,b,scale);
    }
}

// The 2048-wide path keeps all eight input values in registers while the
// CTA finds the scale. The two halves of each 32-value group feed one lane.
__global__ void split_wide(const float4* x,Activation* dst,float* scales,int rows) {
    __shared__ float partial[8];
    const int row=blockIdx.x,j=threadIdx.x,lane=j%32,u=j%4;
    auto& out=dst[(row/8)*64+j/4];
    const int slot=(row%8)*4+u;
    if (row>=rows) {
        for (int d=0;d<digits;++d) out.x[d][slot]={};
        return;
    }
    const int col=row*512+j/4*8+u;
    float4 a=x[col],b=x[col+4];
    auto largest=[](float4 v) { return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w))); };
    float mx=fmaxf(largest(a),largest(b));
    for (int bit=16;bit;bit/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,bit));
    if (!lane) partial[j/32]=mx;
    __syncthreads();
    mx=partial[lane%8];
    for (int bit=4;bit;bit/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,bit));
    const float s=mx/127.f;
    if (!j) scales[row]=s;
    encode(out,slot,a,b,s);
}

__device__ __forceinline__ int4 dot(int4 a,int2 b,int4 c={}) {
    int4 p{};
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
       : "=r"(p.x),"=r"(p.y),"=r"(p.z),"=r"(p.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),
          "r"(c.x),"r"(c.y),"r"(c.z),"r"(c.w));
#endif
    return p;
}

namespace block32 {
// One exponent for each 32 inputs, matching a GGUF weight scale. Rounding
// once, then carrying each sign bit into the next byte, gives three signed
// base-256 digits. The two low limbs will share one INT32 accumulator.
__device__ __forceinline__ uint4 encode(float4 a,float inv) {
    auto pack=[&](float v) {
        constexpr unsigned bias=0x808080;
        return (unsigned(__float2int_rn(v*inv))+bias)^bias;
    };
    return make_uint4(pack(a.x),pack(a.y),pack(a.z),pack(a.w));
}

template<int K,bool Full=false,bool Sums=false>
__global__ void split(const float4* x,Activation* out,float* scale,int n) {
    const int l=threadIdx.x, g=blockIdx.x*8+threadIdx.y;
    const int row=blockIdx.y*8+l/4;
    // Only the encoded tile is padded. A spare slot repeats the last real
    // token, with its own exponent, and the epilogue suppresses that store.
    const int col=(Full ? row : min(row,n-1))*(K/4)+8*g+l%4;
    const float4 a=x[col], b=x[col+4];
    auto largest=[](float4 v) {
        return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    };
    float mx=fmaxf(largest(a),largest(b));
    for (int d=2;d;d/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
    // Leave room for the high byte's carry. The largest rounded magnitude
    // is 8,355,584, below 0x7f7f7f. Fold the leading 2^16 into the scale.
    const int e=max(23,(__float_as_int(mx)+0x10200)>>23);
    const float inv=__int_as_float((276-e)<<23);
    const int p=blockIdx.y*(K/32)+g;
    if (!(l%4)) scale[p*8+l/4]=__int_as_float((e-6)<<23);
    if constexpr (Sums) {
        // Flash's affine Q4/Q5 offsets each multiply the sum of one
        // 32-value group. Keep it beside the scales for the next matrix.
        auto sum=[](float4 v) {return (v.x+v.y)+(v.z+v.w);};
        float total=sum(a)+sum(b);
        for (int d=2;d;d/=2) total+=__shfl_xor_sync(0xffffffffu,total,d);
        if (!(l%4)) scale[gridDim.y*8*(K/32)+p*8+l/4]=total;
    }
    const auto lo=encode(a,inv), hi=encode(b,inv);
    #pragma unroll
    for (int j=0;j<3;++j)
        out[p].x[j][l]=make_int2(transpose4(lo,j),transpose4(hi,j));
}

__device__ __forceinline__ void accumulate(float (&acc)[4],int4 a,const int2 (&b)[digits],float2 sw,float2 sx) {
    static_assert(digits==3);
    // 32 * 128 * (128 * 256 + 128) < 2^28 even at both signed extremes.
    const int4 hi=dot(a,b[2]), mid=dot(a,b[1]);
    const int4 lo=dot(a,b[0],make_int4(mid.x*256,mid.y*256,mid.z*256,mid.w*256));
    #pragma unroll
    for (int u=0;u<4;++u) {
        const float v=fmaf(float(reinterpret_cast<const int*>(&lo)[u]),0x1p-16f,
                           float(reinterpret_cast<const int*>(&hi)[u]));
        const float d=(u<2 ? sw.x : sw.y)*(u%2 ? sx.y : sx.x);
        acc[u]=fmaf(v,d,acc[u]);
    }
}
}

// A group of 32 weights shares one scale, so all three integer partials
// can be combined before the FP32 accumulation across groups.
template<int M,int N,Q8Kernel Kernel,int Slices=1,bool Affine=false>
__device__ __forceinline__ void product(const Weight* __restrict__ w,const Activation* __restrict__ x,
                    const float2* __restrict__ sw,const float* __restrict__ sx,float* y,int pitch,int groups,int rows,
                    const float2* offsets=nullptr,const float2* sums=nullptr) {
    constexpr bool mask=Kernel==Q8Kernel::mask || Kernel==Q8Kernel::split;
    constexpr bool local=Kernel==Q8Kernel::block32;
    const int l=threadIdx.x,tile=blockIdx.x*4+(local ? threadIdx.y/2 : threadIdx.y%4);
    int ri=tile*M,ti=(blockIdx.y*2+(local ? threadIdx.y%2 : threadIdx.y/4))*N;
    int first=0,end=groups;
    if constexpr (Slices>1) {
        // HC flattens the grid so the last four coefficients occupy one
        // warp pair. Each slice ends between complete 32-element groups.
        static_assert(local);
        const int pairs=(pitch+M*16-1)/(M*16);
        ri=(tile%pairs)*M;
        ti=(2*(tile/pairs)+threadIdx.y%2)*N;
        first=blockIdx.y*((groups+Slices-1)/Slices);
        end=min(groups,first+(groups+Slices-1)/Slices);
        y+=blockIdx.y*rows*pitch;
    }
    if (mask && ti*8>=rows) return;
    float acc[N][M][4]={};
    #pragma unroll 2
    for (int k=first;k<end;k++) {
        float2 ds[M];
        int4 a[M];
        #pragma unroll
        for (int j=0;j<M;j++) {
            int p=(ri+j)*groups+k;
            a[j]=w[p].q[l];
            ds[j]=sw[p*8+l/4];
        }
        #pragma unroll
        for (int i=0;i<N;i++) {
            int2 b[digits];
            // Mask whole groups before loading. Only the last partial
            // 8-token group needs zero-filled lanes in the encoded view.
            const int input=mask && (ti+i)*8>=rows ? ti : ti+i;
            const int p=input*groups+k;
            [[maybe_unused]] float2 scale;
            if constexpr (local) scale=reinterpret_cast<const float2*>(sx)[4*p+l%4];
            #pragma unroll
            for (int d=0;d<digits;d++) b[d]=x[p].x[d][l];
            #pragma unroll
            for (int j=0;j<M;j++) {
                if constexpr (local) {
                    block32::accumulate(acc[i][j],a[j],b,ds[j],scale);
                    if constexpr (Affine) {
                        const auto bias=offsets[((ri+j)*groups+k)*8+l/4];
                        const auto sum=sums[4*p+l%4];
                        #pragma unroll
                        for (int u=0;u<4;++u)
                            acc[i][j][u]=fmaf(u<2 ? bias.x : bias.y,u%2 ? sum.y : sum.x,acc[i][j][u]);
                    }
                }
                else {
                    float tmp[4]={};
                    #pragma unroll
                    for (int d=digits-1;d>=0;--d) {
                        const int4 z=dot(a[j],b[d]);
                        const int parts[]={z.x,z.y,z.z,z.w};
                        #pragma unroll
                        for (int u=0;u<4;u++) tmp[u]=fmaf(tmp[u],inverse_radix,float(parts[u]));
                    }
                    #pragma unroll
                    for (int u=0;u<4;u++) acc[i][j][u]=fmaf(tmp[u],u<2?ds[j].x:ds[j].y,acc[i][j][u]);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<N;i++) {
        #pragma unroll
        for (int j=0;j<M;j++) {
            #pragma unroll
            for (int z=0;z<4;z++) {
                const int t=(ti+i)*8+2*(l%4)+z%2;
                const int c=(ri+j)*16+l/4+8*(z/2);
                if constexpr (Slices>1) {
                    if (c<pitch) y[t*pitch+c]=acc[i][j][z];
                } else if (Kernel==Q8Kernel::baseline || t<rows)
                    y[t*pitch+c]=local ? acc[i][j][z] : acc[i][j][z]*sx[t];
            }
        }
    }
}

template<int N,Q8Kernel Kernel>
__global__ void mul(const Weight* w,const Activation* x,const float2* sw,const float* sx,
                    float* y,int pitch,int groups,int rows) {
    product<2,N,Kernel>(w,x,sw,sx,y,pitch,groups,rows);
}

// Specializing the group count removes dynamic strides in the inner loop.
// Keep two CTAs resident while allowing the compiler to schedule ahead.
__global__ void __launch_bounds__(256,2) mul_wide(const Weight* w,const Activation* x,
                    const float2* sw,const float* sx,float* y,int pitch,int rows) {
    product<2,4,Q8Kernel::wide>(w,x,sw,sx,y,pitch,2048/32,rows);
}

template<int K>
__global__ __launch_bounds__(256,2) void mul_block32(const Weight* w,const Activation* x,
                    const float2* sw,const float* sx,float* y,int pitch,int rows) {
    product<2,4,Q8Kernel::block32>(w,x,sw,sx,y,pitch,K/32,rows);
}

inline void prepare(const void* src,void* dest,int k,int m,cudaStream_t stream) {
    auto* w=static_cast<Weight*>(dest);
    auto* scales=reinterpret_cast<float2*>(w+m*k/512);
    pack<<<dim3(m/16,k/128),dim3(16,8),0,stream>>>(static_cast<const Q8x4*>(src),w,scales,k);
}

inline void execute(const void* src,const void* view,const float* x,float* y,void* scratch,
                    int k,int m,int n,int pitch,cudaStream_t stream,Q8Kernel kernel=Q8Kernel::automatic) {
    // Q8x4 panels share their weight and digit layouts. Only the number
    // of activation scales differs. Dense::path checks the total bytes.
    if (!view) {
        prepare(src,scratch,k,m,stream);
        view=scratch;
        scratch=static_cast<char*>(scratch)+k*m/8*9;
    }
    auto* w=static_cast<const Weight*>(view);
    auto* sw=reinterpret_cast<const float2*>(w+m*k/512);
    auto* in=static_cast<Activation*>(scratch);
    const int padded=q8_padded(n),groups=k/32;
    auto* sx=reinterpret_cast<float*>(in+padded*k/256);
    const dim3 block(32,8),grid(m/128,padded/64);
    if (kernel==Q8Kernel::block32) {
        auto encode=k==2048 ? block32::split<2048> : k==6144 ? block32::split<6144> : block32::split<4096>;
        auto project=k==2048 ? mul_block32<2048> : k==6144 ? mul_block32<6144> : mul_block32<4096>;
        encode<<<dim3(k/256,padded/8),block,0,stream>>>(reinterpret_cast<const float4*>(x),in,sx,n);
        project<<<grid,block,0,stream>>>(w,in,sw,sx,y,pitch,n);
    } else if (kernel==Q8Kernel::wide) {
        split_wide<<<padded,256,0,stream>>>(reinterpret_cast<const float4*>(x),in,sx,n);
        mul_wide<<<grid,block,0,stream>>>(w,in,sw,sx,y,pitch,n);
    } else if (n==padded) {
        split<false><<<n/8,block,0,stream>>>(x,in,sx,k,n);
        mul<4,Q8Kernel::baseline><<<grid,block,0,stream>>>(w,in,sw,sx,y,pitch,groups,n);
    } else if (kernel==Q8Kernel::pad) {
        split<true><<<padded/8,block,0,stream>>>(x,in,sx,k,n);
        mul<4,Q8Kernel::pad><<<grid,block,0,stream>>>(w,in,sw,sx,y,pitch,groups,n);
    } else {
        split<true><<<(n+7)/8,block,0,stream>>>(x,in,sx,k,n);
        if (kernel==Q8Kernel::split) {
            const int full=n/64*64,tail=n-full;
            if (full) mul<4,Q8Kernel::baseline><<<dim3(m/128,full/64),block,0,stream>>>(
                w,in,sw,sx,y,pitch,groups,full);
            mul<1,Q8Kernel::split><<<dim3(m/128,(tail+15)/16),block,0,stream>>>(
                w,in+full/8*groups,sw,sx+full,y+full*pitch,pitch,groups,tail);
        } else mul<4,Q8Kernel::mask><<<grid,block,0,stream>>>(w,in,sw,sx,y,pitch,groups,n);
    }
}

// One tile through the native packer, activation split, GEMM and pitched
// store. Compare with three coefficients from the original Q8x4. Both
// operands require the low plane in FP16 and the third activation digit
// contributes to the INT8 result.
namespace probe {
constexpr int k=2048,m=128,n=64,pitch=m+16;
constexpr float second=2.000732421875f,third=.4375f;
constexpr std::size_t pair_bytes=(m+n)*k*sizeof(float);
static_assert(q8_scratch(k,m,n,false,Q8Kernel::block32)<=pair_bytes);
constexpr std::size_t bytes=m*sizeof(Q8x4)+n*(k+pitch)*sizeof(float)+
    pair_bytes+sizeof(unsigned);

__global__ void inputs(Q8x4* w,float* x) {
    const int r=blockIdx.x,l=threadIdx.x;
    for (int j=l;j<512;j+=256) {
        const int v=(r*41+j*97+(r^j)*3)%253-126;
        w[r].code[j/32][j%32]=make_char4(v,-v,v/2,v/3);
    }
    if (l<64) w[r].scale[l]=__float2half((1.f+((7*l+13*r)%31)*0x1p-10f)/(1<<((l+r)%4)));
    if (r<n) for (int j=l;j<k;j+=256) {
        const int i=(j+k-r*29)%k;
        x[r*k+j]=r==0 ? 0.f : i==0 ? -4.f : i==729 ? second : i==1765 ? third : 0.f;
    }
}

__global__ void verify(const Q8x4* w,const float* y,unsigned* bad) {
    const int t=blockIdx.x,r=threadIdx.x;
    const float got=y[t*pitch+r];
    if (r>=m) {
        if (__float_as_uint(got)!=0xffffffffu) atomicExch(bad,1u);
        return;
    }
    auto at=[&](int i) { return value(w,r*k+(t*29+i)%k); };
    const float expected=t ? -4*at(0)+second*at(729)+third*at(1765) : 0.f;
    // Allow for final digit rounding and FP32 additions, but reject a
    // missing low limb.
    if (!(fabsf(got-expected)<=0x1p-12f)) atomicExch(bad,1u);
}

template<class Project>
inline bool qualify(std::byte* tile,cudaStream_t s,Project project) {
    auto* w=reinterpret_cast<Q8x4*>(tile);
    auto* x=reinterpret_cast<float*>(w+m);
    auto* y=x+n*k;
    auto* workspace=y+n*pitch;
    auto* bad=reinterpret_cast<unsigned*>(tile+bytes-sizeof(unsigned));
    inputs<<<m,256,0,s>>>(w,x);
    check(cudaMemsetAsync(y,0xff,n*pitch*sizeof(float),s));
    check(cudaMemsetAsync(bad,0,sizeof(unsigned),s));
    if (!project(w,x,y,workspace)) return false;
    verify<<<n,pitch,0,s>>>(w,y,bad);
    unsigned failed;
    check(cudaMemcpyAsync(&failed,bad,sizeof(failed),cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    return !failed;
}
}
}
