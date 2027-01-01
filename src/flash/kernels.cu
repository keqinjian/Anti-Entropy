#include "kernels.cuh"
#include "draft_ops.cuh"
#include "backends/kv_i8.cuh"
#include "backends/warp.cuh"
#include "verify_three.cuh"
#include "codec/dense.cuh"
#include <algorithm>
#include <cstdlib>
#include <type_traits>
#include <math_constants.h>
#include "codec/matvec.detail.cuh"

namespace ae::flash::gpu {
namespace {

__device__ __forceinline__ float scale(const Byte* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}
__device__ __forceinline__ int nibble(const Byte* p,int i) {
    return (p[i/2]>>(4*(i%2)))&15;
}
__device__ __forceinline__ float signed_value(float magnitude,unsigned signs,int i) {
    return __uint_as_float(__float_as_uint(magnitude)^(((signs>>(i%8))&1u)<<31));
}

// Compressed block size for the six routed-expert layouts.
template<Code code> constexpr int block_bytes=
    code==Code::IQ2_S ? 82 : code==Code::IQ3_S ? 110 : code==Code::IQ3_XXS ? 98 :
    code==Code::IQ4_XS ? 136 : 18;

template<Code code,bool shuffle=false>
__device__ __forceinline__ float unpack(const Byte* p,int k,const Tables& grid) {
    using namespace ae::cuda::detail;
    if constexpr (code==Code::BF16) return value(reinterpret_cast<const BF*>(p),k);
    if constexpr (code==Code::BF16x8)
        return value(reinterpret_cast<const BF*>(p),(k/256)*256+(k&31)*8+(k/32)%8);
    if constexpr (code==Code::Q8) return value(reinterpret_cast<const Q8*>(p),k);
    if constexpr (code==Code::Q8x4) return value(reinterpret_cast<const Q8x4*>(p),k);
    if constexpr (code==Code::Q6) return value(reinterpret_cast<const Q6*>(p),k);
    if constexpr (code==Code::Q4_0) {
        p+=k/32*18;
        return scale(p)*(((p[2+k%16]>>(k%32/16*4))&15)-8);
    }
    if constexpr (code==Code::Q2) {
        p+=k/64*block_bytes<code>;
        return scale(p)*(((p[2+k%64/4]>>(k%4*2))&3)-1);
    }
    if constexpr (code==Code::IQ4_NL) {
        p+=k/32*block_bytes<code>;
        const int index=(p[2+k%16]>>(k%32/16*4))&15;
        if constexpr (shuffle) {
            // One table entry per lane serves every nibble in the dot.
            const int own=__ldg(grid.iq4+(threadIdx.x&15));
            return scale(p)*__shfl_sync(__activemask(),own,index,16);
        } else return scale(p)*grid.iq4[index];
    }
    [[maybe_unused]] const int i=k%256, g=i/32, j=i%32;
    if constexpr (code==Code::IQ4_XS) {
        p+=k/256*block_bytes<code>;
        const int s=nibble(p+4,g)+16*((p[2+g/4]>>(g%4*2))&3)-32;
        const int index=(p[8+16*g+j%16]>>(4*(j/16)))&15;
        if constexpr (shuffle) {
            const int own=__ldg(grid.iq4+(threadIdx.x&15));
            return scale(p)*s*__shfl_sync(0xffffffffu,own,index,16);
        } else return scale(p)*s*grid.iq4[index];
    }
    if constexpr (code==Code::IQ3_S) {
        p+=k/256*block_bytes<code>;
        const int key=p[2+i/4]+256*((p[66+g]>>(j/4))&1);
        const float d=scale(p)*(1+2*nibble(p+106,g));
        return signed_value(d*grid.iq3s[key*4+i%4],p[74+i/8],i);
    }
    if constexpr (code==Code::IQ3_XXS) {
        p+=k/256*block_bytes<code>;
        const auto* a=p+66+g*4;
        const unsigned packed=a[0]|(a[1]<<8)|(a[2]<<16)|(unsigned(a[3])<<24);
        const unsigned bits=(packed>>(j/8*7))&127;
        const auto signs=bits+128*(__popc(bits)&1);
        const float d=scale(p)*.25f*(1+2*int(packed>>28));
        return signed_value(d*grid.iq3xxs[p[2+i/4]*4+i%4],signs,i);
    }
    if constexpr (code==Code::IQ2_S) {
        p+=k/256*block_bytes<code>;
        const int key=p[2+i/8]+256*((p[66+g]>>(j/8*2))&3);
        const float d=scale(p)*.125f*(1+2*nibble(p+74,i/16));
        return signed_value(d*grid.iq2s[key*8+i%8],p[34+i/8],i);
    }
    if constexpr (code==Code::Q4 || code==Code::Q5) {
        constexpr bool high=code==Code::Q5;
        p+=k/256*(high ? 176 : 144);
        const auto* s=p+4;
        const float gain=scale(p)*(g<4 ? s[g]&63 : (s[g+4]&15)+16*(s[g-4]>>6));
        const float offset=scale(p+2)*(g<4 ? s[g+4]&63 : (s[g+4]>>4)+16*(s[g]>>6));
        int q=(p[16+(high ? 32 : 0)+(g/2)*32+j]>>(g%2*4))&15;
        if constexpr (high) q+=16*((p[16+j]>>g)&1);
        return __fmul_rn(gain,float(q))-offset;
    }
    return 0.f;
}

template<Code code>
__global__ void expand(const Tables* tables,Matrix m,int first,float* panel) {
    const int row=blockIdx.y, col=blockIdx.x*256+threadIdx.x;
    panel[row*m.cols+col]=unpack<code>(m.weights+(first+row)*m.stride,col,*tables);
}

// Sixteen lanes own a row, matching the CPU reduction tree. Each 32-bit
// product rounds once, regardless of the compiler FMA setting.
enum class Fusion { none,gate_up,lookup };
template<Code code,int batch,int rows,Fusion fusion>
__device__ __forceinline__ void dot_rows(const Tables* tables,Matrix m,const float* x,float* y,
                                         const Route* routes,int offset,int picks,int pitch,int count) {
    constexpr bool swiglu=fusion==Fusion::gate_up;
    const int row=(blockIdx.x*8+threadIdx.y)*(swiglu ? 1 : rows), lane=threadIdx.x;
    const auto mask=__ballot_sync(0xffffffffu,row<m.out);
    if (row>=m.out) return;
    const auto* group=routes ? routes+blockIdx.y : nullptr;
    const int item=group ? group->first : blockIdx.y*batch;
    const int valid=group ? group->count : count-item;
    const auto* w=(group ? group->slot+offset : m.weights)+row*m.stride;
    // Gate/up gather the input token. Down scatters to its original rank.
    [[maybe_unused]] const bool scatter=group && picks==1;
    int input[batch]{};
    #pragma unroll
    for (int i=0;i<batch;++i) {
        if (batch==1 || i<valid) {
            // A coalesced pair keeps its two noncontiguous hidden slots.
            if constexpr (batch==2 || batch==3) input[i]=(group ? group->pick[i]/picks : item+i)*m.cols;
            else input[i]=(group && !scatter ? group->pick[i]/picks : item+i)*m.cols;
        }
    }

    // Reuse each compressed weight across tokens and each activation across
    // adjacent output channels. Padding reads row zero and is never stored.
    float sum[batch][rows]{};
    // The two halves of a 32-column group share scales and, for IQ4_NL,
    // the same packed byte. Keep the original 16-lane accumulation order.
    constexpr int unroll=batch==1 ? 4 : 1;
    #pragma unroll unroll
    for (int pair=0;pair<m.cols/32;++pair) {
        #pragma unroll
        for (int half=0;half<2;++half) {
            const int k=pair*32+(lane&15)+16*half;
            float weight[rows];
            #pragma unroll
            for (int j=0;j<rows;++j)
                weight[j]=unpack<code,fusion==Fusion::lookup>(w+m.stride*j*(swiglu ? m.out : 1),k,*tables);
            #pragma unroll
            for (int i=0;i<batch;++i) {
                const float v=x[input[i]+k];
                #pragma unroll
                for (int j=0;j<rows;++j) sum[i][j]+=__fmul_rn(weight[j],v);
            }
        }
    }
    #pragma unroll
    for (int i=0;i<batch;++i) {
        #pragma unroll
        for (int j=0;j<rows;++j) {
            auto& v=sum[i][j];
            #pragma unroll
            for (int step=8;step;step/=2) v+=__shfl_down_sync(mask,v,step,16);
        }
        if (!lane && i<valid) {
            if constexpr (swiglu) {
                static_assert(rows==2);
                const float a=sum[i][0];
                const int dst=batch==2 || batch==3 ? group->pick[i] : item;
                y[dst*pitch+row]=a*(1.f/(1.f+expf(-a)))*sum[i][1];
            } else {
                #pragma unroll
                for (int j=0;j<rows;++j) {
                    const float v=sum[i][j];
                    if (scatter) y[group->pick[i]*pitch+row+j]=__fmul_rn(group->gain[i],v);
                    else y[(item+i)*pitch+row+j]=v;
                }
            }
        }
    }
}

template<Code code,int batch,int rows=1,Fusion fusion=Fusion::none>
__global__ void multiply(const Tables* tables,Matrix m,const float* x,float* y,
                         const Route* routes,int offset,int picks,int pitch,int count) {
    dot_rows<code,batch,rows,fusion>(tables,m,x,y,routes,offset,picks,pitch,count);
}

template<Code code,int rows,Fusion fusion>
__global__ void shared_weight(const Tables* tables,Matrix m,const float* x,float* y,
                              const Route* groups,int offset,int picks) {
    const int n=groups[blockIdx.y].count;
    if (n==1) dot_rows<code,1,rows,fusion>(tables,m,x,y,groups,offset,picks,m.out,2*active);
    if (n==2) dot_rows<code,2,rows,fusion>(tables,m,x,y,groups,offset,picks,m.out,2*active);
    if (n==3) dot_rows<code,3,rows,fusion>(tables,m,x,y,groups,offset,picks,m.out,3*active);
}

constexpr int width=2560,hidden=640,streams=4,rank=320;

// Prefill and optional two-row verification use the same codebook reads.
template<Code code>
__device__ __forceinline__ unsigned iq_word(const Tables& grid,const Byte* p,int k,
                                             float& scale4,unsigned& signs) {
    static_assert(code==Code::IQ2_S || code==Code::IQ3_S || code==Code::IQ3_XXS);
    const int g=k/32,j=k%32;
    if constexpr (code==Code::IQ3_XXS) {
        const auto* a=p+66+g*4;
        const unsigned packed=a[0]|(a[1]<<8)|(a[2]<<16)|(unsigned(a[3])<<24);
        const unsigned bits=(packed>>(j/8*7))&127;
        scale4=scale(p)*.25f*(1+2*int(packed>>28));
        signs=(bits+128*(__popc(bits)&1))>>(j&4);
        return __ldg(reinterpret_cast<const unsigned*>(grid.iq3xxs)+p[2+k/4]);
    } else if constexpr (code==Code::IQ3_S) {
        const int key=p[2+k/4]+256*((p[66+g]>>(j/4))&1);
        scale4=scale(p)*(1+2*nibble(p+106,g));
        signs=p[74+k/8]>>(j&4);
        return __ldg(reinterpret_cast<const unsigned*>(grid.iq3s)+key);
    } else {
        const int key=p[2+k/8]+256*((p[66+g]>>(j/8*2))&3);
        scale4=scale(p)*.125f*(1+2*nibble(p+74,k/16));
        signs=p[34+k/8]>>(j&4);
        return __ldg(reinterpret_cast<const unsigned*>(grid.iq2s)+key*2+(j%8)/4);
    }
}

// Keep four separate accumulators to preserve each channel's 16-lane sum,
// shuffle 8 and 4 positions and finish the 2 and 1 steps in registers.
__device__ __forceinline__ float reduce_four(float (&a)[4]) {
    #pragma unroll
    for (int j=0;j<4;++j) {
        a[j]+=__shfl_down_sync(0xffffffffu,a[j],2,4);
        a[j]+=__shfl_down_sync(0xffffffffu,a[j],1,4);
    }
    return (a[0]+a[2])+(a[1]+a[3]);
}

#ifdef AE_FLASH_IQ_PAIRS
template<bool packed,int count>
__device__ __forceinline__ void iq_add(float (&sum)[count][4],const float4* x,
                                       unsigned word,float gain,unsigned signs,int step=1) {
    float values[4];
    #pragma unroll
    for (int j=0;j<4;++j) {
        float q;
        if constexpr (packed) {
            // IQ3_XXS magnitudes fit in seven bits. Form 128 + q exactly.
            q=__uint_as_float(__byte_perm(0x4300u,word,0x1400u+256*j))-128.f;
        } else q=float((word>>(8*j))&255);
        values[j]=signed_value(gain*q,signs,j);
    }
    #pragma unroll
    for (int t=0;t<count;++t) {
        const float4 v=x[t*step*(width/4)];
        const float a[]={v.x,v.y,v.z,v.w};
        #pragma unroll
        for (int j=0;j<4;++j) sum[t][j]+=__fmul_rn(values[j],a[j]);
    }
}

template<Code code,int count,bool sparse=false>
__device__ __forceinline__ void iq_channels(const Tables* tables,const Route& route,
                                            const float4* x,float* hidden_out) {
    constexpr int bytes=block_bytes<code>,pitch=width/256*bytes;
    const int lane=threadIdx.x&3,up=threadIdx.x/4;
    const int row=blockIdx.x*16+threadIdx.y;
    const auto* w=route.slot+(row+up*hidden)*pitch;
    const auto* data=x+blockIdx.y/active*(width/4);
    // A two-row subset of a triple can skip its middle input.
    const int step=sparse && count==2 ? int(route.pick[1]/active-blockIdx.y/active) : 1;
    float sum[count][4]{};
    #pragma unroll 1
    for (int b=0;b<width/256;++b) {
        const auto* p=w+b*bytes;
        const auto* input=data+b*64+lane;
        if constexpr (code==Code::IQ3_XXS) {
            // An XXS block is 98 bytes. Its two 16-bit tags per 32
            // channels remain aligned even on alternate blocks.
            const auto* tags=reinterpret_cast<const unsigned short*>(p+66);
            const auto* grid=reinterpret_cast<const unsigned*>(tables->iq3xxs);
            const float d=scale(p)*.25f;
            #pragma unroll 4
            for (int g=0;g<8;++g) {
                const unsigned packed=tags[g*2]|(unsigned(tags[g*2+1])<<16);
                const float gain=d*(1+2*int(packed>>28));
                #pragma unroll
                for (int half=0;half<2;++half) {
                    const int i=g*8+half*4;
                    const auto word=__ldg(grid+p[2+i+lane]);
                    const auto bits=(packed>>(7*(half*2+lane/2)))&127;
                    const auto signs=(bits+128*(__popc(bits)&1))>>(4*(lane&1));
                    iq_add<true>(sum,input+i,word,gain,signs,step);
                }
            }
        } else {
            #pragma unroll 4
            for (int k=0;k<256;k+=16) {
                float gain;
                unsigned signs;
                const auto word=iq_word<code>(*tables,p,k+lane*4,gain,signs);
                iq_add<false>(sum,input+k/4,word,gain,signs,step);
            }
        }
    }
    #pragma unroll
    for (int t=0;t<count;++t) {
        const float f=reduce_four(sum[t]);
        const float u=__shfl_down_sync(0xffffffffu,f,4,8);
        if (!threadIdx.x)
            hidden_out[route.pick[t]*hidden+row]=f*(1.f/(1.f+expf(-f)))*u;
    }
}

template<Code code,bool triple=false>
__global__ void iq_pair(const Tables* tables,const Route* routes,const float4* x,float* out) {
    const auto& r=routes[blockIdx.y];
    if (r.count==1) iq_channels<code,1>(tables,r,x,out);
    if (r.count==2) iq_channels<code,2,triple>(tables,r,x,out);
    if constexpr (triple) if (r.count==3) iq_channels<code,3>(tables,r,x,out);
}
#include "stripe.cuh"
#include "packet_down.cuh"
#endif

#include "routed_tile.cuh"
#ifdef AE_FLASH_IQ_PAIRS
#include "matrix_mma.cuh"
#include "volta_mma.cuh"
#endif

// A quartet owns one output. Its four FP32 accumulators keep exactly the
// same columns as the scalar 16-lane dot. IQ4 bytes serve both halves of
// a 32-column group. Q2 instead packs four consecutive columns per byte.
template<Code code,int count>
__device__ __forceinline__ void down_channels(const Tables* tables,const Route& route,
                                             int offset,const float4* x,float* out) {
    constexpr int pitch=hidden/(code==Code::IQ4_NL ? 32 : 64)*18;
    const int lane=threadIdx.x&3,row=blockIdx.x*32+threadIdx.x/4;
    const auto* w=route.slot+offset+row*pitch;
    const float4* input[count];
    #pragma unroll
    for (int t=0;t<count;++t) input[t]=x+route.pick[t]*(hidden/4);
    float sum[count][4]{};
    #pragma unroll 4
    for (int i=0;i<hidden;i+=32) {
        const int k=i+lane*4;
        float a[4],b[4];
        decode4<code>(*tables,w,k,a);
        if constexpr (code==Code::IQ4_NL) {
            float c[4];
            decode4<code>(*tables,w,k+2,c);
            b[0]=a[1]; b[1]=a[3]; b[2]=c[1]; b[3]=c[3];
            a[1]=a[2]; a[2]=c[0]; a[3]=c[2];
        } else decode4<code>(*tables,w,k+16,b);
        #pragma unroll
        for (int t=0;t<count;++t) {
            const float4 lo=input[t][k/4],hi=input[t][k/4+4];
            const float l[]={lo.x,lo.y,lo.z,lo.w},h[]={hi.x,hi.y,hi.z,hi.w};
            #pragma unroll
            for (int j=0;j<4;++j) {
                sum[t][j]+=__fmul_rn(a[j],l[j]);
                sum[t][j]+=__fmul_rn(b[j],h[j]);
            }
        }
    }
    #pragma unroll
    for (int t=0;t<count;++t) {
        const float dot=reduce_four(sum[t]);
        if (!lane) out[route.pick[t]*width+row]=__fmul_rn(route.gain[t],dot);
    }
}

template<Code code,bool triple=false>
__global__ void down_tile(const Tables* tables,const Route* routes,int offset,const float4* x,float* out) {
    const auto& route=routes[blockIdx.y];
    if (route.count==1) down_channels<code,1>(tables,route,offset,x,out);
    if (route.count==2) down_channels<code,2>(tables,route,offset,x,out);
    if constexpr (triple) if (route.count==3) down_channels<code,3>(tables,route,offset,x,out);
}

// Unrolling one K block fixes all eight scale indices, high-bit planes
// and nibble shifts. The two rows share a single decode of every element.
template<Code code,int count>
__global__ void block_dot(const Tables* tables,Matrix m,const float* x,float* out,int pitch) {
    constexpr int bytes=code==Code::Q4 ? 144 : code==Code::Q5 ? 176 : 136;
    const int row=blockIdx.x*4+threadIdx.y,lane=threadIdx.x&15;
    const auto* w=m.weights+row*m.stride;
    float sum[count]{};
    #pragma unroll 1
    for (int i=0;i<m.cols;i+=256,w+=bytes) {
        #pragma unroll
        for (int j=0;j<16;++j) {
            const int k=j*16+lane;
            const float v=unpack<code,true>(w,k,*tables);
            #pragma unroll
            for (int t=0;t<count;++t) sum[t]+=__fmul_rn(v,x[t*m.cols+i+k]);
        }
    }
    #pragma unroll
    for (int t=0;t<count;++t) {
        #pragma unroll
        for (int d=8;d;d/=2) sum[t]+=__shfl_down_sync(0xffffffffu,sum[t],d,16);
        if (!lane) out[t*pitch+row]=sum[t];
    }
}

// The input codecs retain the native full-warp or half-warp dot order.

// One warp writes two neighboring channels. Q6 and BF16 share each
// activation between two full-warp dots. The affine and lookup codecs
// broadcast it to two half-warps and keep the separately rounded product.
template<Code code,int n>
__device__ __forceinline__ void verify_channels(const Tables* tables,Matrix m,int first,
                                                const float* x,float* y,int pitch) {
    constexpr bool fused=code==Code::Q6 || code==Code::BF16;
    constexpr int lanes=fused ? 32 : 16, channels=fused ? 2 : 1;
    const int lane=threadIdx.x%lanes,row=first+threadIdx.x/lanes;
    const auto* weights=m.weights+row*m.stride;
    float sums[channels][n==3 ? 4 : 2]{};
    #pragma unroll 1
    for (int block=0;block<width;block+=256) {
        #pragma unroll
        for (int j=0;j<256;j+=lanes) {
            const int k=block+j+lane;
            float v[channels];
            #pragma unroll
            for (int c=0;c<channels;++c)
                v[c]=unpack<code,true>(weights+c*m.stride,k,*tables);
            #pragma unroll
            for (int t=0;t<n;++t) {
                const float a=x[t*width+k];
                #pragma unroll
                for (int c=0;c<channels;++c) {
                    auto& sum=sums[c][t];
                    if constexpr (fused) sum=fmaf(v[c],a,sum);
                    else sum+=__fmul_rn(v[c],a);
                }
            }
        }
    }
    #pragma unroll
    for (int c=0;c<channels;++c) {
        const float sum=cuda::transpose_sum<lanes/2>(sums[c],lane);
        if (lane<n) y[lane*pitch+row+c]=sum;
    }
}

// Stage one planar input per 16 channels. No global scratch is needed
// while the index projection runs on a separate stream.
template<int n>
__device__ __forceinline__ const float* verify_tile(const float4* input) {
    __shared__ float4 tile[n*width/4];
    for (int i=threadIdx.y*32+threadIdx.x;i<n*width/4;i+=256) tile[i]=input[i];
    __syncthreads();
    return reinterpret_cast<const float*>(tile);
}

template<int n>
__device__ __forceinline__ void verify_matrix(const Tables* tables,Matrix m,int first,
                                              const float* x,float* out,int pitch) {
    switch (m.code) {
    case Code::Q6: verify_channels<Code::Q6,n>(tables,m,first,x,out,pitch); break;
    case Code::Q4: verify_channels<Code::Q4,n>(tables,m,first,x,out,pitch); break;
    case Code::Q5: verify_channels<Code::Q5,n>(tables,m,first,x,out,pitch); break;
    default: verify_channels<Code::IQ4_XS,n>(tables,m,first,x,out,pitch); break;
    }
}

template<int n>
__global__ __launch_bounds__(256,2)
void verify_gdn(const Tables* tables,Matrix qkv,Matrix z,Matrix beta,Matrix alpha,
                const float4* __restrict__ input,float* qkvz,float* ba) {
    const float* x=verify_tile<n>(input);
    const int row=blockIdx.x*16+threadIdx.y*2,pitch=qkv.out+z.out;
    if (row>=pitch) {
        const int r=row-pitch;
        const bool second=r>=beta.out;
        verify_channels<Code::BF16,n>(tables,second ? alpha : beta,second ? r-beta.out : r,
                                      x,second ? ba+beta.out : ba,beta.out+alpha.out);
        return;
    }
    const auto m=row<qkv.out ? qkv : z;
    const int first=row<qkv.out ? row : row-qkv.out;
    auto* out=row<qkv.out ? qkvz : qkvz+qkv.out;
    verify_matrix<n>(tables,m,first,x,out,pitch);
}

constexpr int head=256, qheads=24, kvheads=2, kv=kvheads*head;
constexpr int query_tiles=2*qheads/kvheads;

// Interleave one K and one V tile with 24 query tiles. Each projection
// writes straight to its own row-major destination, including cursor KV.
template<int n>
__global__ __launch_bounds__(256,2)
void verify_qkv(const Tables* tables,Matrix q,Matrix k,Matrix v,const float4* __restrict__ input,
                float* query,float* key,float* value) {
    const float* x=verify_tile<n>(input);
    const int slot=blockIdx.x, group=blockIdx.y;
    const bool is_q=slot<query_tiles, is_k=slot==query_tiles;
    const int tile=is_q ? group*query_tiles+slot : group;
    const auto m=is_q ? q : (is_k ? k : v);
    auto* out=is_q ? query : (is_k ? key : value);
    verify_matrix<n>(tables,m,tile*16+threadIdx.y*2,x,out,m.out);
}

// A verification pair shares every weight load but follows the same
// warp-wide FMA sequence as two independent codec::matvec launches.
template<class T,int n=2>
__global__ void pair_dot(Matrix m,const float* x,float* y,int pitch) {
    const int row=blockIdx.x*4+threadIdx.y,lane=threadIdx.x;
    if (row>=m.out) return;
    const auto* w=reinterpret_cast<const T*>(m.weights+row*m.stride);
    float sums[n]{};
    auto add=[&](float v,int i) {
        #pragma unroll
        for (int r=0;r<n;++r) sums[r]=fmaf(v,x[r*m.cols+i],sums[r]);
    };
    if constexpr (std::is_same_v<T,cuda::detail::Q6>) {
        // Both rows share all eight planes of the same Q6_K block.
        for (int block=0;block<m.cols/256;++block) {
            #pragma unroll
            for (int j=0;j<8;++j)
                add(cuda::detail::q6(w[block],j,lane),block*256+j*32+lane);
        }
    } else {
        #pragma unroll 4
        for (int i=lane;i<m.cols;i+=32) add(cuda::detail::value(w,i),i);
    }
    #pragma unroll
    for (int r=0;r<n;++r) {
        #pragma unroll
        for (int j=16;j;j/=2) sums[r]+=__shfl_down_sync(0xffffffffu,sums[r],j);
        if (!lane) y[row+r*pitch]=sums[r];
    }
}

void launch(cudaStream_t stream,const Tables* grid,Matrix m,const float* x,float* y,
            int count,bool pair=false,int pitch=0,RouteBatch batch={},int offset=0,bool scatter=false) {
    auto* routes=batch.data;
    int groups=batch.groups;
    const int picks=routes && !scatter ? active : 1;
    // For a single vector use the tuned common kernels where available.
    // The custom layouts still decode directly from GGUF on each lane.
    if (!routes && count==1) {
        auto dense=[&](cuda::Encoding type) {
            cuda::matvec(type,m.weights,x,y,m.cols,m.out,stream);
        };
        if (m.code==Code::BF16) return dense(cuda::Encoding::BF16);
        if (m.code==Code::Q8) return dense(cuda::Encoding::Q8_0);
        if (m.code==Code::Q8x4) return dense(cuda::Encoding::Q8x4);
        if (m.code==Code::Q6) return dense(cuda::Encoding::Q6_K);
    }
    const dim3 blocks((m.out+7)/8,count), threads(16,8);
    auto call=[&](auto tag){
        constexpr auto code=decltype(tag)::value;
        const int stride=pitch ? pitch : m.out;
        if constexpr (code==Code::Q4 || code==Code::Q5 || code==Code::IQ4_XS) {
            if (!routes && (pair || count==1) && m.out%4==0) {
                const dim3 block(16,4);
                if (pair && count==3) block_dot<code,3><<<m.out/4,block,0,stream>>>(grid,m,x,y,stride);
                else if (pair) block_dot<code,2><<<m.out/4,block,0,stream>>>(grid,m,x,y,stride);
                else block_dot<code,1><<<m.out/4,block,0,stream>>>(grid,m,x,y,stride);
                return;
            }
        }
        if (pair) {
            if constexpr (code==Code::BF16 || code==Code::Q8 || code==Code::Q8x4 || code==Code::Q6) {
                using namespace cuda::detail;
                using Q8Block=std::conditional_t<code==Code::Q8,Q8,Q8x4>;
                using T=std::conditional_t<code==Code::BF16,BF,std::conditional_t<code==Code::Q6,Q6,Q8Block>>;
                if (count==3) pair_dot<T,3><<<(m.out+3)/4,dim3(32,4),0,stream>>>(m,x,y,stride);
                else pair_dot<T><<<(m.out+3)/4,dim3(32,4),0,stream>>>(m,x,y,stride);
            } else {
                if (count==3) multiply<code,3><<<blocks.x,threads,0,stream>>>(grid,m,x,y,nullptr,0,1,stride,3);
                else multiply<code,2><<<blocks.x,threads,0,stream>>>(grid,m,x,y,nullptr,0,1,stride,2);
            }
            return;
        }
        if constexpr (code==Code::Q8) {
            // The RT hidden projection has four stacked inputs per token.
            if (!routes && count==4 && m.out%32==0) {
                multiply<code,4,4><<<blocks.x/4,threads,0,stream>>>(grid,m,x,y,nullptr,0,1,stride,4);
                return;
            }
        }
        constexpr bool down=code==Code::IQ4_NL || code==Code::Q2;
        if constexpr (down || code==Code::IQ2_S || code==Code::IQ3_S ||
                      code==Code::IQ3_XXS || code==Code::IQ4_XS) {
            const auto* shape=batch.device;
            const bool packet=down ? batch.down_packet : batch.striped;
            if (routes && scatter==down && (packet || shape || batch.tiles || (groups<count && count>=tile_min_picks))) {
                // Device grouping supplies upper bounds. The kernels read
                // the actual counts and offsets without a host round trip.
                const int wide=shape ? count/32 : batch.wide;
                // A tail pair can start after any number of singletons.
                // Bound descriptor positions, not just the live pair count.
                const int first=std::min(int(experts),count);
                const int descriptors=first+(count-first)/group_rows;
                const int pairs=shape ? std::min(2*int(experts),descriptors/2)
                                      : batch.tiles-2*wide;
                const int tail=shape ? std::min(2*int(experts),descriptors) : groups-2*batch.tiles;
                // A device batch has all picks and each token picks an
                // expert at most once. Skip grids no expert can fill.
                const int max_rows=shape ? count/int(active) : count;
                auto submit=[&](auto kind,auto layout) {
                    constexpr auto format=decltype(kind)::value;
                    constexpr bool output=format==Code::IQ4_NL || format==Code::Q2;
                    constexpr bool packed=decltype(layout)::value;
                    if (wide && max_rows>=32) routed_tile<format,output,32,packed><<<dim3(m.out/32,wide),256,0,stream>>>
                        (grid,x,y,routes,offset,shape);
                    if (pairs && max_rows>=9) routed_tile<format,output,16,packed><<<dim3(m.out/32,pairs),128,0,stream>>>
                        (grid,x,y,routes+(shape ? 0 : 4*wide),offset,shape);
                    if (tail) routed_tile<format,output,8,packed><<<dim3(m.out/32,tail),128,0,stream>>>
                        (grid,x,y,routes+2*batch.tiles,offset,shape);
                };
#ifdef AE_FLASH_IQ_PAIRS
                if constexpr (code==Code::IQ2_S || code==Code::IQ3_S || code==Code::IQ3_XXS || code==Code::IQ4_NL) {
                    if (packet) {
                        submit(tag,std::true_type{});
                        return;
                    }
                }
#endif
                submit(tag,std::false_type{});
                return;
            }
        }
        constexpr int rows=4;
        if (m.out%(8*rows)==0 && (routes ? groups<count : count>=3)) {
            const int tiles=routes ? groups : (count+group_rows-1)/group_rows;
            multiply<code,group_rows,rows><<<dim3(blocks.x/rows,tiles),threads,0,stream>>>
                (grid,m,x,y,routes,offset,picks,stride,count);
            return;
        }
        // A single vector per expert still reuses activation loads across
        // output channels. Down has four times as many channels as Gate/Up.
        if constexpr (code==Code::IQ2_S || code==Code::IQ3_XXS || code==Code::IQ3_S ||
                      code==Code::IQ4_NL || code==Code::Q2 || code==Code::IQ4_XS || code==Code::Q4_0) {
            constexpr int single=(code==Code::IQ4_NL || code==Code::Q2) ? 4 : 2;
            if (routes && count>=4 && m.out%(8*single)==0) {
                multiply<code,1,single><<<dim3(blocks.x/single,count),threads,0,stream>>>
                    (grid,m,x,y,routes,offset,picks,stride,count);
                return;
            }
        }
        multiply<code,1><<<blocks,threads,0,stream>>>(grid,m,x,y,routes,offset,picks,stride,count);
    };
    switch (m.code) {
#define AE_FLASH_CASE(kind) case Code::kind: return call(std::integral_constant<Code,Code::kind>{})
        case Code::Q6Split:
        case Code::Q6Head: return packed_head(stream,m,x,y,count);
        AE_FLASH_CASE(BF16);
        AE_FLASH_CASE(BF16x8);
        AE_FLASH_CASE(Q8);
        AE_FLASH_CASE(Q8x4);
        AE_FLASH_CASE(Q6);
        AE_FLASH_CASE(Q5);
        AE_FLASH_CASE(Q4);
        AE_FLASH_CASE(Q4_0);
        AE_FLASH_CASE(Q2);
        AE_FLASH_CASE(IQ4_XS);
        AE_FLASH_CASE(IQ4_NL);
        AE_FLASH_CASE(IQ3_S);
        AE_FLASH_CASE(IQ3_XXS);
        AE_FLASH_CASE(IQ2_S);
#undef AE_FLASH_CASE
    }
}

__global__ void activate(float* gate,const float* up) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    gate[i]=gate[i]*(1.f/(1.f+expf(-gate[i])))*up[i];
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

// Reduce exp(x) to a power of two and a cubic on
// [-ln(2)/128,ln(2)/128]. Match the host's two fused roundings.
__device__ __forceinline__ float host_exp(float x,const double* roots) {
    if (x<=-104.f) return 0.f;
    if (x>=89.f) return CUDART_INF_F;
    const int n=__double2int_rz(__dadd_rn(__dmul_rn(x,0x1.71547652b82fep+6),x<0 ? -.5 : .5));
    const double r=__fma_rn(-double(n),0x1.62e42fefa39efp-7,double(x));
    const double power=ldexp(roots[n&63],n>>6);
    const double q=__dadd_rn(.5,__dmul_rn(r,1./6.));
    const double corr=__dmul_rn(r,__dadd_rn(1.,__dmul_rn(r,q)));
    return __double2float_rn(__fma_rn(corr,power,power));
}

__global__ void reduce(const float* routed,const float* shared,const float* gains,
                       float* residual,const float* inject,int active) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x, i=blockIdx.y;
    float sum=0;
    for (int r=i*active;r<(i+1)*active;++r)
        sum+=routed[r*width+j];
    sum+=__fmul_rn(sigmoid(gains[i]),shared[i*width+j]);
    #pragma unroll
    for (int r=0;r<streams;++r) {
        const int row=i*streams+r;
        residual[row*width+j]+=__fmul_rn(2*sigmoid(inject[row]/streams),sum);
    }
}

__device__ __forceinline__ float sum16(float x) {
    #pragma unroll
    for (int d=8;d;d/=2) x+=__shfl_down_sync(0xffffffffu,x,d,16);
    return __shfl_sync(0xffffffffu,x,0,16);
}

// One half warp owns one PLE stream. Match the 16 independent CPU
// accumulators, including the rounded product before each addition.
__global__ void ple_gate(float* residual,float* key,const float* value,const float* norms,const double* roots) {
    constexpr int stack=width*streams;
    const int r=blockIdx.x*streams+threadIdx.y, lane=threadIdx.x;
    residual+=r*width;
    key+=r*width;
    value+=blockIdx.x*width;
    norms+=threadIdx.y*width;
    float kk=0,qq=0;
    for (int i=lane;i<width;i+=16) {
        kk+=__fmul_rn(key[i],key[i]);
        qq+=__fmul_rn(residual[i],residual[i]);
    }
    const float ki=1.f/sqrtf(sum16(kk)/width+1.e-6f);
    const float qi=1.f/sqrtf(sum16(qq)/width+1.e-6f);
    float dot=0;
    for (int i=lane;i<width;i+=16) {
        const auto k=key[i]*ki*norms[i];
        const auto q=residual[i]*qi*norms[stack+i];
        dot+=__fmul_rn(k,q);
    }
    const float score=sum16(dot)/sqrtf(float(width));
    const float z=copysignf(sqrtf(fmaxf(fabsf(score),1.e-6f)),score);
    const float g=score==0.f ? .5f : roots ? 1.f/(1.f+host_exp(-z,roots)) : sigmoid(z);
    float vv=0;
    for (int i=lane;i<width;i+=16) {
        const float v=__fmul_rn(g,value[i]);
        key[i]=v;
        residual[i]+=v;
        vv+=__fmul_rn(v,v);
    }
    const float vi=1.f/sqrtf(sum16(vv)/width+1.e-6f);
    for (int i=lane;i<width;i+=16) key[i]=key[i]*vi*norms[2*stack+i];
}

__global__ void ple_conv(float* residual,const float* key,const float* history,const float4* kernel,
                         int pos,const double* roots) {
    constexpr int stack=width*streams;
    const int row=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
    auto tap=[&](int lag) {
        return row>=lag ? key[(row-lag)*stack+i] : history[(pos+row+9-lag)%9*stack+i];
    };
    const auto k=kernel[i];
    const float z=__fmul_rn(k.x,tap(9))+__fmul_rn(k.y,tap(6))+
                  __fmul_rn(k.z,tap(3))+__fmul_rn(k.w,tap(0));
    if (roots) residual[row*stack+i]+=__fmul_rn(z,1.f/(1.f+host_exp(-z,roots)));
    else residual[row*stack+i]+=z*sigmoid(z);
}

constexpr int stack=streams*width;
using cuda::detail::BF;
#include "hc_mma.cuh"
#include "prefill_projection.cuh"

// Stage one row per block. The original 16-lane reduction still reads
// every squared term in order, with the long loads issued in parallel.
template<bool append,int digits=0>
__global__ void grouped_token(float* residual,const float* norm,float* out,
                              const float* inject,const float* update,uint4* codes=nullptr,bool packed=false) {
    constexpr int threads=digits ? width/8 : 256, step=digits ? 32 : threads;
    __shared__ float square[width],scale;
    const int lane=threadIdx.x, first=digits ? (lane/32)*256+lane%32 : lane;
    const int base=blockIdx.x*width+first;
    [[maybe_unused]] float gain;
    if constexpr (append) gain=2*sigmoid(inject[blockIdx.x]/streams);
    float x[width/threads],gamma[width/threads];
    #pragma unroll
    for (int i=0;i<width/threads;++i) {
        x[i]=residual[base+i*step];
        if constexpr (append) {
            x[i]+=__fmul_rn(gain,update[blockIdx.x/streams*width+first+i*step]);
            residual[base+i*step]=x[i];
        }
        gamma[i]=norm[base%stack+i*step];
        square[first+i*step]=__fmul_rn(x[i],x[i]);
    }
    __syncthreads();
    if (lane<32) {
        float sum=0;
        #pragma unroll 16
        for (int j=0;j<width;j+=16) sum+=square[j+(lane&15)];
        const float inv=1.f/sqrtf(sum16(sum)/width+1.e-6f);
        if (!lane) scale=inv;
    }
    __syncthreads();
    #pragma unroll
    for (int i=0;i<width/threads;++i) {
        x[i]=x[i]*scale*gamma[i];
        out[base+i*step]=x[i];
    }
#if __CUDA_ARCH__ >= 800
    if constexpr (digits) hc_mma::encode<digits>(x,codes,packed);
#endif
}
// For one token, appending the four injection rows to the 320 low rows
// avoids a separate launch of a single long-running CTA. One warp per
// output retains the common BF16 matvec reduction and FMA order.
__device__ __forceinline__ float warp_dot(float v) {
    #pragma unroll
    for (int j=16;j;j/=2) v+=__shfl_down_sync(0xffffffffu,v,j);
    return v;
}

// One warp owns one row. Retain the full FP32 softmax and normalize again
// over the winners, just as in detail::select. Append the reverse ID so
// the smaller expert always wins an exact tie. Only nonnegative values
// enter this unsigned comparison.
struct Bucket {
    int count[experts],first[experts];
    GroupShape base[experts],total;
};
struct Position { int expert,index; float gain; };

template<bool grouped=false,bool host=false>
__global__ void select_top(const float* logits,const Byte* const* directory,Route* out,
                           Bucket* bucket=nullptr,Position* positions=nullptr,const double* roots=nullptr) {
    const unsigned lane=threadIdx.x;
    logits+=blockIdx.x*experts;
    if constexpr (!grouped) out+=blockIdx.x*active;
    static_assert(experts==512 && active<=32);
    constexpr int items=experts/32;
    unsigned long long keys[items];
    float v[items],peak=-CUDART_INF_F;
    #pragma unroll
    for (int i=0;i<items;++i) {
        v[i]=logits[32*i+lane];
        peak=fmaxf(peak,v[i]);
    }
    for (int step=16;step;step/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,step));
    // Preserve CPU summation order. One serial sum is cheaper than a
    // device round trip and avoids perturbing close ranking boundaries.
    __shared__ float mass[experts];
    #pragma unroll
    for (int i=0;i<items;++i) {
        const auto x=v[i]-peak;
        mass[32*i+lane]=v[i]=host ? host_exp(x,roots) : float(exp(double(x)));
    }
    __syncwarp();
    float sum=0;
    if (!lane) for (unsigned i=0;i<experts;++i) sum+=mass[i];
    sum=__shfl_sync(0xffffffffu,sum,0);
    #pragma unroll
    for (int i=0;i<items;++i)
        keys[i]=(static_cast<unsigned long long>(__float_as_uint(v[i]/sum))<<9)|(511-32*i-lane);

    unsigned mine=0;
    float total=0,own=0;
    for (unsigned j=0;j<active;++j) {
        unsigned long long best=0;
        #pragma unroll
        for (int i=0;i<items;++i) best=max(best,keys[i]);
        for (int step=16;step;step/=2) best=max(best,__shfl_xor_sync(0xffffffffu,best,step));
        const unsigned id=511-(best&511);
        const float weight=__uint_as_float(unsigned(best>>9));
        total+=weight;
        if (lane==j) {
            mine=id;
            own=weight;
        }
        #pragma unroll
        for (int i=0;i<items;++i) if (keys[i]==best) keys[i]=0;
    }
    if (lane<active) {
        if constexpr (grouped) {
            const auto rank=atomicAdd(&bucket->count[mine],1);
            positions[blockIdx.x*active+lane]={int(mine),rank,own/total};
            return;
        }
        out[lane].slot=directory[mine];
        out[lane].first=out[lane].pick[0]=blockIdx.x*active+lane;
        out[lane].count=1;
        out[lane].gain[0]=own/total;
    }
}

#include "paired_pick.cuh"

// Grouped prefill retains its own compact row layout.

// Scan picks and tile counts together. Packing the two bounded tails
// is safe even when all 512 experts need a half tile and two tail tiles.
__device__ __forceinline__ int3 scan_counts(int3 v,int lane) {
    #pragma unroll
    for (int i=1;i<32;i*=2) {
        const int x=__shfl_up_sync(0xffffffffu,v.x,i);
        const int y=__shfl_up_sync(0xffffffffu,v.y,i);
        const int z=__shfl_up_sync(0xffffffffu,v.z,i);
        if (lane>=i) { v.x+=x; v.y+=y; v.z+=z; }
    }
    return v;
}

__global__ void group_offsets(Bucket* b) {
    constexpr int warps=experts/32;
    static_assert(experts%32==0 && warps<=32);
    __shared__ int3 subtotal[warps];
    const int e=threadIdx.x, lane=e%32, warp=e/32;
    const int n=b->count[e];
    const int3 item=make_int3(n,n/32,((n%32)/16<<16)+(n%16+7)/8);
    const int3 end=scan_counts(item,lane);
    if (lane==31) subtotal[warp]=end;
    __syncthreads();
    if (!warp) {
        const int3 prefix=scan_counts(lane<warps ? subtotal[lane] : make_int3(0,0,0),lane);
        if (lane<warps) subtotal[lane]=prefix;
        if (lane==warps-1) b->total={prefix.y,prefix.z>>16,prefix.z&65535};
    }
    __syncthreads();
    const auto base=warp ? subtotal[warp-1] : make_int3(0,0,0);
    const int tail=base.z+end.z-item.z;
    b->first[e]=base.x+end.x-item.x;
    b->base[e]={base.y+end.y-item.y,tail>>16,tail&65535};
}

__global__ void scatter_groups(const Bucket* b,const Position* p,int count,
                                const Byte* const* directory,Route* groups) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const auto [e,j,gain]=p[i];
    const int n=b->count[e];
    const auto offset=b->base[e];
    const auto all=b->total;
    const int group=j<n/32*32 ? 4*offset.wide+j/8 :
                    j<n/16*16 ? 4*all.wide+2*offset.half+(j%32)/8 :
                                4*all.wide+2*all.half+offset.tail+(j%16)/8;
    auto& r=groups[group];
    if (j%8==0) {
        r.first=b->first[e]+j;
        r.count=min(8,n-j);
        r.slot=directory[e];
    }
    r.gain[j%8]=gain;
    r.pick[j%8]=i;
}

// One warp owns all 256 BF16 entries before the in-place transpose.
// Lane i receives the eight columns i, i+32, ..., i+224 in a uint4.
__global__ void stripe_rank(BF* weights) {
    const int lane=threadIdx.x&31;
    auto* tile=weights+(blockIdx.x*8+threadIdx.x/32)*256;
    uint4 v;
    #pragma unroll
    for (int j=0;j<8;++j) reinterpret_cast<BF*>(&v)[j]=tile[lane+j*32];
    __syncwarp();
    reinterpret_cast<uint4*>(tile)[lane]=v;
}

__global__ void expand_rank(const uint4* weights,float* out) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const auto v=weights[i];
    #pragma unroll
    for (int j=0;j<8;++j)
        out[(i/32)*256+j*32+(i&31)]=cuda::detail::value(reinterpret_cast<const BF*>(&v),j);
}

template<bool mix>
__global__ void packed_rank(const uint4* down,const BF* extra,const float* x,float* low,
                            float* inject,int pitch) {
    const int lane=threadIdx.x,t=threadIdx.y,row=blockIdx.x;
    x+=t*stack;
    float sum=0;
    if (mix && row>=rank) down=reinterpret_cast<const uint4*>(extra)+(row-rank)*(stack/8);
    else down+=row*(stack/8);
    #pragma unroll 4
    for (int i=0;i<stack;i+=256) {
        const uint4 v=down[i/8+lane];
        #pragma unroll
        for (int j=0;j<8;++j)
            sum=fmaf(cuda::detail::value(reinterpret_cast<const BF*>(&v),j),x[i+j*32+lane],sum);
    }
    sum=warp_dot(sum);
    if (!lane) {
        if (mix && row>=rank) inject[t*streams+row-rank]=sum;
        else low[t*pitch+row]=mix ? (sum/streams)*sigmoid(sum/streams) : sum;
    }
}

// With three tokens the rank projection has just 81 four-warp blocks.
// Give each token a warp and let its siblings reuse this row through L1.
template<int n,bool separate=false>
__global__ void hc_down(const BF* down,const BF* extra,const float* norm,
                        float* low,float* inject) {
    const int row=separate ? blockIdx.x : blockIdx.x*4+threadIdx.y, lane=threadIdx.x;
    const int token=separate ? threadIdx.y : 0;
    const auto* w=(row<rank ? down+row*stack : extra+(row-rank)*stack);
    float sum[n]{};
    constexpr int depth=separate ? 32 : 16;
    #pragma unroll depth
    for (int k=lane;k<stack;k+=32) {
        const float v=cuda::detail::value(w,k);
        #pragma unroll
        for (int i=0;i<n;++i) sum[i]=fmaf(v,norm[(token+i)*stack+k],sum[i]);
    }
    #pragma unroll
    for (int i=0;i<n;++i) {
        const auto dot=warp_dot(sum[i]);
        if (!lane) {
            if (row<rank) {
                const float z=dot/streams;
                low[(token+i)*rank+row]=z*sigmoid(z);
            } else inject[(token+i)*streams+row-rank]=dot;
        }
    }
}

__global__ void up_stream(const BF* up,const float* norm,const float* low,float* x) {
    const int lane=threadIdx.x,c=blockIdx.x*4+threadIdx.z,g=threadIdx.y;
    const int row=g*width+c;
    float a=0,b=0;
    #pragma unroll
    for (int k=lane;k<rank;k+=32) {
        const auto w=cuda::detail::value(up,row*rank+k);
        a=fmaf(w,low[k],a);
        b=fmaf(w,low[rank+k],b);
    }
    a=warp_dot(a);
    b=warp_dot(b);
    __shared__ float2 partial[4][4];
    if (!lane) partial[threadIdx.z][g]=make_float2(__fmul_rn(norm[row],sigmoid(a))/streams,
                                                   __fmul_rn(norm[stack+row],sigmoid(b))/streams);
    __syncthreads();
    if (!lane && !g) {
        float u=0,v=0;
        #pragma unroll
        for (int i=0;i<4;++i) {
            u+=partial[threadIdx.z][i].x;
            v+=partial[threadIdx.z][i].y;
        }
        x[c]=u;
        x[c+width]=v;
    }
}

// One warp per stream. Read each BF16 row once for all three tokens.
__global__ void up_three(const BF* up,const float* norm,const float* low,float* x) {
    const int lane=threadIdx.x,g=threadIdx.y,c=blockIdx.x,row=g*width+c;
    float z[4]{};
    #pragma unroll
    for (int k=lane;k<rank;k+=32) {
        const float w=cuda::detail::value(up,row*rank+k);
        #pragma unroll
        for (int t=0;t<3;++t) z[t]=fmaf(w,low[t*rank+k],z[t]);
    }
    // The first three lanes finish their own gate in the original reduction order.
    const float gate=cuda::transpose_sum(z,lane);
    __shared__ float partial[streams][4];
    if (lane<3) partial[g][lane]=__fmul_rn(norm[lane*stack+row],sigmoid(gate))/streams;
    __syncthreads();
    if (!g && lane<3) {
        float sum=0;
        #pragma unroll
        for (int i=0;i<streams;++i) sum+=partial[i][lane];
        x[lane*width+c]=sum;
    }
}

__global__ void hc_up(const BF* up,const float* norm,const float* low,float* x) {
    norm+=blockIdx.y*stack;
    low+=blockIdx.y*rank;
    x+=blockIdx.y*width;
    const int c=blockIdx.x*4+threadIdx.y, lane=threadIdx.x;
    float gate[streams]{};
    #pragma unroll
    for (int k=lane;k<rank;k+=32) {
        const float v=low[k];
        #pragma unroll
        for (int i=0;i<streams;++i)
            gate[i]=fmaf(cuda::detail::value(up,(i*width+c)*rank+k),v,gate[i]);
    }
    float sum=0;
    #pragma unroll
    for (int i=0;i<streams;++i) {
        const float g=warp_dot(gate[i]);
        if (!lane) sum+=__fmul_rn(norm[i*width+c],sigmoid(g))/streams;
    }
    if (!lane) x[c]=sum;
}

__global__ void gate_low(float* x) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    const float v=x[k]/streams;
    x[k]=v*sigmoid(v);
}
__global__ void collapse(const float* norm,const float* gate,float* x) {
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    float sum=0;
    #pragma unroll
    for (int i=0;i<streams;++i) {
        const int k=(blockIdx.y*streams+i)*width+c;
        sum+=__fmul_rn(norm[k],sigmoid(gate[k]))/streams;
    }
    x[blockIdx.y*width+c]=sum;
}

// Selection and graph cursors use logical FP32 element offsets in every
// format. Only the codec translates these into packed row addresses.
using PackedI8=kv_i8::Row;
struct PrefixHalf {};
constexpr unsigned prefix_cells=kv_prefix*kv;

// A half suffix starts after the exact rows. Half indices still use the
// logical origin, so the bias is one extra half per protected element.
template<class P>
__device__ __forceinline__ auto half_bank(P* bank) {
    using Half=std::conditional_t<std::is_const_v<P>,const __half,__half>;
    return reinterpret_cast<Half*>(bank)+prefix_cells;
}

template<class Cell>
__device__ __forceinline__ float history_at(const Cell* data,unsigned i) {
    if constexpr (kv_i8::packed<Cell>)
        return kv_i8::load<Cell>(reinterpret_cast<const float*>(data),i);
    else if constexpr (std::is_same_v<Cell,PrefixHalf>)
        return i<prefix_cells ? reinterpret_cast<const float*>(data)[i] : __half2float(half_bank(data)[i]);
    else return data[i];
}

// A key lane spans one head. A value lane spans one aligned four-row
// pool. Neither straddles the protected prefix, so resolve its format once.
template<int step,class Cell,int N>
__device__ __forceinline__ void history_slice(const Cell* data,unsigned i,float (&out)[N]) {
    static_assert((step==16 && N==head/16) || (step==kv && N==4 && kv_prefix%4==0));
    constexpr bool mixed=std::is_same_v<Cell,PrefixHalf>;
    if constexpr (mixed) {
        if (i>=prefix_cells) {
            const auto* half=half_bank(data);
            #pragma unroll
            for (int j=0;j<N;++j) out[j]=__half2float(half[i+j*step]);
            return;
        }
    }
    using Scalar=std::conditional_t<kv_i8::packed<Cell> || mixed,float,Cell>;
    const auto* plain=reinterpret_cast<const Scalar*>(data);
    if constexpr (kv_i8::packed<Cell>) {
        std::size_t start=i;
        if (!kv_i8::exact<Cell>(plain,start)) {
            const auto* row=reinterpret_cast<const PackedI8*>(plain)+start/kv;
            const int col=i%kv;
            if constexpr (step==16) {
                // The two 16-lane reads share a G32 scale.
                #pragma unroll
                for (int j=0;j<N;j+=2) {
                    const float s=row->scale[col/32+j/2];
                    out[j]=row->code[col+j*16]*s;
                    out[j+1]=row->code[col+j*16+16]*s;
                }
            } else {
                #pragma unroll
                for (int j=0;j<N;++j) out[j]=row[j].code[col]*row[j].scale[col/32];
            }
            return;
        }
    }
    #pragma unroll
    for (int j=0;j<N;++j) out[j]=plain[i+j*step];
}

template<class Cell>
__device__ __forceinline__ void store_pair(Cell* data,unsigned i,float a,float b) {
    if constexpr (kv_i8::packed<Cell>)
        kv_i8::store_pair<Cell>(reinterpret_cast<float*>(data),i,a,b);
    else if constexpr (std::is_same_v<Cell,PrefixHalf>) {
        if (i<prefix_cells) store_pair(reinterpret_cast<float*>(data),i,a,b);
        else store_pair(half_bank(data),i,a,b);
    } else {
        data[i]=a;
        data[i+16]=b;
    }
}

template<bool query,class Cell>
__device__ __forceinline__ void rotate_head(Cell* data,const float* norm,int pos,int h,
                                          const float* raw=nullptr,const float* fresh_v=nullptr,Cell* values=nullptr) {
    constexpr int heads=query ? qheads : kvheads;
    constexpr int stride=query ? head*2 : head;
    const int offset=(blockIdx.y*heads+h)*stride;
    const unsigned dest=(query ? 0 : pos*kv)+offset;
    const float* input=raw ? raw+offset : nullptr;
    if constexpr (std::is_same_v<Cell,float>) if (!raw) input=data+dest;
    float sum=0;
    for (int k=threadIdx.x;k<head;k+=16) sum+=__fmul_rn(input[k],input[k]);
    const float inv=1.f/sqrtf(sum16(sum)/head+1.e-6f);
    // Each half warp writes 32 channels at once. RoPE pairs are 32
    // channels apart, so finish both rotations before encoding a group.
    const auto normalized=[&](int k) { return input[k]*inv*norm[k]; };
    const auto rotated=[&](int k) {
        float s,c;
        sincosf((pos+blockIdx.y)*powf(1.e7f,-float(k)/32),&s,&c);
        const float a=normalized(k),b=normalized(k+32);
        return make_float2(__fmul_rn(a,c)-__fmul_rn(b,s),__fmul_rn(a,s)+__fmul_rn(b,c));
    };
    const int lane=threadIdx.x;
    const auto a=rotated(lane),b=rotated(lane+16);
    store_pair(data,dest+lane,a.x,b.x);
    store_pair(data,dest+lane+32,a.y,b.y);
    for (int k=lane+64;k<head;k+=32) store_pair(data,dest+k,normalized(k),normalized(k+16));
    if constexpr (!query) if (fresh_v)
        for (int k=lane;k<head;k+=32) store_pair(values,dest+k,fresh_v[offset+k],fresh_v[offset+k+16]);
}

// Q and KV own disjoint projections. Issue the two sets of warps together
// so the single KV warp per row does not need a separate launch.
template<class Cell>
__global__ void rotate(float* q,Cell* key,Cell* value,const float* qnorm,const float* knorm,
                       int pos,const int* cursor,const float* raw_k=nullptr,const float* raw_v=nullptr) {
    const int h=blockIdx.x*2+threadIdx.y;
    if (cursor) pos=*cursor;
    if (h<kvheads) rotate_head<false>(key,knorm,pos,h,raw_k,raw_v,value);
    else rotate_head<true>(q,qnorm,pos,h-kvheads);
}

// Keep only selected groups and an incomplete tail. With multiple prompt
// rows, neighbouring queries reuse every K and V load in registers. A
// single token instead exposes all heads as independent work.
template<int heads,bool partial=false,class Cell>
__global__ __launch_bounds__(head,2)
void attend(const float* q,const Cell* key,const Cell* value,const int* selected,
            float* out,int pos,const int* cursor) {
    constexpr int group=4, keep=2048/group, lanes=16, teams=head/lanes;
    static_assert(qheads%(heads*kvheads)==0);
    __shared__ int offsets[keep+1];
    __shared__ float weights[keep*group+3][heads], peaks[teams][heads], total[heads];
    const int first=blockIdx.x*heads, d=threadIdx.x, row=first/qheads;
    const int start=partial ? int(blockIdx.y*draft_span) : 0;
    const int length=partial ? min(int(draft_span),pos+1-start) : (cursor ? *cursor : pos)+row+1;
    const int complete=length/group, groups=min(complete,keep);
    const int cells=groups*group+length%group;
    const int base=start*kv+(first%qheads)/(qheads/kvheads)*head;
    for (int g=d;g<groups;g+=head) {
        const int logical=complete<=keep ? g : selected[row*keep+g];
        offsets[g]=logical*group*kv+base;
    }
    if (!d) offsets[groups]=complete*group*kv+base;
    __syncthreads();
    q+=first*2*head;
    const int lane=d%lanes, team=d/lanes;
    // In prefill each lane uses the same 64 query coefficients up to
    // 129 times. Load them once and keep K offsets constant per lane.
    constexpr bool prefill=heads==4 && !partial;
    float query[head/lanes][heads];
    if constexpr (prefill) {
        #pragma unroll
        for (int j=0;j<head/lanes;++j) {
            #pragma unroll
            for (int h=0;h<heads;++h) query[j][h]=q[2*h*head+lane+j*lanes];
        }
    }
    // Complete both 16-lane reductions even for an odd final cell.
    // Its spare half-warp reuses a valid K row and publishes nothing.
    const unsigned mask=prefill ? 0xffffffffu : 0xffffu<<((team%2)*lanes);
    const int limit=prefill ? cells+(cells&1) : cells;
    float high[heads];
    #pragma unroll
    for (int h=0;h<heads;++h) high[h]=-CUDART_INF_F;
    for (int t=team;t<limit;t+=teams) {
        const unsigned cell=t<cells ? t : 0;
        float key_lane[head/lanes];
        history_slice<lanes>(key,offsets[cell/group]+(cell%group)*kv+lane,key_lane);
        float dot[heads]{};
        #pragma unroll
        for (int j=0;j<head/lanes;++j) {
            const float v=key_lane[j];
            #pragma unroll
            for (int h=0;h<heads;++h) {
                const float a=prefill ? query[j][h] : q[2*h*head+lane+j*lanes];
                dot[h]+=__fmul_rn(a,v);
            }
        }
        #pragma unroll
        for (int h=0;h<heads;++h) {
            #pragma unroll
            for (int j=lanes/2;j;j/=2) dot[h]+=__shfl_down_sync(mask,dot[h],j,lanes);
            if (!lane && t<cells) {
                const float score=dot[h]/16.f;
                weights[t][h]=score;
                high[h]=fmaxf(high[h],score);
            }
        }
    }
    if (!lane) {
        #pragma unroll
        for (int h=0;h<heads;++h) peaks[team][h]=high[h];
    }
    __syncthreads();
    #pragma unroll
    for (int j=0;j<teams;++j) {
        #pragma unroll
        for (int h=0;h<heads;++h) high[h]=fmaxf(high[h],peaks[j][h]);
    }
    for (int t=d;t<cells;t+=head) {
        #pragma unroll
        for (int h=0;h<heads;++h) weights[t][h]=expf(weights[t][h]-high[h]);
    }
    __syncthreads();

    // Match the dense reference's chronological FP32 reduction order.
    float sum[heads]{}, mass[heads]{};
    const auto fold=[&](int t,float val) {
        #pragma unroll
        for (int h=0;h<heads;++h) {
            const float weight=weights[t][h];
            sum[h]+=__fmul_rn(weight,val);
            if (!d) mass[h]+=weight;
        }
    };
    // Keep tail checks out of the unrolled loads for complete pools.
    #pragma unroll 4
    for (int g=0;g<groups;++g) {
        float v[group];
        history_slice<kv>(value,offsets[g]+d,v);
        #pragma unroll
        for (int j=0;j<group;++j) fold(g*group+j,v[j]);
    }
    for (int j=0;j<length%group;++j)
        fold(groups*group+j,history_at(value,offsets[groups]+j*kv+d));
    if (!d) {
        #pragma unroll
        for (int h=0;h<heads;++h) total[h]=mass[h];
    }
    __syncthreads();
    if constexpr (partial) {
        static_assert(draft_span==keep*group);
        #pragma unroll
        for (int h=0;h<heads;++h) {
            auto* row=out+(blockIdx.y*qheads+first+h)*(head+2);
            row[d]=sum[h];
            if (!d) {
                row[head]=high[h];
                row[head+1]=total[h];
            }
        }
    } else {
        #pragma unroll
        for (int h=0;h<heads;++h)
            out[(first+h)*head+d]=sum[h]/total[h]*sigmoid(q[(2*h+1)*head+d]);
    }
}

__global__ void merge_draft(const float* q,const float* parts,float* out,int n) {
    constexpr int pitch=qheads*(head+2);
    const int h=blockIdx.x, d=threadIdx.x;
    parts+=h*(head+2);
    float peak=-CUDART_INF_F;
    for (int i=0;i<n;++i) peak=fmaxf(peak,parts[i*pitch+head]);
    float sum=0,mass=0;
    for (int i=0;i<n;++i) {
        const auto* p=parts+i*pitch;
        const float gain=expf(p[head]-peak);
        mass+=__fmul_rn(p[head+1],gain);
        sum+=__fmul_rn(p[d],gain);
    }
    out[h*head+d]=sum/mass*sigmoid(q[(2*h+1)*head+d]);
}

constexpr int keep=512, stride=keep*4+4;

#include "prefill_attention.cuh"

// Split work along independent coordinates only: heads and time for the
// scores, heads and output channels for the weighted sum. Each individual
// dot follows the reference lane tree and V is still folded chronologically.
// If the proposal completes a pool, selection leaves no tail. A rejection
// still needs the third raw key, which is the first row of this pair.
__global__ void keep_third(const float* raw,float* tail,int pos,const int* cursor) {
    if ((cursor ? *cursor : pos)%4==2) tail[256+threadIdx.x]=raw[threadIdx.x];
}

// RT has one query and a dense history. Use Z for its original 2,048-cell
// segments, keeping the target's per-row score and weight order.
template<bool draft=false,int group=1,int tile=128,class Cell>
__global__ void score_token(const float* q,const Cell* key,const int* selected,
                            int pos,const int* cursor,float* scores) {
    static_assert(qheads%(kvheads*group)==0);
    const int h=blockIdx.y*group, lane=threadIdx.x%16, team=threadIdx.x/16;
    const int z=blockIdx.z;
    const int length=draft ? min(int(draft_span),pos+1-z*int(draft_span)) : (cursor ? *cursor : pos)+z+1;
    const int complete=length/4;
    if constexpr (draft) key+=z*draft_span*kv;
    else q+=z*qheads*2*head;
    scores+=blockIdx.z*qheads*stride;
    if (selected) selected+=blockIdx.z*keep;
    const int groups=min(complete,keep), cells=4*groups+length%4;
    const int begin=blockIdx.x*tile;
    if (begin>=cells) return;
    const int base=h/(qheads/kvheads)*head+lane;
    const unsigned mask=0xffffu<<((team%2)*16);
    // Neighboring heads use the same selected keys. Keep one accumulator
    // per query, with the same 16-lane product and reduction order.
    float query[group][head/16];
    #pragma unroll
    for (int i=0;i<group;++i) {
        #pragma unroll
        for (int j=0;j<head/16;++j) query[i][j]=q[2*(h+i)*head+j*16+lane];
    }
    for (int t=begin+team;t<min(begin+tile,cells);t+=8) {
        const int g=t/4;
        const int id=draft || complete<=keep ? g : g<keep ? selected[g] : complete;
        float key_lane[head/16];
        history_slice<16>(key,(id*4+t%4)*kv+base,key_lane);
        float dot[group]{};
        #pragma unroll
        for (int j=0;j<head/16;++j) {
            const float v=key_lane[j];
            #pragma unroll
            for (int i=0;i<group;++i) dot[i]+=__fmul_rn(query[i][j],v);
        }
        #pragma unroll
        for (int step=8;step;step/=2) {
            #pragma unroll
            for (int i=0;i<group;++i) dot[i]+=__shfl_down_sync(mask,dot[i],step,16);
        }
        if (!lane) {
            #pragma unroll
            for (int i=0;i<group;++i) scores[(h+i)*stride+t]=dot[i]/16.f;
        }
    }
}

// Each warp owns one query head and a slice of output channels. Cooperating
// heads pull complete four-token V groups into a double buffer.
template<class Cell>
__global__ void verify_values(const float* q,const Cell* value,const int* selected,
                            int pos,const int* cursor,const float* scores,float* out) {
    constexpr int heads=4,channels=32,window=64;
    constexpr bool packed=kv_i8::packed<Cell>,mixed=std::is_same_v<Cell,PrefixHalf>;
#if __CUDA_ARCH__ >= 800
    constexpr bool async_copy=!std::is_same_v<Cell,PackedI8>;
#endif
    using Tile=std::conditional_t<packed || mixed,float,Cell>;
    static_assert(qheads%(kvheads*heads)==0 && window%channels==0);
    __shared__ int offsets[keep+1];
    __shared__ __align__(16) Tile tile[2][window][channels];
    __shared__ __align__(16) float weight[2][heads][window+(channels==16)];
    const int rank=threadIdx.x/channels,lane=threadIdx.x%channels,z=blockIdx.z;
    const int h=blockIdx.y*heads+rank, d=blockIdx.x*channels;
    const int length=(cursor ? *cursor : pos)+z+1;
    const int complete=length/4,groups=min(complete,keep),cells=4*groups+length%4;
    const unsigned base=h/(qheads/kvheads)*head+d;
    scores+=(z*qheads+h)*stride;
    for (int i=threadIdx.x;i<groups;i+=heads*channels)
        offsets[i]=(complete<=keep ? i : selected[z*keep+i])*4*kv;
    if (!threadIdx.x) offsets[groups]=complete*4*kv;
    float peak=-CUDART_INF_F;
    #pragma unroll 8
    for (int t=lane;t<cells;t+=channels) peak=fmaxf(peak,scores[t]);
    #pragma unroll
    for (int j=channels/2;j;j/=2) peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,j,channels));
    peak=__shfl_sync(0xffffffffu,peak,0,channels);
    __syncthreads();

    const auto stage=[&](int index) {
        const int begin=index*window,slot=index&1;
        // One warp covers an entire four-row INT8 pool. Its lanes agree
        // on format and scale index, even at the protected prefix boundary.
        constexpr int width=16/sizeof(Tile),vectors=channels/width;
        constexpr int rows=heads*channels/vectors;
        const int column=lane%vectors*width,channel=base+column;
        #pragma unroll
        for (int j=0;j<window/rows;++j) {
            const int row=threadIdx.x/vectors+j*rows;
            const unsigned start=offsets[(begin+row)/4]+(row%4)*kv;
            const auto* plain=reinterpret_cast<const Tile*>(value);
            auto* dst=tile[slot][row]+column;
            if constexpr (packed) {
                std::size_t index=start;
                if (!kv_i8::exact<Cell>(plain,index)) {
                    const auto& r=reinterpret_cast<const PackedI8*>(plain)[index/kv];
                    const auto v=*reinterpret_cast<const char4*>(r.code+channel);
                    const float s=r.scale[base/32];
                    *reinterpret_cast<float4*>(dst)=make_float4(v.x*s,v.y*s,v.z*s,v.w*s);
                    continue;
                }
            }
            if constexpr (mixed) if (start>=prefix_cells) {
                const auto* src=reinterpret_cast<const __half2*>(half_bank(value)+start+channel);
                const float2 a=__half22float2(src[0]),b=__half22float2(src[1]);
                *reinterpret_cast<float4*>(dst)=make_float4(a.x,a.y,b.x,b.y);
                continue;
            }
            const auto* src=plain+start+channel;
#if __CUDA_ARCH__ >= 800
            const unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(addr),"l"(src) : "memory");
#else
            *reinterpret_cast<float4*>(dst)=*reinterpret_cast<const float4*>(src);
#endif
        }
#if __CUDA_ARCH__ >= 800
        if constexpr (async_copy) asm volatile("cp.async.commit_group;" ::: "memory");
#endif
        #pragma unroll
        for (int t=lane;t<window;t+=channels)
            weight[slot][rank][t]=expf(scores[begin+t]-peak);
    };
    float sum=0,mass=0;
    const int count=cells/window;
    if (count) stage(0);
    #pragma unroll 1
    for (int i=0;i<count;++i) {
#if __CUDA_ARCH__ >= 800
        if constexpr (async_copy) asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        if (i+1<count) stage(i+1);
        #pragma unroll 16
        for (int t=0;t<window;++t) {
            const float a=weight[i&1][rank][t];
            sum+=__fmul_rn(a,tile[i&1][t][lane]);
            mass+=a;
        }
    }
    const int first=count*window;
    if (cells-first>3) {
        __syncthreads();
        for (int t=first+rank;t<cells;t+=heads)
            tile[0][t-first][lane]=history_at(value,base+offsets[t/4]+(t%4)*kv+lane);
        for (int t=first+lane;t<cells;t+=channels)
            weight[0][rank][t-first]=expf(scores[t]-peak);
        __syncthreads();
        #pragma unroll 8
        for (int t=0;t<cells-first;++t) {
            const float a=weight[0][rank][t];
            sum+=__fmul_rn(a,tile[0][t][lane]);
            mass+=a;
        }
    } else for (int t=first;t<cells;++t) {
        const float a=expf(scores[t]-peak);
        sum+=__fmul_rn(a,history_at(value,base+offsets[t/4]+(t%4)*kv+lane));
        mass+=a;
    }
    const int hd=z*qheads+h;
    out[hd*head+d+lane]=sum/mass*sigmoid(q[(2*hd+1)*head+d+lane]);
}

template<bool draft=false>
__global__ void sum_token(const float* q,const float* value,const int* selected,
                          int pos,const int* cursor,const float* scores,float* out) {
    constexpr int threads=64;
    __shared__ float w[stride],peak[threads/32];
    __shared__ int offsets[keep];
    const int h=blockIdx.y, lane=threadIdx.x, d=blockIdx.x*threads+lane;
    const int z=blockIdx.z;
    const int length=draft ? min(int(draft_span),pos+1-z*int(draft_span)) : (cursor ? *cursor : pos)+z+1;
    const int complete=length/4;
    if constexpr (draft) value+=z*draft_span*kv;
    else {
        q+=z*qheads*2*head;
        out+=z*qheads*head;
    }
    scores+=blockIdx.z*qheads*stride;
    if (selected) selected+=blockIdx.z*keep;
    const int groups=min(complete,keep), cells=4*groups+length%4;
    float high=-CUDART_INF_F;
    for (int t=lane;t<cells;t+=threads) {
        const float x=scores[h*stride+t];
        w[t]=x;
        high=fmaxf(high,x);
    }
    if constexpr (!draft) for (int g=lane;g<groups;g+=threads)
        offsets[g]=(complete<=keep ? g : selected[g])*4*kv;
    #pragma unroll
    for (int jump=16;jump;jump/=2) high=fmaxf(high,__shfl_down_sync(0xffffffffu,high,jump));
    if (!(lane%32)) peak[lane/32]=high;
    __syncthreads();
    high=fmaxf(peak[0],peak[1]);
    for (int t=lane;t<cells;t+=threads) w[t]=expf(w[t]-high);
    __syncthreads();
    value+=h/(qheads/kvheads)*head+d;
    float sum=0,mass=0;
    #pragma unroll 8
    for (int g=0;g<groups;++g) {
        const auto* v=value+(draft ? g*4*kv : offsets[g]);
        #pragma unroll
        for (int j=0;j<4;++j) {
            const float weight=w[4*g+j];
            sum+=__fmul_rn(weight,v[j*kv]);
            mass+=weight;
        }
    }
    for (int j=0;j<length%4;++j) {
        const float weight=w[4*groups+j];
        sum+=__fmul_rn(weight,value[(4*complete+j)*kv]);
        mass+=weight;
    }
    if (draft && gridDim.z>1) {
        auto* row=out+(z*qheads+h)*(head+2);
        row[d]=sum;
        if (!d) { row[head]=high; row[head+1]=mass; }
    } else out[h*head+d]=sum/mass*sigmoid(q[(2*h+1)*head+d]);
}

// Two neighboring RT heads read the same contiguous V rows. Keep their
// independent softmax weights in pairs and fold both in original time order.
constexpr int draft_threads=128;
__global__ void draft_values(const float* value,const float* scores,float* partials,int length) {
    static_assert(qheads%(2*kvheads)==0 && draft_span%draft_threads==0);
    constexpr int items=draft_span/draft_threads;
    const int h=blockIdx.y*2,z=blockIdx.z,lane=threadIdx.x;
    const int d=blockIdx.x*draft_threads+lane;
    const int n=min(int(draft_span),length-z*int(draft_span));
    value+=z*draft_span*kv+h/(qheads/kvheads)*head+d;
    scores+=(z*qheads+h)*stride;
    __shared__ float2 weights[draft_span],peak[draft_threads/32];
    float2 local[items];
    float a=-CUDART_INF_F,b=-CUDART_INF_F;
    #pragma unroll
    for (int j=0;j<items;++j) {
        const int t=j*draft_threads+lane;
        const auto v=t<n ? make_float2(scores[t],scores[t+stride]) : make_float2(-CUDART_INF_F,-CUDART_INF_F);
        local[j]=v;
        a=fmaxf(a,v.x);
        b=fmaxf(b,v.y);
    }
    #pragma unroll
    for (int jump=16;jump;jump/=2) {
        a=fmaxf(a,__shfl_down_sync(0xffffffffu,a,jump));
        b=fmaxf(b,__shfl_down_sync(0xffffffffu,b,jump));
    }
    if (!(lane%32)) peak[lane/32]=make_float2(a,b);
    __syncthreads();
    a=peak[0].x;
    b=peak[0].y;
    #pragma unroll
    for (int i=1;i<draft_threads/32;++i) {
        a=fmaxf(a,peak[i].x);
        b=fmaxf(b,peak[i].y);
    }
    #pragma unroll
    for (int j=0;j<items;++j)
        weights[j*draft_threads+lane]=make_float2(expf(local[j].x-a),expf(local[j].y-b));
    __syncthreads();

    float x=0,y=0,mx=0,my=0;
    #pragma unroll 16
    for (int t=0;t<n;++t) {
        const auto w=weights[t];
        const float v=value[t*kv];
        x+=__fmul_rn(w.x,v);
        y+=__fmul_rn(w.y,v);
        mx+=w.x;
        my+=w.y;
    }
    auto* first=partials+(z*qheads+h)*(head+2);
    auto* second=first+head+2;
    first[d]=x;
    second[d]=y;
    if (!d) {
        first[head]=a; first[head+1]=mx;
        second[head]=b; second[head+1]=my;
    }
}
} // namespace

void pack_rank(cudaStream_t s,Byte* weights,int rows) {
    stripe_rank<<<stack*rows/2048,256,0,s>>>(reinterpret_cast<BF*>(weights));
}

template<class T>
static void configure_window(int bytes) {
    using namespace prefill_attention;
    const auto kernel=bytes==full_bytes ? run<false,T> : run<true,T>;
    cuda::check(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
}

// Attribute changes belong to stage initialization, outside captured graphs.
int prepare_attention() {
    int device,bytes;
    cuda::check(cudaGetDevice(&device));
    cuda::check(cudaDeviceGetAttribute(&bytes,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
    using namespace prefill_attention;
    if (bytes<compact_bytes) return 0;
    const int need=bytes>=full_bytes ? full_bytes : compact_bytes;
    configure_window<float>(need);
    configure_window<PrefixHalf>(need);
    configure_window<__half>(need);
    configure_window<PackedI8>(need);
    configure_window<kv_i8::Prefix>(need);
    return need;
}

void prepare_packed_output() {
    cuda::check(cudaFuncSetAttribute(triple::packed_output,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     triple::output_bytes));
}

bool has_iq_mma() {
#ifdef AE_FLASH_IQ_PAIRS
    cudaFuncAttributes attr{};
    cuda::check(cudaFuncGetAttributes(&attr,iq_mma::gate_up<Code::IQ2_S,32>));
    return attr.ptxVersion>=80;
#else
    return false;
#endif
}

bool has_volta_mma() {
#ifdef AE_FLASH_IQ_PAIRS
    cudaFuncAttributes attr{};
    cuda::check(cudaFuncGetAttributes(&attr,volta_mma::gate_up<Code::IQ2_S,32>));
    return attr.ptxVersion==70;
#else
    return false;
#endif
}

bool has_iq_pairs() {
#ifdef AE_FLASH_IQ_PAIRS
    return true;
#else
    return false;
#endif
}

bool stripe_experts(cudaStream_t s,Code code,Byte* base,std::size_t stride) {
#ifdef AE_FLASH_IQ_PAIRS
    if (reinterpret_cast<std::uintptr_t>(base)%16 || stride%16) return false;
    const dim3 blocks(2*hidden/8,experts);
    switch (code) {
    case Code::IQ2_S: make_stripes<Code::IQ2_S><<<blocks,128,0,s>>>(base,stride); break;
    case Code::IQ3_XXS: make_stripes<Code::IQ3_XXS><<<blocks,128,0,s>>>(base,stride); break;
    case Code::IQ3_S: make_stripes<Code::IQ3_S><<<blocks,128,0,s>>>(base,stride); break;
    default: return false;
    }
    return true;
#else
    return false;
#endif
}

void stripe_down(cudaStream_t s,Byte* down,std::size_t stride) {
#ifdef AE_FLASH_IQ_PAIRS
    pack_down<<<dim3(width/8,experts),128,0,s>>>(down,stride);
#endif
}

void expand_ple(cudaStream_t s,const Tables* t,const Byte* packed,float* out,int n) {
    Matrix rows{Code::IQ4_NL,width,n,width/32*18,packed};
    expand<Code::IQ4_NL><<<dim3(width/256,n),256,0,s>>>(t,rows,0,out);
}
void apply_ple(cudaStream_t s,float* residual,float* key,const float* value,
               const float* history,const float* norms,int pos,int n,const double* roots) {
    ple_gate<<<n,dim3(16,streams),0,s>>>(residual,key,value,norms,roots);
    ple_conv<<<dim3(width*streams/256,n),256,0,s>>>
        (residual,key,history,reinterpret_cast<const float4*>(norms+3*width*streams),pos,roots);
}

bool expand_panel(cudaStream_t s,const Tables* t,Matrix m,int first,int rows,float* scratch) {
    if (m.cols%256) return false;
    const dim3 grid(m.cols/256,rows);
    if ((m.code==Code::Q4 || m.code==Code::Q5) &&
        reinterpret_cast<std::uintptr_t>(m.weights)%4==0 && reinterpret_cast<std::uintptr_t>(scratch)%16==0) {
        const auto op=m.code==Code::Q4 ? prefill_projection::expand_affine<Code::Q4>
                                       : prefill_projection::expand_affine<Code::Q5>;
        op<<<grid,64,0,s>>>(m,first,reinterpret_cast<float4*>(scratch));
        return true;
    }
    switch (m.code) {
    case Code::BF16x8:
        expand_rank<<<rows*stack/2048,256,0,s>>>(
            reinterpret_cast<const uint4*>(m.weights+first*m.stride),scratch);
        break;
    case Code::Q4: expand<Code::Q4><<<grid,256,0,s>>>(t,m,first,scratch); break;
    case Code::Q5: expand<Code::Q5><<<grid,256,0,s>>>(t,m,first,scratch); break;
    case Code::IQ3_S: expand<Code::IQ3_S><<<grid,256,0,s>>>(t,m,first,scratch); break;
    case Code::IQ4_XS: expand<Code::IQ4_XS><<<grid,256,0,s>>>(t,m,first,scratch); break;
    default: return false;
    }
    return true;
}

// Reorder the original signed table entries or centered K-quant codes
// directly into m16n8k32 operand order. Centering keeps the contribution
// of the additive constant small on the affine Q4/Q5 projections.
template<Code code>
__global__ void pack_fixed(const Tables* tables,Matrix m,int4* w,float2* scales,float2* offsets) {
    constexpr bool iq=code==Code::IQ4_XS,high=code==Code::Q5;
    constexpr int bytes=iq ? 136 : high ? 176 : 144;
    const int g=threadIdx.y,l=threadIdx.x,r=blockIdx.y*16+l/4;
    const int p=(blockIdx.y*(width/256)+blockIdx.x)*8+g;
    auto pack=[&](int row,int& a,int& b) {
        const auto* block=m.weights+row*m.stride+blockIdx.x*bytes;
        auto four=[&](int start) {
            unsigned bits=0;
            #pragma unroll
            for (int i=0;i<4;++i) {
                const int j=start+i;
                int q;
                if constexpr (iq)
                    q=tables->iq4[(block[8+16*g+j%16]>>(4*(j/16)))&15];
                else {
                    q=((block[bytes-128+g/2*32+j]>>(4*(g%2)))&15)-(high ? 16 : 8);
                    if constexpr (high) q+=16*((block[16+j]>>g)&1);
                }
                bits|=(unsigned(q)&255u)<<(8*i);
            }
            return bits;
        };
        a=four(4*(l%4));
        b=four(4*(l%4)+16);
        if constexpr (iq) {
            const int s=nibble(block+4,g)+16*((block[2+g/4]>>(g%4*2))&3)-32;
            return make_float2(scale(block)*s,0.f);
        } else {
            const auto* s=block+4;
            const float gain=scale(block)*(g<4 ? s[g]&63 : (s[g+4]&15)+16*(s[g-4]>>6));
            const float offset=scale(block+2)*(g<4 ? s[g+4]&63 : (s[g+4]>>4)+16*(s[g]>>6));
            return make_float2(gain,(high ? 16 : 8)*gain-offset);
        }
    };
    int4 v;
    const auto a=pack(r,v.x,v.z),b=pack(r+8,v.y,v.w);
    w[32*p+l]=v;
    if (!(l%4)) {
        scales[8*p+l/4]=make_float2(a.x,b.x);
        if constexpr (!iq) offsets[8*p+l/4]=make_float2(a.y,b.y);
    }
}

bool project_fixed(cuda::Dense& dense,const Tables* t,Matrix m,const float* x,float* out,int n,int pitch,void* wide) {
    if (m.cols!=width || (m.code!=Code::Q4 && m.code!=Code::Q5 && m.code!=Code::IQ4_XS)) return false;
    return dense.project32(x,out,m.out,n,pitch,m.code!=Code::IQ4_XS,wide,
        [&](cudaStream_t s,int4* w,float2* scales,float2* offsets) {
            const dim3 grid(width/256,m.out/16),threads(32,8);
            const auto pack=m.code==Code::Q4 ? pack_fixed<Code::Q4> :
                            m.code==Code::Q5 ? pack_fixed<Code::Q5> : pack_fixed<Code::IQ4_XS>;
            pack<<<grid,threads,0,s>>>(t,m,w,scales,offsets);
        });
}

bool project_panel(cuda::Dense& dense,const Tables* t,Matrix m,const float* x,float* out,int n,int pitch) {
    // Preserve the reference SGEMM shape. A taller panel can change
    // the cuBLAS reduction tree and, in turn, the selected experts.
    auto emit=[&](cudaStream_t s,int first,int rows,float* scratch) {
        return expand_panel(s,t,m,first,rows,scratch);
    };
    // Keep all 320 HC rows together, including for 32-79 token tails.
    const int limit=m.code==Code::BF16x8 ? m.out : n*streams;
    return dense.panels(x,out,m.cols,m.out,n,pitch,limit,m.retained,emit);
}

void swiglu(cudaStream_t s,float* gate,const float* up,int count) {
    activate<<<count/128,128,0,s>>>(gate,up);
}
void preserve_tail(cudaStream_t s,const float* raw,float* tail,int pos,const int* cursor) {
    keep_third<<<1,128,0,s>>>(raw,tail,pos,cursor);
}
RouteBatch route(cudaStream_t s,const float* logits,Route* out,const Byte* const* directory,
                 int rows,bool paired) {
    if (paired) {
        paired_pick::select_row<<<rows,experts,0,s>>>(logits,directory,out);
        paired_pick::merge<<<1,32,0,s>>>(out,rows);
    } else select_top<false><<<rows,32,0,s>>>(logits,directory,out);
    RouteBatch batch{out,int(rows*active)};
    batch.paired=paired;
    return batch;
}
RouteBatch group(cudaStream_t s,const float* logits,Route* out,const Byte* const* directory,
                 int rows,float* scratch,const double* roots) {
    // Even one row leaves space for the fixed header and its ten picks.
    static_assert(sizeof(Bucket)+active*sizeof(Position)<=(streams*width-active*hidden)*sizeof(float));
    auto* b=reinterpret_cast<Bucket*>(scratch);
    auto* positions=reinterpret_cast<Position*>(b+1);
    const int count=rows*active;
    cuda::check(cudaMemsetAsync(b->count,0,sizeof(b->count),s));
    if (roots) select_top<true,true><<<rows,32,0,s>>>(logits,nullptr,nullptr,b,positions,roots);
    else select_top<true><<<rows,32,0,s>>>(logits,nullptr,nullptr,b,positions);
    group_offsets<<<1,experts,0,s>>>(b);
    scatter_groups<<<(count+255)/256,256,0,s>>>(b,positions,count,directory,out);
    RouteBatch batch{out,0,0,0,&b->total};
    // Scatter is the last reader of positions. Keep the bucket header
    // live for all shape lookups and reuse the following space only.
    batch.row_scales=reinterpret_cast<float*>(positions);
    return batch;
}
void project(cudaStream_t s,const Tables* t,Matrix m,const float* x,float* y,int n,int pitch,bool pair,float* scratch) {
    if (n>=256 && prefill_projection::run(s,m,x,y,n,pitch)) return;
    if (m.code==Code::BF16x8 && (n==1 || pair)) {
        packed_rank<false><<<m.out,dim3(32,n),0,s>>>(reinterpret_cast<const uint4*>(m.weights),
            nullptr,x,y,nullptr,pitch ? pitch : m.out);
        return;
    }
    if ((m.code==Code::Q6Head || m.code==Code::Q6Split) && n==3) {
        triple::interleave<<<m.cols/256,256,0,s>>>(x,reinterpret_cast<float4*>(scratch),m.cols);
        x=scratch;
    } else if (scratch && n==3 && pair && triple::run(s,m,x,y,pitch,scratch)) return;
    launch(s,t,m,x,y,n,pair,pitch);
}

static bool verify_supported(Matrix m) {
    return (m.code==Code::Q6 || m.code==Code::Q4 || m.code==Code::Q5 || m.code==Code::IQ4_XS) &&
           m.cols==width && m.out%16==0 && reinterpret_cast<std::uintptr_t>(m.weights)%16==0;
}

bool attention_inputs(cudaStream_t s,const Tables* t,Matrix q,Matrix k,Matrix v,
                      const float* x,float* query,float* key,float* value,int n) {
    if ((n!=2 && n!=3) || reinterpret_cast<std::uintptr_t>(x)%16 ||
        !verify_supported(q) || !verify_supported(k) || !verify_supported(v)) return false;
    const dim3 grid(query_tiles+2,kv/16);
    auto run=n==3 ? verify_qkv<3> : verify_qkv<2>;
    run<<<grid,dim3(32,8),0,s>>>(t,q,k,v,reinterpret_cast<const float4*>(x),query,key,value);
    return true;
}

bool recurrent_inputs(cudaStream_t s,const Tables* t,Matrix qkv,Matrix z,Matrix beta,Matrix alpha,
                      const float* x,float* qkvz,float* ba,int n) {
    if ((n!=2 && n!=3) || reinterpret_cast<std::uintptr_t>(x)%16 ||
        beta.code!=Code::BF16 || alpha.code!=Code::BF16 || !verify_supported(qkv) || !verify_supported(z))
        return false;
    const int blocks=(qkv.out+z.out+beta.out+alpha.out)/16;
    auto run=n==3 ? verify_gdn<3> : verify_gdn<2>;
    run<<<blocks,dim3(32,8),0,s>>>(t,qkv,z,beta,alpha,reinterpret_cast<const float4*>(x),qkvz,ba);
    return true;
}

void expert(cudaStream_t s,const Tables* t,Matrix gate,Matrix up,Matrix down,
            const float* x,float* h,float* tmp,float* y,int n,RouteBatch batch,bool pair,bool resident) {
    const auto gate_bytes=gate.out*gate.stride;
    const auto down_offset=gate_bytes+up.out*up.stride;
    // A resident pick owns a complete [Gate | Up | Down] slot. Gate
    // and Up can share one activation read and emit only the product.
    bool fused=resident && gate.code==up.code;
#ifdef AE_FLASH_IQ_PAIRS
    const bool compact=batch.device && batch.striped && !batch.tensor && n<=32*active;
    fused|=compact && gate.code==up.code;
#endif
    const bool dual=batch.paired;
    if (fused) {
        const dim3 grid((gate.out+7)/8,n),threads(16,8);
        auto run=[&](auto tag) {
#ifdef AE_FLASH_IQ_PAIRS
            constexpr Code format=decltype(tag)::value;
            if constexpr (format!=Code::IQ4_XS) {
                if (batch.striped) {
                    constexpr int rows=format==Code::IQ3_S ? 16 : 8;
                    const auto* input=reinterpret_cast<const float4*>(x);
                    const dim3 blocks(hidden/rows,n),threads(8,rows);
                    if (compact) short_gate<format><<<blocks,threads,0,s>>>(t,batch.data,batch.device,input,h);
                    else if (n==3*active) strip_gate<format,true><<<blocks,threads,0,s>>>(t,batch.data,input,h);
                    else strip_gate<format><<<blocks,threads,0,s>>>(t,batch.data,input,h);
                    return;
                }
            }
#endif
            if (dual) {
#ifdef AE_FLASH_IQ_PAIRS
                constexpr Code code=decltype(tag)::value;
                if constexpr (code!=Code::IQ4_XS) {
                    constexpr int pitch=width/256*block_bytes<code>;
                    if (gate.cols==width && gate.out==hidden && gate.stride==pitch &&
                        up.cols==width && up.out==hidden && up.stride==pitch &&
                        reinterpret_cast<std::uintptr_t>(x)%alignof(float4)==0 &&
                        reinterpret_cast<std::uintptr_t>(t)%alignof(unsigned)==0) {
                        const auto* input=reinterpret_cast<const float4*>(x);
                        if (n==3*active) iq_pair<code,true><<<dim3(hidden/16,n),dim3(8,16),0,s>>>(t,batch.data,input,h);
                        else iq_pair<code><<<dim3(hidden/16,n),dim3(8,16),0,s>>>(t,batch.data,input,h);
                        return;
                    }
                }
#endif
                shared_weight<decltype(tag)::value,2,Fusion::gate_up><<<grid,threads,0,s>>>
                    (t,gate,x,h,batch.data,0,active);
            } else {
                multiply<decltype(tag)::value,1,2,Fusion::gate_up><<<grid,threads,0,s>>>
                    (t,gate,x,h,batch.data,0,active,gate.out,n);
            }
        };
        switch (gate.code) {
        case Code::IQ2_S: run(std::integral_constant<Code,Code::IQ2_S>{}); break;
        case Code::IQ3_S: run(std::integral_constant<Code,Code::IQ3_S>{}); break;
        case Code::IQ3_XXS: run(std::integral_constant<Code,Code::IQ3_XXS>{}); break;
        case Code::IQ4_XS: run(std::integral_constant<Code,Code::IQ4_XS>{}); break;
        default: fused=false;
        }
    }
#ifdef AE_FLASH_IQ_PAIRS
    if (batch.tensor) {
        if (batch.volta) volta_mma::gate(s,t,gate.code,x,h,y,n,batch);
        else iq_mma::gate(s,t,gate.code,x,h,y,n,batch);
        fused=true;
    }
#endif
    if (!fused) {
        launch(s,t,gate,x,h,n,pair,0,batch);
        launch(s,t,up,x,tmp,n,pair,0,batch,gate_bytes);
        swiglu(s,h,tmp,n*gate.out);
    }
#ifdef AE_FLASH_IQ_PAIRS
    if (batch.tensor && (!batch.volta || batch.down_packet)) {
        if (batch.volta) volta_mma::project_down(s,t,down.code,down_offset,h,tmp,y,n,batch);
        else iq_mma::project_down(s,t,down.code,down_offset,h,tmp,y,n,batch);
        return;
    }
    if (batch.down_packet) {
        if (resident && batch.groups==n) {
            const auto* input=reinterpret_cast<const float4*>(h);
            packet_down<<<dim3(width*4/64,n),64,0,s>>>(t,batch.data,down_offset,input,y);
        } else launch(s,t,down,h,y,n,pair,0,batch,down_offset,true);
        return;
    }
#endif
    if (resident && batch.groups==n && (n==active || (dual && fused)) &&
        down.cols==hidden && down.out==width && reinterpret_cast<std::uintptr_t>(h)%alignof(float4)==0) {
        const dim3 grid(width/32,n);
        const auto* input=reinterpret_cast<const float4*>(h);
        if (down.code==Code::IQ4_NL) {
            if (n==3*active) down_tile<Code::IQ4_NL,true><<<grid,128,0,s>>>(t,batch.data,down_offset,input,y);
            else down_tile<Code::IQ4_NL><<<grid,128,0,s>>>(t,batch.data,down_offset,input,y);
            return;
        }
        if (down.code==Code::Q2) {
            if (n==3*active) down_tile<Code::Q2,true><<<grid,128,0,s>>>(t,batch.data,down_offset,input,y);
            else down_tile<Code::Q2><<<grid,128,0,s>>>(t,batch.data,down_offset,input,y);
            return;
        }
    }
    if (dual && fused) {
        const dim3 grid(down.out/32,n),threads(16,8);
        if (down.code==Code::IQ4_NL)
            shared_weight<Code::IQ4_NL,4,Fusion::lookup><<<grid,threads,0,s>>>(t,down,h,y,batch.data,down_offset,1);
        else shared_weight<Code::Q2,4,Fusion::none><<<grid,threads,0,s>>>(t,down,h,y,batch.data,down_offset,1);
    } else if (resident && down.code==Code::IQ4_NL) {
        multiply<Code::IQ4_NL,1,4,Fusion::lookup><<<dim3(down.out/32,n),dim3(16,8),0,s>>>
            (t,down,h,y,batch.data,down_offset,1,down.out,n);
    } else launch(s,t,down,h,y,n,pair,0,batch,down_offset,true);
}
void combine(cudaStream_t s,const float* routed,const float* shared,const float* gains,
             float* residual,const float* inject,int active,int n) {
    reduce<<<dim3(width/128,n),128,0,s>>>(routed,shared,gains,residual,inject,active);
}
void mix(cudaStream_t s,cuda::Dense& dense,const Tables* t,Branch branch,float* residual,float* norm,float* low,
         float* gate,float* inject,float* x,int n,bool parallel,bool pair_mix,const float* previous,bool iq_prefill) {
    // The preceding projection occupies low until the mixer reuses it.
    const bool packed=branch.down.code==Code::BF16x8;
    if (iq_prefill && n>=512 && hc_mma::compatible(branch)) {
        // Reuse the QKV and expert slabs for three BF16 digits and partial
        // sums. The injection gate still sees the normalized FP32 row.
        constexpr int digits=3;
        auto* codes=reinterpret_cast<uint4*>(gate);
        if (previous) grouped_token<true,digits><<<streams*n,width/8,0,s>>>(
            residual,branch.norm,norm,previous,low,codes,packed);
        else grouped_token<false,digits><<<streams*n,width/8,0,s>>>(
            residual,branch.norm,norm,nullptr,nullptr,codes,packed);
        auto* partials=low+2*rank*n;
        hc_mma::down<digits>(s,branch.down,gate,partials,n);
        if (inject) project(s,t,branch.inject,norm,inject,n);
        hc_mma::up<digits,hc_mma::slices>(s,branch.up,partials,low,norm,x,n);
        return;
    }
    if (previous) grouped_token<true><<<streams*n,256,0,s>>>(residual,branch.norm,norm,previous,low);
    else grouped_token<false><<<streams*n,256,0,s>>>(residual,branch.norm,norm,nullptr,nullptr);
    if ((n==1 || (parallel && n<=3)) && (packed || branch.down.code==Code::BF16) && branch.up.code==Code::BF16 &&
        (!inject || branch.inject.code==branch.down.code)) {
        const dim3 block(32,4);
        const int blocks=(rank+(inject?streams:0))/4;
        const auto* down=reinterpret_cast<const BF*>(branch.down.weights);
        const auto* extra=reinterpret_cast<const BF*>(branch.inject.weights);
        const bool three=n==3 && pair_mix;
        if (packed) packed_rank<true><<<blocks*4,dim3(32,n),0,s>>>(
            reinterpret_cast<const uint4*>(down),extra,norm,low,inject,rank);
        else if (three) hc_down<1,true><<<blocks*4,dim3(32,3),0,s>>>(down,extra,norm,low,inject);
        else if (n==3) hc_down<3><<<blocks,block,0,s>>>(down,extra,norm,low,inject);
        else if (n==2) hc_down<2><<<blocks,block,0,s>>>(down,extra,norm,low,inject);
        else hc_down<1><<<blocks,block,0,s>>>(down,extra,norm,low,inject);
        const auto* up=reinterpret_cast<const BF*>(branch.up.weights);
        if (n==2 && pair_mix) up_stream<<<width/4,dim3(32,4,4),0,s>>>(up,norm,low,x);
        else if (three) up_three<<<width,block,0,s>>>(up,norm,low,x);
        else hc_up<<<dim3(width/4,n),block,0,s>>>(up,norm,low,x);
        return;
    }
    auto linear=[&](Matrix m,const float* x,float* y) {
        // The 320-row projection uses row-major FP32 in both layouts.
        if (n>=32 && m.code==Code::BF16x8 && project_panel(dense,t,m,x,y,n,0)) return;
        if (n>=32 && m.code==Code::BF16 && dense.multiply(cuda::Encoding::BF16,m.weights,x,y,m.cols,m.out,n,0,m.retained))
            return;
        project(s,t,m,x,y,n);
    };
    linear(branch.down,norm,low);
    if (inject) project(s,t,branch.inject,norm,inject,n);
    gate_low<<<n*rank/64,64,0,s>>>(low);
    linear(branch.up,low,gate);
    collapse<<<dim3(width/128,n),128,0,s>>>(norm,gate,x);
}
void attention(cudaStream_t s,float* q,float* keys,float* values,const int* selected,float* output,
               const float* qnorm,const float* knorm,int pos,int n,const int* cursor,float* scratch,
               bool share_keys,int window_bytes,KvStorage storage,const float* fresh_k,const float* fresh_v) {
    const auto run=[&](auto* key,auto* value,const float* raw_k,const float* raw_v) {
        rotate<<<dim3((qheads+kvheads)/2,n),dim3(16,2),0,s>>>(
            q,key,value,qnorm,knorm,pos,cursor,raw_k,raw_v);
        if (scratch && n<=3) {
            if (share_keys || n<3)
                score_token<false,4,64><<<dim3((stride+63)/64,qheads/4,n),128,0,s>>>(q,key,selected,pos,cursor,scratch);
            else score_token<><<<dim3((stride+127)/128,qheads,n),128,0,s>>>(q,key,selected,pos,cursor,scratch);
            verify_values<<<dim3(head/32,qheads/4,n),128,0,s>>>(q,value,selected,pos,cursor,scratch,output);
        } else if (window_bytes && n>=512 && !cursor) {
            if (window_bytes==prefill_attention::compact_bytes)
                prefill_attention::run<true><<<n*kvheads,head,window_bytes,s>>>(q,key,value,selected,output,pos);
            else
                prefill_attention::run<false><<<n*kvheads,head,window_bytes,s>>>(q,key,value,selected,output,pos);
        } else if (n>=12) attend<4><<<n*qheads/4,head,0,s>>>(q,key,value,selected,output,pos,cursor);
        else attend<1><<<n*qheads,head,0,s>>>(q,key,value,selected,output,pos,cursor);
    };
    if (storage==KvStorage::prefix8)
        run(reinterpret_cast<kv_i8::Prefix*>(keys),reinterpret_cast<kv_i8::Prefix*>(values),fresh_k,fresh_v);
    else if (storage==KvStorage::i8)
        run(reinterpret_cast<PackedI8*>(keys),reinterpret_cast<PackedI8*>(values),fresh_k,fresh_v);
    else if (storage==KvStorage::prefix16)
        run(reinterpret_cast<PrefixHalf*>(keys),reinterpret_cast<PrefixHalf*>(values),fresh_k,fresh_v);
    else if (storage==KvStorage::f16)
        run(reinterpret_cast<__half*>(keys),reinterpret_cast<__half*>(values),fresh_k,fresh_v);
    else {
        // Replayed FP32 projections also have a fixed destination before
        // rotate commits them at the live cursor. Eager FP32 is in-place.
        const auto* raw=cursor ? q+n*2*qheads*head : nullptr;
        run(keys,values,raw,cursor ? raw+n*kv : nullptr);
    }
}

void draft_attention(cudaStream_t s,float* q,float* key,float* value,float* output,
                     const float* qnorm,const float* knorm,int pos,int n,float* partials,
                     float* scratch,unsigned scratch_floats) {
    const int heads=kvheads+(q ? qheads : 0);
    rotate<<<dim3(heads/2,n),dim3(16,2),0,s>>>(q,key,value,qnorm,knorm,pos,nullptr);
    if (!q) return; // Prompt rows append K/V only.
    const int blocks=pos/draft_span+1;
    const int capacity=int(scratch_floats/(qheads*stride));
    // A narrow buffer favors the original short launch. A wider tile
    // holds a wave of segments and can be reused without regrouping them.
    const bool paired=blocks>1 && capacity>=8;
    if (paired || blocks<=capacity) {
        const int tiles=(std::min(pos+1,int(draft_span))+127)/128;
        for (int first=0;first<blocks;first+=capacity) {
            const int count=std::min(blocks-first,capacity),start=first*draft_span;
            const auto offset=std::size_t(start)*kv;
            auto* dest=blocks>1 ? partials+first*qheads*(head+2) : output;
            score_token<true,4><<<dim3(tiles,qheads/4,count),128,0,s>>>(
                q,key+offset,nullptr,pos-start,nullptr,scratch);
            if (paired) draft_values<<<dim3(head/draft_threads,qheads/2,count),draft_threads,0,s>>>(
                value+offset,scratch,dest,pos+1-start);
            else sum_token<true><<<dim3(head/64,qheads,count),64,0,s>>>(
                q,value+offset,nullptr,pos-start,nullptr,scratch,dest);
        }
        if (blocks>1) merge_draft<<<qheads,head,0,s>>>(q,partials,output,blocks);
        return;
    }
    if (blocks==1) {
        attend<1><<<qheads,head,0,s>>>(q,key,value,nullptr,output,pos,nullptr);
        return;
    }
    // At longer histories, independent segments already fill the GPU.
    // Adjacent query heads then share the same dense K/V traversal.
    if (blocks>=64) attend<4,true><<<dim3(qheads/4,blocks),head,0,s>>>(q,key,value,nullptr,partials,pos,nullptr);
    else if (blocks>=16) attend<2,true><<<dim3(qheads/2,blocks),head,0,s>>>(q,key,value,nullptr,partials,pos,nullptr);
    else attend<1,true><<<dim3(qheads,blocks),head,0,s>>>(q,key,value,nullptr,partials,pos,nullptr);
    merge_draft<<<qheads,head,0,s>>>(q,partials,output,blocks);
}
} // namespace ae::flash::gpu
