#include "backends/qwen_ops.cuh"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdexcept>
#include <type_traits>

namespace ae::cuda {
namespace {
constexpr int width=2048, streams=4, block=256;
constexpr int stride=streams*width, low_stride=260;
__device__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }
__device__ float silu(float x) { return x*sigmoid(x); }

__device__ float sum(float x) {
    __shared__ float buf[8];
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    for (int s=16;s;s/=2) x+=__shfl_down_sync(0xffffffff,x,s);
    if (!lane) buf[warp]=x;
    __syncthreads();
    x=buf[lane&7];
    for (int s=4;s;s/=2) x+=__shfl_xor_sync(0xffffffff,x,s);
    __syncthreads();
    return x;
}

__global__ void copy_streams(float* h,int* position,int pos) {
    int i=blockIdx.x*block+threadIdx.x;
    if (!i) *position=pos;
    h[i+width]=h[i%width];
}

enum class Rms { normal, hidden, embedding, injected, packed, packed_injected };

template<Rms mode,class Input,class Output>
__device__ __forceinline__ void rms_row(Input* x,const float* w,Output* y,const float* update=nullptr,
                                        const float* low=nullptr,float* scales=nullptr) {
    x+=blockIdx.y*(mode==Rms::embedding ? width : stride);
    if constexpr (mode==Rms::hidden || mode==Rms::embedding) y+=blockIdx.y*stride*2 + blockIdx.x*width;
    else y+=blockIdx.y*stride;
    int i=blockIdx.x*width+threadIdx.x;
    float val[8], ss=0;
    #pragma unroll
    for (int j=0;j<8;++j) {
        if constexpr (mode==Rms::injected || mode==Rms::packed_injected) {
            const float v=update[blockIdx.y*width+threadIdx.x+j*block];
            x[i+j*block]+=v*low[blockIdx.y*low_stride+256+blockIdx.x];
        }
        val[j]=x[i+j*block];
        ss=fmaf(val[j],val[j],ss);
    }
    float scale=rsqrtf(sum(ss)/width+1e-6f);
    if constexpr (std::is_same_v<Output,__half> && mode!=Rms::hidden && mode!=Rms::embedding) {
        if (!threadIdx.x) scales[blockIdx.y*streams+blockIdx.x]=scale;
    }
    if constexpr (mode==Rms::packed || mode==Rms::packed_injected) {
        // Each lane reads four columns 32 apart. Transpose only the
        // stores so normalization keeps its original FP32 reduction.
        __shared__ float values[width];
        #pragma unroll
        for (int j=0;j<8;++j) values[threadIdx.x+j*block]=val[j]*scale*w[i+j*block];
        __syncthreads();
        auto* dst=reinterpret_cast<float4*>(y+blockIdx.x*width);
        #pragma unroll
        for (int j=threadIdx.x;j<width/4;j+=block) {
            const float* v=values+(j/32)*128+j%32;
            dst[j]=make_float4(v[0],v[32],v[64],v[96]);
        }
    } else {
        #pragma unroll
        for (int j=0;j<8;++j,i+=block) {
            const float result=val[j]*scale*w[i];
            if constexpr (mode==Rms::embedding) {
                #pragma unroll
                for (int c=0;c<streams;++c) y[i+2*c*width]=Output(result);
            } else if constexpr (std::is_same_v<Output,__half>) y[i]=__float2half_rn(result);
            else y[i]=result;
        }
    }
}

template<Rms mode=Rms::normal,class Input,class Output>
__global__ void rms(Input* x,const float* w,Output* y,const float* update=nullptr,const float* low=nullptr,
                    float* scales=nullptr) {
    rms_row<mode>(x,w,y,update,low,scales);
}

// Two or three verification rows leave most SMs idle during RMS. Schedule
// all normalization blocks first and overlap the following Down reads.
template<Rms mode,class Input>
__global__ void warm_rms(Input* x,const float* w,float* y,int n,const char* next,int lines,
                         const float* update,const float* low) {
    if (blockIdx.y<n) {
        rms_row<mode>(x,w,y,update,low);
        return;
    }
    const int i=((blockIdx.y-n)*streams+blockIdx.x)*block+threadIdx.x;
    if (i<lines) asm volatile("prefetch.global.L2 [%0];" :: "l"(next+i*128));
}

template<int Slices=1,class Output>
__global__ void activate(float* low,Output* packed,int pitch,const float* parts=nullptr) {
    const int i=blockIdx.x*pitch+threadIdx.x;
    const int j=blockIdx.x*block+threadIdx.x;
    auto read=[&](int index) {
        if constexpr (Slices==1) return low[index];
        float v=parts[index];
        #pragma unroll
        for (int p=1;p<Slices;++p) v+=parts[p*gridDim.x*low_stride+index];
        return v;
    };
    const float raw=read(i);
    if constexpr (Slices>1) low[i]=raw;
    const float val=silu(raw*0.25f);
    if constexpr (std::is_same_v<Output,__half>) packed[j]=__float2half_rn(val);
    else if (packed) packed[j]=val;
    else low[i]=val;
    // Each residual stream uses one coefficient for all 2048 channels.
    if (pitch==low_stride && threadIdx.x<streams)
        low[i+block]=2.f*sigmoid(read(i+block)*0.25f);
}

__global__ void combine(const float* norm,const float* gate,float* x) {
    norm+=blockIdx.y*stride;
    gate+=blockIdx.y*stride;
    x+=blockIdx.y*width;
    int i=blockIdx.x*block+threadIdx.x;
    float acc=0;
    #pragma unroll
    for (int j=i;j<streams*width;j+=width) acc+=norm[j]*sigmoid(gate[j]);
    x[i]=acc*0.25f;
}

// The normal-range FP32 reciprocal uses a hardware estimate followed by
// two round-to-nearest FMAs. Check the range once for all eight gates.
__device__ __forceinline__ float reciprocal(float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return __fmaf_rn(r,__fmaf_rn(-d,r,1.f),r);
}

__device__ __forceinline__ void activate_gates(float2 (&g)[streams]) {
    bool normal=true;
    #pragma unroll
    for (auto& v:g) {
        v.x=1.f+expf(-v.x);
        v.y=1.f+expf(-v.y);
        normal&=v.x<0x1p126f && v.y<0x1p126f;
    }
    if (normal) {
        #pragma unroll
        for (auto& v:g) v=make_float2(reciprocal(v.x),reciprocal(v.y));
    } else {
        // Very large denominators can produce subnormal results.
        #pragma unroll
        for (auto& v:g) v=make_float2(1.f/v.x,1.f/v.y);
    }
}

#include "backends/qwen_hc_half.cuh"

// Each thread accumulates eight tokens by two channels in four streams.
// The 8x8 outer product reuses each loaded weight and input eight times.
__global__ __launch_bounds__(128,3)
void project_mix(const float4* __restrict__ weights,const float4* __restrict__ packed,
                 const float2* __restrict__ norm,float2* __restrict__ out,int n) {
    const int t=threadIdx.x, lane=t%16, row=t/16;
    const int channel=blockIdx.x*16+lane, token=blockIdx.y*64;
    const int offset=blockIdx.x*8+t%8+(t%32/8)*(width/4);
    const int input=min(token+t/2,n-1);
    __shared__ float4 a[8][4][8];
    __shared__ float4 b[8][17];
    float2 acc[8][streams]={};
    float4 w0,w1,x;
    auto load=[&](int k) {
        w0=weights[(k+t/32)*(stride/4)+offset];
        w1=weights[(k+t/32+4)*(stride/4)+offset];
        x=packed[input*64+k/4+t%2];
    };
    load(0);
    #pragma unroll 1
    for (int k=0;k<256;k+=8) {
        __syncthreads();
        a[t/32][t%32/8][t%8]=w0;
        a[t/32+4][t%32/8][t%8]=w1;
        #pragma unroll
        for (int j=0;j<4;++j)
            reinterpret_cast<float*>(b[4*(t%2)+j])[t/2]=reinterpret_cast<float*>(&x)[j];
        __syncthreads();
        if (k+8<256) load(k+8);
        #pragma unroll
        for (int p=0;p<8;++p) {
            const float4 v[2]={b[p][row],b[p][row+8]};
            #pragma unroll
            for (int c=0;c<streams;++c) {
                const float2 w=reinterpret_cast<const float2*>(a[p][c])[lane];
                #pragma unroll
                for (int i=0;i<8;++i) {
                    const float value=reinterpret_cast<const float*>(v)[i];
                    acc[i][c].x=fmaf(w.x,value,acc[i][c].x);
                    acc[i][c].y=fmaf(w.y,value,acc[i][c].y);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<8;++i) {
        const int r=token+4*row+i%4+(i/4)*32;
        if (r>=n) return;
        activate_gates(acc[i]);
        float2 y={};
        #pragma unroll
        for (int c=0;c<streams;++c) {
            const float2 h=norm[(r*streams+c)*(width/2)+channel];
            y.x+=h.x*acc[i][c].x;
            y.y+=h.y*acc[i][c].y;
        }
        out[r*(width/2)+channel]=make_float2(y.x*.25f,y.y*.25f);
    }
}

__device__ void scatter(float* h,int i,const float* low,float value) {
    #pragma unroll
    for (int c=0;c<streams;++c) h[c*width+i]+=value*low[256+c];
}

__global__ void add_attention(float* h,const float* y,const float* low) {
    int i=blockIdx.x*block+threadIdx.x;
    int row=blockIdx.y;
    scatter(h+row*stride,i,low+row*low_stride,y[row*width+i]);
}

// Normalization and gating depend only on this token and residual stream.
__device__ __forceinline__ float2 ple_factors(const float* h,const float* k,const float* v,
                                              const float* nk,const float* nq) {
    int base=blockIdx.x*width+threadIdx.x;
    float kk=0,qq=0,vv=0;
    #pragma unroll
    for (int j=0;j<8;++j) {
        int i=base+j*block;
        float x=v[i%width];
        kk+=k[i]*k[i];
        qq+=h[i]*h[i];
        vv+=x*x;
    }
    float ks=rsqrtf(sum(kk)/width+1e-6f);
    float qs=rsqrtf(sum(qq)/width+1e-6f);
    float dot=0;
    #pragma unroll
    for (int j=0;j<8;++j) {
        int i=base+j*block;
        dot+=(k[i]*ks*nk[i])*(h[i]*qs*nq[i]);
    }
    dot=sum(dot)*rsqrtf(float(width));
    float gate=sigmoid(dot==0.f?0.f:copysignf(sqrtf(fmaxf(fabsf(dot),1e-6f)),dot));
    float scale=rsqrtf(sum(vv)/width*gate*gate+1e-6f);
    return make_float2(gate,scale);
}

template<bool record>
__device__ __forceinline__ void ple_row(float* h,const float* k,const float* v,
                    const float* nk,const float* nq,const float* nc,const __half* conv,
                    float* history,int pos,float* undo) {
    const int base=blockIdx.x*width+threadIdx.x;
    const auto factors=ple_factors(h,k,v,nk,nq);
    #pragma unroll
    for (int j=0;j<8;++j) {
        int i=base+j*block;
        float gated=v[i%width]*factors.x;
        float current=gated*factors.y*nc[i];
        float out=0;
        // Lag nine expires as the new state is written. No other thread reads this channel.
        for (int tap=0;tap<3;++tap) {
            const float previous=history[((pos+tap*3)%9)*stride+i];
            if constexpr (record) if (!tap) undo[i]=previous;
            out+=previous*__half2float(conv[4*i+tap]);
        }
        history[(pos%9)*stride+i]=current;
        out+=current*__half2float(conv[4*i+3]);
        h[i]+=gated+silu(out);
    }
}

__global__ void ple_prepare(const float* h,const float* k,const float* v,
                            const float* nk,const float* nq,float2* factors) {
    const int row=blockIdx.y;
    const auto f=ple_factors(h+row*stride,k+row*stride,v+row*width,nk,nq);
    if (!threadIdx.x) factors[row*streams+blockIdx.x]=f;
}

// A tile follows one dilation phase. Its three preceding values come from
// the input and factors, except for the first tile, which owns the ring.
template<int rows>
__global__ void ple_convolve(float* h,const float* v,const float* nc,const __half* conv,
                             float* history,const float2* factors,int start,int n) {
    const int i=blockIdx.x*block+threadIdx.x;
    const int first=blockIdx.y*(3*rows)+blockIdx.z;
    if (first>=n) return;
    const float gamma=nc[i];
    auto sample=[&](int row) {
        const auto f=factors[row*streams+i/width];
        const float gated=v[row*width+i%width]*f.x;
        return make_float2(gated,gated*f.y*gamma);
    };
    float lag[3];
    #pragma unroll
    for (int j=0;j<3;++j) {
        const int r=first+3*j;
        if (!blockIdx.y) {
            // Every other tile reconstructs its own taps. This thread is
            // the only reader and writer of these three history slots.
            float& slot=history[((start+r)%9)*stride+i];
            lag[j]=slot;
            slot=sample(n-1-(n-1-r)%9).y;
        } else lag[j]=sample(r-9).y;
    }
    #pragma unroll
    for (int j=0;j<rows;++j) {
        const int row=first+3*j;
        if (row>=n) break;
        const auto x=sample(row);
        float out=0;
        #pragma unroll
        for (int tap=0;tap<3;++tap) out+=lag[tap]*__half2float(conv[4*i+tap]);
        out+=x.y*__half2float(conv[4*i+3]);
        h[row*stride+i]+=x.x+silu(out);
        lag[0]=lag[1];
        lag[1]=lag[2];
        lag[2]=x.y;
    }
}

// Dilation three gives each sequence three independent histories. All taps
// for one channel stay with the same thread, even across a ring wrap.
template<bool record>
__global__ void ple(float* h,const float* k,const float* v,const float* nk,const float* nq,
                    const float* nc,const __half* conv,float* history,const int* position,
                    int start,int n,float* undo) {
    if (position) start=*position;
    for (int row=blockIdx.y;row<n;row+=3)
        ple_row<record>(h+row*stride,k+row*stride,v+row*width,nk,nq,nc,conv,history,start+row,
                        record ? undo+row*stride : nullptr);
}

// Map floats to signed integer order for the warp max. The same bit
// transform decodes the result. Compare floats for ties, including +/-0.
__device__ int ordered_bits(int bits) { return bits^((bits>>31)&0x7fffffff); }

__global__ void select8(const float* logits,Routes* result) {
    logits+=blockIdx.x*256;
    result+=blockIdx.x;
    // Each lane owns eight experts. Resolve equal logits in ascending expert order.
    float scores[8];
    int lane=threadIdx.x;
    #pragma unroll
    for (int i=0;i<8;++i) scores[i]=logits[lane+32*i];
    float mass=0, peak=0, selected=0;
    int expert=0;
    for (int r=0;r<8;++r) {
        float best=-CUDART_INF_F;
        int id=lane;
        #pragma unroll
        for (int i=0;i<8;++i) {
            if (scores[i]>best) { best=scores[i]; id=lane+i*32; }
        }
#if __CUDA_ARCH__ >= 800
        const int key=__reduce_max_sync(0xffffffff,ordered_bits(__float_as_int(best)));
        const float high=__int_as_float(ordered_bits(key));
        id=__reduce_min_sync(0xffffffff,best==high?id:256);
        best=high;
#else
        for (int s=16;s;s/=2) {
            float peer=__shfl_xor_sync(0xffffffff,best,s);
            int p=__shfl_xor_sync(0xffffffff,id,s);
            if (peer>best || (peer==best && p<id)) { best=peer; id=p; }
        }
#endif
        if (r==0) peak=best;
        float weight=expf(best-peak);
        mass+=weight;
        if (lane==r) { expert=id; selected=weight; }
        #pragma unroll
        for (int i=0;i<8;++i) if (id==lane+32*i) scores[i]=-CUDART_INF_F;
    }
    if (lane<8) {
        result->ids[lane]=expert;
        result->weights[lane]=selected/mass;
    }
}

__device__ int inclusive_scan(int x) {
    for (int delta=1;delta<32;delta*=2) {
        const int other=__shfl_up_sync(0xffffffff,x,delta);
        if ((threadIdx.x&31)>=delta) x+=other;
    }
    return x;
}

// A token selects an expert at most once. One bit per row is enough to
// rank all assignments in a tile, including many repeated routing patterns.
constexpr int tile_rows=256;
__device__ int expert_base(int count) {
    __shared__ int totals[8];
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int end=inclusive_scan(count);
    if (lane==31) totals[warp]=end;
    __syncthreads();
    int base=inclusive_scan(lane<8?totals[lane]:0);
    int previous=__shfl_sync(0xffffffff,base,(warp+31)%32);
    return (warp?previous:0)+end-count;
}

template<bool tiled>
__global__ void group(const Routes* top,int n,int* offsets,int* order) {
    constexpr int words_max=tile_rows/32;
    __shared__ unsigned rows[words_max][256];
    __shared__ unsigned short prefix[words_max][256];
    const int t=threadIdx.x, first=blockIdx.x*tile_rows;
    top+=first;
    n=min(n-first,tile_rows);
    const int words=(n+31)/32;
    for (int j=0;j<words;++j) rows[j][t]=0;
    __syncthreads();
    for (int p=t;p<n*8;p+=block) {
        const int r=p/8, e=top[r].ids[p%8];
        atomicOr(&rows[r/32][e],1u<<(r%32));
    }
    __syncthreads();
    int count=0;
    for (int j=0;j<words;++j) {
        prefix[j][t]=count;
        count+=__popc(rows[j][t]);
    }
    if constexpr (tiled) offsets[blockIdx.x*256+t]=count;
    else {
        offsets[t]=expert_base(count);
        if (!t) offsets[256]=n*8;
    }
    __syncthreads();
    for (int p=t;p<n*8;p+=block) {
        const int r=p/8, e=top[r].ids[p%8];
        unsigned below=(1u<<(r%32))-1;
        int rank=prefix[r/32][e]+__popc(rows[r/32][e]&below);
        if constexpr (tiled) order[first*8+p]=rank;
        else order[offsets[e]+rank]=p;
    }
}

__global__ void tile_bases(int* counts,int tiles,int* offsets,int n) {
    const int t=threadIdx.x;
    int sum=0;
    for (int i=0;i<tiles;++i) sum+=counts[i*256+t];
    int base=expert_base(sum);
    offsets[t]=base;
    if (!t) offsets[256]=n*8;
    for (int i=0;i<tiles;++i) {
        const int count=counts[i*256+t];
        counts[i*256+t]=base;
        base+=count;
    }
}

__global__ void scatter(const Routes* top,int n,const int* bases,const int* ranks,int* order) {
    const int p=blockIdx.x*block+threadIdx.x;
    if (p>=n*8) return;
    int r=p/8, e=top[r].ids[p%8];
    order[bases[r/tile_rows*256+e]+ranks[p]]=p;
}

// H for a second proposal comes from the draft layer. Its four streams can
// have different scales from the backbone. Learn only the mean offset in
// each normalized channel, before the learned gamma in pair_hidden.
template<bool observe>
__global__ void draft_bias(const float* x,float* history,float* corrected) {
    const int base=blockIdx.x*width+threadIdx.x;
    float val[width/block],sq=0;
    #pragma unroll
    for (int j=0;j<width/block;++j) {
        val[j]=x[base+j*block];
        sq=fmaf(val[j],val[j],sq);
    }
    const float inv=rsqrtf(sum(sq)/width+1e-6f);
    #pragma unroll
    for (int j=0;j<width/block;++j) {
        const int i=base+j*block;
        if constexpr (observe) {
            const float error=val[j]*inv-history[stride+i];
            history[i]+=(error-history[i])*(1.f/16);
        } else {
            history[stride+i]=val[j]*inv;
            corrected[i]=val[j]+history[i]*(1.f/inv);
        }
    }
}

__global__ void gated(float* gate,const float* up) {
    int i=blockIdx.x*block+threadIdx.x;
    gate[i]=silu(gate[i])*up[i];
}

template<bool defer>
__global__ void add_moe(float* h,const float* low,const float* shared,const float* score,
                        const float* routed,const Routes* top) {
    int i=blockIdx.x*block+threadIdx.x;
    int row=blockIdx.y;
    routed+=row*8*width;
    top+=row;
    float y=0;
    #pragma unroll
    for (int r=0;r<8;++r) y+=routed[r*width+i]*top->weights[r];
    y+=shared[row*width+i]*sigmoid(score[row]);
    if constexpr (defer) h[row*width+i]=y;
    else scatter(h+row*stride,i,low+row*low_stride,y);
}
}

void broadcast(float* h,int* position,int pos,cudaStream_t s) {
    copy_streams<<<24,block,0,s>>>(h,position,pos);
}
void norm4(const float* x,const float* gamma,float* out,cudaStream_t s,int n) {
    rms<><<<dim3(4,n),block,0,s>>>(x,gamma,out);
}
void inject_norm4(float* h,const float* update,const float* low,const float* gamma,float* out,cudaStream_t s,int n) {
    rms<Rms::injected><<<dim3(4,n),block,0,s>>>(h,gamma,out,update,low);
}
void norm4_half(float* h,const float* update,const float* low,const float* gamma,void* out,float* scales,cudaStream_t s,int n) {
    const auto kernel=update ? rms<Rms::injected,float,__half> : rms<Rms::normal,float,__half>;
    kernel<<<dim3(streams,n),block,0,s>>>(h,gamma,static_cast<__half*>(out),update,low,scales);
}
template<Rms mode,class Input>
static void packed_rms(Input* h,const float* gamma,float* out,cudaStream_t s,int n,const void* next,int bytes,
                       const float* update=nullptr,const float* low=nullptr) {
    if (next) {
        const int lines=(bytes+127)/128;
        const int groups=(lines+streams*block-1)/(streams*block);
        warm_rms<mode><<<dim3(streams,n+groups),block,0,s>>>(
            h,gamma,out,n,static_cast<const char*>(next),lines,update,low);
    } else rms<mode><<<dim3(streams,n),block,0,s>>>(h,gamma,out,update,low);
}
void norm4_packed(const float* h,const float* gamma,float* out,cudaStream_t s,int n,
                  const void* next,int bytes) {
    packed_rms<Rms::packed>(h,gamma,out,s,n,next,bytes);
}
void inject_norm4_packed(float* h,const float* update,const float* low,const float* gamma,float* out,
                         cudaStream_t s,int n,const void* next,int bytes) {
    packed_rms<Rms::packed_injected>(h,gamma,out,s,n,next,bytes,update,low);
}
void pair_hidden(const float* x,const float* gamma,float* pair,cudaStream_t s,int n) {
    rms<Rms::hidden><<<dim3(4,n),block,0,s>>>(x,gamma,pair+width);
}
void adjust_draft(float* forecast,float* history,cudaStream_t s) {
    draft_bias<false><<<streams,block,0,s>>>(forecast,history,forecast);
}
void observe_draft(const float* target,float* history,cudaStream_t s) {
    draft_bias<true><<<streams,block,0,s>>>(target,history,nullptr);
}

void pair_embedding(const float* x,const float* gamma,float* pair,cudaStream_t s,int n) {
    rms<Rms::embedding><<<dim3(1,n),block,0,s>>>(x,gamma,pair);
}
void pair_half(const float* h,const float* hn,const float* e,const float* en,void* pair,cudaStream_t s,int n) {
    auto* out=static_cast<__half*>(pair);
    rms<Rms::hidden><<<dim3(streams,n),block,0,s>>>(h,hn,out+width);
    rms<Rms::embedding><<<dim3(1,n),block,0,s>>>(e,en,out);
}
void activate_hc(float* low,cudaStream_t s,int n,float* packed,int pitch,const float* parts) {
    if (parts) activate<5><<<n,block,0,s>>>(low,packed,low_stride,parts);
    else activate<<<n,block,0,s>>>(low,packed,pitch);
}
void mix(const float* norm,const float* gate,float* x,cudaStream_t s,int n) {
    combine<<<dim3(8,n),block,0,s>>>(norm,gate,x);
}
void mix_columns(const float* weights,const float* packed,const float* norm,float* out,cudaStream_t s,int n) {
    project_mix<<<dim3(width/32,(n+63)/64),128,0,s>>>(reinterpret_cast<const float4*>(weights),
        reinterpret_cast<const float4*>(packed),reinterpret_cast<const float2*>(norm),reinterpret_cast<float2*>(out),n);
}
bool half_mix_supported() {
    cudaFuncAttributes attr{};
    const auto status=cudaFuncGetAttributes(&attr,hc_half::project);
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return attr.ptxVersion>=80;
}
void mix_half(const void* weights,float* low,const float* residual,const float* gamma,const float* scales,
              float* out,void* scratch,cudaStream_t s,int n) {
    activate<<<n,block,0,s>>>(low,static_cast<__half*>(scratch),low_stride);
    const dim3 grid(width/hc_half::channels,n/hc_half::rows);
    hc_half::project<<<grid,dim3(32,hc_half::warps),0,s>>>(static_cast<const int4*>(weights),static_cast<const int4*>(scratch),
        reinterpret_cast<const float2*>(residual),reinterpret_cast<const float2*>(gamma),scales,reinterpret_cast<float2*>(out));
}
void inject(float* residual,const float* y,const float* low,cudaStream_t s,int n) {
    add_attention<<<dim3(8,n),block,0,s>>>(residual,y,low);
}
void apply_ple(float* h,const float* key,const float* value,const float* nk,const float* nq,
               const float* nc,const void* conv,float* history,const int* position,cudaStream_t s) {
    ple<false><<<4,block,0,s>>>(h,key,value,nk,nq,nc,static_cast<const __half*>(conv),history,position,0,1,nullptr);
}
void apply_ple_batch(float* h,const float* key,const float* value,const float* nk,const float* nq,
                     const float* nc,const void* conv,float* history,int start,int n,cudaStream_t s,
                     const int* position,float* undo,float* scratch) {
    if (scratch && n>=32 && !position && !undo) {
        constexpr int rows=8;
        auto* factors=reinterpret_cast<float2*>(scratch);
        ple_prepare<<<dim3(streams,n),block,0,s>>>(h,key,value,nk,nq,factors);
        const dim3 grid(stride/block,(n+3*rows-1)/(3*rows),3);
        ple_convolve<rows><<<grid,block,0,s>>>(h,value,nc,static_cast<const __half*>(conv),history,factors,start,n);
        return;
    }
    const auto kernel=undo ? ple<true> : ple<false>;
    kernel<<<dim3(4,n<3?n:3),block,0,s>>>(h,key,value,nk,nq,nc,static_cast<const __half*>(conv),
                                         history,position,start,n,undo);
}
void route(const float* logits,Routes* top,cudaStream_t s,int n) {
    select8<<<n,32,0,s>>>(logits,top);
}
void group_routes(const Routes* top,int n,int* offsets,int* order,void* scratch,cudaStream_t s) {
    if (n<=tile_rows) {
        group<false><<<1,block,0,s>>>(top,n,offsets,order);
        return;
    }
    // Reuse expired router logits for local ranks and per-tile histograms.
    const int tiles=(n+tile_rows-1)/tile_rows;
    auto* ranks=static_cast<int*>(scratch);
    auto* counts=ranks+n*8;
    group<true><<<tiles,block,0,s>>>(top,n,counts,ranks);
    tile_bases<<<1,block,0,s>>>(counts,tiles,offsets,n);
    scatter<<<(8*n+block-1)/block,block,0,s>>>(top,n,counts,ranks,order);
}
void swiglu(float* gate,const float* up,int count,cudaStream_t s) {
    gated<<<count/block,block,0,s>>>(gate,up);
}
void merge(float* h,const float* low,const float* shared,const float* score,
           const float* routed,const Routes* top,cudaStream_t s,int n) {
    add_moe<false><<<dim3(8,n),block,0,s>>>(h,low,shared,score,routed,top);
}
void merge_update(float* x,const float* shared,const float* score,
                  const float* routed,const Routes* top,cudaStream_t s,int n) {
    add_moe<true><<<dim3(8,n),block,0,s>>>(x,nullptr,shared,score,routed,top);
}
}
