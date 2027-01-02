#include "execution/dflash_cuda.hpp"
#include "execution/dflash_cuda.cuh"
#include "execution/dflash_legacy.cuh"
#include "execution/dflash_screen.cuh"
#include "backends/distribution.cuh"
#include "backends/memory.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>
#include <cstdlib>
#include <cstring>

namespace ae::draft {
namespace df {
// The fourth draft layer exceeds 180k in real residuals. FP16 overflows.
using Scalar=__nv_bfloat16;
constexpr int H=2048,V=248320,N=8,K=256,D=128,F=6144,ring=2048+N;
using cuda::check;
void check(cublasStatus_t s) { if (s!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("DFlash cuBLAS failure"); }
__device__ float reduce(float x) {
    for (int s=16;s;s/=2) x+=__shfl_xor_sync(0xffffffff,x,s);
    return x;
}
__device__ float bf(unsigned short w) {return __uint_as_float(unsigned(w)<<16);}
__device__ Scalar q8(const signed char* p,int i) {
    p+=34*(i/32);
    return __float2bfloat16(float(*reinterpret_cast<const half*>(p))*p[2+i%32]);
}
__global__ void expand_q8(const signed char* p,Scalar* y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) y[i]=q8(p,i);
}
struct Window { const float* taps; int first,end,anchor; };
__global__ void cast(const Window* window,Scalar* y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) y[i]=__float2bfloat16(window->taps[i]);
}
// Capture the taps into draft-owned storage on the producer's stream. The
// target can reuse its trial buffer immediately, even if drafting is paused.
__global__ void stage_trial(const float* taps,Scalar* features,Window* window,int end) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (!i) window->end=end;
    features[i]=__float2bfloat16(taps[i]);
}
__global__ void embed(const signed char* w,const Window* window,int mask,Scalar* x,float* residual) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    x[i]=q8(w,(i<H?window->anchor:mask)*H+i%H);
    if (residual) residual[i]=float(x[i]);
}
__device__ float inv_rms(float sum,float eps) {
    const int c=threadIdx.x;
    __shared__ float r[8];
    sum=reduce(sum);
    if (c%32==0) r[c/32]=sum;
    __syncthreads();
    return rsqrtf(reduce(c%32<8?r[c%32]:0.f)/H+eps);
}
__global__ void normalize(const Scalar* w,const Scalar* x,Scalar* y,float eps) {
    const int t=blockIdx.x,c=threadIdx.x;
    x+=t*H; y+=t*H;
    float sum=0;
    for (int i=c;i<H;i+=256) { float v=x[i]; sum+=v*v; }
    float inv=inv_rms(sum,eps);
    for (int i=c;i<H;i+=256) y[i]=__float2bfloat16(float(x[i])*inv*float(w[i]));
}
__device__ float filter(const Scalar* base,const Scalar* dyn,const Scalar* x,int i,int b) {
    int c=i%H;
    dyn+=i/H*512+b*128+c/16;
    base+=b*H+c;
    float v=(float(base[0])+float(dyn[0]))*float(x[i]);
    if (i>=H) v+=(float(base[H])+float(dyn[128]))*float(x[i-H]);
    return v;
}
template<bool add>
__global__ void convolution(const Scalar* base,const Scalar* dyn,const Scalar* x,Scalar* y) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=filter(base,dyn,x,i,add?2:0);
    y[i]=__float2bfloat16(add?v+float(y[i]):v);
}
// Keep the residual in FP32 across branches. Only the next GEMM input
// needs rounding, after applying its normalization.
__global__ void add_norm(const Scalar* base,const Scalar* dyn,const Scalar* branch,float* residual,
                         const Scalar* w,Scalar* y,float eps) {
    const int offset=blockIdx.x*H+threadIdx.x;
    float row[H/256],sum=0;
    #pragma unroll
    for (int j=0;j<H/256;++j) {
        const int i=offset+256*j;
        row[j]=residual[i]+filter(base,dyn,branch,i,2);
        residual[i]=row[j];
        sum+=row[j]*row[j];
    }
    const float inv=inv_rms(sum,eps);
    #pragma unroll
    for (int j=0;j<H/256;++j)
        y[offset+256*j]=__float2bfloat16(row[j]*inv*float(w[threadIdx.x+256*j]));
}
__global__ void silu(Scalar* g,const Scalar* u) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float a=g[i];g[i]=__float2bfloat16(a*float(u[i])/(1.f+__expf(-a)));
}
// One warp normalizes a full head before rotating corresponding half-head pairs.
template<bool key>
__global__ void rotate(const Scalar* w,const Scalar* x,const Scalar* v,Scalar* y,Scalar* values,
                       const Window* window,int offset,float eps,float theta) {
    constexpr int stride=key?K:H;
    int lane=threadIdx.x,pos=window->end+offset+int(blockIdx.x);
    int in=blockIdx.x*stride+blockIdx.y*D;
    int out=key?(pos%ring)*K+blockIdx.y*D:in;
    float a[4],sum=0;
    for(int j=0;j<4;++j) {
        int i=lane+j*32;
        a[j]=x[in+i];sum+=a[j]*a[j];
        if constexpr(key) values[out+i]=v[in+i];
    }
    float inv=rsqrtf(reduce(sum)/D+eps);
    // Store the four coefficients consumed by one lane together. This
    // preserves the original FP32 dot product and its warp reduction.
    __align__(8) Scalar coeff[4];
    for(int j=0;j<2;++j) {
        int i=lane+j*32;
        float sn,cs;
        sincosf(float(pos)*powf(theta,-i/64.f),&sn,&cs);
        float l=a[j]*inv*float(w[i]),r=a[j+2]*inv*float(w[i+64]);
        coeff[j]=__float2bfloat16(l*cs-r*sn);
        coeff[j+2]=__float2bfloat16(r*cs+l*sn);
    }
    reinterpret_cast<uint2*>(y+out)[lane]=*reinterpret_cast<const uint2*>(coeff);
}
template<bool striped>
__global__ void attend(const Scalar* q,const Scalar* keys,const Scalar* vals,Scalar* out,const Window* window) {
    int h=blockIdx.x%16,t=blockIdx.x/16,lane=threadIdx.x%32,warp=threadIdx.x/32;
    int end=window->end+t+1,start=max(window->first,end-2048),n=end-start;
    const uint2 u=reinterpret_cast<const uint2*>(q+blockIdx.x*D)[lane];
    const float4 query={bf(u.x),bf(u.x>>16),bf(u.y),bf(u.y>>16)};
    __shared__ float score[2048];
    __shared__ float partial[8];
    float mx=-CUDART_INF_F;
    const int origin=start%ring;
    keys+=(h/8)*D;
    #pragma unroll 4
    for (int j=warp;j<n;j+=8) {
        int slot=origin+j;
        if (slot>=ring) slot-=ring;
        const uint2 k=reinterpret_cast<const uint2*>(keys+slot*K)[lane];
        float p=query.x*bf(k.x);
        p+=query.y*bf(k.x>>16);
        p+=query.z*bf(k.y);
        p+=query.w*bf(k.y>>16);
        p=reduce(p)*0.08838834764831845f;
        if (!lane) score[j]=p;
        mx=fmaxf(mx,p);
    }
    if (!lane) partial[warp]=mx;
    __syncthreads();
    mx=lane<8?partial[lane]:-CUDART_INF_F;
    for (int s=16;s;s/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,s));
    __syncthreads();
    float sum=0;
    for (int i=threadIdx.x;i<n;i+=256) {
        score[i]=__expf(score[i]-mx);
        sum+=score[i];
    }
    sum=reduce(sum);
    if (!lane) partial[warp]=sum;
    __syncthreads();
    sum=reduce(lane<8?partial[lane]:0.f);
    if constexpr (striped) {
        // Split the history over all eight warps. Each lane owns four
        // adjacent value channels; combine them in a fixed reduction order.
        __shared__ float4 stripes[8][32];
        float4 acc{};
        const int first=start%ring;
        vals+=(h/8)*D+lane*4;
        #pragma unroll 4
        for (int j=warp;j<n;j+=8) {
            int slot=first+j;
            if (slot>=ring) slot-=ring;
            const uint2 p=*reinterpret_cast<const uint2*>(vals+slot*K);
            const float w=score[j];
            acc.x+=w*bf(p.x); acc.y+=w*bf(p.x>>16);
            acc.z+=w*bf(p.y); acc.w+=w*bf(p.y>>16);
        }
        stripes[warp][lane]=acc;
        __syncthreads();
        if (!warp) {
            #pragma unroll
            for (int j=1;j<8;++j) {
                const float4 v=stripes[j][lane];
                acc.x+=v.x; acc.y+=v.y; acc.z+=v.z; acc.w+=v.w;
            }
            out+=blockIdx.x*D+lane*4;
            out[0]=__float2bfloat16(acc.x/sum); out[1]=__float2bfloat16(acc.y/sum);
            out[2]=__float2bfloat16(acc.z/sum); out[3]=__float2bfloat16(acc.w/sum);
        }
    } else if (threadIdx.x<D) {
        float y=0;
        vals+=(h/8)*D+threadIdx.x;
        int first=start%ring, split=min(n,ring-first);
        #pragma unroll 16
        for(int j=0;j<split;++j) y+=score[j]*float(vals[(first+j)*K]);
        #pragma unroll 16
        for(int j=split;j<n;++j) y+=score[j]*float(vals[(j-split)*K]);
        out[blockIdx.x*D+threadIdx.x]=__float2bfloat16(y/sum);
    }
}
// One dynamic scale per normalized draft output. Pad to eight columns for
// the tensor product while keeping every vocabulary row in its native INT8.
__global__ void quantize(const Scalar* x,signed char* out,float* scales) {
    int t=blockIdx.x,j=threadIdx.x;
    x+=t*H;
    out+=t*H;
    float mx=0;
    for (int i=j;i<H;i+=256) mx=fmaxf(mx,fabsf(float(x[i])));
    for (int s=16;s;s/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,s));
    __shared__ float partial[8];
    if (j%32==0) partial[j/32]=mx;
    __syncthreads();
    mx=partial[j%8];
    for (int s=4;s;s/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,s));
    float inv=mx>0?127.f/mx:0.f;
    if (!j) scales[t]=mx/127.f;
    for (int i=j;i<H;i+=256) out[i]=__float2int_rn(float(x[i])*inv);
}
__global__ void unpack_scores(float* out,const float* weights,const float* activations) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    out[i]=float(__float_as_int(out[i]))*(weights[i%V]*activations[i/V]);
}
struct Selection { int ids[7]; float margins[7]; };
__global__ void choose(const RankedToken* top,const Scalar* p,const Scalar* s,const Scalar* z,const Window* window,
                       Selection* output,float pair_weight,const int* shortlist) {
    __shared__ float scores[16];
    __shared__ int tokens[16];
    __shared__ int prev;
    int i=threadIdx.x/32,lane=threadIdx.x%32;
    if (!threadIdx.x) prev=window->anchor;
    for(int t=0;t<7;++t) {
        __syncthreads();
        auto c=top[t*16+i];
        if (shortlist) c.id=shortlist[t*(V/screen::group)+c.id];
        float u=0;
        for(int j=lane;j<256;j+=32)
            u+=float(p[prev*256+j])*float(z[t*256+j])*float(s[c.id*256+j]);
        u=reduce(u);
        if (!lane) {
            scores[i]=pair_weight*u+c.logit;
            tokens[i]=c.id;
        }
        __syncthreads();
        if (!threadIdx.x) {
            int k=0;
            float best=scores[0],second=-CUDART_INF_F;
            #pragma unroll
            for(int j=1;j<16;++j) {
                float score=scores[j];
                second=fmaxf(second,fminf(best,score));
                if(score>best) {best=score; k=j;}
            }
            output->ids[t]=prev=tokens[k];
            output->margins[t]=best-second;
        }
    }
}
}

using namespace df;
struct DFlashCuda::State {
    int ordinal=0,first=0,end=0,mask;
    float eps,theta;
    std::vector<std::unique_ptr<cuda::Buffer>> owned;
    cublasHandle_t blas=nullptr;
    cudaStream_t stream{};
    Window* window;
    struct Transfer { Window input; Selection output; };
    cuda::Pinned staging{sizeof(Transfer)};
    Transfer* host=staging.data<Transfer>();
    cuda::Graph graphs[N+1];
    struct Pipeline {
        cuda::Stream work;
        cuda::Event ready,done;
        cuda::Graph graphs[N];
        int rows=0,accepted=0;
    };
    std::unique_ptr<Pipeline> pipe;
    bool capture=!std::getenv("AE_DFLASH_NO_GRAPH"),warm=false;
    bool legacy=false;
    bool striped=false;
    // The head and the pair predictor share context. Discount the latter
    // when choosing a draft, without changing the target distribution.
    float pair_weight=0.6f;
    struct Branch {Scalar *norm,*proj,*base;};
    struct Block {
        Branch attn,ffn;
        Scalar *q,*k,*v,*o,*qn,*kn,*gate,*up,*down,*keys,*values;
    } layers[5];
    Scalar *fc,*norm,*final,*selector,*prev,*next;
    signed char *head,*query;
    float *head_scales,*query_scales;
    unsigned* index=nullptr;
    float* index_scale=nullptr;
    float* residual=nullptr;
    signed char* embedding;
    std::unique_ptr<cuda::Pinned> tables;
    Selection* selection;
    float* logits;
    void* scratch;
    Scalar *features,*ctx,*x,*z,*tmp,*dyn,*q,*k,*v,*g,*u;

    template<class T=Scalar> T* alloc(size_t count,Data src=nullptr) {
        owned.push_back(std::make_unique<cuda::Buffer>(count*sizeof(T)));
        T* p=owned.back()->data<T>();
        if(src) check(cudaMemcpy(p,src,count*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    ~State() {
        cudaSetDevice(ordinal);
        if (pipe && pipe->rows) cudaStreamSynchronize(pipe->work);
        if (blas) cublasDestroy(blas);
    }
    void upload(const Source& a,bool screen_head) {
        int major=0;
        check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,ordinal));
        const char* fallback=std::getenv("AE_DFLASH_LEGACY");
        legacy=major<8 || (fallback && *fallback=='1');
        if (auto flag=std::getenv("AE_DFLASH_PIPELINE"); flag && *flag=='1' && !legacy && capture)
            pipe=std::make_unique<Pipeline>();
        striped=!legacy;
        if (auto value=std::getenv("AE_DFLASH_STRIPED")) striped=*value=='1';
        if (auto value=std::getenv("AE_DFLASH_PAIR_WEIGHT")) {
            char* endptr;
            pair_weight=std::strtof(value,&endptr);
            if (endptr==value || *endptr || !(pair_weight>=0 && pair_weight<=1))
                throw std::invalid_argument("AE_DFLASH_PAIR_WEIGHT must be between 0 and 1");
        }
        check(cublasCreate(&blas));
        mask=a.mask; eps=a.eps; theta=a.theta;
        // Reuse one conversion buffer. All subsequent windows use fixed addresses.
        cuda::Buffer upload_buffer(5*H*H/32*34);
        auto temp=upload_buffer.data<signed char>();
        auto matrix=[&](Data p,int n,bool quant=false) {
            if (!quant) return alloc(n,p);
            auto y=alloc(n);
            check(cudaMemcpy(temp,p,n/32*34,cudaMemcpyHostToDevice));
            expand_q8<<<(n+255)/256,256>>>(temp,y,n);
            return y;
        };
        head_scales=alloc<float>(V,a.scales);
        head=alloc<signed char>(V*H,a.head);
        if (auto value=std::getenv("AE_DFLASH_SCREEN"); !legacy && (value ? *value=='1' : screen_head)) {
            cudaFuncAttributes attr{};
            check(cudaFuncGetAttributes(&attr,screen::search<H,V>));
            if (attr.ptxVersion>=80) {
                index_scale=alloc<float>(V);
                index=alloc<unsigned>(V*H/16);
                auto scale=upload_buffer.data<float>();
                screen::scales<<<V,256>>>(head,scale,H);
                screen::pack<H,V><<<V*H/16/256,256>>>(head,scale,head_scales,index,index_scale);
            }
        }
        query=alloc<signed char>(N*H);
        check(cudaMemset(query+7*H,0,H));
        query_scales=alloc<float>(7);
        constexpr auto row_bytes=V*H/32*34, pair_bytes=V*K*2;
        if (a.host_tables) {
            tables=std::make_unique<cuda::Pinned>(row_bytes+2*pair_bytes);
            auto data=tables->data();
            std::memcpy(data,a.embed,row_bytes);
            std::memcpy(data+row_bytes,a.previous,pair_bytes);
            std::memcpy(data+row_bytes+pair_bytes,a.next,pair_bytes);
            void* view;
            check(cudaHostGetDevicePointer(&view,data,0));
            embedding=static_cast<signed char*>(view);
            prev=reinterpret_cast<Scalar*>(embedding+row_bytes);
            next=prev+V*K;
        } else {
            embedding=alloc<signed char>(row_bytes,a.embed);
            prev=matrix(a.previous,V*K);
            next=matrix(a.next,V*K);
        }
        selector=matrix(a.selector,H*K);
        fc=matrix(a.fc,H*H*5,true);
        norm=matrix(a.norm,H);final=matrix(a.final,H);
        auto side=[&](Side b) {
            return Branch{matrix(b.norm,H),matrix(b.projection,512*H),matrix(b.base,4*H)};
        };
        for (int i=0;i<5;++i) {
            auto& l=a.layers[i];
            layers[i]={side(l.attn),side(l.ffn),matrix(l.q,H*H,true),matrix(l.k,H*K,true),
                matrix(l.v,H*K,true),matrix(l.o,H*H,true),matrix(l.qn,D),matrix(l.kn,D),
                matrix(l.gate,H*F,true),matrix(l.up,H*F,true),matrix(l.down,F*H,true),
                alloc(ring*K),alloc(ring*K)};
        }
        window=alloc<Window>(1);
        features=alloc(2048*5*H);ctx=alloc(2048*H);
        x=alloc(N*H);z=alloc(N*H);tmp=alloc(N*H);dyn=alloc(N*512);
        if (auto v=std::getenv("AE_DFLASH_FUSED"); v && *v=='1') residual=alloc<float>(N*H);
        q=alloc(N*H);k=alloc(2048*K);v=alloc(2048*K);
        g=alloc(N*F);u=alloc(N*F);
        logits=alloc<float>(N*V);scratch=alloc<char>(7*cuda::rank_bytes);selection=alloc<Selection>(1);
        check(cudaGetLastError());
    }
    void mm(const Scalar* w,const Scalar* input,Scalar* out,int rows,int in,int cols) {
        if (legacy) return legacy_mm(w,input,out,rows,in,cols,stream);
        float one=1,zero=0;
        check(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,cols,rows,in,&one,w,CUDA_R_16BF,in,
              input,CUDA_R_16BF,in,&zero,out,CUDA_R_16BF,cols,
              CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void cache(Block& l,Scalar* input,int rows,int offset) {
        mm(l.k,input,k,rows,H,K);
        mm(l.v,input,v,rows,H,K);
        rotate<true><<<dim3(rows,K/D),32,0,stream>>>(l.kn,k,v,l.keys,l.values,window,offset,eps,theta);
    }
    void context(int n) {
        mm(fc,features,ctx,n,H*5,H);
        normalize<<<n,256,0,stream>>>(norm,ctx,ctx,eps);
    }
    void prefetch(const float* taps,int n,int pos,cudaStream_t producer) {
        if (!pipe || pos!=end || !producer || n<1 || n>N || pipe->rows) return;
        auto& p=*pipe;
        auto& graph=p.graphs[n-1];
        if (!graph) {
            stream=p.work;
            check(cublasSetStream(blas,stream));
            graph.record(stream,[&] {
                context(n);
                for (auto& l:layers) cache(l,ctx,n,-n);
            });
        }
        stage_trial<<<n*H*5/256,256,0,producer>>>(taps,features,window,pos+n);
        p.ready.record(producer);
        p.ready.after(p.work);
        graph.launch(p.work);
        p.done.record(p.work);
        p.rows=n;
        p.accepted=0;
    }
    void prepare(Branch b) {
        mm(b.proj,tmp,dyn,N,H,512);
        convolution<false><<<N*H/256,256,0,stream>>>(b.base,dyn,tmp,z);
    }
    void finish(Branch b,const Scalar* norm) {
        if (residual)
            add_norm<<<N,256,0,stream>>>(b.base,dyn,z,residual,norm,tmp,eps);
        else {
            convolution<true><<<N*H/256,256,0,stream>>>(b.base,dyn,z,x);
            normalize<<<N,256,0,stream>>>(norm,x,tmp,eps);
        }
    }
    void forward(int n) {
        check(cudaMemcpyAsync(window,&host->input,sizeof(Window),cudaMemcpyHostToDevice,stream));
        if(n) {
            cast<<<n*H*5/256,256,0,stream>>>(window,features,n*H*5);
            context(n);
        }
        embed<<<N*H/256,256,0,stream>>>(embedding,window,mask,x,residual);
        normalize<<<N,256,0,stream>>>(layers[0].attn.norm,x,tmp,eps);
        for(int i=0;i<5;++i) {
            auto& l=layers[i];
            if(n) cache(l,ctx,n,-n);
            prepare(l.attn);
            mm(l.q,z,tmp,N,H,H);
            rotate<false><<<dim3(N,H/D),32,0,stream>>>(l.qn,tmp,nullptr,q,nullptr,window,0,eps,theta);
            cache(l,z,N,0);
            if (striped) attend<true><<<N*H/D,256,0,stream>>>(q,l.keys,l.values,tmp,window);
            else attend<false><<<N*H/D,256,0,stream>>>(q,l.keys,l.values,tmp,window);
            mm(l.o,tmp,z,N,H,H);
            finish(l.attn,l.ffn.norm);
            prepare(l.ffn);
            mm(l.gate,z,g,N,H,F);
            mm(l.up,z,u,N,H,F);
            silu<<<N*F/256,256,0,stream>>>(g,u);
            mm(l.down,g,z,N,F,H);
            finish(l.ffn,i+1<5 ? layers[i+1].attn.norm : final);
        }
        quantize<<<7,256,0,stream>>>(tmp+H,query,query_scales);
        int* shortlist=nullptr;
        float* scores=logits;
        if (index) {
            constexpr int size=V/screen::group;
            static_assert(2*7*size<=V && size%4==0);
            scores=logits+7*V;
            shortlist=reinterpret_cast<int*>(scores+7*size);
            auto query_words=reinterpret_cast<const int*>(query);
            screen::search<H,V><<<V/64,128,0,stream>>>(index,query_words,logits,index_scale);
            screen::refine<H,V><<<dim3(size/4,7),dim3(32,4),0,stream>>>(
                logits,reinterpret_cast<const int*>(head),query_words,head_scales,query_scales,scores,shortlist);
        } else {
            int one=1,zero=0;
            check(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,V,N,H,&one,head,CUDA_R_8I,H,
                  query,CUDA_R_8I,H,&zero,logits,CUDA_R_32I,V,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            unpack_scores<<<7*V/256,256,0,stream>>>(logits,head_scales,query_scales);
        }
        mm(selector,tmp+H,z,7,H,K);
        auto ranked=cuda::rank_logits(scores,index?V/screen::group:V,16,scratch,stream,7);
        choose<<<1,512,0,stream>>>(ranked,prev,next,z,window,selection,pair_weight,shortlist);
        check(cudaMemcpyAsync(&host->output,selection,sizeof(Selection),cudaMemcpyDeviceToHost,stream));
    }

    std::array<int,7> run(const float* taps,int n,int pos,int anchor) {
        check(cublasSetStream(blas,stream));
        // Only the target's accepted prefix becomes history. The N spare
        // ring entries cover every rejected row until cache(l,z,N,0)
        // overwrites it. After a gap, rebuild the whole suffix as usual.
        bool staged=false;
        if (pipe && pipe->rows) {
            pipe->done.after(stream);
            staged=pos==end && n==pipe->accepted && n>0;
            pipe->rows=0;
        }
        if (!pos || end!=pos) first=pos;
        end=pos+n;
        host->input={taps,first,end,anchor};
        if (staged) n=0;
        bool replay=n<=N && stream && capture;
        if (replay && warm) {
            auto& graph=graphs[n];
            if (!graph) graph.record(stream,[&]{forward(n);});
            graph.launch(stream);
        } else forward(n);
        check(cudaStreamSynchronize(stream));
        warm|=replay;
        std::array<int,7> ids;
        std::copy_n(host->output.ids,ids.size(),ids.begin());
        return ids;
    }
};

DFlashCuda::State* DFlashCuda::create(const Source& a,int ordinal,bool screen_head) {
    check(cudaSetDevice(ordinal));
    auto state=std::make_unique<State>();
    state->ordinal=ordinal;
    state->upload(a,screen_head);
    return state.release();
}
DFlashCuda::~DFlashCuda() {delete state_;}
void DFlashCuda::reset() {state_->end=-1;}
bool DFlashCuda::pipeline() const {return bool(state_->pipe);}
void DFlashCuda::prefetch(const float* taps,int rows,int pos,cudaStream_t stream) {
    state_->prefetch(taps,rows,pos,stream);
}
void DFlashCuda::accept(int kept) {
    if (auto& p=state_->pipe; p && kept<=p->rows) p->accepted=kept;
}
std::array<float,7> DFlashCuda::margins() const {
    std::array<float,7> gaps;
    std::copy_n(state_->host->output.margins,gaps.size(),gaps.begin());
    return gaps;
}
std::array<int,7> DFlashCuda::propose(const float* taps,int rows,int first,int anchor,cudaStream_t stream) {
    if (unsigned(rows)>2048 || first<0 || first>INT32_MAX-2056 || unsigned(anchor)>=V || (!taps && rows))
        throw std::invalid_argument("invalid DFlash GPU window");
    check(cudaSetDevice(state_->ordinal));
    state_->stream=stream;
    return state_->run(taps,rows,first,anchor);
}
}
