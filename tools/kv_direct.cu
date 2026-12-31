// Single-query dense GQA replay, before gating. No model or QSA selection.
// nvcc -std=c++20 -O3 -arch=sm_89 -Isrc tools/kv_direct.cu -o kv_direct
// Inputs: FP32 [layers, K/V, tokens, 2, 256] and optional rotated Q [layers, heads, 256].
#include "backends/memory.hpp"
#include "backends/warp.cuh"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace {
using namespace ae::cuda;
constexpr int width=256, kv=2*width, tile=32, group=4;
constexpr int page=256, exact=28, split=29, coarse=12, midpoint=13, sweeps=10;
constexpr float gaps[]={2,4,6,-1}; // negative selects every row for the bitwise control
constexpr float offsets[]={3,4,5,-1}; // score >= mean of the current tile + offset
static_assert(sizeof(gaps)==sizeof(offsets));
constexpr int first_refine=13, refinements=sizeof(gaps)/sizeof(float), split_plan=first_refine+refinements;
constexpr int split_refine=split_plan+4, center_plan=split_refine+refinements;
constexpr int fused_refine=center_plan+1, plan_count=fused_refine+refinements;
constexpr unsigned mask=0xffffffffu;
struct alignas(8) Half4 { __half2 xy,zw; };

// After rotating a float left by one, bits 0..23 contain the sign and
// mantissa. Restore those unchanged and insert the original exponent.
__device__ __forceinline__ float join(unsigned body,unsigned exponent) {
    return __uint_as_float((body<<31)|((body>>1)&0x7fffff)|((exponent&255)<<23));
}

// Four 12-bit fields in a 48-bit stream, used for both halves of the
// sign/mantissa payload. The high 16 bits of the first stream hold E4 codes.
__device__ unsigned high12(unsigned x) { return ((x>>20)&0x800)|((x>>12)&0x7ff); }
__device__ uint2 pack12(unsigned a,unsigned b,unsigned c,unsigned d) {
    return {(a&4095)|((b&4095)<<12)|(c<<24),((c>>8)&15)|((d&4095)<<4)};
}
__device__ float assemble(unsigned h,unsigned l,unsigned e) {
    return __uint_as_float(((h&0x800)<<20)|((e&255)<<23)|((h&0x7ff)<<12)|(l&4095));
}

// Address all formats in groups of four adjacent channels. Integer formats
// store one FP32 scale per 32 channels, independently for K and V.
struct Cache {
    void* data;
    float* scales;
    unsigned* exceptions=nullptr;
    int vectors=0;

    __device__ unsigned short* codes() const {
        return reinterpret_cast<unsigned short*>(static_cast<unsigned*>(data)+3*vectors);
    }
    __device__ uint2* directory() const { return reinterpret_cast<uint2*>(codes()+vectors); }
    __device__ unsigned exponents(int i,unsigned code) const {
        const uint2 meta=directory()[i/page];
        if (code>=0xf000) return exceptions[meta.y+(code&0xfff)];
        return meta.x+(code&15)+((code&0xf0)<<4)+((code&0xf00)<<8)+((code&0xf000)<<12);
    }

    template<int bits,bool on_demand=false>
    __device__ __forceinline__ float4 read(int i,bool selected=true) const {
        if constexpr (bits==32) return static_cast<float4*>(data)[i];
        else if constexpr (bits==exact) {
            const auto* p=static_cast<unsigned*>(data)+i;
            const unsigned a=p[0],b=p[vectors],c=p[2*vectors];
            const unsigned w=(a>>24)|((b>>16)&0xff00)|((c>>8)&0xff0000);
            const unsigned e=exponents(i,codes()[i]);
            return {join(a,e),join(b,e>>8),join(c,e>>16),join(w,e>>24)};
        } else if constexpr (bits==split || bits==coarse || bits==midpoint) {
            const uint2 h=static_cast<uint2*>(data)[i];
            const unsigned e=exponents(i,h.y>>16);
            uint2 l{};
            // Assume the middle of the unknown mantissa bin. A selected row
            // overwrites all four fields before decoding the shared head.
            if constexpr (bits==midpoint) l=pack12(2048,2048,2048,2048);
            if constexpr (on_demand) {
                if (selected) l={static_cast<volatile unsigned*>(data)[2*vectors+i],static_cast<volatile unsigned short*>(codes())[i]};
            } else if constexpr (bits==split) l={static_cast<unsigned*>(data)[2*vectors+i],codes()[i]};
            return {assemble(h.x,l.x,e),assemble(h.x>>12,l.x>>12,e>>8),
                    assemble((h.x>>24)|(h.y<<8),(l.x>>24)|(l.y<<8),e>>16),
                    assemble(h.y>>4,l.y>>4,e>>24)};
        } else if constexpr (bits==16) {
            const auto v=static_cast<Half4*>(data)[i];
            const auto a=__half22float2(v.xy), b=__half22float2(v.zw);
            return {a.x,a.y,b.x,b.y};
        } else {
            const float s=scales[i/8];
            if constexpr (bits==8) {
                const auto c=static_cast<char4*>(data)[i];
                return {c.x*s,c.y*s,c.z*s,c.w*s};
            } else {
                const int c=static_cast<unsigned short*>(data)[i];
                return {((c&15)-8)*s,(((c>>4)&15)-8)*s,(((c>>8)&15)-8)*s,((c>>12)-8)*s};
            }
        }
    }
};

// A 1024-value page has 256 four-channel vectors. Each vector has three
// 32-bit payload words and four exponent nibbles. The invalid nibble 15
// in the last channel redirects the entire vector to a packed exponent
// word. Both sizing and writing are part of the timed encode graph.
template<bool write,bool planes=false>
__global__ void encode_exact(const uint4* src,Cache dst,unsigned* total) {
    __shared__ unsigned sum,escapes,offset;
    const int tid=threadIdx.x,i=blockIdx.x*page+tid;
    if (!tid) sum=escapes=0;
    const uint4 u=src[i];
    const unsigned x=(u.x<<1)|(u.x>>31),y=(u.y<<1)|(u.y>>31);
    const unsigned z=(u.z<<1)|(u.z>>31),w=(u.w<<1)|(u.w>>31);
    const unsigned a=x>>24,b=y>>24,c=z>>24,d=w>>24;
    unsigned subtotal=a+b+c+d;
    for (int j=16;j;j/=2) subtotal+=__shfl_down_sync(mask,subtotal,j);
    __syncthreads();
    if (tid%32==0) atomicAdd(&sum,subtotal);
    __syncthreads();
    // The low-magnitude tail typically spans more octaves than the high end.
    const unsigned base=min(241,max(0,int((sum+512)/1024)-9));
    const bool escape=a-base>=15 || b-base>=15 || c-base>=15 || d-base>=15;
    const unsigned slot=escape ? atomicAdd(&escapes,1u) : 0;
    __syncthreads();
    if (!tid) {
        offset=escapes ? atomicAdd(total,escapes) : 0;
        if constexpr (write) dst.directory()[blockIdx.x]={base*0x01010101u,offset};
    }
    if constexpr (write) {
        __syncthreads();
        const unsigned code=escape ? 0xf000|slot : (a-base)|((b-base)<<4)|((c-base)<<8)|((d-base)<<12);
        auto* p=static_cast<unsigned*>(dst.data)+i;
        if constexpr (planes) {
            const uint2 h=pack12(high12(u.x),high12(u.y),high12(u.z),high12(u.w));
            const uint2 l=pack12(u.x,u.y,u.z,u.w);
            static_cast<uint2*>(dst.data)[i]={h.x,h.y|(code<<16)};
            p[2*dst.vectors]=l.x;
            dst.codes()[i]=l.y;
        } else {
            p[0]=(x&0xffffff)|(w<<24);
            p[dst.vectors]=(y&0xffffff)|((w<<16)&0xff000000);
            p[2*dst.vectors]=(z&0xffffff)|((w<<8)&0xff000000);
            dst.codes()[i]=code;
        }
        if (escape) dst.exceptions[offset+slot]=a|(b<<8)|(c<<16)|(d<<24);
    }
}

template<int bits>
__global__ void verify_exact(const uint4* src,Cache packed,unsigned* mismatch) {
    const int i=blockIdx.x*page+threadIdx.x;
    const uint4 v=src[i];
    const float4 f=packed.read<bits>(i);
    if (v.x!=__float_as_uint(f.x) || v.y!=__float_as_uint(f.y) ||
        v.z!=__float_as_uint(f.z) || v.w!=__float_as_uint(f.w)) atomicExch(mismatch,1u);
}

template<int bits>
__global__ void encode(const float4* src,Cache dst) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float4 v=src[i];
    if constexpr (bits==16) {
        static_cast<Half4*>(dst.data)[i]={__floats2half2_rn(v.x,v.y),__floats2half2_rn(v.z,v.w)};
    } else {
        float a=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
        for (int j=4;j;j/=2) a=fmaxf(a,__shfl_xor_sync(mask,a,j));
        constexpr float limit=bits==8 ? 127.f : 7.f;
        if (i%8==0) dst.scales[i/8]=a/limit;
        const float r=a>0 ? limit/a : 0;
        const int x=__float2int_rn(v.x*r), y=__float2int_rn(v.y*r);
        const int z=__float2int_rn(v.z*r), w=__float2int_rn(v.w*r);
        if constexpr (bits==8) static_cast<char4*>(dst.data)[i]=make_char4(x,y,z,w);
        else static_cast<unsigned short*>(dst.data)[i]=(x+8)|((y+8)<<4)|((z+8)<<8)|((w+8)<<12);
    }
}

template<int bits>
__global__ void restore(Cache src,float4* dst) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    dst[i]=src.read<bits>(i);
}

__device__ float warp_max(float x) {
    for (int j=16;j;j/=2) x=fmaxf(x,__shfl_xor_sync(mask,x,j));
    return x;
}

enum class Pass { direct, screen, refine, fused };
struct Selection {
    const float4* raw;
    float* scores;
    unsigned* peaks;
    unsigned* masks;
    float gap;
    int recent=0;
};

// Each block reuses K and V over four adjacent query heads. Its only
// global outputs are an unnormalized numerator and two softmax statistics.
template<int bits,Pass pass=Pass::direct>
__global__ void attend(Cache cache,const float4* query,int tokens,float4* parts,float2* stats,Selection sel) {
    __shared__ float weights[group][tile];
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int base=blockIdx.y*group, start=blockIdx.x*tile;
    const int count=min(tokens-start,tile);
    const int key=start*(kv/4)+(blockIdx.y*2/gridDim.y)*(width/4);
    float4 q[group][2];
    #pragma unroll
    for (int h=0;h<group;++h) {
        const auto* row=query+(base+h)*(width/4)+lane;
        q[h][0]=row[0];
        q[h][1]=row[32];
    }
    unsigned selected=0;
    if constexpr (pass==Pass::refine) {
        // Keep every token in softmax. Only replace scores and values for
        // the union of the four heads' near-peak candidates with FP32.
        __shared__ unsigned picks[2];
        for (int h=warp;h<group;h+=2) {
            const int i=(base+h)*gridDim.x+blockIdx.x;
            const float score=sel.scores[i*tile+lane];
            weights[h][lane]=score;
            const unsigned u=sel.peaks[base+h];
            const float peak=__uint_as_float(u^(u>>31 ? 0x80000000u : ~0u));
            selected|=__ballot_sync(mask,lane<count && (sel.gap<0 || score>=peak-sel.gap));
        }
        if (!lane) picks[warp]=selected;
        __syncthreads();
        selected=picks[0]|picks[1];
        if (!threadIdx.x) sel.masks[blockIdx.y*gridDim.x+blockIdx.x]=selected;
    }
    auto original=[&](int i) {
        if constexpr (bits==coarse || bits==midpoint) return cache.read<split,true>(i);
        else return sel.raw[i];
    };
    auto score_key=[&](int t,bool restore_key) {
        float dots[group]={};
        #pragma unroll
        for (int j=0;j<2;++j) {
            const int i=key+t*(kv/4)+lane+32*j;
            const float4 k=restore_key ? original(i) : cache.read<bits>(i);
            #pragma unroll
            for (int h=0;h<group;++h) {
                const auto v=q[h][j];
                dots[h]=fmaf(v.x,k.x,dots[h]);
                dots[h]=fmaf(v.y,k.y,dots[h]);
                dots[h]=fmaf(v.z,k.z,dots[h]);
                dots[h]=fmaf(v.w,k.w,dots[h]);
            }
        }
        const float score=transpose_sum(dots,lane)*(1.f/16);
        if (lane<group) weights[lane][t]=score;
    };
    // A recent tile is known to need full precision before scoring. Skip
    // approximate K there and let the selected-row loop do the only dot.
    const bool direct_tile=pass==Pass::fused && (sel.gap<0 || start>=tokens-sel.recent);
    if (pass!=Pass::refine && !direct_tile) {
        #pragma unroll 2
        for (int t=warp;t<count;t+=2) score_key(t,false);
        __syncthreads();
    }
    if constexpr (pass==Pass::fused) {
        // Both warps keep the first-pass scores on chip. A local threshold
        // does not require per-head atomics or a second grid for rescoring.
        __shared__ unsigned picks[2];
        if (direct_tile) selected=mask>>(32-count);
        else {
            #pragma unroll
            for (int h=warp;h<group;h+=2) {
                const float score=lane<count ? weights[h][lane] : 0;
                float sum=score;
                #pragma unroll
                for (int d=16;d;d/=2) sum+=__shfl_xor_sync(mask,sum,d);
                selected|=__ballot_sync(mask,lane<count && (start+lane>=tokens-sel.recent || (score-sel.gap)*count>=sum));
            }
            if (!lane) picks[warp]=selected;
            __syncthreads();
            selected=picks[0]|picks[1];
        }
        if (!threadIdx.x) sel.masks[blockIdx.y*gridDim.x+blockIdx.x]=selected;
    }
    if constexpr (pass==Pass::refine || pass==Pass::fused) {
        for (unsigned todo=selected&(0x55555555u<<warp);todo;todo&=todo-1) score_key(__ffs(todo)-1,true);
        __syncthreads();
    }
    if constexpr (pass==Pass::screen) {
        for (int h=warp;h<group;h+=2) {
            const int i=(base+h)*gridDim.x+blockIdx.x;
            const float score=lane<count ? weights[h][lane] : -CUDART_INF_F;
            sel.scores[i*tile+lane]=score;
            // A sortable unsigned encoding lets atomicMax handle negative logits.
            const unsigned u=__float_as_uint(warp_max(score));
            if (!lane) atomicMax(sel.peaks+base+h,u^(u>>31 ? ~0u : 0x80000000u));
        }
    } else {
        #pragma unroll
        for (int h=warp;h<group;h+=2) {
            const float score=lane<count ? weights[h][lane] : -CUDART_INF_F;
            const float peak=warp_max(score);
            float mass=__expf(score-peak);
            weights[h][lane]=mass;
            for (int j=16;j;j/=2) mass+=__shfl_down_sync(mask,mass,j);
            if (!lane) stats[(base+h)*gridDim.x+blockIdx.x]={peak,mass};
        }
        __syncthreads();
        float4 sum[group]={};
        const int value=key+tokens*(kv/4)+threadIdx.x;
        #pragma unroll 4
        for (int t=0;t<count;++t) {
            const int i=value+t*(kv/4);
            const bool picked=(selected&(1u<<t))!=0;
            float4 v;
            if constexpr (pass==Pass::fused) v=cache.read<midpoint,true>(i,picked);
            else v=picked ? original(i) : cache.read<bits>(i);
            #pragma unroll
            for (int h=0;h<group;++h) {
                const float a=weights[h][t];
                sum[h].x=fmaf(a,v.x,sum[h].x);
                sum[h].y=fmaf(a,v.y,sum[h].y);
                sum[h].z=fmaf(a,v.z,sum[h].z);
                sum[h].w=fmaf(a,v.w,sum[h].w);
            }
        }
        #pragma unroll
        for (int h=0;h<group;++h)
            parts[((base+h)*gridDim.x+blockIdx.x)*(width/4)+threadIdx.x]=sum[h];
    }
}

__global__ void merge(const float* parts,const float2* stats,int tiles,float* result) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int h=blockIdx.y, d=32*blockIdx.x+lane;
    stats+=h*tiles;
    parts+=h*tiles*width+d;
    float peak=-CUDART_INF_F;
    for (int i=lane;i<tiles;i+=32) peak=fmaxf(peak,stats[i].x);
    peak=warp_max(peak);
    float sum=0,mass=0;
    #pragma unroll 4
    for (int i=warp;i<tiles;i+=4) {
        const float2 s=stats[i];
        const float factor=__expf(s.x-peak);
        sum=fmaf(parts[i*width],factor,sum);
        mass=fmaf(s.y,factor,mass);
    }
    __shared__ float numer[4][32],denom[4];
    numer[warp][lane]=sum;
    if (!lane) denom[warp]=mass;
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (int i=1;i<4;++i) {
            sum+=numer[i][lane];
            mass+=denom[i];
        }
        result[h*width+d]=sum/mass;
    }
}

struct Error {
    double sq=0,ref=0,maximum=0,worst_head=0;
    void head(const float* expected,const float* observed) {
        double e=0,r=0;
        for (int i=0;i<width;++i) {
            const double a=expected[i],d=observed[i]-a;
            if (!std::isfinite(d)) throw std::runtime_error("nonfinite attention output");
            e+=d*d;
            r+=a*a;
            maximum=std::max(maximum,std::abs(d));
        }
        worst_head=std::max(worst_head,std::sqrt(e/std::max(1e-30,r)));
        sq+=e;
        ref+=r;
    }
    double relative() const { return std::sqrt(sq/std::max(1e-30,ref)); }
};

// Independent, unblocked reference for the first and last query head per layer.
void reference(const float* keys,const float* values,const float* query,int tokens,float* out) {
    std::vector<double> scores(tokens);
    for (int t=0;t<tokens;++t) {
        for (int d=0;d<width;++d) scores[t]+=double(query[d])*keys[t*kv+d];
        scores[t]/=16;
    }
    const double peak=*std::max_element(scores.begin(),scores.end());
    double mass=0,sum[width]={};
    for (int t=0;t<tokens;++t) {
        const double a=std::exp(scores[t]-peak);
        mass+=a;
        for (int d=0;d<width;++d) sum[d]+=a*values[t*kv+d];
    }
    for (int d=0;d<width;++d) out[d]=float(sum[d]/mass);
}

struct Plan {
    Graph graph;
    std::vector<float> times;
    float median() const { return (times[(sweeps-1)/2]+times[sweeps/2])/2; }
};

// Each graph traverses all layers in order. Rotate the start of each sweep.
void measure(Plan (&plans)[plan_count],int layers,Stream& stream) {
    cudaEvent_t events[plan_count+1];
    for (auto& event:events) check(cudaEventCreate(&event));
    for (int round=-2;round<sweeps;++round) {
        const int start=round<0 ? 0 : round;
        check(cudaEventRecord(events[0],stream));
        for (int i=0;i<plan_count;++i) {
            plans[(i+start)%plan_count].graph.launch(stream);
            check(cudaEventRecord(events[i+1],stream));
        }
        stream.wait();
        if (round<0) continue;
        for (int i=0;i<plan_count;++i) {
            float ms;
            check(cudaEventElapsedTime(&ms,events[i],events[i+1]));
            plans[(i+start)%plan_count].times.push_back(ms*1000/layers);
        }
    }
    for (auto event:events) check(cudaEventDestroy(event));
    for (auto& plan:plans) std::sort(plan.times.begin(),plan.times.end());
}

struct Replay {
    int layers,heads,tokens,tiles=(tokens+tile-1)/tile;
    size_t elements=size_t(tokens)*2*kv, outputs=size_t(layers)*heads*width;
    Buffer raw{layers*elements*4},query{outputs*4},scratch{elements*4};
    Buffer parts{size_t(heads)*tiles*width*4},stats{heads*tiles*sizeof(float2)},result{plan_count*outputs*4};
    Buffer counter{sizeof(unsigned)};
    size_t score_bytes=size_t(heads)*tiles*tile*4,peak_bytes=size_t(layers)*heads*4;
    size_t mask_words=size_t(layers)*(heads/group)*tiles;
    Buffer scores{score_bytes},peaks{peak_bytes},masks{3*refinements*mask_words*4};
    Stream stream;
    Plan plans[plan_count];

    size_t directory_bytes() const { return elements/4/page*sizeof(uint2); }
    size_t page_bytes() const { return elements/4*14+directory_bytes(); }

    void size_exceptions() {
        check(cudaMemsetAsync(counter.data(),0,sizeof(unsigned),stream));
        for (int l=0;l<layers;++l)
            encode_exact<false><<<tokens,page,0,stream>>>(raw.data<uint4>()+l*elements/4,Cache{},counter.data<unsigned>());
    }

    unsigned count_exceptions() {
        size_exceptions();
        stream.wait();
        unsigned count;
        check(cudaMemcpy(&count,counter.data(),sizeof(count),cudaMemcpyDeviceToHost));
        return count;
    }

    template<int bits>
    void verify(const Buffer& storage) {
        check(cudaMemsetAsync(counter.data(),0,sizeof(unsigned),stream));
        for (int l=0;l<layers;++l) {
            verify_exact<bits><<<tokens,page,0,stream>>>(raw.data<uint4>()+l*elements/4,
                                                   exact_cache(storage,l),counter.data<unsigned>());
        }
        stream.wait();
        unsigned bad;
        check(cudaMemcpy(&bad,counter.data(),sizeof(bad),cudaMemcpyDeviceToHost));
        if (bad) throw std::runtime_error("FP32 KV bits changed during exact decode");
    }

    Cache exact_cache(const Buffer& storage,int layer) const {
        return {storage.data()+layer*page_bytes(),nullptr,
                reinterpret_cast<unsigned*>(storage.data()+layers*page_bytes()),int(elements/4)};
    }

    template<int bits,Pass pass=Pass::direct>
    void attention(int layer,int plan,Cache c,Selection sel={}) {
        auto* q=query.data<float4>()+layer*heads*(width/4);
        auto* out=result.data<float>()+plan*outputs+layer*heads*width;
        const dim3 grid(tiles,heads/group);
        if constexpr (pass==Pass::refine)
            attend<bits,Pass::screen><<<grid,64,0,stream>>>(c,q,tokens,nullptr,nullptr,sel);
        attend<bits,pass><<<grid,64,0,stream>>>(c,q,tokens,parts.data<float4>(),stats.data<float2>(),sel);
        merge<<<dim3(width/32,heads),128,0,stream>>>(parts.data<float>(),stats.data<float2>(),tiles,out);
    }

    template<int bits>
    void refine(const Buffer& storage,int recent=0,bool depth=false) {
        constexpr bool fused=bits==midpoint;
        if constexpr (bits!=8) {
            constexpr int body=fused ? center_plan : split_plan+3;
            plans[body].graph.record(stream,[&] {
                for (int l=0;l<layers;++l) attention<bits>(l,body,exact_cache(storage,l));
                check(cudaGetLastError());
            });
        }
        for (int j=0;j<refinements;++j) {
            const int plan=(fused ? fused_refine : bits==coarse ? split_refine : first_refine)+j;
            const int slot=(fused ? 2 : bits==coarse ? 1 : 0)*refinements+j;
            plans[plan].graph.record(stream,[&] {
                if constexpr (!fused) check(cudaMemsetAsync(peaks.data(),0,peak_bytes,stream));
                for (int l=0;l<layers;++l) {
                    Selection sel{nullptr,fused ? nullptr : scores.data<float>(),fused ? nullptr : peaks.data<unsigned>()+l*heads,
                                  masks.data<unsigned>()+slot*mask_words+l*(heads/group)*tiles,fused ? offsets[j] : gaps[j]};
                    if constexpr (fused) {
                        // A score gap corresponds to an exponential mass ratio.
                        // Weight squared error by the remaining routing depth.
                        sel.recent=recent;
                        if (depth && sel.gap>0)
                            sel.gap-=0.5f*std::log(2.f*(layers-l)/(layers+1));
                        attention<midpoint,Pass::fused>(l,plan,exact_cache(storage,l),sel);
                    }
                    else if constexpr (bits==coarse)
                        attention<coarse,Pass::refine>(l,plan,exact_cache(storage,l),sel);
                    else {
                        auto* data=storage.data()+l*(elements+elements/8);
                        sel.raw=raw.data<float4>()+l*elements/4;
                        attention<8,Pass::refine>(l,plan,{data,reinterpret_cast<float*>(data+elements)},sel);
                    }
                }
                check(cudaGetLastError());
            });
        }
    }

    template<int bits>
    size_t record(int index,Buffer& storage,size_t side=0) {
        constexpr bool lossless=bits==exact || bits==split;
        const size_t bytes=lossless ? page_bytes() : elements*bits/8+(bits<=8 ? elements/32*4 : 0);
        // Separate full-history encoding, restore+attention and direct graphs.
        for (int mode=0;mode<(bits==32 ? 1 : 3);++mode) {
            const int plan=index+mode;
            plans[plan].graph.record(stream,[&] {
                if constexpr (lossless) {
                    if (mode==0) {
                        size_exceptions();
                        check(cudaMemsetAsync(counter.data(),0,sizeof(unsigned),stream));
                    }
                }
                for (int layer=0;layer<layers;++layer) {
                    auto* data=storage.data()+layer*bytes;
                    const Cache c=lossless ? exact_cache(storage,layer) :
                        Cache{data,bits<=8 ? reinterpret_cast<float*>(data+elements*bits/8) : nullptr};
                    if constexpr (bits==32) attention<32>(layer,plan,c);
                    else if (mode==0) {
                        if constexpr (lossless)
                            encode_exact<true,bits==split><<<tokens,page,0,stream>>>(raw.data<uint4>()+layer*elements/4,c,counter.data<unsigned>());
                        else encode<bits><<<tokens,256,0,stream>>>(raw.data<float4>()+layer*elements/4,c);
                    } else if (mode==1) {
                        restore<bits><<<tokens,256,0,stream>>>(c,scratch.data<float4>());
                        attention<32>(layer,plan,{scratch.data(),nullptr});
                    } else attention<bits>(layer,plan,c);
                }
                check(cudaGetLastError());
            });
        }
        return bytes*layers+side;
    }

    std::vector<float> download(int plan) const {
        std::vector<float> v(outputs);
        check(cudaMemcpy(v.data(),result.data<float>()+plan*outputs,outputs*4,cudaMemcpyDeviceToHost));
        return v;
    }
};

template<int bits>
void report_refinement(const Replay& r,const std::vector<float>& baseline,size_t side,int recent=0) {
    constexpr bool planes=bits!=8, fused=bits==midpoint;
    // Count issued reads per four-head group and distinct KV rows after
    // union across groups. Neither is a hardware DRAM transaction count.
    std::vector<unsigned> masks(r.mask_words);
    const size_t rows=size_t(r.layers)*2*r.tokens, fanout=r.heads/(2*group);
    const size_t raw_bytes=r.layers*r.elements*4, int8_bytes=r.layers*r.elements*9/8;
    const size_t body=raw_bytes/2+r.layers*r.directory_bytes()+side, tail=raw_bytes*3/8;
    if (planes) {
        const int body_plan=fused ? center_plan : split_plan+3;
        const auto out=r.download(body_plan);
        Error e;
        for (size_t i=0;i<r.outputs;i+=width) e.head(baseline.data()+i,out.data()+i);
        if (fused) std::cout<<"fused_tile_mean_midpoint=1 tile_tokens="<<tile<<" ";
        std::cout<<"refine_split_body_with_meta_bytes="<<body<<" tail_bytes="<<tail
                 <<" body_only_us_layer="<<r.plans[body_plan].median()<<" body_only_rel_l2="<<e.relative()
                 <<" split_all_kv_bits_verified=1";
    } else std::cout<<"refine_fp32_bytes="<<raw_bytes<<" refine_int8_with_scales_bytes="<<int8_bytes;
    std::cout<<" score_scratch_bytes="<<(fused ? 0 : r.score_bytes)<<" peak_scratch_bytes="<<(fused ? 0 : r.peak_bytes)
             <<" mask_bytes_per_plan="<<r.mask_words*4<<" score_read_write_bytes="<<(fused ? 0 : 2*r.layers*r.score_bytes)
             <<" gap_negative=all\n";
    std::cout<<(fused ? "offset" : "gap")<<",resident_bytes,direct_us_layer,fp32_over_direct,int8_over_direct,"
               "group_fp32_fraction,unique_fp32_fraction,"
             <<(planes ? "group_payload_excl_meta_over_fp32," : "group_kv_bytes_over_fp32,")
             <<"unique_kv_bytes_over_fp32,rel_l2,max_abs,worst_head_rel_l2,bitwise_equal";
    if (planes) std::cout<<",group_tail_read_bytes,unique_tail_read_bytes,unique_kv_read_bytes";
    std::cout<<'\n';
    for (int j=0;j<refinements;++j) {
        const int plan=(fused ? fused_refine : planes ? split_refine : first_refine)+j;
        const int slot=(fused ? 2 : planes ? 1 : 0)*refinements+j;
        const float threshold=fused ? offsets[j] : gaps[j];
        check(cudaMemcpy(masks.data(),r.masks.data<unsigned>()+slot*r.mask_words,r.mask_words*4,cudaMemcpyDeviceToHost));
        size_t total=0,any=0,all=0;
        for (int h=0;h<r.layers*2;++h) for (int t=0;t<r.tiles;++t) {
            unsigned united=0,common=~0u;
            for (size_t g=0;g<fanout;++g) {
                const unsigned m=masks[(h*fanout+g)*r.tiles+t];
                total+=std::popcount(m);
                united|=m;
                common&=m;
            }
            any+=std::popcount(united);
            all+=std::popcount(common);
        }
        const auto output=r.download(plan);
        const bool same=!std::memcmp(baseline.data(),output.data(),r.outputs*4);
        if (threshold<0 && (!same || total!=rows*fanout))
            throw std::runtime_error("all-candidate replay differs from FP32");
        Error error;
        for (size_t i=0;i<r.outputs;i+=width) error.head(baseline.data()+i,output.data()+i);
        const float us=r.plans[plan].median();
        const double fraction=double(total)/(rows*fanout),distinct=double(any)/rows;
        // Recompute candidate K from both planes; each V reads its head
        // once. Count repeated K heads in the group payload and count
        // directory and exception bytes once in the distinct footprint.
        const size_t tail_per_pair=2*width*12/8;
        // A directly restored tile skips the first 16-bit K read.
        const auto skipped=threshold<0 ? r.tokens :
            std::max(0,r.tokens-((r.tokens-recent+tile-1)/tile)*tile);
        const double direct=fused ? double(skipped)/r.tokens : 0;
        const double issued=planes ? 0.5+fraction*0.625-direct*0.25 : fraction+(1-fraction/2)*9/32;
        const double unique=planes ? double(body+any*tail_per_pair)/raw_bytes : distinct+(1-double(all)/(2*rows))*9/32;
        std::cout<<threshold<<','<<(planes ? body+tail : raw_bytes+int8_bytes)<<','<<us<<','<<r.plans[0].median()/us
                 <<','<<r.plans[6].median()/us<<','<<fraction<<','<<distinct
                 <<','<<issued<<','<<unique<<','<<error.relative()<<','<<error.maximum<<','<<error.worst_head<<','<<same;
        if (planes) std::cout<<','<<total*tail_per_pair<<','<<any*tail_per_pair<<','<<body+any*tail_per_pair;
        std::cout<<'\n';
    }
}

void run(int layers,int heads,int source,int tokens,const char* file,const char* qfile,int recent,bool depth) {
    Replay r{layers,heads,tokens};
    std::vector<float> q(r.outputs),cpu(r.outputs),host(r.elements);
    if (qfile) {
        if (std::filesystem::file_size(qfile)!=q.size()*4 ||
            !std::ifstream(qfile,std::ios::binary).read(reinterpret_cast<char*>(q.data()),q.size()*4))
            throw std::runtime_error("expected rotated FP32 Q [layers,heads,256]");
    } else {
        std::mt19937 random(42);
        std::normal_distribution<float> normal;
        for (auto& x:q) x=normal(random);
    }
    check(cudaMemcpy(r.query.data(),q.data(),q.size()*4,cudaMemcpyHostToDevice));
    std::ifstream in(file,std::ios::binary);
    const int used=std::min(source,tokens);
    for (int l=0;l<layers;++l) {
        for (int z=0;z<2;++z) {
            float* data=host.data()+z*tokens*kv;
            in.seekg(((2ll*l+z)*source+source-used)*kv*4);
            if (!in.read(reinterpret_cast<char*>(data),used*kv*4)) throw std::runtime_error("short KV input");
            for (int p=used;p<tokens;p+=used) std::copy_n(data,std::min(used,tokens-p)*kv,data+p*kv);
        }
        check(cudaMemcpy(r.raw.data<float>()+l*r.elements,host.data(),r.elements*4,cudaMemcpyHostToDevice));
        for (int h:{0,heads-1}) {
            const int offset=(l*heads+h)*width;
            const auto* keys=host.data()+(h ? width : 0);
            reference(keys,keys+tokens*kv,q.data()+offset,tokens,cpu.data()+offset);
        }
    }
    const size_t n=layers*r.elements;
    const size_t side=r.count_exceptions()*sizeof(unsigned);
    Buffer fp16(n*2),q8(n+n/8),q4(n/2+n/8),e4(layers*r.page_bytes()+side),planes(layers*r.page_bytes()+side);
    const size_t bytes[]={r.record<32>(0,r.raw),r.record<16>(1,fp16),r.record<8>(4,q8),
                          r.record<4>(7,q4),r.record<exact>(10,e4,side),r.record<split>(split_plan,planes,side)};
    r.refine<8>(q8);
    r.refine<coarse>(planes);
    std::cout<<"exact_recent="<<recent<<" depth_weighted="<<depth<<'\n';
    r.refine<midpoint>(planes,recent,depth);
    measure(r.plans,layers,r.stream);
    r.verify<exact>(e4);
    r.verify<split>(planes);
    const auto baseline=r.download(0);
    for (int plan:{11,12,split_plan+1,split_plan+2}) {
        const auto output=r.download(plan);
        if (std::memcmp(baseline.data(),output.data(),r.outputs*4))
            throw std::runtime_error("FP32 attention bits changed in exact path");
    }
    Error spot;
    for (int l=0;l<layers;++l) for (int h:{0,heads-1}) {
        const int offset=(l*heads+h)*width;
        spot.head(cpu.data()+offset,baseline.data()+offset);
    }
    std::cout<<"dense_pre_gate=1 layers="<<layers<<" heads="<<heads<<" source="<<source<<" history="<<tokens
             <<" mode="<<(tokens>source ? "synthetic_repeat" : tokens==source ? "full" : "suffix")
             <<" query="<<(qfile ? "supplied" : "proxy_gaussian_seed42")
             <<" cpu_fp64_spot_rel_l2="<<spot.relative()<<" cpu_fp64_spot_max_abs="<<spot.maximum
             <<" partial_bytes="<<size_t(heads)*r.tiles*(width+2)*4<<" staged_extra_bytes="<<r.elements*4
             <<" sweeps="<<sweeps<<'\n';
    std::cout<<"e4_directory_bytes="<<layers*r.directory_bytes()<<" e4_exception_bytes="<<side
             <<" e4_encode_includes_sizing=1 e4_checked_kv_floats="<<n
             <<" e4_checked_output_floats="<<r.outputs<<" e4_bitwise_equal=1\n";
    std::cout<<"format,kv_bytes,encode_us_layer,restore_attend_us_layer,direct_us_layer,"
               "fp32_over_direct,staged_over_direct,rel_l2,max_abs,worst_head_rel_l2,staged_diff_floats\n";
    const float base=r.plans[0].median();
    std::cout<<"fp32,"<<bytes[0]<<",,,"<<base<<",1,,0,0,0,0\n";
    const char* labels[]={"fp16","int8_g32","int4_g32","fp32_e4_exact","fp32_e4_split"};
    for (int i=0;i<5;++i) {
        const int k=i==4 ? split_plan : 1+3*i;
        const auto staged=r.download(k+1), direct=r.download(k+2);
        Error error;
        size_t changed=0;
        for (size_t j=0;j<r.outputs;j+=width) error.head(baseline.data()+j,direct.data()+j);
        for (size_t j=0;j<r.outputs;++j) changed+=std::memcmp(&staged[j],&direct[j],sizeof(float))!=0;
        const float expand=r.plans[k+1].median(), fused=r.plans[k+2].median();
        std::cout<<labels[i]<<','<<bytes[i+1]<<','<<r.plans[k].median()<<','<<expand<<','<<fused
                 <<','<<base/fused<<','<<expand/fused<<','<<error.relative()<<','<<error.maximum
                 <<','<<error.worst_head<<','<<changed<<'\n';
    }
    report_refinement<8>(r,baseline,side);
    report_refinement<coarse>(r,baseline,side);
    report_refinement<midpoint>(r,baseline,side,recent);
}
} // namespace

int main(int argc,char** argv) try {
    if (argc<4 || argc>9)
        throw std::invalid_argument("kv_direct KV.f32 layers gpu [heads=16] [history=0] [Q.f32] [recent=0] [depth=0]");
    const int layers=std::stoi(argv[2]),gpu=std::stoi(argv[3]);
    const int heads=argc>4 ? std::stoi(argv[4]) : 16, history=argc>5 ? std::stoi(argv[5]) : 0;
    const auto bytes=std::filesystem::file_size(argv[1]);
    if (layers<1 || (heads!=16 && heads!=24) || !bytes || bytes%(layers*2ull*kv*4))
        throw std::invalid_argument("expected FP32 KV [layers,2,tokens,512], 16 or 24 query heads");
    const int source=int(bytes/(layers*2ull*kv*4)), tokens=history ? history : source;
    if (tokens<1 || tokens>262144) throw std::invalid_argument("history must be 1..262144, or 0 for full");
    const auto root=std::filesystem::absolute(argv[0]).parent_path().parent_path().parent_path();
    if (std::filesystem::exists(".local/PAUSE-CUDA") || std::filesystem::exists(root/".local/PAUSE-CUDA"))
        throw std::runtime_error("CUDA trials paused");
#ifdef _WIN32
    DWORD_PTR process,system;
    if (!GetProcessAffinityMask(GetCurrentProcess(),&process,&system) || std::popcount(process)<2)
        throw std::runtime_error("CUDA requires at least two logical CPUs");
#endif
    check(cudaSetDevice(gpu));
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props,gpu));
    std::cout<<"gpu="<<gpu<<" name="<<props.name<<" sm="<<props.major<<props.minor<<'\n';
    const int recent=argc>7 ? std::stoi(argv[7]) : 0;
    if (recent<0 || recent>tokens) throw std::invalid_argument("recent must fit history");
    run(layers,heads,source,tokens,argv[1],argc>6 ? argv[6] : nullptr,recent,argc>8 && std::stoi(argv[8]));
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
