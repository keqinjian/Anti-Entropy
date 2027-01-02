#include "codec/stq_w18.cuh"
#include "codec/route_groups.cuh"
#include <cuda_fp16.h>
#include <cstdlib>
#include <stdexcept>

namespace ae::cuda::w18 {
namespace {
constexpr unsigned full=0xffffffffu;

// One 128-wide Sylvester transform. Only the final two butterfly stages
// exchange values between warps.
__device__ float rotate128(float x) {
    const int i=threadIdx.x;
    #pragma unroll
    for (int d=1;d<32;d*=2)
        x=__shfl_xor_sync(full,x,d)+((i&d)?-x:x);
    __shared__ float t[128];
    t[i]=x;
    __syncthreads();
    x=t[i^32]+((i&32)?-x:x);
    __syncthreads();
    t[i]=x;
    __syncthreads();
    return (t[i^64]+((i&64)?-x:x))*0.08838834764831845f;
}

template<bool finish>
__global__ void transform(const float* x,const unsigned short* scale,float* y,int width) {
    const int i=blockIdx.x*128+threadIdx.x;
    const float s=__half2float(__ushort_as_half(scale[i]));
    const int row=blockIdx.y*width;
    float a=x[(finish?splits:1)*row+i];
    if constexpr (finish) {
        #pragma unroll
        for (int p=1;p<splits;++p) a+=x[splits*row+p*width+i];
        y[row+i]=rotate128(a)*s;
    } else y[row+i]=rotate128(a*s);
}

// PAIR1 W18 at rate 64 advances by exactly one byte per weight pair.
// Constants below identify that codebook, not a learned per-layer table.
__device__ __forceinline__ __half2 pair_bits(unsigned code) {
    const unsigned h=(code&0x3ffffu)*0xe2c7fc0du;
    const unsigned a=h&0x8f408fa0u, b=__funnelshift_l(h,h,19)&0x8f118fc9u;
    const auto lo=__halves2half2(__ushort_as_half(a),__ushort_as_half(b));
    const auto hi=__halves2half2(__ushort_as_half(a>>16),__ushort_as_half(b>>16));
    return __hmul2(__hadd2(lo,hi),__float2half2_rn(4096.f));
}

__device__ __forceinline__ float2 decode(unsigned code) {
    return __half22float2(pair_bits(code));
}

// Each warp streams 16x16 tiles. The previous lane supplies the wraparound
// bits. Four lanes share an output column and accumulate eight inputs each.
template<int rows,int parts,bool indirect,bool packed=false,int depth=1>
__device__ __forceinline__ void dot(Matrix w,const float* x,float* partial,int part,
                                    const int* order=nullptr,int count=rows) {
    const int lane=threadIdx.x;
    const int tile=blockIdx.x*blockDim.y+threadIdx.y;
    const int r=(lane%4)*2, col=16*tile+lane/4;
    float low[rows]{},high[rows]{};
    // Independent trellis words hide hash and half conversion latency.
    // Keep the FP32 accumulation order along K unchanged.
    #pragma unroll depth
    for (int k=part*16;k<w.inputs;k+=16*parts) {
        const int base=(tile/2*w.inputs+k)*4+(tile%2)*32;
        const unsigned v=w.tiles[base+lane];
        const unsigned prev=__shfl_sync(full,v,(lane+31)%32);
        const float2 a=decode(__funnelshift_r(v,prev,24));
        const float2 b=decode(__funnelshift_r(v,prev,16));
        const float2 c=decode(__funnelshift_r(v,prev,8));
        const float2 d=decode(v);
        // Keep the decoded fragment in registers for the entire window.
        #pragma unroll
        for (int j=0;j<rows;++j) {
            if (j>=count) break;
            const float* f=x+(indirect?order[j]:j)*w.inputs+k;
            const float4 z=packed ? reinterpret_cast<const float4*>(f)[lane%4]
                                  : make_float4(f[r],f[r+1],f[r+8],f[r+9]);
            low[j]+=a.x*z.x+a.y*z.y+b.x*z.z+b.y*z.w;
            high[j]+=c.x*z.x+c.y*z.y+d.x*z.z+d.y*z.w;
        }
    }
    #pragma unroll
    for (int j=0;j<rows;++j) {
        #pragma unroll
        for (int i=2;i;i/=2) {
            low[j]+=__shfl_xor_sync(full,low[j],i);
            high[j]+=__shfl_xor_sync(full,high[j],i);
        }
        if (r==0 && j<count) {
            const int base=((indirect?order[j]:j)*parts+part)*w.outputs+col;
            partial[base]=low[j];
            partial[base+8]=high[j];
        }
    }
}

template<int rows>
__global__ void product(Matrix w,const float* x,float* partial) {
    dot<rows,splits,false>(w,x,partial,blockIdx.y);
}

constexpr int gate_parts=4;
constexpr int route_width=2*width+2*gate_parts*hidden;
static_assert(width<=2*gate_parts*hidden);

__device__ Matrix projection(const uint32_t* layer,int expert,int p) {
    constexpr int words=width*hidden/8;
    const int k=p==2?hidden:width, n=p==2?width:hidden;
    const auto* base=layer+expert*expert_words;
    const auto* scale=reinterpret_cast<const uint16_t*>(base+3*words)+p*(k+n);
    return {base+p*words,scale,scale+k,k,n};
}

__device__ float scaled(float x,uint16_t scale) {
    return x*__half2float(__ushort_as_half(scale));
}

// Each lane consumes [2r, 2r+1, 2r+8, 2r+9]. Permute during the
// transform store so every output tile can fetch that quartet in one LDG.
template<bool packed>
__device__ int input_index(int i) {
    return packed ? (i&~15) | ((i&6)<<1) | ((i&8)>>2) | (i&1) : i;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned as_bits(__half2 v) {
    const __half2_raw r=v;
    return unsigned(r.x) | (unsigned(r.y)<<16);
}

// W18 directly supplies the A registers of one MMA after swapping
// the two middle pairs. Both short trials and prefill use this layout.
__device__ __forceinline__ uint4 fragment(const unsigned* tile,int lane) {
    const unsigned v=tile[lane],prev=__shfl_sync(full,v,(lane+31)%32);
    return make_uint4(as_bits(pair_bits(__funnelshift_r(v,prev,24))),
                      as_bits(pair_bits(__funnelshift_r(v,prev,8))),
                      as_bits(pair_bits(__funnelshift_r(v,prev,16))),
                      as_bits(pair_bits(v)));
}

__device__ __forceinline__ void multiply(uint4 w,unsigned x,unsigned y,float4& sum) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(sum.x),"+f"(sum.y),"+f"(sum.z),"+f"(sum.w)
        : "r"(w.x),"r"(w.y),"r"(w.z),"r"(w.w),"r"(x),"r"(y));
}

// A short group has at most four rows. Use the other four MMA columns
// for their scaled residuals, so one MMA computes both dot products.
template<int parts>
__device__ void folded_group(Matrix m,const float* input,float* partial,int part,
                             const int* order,int count) {
    const int lane=threadIdx.x,tile=blockIdx.x*blockDim.y+threadIdx.y;
    const int token=lane/8,pair=lane%4;
    const auto* row=input+order[min(token,count-1)]*m.inputs;
    float4 sum{};
    #pragma unroll 4
    for (int k=part*16;k<m.inputs;k+=16*parts) {
        const auto z=reinterpret_cast<const uint2*>(row+k)[2*pair+(lane/4)%2];
        const auto w=fragment(m.tiles+(tile/2*m.inputs+k)*4+(tile%2)*32,lane);
        multiply(w,z.x,z.y,sum);
    }
    if (pair<count) {
        auto* dst=partial+(order[pair]*parts+part)*m.outputs+16*tile+lane/4;
        dst[0]=sum.x+sum.y/1024.f;
        dst[8]=sum.z+sum.w/1024.f;
    }
}
#endif

template<bool packed,bool fold>
__device__ void store_input(float* dst,int i,float v) {
    const int j=input_index<packed>(i);
#if __CUDA_ARCH__ >= 800
    if constexpr (fold) {
        // Adjacent lanes exchange high and residual halves. Each quartet
        // becomes [hi01,hi89,lo01,lo89] in the original FP32 footprint.
        const auto hi=__float2half_rn(v);
        const unsigned a=as_bits(__halves2half2(hi,__float2half_rn((v-__half2float(hi))*1024.f)));
        const unsigned b=__shfl_xor_sync(full,a,1);
        reinterpret_cast<unsigned*>(dst)[(j&~3)|((j&1)<<1)|((j&2)>>1)]=
            __byte_perm(a,b,(j&1)?0x3276:0x5410);
        return;
    }
#endif
    dst[j]=v;
}

// A short trial has at most 64 token/rank slots. Its owner is implicit;
// store the other three slots, expert and live count in one word. Zero
// marks a tile already covered by another owner.
__device__ void plan_window(const Routes* top,unsigned* plan) {
    int e,order[4];
    const int count=detail::window_order(top,e,order);
    if (!threadIdx.x) {
        unsigned key=count ? (count<<26) | e : 0;
        for (int i=1;i<count;++i) key|=unsigned(order[i])<<(8+6*(i-1));
        plan[blockIdx.y]=key;
    }
}

template<bool packed,bool fold=false>
__global__ void prepare(const uint32_t* layer,const float* x,const Routes* top,float* input,
                        unsigned* plan=nullptr) {
    const int j=blockIdx.y, row=j/top_k, p=blockIdx.z, i=blockIdx.x*128+threadIdx.x;
    const Matrix m=projection(layer,top[row].ids[j%top_k],p);
    store_input<packed,fold>(input+(p*gridDim.y+j)*width,i,rotate128(scaled(x[row*width+i],m.input_scale[i])));
    if (plan && !p && !blockIdx.x && threadIdx.x<32) plan_window(top,plan);
}

// Keep absolute token/rank slots when reusing one tile across matching
// routes. No gather/scatter or CPU synchronization is needed.
template<bool down,bool packed,int requested,bool fold=false>
__global__ void project_routes(const uint32_t* layer,const Routes* top,const float* input,float* partial,
                               const unsigned* plan) {
#if __CUDA_ARCH__ >= 800
    constexpr int depth=requested?requested:4;
#else
    constexpr int depth=requested?requested:2;
#endif
    constexpr int parts=down?1:gate_parts;
    int expert,order[4],n;
    if (plan) {
        const int owner=blockIdx.y/parts;
        const unsigned key=plan[owner];
        if (!key) return;
        n=key>>26;
        expert=key&255;
        order[0]=owner;
        #pragma unroll
        for (int i=1;i<4;++i) order[i]=(key>>(8+6*(i-1)))&63;
    } else {
        n=detail::window_order(top,expert,order);
        if (!n) return;
    }
    const int p=down?2:plan?blockIdx.z:blockIdx.z/parts;
    const auto m=projection(layer,expert,p);
    if constexpr (!down) {
        const int routes=plan?gridDim.y/parts:gridDim.y;
        input+=p*routes*width;
        partial+=p*routes*parts*hidden;
    }
    const int part=(plan?blockIdx.y:blockIdx.z)%parts;
#if __CUDA_ARCH__ >= 800
    if constexpr (fold) return folded_group<parts>(m,input,partial,part,order,n);
#endif
    if (n==1) dot<1,parts,true,packed,depth>(m,input,partial,part,order);
    else if constexpr (packed) {
        if (n==2) dot<2,parts,true,true,depth>(m,input,partial,part,order);
        else if (n==3) dot<3,parts,true,true,depth>(m,input,partial,part,order);
        else dot<4,parts,true,true,depth>(m,input,partial,part,order);
    } else dot<4,parts,true>(m,input,partial,part,order,n);
}

// Join both inverse transforms, SwiGLU and the down input transform.
// A barrier protects rotate128's shared storage between calls.
template<bool packed,bool fold=false>
__global__ void activate(const uint32_t* layer,const Routes* top,const float* partial,float* input) {
    const int j=blockIdx.y, i=blockIdx.x*128+threadIdx.x, e=top[j/top_k].ids[j%top_k];
    float v[2];
    #pragma unroll
    for (int p=0;p<2;++p) {
        const auto* a=partial+(p*gridDim.y+j)*gate_parts*hidden+i;
        float sum=a[0];
        #pragma unroll
        for (int t=1;t<gate_parts;++t) sum+=a[t*hidden];
        v[p]=scaled(rotate128(sum),projection(layer,e,p).output_scale[i]);
        __syncthreads();
    }
    const float h=(v[0]/(1.f+expf(-v[0])))*v[1];
    store_input<packed,fold>(input+j*hidden,i,rotate128(scaled(h,projection(layer,e,2).input_scale[i])));
}

__global__ void finish(const uint32_t* layer,const Routes* top,const float* partial,float* out) {
    const int j=blockIdx.y, i=blockIdx.x*128+threadIdx.x;
    const auto m=projection(layer,top[j/top_k].ids[j%top_k],2);
    out[j*width+i]=scaled(rotate128(partial[j*width+i]),m.output_scale[i]);
}

#include "codec/stq_prefill.cuh"
}

std::size_t routed_scratch_bytes(int rows) {
    const auto routes=top_k*rows;
    return sizeof(float)*route_width*routes+sizeof(int)*(routes+257);
}

template<bool packed,int depth,bool fold=false>
static void run(const uint32_t* layer,const float* x,const Routes* top,float* out,
                int rows,float* scratch,cudaStream_t s) {
    constexpr int warps=packed?4:1;
    const dim3 threads(32,warps);
    const int n=rows*top_k;
    auto* partial=scratch+n*2*width;
    // Reuse the prefill offsets area. Schedule all interleaved K slices
    // of an expert together so adjacent blocks stream neighbouring words.
    static const bool planned=[] {
        const auto* v=std::getenv("AE_W18_PLAN");
        return !v || *v!='0';
    }();
    auto* plan=planned && rows>=4 && rows<=8 ? reinterpret_cast<unsigned*>(scratch+n*route_width) : nullptr;
    const int stride=plan?gate_parts:1;
    prepare<packed,fold><<<dim3(width/128,n,2),128,0,s>>>(layer,x,top,scratch,plan);
    project_routes<false,packed,depth,fold><<<dim3(hidden/16/warps,n*stride,2*gate_parts/stride),threads,0,s>>>(layer,top,scratch,partial,plan);
    activate<packed,fold><<<dim3(hidden/128,n),128,0,s>>>(layer,top,partial,scratch);
    project_routes<true,packed,depth,fold><<<dim3(width/16/warps,n),threads,0,s>>>(layer,top,scratch,partial,plan);
    finish<<<dim3(width/128,n),128,0,s>>>(layer,top,partial,out);
}

void routed(const uint32_t* layer,const float* x,const Routes* top,float* out,
            int rows,float* scratch,cudaStream_t s) {
    static const bool grouped=[] {
        const auto* v=std::getenv("AE_W18_PREFILL");
        return !v || *v!='0';
    }();
    if (rows>=32 && grouped) return prefill(layer,x,top,out,rows,scratch,s);
    static const bool folded=[] {
        const auto* v=std::getenv("AE_W18_FOLD_TC");
        return v && *v=='1';
    }();
    if (folded && rows>=2 && rows<=8) return run<true,0,true>(layer,x,top,out,rows,scratch,s);
    static const auto window=[] {
        const auto* v=std::getenv("AE_W18_WINDOW");
        if (v && *v=='0') return run<false,1>;
        if (v && *v=='1') return run<true,1>;
        if (v && *v=='2') return run<true,2>;
        if (v && *v=='4') return run<true,4>;
        return run<true,0>;
    }();
    window(layer,x,top,out,rows,scratch,s);
}

void matvec(Matrix w,const float* x,float* y,float* scratch,cudaStream_t s) {
    project(w,x,y,1,scratch,s);
}

void project(Matrix w,const float* x,float* y,int rows,float* scratch,cudaStream_t s) {
    if (w.inputs<=0 || w.outputs<=0 || w.inputs%128 || w.outputs%128 || rows<1 || rows>8)
        throw std::invalid_argument("W18 expects 128-aligned projections and 1..8 rows");
    auto* partial=scratch+rows*w.inputs;
    transform<false><<<dim3(w.inputs/128,rows),128,0,s>>>(x,w.input_scale,scratch,w.inputs);
    switch (rows) {
    #define W18_ROWS(n) case n: product<n><<<dim3(w.outputs/16,splits),32,0,s>>>(w,scratch,partial); break
        W18_ROWS(1); W18_ROWS(2); W18_ROWS(3); W18_ROWS(4);
        W18_ROWS(5); W18_ROWS(6); W18_ROWS(7); W18_ROWS(8);
    #undef W18_ROWS
    }
    transform<true><<<dim3(w.outputs/128,rows),128,0,s>>>(partial,w.output_scale,y,w.outputs);
}
}
