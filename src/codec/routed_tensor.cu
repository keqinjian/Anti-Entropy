#include "codec/q6x4.detail.cuh"
#include "codec/signed_digits.cuh"
#include "codec/gated.cuh"
#include "codec/dense.cuh"
#include "backends/memory.hpp"

namespace ae::cuda {
namespace {
using namespace detail;
using detail::q6x4::Tile;

// One activation scale per 256 inputs. Gate and up share a token's
// packed row across all selected experts. A separate scale plane keeps
// every asynchronous half-row read on a 128-byte boundary.
template<int limbs>
struct Codes { int4 x[limbs][16]; };

template<int K,int limbs>
__global__ void compress(const float* x,Codes<limbs>* q,float* scales,const int* order) {
    // Read the end of a 64 MiB hidden panel while those routes are still hot.
    // The first Down slice then starts on the most recently written codes.
    constexpr unsigned bytes_per_block=4*256*sizeof(float);
    const bool reverse=K==512 && (limbs==2 || limbs==3) && gridDim.x*bytes_per_block>=(64u<<20);
    const int lane=threadIdx.x, id=4*(reverse?gridDim.x-1-blockIdx.x:blockIdx.x)+threadIdx.y;
    // Gate/up share a token across experts. Down consumes each routed row
    // once per output tile, so gather it once here in expert order.
    const int source=K==512 ? 2*order[id/2]+id%2 : id;
    const auto* row=reinterpret_cast<const float4*>(x)+source*64;
    float4 f[2]={row[lane],row[32+lane]};
    float maximum=0;
    #pragma unroll
    for (int i=0;i<2;i++) {
        auto a=f[i];
        maximum=fmaxf(maximum,fmaxf(fmaxf(fabsf(a.x),fabsf(a.y)),fmaxf(fabsf(a.z),fabsf(a.w))));
    }
    #pragma unroll
    for (int i=16;i;i>>=1) maximum=fmaxf(maximum,__shfl_xor_sync(~0u,maximum,i));
    float scale=maximum/127.f;
    if (!lane) scales[id]=scale;
    #pragma unroll
    for (int b=0;b<limbs;b++) {
        const float inv=scale==0 ? 0 : 1.f/scale;
        #pragma unroll
        for (int j=0;j<2;j++) {
            reinterpret_cast<char4*>(q[id].x[b])[32*j+lane]=take_digit(f[j],scale,inv);
        }
        scale*=inverse_radix;
    }
}

template<bool eight>
__device__ __forceinline__ int4 fragments(const int4* p) {
    int4 r{};
#if __CUDA_ARCH__ >= 800
    const unsigned ptr=unsigned(__cvta_generic_to_shared(p));
    if constexpr (eight)
        asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
            : "=r"(r.x),"=r"(r.z) : "r"(ptr) : "memory");
    else
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "r"(ptr) : "memory");
#endif
    return r;
}

// Activation digits share each 16-column Q6 group. One signed
// MMA produces an unscaled dot for each output. Apply its local scale
// in INT32 before moving on to the next group. Even 256 * 128 * 32 * 128
// fits in INT32, so the final sums match the two-byte decomposition.
struct Group16 {
    unsigned bits;
    int even,odd;
};

template<bool eight>
struct Dot16 {
    int sum[4]={};

    __device__ __forceinline__ void add(int4 a,Group16 u,Group16 v) {
        auto accumulate=[&](int x,int y,Group16 w) {
            int4 p{};
#if __CUDA_ARCH__ >= 800
            if constexpr (eight)
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1},{%2},{%3},{%4,%4};"
                    : "=r"(p.x),"=r"(p.y) : "r"(x),"r"(w.bits),"r"(0));
            else
                asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
                    : "=r"(p.x),"=r"(p.y),"=r"(p.z),"=r"(p.w)
                    : "r"(x),"r"(y),"r"(w.bits),"r"(0));
#endif
            sum[0]+=p.x*w.even;
            sum[1]+=p.y*w.odd;
            sum[2]+=p.z*w.even;
            sum[3]+=p.w*w.odd;
        };
        accumulate(a.x,a.y,u);
        accumulate(a.z,a.w,v);
    }

    __device__ __forceinline__ float value(int j) const { return float(sum[j]); }
};

#if __CUDA_ARCH__ >= 800
// One 128-column stage per half of the existing activation tile. Each
// warp stages two Q6 quartets. Gate and up reuse all eight scale groups
// per source row. Down keeps two slots for consecutive 256-column blocks.
struct HalfTile {
    uint4 bits[8][2][3][8];
    char4 scales[8][2][8];
};
template<int N,int groups>
struct Factors {
    float x[N*groups];
    ushort4 w[8][2*groups];
};

// Give reusable activations priority over a pass through expert weights.
template<int limbs>
__device__ __forceinline__ void stream_weight(void* to,const void* from) {
    if constexpr (limbs==2 || limbs==3) {
        const unsigned addr=unsigned(__cvta_generic_to_shared(to));
        unsigned long long policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2;"
                     :: "r"(addr),"l"(from),"l"(policy) : "memory");
    } else q6x4::copy16(to,from);
}

template<class T>
__device__ __forceinline__ void copy_scale(T* dst,const T* src) {
    constexpr int bytes=sizeof(T);
    const unsigned ptr=unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0],[%1],%2;" ::
                 "r"(ptr),"l"(src),"n"(bytes) : "memory");
}

template<int K,int active,int N,int limbs,int groups>
__device__ __forceinline__ void joint_product(
    const Tile* weights,int bank,const Codes<limbs>* x,const float* scales,const int* ids,int n,
    int4 (&codes)[limbs][N][16],float (&sum)[N/16][4],HalfTile* halves,Factors<N,groups>* factors) {
    constexpr bool eight=active==8;
    constexpr int height=eight?8:16, tiles=active/height;
    static_assert(active<=N && active%height==0 && N%32==0);
    constexpr int pitch=K/256;
    const int lane=threadIdx.x, warp=threadIdx.y, group=lane/4, q=lane%4;
    const int row=4*warp+lane/8, col=lane%8, part=lane/16, side=(lane/8)%2;
    // A quartet starts at a multiple of pitch. All 2 or 8 blocks stay in one Tile.
    const int base=bank+part*pitch;
    const auto& tile=weights[base/8];
    // Reuse each source-row offset across all column blocks and both halves.
    int offset[(active+31)/32];
    #pragma unroll
    for (int i=0;i<active;i+=32)
        offset[i/32]=(K==2048 ? ids[min(row+i,n-1)]/8 : min(row+i,n-1))*pitch;
    if constexpr (groups==8) {
        // Two aligned copies replace eight gathers. Alternate the two halves
        // every four routes so eight readers see distinct shared banks.
        if (col<2) {
            #pragma unroll
            for (int i=0;i<active;i+=32) if (row+i<active)
                q6x4::copy16(&factors->x[(row+i)*8+((4*col)^(row&4))],scales+offset[i/32]+4*col);
        }
        if (lane%16<4)
            q6x4::copy16(&factors->w[warp][part*8+2*col],&tile.factors[2*col]);
    }
    auto queue=[&](int sb,int h) {
        // Eight lanes cover a half-row. At 64 routes each lane stages
        // two rows, with the same bank permutation and adjacent digits.
        #pragma unroll
        for (int i=0;i<active;i+=32) {
            const int r=row+i;
            if (active<32 && r>=active) continue;
            const int index=offset[i/32]+sb;
            const auto& input=x[index];
            #pragma unroll
            for (int d=0;d<limbs;d++)
                q6x4::copy16(&codes[d][r][8*h+(col^(r%8))],&input.x[d][8*h+col]);
            if (groups==1 && !h && !col) copy_scale(&factors[sb%2].x[r],scales+index);
        }

        auto& dst=halves[h];
        const int g=base%8+sb;
        stream_weight<limbs>(&dst.bits[warp][part][side][col],&tile.bits[g][2*h+side][2*col]);
        if (!side) stream_weight<limbs>(&dst.bits[warp][part][2][col],&tile.bits[g][4+h][2*col]);
        if (lane%16<2) stream_weight<limbs>(&dst.scales[warp][part][4*col],&tile.scales[g][8*h+4*col]);
        if (groups==1 && !h && !col && !side) copy_scale(&factors[sb%2].w[warp][part],&tile.factors[g]);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    queue(0,0);
    #pragma unroll (K==512 && limbs==2 ? 2 : 1)
    for (int sb=0;sb<pitch;++sb) {
        Dot16<eight> dots[limbs][tiles];
        #pragma unroll
        for (int h=0;h<2;++h) {
            // Retire readers of the other half before queuing its next write.
            q6x4::wait_tile();
            if (!h) queue(sb,1);
            else if (sb+1<pitch) queue(sb+1,0);
            const auto& src=halves[h];
            unsigned packed[2][3];
            #pragma unroll
            for (int k=0;k<2;++k) {
                #pragma unroll
                for (int u=0;u<3;++u)
                    packed[k][u]=transpose4(src.bits[warp][group/4][u][4*k+q],group%4);
            }
            #pragma unroll
            for (int j=0;j<8;j+=2) {
                auto decode=[&](int k) {
                    const unsigned raw=q6x4::codes(packed[k][j/2%2],packed[k][2],j/2);
                    const auto s=reinterpret_cast<const char2*>(&src.scales[warp][q/2][j+k])[q%2];
                    return Group16{(raw+0x60606060u)^0x80808080u,s.x,s.y};
                };
                const auto u=decode(0),v=decode(1);
                #pragma unroll
                for (int d=0;d<limbs;++d) {
                    #pragma unroll
                    for (int i=0;i<tiles;++i) {
                        // x2 reads the first eight rows of both K groups.
                        const int a=lane%height+height*i;
                        const int p=(8*h+j+(lane/height)%2)^(lane%8);
                        dots[d][i].add(fragments<eight>(&codes[d][a][p]),u,v);
                    }
                }
            }
        }
        const auto& f=factors[groups==8?0:sb%2];
        const auto* pair=reinterpret_cast<const unsigned short*>(&f.w[warp][(q/2)*groups+sb%groups])+2*(q%2);
        const float d0=__half2float(__ushort_as_half(pair[0]));
        const float d1=__half2float(__ushort_as_half(pair[1]));
        #pragma unroll
        for (int i=0;i<tiles;++i) {
            #pragma unroll
            for (int j=0;j<height/4;++j) {
                float v=dots[limbs-1][i].value(j);
                #pragma unroll
                for (int d=limbs-2;d>=0;--d) v=fmaf(v,inverse_radix,dots[d][i].value(j));
                const int r=group+16*i+(j>=2?8:0);
                const float a=f.x[groups==8?r*8+(sb^(group&4)):r];
                sum[i][j]=fmaf(v,(j%2?d1:d0)*a,sum[i][j]);
            }
        }
    }
    // The gate/up exchange writes into both halves of the activation tile.
    if constexpr (K==2048) __syncthreads();
}
#endif

template<int K,int N,int W,int limbs>
__global__ __launch_bounds__(32*W,2) void grouped_int8(
    const Tile* weights,const Tile* up,const Codes<limbs>* x,const float* scales,float* y,
    const int* offsets,const int* order,bool reverse=false) {
#if __CUDA_ARCH__ >= 800
    constexpr int rows=2048*512/K, pitch=K/256;
    const int lane=threadIdx.x, warp=threadIdx.y;
    const int key=K==512 && reverse ? gridDim.y-1-blockIdx.y : blockIdx.y;
    const int expert=bucket<true,N>(offsets,key);
    const int begin=offsets[expert];
    const int first=begin+N*(key-expert-begin/N);
    const int n=offsets[expert+1]-first;
    if (n<=0) return;
    order+=first;
    constexpr int span=K==2048 ? W/2 : W;
    const int row=8*(span*blockIdx.x+warp%span);
    if (warp>=span) weights=up;
    const int group=lane/4, q=lane%4;
    constexpr int copies=N/16;
    __shared__ int4 codes[limbs][N][16];
    const int* ids=order;
    constexpr bool prefetch=K==2048 && (limbs==2 || limbs==3);
    if constexpr (!prefetch) {
        __shared__ int cached[N];
        const int t=32*warp+lane;
        if (t<N) cached[t]=order[t<n ? t:0];
        ids=cached;
        if constexpr (K==2048) __syncthreads();
    }
    if constexpr (K==512) {
        // Down needs ids only when scattering results, after the tile barriers.
        x+=first*pitch;
        scales+=first*pitch;
    }
    // A warp covers eight adjacent outputs. q selects an output
    // pair for the accumulator and a group of four inputs for MMA.
    const int bank=(expert*rows+row)/4*pitch;
    float sum[copies][4]={};
    // Keep an expert together on one grid. Tail widths are decided after
    // reading its offsets, without reloading hot weights on a second grid.
    __shared__ HalfTile halves[2];
    __shared__ Factors<N,prefetch?8:1> factors[prefetch?1:2];
    constexpr size_t id_bytes=prefetch?0:N*sizeof(int);
    static_assert(W==8 && sizeof(codes)+id_bytes+sizeof(halves)+sizeof(factors)<=48*1024);
    if (N==32 && (limbs==2 || limbs==3) && n<=8) joint_product<K,8>(weights,bank,x,scales,ids,n,codes,sum,halves,factors);
    else if (limbs==2 && N==64 && n<=16) joint_product<K,16>(weights,bank,x,scales,ids,n,codes,sum,halves,factors);
    else if (n<=N/2) joint_product<K,N/2>(weights,bank,x,scales,ids,n,codes,sum,halves,factors);
    else joint_product<K,N>(weights,bank,x,scales,ids,n,codes,sum,halves,factors);
    // Recycle the last activation block as the gate/up exchange.
    if constexpr (K==2048) {
        auto* tmp=reinterpret_cast<float2*>(codes);
        static_assert(sizeof(codes)>=sizeof(float2)*N*span*4);
        if (warp>=span) {
            #pragma unroll
            for (int i=0;i<N/8;i++) {
                float* b=sum[i/2]+(i%2)*2;
                tmp[(warp-span)*N*4+i*32+lane]=make_float2(b[0],b[1]);
            }
        }
        __syncthreads();
        if (warp>=span) return;
        #pragma unroll
        for (int i=0;i<N/8;i++) {
            const auto u=tmp[warp*N*4+i*32+lane];
            float* a=sum[i/2]+(i%2)*2;
            a[0]=a[0]*(1.f/(1.f+expf(-a[0])))*u.x;
            a[1]=a[1]*(1.f/(1.f+expf(-a[1])))*u.y;
        }
    }
    const int stride=K==512 ? int(gridDim.x)*8*W : rows;
    #pragma unroll
    for (int i=0;i<N/8;i++) {
        const int j=8*i+group;
        float* a=sum[i/2]+(i%2)*2;
        if (j<n) *reinterpret_cast<float2*>(y+ids[j]*stride+row+2*q)=make_float2(a[0],a[1]);
    }
#endif
}

#include "codec/routed_reduce.cuh"

// A single projection or a gate/up pair shares the same input pack.
// At most 16 activation blocks per token (8 routes of 512 inputs).
template<int K,int limbs,int N=limbs==1?64:32>
void project(const void* w,const void* up,const float* x,float* y,void* scratch,
             int n,const int* offsets,const int* order,cudaStream_t s) {
    constexpr int W=8, m=2048*512/K;
    constexpr int blocks=K==2048?8:16;
    static_assert((sizeof(Codes<limbs>)+sizeof(float))*blocks*4096<=Dense::max_elements*sizeof(float));
    constexpr int channels=K==2048 ? 4*W : 8*W;
    const dim3 block(32,W),grid(m/channels,256+n*8/N);
    auto* a=static_cast<Codes<limbs>*>(scratch);
    auto* scales=reinterpret_cast<float*>(a+n*blocks);
    compress<K><<<n*blocks/4,dim3(32,4),0,s>>>(x,a,scales,order);
    grouped_int8<K,N,W,limbs><<<grid,block,0,s>>>(
        static_cast<const Tile*>(w),static_cast<const Tile*>(up),a,scales,y,offsets,order);
}

template<int K>
auto projection(RoutedMath math,int n) {
    if (math==RoutedMath::i8) return project<K,1>;
    // The two-digit path fits a full 64-row tile. The existing kernel
    // narrows the final tile to 16 or 32 rows per expert as needed.
    if (math==RoutedMath::i8x2) {
        const bool wide=n>=1024;
        return wide ? project<K,2,64> : project<K,2,32>;
    }
    if (math==RoutedMath::i8x4) return project<K,4>;
    return project<K,3>;
}
}

bool routed_tensor_supported() {
    cudaFuncAttributes a{};
    check(cudaFuncGetAttributes(&a,grouped_int8<2048,32,8,3>));
    return a.ptxVersion>=80;
}

void ExpertPath::gate(const void* g,const void* u,const float* x,float* h,float* tmp,int n,
                      const Routes* top,const int* off,const int* order,cudaStream_t s) const {
    if (math==RoutedMath::fp32 && !off && (n==2 || n==3)) {
        detail::q6x4::split_gate<<<dim3(64,n*8),dim3(32,4),0,s>>>(
            static_cast<const Tile*>(g),static_cast<const Tile*>(u),x,h,top);
        return;
    }
    if (math==RoutedMath::fp32) return gated_q6x4(g,u,x,h,tmp,n,top,off,order,s);
    auto run=projection<2048>(math,n);
    run(g,u,x,h,scratch,n,off,order,s);
}

bool ExpertPath::down_update(const void* w,const float* h,float* routed,int n,const Routes* top,
                             const int* off,const int* order,float* x,const float* shared,
                             const float* score,cudaStream_t s) const {
    if (l2_bytes<(64<<20) || n<1024 || n>4096) return false;
    if (math!=RoutedMath::i8x2 && math!=RoutedMath::i8x3) return false;
    const auto run=math==RoutedMath::i8x2 ? reduce_down<2,64> : reduce_down<3,32>;
    run(static_cast<const Tile*>(w),h,routed,n,top,off,order,scratch,x,shared,score,s);
    return true;
}

void ExpertPath::down(const void* w,const float* h,float* y,int n,const Routes* top,
                      const int* off,const int* order,cudaStream_t s) const {
    if (math==RoutedMath::fp32) return down_q6x4(w,h,y,n,top,off,order,s);
    auto run=projection<512>(math,n);
    run(w,nullptr,h,y,scratch,n,off,order,s);
}
} // namespace ae::cuda
