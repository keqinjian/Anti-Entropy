#include "codec/q6x4.detail.cuh"
#include "codec/quant_k.detail.cuh"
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

// Q4_K has a second (subtractive) block scale. Cache the eight exact-input
// group sums with each row so all 2048 output channels reuse them.
template<class T> inline constexpr int scale_pitch=std::is_same_v<T,Q4> ? 9 : 1;

template<int K,int limbs,bool native=false,bool affine=false>
__global__ void compress(const float* x,Codes<limbs>* q,float* scales,const int* order,
                         const Routes* top=nullptr,const int* slots=nullptr) {
    // Read the end of a 64 MiB hidden panel while those routes are still hot.
    // The first Down slice then starts on the most recently written codes.
    constexpr unsigned bytes_per_block=4*256*sizeof(float);
    const bool reverse=K==512 && (limbs==2 || limbs==3) && gridDim.x*bytes_per_block>=(64u<<20);
    const int lane=threadIdx.x, id=4*(reverse?gridDim.x-1-blockIdx.x:blockIdx.x)+threadIdx.y;
    // Gate/up share a token across experts. Down consumes each routed row
    // once per output tile, so gather it once here in expert order.
    const int route=K==512 ? order[id/2] : 0;
    if constexpr (native && K==512) {
        // A negative slot belongs to a CPU worker. Its activation never
        // enters this buffer and its final contribution is joined later.
        if (slots && slots[top[route/8].ids[route%8]]<0) return;
    }
    const int source=K==512 ? 2*route+id%2 : id;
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
    if constexpr (affine) {
        if (!lane) scales[9*id]=scale;
        #pragma unroll
        for (int j=0;j<2;++j) {
            const auto v=f[j];
            float sum=(v.x+v.y)+(v.z+v.w);
            #pragma unroll
            for (int k=4;k;k>>=1) sum+=__shfl_xor_sync(~0u,sum,k,8);
            if (!(lane&7)) scales[9*id+1+4*j+lane/8]=sum;
        }
    } else if (!lane) scales[id]=scale;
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

    // IQ groups share one scale across all 32 columns. Apply it once to
    // the exact integer dot instead of scaling the two K16 fragments.
    __device__ __forceinline__ void add32(int4 a,Group16 u,Group16 v) {
#if __CUDA_ARCH__ >= 800
        int4 p{};
        if constexpr (eight) {
            asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1},{%2},{%3},{%4,%4};"
                : "=r"(p.x),"=r"(p.y) : "r"(a.x),"r"(u.bits),"r"(0));
            asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1},{%2},{%3},{%0,%1};"
                : "+r"(p.x),"+r"(p.y) : "r"(a.z),"r"(v.bits));
        } else {
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                : "=r"(p.x),"=r"(p.y),"=r"(p.z),"=r"(p.w)
                : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(u.bits),"r"(v.bits),"r"(0));
        }
        sum[0]+=p.x*u.even;
        sum[1]+=p.y*u.odd;
        sum[2]+=p.z*u.even;
        sum[3]+=p.w*u.odd;
#endif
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
#endif

#if __CUDA_ARCH__ == 700 || __CUDA_ARCH__ >= 800
// Q6_K blocks are 210 bytes, but both projection row pitches are even
// multiples of 210. Odd sub-blocks straddle two aligned 32-bit words.
// Read each warp's MMA fragment in place, keeping the slot in GGUF order.
struct Q6Words {
    const unsigned* data;
    bool odd;
    __device__ __forceinline__ Q6Words(const Q6* block,int sb)
        : data(reinterpret_cast<const unsigned*>(reinterpret_cast<const u8*>(block)-2*(sb&1))),
          odd(sb&1) {}
    __device__ __forceinline__ unsigned operator[](int i) const {
        const unsigned lo=data[i];
        return odd ? __byte_perm(lo,data[i+1],0x5432) : lo;
    }
};
#endif

// IQ codebooks already hold signed-byte magnitudes and integer group gains.
// Keep both in registers. A full 256-column dot stays below 2^28, including
// the negative codes and signed gains of IQ4_XS.
template<class T>
inline constexpr bool iq3_scaled=std::is_same_v<T,IQ3S> || std::is_same_v<T,IQ3P>;
template<class T>
inline constexpr bool indexed_bank=std::is_same_v<T,IQ3XXS> || iq3_scaled<T> ||
                                   std::is_same_v<T,IQ4XS> || std::is_same_v<T,Q4>;

template<class T>
__device__ __forceinline__ float block_gain(const T& b) {
    return __half2float(b.d)*(std::is_same_v<T,IQ3XXS> ? .25f : 1.f);
}

__device__ __forceinline__ int iq_scale(const Q4& b,int g) {
    const auto* s=b.scales;
    return g<4 ? s[g]&63 : (s[g+4]&15)+16*(s[g-4]>>6);
}

// Center the four-bit code around eight. The small affine remainder
// multiplies the original FP32 group sum once per 32 inputs.
__device__ __forceinline__ float affine_sum(const Q4& b,const float* sums) {
    const auto* s=b.scales;
    float z=0;
    #pragma unroll
    for (int g=0;g<8;++g) {
        const int m=g<4 ? s[g+4]&63 : (s[g+4]>>4)+16*(s[g]>>6);
        const float c=8.f*__half2float(b.d)*iq_scale(b,g)-__half2float(b.m)*m;
        z=fmaf(c,sums[g],z);
    }
    return z;
}

template<class T>
__device__ __forceinline__ int iq_scale(const T& b,int g) {
    if constexpr (std::is_same_v<T,IQ3XXS>) return 1+2*(b.tags[2*g+1]>>12);
    else if constexpr (iq3_scaled<T>) return 1+2*((b.scales[g/2]>>(4*(g&1)))&15);
    else return ((b.low[g/2]>>(4*(g&1)))&15)+16*((b.high>>(2*g))&3)-32;
}

// Four immediate words hold the full IQ4 alphabet. Two byte permutes
// select four codes in parallel, and index bit 3 selects the upper table.
template<int base>
inline constexpr unsigned iq4_table=(flash::grid::iq4[base]&255u) |
    ((flash::grid::iq4[base+1]&255u)<<8) | ((flash::grid::iq4[base+2]&255u)<<16) |
    ((flash::grid::iq4[base+3]&255u)<<24);

__device__ __forceinline__ unsigned iq4_quartet(const IQ4XS& b,int g,int q) {
    const auto packed=reinterpret_cast<const unsigned*>(b.qs+16*g)[q&3];
    const unsigned keys=(packed>>(q&4))&0x0f0f0f0fu;
    const unsigned idx=__byte_perm(keys|(keys>>4),0,0x4420);
    const unsigned lo=__byte_perm(iq4_table<0>,iq4_table<4>,idx&0x7777);
    const unsigned hi=__byte_perm(iq4_table<8>,iq4_table<12>,idx&0x7777);
    const unsigned mask=__byte_perm(0,~0u,(idx>>1)&0x4444);
    return (lo&~mask)|(hi&mask);
}

__device__ __forceinline__ unsigned iq3_signed(unsigned bits,unsigned signs) {
    // IQ3 magnitudes fit in seven bits. Bias each signed byte by
    // 128 so the four independent negations cannot borrow.
    const unsigned high=((signs&15)*0x10204080u)&0x80808080u;
    const unsigned mask=high-(high>>7);
    return ((bits^mask)-mask+0x80808080u)^0x80808080u;
}

template<class T>
__device__ __forceinline__ unsigned iq_codes(const T& b,int g,int q) {
    if constexpr (std::is_same_v<T,IQ3P>) {
        return iq3_bytes(b,g,q)^0x80808080u;
    } else if constexpr (std::is_same_v<T,Q4>) {
        const auto bits=reinterpret_cast<const unsigned*>(b.qs)[8*(g/2)+q];
        const auto lo=(bits>>(4*(g&1)))&0x0f0f0f0fu;
        return (lo+0x78787878u)^0x80808080u;
    } else if constexpr (std::is_same_v<T,IQ4XS>) {
        return iq4_quartet(b,g,q);
    } else {
        float unused;
        unsigned signs;
        const unsigned bits=iq3_word(b,g,q,unused,signs);
        return iq3_signed(bits,signs);
    }
}

// Each lane consumes four K32 groups per half, two quartets per group.
// Interleave the two signed-odd quartets in the nibbles of one word.
struct IQMma {
    uint4 codes[8][2][32];
    uint4 factors[8][4];
};
static_assert(sizeof(IQMma)*64==iq_mma_expert_bytes && sizeof(IQMma)%128==0);

template<class Bank>
__global__ void pack_mma(const Bank* src,IQMma* dst) {
    const int lane=threadIdx.x,sb=threadIdx.y,q=lane%4;
    auto& tile=dst[blockIdx.x];
    src+=blockIdx.x*64+sb;
    const auto& row=src[8*(lane/4)];
    auto pair=[&](int g) {
        auto nibble=[](unsigned x) { return ((x^0x80808080u)-0x71717171u)>>1; };
        return nibble(iq_codes(row,g,q)) | (nibble(iq_codes(row,g,q+4))<<4);
    };
    #pragma unroll
    for (int h=0;h<2;++h)
        tile.codes[sb][h][lane]=make_uint4(pair(4*h),pair(4*h+1),pair(4*h+2),pair(4*h+3));
    if (lane<4) {
        const auto& a=src[16*q];
        const auto& b=src[16*q+8];
        auto gains=[](const Bank& block) {
            const auto* v=reinterpret_cast<const unsigned short*>(block.scales);
            return v[0]|(unsigned(v[1])<<16);
        };
        tile.factors[sb][q]=make_uint4(gains(a),gains(b),__half_as_ushort(a.d),__half_as_ushort(b.d));
    }
}

#if __CUDA_ARCH__ == 700
#include "codec/routed_volta.cuh"
#elif __CUDA_ARCH__ == 750
#include "codec/routed_turing.cuh"
#elif __CUDA_ARCH__ >= 800
// Each 2048-wide IQ3_P row spans 8 * 134 bytes and starts on a 16-byte
// boundary. Load the two 64-byte code halves in aligned vectors, including
// the six-byte header in the first half. Their shared slots are disjoint
// so the next half can arrive while the warp consumes the current one.
struct IQWarpTile {
    int4 vectors[8][8][11];

    // The upper copy starts with the vector containing the last byte
    // of the lower half. This keeps all five vectors inside the row,
    // even when the last block's upper half is itself 16-byte aligned.
    static __host__ __device__ constexpr int source(int sb,int h) {
        return (int(sizeof(IQ3P))*sb+(6+64-1)*h)/16;
    }
    __device__ __forceinline__ void stage(const IQ3P* rows,int sb,int h,int group,int q) {
        auto* dst=vectors[threadIdx.y][group]+6*h;
        const auto* src=reinterpret_cast<const int4*>(rows+8*group)+source(sb,h);
        q6x4::copy16(dst+q,src+q);
        if (q<2-h) q6x4::copy16(dst+4+q,src+4+q);
    }
    __device__ __forceinline__ const IQ3P& block(int row,int sb,int h) const {
        const auto* p=reinterpret_cast<const char*>(vectors[threadIdx.y][row]);
        const int offset=sb*int(sizeof(IQ3P))+16*(6*h-source(sb,h));
        return *reinterpret_cast<const IQ3P*>(p+offset);
    }
};

static_assert(IQWarpTile::source(7,1)+5==8*sizeof(IQ3P)/16);

#include "codec/routed_iq_down.cuh"

struct Operand { uint4 codes[2][32], factors[4]; };

template<int K,int active,bool staged=false,int N,int limbs,int groups,class Bank>
__device__ __forceinline__ void joint_product(
    const Bank* weights,int bank,const Codes<limbs>* x,const float* scales,const int* ids,int n,
    int4 (&codes)[limbs][N][16],float (&sum)[N/16][4],GroupStage<Bank,N>* halves,Factors<N,groups>* factors,
    IQWarpTile* tile=nullptr,Operand* operand=nullptr) {
    constexpr bool eight=active==8;
    constexpr int height=eight?8:16, tiles=active/height;
    constexpr bool panel=std::is_same_v<Bank,IQMma>;
    static_assert(active<=N && active%height==0 && N%32==0);
    constexpr int pitch=K/256;
    constexpr bool native=!std::is_same_v<Bank,Tile>;
    const int lane=threadIdx.x, warp=threadIdx.y, group=lane/4, q=lane%4;
    const int row=4*warp+lane/8, col=lane%8;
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
        if constexpr (!native) if (lane%16<4) {
            const int part=lane/16, base=bank+part*pitch;
            q6x4::copy16(&factors->w[warp][part*8+2*col],&weights[base/8].factors[2*col]);
        }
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
            if (groups==1 && !h && !col) copy_scale(&factors[sb%2].x[r],scales+scale_pitch<Bank>*index);
            if constexpr (std::is_same_v<Bank,Q4>)
                if (!h) copy_scale(&halves->sums[sb*N+r][col],scales+scale_pitch<Bank>*index+1+col);
        }

        if constexpr (!native) {
            // Both the 2- and 8-block quartets fit within one Tile.
            const int part=lane/16, side=(lane/8)%2, base=bank+part*pitch;
            auto& dst=halves[h];
            const auto& tile=weights[base/8];
            const int g=base%8+sb;
            stream_weight<limbs>(&dst.bits[warp][part][side][col],&tile.bits[g][2*h+side][2*col]);
            if (!side) stream_weight<limbs>(&dst.bits[warp][part][2][col],&tile.bits[g][4+h][2*col]);
            if (lane%16<2) stream_weight<limbs>(&dst.scales[warp][part][4*col],&tile.scales[g][8*h+4*col]);
            if (groups==1 && !h && !col && !side) copy_scale(&factors[sb%2].w[warp][part],&tile.factors[g]);
        }
        if constexpr (staged) tile->stage(weights+4*bank,sb,h,group,q);
        if constexpr (panel) {
            const auto& block=weights[bank/16];
            stream_weight<limbs>(&operand->codes[h][lane],&block.codes[sb][h][lane]);
            if (!h && lane<4) stream_weight<limbs>(&operand->factors[lane],&block.factors[sb][lane]);
        }
        if constexpr (stage_down<Bank>) halves->template stage<limbs>(weights+4*bank,sb,h,group,q);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    queue(0,0);
    #pragma unroll (K==512 && limbs==2 ? 2 : 1)
    for (int sb=0;sb<pitch;++sb) {
        Dot16<eight> dots[limbs][tiles];
        [[maybe_unused]] unsigned gains[2];
        [[maybe_unused]] float scale[2];
        #pragma unroll
        for (int h=0;h<2;++h) {
            [[maybe_unused]] uint4 words;
            unsigned packed[2][3];
            [[maybe_unused]] unsigned even[2],odd[2];
            if constexpr (std::is_same_v<Bank,Q6>) {
                // A lane contributes four K values from one output channel
                // and receives a pair of channels from MMA.
                const auto* start=weights+4*bank+sb;
                const Q6Words row(start+group*pitch,sb);
                #pragma unroll
                for (int k=0;k<2;++k) {
                    packed[k][0]=row[16*h+4*k+q];
                    packed[k][1]=row[16*h+4*k+q+8];
                    packed[k][2]=row[32+8*h+4*k+q];
                    even[k]=Q6Words(start+2*q*pitch,sb)[48+2*h+k];
                    odd[k]=Q6Words(start+(2*q+1)*pitch,sb)[48+2*h+k];
                }
            }
            // Retire readers of the other half before queuing its next write.
            q6x4::wait_tile();
            if constexpr (panel) {
                words=operand->codes[h][lane];
                if (!h) {
                    const auto f=operand->factors[q];
                    gains[0]=f.x; gains[1]=f.y;
                    scale[0]=__half2float(__ushort_as_half(f.z));
                    scale[1]=__half2float(__ushort_as_half(f.w));
                }
            }
            if (!h) queue(sb,1);
            else if (sb+1<pitch) queue(sb+1,0);
            if constexpr (staged) if (!h) {
                #pragma unroll
                for (int i=0;i<2;++i) {
                    const auto& b=tile->block(2*q+i,sb,0);
                    scale[i]=block_gain(b);
                    const auto* v=reinterpret_cast<const unsigned short*>(b.scales);
                    gains[i]=v[0]|(unsigned(v[1])<<16);
                }
            }
            if constexpr (!native) {
                #pragma unroll
                for (int k=0;k<2;++k) {
                    #pragma unroll
                    for (int u=0;u<3;++u)
                        packed[k][u]=transpose4(halves[h].bits[warp][group/4][u][4*k+q],group%4);
                }
            }
            #pragma unroll
            for (int j=0;j<8;j+=2) {
                auto decode=[&](int k) {
                    if constexpr (panel) {
                        const int g=4*h+j/2;
                        const auto w=j==0 ? words.x : j==2 ? words.y : j==4 ? words.z : words.w;
                        const auto bits=(2*((w>>(4*k))&0x0f0f0f0fu)+0x71717171u)^0x80808080u;
                        return Group16{bits,1+2*int((gains[0]>>(4*g))&15),1+2*int((gains[1]>>(4*g))&15)};
                    } else if constexpr (stage_down<Bank>) {
                        return halves->decode(sb,h,4*h+j/2,group,q,k);
                    } else if constexpr (indexed_bank<Bank>) {
                        const int g=4*h+j/2;
                        if constexpr (staged)
                            return Group16{iq_codes(tile->block(group,sb,h),g,q+4*k),
                                1+2*int((gains[0]>>(4*g))&15),1+2*int((gains[1]>>(4*g))&15)};
                        const auto* start=weights+4*bank+sb;
                        return Group16{iq_codes(start[group*pitch],g,q+4*k),
                                       iq_scale(start[2*q*pitch],g),iq_scale(start[(2*q+1)*pitch],g)};
                    }
                    const unsigned raw=q6x4::codes(packed[k][j/2%2],packed[k][2],j/2);
                    const auto bits=(raw+0x60606060u)^0x80808080u;
                    if constexpr (native) {
                        const int shift=8*((j+k)%4);
                        return Group16{bits,i8(even[j/4]>>shift),i8(odd[j/4]>>shift)};
                    } else {
                        const auto s=reinterpret_cast<const char2*>(&halves[h].scales[warp][q/2][j+k])[q%2];
                        return Group16{bits,s.x,s.y};
                    }
                };
                const auto u=decode(0),v=decode(1);
                #pragma unroll
                for (int d=0;d<limbs;++d) {
                    #pragma unroll
                    for (int i=0;i<tiles;++i) {
                        // x2 reads the first eight rows of both K groups.
                        const int a=lane%height+height*i;
                        const int p=(8*h+j+(lane/height)%2)^(lane%8);
                        auto& dot=dots[d][i];
                        const auto a4=fragments<eight>(&codes[d][a][p]);
                        if constexpr (panel || indexed_bank<Bank>) dot.add32(a4,u,v);
                        else dot.add(a4,u,v);
                    }
                }
            }
        }
        const auto& f=factors[groups==8?0:sb%2];
        float d0,d1;
        if constexpr (staged || panel) {
            d0=scale[0];
            d1=scale[1];
        } else if constexpr (stage_down<Bank>) {
            d0=block_gain(halves->view(2*q,sb,0));
            d1=block_gain(halves->view(2*q+1,sb,0));
        } else if constexpr (native) {
            const auto* pair=weights+4*bank+2*q*pitch+sb;
            d0=block_gain(pair[0]);
            d1=block_gain(pair[pitch]);
        } else {
            const auto* pair=reinterpret_cast<const unsigned short*>(&f.w[warp][(q/2)*groups+sb%groups])+2*(q%2);
            d0=__half2float(__ushort_as_half(pair[0]));
            d1=__half2float(__ushort_as_half(pair[1]));
        }
        #pragma unroll
        for (int i=0;i<tiles;++i) {
            #pragma unroll
            for (int j=0;j<height/4;++j) {
                float v=dots[limbs-1][i].value(j);
                #pragma unroll
                for (int d=limbs-2;d>=0;--d) v=fmaf(v,inverse_radix,dots[d][i].value(j));
                const int r=group+16*i+(j>=2?8:0);
                const float a=f.x[groups==8?r*8+(sb^(group&4)):r];
                if constexpr (std::is_same_v<Bank,Q4>) {
                    const auto& b=halves->view(2*q+j%2,sb,0);
                    sum[i][j]+=affine_sum(b,halves->sums[sb*N+r]);
                }
                sum[i][j]=fmaf(v,(j%2?d1:d0)*a,sum[i][j]);
            }
        }
    }
    // The gate/up exchange writes into both halves of the activation tile.
    if constexpr (!native && K==2048) __syncthreads();
}
#endif

template<int K,int N,int W,int limbs,class Bank=Tile>
__global__ __launch_bounds__(32*W,2) void grouped_int8(
    const Bank* weights,const Tile* up,const Codes<limbs>* x,const float* scales,float* y,
    const int* offsets,const int* order,bool reverse=false,const int* slots=nullptr,bool activate=false,
    int slot_stride=0) {
#if __CUDA_ARCH__ == 700
    if constexpr (limbs==2 || limbs==3)
        volta::grouped<K,N,W>(weights,up,x,scales,y,offsets,order,slots,activate,slot_stride);
#elif __CUDA_ARCH__ == 750
    if constexpr (indexed_bank<Bank> && (limbs==2 || limbs==3))
        turing::grouped<K,N,W>(weights,x,scales,y,offsets,order,slots,activate,slot_stride);
#elif __CUDA_ARCH__ >= 800
    constexpr int rows=2048*512/K, pitch=K/256;
    constexpr bool native=!std::is_same_v<Bank,Tile>;
    const int lane=threadIdx.x, warp=threadIdx.y;
    const int key=K==512 && reverse ? gridDim.y-1-blockIdx.y : blockIdx.y;
    const int expert=bucket<true,N>(offsets,key);
    const int begin=offsets[expert];
    const int first=begin+N*(key-expert-begin/N);
    const int n=offsets[expert+1]-first;
    if (n<=0) return;
    const int slot=native && slots ? slots[expert] : expert;
    if (slot<0) return;
    order+=first;
    constexpr int span=K==2048 && !native ? W/2 : W;
    const int row=8*(span*blockIdx.x+warp%span);
    if constexpr (!native) if (warp>=span) weights=up;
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
        scales+=first*pitch*scale_pitch<Bank>;
    }
    // A warp covers eight adjacent outputs. q selects an output
    // pair for the accumulator and a group of four inputs for MMA.
    if constexpr (indexed_bank<Bank>)
        weights=reinterpret_cast<const Bank*>(reinterpret_cast<const char*>(weights)+size_t(slot)*slot_stride);
    const int bank=((indexed_bank<Bank> ? 0 : slot*rows)+row)/4*pitch;
    float sum[copies][4]={};
    // Keep an expert together on one grid. Tail widths are decided after
    // reading its offsets, without reloading hot weights on a second grid.
    __shared__ GroupStage<Bank,N> halves[stage_down<Bank> ? 1 : 2];
    __shared__ Factors<N,prefetch?8:1> factors[prefetch?1:2];
    constexpr size_t id_bytes=prefetch?0:N*sizeof(int);
    static_assert(W==8 && sizeof(codes)+id_bytes+sizeof(halves)+sizeof(factors)<=48*1024);
    if (N==32 && (limbs==2 || limbs==3) && n<=8) joint_product<K,8>(weights,bank,x,scales,ids,n,codes,sum,halves,factors);
    else if (limbs==2 && N==64 && n<=16) joint_product<K,16>(weights,bank,x,scales,ids,n,codes,sum,halves,factors);
    else if (n<=N/2) joint_product<K,N/2>(weights,bank,x,scales,ids,n,codes,sum,halves,factors);
    else joint_product<K,N>(weights,bank,x,scales,ids,n,codes,sum,halves,factors);
    // Recycle the last activation block as the gate/up exchange.
    if constexpr (K==2048 && !native) {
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
        if (j<n) {
            auto* dst=reinterpret_cast<float2*>(y+ids[j]*stride+row+2*q);
            if constexpr (native && K==2048) if (activate) {
                const float2 g=*dst;
                a[0]*=g.x*(1.f/(1.f+expf(-g.x)));
                a[1]*=g.y*(1.f/(1.f+expf(-g.y)));
            }
            *dst=make_float2(a[0],a[1]);
        }
    }
#endif
}

#include "codec/routed_iq_gate.cuh"
#include "codec/routed_reduce.cuh"

template<class F>
void iq_down_bank(Encoding type,F run) {
    if (type==Encoding::Q4_K) return run(Q4{});
    if (type==Encoding::IQ4_XS) return run(IQ4XS{});
    if (type==Encoding::IQ3_P) return run(IQ3P{});
    run(IQ3S{});
}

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

// A cache uploads the three projections independently. Let Gate compute
// while Up is in flight, then reuse the packed input and fuse SwiGLU into
// Up's scatter. No slot conversion, extra projection slab or cache rewrite.
template<int K,int limbs>
void project_slots(const void* w,const float* x,float* y,void* scratch,int n,bool activate,
                   const Routes* top,const int* offsets,const int* order,const int* slots,cudaStream_t s) {
    constexpr int blocks=K==2048 ? 8 : 16;
    constexpr int N=limbs==2 ? 64 : 32;
    static_assert((sizeof(Codes<limbs>)+sizeof(float))*blocks*4096<=Dense::max_elements*sizeof(float));
    auto* a=static_cast<Codes<limbs>*>(scratch);
    auto* scales=reinterpret_cast<float*>(a+n*blocks);
    if (!activate)
        compress<K,limbs,true><<<n*blocks/4,dim3(32,4),0,s>>>(x,a,scales,order,top,slots);
    const dim3 grid(2048*512/K/64,256+n*8/N);
    grouped_int8<K,N,8,limbs,Q6><<<grid,dim3(32,8),0,s>>>(
        static_cast<const Q6*>(w),nullptr,a,scales,y,offsets,order,false,slots,activate);
}
}

void pack_iq_mma(Encoding type,const void* source,void* panel,cudaStream_t s,int experts) {
    auto* dst=static_cast<IQMma*>(panel);
    const dim3 block(32,8);
    if (type==Encoding::IQ3_P)
        pack_mma<<<experts*64,block,0,s>>>(static_cast<const IQ3P*>(source),dst);
    else
        pack_mma<<<experts*64,block,0,s>>>(static_cast<const IQ3S*>(source),dst);
    check(cudaGetLastError());
}

void ExpertPath::iq_projection(Encoding type,int p,const void* w,const float* x,float* y,int n,
                               const int* offsets,const int* order,const int* slots,int stride,cudaStream_t s) const {
    // Gate and Up read the same activation digits. Follow the model's
    // precision schedule, including the three-digit sensitive prefix.
    auto launch=[&](auto cols,auto format,auto digits) {
        constexpr int limbs=decltype(digits)::value;
        constexpr int K=decltype(cols)::value;
        using Bank=decltype(format);
        constexpr int blocks=K==2048 ? 8 : 16;
        constexpr int N=32;
        static_assert((sizeof(Codes<limbs>)+scale_pitch<Bank>*sizeof(float))*blocks*4096<=Dense::max_elements*sizeof(float));
        auto* a=static_cast<Codes<limbs>*>(scratch);
        auto* scales=reinterpret_cast<float*>(a+n*blocks);
        if (p!=1) compress<K,limbs,false,std::is_same_v<Bank,Q4>>
            <<<n*blocks/4,dim3(32,4),0,s>>>(x,a,scales,order);
        const dim3 grid(2048*512/K/64,256+n*8/N);
        grouped_int8<K,N,8,limbs,Bank><<<grid,dim3(32,8),0,s>>>(
            static_cast<const Bank*>(w),nullptr,a,scales,y,offsets,order,false,slots,p==1,
            stride ? stride : int(4096*sizeof(Bank)));
        check(cudaGetLastError());
    };
    auto run=[&](auto cols,auto format) {
        if (math==RoutedMath::i8x2) launch(cols,format,std::integral_constant<int,2>{});
        else launch(cols,format,std::integral_constant<int,3>{});
    };
    if (p==2) return iq_down_bank(type,[&](auto bank) { run(std::integral_constant<int,512>{},bank); });
    if (type==Encoding::IQ3_XXS) return run(std::integral_constant<int,2048>{},IQ3XXS{});
    if (type==Encoding::IQ3_P) return run(std::integral_constant<int,2048>{},IQ3P{});
    run(std::integral_constant<int,2048>{},IQ3S{});
}

void ExpertPath::iq_gate_up(Encoding type,const void* gate,const void* up,const float* x,float* y,int n,
                            const int* offsets,const int* order,cudaStream_t s,
                            const void* gate_panel,const void* up_panel) const {
    if (gate_panel && up_panel) {
        auto launch=math==RoutedMath::i8x2 ? iq_gate::launch<IQMma,2> : iq_gate::launch<IQMma,3>;
        return launch(gate_panel,up_panel,x,y,scratch,n,offsets,order,s);
    }
    auto run=[&](auto format) {
        using Bank=decltype(format);
        auto launch=math==RoutedMath::i8x2 ? iq_gate::launch<Bank,2> : iq_gate::launch<Bank,3>;
        launch(gate,up,x,y,scratch,n,offsets,order,s);
    };
    if (type==Encoding::IQ3_XXS) return run(IQ3XXS{});
    if (type==Encoding::IQ3_P) return run(IQ3P{});
    run(IQ3S{});
}

void ExpertPath::slot_projection(int p,const void* w,const float* x,float* y,int n,const Routes* top,
                                 const int* off,const int* order,const int* slots,cudaStream_t s) const {
    const auto run=math==RoutedMath::i8x2
        ? (p==2 ? project_slots<512,2> : project_slots<2048,2>)
        : (p==2 ? project_slots<512,3> : project_slots<2048,3>);
    run(w,x,y,scratch,n,p==1,top,off,order,slots,s);
}

int routed_tensor_target() {
    cudaFuncAttributes a{};
    check(cudaFuncGetAttributes(&a,grouped_int8<2048,32,8,3>));
    return a.ptxVersion;
}

void ExpertPath::gate(const void* g,const void* u,const float* x,float* h,float* tmp,int n,
                      const Routes* top,const int* off,const int* order,cudaStream_t s) const {
    if (math==RoutedMath::fp32 && !off && (n==2 || n==3)) {
        detail::q6x4::short_routes<2048,false><<<dim3(64,n*8),dim3(32,4),0,s>>>(
            static_cast<const Tile*>(g),static_cast<const Tile*>(u),x,h,top);
        return;
    }
    if (math==RoutedMath::fp32) return gated_q6x4(g,u,x,h,tmp,n,top,off,order,s);
    auto run=projection<2048>(math,n);
    run(g,u,x,h,scratch,n,off,order,s);
}

bool ExpertPath::down_update(Encoding type,const void* w,const float* h,float* routed,int n,const Routes* top,
                             const int* off,const int* order,float* x,const float* shared,
                             const float* score,cudaStream_t s) const {
    if (l2_bytes<(64<<20) || n<1024 || n>4096) return false;
    if (math!=RoutedMath::i8x2 && math!=RoutedMath::i8x3) return false;
    auto launch=[&](const auto* weights) {
        using Bank=std::decay_t<decltype(*weights)>;
        const auto run=math==RoutedMath::i8x2 ? reduce_down<2,64,Bank> : reduce_down<3,32,Bank>;
        run(weights,h,routed,n,top,off,order,scratch,x,shared,score,s);
    };
    if (type==Encoding::Q6x4) launch(static_cast<const Tile*>(w));
    else iq_down_bank(type,[&](auto bank) { launch(static_cast<const decltype(bank)*>(w)); });
    return true;
}

void ExpertPath::down(const void* w,const float* h,float* y,int n,const Routes* top,
                      const int* off,const int* order,cudaStream_t s) const {
    if (math==RoutedMath::fp32) return down_q6x4(w,h,y,n,top,off,order,s);
    auto run=projection<512>(math,n);
    run(w,nullptr,h,y,scratch,n,off,order,s);
}
} // namespace ae::cuda
