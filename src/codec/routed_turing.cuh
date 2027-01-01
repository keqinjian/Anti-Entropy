#pragma once

// SM75 supports the signed-byte m8n8k16 instruction, but not Ampere's
// m16n8k32 or asynchronous shared-memory copies. Stage one 256-column
// block at a time; all selected warps reuse the packed rows.
namespace turing {

__device__ __forceinline__ void mma16(int2& dot,unsigned a,unsigned b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1},{%2},{%3},{%0,%1};"
        : "+r"(dot.x),"+r"(dot.y) : "r"(a),"r"(b));
}

template<int limbs,int N>
struct Panel {
    int4 codes[limbs][N][16];
    float gain[N];

    __device__ __forceinline__ unsigned fragment(int d,int row,int group,int half,int q) const {
        // Four adjacent lanes read a quartet. Swizzle the eight token
        // rows over independent banks instead of aliasing their pitches.
        const auto& v=codes[d][row][(2*group+half)^(row&7)];
        return reinterpret_cast<const unsigned*>(&v)[q];
    }
};

template<int K,int N,int limbs,class Bank>
__device__ __forceinline__ void product(
    const Bank* weights,const Codes<limbs>* x,const float* scales,
    const int* ids,int first,int count,Panel<limbs,N>& panel,float2 (&sum)[N/8]) {
    static_assert(indexed_bank<Bank> && (limbs==2 || limbs==3));
    static_assert(K==512 || K==2048);
    static_assert(N==32 || N==64);
    static_assert(sizeof(Panel<limbs,N>)<=48*1024);
    constexpr int pitch=K/256;
    const int lane=threadIdx.x,warp=threadIdx.y,group=lane/4,q=lane%4;
    const int id=32*warp+lane,active=(count+7)/8*8;
    const int col=id%16;
    auto input_row=[&](int r) {
        return K==2048 ? ids[min(r,count-1)]/8 : first+min(r,count-1);
    };
    #pragma unroll 1
    for (int sb=0;sb<pitch;++sb) {
        for (int r=id/16;r<active;r+=16) {
            const int index=input_row(r)*pitch+sb;
            #pragma unroll
            for (int d=0;d<limbs;++d)
                panel.codes[d][r][col^(r&7)]=x[index].x[d][col];
            if (!col) panel.gain[r]=scales[scale_pitch<Bank>*index];
        }
        __syncthreads();

        // A lane supplies four K values of token group and of weight
        // channel group. Its two output lanes represent an adjacent
        // channel pair. IQ uses one integer gain per 32 K values.
        const auto& w=weights[group*pitch+sb];
        const auto& w0=weights[2*q*pitch+sb];
        const auto& w1=weights[(2*q+1)*pitch+sb];
        int2 dots[limbs][N/8]={};
        #pragma unroll
        for (int g=0;g<8;++g) {
            const unsigned b0=iq_codes(w,g,q),b1=iq_codes(w,g,q+4);
            const int s0=iq_scale(w0,g),s1=iq_scale(w1,g);
            #pragma unroll
            for (int d=0;d<limbs;++d) {
                #pragma unroll
                for (int i=0;i<N/8;++i) {
                    if (8*i>=active) break;
                    const int r=8*i+group;
                    int2 p{};
                    mma16(p,panel.fragment(d,r,g,0,q),b0);
                    mma16(p,panel.fragment(d,r,g,1,q),b1);
                    dots[d][i].x+=p.x*s0;
                    dots[d][i].y+=p.y*s1;
                }
            }
        }
        const float d0=block_gain(w0),d1=block_gain(w1);
        #pragma unroll
        for (int i=0;i<N/8;++i) {
            if (8*i>=active) break;
            const int r=8*i+group;
            float2 v=make_float2(float(dots[limbs-1][i].x),float(dots[limbs-1][i].y));
            #pragma unroll
            for (int d=limbs-2;d>=0;--d) {
                v.x=fmaf(v.x,inverse_radix,float(dots[d][i].x));
                v.y=fmaf(v.y,inverse_radix,float(dots[d][i].y));
            }
            if constexpr (std::is_same_v<Bank,Q4>) {
                const auto* group_sums=scales+scale_pitch<Bank>*(input_row(r)*pitch+sb)+1;
                sum[i].x+=affine_sum(w0,group_sums);
                sum[i].y+=affine_sum(w1,group_sums);
            }
            const float a=panel.gain[r];
            sum[i].x=fmaf(v.x,d0*a,sum[i].x);
            sum[i].y=fmaf(v.y,d1*a,sum[i].y);
        }
        // Cover every reader before the next shared-memory block write
        // (and before the gate/up exchange reuses the final panel).
        __syncthreads();
    }
}

template<int K,int N,int W,int limbs,class Bank>
__device__ __forceinline__ void grouped(
    const Bank* weights,const Codes<limbs>* x,const float* scales,float* y,
    const int* offsets,const int* order,const int* slots,bool activate,int slot_stride) {
    static_assert(W==8 && indexed_bank<Bank>);
    constexpr int rows=2048*512/K,pitch=K/256;
    const int lane=threadIdx.x,warp=threadIdx.y,key=blockIdx.y;
    const int e=bucket<true,N>(offsets,key),begin=offsets[e];
    const int first=begin+N*(key-e-begin/N),count=min(N,offsets[e+1]-first);
    const int slot=slots ? slots[e] : e;
    if (count<=0 || slot<0) return;
    const int row=8*(W*blockIdx.x+warp);
    order+=first;
    weights=reinterpret_cast<const Bank*>(reinterpret_cast<const char*>(weights)+size_t(slot)*slot_stride);
    __shared__ Panel<limbs,N> panel;
    static_assert(sizeof(panel)<=48*1024);
    float2 sum[N/8]={};
    product<K>(weights+row*pitch,x,scales,order,first,count,panel,sum);
    #pragma unroll
    for (int i=0;i<N/8;++i) {
        const int token=8*i+lane/4;
        if (token>=count) continue;
        auto* dst=reinterpret_cast<float2*>(y+order[token]*rows+row+2*(lane%4));
        auto v=sum[i];
        if constexpr (K==2048) if (activate) {
            const auto g=*dst;
            v.x=g.x*(1.f/(1.f+expf(-g.x)))*v.x;
            v.y=g.y*(1.f/(1.f+expf(-g.y)))*v.y;
        }
        *dst=v;
    }
}
} // namespace turing
