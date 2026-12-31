#pragma once

// SM70 has FP16 MMA but no signed-byte MMA. Both the Q6 codes and the
// activation digits are exact halves. One 16-column dot is an integer
// bounded by 16*32*128, so FP32 accumulation loses no bits. Apply each
// Q6 group scale in INT32, then use the same block fold as SM80.
namespace volta {

template<unsigned bias>
__device__ __forceinline__ uint2 halves(unsigned bytes) {
    // In binary16, 0x6400 + b encodes 1024 + b for every unsigned byte.
    auto convert=[](unsigned v) {
        unsigned out;
        asm("sub.f16x2 %0,%1,%2;" : "=r"(out) : "r"(v),"r"((0x6400u+bias)*0x10001u));
        return out;
    };
    return make_uint2(convert(__byte_perm(bytes,0x64646464u,0x4140)),
                      convert(__byte_perm(bytes,0x64646464u,0x4342)));
}

struct Fragment {
    // At 1.5 * 2^23, adding any possible group dot leaves the exponent
    // unchanged and adds that signed integer to the FP32 bit pattern.
    static constexpr float bias=12582912.f;
    float v[8]={bias,bias,bias,bias,bias,bias,bias,bias};

    __device__ __forceinline__ void add(uint2 a,uint2 b) {
        asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
            : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),
              "+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7])
            : "r"(a.x),"r"(a.y),"r"(b.x),"r"(b.y));
    }
};

// Lane bits 0,1,4 select one of eight channels. Swapping bits 0 and 1
// gives every lane an adjacent output pair in the accumulator.
__device__ __forceinline__ int pair() {
    return 4*(threadIdx.x>>4)+2*(threadIdx.x&1);
}

// A full warp covers 8 channels by 32 tokens. On short tails two
// octets share each channel, doubling the output width instead.
template<int active,class Bank>
struct Stripe {
    static constexpr int copies=32/active;
    unsigned low[2][2][copies],high[2][copies],even[2],odd[2];
    unsigned iq[8][copies];

    __device__ static __forceinline__ int first_token() {
        return 8*((threadIdx.x>>2)%(active/8));
    }

    template<int pitch>
    __device__ __forceinline__ void read(const Bank* w,int channel,int sb,int h) {
        const int lane=threadIdx.x, q=first_token()/8*copies;
        const int row=pair()+((lane>>1)&1);
        if constexpr (indexed_bank<Bank>) {
            const auto* start=w+channel*pitch+sb;
            #pragma unroll
            for (int j=0;j<8;++j)
                for (int k=0;k<copies;++k)
                    iq[j][k]=iq_codes(start[row*pitch],4*h+j/2,4*(j%2)+q+k);
            // Each 32-code IQ group feeds two consecutive 16-wide dots.
            #pragma unroll
            for (int j=0;j<2;++j) {
                auto scale=[&](int r) {
                    const auto& b=start[r*pitch];
                    const auto g=4*h+2*j;
                    return (unsigned(iq_scale(b,g))&255)*0x101u |
                           (unsigned(iq_scale(b,g+1))&255)*0x1010000u;
                };
                even[j]=scale(pair());
                odd[j]=scale(pair()+1);
            }
        } else if constexpr (std::is_same_v<Bank,Q6>) {
            const auto* start=w+channel*pitch+sb;
            const Q6Words src(start+row*pitch,sb);
            #pragma unroll
            for (int j=0;j<2;++j) {
                #pragma unroll
                for (int k=0;k<copies;++k) {
                    const int col=4*j+q+k;
                    low[0][j][k]=src[16*h+col];
                    low[1][j][k]=src[16*h+8+col];
                    high[j][k]=src[32+8*h+col];
                }
                even[j]=Q6Words(start+pair()*pitch,sb)[48+2*h+j];
                odd[j]=Q6Words(start+(pair()+1)*pitch,sb)[48+2*h+j];
            }
        } else {
            const int bank=((channel+row)/4)*pitch+sb, g=bank%8;
            const auto& tile=w[bank/8];
            auto load=[&](int p,int col) {
                const auto* words=reinterpret_cast<const uint4*>(tile.bits[g][p]);
                return transpose4(words[col],row%4);
            };
            #pragma unroll
            for (int j=0;j<2;++j) {
                #pragma unroll
                for (int k=0;k<copies;++k) {
                    const int col=4*j+q+k;
                    low[0][j][k]=load(2*h,col);
                    low[1][j][k]=load(2*h+1,col);
                    high[j][k]=load(4+h,col);
                }
                const auto s=reinterpret_cast<const uint4*>(tile.scales[g])[2*h+j];
                even[j]=transpose4(s,pair()%4);
                odd[j]=transpose4(s,pair()%4+1);
            }
        }
    }

    template<int limbs>
    __device__ __forceinline__ void apply(const uint4 (&x)[limbs][32][16],
                                            unsigned (&dots)[limbs][8],int2& scales) const {
        const int lane=threadIdx.x;
        const int token=first_token()+(lane&3)+4*(lane>>4);
        // Each scale contributes the same bias to all four tokens and
        // every digit. Sum it once for the pair of channels.
        #pragma unroll
        for (int j=0;j<2;++j) {
            scales.x=__dp4a(int(even[j]),0x01010101,scales.x);
            scales.y=__dp4a(int(odd[j]),0x01010101,scales.y);
        }
        #pragma unroll
        for (int j=0;j<8;++j) {
            uint2 w[copies];
            #pragma unroll
            for (int k=0;k<copies;++k) {
                if constexpr (indexed_bank<Bank>) w[k]=halves<128>(iq[j][k]^0x80808080u);
                else w[k]=halves<32>(q6x4::codes(low[(j/2)%2][j%2][k],high[j%2][k],j/2));
            }
            const int a=i8(even[j/4]>>(8*(j%4))),b=i8(odd[j/4]>>(8*(j%4)));
            uint2 weights[4];
            #pragma unroll
            for (int k=0;k<4;++k) {
                const int src=active==32 ? (lane&19)+4*k : (lane&27)+4*(k/2);
                const auto v=w[k%copies];
                weights[k]=make_uint2(__shfl_sync(~0u,v.x,src),__shfl_sync(~0u,v.y,src));
            }
            #pragma unroll
            for (int d=0;d<limbs;++d) {
                Fragment part;
                #pragma unroll
                for (int k=0;k<4;k+=2) {
                    const uint4 v=x[d][token][(2*j+k/2)^(lane&7)];
                    part.add(weights[k],make_uint2(v.x,v.y));
                    part.add(weights[k+1],make_uint2(v.z,v.w));
                }
                #pragma unroll
                for (int i=0;i<8;++i) dots[d][i]+=__float_as_uint(part.v[i])*((i&2)?b:a);
            }
        }
    }
};

template<int pitch,class Bank>
__device__ __forceinline__ float2 factors(const Bank* w,int channel,int sb) {
    const int row=channel+pair();
    if constexpr (!std::is_same_v<Bank,Tile>) {
        const auto* p=w+row*pitch+sb;
        return make_float2(block_gain(p[0]),block_gain(p[pitch]));
    } else {
        const int bank=row/4*pitch+sb;
        const auto* p=reinterpret_cast<const unsigned short*>(&w[bank/8].factors[bank%8])+row%4;
        return make_float2(__half2float(__ushort_as_half(p[0])),__half2float(__ushort_as_half(p[1])));
    }
}

template<int K,int N,int W,int limbs,class Bank>
__device__ __forceinline__ void grouped(
    const Bank* weights,const Tile* up,const Codes<limbs>* x,const float* scales,float* y,
    const int* offsets,const int* order,const int* slots,bool activate,int slot_stride) {
    constexpr int rows=2048*512/K, pitch=K/256;
    constexpr bool native=!std::is_same_v<Bank,Tile>, fused=!native && K==2048;
    constexpr int span=fused ? W/2 : W;
    static_assert(W==8 && (N==32 || N==64));
    const int lane=threadIdx.x,warp=threadIdx.y;
    const int e=bucket<true,N>(offsets,blockIdx.y);
    const int first=offsets[e]+N*(int(blockIdx.y)-e-offsets[e]/N);
    const int count=min(N,offsets[e+1]-first);
    const int slot=native && slots ? slots[e] : e;
    if (count<=0 || slot<0) return;
    if constexpr (fused) if (warp>=span) weights=up;
    if constexpr (indexed_bank<Bank>)
        weights=reinterpret_cast<const Bank*>(reinterpret_cast<const char*>(weights)+size_t(slot)*slot_stride);

    // Alternate K halves for two digits. A third digit needs the same
    // panel twice to stay within the 48 KiB static shared memory limit.
    constexpr int stages=limbs==2 ? 2 : 1;
    __shared__ uint4 panel[stages][limbs][32][16];
    // Three-digit split projections spill the eight running sums across
    // K blocks. Use the spare 8 KiB here, with two bank-aligned planes.
    constexpr bool stage_sums=limbs==3 && !fused;
    [[maybe_unused]] __shared__ float4 partial[2][W][32];
    __shared__ int ids[32];
    // The next block can begin staging while other warps fold this one.
    __shared__ float gain[2][32];
    auto tile=[&](auto height,int t) {
        constexpr int active=decltype(height)::value;
        using Strip=Stripe<active,Bank>;
        const int packet=active==32 ? warp%span : 2*(warp%span)+((lane>>3)&1);
        const int row=8*(span*blockIdx.x+packet);
        const int channel=(indexed_bank<Bank> ? 0 : slot*rows)+row;
        const int valid=min(32,count-t);
        if (!warp && lane<active) ids[lane]=order[first+t+min(lane,valid-1)];
        __syncthreads();
        constexpr int copies=active/(2*W);
        const int start=2*warp+lane/16;
        int base[copies];
        #pragma unroll
        for (int j=0;j<copies;++j) {
            const int r=start+j*2*W;
            base[j]=(K==2048 ? ids[r]/8 : first+t+min(r,valid-1))*pitch;
        }
        alignas(16) float sum[8]={};
        [[maybe_unused]] auto* packed=reinterpret_cast<float4*>(sum);
        #pragma unroll 1
        for (int sb=0;sb<pitch;++sb) {
            unsigned dots[limbs][8]={};
            int2 total{};
            const float2 factor=factors<pitch>(weights,channel,sb);
            #pragma unroll 1
            for (int h=0;h<2;++h) {
                Strip stripe;
                stripe.template read<pitch>(weights,channel,sb,h);
                #pragma unroll
                for (int j=0;j<copies;++j) {
                    const int r=start+j*2*W,index=base[j]+sb;
                    if (!(lane&15) && !h) gain[sb%2][r]=scales[scale_pitch<Bank>*index];
                    // Each half-warp stages one row in eight-value groups.
                    // XOR the group with the reader's low three lane bits.
                    const int bank=(r&3)+4*((r>>3)&1);
                    #pragma unroll
                    for (int d=0;d<limbs;++d) {
                        const auto* p=reinterpret_cast<const uint2*>(x[index].x[d]);
                        const uint2 v=p[16*h+lane%16];
                        const uint2 a=halves<128>(v.x^0x80808080u), b=halves<128>(v.y^0x80808080u);
                        panel[h%stages][d][r][(lane&15)^bank]=make_uint4(a.x,a.y,b.x,b.y);
                    }
                }
                __syncthreads();
                stripe.apply(panel[h%stages],dots,total);
                if constexpr (stages==1) __syncthreads();
            }
            if constexpr (stage_sums) {
                #pragma unroll
                for (int j=0;j<2;++j) packed[j]=sb ? partial[j][warp][lane] : float4{};
            }
            #pragma unroll
            for (int i=0;i<8;++i) {
                // Unsigned accumulation and bias removal both wrap modulo
                // 2^32. The unbiased 256-column result fits signed INT32.
                const unsigned bias=__float_as_uint(Fragment::bias)*((i&2)?total.y:total.x);
                float v=float(int(dots[limbs-1][i]-bias));
                #pragma unroll
                for (int d=limbs-2;d>=0;--d) v=fmaf(v,inverse_radix,float(int(dots[d][i]-bias)));
                const int token=Strip::first_token()+(lane&2)+(i&5);
                if constexpr (std::is_same_v<Bank,Q4>) {
                    const auto& b=weights[(channel+pair()+((i&2)>>1))*pitch+sb];
                    const int ix=(first+t+min(token,valid-1))*pitch+sb;
                    sum[i]+=affine_sum(b,scales+scale_pitch<Bank>*ix+1);
                }
                sum[i]=fmaf(v,((i&2)?factor.y:factor.x)*gain[sb%2][token],sum[i]);
            }
            if constexpr (stage_sums) if (sb+1<pitch) {
                #pragma unroll
                for (int j=0;j<2;++j) partial[j][warp][lane]=packed[j];
            }
        }
        // The input is exhausted. Reuse its first plane for the Up sums.
        [[maybe_unused]] auto* tmp=reinterpret_cast<float2*>(panel);
        if constexpr (fused) {
            if (warp>=span) {
                #pragma unroll
                for (int j=0;j<4;++j) {
                    const int i=(j&1)+4*(j/2);
                    tmp[((warp-span)*4+j)*32+lane]=make_float2(sum[i],sum[i+2]);
                }
            }
            __syncthreads();
        }
        if (warp<span) {
            #pragma unroll
            for (int j=0;j<4;++j) {
                const int i=(j&1)+4*(j/2);
                const int token=Strip::first_token()+(lane&2)+i;
                if (token>=valid) continue;
                auto* dst=reinterpret_cast<float2*>(y+ids[token]*rows+row+pair());
                float2 out=make_float2(sum[i],sum[i+2]);
                if constexpr (K==2048) if (fused || activate) {
                    const auto g=fused ? out : *dst;
                    const auto u=fused ? tmp[(warp*4+j)*32+lane] : out;
                    out.x=g.x*(1.f/(1.f+expf(-g.x)))*u.x;
                    out.y=g.y*(1.f/(1.f+expf(-g.y)))*u.y;
                }
                *dst=out;
            }
        }
    };
    #pragma unroll 1
    for (int t=0;t<count;t+=32) {
        if (count-t<=16) {
            // Even CTAs also produce their odd neighbor's channels.
            if (!(blockIdx.x&1)) tile(std::integral_constant<int,16>{},t);
            return;
        }
        tile(std::integral_constant<int,32>{},t);
        if constexpr (N==64) __syncthreads();
    }
}
} // namespace volta
