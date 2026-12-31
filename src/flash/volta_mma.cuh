#pragma once

// Volta executes four independent 8x8 products per warp. Reuse the same
// resident stripes, packets and two-term activation encoding as iq_mma.
namespace volta_mma {

constexpr int warps=8;

#if __CUDA_ARCH__ == 700
struct Fragment {
    float v[8];

    __device__ __forceinline__ void add(uint2 w,unsigned x,unsigned y) {
        asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
            : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),
              "+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7])
            : "r"(w.x),"r"(w.y),"r"(x),"r"(y));
    }
};

struct Partial {
    Fragment hi,lo;

    __device__ __forceinline__ void fold(Fragment& sum,float2 d) const {
        #pragma unroll
        for (int i=0;i<8;++i) {
            const float v=fmaf(lo.v[i],1.f/iq_mma::residual,hi.v[i]);
            sum.v[i]=fmaf(v,(i&2) ? d.y : d.x,sum.v[i]);
        }
    }
};

// The four octets are selected by lane bits 2 and 3. Inside each, bits
// 0,1,4 select an A row and a B column. Swap the low two A row bits so
// the two output channels of an FP32 accumulator form an aligned pair.
__device__ __forceinline__ int channel_pair() {
    const int lane=threadIdx.x;
    return (lane>>4)*4+2*(lane&1);
}

template<int rows>
struct Layout {
    static_assert(rows==32 || rows==16);
    static constexpr int outputs=rows/16;

    // In a full tile each octet owns eight tokens and computes both
    // projections. In a half tile bit 3 selects the projection instead.
    __device__ static __forceinline__ int packet(int j) {
        return rows==32 ? j : (threadIdx.x>>3)&1;
    }
    __device__ static __forceinline__ int quartet(int j) {
        return rows==32 ? (threadIdx.x>>2)&3 : ((threadIdx.x>>1)&2)+j;
    }
    __device__ static __forceinline__ int first() {
        return ((threadIdx.x>>2)%(rows/8))*8;
    }
    __device__ static __forceinline__ int token(int i) {
        return first()+(threadIdx.x&2)+(i&5);
    }

    // Decode each quartet of K16 once per warp. Broadcast it to all
    // token octets in K order, keeping that order identical on tails.
    __device__ static __forceinline__ void apply(const uint4* x,int step,
            const uint2 (&w)[2],Partial (&part)[outputs]) {
        const int lane=threadIdx.x;
        #pragma unroll
        for (int k=0;k<4;++k) {
            const uint4 a=x[(step*4+k)^(lane&7)];
            const int src=rows==32 ? (lane&19)+k*4 : (lane&27)+(k/2)*4;
            #pragma unroll
            for (int j=0;j<outputs;++j) {
                const auto u=w[rows==32 ? j : k%2];
                const auto b=make_uint2(__shfl_sync(0xffffffffu,u.x,src),
                                        __shfl_sync(0xffffffffu,u.y,src));
                part[j].hi.add(b,a.x,a.y);
                part[j].lo.add(b,a.z,a.w);
            }
        }
    }
};

template<int rows>
struct Panel {
    uint4 data[rows][32];

    __device__ __forceinline__ const uint4* input() const {
        const int lane=threadIdx.x;
        return data[Layout<rows>::first()+(lane&3)+(lane>>4)*4];
    }
};

template<int rows>
struct Reader {
    int base[rows/warps];

    template<int cols>
    __device__ __forceinline__ void set(const Route* group,int valid) {
        #pragma unroll
        for (int j=0;j<rows/warps;++j) {
            const int i=min(int(threadIdx.y)+j*warps,valid-1);
            const int src=cols==width ? group[i/8].pick[i%8]/active : group->first+i;
            base[j]=src*(cols/4);
        }
    }

    __device__ __forceinline__ void stage(Panel<rows>& p,const uint4* x,int step) const {
        const int lane=threadIdx.x;
        #pragma unroll
        for (int j=0;j<rows/warps;++j) {
            const int row=threadIdx.y+j*warps;
            // Consecutive lanes later read different rows at the same K.
            const int bank=(row&3)+4*(j&1);
            p.data[row][lane^bank]=x[base[j]+step*32+lane];
        }
    }
};

template<Code C>
struct StripeReader {
    static constexpr bool two=C==Code::IQ2_S;
    uint4 codes;
    uint2 signs,tags;
    unsigned high;

    __device__ __forceinline__ void load(const Stripe<C>& p,int row,int q) {
        const int id=row*4+q,index=two ? id/2 : id;
        codes=__ldg(p.codes+index);
        if constexpr (C!=Code::IQ3_XXS) {
            high=__ldg(p.high+index);
            signs=__ldg(p.signs+id);
            if constexpr (two) tags=__ldg(p.factors+row);
            else tags.x=__ldg(p.factors+row);
        }
    }

    __device__ __forceinline__ uint2 decode(const Stripe<C>& p,int row,int q,int i,
                                            const unsigned* grid,const uint2* factors) const {
        const unsigned low=(iq_mma::group_word(codes,i/4)>>(8*(i%4)))&255u;
        unsigned index,mask,tag;
        if constexpr (C==Code::IQ3_XXS) {
            const auto t=__ldg(p.tags[i/2]+row);
            const auto s=(t>>(7*(2*(i%2)+q/2)))&127u;
            mask=(s+128*(__popc(s)&1))>>(4*(q&1));
            tag=t>>28;
            index=low;
        } else {
            const auto hi=(high>>(i*(two ? 2 : 1)))&(two ? 3u : 1u);
            const auto key=low+256*hi;
            index=two ? 2*key+(q&1) : key;
            mask=(i<8 ? signs.x : signs.y)>>(4*(i%8));
            if constexpr (two) tag=(i<8 ? tags.x : tags.y)>>(4*(i%8));
            else tag=tags.x>>(4*(i/2));
        }
        return iq_mma::integer_weights(grid[index],factors[(tag&15u)*16+(mask&15u)]);
    }
};
#endif

template<Code C,int rows>
__global__ void __launch_bounds__(warps*32,2) gate_up(
        const Tables* tables,const Route* routes,const GroupShape* shape,
        const uint4* x,const float* scales,float* hidden_out) {
#if __CUDA_ARCH__ == 700
    using L=Layout<rows>;
    int valid;
    const auto* group=group_at<rows>(routes,*shape,false,valid);
    if (!group) return;
    const int lane=threadIdx.x,tid=threadIdx.y*32+lane;
    const int packet=blockIdx.x*warps+threadIdx.y;
    const int pair=channel_pair(),row=pair+((lane>>1)&1);
    const auto* w=reinterpret_cast<const Stripe<C>*>(group->slot)+packet*(width/256);
    constexpr int pitch=(hidden/8)*(width/256);
    constexpr int words=C==Code::IQ2_S ? 2048 : C==Code::IQ3_S ? 512 : 256;
    const auto* src=reinterpret_cast<const unsigned*>(C==Code::IQ2_S ? tables->iq2s :
                                          C==Code::IQ3_S ? tables->iq3s : tables->iq3xxs);
    __shared__ unsigned grid[words];
    __shared__ uint2 factors[256];
    __shared__ Panel<rows> tile[2];
    #pragma unroll
    for (int i=tid;i<words;i+=warps*32) grid[i]=__ldg(src+i);
    factors[tid]=iq_mma::signed_factors(tid);
    Reader<rows> reader;
    reader.template set<width>(group,valid);
    reader.stage(tile[0],x,0);
    Fragment sum[2]{};
    #pragma unroll 1
    for (int b=0;b<width/256;++b) {
        StripeReader<C> code[2];
        #pragma unroll
        for (int j=0;j<2;++j) code[j].load(w[b+L::packet(j)*pitch],row,L::quartet(j));
        Partial part[L::outputs]{};
        #pragma unroll
        for (int h=0;h<2;++h) {
            __syncthreads();
            if (2*b+h+1<width/128) reader.stage(tile[1-h],x,2*b+h+1);
            #pragma unroll
            for (int i=0;i<8;++i) {
                uint2 a[2];
                #pragma unroll
                for (int j=0;j<2;++j)
                    a[j]=code[j].decode(w[b+L::packet(j)*pitch],row,L::quartet(j),h*8+i,grid,factors);
                L::apply(tile[h].input(),i,a,part);
            }
        }
        constexpr float factor=C==Code::IQ2_S ? .125f : C==Code::IQ3_XXS ? .25f : 1.f;
        #pragma unroll
        for (int j=0;j<L::outputs;++j) {
            const auto* d=w[b+L::packet(j)*pitch].d+pair;
            part[j].fold(sum[j],make_float2(factor*__half2float(d[0]),factor*__half2float(d[1])));
        }
    }
    if constexpr (rows==16) {
        #pragma unroll
        for (int i=0;i<8;++i) sum[1].v[i]=__shfl_xor_sync(0xffffffffu,sum[0].v[i],8);
        if (lane&8) return;
    }
    #pragma unroll
    for (int i=0;i<8;++i) {
        if (i&2) continue;
        const int token=L::token(i);
        if (token>=valid) continue;
        const float d=scales[group[token/8].pick[token%8]/active];
        const float a=sum[0].v[i]*d,b=sum[0].v[i+2]*d;
        const auto y=make_float2(a*(1.f/(1.f+expf(-a)))*(sum[1].v[i]*d),
                                 b*(1.f/(1.f+expf(-b)))*(sum[1].v[i+2]*d));
        *reinterpret_cast<float2*>(hidden_out+(group->first+token)*hidden+packet*8+pair)=y;
    }
#endif
}

template<int rows>
__global__ void __launch_bounds__(warps*32,2) down(
        const Tables* tables,const Route* routes,const GroupShape* shape,int offset,
        const uint4* x,const float* scales,float* out) {
#if __CUDA_ARCH__ == 700
    using L=Layout<rows>;
    int valid;
    const auto* group=group_at<rows>(routes,*shape,false,valid);
    if (!group) return;
    const int lane=threadIdx.x,tid=threadIdx.y*32+lane;
    const int packet=(blockIdx.x*warps+threadIdx.y)*2;
    const int pair=channel_pair(),row=pair+((lane>>1)&1);
    const auto* w=reinterpret_cast<const DownPacket*>(group->slot+offset)+packet;
    __shared__ unsigned table[256];
    __shared__ Panel<rows> tile[2];
    table[tid]=iq_mma::bits(__floats2half2_rn(tables->iq4[tid&15],tables->iq4[tid>>4]));
    Reader<rows> reader;
    reader.template set<hidden>(group,valid);
    reader.stage(tile[0],x,0);
    Fragment sum[L::outputs]{};
    #pragma unroll 1
    for (int b=0;b<hidden/128;++b) {
        uint4 codes[2];
        uint2 d[L::outputs][2];
        #pragma unroll
        for (int j=0;j<2;++j)
            codes[j]=__ldg(w[L::packet(j)].codes[b]+row*4+L::quartet(j));
        #pragma unroll
        for (int j=0;j<L::outputs;++j) {
            const auto* p=w[L::packet(j)].scales[b]+pair;
            d[j][0]=__ldg(p);
            d[j][1]=__ldg(p+1);
        }
        __syncthreads();
        if (b+1<hidden/128) reader.stage(tile[1-(b&1)],x,b+1);
        #pragma unroll
        for (int i=0;i<4;++i) {
            Partial part[L::outputs]{};
            #pragma unroll
            for (int h=0;h<2;++h) {
                uint2 a[2];
                #pragma unroll
                for (int j=0;j<2;++j) {
                    const auto u=iq_mma::group_word(codes[j],i)>>(16*h);
                    a[j]=make_uint2(table[u&255],table[(u>>8)&255]);
                }
                L::apply(tile[b&1].input(),2*i+h,a,part);
            }
            #pragma unroll
            for (int j=0;j<L::outputs;++j)
                part[j].fold(sum[j],make_float2(down_d(d[j][0],i),down_d(d[j][1],i)));
        }
    }
    #pragma unroll
    for (int i=0;i<8;++i) {
        if (i&2) continue;
        const int token=L::token(i);
        if (token>=valid) continue;
        const auto& r=group[token/8];
        const float gain=scales[group->first+token]*r.gain[token%8];
        auto* dest=out+r.pick[token%8]*width+packet*8+pair;
        #pragma unroll
        for (int j=0;j<L::outputs;++j)
            *reinterpret_cast<float2*>(dest+L::packet(j)*8)=
                make_float2(gain*sum[j].v[i],gain*sum[j].v[i+2]);
    }
#endif
}

void gate(cudaStream_t s,const Tables* t,Code c,const float* x,float* hidden_out,
          float* scratch,int count,RouteBatch batch) {
    auto* packed=reinterpret_cast<uint4*>(scratch);
    iq_mma::encode<width><<<count/active,128,0,s>>>(reinterpret_cast<const float4*>(x),packed,batch.row_scales);
    constexpr int panels=hidden/(8*warps);
    const dim3 threads(32,warps);
    // The 16-row launch absorbs both paired and single tail descriptors.
    const auto tiles=iq_mma::small_tiles(count);
    auto submit=[&](auto tag) {
        constexpr auto code=decltype(tag)::value;
        gate_up<code,32><<<dim3(panels,count/32),threads,0,s>>>
            (t,batch.data,batch.device,packed,batch.row_scales,hidden_out);
        gate_up<code,16><<<dim3(panels,tiles.half+tiles.narrow),threads,0,s>>>
            (t,batch.data,batch.device,packed,batch.row_scales,hidden_out);
    };
    if (c==Code::IQ2_S) submit(std::integral_constant<Code,Code::IQ2_S>{});
    else if (c==Code::IQ3_S) submit(std::integral_constant<Code,Code::IQ3_S>{});
    else submit(std::integral_constant<Code,Code::IQ3_XXS>{});
}

void project_down(cudaStream_t s,const Tables* t,Code,int offset,const float* h,float* scratch,
                  float* y,int count,RouteBatch batch) {
    auto* packed=reinterpret_cast<uint4*>(scratch);
    iq_mma::encode<hidden><<<count,160,0,s>>>(reinterpret_cast<const float4*>(h),packed,batch.row_scales);
    constexpr int panels=width/(16*warps);
    const dim3 threads(32,warps);
    const auto tiles=iq_mma::small_tiles(count);
    down<32><<<dim3(panels,count/32),threads,0,s>>>
        (t,batch.data,batch.device,offset,packed,batch.row_scales,y);
    down<16><<<dim3(panels,tiles.half+tiles.narrow),threads,0,s>>>
        (t,batch.data,batch.device,offset,packed,batch.row_scales,y);
}

} // namespace volta_mma
