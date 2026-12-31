// An eight-row packet occupies exactly the original 8 x 256-value footprint.
// Rearrange indices by the lane that consumes a quartet. One uint4 load now
// supplies all 16 steps, with signs and scale tags still in their native bits.
static_assert(width==2560 && hidden==640 && experts==512);
template<Code C> struct Stripe;
template<> struct alignas(16) Stripe<Code::IQ2_S> {
    uint4 codes[16];
    uint2 signs[32];
    unsigned high[16];
    uint2 factors[8];
    __half d[8];
};
template<> struct alignas(16) Stripe<Code::IQ3_S> {
    uint4 codes[32];
    uint2 signs[32];
    unsigned short high[32];
    unsigned factors[8];
    __half d[8];
};
template<> struct alignas(16) Stripe<Code::IQ3_XXS> {
    uint4 codes[32];
    unsigned tags[8][8];
    __half d[8];
};

// A CTA owns all ten K-blocks for these eight rows. Its copy into shared
// storage lets it repack a permanent expert slot without a second bank.
template<Code C>
__global__ void make_stripes(Byte* data,std::size_t stride) {
    constexpr int bytes=block_bytes<C>, count=width/256, total=8*count*bytes;
    static_assert(sizeof(Stripe<C>)==8*bytes);
    constexpr bool two=C==Code::IQ2_S;
    constexpr bool xxs=C==Code::IQ3_XXS;
    __shared__ __align__(16) Byte raw[total];
    const int tid=threadIdx.x;
    data+=std::size_t(blockIdx.y)*stride+std::size_t(blockIdx.x)*total;
    for (int i=tid;i<total/16;i+=blockDim.x)
        reinterpret_cast<uint4*>(raw)[i]=reinterpret_cast<const uint4*>(data)[i];
    __syncthreads();
    const int row=(tid/4)%8,lane=tid%4;
    for (int k=tid/32;k<count;k+=blockDim.x/32) {
        const auto* p=raw+(row*count+k)*bytes;
        auto& dst=reinterpret_cast<Stripe<C>*>(data)[k];
        if (!lane) dst.d[row]=*reinterpret_cast<const __half*>(p);
        const int id=4*row+lane;
        if (!two || !(lane&1)) {
            uint4 codes{};
            auto* b=reinterpret_cast<Byte*>(&codes);
            #pragma unroll
            for (int j=0;j<16;++j) b[j]=p[2+((j*4+lane)>>(two ? 1 : 0))];
            dst.codes[id>>(two ? 1 : 0)]=codes;
        }
        if constexpr (xxs) {
            for (int j=lane;j<8;j+=4) {
                const auto* tag=p+66+4*j;
                dst.tags[j][row]=tag[0]|(tag[1]<<8)|(tag[2]<<16)|(unsigned(tag[3])<<24);
            }
        } else {
            unsigned hi=0;
            uint2 signs{};
            #pragma unroll
            for (int j=0;j<16;++j) {
                const auto mask=p[(two ? 34 : 74)+2*j+lane/2]>>(4*(lane&1));
                const auto bits=p[66+j/2]>>(4*(j%2)+(two ? lane&2 : lane));
                hi|=(bits&(two ? 3u : 1u))<<(j*(two ? 2 : 1));
                auto& tag=j<8 ? signs.x : signs.y;
                tag|=(mask&15u)<<(4*(j%8));
            }
            dst.signs[id]=signs;
            if constexpr (two) {
                if (!(lane&1)) dst.high[id/2]=hi;
                if (!lane) {
                    uint2 f{};
                    for (int j=0;j<8;++j) reinterpret_cast<Byte*>(&f)[j]=p[74+j];
                    dst.factors[row]=f;
                }
            } else {
                dst.high[id]=static_cast<unsigned short>(hi);
                if (!lane)
                    dst.factors[row]=p[106]|(p[107]<<8)|(p[108]<<16)|(unsigned(p[109])<<24);
            }
        }
    }
}

template<Code C,int count,bool sparse=false,bool panel=false,bool grouped=false>
__device__ __forceinline__ void strip_dot(const Tables* t,const Route& route,const float4* x,float* dest,
                                          int offset=0,int start=0) {
    constexpr bool two=C==Code::IQ2_S,xxs=C==Code::IQ3_XXS;
    const int lane=threadIdx.x&3,up=panel ? 0 : threadIdx.x>>2;
    const int row=panel ? blockIdx.x*32+threadIdx.x/4 : blockIdx.x*blockDim.y+threadIdx.y;
    const int r=row%8,id=4*r+lane;
    const auto* slot=reinterpret_cast<const Stripe<C>*>(route.slot+offset);
    const auto* matrix=slot+(row/8+up*(hidden/8))*(width/256);
    const auto* codebook=reinterpret_cast<const unsigned*>(two ? t->iq2s : xxs ? t->iq3xxs : t->iq3s);
    const int first=panel || grouped ? route.pick[start]/active : blockIdx.y/active;
    const auto* data=x+first*(width/4);
    const int step=(sparse || panel || grouped) && count==2 ? int(route.pick[start+1]/active)-first : 1;
    float sum[count][4]{};
    #pragma unroll 1
    for (int b=0;b<width/256;++b) {
        const auto& p=matrix[b];
        const auto d=__half2float(p.d[r])*(two ? .125f : xxs ? .25f : 1.f);
        const auto words=p.codes[two ? id/2 : id];
        [[maybe_unused]] uint2 masks{}, factors{};
        [[maybe_unused]] unsigned hi=0;
        if constexpr (!xxs) {
            masks=p.signs[id];
            hi=p.high[two ? id/2 : id];
            if constexpr (two) factors=p.factors[r];
            else factors.x=p.factors[r];
        }
        #pragma unroll
        for (int i=0;i<16;++i) {
            const unsigned key=((i<4 ? words.x : i<8 ? words.y : i<12 ? words.z : words.w)>>(8*(i%4)))&255;
            unsigned signs,word,s;
            if constexpr (xxs) {
                const auto tag=p.tags[i/2][r];
                const unsigned bits=(tag>>(7*(2*(i%2)+lane/2)))&127;
                signs=(bits+128*(__popc(bits)&1))>>(4*(lane&1));
                s=tag>>28;
                word=__ldg(codebook+key);
            } else {
                s=two ? ((i<8 ? factors.x : factors.y)>>(4*(i%8)))&15 : (factors.x>>(4*(i/2)))&15;
                const int high=(hi>>(i*(two ? 2 : 1)))&(two ? 3 : 1);
                const int index=key+256*high;
                word=__ldg(codebook+(two ? index*2+(lane&1) : index));
                signs=(i<8 ? masks.x : masks.y)>>(4*(i%8));
            }
            const float gain=d*(1+2*int(s));
            const auto* input=data+b*64+lane+4*i;
            // All three GGUF IQ tables have unsigned magnitudes <= 62.
            iq_add<true>(sum,input,word,gain,signs,step);
        }
    }
    #pragma unroll
    for (int t=0;t<count;++t) {
        const float f=reduce_four(sum[t]);
        if constexpr (panel) {
            if (!lane) dest[(route.first+t)*hidden+row]=f;
        } else {
            const float u=__shfl_down_sync(0xffffffffu,f,4,8);
            if (!threadIdx.x) {
                const int token=grouped ? route.first+start+t : route.pick[t];
                dest[token*hidden+row]=f*(1.f/(1.f+expf(-f)))*u;
            }
        }
    }
}

// In short appends most experts see one or two rows. Gate and Up
// read the same vector, then store the activated product once in the
// compact row order consumed by Down. No intermediate panel or scatter.
template<Code C>
__global__ void short_gate(const Tables* t,const Route* routes,const GroupShape* shape,
                           const float4* x,float* dest) {
    const auto counts=*shape;
    if (blockIdx.y>=counts.wide*4+counts.half*2+counts.tail) return;
    const auto& r=routes[blockIdx.y];
    int j=0;
    for (;j+1<r.count;j+=2) strip_dot<C,2,false,false,true>(t,r,x,dest,0,j);
    if (j<r.count) strip_dot<C,1,false,false,true>(t,r,x,dest,0,j);
}

template<Code C,bool triple=false>
__global__ void strip_gate(const Tables* t,const Route* routes,const float4* x,float* dest) {
    const auto& route=routes[blockIdx.y];
    if (route.count==1) strip_dot<C,1>(t,route,x,dest);
    if (route.count==2) strip_dot<C,2,triple>(t,route,x,dest);
    if constexpr (triple) if (route.count==3) strip_dot<C,3>(t,route,x,dest);
}

// Read one FP32 quartet from a resident eight-row packet. The prefill
// panel starts on a 32-row boundary. No row in this view can wrap it.
template<Code C>
__device__ __forceinline__ void strip_decode(const Tables& tables,const Byte* panel,
                                              int row,int k,float (&out)[4]) {
    constexpr bool two=C==Code::IQ2_S, xxs=C==Code::IQ3_XXS;
    const int lane=k%16/4, r=row%8, i=k%256/16;
    const int id=4*r+lane;
    const auto& p=reinterpret_cast<const Stripe<C>*>(panel)[row/8*(width/256)+k/256];
    const auto* bytes=reinterpret_cast<const Byte*>(p.codes+(two ? id/2 : id));
    const auto* codebook=reinterpret_cast<const unsigned*>(two ? tables.iq2s : xxs ? tables.iq3xxs : tables.iq3s);
    const int lo=bytes[i];
    unsigned signs,word,scale_id;
    if constexpr (xxs) {
        const unsigned tag=p.tags[i/2][r];
        const auto bits=(tag>>(7*(2*(i%2)+lane/2)))&127;
        signs=(bits+128*(__popc(bits)&1))>>(4*(lane&1));
        scale_id=tag>>28;
        word=__ldg(codebook+lo);
    } else {
        const auto* factors=reinterpret_cast<const Byte*>(p.factors+r);
        scale_id=nibble(factors,two ? i : i/2);
        const int hi=(p.high[two ? id/2 : id]>>(i*(two ? 2 : 1)))&(two ? 3 : 1);
        const int index=lo+256*hi;
        word=__ldg(codebook+(two ? index*2+(lane&1) : index));
        signs=nibble(reinterpret_cast<const Byte*>(p.signs+id),i);
    }
    const float d=__half2float(p.d[r])*(two ? .125f : xxs ? .25f : 1.f);
    const float gain=d*(1+2*int(scale_id));
    #pragma unroll
    for (int j=0;j<4;++j)
        out[j]=signed_value(gain*float((word>>(8*j))&255),signs,j);
}
