#pragma once

// Experimental SM80+ prefill path for the resident Flash IQ stripes.
// Scale the exact integer weights *after* each block dot. Activations are
// encoded once per row, then shared by all channels and routed experts.
namespace iq_mma {

constexpr int warps=8;
constexpr float residual=2048.f;

__device__ __forceinline__ unsigned bits(__half2 x) {
    const __half2_raw r=x;
    return unsigned(r.x)|(unsigned(r.y)<<16);
}

__device__ __forceinline__ uint2 split(float a,float b) {
    const __half2 high=__floats2half2_rn(a,b);
    const auto h=__half22float2(high);
    return make_uint2(bits(high),bits(__floats2half2_rn((a-h.x)*residual,(b-h.y)*residual)));
}

// A power-of-two scale puts the largest value near 128. The high term
// and the boosted residual both fit in FP16, even for large hidden rows.
template<int k>
__global__ void encode(const float4* x,uint4* dst,float* scales) {
    constexpr int threads=k==width ? 128 : 160;
    constexpr int count=k/(4*threads);
    static_assert(k==4*threads*count);
    const int row=blockIdx.x,t=threadIdx.x;
    const int first=row*(k/4)+t;
    float4 v[count];
    float peak=0.f;
    #pragma unroll
    for (int i=0;i<count;++i) {
        const auto a=v[i]=x[first+i*threads];
        peak=fmaxf(peak,fmaxf(fmaxf(fabsf(a.x),fabsf(a.y)),fmaxf(fabsf(a.z),fabsf(a.w))));
    }
    #pragma unroll
    for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_down_sync(0xffffffffu,peak,d));
    __shared__ float maxima[threads/32];
    if (!(t%32)) maxima[t/32]=peak;
    __syncthreads();
    #pragma unroll
    for (int i=0;i<threads/32;++i) peak=fmaxf(peak,maxima[i]);
    const int shift=min(126,134-int(__float_as_uint(peak)>>23));
    const float scale=__uint_as_float((127+shift)<<23);
    if (!t) scales[row]=__uint_as_float((127-shift)<<23);
    #pragma unroll
    for (int i=0;i<count;++i) {
        const auto a=split(v[i].x*scale,v[i].y*scale);
        const auto b=split(v[i].z*scale,v[i].w*scale);
        dst[first+i*threads]=make_uint4(a.x,b.x,a.y,b.y);
    }
}

#if __CUDA_ARCH__ >= 800
template<int rows>
struct Panel {
    uint4 data[rows][32];
};

template<int rows>
struct Reader {
    static_assert(rows==8 || rows==16 || rows==32);
    int base[rows/warps];

    template<int k>
    __device__ __forceinline__ void set(const Route* group,int valid) {
        if constexpr (rows==8) if (int(threadIdx.y)>=valid) {
            base[0]=-1;
            return;
        }
        #pragma unroll
        for (int j=0;j<rows/warps;++j) {
            const int i=min(int(threadIdx.y)+j*warps,valid-1);
            const int src=k==width ? group[i/8].pick[i%8]/active : group->first+i;
            base[j]=src*(k/4);
        }
    }

    // One warp copies 128 consecutive columns. XOR the second group
    // of four vectors into odd rows to avoid a two-way bank conflict.
    __device__ __forceinline__ void stage(Panel<rows>& p,const uint4* x,int step) const {
        const int lane=threadIdx.x;
        #pragma unroll
        for (int j=0;j<rows/warps;++j) {
            const int row=threadIdx.y+j*warps;
            auto* dst=&p.data[row][lane^((row&1)*4)];
            // An unused warp owns this row in both buffers for the whole
            // dot. Initialize each once instead of repeating the last input.
            if constexpr (rows==8) if (base[0]<0) {
                if (step<2) *dst=make_uint4(0,0,0,0);
                return;
            }
            const auto* src=x+base[j]+step*32+lane;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
                         "r"(unsigned(__cvta_generic_to_shared(dst))),"l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};

__device__ __forceinline__ void ready() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

// Keep Gate and Up in the two halves of A. The high and low B
// fragments now come straight from one 128-bit shared-memory load.
__device__ __forceinline__ void dot(float4& y,uint2 a,uint2 b,unsigned x,unsigned z) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(y.x),"+f"(y.y),"+f"(y.z),"+f"(y.w)
        : "r"(a.x),"r"(b.x),"r"(a.y),"r"(b.y),"r"(x),"r"(z));
}

struct Partial {
    float4 hi,lo;

    __device__ __forceinline__ void add(uint2 a,uint2 b,uint4 x) {
        dot(hi,a,b,x.x,x.y);
        dot(lo,a,b,x.z,x.w);
    }

    __device__ __forceinline__ void fold(float4& total,float2 d) const {
        total.x=fmaf(fmaf(lo.x,1.f/residual,hi.x),d.x,total.x);
        total.y=fmaf(fmaf(lo.y,1.f/residual,hi.y),d.x,total.y);
        total.z=fmaf(fmaf(lo.z,1.f/residual,hi.z),d.y,total.z);
        total.w=fmaf(fmaf(lo.w,1.f/residual,hi.w),d.y,total.w);
    }
};

// Both operands permute each K16 identically: the first two values of
// each quartet occupy K0..7 and the remaining two occupy K8..15.
template<int rows>
__device__ __forceinline__ void apply(const Panel<rows>& p,int step,uint2 a,uint2 b,
                                       Partial (&sum)[rows/8]) {
    const int lane=threadIdx.x,row=lane/4,k=(4*step+lane%4)^((row&1)*4);
    #pragma unroll
    for (int i=0;i<rows/8;++i) sum[i].add(a,b,p.data[8*i+row][k]);
}

#endif

#if __CUDA_ARCH__ >= 700
__device__ __forceinline__ unsigned group_word(uint4 v,int i) {
    return i==0 ? v.x : i==1 ? v.y : i==2 ? v.z : v.w;
}

// A single signed factor table covers all 16 scale tags and sign
// nibbles. Each lane builds one entry before the first tile barrier.
__device__ __forceinline__ uint2 signed_factors(int i) {
    const float s=float(1+2*(i/16));
    return make_uint2(bits(__floats2half2_rn(i&1 ? -s : s,i&2 ? -s : s)),
                      bits(__floats2half2_rn(i&4 ? -s : s,i&8 ? -s : s)));
}

// Byte magnitudes become 1024+q exactly. All signed products of a
// magnitude and the odd scale tag fit exactly in FP16 (62*31 < 2048).
__device__ __forceinline__ unsigned scaled(unsigned q,unsigned factor) {
    unsigned values;
    asm("sub.f16x2 %0,%1,%2;" : "=r"(values) : "r"(q),"r"(0x64006400u));
    asm("mul.f16x2 %0,%1,%2;" : "=r"(values) : "r"(values),"r"(factor));
    return values;
}

__device__ __forceinline__ uint2 integer_weights(unsigned word,uint2 factors) {
    return make_uint2(scaled(__byte_perm(word,0x64646464u,0x4140u),factors.x),
                      scaled(__byte_perm(word,0x64646464u,0x4342u),factors.y));
}

#endif

#if __CUDA_ARCH__ >= 800
template<Code C>
__device__ __forceinline__ uint2 unpack(const Stripe<C>& p,uint4 codes,const unsigned* grid,
                                        const uint2* factors,int i) {
    constexpr bool two=C==Code::IQ2_S;
    const int id=threadIdx.x,r=id/4;
    const int index=two ? id/2 : id;
    const unsigned low=(group_word(codes,i/4)>>(8*(i%4)))&255u;
    if constexpr (C==Code::IQ3_XXS) {
        const unsigned tag=p.tags[i/2][r];
        const unsigned q=(tag>>(7*(2*(i%2)+(id%4)/2)))&127u;
        const unsigned signs=(q+128*(__popc(q)&1))>>(4*(id&1));
        return integer_weights(__ldg(grid+low),factors[(tag>>28)*16+(signs&15u)]);
    } else {
        const auto high=(p.high[index]>>(i*(two ? 2 : 1)))&(two ? 3u : 1u);
        const auto key=low+256*high;
        const auto word=__ldg(grid+(two ? key*2+(id&1) : key));
        const auto mask=p.signs[id];
        const unsigned signs=(i<8 ? mask.x : mask.y)>>(4*(i%8));
        unsigned tag;
        if constexpr (two) {
            const auto f=p.factors[r];
            tag=(i<8 ? f.x : f.y)>>(4*(i%8));
        } else tag=p.factors[r]>>(4*(i/2));
        return integer_weights(word,factors[(tag&15u)*16+(signs&15u)]);
    }
}

template<Code C>
__device__ __forceinline__ float block_scale(const Stripe<C>& p) {
    constexpr float factor=C==Code::IQ2_S ? .125f : C==Code::IQ3_XXS ? .25f : 1.f;
    return factor*__half2float(p.d[threadIdx.x/4]);
}

// IQ4_XS has no separate sign plane. Consume the original 136-byte
// blocks directly. Two contiguous K16 operations use the two nibbles
// of each byte, with an independent signed gain per K32.
__device__ __forceinline__ uint2 xs_values(const unsigned* table,unsigned word) {
    word&=0x0f0f0f0fu;
    word|=word>>4;
    return make_uint2(table[word&255],table[(word>>16)&255]);
}

__device__ __forceinline__ float xs_gain(const Byte* p,int g) {
    const int m=nibble(p+4,g)+16*((p[2+g/4]>>(g%4*2))&3)-32;
    return scale(p)*m;
}

template<int rows>
__device__ __forceinline__ void xs_dot(const Tables* tables,const Byte* slot,int packet,
        Panel<rows> (&tile)[2],const Reader<rows>& reader,const uint4* x,float4 (&sum)[rows/8]) {
    const int lane=threadIdx.x,tid=threadIdx.y*32+lane;
    constexpr int bytes=block_bytes<Code::IQ4_XS>,stride=width/256*bytes;
    const auto* w=slot+(packet*8+lane/4)*stride;
    __shared__ unsigned table[256];
    table[tid]=bits(__floats2half2_rn(tables->iq4[tid&15],tables->iq4[tid>>4]));
    #pragma unroll 1
    for (int b=0;b<width/256;++b) {
        const auto* a=w+bytes*b;
        const auto* c=a+hidden*stride;
        #pragma unroll
        for (int h=0;h<2;++h) {
            ready();
            if (2*b+h+1<width/128) reader.stage(tile[1-h],x,2*b+h+1);
            #pragma unroll
            for (int j=0;j<4;++j) {
                const int g=h*4+j,i=g*4+lane%4;
                const auto u=__ldg(reinterpret_cast<const unsigned*>(a+8)+i);
                const auto v=__ldg(reinterpret_cast<const unsigned*>(c+8)+i);
                Partial part[rows/8]{};
                apply(tile[h],2*j,xs_values(table,u),xs_values(table,v),part);
                apply(tile[h],2*j+1,xs_values(table,u>>4),xs_values(table,v>>4),part);
                const auto d=make_float2(xs_gain(a,g),xs_gain(c,g));
                #pragma unroll
                for (int r=0;r<rows/8;++r) part[r].fold(sum[r],d);
            }
        }
    }
}

template<Code C,int rows>
__device__ __forceinline__ void stripe_dot(const Tables* tables,const Byte* slot,int packet,
        Panel<rows> (&tile)[2],const Reader<rows>& reader,const uint4* x,float4 (&sum)[rows/8]) {
    const int lane=threadIdx.x;
    const auto* w=reinterpret_cast<const Stripe<C>*>(slot)+packet*(width/256);
    const auto* grid=reinterpret_cast<const unsigned*>(C==Code::IQ2_S ? tables->iq2s :
                                               C==Code::IQ3_XXS ? tables->iq3xxs : tables->iq3s);
    __shared__ uint2 factors[256];
    const int tid=threadIdx.y*32+lane;
    factors[tid]=signed_factors(tid);
    #pragma unroll 1
    for (int b=0;b<width/256;++b) {
        const auto& gate=w[b];
        const auto& up=w[b+(hidden/8)*(width/256)];
        const int index=C==Code::IQ2_S ? lane/2 : lane;
        const auto gc=__ldg(gate.codes+index),uc=__ldg(up.codes+index);
        Partial part[rows/8]{};
        #pragma unroll
        for (int h=0;h<2;++h) {
            ready();
            if (2*b+h+1<width/128) reader.stage(tile[1-h],x,2*b+h+1);
            #pragma unroll
            for (int j=0;j<8;++j) {
                const int k=8*h+j;
                apply(tile[h],j,unpack(gate,gc,grid,factors,k),unpack(up,uc,grid,factors,k),part);
            }
        }
        const auto d=make_float2(block_scale(gate),block_scale(up));
        #pragma unroll
        for (int i=0;i<rows/8;++i) part[i].fold(sum[i],d);
    }
}

__device__ __forceinline__ float activate(float gate,float up,float scale) {
    gate*=scale;
    return gate*(1.f/(1.f+expf(-gate)))*(up*scale);
}
#endif

// One warp keeps eight Gate and eight Up channels. After every 256
// columns the per-channel GGUF factors multiply the corrected dots.
template<Code C,int rows>
__global__ void __launch_bounds__(warps*32,2) gate_up(
        const Tables* tables,const Route* routes,const GroupShape* shape,
        const uint4* x,const float* scales,float* hidden_out,bool split=false) {
#if __CUDA_ARCH__ >= 800
    int valid;
    const Route* group=group_at<rows>(routes,*shape,split,valid);
    if (!group) return;
    const int lane=threadIdx.x,packet=blockIdx.x*warps+threadIdx.y;
    float4 sum[rows/8]{};
    __shared__ Panel<rows> tile[2];
    Reader<rows> reader;
    reader.template set<width>(group,valid);
    reader.stage(tile[0],x,0);
    if constexpr (C==Code::IQ4_XS) xs_dot(tables,group->slot,packet,tile,reader,x,sum);
    else stripe_dot<C>(tables,group->slot,packet,tile,reader,x,sum);
    #pragma unroll
    for (int r=0;r<rows/8;++r) {
        #pragma unroll
        for (int j=0;j<2;++j) {
            const int row=2*(lane%4)+j,i=8*r+row;
            if (i>=valid) continue;
            const float scale=scales[group[r].pick[row]/active];
            const auto v=sum[r];
            hidden_out[(group->first+i)*hidden+packet*8+lane/4]=
                activate(j ? v.y : v.x,j ? v.w : v.z,scale);
        }
    }
#endif
}

#if __CUDA_ARCH__ >= 800
// Two IQ4_NL codes fit in one table index, already in K order.
__device__ __forceinline__ uint2 down_values(const unsigned* table,unsigned word) {
    return make_uint2(table[word&255],table[(word>>8)&255]);
}
template<int rows>
__device__ __forceinline__ void packet_dot(const Tables* tables,const Byte* slot,int packet,
        Panel<rows> (&tile)[2],const Reader<rows>& reader,const uint4* x,float4 (&sum)[rows/8]) {
    const int lane=threadIdx.x;
    const auto* w=reinterpret_cast<const DownPacket*>(slot)+packet;
    __shared__ unsigned table[256];
    const int tid=threadIdx.y*32+lane;
    table[tid]=bits(__floats2half2_rn(tables->iq4[tid&15],tables->iq4[tid>>4]));
    #pragma unroll 1
    for (int b=0;b<hidden/128;++b) {
        const auto a=w[0].codes[b][lane],c=w[1].codes[b][lane];
        const auto d0=w[0].scales[b][lane/4],d1=w[1].scales[b][lane/4];
        ready();
        if (b+1<hidden/128) reader.stage(tile[(b+1)&1],x,b+1);
        #pragma unroll
        for (int j=0;j<4;++j) {
            const auto u=group_word(a,j),v=group_word(c,j);
            Partial part[rows/8]{};
            apply(tile[b&1],2*j,down_values(table,u),down_values(table,v),part);
            apply(tile[b&1],2*j+1,down_values(table,u>>16),down_values(table,v>>16),part);
            const auto d=make_float2(down_d(d0,j),down_d(d1,j));
            #pragma unroll
            for (int i=0;i<rows/8;++i) part[i].fold(sum[i],d);
        }
    }
}

// Each Q2_0 byte is already a four-value fragment for one MMA lane.
// K64 owns a single scale. Decode two channels per iteration directly
// from the raw block, sharing the same activation tiles as IQ4_NL.
template<int rows>
__device__ __forceinline__ void q2_dot(const Byte* slot,int packet,
        Panel<rows> (&tile)[2],const Reader<rows>& reader,const uint4* x,float4 (&sum)[rows/8]) {
    const int lane=threadIdx.x,t=threadIdx.y*32+lane;
    constexpr int bytes=block_bytes<Code::Q2>,stride=hidden/64*bytes;
    const auto* w=slot+(packet*8+lane/4)*stride;
    __shared__ uint2 table[256];
    table[t]=make_uint2(bits(__floats2half2_rn((t&3)-1,((t>>2)&3)-1)),
                        bits(__floats2half2_rn(((t>>4)&3)-1,(t>>6)-1)));
    #pragma unroll 1
    for (int b=0;b<hidden/128;++b) {
        ready();
        if (b+1<hidden/128) reader.stage(tile[(b+1)&1],x,b+1);
        #pragma unroll
        for (int j=0;j<2;++j) {
            const auto* a=w+(2*b+j)*bytes;
            const auto* c=a+8*stride;
            Partial part[rows/8]{};
            #pragma unroll
            for (int k=0;k<4;++k) {
                const int i=2+4*k+lane%4;
                apply(tile[b&1],4*j+k,table[a[i]],table[c[i]],part);
            }
            const auto d=make_float2(scale(a),scale(c));
            #pragma unroll
            for (int i=0;i<rows/8;++i) part[i].fold(sum[i],d);
        }
    }
}
#endif

template<Code C,int rows>
__global__ void __launch_bounds__(warps*32,2) down(
        const Tables* tables,const Route* routes,const GroupShape* shape,int offset,
        const uint4* x,const float* scales,float* out,bool split=false) {
#if __CUDA_ARCH__ >= 800
    int valid;
    const Route* group=group_at<rows>(routes,*shape,split,valid);
    if (!group) return;
    const int lane=threadIdx.x,packet=(blockIdx.x*warps+threadIdx.y)*2;
    __shared__ Panel<rows> tile[2];
    Reader<rows> reader;
    reader.template set<hidden>(group,valid);
    reader.stage(tile[0],x,0);
    float4 sum[rows/8]{};
    if constexpr (C==Code::Q2) q2_dot(group->slot+offset,packet,tile,reader,x,sum);
    else packet_dot(tables,group->slot+offset,packet,tile,reader,x,sum);
    #pragma unroll
    for (int r=0;r<rows/8;++r) {
        #pragma unroll
        for (int j=0;j<2;++j) {
            const int row=2*(lane%4)+j,i=8*r+row;
            if (i>=valid) continue;
            const float gain=scales[group->first+i]*group[r].gain[row];
            const int first=group[r].pick[row]*width+packet*8+lane/4;
            out[first]=gain*(j ? sum[r].y : sum[r].x);
            out[first+8]=gain*(j ? sum[r].w : sum[r].z);
        }
    }
#endif
}

struct ShortTiles { int half,narrow; };

ShortTiles small_tiles(int count) {

    // Split only when the mean number of picks per expert is below 16.
    constexpr int capacity=experts;
    if (count>=16*capacity)
        return {std::min(capacity,count/16)+std::min(2*capacity,count),0};
    // The first descriptor of an expert costs at least one pick, each
    // further descriptor eight. Two descriptors cover each 16-row tile.
    const int first=std::min(count,capacity);
    const int descriptors=first+(count-first)/8;
    return {descriptors/2,std::min(2*capacity,descriptors)};
}

void gate(cudaStream_t s,const Tables* t,Code c,const float* x,float* hidden_out,
          float* scratch,int count,RouteBatch batch) {
    // The routed output is idle until Down. All Gate/Up channels use
    // the same encoded activation, even across different experts.
    auto* packed=reinterpret_cast<uint4*>(scratch);
    encode<width><<<count/active,128,0,s>>>(reinterpret_cast<const float4*>(x),packed,batch.row_scales);
    constexpr int panels=hidden/(8*warps);
    const dim3 threads(32,warps);
    const auto tiles=small_tiles(count);
    auto submit=[&](auto tag) {
        constexpr auto code=decltype(tag)::value;
        gate_up<code,32><<<dim3(panels,count/32),threads,0,s>>>
            (t,batch.data,batch.device,packed,batch.row_scales,hidden_out);
        gate_up<code,16><<<dim3(panels,tiles.half),threads,0,s>>>
            (t,batch.data,batch.device,packed,batch.row_scales,hidden_out,tiles.narrow!=0);
        if (tiles.narrow) gate_up<code,8><<<dim3(panels,tiles.narrow),threads,0,s>>>
            (t,batch.data,batch.device,packed,batch.row_scales,hidden_out);
    };
    if (c==Code::IQ2_S) submit(std::integral_constant<Code,Code::IQ2_S>{});
    else if (c==Code::IQ3_S) submit(std::integral_constant<Code,Code::IQ3_S>{});
    else if (c==Code::IQ4_XS) submit(std::integral_constant<Code,Code::IQ4_XS>{});
    else submit(std::integral_constant<Code,Code::IQ3_XXS>{});
}

void project_down(cudaStream_t s,const Tables* t,Code c,int offset,const float* h,float* scratch,
                  float* y,int count,RouteBatch batch) {
    // The Up temporary is no longer live. The two FP16 terms occupy
    // exactly one old FP32 element; row scales reuse the routing scratch.
    auto* packed=reinterpret_cast<uint4*>(scratch);
    encode<hidden><<<count,160,0,s>>>(reinterpret_cast<const float4*>(h),packed,batch.row_scales);
    constexpr int panels=width/(16*warps);
    const dim3 threads(32,warps);
    const auto tiles=small_tiles(count);
    auto submit=[&](auto tag) {
        constexpr auto code=decltype(tag)::value;
        down<code,32><<<dim3(panels,count/32),threads,0,s>>>
            (t,batch.data,batch.device,offset,packed,batch.row_scales,y);
        down<code,16><<<dim3(panels,tiles.half),threads,0,s>>>
            (t,batch.data,batch.device,offset,packed,batch.row_scales,y,tiles.narrow!=0);
        if (tiles.narrow) down<code,8><<<dim3(panels,tiles.narrow),threads,0,s>>>
            (t,batch.data,batch.device,offset,packed,batch.row_scales,y);
    };
    if (c==Code::Q2) submit(std::integral_constant<Code,Code::Q2>{});
    else submit(std::integral_constant<Code,Code::IQ4_NL>{});
}

} // namespace iq_mma
