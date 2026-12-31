// A quartet reads four 32-column groups in one uint4, with the two
// 16-column halves in the same order as their two FP32 accumulation steps.
struct alignas(16) DownPacket {
    uint4 codes[5][32];
    uint2 scales[5][8];
};
static_assert(sizeof(DownPacket)==8*hidden/32*18 && hidden==640);

__global__ void pack_down(Byte* data,std::size_t stride) {
    constexpr int bytes=sizeof(DownPacket);
    __shared__ __align__(16) Byte raw[bytes];
    const int tid=threadIdx.x;
    auto* w=data+blockIdx.y*stride+blockIdx.x*bytes;
    for (int j=tid;j<bytes/16;j+=blockDim.x)
        reinterpret_cast<uint4*>(raw)[j]=reinterpret_cast<const uint4*>(w)[j];
    __syncthreads();
    auto& p=*reinterpret_cast<DownPacket*>(w);
    const int row=tid%32/4, lane=tid%4;
    for (int block=tid/32;block<5;block+=blockDim.x/32) {
        uint4 packed{};
        uint2 factors{};
        #pragma unroll
        for (int j=0;j<4;++j) {
            const auto* source=raw+(row*20+block*4+j)*18;
            auto& dst=j<2 ? factors.x : factors.y;
            dst|=unsigned(*reinterpret_cast<const unsigned short*>(source))<<(16*(j%2));
            unsigned word=0;
            #pragma unroll
            for (int k=0;k<4;++k) {
                const unsigned q=source[2+lane*4+k];
                word|=(q&15)<<(4*k);
                word|=(q>>4)<<(16+4*k);
            }
            auto& q=j==0 ? packed.x : j==1 ? packed.y : j==2 ? packed.z : packed.w;
            q=word;
        }
        p.codes[block][tid%32]=packed;
        if (!lane) p.scales[block][row]=factors;
    }
}

__device__ __forceinline__ float down_d(uint2 f,int j) {
    return __half2float(__ushort_as_half((j<2 ? f.x : f.y)>>(16*(j%2))));
}

__device__ __forceinline__ unsigned lookup_iq4(uint4 table,unsigned q) {
    const unsigned low=q&0x7777u;
    const auto mask=__byte_perm(0u,~0u,q>>1);
    const auto a=__byte_perm(table.x,table.y,low);
    const auto b=__byte_perm(table.z,table.w,low);
    return (a&~mask)|(b&mask);
}

template<int count,bool panel=false>
__device__ __forceinline__ void down_row(const Tables* t,const Route& route,int offset,
                                          const float4* x,float* out) {
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/4,lane=threadIdx.x&3;
    const auto* base=route.slot+offset;
    const auto& p=reinterpret_cast<const DownPacket*>(base)[row/8];
    const auto* lut=reinterpret_cast<const unsigned*>(t->iq4);
    const auto table=make_uint4(lut[0],lut[1],lut[2],lut[3]);
    float sum[count][4]{};
    const float4* input[count];
    #pragma unroll
    for (int i=0;i<count;++i) input[i]=x+(panel ? route.first+i : route.pick[i])*(hidden/4);
    #pragma unroll 1
    for (int b=0;b<5;++b) {
        const auto words=p.codes[b][4*(row%8)+lane];
        const auto factors=p.scales[b][row%8];
        #pragma unroll
        for (int j=0;j<4;++j) {
            const int group=b*4+j;
            const auto q=j==0 ? words.x : j==1 ? words.y : j==2 ? words.z : words.w;
            const float d=down_d(factors,j);
            const auto low=lookup_iq4(table,q),high=lookup_iq4(table,q>>16);
            float a[4],c[4];
            #pragma unroll
            for (int u=0;u<4;++u) {
                // Offset-binary IQ4 gives exactly 256 + (q+128)/128.
                // Both 128*d and 257*128*d are exact for the original FP16 d.
                const auto l=__byte_perm(0x43800000u,low^0x80808080u,0x3240u+16*u);
                const auto h=__byte_perm(0x43800000u,high^0x80808080u,0x3240u+16*u);
                a[u]=fmaf(128*d,__uint_as_float(l),-32896*d);
                c[u]=fmaf(128*d,__uint_as_float(h),-32896*d);
            }
            #pragma unroll
            for (int i=0;i<count;++i) {
                const auto u=input[i][8*group+lane],v=input[i][8*group+lane+4];
                const float lo[]={u.x,u.y,u.z,u.w},hi[]={v.x,v.y,v.z,v.w};
                #pragma unroll
                for (int k=0;k<4;++k) {
                    sum[i][k]+=__fmul_rn(a[k],lo[k]);
                    sum[i][k]+=__fmul_rn(c[k],hi[k]);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<count;++i) {
        const auto f=reduce_four(sum[i]);
        if (!lane) out[route.pick[i]*width+row]=__fmul_rn(route.gain[i],f);
    }
}

__global__ void packet_down(const Tables* t,const Route* routes,int offset,const float4* x,float* out) {
    const auto& r=routes[blockIdx.y];
    if (r.count==1) down_row<1>(t,r,offset,x,out);
    if (r.count==2) down_row<2>(t,r,offset,x,out);
    if (r.count==3) down_row<3>(t,r,offset,x,out);
}

__device__ __forceinline__ void packet_decode(const Tables& t,const Byte* src,int row,int k,float (&a)[4]) {
    const auto& p=reinterpret_cast<const DownPacket*>(src)[row/8];
    const auto* q=reinterpret_cast<const unsigned*>(p.codes[k/128]+4*(row%8)+(k%16)/4);
    const auto d=down_d(p.scales[k/128][row%8],(k/32)%4);
    const int own=__ldg(t.iq4+(threadIdx.x&15));
    const auto bits=q[(k/32)%4]>>(4*(k%4));
    #pragma unroll
    for (int j=0;j<4;++j)
        a[j]=d*__shfl_sync(0xffffffffu,own,(bits>>(4*(j/2)+16*(j%2)))&15,16);
}
