#pragma once

// Private to kernels.cu. In the Boost prefill path the weights stay BF16.
// Only the activation is split, once per token, in the weight's K order.
namespace hc_mma {
constexpr int rows=64, warps=8, slices=10;
static_assert(stack%slices==0 && (stack/slices)%256==0 && rank%32==0);
static_assert(rank==2*160 && streams==4 && width%256==0);
static_assert((slices+2)*rank<=active*hidden); // low + all partial dots

bool compatible(const Branch& b) {
    if ((b.down.code!=Code::BF16x8 && b.down.code!=Code::BF16) || b.up.code!=Code::BF16) return false;
    const auto ptr=reinterpret_cast<std::uintptr_t>(b.down.weights) |
                   reinterpret_cast<std::uintptr_t>(b.up.weights);
    return ptr%16==0;
}

#if __CUDA_ARCH__ >= 800
// PTX places the first source in the upper half. Subtract the exact
// expanded digit before taking the next one, without rescaling a row.
template<int digits>
__device__ __forceinline__ void split(float a,float b,unsigned (&v)[digits]) {
    #pragma unroll
    for (int i=0;i<digits;++i) {
        unsigned q;
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(q) : "f"(b),"f"(a));
        v[i]=q;
        a-=__uint_as_float(q<<16);
        b-=__uint_as_float(q&0xffff0000u);
    }
}

// Each lane has the eight normalized values k, k+32, ..., k+224.
// For striped BF16x8 one vector store reproduces the existing weight
// permutation. The plain layout keeps each warp's stores contiguous.
template<int digits>
__device__ __forceinline__ void encode(const float (&x)[8],uint4* dst,bool packed) {
    const int lane=threadIdx.x%32, group=threadIdx.x/32;
    const int offset=(blockIdx.x/streams)*digits*stack+(blockIdx.x%streams)*width+group*256;
    unsigned q[4][digits];
    #pragma unroll
    for (int i=0;i<4;++i) split(x[2*i],x[2*i+1],q[i]);
    #pragma unroll
    for (int d=0;d<digits;++d) {
        auto* p=dst+(offset+d*stack)/8;
        if (packed) p[lane]=make_uint4(q[0][d],q[1][d],q[2][d],q[3][d]);
        else {
            auto* v=reinterpret_cast<unsigned short*>(p)+lane;
            #pragma unroll
            for (int i=0;i<4;++i) {
                v[64*i]=q[i][d];
                v[64*i+32]=q[i][d]>>16;
            }
        }
    }
}

__device__ __forceinline__ void copy(uint4* dst,const uint4* src) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
                 "r"(unsigned(__cvta_generic_to_shared(dst))),"l"(src) : "memory");
}

template<int digits,bool up>
struct Tile {
    static constexpr int cols=up ? 128 : 160, k=up ? rank : stack;
    uint4 a[digits][rows][4],b[cols][4];

    // A warp copies eight K32 rows. Swizzle the four vectors of each
    // row so the corresponding ldmatrix reads all 32 banks.
    __device__ __forceinline__ void stage(const uint4* x,const uint4* w,int n,int step) {
        const int r=threadIdx.y*8+threadIdx.x/4, v=threadIdx.x%4;
        const int j=v^((r/2)%4), token=min(int(blockIdx.y)*rows+r,n-1);
        const int pos=step*4+v;
        #pragma unroll
        for (int d=0;d<digits;++d)
            copy(&a[d][r][j],x+(token*digits+d)*(k/8)+pos);
        #pragma unroll
        for (int i=0;i<cols;i+=rows) {
            const int row=r+i;
            if (row<cols) {
                const int channel=up ? (row/32)*width+blockIdx.x*32+row%32 : blockIdx.x*cols+row;
                copy(&b[row][j],w+channel*(k/8)+pos);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};

__device__ __forceinline__ uint4 read_a(const uint4 (*a)[4],int row,int k) {
    const int lane=threadIdx.x;
    const auto* p=&a[row+lane%16][(k+lane/16)^((lane/2)%4)];
    uint4 v;
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
        : "r"(unsigned(__cvta_generic_to_shared(p))) : "memory");
    return v;
}

__device__ __forceinline__ uint2 read_b(const uint4 (*b)[4],int row,int k) {
    const int lane=threadIdx.x;
    const auto* p=&b[row+lane%8][(k+(lane/8)%2)^((lane/2)%4)];
    uint2 v;
    asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
        : "=r"(v.x),"=r"(v.y) : "r"(unsigned(__cvta_generic_to_shared(p))) : "memory");
    return v;
}

__device__ __forceinline__ void dot(float4& y,uint4 a,uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(y.x),"+f"(y.y),"+f"(y.z),"+f"(y.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
}

struct Pair {
    float4 main,correction;

    __device__ __forceinline__ float2 value(int side) const {
        if (side) return make_float2(main.z+correction.z,main.w+correction.w);
        return make_float2(main.x+correction.x,main.y+correction.y);
    }
};
#endif

// A warp owns 32 tokens by eight adjacent channels in each 32-column
// group. For Up the groups are exactly the four streams, so a lane
// can collapse its own channels without writing gates to global memory.
template<int digits,bool up>
__global__ __launch_bounds__(warps*32,2)
void product(const uint4* __restrict__ w,const uint4* __restrict__ x,
             const float2* __restrict__ norm,float2* __restrict__ out,int n) {
#if __CUDA_ARCH__ >= 800
    using T=Tile<digits,up>;
    constexpr int groups=T::cols/32, steps=T::k/(up ? 1 : slices)/32;
    static_assert(2*sizeof(T)<=48*1024);
    const int lane=threadIdx.x, row=threadIdx.y/4*32, col=threadIdx.y%4*8;
    const int first=blockIdx.z*steps;
    __shared__ T tile[2];
    tile[0].stage(x,w,n,first);
    Pair acc[2][groups]{};
    #pragma unroll 2
    for (int step=0;step<steps;++step) {
        if (step+1<steps) {
            tile[(step+1)%2].stage(x,w,n,first+step+1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const auto& t=tile[step%2];
        #pragma unroll
        for (int k=0;k<4;k+=2) {
            uint2 b[groups];
            #pragma unroll
            for (int j=0;j<groups;++j) b[j]=read_b(t.b,col+32*j,k);
            #pragma unroll
            for (int d=0;d<digits;++d) {
                #pragma unroll
                for (int i=0;i<2;++i) {
                    const uint4 a=read_a(t.a[d],row+16*i,k);
                    #pragma unroll
                    for (int j=0;j<groups;++j) {
                        auto& sum=acc[i][j];
                        dot(d ? sum.correction : sum.main,a,b[j]);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<4;++i) {
        const int r=blockIdx.y*rows+row+8*i+lane/4;
        if (r>=n) continue;
        const int c=col/2+lane%4;
        float2 y{};
        #pragma unroll
        for (int j=0;j<groups;++j) {
            const float2 v=acc[i/2][j].value(i%2);
            if constexpr (up) {
                const auto h=norm[(r*streams+j)*(width/2)+blockIdx.x*16+c];
                y.x+=__fmul_rn(h.x,sigmoid(v.x))/streams;
                y.y+=__fmul_rn(h.y,sigmoid(v.y))/streams;
            } else out[(blockIdx.z*n+r)*(rank/2)+blockIdx.x*(T::cols/2)+16*j+c]=v;
        }
        if constexpr (up) out[r*(width/2)+blockIdx.x*16+c]=y;
    }
#endif
}

// Reuse the old SiLU pass to reduce K slices in a fixed order and
// prepare the 320 inputs used by every Up channel.
template<int digits,int count>
__global__ void activate(const float2* src,unsigned* dst,int n) {
#if __CUDA_ARCH__ >= 800
    const int row=blockIdx.x,c=threadIdx.x,pitch=n*(rank/2);
    src+=row*(rank/2)+c;
    float2 v=src[0];
    #pragma unroll
    for (int i=1;i<count;++i) {
        const auto p=src[pitch*i];
        v.x+=p.x;
        v.y+=p.y;
    }
    v.x/=streams;
    v.y/=streams;
    unsigned q[digits];
    split(v.x*sigmoid(v.x),v.y*sigmoid(v.y),q);
    #pragma unroll
    for (int d=0;d<digits;++d) dst[(row*digits+d)*(rank/2)+c]=q[d];
#endif
}

template<int digits>
void down(cudaStream_t s,Matrix m,const float* codes,float* partials,int n) {
    product<digits,false><<<dim3(rank/160,(n+rows-1)/rows,slices),dim3(32,warps),0,s>>>(
        reinterpret_cast<const uint4*>(m.weights),reinterpret_cast<const uint4*>(codes),
        nullptr,reinterpret_cast<float2*>(partials),n);
}

template<int digits,int count>
void up(cudaStream_t s,Matrix m,const float* partials,float* codes,const float* norm,float* x,int n) {
    activate<digits,count><<<n,rank/2,0,s>>>(reinterpret_cast<const float2*>(partials),
                                             reinterpret_cast<unsigned*>(codes),n);
    product<digits,true><<<dim3(width/32,(n+rows-1)/rows),dim3(32,warps),0,s>>>(
        reinterpret_cast<const uint4*>(m.weights),reinterpret_cast<const uint4*>(codes),
        reinterpret_cast<const float2*>(norm),reinterpret_cast<float2*>(x),n);
}
} // namespace hc_mma
