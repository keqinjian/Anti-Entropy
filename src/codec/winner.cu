#include "winner.detail.cuh"
#include <math_constants.h>
#include "winner_filter.cuh"
#include "codec/matvec.detail.cuh"
#include "backends/warp.cuh"

namespace ae::cuda::bounded {
namespace {
using detail::Q8;
struct alignas(16) Scratch {
    int4 x[2][groups];
    float2 factor[groups];
    float2 error;
    float seed;
};

static_assert(sizeof(Scratch)*3<=8192);
static_assert(sizeof(Q8)*groups+sizeof(float2)==storage(1));

__global__ void encode(const Q8* __restrict__ w,Row* __restrict__ hi,Low* __restrict__ lo,
                       float2* __restrict__ norms,int count) {
    // Each signed byte is split into h = 16*floor(q/16) + 7.5 and
    // residual r = q - h. In FP32 the scaled halves are both exact.
    const int r=blockIdx.x*blockDim.y+threadIdx.y, lane=threadIdx.x;
    if (r>=count) return;
    float h2=0,r2=0;
    #pragma unroll
    for (int k=lane;k<groups;k+=32) {
        const auto& block=w[r*groups+k];
        const float scale=__half2float(block.d);
        int4 high{},low{};
        auto* a=reinterpret_cast<unsigned char*>(&high);
        auto* b=reinterpret_cast<unsigned char*>(&low);
        #pragma unroll
        for (int i=0;i<32;i++) {
            const int raw=block.q[i];
            const float h=float(raw & ~15)+7.5f;
            h2=fmaf(h*scale,h*scale,h2);
            r2=fmaf((raw-h)*scale,(raw-h)*scale,r2);
            if (i<16) {
                const int other=block.q[i+16];
                a[i]=static_cast<unsigned char>((raw&240)|((other&240)>>4));
                b[i]=static_cast<unsigned char>(((raw&15)<<4)|(other&15));
            }
        }
        hi[r].q[k]=high;
        lo[r].q[k]=low;
        hi[r].scale[k]=block.d;
    }
    h2=add(h2); r2=add(r2);
    if (!lane) norms[r]=make_float2(sqrtf(h2),sqrtf(r2));
}

__global__ void prepare(const float* __restrict__ x,Scratch* __restrict__ dst) {
    const int lane=threadIdx.x, j=blockIdx.x;
    x+=j*cols;
    auto& s=dst[j];
    float x2=0,e2=0;
    int invalid=0;
    for(int g=lane;g<groups;g+=32) {
        float mx=0;
        #pragma unroll
        for (int i=0;i<32;i++) {
            const float f=x[g*32+i];
            mx=fmaxf(mx,fabsf(f));
            x2=fmaf(f,f,x2);
        }
        invalid|=mx>0x1p40f;
        float a=mx>=0x1p-40f ? mx/127.0f : 0.0f;
        float inv=a?1.0f/a:0;
        int4 packed[2];
        int sum=0;
        #pragma unroll
        for (int i=0;i<32;i++) {
            const float f=x[g*32+i];
            int q=min(127,max(-127,__float2int_rn(f*inv)));
            sum+=q;
            const float e=fmaf(-float(q),a,f);
            e2=fmaf(e,e,e2);
            reinterpret_cast<signed char*>(packed)[i]=static_cast<signed char>(q);
        }
        s.factor[g]={a,7.5f*sum};
        s.x[0][g]=packed[0];
        s.x[1][g]=packed[1];
    }
    x2=add(x2); e2=add(e2);
    invalid=__any_sync(0xffffffff,invalid);
    if (!lane) {
        // For exact w = h+r and input x = p+e the omitted terms have
        // magnitude <= ||r|| ||x|| + ||h|| ||e||. Include room for the
        // FP32 dot trees (69 and 8 operations) and norm reductions.
        const float norm=sqrtf(x2), floor=0.0001f*norm;
        s.error=invalid || !isfinite(x2) || norm<0x1p-40f ? make_float2(CUDART_INF_F,CUDART_INF_F)
                     : make_float2(1.001f*(sqrtf(e2)+floor),1.001f*(norm+floor));
    }
}

__device__ __forceinline__ int dot(int4 a,int4 b,int s=0) {
    s=signed_byte_dot(a.x,b.x,s);
    s=signed_byte_dot(a.y,b.y,s);
    s=signed_byte_dot(a.z,b.z,s);
    return signed_byte_dot(a.w,b.w,s);
}
template<int half>
__device__ __forceinline__ int4 high(int4 q) {
    constexpr unsigned m=0xf0f0f0f0u;
    return make_int4((unsigned(q.x)<<(4*half))&m,(unsigned(q.y)<<(4*half))&m,
                     (unsigned(q.z)<<(4*half))&m,(unsigned(q.w)<<(4*half))&m);
}
template<int N>
__global__ void screen(const Row* __restrict__ hi,const Scratch* __restrict__ x,float* y,int rows) {
    const int first=blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    float approx[N]{};
    #pragma unroll
    for(int g=lane;g<groups;g+=32) {
        const int4 pack=hi[first].q[g];
        const float weight=__half2float(hi[first].scale[g]);
        const int4 a=high<0>(pack), b=high<1>(pack);
        #pragma unroll
        for(int j=0;j<N;j++) {
            const int raw=dot(b,x[j].x[1][g],dot(a,x[j].x[0][g]));
            const auto u=x[j].factor[g];
            approx[j]=fmaf(weight*u.x,float(raw)+u.y,approx[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<N;j++) {
        const auto f=add(approx[j]);
        if (!lane) y[j*rows+first]=f;
    }
}

// Match the short vocabulary kernel's shared activation reuse. Longer
// batches tile eight tokens per warp and read the inputs directly.
template<int N>
__global__ void project(Panel w,const float* x,float* y,int rows,int n) {
    const int row=blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    const int first=blockIdx.y*N;
    float sums[N]{};
    if constexpr (N<=4) {
        __shared__ float cache[N*cols];
        for (int i=threadIdx.y*32+lane;i<N*cols;i+=blockDim.y*32) cache[i]=x[i];
        __syncthreads();
        if (row>=rows) return;
        w.product(row,cache,lane,sums);
    } else {
        if (row>=rows) return;
        w.product(row,x+first*cols,lane,sums,n-first);
    }
    if constexpr (N>=4) {
        const float result=transpose_sum(sums,lane);
        if (lane<N && first+lane<n) y[(first+lane)*rows+row]=result;
    } else {
        #pragma unroll
        for (int j=0;j<N;++j) {
            const float result=add(sums[j]);
            if (!lane) y[j*rows+row]=result;
        }
    }
}

} // namespace

void pack(const void* q8,void* panel,int rows,int first,int count,cudaStream_t stream) {
    auto* hi=static_cast<Row*>(panel);
    auto* lo=reinterpret_cast<Low*>(hi+rows);
    auto* norms=reinterpret_cast<float2*>(lo+rows);
    encode<<<(count+3)/4,dim3(32,4),0,stream>>>(static_cast<const Q8*>(q8),hi+first,lo+first,
                                               norms+first,count);
}

void full(const void* panel,const float* x,float* y,int rows,int n,cudaStream_t stream) {
    if (!n) return;
    const auto kernel=n==1 ? project<1> : n==2 ? project<2> : n==3 ? project<3> :
                      n==4 ? project<4> : project<8>;
    const int warps=n<=4 ? 16 : 4;
    const dim3 grid((rows+warps-1)/warps,(n+7)/8);
    kernel<<<grid,dim3(32,warps),0,stream>>>(Panel(panel,rows),x,y,rows,n);
}

void winners(const void* panel,const float* x,int rows,int n,
             int* ids,float* y,float* scratch,void* work,cudaStream_t stream,int k) {
    const Panel w(panel,rows);
    auto* a=static_cast<Scratch*>(work);
    prepare<<<n,32,0,stream>>>(x,a);
    const auto kernel=n==3 ? screen<3> : n==2 ? screen<2> : screen<1>;
    kernel<<<rows/4,dim3(32,4),0,stream>>>(w.hi,a,y,rows);
    filter<cols>(w,x,a,rows,n,ids,y,scratch,stream,k);
}
} // namespace ae::cuda::bounded
