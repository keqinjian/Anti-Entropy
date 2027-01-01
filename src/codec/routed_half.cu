#include "batch.cuh"
#include "dense.cuh"
#include "q6x4.detail.cuh"
#include <mma.h>

namespace ae::cuda {
namespace {

// Direct GGUF route. A CTA unpacks a 128-wide Q6_K stripe just once
// for up to 64 routes. The output aliases the exhausted input tiles.
template<int N,int NW>
__global__ void q6_half(const detail::Q6* w,const float* x,float* y,
                        int k,int m,const int* offsets,const int* order,
                        const int* slots,int divisor) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int M=64,K=128,S=K+8;
    static_assert(N%(16*NW)==0);
    const int lane=threadIdx.x, warp=threadIdx.y;
    constexpr int T=4*NW;
    const int expert=detail::bucket<true,N>(offsets,blockIdx.y);
    const int first=offsets[expert];
    const int start=first+N*(int(blockIdx.y)-expert-first/N);
    const int count=min(N,offsets[expert+1]-start);
    const int slot=slots?slots[expert]:expert;
    if (count<=0 || slot<0) return;
    order+=start;
    const int channel=M*blockIdx.x;
    w+=(slot*m+channel)*(k/256);

    __shared__ __align__(32) __half tile[(M+N)*S];
    auto* a=tile;
    auto* b=tile+M*S;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[N/(16*NW)];
    #pragma unroll
    for (int j=0;j<N/(16*NW);++j) wmma::fill_fragment(acc[j],0.f);
    for (int p=0;p<k;p+=K) {
        #pragma unroll
        for (int row=warp;row<M;row+=T) {
            const auto& q=w[row*(k/256)+p/256];
            #pragma unroll
            for (int i=0;i<4;++i)
                a[row*S+32*i+lane]=__float2half_rn(detail::q6(q,(p&128)/32+i,lane));
        }
        #pragma unroll
        for (int j=warp;j<N;j+=T) {
            const int ix=order[min(j,count-1)]/divisor;
            float4 vec=reinterpret_cast<const float4*>(x+ix*k+p)[lane];
            auto out=reinterpret_cast<__half2*>(b+j*S);
            out[2*lane]=__floats2half2_rn(vec.x,vec.y);
            out[2*lane+1]=__floats2half2_rn(vec.z,vec.w);
        }
        __syncthreads();
        #pragma unroll
        for (int i=0;i<K;i+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> av;
            wmma::load_matrix_sync(av,a+(warp%4)*16*S+i,S);
            #pragma unroll
            for (int j=0;j<N/(16*NW);++j) {
                wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> bv;
                wmma::load_matrix_sync(bv,b+(j*NW+warp/4)*16*S+i,S);
                wmma::mma_sync(acc[j],av,bv,acc[j]);
            }
        }
        __syncthreads();
    }
    auto* out=reinterpret_cast<float*>(tile);
    #pragma unroll
    for (int j=0;j<N/(16*NW);++j)
        wmma::store_matrix_sync(out+(j*NW+warp/4)*16*M+16*(warp%4),acc[j],M,wmma::mem_col_major);
    __syncthreads();
    for (int j=warp;j<count;j+=T)
        reinterpret_cast<float2*>(y+order[j]*m+channel)[lane]=reinterpret_cast<float2*>(out+j*M)[lane];
#endif
}
}

void ExpertPath::grouped_raw(const void* weights,const float* x,float* y,
                     int k,int m,int routes,const int* offsets,const int* order,
                     const int* slots,int divisor,cudaStream_t stream) const {
    if (math!=RoutedMath::f16)
        return grouped(Encoding::Q6_K,weights,x,y,k,m,routes,offsets,order,slots,divisor,stream);
    constexpr int width=64;
    const dim3 grid(m/64,256+routes/width);
    q6_half<width,2><<<grid,dim3(32,8),0,stream>>>(static_cast<const detail::Q6*>(weights),x,y,
                                                 k,m,offsets,order,slots,divisor);
}
} // namespace ae::cuda
