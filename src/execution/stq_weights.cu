#include "execution/stq_weights.cuh"
#include "execution/stq_fusion.cuh"
#include "backends/memory.hpp"
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdlib>
#include <type_traits>

namespace ae::stq::projection {
namespace {
void check(cublasStatus_t status) {
    if (status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STQ cuBLAS projection failed");
}

template<bool HC> __device__ float scale(const void* scales,int row) {
    if constexpr (HC) return __uint_as_float(unsigned(static_cast<const unsigned short*>(scales)[row])<<16);
    else return static_cast<const float*>(scales)[row];
}

template<bool HC> __device__ float4 unpack(unsigned v) {
    if constexpr (HC) {
        float2 a=__half22float2(__nv_cvt_fp8x2_to_halfraw2(v&65535,__NV_E4M3));
        float2 b=__half22float2(__nv_cvt_fp8x2_to_halfraw2(v>>16,__NV_E4M3));
        return {a.x,a.y,b.x,b.y};
    } else {
        return {float(int(v<<24)>>24),float(int(v<<16)>>24),float(int(v<<8)>>24),float(int(v)>>24)};
    }
}

// Map the second half of a combined grid onto its own weights and output.
struct Peer {
    int rows{};
    const void* data{};
    const void* scales{};
    float* out{};

    __device__ bool bind(int& row,Matrix& w,float*& y) const {
        if (row<w.rows) return true;
        row-=w.rows;
        w.data=data;
        w.scales=scales;
        y=out;
        return row<rows;
    }
};

// Each halving of K also splits ownership of the dot products. Exchange
// only the sums the other half keeps. This preserves the original 16,8,4,2,1
// FP32 addition tree while reducing 32 outputs in 31 shuffles instead of 160.
template<int Count,int Distance=16>
__device__ __forceinline__ float fold(float* sums,int lane) {
    if constexpr (Count>1) {
        constexpr int half=Count/2;
        const bool high=lane&Distance;
        #pragma unroll
        for (int i=0;i<half;++i) {
            float lo=sums[i],hi=sums[i+half];
            float other=__shfl_xor_sync(0xffffffff,high?lo:hi,Distance);
            sums[i]=high ? other+hi : lo+other;
        }
        return fold<half,Distance/2>(sums,lane);
    } else {
        float v=sums[0];
        #pragma unroll
        for (int d=Distance;d;d/=2) v+=__shfl_down_sync(0xffffffff,v,d);
        return v;
    }
}

// Only the butterfly is padded. No padded token is read or projected.
template<int N> constexpr int lanes=N<=2 ? 2 : N<=4 ? 4 : 8;

// Reuse each code across N tokens and each activation across Rows outputs.
// The lane assignment and FP32 reduction tree are independent of both tiles.
template<bool HC,int N,int Rows=1,bool Full=false,bool Fold=false>
__global__ void small(Matrix w,const float* x,float* y,int n,int pitch,Peer peer={}) {
    int row=(blockIdx.x*blockDim.y+threadIdx.y)*Rows;
    if (!peer.bind(row,w,y)) return;
    int lane=threadIdx.x;
    const unsigned* codes=static_cast<const unsigned*>(w.data)+size_t(row)*(w.cols/4);
    float sum[Rows][N]={};
    for (int j=lane;j<w.cols/4;j+=32) {
        float4 a[Rows];
        #pragma unroll
        for (int i=0;i<Rows;++i) a[i]=unpack<HC>(codes[j+i*(w.cols/4)]);
        #pragma unroll
        for (int r=0;r<N;++r) {
            if (!Full && r>=n) break;
            float4 b=reinterpret_cast<const float4*>(x+r*w.cols)[j];
            #pragma unroll
            for (int i=0;i<Rows;++i)
                sum[i][r]+=a[i].x*b.x+a[i].y*b.y+a[i].z*b.z+a[i].w*b.w;
        }
    }
    if constexpr (Fold) {
        constexpr int count=lanes<N>*Rows, stride=32/count;
        static_assert(Full && count<=32 && 32%count==0);
        float sums[count]={};
        #pragma unroll
        for (int j=0;j<N*Rows;++j) sums[j]=sum[j%Rows][j/Rows];
        float v=fold<count>(sums,lane);
        int index=lane/stride,output=row+index%Rows;
        if (lane%stride==0 && index<N*Rows) y[(index/Rows)*pitch+output]=v*scale<HC>(w.scales,output);
    } else {
        #pragma unroll
        for (int i=0;i<Rows;++i) {
            const float s=scale<HC>(w.scales,row+i);
            #pragma unroll
            for (int r=0;r<N;++r) {
                if (!Full && r>=n) break;
                float v=sum[i][r];
                for (int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffff,v,d);
                if (!lane) y[r*pitch+row+i]=v*s;
            }
        }
    }
}

// Narrow outputs leave too few warps for a row-per-warp dot. Spread
// the K dimension across one CTA per output and split long trials in Y.
template<bool fp8,int Batch,bool paired=false>
__global__ void narrow(Matrix w,const float* x,float* y,int n,int pitch,Matrix b={},float* z=nullptr) {
    int row=blockIdx.x,t=threadIdx.x,first=blockIdx.y*Batch;
    if constexpr (paired) {
        if (row>=w.rows) {
            row-=w.rows;
            w=b;
            y=z;
        }
        if (!pitch) pitch=w.rows;
    }
    float sum[Batch]={};
    for (int j=t;j<w.cols/4;j+=blockDim.x) {
        int index=row*(w.cols/4)+j;
        float4 a;
        if constexpr (fp8) a=unpack<true>(static_cast<const unsigned*>(w.data)[index]);
        else a=static_cast<const float4*>(w.data)[index];
        #pragma unroll
        for (int r=0;r<Batch;++r) {
            if (first+r>=n) break;
            auto b=reinterpret_cast<const float4*>(x)[(first+r)*(w.cols/4)+j];
            sum[r]+=a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
        }
    }
    __shared__ float partial[Batch][8];
    #pragma unroll
    for (int r=0;r<Batch;++r) {
        for (int d=16;d;d/=2) sum[r]+=__shfl_down_sync(0xffffffff,sum[r],d);
        if (!(t%32)) partial[r][t/32]=sum[r];
    }
    __syncthreads();
    if (t<Batch*8) {
        int r=t/8;
        float total=partial[r][t%8];
        for (int d=4;d;d/=2) total+=__shfl_down_sync(Batch==1 ? 0xffu : 0xffffffffu,total,d,8);
        if (!(t%8) && first+r<n)
            y[(first+r)*pitch+row]=fp8 ? total*scale<true>(w.scales,row) : total;
    }
}

int verify_mode() {
    static const int mode=[] {
        const char* value=std::getenv("AE_STQ_VERIFY8");
        return value ? std::atoi(value) : 1;
    }();
    return mode;
}

__device__ unsigned bits(half2 h) {
    const __half2_raw raw=h;
    return raw.x | (unsigned(raw.y)<<16);
}

// A four-byte load becomes two exact half2 operands. For signed I8, bias
// the bytes to [0,255] then place them in the half mantissa at exponent 10.
template<bool HC> __device__ uint2 pairs(unsigned v) {
    if constexpr (HC) {
        return {bits(__nv_cvt_fp8x2_to_halfraw2(v&65535,__NV_E4M3)),
                bits(__nv_cvt_fp8x2_to_halfraw2(v>>16,__NV_E4M3))};
    } else {
        v^=0x80808080u;
        unsigned a=__byte_perm(v,0x64646464u,0x4140),b=__byte_perm(v,0x64646464u,0x4342);
        asm("sub.f16x2 %0,%0,%1;" : "+r"(a) : "r"(0x64806480u));
        asm("sub.f16x2 %0,%0,%1;" : "+r"(b) : "r"(0x64806480u));
        return {a,b};
    }
}

__global__ void cast(const float* x,half* dst,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) dst[i]=__float2half(x[i]);
}

template<bool HC>
__global__ void expand(const unsigned* src,uint2* dst,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) dst[i]=pairs<HC>(src[i]);
}

template<bool HC>
__global__ void finish(const void* scales,int first,int rows,float* dst,int pitch) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<rows) dst[size_t(blockIdx.y)*pitch+i]*=scale<HC>(scales,first+i);
}

template<class F>
void dispatch_rows(int n,F run) {
    switch (n) {
    case 2: return run(std::integral_constant<int,2>{});
    case 3: return run(std::integral_constant<int,3>{});
    case 4: return run(std::integral_constant<int,4>{});
    case 5: return run(std::integral_constant<int,5>{});
    case 6: return run(std::integral_constant<int,6>{});
    case 7: return run(std::integral_constant<int,7>{});
    case 8: return run(std::integral_constant<int,8>{});
    }
}

template<int N,int Rows>
void tiled(const Matrix& w,const float* x,float* y,int pitch,cudaStream_t stream,Peer peer) {
    const dim3 block(32,4);
    const int grid=(w.rows+peer.rows+4*Rows-1)/(4*Rows);
    small<false,N,Rows,true,true><<<grid,block,0,stream>>>(w,x,y,N,pitch,peer);
}

template<bool HC>
void short_rows(const Matrix& w,const float* x,float* y,int n,int pitch,cudaStream_t stream,Peer peer={}) {
    const dim3 block(32,4);
    int rows=w.rows+peer.rows,grid=(rows+3)/4;
    if constexpr (!HC) {
        if (n>=2 && verify_mode()==1 && w.rows%4==0 && peer.rows%4==0 && w.rows>=4096)
            return dispatch_rows(n,[&](auto size) {
                constexpr int N=decltype(size)::value;
                if (w.rows>=65536) tiled<N,4>(w,x,y,pitch,stream,peer);
                else tiled<N,2>(w,x,y,pitch,stream,peer);
            });
    }
    if (n==1) small<HC,1,1,true><<<grid,block,0,stream>>>(w,x,y,n,pitch,peer);
    else if (n==4) small<HC,4,1,true><<<grid,block,0,stream>>>(w,x,y,n,pitch,peer);
    else if (n<4) small<HC,4><<<grid,block,0,stream>>>(w,x,y,n,pitch,peer);
    else if (n==8 && verify_mode() && (verify_mode()!=3 || w.rows>=65536)) {
        // The vocabulary has enough independent outputs for a wider tile.
        // Small projections need more independent warps to fill the device.
        if (verify_mode()!=2 && w.rows>=65536 && w.rows%4==0)
            small<HC,8,4,true><<<(rows+15)/16,block,0,stream>>>(w,x,y,n,pitch,peer);
        else if (verify_mode()!=2 && w.rows>=4096 && w.rows%2==0)
            small<HC,8,2,true><<<(rows+7)/8,block,0,stream>>>(w,x,y,n,pitch,peer);
        else small<HC,8,1,true><<<grid,block,0,stream>>>(w,x,y,n,pitch,peer);
    } else small<HC,8><<<grid,block,0,stream>>>(w,x,y,n,pitch,peer);
}

template<bool HC>
void packed(const Matrix& w,const float* x,float* y,int n,int pitch,void* scratch,
            cublasHandle_t handle,cudaStream_t stream,const half* ready=nullptr) {
    if (n<=8 && !ready) return short_rows<HC>(w,x,y,n,pitch,stream);
    // INT8 and E4M3 codes fit exactly in half. Apply the row scale after
    // FP32 accumulation, so small weights do not underflow in the staging tile.
    check(cublasSetStream(handle,stream));
    const int k=w.cols, tile=tile_elements/k;
    half* a=static_cast<half*>(scratch);
    half* b=a+tile_elements;
    if (!ready) cast<<<(n*k+255)/256,256,0,stream>>>(x,b,n*k);
    const float one=1,zero=0;
    for (int first=0;first<w.rows;first+=tile) {
        int m=std::min(tile,w.rows-first),count=m*k/4;
        auto* src=static_cast<const unsigned*>(w.data)+size_t(first)*(k/4);
        if (!w.panel) expand<HC><<<(count+255)/256,256,0,stream>>>(src,reinterpret_cast<uint2*>(a),count);
        const half* codes=w.panel ? static_cast<const half*>(w.panel)+size_t(first)*k : a;
        check(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,
                           codes,CUDA_R_16F,k,ready?ready:b,CUDA_R_16F,k,&zero,y+first,CUDA_R_32F,pitch,
                           CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        finish<HC><<<dim3((m+255)/256,n),256,0,stream>>>(w.scales,first,m,y+first,pitch);
    }
}
} // namespace

static bool compact(const Matrix& w) {
    static const bool enabled=[] {
        const auto* v=std::getenv("AE_STQ_NARROW");
        return !v || *v!='0';
    }();
    return enabled && w.rows<=256 && w.cols%4==0 &&
           (w.format==Format::E4M3 || (w.format==Format::F32 && uintptr_t(w.data)%16==0));
}

bool pair(const Matrix& a,const Matrix& b,const float* x,float* y,float* z,
          int n,int pitch,cudaStream_t stream) {
    if (a.format!=b.format || a.cols!=b.cols ||
        (pitch && (a.rows>pitch || b.rows>pitch))) return false;
    const int rows=a.rows+b.rows;
    if (a.format==Format::I8) {
        static const bool enabled=[] {
            const auto* v=std::getenv("AE_STQ_PAIR_I8");
            return !v || *v!='0';
        }();
        if (!enabled || n>8 || a.rows%4 || b.rows%4 || (!pitch && a.rows!=b.rows)) return false;
        short_rows<false>(a,x,y,n,pitch?pitch:a.rows,stream,{b.rows,b.data,b.scales,z});
    } else if (!compact(a) || !compact(b)) return false;
    else if (a.format==Format::F32)
        narrow<false,1,true><<<dim3(rows,n),256,0,stream>>>(a,x,y,n,pitch,b,z);
    else
        narrow<true,4,true><<<dim3(rows,(n+3)/4),256,0,stream>>>(a,x,y,n,pitch,b,z);
    cuda::check(cudaGetLastError());
    return true;
}

void prepare_panel(const Matrix& w,void* dst) {
    int count=w.rows*(w.cols/4);
    const auto* src=static_cast<const unsigned*>(w.data);
    auto* panel=static_cast<uint2*>(dst);
    if (w.format==Format::E4M3) expand<true><<<(count+255)/256,256>>>(src,panel,count);
    else expand<false><<<(count+255)/256,256>>>(src,panel,count);
    cuda::check(cudaGetLastError());
}

void project_half(const Matrix& w,const void* x,float* y,int n,void* scratch,
                  cublasHandle_t handle,cudaStream_t stream) {
    auto* data=static_cast<const half*>(x);
    if (w.format==Format::E4M3) packed<true>(w,nullptr,y,n,w.rows,scratch,handle,stream,data);
    else packed<false>(w,nullptr,y,n,w.rows,scratch,handle,stream,data);
    cuda::check(cudaGetLastError());
}

void project(const Matrix& w,const float* x,float* y,int n,int pitch,void* scratch,
             cublasHandle_t handle,cudaStream_t stream) {
    if (n<=8 && compact(w)) {
        if (w.format==Format::E4M3)
            narrow<true,4><<<dim3(w.rows,(n+3)/4),256,0,stream>>>(w,x,y,n,pitch);
        else
            narrow<false,1><<<dim3(w.rows,n),256,0,stream>>>(w,x,y,n,pitch);
    } else if (w.format==Format::F32) {
        check(cublasSetStream(handle,stream));
        const float one=1,zero=0;
        check(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,w.rows,n,w.cols,&one,
                          static_cast<const float*>(w.data),w.cols,x,w.cols,&zero,y,pitch));
    } else if (w.format==Format::E4M3) packed<true>(w,x,y,n,pitch,scratch,handle,stream);
    else packed<false>(w,x,y,n,pitch,scratch,handle,stream);
    cuda::check(cudaGetLastError());
}
// One warp owns all four gates for one residual channel. Fold across
// K so each eight-lane subgroup finishes one stream, in token order.
template<int N>
__global__ void up_mix(const unsigned* codes,const void* scales,const float4* low,
                       const float* norm,float* output) {
    constexpr int width=2048,pad=lanes<N>,step=8/pad;
    const int i=blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    float sums[4*pad]={};
    #pragma unroll
    for (int j=lane;j<64;j+=32) {
        #pragma unroll
        for (int c=0;c<4;++c) {
            auto a=unpack<true>(codes[(c*width+i)*64+j]);
            #pragma unroll
            for (int r=0;r<N;++r) {
                auto b=low[r*64+j];
                sums[c*pad+r]+=a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
            }
        }
    }
    const int c=lane/8,r=lane%8/step;
    float gate=fold<4*pad>(sums,lane)*scale<true>(scales,c*width+i);
    float weight=1.f/(1.f+expf(-gate));
    float value=r<N ? norm[(4*r+c)*width+i] : 0.f;
    float acc=0;
    #pragma unroll
    for (int k=0;k<4;++k) {
        int src=k*8+r*step;
        acc+=__shfl_sync(0xffffffff,value,src)*__shfl_sync(0xffffffff,weight,src);
    }
    if (lane<8 && lane%step==0 && r<N) output[r*width+i]=acc*.25f;
}
} // namespace ae::stq::projection

void ae::stq::fusion::project_mix(const void* codes,const void* scales,const float* low,const float* norm,
                                  float* x,int n,cudaStream_t stream) {
    const auto* w=static_cast<const unsigned*>(codes);
    const auto* a=reinterpret_cast<const float4*>(low);
    projection::dispatch_rows(n,[&](auto size) {
        projection::up_mix<decltype(size)::value><<<512,dim3(32,4),0,stream>>>(w,scales,a,norm,x);
    });
    cuda::check(cudaGetLastError());
}
