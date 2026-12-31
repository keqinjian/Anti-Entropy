#include "draft_ops.cuh"
#include "codec/draft_rows.cuh"
#include "backends/greedy.cuh"
#include "backends/warp.cuh"
#include <type_traits>
#include "codec/matvec.detail.cuh"
#include <cuda_runtime.h>

#include "head_screen.cuh"

namespace ae::flash::gpu {
namespace {
constexpr int channels=2560, streams=4;

// Match the 16-lane FP32 sum used by the other Flash norms. Each half warp
// reduces one row, separately for the embedding and the four-stream hidden state.
__global__ void normalize(const float* emb,const float* hidden,const float* gamma_e,
                          const float* gamma_h,float* en,float* hn) {
    const bool h=threadIdx.y!=0;
    const int size=h ? channels*streams : channels;
    const int base=blockIdx.x*size;
    const auto* x=(h ? hidden : emb)+base;
    const auto* gamma=h ? gamma_h : gamma_e;
    auto* out=(h ? hn : en)+base;
    float sum=0.f;
    #pragma unroll 8
    for (int k=threadIdx.x;k<size;k+=16) sum+=__fmul_rn(x[k],x[k]);
    #pragma unroll
    for (int d=8;d;d/=2) sum+=__shfl_down_sync(0xffffffffu,sum,d,16);
    const float inv=1.f/sqrtf(__shfl_sync(0xffffffffu,sum,0,16)/size+1.e-6f);
    #pragma unroll 8
    for (int k=threadIdx.x;k<size;k+=16) out[k]=x[k]*inv*gamma[k];
}

__global__ void broadcast(const float* e,const float* h,float* out) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    const int start=blockIdx.y*channels*streams+k;
    const float x=e[blockIdx.y*channels+k];
    #pragma unroll
    for (int j=0;j<streams;++j) out[start+j*channels]=h[start+j*channels]+x;
}

// Eight outputs per block keep narrow decode batches spread over the SMs.
// Each half warp applies the same Q8 row to the token's four streams.
__global__ void hidden_dot(const cuda::detail::Q8* weights,const float* hidden,
                           const float* embedding,float* out) {
    const int row=blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    const int base=blockIdx.y*streams*channels;
    const auto* w=weights+row*(channels/32);
    float sum[streams]{};
    #pragma unroll 4
    for (int k=lane;k<channels;k+=16) {
        const float v=cuda::detail::value(w,k);
        #pragma unroll
        for (int j=0;j<streams;++j)
            sum[j]+=__fmul_rn(v,hidden[base+j*channels+k]);
    }
    #pragma unroll
    for (int d=8;d;d/=2) {
        #pragma unroll
        for (int j=0;j<streams;++j)
            sum[j]+=__shfl_down_sync(0xffffffffu,sum[j],d,16);
    }
    if (!lane) {
        const float bias=embedding[blockIdx.y*channels+row];
        #pragma unroll
        for (int j=0;j<streams;++j) out[base+j*channels+row]=sum[j]+bias;
    }
}

template<class T>
__global__ void gather(const T* src,const int* vocab,int stride,T* dst) {
    src+=std::size_t(vocab[blockIdx.x])*stride;
    dst+=std::size_t(blockIdx.x)*stride;
    for (int k=threadIdx.x;k<stride;k+=blockDim.x) dst[k]=src[k];
}

__global__ void map_token(const int* vocab,int* id) {
    if (*id>=0) *id=vocab[*id];
}

// Keep each vocabulary row contiguous for sparse RT reads. Its ten
// blocks occupy 65 sectors, plus the half scales at the end of the tile.
constexpr int head_blocks=channels/256;
struct HeadTile {
    struct Row {
        struct Plane { unsigned lo[32]; unsigned short hi[32]; };
        Plane bits[head_blocks];
        signed char scales[head_blocks][16];
    } rows[8];
    __half d[8][head_blocks];
};
static_assert(sizeof(HeadTile)==8*head_blocks*sizeof(cuda::detail::Q6));

__global__ void pack_tiles(HeadTile* tiles) {
    const int row=threadIdx.y,lane=threadIdx.x;
    constexpr int words=sizeof(HeadTile)/sizeof(unsigned);
    __shared__ unsigned raw[words];
    auto& tile=tiles[blockIdx.x];
    for (int i=32*row+lane;i<words;i+=256) raw[i]=reinterpret_cast<const unsigned*>(&tile)[i];
    __syncthreads();
    auto& dst=tile.rows[row];
    for (int b=0;b<head_blocks;++b) {
        const auto& src=reinterpret_cast<const cuda::detail::Q6*>(raw)[row*head_blocks+b];
        dst.bits[b].lo[lane]=src.lo[lane]|src.lo[32+lane]<<8|src.lo[64+lane]<<16|unsigned(src.lo[96+lane])<<24;
        dst.bits[b].hi[lane]=src.hi[lane]|src.hi[32+lane]<<8;
        if (lane<16) dst.scales[b][lane]=src.scales[lane];
        if (!lane) tile.d[row][b]=src.d;
    }
}

__device__ __forceinline__ float weight(const HeadTile* tiles,int id,int b,int plane,int lane) {
    const auto& tile=tiles[id/8];
    const auto& row=tile.rows[id%8];
    const auto lo=row.bits[b].lo[lane]>>((plane/4*2+plane%2)*8+plane/2%2*4);
    const auto hi=row.bits[b].hi[lane]>>(2*plane);
    const float d=__half2float(tile.d[id%8][b])*row.scales[b][plane*2+lane/16];
    return d*(int((lo&15)|((hi&3)<<4))-32);
}
__device__ __forceinline__ float weight(const cuda::detail::Q6* w,int id,int b,int plane,int lane) {
    return cuda::detail::q6(w[id*head_blocks+b],plane,lane);
}

// Keep short pieces, then select one token from each group of distant IDs
// by the preceding target distribution. This also admits words missing
// from the fixed RT vocabulary. Each selected row retains the Q6 FMA order.
template<int rows,bool guided,class T>
__global__ void selected_dot(const T* weights,const int* ids,const float* prior,
                             const float* hidden,float* scores,int count) {
    const int row=blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    if (row>=count) return;
    const int id=guided ? (row<guide_prefix ? row :
        cuda::draft_row<guide_ways>(row,count-guide_prefix,prior,scores)) : ids ? ids[row] : row;
    float sum[rows==3 ? 4 : rows]{};
    #pragma unroll 1
    for (int b=0;b<head_blocks;++b) {
        #pragma unroll
        for (int j=0;j<8;++j) {
            const int k=256*b+32*j+lane;
            const auto v=weight(weights,id,b,j,lane);
            if constexpr (rows==3) {
                const auto a=reinterpret_cast<const float4*>(hidden)[k];
                sum[0]=fmaf(v,a.x,sum[0]);
                sum[1]=fmaf(v,a.y,sum[1]);
                sum[2]=fmaf(v,a.z,sum[2]);
            } else {
                #pragma unroll
                for (int t=0;t<rows;++t) sum[t]=fmaf(v,hidden[t*channels+k],sum[t]);
            }
        }
    }
    const auto dot=cuda::transpose_sum(sum,lane);
    if (lane<rows) scores[guided ? id : lane*count+row]=dot;
}

template<bool guided>
void selected(cudaStream_t s,Matrix full,const int* ids,const float* prior,int count,const float* x,float* y) {
    auto run=[&](const auto* data) {
        selected_dot<1,guided><<<(count+3)/4,dim3(32,4),0,s>>>(data,ids,prior,x,y,count);
    };
    if (full.code==Code::Q6Split) run(reinterpret_cast<const screen::Tile*>(full.weights));
    else if (full.code==Code::Q6Head) run(reinterpret_cast<const HeadTile*>(full.weights));
    else run(reinterpret_cast<const cuda::detail::Q6*>(full.weights));
}
} // namespace

void pack_head(cudaStream_t s,Byte* data,int count) {
    pack_tiles<<<count/8,dim3(32,8),0,s>>>(reinterpret_cast<HeadTile*>(data));
}

void packed_head(cudaStream_t s,Matrix m,const float* x,float* y,int rows) {
    auto run=[&](const auto* w) {
        auto launch=[&](auto n) {
            selected_dot<decltype(n)::value,false><<<m.out/8,dim3(32,8),0,s>>>(w,nullptr,nullptr,x,y,m.out);
        };
        if (rows==3) launch(std::integral_constant<int,3>{});
        else if (rows==2) launch(std::integral_constant<int,2>{});
        else launch(std::integral_constant<int,1>{});
    };
    if (m.code==Code::Q6Split) run(reinterpret_cast<const screen::Tile*>(m.weights));
    else run(reinterpret_cast<const HeadTile*>(m.weights));
}

void indexed_head(cudaStream_t s,Matrix full,const int* ids,int count,const float* hidden,float* scores) {
    selected<false>(s,full,ids,nullptr,count,hidden,scores);
}

void guided_head(cudaStream_t s,Matrix full,const float* prior,const float* hidden,float* scores) {
    const int stride=(full.out-guide_prefix)/guide_ways;
    const int count=guide_prefix+stride;
    selected<true>(s,full,nullptr,prior,count,hidden,scores);
}

void draft_norm(cudaStream_t s,const float* emb,const float* hidden,const float* gamma_e,
                const float* gamma_h,float* en,float* hn,int rows) {
    normalize<<<rows,dim3(16,2),0,s>>>(emb,hidden,gamma_e,gamma_h,en,hn);
}

void draft_merge(cudaStream_t s,const float* fc_e,const float* fc_h,float* residual,int rows) {
    broadcast<<<dim3(channels/256,rows),256,0,s>>>(fc_e,fc_h,residual);
}

void draft_hidden(cudaStream_t s,Matrix fc_h,const float* hidden,const float* fc_e,float* residual,int rows) {
    const auto* w=reinterpret_cast<const cuda::detail::Q8*>(fc_h.weights);
    hidden_dot<<<dim3(channels/8,rows),dim3(16,8),0,s>>>(w,hidden,fc_e,residual);
}

void draft_head(cudaStream_t s,Matrix full,const int* vocab,int count,Byte* dest) {
    if (full.stride%4==0) {
        gather<<<count,128,0,s>>>(reinterpret_cast<const unsigned*>(full.weights),vocab,
                                  full.stride/4,reinterpret_cast<unsigned*>(dest));
    } else {
        gather<<<count,128,0,s>>>(full.weights,vocab,full.stride,dest);
    }
}

void draft_pick(cudaStream_t s,const float* logits,const int* vocab,int count,int* id,float* scratch,float* upper) {
    cuda::greedy(logits,id,count,1,s,scratch,upper);
    if (vocab) map_token<<<1,1,0,s>>>(vocab,id);
}
} // namespace ae::flash::gpu
