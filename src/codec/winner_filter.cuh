#pragma once
#include "backends/greedy.cuh"
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <math_constants.h>

namespace ae::cuda::bounded {
// One witness per disjoint bucket. The kth largest exact witness
// cannot exceed the true kth logit. Reject only below this lower bound.
constexpr int buckets=256;
template<int cols,class Panel>
__global__ void witnesses(Panel w,const float* x,const float* y,int rows,float* partial) {
    const int j=blockIdx.y,lane=threadIdx.x;
    int pick=-1;
    float best=-CUDART_INF_F;
    for(int r=blockIdx.x*32+lane;r<rows;r+=buckets*32) {
        const float f=y[j*rows+r];
        if(f>best){ best=f; pick=r; }
    }
    #pragma unroll
    for(int step=16;step;step/=2){
        const auto v=__shfl_down_sync(0xffffffffu,best,step);
        const auto id=__shfl_down_sync(0xffffffffu,pick,step);
        if(v>best){best=v;pick=id;}
    }
    pick=__shfl_sync(0xffffffffu,pick,0);
    const float score=pick<0?-CUDART_INF_F:w.dot(pick,x+j*cols,lane);
    if(!lane)partial[j*buckets+blockIdx.x]=isfinite(score)?score:-CUDART_INF_F;
}
template<class Scratch>
__global__ void cutoff(Scratch* a,const float* partial,int k) {
    using Sort=cub::BlockRadixSort<float,buckets,1>;
    __shared__ Sort::TempStorage temp;
    float key[1]={partial[blockIdx.x*buckets+threadIdx.x]};
    Sort(temp).SortDescending(key);
    if(threadIdx.x==k-1)a[blockIdx.x].seed=key[0];
}

template<int cols,class Panel,class Scratch>
__global__ void anchor(Panel w,const float* x,Scratch* a,const int* ids) {
    const int j=blockIdx.x,i=threadIdx.x;
    const auto value=w.dot(max(0,ids[j]),x+j*cols,i);
    if(!i) a[j].seed=(ids[j]<0 || !isfinite(value)) ? -CUDART_INF_F : value;
}
template<int cols,class Panel,class Scratch>
__global__ void refine(Panel w,const float* x,const Scratch* a,float* y,int rows) {
    const int j=blockIdx.y,lane=threadIdx.x;
    const int first=(blockIdx.x*blockDim.y+threadIdx.y)*32;
    const int r=first+lane;
    if (r>=rows) return;
    const auto s=a[j].error, h=w.norms[r];
    const float margin=fmaf(s.x,h.x,s.y*h.y);
    // Include ties and unordered comparisons. Preserve the original FP32
    // accumulation order in every row which can still win.
    auto bits=__ballot_sync(0xffffffff,!(__fadd_ru(y[j*rows+r],margin)<a[j].seed));
    while(bits) {
        const int k=first+__ffs(bits)-1;
        const auto value=w.dot(k,x+j*cols,lane);
        if (!lane) y[j*rows+k]=value;
        bits&=bits-1;
    }
}

// The caller supplies the estimate, its two norm factors, and an
// exact warp dot in the model's own reduction order. Only top-k values
// are promised exact. Other scores are private proposal hints.
template<int cols,class Panel,class Scratch>
void filter(Panel w,const float* x,Scratch* a,int rows,int n,int* ids,float* y,
            float* scratch,cudaStream_t stream,int k) {
    if (k==1) {
        greedy(y,ids,rows,n,stream,scratch);
        anchor<cols><<<n,32,0,stream>>>(w,x,a,ids);
    } else {
        witnesses<cols><<<dim3(buckets,n),32,0,stream>>>(w,x,y,rows,scratch);
        cutoff<<<n,buckets,0,stream>>>(a,scratch,k);
    }
    refine<cols><<<dim3(rows/128,n),dim3(32,4),0,stream>>>(w,x,a,y,rows);
}
} // namespace ae::cuda::bounded
