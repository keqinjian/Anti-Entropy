#pragma once
#include "backends/warp.cuh"

namespace ae::draft::screen {
// A draft-only index. Sixteen vocabulary rows form one MMA tile. Store the
// four operand registers of a lane as four bit planes in one word.
constexpr int group=64;
// Spread neighbouring vocabulary entries (notably digits and punctuation)
// over different groups so that they do not eliminate each other.
template<int V>
__device__ int token(int row) { return row%group*(V/group)+row/group; }
__global__ void scales(const signed char* head,float* scale,int width) {
    const int row=blockIdx.x;
    float sum=0;
    for (int j=threadIdx.x;j<width;j+=256) sum+=abs(int(head[row*width+j]));
    __shared__ float partial[8];
    for (int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
    if (threadIdx.x%32==0) partial[threadIdx.x/32]=sum;
    __syncthreads();
    if (threadIdx.x==0) {
        float total=0;
        for (float v:partial) total+=v;
        // Four-level symmetric quantizer, with a threshold near one stddev.
        scale[row]=total*(0.62f/width);
    }
}
template<int H,int V>
__global__ void pack(const signed char* head,const float* scale,const float* weight_scale,
                     unsigned* index,float* packed_scale) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int m=i/H*16+i%32/4,k=(i%H)/32*32+(i%4)*4;
    unsigned data=0;
    #pragma unroll
    for (int j=0;j<4;j++) {
        int slot=m+(j%2)*8,r=token<V>(slot);
        if (j<2 && k==0) packed_scale[slot]=weight_scale[r]*scale[r];
        #pragma unroll
        for (int b=0;b<4;b++) {
            int w=head[r*H+k+(j/2)*16+b];
            // Codes 0,1,2,3 represent +1,+3,-3,-1.
            unsigned code=(w<0?3u:0u) ^ unsigned(abs(w)>2.f*scale[r]);
            data|=code<<(8*b+2*j);
        }
    }
    index[i]=data;
}
__device__ unsigned expand(unsigned word) {
    const unsigned q=word&0x03030303u;
    return (q*2+0x01010101u) | (q&0x02020202u)*126u;
}
template<int H,int V>
__global__ void search(const unsigned* index,const int* query,float* logits,const float* index_scale) {
#if __CUDA_ARCH__ >= 800
    const int id=blockIdx.x*blockDim.x+threadIdx.x,lane=id%32;
    const int m=id/32*16+lane/4,n=lane%4*2;
    index+=id/32*H+lane;
    query+=lane/4*(H/4)+lane%4;
    int a=0,b=0,c=0,d=0;
    #pragma unroll 8
    for (int k=0;k<H/32;++k) {
        unsigned w=index[k*32];
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            :"+r"(a),"+r"(b),"+r"(c),"+r"(d)
            :"r"(expand(w)),"r"(expand(w>>2)),"r"(expand(w>>4)),"r"(expand(w>>6)),
             "r"(query[k*8]),"r"(query[k*8+4]));
    }
    float l=index_scale[m],r=index_scale[m+8];
    logits[n*V+m]=a*l; logits[n*V+m+8]=c*r;
    if (n<6) { logits[(n+1)*V+m]=b*l; logits[(n+1)*V+m+8]=d*r; }
#endif
}
// Recompute the strongest candidate of each group with the original INT8
// head. A fixed shortlist makes the whole path CUDA-graph compatible.
template<int H,int V>
__global__ void refine(const float* logits,const int* head,const int* query,
                       const float* weights,const float* activations,float* scores,int* ids) {
    const int t=blockIdx.y,slot=blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    const int base=slot*group;
    logits+=t*V+base;
    int winner=logits[lane+32]>logits[lane]?lane+32:lane;
    float best=logits[winner];
    for (int d=16;d;d/=2) {
        float other=__shfl_xor_sync(0xffffffff,best,d);
        int j=__shfl_xor_sync(0xffffffff,winner,d);
        if (other>best || (other==best && j<winner)) best=other,winner=j;
    }
    const int id=token<V>(base+winner);
    int acc=0;
    #pragma unroll
    for (int k=lane;k<H/4;k+=32)
        acc=cuda::signed_byte_dot(head[id*(H/4)+k],query[t*(H/4)+k],acc);
    for (int d=16;d;d/=2) acc+=__shfl_down_sync(0xffffffff,acc,d);
    if (!lane) {
        int i=t*(V/group)+slot;
        ids[i]=id;
        scores[i]=float(acc)*(weights[id]*activations[t]);
    }
}
} // namespace ae::draft::screen
