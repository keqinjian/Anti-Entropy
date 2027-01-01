#pragma once

namespace paired_pick {
constexpr unsigned mask=0xffffffffu;
static_assert(experts==512 && active==10 && 3*active<=32);

// Each contiguous warp contributes at most ten winners. Compact in warp
// order, so equal probabilities still arrive in ascending expert ID order
// on every pass. Key zero pads short warps. A zero probability has key 1.
__device__ __forceinline__ void compact(uint2 item,uint2* dst) {
    const unsigned lane=threadIdx.x&31;
#if __CUDA_ARCH__ >= 700
    unsigned rank=__popc(__match_any_sync(mask,item.x)&((1u<<lane)-1));
    #pragma unroll
    for (int i=0;i<32;++i) rank+=__shfl_sync(mask,item.x,i)>item.x;
#else
    // The whole warp participates. Fold the tie break into the existing
    // shuffle ranking when MATCH.ANY is unavailable.
    unsigned rank=0;
    #pragma unroll
    for (int i=0;i<32;++i) {
        const auto key=__shfl_sync(mask,item.x,i);
        rank+=key>item.x || (key==item.x && unsigned(i)<lane);
    }
#endif
    if (rank<active) dst[(threadIdx.x/32)*active+rank]=item;
}

// Independent blocks can use the FP64 units on separate SMs. Both FP32 sums
// retain the single-row softmax order, including rounding before selection.
__global__ void select_row(const float* logits,const Byte* const* directory,Route* out) {
    const unsigned id=threadIdx.x,lane=id&31;
    __shared__ float peaks[16],mass[experts];
    const float x=logits[blockIdx.x*experts+id];
    float peak=x;
    #pragma unroll
    for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(mask,peak,d));
    if (!lane) peaks[id/32]=peak;
    __syncthreads();
    peak=peaks[lane&15];
    #pragma unroll
    for (int d=8;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(mask,peak,d,16));
    const float value=float(exp(double(x-peak)));
    mass[id]=value;
    __syncthreads();
    if (!id) {
        float sum=0;
        #pragma unroll 64
        for (unsigned i=0;i<experts;++i) sum+=mass[i];
        mass[0]=sum;
    }
    __syncthreads();

    // 512 -> 160 -> 50 -> 20 -> 10. The two shorter final warps
    // still have at least ten valid entries each.
    __shared__ uint2 a[16*active],b[5*active];
    const uint2 pad=make_uint2(0,0);
    compact(make_uint2(__float_as_uint(value/mass[0])+1u,id),a);
    __syncthreads();
    if (id<16*active) compact(a[id],b);
    __syncthreads();
    if (id<64) compact(id<5*active ? b[id] : pad,a);
    __syncthreads();
    if (id>=32) return;
    compact(id<2*active ? a[id] : pad,b);
    __syncwarp();
    if (lane>=active) return;

    const auto winner=b[lane];
    auto& route=out[blockIdx.x*active+lane];
    route.slot=directory[winner.y];
    route.first=winner.y; // temporary ID until the cross-row merge
    float total=0;
    #pragma unroll
    for (unsigned j=0;j<active;++j) total+=__uint_as_float(b[j].x-1u);
    route.gain[0]=__uint_as_float(winner.x-1u)/total;
}

// Each lane owns its final descriptor. The first occurrence gathers gains
// from all later occurrences, in the original row order.
__global__ void merge(Route* out,int rows) {
    const unsigned lane=threadIdx.x;
    const bool valid=lane<rows*active;
    const unsigned id=valid ? out[lane].first : experts+lane;
    const float gain=valid ? out[lane].gain[0] : 0.f;
#if __CUDA_ARCH__ >= 700
    unsigned peers=__match_any_sync(mask,id);
#else
    // All 32 lanes (including padding) have distinct or valid expert IDs.
    // Match the same ID set as MATCH.ANY, preserving original row order.
    unsigned peers=0;
    #pragma unroll
    for (int i=0;i<32;++i)
        if (__shfl_sync(mask,id,i)==id) peers|=1u<<i;
#endif
    const bool first=valid && int(lane)==__ffs(peers)-1;
    if (valid) {
        out[lane].first=out[lane].pick[0]=lane;
        out[lane].count=first ? __popc(peers) : 0;
    }
    for (int j=1;j<rows;++j) {
        peers&=peers-1;
        const int peer=peers ? __ffs(peers)-1 : 0;
        const float weight=__shfl_sync(mask,gain,peer);
        if (first && peers) {
            out[lane].pick[j]=peer;
            out[lane].gain[j]=weight;
        }
    }
}

} // namespace paired_pick
