#pragma once

// A full group of twelve query heads shares one walk over K and V.
// At 96 KiB the reduction borrows the first 16 rows. Those scores
// and up to three trailing cells stay in registers until needed.
// With more room, cache group offsets and use separate reduction rows.
namespace prefill_attention {
constexpr int heads=qheads/kvheads, lanes=16, teams=head/lanes, capacity=keep*4;
static_assert(heads==12 && teams==16);

constexpr int compact_bytes=capacity*heads*sizeof(float);
constexpr int full_bytes=(capacity+3+teams)*heads*sizeof(float)+(keep+1)*sizeof(int);
static_assert(compact_bytes==96*1024 && full_bytes<=99*1024);

template<bool compact,class Cell>
__global__ __launch_bounds__(head,1)
void run(const float* __restrict__ q,const Cell* __restrict__ keys,const Cell* __restrict__ values,
         const int* selected,float* out,int pos) {
    extern __shared__ float scores[][heads];
    auto* w=scores;
    auto* peaks=compact ? w : w+capacity+3;
    const int first=blockIdx.x*heads,row=blockIdx.x/kvheads,d=threadIdx.x;
    const int base=blockIdx.x%kvheads*head,length=pos+row+1;
    const int complete=length/4,groups=min(complete,keep),cells=4*groups+length%4;
    const auto locate=[&](int g) {
        const int id=complete<=keep ? g : selected[row*keep+g];
        return id*4*kv+base;
    };
    [[maybe_unused]] int* offsets=nullptr;
    if constexpr (!compact) {
        offsets=reinterpret_cast<int*>(peaks+teams);
        for (int g=d;g<groups;g+=head) offsets[g]=locate(g);
        if (!d) offsets[groups]=complete*4*kv+base;
    }
    const auto offset=[&](int g) {
        if constexpr (compact) return g<groups ? locate(g) : complete*4*kv+base;
        else return offsets[g];
    };
    q+=first*2*head;
    const int lane=d%lanes,team=d/lanes;
    float query[head/lanes][heads];
    #pragma unroll
    for (int j=0;j<head/lanes;++j) {
        #pragma unroll
        for (int h=0;h<heads;++h) query[j][h]=q[2*h*head+lane+j*lanes];
    }

    if constexpr (!compact) __syncthreads();
    float peak=-CUDART_INF_F;
    [[maybe_unused]] float early=0,tail=0;
    for (int t=team;t<cells+(cells&1);t+=teams) {
        const int cell=t<cells ? t : 0;
        const int index=offset(cell/4);
        float key[head/lanes];
        history_slice<lanes>(keys,index+cell%4*kv+lane,key);
        float dot[lanes]{};
        #pragma unroll
        for (int j=0;j<head/lanes;++j) {
            #pragma unroll
            for (int h=0;h<heads;++h) dot[h]+=__fmul_rn(query[j][h],key[j]);
        }
        const float score=cuda::transpose_sum<8>(dot,lane)/16.f;
        if (lane<heads && t<cells) {
            if (compact && t<teams) early=score;
            else if (compact && t>=capacity) tail=score;
            else w[t][lane]=score;
            peak=fmaxf(peak,score);
        }
    }
    if (lane<heads) peaks[team][lane]=peak;
    __syncthreads();
    if (d<heads) {
        float high=peaks[0][d];
        #pragma unroll
        for (int i=1;i<teams;++i) high=fmaxf(high,peaks[i][d]);
        peaks[0][d]=high;
    }
    __syncthreads();
    const int end=compact ? min(cells,capacity) : cells;
    for (int i=(compact ? teams*heads : 0)+d;i<end*heads;i+=head) {
        auto& a=w[i/heads][i%heads];
        a=expf(a-peaks[0][i%heads]);
    }
    if constexpr (compact) {
        if (lane<heads) {
            early=expf(early-peaks[0][lane]);
            if (cells>capacity) tail=expf(tail-peaks[0][lane]);
        }
        __syncthreads();
        if (lane<heads) w[team][lane]=early;
    }
    __syncthreads();

    float sum[heads]{},mass=0;
    const auto fold=[&](int t,float v) {
        #pragma unroll
        for (int h=0;h<heads;++h) sum[h]+=__fmul_rn(w[t][h],v);
        if (d<heads) mass+=w[t][d];
    };
    #pragma unroll 2
    for (int g=0;g<groups;++g) {
        float v[4];
        history_slice<kv>(values,offset(g)+d,v);
        #pragma unroll
        for (int j=0;j<4;++j) fold(4*g+j,v[j]);
    }
    if (compact && cells>capacity) {
        __syncthreads();
        if (lane<heads && team<3) w[team][lane]=tail;
        __syncthreads();
    }
    for (int t=0;t<length%4;++t)
        fold((compact ? (groups*4)%capacity : groups*4)+t,history_at(values,offset(groups)+t*kv+d));
    if constexpr (compact) __syncthreads();
    if (d<heads) peaks[0][d]=mass;
    __syncthreads();
    #pragma unroll
    for (int h=0;h<heads;++h)
        out[(first+h)*head+d]=sum[h]/peaks[0][h]*sigmoid(q[(2*h+1)*head+d]);
}
} // namespace prefill_attention
