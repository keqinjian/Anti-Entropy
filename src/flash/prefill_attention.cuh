#pragma once

// One prefill row and one KV head per block. All twelve query heads
// share a single chronological walk over the selected K and V cells.
namespace prefill_attention {
constexpr int heads=qheads/kvheads,lanes=16,teams=head/lanes;
static_assert(heads==12 && teams==16);

struct alignas(16) Window {
    float weights[keep*4+3][heads];
    int offsets[keep+1];
    float peaks[teams][heads];
};
static_assert(sizeof(Window)<=99*1024);

template<class Cell>
__global__ __launch_bounds__(head,1)
void run(const float* __restrict__ q,const Cell* __restrict__ keys,const Cell* __restrict__ values,
         const int* selected,float* out,int pos) {
    extern __shared__ Window window[];
    auto& w=window[0];
    const int first=blockIdx.x*heads,row=blockIdx.x/kvheads,d=threadIdx.x;
    const int base=blockIdx.x%kvheads*head,length=pos+row+1;
    const int complete=length/4,groups=min(complete,keep),cells=4*groups+length%4;
    for (int g=d;g<groups;g+=head) {
        const int id=complete<=keep ? g : selected[row*keep+g];
        w.offsets[g]=id*4*kv+base;
    }
    if (!d) w.offsets[groups]=complete*4*kv+base;

    q+=first*2*head;
    const int lane=d%lanes,team=d/lanes;
    float query[head/lanes][heads];
    #pragma unroll
    for (int j=0;j<head/lanes;++j) {
        #pragma unroll
        for (int h=0;h<heads;++h) query[j][h]=q[2*h*head+lane+j*lanes];
    }
    __syncthreads();

    // The butterfly keeps the 16-lane addition tree but leaves head h
    // with lane h. Pad the last cell to a full warp for the shuffles.
    float peak=-CUDART_INF_F;
    for (int t=team;t<cells+(cells&1);t+=teams) {
        const int cell=t<cells ? t : 0;
        float key[head/lanes];
        history_slice<lanes>(keys,w.offsets[cell/4]+cell%4*kv+lane,key);
        float dot[lanes]{};
        #pragma unroll
        for (int j=0;j<head/lanes;++j) {
            const float v=key[j];
            #pragma unroll
            for (int h=0;h<heads;++h) dot[h]+=__fmul_rn(query[j][h],v);
        }
        const float score=cuda::transpose_sum<8>(dot,lane)/16.f;
        if (lane<heads && t<cells) {
            w.weights[t][lane]=score;
            peak=fmaxf(peak,score);
        }
    }
    if (lane<heads) w.peaks[team][lane]=peak;
    __syncthreads();
    if (d<heads) {
        float high=w.peaks[0][d];
        #pragma unroll
        for (int i=1;i<teams;++i) high=fmaxf(high,w.peaks[i][d]);
        w.peaks[0][d]=high;
    }
    __syncthreads();
    for (int i=d;i<cells*heads;i+=head) {
        auto& a=w.weights[i/heads][i%heads];
        a=expf(a-w.peaks[0][i%heads]);
    }
    __syncthreads();

    // Each channel carries twelve independent value sums. The first
    // twelve threads also carry one denominator each, in the same order.
    float sum[heads]{},mass=0;
    const auto fold=[&](int t,float v) {
        #pragma unroll
        for (int h=0;h<heads;++h) sum[h]+=__fmul_rn(w.weights[t][h],v);
        if (d<heads) mass+=w.weights[t][d];
    };
    #pragma unroll 2
    for (int g=0;g<groups;++g) {
        float v[4];
        history_slice<kv>(values,w.offsets[g]+d,v);
        #pragma unroll
        for (int j=0;j<4;++j) fold(4*g+j,v[j]);
    }
    for (int t=0;t<length%4;++t) fold(groups*4+t,history_at(values,w.offsets[groups]+t*kv+d));
    if (d<heads) w.peaks[0][d]=mass;
    __syncthreads();
    #pragma unroll
    for (int h=0;h<heads;++h)
        out[(first+h)*head+d]=sum[h]/w.peaks[0][h]*sigmoid(q[(2*h+1)*head+d]);
}
} // namespace prefill_attention
