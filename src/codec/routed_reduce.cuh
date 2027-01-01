#pragma once

// Per-channel reduction keeps the same eight FP32 multiply-adds in rank order.
// The scratch stores only the most recent strip, in original route order.
__global__ void reduce_strip(float2* output,const float2* shared,const float* score,
                             const float2* routed,const Routes* top) {
    const int row=blockIdx.x, lane=threadIdx.x;
    const int col=row*1024+lane;
    float2 y{};
    #pragma unroll
    for (int rank=0;rank<8;++rank) {
        const float2 v=routed[(row*8+rank)*blockDim.x+lane];
        const float a=top[row].weights[rank];
        y.x+=a*v.x;
        y.y+=a*v.y;
    }
    const float a=1.f/(1.f+expf(-score[row]));
    const float2 v=shared[col];
    output[col]=make_float2(y.x+v.x*a,y.y+v.y*a);
}

template<int limbs,int N,class Bank>
void reduce_down(const Bank* weights,const float* h,float* routed,int n,const Routes* top,
                 const int* offsets,const int* order,void* scratch,float* x,
                 const float* shared,const float* score,cudaStream_t stream) {
    // Alternate expert traversal so the next slice starts on hot rows.
    const int channels=n>2048 ? 128 : 256;
    auto* codes=static_cast<Codes<limbs>*>(scratch);
    auto* scales=reinterpret_cast<float*>(codes+n*16);
    compress<512,limbs,false,std::is_same_v<Bank,Q4>><<<n*4,dim3(32,4),0,stream>>>(h,codes,scales,order);
    const dim3 grid(channels/64,256+n*8/N);
    // Q6x4 packs sixteen 512-input rows per tile. Native rows use two
    // 256-value blocks and keep the full expert pitch across strips.
    constexpr bool packed=std::is_same_v<Bank,Tile>;
    constexpr int stride=packed ? 0 : 4096*sizeof(Bank);
    for (int start=0;start<2048;start+=channels) {
        const auto* strip=weights+(packed ? start/16 : start*2);
        grouped_int8<512,N,8,limbs,Bank><<<grid,dim3(32,8),0,stream>>>(
            strip,nullptr,codes,scales,routed,offsets,order,(start&channels)!=0,nullptr,false,stride);
        reduce_strip<<<n,channels/2,0,stream>>>(
            reinterpret_cast<float2*>(x+start),reinterpret_cast<const float2*>(shared+start),
            score,reinterpret_cast<const float2*>(routed),top);
    }
}
