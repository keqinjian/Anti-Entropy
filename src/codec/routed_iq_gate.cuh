#pragma once

// Resident Gate and Up share a route tile. Warps 4..7 hand their results
// to the corresponding Gate warps using the exhausted activation panel.
namespace iq_gate {

#include "codec/routed_iq_frag.cuh"

template<int pairs,class Token>
__device__ __forceinline__ void finish(float2* panel,const float2 (&sum)[pairs],Token token,
                                       float* y,const int* ids,int count,int row) {
    const int warp=threadIdx.y;
    panel+=(warp%4)*pairs*32+threadIdx.x;
    if (warp>=4) {
        #pragma unroll
        for (int j=0;j<pairs;++j) panel[32*j]=sum[j];
    }
    __syncthreads();
    if (warp<4) {
        #pragma unroll
        for (int j=0;j<pairs;++j) {
            const int i=token(j);
            if (i>=count) continue;
            const auto g=sum[j],u=panel[32*j];
            *reinterpret_cast<float2*>(y+ids[i]*512+row)=make_float2(
                g.x*(1.f/(1.f+expf(-g.x)))*u.x,g.y*(1.f/(1.f+expf(-g.y)))*u.y);
        }
    }
}

template<int N,int limbs,class Bank>
__global__ __launch_bounds__(256,2) void pair(const Bank* gate,const Bank* up,
        const Codes<limbs>* x,const float* scales,float* y,const int* offsets,const int* order) {
    static_assert(N==32 || (N==64 && limbs==2));
    [[maybe_unused]] const int lane=threadIdx.x,warp=threadIdx.y,key=blockIdx.y;
    const int e=bucket<true,N>(offsets,key),begin=offsets[e];
    const int first=begin+N*(key-e-begin/N),count=min(N,offsets[e+1]-first);
    if (count<=0) return;
    order+=first;
    constexpr bool predecoded=std::is_same_v<Bank,IQMma>;
    [[maybe_unused]] const Bank* w=(warp<4 ? gate : up)+e*(predecoded ? 64 : 4096);
#if __CUDA_ARCH__ == 700
    if constexpr (!predecoded) {
    // Four planes hold either two alternating K halves for a 32-row tile,
    // or two sets of digits for a 64-row tile. The latter uses each weight
    // and warp exchange once for both sets of 32 routes.
    constexpr int planes=limbs==2 ? 4 : 3;
    __shared__ uint4 storage[planes][32][16];
    __shared__ float gain[2][N];
    __shared__ int ids[N];
    if (count<=16 && (blockIdx.x&1)) return;
    const int id=32*warp+lane;
    if (id<N) ids[id]=order[min(id,count-1)];
    __syncthreads();
    auto tile=[&](auto height) {
        constexpr int active=decltype(height)::value, slices=active==64 ? 2 : 1;
        constexpr int digits=limbs*slices, stages=planes/digits;
        using Strip=volta::Stripe<active==16 ? 16 : 32,Bank>;
        using Stage=uint4[digits][32][16];
        const int packet=active==16 ? 2*(warp%4)+((lane>>3)&1) : warp%4;
        const int row=8*(4*blockIdx.x+packet);
        auto token=[&](int j) {
            return 32*(j/4)+Strip::first_token()+(lane&2)+(j&1)+4*((j/2)%2);
        };
        const int start=2*warp+lane/16;
        int base[active/16];
        #pragma unroll
        for (int j=0;j<active/16;++j) base[j]=ids[start+16*j]/8*8;
        float2 sum[4*slices]={};
        #pragma unroll 1
        for (int sb=0;sb<8;++sb) {
            typename Strip::Sum dots[digits][8]={};
            int2 total{};
            const auto factor=volta::factors<8>(w,row,sb);
            #pragma unroll 1
            for (int h=0;h<2;++h) {
                Strip stripe;
                stripe.template read<8>(w,row,sb,h);
                auto& panel=reinterpret_cast<Stage*>(storage)[h%stages];
                #pragma unroll
                for (int j=0;j<active/16;++j) {
                    const int r=start+16*j,index=base[j]+sb;
                    if (!(lane&15) && !h) gain[sb%2][r]=scales[index];
                    volta::stage(panel+(r/32)*limbs,x[index],r%32,h);
                }
                __syncthreads();
                stripe.apply(panel,dots,total);
                if constexpr (stages==1) __syncthreads();
            }
            #pragma unroll
            for (int j=0;j<4*slices;++j) {
                const int i=(j&1)+4*((j/2)%2),first_digit=(j/4)*limbs;
                const float scale=gain[sb%2][token(j)];
                sum[j].x=fmaf(Strip::template fold<limbs>(dots,total,i,first_digit),factor.x*scale,sum[j].x);
                sum[j].y=fmaf(Strip::template fold<limbs>(dots,total,i+2,first_digit),factor.y*scale,sum[j].y);
            }
        }
        finish(reinterpret_cast<float2*>(storage),sum,token,y,ids,count,row+volta::pair());
    };
    if constexpr (N==64) if (count>32) return tile(std::integral_constant<int,64>{});
    if (count<=16) tile(std::integral_constant<int,16>{});
    else tile(std::integral_constant<int,32>{});
    }
#elif __CUDA_ARCH__ == 750
    if constexpr (!predecoded) {
    __shared__ turing::Panel<limbs,N> panel;
    static_assert(sizeof(panel)<=48*1024);
    const int row=8*(4*blockIdx.x+warp%4);
    float2 sum[N/8]={};
    turing::product<2048>(w+row*8,x,scales,order,0,count,panel,sum);
    auto token=[&](int j) { return 8*j+lane/4; };
    finish(reinterpret_cast<float2*>(panel.codes),sum,token,y,order,count,row+2*(lane%4));
    }
#elif __CUDA_ARCH__ >= 800
    __shared__ int4 codes[limbs][N][16];
    __shared__ Factors<N,8> factors;
    constexpr bool staged=std::is_same_v<Bank,IQ3P>;
    constexpr bool direct=(__CUDA_ARCH__==1200 || __CUDA_ARCH__==860) &&
                          (std::is_same_v<Bank,IQ3S> || std::is_same_v<Bank,IQ3XXS>);
    __shared__ std::conditional_t<direct,Fragments<Bank>,int> strip;
    IQWarpTile* tiles=nullptr;
    Operand* operand=nullptr;
    if constexpr (predecoded) {
        __shared__ Operand operands[8];
        operand=operands+warp;
    }
    if constexpr (staged) {
        __shared__ IQWarpTile weights;
        static_assert(sizeof(weights)+sizeof(codes)+sizeof(factors)<=48*1024);
        tiles=&weights;
    }
    const int row=8*(4*blockIdx.x+warp%4);
    float acc[N/16][4]={};
    auto tile=[&](auto height) {
        if constexpr (direct) {
            static_assert(sizeof(strip)+sizeof(codes)+sizeof(factors)<=48*1024);
            strip.template product<decltype(height)::value>(w+row*8,x,scales,order,count,
                                                            codes,acc,factors.x);
        } else joint_product<2048,decltype(height)::value,staged>(w,row*2,x,scales,order,count,
                                                          codes,acc,nullptr,&factors,tiles,operand);
    };
    if (N==32 && count<=8) tile(std::integral_constant<int,8>{});
    else if (count<=16) tile(std::integral_constant<int,16>{});
    else if (N==64 && count>32) tile(std::integral_constant<int,N>{});
    else tile(std::integral_constant<int,32>{});
    float2 sum[N/8];
    #pragma unroll
    for (int i=0;i<N/8;++i) {
        const auto* a=acc[i/2]+(i%2)*2;
        sum[i]=make_float2(a[0],a[1]);
    }
    __syncthreads();
    auto token=[&](int j) { return 8*j+lane/4; };
    finish(reinterpret_cast<float2*>(codes),sum,token,y,order,count,row+2*(lane%4));
#endif
}

template<class Bank,int limbs>
void launch(const void* gate,const void* up,const float* x,float* y,void* scratch,
            int n,const int* offsets,const int* order,cudaStream_t s) {
    constexpr int N=limbs==2 && iq3_scaled<Bank> ? 64 : 32;
    auto* a=static_cast<Codes<limbs>*>(scratch);
    auto* scales=reinterpret_cast<float*>(a+8*n);
    compress<2048><<<2*n,dim3(32,4),0,s>>>(x,a,scales,order);
    pair<N,limbs><<<dim3(16,256+8*n/N),dim3(32,8),0,s>>>(
        static_cast<const Bank*>(gate),static_cast<const Bank*>(up),a,scales,y,offsets,order);
    check(cudaGetLastError());
}
} // namespace iq_gate
