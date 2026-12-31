#pragma once
#include "codec/kv.hpp"
#include <cuda_runtime.h>
#include <type_traits>

namespace ae::kv_i8 {
struct alignas(16) Row {
    signed char code[512];
    float scale[16];
};
static_assert(sizeof(Row)==kv_words(KvStorage::i8)*sizeof(float));

struct Prefix {};
template<class T> constexpr bool packed=std::is_same_v<T,Row> || std::is_same_v<T,Prefix>;

// All lanes in a cooperative store refer to the same row.
template<class T,class P>
__device__ __forceinline__ bool exact(P& bank,size_t& i) {
    if constexpr (std::is_same_v<T,Prefix>) {
        if (i<kv_prefix*512) return true;
        i-=kv_prefix*512;
        bank+=kv_prefix*512;
    }
    return false;
}

template<int lanes>
__device__ __forceinline__ float step(float peak) {
    constexpr unsigned active=0xffffffffu; // Both 16-lane heads participate together.
    #pragma unroll
    for (int d=lanes/2;d;d>>=1)
        peak=fmaxf(peak,__shfl_xor_sync(active,peak,d,lanes));
    return peak*(1.f/127.f);
}

__device__ __forceinline__ signed char quantize(float x,float inv) {
    return static_cast<signed char>(__float2int_rn(fminf(127.f,fmaxf(-127.f,x*inv))));
}

// Adjacent lanes jointly cover an aligned group. Each scale has a single writer.
template<class T>
__device__ __forceinline__ void store(float* bank,size_t i,float x) {
    if (exact<T>(bank,i)) { bank[i]=x; return; }
    auto& r=reinterpret_cast<Row*>(bank)[i/512];
    const int j=int(i%512);
    const float s=step<32>(fabsf(x));
    if (!(j%32)) r.scale[j/32]=s;
    r.code[j]=quantize(x,s>0 ? 1.f/s : 0.f);
}

template<class T>
__device__ __forceinline__ void store_pair(float* bank,size_t i,float x,float y) {
    if (exact<T>(bank,i)) { bank[i]=x; bank[i+16]=y; return; }
    auto& r=reinterpret_cast<Row*>(bank)[i/512];
    const int j=int(i%512);
    const float s=step<16>(fmaxf(fabsf(x),fabsf(y)));
    if (!(j%32)) r.scale[j/32]=s;
    const float inv=s>0 ? 1.f/s : 0.f;
    r.code[j]=quantize(x,inv);
    r.code[j+16]=quantize(y,inv);
}

template<class T>
__device__ __forceinline__ float load(const float* bank,size_t i) {
    if (exact<T>(bank,i)) { return bank[i]; }
    const auto& r=reinterpret_cast<const Row*>(bank)[i/512];
    return float(r.code[i%512])*r.scale[i%512/32];
}

template<class T,int N>
__device__ __forceinline__ void load(const float* bank,size_t i,float (&out)[N]) {
    if (exact<T>(bank,i)) {
        #pragma unroll
        for (int j=0;j<N;++j) out[j]=bank[i+j];
        return;
    }
    static_assert(N>0 && N<=16 && !(N&(N-1)));
    const auto& r=reinterpret_cast<const Row*>(bank)[i/512];
    struct alignas(N) Pack { signed char q[N]; };
    const auto v=*reinterpret_cast<const Pack*>(r.code+i%512);
    const float s=r.scale[i%512/32];
    #pragma unroll
    for (int j=0;j<N;++j) out[j]=float(v.q[j])*s;
}
}
