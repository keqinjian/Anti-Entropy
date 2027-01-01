#include "codec/transfer.hpp"
#include "backends/memory.hpp"
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace ae::codec {
namespace {
using cuda::check;
constexpr unsigned packet=256, threads=256, packets=threads/32;
constexpr unsigned page=packet*packets;
constexpr unsigned header=packets*sizeof(unsigned);
constexpr unsigned raw=0xffffffffu;
constexpr std::size_t MiB=1u<<20;

// Warp-local FP32 packets. Eight word planes become seven whenever a single
// exponent nibble covers all lanes. The sign and all 23 mantissa bits remain
// literal. Reserve space for the eighth plane even in coded packets so a wide
// exponent range can be sent immediately, without a length round trip.
__device__ unsigned base_of(const unsigned (&x)[8]) {
    unsigned lo=240,hi=0;
    #pragma unroll
    for (unsigned u:x) {
        const auto e=(u>>23)&255;
        lo=min(lo,e);
        hi=max(hi,e);
    }
    #if __CUDA_ARCH__ >= 800
    lo=__reduce_min_sync(0xffffffffu,lo);
    hi=__reduce_max_sync(0xffffffffu,hi);
    #else
    #pragma unroll
    for (int i=16;i;i/=2) {
        lo=min(lo,__shfl_xor_sync(0xffffffffu,lo,i));
        hi=max(hi,__shfl_xor_sync(0xffffffffu,hi,i));
    }
    #endif
    return hi-lo<16 ? lo<<23 : raw;
}

__device__ unsigned compact(unsigned x,unsigned base) {
    // Keep sign | four exponent bits | mantissa. Seven spare nibbles
    // across the first seven words hold the final word in the same lane.
    return ((x-base)&0x07ffffffu)|((x>>4)&0x08000000u);
}
__device__ unsigned expand(unsigned x,unsigned base) {
    return ((x&0x07ffffffu)+base)|((x&0x08000000u)<<4);
}

__global__ void send_packets(unsigned* out,unsigned* bases,const unsigned* in) {
    const unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    const unsigned k=blockIdx.x*packets+warp;
    const auto i=k*packet+lane;
    unsigned x[8];
    #pragma unroll
    for (unsigned j=0;j<8;++j) x[j]=in[i+j*32];
    const unsigned base=base_of(x);
    __shared__ unsigned offsets[packets];
    if (!lane) offsets[warp]=base;
    __syncthreads();
    if (threadIdx.x<packets) bases[blockIdx.x*packets+threadIdx.x]=offsets[threadIdx.x];
    if (base!=raw) {
        const unsigned last=compact(x[7],base);
        #pragma unroll
        for (unsigned j=0;j<7;++j) x[j]=compact(x[j],base)|((last>>(4*j))<<28);
    } else out[i+7*32]=x[7];
    #pragma unroll
    for (unsigned j=0;j<7;++j) out[i+j*32]=x[j];
}

__global__ void receive_packets(unsigned* out,const unsigned* src,const unsigned* bases) {
    const unsigned k=blockIdx.x*packets+threadIdx.x/32;
    const auto i=k*packet+threadIdx.x%32;
    unsigned x[8];
    const unsigned base=bases[k];
    #pragma unroll
    for (unsigned j=0;j<7;++j) x[j]=src[i+j*32];
    if (base!=raw) {
        unsigned last=0;
        #pragma unroll
        for (unsigned j=0;j<7;++j) {
            last|=(x[j]>>28)<<(4*j);
            x[j]=expand(x[j],base);
        }
        x[7]=expand(last,base);
    } else x[7]=src[i+7*32];
    #pragma unroll
    for (unsigned j=0;j<8;++j) out[i+j*32]=x[j];
}

struct Slot {
    unsigned* host;
    unsigned* target;
    unsigned pages,n;

    unsigned* directory() const { return host+pages*page; }
    std::size_t payload() const {
        const auto coded=std::count_if(directory(),directory()+pages*packets,
                                       [](unsigned v){return v!=raw;});
        return n*sizeof(unsigned)+pages*header-coded*128;
    }
    void send(const unsigned* source,cudaStream_t stream) const {
        if (pages) {
            send_packets<<<pages,threads,0,stream>>>(host,directory(),source);
            check(cudaGetLastError());
        } else check(cudaMemcpyAsync(host,source,n*4,cudaMemcpyDeviceToHost,stream));
    }
    void receive(cudaStream_t stream) const {
        if (pages) {
            receive_packets<<<pages,threads,0,stream>>>(target,host,directory());
            check(cudaGetLastError());
        } else check(cudaMemcpyAsync(target,host,n*4,cudaMemcpyHostToDevice,stream));
    }
};
}

Transfer transfer_fp32(float* dst,const float* src,std::size_t count,Endpoint to,Endpoint from,
                       void* pinned,std::size_t capacity,TransferMode mode,TransferProfile* profile) {
    if (capacity<4) throw std::invalid_argument("empty FP32 bridge");
    using Clock=std::chrono::steady_clock;
    const auto limit=std::min<std::size_t>(capacity,1ull<<30);
    const bool pipeline=mode!=TransferMode::serial && capacity>=256;
    constexpr unsigned tile_pages=4*MiB/(page*4);
    const std::size_t stride=pipeline ? (limit/2&~std::size_t{127}) : limit;
    // A full packet directory must fit after aligning both halves.
    const auto fit=std::min<std::size_t>(tile_pages,stride/(page*4+header));
    const auto chunk=fit && pipeline ? fit*page : stride/4;
    // A fresh probe costs four tiles. Reuse a prior result on shorter
    // banks but keep the small fragments on ordinary DMA.
    if (mode==TransferMode::adaptive && profile && count*4>=16*MiB) mode=profile->choice;
    const bool probe=mode==TransferMode::adaptive && count*4>=32*MiB && chunk*4>=MiB;
    bool packed=mode==TransferMode::packed;
    Clock::duration reference{};
    auto* bridge=static_cast<unsigned*>(pinned);
    auto* target=reinterpret_cast<unsigned*>(dst);
    auto* source=reinterpret_cast<const unsigned*>(src);
    Transfer result{count*4,0};
    Slot pending{};
    for (unsigned step=0;count || pending.n;++step) {
        const auto start=probe && (step==1 || step==3) ? Clock::now() : Clock::time_point{};
        Slot next{};
        if (count) {
            auto n=unsigned(std::min(count,chunk));
            const auto pages=packed && fit ? n/page : 0u;
            if (pages) n=pages*page;
            next={bridge+(pipeline ? step%2 : 0)*(stride/4),target,pages,n};
            check(cudaSetDevice(from.device));
            next.send(source,from.stream);
            count-=n;
            source+=n;
            target+=n;
        }
        if (pending.n) {
            check(cudaSetDevice(to.device));
            pending.receive(to.stream);
            result.wire+=pending.payload();
            check(cudaStreamSynchronize(to.stream));
        }
        if (next.n) {
            check(cudaSetDevice(from.device));
            check(cudaStreamSynchronize(from.stream));
            if (!pipeline) {
                check(cudaSetDevice(to.device));
                next.receive(to.stream);
                check(cudaStreamSynchronize(to.stream));
                result.wire+=next.n*4;
                next={};
            }
        }
        // Compare two full, overlapped steps. The other steps are the fill
        // and the format transition. Every sample advances the real copy.
        if (probe && step==1) {
            reference=Clock::now()-start;
            packed=true;
        } else if (probe && step==3) {
            packed=(Clock::now()-start)*100<reference*97;
            if (profile) profile->choice=packed ? TransferMode::packed : TransferMode::piped;
        }
        pending=next;
    }
    return result;
}

void Handoff::copy_bytes(void* dst,const void* src,std::size_t bytes) {
    totals.bytes+=bytes;
    totals.wire+=bytes;
    for (std::size_t i=0;i<bytes;i+=capacity) {
        const auto n=std::min(bytes-i,capacity);
        check(cudaSetDevice(from.device));
        check(cudaMemcpyAsync(bridge,static_cast<const std::byte*>(src)+i,n,cudaMemcpyDeviceToHost,from.stream));
        check(cudaStreamSynchronize(from.stream));
        check(cudaSetDevice(to.device));
        check(cudaMemcpyAsync(static_cast<std::byte*>(dst)+i,bridge,n,cudaMemcpyHostToDevice,to.stream));
        check(cudaStreamSynchronize(to.stream));
    }
}
}
