#include "core/resources.hpp"
#include "codec/dense.cuh"
#include "codec/distinct_rows.hpp"
#include "codec/residency.hpp"
#include "codec/batch.cuh"
#include "execution/qwen_weights.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace ae::cuda;

namespace {
constexpr bool row_map() {
    constexpr int ids[]={5,42,5,7,5,7,42,7};
    ae::codec::DistinctRows<8> index{};
    const auto key=[&](int i){ return ids[i]; };
    if (index.build(8,4,4,key)!=4 || index.order[11]!=0) return false;
    for (int i=0;i<8;++i)
        if (ids[index.order[8+index.order[i]]]!=ids[i]) return false;
    return index.build(8,4,4,[](int i){ return i; })==0;
}
static_assert(row_map());

constexpr auto packed_type=Encoding::Q8x4;
constexpr auto uses=[](unsigned tokens,bool fused) {
    std::array<unsigned,2> hits{};
    ae::codec::WindowDemand{4096,32,tokens}.each(1024,fused,
        [&](unsigned n,unsigned count){ hits[n<1024]+=count; });
    return hits;
};
static_assert(uses(8700,true)==std::array{2u,1u});
static_assert(uses(8192+31,false)==std::array{8u,0u});
static_assert(uses(0,true)==std::array{2u,2u});
static_assert(MatrixPolicy{ae::MatmulMode::fast,89}.retained_bytes(packed_type,2048,12288)==48u<<20);
static_assert(MatrixPolicy{ae::MatmulMode::compensated,89}.retained_bytes(packed_type,2048,12288)==96u<<20);
static_assert(MatrixPolicy{ae::MatmulMode::fast,61}.retained_bytes(packed_type,2048,12288)==96u<<20);
static_assert(MatrixPolicy{ae::MatmulMode::fast,89}.retained_bytes(Encoding::Q8_0,8192,260)==8192*260*2);
static_assert(TensorTile::fit(Encoding::F16,Layout::half,8192,4096,4096,false,96u<<20).direct);
static_assert(TensorTile::fit(packed_type,Layout::pair,8192,3072,4096,false,96u<<20).channels==1024);
static_assert(TensorTile::fit(packed_type,Layout::half,2048,12288,4096,false,96u<<20).channels==12288);

constexpr auto cascade=ae::qwen::prefill_schedule(ae::MatmulMode::cascade);
static_assert(cascade.at(19).routed==RoutedMath::fp32);
static_assert(cascade.at(20).routed==RoutedMath::i8x2);
static_assert(cascade.at(19).dense==ae::MatmulMode::strict);
static_assert(cascade.at(20).dense==ae::MatmulMode::fast);
constexpr auto staged=ae::qwen::prefill_schedule(ae::MatmulMode::staged);
static_assert(staged.at(19).routed==RoutedMath::fp32 && staged.at(20).routed==RoutedMath::i8x3);
static_assert(staged.at(27).dense==ae::MatmulMode::strict && staged.at(28).dense==ae::MatmulMode::fast);

constexpr auto progressive=ae::qwen::prefill_schedule(ae::MatmulMode::progressive);
static_assert(progressive.at(7).routed==RoutedMath::fp32 && progressive.at(8).routed==RoutedMath::i8x3);
static_assert(progressive.at(15).dense==ae::MatmulMode::strict && progressive.at(16).dense==ae::MatmulMode::fast);
static_assert(progressive.at(19).routed==RoutedMath::i8x3 && progressive.at(20).routed==RoutedMath::i8x2);

constexpr auto guarded=ae::qwen::prefill_schedule(ae::MatmulMode::guarded);
constexpr auto tiled=ae::qwen::prefill_schedule(ae::MatmulMode::tiled);
static_assert(tiled.half_start==guarded.half_start && tiled.at(0).compressed_q8);
static_assert(tiled.at(0).routed==RoutedMath::fp32 && tiled.at(16).routed==RoutedMath::i8x2);
static_assert(guarded.at(0).compressed_q8 && !guarded.at(16).compressed_q8);
constexpr MatrixPolicy early{ae::MatmulMode::strict,89,1024,true};
static_assert(early.retained_bytes(packed_type,2048,12288)==27u<<20);
constexpr MatrixPolicy expanded{ae::MatmulMode::strict,89,1024,true,Q8Kernel::automatic};
static_assert(early.select(packed_type,2048,12288,4096,true).q8==Q8Kernel::wide);
static_assert(!early.select(packed_type,2048,12288,1057,true).retained);
static_assert(!expanded.select(packed_type,2048,12288,1023,true).retained);
static_assert(expanded.select(packed_type,2048,12288,1057,true).q8==Q8Kernel::wide);
static_assert(!expanded.select(packed_type,2048,12288,4097,true).retained);
static_assert(expanded.retained_bytes(packed_type,4096,2048)==32u<<20);
static_assert(q8_scratch(2048,12288,4095,false)==(51u<<20)+(16u<<10));
static_assert(early.prepare(packed_type,4096,2048)==Layout::columns);
constexpr auto tail=[](int k,int m,int n) {
    return block_tail(early.select(packed_type,k,m,n,true),packed_type,k,m,n,
                      early.prepare(packed_type,k,m)==Layout::q8_digits);
};
static_assert(tail(2048,12288,255).layout==Layout::columns);
static_assert(tail(2048,12288,256).q8==Q8Kernel::block32 && tail(2048,12288,256).retained);
static_assert(tail(2048,8192,1057).q8==Q8Kernel::block32);
static_assert(tail(2048,8192,1024).q8==Q8Kernel::wide);
static_assert(tail(4096,2048,4095).q8==Q8Kernel::block32 && !tail(4096,2048,4095).retained);
static_assert(tail(4096,2048,4096).layout==Layout::columns);
static_assert(q8_scratch(4096,2048,4095,false,Q8Kernel::block32)==(59u<<20));
static_assert(MatrixPolicy{ae::MatmulMode::strict,70,1024,true}.prepare(packed_type,2048,8192)==Layout::rows);
static_assert(guarded.at(0).routed==RoutedMath::fp32 && guarded.at(1).routed==RoutedMath::i8x3);
static_assert(guarded.at(16).routed==RoutedMath::i8x2 && guarded.at(16).half_min_rows==1024);

constexpr ExpertPolicy ada{89,true};
static_assert(ada.select(RoutedMath::i8x4,Encoding::Q6x4,1023)==RoutedMath::fp32);
static_assert(ada.select(RoutedMath::i8x4,Encoding::Q6x4,1024)==RoutedMath::i8x4);
static_assert(ada.select(RoutedMath::i8x4,Encoding::Q6x4,4096)==RoutedMath::i8x4);
static_assert(ada.select(RoutedMath::i8x4,Encoding::Q6x4,4097)==RoutedMath::fp32);
static_assert(ada.select(RoutedMath::i8x4,Encoding::Q6_K,4096)==RoutedMath::fp32);
static_assert(ExpertPolicy{89,false}.select(RoutedMath::i8x4,Encoding::Q6x4,4096)==RoutedMath::fp32);
static_assert(ada.select(RoutedMath::i8x3,Encoding::Q6x4,4096)==RoutedMath::i8x3);
static_assert(ada.select(RoutedMath::i8x2,Encoding::Q6x4,4096)==RoutedMath::i8x2);
static_assert(ada.select(RoutedMath::i8x2,Encoding::Q6x4,256)==RoutedMath::fp32);
constexpr ExpertPolicy resident_tail{89,true,true};
static_assert(resident_tail.select(guarded.at(15).routed,Encoding::Q6x4,512)==RoutedMath::fp32);
static_assert(resident_tail.select(guarded.at(16).routed,Encoding::Q6x4,255)==RoutedMath::fp32);
static_assert(resident_tail.select(guarded.at(16).routed,Encoding::Q6x4,256)==RoutedMath::i8x3);
static_assert(resident_tail.select(guarded.at(16).routed,Encoding::Q6x4,1024)==RoutedMath::i8x2);
static_assert(ExpertPolicy{70,false}.select(RoutedMath::i8x2,Encoding::Q6x4,4096)==RoutedMath::fp32);

// Three exact binary coefficients give a cheap CPU oracle for every
// output element, including the last panel and the padding of every row.
void project(Dense& dense,Stream& stream,bool packed,bool cache,int wide_rows=0) {
    constexpr int k=2048;
    const int m=wide_rows?8192:packed?512:int(Dense::max_elements/k)+19;
    const int pitch=m+32, n=wide_rows?wide_rows:packed?(cache?1157:1031):35;
    const auto type=packed?Encoding::Q8x4:Encoding::BF16;
    auto coefficient=[](int r,int j) { return ((r*13+j*17+(r^j)*3)%11)<4 ? 2 : -1; };
    std::vector<uint16_t> bytes(m*row_bytes(type,k)/2);
    auto* codes=reinterpret_cast<unsigned char*>(bytes.data());
    for (int i=0;i<m*k;++i) {
        int v=coefficient(i/k,i%k);
        if (packed) {
            if (i%32==0) bytes[i/32*17]=0x3c00;
            codes[i/32*34+2+i%32]=static_cast<unsigned char>(v);
        } else bytes[i]=v>0 ? 0x4000:0xbf80;
    }
    std::vector<float> x(n*k), y(n*pitch,-100);
    for (int i=0;i<n;++i) {
        x[i*k+i%k]=1;
        x[i*k+(i+123)%k]=2;
        x[i*k+(i+1777)%k]=4;
    }
    const bool digits=dense.path(type,k,m,1024,cache).layout==Layout::q8_digits;
    const bool quantized=dense.path(type,k,m,n,cache).layout==Layout::q8_digits;
    const auto bytes_w=digits?early.retained_bytes(type,k,m):size_t(m)*k*4;
    Buffer w(bytes.size()*2), a(x.size()*4), b(y.size()*4), retained(cache?bytes_w:0);
    check(cudaMemcpyAsync(w.data(),bytes.data(),bytes.size()*2,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(a.data(),x.data(),x.size()*4,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(b.data(),y.data(),y.size()*4,cudaMemcpyHostToDevice,stream));
    if (packed) pack_q8_tiles(w.data(),m*k/2048,stream);
    if (cache) dense.retain(type,w.data(),retained.data<float>(),k,m,stream);
    if (!dense.multiply(type,w.data(),a.data<float>(),b.data<float>(),k,m,n,pitch,retained.data()))
        throw std::runtime_error("missing dense projection");
    check(cudaMemcpyAsync(y.data(),b.data(),y.size()*4,cudaMemcpyDeviceToHost,stream));
    stream.wait();
    for (int i=0;i<n;++i) for (int r=0;r<pitch;++r) {
        int expected=r>=m ? -100 : coefficient(r,i%k)+2*coefficient(r,(i+123)%k)
                                            +4*coefficient(r,(i+1777)%k);
        const float tol=quantized && r<m?5e-6f:0;
        if (!(std::abs(y[i*pitch+r]-expected)<=tol))
            throw std::runtime_error("wrong projected row or overwritten padding");
    }
}
}

int main() try {
    ae::require_cuda_host();
    Stream stream;
    Dense dense(stream,true);
    Dense prefix(dense,guarded.at(0));
    project(prefix,stream,true,true,1024);
    project(prefix,stream,true,true,51); // 32,819 tokens after eight full panels
    auto profile=guarded.at(0);
    profile.q8=Q8Kernel::wide;
    Dense wide(dense,profile);
    project(wide,stream,true,true,1057);
    Dense guarded_tail(stream,true,-1,{ae::MatmulMode::fast,RoutedMath::i8x2,1200});
    project(guarded_tail,stream,true,true);
    project(dense,stream,true,false);
    project(dense,stream,true,true);
    project(dense,stream,false,true);
    for (auto mode:{ae::MatmulMode::fast,ae::MatmulMode::compensated}) {
        Dense tensor(stream,true,-1,{mode});
        project(tensor,stream,true,false);
        project(tensor,stream,true,true);
        project(tensor,stream,false,true);
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
