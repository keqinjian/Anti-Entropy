#include "core/resources.hpp"
#include "backends/qwen_ops.cuh"
#include "codec/dense.cuh"
#include "codec/distinct_rows.hpp"
#include "codec/expert_pull.hpp"
#include "codec/residency.hpp"
#include "codec/batch.cuh"
#include "codec/gated.cuh"
#include "execution/qwen_weights.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <iostream>
#include <numeric>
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
static_assert(MatrixPolicy{ae::MatmulMode::strict,86,1024,true}.retained_bytes(packed_type,2048,12288)==27u<<20);
static_assert(MatrixPolicy{ae::MatmulMode::strict,120,1024,true}.prepare(packed_type,2048,8192)==Layout::q8_digits);
static_assert(MatrixPolicy{ae::MatmulMode::strict,75,1024,true}.prepare(packed_type,2048,8192)==Layout::pair);
static_assert(MatrixPolicy{ae::MatmulMode::strict,61,1024,true}.prepare(packed_type,2048,8192)==Layout::rows);
static_assert(MatrixPolicy{ae::MatmulMode::strict,86}.prepare(packed_type,2048,8192)==Layout::columns);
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
constexpr MatrixPolicy volta{ae::MatmulMode::strict,70,1024,true};
static_assert(volta.prepare(packed_type,2048,8192)==Layout::pair);
static_assert(volta.retained_bytes(packed_type,2048,12288)==96u<<20);
static_assert(!volta.select(packed_type,2048,12288,512,true).retained);
static_assert(volta.select(packed_type,2048,12288,1071,true).retained);
static_assert(volta.select(packed_type,2048,12288,4096,true).layout==Layout::pair);
static_assert(MatrixPolicy{ae::MatmulMode::strict,70}.prepare(packed_type,2048,8192)==Layout::rows);
static_assert(TensorTile::fit(packed_type,Layout::pair,2048,12288,4096,false,96u<<20,4096).channels==8192);
static_assert(guarded.at(0).routed==RoutedMath::fp32 && guarded.at(1).routed==RoutedMath::i8x3);
static_assert(guarded.at(16).routed==RoutedMath::i8x2 && guarded.at(16).half_min_rows==1024);

constexpr auto early_schedule=ae::qwen::prefill_schedule(ae::MatmulMode::guarded,4);
static_assert(early_schedule.at(0).routed==RoutedMath::fp32 && early_schedule.at(3).routed==RoutedMath::i8x3);
static_assert(early_schedule.at(3).compressed_q8 && !early_schedule.at(4).compressed_q8 && early_schedule.at(4).routed==RoutedMath::i8x2);

constexpr auto minimum=ae::qwen::prefill_schedule(ae::MatmulMode::guarded,0);
static_assert(minimum.at(0).routed==RoutedMath::i8x3 && minimum.at(0).dense==ae::MatmulMode::strict);
static_assert(minimum.at(1).routed==RoutedMath::i8x2 && minimum.at(1).dense==ae::MatmulMode::fast);

constexpr ExpertPolicy ada{89,true};
static_assert(ada.select(RoutedMath::i8x4,Encoding::Q6x4,1023)==RoutedMath::fp32);
static_assert(ada.select(RoutedMath::i8x4,Encoding::Q6x4,1024)==RoutedMath::i8x4);
static_assert(ada.select(RoutedMath::i8x4,Encoding::Q6x4,4096)==RoutedMath::i8x4);
static_assert(ada.select(RoutedMath::i8x4,Encoding::Q6x4,4097)==RoutedMath::fp32);
static_assert(ada.select(RoutedMath::i8x4,Encoding::Q6_K,4096)==RoutedMath::fp32);
static_assert(ada.select(RoutedMath::i8x3,Encoding::Q6_K,1024)==RoutedMath::i8x3);
static_assert(ada.select(RoutedMath::i8x2,Encoding::Q6_K,4096)==RoutedMath::i8x2);
static_assert(ada.select(RoutedMath::i8x2,Encoding::Q6_K,511)==RoutedMath::i8x3);
static_assert(ada.select(RoutedMath::i8x2,Encoding::Q6_K,255)==RoutedMath::fp32);
static_assert(ada.select(RoutedMath::fp32,Encoding::Q6_K,2048)==RoutedMath::fp32);
static_assert(ExpertPolicy{70,false}.select(RoutedMath::i8x2,Encoding::Q6_K,2048)==RoutedMath::fp32);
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
constexpr ExpertPolicy volta_digits{70,false,false,1024};
static_assert(volta_digits.select(RoutedMath::i8x2,Encoding::Q6x4,1024)==RoutedMath::i8x2);
static_assert(volta_digits.select(RoutedMath::i8x3,Encoding::Q6_K,4096)==RoutedMath::i8x3);
static_assert(volta_digits.select(RoutedMath::i8x2,Encoding::Q6_K,1023)==RoutedMath::fp32);
static_assert(volta_digits.select(RoutedMath::fp32,Encoding::Q6x4,4096)==RoutedMath::fp32);
constexpr ExpertPolicy volta_short{70,false,false,512};
static_assert(volta_short.select(RoutedMath::i8x2,Encoding::Q6_K,511)==RoutedMath::fp32);
static_assert(volta_short.select(RoutedMath::i8x2,Encoding::Q6_K,512)==RoutedMath::i8x2);
static_assert(volta_short.select(RoutedMath::i8x3,Encoding::Q6x4,975)==RoutedMath::i8x3);
static_assert(volta_short.select(RoutedMath::fp32,Encoding::Q6_K,512)==RoutedMath::fp32);
constexpr ExpertPolicy turing_fallback{75,false};
constexpr ExpertPolicy turing{75,false,false,0,0,true};
constexpr bool turing_routes() {
    for (auto bank:{Encoding::IQ3_XXS,Encoding::IQ3_S,Encoding::IQ3_P}) {
        for (int n:{255,256,511,512,1023,1024,1025,4096,4097}) {
            const auto expected=n<512 || n>4096 ? RoutedMath::fp32 :
                n<=1024 ? RoutedMath::i8x3 : RoutedMath::i8x2;
            if (turing.select(RoutedMath::i8x2,bank,n)!=expected ||
                turing.select(RoutedMath::i8x3,bank,n)!=(expected==RoutedMath::fp32 ? expected : RoutedMath::i8x3) ||
                turing_fallback.select(RoutedMath::i8x3,bank,n)!=RoutedMath::fp32 ||
                turing.select(RoutedMath::fp32,bank,n)!=RoutedMath::fp32)
                return false;
        }
    }
    return turing.select(RoutedMath::i8x2,Encoding::Q6_K,1024)==RoutedMath::fp32 &&
           turing.select(RoutedMath::i8x3,Encoding::Q6x4,4096)==RoutedMath::fp32;
}
static_assert(turing_routes());
static_assert(turing_tensor_device("Tesla T4"));
static_assert(turing_tensor_device("NVIDIA GeForce RTX 2060"));
static_assert(turing_tensor_device("NVIDIA GeForce RTX 2080 Ti"));
static_assert(!turing_tensor_device("NVIDIA GeForce GTX 1650"));
static_assert(!turing_tensor_device("NVIDIA GeForce GTX 1660 SUPER"));
static_assert(!turing_tensor_device("unknown SM75"));

// Compare sparse and tiled mixed experts against independent matvec calls.
// Eight experts share the tokens, one slot belongs to a CPU worker.
template<int N>
void mixed_slots(Stream& stream) {
    constexpr int routes=N*8, m=16, k=N==3 ? 512 : 2048, divisor=k==512 ? 1 : 8;
    struct Map { int offsets[257],order[routes],slot[256],ids[routes]; } map{};
    for (int e=0;e<=256;++e) map.offsets[e]=std::min(e,8)*N;
    for (int e=0;e<8;++e) {
        map.slot[e]=e==3 ? -1 : 7-e;
        for (int i=0;i<N;++i) {
            map.order[e*N+i]=i*8+e;
            map.ids[i*8+e]=map.slot[e];
        }
    }
    std::vector<float> x(routes*k/divisor), expanded(routes*k), ref(routes*m), got(routes*m);
    for (size_t i=0;i<x.size();++i) x[i]=float(int(i*47%239)-119)/256.f;
    for (int i=0;i<routes;++i) std::copy_n(x.data()+i/divisor*k,k,expanded.data()+i*k);
    Buffer table(sizeof(map)), input(x.size()*4), full(expanded.size()*4), a(ref.size()*4), b(got.size()*4);
    check(cudaMemcpyAsync(table.data(),&map,sizeof(map),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(input.data(),x.data(),x.size()*4,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(full.data(),expanded.data(),expanded.size()*4,cudaMemcpyHostToDevice,stream));
    auto* p=table.data<Map>();
    for (auto type:{Encoding::IQ3_XXS,Encoding::IQ3_S,Encoding::IQ4_XS,Encoding::Q4_K}) {
        const int stride=m*int(row_bytes(type,k))+(N==3 ? 0 : 32);
        const int padded=N==3 ? 0 : stride;
        std::vector<uint16_t> weights(8*stride/2);
        unsigned seed=71;
        for (auto& v:weights) v=uint16_t(((seed=1664525*seed+1013904223)>>16)&0xbfff);
        Buffer bank(weights.size()*2);
        check(cudaMemcpyAsync(bank.data(),weights.data(),weights.size()*2,cudaMemcpyHostToDevice,stream));
        matvec(type,bank.data(),full.data<float>(),a.data<float>(),k,m,stream,routes,p->ids,k,m,padded);
        check(cudaMemsetAsync(b.data(),0,got.size()*4,stream));
        grouped_iq(type,bank.data(),input.data<float>(),b.data<float>(),k,m,routes,p->offsets,
                   p->order,p->slot,divisor,stream,padded);
        check(cudaMemcpyAsync(ref.data(),a.data(),ref.size()*4,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(got.data(),b.data(),got.size()*4,cudaMemcpyDeviceToHost,stream));
        stream.wait();
        if (ref!=got) throw std::runtime_error("mixed expert projection differs from matvec");
    }
}

// Every step contains singletons and routes shared by several tokens.
// Compare both the packed rank map and the full 256-entry reverse map.
void short_iq(Stream& stream) {
    constexpr int experts=13, stride=144*4096;
    constexpr int rows=16, routes=rows*8;
    struct Map { Routes top[rows]; int slots[256], ids[routes]; } map{};
    for (int i=0;i<experts;++i) map.slots[i]=experts-1-i;
    for (int i=0;i<routes;++i) {
        const int id=(i/8*2+i%8)%experts;
        map.top[i/8].ids[i%8]=id;
        map.ids[i]=map.slots[id];
    }
    std::vector<uint16_t> w(experts*stride);
    unsigned seed=37;
    for (auto& x:w) x=uint16_t(((seed=1664525*seed+1013904223)>>16)&0xabff);
    std::vector<float> x(rows*2048);
    for (size_t i=0;i<x.size();++i) x[i]=float(int(i*19%73)-36)/128;
    Buffer table(sizeof(map)), bank(w.size()*2), in(x.size()*4), expanded(routes*2048*4);
    Buffer raw(routes*2048*4), up(routes*512*4), result(routes*2048*4);
    check(cudaMemcpyAsync(table.data(),&map,sizeof(map),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(bank.data(),w.data(),w.size()*2,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(in.data(),x.data(),x.size()*4,cudaMemcpyHostToDevice,stream));
    for (int r=0;r<routes;++r)
        check(cudaMemcpyAsync(expanded.data<float>()+r*2048,in.data<float>()+(r/8)*2048,2048*4,cudaMemcpyDeviceToDevice,stream));
    auto* p=table.data<Map>();
    for (auto type:{Encoding::IQ3_XXS,Encoding::IQ3_S,Encoding::IQ4_XS,Encoding::Q4_K}) {
        const bool fused=type==Encoding::IQ3_S || type==Encoding::IQ3_XXS;
        const int k=fused?2048:512, m=fused?512:2048;
        const auto* other=fused?bank.data()+experts*stride:nullptr;
        matvec(type,bank.data(),expanded.data<float>(),raw.data<float>(),k,m,stream,routes,p->ids,k,m,stride);
        if (fused) {
            matvec(type,other,expanded.data<float>(),up.data<float>(),k,m,stream,routes,p->ids,k,m,stride);
            swiglu(raw.data<float>(),up.data<float>(),routes*m,stream);
        }
        for (int n:{1,2,3,4,5,8,9,13,16}) {
            check(cudaMemsetAsync(result.data(),0xff,n*8*m*sizeof(float),stream));
            direct_iq(type,bank.data(),other,fused?in.data<float>():expanded.data<float>(),result.data<float>(),
                      n,p->top,n==1?p->ids:p->slots,stream,stride);
            std::vector<float> a(n*8*m),b(a.size());
            check(cudaMemcpyAsync(a.data(),raw.data(),a.size()*4,cudaMemcpyDeviceToHost,stream));
            check(cudaMemcpyAsync(b.data(),result.data(),b.size()*4,cudaMemcpyDeviceToHost,stream));
            stream.wait();
            if (a!=b) throw std::runtime_error("direct IQ route differs from independent rows");
            check(cudaMemsetAsync(result.data(),0xff,n*8*m*sizeof(float),stream));
            direct_iq(type,bank.data(),other,fused?in.data<float>():expanded.data<float>(),result.data<float>(),
                      n,p->top,n==1?p->ids:p->slots,stream,stride,true);
            check(cudaMemcpyAsync(b.data(),result.data(),b.size()*4,cudaMemcpyDeviceToHost,stream));
            stream.wait();
            double diff=0,norm=0;
            for (size_t j=0;j<a.size();++j) {
                diff+=double(a[j]-b[j])*(a[j]-b[j]);
                norm+=double(a[j])*a[j];
            }
            if (!(diff<norm*1.e-10)) throw std::runtime_error("IQ quartet row mismatch");
        }
    }
}

// Host rows are compact, device slots are padded. A second verification
// of the same routes must find every row already present in the bank.
void packed_pull(Stream& stream) {
    using namespace ae::codec;
    constexpr int pitch=160,experts=256,rows=3;
    constexpr unsigned sizes[3]{96,112,144};
    constexpr size_t table_bytes=PullMap::bytes(experts,experts);
    Pinned rows_in(3*experts*pitch),table(table_bytes);
    Buffer directory(table_bytes),bank(3*experts*pitch),ids(24*4),slots(experts*4),spare(24*3*pitch);
    std::fill_n(table.data(),table_bytes,std::byte{});
    PullMap view(table.data(),experts),map(directory.data(),experts);
    for (int i=0;i<experts;++i) view.keys[i]=view.entries[i].slot=-1;
    PullBank src{bank.data(),experts,pitch,rows_in.data(),rows_in.data()+pitch*experts,
                 rows_in.data()+pitch*experts*2,nullptr,0,0,nullptr,0};
    for (int p=0;p<3;++p) {
        src.packed[p]=sizes[p];
        auto* base=rows_in.data<unsigned char>()+p*experts*pitch;
        for (int e=0;e<experts;++e) std::fill_n(base+e*sizes[p],sizes[p],(e+17*p)&255);
    }
    int routes[24];
    for (int j=0;j<24;++j) routes[j]=(j%8+j/8)*23;
    // One expert starts in borrowed workspace. A poisoned host copy
    // exposes an accidental second PCIe read even if counters look right.
    src.work=spare.data();
    src.work_slots=view.state->limit=24;
    std::fill_n(view.keys+experts,24,-1);
    view.shadow[0]=23;
    view.keys[experts+23]=0;
    for (int p=0;p<3;++p) {
        check(cudaMemsetAsync(spare.data()+(23*3+p)*pitch,17*p,pitch,stream));
        std::fill_n(rows_in.data<unsigned char>()+p*experts*pitch,sizes[p],0xff);
    }
    check(cudaMemcpyAsync(ids.data(),routes,sizeof(routes),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(directory.data(),table.data(),table_bytes,cudaMemcpyHostToDevice,stream));
    for (int i=0;i<2;++i)
        pull_experts(map,src,0,experts,ids.data<int>(),8,rows,slots.data<int>(),true,stream);
    std::vector<unsigned char> cached(3*experts*pitch);
    check(cudaMemcpyAsync(cached.data(),bank.data(),cached.size(),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(table.data(),directory.data(),table_bytes,cudaMemcpyDeviceToHost,stream));
    stream.wait();
    if (view.state->counters.packed_bytes!=9*(96+112+144) ||
        view.state->counters.packed_reuse!=96+112+144)
        throw std::runtime_error("duplicate or padded expert transfers");
    for (int e:routes) for (int p=0;p<3;++p) {
        const int slot=view.entries[e].slot;
        if (slot<0 || slot>=experts) throw std::runtime_error("invalid IQ pull slot");
        const auto* data=cached.data()+(p*experts+slot)*pitch;
        if (!std::all_of(data,data+sizes[p],[=](auto b){return b==((e+17*p)&255);}))
            throw std::runtime_error("invalid packed expert transfer");
    }
}

// Deliberately use one padded bank for native projections of different
// widths. Every expert gets a full MMA tile and a partial final tile.
void iq3_lift(Stream& stream) {
    constexpr int count=128;
    std::vector<uint16_t> src(55*count);
    unsigned seed=141;
    for (auto& x:src) x=uint16_t((seed=seed*1664525+1013904223)>>16);
    for (int i=0;i<count;++i) src[55*i]=uint16_t(1+i*221);
    Buffer bank(src.size()*2),packed(count*134),output(count*256*sizeof(float)),id(sizeof(int));
    check(cudaMemcpyAsync(bank.data(),src.data(),src.size()*2,cudaMemcpyHostToDevice,stream));
    check(cudaMemsetAsync(id.data(),0,sizeof(int),stream));
    auto read=[&](Buffer& buf,Encoding format){
        std::vector<float> values(count*256);
        decode_rows(format,buf.data(),output.data<float>(),int(values.size()),id.data<int>(),1,int(values.size()),stream);
        check(cudaMemcpyAsync(values.data(),output.data(),values.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
        stream.wait();
        return values;
    };
    const auto expected=read(bank,Encoding::IQ3_S);
    pack_iq3s_tiles(bank.data(),packed.data(),count,stream);
    if (read(packed,Encoding::IQ3_P)!=expected) throw std::runtime_error("IQ3_S nibble packing");
}
template<int n>
void iq_slots(Dense& dense,Stream& stream) {
    constexpr int experts=12,routes=n*8,pitch=144*4096;
    // Four hot experts see every token, four rotating experts split the
    // remaining routes. This exercises mixed tile sizes on one launch.
    struct Index { int offsets[257],order[routes],slots[256]; } m{};
    auto expert=[](int route) {
        const int e=route%8;
        return e<4 ? e : 4+(route/8+e-4)%8;
    };
    for (int r=0;r<routes;++r) ++m.offsets[expert(r)+1];
    std::partial_sum(m.offsets,m.offsets+257,m.offsets);
    int cursor[256]{};
    for (int r=0;r<routes;++r) {
        const int e=expert(r);
        m.order[m.offsets[e]+cursor[e]++]=r;
    }
    for (int e=0;e<experts;++e) m.slots[e]=e==7 ? -1 : experts-1-e;
    Buffer table(sizeof(m)),bank(pitch*experts),input(routes*512*4);
    Buffer ref(routes*2048*4),out(routes*2048*4);
    check(cudaMemcpyAsync(table.data(),&m,sizeof(m),cudaMemcpyHostToDevice,stream));
    auto* p=table.data<Index>();
    std::vector<float> x(routes*512);
    for (size_t i=0;i<x.size();++i) x[i]=float(int(i*47%239)-119)/256;
    std::fill_n(x.begin(),2048,0.f);
    x[2048]=8.f;
    check(cudaMemcpyAsync(input.data(),x.data(),x.size()*4,cudaMemcpyHostToDevice,stream));
    auto path=dense.experts(Encoding::IQ3_S,1024,RoutedMath::i8x2);
    if (path.math!=RoutedMath::i8x3) throw std::runtime_error("missing IQ digit path");
    struct Fixture { Encoding type; bool down; };
    constexpr Fixture fixtures[]={{Encoding::IQ3_S,false},{Encoding::IQ3_XXS,false},
        {Encoding::IQ3_P,false},{Encoding::IQ3_S,true},{Encoding::IQ3_P,true},
        {Encoding::IQ4_XS,true},{Encoding::Q4_K,true}};
    for (const auto& [type,down]:fixtures) {
        std::vector<uint16_t> w(pitch*experts/2);
        unsigned seed=211;
        for (auto& v:w) v=uint16_t((seed=1664525*seed+1013904223)>>16);
        const auto words=row_bytes(type,256)/2;
        for (int j=0;j<experts;++j)
            for (int b=0;b<4096;++b) {
                auto* block=w.data()+j*pitch/2+b*words;
                block[0]=uint16_t(0x0800+b%1024);
                if (type==Encoding::Q4_K) block[1]=uint16_t(0x1000+b%1024);
            }
        check(cudaMemcpyAsync(bank.data(),w.data(),w.size()*2,cudaMemcpyHostToDevice,stream));
        const int k=down?512:2048,rows=down?2048:512;
        check(cudaMemsetAsync(ref.data(),0xff,rows*routes*sizeof(float),stream));
        check(cudaMemsetAsync(out.data(),0xff,rows*routes*sizeof(float),stream));
        grouped_iq(type,bank.data(),input.data<float>(),ref.data<float>(),k,rows,routes,
                   p->offsets,p->order,p->slots,down?1:8,stream,pitch);
        path.iq_projection(type,down?2:0,bank.data(),input.data<float>(),out.data<float>(),n,
                           p->offsets,p->order,p->slots,pitch,stream);
        std::vector<float> a(rows*routes),b(a.size());
        check(cudaMemcpyAsync(a.data(),ref.data(),a.size()*4,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(b.data(),out.data(),b.size()*4,cudaMemcpyDeviceToHost,stream));
        stream.wait();
        double norm=0,err=0;
        for (size_t j=0;j<a.size();++j) {
            if (m.slots[expert(int(j)/rows)]<0) {
                if (!std::isnan(a[j]) || !std::isnan(b[j]))
                    throw std::runtime_error("IQ projection wrote a retired slot");
                continue;
            }
            if (!std::isfinite(a[j]) || !std::isfinite(b[j]))
                throw std::runtime_error("IQ projection left non-finite output");
            if (int(j)/rows<(down?4:8) && b[j]!=0.f)
                throw std::runtime_error("IQ zero activation mismatch");
            const double diff=double(a[j])-b[j];
            norm+=double(a[j])*a[j]; err+=diff*diff;
        }
        std::cout<<"IQ panel "<<int(type)<<" routes="<<n<<" relative L2 "<<std::sqrt(err/norm)<<'\n';
        if (!(err<norm*1.e-10)) throw std::runtime_error("IQ digit projection mismatch");
        if (down) {
            const auto two=dense.experts(Encoding::IQ3_S,2048,RoutedMath::i8x2);
            if (two.math!=RoutedMath::i8x2) throw std::runtime_error("missing two-digit IQ Down path");
            check(cudaMemsetAsync(out.data(),0xff,b.size()*sizeof(float),stream));
            two.iq_projection(type,2,bank.data(),input.data<float>(),out.data<float>(),n,
                              p->offsets,p->order,p->slots,pitch,stream);
            check(cudaMemcpyAsync(b.data(),out.data(),b.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
            stream.wait();
            double err2=0;
            for (size_t j=0;j<b.size();++j) {
                if (m.slots[expert(int(j)/rows)]<0) {
                    if (!std::isnan(b[j])) throw std::runtime_error("two-digit IQ Down wrote a retired slot");
                    continue;
                }
                if (!std::isfinite(b[j]) || (int(j)/rows<4 && b[j]!=0.f))
                    throw std::runtime_error("two-digit IQ Down output mismatch");
                const double d=double(a[j])-b[j]; err2+=d*d;
            }
            if (!(err2<norm*1.e-8)) throw std::runtime_error("two-digit IQ Down differs from FP32 reference");
            continue;
        }

        // Remove slot padding and rotate Up by one expert to catch swapped operands.
        const size_t bytes=words*2*4096;
        Buffer resident((experts+1)*bytes);
        auto* gate=resident.data<std::byte>();
        auto* up=gate+bytes;
        check(cudaMemcpy2DAsync(gate,bytes,bank.data(),pitch,bytes,experts,cudaMemcpyDeviceToDevice,stream));
        check(cudaMemcpyAsync(gate+experts*bytes,gate,bytes,cudaMemcpyDeviceToDevice,stream));
        Buffer separate(a.size()*sizeof(float));
        check(cudaMemsetAsync(ref.data(),0xff,a.size()*sizeof(float),stream));
        check(cudaMemsetAsync(separate.data(),0xff,a.size()*sizeof(float),stream));
        grouped_iq(type,gate,input.data<float>(),ref.data<float>(),k,rows,routes,
                   p->offsets,p->order,nullptr,8,stream);
        grouped_iq(type,up,input.data<float>(),separate.data<float>(),k,rows,routes,
                   p->offsets,p->order,nullptr,8,stream);
        swiglu(ref.data<float>(),separate.data<float>(),int(a.size()),stream);
        std::vector<float> exact(a.size());
        check(cudaMemcpyAsync(exact.data(),ref.data(),exact.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
        stream.wait();
        for (auto math:{RoutedMath::i8x2,RoutedMath::i8x3}) {
            const auto trial=dense.experts(type,2048,math);
            if (trial.math!=math) throw std::runtime_error("missing requested IQ digit path");
            check(cudaMemsetAsync(ref.data(),0xff,a.size()*sizeof(float),stream));
            check(cudaMemsetAsync(out.data(),0xff,b.size()*sizeof(float),stream));
            trial.iq_projection(type,0,gate,input.data<float>(),ref.data<float>(),n,p->offsets,p->order,nullptr,0,stream);
            trial.iq_projection(type,1,up,input.data<float>(),ref.data<float>(),n,p->offsets,p->order,nullptr,0,stream);
            trial.iq_gate_up(type,gate,up,input.data<float>(),out.data<float>(),n,p->offsets,p->order,stream);
            check(cudaMemcpyAsync(a.data(),ref.data(),a.size()*4,cudaMemcpyDeviceToHost,stream));
            check(cudaMemcpyAsync(b.data(),out.data(),b.size()*4,cudaMemcpyDeviceToHost,stream));
            stream.wait();
            if (a!=b) throw std::runtime_error("IQ Gate/Up differs from separate projections");
            if (routed_tensor_supported() && (type==Encoding::IQ3_S || type==Encoding::IQ3_P)) {
                Buffer panel((experts+1)*iq_mma_expert_bytes);
                pack_iq_mma(type,gate,panel.data(),stream,experts+1);
                check(cudaMemsetAsync(out.data(),0xff,b.size()*sizeof(float),stream));
                trial.iq_gate_up(type,gate,up,input.data<float>(),out.data<float>(),n,p->offsets,p->order,
                                 stream,panel.data(),panel.data()+iq_mma_expert_bytes);
                check(cudaMemcpyAsync(b.data(),out.data(),b.size()*4,cudaMemcpyDeviceToHost,stream));
                stream.wait();
                if (a!=b) throw std::runtime_error("IQ MMA panel differs from compact Gate/Up");
            }
            double norm=0,err=0;
            for (size_t j=0;j<b.size();++j) {
                if (!std::isfinite(exact[j]) || !std::isfinite(b[j]))
                    throw std::runtime_error("non-finite IQ Gate/Up");
                const double diff=double(exact[j])-b[j];
                norm+=double(exact[j])*exact[j]; err+=diff*diff;
            }
            // A two-digit approximation has a looser error budget than
            // the sensitive three-digit path. Neither may skip the strict oracle.
            const double tol=math==RoutedMath::i8x3 ? 1.e-5 : 1.e-4;
            if (!(err<norm*tol*tol)) throw std::runtime_error("IQ Gate/Up differs from FP32 reference");
        }
    }
}

// Odd tile and nonzero offsets exercise both halves of every Q5_K nibble.
void affine_input(Dense& prefix, Stream& stream) {
    constexpr int k=2048,m=12288;
    constexpr auto type=Encoding::Q5_K;
    static_assert(early.retained_bytes(type,k,m)==(30u<<20));
    static_assert(volta.prepare(type,k,m)==Layout::pair && volta.retained_bytes(type,k,m)==(96u<<20));
    const bool paired=prefix.path(type,k,m,1025).layout==Layout::pair;
    const bool digits=!paired && prefix.path(type,k,m,259).layout==Layout::q8_digits;
    int device,major,minor;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
    check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device));
    const bool direct_dp4a=major==7 && minor==5;
    if (!paired && !digits && !direct_dp4a) return;
    const int n=paired ? 1025 : digits ? 259 : 3;
    const auto bytes=paired ? volta.retained_bytes(type,k,m) : digits ? early.retained_bytes(type,k,m) : size_t(n)*k*sizeof(float);
    std::vector<uint16_t> w(row_bytes(type,k)*m/2);
    unsigned seed=911;
    for (auto& code:w) code=uint16_t((seed=1664525*seed+1013904223)>>16);
    for (size_t i=0;i<w.size();i+=88) {
        w[i]=uint16_t(0x0800+(i%1024));
        w[i+1]=uint16_t(0x1000+(i%997));
    }
    std::vector<float> x(k*n),ref(m*n),out(m*n);
    for (auto& v:x) v=float(int((seed=1664525*seed+1013904223)>>16)-32768)/32768.f;
    Buffer a(w.size()*2),b(k*n*4),c(m*n*4),cache(bytes);
    check(cudaMemcpyAsync(a.data(),w.data(),w.size()*2,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(b.data(),x.data(),k*n*4,cudaMemcpyHostToDevice,stream));
    matmul(type,a.data(),b.data<float>(),c.data<float>(),k,m,n,stream);
    check(cudaMemcpyAsync(ref.data(),c.data(),m*n*4,cudaMemcpyDeviceToHost,stream));
    auto compare=[&](int rows) {
        check(cudaMemcpyAsync(out.data(),c.data(),m*rows*4,cudaMemcpyDeviceToHost,stream));
        stream.wait();
        double norm=0,err=0;
        for (int j=0;j<m*rows;++j) {
            const double d=ref[j]-out[j];
            norm+=double(ref[j])*ref[j];
            err+=d*d;
        }
        std::cout<<"Q5 rows="<<rows<<" relative L2 "<<std::sqrt(err/norm)<<'\n';
        if (!(err<norm*1.e-10)) throw std::runtime_error("affine Q5 projection mismatch");
    };
    if (paired || digits) for (bool keep:{false,true}) {
        if (keep) prefix.retain(type,a.data(),cache.data(),k,m,stream);
        check(cudaMemsetAsync(c.data(),0xff,m*n*4,stream));
        if (!prefix.multiply(type,a.data(),b.data<float>(),c.data<float>(),k,m,n,m,keep?cache.data():nullptr))
            throw std::runtime_error("missing Q5 projection");
        compare(n);
    }

    // Reuse the panel buffer for short verification.
    if (paired || direct_dp4a) {
        for (int count=1;count<=3;++count) {
            check(cudaMemsetAsync(c.data(),0xff,m*count*4,stream));
            volta_q5_qkvz(a.data(),b.data<float>(),c.data<float>(),count,cache.data<float>(),stream);
            compare(count);
        }
    } else {
        cache_q5(a.data(),cache.data(),m,stream);
        for (int count:{3,4}) {
            verify_q5(cache.data(),b.data<float>(),c.data<float>(),m,count,stream);
            compare(count);
        }
    }
}

// Compare the two physical layouts on identical codes and activations.
// Reverse the cache slots, leave one expert to the CPU and split buckets
// across CTA boundaries with a short tail.
void native_slots(Dense& dense,Stream& stream) {
    constexpr int n=129, routes=n*8, experts=15;
    constexpr int bytes=ae::qwen::expert_bytes;
    struct Map { Routes top[n]; int offsets[257],order[routes],slots[256]; } map{};
    for (int i=0;i<routes;++i) {
        int id=(i/8+i%8)%experts;
        map.top[i/8].ids[i%8]=id;
        ++map.offsets[id+1];
    }
    std::partial_sum(map.offsets,map.offsets+257,map.offsets);
    int cursor[256]{};
    for (int i=0;i<routes;++i) {
        const int id=map.top[i/8].ids[i%8];
        map.order[map.offsets[id]+cursor[id]++]=i;
    }
    for (int i=0;i<experts;++i) map.slots[i]=i==5 ? -1 : experts-1-i;
    std::vector<uint16_t> codes(bytes*experts/2);
    unsigned seed=73;
    for (auto& word:codes) word=uint16_t((seed=1664525*seed+1013904223)>>16);
    for (size_t j=104;j<codes.size();j+=105) codes[j]=0x0800+(codes[j]&1023);
    std::vector<float> x(n*2048);
    for (size_t i=0;i<x.size();++i) x[i]=float(int(i*47%239)-119)/256.f;
    // Check both ends of expert zero independently of the layout comparison.
    // A single nonzero K block gives (-32)*(-128)*127*2^-13 = 63.5.
    // Its sigmoid rounds to one, so Gate and Up give exactly 63.5 squared.
    auto* known=codes.data()+map.slots[0]*(bytes/2);
    std::fill_n(known,96,0);
    std::fill_n(known+96,8,0x8080);
    known[104]=0x0800;
    const std::array anchors{map.order[0],map.order[map.offsets[1]-1]};
    for (int id:anchors) {
        auto* row=x.data()+(id/8)*2048;
        std::fill_n(row,256,127.f/256);
        std::fill_n(row+256,2048-256,0.f);
    }
    Buffer raw(bytes*experts), packed(bytes*experts), table(sizeof(map)), input(x.size()*4);
    Buffer a(routes*512*4),b(routes*512*4),y(routes*2048*4),z(routes*2048*4);
    check(cudaMemcpyAsync(raw.data(),codes.data(),bytes*experts,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(table.data(),&map,sizeof(map),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(input.data(),x.data(),x.size()*4,cudaMemcpyHostToDevice,stream));
    auto* p=table.data<Map>();
    auto pack=[&](int k) {
        for (int j=0;j<experts;++j)
            check(cudaMemcpyAsync(packed.data()+j*bytes,raw.data()+(experts-1-j)*bytes,
                                  bytes,cudaMemcpyDeviceToDevice,stream));
        pack_q6_tiles(packed.data(),bytes*experts/(32*210),k,stream);
    };
    auto match=[&](const Buffer& ref,const Buffer& got,int width) {
        std::vector<float> lhs(routes*width),rhs(routes*width);
        check(cudaMemcpyAsync(lhs.data(),ref.data(),lhs.size()*4,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(rhs.data(),got.data(),rhs.size()*4,cudaMemcpyDeviceToHost,stream));
        stream.wait();
        if (width==512) for (int id:anchors)
            if (rhs[id*width]!=63.5f*63.5f) throw std::runtime_error("Q6_K integer dot mismatch");
        for (int j=0;j<routes;++j) {
            const bool cpu=map.slots[map.top[j/8].ids[j%8]]<0;
            for (int i=j*width;i<(j+1)*width;++i)
                if (rhs[i]!=(cpu ? 0.f : lhs[i])) throw std::runtime_error("Q6_K slot MMA mismatch");
        }
    };
    for (auto mode:{RoutedMath::i8x2,RoutedMath::i8x3}) {
        const auto path=dense.experts(Encoding::Q6_K,1024,mode);
        if (path.math!=mode) throw std::runtime_error("missing Q6_K slot MMA");
        pack(2048);
        check(cudaMemsetAsync(b.data(),0,routes*512*4,stream));
        path.gate(packed.data(),packed.data(),input.data<float>(),a.data<float>(),nullptr,n,p->top,p->offsets,p->order,stream);
        for (int j:{0,1}) path.slot_projection(j,raw.data(),input.data<float>(),b.data<float>(),
                                                n,p->top,p->offsets,p->order,p->slots,stream);
        match(a,b,512);
        pack(512);
        check(cudaMemsetAsync(z.data(),0,routes*2048*4,stream));
        path.down(packed.data(),a.data<float>(),y.data<float>(),n,p->top,p->offsets,p->order,stream);
        path.slot_projection(2,raw.data(),b.data<float>(),z.data<float>(),n,p->top,p->offsets,p->order,p->slots,stream);
        match(y,z,2048);
    }
}

// Each identity column selects one coefficient. Keep all weights exactly
// representable in half, including the last partial CTA of a draft HC panel.
void k_panels(Dense& dense,Stream& stream) {
    constexpr int k=256,m=260;
    std::vector<int> ids(m);
    std::iota(ids.begin(),ids.end(),0);
    std::vector<float> x(k*k), ref(m*k), y(m*k);
    for (int i=0;i<k;++i) x[i*k+i]=1;
    Buffer index(m*4), a(k*k*4), b(m*k*4), out(m*k*4);
    check(cudaMemcpyAsync(index.data(),ids.data(),m*4,cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(a.data(),x.data(),k*k*4,cudaMemcpyHostToDevice,stream));
    for (auto type:{Encoding::Q4_K,Encoding::Q5_K,Encoding::Q6_K}) {
        const int words=int(row_bytes(type,k))/2;
        std::vector<uint16_t> codes(m*words);
        unsigned seed=61;
        for (auto& v:codes) v=uint16_t((seed=1664525*seed+1013904223)>>16);
        for (int r=0;r<m;++r) {
            auto* p=codes.data()+r*words;
            if (type==Encoding::Q6_K) {
                p[words-1]=0x1c00;
                for (int j=words-9;j<words-1;++j) p[j]&=0x3f3f;
            } else p[0]=p[1]=0x1c00;
        }
        Buffer w(codes.size()*2);
        check(cudaMemcpyAsync(w.data(),codes.data(),codes.size()*2,cudaMemcpyHostToDevice,stream));
        decode_rows(type,w.data(),b.data<float>(),k,index.data<int>(),m,k,stream);
        if (!dense.multiply(type,w.data(),a.data<float>(),out.data<float>(),k,m,k))
            throw std::runtime_error("missing K projection");
        check(cudaMemcpyAsync(ref.data(),b.data(),m*k*4,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(y.data(),out.data(),m*k*4,cudaMemcpyDeviceToHost,stream));
        stream.wait();
        for (int r=0;r<m;++r) for (int j=0;j<k;++j)
            if (ref[r*k+j]!=y[j*m+r]) throw std::runtime_error("K panel differs from embedding decoder");
    }
}

// Three exact binary coefficients give a cheap CPU oracle for every
// output element, including the last panel and the padding of every row.
void project(Dense& dense,Stream& stream,bool packed,bool cache,int wide_rows=0) {
    constexpr int k=2048;
    const int m=wide_rows?8192:packed?512:int(Dense::max_elements/k)+19;
    const int pitch=wide_rows==4096?m:m+32, n=wide_rows?wide_rows:packed?(cache?1157:1031):35;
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
    {
        struct View { uint64_t bytes; double value; };
        std::vector<View> views{{6,11},{5,9},{5,9}};
        ae::codec::select_measured(views,10);
        if (views.size()!=2 || views[0].bytes!=5 || views[1].bytes!=5)
            throw std::runtime_error("joint residency lost the optimal pair");
    }
    ae::require_cuda_host();
    Stream stream;
    mixed_slots<3>(stream);
    mixed_slots<129>(stream);
    short_iq(stream);
    packed_pull(stream);
    Dense dense(stream,true);
    {
        Dense routed(dense,guarded.at(20));
        if (routed_tensor_supported() || routed.experts(Encoding::Q6_K,1024,RoutedMath::i8x2).math==RoutedMath::i8x2)
            native_slots(routed,stream);
        const auto selected=routed.experts(Encoding::IQ3_XXS,1024,RoutedMath::i8x3).math;
        if (routed.experts(Encoding::IQ3_XXS,1024,RoutedMath::fp32).math!=RoutedMath::fp32)
            throw std::runtime_error("missing strict routed fallback");
        int device;
        cudaDeviceProp props{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&props,device));
        if (props.major==7 && props.minor==5) {
            const char* opt=std::getenv("AE_TURING_MMA");
            const bool active=opt && std::string_view(opt)=="1" &&
                              turing_tensor_device(props.name) && routed_tensor_target()==75;
            if ((selected==RoutedMath::i8x3)!=active)
                throw std::runtime_error("incorrect SM75 routed dispatch");
        }
        if (const char* required=std::getenv("AE_TEST_EXPECT_TURING");
            required && std::string_view(required)=="1" &&
            (props.major!=7 || props.minor!=5 || selected!=RoutedMath::i8x3))
            throw std::runtime_error("required Turing routed path was not active");
        if (selected==RoutedMath::i8x3) {
            iq_slots<7>(routed,stream);
            iq_slots<16>(routed,stream);
            iq_slots<33>(routed,stream);
            iq_slots<65>(routed,stream);
        }
    }
    Dense prefix(dense,guarded.at(0));
    iq3_lift(stream);
    affine_input(prefix,stream);
    if (routed_tensor_supported() && prefix.path(packed_type,2048,8192,1024).layout!=Layout::q8_digits)
        throw std::runtime_error("Q8x4 known-answer test failed");
    int device,major;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props,device));
    if (major==7 && (props.minor==0 || turing_tensor_device(props.name)) &&
        prefix.path(packed_type,2048,8192,1024).layout!=Layout::pair)
        throw std::runtime_error("SM7x compensated Q8x4 test failed");
    project(prefix,stream,true,true,1024);
    project(prefix,stream,true,true,51); // 32,819 tokens after eight full panels
    auto profile=guarded.at(0);
    profile.q8=Q8Kernel::wide;
    Dense wide(dense,profile);
    project(wide,stream,true,true,1057);
    Dense guarded_tail(stream,true,-1,{ae::MatmulMode::fast,RoutedMath::i8x2,1200});
    project(guarded_tail,stream,true,true);
    project(guarded_tail,stream,true,false,4096); // joined FP16 projection or native 2048-row fallback
    project(dense,stream,true,false);
    project(dense,stream,true,true);
    project(dense,stream,false,true);
    for (auto mode:{ae::MatmulMode::fast,ae::MatmulMode::compensated}) {
        Dense tensor(stream,true,-1,{mode});
        k_panels(tensor,stream);
        project(tensor,stream,true,false);
        project(tensor,stream,true,true);
        project(tensor,stream,false,true);
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
