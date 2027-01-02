#include "backends/cpu_projection.hpp"
#include "backends/cpu_projection.detail.hpp"
#include "backends/cpu_features.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using ae::cpu::ProjectionWeights;
using ae::cpu::projection_detail::Byte;
using ae::cpu::projection_detail::View;
using namespace ae::cpu;
constexpr float sentinel=-123.25f;

void check(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
bool same(float a,float b) {
    return std::bit_cast<std::uint32_t>(a)==std::bit_cast<std::uint32_t>(b);
}
void rejects(auto&& call) {
    try {call();}
    catch(const std::invalid_argument&) {return;}
    throw std::runtime_error("invalid projection accepted");
}
float reference(std::span<const float> w,const float* x) {
    // Simulate one independent CUDA lane at a time, rather than the
    // block/tile or vector loops of the implementation.
    float a[32]{};
    for(unsigned lane=0;lane<32;++lane)
        for(std::size_t i=lane;i<w.size();i+=32)
            a[lane]=std::fma(w[i],x[i],a[lane]);
    for(unsigned d=16;d;d/=2)
        for(unsigned lane=0;lane<d;++lane) a[lane]+=a[lane+d];
    return a[0];
}

struct Fixture {
    std::string_view encoding;
    std::size_t cols,channels,pitch;
    std::vector<Byte> packed;
    std::vector<float> decoded;

    Fixture(std::string_view enc,std::size_t k,std::size_t m,std::mt19937& rng)
        :encoding(enc),cols(k),channels(m),pitch(projection_row_bytes(enc,k)),
         packed(m*pitch+1),decoded(m*k) {
        auto* bytes=packed.data()+1; // deliberately unaligned.
        for(auto& p:packed)p=Byte(rng());
        constexpr std::uint16_t halfs[]={0,0x8000,1,0x8001,0x03ff,0x83ff,0x0400,0x8400,0x3800,0xb400,0x7bff,0xfbff};
        if(enc=="F32"||enc=="F16"||enc=="BF16") {
            const auto width=enc=="F32"?4u:2u;
            for(std::size_t i=0;i<m*k;++i) {
                std::uint32_t word;
                float value;
                if(enc=="F32") {
                    const float choices[]={-0.f,0.f,0x1p-149f,-0x1p-149f,2.25f,-1.f,0x1p-40f,-0x1p-40f};
                    value=choices[i%std::size(choices)];
                    word=std::bit_cast<std::uint32_t>(value);
                } else if(enc=="F16") {
                    word=halfs[i%std::size(halfs)];
                    value=ae::fp16::scale(std::uint16_t(word));
                } else {
                    constexpr std::uint16_t bits[]={0,0x8000,1,0x8001,0x0080,0x8080,0x3f80,0xbf80,0x3e00,0xbe00};
                    word=bits[i%std::size(bits)];
                    value=std::bit_cast<float>(word<<16);
                }
                for(unsigned b=0;b<width;++b)bytes[i*width+b]=Byte(word>>(8*b));
                decoded[i]=value;
            }
        } else {
            const auto& c=*std::find_if(std::begin(ae::flash::quant::codecs),std::end(ae::flash::quant::codecs),
                [&](const auto& codec){return codec.name==enc;});
            for(std::size_t block=0;block<m*pitch/c.bytes;++block) {
                auto* p=bytes+block*c.bytes;
                const auto d=halfs[block%std::size(halfs)];
                const unsigned offset=enc=="Q6_K"?208:0;
                p[offset]=Byte(d);p[offset+1]=Byte(d>>8);
                if(enc=="Q4_K"||enc=="Q5_K") {
                    const auto min=halfs[(block+3)%std::size(halfs)];
                    p[2]=Byte(min);p[3]=Byte(min>>8);
                }
                if(enc=="Q6_K") {
                    p[192]=0x80;p[193]=0x7f;p[194]=0;p[195]=0xff;
                }
                // Existing separately reviewed scalar GGUF decoder. It does
                // not use the candidate's packed SIMD planes, sign words,
                // or any FMA/reduction logic.
                c.decode(p,decoded.data()+block*c.width);
            }
        }
    }
    ProjectionWeights weights() const {return {encoding,cols,channels,{packed.data()+1,channels*pitch}};}
    std::span<const float> row(std::size_t j) const {return {decoded.data()+j*cols,cols};}
};

void projections() {
    std::mt19937 rng(2027);
    ae::Workers workers(4);
    for(auto encoding:{"F32","F16","BF16","Q6_K","Q8_0","IQ3_S","IQ3_XXS","Q4_K","Q5_K","IQ4_XS","IQ4_NL"}) {
        const auto fmt=projection_detail::format(encoding);
        std::array<std::size_t,7> columns={1,31,32,33,256,512,2048};
        for(const auto cols:columns) {
            if(cols%fmt.width)continue;
            constexpr std::size_t channels=13;
            Fixture f(encoding,cols,channels,rng);
            check(supports_projection(encoding),"supported format missing");
            for(std::size_t j=0;j<channels;++j) {
                std::vector<float> decoded(cols);
                decode_projection_row(encoding,f.weights().bytes.subspan(j*f.pitch,f.pitch),decoded);
                for(std::size_t k=0;k<cols;++k)check(same(decoded[k],f.row(j)[k]),"row decode mismatch");
            }
            for(std::size_t n:{1u,2u,3u,4u,5u,8u,16u,17u}) {
                std::vector<float> x(n*cols), y(n*channels,sentinel), scalar(y);
                for(std::size_t i=0;i<x.size();++i)x[i]=i%7==0?-0.f:float(int(rng()%257)-128)/16;
                // This is an independent reference path even on AVX2 hosts.
                const View view{fmt,cols,channels,f.pitch,n,channels,f.weights().bytes.data(),x.data(),scalar.data()};
                projection_detail::scalar(view,1,channels-2);
                project_channels(f.weights(),n,x,y,1,channels-2,&workers,{1,4});
                for(std::size_t j=0;j<channels;++j)for(std::size_t r=0;r<n;++r) {
                    const auto expect=j>=1 && j<channels-2 ? reference(f.row(j),x.data()+r*cols) : sentinel;
                    check(same(y[r*channels+j],expect),"partial AVX2/dispatch results");
                    check(same(scalar[r*channels+j],expect),"scalar results");
                }
                // Loader-style contiguous weight stripes directly into
                // caller-owned, much wider output. No temporary scatter.
                std::fill(y.begin(),y.end(),sentinel);
                const ProjectionWeights stripe{encoding,cols,3,f.weights().bytes.subspan(3*f.pitch,3*f.pitch)};
                project_strided(stripe,n,x,std::span<float>(y).subspan(3),channels,&workers);
                for(std::size_t j=0;j<channels;++j)for(std::size_t r=0;r<n;++r) {
                    const auto expect=j>=3 && j<6 ? reference(f.row(j),x.data()+r*cols) : sentinel;
                    check(same(y[r*channels+j],expect),"striped results or sentinel");
                }
            }
        }
    }
}

void iq3_experiment() {
    if (!supports_avx2()) return; // Never enter an ISA-specific object on this host.
    std::mt19937 rng(2031);
    ae::Workers workers(4);
    for (auto encoding:{"IQ3_S","IQ3_XXS"}) {
        const auto fmt=projection_detail::format(encoding);
        for (std::size_t cols:{256,512,2048,2560}) {
            // Include odd output-channel tails, a strided destination, and a
            // partial range (as when the weight reader slices a matrix).
            constexpr std::size_t channels=11,stride=17;
            Fixture f(encoding,cols,channels,rng);
            for (std::size_t rows:{1,2,4,5,8,17,32}) {
                std::vector<float> x(rows*cols), y(rows*stride,sentinel);
                for (auto& v:x) v=float(int(rng()%257)-128)/16;
                const View view{fmt,cols,channels,f.pitch,rows,stride,f.weights().bytes.data(),x.data(),y.data()};
                workers.chunks(channels-2,[&](unsigned first,unsigned last) {
                    projection_detail::avx2_iq3_reuse(view,first+1,last+1);
                },{1,4});
                for (std::size_t r=0;r<rows;++r) for (std::size_t j=0;j<stride;++j) {
                    const float expected=(j>=1 && j<channels-1)?reference(f.row(j),x.data()+r*cols):sentinel;
                    check(same(y[r*stride+j],expected),"IQ3 experiment changed reference bits or sentinel");
                }
            }
        }
    }
}
void invalid() {
    std::array<Byte,64> packed{};
    std::vector<float> x(4), y(4,sentinel);
    ProjectionWeights w{"F32",4,4,packed};
    for(auto unsupported:{"Q6x4","Q8x4","IQ3_P","Q2_K","nonsense"}) {
        check(!supports_projection(unsupported),"unsupported format advertised");
        rejects([&]{projection_row_bytes(unsupported,4);});
    }
    rejects([&]{project({"F32",0,4,{}},1,x,y);});
    rejects([&]{project({"F32",4,0,{}},1,x,y);});
    rejects([&]{project({"Q6_K",255,1,{}},1,x,y);});
    rejects([&]{project({"F32",4,4,std::span<const Byte>(packed).first(63)},1,x,y);});
    rejects([&]{project(w,1,std::span<const float>(x).first(3),y);});
    rejects([&]{project(w,1,x,std::span<float>(y).first(3));});
    rejects([&]{project(w,std::numeric_limits<std::size_t>::max(),x,y);});
    rejects([&]{project_channels(w,1,x,y,3,2);});
    rejects([&]{project_channels(w,1,x,y,0,5);});
    rejects([&]{project_strided(w,1,x,y,3);});
    rejects([&]{project_strided(w,2,x,y,std::numeric_limits<std::size_t>::max());});
    rejects([&]{project(w,1,x,x);});
    rejects([&]{project(w,1,x,y,nullptr,{1,2});});
    ae::Workers workers(2);
    rejects([&]{project(w,1,x,y,&workers,{1,1});});
    rejects([&]{project(w,1,x,y,&workers,{0,3});});
    rejects([&]{project(w,1,x,y,&workers,{2,0});});
    const auto* bytes=reinterpret_cast<const Byte*>(y.data());
    rejects([&]{project({"F32",1,4,{bytes,16}},1,std::span<const float>(x).first(1),y);});
    rejects([&]{decode_projection_row("F32",{bytes,16},y);});
    rejects([&]{decode_projection_row("F32",packed,y);});
    check(std::all_of(y.begin(),y.end(),[](float v){return same(v,sentinel);}),"invalid call wrote output");
    project(w,0,{},{});
    project_channels(w,1,x,y,2,2);
    check(std::all_of(y.begin(),y.end(),[](float v){return same(v,sentinel);}),"empty range wrote output");
}
} // namespace

int main() {
    try {projections();iq3_experiment();invalid();}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    std::cout<<"CPU projection scalar/dispatch, IQ3 row reuse, strided writes and validation passed\n";
}
