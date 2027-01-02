#include "backends/cpu_projection.hpp"
#include "backends/cpu_projection.detail.hpp"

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

// A one-hot panel isolates every packed weight from reduction/cancellation.
// Construct the bitplanes and expected values from chosen symbols/scales,
// not by invoking the decoder used by the reference projection.
void packed_planes() {
    const auto check_block=[](std::string_view encoding,const std::vector<Byte>& packed,
                              const std::vector<float>& expected) {
        const auto cols=expected.size();
        std::vector<float> x(cols*cols),out(cols,sentinel);
        for (std::size_t i=0;i<cols;++i) x[i*cols+i]=1.f;
        project({encoding,cols,1,packed},cols,x,out);
        for (std::size_t i=0;i<cols;++i)
            check(same(out[i],reference(expected,x.data()+i*cols)),"low-bit plane/scale mismatch");
    };
    for (bool five:{false,true}) {
        std::vector<Byte> p(five?176:144);
        p[1]=0x38; p[3]=0x3c; // half scales: gain=0.5, min=1.
        constexpr int gains[]={0,1,63,32,15,16,47,62};
        constexpr int mins[]={63,0,1,32,47,16,15,62};
        for (unsigned g=0;g<4;++g) {
            p[4+g]=Byte(gains[g]|((gains[g+4]>>4)<<6));
            p[8+g]=Byte(mins[g]|((mins[g+4]>>4)<<6));
            p[12+g]=Byte((gains[g+4]&15)|((mins[g+4]&15)<<4));
        }
        std::vector<float> expected(256);
        auto* low=p.data()+16+(five?32:0);
        for (unsigned g=0;g<8;++g) for (unsigned i=0;i<32;++i) {
            const unsigned code=(i+3*g)%(five?32:16);
            low[(g/2)*32+i]|=Byte((code&15)<<(4*(g&1)));
            if (five) p[16+i]|=Byte((code>>4)<<g);
            expected[32*g+i]=(.5f*gains[g])*code-float(mins[g]);
        }
        check_block(five?"Q5_K":"Q4_K",p,expected);
    }
    for (bool xs:{false,true}) {
        std::vector<Byte> p(xs?136:18);
        p[1]=0xb8; // negative half scale -0.5.
        constexpr int scales[]={-32,-31,-1,0,1,15,16,31};
        std::vector<float> expected(xs?256:32);
        const unsigned groups=xs?8:1;
        auto* codes=p.data()+(xs?8:2);
        unsigned high=0;
        for (unsigned g=0;g<groups;++g) {
            if (xs) {
                const auto s=unsigned(scales[g]+32);
                p[4+g/2]|=Byte((s&15)<<(4*(g&1)));
                high|=(s>>4)<<(2*g);
            }
            const float gain=xs?-.5f*scales[g]:-.5f;
            for (unsigned i=0;i<16;++i) {
                const auto lo=(i+g)%16,hi=15-lo;
                codes[g*16+i]=Byte(lo|(hi<<4));
                expected[g*32+i]=ae::flash::grid::iq4[lo]*gain;
                expected[g*32+i+16]=ae::flash::grid::iq4[hi]*gain;
            }
        }
        if (xs) {p[2]=Byte(high);p[3]=Byte(high>>8);}
        check_block(xs?"IQ4_XS":"IQ4_NL",p,expected);
    }
}

void projections() {
    packed_planes();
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
    try {projections();invalid();}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    std::cout<<"CPU projection scalar/dispatch, strided writes and validation passed\n";
}
