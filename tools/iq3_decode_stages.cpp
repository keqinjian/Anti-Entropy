// Diagnostic stage proxies, separate arrays deliberately expose costs.
// These are not additive timings of the fused original or candidate.
// Build/run on AVX2/FMA x86 only; see README-iq3-host.md. No real model.
#include "backends/cpu_projection.detail.hpp"
#include "backends/cpu_features.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <random>
#include <vector>
namespace {
using namespace ae::cpu::projection_detail;
using ae::flash::quant::scale;
using ae::flash::quant::nibble;
using ae::fp16::read16;
constexpr unsigned samples=17;
volatile std::uint64_t sink=0;
struct Group { unsigned a,b,sign; float gain; };
inline constexpr auto signs=[] {
    std::array<std::uint64_t,256> table{};
    for (unsigned i=0;i<256;++i) for (unsigned j=0;j<8;++j)
        table[i]|=std::uint64_t((i>>j)&1?255:1)<<(8*j);
    return table;
}();
inline constexpr auto parity=[]{
    std::array<unsigned char,128> table{};
    for (unsigned i=0;i<128;++i) table[i]=i+128*(std::popcount(i)&1);
    return table;
}();
template<bool Xxs,class Emit>
void groups(const Byte* w,unsigned cols,Emit&& emit) {
    constexpr auto bytes=Xxs?98:110;
    for (unsigned k=0;k<cols;k+=256,w+=bytes) {
        const auto d=scale(w);
        for (unsigned i=0;i<8;++i) {
            const auto* p=w+66+i*4;
            const unsigned packed=Xxs?read16(p)+(unsigned(read16(p+2))<<16):w[66+i];
            const float gain=Xxs?d*.25f*(1+2*(packed>>28)):d*(1+2*nibble(w+106,i));
            for (unsigned g=0;g<4;++g) {
                const auto* q=w+2+i*8+g*2;
                if constexpr (Xxs) emit(Group{q[0],q[1],parity[(packed>>(g*7))&127],gain});
                else emit(Group{q[0]+256*((packed>>(g*2))&1),
                                q[1]+256*((packed>>(g*2+1))&1),w[74+i*4+g],gain});
            }
        }
    }
}
template<bool Xxs>
void parse(const Byte* w,unsigned cols,Group* group) {
    groups<Xxs>(w,cols,[&](Group g){*group++=g;});
}
template<bool Xxs>
std::uint64_t codebook(Group g) {
    const auto& grid=[]()->decltype(auto) {
        if constexpr (Xxs) return (ae::flash::grid::iq3xxs);
        else return (ae::flash::grid::iq3s);
    }();
    return std::bit_cast<std::uint32_t>(grid[g.a]) |
        (std::uint64_t(std::bit_cast<std::uint32_t>(grid[g.b]))<<32);
}
std::uint64_t signed_word(Group g,std::uint64_t codes) {
    return std::bit_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm_sign_epi8(
        _mm_cvtsi64_si128(std::bit_cast<std::int64_t>(codes)),
        _mm_cvtsi64_si128(std::bit_cast<std::int64_t>(signs[g.sign])))));
}
__m256 scaled_word(Group g,std::uint64_t codes) {
    const auto x=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::bit_cast<std::int64_t>(codes))));
    return _mm256_mul_ps(x,_mm256_set1_ps(g.gain));
}
template<bool Xxs>
void lookup(const Group* groups,std::uint64_t* codes,std::size_t count) {
    for (std::size_t i=0;i<count;++i) codes[i]=codebook<Xxs>(groups[i]);
}
void restore(const Group* groups,const std::uint64_t* codes,std::uint64_t* signed_codes,std::size_t count) {
    for (std::size_t i=0;i<count;++i) signed_codes[i]=signed_word(groups[i],codes[i]);
}
void scaling(const Group* groups,const std::uint64_t* signed_codes,float* out,std::size_t count) {
    for (std::size_t i=0;i<count;++i) _mm256_storeu_ps(out+8*i,scaled_word(groups[i],signed_codes[i]));
}
template<bool Xxs>
void decode_only(const Byte* w,unsigned cols,float* out) {
    groups<Xxs>(w,cols,[&](Group g) {
        _mm256_storeu_ps(out,scaled_word(g,signed_word(g,codebook<Xxs>(g))));
        out+=8;
    });
}
float reduce(const __m256* a) {
    const auto v=_mm256_add_ps(_mm256_add_ps(a[0],a[2]),_mm256_add_ps(a[1],a[3]));
    auto t=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    t=_mm_add_ps(t,_mm_movehl_ps(t,t));
    return _mm_cvtss_f32(_mm_add_ss(t,_mm_shuffle_ps(t,t,1)));
}
template<unsigned N>
void dot_tile(const float* w,const float* x,unsigned cols,unsigned channels,unsigned j,unsigned row,float* y) {
    __m256 sums[N][4]{};
    for(unsigned c=0;c<cols;c+=32)for(unsigned g=0;g<4;++g){
        auto a=_mm256_loadu_ps(w+c+8*g);
        for(unsigned r=0;r<N;++r)
            sums[r][g]=_mm256_fmadd_ps(a,_mm256_loadu_ps(x+(row+r)*cols+c+8*g),sums[r][g]);
    }
    for(unsigned r=0;r<N;++r)y[(row+r)*channels+j]=reduce(sums[r]);
}
void dot(const float* w,const float* x,unsigned cols,unsigned channels,unsigned rows,float* y) {
    for(unsigned j=0;j<channels;++j){
        unsigned r=0;
        for(;r+1<rows;r+=2)dot_tile<2>(w+j*cols,x,cols,channels,j,r,y);
        if(r<rows)dot_tile<1>(w+j*cols,x,cols,channels,j,r,y);
    }
}
template<class F,class Observe>
void measure(std::string_view enc,unsigned cols,unsigned channels,unsigned rows,std::string_view stage,F&& fn,Observe&& observe) {
    fn(); sink=observe();
    for(unsigned i=0;i<samples;++i){
        const auto start=std::chrono::steady_clock::now();fn();
        const auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        sink=observe();
        std::cout<<enc<<','<<cols<<','<<channels<<','<<rows<<','<<stage<<','<<i<<','<<us<<'\n';
    }
}
template<bool Xxs>
void run(unsigned cols) {
    const std::string_view enc=Xxs?"IQ3_XXS":"IQ3_S";
    const auto fmt=format(enc);const unsigned channels=1048576/cols,pitch=cols/fmt.width*fmt.bytes;
    std::mt19937 rng(270102);
    std::vector<Byte> w(channels*pitch);
    for(auto& x:w)x=Byte(rng());
    for(std::size_t i=0;i<w.size();i+=fmt.bytes){w[i]=Byte(rng());w[i+1]=Byte(0x20+rng()%0x18);}
    std::vector<Group> groups(cols*channels/8);
    std::vector<std::uint64_t> codes(groups.size()),signed_codes(codes.size());
    std::vector<float> decoded(cols*channels),ref(decoded.size());
    measure(enc,cols,channels,1,"indices_and_gain",[&]{
        for(unsigned j=0;j<channels;++j)parse<Xxs>(w.data()+j*pitch,cols,groups.data()+j*cols/8);
    },[&]{return groups.back().a;});
    measure(enc,cols,channels,1,"lookup",[&]{lookup<Xxs>(groups.data(),codes.data(),codes.size());},[&]{return codes.back();});
    measure(enc,cols,channels,1,"sign",[&]{restore(groups.data(),codes.data(),signed_codes.data(),codes.size());},[&]{return signed_codes.back();});
    measure(enc,cols,channels,1,"scale",[&]{scaling(groups.data(),signed_codes.data(),decoded.data(),codes.size());},[&]{return std::bit_cast<std::uint32_t>(decoded.back());});
    for(unsigned j=0;j<channels;++j) for(unsigned k=0;k<cols;k+=fmt.width)
        fmt.codec->decode(w.data()+j*pitch+k/fmt.width*fmt.bytes,ref.data()+j*cols+k);
    if(std::memcmp(decoded.data(),ref.data(),ref.size()*4))throw std::runtime_error("staged decode mismatch");
    measure(enc,cols,channels,1,"decode_only",[&]{
        for (unsigned j=0;j<channels;++j)
            decode_only<Xxs>(w.data()+j*pitch,cols,decoded.data()+j*cols);
    },[&]{return std::bit_cast<std::uint32_t>(decoded.back());});
    if(std::memcmp(decoded.data(),ref.data(),ref.size()*4))throw std::runtime_error("decode-only mismatch");
    for(unsigned rows:{1u,2u,8u,32u}) {
        std::vector<float>x(rows*cols),y(rows*channels),baseline(y.size());
        for(auto& v:x)v=float(int(rng()%257)-128)/128;
        measure(enc,cols,channels,rows,"dot_expanded",[&]{dot(decoded.data(),x.data(),cols,channels,rows,y.data());},[&]{return std::bit_cast<std::uint32_t>(y.back());});
        View v{fmt,cols,channels,pitch,rows,channels,w.data(),x.data(),baseline.data()};
        measure(enc,cols,channels,rows,"original_fused",[&]{avx2(v,0,channels);},[&]{return std::bit_cast<std::uint32_t>(baseline.back());});
        if(std::memcmp(y.data(),baseline.data(),y.size()*4))throw std::runtime_error("staged dot mismatch");
    }
}
}
int main() {
    if(!ae::cpu::supports_avx2())return 2;
    std::cout<<"encoding,cols,channels,rows,stage,sample,total_us\n";
    for(auto cols:{512u,2048u}){run<false>(cols);run<true>(cols);}
}
