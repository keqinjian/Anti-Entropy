// Paged, lossless BF16/FP32. A 4-bit code stores one of 15 consecutive
// exponents. Escapes use the otherwise unused payload byte as a local
// index to a literal. FP32 keeps all lower 16 bits in a separate plane.
#pragma once
#include <cstdint>
#include <vector>
#include <algorithm>
#include <stdexcept>

namespace ae::codec {
struct ExponentPage {
    static constexpr unsigned count=4096;
    unsigned offset,base;
    static constexpr unsigned raw=256;
};

struct ExponentStore {
    std::vector<ExponentPage> pages;
    std::vector<std::uint8_t> data;
    std::vector<std::uint16_t> low;

    template<class UInt>
    void append(const std::vector<UInt>& words) {
        static_assert(sizeof(UInt)==2 || sizeof(UInt)==4);
        constexpr auto N=ExponentPage::count;
        if (words.size()%N) throw std::invalid_argument("requires whole exponent pages");
        for (size_t start=0;start<words.size();start+=N) {
            unsigned counts[256]{};
            std::uint16_t top[N];
            for (unsigned i=0;i<N;++i) {
                auto x=words[start+i];
                if constexpr (sizeof(UInt)==4) low.push_back(std::uint16_t(x));
                top[i]=std::uint16_t(x>>(sizeof(UInt)==4?16:0));
                ++counts[(top[i]>>7)&255];
            }
            unsigned base=0,best=0,total=0;
            for (unsigned e=0;e<256;++e) {
                total+=counts[e];
                if (e>=15) total-=counts[e-15];
                if (e>=14 && total>best) { base=e-14; best=total; }
            }
            const size_t at=data.size();
            if (at>UINT32_MAX) throw std::length_error("split the payload at 4 GiB");
            if (N-best>256) {
                pages.push_back({unsigned(at),ExponentPage::raw});
                const auto* p=reinterpret_cast<std::uint8_t*>(top);
                data.insert(data.end(),p,p+sizeof(top));
                continue;
            }
            pages.push_back({unsigned(at),base});
            // Align the next page. Lanes 0..31 share a byte with lanes 32..63.
            data.resize(at+N*3/2+((2*(N-best)+63)&~63u),0);
            auto* v=data.data()+at;
            unsigned escapes=0;
            for (unsigned i=0;i<N;++i) {
                const unsigned x=top[i];
                auto e=((x>>7)&255)-base;
                if (e<15) v[i]=std::uint8_t((x&127)|((x>>8)&128));
                else {
                    e=15;
                    v[i]=std::uint8_t(escapes);
                    v[N*3/2+2*escapes]=std::uint8_t(x);
                    v[N*3/2+2*escapes+1]=std::uint8_t(x>>8);
                    ++escapes;
                }
                v[N+i/64*32+i%32]|=std::uint8_t(e<<(4*(i/32%2)));
            }
        }
    }
    size_t bytes() const {return pages.size()*sizeof(ExponentPage)+data.size()+2*low.size();}
};

struct ExponentView {
    const unsigned char* data;
    const ExponentPage* pages;
    const unsigned short* low;
    __device__ unsigned top(unsigned i) const {
        constexpr unsigned N=ExponentPage::count;
        const auto page=pages[i/N];
        auto* p=data+page.offset;
        i%=N;
        if(page.base==ExponentPage::raw) return reinterpret_cast<const unsigned short*>(p)[i];
        unsigned a=p[i],e=p[N+i/64*32+i%32]>>(4*(i/32%2))&15;
        if(e==15) return reinterpret_cast<const unsigned short*>(p+N*3/2)[a];
        return (a&127)|((a&128)<<8)|((page.base+e)<<7);
    }
    template<class T> __device__ T read(unsigned i) const {
        if constexpr(sizeof(T)==2) return top(i);
        else return top(i)<<16|low[i];
    }
};
} // namespace ae::codec
