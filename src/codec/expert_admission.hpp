#pragma once
#include "codec/expert_balance.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <functional>

namespace ae::codec {
// One sample per window. A long document must not drown out the next edit.
template<class Counts>
void update_density(float* rates,const Counts& counts,unsigned rows) {
    const float scale=0.5f/rows;
    for (unsigned i=0;i<counts.size();++i) rates[i]=0.5f*rates[i]+counts[i]*scale;
}

// The caller supplies eligible host sources. Count each missing upload
// once, even when many input rows share the same expert.
template<std::size_t N>
unsigned assign_host(const std::array<unsigned,N>& cold,auto& balance,
                     unsigned limit,unsigned max_visits,auto resident,auto assign) {
    unsigned count=0,rows=0;
    for (auto n:cold) count+=n!=0;
    if (!count || (!balance.enabled() && count<(max_visits==1 ? 4u : 12u))) return 0;
    balance.begin(count,limit);
    // For equal pair costs prefer ordinary RAM. This saves the staging
    // copy and leaves more immediately usable DMA sources for the GPU.
    for (unsigned lo=1;lo<=max_visits && rows+lo<=limit;lo+=2) {
        for (bool dma:{false,true}) for (unsigned id=0;id<N;++id) {
            const auto n=cold[id];
            if (n<lo || n>lo+1 || n>max_visits || rows+n>limit) continue;
            const auto [data,direct]=resident(id);
            if (!data || direct!=dma) continue;
            if (!balance.take(n)) return rows;
            assign(id,data,rows,n);
            rows+=n;
        }
    }
    return rows;
}

// A read-through tier behind the device cache. Only change ownership at
// route fences, never while a DMA stripe may still consume an old slot.
template<unsigned N>
class ExpertAdmission {
    const unsigned capacity_;
    std::array<int,N> slots_;
    std::array<float,N> rates_{};
    std::array<unsigned,N> free_;
    unsigned room_;
public:
    explicit ExpertAdmission(unsigned slots):capacity_(slots),room_(slots) {
        slots_.fill(-1);
        std::iota(free_.rend()-slots,free_.rend(),0u);
    }

    void begin(const std::array<unsigned,N>& misses,unsigned rows) {
        if (capacity_==N || !rows) return;
        update_density(rates_.data(),misses,rows);
        auto sorted=rates_;
        auto cut=sorted.begin()+capacity_;
        std::nth_element(sorted.begin(),cut,sorted.end(),std::greater<>{});
        // An existing owner wins ties. Retain this window's hits even
        // below the cutoff, so eviction never turns a hit into a file read.
        for (unsigned i=0;i<N;++i) {
            if (slots_[i]>=0 && !misses[i] && rates_[i]<=*cut) {
                free_[room_++]=unsigned(slots_[i]);
                slots_[i]=-1;
            }
        }
        for (unsigned i=0;i<N;++i)
            if (slots_[i]<0) slots_[i]=rates_[i]>=*cut ? -1 : -2;
    }
    int lookup(unsigned id) const { return slots_[id]; }
    int claim(unsigned id,unsigned ordinary=N) {
        if (slots_[id]==-1 && room_) {
            // CPU readers claim first. Leave low (direct DMA) slots
            // available for the upload crew, preserving their order.
            if (ordinary<N) {
                auto end=free_.begin()+room_;
                auto it=std::find_if(free_.begin(),end,[&](unsigned slot){return slot>=ordinary;});
                if (it!=end) std::rotate(it,it+1,end);
            }
            slots_[id]=int(free_[--room_]);
        }
        return slots_[id];
    }
    void discard(unsigned id) {
        if (slots_[id]>=0) free_[room_++]=unsigned(slots_[id]);
        slots_[id]=-1;
    }
};
}
