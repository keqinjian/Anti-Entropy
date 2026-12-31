#pragma once
#include "backends/memory.hpp"
#include "codec/expert_admission.hpp"
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <utility>

namespace ae::codec {
// One packed expert, possibly split over several tensors in the source
// file. Only the DMA pointer is handed to the device. Independent readers
// can prepare disjoint projections of the same expert in parallel.
struct ExpertSource {
    using Byte=std::uint8_t;
    Byte *dma,*mirror;
    bool direct,hit;

    bool needs_fill() const { return !hit || !direct; }
    void fill(size_t offset,size_t bytes,const auto& read) const {
        if (hit) std::memcpy(dma+offset,mirror+offset,bytes);
        else {
            read(dma+offset,bytes);
            if (mirror) std::memcpy(mirror+offset,dma+offset,bytes);
        }
    }
    bool follows(const ExpertSource& prev,size_t bytes) const {
        // Even adjacent virtual addresses may belong to different DMA grants.
        return direct==prev.direct && dma==prev.dma+bytes;
    }
};

// Submit ready DMA runs before spending CPU time on the other sources.
// A run must be contiguous in both the source grant and device storage.
inline void send_experts(std::span<const ExpertSource> src,size_t bytes,bool prepared,
                         auto address,auto send) {
    for (size_t i=0;i<src.size();) {
        if (src[i].needs_fill()!=prepared) { ++i; continue; }
        auto* dst=address(i);
        auto end=i+1;
        while (end<src.size() && src[end].needs_fill()==prepared &&
               src[end].follows(src[end-1],bytes) && address(end)==dst+(end-i)*bytes) ++end;
        send(dst,src[i].dma,(end-i)*bytes);
        i=end;
    }
}

template<unsigned N>
class HostExperts {
    using Byte=ExpertSource::Byte;
    const unsigned direct_;
    const size_t bytes_;
    cuda::Pinned pages_;
    std::unique_ptr<Byte[]> ordinary_;
public:
    ExpertAdmission<N> admission;
    uint64_t hits=0;
    HostExperts(unsigned slots,unsigned direct,size_t bytes)
        :direct_(direct),bytes_(bytes),pages_(direct*bytes),admission(slots) {
        if (slots>direct) ordinary_=std::make_unique_for_overwrite<Byte[]>((slots-direct)*bytes);
    }

    // Read-only through the next admission fence. No staging slot or
    // transfer credit is consumed by an expert executed on its host copy.
    std::pair<const Byte*,bool> resident(unsigned id) const {
        const int slot=admission.lookup(id);
        if (slot<0) return {nullptr,false};
        if (unsigned(slot)<direct_) return {pages_.data<Byte>()+slot*bytes_,true};
        return {ordinary_.get()+(slot-direct_)*bytes_,false};
    }

    ExpertSource acquire(unsigned id,Byte* scratch,bool cpu=false) {
        const bool hit=admission.lookup(id)>=0;
        const auto slot=admission.claim(id,cpu ? direct_ : N);
        if (hit) hits+=bytes_;
        if (slot<0) return {scratch,nullptr,false,false};
        if (unsigned(slot)<direct_) return {pages_.data<Byte>()+slot*bytes_,nullptr,true,hit};
        return {scratch,ordinary_.get()+(slot-direct_)*bytes_,false,hit};
    }
};
}
