#pragma once

#include "experts.hpp"
#include "codec/residency.hpp"
#include "planner/expert_quote.hpp"

#include <algorithm>
#include <array>

namespace ae::flash::detail {
// All picks for one expert are dispatched in the same pass. Each distinct
// expert wastes at most one partial group across the entire tile.
constexpr unsigned group_limit(unsigned picks,unsigned group_size) {
    return (picks+std::min(picks,experts)*(group_size-1))/group_size;
}

// One stripe holds an expert from every layer on this stage. Divide the
// layers over K/V planes and rotate those groups by one plane per slot.
// After one rotation each plane holds exactly one stripe, even with mixed
// codecs. Partial rotations let a short context lend space too.
struct TailSpace {
    unsigned planes=0,rows=0;
    std::uint64_t row_bytes=0,stripe=0,padding=0;
    std::array<std::uint64_t,layers/2+1> prefix{},peak{};

    constexpr TailSpace()=default;
    constexpr TailSpace(unsigned count,unsigned length,std::uint64_t bytes,unsigned depth,auto size)
        :planes(count),rows(length),row_bytes(bytes) {
        for (unsigned i=0;i<depth;++i) {
            const auto slice=size(i);
            stripe+=slice;
            if (planes) prefix[i%planes+1]+=slice;
        }
        for (unsigned p=0;p<planes;++p) prefix[p+1]+=prefix[p];
        for (unsigned i=0;i<planes;++i)
            for (unsigned g=0;g<planes;++g)
                peak[i]=std::max(peak[i],consumed(i,g));
    }

    constexpr std::uint64_t available(unsigned used) const {
        if (!planes) return 0;
        const auto space=(rows-used)*row_bytes;
        const auto partial=std::upper_bound(peak.begin(),peak.begin()+planes,space%stripe);
        return planes*(space/stripe)+(partial-peak.begin());
    }

    constexpr std::uint64_t offset(unsigned slot,unsigned group) const {
        const auto plane=(group+slot)%planes;
        return (plane+1)*(row_bytes*rows+padding)-consumed(slot,group);
    }

private:
    // At slot i, group g follows groups g+i ... g+1 on its current plane.
    constexpr std::uint64_t consumed(unsigned slot,unsigned group) const {
        const auto end=group+slot+1;
        return end/planes*stripe+prefix[end%planes]-prefix[group];
    }
};

struct Miss { unsigned slot,id; };
struct Assignment { unsigned slot,pick; };

// One host worklist across all layers. Slot directories live per layer,
// transient assignments scale with the actual prompt window.
struct Worklist {
    std::vector<int> next;
    std::vector<Assignment> jobs;
    explicit Worklist(unsigned count):next(count),jobs(count) {}
};

class ExpertSlots {
    unsigned capacity_, epoch_=0;
    const bool keep_hot_;
    const bool keep_decode_=keep_hot_ && planner::ExpertRates::automatic();
    std::array<int,experts> slot_,owner_;
    std::array<unsigned,experts> touched_{};
    std::array<std::uint8_t,experts> history_{};

    void release(unsigned slot) {
        if (owner_[slot]>=0) slot_[owner_[slot]]=-1;
        owner_[slot]=-1;
        touched_[slot]=0;
    }

    unsigned victim() const {
        if (!keep_decode_ || all_fit())
            return unsigned(std::min_element(touched_.begin(),touched_.begin()+capacity_)-touched_.begin());
        // Every two decode picks buy one more step, up to four. Never
        // evict a hit or an upload already issued in this batch.
        unsigned oldest=0,slot=0;
        for (unsigned i=0;i<capacity_;++i) {
            if (owner_[i]<0) return i;
            if (touched_[i]==epoch_) continue;
            const unsigned age=epoch_-touched_[i]+4-std::min<unsigned>(8,history_[owner_[i]])/2;
            if (age>oldest) { oldest=age; slot=i; }
        }
        return slot;
    }

public:
    explicit ExpertSlots(unsigned capacity,CodecPolicy policy=CodecPolicy::baseline)
        :capacity_(capacity),keep_hot_(codec::changes_residency(policy)) {
        slot_.fill(-1);
        owner_.fill(-1);
    }

    bool all_fit() const { return capacity_==experts; }
    unsigned stripe_width(unsigned limit) const {
        // Two alternating transfers plus retained hits in a small bank.
        return std::min(limit,std::max(1u,capacity_/3));
    }
    int lookup(unsigned id) const { return slot_[id]; }

    void resize(unsigned count) {
        for (unsigned slot=count;slot<capacity_;++slot) release(slot);
        capacity_=count;
    }

    // Group by expert across the window. A retire flag releases all slots
    // used up to this dispatch for subsequent uploads on the copy queue.
    template<class F>
    void schedule(Worklist& work,std::span<const Pick> picks,unsigned stripe,F&& dispatch,
                  const bool* bypass=nullptr) {
        std::array<unsigned,experts> ids;
        unsigned hits=0, tail=experts;
        std::array<int,experts> head;
        std::array<unsigned,experts> demand{};
        auto& [next,jobs]=work;
        head.fill(-1);
        const bool decode=keep_decode_ && !all_fit() && picks.size()==active;
        if (decode) for (auto p:picks) {
            auto& value=history_[p.expert];
            if (value<255) ++value;
        }
        for (int i=int(picks.size())-1;i>=0;--i) {
            const auto e=picks[i].expert;
            if (bypass && bypass[e]) continue;
            ++demand[e];
            next[i]=head[e];
            head[e]=i;
            if (next[i]>=0) continue;
            if (slot_[e]>=0) ids[hits++]=e;
            else ids[--tail]=e;
        }

        std::array<Miss,experts> misses;
        const auto count=hits+experts-tail;
        const bool overflow=count>capacity_;
        std::array<unsigned,experts> spill;
        unsigned room=capacity_,retire=0;
        if (overflow) {
            // Give past decode picks a vote in the final rotation. An
            // unselected or host-only expert cannot earn a device slot.
            if (keep_decode_ && picks.size()>active) {
                const unsigned rows=unsigned(picks.size()/active);
                for (unsigned i=0;i<experts;++i) {
                    if (demand[i]) demand[i]+=history_[i]*rows/8;
                    history_[i]/=2;
                }
            }
            for (unsigned i=0;i<experts;++i) demand[i]=demand[i]*experts+i;
            auto ranked=demand;
            const auto cut=ranked.end()-capacity_;
            std::nth_element(ranked.begin(),cut,ranked.end());
            std::partition(ids.begin()+tail,ids.end(),[&](unsigned e){return demand[e]<*cut;});

            // Reserve enough transient slots for two asynchronous stripes.
            unsigned lo=0,hi=capacity_;
            for (unsigned slot=0;slot<capacity_;++slot) {
                const int e=owner_[slot];
                if (e>=0 && demand[e]>=*cut) spill[--hi]=slot;
                else spill[lo++]=slot;
            }
            room=std::min(capacity_,std::max(lo,2*stripe));
            // Two DMA stripes can require more victims than the cold set
            // supplies. Keep the most requested hits and let the hottest
            // misses occupy the final rotation of the recycled slots.
            const auto victims=std::min(room,experts-tail);
            if (keep_hot_ && victims>lo) {
                std::nth_element(spill.begin()+lo,spill.begin()+victims,spill.begin()+capacity_,
                    [&](unsigned a,unsigned b){return demand[owner_[a]]<demand[owner_[b]];});
                std::nth_element(ids.begin()+tail,ids.end()-victims,ids.end(),
                    [&](unsigned a,unsigned b){return demand[a]<demand[b];});
            }
            // Only hits in recycled slots block the first wave of copies.
            // Compute these first, then run retained hits during DMA.
            std::array<bool,experts> recycled{};
            for (unsigned i=0;i<room;++i) recycled[spill[i]]=true;
            retire=unsigned(std::partition(ids.begin(),ids.begin()+hits,
                [&](unsigned e){return recycled[slot_[e]];})-ids.begin());
        }
        // Decode uploads and kernels share one stream. Keep the hit jobs
        // for the same launch if every miss fits a separate, free slot.
        const bool combine=decode && !overflow && tail<experts && experts-tail<=stripe;
        unsigned cursor=0,pending=0;
        ++epoch_;
        auto gather=[&](unsigned& n,unsigned slot,unsigned e) {
            for (int i=head[e];i>=0;i=next[i]) jobs[n++]={slot,unsigned(i)};
        };
        auto ready=[&](unsigned end,bool fence) {
            unsigned n=0;
            for (;cursor<end;++cursor) {
                const auto e=ids[cursor];
                touched_[slot_[e]]=epoch_;
                gather(n,unsigned(slot_[e]),e);
            }
            if (combine) pending=n;
            else if (n) dispatch(std::span(jobs).first(n),std::span<const Miss>{},fence);
        };
        ready(retire,true);
        // A pass cannot reuse its own slots until its kernels finish. Spread
        // the retained experts over passes so *each* refill has independent
        // computation to hide it, even with only two transfer slabs.
        while (cursor<hits || tail<experts) {
            const auto passes=std::max(1u,(experts-tail+room-1)/room);
            ready(cursor+(hits-cursor+passes-1)/passes,false);
            if (tail==experts) break;
            const auto needed=std::min(room,experts-tail);
            auto cold=std::span(misses).first(needed);
            for (unsigned i=0;i<needed;++i) {
                const auto e=ids[tail++];
                const auto slot=overflow ? spill[i] : victim();
                if (owner_[slot]>=0) slot_[owner_[slot]]=-1;
                slot_[e]=int(slot);
                owner_[slot]=int(e);
                touched_[slot]=epoch_;
                cold[i]={slot,e};
            }
            // Retire only passes that will be overwritten. Ordering by
            // address lets adjacent slots share a single transfer.
            std::ranges::sort(cold,{},&Miss::slot);
            try {
                for (unsigned off=0;off<needed;off+=stripe) {
                    auto part=cold.subspan(off,std::min(needed-off,stripe));
                    unsigned n=pending;
                    for (auto m:part) gather(n,m.slot,m.id);
                    dispatch(std::span(jobs).first(n),part,tail<experts && off+stripe>=needed);
                }
            } catch (...) {
                // The pass was booked before its first read. A retry must
                // never see a half-written or not-yet-submitted slot as a hit.
                for (auto m:cold) release(m.slot);
                throw;
            }
        }
        if (overflow) {
            const auto base=++epoch_;
            for (unsigned i=0;i<capacity_;++i) {
                touched_[i]=base+demand[owner_[i]]/experts;
                epoch_=std::max(epoch_,touched_[i]);
            }
        }
    }
};
} // namespace ae::flash::detail
