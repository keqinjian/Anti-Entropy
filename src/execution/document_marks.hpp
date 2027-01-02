#pragma once
#include <algorithm>
#include <array>
#include <cstddef>

namespace ae::qwen::detail {

// One private KV bank, several snapshots of its non-append-only state.
// Positions index the same host slots across requests on this lane.
struct DocumentMarks {
    static constexpr unsigned capacity=4, minimum=8192;
    std::array<unsigned,capacity> positions{};

    void retain(std::size_t prefix) {
        for (auto& at:positions) if (at>prefix) at=0;
    }
    unsigned latest() const { return *std::max_element(positions.begin(),positions.end()); }

    // Keep the final window, and progressively wider edits of a document.
    // Cut only between complete arithmetic tiles, even on a resumed read.
    static DocumentMarks targets(unsigned start,unsigned total,unsigned tile,unsigned slots) {
        DocumentMarks result;
        if (!slots || total<minimum) return result;
        const unsigned tails[]{1,total/16,total/3,total/2};
        unsigned before=total;
        for (unsigned i=0;i<slots;++i) {
            const auto stop=std::min(before-1,total-tails[i]);
            if (stop<start+tile) break;
            before=result.positions[i]=start+(stop-start)/tile*tile;
        }
        return result;
    }

    // Reuse physical slots, never move saved payloads. Removing a mark adds
    // its left gap to every replay in its right gap. Weight recent edits more.
    unsigned victim(unsigned at,unsigned total,unsigned slots) const {
        unsigned best=0;
        double cost=0;
        for (unsigned i=0;i<slots;++i) {
            const auto p=positions[i];
            if (!p) return i;
            unsigned left=0,right=at;
            for (auto other:positions) {
                if (other<p) left=std::max(left,other);
                if (other>p) right=std::min(right,other);
            }
            const double age=total-p;
            const double loss=double(p-left)*(right-p)/(age*age);
            if (!i || loss<cost) { best=i; cost=loss; }
        }
        return best;
    }

    DocumentMarks updates(unsigned start,unsigned total,unsigned tile,unsigned slots,std::size_t prompt) const {
        if (!slots || total<minimum) return {};
        auto cuts=targets(start,total,tile,slots);
        if (!cuts.latest() && start && start>=prompt) {
            // Short appends can accumulate for many turns without an inner
            // tile. An exact prompt has no deferred draft pairs. A live
            // continuation must first finish its new input to flush them.
            const auto at=start==prompt ? start : total;
            if (at>=latest()+std::max(2*tile,minimum/2)) cuts.positions[0]=at;
        }
        if (!latest()) return cuts;
        auto next=*this;
        for (unsigned i=slots;i>0;--i)
            if (auto at=cuts.positions[i-1]) next.positions[next.victim(at,total,slots)]=at;
        for (unsigned i=0;i<slots;++i)
            if (next.positions[i]==positions[i]) next.positions[i]=0;
        return next;
    }
};

} // namespace ae::qwen::detail
