#pragma once

#include "codec/expert_pull.hpp"
#include "execution/qwen_weights.hpp"
#include <algorithm>

namespace ae::qwen {
// Between layers the only live data for each earlier tile is its residual.
// Pack whole tiles into unused K/V tails first, then borrow expert slots.
// The last tile stays in the regular workspace. Only a private, identity-
// mapped context can lend memory, never a shared prefix or a page pool.
struct SweepSpace {
    unsigned capacity, slots;
    static constexpr size_t row=4*width*sizeof(float);
    static constexpr unsigned plane_count(Segment seg) { return 2*(seg.end/4-seg.begin/4); }
    unsigned planes=plane_count({});
    unsigned pitch=512; // physical words per token in one K or V bank
    // Reserve the exact prefix permanently. Reclaim only regular tail rows.
    size_t extra=0;
    size_t projection_bytes=expert_bytes;
    size_t loan_bytes=3*projection_bytes;
    constexpr size_t bytes() const { return (size_t(capacity)*pitch+extra)*sizeof(float); }

    // A residual row need not span an integral number of KV rows. Round
    // the live prefix to pages, then fit whole objects into the free bytes.
    static constexpr size_t free_bytes(unsigned capacity,unsigned end,unsigned words) {
        const auto live=(end+63)/64*64;
        return live<capacity ? size_t(capacity-live)*words*sizeof(float) : 0;
    }

    // Whole slots in the decode view precede the retractable K/V tail.
    static constexpr unsigned loan_count(size_t free,unsigned planes,unsigned work,size_t stride) {
        const auto count=work+free/stride*planes;
        // In the worst case every requested expert needs a different slot.
        return count>=codec::PullMap::routes*codec::PullMap::max_rows ?
            unsigned(std::min<size_t>(count,blocks*256)):0;
    }
    static constexpr unsigned loans(unsigned capacity,unsigned end,unsigned work=0,unsigned planes=plane_count({}),
                                    unsigned words=512,size_t span=expert_bytes) {
        return loan_count(free_bytes(capacity,end,words),planes,work,3*span);
    }
    constexpr unsigned lend(unsigned end,unsigned work) const {
        return loan_count(free_bytes(capacity,end,pitch),planes,work,loan_bytes);
    }
    constexpr unsigned tail(unsigned end,unsigned tile) const {
        return unsigned(free_bytes(capacity,end,pitch)/(tile*row))*planes;
    }
    constexpr size_t offset(unsigned i,unsigned tile) const {
        return ((i%planes+1)*bytes()-(i/planes+1)*row*tile)/sizeof(float);
    }
    // The last tile stays in workspace. Earlier tiles share three banks,
    // with one complete expert layer reserved even at the end of history.
    static constexpr unsigned slots_for(unsigned rows,unsigned tile) {
        const auto per_bank=((rows-1)/tile+2)/3;
        return 256+unsigned((per_bank*row*tile+expert_bytes-1)/expert_bytes);
    }
    constexpr unsigned whole(unsigned end,unsigned tile) const {
        return 1+tail(end,tile)+3*unsigned((slots-256)*projection_bytes/(tile*row));
    }

    // One pitched copy scatters a tile across equally spaced K/V planes.
    // This needs backing for every tile because the workspace stages each
    // transfer. Prefer direct views whenever they can hold the same sweep.
    constexpr unsigned stripes(unsigned end,unsigned tile,unsigned count) const {
        if (count<=whole(end,tile)) return 0;
        const auto free=free_bytes(capacity,end,pitch);
        for (unsigned parts=2;parts<=planes && tile%parts==0;parts*=2) {
            const auto piece=tile*row/parts;
            if ((planes/parts)*(free/piece)>=count) return parts;
        }
        return 0;
    }
    constexpr size_t stripe_offset(unsigned i,unsigned tile,unsigned parts) const {
        const unsigned groups=planes/parts;
        return ((i%groups*parts+1)*bytes()-(i/groups+1)*(tile*row/parts))/sizeof(float);
    }

    unsigned limit(unsigned start,unsigned remaining,unsigned tile,bool split=false) const {
        // End of live KV increases with sweep size. Find the last full
        // tile that fits without changing the requested arithmetic shape.
        unsigned lo=1, hi=(remaining+tile-1)/tile;
        while (lo<hi) {
            const unsigned mid=(lo+hi+1)/2;
            const unsigned end=start+std::min(mid*tile,remaining);
            if (mid<=whole(end,tile) || (split && stripes(end,tile,mid))) lo=mid;
            else hi=mid-1;
        }
        return lo*tile;
    }
};
}
