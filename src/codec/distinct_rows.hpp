#pragma once
#include <algorithm>
#include <array>
#include <cstdint>

namespace ae::codec {

// Equal keys must identify identical input rows. The first n entries
// restore the original order. The remaining entries select one source
// row per key, padding the last panel with copies of row zero.
template<int Capacity>
struct DistinctRows {
    std::array<int,2*Capacity> order;

    template<class Key>
    constexpr int build(int n,int limit,int panel,Key key) {
        if (n>Capacity) return 0;
        const int budget=limit/panel*panel;
        std::array<unsigned short,2*Capacity> slots{};
        int* first=order.data()+n;
        int count=0;
        for (int i=0;i<n;++i) {
            const auto id=key(i);
            auto h=(std::uint64_t(id)*0x9e3779b97f4a7c15ULL>>32)%slots.size();
            while (slots[h] && key(first[slots[h]-1])!=id) h=(h+1)%slots.size();
            if (!slots[h]) {
                if (count==budget) return 0;
                first[count]=i;
                slots[h]=static_cast<unsigned short>(++count);
            }
            order[i]=slots[h]-1;
        }
        const int rows=(count+panel-1)/panel*panel;
        std::fill(first+count,first+rows,0);
        return rows;
    }
};
}
