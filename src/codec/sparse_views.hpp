#pragma once
#include "core/read_view.hpp"
#include <algorithm>
#include <array>
#include <span>

namespace ae::codec {

#ifdef _WIN32
// Ask Windows for just the scattered row bytes, never their intervening
// gaps. Dispatch while the existing view is live, with no additional pin.
class RowHints {
    std::array<WIN32_MEMORY_RANGE_ENTRY,256> entries_;
    std::size_t count_=0;
public:
    void flush() {
        if (!count_) return;
        PrefetchVirtualMemory(GetCurrentProcess(),count_,entries_.data(),0);
        count_=0;
    }
    void add(const std::byte* src,std::size_t bytes) {
        entries_[count_++]={const_cast<std::byte*>(src),bytes};
        if (count_==entries_.size()) flush();
    }
};
#endif

// Rows are in file order. Keep exactly one aligned read-only view live,
// including its alignment prefix. A row straddling a boundary starts the
// next view, so the consumer can always read one complete compressed row.
template<class Row>
void sparse_views(const BinaryFile& file,uint64_t base,uint64_t bytes,size_t stride,
                  std::span<Row> rows,size_t limit,auto consume) {
    const ReadView::Source source(file);
    const auto align=ReadView::alignment();
    const auto address=[&](Row r) { return base+uint64_t(r.id)*stride; };
    while (!rows.empty()) {
        const auto start=address(rows.front());
        const auto end=std::min(base+bytes,start-start%align+limit);
        ReadView view(source,start,end-start);
#ifdef _WIN32
        RowHints hints;
        for (auto row:rows) {
            if (address(row)+stride>end) break;
            hints.add(view.data()+(address(row)-start),stride);
        }
        hints.flush();
#endif
        do {
            const auto row=rows.front();
            consume(row,view.data()+(address(row)-start));
            rows=rows.subspan(1);
        } while (!rows.empty() && address(rows.front())+stride<=end);
    }
}
}
