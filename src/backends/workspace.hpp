#pragma once
#include <algorithm>
#include <cstddef>

namespace ae {
// Run the same layout for a budget (null base) and for device pointers.
// Mutually exclusive phases start at the same mark, in stream order.
struct WorkspaceCursor {
    std::byte* base;
    std::size_t& bytes;

    template<class T>
    void operator()(T*& dst,std::size_t count) const {
        dst=base && count ? reinterpret_cast<T*>(base+bytes) : nullptr;
        bytes=(bytes+count*sizeof(T)+255)&~std::size_t(255);
    }

    auto phases() const {
        return [storage=base,start=bytes,&peak=bytes](auto bind) {
            std::size_t end=start;
            bind(WorkspaceCursor{storage,end});
            peak=std::max(peak,end);
        };
    }
};
} // namespace ae
