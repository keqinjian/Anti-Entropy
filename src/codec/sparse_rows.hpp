#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ae::codec {
// Keys index immutable model rows, never token histories or hidden states.
// A collision simply evicts the old packed bytes.
template<std::size_t Bytes>
class SparseRows {
    struct Entry {
        int id=-1;
        std::array<std::uint8_t,Bytes> data;
    };
    std::vector<Entry> slots_;
public:
    static constexpr std::size_t stride=sizeof(Entry);
    explicit SparseRows(std::size_t capacity):slots_(capacity) {}
    std::size_t size() const { return slots_.size(); }
    std::size_t slot(int id) const { return std::size_t(id)%size(); }
    bool contains(int id) const {
        return !slots_.empty() && slots_[slot(id)].id==id;
    }
    bool get(int id,void* dst) const {
        if (slots_.empty()) return false;
        const auto& entry=slots_[slot(id)];
        if (entry.id!=id) return false;
        std::memcpy(dst,entry.data.data(),Bytes);
        return true;
    }
    void put(int id,const void* src) {
        if (slots_.empty()) return;
        auto& entry=slots_[slot(id)];
        entry.id=id;
        std::memcpy(entry.data.data(),src,Bytes);
    }
};
} // namespace ae::codec
