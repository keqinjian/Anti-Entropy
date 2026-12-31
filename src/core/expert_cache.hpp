#pragma once
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <vector>

namespace ae {
// Dense (layer, expert) keys, one fixed-size device slot per resident.
// find() and insert() pin slots until the next wave. For windows larger
// than the cache, probe all keys first and submit hits in the first wave.
class ExpertCache {
    struct Slot {
        int key = -1;
        unsigned wave = 0;
        std::uint64_t last = 0, rank = 0;
    };
    std::vector<Slot> slots;
    std::vector<int> index;
    std::vector<std::uint8_t> frequency;
    int filled = 0;
    std::uint64_t probes = 0;
    unsigned wave = 0;
    bool grouped = false;

    Slot touch(int key) const {
        // Age decode routes in coarse intervals. Each doubling of reuse
        // earns one extra interval, including reuse observed in prefill.
        const auto span = std::max(slots.size(), index.size() / 8);
        return {key, wave, probes, probes / span + std::bit_width(unsigned(frequency[key]))};
    }

public:
    ExpertCache(int capacity, int keys) : slots(capacity), index(keys, -1), frequency(keys) {}
    int size() const { return int(slots.size()); }
    bool contains(int key) const { return index[key] >= 0; }
    void begin_wave(int rows = 1) { ++wave; grouped = rows > 1; }

    void observe(int key, int uses = 1) {
        // Keep history even for nonresidents. A recurring miss can earn
        // a slot, while a long prompt gradually loses its influence.
        if (++probes % index.size() == 0) {
            for (auto& f : frequency) f >>= 1;
        }
        auto& f = frequency[key];
        f = std::uint8_t(std::min(255, f + uses));
    }
    int find(int key, int uses = 1) {
        observe(key, uses);
        const int i = index[key];
        if (i >= 0) slots[i] = touch(key);
        return i;
    }

    int insert(int key) {
        int i = filled;
        if (filled < size()) {
            ++filled;
        } else {
            // Reuse the same low-score slots on ties. Rotating through
            // all equals would evict every hit on a cyclic layer scan.
            // Prefill revisits the same layer immediately, so use LRU.
            std::uint64_t best = UINT64_MAX;
            for (int j = 0; j < size(); ++j) {
                const auto& s = slots[j];
                const auto score = grouped ? s.last : s.rank;
                if (s.wave != wave && score < best) {
                    i = j;
                    best = score;
                }
            }
            assert(i < size());
            index[slots[i].key] = -1;
        }
        slots[i] = touch(key);
        return index[key] = i;
    }
};
} // namespace ae
