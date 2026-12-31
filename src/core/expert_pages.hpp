#pragma once
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace ae {

// A shared directory for a fixed budget of equal-size transfer pages.
// Count only device misses. Protect the source until DMA has completed.
class ExpertPages {
    struct Slot {
        int key = -1;
        bool busy = false;
    };
    std::vector<Slot> slots;
    std::vector<int> index;
    std::vector<std::uint8_t> heat;
    std::size_t probes = 0;
    std::mutex directory;

public:
    struct Lease {
        int slot = -1;
        bool hit = false;
    };
    ExpertPages(int keys, int capacity) : slots(capacity), index(keys, -1), heat(keys) {}

    Lease acquire(int key) {
        std::lock_guard lock(directory);
        if (++probes == heat.size()) {
            for (auto& h : heat) h >>= 1;
            probes = 0;
        }
        if (heat[key] < 255) ++heat[key];
        int i = index[key];
        if (i >= 0) {
            if (slots[i].busy) return {};
            slots[i].busy = true;
            return {i, true};
        }
        // On the second miss read directly into the retained page.
        // An incumbent wins ties so that a cyclic scan can still hit.
        if (heat[key] < 2) return {};
        int threshold = heat[key];
        for (int j = 0; j < int(slots.size()); ++j) {
            const auto& s = slots[j];
            if (s.busy || (s.key >= 0 && heat[s.key] >= threshold)) continue;
            i = j;
            if (s.key < 0) break;
            threshold = heat[s.key];
        }
        if (i < 0) return {};
        if (slots[i].key >= 0) index[slots[i].key] = -1;
        slots[i] = {key, true};
        index[key] = i;
        return {i, false};
    }

    void release(Lease& lease, bool valid = true) {
        if (lease.slot < 0) return;
        std::lock_guard lock(directory);
        auto& s = slots[lease.slot];
        if (!valid) {
            index[s.key] = -1;
            s.key = -1;
        }
        s.busy = false;
        lease = {};
    }
};
} // namespace ae
