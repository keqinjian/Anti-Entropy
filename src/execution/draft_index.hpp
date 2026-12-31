#pragma once
#include "execution/draft_policy.hpp"
#include <bit>

namespace ae::draft {

// Retain the original source and edit-cursor priority. On a miss, an
// opt-in request may also reuse a long suffix of its own committed output.
class LocalLookup {
    using Ids = std::span<const int>;
    using Bucket = std::array<std::uint32_t, 4>;
    SourceLookup source_;
    std::vector<Bucket> buckets_;
    std::size_t next_ = 8;
    bool enabled_, self_ = false;

    std::size_t slot(Ids ids, std::size_t end) const {
        const auto x = (std::uint64_t(ids[end-4]) << 32) | std::uint32_t(ids[end-3]);
        const auto y = (std::uint64_t(ids[end-2]) << 32) | std::uint32_t(ids[end-1]);
        const auto h = x * 0x9e3779b185ebca87ULL ^ y * 0xc2b2ae3d27d4eb4fULL;
        return (h ^ (h >> 32)) & (buckets_.size() - 1);
    }

    void extend(Ids output) {
        const auto slots = std::bit_ceil(std::clamp<std::size_t>(output.size() / 2, 64, 65536));
        if (slots > buckets_.size()) {
            buckets_.assign(slots, {});
            next_ = 8;
        }
        for (; next_ < output.size(); ++next_) {
            auto& b = buckets_[slot(output, next_)];
            b = {std::uint32_t(next_), b[0], b[1], b[2]};
        }
    }

public:
    explicit LocalLookup(bool enabled) : enabled_(enabled) {}

    Ids propose(Ids ids, std::size_t limit, std::size_t prompt, bool with_mtp) {
        self_ = false;
        auto copy = source_.propose(ids, limit, prompt, with_mtp);
        if (!enabled_ || !copy.empty() || !with_mtp || !limit || ids.size() - prompt < 19)
            return copy;
        const auto output = ids.subspan(prompt);
        extend(output);
        // Hash collisions only evict opportunities. Compare every suffix ID.
        std::size_t best = 15, start = 0;
        for (auto end : buckets_[slot(output, output.size())]) {
            if (end < 16 || output.size() - end < 3) continue;
            std::size_t n = 0;
            while (n < 32 && n < end && output[end-1-n] == output[output.size()-1-n]) ++n;
            if (n > best) { best = n; start = end; }
        }
        if (!start) return {};
        self_ = true;
        return output.subspan(start, std::min({limit, std::size_t{15}, output.size() - start}));
    }

    void observe(Ids ids, Ids accepted) {
        if (self_) source_.pause();
        else source_.observe(ids, accepted);
    }
};

} // namespace ae::draft
