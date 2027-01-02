#pragma once
#include "execution/qwen_tap_layout.hpp"
#include <algorithm>
#include <iterator>
#include <optional>
#include <span>
#include <vector>

namespace ae::stq {

// A target checkpoint has no draft KV. Only a strict extension of the
// live input sequence can resume both models at their respective cursors.
struct Prefix {
    std::vector<int> history;
    int checkpoint=0;
    std::optional<int> draft_end;

    enum class Source { cold, live, checkpoint };
    struct Resume {
        Source source=Source::cold;
        // Matching history may extend beyond the rows that can resume.
        int rows=0, common_tokens=0, draft_end=0, draft_reused=0;

        void proposed(int pos) {
            // Count old KV only on the first real proposal. Its first
            // attention row includes the anchor in the sliding window.
            if (draft_end<=rows)
                draft_reused=std::max(0,draft_end-std::max(0,pos+1-qwen::TapLayout::window));
            draft_end=pos;
        }
    };

    Resume match(std::span<const int> ids,bool draft) const {
        if (history.empty()) return {};
        const auto common=std::mismatch(history.begin(),history.end(),ids.begin(),ids.end()).second-ids.begin();
        // Recompute at least one prompt row to obtain the next logits.
        if (common==std::ssize(history) && common<std::ssize(ids) && (!draft || draft_end))
            return {Source::live,int(common),int(common),draft_end.value_or(0)};
        if (checkpoint && common>=checkpoint && checkpoint<std::ssize(ids))
            return {Source::checkpoint,checkpoint,int(common)};
        return {Source::cold,0,int(common)};
    }
};

} // namespace ae::stq
