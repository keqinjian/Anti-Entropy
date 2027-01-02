#pragma once
#include <span>

namespace ae::draft {

// Row zero consumes the known anchor. Each emitted target ID authorizes
// the next input row only on a match. A correction, bonus or EOS ends
// the window without consuming that last output as another model input.
struct VerifiedPrefix {
    int kept;     // Input rows to publish in KV, recurrence and draft taps.
    int matches;  // Includes a matched EOS, which is never consumed here.
};

[[nodiscard]] constexpr VerifiedPrefix verify_prefix(std::span<const int> trial,
                                                     auto&& emit,auto&& is_stop) {
    const int rows=int(trial.size());
    for (int i=0;i<rows;++i) {
        const int id=emit(i);
        if (i+1==rows || id!=trial[i+1]) return {i+1,i};
        if (is_stop(id)) return {i+1,i+1};
    }
    return {};
}

} // namespace ae::draft
