#pragma once

#include "execution/qwen.hpp"
#include "execution/verified_prefix.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>

namespace ae::qwen::detail {

// Wide lookup opts into source edits. Common short lookup keeps its
// existing verification graphs and proposal policy.
inline bool extend_pair(const Request& req) {
    return req.parallel==1 && req.lookup>=15 && req.mtp==2;
}

inline int checked_id(int id) {
    if (id<0) throw std::domain_error(id==-1?"no unmasked tokens":"invalid logit");
    return id;
}

// A request owns its proposal suffix, sampler tickets and accepted IDs.
// Only the execution turn is shared. The request thread advances the RNG
// once per returned ID, including a correction or the extra target token.
struct Trial {
    std::span<int> sequence;
    std::array<int,9> result;
    int kept=0;
    bool copied=false;
    int forecast=-1;
    bool prepared=false;
    float confidence=.5f;

    void commit(std::span<const int> target, std::span<const int> input, int rows,
                Completion& stats, const auto& tokenizer) {
        const int rows_in_path=int(target.size()), guesses=rows_in_path-1;
        stats.note_verification(rows_in_path);
        ++stats.joint_batches;
        stats.proposed+=guesses;
        stats.joint_proposed+=guesses;
        if (copied) {
            ++stats.lookup_batches;
            stats.lookup_proposed+=guesses;
        }
        const auto prefix=draft::verify_prefix(input.first(rows_in_path),
            [&](int i) { return result[i]=checked_id(target[i]); },
            [&](int id) { return tokenizer.is_stop(id); });
        kept=prefix.kept;
        stats.accepted+=prefix.matches;
        stats.joint_accepted+=prefix.matches;
        if (copied) stats.lookup_accepted+=prefix.matches;
        stats.coalesced_tokens+=kept;
        stats.coalesced_rows+=rows*kept;
        if (kept<rows_in_path) stats.repaired+=kept;
    }
};

// Learn the break-even point separately for each active width. Compare
// verified tokens per millisecond including draft preparation and repairs.
// Drop one graph-capture or scheduling outlier from each measurement window.
class JointRate {
    struct Window {
        double elapsed=0, peak=0;
        unsigned tokens=0, peak_tokens=0, samples=0;

        void add(double ms,unsigned committed) {
            elapsed+=ms;
            tokens+=committed;
            if (ms>peak) { peak=ms; peak_tokens=committed; }
            ++samples;
        }
        double rate() const { return (tokens-peak_tokens)/(elapsed-peak); }
    } reference_, probe_;
    unsigned rest_=0,windows_=0;

    // Short and long histories can have different break-even points.
    // Renew the reference every four probes. If verification lost time,
    // amortize that loss over ordinary steps at 2% of their measured cost.
    void refresh() {
        const double cost=probe_.elapsed-probe_.peak;
        const double lost=cost-(probe_.tokens-probe_.peak_tokens)/reference_.rate();
        if (lost>0) {
            const double step=(reference_.elapsed-reference_.peak)/(reference_.samples-1);
            rest_=unsigned(std::min(160.,std::ceil(lost/(.02*step))));
        }
        if (rest_ || ++windows_==4) {
            reference_={};
            windows_=0;
        }
    }
public:
    bool enabled() const { return !rest_ && reference_.samples>=8; }

    void observe(double ms,unsigned committed,bool periodic=false) {
        if (!enabled()) {
            if (rest_) { --rest_; return; }
            reference_.add(ms,committed);
            return;
        }
        probe_.add(ms,committed);
        if (probe_.samples<16) return;
        if (periodic) refresh();
        else if (probe_.rate()<reference_.rate()*1.02) {
            rest_=40;
            reference_={};
        }
        probe_={};
    }
};
}
