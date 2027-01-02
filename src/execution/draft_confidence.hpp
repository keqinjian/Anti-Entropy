#pragma once
#include <array>
#include <algorithm>

namespace ae::draft {

// Joint scores along one candidate path, not probabilities of acceptance.
// Seven is the longest adaptive path (NextN). Fixed-depth runs don't read
// scores. Never add a readback just to fill a histogram.
struct PrefixConfidence {
    static constexpr unsigned depths=7;
    float score=1;
    std::array<unsigned char,depths> bands{};
    unsigned size=0;

    struct Decision { bool keep, extend; };
    constexpr Decision append(float upper,float keep_floor,float extend_floor) {
        score*=upper;
        if (size<depths) bands[size++]=decile(score);
        return {score>=keep_floor,score>=extend_floor};
    }
    static constexpr unsigned decile(float value) {
        return value>0 ? unsigned(std::min(value*10,9.f)) : 0;
    }
};

// Outcomes are known only for prefixes actually sent to the target.
// An unverified candidate is censored, not a failed prediction.
struct ConfidenceLedger {
    struct Bin { unsigned issued=0, verified=0, accepted=0; };
    std::array<std::array<Bin,10>,PrefixConfidence::depths> bins{};

    void record(const PrefixConfidence& path,unsigned verified,unsigned accepted) {
        for (unsigned i=0;i<path.size;++i) {
            auto& bin=bins[i][path.bands[i]];
            ++bin.issued;
            bin.verified+=i<verified;
            bin.accepted+=i<accepted;
        }
    }
};

// Charge work by issued width, even when a low score trims its last row.
// A trimmed guess costs a draft forward but contributes no delivered token.
// Keep prediction accuracy separate (ConfidenceLedger, verified rows only).
struct DraftCost {
    struct Outcomes {
        unsigned samples=0, hits=0, vetoes=0;
        void add(bool hit) {
            if (samples==32) { samples/=2; hits/=2; }
            ++samples;
            hits+=hit;
        }
    };
    struct Bucket {
        unsigned batches=0, verified=0, accepted=0, skipped=0;
        double elapsed_ms=0, recent_ms=0;
        // Condition a continuation on the preceding prefix, known *before*
        // issuing it. Non-progressive drafts expose no scores.
        std::array<Outcomes,3> continuation{};
    };
    std::array<Bucket,PrefixConfidence::depths> widths{};

    // Price a delivered token across both depths. One-guess turns mostly
    // follow low confidence and overstate what another token usually costs.
    struct Yield {
        double unit=0, loss=0;
        unsigned tokens=0, probes=0;

        void observe(bool copy,unsigned rows,unsigned kept,double ms) {
            if (!copy) {
                const auto prior=std::min(tokens,32u);
                unit=(unit*prior+ms)/(prior+kept);
                tokens+=kept;
            } else if (probes) {
                // A fully accepted short probe can resume wide copies early.
                if (kept==rows) probes=0;
                else --probes;
            } else if (tokens>=16 && unit>0) {
                // Charge rejected rows too. Limit credit from an earlier
                // verbatim passage and periodically retry the original width.
                loss=std::max(-1.,loss+ms/unit-kept);
                if (loss>=2) {
                    probes=4;
                    loss=0;
                }
            }
        }
    } yield;

    // Compare widths at similar prefix confidence. Charge a trimmed
    // proposal to the width actually issued, including its draft cost.
    struct Arm {
        unsigned n=0;
        double ms=0,tokens=0;
        void add(double elapsed,unsigned kept) {
            const auto count=std::min(++n,16u);
            ms+=(elapsed-ms)/count;
            tokens+=(kept-tokens)/count;
        }
    };
    struct Trial {
        Arm pair, triple;
        unsigned decisions=0;
        bool extend() {
            if (pair.n<4) return false;
            if (triple.n<4) return true;
            const bool faster=triple.ms*pair.tokens<pair.ms*triple.tokens;
            return faster!=(++decisions%16==0);
        }
    };
    std::array<Trial,2> trials{};
    unsigned comparing=0;

    bool third(float joint) {
        if (joint<.80f) return false;
        comparing=joint>=.95f ? 2 : 1;
        const bool use=trials[comparing-1].extend();
        widths[2].skipped+=!use;
        return use;
    }

    static unsigned band(const PrefixConfidence& path,unsigned index) {
        return index<path.size ? unsigned(path.bands[index]>=9) : 2;
    }

    // Extend an existing one-or-more guess path only if the extra token
    // is worth its measured cost. Start with the model's own gate, keep
    // exploring one in eight vetoes and never modify target verification.
    bool extend(unsigned depth,const PrefixConfidence& path) {
        auto& prev=widths[depth-1];
        auto& next=widths[depth];
        auto& hit=next.continuation[band(path,depth-1)];
        if (prev.batches<4 || hit.samples<6 || next.batches<4) return true;
        const double marginal=next.recent_ms-prev.recent_ms;
        const double unit=yield.unit ? yield.unit : prev.recent_ms*prev.batches/(prev.batches+prev.accepted);
        // One hit and one miss as a neutral prior once we have a delivered-token price.
        const double gain=unit*(hit.hits+(yield.unit ? 1 : 2))/(hit.samples+2);
        if (gain>=marginal || ++hit.vetoes%8==0) return true;
        ++next.skipped;
        return false;
    }

    void record(unsigned issued,unsigned verified,unsigned accepted,double ms,const PrefixConfidence& path) {
        if (comparing) {
            auto& t=trials[comparing-1];
            (issued==3 ? t.triple : t.pair).add(ms,accepted+1);
            comparing=0;
        }
        auto& b=widths[issued-1];
        ++b.batches;
        b.verified+=verified;
        b.accepted+=accepted;
        b.elapsed_ms+=ms;
        // Keep the ledger exact. Limit the influence of a descheduled host
        // thread on the controller without introducing another GPU fence.
        if (b.batches<=4) b.recent_ms=b.elapsed_ms/b.batches;
        else b.recent_ms+=(std::clamp(ms,.5*b.recent_ms,1.5*b.recent_ms)-b.recent_ms)/8;
        for (unsigned i=1;i<issued;++i)
            widths[i].continuation[band(path,i-1)].add(i<accepted);
    }
};
}
