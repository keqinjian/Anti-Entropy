#pragma once

#include "backends/distribution.cuh"
#include "execution/qwen.hpp"
#include <algorithm>
#include <array>

namespace ae::qwen {

// RNG belongs to the request. Preparing a whole window never consumes a
// draw. The sampler advances only for rows reached by target verification.
class TargetDraws {
    const Sampling& policy;
    const Sampler& sampler;
    std::array<cuda::Draw,max_verify_rows> tickets;
    bool constrained;
public:
    const bool device, guarded, ranked;

    TargetDraws(const Sampling& p,const Sampler& s,bool grammar,bool gpu_scores)
        :policy(p),sampler(s),constrained(grammar),
         device(gpu_scores && !p.host_selection()),
         guarded(grammar && device && (!p.temperature || p.top_k==1)),
         ranked(gpu_scores && !guarded && (grammar || !device) && p.can_rank()) {}

    std::span<const cuda::Draw> operator()(unsigned count,bool direct=false) {
        if (!count || !device || (constrained && !direct)) return {};
        cuda::Draw d{policy.temperature,policy.top_p,policy.top_k,0};
        if (d.greedy()) std::fill_n(tickets.begin(),count,d);
        else {
            auto state=sampler.preview();
            for (unsigned i=0;i<count;++i) {
                d.uniform=Sampler::uniform(state);
                tickets[i]=d;
            }
        }
        return std::span(tickets).first(count);
    }
};
} // namespace ae::qwen
