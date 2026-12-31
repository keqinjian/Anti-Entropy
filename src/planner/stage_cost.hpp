#pragma once

#include "planner/stage_profile.hpp"
#include <algorithm>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace ae::planner {
// The first tile, sequential decode and boundary traffic add along the
// path. Later full tiles advance at the speed of the slowest stage.
struct StageCost {
    double serial_us=0, wave_us=0;
};

// At equal capacity a token traverses the whole chain, whereas a run of
// tiles pays fill/drain once. Never add a byte count to a time estimate.
struct Waves {
    double repeats;
    bool steady_only=false;

    static constexpr Waves for_goal(Goal goal,bool pipeline) {
        if (!pipeline || goal==Goal::decode || goal==Goal::ttft) return {0};
        // Three tiles for the balanced prior. Prefill and throughput
        // target a long run, where only the slowest stage limits progress.
        return goal==Goal::balanced ? Waves{2} : Waves{1,true};
    }

    constexpr StageCost stage(double first,double steady) const {
        return {steady_only ? 0. : first,steady};
    }
    constexpr double weight() const { return repeats; }
};

// Time per layer, in one common unit for each phase. Prefill runs
// concurrently, decode traverses the two devices serially.
struct PhaseTimes { double fill, decode; };
struct Cuts { unsigned cold=0, hot=0; };

constexpr Cuts replica_cuts(unsigned layers,PhaseTimes a,PhaseTimes b,auto fits) {
    Cuts cuts;
    if (a.decode>=b.decode) return cuts;
    double best=std::numeric_limits<double>::infinity();
    for (unsigned cut=1;cut<layers;++cut) {
        if (!fits(cut)) continue;
        const double peak=std::max(cut*a.fill,(layers-cut)*b.fill);
        if (peak<best) { best=peak; cuts.cold=cut; }
        cuts.hot=cut;
    }
    return cuts.cold<cuts.hot ? cuts : Cuts{};
}

struct Partition {
    std::vector<unsigned> ends;
    double us=std::numeric_limits<double>::infinity();
};

// cost(device index, begin, end) returns nullopt for an infeasible stage.
// Keep the Pareto frontier at each cut. A later slow device can erase an
// earlier pipeline advantage without changing the serial part of the cost.
template<class Evaluate>
Partition partition(unsigned layers,unsigned devices,double repeats,Evaluate cost) {
    struct Path {
        StageCost cost;
        std::vector<unsigned> ends;
    };
    using Frontier=std::vector<Path>;
    if (!devices || layers<devices) return {};
    std::vector<Frontier> current(layers+1);
    current[0].emplace_back();
    for (unsigned i=0;i<devices;++i) {
        std::vector<Frontier> next(layers+1);
        for (unsigned a=i;a<layers;++a) {
            if (current[a].empty()) continue;
            const unsigned last=layers-(devices-i-1);
            for (unsigned b=i+1==devices ? layers : a+1;b<=last;++b) {
                const std::optional<StageCost> stage=cost(i,a,b);
                if (!stage) continue;
                auto& out=next[b];
                for (const auto& prefix:current[a]) {
                    const double serial=prefix.cost.serial_us+stage->serial_us;
                    const double wave=std::max(prefix.cost.wave_us,stage->wave_us);
                    if (std::ranges::any_of(out,[&](const Path& p) {
                        return p.cost.serial_us<=serial && p.cost.wave_us<=wave;
                    })) continue;
                    std::erase_if(out,[&](const Path& p) {
                        return serial<=p.cost.serial_us && wave<=p.cost.wave_us;
                    });
                    out.push_back({{serial,wave},prefix.ends});
                    out.back().ends.push_back(b);
                }
            }
        }
        current.swap(next);
    }
    Partition result;
    for (auto& p:current.back()) {
        const auto us=p.cost.serial_us+repeats*p.cost.wave_us;
        if (us<result.us) result={std::move(p.ends),us};
    }
    return result;
}
} // namespace ae::planner
