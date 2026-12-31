#pragma once
#include "execution/qwen_plan.hpp"
#include <array>
#include <cmath>
#include <string_view>

namespace ae::bunny {

// Only nominate an experiment here. Work per SM cannot approve a split.
constexpr double margin=.03;
struct Candidate {
    unsigned split;
    int head,cut;
    unsigned slots;
    uint64_t pinned;
    double work,coverage;
};

inline std::vector<Candidate> shortlist(const Model& model,const Host& host,const Limits& l,
                                        qwen::Request r,unsigned input) {
    using namespace qwen;
    if (host.devices.size()!=2 || host.devices[0].sm!=host.devices[1].sm) return {};
    std::vector<Candidate> plans;
    auto inspect=[&](const ExecutionPlan& plan) {
        const auto& p=plan.summary;
        if (!plan.sweep || !p.mapped_weights || p.disk_weights || p.host_weights ||
            p.pinned_peak>l.pinned ||
            p.pinned_peak+p.ple_mapping_bytes+host_reserve>std::min(host.free_ram,l.ram)) return;
        double work=0;
        unsigned slots=p.slots;
        for (const auto& s:plan.stages) {
            const auto& m=s.memory;
            const auto seg=m.segment;
            const auto& gpu=host.devices.front().ordinal==s.device ? host.devices.front() : host.devices.back();
            const double attention=.25*(seg.end/4-seg.begin/4);
            const double tail=seg.end!=blocks ? 0 : seg.drafts(r) && r.sgemm && r.window>=512 ? 2 : .5;
            work+=(seg.end-seg.begin+attention+tail)/gpu.sms;
            if (!m.slots) continue;
            const SweepSpace space{(r.context+63)/64*64,m.slots,SweepSpace::plane_count(seg)};
            if (!m.overlap || space.limit(0,input,r.window)<input) return;
            slots+=SweepSpace::loans(space.capacity,input+r.max_tokens,m.work_slots,space.planes);
        }
        const auto& head=p.stages.front();
        plans.push_back({r.split,head.device,head.end,p.slots,p.pinned_peak,work,
                         double(slots)/(blocks-p.resident)});
    };
    inspect(resolve(model,host,l,r));
    if (plans.empty()) return {};
    const auto base=plans.front();
    for (r.split=2;r.split<blocks;++r.split) {
        if (base.head==l.gpus.front() && base.cut==int(r.split)) continue;
        try { inspect(resolve(model,host,l,r)); }
        catch (const std::runtime_error&) {} // The explicit cut did not fit.
    }
    const double fastest=std::ranges::min(plans,{},&Candidate::work).work;
    std::vector<Candidate> result{base};
    for (const auto& p:plans) {
        if (!p.split || p.work*(1-margin)>fastest || p.work>=base.work*(1-margin)) continue;
        if (result.size()==1) result.push_back(p);
        else if (p.coverage>result.back().coverage) result.back()=p;
    }
    return result;
}

struct Sample {
    unsigned input,steps,warm;
    double first_ms,decode_ms,warm_ms;
    double decode(unsigned n) const {
        const auto cold=std::min(warm,n);
        return warm_ms*cold/warm+(decode_ms-warm_ms)*(n-cold)/(steps-warm);
    }
};
using Pair=std::array<Sample,2>;

inline double first(const Pair& p,unsigned rows) {
    const double t=double(rows-p[0].input)/(p[1].input-p[0].input);
    return std::lerp(p[0].first_ms,p[1].first_ms,t);
}

struct Decision {
    std::string_view reason;
    double saving_ms=0,break_even=0;
    bool proposed=false;
};

// A margin failure cannot be fixed by reusing the plan more often.
inline Decision combine(Decision a,Decision b) {
    if (a.reason.empty()) return b;
    if (bool(a.break_even)!=bool(b.break_even)) return a.break_even ? b : a;
    return a.saving_ms<b.saving_ms ? a : b;
}

// Interpolate between independent prompts. Output length is unknown.
// Take the lower paired saving over both decode traces and every kink
// from the first token through the caller's generation limit.
inline Decision price(const Pair& a,const Pair& b,unsigned input,unsigned output,
                      double preparation_ms,unsigned uses) {
    if (input<a[0].input || input>a[1].input || a[0].input>=a[1].input)
        return {"input outside calibration"};
    const double base=first(a,input),trial=first(b,input);
    double saving=base-trial;
    bool clear=true;
    for (unsigned i:{0,1}) {
        const auto& x=a[i];
        const auto& y=b[i];
        if (!x.warm || !y.warm || x.warm>=x.steps || y.warm>=y.steps)
            return {"missing steady decode"};
        for (unsigned n:{0u,x.warm,y.warm,output-1}) {
            if (n>=output) continue;
            const double old=base+x.decode(n), now=trial+y.decode(n);
            clear&=now<old*(1-margin);
            saving=std::min(saving,old-now);
        }
    }
    if (!clear) return {"insufficient margin",saving};
    const double count=std::ceil(preparation_ms/saving);
    return {uses>=count ? "trial candidate" : "insufficient reuse",saving,count,uses>=count};
}

} // namespace ae::bunny
