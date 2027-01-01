#pragma once
#include "codec/verify_input.cuh"
#include "execution/qwen_workspace.hpp"
#include "opbench_trial.hpp"
#include "opbench_bunny.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>

namespace ae::bench {

inline constexpr const char* verify_header =
    "layer,rows,op,implementation,selected,median_us,p95_us,words,bit_mismatches,max_abs";

// Replay the same live input into private outputs. Keep the skinny matrices
// in every timing, including both BF16 index projections for QSA.
inline void measure_verify(int layer,int n,const qwen::Layer& l,const qwen::Workspace& w,
                           cudaStream_t s,int rounds,int sm,const BunnySweep* sweep=nullptr) {
    namespace vi = cuda::verify_input;
    using cuda::Encoding;
    const bool qsa=layer%4==3;
    const auto& a=l.attention;
    const auto& q=qsa ? a.q : l.recurrent.qkvz;
    const auto& k=qsa ? a.k : l.recurrent.ba;
    if (qsa && (!a.iq.data || !a.ik.data))
        throw std::runtime_error("QSA verification requires an indexed context");
    const bool supported=q.format==Encoding::Q8x4 && k.format==Encoding::Q8_0 &&
        (!qsa || (a.v.format==Encoding::Q8_0 && a.iq.format==Encoding::BF16 && a.ik.format==Encoding::BF16));
    const auto active=vi::plan(sm);
    auto test=vi::trial_plan(sm);
    auto path=[&](const vi::Plan& p) {
        if (!supported || !p.allows(qsa,n,n>4)) return 0;
        return (qsa ? p.wide_qsa : p.wide_gdn) & (1u<<n) ? 2 : 1;
    };
    const int last=path(test);
    if (sweep && !last) return;
    const size_t words=size_t(n)*(q.rows+k.rows+(qsa ? a.v.rows+a.iq.rows+a.ik.rows : 0));
    constexpr int guard=32;
    cuda::Buffer out((words+guard)*sizeof(float));
    float* y=out.data<float>();
    vi::Weights weights{q.data,k.data};
    vi::Outputs dst{y,y+n*q.rows};
    if (qsa) {
        weights={q.data,k.data,a.v.data,a.iq.data,a.ik.data};
        dst.v=dst.k+n*k.rows;
        dst.iq=dst.v+n*a.v.rows;
        dst.ik=dst.iq+n*a.iq.rows;
    }
    std::array<cuda::Graph,3> graphs;
    std::vector<Trial> trials;
    constexpr const char* names[]={"split","joined","wide"};
    for (int i=0;i<=last;++i) {
        graphs[i].record(s,[&] {
            if (i) {
                auto choice=test;
                if (i==1) choice.wide_qsa=choice.wide_gdn=0;
                if (!vi::project(weights,w.x,dst,n,s,choice))
                    throw std::runtime_error("unsupported joined verification layout");
            } else {
                q(w.x,dst.q,s,n);
                k(w.x,dst.k,s,n);
                if (qsa) {
                    a.v(w.x,dst.v,s,n);
                    a.iq(w.x,dst.iq,s,n);
                    a.ik(w.x,dst.ik,s,n);
                }
            }
        });
        trials.push_back({sweep ? std::to_string(i) : names[i],[&,i](float*) { graphs[i].launch(s); }});
    }
    if (sweep) {
        sweep->measure("verify",n,q.rows,q.cols,1,trials,y,words);
        return;
    }
    measure_trials(trials,y,rounds,s);
    std::vector<float> ref;
    for (int i=0;i<=last;++i) {
        check(cudaMemsetAsync(y,0xff,(words+guard)*sizeof(float),s));
        graphs[i].launch(s);
        auto values=read(y,words+guard,s);
        if (ref.empty()) ref=values;
        size_t mismatches=0;
        float peak=0;
        for (size_t j=0;j<words;++j) {
            if (!std::isfinite(values[j])) throw std::runtime_error("non-finite verify output");
            mismatches+=std::bit_cast<unsigned>(values[j])!=std::bit_cast<unsigned>(ref[j]);
            peak=std::max(peak,std::abs(ref[j]-values[j]));
        }
        for (size_t j=words;j<words+guard;++j)
            if (std::bit_cast<unsigned>(values[j])!=0xffffffffu)
                throw std::runtime_error("verify output overrun");
        auto& us=trials[i].us;
        std::sort(us.begin(),us.end());
        std::cout<<layer<<','<<n<<','<<(qsa?"qsa":"gdn")<<','<<names[i]<<','<<(i==path(active))
                 <<','<<us[rounds/2]<<','<<us[(rounds*95-1)/100]<<','<<words<<','<<mismatches<<','<<peak<<'\n';
    }
}
} // namespace ae::bench
