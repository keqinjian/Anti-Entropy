// Causal diagnostic only. No throughput is measured on a corrected run.
// Compare free-running drift with a replay that substitutes only missing
// experts. Shared IDs keep their candidate ranks and weights.
#include <anti_entropy/engine.hpp>
#include "execution/operator_probe.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>

namespace {
using namespace ae;
using cuda::Routes;
using cuda::check;
using Scores=std::array<float,256>;

struct Snapshot {
    std::vector<Routes> top;
    std::vector<Scores> scores;

    Snapshot(int n,const qwen::Workspace& w,cudaStream_t s):top(n),scores(n) {
        check(cudaMemcpyAsync(top.data(),w.top,n*sizeof(Routes),cudaMemcpyDeviceToHost,s));
        check(cudaMemcpyAsync(scores.data(),w.scores,n*sizeof(Scores),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
    }
};

bool contains(const Routes& top,int id) {
    const auto ids=std::span(top.ids);
    return std::ranges::find(ids,id)!=ids.end();
}

struct Boundary {
    Routes top;
    Scores scores;

    void print() const {
        // select8 breaks ties in ascending ID order. Keep the same rule for #9.
        int ninth=-1;
        for (int id=0;id<256;++id)
            if (!contains(top,id) && (ninth<0 || scores[id]>scores[ninth])) ninth=id;
        const int eighth=top.ids[7];
        std::cout<<"{\"ids\":[";
        for (int i=0;i<8;++i) std::cout<<(i?",":"")<<top.ids[i];
        std::cout<<"],\"eighth_id\":"<<eighth<<",\"ninth_id\":"<<ninth
                 <<",\"eighth_score\":"<<scores[eighth]<<",\"ninth_score\":"<<scores[ninth]
                 <<",\"gap\":"<<double(scores[eighth])-scores[ninth]<<'}';
    }
};

struct Divergence {
    int layer,token;
    double max_abs;
    Boundary strict,candidate;
};

const char* math_name(cuda::RoutedMath math) {
    using enum cuda::RoutedMath;
    switch (math) {
        case fp32: return "fp32";
        case f16: return "f16";
        case i8: return "i8";
        case i8x2: return "i8x2";
        case i8x3: return "i8x3";
        case i8x4: return "i8x4";
    }
    throw std::logic_error("unknown expert path");
}

struct LayerStats {
    int rows=0,replaced=0,first=-1,reordered=0;
    double max_abs=0,rel_l2=0;
    cuda::RoutedMath math;
};

struct Drift : qwen::detail::OperatorProbe {
    enum Pass { capture, native, replay } pass=capture;
    int from_layer=0;
    std::vector<Snapshot> reference;
    std::vector<LayerStats> layers;
    std::optional<Divergence> first;

    void router(int layer,int n,const qwen::Workspace& w,cuda::ExpertPath& path,cudaStream_t s) override {
        if (layer!=int(layers.size())) throw std::logic_error("requires one contiguous prefill");
        if (layer<from_layer) path={};
        auto& count=layers.emplace_back();
        count.math=path.math;
        if (pass==capture) {
            reference.emplace_back(n,w,s);
            return;
        }
        const auto& expected=reference.at(layer);
        Snapshot live(n,w,s);
        double error=0,norm=0;
        for (int i=0;i<n;++i) {
            double row_max=0;
            for (int id=0;id<256;++id) {
                const double score=expected.scores[i][id],delta=score-live.scores[i][id];
                row_max=std::max(row_max,std::abs(delta));
                error+=delta*delta;
                norm+=score*score;
            }
            count.max_abs=std::max(count.max_abs,row_max);
            const auto& gold=expected.top[i];
            auto& selected=live.top[i];
            if (std::ranges::equal(gold.ids,selected.ids)) continue;
            int missing[8],missed=0;
            for (int id:gold.ids) if (!contains(selected,id)) missing[missed++]=id;
            if (!missed) {
                ++count.reordered;
                continue;
            }
            ++count.rows;
            count.replaced+=missed;
            if (count.first==-1) count.first=i;
            if (!first) first=Divergence{layer,i,row_max,{gold,expected.scores[i]},{selected,live.scores[i]}};
            if (pass==replay) {
                // Fill only the vacated slots, in rank order on each side.
                int next=0;
                for (int& id:selected.ids) if (!contains(gold,id)) id=missing[next++];
            }
        }
        if (!std::isfinite(error+norm)) throw std::runtime_error("invalid router scores");
        count.rel_l2=std::sqrt(error/std::max(norm,1.e-60));
        if (pass==replay && count.rows) {
            check(cudaMemcpyAsync(w.top,live.top.data(),n*sizeof(Routes),cudaMemcpyHostToDevice,s));
            check(cudaStreamSynchronize(s));
        }
    }

    void print(std::span<const int> tokens) const {
        std::cout<<",\""<<(pass==native?"native":"forced_sets")<<"\":{\"layers\":[";
        int total=0,picks=0,reordered=0;
        double maximum=0;
        for (const auto& c:layers) {
            if (&c!=layers.data()) std::cout<<',';
            std::cout<<"{\"rows\":"<<c.rows<<",\"picks\":"<<c.replaced<<",\"first\":"<<c.first
                     <<",\"reordered_rows\":"<<c.reordered<<",\"score_max_abs\":"<<c.max_abs
                     <<",\"score_rel_l2\":"<<c.rel_l2<<",\"expert_math\":\""<<math_name(c.math)<<"\"}";
            total+=c.rows;
            picks+=c.replaced;
            reordered+=c.reordered;
            maximum=std::max(maximum,c.max_abs);
        }
        std::cout<<"],\"affected_rows\":"<<total<<",\"replaced_picks\":"<<picks
                 <<",\"reordered_rows\":"<<reordered<<",\"score_max_abs\":"<<maximum
                 <<",\"first_divergence\":";
        if (!first) {
            std::cout<<"null";
            return;
        }
        std::cout<<"{\"layer\":"<<first->layer<<",\"token_index\":"<<first->token
                 <<",\"token_id\":"<<tokens[first->token]<<",\"score_max_abs\":"<<first->max_abs
                 <<",\"strict\":";
        first->strict.print();
        std::cout<<",\"candidate\":";
        first->candidate.print();
        std::cout<<'}';
    }
};

void compare(std::span<const float> a,std::span<const float> b) {
    auto top=[](auto v){ return std::max_element(v.begin(),v.end())-v.begin(); };
    const auto ia=top(a),ib=top(b);
    double p=0,q=0,tv=0,err=0,base=0;
    for (size_t i=0;i<a.size();++i) {
        p+=std::exp(double(a[i])-a[ia]);
        q+=std::exp(double(b[i])-b[ib]);
        const double delta=double(a[i])-b[i];
        err+=delta*delta;
        base+=double(a[i])*a[i];
    }
    for (size_t i=0;i<a.size();++i)
        tv+=std::abs(std::exp(double(a[i])-a[ia])/p-std::exp(double(b[i])-b[ib])/q);
    if (!std::isfinite(tv+err)) throw std::runtime_error("invalid scores");
    std::cout<<",\"top_match\":"<<(ia==ib?"true":"false")<<",\"tv\":"<<tv/2
             <<",\"logit_rel_l2\":"<<std::sqrt(err/base);
}
}

int main(int argc,char** argv) try {
    if (argc!=5 && (argc!=7 || std::string_view(argv[5])!="--from-layer"))
        throw std::invalid_argument("ae_route_audit WEIGHTS PROMPT ROWS compensated|compensated4|mixed3-tail|staged|cascade|progressive|guarded|fast [--from-layer N]");
    const auto n=std::stoul(argv[3]);
    const auto mode=parse_matmul(argv[4]);
    if (n<32 || n>4096 || mode==MatmulMode::strict)
        throw std::invalid_argument("expected 32..4096 rows and a non-strict mode");
    const int from_layer=argc==7?std::stoi(argv[6]):0;
    // A prefix override would leave the dense projections in the selected mode.
    if (argc==7 && (qwen::prefill_math(mode).dense!=MatmulMode::strict || from_layer<0 || from_layer>qwen::blocks))
        throw std::invalid_argument("--from-layer requires compensated or compensated4 and a start in 0..40");
    auto model=read_model(std::array{std::filesystem::path(argv[1])});
    std::ifstream f(argv[2],std::ios::binary);
    std::string prompt{std::istreambuf_iterator<char>(f),{}};
    Request r;
    r.ids=qwen::Tokenizer(model.parts.front()).chat(prompt,false);
    if (r.ids.size()<n) throw std::runtime_error("not enough input tokens");
    r.ids.resize(n);
    r.max_tokens=1;
    r.dispatch=qwen::Dispatch::eager;
    r.context=16384;
    r.window=4096;
    r.sgemm=true;
    r.projection_cache=UINT64_MAX;
    Limits lim;
    lim.cores=4;
    lim.ram=24576*MiB;
    lim.gpus={0};
    lim.caps={UINT64_MAX};
    limit_cores(lim.cores);
    const auto host=probe(lim.gpus);
    std::vector<float> ref;
    Drift probe;
    probe.from_layer=from_layer;
    std::cout<<std::setprecision(9)<<"{\"rows\":"<<n<<",\"mode\":\""<<matmul_name(mode)<<"\",\"from_layer\":"<<from_layer;
    for (auto pass:{Drift::capture,Drift::native,Drift::replay}) {
        probe.pass=pass;
        probe.layers.clear();
        probe.first.reset();
        r.matmul=pass==Drift::capture?MatmulMode::strict:mode;
        Callbacks cb;
        cb.on_plan=[](const auto& p) {
            if (p.resident!=40) throw std::runtime_error("requires a resident Qwen4");
        };
        Engine engine(model,host,lim,r,cb);
        cb.on_sample=[&](std::span<const float> logits,int) {
            if (probe.layers.size()!=qwen::blocks || logits.empty())
                throw std::runtime_error("missing Qwen4 routing data or logits");
            if (pass==Drift::capture) return ref.assign(logits.begin(),logits.end());
            probe.print(r.ids);
            compare(ref,logits);
            std::cout<<'}';
        };
        Drift::active=&probe;
        engine.run(r,cb);
        Drift::active=nullptr;
    }
    std::cout<<"}\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
