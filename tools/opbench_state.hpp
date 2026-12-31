#pragma once
#include "opbench_trial.hpp"
#include "execution/qwen_workspace.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace ae::bench {

// One eager prefill tile from a single live lane. Inputs are projected once
// into private memory. The production lane is never advanced by a trial.
struct StateReplay {
    int layer,start,n,rounds;
    cudaStream_t s;

    void copy(float* dst,const float* src,size_t count) const {
        if (count) check(cudaMemcpyAsync(dst,src,count*sizeof(float),cudaMemcpyDeviceToDevice,s));
    }

    using Bits=std::vector<uint32_t>;
    static uint64_t fingerprint(const Bits& bits) {
        uint64_t key=0;
        for (uint32_t x:bits) key=key*1000003+x;
        return key;
    }

    // Projections, input restoration and serial validation stay outside
    // the operator events. Validate the state visible to the next token too.
    template<class Restore,class Serial,class State>
    void run(const char* op,Restore restore,Serial serial,State state,std::vector<Trial> trials) const {
        const size_t elements=size_t(n)*4096;
        cuda::Buffer output(elements*4);
        auto* dst=output.data<float>();
        measure_trials(trials,dst,rounds,s,restore);

        auto evaluate=[&](const auto& kernel) {
            restore();
            check(cudaMemsetAsync(dst,0xff,elements*4,s));
            kernel(dst);
            auto bits=read(output.data<uint32_t>(),elements,s);
            if (std::any_of(bits.begin(),bits.end(),[](auto u){return !std::isfinite(std::bit_cast<float>(u));}))
                throw std::runtime_error("non-finite state operator output");
            return bits;
        };
        const auto ref=evaluate(serial);
        const auto committed=state();
        const auto ref_key=fingerprint(ref),state_key=fingerprint(committed);
        for (auto& t:trials) {
            if (evaluate(t.run)!=ref || state()!=committed)
                throw std::runtime_error(t.name+" disagrees with serial replay, layer "+std::to_string(layer));
            auto times=t.us;
            std::sort(times.begin(),times.end());
            auto copies=t.restore_us;
            std::sort(copies.begin(),copies.end());
            std::cout<<layer<<','<<n<<','<<op<<','<<t.name<<','<<start<<','<<ref_key<<','<<state_key
                     <<','<<times[rounds/2]<<','<<times[(rounds*95-1)/100]<<','<<copies[rounds/2];
            for (double us:t.us) std::cout<<','<<us;
            for (double us:t.restore_us) std::cout<<','<<us;
            std::cout<<'\n';
        }
    }

    void delta(const qwen::Gdn& a,const float* x,const qwen::Context& ctx) const {
        using namespace cuda;
        const int i=qwen::Context::delta_count(layer)-qwen::Context::delta_count(ctx.segment.begin);
        const auto* live=ctx.gdn+i;
        Buffer cell(sizeof(qwen::Recurrence)),scratch(n*gdn_prefill_floats*4);
        Buffer projected(n*12288*4),scales(n*64*4);
        auto* r=cell.data<qwen::Recurrence>();
        auto* q=projected.data<float>();
        auto* ba=scales.data<float>();
        a.qkvz(x,q,s,n);
        a.ba(x,ba,s,n);
        auto restore=[&]{ check(cudaMemcpyAsync(r,live,sizeof(*r),cudaMemcpyDeviceToDevice,s)); };
        auto state=[&]{ return read(cell.data<uint32_t>(),sizeof(*r)/4,s); };
        auto serial=[&](float* y){
            for (int j=0;j<n;++j)
                gdn(q+j*12288,ba+j*64,a.conv,a.decay,a.bias,a.norm,r->history,r->state,y+j*4096,s);
        };
        auto batch=[&](float* y,float* work){
            gdn_batch(q,ba,a.conv,a.decay,a.bias,a.norm,r->history,r->state,y,n,s,work);
        };
        std::vector<Trial> trials;
        if (n==1) trials.push_back({"single",serial});
        else trials.push_back({"direct",[&](float* y){batch(y,nullptr);}});
        if (n>=8) trials.push_back({"grouped",[&](float* y){batch(y,scratch.data<float>());}});
        run("gdn",restore,serial,state,std::move(trials));
    }

    void sparse(const qwen::Qsa& a,const qwen::Workspace& w,const qwen::Context& ctx) const {
        using namespace cuda;
        const auto* x=w.x;
        const auto live=ctx.attention_lane(a,layer,nullptr);
        const int end=start+n,pitch=ctx.pool_count;
        const auto pages=read(live.index.pages,(end+qsa_page_tokens-1)/qsa_page_tokens,s);
        for (size_t i=0;i<pages.size();++i)
            if (pages[i]!=int(i)) throw std::runtime_error("QSA replay requires a contiguous lane");

        Buffer raw_q(n*8192*4),raw_iq(n*512*4),raw_k(n*512*4),raw_v(n*512*4),raw_ik(n*128*4);
        a.q(x,raw_q.data<float>(),s,n);
        a.k(x,raw_k.data<float>(),s,n);
        a.v(x,raw_v.data<float>(),s,n);
        a.iq(x,raw_iq.data<float>(),s,n);
        a.ik(x,raw_ik.data<float>(),s,n);

        Buffer query(n*8192*4),iq(n*512*4),keys(end*512*4),values(end*512*4);
        Buffer tail(384*4),pools(pitch*128*4),selected(n*qsa_selected*4);
        Buffer scores(std::min(n,qsa_score_rows)*pitch*4),partial(qsa_split_rows*qsa_partial_floats*4);
        QsaIndex idx{iq.data<float>(),raw_ik.data<float>(),a.inq,a.ink,pools.data<float>(),tail.data<float>(),
                     scores.data<float>(),selected.data<int>(),ctx.capacity,live.index.pages,
                     partial.data<float>(),live.index.grid};
        // The prefix stays immutable. Every run overwrites all appended K/V
        // and completed pools before use. Only Q, index Q and tail mutate.
        copy(keys.data<float>(),live.keys,start*512);
        copy(values.data<float>(),live.values,start*512);
        copy(idx.pools,live.index.pools,(start/4)*128);
        auto restore=[&]{
            copy(query.data<float>(),raw_q.data<float>(),n*8192);
            copy(idx.q,raw_iq.data<float>(),n*512);
            copy(idx.tail,live.index.tail,384);
        };
        auto state=[&]{
            Bits bits;
            auto add=[&](const void* ptr,size_t count) {
                auto part=read(static_cast<const uint32_t*>(ptr),count,s);
                bits.insert(bits.end(),part.begin(),part.end());
            };
            add(keys.data<float>()+start*512,n*512);
            add(values.data<float>()+start*512,n*512);
            add(idx.pools+(start/4)*128,(end/4-start/4)*128);
            add(idx.tail,(end%4)*128);
            const int first=std::clamp((qsa_selected+1)*4-start-1,0,n);
            add(idx.selected+first*qsa_selected,(n-first)*qsa_selected);
            return bits;
        };
        auto batch=[&](float* y,int width){
            for (int j=0;j<n;j+=width) {
                auto part=idx;
                part.q+=j*512;
                part.k+=j*128;
                part.selected+=j*qsa_selected;
                qsa_indexed(query.data<float>()+j*8192,raw_k.data<float>()+j*512,raw_v.data<float>()+j*512,
                            a.nq,a.nk,keys.data<float>(),values.data<float>(),y+j*4096,part,start+j,
                            std::min(width,n-j),n==1?w.position:nullptr,s);
            }
        };
        run("qsa",restore,[&](float* y){batch(y,1);},state,
            {{"indexed",[&](float* y){batch(y,n);}}});
    }
};
} // namespace ae::bench
