#include "execution/qwen_cpu_state.hpp"

#include <array>
#include <iostream>
#include <vector>

namespace {
using namespace ae;
using namespace ae::qwen;
void check(bool c,const char* message) { if (!c) throw std::runtime_error(message); }
template<class F> void reject(F&& f) {
    bool caught=false;
    try { f(); } catch (const std::exception&) { caught=true; }
    check(caught,"invalid CPU session plan or operation accepted");
}

void plans() {
    CpuStateLayout dense(2048,256),indexed(2053,256),longest(262144,4096);
    const uint64_t rec=uint64_t(30)*(3*8192+32*128*128)+9*8192;
    const uint64_t kv=uint64_t(10)*2*2053*512;
    const uint64_t index=uint64_t(10)*(2053/4*128+3*128);
    check(dense.recurrent_floats()==rec && dense.index_floats()==0,"dense state geometry");
    check(indexed.recurrent_floats()==rec && indexed.kv_floats()==kv &&
          indexed.index_floats()==index && indexed.bytes()==4*(rec+kv+index),"indexed state byte accounting");
    check(indexed.pool_count()==513 && longest.pool_count()==65536,"complete pool capacity");
    Host host{4,64ull*1024*MiB,48ull*1024*MiB,{},{}};
    Limits limits; limits.cores=3; limits.ram=8ull*1024*MiB;
    CpuWeightMemory weights{2*MiB,3*MiB,4*MiB,5*MiB,256*MiB};
    auto p=cpu_ram_plan(host,limits,indexed,weights);
    struct CandidatePayload { int id; float logit; double cumulative; };
    const uint64_t tokens=3*2053*sizeof(int);
    const uint64_t sampler=uint64_t(248320)*(sizeof(CandidatePayload)+3*sizeof(unsigned))+3*2053*sizeof(unsigned);
    check(p.token_bytes==tokens && p.sampler_bytes==sampler,"token and sampler budget");
    auto expected=indexed.bytes()+p.workspace.bytes()+tokens+sampler+2*MiB+3*MiB+4*MiB+15*MiB+256*MiB;
    check(p.total==expected && p.state_bytes==indexed.bytes() &&
          p.worker_bytes==15*MiB && p.available==limits.ram, "allocation budget differs from byte sum");
    for (auto mode:{cpu::GqaHostMode::shared4,cpu::GqaHostMode::shared8}) {
        for (unsigned cores:{1u,2u,4u,8u}) {
            const auto tile=mode==cpu::GqaHostMode::shared4?4u:8u;
            const auto scores=std::min(cores,16/tile)*tile*(2051+256);
            CpuWorkspaceLayout candidate(indexed,cores,mode);
            check(candidate.gqa_score_floats()==scores && candidate.slots()==2051,
                  "shared GQA scratch accounting");
            check(candidate.bytes()==p.workspace.bytes()+4*(scores-2051),"shared GQA budget delta");
        }
        auto candidate=cpu_ram_plan(host,limits,indexed,weights,false,mode);
        auto exact=limits; exact.ram=candidate.total;
        check(cpu_ram_plan(host,exact,indexed,weights,false,mode).total==exact.ram,
              "exact shared GQA grant rejected");
        --exact.ram;
        reject([&]{cpu_ram_plan(host,exact,indexed,weights,false,mode);});
        check(cpu_ram_plan(host,exact,indexed,weights).total==expected,
              "explicit scalar fallback does not fit old grant");
        CpuStateLayout small(2053,1);
        CpuWorkspaceLayout bound(small,3,mode);
        std::vector<float> f(bound.floats());
        std::vector<std::size_t> slots(bound.slots());
        std::vector<int> ids(bound.ids());
        std::vector<cpu::QsaHostCandidate> candidates(bound.candidates());
        auto b=bound.bind(1,f,slots,ids,candidates);
        check(b.qsa_mode==mode && b.qsa_attention.scores.size()==bound.gqa_score_floats(),
              "shared GQA arena binding");
        reject([&]{bound.bind(1,std::span(f).first(f.size()-1),slots,ids,candidates);});
    }
    auto trial=cpu_ram_plan(host,limits,indexed,weights,true);
    check(trial.total==expected+indexed.bytes() && trial.state_bytes==2*indexed.bytes(),
          "private state copy not budgeted");
    limits.ram=expected;
    check(cpu_ram_plan(host,limits,indexed,weights).total==expected,"exact grant rejected");
    reject([&]{cpu_ram_plan(host,limits,indexed,weights,true);});
    --limits.ram;
    reject([&]{cpu_ram_plan(host,limits,indexed,weights);});
    limits.ram=8ull*1024*MiB;
    host.free_ram=expected-1;
    reject([&]{cpu_ram_plan(host,limits,indexed,weights);});
    host.free_ram=48ull*1024*MiB;
    auto too_many=limits; too_many.cores=5;
    reject([&]{cpu_ram_plan(host,too_many,indexed,weights);});
    auto gpu=limits;gpu.gpus={0};
    reject([&]{cpu_ram_plan(host,gpu,indexed,weights);});
    weights.resident=std::numeric_limits<uint64_t>::max();
    reject([&]{cpu_ram_plan(host,limits,indexed,weights);});
    weights.resident=0; weights.per_worker=std::numeric_limits<uint64_t>::max();
    reject([&]{cpu_ram_plan(host,limits,indexed,weights);});
    reject([&]{CpuStateLayout bad(0,1);});
    reject([&]{CpuStateLayout bad(262145,1);});
    reject([&]{CpuStateLayout bad(262144,4097);});
    reject([&]{CpuStateLayout bad(8,9);});
    std::cout<<"state bytes at context 2048="<<dense.bytes()<<", 2053="<<indexed.bytes()
             <<", 262144="<<longest.bytes()<<"; exact RAM budget="<<expected<<'\n';
}

void workspace() {
    for (std::size_t context:{9u,2053u}) {
        CpuStateLayout state(context,4);
        CpuWorkspaceLayout layout(state);
        std::vector<float> floats(layout.floats(),-2.f);
        std::vector<std::size_t> slots(layout.slots());
        std::vector<int> ids(layout.ids());
        std::vector<cpu::QsaHostCandidate> candidates(layout.candidates());
        check(layout.bytes()==floats.size()*sizeof(float)+slots.size()*sizeof(std::size_t)+
              ids.size()*sizeof(int)+candidates.size()*sizeof(cpu::QsaHostCandidate),"workspace byte accounting");
        for (std::size_t n:{1u,4u}) {
            auto s=layout.bind(n,floats,slots,ids,candidates);
            check(s.residual.size()==n*8192 && s.norm.size()==n*8192 && s.gate.size()==n*8192 &&
                  s.low.size()==n*260 && s.packed.size()==n*256 && s.mix.size()==n*2048 &&
                  s.update.size()==n*2048 && s.router.size()==n*256 && s.shared_score.size()==n,
                  "layer scratch geometry mismatch");
            check(s.attention_projection.size()==n*12288 && s.attention_ba.size()==n*64 &&
                  s.attention_result.size()==n*4096 && s.norm_weights.size()==7*8192 &&
                  s.logits.size()==248320 && s.expert_gate.size()==n*512 &&
                  s.expert_up.size()==n*512 && s.expert_out.size()==n*2048 &&
                  s.expert_input.size()==n*2048 && s.routed.size()==n*8*2048 &&
                  s.route_weights.size()==n*8 && s.route_ids.size()==n*8 && s.expert_order.size()==n,"projection/heads scratch mismatch");
            check(s.qsa_query.size()==8192 && s.qsa_tail.size()==(context>2048?384u:0u) &&
                  s.qsa_selected.size()==(context>2048?512u:0u) &&
                  s.qsa_candidates.size()==s.qsa_selected.size() &&
                  s.qsa_attention.slots.size()==std::min(context,std::size_t(2051)) &&
                  s.qsa_attention.scores.size()==s.qsa_attention.slots.size(),"attention scratch mismatch");
            std::size_t total=0;
            for (auto span:{s.residual,s.norm,s.gate,s.low,s.packed,s.mix,s.update,s.router,s.shared_score,
                           s.expert_gate,s.expert_up,s.expert_out,s.expert_input,s.routed,s.route_weights,
                           s.attention_projection,s.attention_ba,
                           s.attention_result,s.norm_weights,s.logits,s.qsa_query,s.qsa_tail,s.qsa_attention.scores}) {
                check(span.data()==floats.data()+total,"float scratch spans overlap or contain hidden gaps");
                total+=span.size();
            }
            check(total<=floats.size() && (n!=4 || total==floats.size()),"workspace bound differs from planned peak");
            check(s.route_ids.data()==ids.data() && s.expert_order.data()==ids.data()+n*8 &&
                  s.qsa_selected.data()==ids.data()+4*9 &&
                  n*9<=4*9 && s.qsa_selected.size()+4*9==ids.size(),
                  "routing and QSA integer workspace overlaps");
        }
        reject([&]{layout.bind(5,floats,slots,ids,candidates);});
        reject([&]{layout.bind(4,std::span(floats).first(floats.size()-1),slots,ids,candidates);});
        reject([&]{layout.bind(4,floats,std::span(slots).first(1),ids,candidates);});
    }
}

void state_views() {
    CpuStateLayout layout(2053,4);
    std::vector<float> a(layout.floats(),-2.f),b(layout.floats(),-3.f);
    CpuState state(layout,a),trial(layout,b);
    std::size_t cursor=0;
    auto next=[&](std::span<float> s) {
        check(s.data()==a.data()+cursor,"persistent state spans overlap or leave unexpected gap");
        cursor+=s.size();
    };
    next(state.ple());
    for (unsigned l=0;l<40;++l) if (l%4!=3) {
        auto g=state.gdn(l);next(g.history);next(g.matrix);
    }
    check(cursor==layout.recurrent_floats(),"recurrent sum");
    for (unsigned l=3;l<40;l+=4) {
        auto kv=state.kv(l);next(kv.keys);next(kv.values);
    }
    for (unsigned l=3;l<40;l+=4) {
        auto idx=state.index(l);next(idx.pools);next(idx.tail);
    }
    check(cursor==a.size(),"state layout sum");
    reject([&]{state.gdn(3);});
    reject([&]{state.kv(2);});
    reject([&]{state.index(40);});
    reject([&]{state.commit();});
    reject([&]{state.begin(0);});
    reject([&]{state.begin(5);});

    // Synthetic materialization writes every layer, with separate values
    // so layer-aliasing and copying wrong prefixes are independently visible.
    auto fill=[&](CpuState& lane,unsigned rows) {
        const auto start=lane.begin(rows);
        lane.ple()[0]=float(start+rows);
        for (unsigned l=0;l<40;++l) {
            if (l%4!=3) {
                auto g=lane.gdn(l);
                g.matrix[0]+=float(l+rows);g.history[0]=float(start+rows);
            } else {
                auto kv=lane.kv(l);
                for (std::size_t pos=start;pos<start+rows;++pos) {
                    auto v=float(l*100+pos);
                    std::fill_n(kv.keys.begin()+pos*512,512,v);
                    std::fill_n(kv.values.begin()+pos*512,512,-v);
                }
                auto idx=lane.index(l);
                std::vector<float> raw(rows*128,1.f+float(l));
                std::array<float,128> norm;norm.fill(1.f);
                cpu::qsa_index_append(idx,start,raw,norm);
            }
        }
        lane.commit();
    };
    fill(state,3);
    check(state.position()==3,"materialization cursor");
    trial.copy_committed_from(state);
    check(trial.position()==3 && trial.ple()[0]==state.ple()[0],"private copy cursor/PLE");
    for (unsigned l=0;l<40;++l) {
        if (l%4!=3) {
            auto x=state.gdn(l),y=trial.gdn(l);
            check(x.matrix[0]==y.matrix[0] && x.history[0]==y.history[0],"private recurrent copy");
        } else {
            auto x=state.kv(l),y=trial.kv(l);
            check(std::equal(x.keys.begin(),x.keys.begin()+3*512,y.keys.begin()) &&
                  std::equal(x.values.begin(),x.values.begin()+3*512,y.values.begin()) &&
                  y.keys[3*512]==-3.f,"copy must not read future KV");
            check(std::equal(state.index(l).tail.begin(),state.index(l).tail.end(),trial.index(l).tail.begin()) &&
                  trial.index(l).pools[0]==-3.f,"copy must not read incomplete pool");
        }
    }
    fill(trial,2);
    check(state.position()==3 && trial.position()==5 && state.index(3).pools[0]==-2.f,
          "private trial contaminated root");
    const auto committed_tail=state.index(3).tail[0];
    state.copy_committed_from(trial);
    check(state.position()==5 && state.index(3).pools[0]==trial.index(3).pools[0] &&
          state.index(3).pools[128]==-2.f && state.index(3).tail[0]==trial.index(3).tail[0] &&
          state.index(3).tail[128]==0.f,"copy must include only complete pools and live tail");
    check(state.begin(1)==5 && state.pending_rows()==1,"wrong pending position");
    reject([&]{state.begin(1);});
    reject([&]{trial.copy_committed_from(state);});
    state.gdn(0).matrix[0]=99.f; // failure in an early layer
    state.reset(); // never keep the old cursor after an in-place failed tile
    check(state.position()==0 && state.pending_rows()==0 && state.ple()[0]==0 && state.gdn(0).matrix[0]==0 &&
          state.index(3).tail[0]==0 && state.kv(3).keys[0]==300.f,"reset state semantics");
    fill(state,3);
    check(state.position()==3 && state.gdn(0).matrix[0]==3 && state.index(3).tail[0]==committed_tail,
          "cold replay differs after cancellation");
    reject([&]{state.copy_committed_from(state);});
}
} // namespace
int main() {
    try {
        plans();workspace();state_views();
        std::cout<<"CPU Qwen state, workspace and budget checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';return 1;
    }
}
