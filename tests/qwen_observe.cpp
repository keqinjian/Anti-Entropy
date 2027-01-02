#include "execution/qwen_observe.hpp"
#include "backends/cpu_qwen_qsa.hpp"
#include "core/workers.hpp"
#include <chrono>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

namespace obs=ae::qwen::observe;
using namespace ae::cpu;
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
int main() try {
    std::ostringstream text;
    const std::array<std::size_t,1> positions{1};
    obs::Trace trace(text,"cpu",positions,false,"iq3_xxs",123,2);
    const std::array<int,3> history{2,3,4};
    trace.begin_run(history);
    trace.tile(history,0,3);
    const std::array<float,6> values{0,0,1,2,0,0};
    trace.vectors(0,"attn_mix",values,2);
    auto fails=[&](auto fn) {
        try { fn(); } catch (const std::exception&) { return true; }
        return false;
    };
    require(fails([&]{trace.require_complete();}),"partial trace accepted");
    require(fails([&]{trace.vector(1,0,"attn_mix",std::span(values).first(2));}),"duplicate boundary accepted");
    require(fails([&]{trace.begin_run(std::span(history).first(1));}),"position outside actual prompt accepted");
    trace.finish("length");
    const auto json=text.str();
    require(json.find("\"position\":1,\"token\":3")!=std::string::npos &&
            json.find("\"samples\":[[0,1],[1,2]]")!=std::string::npos &&
            json.find("\"position\":0")==std::string::npos,"selected row fingerprint/samples wrong");
    // Complete final input row must include all layer boundaries and head.
    std::ostringstream full;
    const std::array<std::size_t,1> last{2};
    obs::Trace complete(full,"cpu",last,false,"iq3_xxs",123,2);
    complete.begin_run(history); complete.tile(history,0,3);
    for (int layer=0;layer<int(obs::layer_count);++layer) {
        for (auto name:{"attn_input","attn_mix","attention","ffn_input","ffn_mix","router_logits","layer_output"})
            complete.vector(2,layer,name,std::span(values).first(2));
        complete.selection(2,layer,"experts",{});
        if (layer%4==3) complete.selection(2,layer,"qsa_groups",{});
    }
    require(fails([&]{complete.require_complete();}),"missing final head accepted");
    complete.vector(2,int(obs::layer_count),"logits",std::span(values).first(2));
    complete.require_complete();
    std::ostringstream timing;
    obs::Trace ledger(timing,"cpu",{},true,"q6_k_xl",123,2);
    ledger.begin_run(std::span(history).first(3)); ledger.tile(history,0,3);
    {
        obs::CpuTraceScope trace_scope(&ledger);
        obs::LayerScope layer(0);
        ae::Workers crew(2);
        obs::measure(&obs::Timing::routed_experts,[&]{obs::measure(&obs::Timing::matrix,[&]{crew.run([](unsigned i){
            if(i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        });});});
        obs::measure(&obs::Timing::shared_expert,[&]{std::this_thread::sleep_for(std::chrono::milliseconds(1));});
        require(obs::current_timing->routed_experts>=obs::current_timing->matrix &&
                obs::current_timing->shared_expert>0,"expert inclusive time missing");
        require(obs::current_timing->worker_join>0 && obs::current_timing->matrix>=obs::current_timing->worker_join,
                "worker join not counted within inclusive matrix time");
    }
    require(obs::current_timing==nullptr && ae::worker_timing::join==nullptr,"timing scope leaked");
    ledger.finish("length");
    require(timing.str().find("\"worker_join_ms\":")!=std::string::npos &&
            timing.str().find("\"routed_experts_inclusive_ms\":")!=std::string::npos &&
            timing.str().find("\"shared_expert_inclusive_ms\":")!=std::string::npos,"no timing ledger");
    // 513 equal finite scores: chronological IDs 0..511 survive the cutoff.
    constexpr std::size_t groups=513,pos=groups*4-1;
    std::vector<float> pools(groups*qsa_index_width,1.f),q(qsa_index_heads*qsa_index_width,1.f),norm(qsa_index_width,1.f);
    std::array<int,qsa_index_selected> selected;
    std::array<QsaHostCandidate,qsa_index_selected> scratch;
    QsaHostCutoff cut;
    auto found=qsa_index_select(pools,pos,q,norm,selected,scratch,{},&cut);
    require(found.front()==0 && found.back()==511 && cut.kept.id==511 && cut.rejected.id==512 &&
            cut.kept.score==cut.rejected.score,"QSA tie cutoff not exact");
    // Dense rows do not expose stale selected scratch. Only the requested
    // row receives the trace callback even inside a real two-token QSA call.
    constexpr std::size_t n=2;
    std::vector<float> keys(n*qwen_qsa_kv),values_bank(n*qwen_qsa_kv),raw_q(n*qwen_qsa_query),raw_k(n*qwen_qsa_kv),raw_v(n*qwen_qsa_kv),
                       y(n*qwen_qsa_output),normalized(qwen_qsa_query),gamma(256,1.f),score(n);
    std::array<std::size_t,n> slots;
    QwenQsaState state{keys,values_bank,{},0};
    unsigned calls=0;
    qwen_qsa(state,{raw_q,raw_k,raw_v,{},{}},{gamma,gamma,{},{}},y,{normalized,{},{},{},{slots,score}},
        {&calls,[](void*,std::size_t p){return p==1;},[](void* ctx,std::size_t p,std::span<const int> ids,const QsaHostCutoff& cut){
            require(p==1 && ids.empty() && cut.kept.id==-1,"dense QSA trace used stale IDs");
            ++*static_cast<unsigned*>(ctx);
        }});
    require(calls==1 && state.position==n,"QSA trace changed cursor or emitted wrong rows");
    std::cout<<"Qwen bounded observation, worker inclusive ledger and QSA cutoff passed\n";
    return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
