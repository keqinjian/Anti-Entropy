#include "execution/qwen_observe.hpp"
#include "backends/cpu_qwen_qsa.hpp"
#include "core/workers.hpp"
#include <chrono>
#include <cstring>
#include <numeric>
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
    obs::Trace trace(text,"cpu",positions,false,"iq3_xxs",123,2,-1,{"shared4","avx2_fma"});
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
    require(fails([&]{obs::Trace bad(text,"cuda-eager",positions,false,"iq3_xxs",123,2,-1,{"shared4","scalar"});}),
            "CPU implementation modes accepted on CUDA trace");
    require(fails([&]{obs::Trace bad(text,"cpu",positions,false,"iq3_xxs",123,2,-1,{"shared4",""});}),
            "partial CPU implementation modes accepted");
    require(fails([&]{trace.vector(1,0,"attn_mix",std::span(values).first(2));}),"duplicate boundary accepted");
    require(fails([&]{trace.begin_run(std::span(history).first(1));}),"position outside actual prompt accepted");
    trace.finish("length");
    const auto json=text.str();
    require(json.find("\"cpu_gqa_mode\":\"shared4\"")!=std::string::npos &&
            json.find("\"cpu_gdn_step\":\"avx2_fma\"")!=std::string::npos &&
            json.find("\"position\":1,\"token\":3")!=std::string::npos &&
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
    std::array<float,qsa_index_heads*qsa_index_width> prepared;
    std::vector<float> actual(groups);
    QsaHostReplay replay{prepared,actual};
    auto found=qsa_index_select(pools,pos,q,norm,selected,scratch,{},&cut,&replay);
    require(found.front()==0 && found.back()==511 && cut.kept.id==511 && cut.rejected.id==512 &&
            cut.kept.score==cut.rejected.score,"QSA tie cutoff not exact");
    auto normalized_q=q;
    for (std::size_t h=0;h<qsa_index_heads;++h)
        ae::cpu::detail::qsa_index_normalize(normalized_q.data()+h*qsa_index_width,norm,pos);
    require(std::equal(prepared.begin(),prepared.end(),normalized_q.begin()) &&
            std::all_of(actual.begin(),actual.end(),[&](float x){return x==cut.kept.score;}),
            "replay did not capture actual normalized query and scores");
    std::ostringstream replay_text;
    const std::array<std::size_t,1> replay_pos{pos};
    obs::Trace replay_trace(replay_text,"cpu",replay_pos,false,"iq3_xxs",123,2,35);
    std::vector<int> replay_history(pos+1,3);
    replay_trace.begin_run(replay_history);replay_trace.tile(replay_history,pos,1);
    replay_trace.selection(pos,35,"qsa_groups",found,{},
                           {cut.kept.id,cut.rejected.id,cut.kept.score,cut.rejected.score});
    replay_trace.qsa_replay(pos,35,prepared,pools,actual);
    require(replay_text.str().find("\"qsa_replay_layer\":35")!=std::string::npos &&
            replay_text.str().find("\"kind\":\"qsa_replay\"")!=std::string::npos,
            "missing bounded QSA replay record");
    require(fails([&]{replay_trace.qsa_replay(pos,35,prepared,pools,actual);}),"duplicate replay accepted");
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
    // A real three-row indexed QSA call crosses the first sparse boundary:
    // dense row 2050, requested sparse row 2051, unrequested sparse row
    // 2052. A future pool exists in storage but must not enter the capture.
    constexpr auto start=pos-1,capacity=pos+5,rows=std::size_t{3};
    struct Lane {
        std::vector<float> keys=std::vector<float>(capacity*qwen_qsa_kv,.01f);
        std::vector<float> values=std::vector<float>(capacity*qwen_qsa_kv,.02f);
        std::vector<float> pool=std::vector<float>(capacity/4*qsa_index_width,1.f);
        std::array<float,qwen_qsa_live_tail> tail{};
        std::vector<float> out=std::vector<float>(rows*qwen_qsa_output);
    } baseline;
    std::fill(baseline.pool.end()-qsa_index_width,baseline.pool.end(),99.f);
    baseline.tail.fill(.25f);
    auto captured=baseline;
    const auto initial=baseline;
    std::vector<float> iq(rows*qsa_index_heads*qsa_index_width,.75f),ik(rows*qsa_index_width,.5f),
        sq(rows*qwen_qsa_query,.01f),sk(rows*qwen_qsa_kv,.02f),sv(rows*qwen_qsa_kv,.03f);
    constexpr auto iq_width=qsa_index_heads*qsa_index_width;
    for (std::size_t r=0;r<rows;++r)
        for (std::size_t i=0;i<iq_width;++i)
            iq[r*iq_width+i]=float(1+(i*(r+1))%23)/23.f;
    std::array<float,qwen_qsa_live_tail> tail_scratch{};
    std::array<std::size_t,qwen_qsa_max_visible> sparse_slots{};
    std::array<float,qwen_qsa_max_visible> sparse_scores{};
    struct Captured {
        unsigned selected_calls=0,replay_calls=0;
        std::vector<int> ids;
        std::vector<float> query,pools,scores;
        QsaHostCutoff cutoff;
        std::span<const float> row_before_attention;
    } record;
    ae::Workers workers(2);
    auto run=[&](Lane& lane,QsaSelectionProbe probe={},GqaHostMode mode=GqaHostMode::scalar) {
        std::vector<float> shared_scores;
        auto scores=std::span<float>(sparse_scores);
        QwenQsaScratch work{normalized,tail_scratch,selected,scratch,{sparse_slots,scores}};
        if (mode!=GqaHostMode::scalar) {
            shared_scores.resize(gqa_host_scratch_floats(qwen_qsa_shape,mode,qwen_qsa_max_visible,workers.size()));
            work.attention.scores=shared_scores;work.mode=mode;work.workers=&workers;
        }
        QwenQsaState state{lane.keys,lane.values,{lane.pool,lane.tail},start};
        qwen_qsa(state,{sq,sk,sv,iq,ik},{gamma,gamma,norm,norm},lane.out,
                 work,probe);
        require(state.position==start+rows,"sparse replay changed cursor");
    };
    run(baseline);
    const auto target=std::span(baseline.out).subspan((pos-start)*qwen_qsa_output,qwen_qsa_output);
    require(std::any_of(target.begin(),target.end(),[](float v){return v!=0.f;}),
            "selected output row must change the pre-attention sentinel");
    QsaSelectionProbe capture{&record,[](void*,std::size_t p){return p==pos;},
        [](void* ctx,std::size_t p,std::span<const int> ids,const QsaHostCutoff& cut) {
            auto& rec=*static_cast<Captured*>(ctx);
            require(p==pos && ids.size()==qsa_index_selected,"unexpected sparse selection callback");
            ++rec.selected_calls; rec.ids.assign(ids.begin(),ids.end());rec.cutoff=cut;
        },[](void*,std::size_t p){return p==pos;},
        [](void* ctx,std::size_t p,std::span<const float> query,std::span<const float> pool,
           std::span<const float> scores) {
            auto& rec=*static_cast<Captured*>(ctx);
            require(p==pos && query.size()==qsa_index_heads*qsa_index_width &&
                    pool.size()==groups*qsa_index_width && scores.size()==groups,
                    "sparse replay captured a wrong row or future pool");
            require(!rec.row_before_attention.empty() &&
                    std::all_of(rec.row_before_attention.begin(),rec.row_before_attention.end(),[](float v){return v==0.f;}),
                    "replay callback ran after selected attention");
            ++rec.replay_calls;rec.query.assign(query.begin(),query.end());
            rec.pools.assign(pool.begin(),pool.end());rec.scores.assign(scores.begin(),scores.end());
        }};
    record.row_before_attention=std::span(captured.out).subspan((pos-start)*qwen_qsa_output,qwen_qsa_output);
    run(captured,capture);
    auto same=[](const auto& a,const auto& b) {
        return a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0;
    };
    require(record.selected_calls==1 && record.replay_calls==1 &&
            same(baseline.keys,captured.keys) && same(baseline.values,captured.values) &&
            same(baseline.pool,captured.pool) && same(baseline.tail,captured.tail) && same(baseline.out,captured.out),
            "sparse replay changed state/output or emitted multiple rows");
    require(std::equal(record.pools.begin(),record.pools.end(),captured.pool.begin()),
            "sparse replay did not capture actual completed pools");
    std::vector<float> expected_q(iq.begin()+iq_width,iq.begin()+2*iq_width);
    for (std::size_t h=0;h<qsa_index_heads;++h)
        ae::cpu::detail::qsa_index_normalize(expected_q.data()+h*qsa_index_width,norm,pos);
    require(same(expected_q,record.query),"sparse replay captured wrong normalized query");
    std::vector<float> expected_scores(groups);
    for (std::size_t g=0;g<groups;++g)
        for (std::size_t h=0;h<qsa_index_heads;++h) {
            float dot=0;
            for (std::size_t d=0;d<qsa_index_width;++d)
                dot=std::fma(expected_q[h*qsa_index_width+d],captured.pool[g*qsa_index_width+d],dot);
            expected_scores[g]+=std::max(0.f,dot)*0.08838834764831844f;
        }
    require(same(expected_scores,record.scores),"sparse replay captured wrong score bank");
    std::vector<int> ordered(groups);
    std::iota(ordered.begin(),ordered.end(),0);
    std::sort(ordered.begin(),ordered.end(),[&](int a,int b){
        return record.scores[a]>record.scores[b] ||
               (record.scores[a]==record.scores[b] && a<b);
    });
    require(record.cutoff.kept.id==ordered[511] && record.cutoff.rejected.id==ordered[512] &&
            record.cutoff.kept.score==record.scores[ordered[511]] &&
            record.cutoff.rejected.score==record.scores[ordered[512]],"sparse replay cutoff inconsistent with captured scores");
    ordered.resize(qsa_index_selected);std::sort(ordered.begin(),ordered.end());
    require(ordered==record.ids,"sparse replay ranking inconsistent with captured scores");
    const auto scalar_record=record;
    for (auto mode:{GqaHostMode::shared4,GqaHostMode::shared8}) {
        if (!gqa_host_available(qwen_qsa_shape,mode)) continue;
        auto lane=initial;
        record={};
        record.row_before_attention=std::span(lane.out).subspan((pos-start)*qwen_qsa_output,qwen_qsa_output);
        run(lane,capture,mode);
        require(record.selected_calls==1 && record.replay_calls==1 &&
                same(baseline.keys,lane.keys) && same(baseline.values,lane.values) &&
                same(baseline.pool,lane.pool) && same(baseline.tail,lane.tail) && same(baseline.out,lane.out),
                "shared GQA changed observed QSA state or output");
        require(same(record.query,scalar_record.query) && same(record.pools,scalar_record.pools) &&
                same(record.scores,scalar_record.scores) && record.ids==scalar_record.ids &&
                record.cutoff.kept.id==scalar_record.cutoff.kept.id &&
                record.cutoff.rejected.id==scalar_record.cutoff.rejected.id &&
                record.cutoff.kept.score==scalar_record.cutoff.kept.score &&
                record.cutoff.rejected.score==scalar_record.cutoff.rejected.score,
                "shared GQA changed observed scalar QSA operands or score bank");
    }
    std::cout<<"Qwen bounded observation, worker inclusive ledger, QSA cutoff and sparse replay passed\n";
    return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
