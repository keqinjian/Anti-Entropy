#pragma once

#include "execution/qwen_cpu_state.hpp"
#include "execution/qwen_observe.hpp"
#include "model/qwen4_cpu_weights.hpp"
#include "backends/cpu_ple.hpp"
#include "backends/cpu_qwen_qsa.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>

namespace ae::qwen {

// Experimental single-sequence Qwen4 layer ordering, using the actual
// physical tensors bound by CpuWeights, original projections and private
// caller-owned state/scratch. No Engine registration, MTP, vision, paging,
// GPU grants, prefix caching, or default numerical-path change.
namespace cpu_forward_detail {

using HC=cpu::HcShape;
using GDN=cpu::GdnShape<32>;
inline constexpr std::size_t expert_count=256, active_experts=8, expert_hidden=512;
static_assert(HC::width==width && GDN::values==cpu::qwen_qsa_output);

inline std::span<float> take(std::span<float> span,std::size_t count) {
    if (count>span.size()) throw std::invalid_argument("short CPU Qwen scratch span");
    return span.first(count);
}
inline std::span<float> extract(std::span<float>& span,std::size_t count) {
    auto result=take(span,count);
    span=span.subspan(count);
    return result;
}

inline float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }

struct Route {
    unsigned id;
    float weight;
};

// Match the ordinary Qwen4 select8 semantics: descending raw logits, ties
// by ascending expert ID, softmax over exactly the eight selected logits.
inline std::array<Route,active_experts> route(std::span<const float> logits) {
    if (logits.size()!=expert_count ||
        !std::all_of(logits.begin(),logits.end(),[](float x){return std::isfinite(x);}))
        throw std::invalid_argument("CPU Qwen router needs 256 finite logits");
    std::array<Route,active_experts> chosen{};
    float peak=0,mass=0;
    for (std::size_t i=0;i<chosen.size();++i) {
        unsigned best=expert_count;
        for (unsigned j=0;j<expert_count;++j) {
            bool used=false;
            for (std::size_t k=0;k<i;++k) used|=chosen[k].id==j;
            if (!used && (best==expert_count || logits[j]>logits[best])) best=j;
        }
        if (!i) peak=logits[best];
        const float w=std::exp(logits[best]-peak);
        chosen[i]={best,w}; mass+=w;
    }
    for (auto& item:chosen) item.weight/=mass;
    return chosen;
}

template<class Reader>
void mixer(Reader& reader,const CpuMixer& weights,std::span<const float> residual,
           std::size_t rows,CpuForwardScratch& w,bool block) {
    const auto pitch=block ? HC::block_low : HC::rank;
    auto norm=take(w.norm,rows*HC::residual);
    auto gamma=take(w.norm_weights,HC::residual);
    auto low=take(w.low,rows*pitch), packed=take(w.packed,rows*HC::rank);
    auto gate=take(w.gate,rows*HC::residual), mixed=take(w.mix,rows*HC::width);
    reader.vector(weights.norm,gamma);
    cpu::hc_norm(residual,gamma,norm);
    reader.project(weights.down,rows,norm,low);
    cpu::hc_activate(low,pitch,packed);
    reader.project(weights.up,rows,packed,gate);
    cpu::hc_combine(norm,gate,mixed);
}

template<class Reader>
void ple(Reader& reader,const CpuPle& p,CpuState& state,std::size_t start,
         std::span<const int> history,std::size_t rows,CpuForwardScratch& w) {
    auto residual=take(w.residual,rows*HC::residual);
    auto embedding=take(w.mix,rows*HC::width);
    auto key=take(w.gate,rows*HC::residual), value=take(w.update,rows*HC::width);
    auto arena=w.norm_weights;
    auto nk=extract(arena,HC::residual), nq=extract(arena,HC::residual),
         nc=extract(arena,HC::residual), conv=extract(arena,4*HC::residual);
    reader.ple_rows(history,rows,embedding);
    reader.project(p.key,rows,embedding,key);
    reader.project(p.value,rows,embedding,value);
    reader.vector(p.norm_key,nk); reader.vector(p.norm_query,nq);
    reader.vector(p.norm_conv,nc); reader.vector(p.conv,conv);
    cpu::apply_ple({HC::width,HC::streams},start,rows,residual,key,value,
                   {nk,nq,nc,conv},state.ple());
}

template<class Reader>
void recur(Reader& reader,const CpuGdn& p,CpuState& state,std::size_t layer,
           std::size_t rows,CpuForwardScratch& w,Workers& workers,Crew crew,cpu::GdnStep step) {
    auto x=take(w.mix,rows*HC::width);
    auto qkvz=take(w.attention_projection,rows*GDN::fused_columns);
    auto ba=take(w.attention_ba,rows*GDN::fused_gates);
    auto y=take(w.attention_result,rows*GDN::values);
    // The HC normalized panel is now dead, and matches GDN's scratch pitch.
    auto scratch=take(w.norm,rows*GDN::channels);
    auto arena=w.norm_weights;
    auto conv=extract(arena,4*GDN::channels), decay=extract(arena,GDN::heads),
         bias=extract(arena,GDN::heads), norm=extract(arena,GDN::width);
    reader.project(p.qkv_gate,rows,x,qkvz); reader.project(p.beta_alpha,rows,x,ba);
    reader.vector(p.conv,conv); reader.vector(p.decay,decay);
    reader.vector(p.bias,bias); reader.vector(p.norm,norm);
    observe::measure(&observe::Timing::recurrence,[&]{
        cpu::gdn_host_fused<32>(qkvz,ba,{conv,decay,bias,norm},state.gdn(layer),y,scratch,workers,crew,step);
    });
}

template<class Reader>
void attend(Reader& reader,const CpuQsa& p,CpuState& state,std::size_t layer,
            std::size_t start,std::size_t rows,CpuForwardScratch& w,Workers& workers,Crew crew) {
    const auto indexed=state.layout().pool_count()!=0;
    auto x=take(w.mix,rows*HC::width);
    auto arena=w.attention_projection;
    auto q=extract(arena,rows*cpu::qwen_qsa_query), k=extract(arena,rows*cpu::qwen_qsa_kv),
         v=extract(arena,rows*cpu::qwen_qsa_kv);
    std::span<float> iq,ik,inq,ink;
    auto norms=w.norm_weights;
    auto nq=extract(norms,256), nk=extract(norms,256);
    reader.project(p.q,rows,x,q); reader.project(p.k,rows,x,k); reader.project(p.v,rows,x,v);
    reader.vector(p.qnorm,nq); reader.vector(p.knorm,nk);
    if (indexed) {
        iq=extract(arena,rows*cpu::qsa_index_heads*cpu::qsa_index_width);
        ik=extract(arena,rows*cpu::qsa_index_width);
        inq=extract(norms,cpu::qsa_index_width); ink=extract(norms,cpu::qsa_index_width);
        reader.project(p.iq,rows,x,iq); reader.project(p.ik,rows,x,ik);
        reader.vector(p.inq,inq); reader.vector(p.ink,ink);
    }
    const auto kv=state.kv(layer);
    cpu::QwenQsaState lane{kv.keys,kv.values,state.index(layer),start};
#ifdef AE_QWEN_OBSERVE
    struct Context { observe::Trace* trace; std::size_t layer; } probe{observe::cpu_trace,layer};
    cpu::QsaSelectionProbe selection{&probe,
        [](void* data,std::size_t pos) { auto* c=static_cast<Context*>(data); return c->trace && c->trace->wanted(pos); },
        [](void* data,std::size_t pos,std::span<const int> ids,const cpu::QsaHostCutoff& cut) {
            auto* c=static_cast<Context*>(data);
            c->trace->selection(pos,int(c->layer),"qsa_groups",ids,{},
                                {cut.kept.id,cut.rejected.id,cut.kept.score,cut.rejected.score});
        },
        [](void* data,std::size_t pos) { auto* c=static_cast<Context*>(data);
            return c->trace->replay_wanted(pos,int(c->layer)); },
        [](void* data,std::size_t pos,std::span<const float> query,std::span<const float> pools,
           std::span<const float> scores) {
            auto* c=static_cast<Context*>(data);
            c->trace->qsa_replay(pos,int(c->layer),query,pools,scores);
        }};
#endif
    observe::measure(&observe::Timing::qsa,[&]{
        cpu::qwen_qsa(lane,{q,k,v,iq,ik},{nq,nk,inq,ink},
                      take(w.attention_result,rows*cpu::qwen_qsa_output),
                      {w.qsa_query,w.qsa_tail,w.qsa_selected,w.qsa_candidates,w.qsa_attention,w.qsa_mode,&workers,crew}
#ifdef AE_QWEN_OBSERVE
                      ,probe.trace?selection:cpu::QsaSelectionProbe{}
#endif
                      );
    });
    // The sequence publishes the position only after *all* layers complete.
    if (lane.position!=start+rows) throw std::logic_error("CPU Qwen QSA cursor mismatch");
}

template<class Reader>
void expert(Reader& reader,const std::array<CpuTensor,3>& weights,std::size_t rows,
            std::span<const float> x,CpuForwardScratch& w,std::optional<unsigned> id={}) {
    auto gate=take(w.expert_gate,rows*expert_hidden), up=take(w.expert_up,rows*expert_hidden);
    reader.project(weights[0],rows,x,gate,id); reader.project(weights[1],rows,x,up,id);
    for (std::size_t i=0;i<gate.size();++i) gate[i]=(gate[i]*sigmoid(gate[i]))*up[i];
    reader.project(weights[2],rows,gate,take(w.expert_out,rows*HC::width),id);
}

template<class Reader>
void ffn(Reader& reader,const CpuLayer& layer,std::size_t rows,CpuForwardScratch& w) {
    auto mixed=take(w.mix,rows*HC::width);
    auto router=take(w.router,rows*expert_count), shared_score=take(w.shared_score,rows);
    auto result=take(w.update,rows*HC::width);
    auto by_pick=take(w.routed,rows*active_experts*HC::width);
    auto compact=take(w.expert_input,rows*HC::width);
    auto weights=take(w.route_weights,rows*active_experts);
    if (w.route_ids.size()<rows*active_experts || w.expert_order.size()<rows)
        throw std::invalid_argument("short CPU Qwen route scratch");
    auto ids=w.route_ids.first(rows*active_experts);
    auto order=w.expert_order.first(rows);
    reader.project(layer.router,rows,mixed,router);
    reader.project(layer.shared_router,rows,mixed,shared_score);
    for (std::size_t r=0;r<rows;++r) {
        if (!std::isfinite(shared_score[r])) throw std::invalid_argument("nonfinite CPU Qwen shared gate");
        const auto selected=route(router.subspan(r*expert_count,expert_count));
        for (std::size_t p=0;p<active_experts;++p) {
            ids[r*active_experts+p]=int(selected[p].id);
            weights[r*active_experts+p]=selected[p].weight;
        }
    }
    // Pack real routed rows by expert ID. Each row selects an expert at
    // most once, so the largest group needs at most rows compact entries.
    // Bounded scan (256*8*rows) requires no counts/sort allocation. Read
    // the three original matrices once per active expert, regardless of
    // how often or at which rank it appears in this tile.
    observe::measure(&observe::Timing::routed_experts,[&]{
        for (unsigned id=0;id<expert_count;++id) {
            std::size_t count=0;
            for (std::size_t pick=0;pick<ids.size();++pick) {
                if (ids[pick]!=int(id)) continue;
                order[count]=int(pick);
                std::copy_n(mixed.data()+(pick/active_experts)*HC::width,HC::width,
                            compact.data()+count*HC::width);
                ++count;
            }
            if (!count) continue;
            expert(reader,layer.experts,count,compact.first(count*HC::width),w,id);
            for (std::size_t j=0;j<count;++j)
                std::copy_n(w.expert_out.data()+j*HC::width,HC::width,
                            by_pick.data()+std::size_t(order[j])*HC::width);
        }
    });
    observe::measure(&observe::Timing::shared_expert,[&]{expert(reader,layer.shared,rows,mixed,w);});
    // Restore original per-row rank order rather than accumulate in physical
    // expert order. The shared expert is the final term, exactly as add_moe.
    for (std::size_t r=0;r<rows;++r) {
        const auto gain=sigmoid(shared_score[r]);
        for (std::size_t i=0;i<HC::width;++i) {
            float y=0;
            for (std::size_t p=0;p<active_experts;++p) {
                const auto pick=r*active_experts+p;
                y=std::fma(by_pick[pick*HC::width+i],weights[pick],y);
            }
            result[r*HC::width+i]=std::fma(w.expert_out[r*HC::width+i],gain,y);
        }
    }
}

} // namespace cpu_forward_detail

// Execute exactly one layer of one pending tile (no cursor publication).
// The caller must have successfully begun this tile with state.begin.
// The reader provides synchronous concrete tensor operations; its scratch,
// the workspace and private state are disjoint, caller-owned. Any failure
// invalidates that tile. Only cpu_forward below owns the whole-tile commit.
template<class Reader>
void cpu_forward_layer(Reader& reader,const CpuLayer& layer,const CpuPle& ple,
                       CpuState& state,CpuForwardScratch& w,std::size_t id,std::size_t start,
                       std::span<const int> history,std::size_t rows,Workers& workers,
                       cpu::GdnStep step=cpu::detail::gdn_step_reference,Crew crew={}) {
    using namespace cpu_forward_detail;
    if (id>=blocks || layer.sparse!=(id%4==3) || !rows ||
        rows>state.layout().window() || start!=state.position() || state.pending_rows()!=rows ||
        start>history.size() || rows!=history.size()-start ||
        rows>state.layout().context()-start)
        throw std::invalid_argument("CPU Qwen layer does not match private tile");
#ifdef AE_QWEN_OBSERVE
    observe::LayerScope timing{int(id)};
    auto* trace=observe::cpu_trace;
    auto record=[&](std::string_view key,std::span<const float> values,std::size_t pitch) {
        if (trace) trace->vectors(int(id),key,values.first(rows*pitch),pitch);
    };
#endif
    auto residual=take(w.residual,rows*HC::residual);
    if (id==1) cpu_forward_detail::ple(reader,ple,state,start,history,rows,w);

#ifdef AE_QWEN_OBSERVE
    record("attn_input",residual,HC::residual);
#endif
    mixer(reader,layer.attn,residual,rows,w,true);
#ifdef AE_QWEN_OBSERVE
    record("attn_mix",w.mix,HC::width);
#endif
    if (layer.sparse) attend(reader,layer.attention,state,id,start,rows,w,workers,crew);
    else recur(reader,layer.recurrent,state,id,rows,w,workers,crew,step);
#ifdef AE_QWEN_OBSERVE
    record("attention",w.attention_result,GDN::values);
#endif
    auto update=take(w.update,rows*HC::width);
    reader.project(layer.projection,rows,take(w.attention_result,rows*GDN::values),update);
    cpu::hc_inject(residual,update,take(w.low,rows*HC::block_low));

#ifdef AE_QWEN_OBSERVE
    record("ffn_input",residual,HC::residual);
#endif
    mixer(reader,layer.ffn,residual,rows,w,true);
#ifdef AE_QWEN_OBSERVE
    record("ffn_mix",w.mix,HC::width);
#endif
    ffn(reader,layer,rows,w);
#ifdef AE_QWEN_OBSERVE
    if (trace) trace->each([&](auto pos,auto r){
        const auto picks=w.route_ids.subspan(r*active_experts,active_experts);
        auto scores=w.router.subspan(r*expert_count,expert_count);
        std::array<int,active_experts> sorted;
        std::copy(picks.begin(),picks.end(),sorted.begin()); std::sort(sorted.begin(),sorted.end());
        trace->vector(pos,int(id),"router_logits",scores);
        trace->selection(pos,int(id),"experts",picks,w.route_weights.subspan(r*active_experts,active_experts),
                         observe::cutoff(scores,sorted));
    });
#endif
    cpu::hc_inject(residual,update,take(w.low,rows*HC::block_low));
#ifdef AE_QWEN_OBSERVE
    record("layer_output",residual,HC::residual);
#endif
}

// The returned logits are a borrowed view of the last token only, valid
// until the next workspace use. Previous materialized IDs followed by the
// newly appended IDs comprise history; the caller must keep all previously
// materialized IDs unchanged (edits require reset and replay). This is a
// cold/private lane: any partially executed tile is discarded by resetting
// the entire state.
struct CpuForwardCancelled : std::runtime_error {
    CpuForwardCancelled():std::runtime_error("CPU Qwen forward cancelled") {}
};

template<class Reader>
std::span<const float> cpu_forward(Reader& reader,const CpuWeights& weights,CpuState& state,
                                   CpuForwardScratch& w,Workers& workers,std::span<const int> history,
                                   std::size_t rows,bool want_logits,
                                   cpu::GdnStep step=cpu::detail::gdn_step_reference,Crew crew={},
                                   const std::function<bool()>& cancelled={}) {
    using namespace cpu_forward_detail;
    const auto prior=state.position();
    if (weights.context!=state.layout().context() || prior>history.size() ||
        rows!=history.size()-prior)
        throw std::invalid_argument("CPU Qwen model or input history differs from state");
    const auto start=state.begin(rows);
    try {
        auto check_cancel=[&] { if (cancelled && cancelled()) throw CpuForwardCancelled(); };
        check_cancel();
        for (int token:history.subspan(start))
            if (token<0 || token>=vocab) throw std::invalid_argument("CPU Qwen token ID out of range");
        auto embedding=take(w.mix,rows*HC::width);
        auto residual=take(w.residual,rows*HC::residual);
        {
#ifdef AE_QWEN_OBSERVE
        observe::LayerScope timing(-1);
#endif
        reader.embed(weights.input,history.subspan(start),embedding);
        for (std::size_t r=0;r<rows;++r)
            for (std::size_t s=0;s<HC::streams;++s)
                std::copy_n(embedding.data()+r*HC::width,HC::width,
                            residual.data()+r*HC::residual+s*HC::width);
        }
        for (std::size_t id=0;id<blocks;++id) {
            check_cancel();
            cpu_forward_layer(reader,weights.layers[id],weights.ple,state,w,id,start,history,rows,
                              workers,step,crew);
        }
        check_cancel();
        std::span<const float> logits;
        if (want_logits) {
#ifdef AE_QWEN_OBSERVE
            observe::LayerScope timing(blocks);
#endif
            auto last=residual.last(HC::residual);
            mixer(reader,weights.head,last,1,w,false);
            auto output=take(w.logits,vocab);
            reader.project(weights.output,1,take(w.mix,HC::width),output);
            logits=output;
#ifdef AE_QWEN_OBSERVE
            if (auto* trace=observe::cpu_trace) trace->vector(history.size()-1,blocks,"logits",output);
#endif
        }
        check_cancel();
        state.commit();
        return logits;
    } catch (...) {
        state.reset();
        throw;
    }
}

} // namespace ae::qwen
