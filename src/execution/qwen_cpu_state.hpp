#pragma once

#include "backends/cpu_qwen_qsa.hpp"
#include "backends/cpu_qsa_index.hpp"
#include "backends/gdn_host.hpp"
#include "backends/hc_host.hpp"
#include "model/qwen4_profile.hpp"
#include "planner/inspect.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>

namespace ae::qwen {

// Initial host-only path: one plain-text lane, FP32 contiguous KV, no draft,
// prefix cache, vision, page sharing or GPU reservation. Counts are in floats
// unless named bytes. Do not round logical context to CUDA page capacity.
class CpuStateLayout {
    std::size_t context_,window_,pools_,recurrent_,kv_,index_,total_;
public:
    static constexpr std::size_t kv_layers=blocks/4, gdn_layers=blocks-kv_layers;
    static constexpr std::size_t kv_pitch=2*256, ple_floats=9*cpu::HcShape::residual;
    using Gdn=cpu::GdnShape<32>;
    static constexpr std::size_t gdn_floats=Gdn::history_floats+Gdn::matrix_floats;
    static constexpr std::size_t tail_floats=3*cpu::qsa_index_width;
    static constexpr std::size_t dense_limit=cpu::qsa_index_group*cpu::qsa_index_selected;

    CpuStateLayout(std::size_t context,std::size_t window):context_(context),window_(window) {
        // Same model contract as the native Qwen4 plan; a CPU tile must also
        // fit its private state, rather than implicitly enlarging the grant.
        if (!context || context>262144 || !window || window>4096 || window>context)
            throw std::invalid_argument("CPU Qwen context must be 1..262144, window 1..min(context,4096)");
        pools_=context>dense_limit ? context/cpu::qsa_index_group : 0;
        const auto recurrent=uint64_t(ple_floats)+gdn_layers*gdn_floats;
        const auto kv=uint64_t(kv_layers)*2*context*kv_pitch;
        const auto index=uint64_t(kv_layers)*(pools_ ? pools_*cpu::qsa_index_width+tail_floats : 0);
        const auto total=recurrent+kv+index;
        if (total>std::numeric_limits<std::size_t>::max()/sizeof(float))
            throw std::invalid_argument("CPU Qwen state exceeds addressable storage");
        recurrent_=std::size_t(recurrent); kv_=std::size_t(kv);
        index_=std::size_t(index); total_=std::size_t(total);
    }
    std::size_t context() const { return context_; }
    std::size_t window() const { return window_; }
    std::size_t pool_count() const { return pools_; }
    std::size_t recurrent_floats() const { return recurrent_; }
    std::size_t kv_floats() const { return kv_; }
    std::size_t index_floats() const { return index_; }
    std::size_t floats() const { return total_; }
    uint64_t bytes() const { return uint64_t(total_)*sizeof(float); }
};

struct CpuKvView {
    std::span<float> keys,values;
};

class CpuState {
    CpuStateLayout layout_;
    std::span<float> state_;
    std::size_t position_=0,pending_=0;

    static bool attention_layer(std::size_t layer) { return layer%4==3; }
    static void check_layer(std::size_t layer,bool want_attention) {
        if (layer>=blocks || attention_layer(layer)!=want_attention)
            throw std::invalid_argument("CPU Qwen state does not belong to this layer");
    }
public:
    // A new lane always starts cold. The caller owns exactly layout.floats()
    // aligned FP32 cells for the lifetime of this view.
    CpuState(CpuStateLayout layout,std::span<float> state):layout_(layout),state_(state) {
        if (state.size()!=layout.floats())
            throw std::invalid_argument("CPU Qwen state storage extent differs from plan");
        reset();
    }
    CpuState(const CpuState&)=delete;
    CpuState& operator=(const CpuState&)=delete;
    const CpuStateLayout& layout() const { return layout_; }
    // position is the previous committed boundary while a tile is pending,
    // but its mutable recurrent state is not reusable until commit or reset.
    std::size_t position() const { return position_; }
    std::size_t pending_rows() const { return pending_; }

    std::span<float> ple() const { return state_.first(CpuStateLayout::ple_floats); }
    cpu::GdnState gdn(std::size_t layer) const {
        check_layer(layer,false);
        using S=CpuStateLayout;
        const auto id=layer-layer/4;
        auto data=state_.subspan(S::ple_floats+id*S::gdn_floats,S::gdn_floats);
        return {data.first(S::Gdn::history_floats),data.last(S::Gdn::matrix_floats)};
    }
    CpuKvView kv(std::size_t layer) const {
        check_layer(layer,true);
        const auto bank=layout_.context()*CpuStateLayout::kv_pitch;
        auto data=state_.subspan(layout_.recurrent_floats()+layer/4*2*bank,2*bank);
        return {data.first(bank),data.last(bank)};
    }
    cpu::QsaHostIndex index(std::size_t layer) const {
        check_layer(layer,true);
        if (!layout_.pool_count()) return {};
        const auto pool=layout_.pool_count()*cpu::qsa_index_width;
        const auto pitch=pool+CpuStateLayout::tail_floats;
        auto data=state_.subspan(layout_.recurrent_floats()+layout_.kv_floats()+layer/4*pitch,pitch);
        return {data.first(pool),data.last(CpuStateLayout::tail_floats)};
    }

    // Call once before a tile and pass the returned start to every layer.
    // Views are writable into this private lane. Only after all layers have
    // completed may commit publish materialized progress. On cancellation or
    // any layer failure reset the entire lane and replay, never commit only
    // part of a tile or expose an old cursor over mutated recurrent state.
    std::size_t begin(std::size_t rows) {
        if (pending_ || !rows || rows>layout_.window() || rows>layout_.context()-position_)
            throw std::invalid_argument("CPU Qwen tile exceeds window or remaining context, or already pending");
        pending_=rows;
        return position_;
    }
    void commit() {
        if (!pending_) throw std::logic_error("CPU Qwen commit without pending tile");
        position_+=pending_;
        pending_=0;
    }
    void reset() noexcept {
        position_=pending_=0;
        std::fill_n(state_.data(),layout_.recurrent_floats(),0.f);
        // KV and completed index pools are write-once per logical prefix;
        // reset invalidates their entire visible prefix (not a secure erase).
        // The raw tail and recurrence are read-modify-write, so clear them.
        if (layout_.pool_count()) {
            const auto pool=layout_.pool_count()*cpu::qsa_index_width;
            const auto pitch=pool+CpuStateLayout::tail_floats;
            auto* index_base=state_.data()+layout_.recurrent_floats()+layout_.kv_floats();
            for (std::size_t i=0;i<CpuStateLayout::kv_layers;++i)
                std::fill_n(index_base+i*pitch+pool,CpuStateLayout::tail_floats,0.f);
        }
    }

    // Experimental private copy, not a prefix cache or a speculative mode.
    // Caller must separately budget a whole second state with the same
    // context and disjoint allocation, for the same immutable model, math
    // contract and request (unchecked identity precondition). Copy only
    // initialized prefixes, recurrence and live raw tail. A pending tile
    // is never a recoverable root.
    void copy_committed_from(const CpuState& source) {
        const auto less=std::less<const float*>{};
        const auto overlap=less(state_.data(),source.state_.data()+source.state_.size()) &&
                           less(source.state_.data(),state_.data()+state_.size());
        if (pending_ || source.pending_ || overlap || layout_.context()!=source.layout_.context())
            throw std::invalid_argument("CPU Qwen private copy needs disjoint idle matching context");
        std::copy_n(source.state_.data(),layout_.recurrent_floats(),state_.data());
        const auto live=source.position_*CpuStateLayout::kv_pitch;
        for (std::size_t l=3;l<blocks;l+=4) {
            auto dest=kv(l); auto src=source.kv(l);
            std::copy_n(src.keys.begin(),live,dest.keys.begin());
            std::copy_n(src.values.begin(),live,dest.values.begin());
            if (layout_.pool_count()) {
                auto d=index(l),s=source.index(l);
                const auto pools=source.position_/cpu::qsa_index_group*cpu::qsa_index_width;
                std::copy_n(s.pools.begin(),pools,d.pools.begin());
                const auto tail=source.position_%cpu::qsa_index_group*cpu::qsa_index_width;
                std::copy_n(s.tail.begin(),tail,d.tail.begin());
                std::fill(d.tail.begin()+tail,d.tail.end(),0.f);
            }
        }
        position_=source.position_;
    }
};

// Sequential whole-tile workspace. These spans are disjoint, except that
// the caller explicitly reuses a dead phase's named span (e.g. HC norm for
// GDN convolution scratch). No view is retained across a different bind.
struct CpuForwardScratch {
    std::span<float> residual,norm,gate,low,packed,mix,update,router,shared_score;
    std::span<float> expert_gate,expert_up,expert_out,expert_input,routed,route_weights;
    std::span<int> route_ids,expert_order;
    std::span<float> attention_projection,attention_ba,attention_result,norm_weights,logits;
    std::span<float> qsa_query,qsa_tail;
    std::span<int> qsa_selected;
    std::span<cpu::QsaHostCandidate> qsa_candidates;
    cpu::GqaScratch qsa_attention;
    cpu::GqaHostMode qsa_mode=cpu::GqaHostMode::scalar;
};

class CpuWorkspaceLayout {
    CpuStateLayout state_;
    cpu::GqaHostMode mode_;
    std::size_t scores_;
    static constexpr std::size_t residual=cpu::HcShape::residual;
    static constexpr std::size_t low=cpu::HcShape::block_low;
    static constexpr std::size_t rank=cpu::HcShape::rank;
    static constexpr std::size_t expert_hidden=512, experts=256, routes=8;
    static constexpr std::size_t per_row=3*residual+low+rank+2*width+experts+1+
        CpuStateLayout::Gdn::fused_columns+CpuStateLayout::Gdn::fused_gates+CpuStateLayout::Gdn::values+
        2*expert_hidden+2*width+routes*width+routes;
    static constexpr std::size_t vectors=7*residual; // PLE 3 norms + decoded 4-tap conv
    std::size_t for_rows(std::size_t rows) const {
        return rows*per_row+vectors+vocab+
            residual+(state_.pool_count()?CpuStateLayout::tail_floats:0)+scores_;
    }
public:
    explicit CpuWorkspaceLayout(CpuStateLayout state,unsigned workers=1,
                                cpu::GqaHostMode mode=cpu::GqaHostMode::scalar)
        :state_(state),mode_(mode) {
        if (!workers) throw std::invalid_argument("CPU Qwen workspace requires a nonempty crew");
        scores_=mode==cpu::GqaHostMode::scalar ? slots() :
            cpu::gqa_host_scratch_floats(cpu::qwen_qsa_shape,mode,slots(),workers);
    }
    std::size_t gqa_score_floats() const { return scores_; }
    std::size_t floats() const { return for_rows(state_.window()); }
    std::size_t slots() const {
        return std::min(state_.context(),CpuStateLayout::dense_limit+cpu::qsa_index_group-1);
    }
    std::size_t candidates() const { return state_.pool_count()?cpu::qsa_index_selected:0; }
    std::size_t ids() const { return candidates()+state_.window()*(routes+1); }

    uint64_t bytes() const {
        return uint64_t(floats())*sizeof(float)+uint64_t(slots())*sizeof(std::size_t)+
            uint64_t(candidates())*sizeof(cpu::QsaHostCandidate)+uint64_t(ids())*sizeof(int);
    }
    // Each slab is separately typed/aligned and allocated according to the
    // returned size; slabs, state and immutable weight/input spans must be
    // disjoint (unchecked precondition). Rebind for shorter tiles so every
    // row-dependent view has the exact extent required by its operation.
    CpuForwardScratch bind(std::size_t rows,std::span<float> f,std::span<std::size_t> slots_buf,
                           std::span<int> ids_buf,std::span<cpu::QsaHostCandidate> candidates_buf) const {
        if (!rows || rows>state_.window() || f.size()!=floats() || slots_buf.size()!=slots() ||
            ids_buf.size()!=ids() || candidates_buf.size()!=candidates())
            throw std::invalid_argument("CPU Qwen workspace extent differs from plan");
        auto take=[&](std::size_t n) { auto view=f.first(n); f=f.subspan(n); return view; };
        CpuForwardScratch out;
        out.residual=take(rows*residual);
        out.norm=take(rows*residual);
        out.gate=take(rows*residual);
        out.low=take(rows*low); out.packed=take(rows*rank);
        out.mix=take(rows*width); out.update=take(rows*width);
        out.router=take(rows*experts); out.shared_score=take(rows);
        // Batch rows by expert but merge in original route-rank order.
        out.expert_gate=take(rows*expert_hidden); out.expert_up=take(rows*expert_hidden);
        out.expert_out=take(rows*width); out.expert_input=take(rows*width);
        out.routed=take(rows*routes*width); out.route_weights=take(rows*routes);
        out.route_ids=ids_buf.first(rows*routes); out.expert_order=ids_buf.subspan(rows*routes,rows);
        out.attention_projection=take(rows*CpuStateLayout::Gdn::fused_columns);
        out.attention_ba=take(rows*CpuStateLayout::Gdn::fused_gates);
        out.attention_result=take(rows*CpuStateLayout::Gdn::values);
        out.norm_weights=take(vectors);
        out.logits=take(vocab); // No verify/parallel output rows.
        out.qsa_query=take(residual);
        out.qsa_tail=take(state_.pool_count()?CpuStateLayout::tail_floats:0);
        out.qsa_selected=ids_buf.last(candidates()); out.qsa_candidates=candidates_buf;
        out.qsa_attention={slots_buf,take(scores_)};
        out.qsa_mode=mode_;
        return out;
    }
};

// Separate allocator payloads explicitly. Loaders supply their actual peak
// byte requirements, not model-file size, and must stay within them. The
// additional reserve follows the existing Qwen host reserve for tokenizer,
// request bookkeeping, allocator/thread overhead; it is not measured RSS.
struct CpuWeightMemory {
    uint64_t resident=0,staging=0,ple_cache=0,per_worker=0;
    uint64_t reserve=256*MiB;
};
struct CpuRamPlan {
    CpuStateLayout state;
    CpuWorkspaceLayout workspace;
    unsigned cores;
    CpuWeightMemory weights;
    bool private_copy=false;
    uint64_t available=0,state_bytes=0,workspace_bytes=0,worker_bytes=0;
    uint64_t token_bytes=0,sampler_bytes=0,total=0;
};

inline CpuRamPlan cpu_ram_plan(const Host& host,const Limits& limits,CpuStateLayout state,
                               CpuWeightMemory weights,bool private_copy=false,
                               cpu::GqaHostMode gqa=cpu::GqaHostMode::scalar) {
    if (!limits.gpus.empty() || !limits.caps.empty() || !limits.cores || limits.cores>host.cores)
        throw std::invalid_argument("CPU Qwen needs an explicit feasible CPU-only grant");
    auto sum=[](uint64_t a,uint64_t b) {
        if (b>std::numeric_limits<uint64_t>::max()-a)
            throw std::invalid_argument("CPU Qwen RAM budget overflow");
        return a+b;
    };
    auto product=[](uint64_t a,uint64_t b) {
        if (b && a>std::numeric_limits<uint64_t>::max()/b)
            throw std::invalid_argument("CPU Qwen RAM budget overflow");
        return a*b;
    };
    CpuRamPlan p{state,CpuWorkspaceLayout(state,limits.cores,gqa),limits.cores,weights,private_copy};
    p.available=std::min(host.free_ram,limits.ram);
    p.state_bytes=product(state.bytes(),private_copy?2:1);
    p.workspace_bytes=p.workspace.bytes();
    p.worker_bytes=product(weights.per_worker,limits.cores);
    // The cold driver retains encoded IDs during history reserve/reallocation
    // and separately keeps generated IDs in Completion. Charge three whole
    // context vectors at peak. Sampler's full-vocabulary candidate records
    // are {int id,float logit,double cumulative}, plus unsigned count and
    // penalty history arrays. Three count/history payloads allow for growth
    // and a transient old vector; tokenizer/allocator/thread metadata and
    // further allocation overhead remain in the conservative host reserve.
    struct CandidatePayload { int id; float logit; double cumulative; };
    p.token_bytes=uint64_t(3)*state.context()*sizeof(int);
    p.sampler_bytes=uint64_t(vocab)*(sizeof(CandidatePayload)+3*sizeof(unsigned))+
                    uint64_t(3)*state.context()*sizeof(unsigned);
    for (uint64_t bytes:{p.state_bytes,p.workspace_bytes,p.worker_bytes,p.token_bytes,p.sampler_bytes,
                        weights.resident,weights.staging,weights.ple_cache,weights.reserve})
        p.total=sum(p.total,bytes);
    require_budget("RAM",p.total,p.available);
    return p;
}

} // namespace ae::qwen
