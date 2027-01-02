#include "backends/cpu_qwen_qsa.hpp"

#include <array>
#include <cmath>
#include <functional>
#ifdef AE_QWEN_OBSERVE
#include <vector>
#endif

namespace ae::cpu {
namespace {
constexpr auto dim=qwen_qsa_shape.dim;
constexpr auto index_query=qsa_index_heads*qsa_index_width;
constexpr auto group=qsa_index_group;
constexpr auto keep=qsa_index_selected;

using Bytes=std::span<const std::byte>;

bool overlap(Bytes a,Bytes b) {
    if (a.empty() || b.empty()) return false;
    const std::less<const std::byte*> less;
    return less(a.data(),b.data()+b.size()) && less(b.data(),a.data()+a.size());
}

void finite(std::span<const float> data) {
    for (float x:data) if (!std::isfinite(x))
        throw std::runtime_error("nonfinite projected Qwen QSA input");
}

struct Rotary {
    std::array<float,32> sin,cos;
    explicit Rotary(std::size_t pos) {
        for (unsigned i=0;i<32;++i) {
            const float theta=float(pos)*std::pow(1e7f,-float(i)/32.f);
            sin[i]=std::sin(theta);
            cos[i]=std::cos(theta);
        }
    }
};

void prepare(std::span<float> row,std::span<const float> gamma,const Rotary& r) {
    float sum=0;
    for (float x:row) sum=std::fma(x,x,sum);
    if (!std::isfinite(sum)) throw std::runtime_error("nonfinite Qwen QSA RMS");
    const float inv=1.f/std::sqrt(sum/dim+1e-6f);
    for (std::size_t i=0;i<dim;++i) row[i]=row[i]*inv*gamma[i];
    for (std::size_t i=0;i<32;++i) {
        const auto a=row[i],b=row[i+32];
        row[i]=a*r.cos[i]-b*r.sin[i];
        row[i+32]=a*r.sin[i]+b*r.cos[i];
    }
    finite(row);
}
}

void qwen_qsa(QwenQsaState& state,QwenQsaInput in,QwenQsaWeights w,
              std::span<float> out,QwenQsaScratch scratch
#ifdef AE_QWEN_OBSERVE
              ,QsaSelectionProbe probe
#endif
              ) {
    const auto rows=in.q_gate.size()/qwen_qsa_query;
    const auto capacity=state.keys.size()/qwen_qsa_kv;
    const auto start=state.position;
    const bool indexed=!state.index.pools.empty() || !state.index.tail.empty() ||
        !in.index_query.empty() || !in.index_key.empty() ||
        !w.index_query_norm.empty() || !w.index_key_norm.empty();
    // Divide before multiplying. Smaller projections/output extents cannot
    // overflow if q_gate has exact row geometry.
    if (in.q_gate.size()%qwen_qsa_query || state.keys.size()%qwen_qsa_kv ||
        state.keys.size()!=state.values.size() || !capacity ||
        capacity>std::size_t(std::numeric_limits<int>::max()) ||
        start>capacity || rows>capacity-start ||
        in.key.size()!=rows*qwen_qsa_kv || in.value.size()!=rows*qwen_qsa_kv ||
        out.size()!=rows*qwen_qsa_output ||
        w.query_norm.size()!=dim || w.key_norm.size()!=dim ||
        (indexed ? (in.index_query.size()!=rows*index_query ||
                    in.index_key.size()!=rows*qsa_index_width ||
                    w.index_query_norm.size()!=qsa_index_width ||
                    w.index_key_norm.size()!=qsa_index_width ||
                    state.index.pools.size()%qsa_index_width ||
                    state.index.pools.size()/qsa_index_width<capacity/group ||
                    state.index.tail.size()!=qwen_qsa_live_tail)
                 : capacity>qwen_qsa_max_visible))
        throw std::invalid_argument("inconsistent Qwen QSA extents or position");
    const auto end=start+rows;
    if (!rows) return;
    const auto visible=std::min(end,qwen_qsa_max_visible);
    auto scores=visible;
    if (scratch.mode!=GqaHostMode::scalar) {
        if (!scratch.workers || !gqa_host_available(qwen_qsa_shape,scratch.mode))
            throw std::invalid_argument("Qwen QSA shared-head mode unavailable");
        if (!scratch.crew.end) scratch.crew.end=scratch.workers->size();
        if (scratch.crew.begin>=scratch.crew.end || scratch.crew.end>scratch.workers->size())
            throw std::invalid_argument("Qwen QSA invalid shared-head crew");
        scores=gqa_host_scratch_floats(qwen_qsa_shape,scratch.mode,visible,
                                       scratch.crew.end-scratch.crew.begin);
    }
    if (scratch.query.size()<qwen_qsa_query ||
        (indexed && scratch.tail.size()<qwen_qsa_live_tail) ||
        scratch.attention.slots.size()<visible || scratch.attention.scores.size()<scores ||
        (end/group>keep && (scratch.selected.size()<keep || scratch.candidates.size()<keep)))
        throw std::invalid_argument("Qwen QSA scratch too small");
    // Check all ranges before doing even the first append. Distinct float and
    // integer spans can still share caller storage; check byte ranges.
    const std::array writes{
        std::as_bytes(state.keys),std::as_bytes(state.values),std::as_bytes(state.index.pools),
        std::as_bytes(state.index.tail),std::as_bytes(out),std::as_bytes(scratch.query),
        std::as_bytes(scratch.tail),std::as_bytes(scratch.selected),std::as_bytes(scratch.candidates),
        std::as_bytes(scratch.attention.slots),std::as_bytes(scratch.attention.scores)
    };
    const std::array reads{
        std::as_bytes(in.q_gate),std::as_bytes(in.key),std::as_bytes(in.value),
        std::as_bytes(in.index_query),std::as_bytes(in.index_key),
        std::as_bytes(w.query_norm),std::as_bytes(w.key_norm),
        std::as_bytes(w.index_query_norm),std::as_bytes(w.index_key_norm)
    };
    for (std::size_t i=0;i<writes.size();++i) {
        for (std::size_t j=0;j<i;++j)
            if (overlap(writes[i],writes[j])) throw std::invalid_argument("Qwen QSA writable overlap");
        for (auto read:reads)
            if (overlap(writes[i],read)) throw std::invalid_argument("Qwen QSA writable overlap");
    }
    for (auto norm:{w.query_norm,w.key_norm,w.index_query_norm,w.index_key_norm}) finite(norm);

    auto q=scratch.query.first(qwen_qsa_query);
    auto tail=indexed ? scratch.tail.first(qwen_qsa_live_tail) : std::span<float>{};
    // Only the existing live prefix is read. The rest may contain stale or
    // deliberately poisoned values after reset, rejection, or an earlier run.
    if (indexed) std::copy_n(state.index.tail.begin(),start%group*qsa_index_width,tail.begin());
    QsaHostIndex index{state.index.pools,tail};
    for (std::size_t r=0;r<rows;++r) {
        const auto pos=start+r;
        auto raw_q=in.q_gate.subspan(r*qwen_qsa_query,qwen_qsa_query);
        auto raw_k=in.key.subspan(r*qwen_qsa_kv,qwen_qsa_kv);
        auto raw_v=in.value.subspan(r*qwen_qsa_kv,qwen_qsa_kv);
        for (auto raw:{raw_q,raw_k,raw_v}) finite(raw);

        const Rotary rotary(pos);
        std::copy(raw_q.begin(),raw_q.end(),q.begin());
        for (std::size_t h=0;h<qwen_qsa_shape.query_heads;++h)
            prepare(q.subspan(h*2*dim,dim),w.query_norm,rotary);
        auto k=state.keys.subspan(pos*qwen_qsa_kv,qwen_qsa_kv);
        std::copy(raw_k.begin(),raw_k.end(),k.begin());
        for (std::size_t h=0;h<qwen_qsa_shape.kv_heads;++h)
            prepare(k.subspan(h*dim,dim),w.key_norm,rotary);
        std::copy(raw_v.begin(),raw_v.end(),state.values.begin()+pos*qwen_qsa_kv);

        // Select from only completed visible groups. GqaRow also includes the
        // 0..3 unpooled tail tokens; an empty result is dense causal attention.
        std::span<const int> groups;
#ifdef AE_QWEN_OBSERVE
        const bool capture=probe.capture && probe.wanted && probe.wanted(probe.context,pos);
        QsaHostCutoff cutoff;
        const bool replay=capture && indexed && probe.replay_wanted && probe.replay &&
                          probe.replay_wanted(probe.context,pos);
        if (replay && ((pos+1)/group<=keep || (pos+1)/group>1024))
            throw std::invalid_argument("QSA replay outside bounded sparse range");
        std::array<float,qsa_index_heads*qsa_index_width> replay_q;
        std::vector<float> replay_scores(replay?(pos+1)/group:0);
        QsaHostReplay replay_bank{replay_q,replay_scores};
#endif
        if (indexed) {
            auto raw_iq=in.index_query.subspan(r*index_query,index_query);
            auto raw_ik=in.index_key.subspan(r*qsa_index_width,qsa_index_width);
            finite(raw_iq);
            finite(raw_ik);
            qsa_index_append(index,pos,raw_ik,w.index_key_norm);
            if (pos%group==group-1)
                finite(index.pools.subspan(pos/group*qsa_index_width,qsa_index_width));
            groups=qsa_index_select(index.pools,pos,raw_iq,w.index_query_norm,
                                    scratch.selected,scratch.candidates
#ifdef AE_QWEN_OBSERVE
                                    ,{},capture?&cutoff:nullptr,replay?&replay_bank:nullptr
#endif
                                    );
        }
#ifdef AE_QWEN_OBSERVE
        if (capture) probe.capture(probe.context,pos,groups,cutoff);
        if (replay) probe.replay(probe.context,pos,replay_q,
            index.pools.first(replay_scores.size()*qsa_index_width),replay_scores);
#endif
        const GqaRow row{pos,groups};
        auto result=out.subspan(r*qwen_qsa_output,qwen_qsa_output);
        if (scratch.mode==GqaHostMode::scalar)
            gqa_attention(qwen_qsa_shape,{state.keys,state.values},std::span(&row,1),q,result,scratch.attention);
        else
            gqa_attention_host(qwen_qsa_shape,{state.keys,state.values},std::span(&row,1),q,result,
                               {scratch.attention.slots,scratch.attention.scores},
                               *scratch.workers,scratch.crew,scratch.mode);
    }
    // Completed pools newly appended by this call begin strictly after the
    // old committed group prefix. Only the live tail requires a private copy.
    if (indexed) std::copy_n(tail.begin(),end%group*qsa_index_width,state.index.tail.begin());
    state.position=end;
}
} // namespace ae::cpu
