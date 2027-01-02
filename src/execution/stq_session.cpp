#include "execution/stq_session.hpp"
#include "execution/stq_input.hpp"
#include "execution/json_filter.hpp"
#include "execution/qwen_io.hpp"
#include "execution/qwen_verify.hpp"
#include "execution/target_draws.hpp"
#include "model/stq.hpp"
#include <chrono>

namespace ae::stq {
namespace {
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
} // namespace

Session::Session(const Container& f,int ctx,int chunk)
    :file(f),context(ctx),window(chunk),tok(stq::tokenizer(f)),target(f,ctx,chunk) {}

size_t Session::input_tokens(const qwen::Request& r) const {
    return qwen::encode(tok,r).size();
}

// Device work may run ahead. Only sample() advances the grammar and
// the sequence RNG, one accepted row at a time, including a correction.
class WindowReadout {
    Session& session;
    qwen::JsonFilter grammar;
    Sampler sampler;
    qwen::TargetDraws draws;
    const qwen::Callbacks& cb;
    const float* logits=nullptr;
    std::vector<float> scores;
    enum class Path { host, top, ranked, draws } path=Path::host;
    static constexpr int count=rank_limit+1;
public:
    WindowReadout(Session& s,const qwen::Request& r,const qwen::Callbacks& c)
        :session(s),grammar(s.tok,r),sampler(r.sampling,grammar.active()),
         draws(r.sampling,sampler,grammar.active()!=nullptr,!r.cpu_sampling && !c.on_sample),cb(c) {}

    void prepare(const float* rows,int n) {
        logits=rows;
        auto& stream=session.stream;
        auto* workspace=session.scratch.data();
        auto tickets=draws(n,draws.guarded);
        const void* ids;
        size_t bytes;
        if (draws.ranked || (!tickets.empty() && tickets.front().greedy())) {
            path=draws.ranked ? Path::ranked : Path::top;
            const int k=draws.ranked ? count : 1;
            ids=cuda::rank_logits(rows,qwen::vocab,k,workspace,stream,n);
            bytes=n*k*sizeof(RankedToken);
        } else if (!tickets.empty()) {
            path=Path::draws;
            auto* choices=reinterpret_cast<int*>(workspace+cuda::draw_bytes);
            for (int i=0;i<n;++i)
                cuda::sample_logits(rows+i*qwen::vocab,choices+i,qwen::vocab,tickets[i],workspace,stream);
            ids=choices;
            bytes=n*sizeof(int);
        } else return;
        cuda::check(cudaMemcpyAsync(session.top.data(),ids,bytes,cudaMemcpyDeviceToHost,stream));
        stream.wait();
    }

    int sample(int i) {
        if (path==Path::top) {
            auto item=session.top.data<RankedToken>()[i];
            if (!std::isfinite(item.logit)) throw std::runtime_error("nonfinite target logit");
            if (!draws.guarded) return item.id;
            if (grammar.allows(item.id)) {
                grammar.commit(item.id);
                return item.id;
            }
        } else if (path==Path::draws) {
            sampler.commit_draw();
            return qwen::detail::checked_id(session.top.data<int>()[i]);
        } else if (path==Path::ranked) {
            if (auto id=sampler.try_ranked({session.top.data<RankedToken>()+i*count,count})) return *id;
        }
        scores.resize(qwen::vocab);
        cuda::check(cudaMemcpyAsync(scores.data(),logits+i*qwen::vocab,qwen::vocab*sizeof(float),
                                    cudaMemcpyDeviceToHost,session.stream));
        session.stream.wait();
        int id=sampler.sample(scores);
        if (cb.on_sample) cb.on_sample(scores,id);
        return id;
    }
};

Result Session::run(const qwen::Request& r,const Verification& v,const qwen::Callbacks& cb) {
    auto ids=qwen::encode(tok,r);
    qwen::check_context(ids.size(),r.max_tokens,context);
    const int prompt=int(ids.size()),limit=int(r.max_tokens),forced=v.rows;
    if (forced && (forced<2 || forced>8)) throw std::invalid_argument("verify_rows must be 0 or 2..8");
    WindowReadout readout(*this,r,cb);
    const bool parallel=v.draft;
    const auto policy=v.backoff;
    const bool legacy=policy==Backoff::legacy;
    const bool variable=v.variable && !forced && !legacy;
    const int minimum=forced ? forced : legacy ? 8 : variable ? 2 : 4;
    const bool confidence=v.confidence && !forced && !legacy;
    Result result;
    auto& completion=result.completion;
    completion.prompt_tokens=prompt;
    completion.reason="length";
    auto& out=completion.generated;
    qwen::OutputCursor output{tok,completion,cb};
    if (cb.on_input) cb.on_input(ids);
    if (output.cancelled()) return result;

    if (parallel && !draft_model) {
        features=std::make_unique<qwen::detail::DraftTaps>("",window,true);
        draft_model=std::make_unique<draft::DFlashCuda>(file,0,true);
    }
    float* taps=parallel ? features->device_trial() : nullptr;
    draft::DraftYield yield;
    const auto digits=tok.encode("0123456789");
    draft::ColumnDraft columns(0,digits);
    auto& plan=result.plan;
    auto& schedule=result.schedule;
    auto start=Clock::now();
    using Source=Prefix::Source;
    auto resume=r.prefix_cache && principal==r.principal ? prefix.match(ids,parallel) : Prefix::Resume{};
    prefix={}; // An interrupted request cannot publish partial KV.
    if (resume.source==Source::cold) target.reset(stream);
    if (resume.source==Source::checkpoint) target.restore(stream);
    if (parallel && resume.source!=Source::live) {
        features->clear();
        draft_model->reset();
    }
    const int reused=resume.rows;
    completion.cached_tokens=reused;
    completion.history_common_tokens=resume.common_tokens;
    const float* logits=nullptr;
    for (int i=reused;i<prompt;i+=window) {
        if (output.cancelled()) { stream.wait(); return result; }
        int n=std::min(window,prompt-i);
        logits=target.forward(std::span(ids).subspan(i,n),i,i+n==prompt,stream,taps);
        if (parallel) features->accept(i+n,n,stream);
        if (cb.on_prefill) cb.on_prefill(prompt,reused,i+n);
    }
    if (r.prefix_cache && prompt>=window) target.checkpoint(stream);
    auto sample=[&](const float* row) {
        readout.prepare(row,1);
        out.push_back(readout.sample(0));
    };
    sample(logits);
    auto first=Clock::now();
    completion.prompt_ms=completion.first_ms=ms(start);
    plan.start(prompt,false);
    if (variable) plan.retry=prompt+1;
    int pos=prompt;
    while (output.flush(r.max_tokens)) {
        auto tick=Clock::now();
        int anchor=out.back(), left=limit-int(out.size());
        auto cheap=parallel && !forced && left>=8 ? columns.propose(out,7) : std::span<const int>{};
        if (cheap.empty() && (!parallel || pos<plan.retry || left<minimum)) {
            result.backoff_tokens+=plan.pauses && pos<plan.retry && left>=minimum;
            sample(target.forward({&anchor,1},pos,1,stream,taps));
            if (parallel) features->accept(pos+1,1,stream);
            plan.fallback(ms(tick),1);
            ++pos;
            continue;
        }
        std::array<int,8> trial{anchor};
        int steps=8;
        draft::DraftYield::Margins margins{};
        if (cheap.empty()) {
            auto inputs=features->device_inputs();
            int n=std::min(pos-resume.draft_end,int(inputs.size()/stride));
            auto guess=draft_model->propose(inputs.last(n*stride).data(),n,pos-n,anchor,stream);
            completion.drafted+=unsigned(guess.size());
            if (confidence) margins=draft_model->margins();
            if (forced) steps=forced;
            else if (variable && confidence) steps=yield.select(margins,schedule.width,left);
            else if (left<4) steps=left;
            else if (left<8) steps=4;
            else steps=confidence ? yield.choose(margins,schedule.width) : schedule.width.choose();
            std::copy(guess.begin(),guess.end(),trial.begin()+1);
            resume.proposed(pos);
        } else {
            std::copy(cheap.begin(),cheap.end(),trial.begin()+1);
            ++result.column_windows;
        }
        auto proposed=Clock::now();
        result.proposal_ms+=std::chrono::duration<double,std::milli>(proposed-tick).count();
        auto* pipeline=cheap.empty() ? draft_model.get() : nullptr;
        readout.prepare(target.forward(std::span(trial).first(steps),pos,steps,stream,taps,true,pipeline),steps);
        result.target_ms+=ms(proposed);
        auto verdict=Clock::now();
        const auto [kept,matches]=draft::verify_prefix(std::span(trial).first(steps),[&](int i) {
            return out.emplace_back(readout.sample(i));
        },[&](int id) { return tok.is_stop(id); });
        completion.note_verification(steps);
        completion.proposed+=steps-1;
        completion.accepted+=matches;
        if (!cheap.empty()) {
            ++completion.lookup_batches;
            completion.lookup_proposed+=steps-1;
            completion.lookup_accepted+=matches;
        }
        target.settle(pos,std::span(trial).first(kept),stream);
        if (cheap.empty()) draft_model->accept(kept);
        features->accept(pos+kept,kept,stream);
        stream.wait();
        result.commit_ms+=ms(verdict);
        if (cheap.empty()) {
            // The scheduler prices visible hits only, excluding EOS.
            const int hits=std::min(matches,kept-1);
            if (steps<=4) ++result.short_windows;
            if (confidence) yield.observe(margins,hits,steps);
            const double elapsed=ms(tick);
            schedule.observe(plan,pos,hits,kept,elapsed,steps,policy);
        }
        else columns.observe(std::span(out).first(pos-prompt+1),std::span(trial).first(kept));
        pos+=kept;
    }
    completion.decode_ms=ms(first);
    result.draft_reused=resume.draft_reused;
    if (r.prefix_cache && completion.reason!="cancelled") {
        // The last sampled token (possibly EOS) has not been consumed.
        ids.insert(ids.end(),out.begin(),out.begin()+(pos-prompt));
        principal=r.principal;
        prefix.history=std::move(ids);
        if (prompt>=window) prefix.checkpoint=prompt;
        if (parallel) prefix.draft_end=resume.draft_end;
    }
    return result;
}
} // namespace ae::stq
