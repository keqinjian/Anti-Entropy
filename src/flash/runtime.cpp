#include "runtime_state.hpp"
#include "execution/engine.hpp"
#include "execution/json_filter.hpp"
#include "chat.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ae::flash {
bool matches(const Model& model) {
    if (model.parts.empty()) return false;
    const auto& meta=model.parts.front().meta;
    auto is=[&](const char* name,const char* value) {
        const auto it=meta.find(name);
        return it!=meta.end() && it->second==value;
    };
    return is("general.architecture","qwen4exp") && is("qwen4exp.expert_count","512") &&
           is("qwen4exp.embedding_length","2560");
}

CheckpointCapacity checkpoint_capacity(const qwen::Plan& p) {
    if (!p.flash_checkpoint_bytes) return {};
    auto bytes=[&](unsigned length) {
        return detail::checkpoint_bytes(p,length);
    };
    unsigned lo=0,hi=p.context;
    while (lo<hi) {
        const unsigned mid=(lo+hi+1)/2;
        if (bytes(mid)<=p.flash_checkpoint_bytes) lo=mid;
        else hi=mid-1;
    }
    return {bytes(p.context),lo};
}

void Runtime::Impl::configure(const qwen::Request& r,const qwen::Callbacks& cb) {
    if (!fixed) {
        const bool replace_draft=r.flash_draft!=draft_path;
        std::unique_ptr<detail::DraftPack> next_draft;
#ifdef AE_CUDA
        if (replace_draft && !r.flash_draft.empty())
            next_draft=std::make_unique<detail::DraftPack>(r.flash_draft);
#endif
        auto next=detail::plan(model,host,limits,r,prior ? &*prior : nullptr,
                               replace_draft ? next_draft.get() : draft.get());
        // A smaller tile on the same stages is a view of the live
        // allocation. Keep the original resident slots and state.
        const bool compatible=backbone && !replace_draft && layout.mtp==next.mtp &&
            layout.context==next.context && ple_source==r.ple_source &&
            layout.sgemm==next.sgemm && layout.matmul==next.matmul && layout.prefix_cache==next.prefix_cache &&
            layout.flash_prefill_split==next.flash_prefill_split && layout.goal==next.goal &&
            layout.ple_cache_bytes==next.ple_cache_bytes &&
            layout.kv_half_layers==next.kv_half_layers && layout.kv_i8_layers==next.kv_i8_layers &&
            layout.kv_prefix8==next.kv_prefix8 && layout.kv_prefix16==next.kv_prefix16 &&
            layout.graph==next.graph &&
            layout.codec_policy==next.codec_policy && layout.handoff==next.handoff &&
            layout.flash_parallel_decode==next.flash_parallel_decode &&
            layout.flash_turn_cache==next.flash_turn_cache && layout.flash_ahead==next.flash_ahead &&
            checkpoint_limit==r.flash_checkpoint_bytes &&
            (reserved_window==next.window || (layout.prefix_cache && next.window<reserved_window)) &&
            bool(layout.prefill_buffer_bytes)==bool(next.prefill_buffer_bytes) &&
            std::ranges::equal(layout.stages,next.stages,{},&qwen::StageInfo::end,&qwen::StageInfo::end);
        if (compatible) {
            layout.window=next.window;
            layout.adaptive_mtp=next.adaptive_mtp;
            layout.mtp_cost=next.mtp_cost;
            layout.ple_mapping_bytes=next.ple_mapping_bytes;
        } else {
            backbone.reset();
            if (replace_draft) {
                draft_path=r.flash_draft;
                draft=std::move(next_draft);
            }
            buffer.reset();
            clear_marks();
            parked={};
            reserved_window=next.window;
            ple_source=r.ple_source;
            checkpoint_limit=r.flash_checkpoint_bytes;
            layout=std::move(next);
        }
    }
    if (cb.on_plan) cb.on_plan(layout);
}

#ifdef AE_CUDA
// Marks reuse the live KV prefix, never a parked or suspended account.
// Allocate up to eight cuts from the unused end of the checkpoint budget.
std::span<detail::PrefixMark> Runtime::Impl::prepare_marks(unsigned cached,unsigned total,unsigned step) {
    const auto fresh=total-cached;
    if (!layout.flash_checkpoint_bytes || suspended.bytes || !layout.graph ||
        layout.stages.front().end<2) return {};
    const auto stride=mark_stride();
    const auto slots=unsigned(std::min<std::size_t>(8,(layout.flash_checkpoint_bytes-parked.bytes)/stride));
    auto add=[&](unsigned position) {
        auto* at=mark_slot(marks.size(),stride);
        marks.push_back({position,at,at});
    };
    if (fresh<1032u) {
        // A sampled reply need not round-trip through BPE. On a live
        // continuation keep the new prompt end without splitting its tile.
        // A fork already has a cut at cached. A parked restore has none.
        if (!layout.flash_turn_cache || marks.empty() || marks.back().position>=cached) return {};
        const auto room=std::min<std::size_t>(slots,snapshot_bytes(total)/stride);
        if (room<2 || marks.size()>room) return {};
        if (marks.size()==room) marks.pop_back(); // Keep the earliest shared cut.
        add(total);
        return std::span(marks).last(1);
    }
    // A changed assistant header often differs only at the last newline.
    // Optionally split the last tile on a draft-panel boundary. Keep
    // at least 32 rows for the same precision class of dense projection.
    const unsigned tail=fresh%step;
    const auto split=turn_tail(layout,fresh,step);
    const auto extra=split!=0;
    const auto tiles=(fresh-8)/step+unsigned(extra);
    if (!tiles || (!extra && tiles*step<1024)) return {};
    auto boundary=[&](unsigned tile) {
        return extra && tile==tiles ? total-tail+split : cached+tile*step;
    };
    const auto count=std::min({slots,tiles,std::max(1u,(boundary(tiles)-cached+4095)/4096)});
    if (!count) return {};
    if (!buffer) buffer=std::make_unique_for_overwrite<std::byte[]>(layout.flash_checkpoint_bytes);
    // Preserve earlier shared boundaries when extending an existing branch.
    const auto keep=std::min(unsigned(marks.size()),slots-count);
    marks.resize(keep);
    for (unsigned i=1;i<count;++i) add(boundary(i*tiles/count));
    // A revised turn can diverge just before the split tail. Keep the
    // preceding full tile without evicting a cut or using the peer's share.
    const auto needed=keep+count+1;
    if (extra && count<tiles && needed<=slots && needed*stride<=snapshot_bytes(total)) add(boundary(tiles-1));
    add(boundary(tiles));
    return std::span(marks).subspan(keep);
}

bool Runtime::Impl::mark_reply(detail::Backbone& run,unsigned position,qwen::Completion& stats) {
    // Reply marks contain recurrence and index tails, not the live KV.
    // Compression reduces the size of an exported snapshot but does not
    // change the actual free space beside the other account's snapshot.
    const auto stride=mark_stride();
    const unsigned slot=reply_marks[0].position!=0;
    const auto index=marks.size()+slot;
    const auto room=layout.flash_checkpoint_bytes-parked.bytes;
    if ((index+1)*stride>room) return false;
    auto* data=mark_slot(index,stride);
    auto* end=run.checkpoint(data,position,detail::CheckpointOp::save,layers,{0,0,true});
    reply_marks[slot]={position,data,end};
    ++stats.flash_checkpoint.cuts;
    stats.flash_checkpoint.cut_bytes+=end-data;
    return true;
}

Runtime::Impl::Snapshot Runtime::Impl::save(detail::Backbone& run,std::span<const int> ids,unsigned depth,
                                           const Snapshot& keep,unsigned prefix,unsigned local_rows) {
    clear_marks(); // Handoffs and cross-account history have priority.
    const auto cap=layout.flash_checkpoint_bytes;
    const auto pos=unsigned(ids.size());
    const auto bytes=snapshot_bytes(pos,depth);
    if (!buffer) buffer=std::make_unique_for_overwrite<std::byte[]>(cap);
    const auto offset=keep.bytes && !keep.offset ? cap-bytes : 0;
    auto* at=buffer.get()+offset;
    std::memcpy(at,ids.data(),ids.size_bytes());
    const Snapshot result{offset,bytes,pos,depth,std::min(pos,prefix),local_rows};
    transfer(run,result,detail::CheckpointOp::save);
    return result;
}

bool Runtime::Impl::matches_parked(std::string_view user,std::span<const int> ids) const {
    const auto n=parked.position;
    return n && n<ids.size() && parked_owner==user &&
           !std::memcmp(buffer.get()+parked.offset,ids.data(),n*sizeof(int));
}

// A guest may grow or bypass the prefix cache. Before it reaches the
// parked tail, save just the additional rows it can overwrite.
void Runtime::Impl::protect(detail::Backbone& run,unsigned end) {
    if (end<=parked.saved_rows || parked.saved_rows==parked.position) return;
    auto next=parked;
    next.saved_rows=std::min(parked.position,rounded_rows(end));
    transfer(run,next,detail::CheckpointOp::save,parked.saved_rows);
    parked=next;
}

bool Runtime::Impl::park(detail::Backbone& run,Snapshot keep,unsigned end) {
    if (!can_park(keep)) return false;
    const auto size=unsigned(history.size());
    parked={};
    parked_owner=principal;
    // Only a full expert bank leaves every unused KV row untouched.
    // Round up so several short appends can share the protected prefix.
    const bool fixed_kv=layout.graph && layout.resident==layers && layout.slots==experts;
    const auto prefix=end && fixed_kv ? rounded_rows(end) : size;
    parked=save(run,history,layers,keep,prefix);
    return true;
}

// A yielding worker keeps the descriptor and sampler on its own stack.
// On return another worker may already occupy the opposite end.
void Runtime::Impl::handoff(std::unique_ptr<detail::Backbone>& active,std::span<const int> ids,unsigned depth,
                            const qwen::Callbacks& cb,qwen::Completion& stats,const detail::Pause& offer,
                            unsigned visitor_rows) {
    const auto start=Clock::now();
    const auto pos=unsigned(ids.size());
    auto& cp=stats.flash_checkpoint;
    if (suspended.bytes || snapshot_bytes(pos,depth)>layout.flash_checkpoint_bytes-parked.bytes)
        parked={};
    else protect(*active,layout.context); // The borrowing job has no known end yet.
    const auto peer=suspended;
    const auto local=visitor_rows && active->fits_visitor(visitor_rows,pos) ? visitor_rows : 0u;
    auto own=save(*active,ids,depth,peer.bytes ? peer : parked,~0u,local);
    if (!cp.bytes) {
        cp.position=pos;
        cp.completed_layers=depth;
        cp.committed_tokens=depth==layers ? pos : 0;
        cp.bytes=own.bytes;
    }
    cp.saved_bytes+=own.bytes;
    cp.save_ms+=elapsed(start);
    for (;;) {
        if (stats.generated.empty()) ++cp.prefill_pauses;
        else ++cp.decode_pauses;
        backbone=std::move(active);
        suspended=own;
        const auto queued=Clock::now();
        try { cb.yield(); }
        catch (...) {
            if (suspended.offset==own.offset) suspended=peer;
            throw;
        }
        const auto wait=elapsed(queued);
        stats.scheduler_ms+=wait;
        cp.max_wait_ms=std::max(cp.max_wait_ms,wait);
        active=std::move(backbone);
        if (suspended.offset==own.offset) {
            own.local_rows=suspended.local_rows;
            suspended={};
        }
        if (visitor_rows && !active) throw std::runtime_error("Flash visitor lost the resident peer");
        if (cb.cancelled && cb.cancelled()) {
            stats.reason="cancelled";
            return;
        }
        const auto resume_start=Clock::now();
        if (!active) active=std::make_unique<detail::Backbone>(model,limits.cores,layout,draft.get());
        // A queued guest can use the live prefix. Otherwise check again
        // after parking it for tool results that arrived during the copy.
        if (!suspended.bytes) {
            auto reoffer=[&] {
                return offer && cp.prefill_pauses<cb.flash_prefill_pauses && offer(pos,depth);
            };
            const bool ready=reoffer();
            // Preserve the old eviction decision even when skipping the copy.
            const bool replace=ready ? can_park(own) : park(*active,own);
            if (ready || (replace && reoffer())) {
                if (replace) parked={};
                cp.restore_ms+=elapsed(resume_start);
                continue;
            }
        }
        transfer(*active,own,detail::CheckpointOp::restore);
        cp.restored_bytes+=own.bytes;
        cp.restore_ms+=elapsed(resume_start);
        break;
    }
    history.clear();
    principal.clear();
    stats.reason.clear();
}
#endif

unsigned Runtime::Impl::resume(detail::Backbone& run,std::string_view user,std::span<const int> ids,
                               unsigned end,qwen::Completion& stats) {
    auto& common=stats.history_common_tokens;
    const auto pos=unsigned(history.size());
    if (principal==user)
        common=unsigned(std::ranges::mismatch(history,ids).in1-history.begin());
    const auto live=common==pos && pos<ids.size() ? pos : 0u;
#ifdef AE_CUDA
    if (layout.flash_checkpoint_bytes) {
        const auto saved=parked.position;
        while (!marks.empty() && (marks.back().position>common || marks.back().position>=ids.size()))
            marks.pop_back();
        auto mark=marks.empty() ? detail::PrefixMark{} : marks.back();
        for (const auto& reply:reply_marks)
            if (reply.position>mark.position && reply.position<=common && reply.position<ids.size())
                mark=reply;
        const auto fork=mark.position;
        if (saved>std::max(live,fork) && matches_parked(user,ids)) {
            clear_marks();
            const auto incoming=parked;
            parked={};
            if (!suspended.bytes) park(run,incoming,end);
            transfer(run,incoming,detail::CheckpointOp::restore);
            common=saved;
            return saved;
        }
        if (!live && fork) {
            run.checkpoint(mark.data,fork,detail::CheckpointOp::restore,layers,{0,0,true});
            stats.flash_checkpoint.rewind_bytes=mark.next-mark.data;
            return fork;
        }
        if (!live) {
            clear_marks();
            if (!suspended.bytes) park(run,{},end);
        }
    }
#endif
    return live;
}

std::vector<int> Runtime::Impl::encode(const qwen::Request& request) {
    if ((!request.messages.empty() && !request.prompt.empty()) ||
        ((!request.tools.empty() || !request.messages.empty()) && (request.plain || !request.ids.empty())))
        throw std::invalid_argument("Flash messages and tools require chat input");
    std::lock_guard lock(encode_mutex);
    if (!tokenizer_) tokenizer_=std::make_unique<qwen::Tokenizer>(model.parts.front());
    const auto& tokenizer=*tokenizer_;
    auto ids=!request.ids.empty() ? request.ids :
             request.plain ? tokenizer.encode(request.prompt) : detail::chat(tokenizer,request);
    if (tokenizer.size()!=detail::vocabulary ||
        std::ranges::any_of(ids,[&](int id){return id<0 || id>=tokenizer.size();}))
        throw std::invalid_argument("unexpected Flash vocabulary or token id");
    return ids;
}

Runtime::Runtime(const Model& m,const Host& h,const Limits& l,const Profile* prior)
    :impl_(std::make_unique<Impl>(m,h,l)) {
    if (prior) impl_->prior=*prior;
}
Runtime::Runtime(const Model& m,const Host& h,const Limits& l,const qwen::Request& r,
                 const qwen::Callbacks& cb,const Profile* prior)
    :Runtime(m,h,l,prior) {
    auto& state=*impl_;
    state.configure(r,cb);
    state.fixed=true;
    state.cpu_sampling=r.cpu_sampling;
    state.tokenizer_=std::make_unique<qwen::Tokenizer>(m.parts.front());
    state.backbone=std::make_unique<detail::Backbone>(m,l.cores,state.layout,state.draft.get());
}
Runtime::~Runtime()=default;

void Runtime::clear_history() {
    impl_->history.clear();
    impl_->principal.clear();
    impl_->clear_marks();
    impl_->parked={};
    impl_->parked_owner.clear();
    if (!impl_->suspended.bytes) impl_->buffer.reset();
}

std::size_t Runtime::input_tokens(const qwen::Request& request) const {
    return impl_->encode(request).size();
}

qwen::Completion Runtime::run(const qwen::Request& request,const qwen::Callbacks& cb,Profile* profile,
                              bool trace_pairs,const Duet* dispatch) {
    const auto started=Clock::now();
    auto& state=*impl_;
    state.configure(request,cb);
    const auto& layout=state.layout;
    if (profile) *profile={};
    if (request.plan_only) return {};
    const bool greedy_request=!request.sampling.temperature || request.sampling.top_k==1;
    const bool paired=layout.mtp && (!cb.on_sample || trace_pairs);
    auto ids=state.encode(request);
    const auto& tokenizer=*state.tokenizer_;
    qwen::check_context(ids.size(),request.max_tokens,layout.context);
    if (cb.on_input) cb.on_input(ids);
    qwen::JsonFilter grammar(tokenizer,request);
    Sampler sampler(request.sampling,grammar.active());
    qwen::Completion stats;
    stats.prompt_tokens=unsigned(ids.size());
#ifdef AE_CUDA
    // The actual visitor is now known. The owner is still live, so widen
    // the scratch view only after copying its state to the reserved RAM.
    if (auto& held=state.suspended; held.local_rows && ids.size()>held.local_rows) {
        if (!state.backbone || !state.backbone->fits_visitor(unsigned(ids.size())))
            throw std::invalid_argument("Flash visitor exceeds peer scratch");
        auto host=held;
        host.local_rows=0;
        state.transfer(*state.backbone,host,detail::CheckpointOp::save);
        held=host;
    }
#endif
    // A failed upload must not put a half-filled expert cache back in
    // circulation. Return the backbone to the runtime on normal exit.
    auto backbone=std::move(state.backbone);
    const bool cache=layout.prefix_cache && !request.principal.empty();
#ifdef AE_CUDA
    const bool candidate=dispatch && !state.suspended.bytes;
    size_t next_join=1;
#endif
    if (!backbone) {
        // A failed request can destroy the original allocation. Marks point into its KV.
        state.clear_marks();
        if (state.parked.saved_rows<state.parked.position) state.parked={};
        backbone=std::make_unique<detail::Backbone>(state.model,state.limits.cores,layout,state.draft.get());
    } else {
        // Include the uncommitted second row of a rejected proposal.
        const auto end=unsigned(ids.size())+request.max_tokens+1;
        if (cache) stats.cached_tokens=state.resume(*backbone,request.principal,ids,end,stats);
#ifdef AE_CUDA
        state.protect(*backbone,end);
#endif
        if (!stats.cached_tokens) backbone->reset();
    }
    state.history.clear();
    state.principal.clear();
    state.reply_marks={};
    if (profile) {
        profile->context=layout.context;
        profile->window=layout.window;
        profile->prompt=stats.prompt_tokens;
        profile->sgemm=layout.sgemm;
        profile->matmul=layout.matmul;
        for (const auto& stage:layout.stages) profile->stages.push_back({stage});
    }
    stats.load_ms=elapsed(started);
    auto prompt_start=Clock::now(),decode_start=prompt_start;
    detail::Pause pause;
    // Keep both pipeline stages busy on medium prompts. The plan's window
    // remains the allocation limit and a resumed request keeps its tile grid.
    const auto duet_budget=dispatch || cb.flash_duet_window ? request.max_tokens : 0u;
    const unsigned step=stats.cached_tokens || profile ? layout.window :
                        cold_window(layout,stats.prompt_tokens,duet_budget);
    stats.prefill_relay.window=step;
    std::span<detail::PrefixMark> marks;
    const bool device=!layout.stages.empty() && !cb.on_sample && !state.cpu_sampling && !request.cpu_sampling &&
                      !grammar.active();
    const bool greedy=device && greedy_request && layout.graph;
#ifdef AE_CUDA
    if (cache) marks=state.prepare_marks(stats.cached_tokens,stats.prompt_tokens,step);
    unsigned cursor=0,completed=0;
    const bool cooperative=state.fixed && cache && layout.flash_checkpoint_bytes && cb.yield;
    const bool probe=candidate && greedy && !profile && !stats.cached_tokens;
    std::optional<qwen::Request> waiting;
    bool insert=false;
    if (cooperative && !state.suspended.bytes && cb.flash_prefill_pauses && (cb.should_pause || cb.should_pause_layer))
        pause=[&](unsigned pos,unsigned depth) {
            if (!state.fits(pos,depth)) return false;
            const bool selected=depth==layers ? cb.should_pause && cb.should_pause(pos)
                                               : cb.should_pause_layer && cb.should_pause_layer(depth,pos);
            // Preserve the ordinary short/tool visitor's priority. A duet
            // can borrow only a cold first tile, after PLE has retired.
            if (!selected && probe && !waiting && depth<layers && !stats.flash_checkpoint.prefill_pauses) {
                waiting=dispatch->partner();
                insert=waiting.has_value();
            }
            if (!selected && !insert) return false;
            cursor=pos;
            completed=depth;
            return true;
        };
#endif
    detail::TargetRows targets;
    const auto k=request.sampling.top_k;
    if (device && !greedy_request && k && k<=rank_limit) targets.keep=k+1;
    const auto ranked=targets.prefix(0);
    auto scores=backbone->prefill(ids,step,stats,cb,profile,pause,ranked,marks);
#ifdef AE_CUDA
    auto join=[&](Clock::time_point start,int token,unsigned depth=0) {
        if (!waiting) waiting=dispatch->partner();
        if (!waiting) return false;
        Lead lead{*dispatch,backbone,stats,ids,sampler,targets,*waiting,start,token,depth};
        try {
            pair({&request,&*waiting},{&cb,&dispatch->peer},nullptr,&lead);
        } catch (const std::invalid_argument&) {
            if (lead.claimed) throw;
        }
        // The server remembers its last offer. Keep a declined early
        // candidate for normal admission after the first sampled token.
        if (!depth) waiting.reset();
        return lead.claimed;
    };
    if (insert && stats.reason=="paused") {
        stats.reason.clear();
        if (join(prompt_start,-1,completed)) return {};
        insert=false;
        backbone->resume_front(completed);
        scores=backbone->prefill(ids,step,stats,cb,profile,pause,ranked,marks);
    }
#endif
    if (stats.reason.empty()) {
        stats.flash_checkpoint.cuts=unsigned(marks.size());
        for (const auto& mark:marks) stats.flash_checkpoint.cut_bytes+=mark.next-mark.data;
    }
#ifdef AE_CUDA
    while (stats.reason=="paused") {
        if (cb.cancelled && cb.cancelled()) { stats.reason="cancelled"; break; }
        state.handoff(backbone,std::span(ids).first(cursor),completed,cb,stats,pause);
        if (!stats.reason.empty()) break;
        if (stats.flash_checkpoint.prefill_pauses>=cb.flash_prefill_pauses) pause={};
        scores=backbone->prefill(ids,step,stats,cb,profile,pause,ranked);
    }
#endif
    stats.expert_prefill=stats.expert_bytes;
    stats.prompt_ms=elapsed(prompt_start)-stats.scheduler_ms;
    int pending=-1;
    std::span<const float> traced;
#ifdef AE_CUDA
    const bool solo=stats.reason.empty() && !dispatch && !profile && !state.suspended.bytes;
    // A first-turn answer can also retokenize differently in the follow-up.
    const bool cuts=solo && cache && layout.flash_turn_cache && !state.marks.empty() && !request.messages.empty();
    // A cold prefix may end a partial tile. Keep its first 64 answer
    // tokens before advancing the rolling cut on the usual schedule.
    unsigned next_reply=cuts ? (stats.cached_tokens ? 192u : 64u) : 0u;
    if (paired && !targets.keep && !(device && greedy_request)) {
        if (device && solo && backbone->can_draw()) targets.draw=request.sampling;
        else targets.full.resize(2*detail::vocabulary);
    }
    // Auto can spend its one proposal on a target-guided vocabulary.
    // Decide per request so changing depth policy needs no graph reload.
    // A bonus is already verified, but its own token has not been consumed.
    int proposed=-1,second_proposal=-1,bonus=-1;
    // A ranked row holds all top-k choices and a guard. A wider draw
    // uses the full vocabulary on the device. Neither advances RNG on a miss.
    const bool sampled=solo && (targets.keep || targets.draw.temperature);
    const bool preview=layout.flash_ahead && solo && (greedy || sampled);
    // Three-row device sampling also works without a front-stage forecast.
    // Keep CPU traces at two rows and auto on its calibrated policy.
    const bool extend=layout.mtp==2 && (greedy || preview || (sampled && !layout.adaptive_mtp));
    // A forecast can replace RT work only under the adaptive policy.
    // Explicit depth and price-aware policies retain their own decision.
    const bool promote=preview && layout.adaptive_mtp && !layout.mtp_cost;
    const float floor=promote ? .04f : .4f;
    if (preview) {
        backbone->set_preview(true,floor);
        stats.flash_ahead.depth=detail::Accelerator::preview_layers;
        stats.flash_ahead.initial=promote ? stats.flash_ahead.depth : detail::Accelerator::preview_gate;
    }
#endif
    while (stats.reason.empty()) {
        // Flash has no grammar filter. k+1 scores always prove the distribution.
        const auto token=pending>=0 ? pending :
                         ranked.empty() ? sampler.sample(scores) : sampler.try_ranked(ranked).value();
#ifdef AE_CUDA
        pending=-1;
        if (proposed>=0) {
            stats.accepted+=token==proposed;
            proposed=token==proposed ? second_proposal : -1;
            second_proposal=-1;
        }
#endif
        if (cb.on_sample) {
            cb.on_sample(traced.empty() ? std::span<const float>(scores) : traced,token);
            traced={};
        }
        if (stats.generated.empty()) {
            stats.first_ms=elapsed(prompt_start);
            decode_start=Clock::now();
        }
        stats.generated.push_back(token);
        if (tokenizer.is_stop(token)) { stats.reason="stop"; break; }
        if (cb.emit) cb.emit(tokenizer.decode(token));
        if (stats.generated.size()==request.max_tokens) { stats.reason="length"; break; }
#ifdef AE_CUDA
        // Join only with one sampled, unconsumed token. When verification
        // also produced a bonus, emit that first. Accepted pairs can skip
        // an exact multiple of the polling interval.
        if (candidate && bonus<0 && stats.generated.size()>=next_join && !stats.flash_checkpoint.prefill_pauses) {
            next_join=stats.generated.size()+8;
            if (join(decode_start,token)) return {};
        }
        // Only materialized IDs enter the checkpoint. A pending token or
        // verified bonus stays on this worker until it owns the slot again.
        if (cooperative && cb.should_pause_decode && state.fits(unsigned(ids.size()),layers) &&
            cb.should_pause_decode(unsigned(stats.generated.size()))) {
            if (cb.cancelled && cb.cancelled()) { stats.reason="cancelled"; break; }
            std::vector<float>{}.swap(scores);
            if (preview) backbone->set_preview(false);
            state.handoff(backbone,ids,layers,cb,stats);
            if (!stats.reason.empty()) break;
            if (preview) backbone->set_preview(true,floor);
        }
        // Wait for the verified bonus to reach the client and for any useful
        // front forecast to retire. The sampled token is still outside ids.
        if (next_reply && bonus<0 && ids.size()-stats.prompt_tokens>=next_reply &&
            (!preview || backbone->preview_drafts(token)[0].token<0)) {
            if (preview) backbone->discard_preview();
            next_reply=!state.marks.empty() && state.mark_reply(*backbone,unsigned(ids.size()),stats)
                       ? std::max(384u,2*next_reply) : 0;
        }
        if (layout.mtp) {
            if (cb.cancelled && cb.cancelled()) { stats.reason="cancelled"; break; }
            if (bonus>=0) {
                pending=bonus;
                bonus=targets.third;
                targets.third=-1;
                if (cb.on_sample) traced=targets.logits(1);
                continue;
            }
            const auto started_draft=layout.adaptive_mtp ? Clock::now() : Clock::time_point{};
            // The preceding verification covered the next input, never its
            // two successors. Offer them to the target like ordinary RT picks.
            const auto ahead=promote ? backbone->preview_drafts(token) : std::array<detail::DraftPick,2>{};
            const bool promoted=ahead[0].token>=0 && ahead[1].token>=0 &&
                                !tokenizer.is_stop(ahead[0].token) && !tokenizer.is_stop(ahead[1].token);
            const auto pick=promoted ? ahead[0] : backbone->draft(token,extend && layout.adaptive_mtp);
            proposed=pick.token;
            ++stats.drafted;
            ++stats.proposed;
            // Tracing, a final output slot and stop proposals need one
            // target token. The draft step still advances its own history.
            if (paired && stats.generated.size()+1<request.max_tokens && !tokenizer.is_stop(proposed)) {
                const auto cursor=ids.size();
                ids.push_back(token);
                ids.push_back(proposed);
                draft::PrefixConfidence confidence;
                if (pick.upper>=0) confidence.append(pick.upper,0,0);
                const bool follow=extend && (promoted || pick.extend()) && stats.generated.size()+2<request.max_tokens &&
                                  (!layout.mtp_cost || stats.draft_cost.extend(1,confidence));
                float bound=promoted ? ahead[1].upper : 1;
                if (follow) {
                    const int next=promoted ? ahead[1].token : backbone->draft_follow(proposed,preview ? &bound : nullptr);
                    ++stats.drafted;
                    if (!tokenizer.is_stop(next)) {
                        second_proposal=next;
                        ids.push_back(next);
                        ++stats.proposed;
                    }
                }
                // A stop on the second guess has already moved the RT
                // state past the pair. Only forecast from its true end.
                const bool try_next=preview && (second_proposal>=0 || (promote && !follow)) &&
                                    ids.size()+3<=layout.context &&
                                    stats.generated.size()+(ids.size()-cursor)+2<request.max_tokens;
                const auto pair=backbone->verify(ids,stats,cb,targets,sampler,profile,
                                                 try_next ? confidence.score*bound : 0,promoted);
                if (!stats.reason.empty()) break;
                stats.note_verification(unsigned(ids.size()-cursor));
                if (pick.upper>=0) {
                    // The shadow path returned this second bound with its
                    // token. A stop was drafted but never sent to the target.
                    if (preview && follow && bound>=0) confidence.append(bound,0,0);
                    stats.confidence.record(confidence,1u+(second_proposal>=0),
                                            unsigned(pair.first==proposed)+unsigned(targets.third>=0));
                }
                pending=pair.first;
                bonus=pair.second;
                if (cb.on_sample) traced=targets.logits(0);
                if (second_proposal>=0) stats.flash_triple.add(bonus,targets.third);
                if (layout.adaptive_mtp)
                    stats.draft_cost.record(1u+follow,1u+(second_proposal>=0),unsigned(bonus>=0)+unsigned(targets.third>=0),
                                            elapsed(started_draft),confidence);
                ids.resize(cursor+1+unsigned(bonus>=0)+unsigned(targets.third>=0));
                if (preview && cb.cancelled && cb.cancelled()) { stats.reason="cancelled"; break; }
                continue;
            }
        }
        if (preview) backbone->discard_preview();
#endif
        ids.push_back(token);
        scores=backbone->forward(ids,1,true,stats,cb,profile,{},greedy ? &pending : nullptr,ranked);
    }
#ifdef AE_CUDA
    if (preview && backbone) backbone->set_preview(false);
#endif
    if (stats.generated.size()>1) stats.decode_ms=elapsed(decode_start);
    // The final write can disconnect the client without another GPU step.
    if (cb.cancelled && cb.cancelled()) stats.reason="cancelled";
    if (profile && stats.reason=="cancelled") *profile={};
    // ids contains only tokens that actually ran through all layers. The
    // final sampled token (including a stop) belongs to the next suffix.
    if (cache && stats.reason!="cancelled") {
        state.history.assign(ids.begin(),ids.end());
        state.principal=request.principal;
        // The queue still owns this run until cancellation and tool validation
        // settle. A parked conversation belongs to a different completed turn.
        if (state.fixed && cb.discard_flash_prefix)
            *cb.discard_flash_prefix=[s=&state]() noexcept {
                s->history.clear();
                s->principal.clear();
                s->clear_marks();
            };
    } else state.clear_marks(); // No live owner for these cuts, possibly only partially written.
    state.backbone=std::move(backbone);
    return stats;
}

qwen::Completion generate(const Model& model,const Host& host,const Limits& limits,
                          const qwen::Request& request,const qwen::Callbacks& cb) {
    return Runtime(model,host,limits).run(request,cb);
}
} // namespace ae::flash
