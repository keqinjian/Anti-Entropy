#include "runtime_state.hpp"
#include "execution/engine.hpp"
#include "execution/boost_options.hpp"
#include "execution/json_filter.hpp"

#include <algorithm>
#include <cstring>

namespace ae::flash {
namespace {
std::string_view ineligible(const qwen::Plan& p,unsigned cores) {
    if (p.stages.size()!=2 || p.stages[0].end<2) return "requires two GPU stages";
    if (p.resident!=layers || p.slots!=experts) return "requires all experts resident";
    if (!p.graph || !p.mtp) return "requires the RT graph with MTP";
    if (cores<2) return "requires two CPU cores";
    if (!p.flash_checkpoint_bytes) return "requires the turn cache";
    return {};
}

bool survivor_preview(const qwen::Plan& p) {
    return p.flash_packed_experts && p.mtp==2 && !p.mtp_cost;
}

// Both samplers, generated IDs, a PLE ring, two residuals and undo cells.
std::uint64_t duet_host(const qwen::Plan& p) {
    const auto preview=survivor_preview(p) ? p.context*sizeof(int)+6*4*width*sizeof(float) : 0;
    return 2*detail::vocabulary*16+2*p.context*sizeof(int)+(11+4*p.mtp)*4*width*sizeof(float)+preview;
}

bool room(const qwen::Plan& p,std::uint64_t available) {
    return p.workspace+p.host_weights+duet_host(p)<=available;
}
} // namespace

DuetPlan duet_plan(const qwen::Plan& p,unsigned cores,std::uint64_t available) {
    if (auto reason=ineligible(p,cores); !reason.empty()) return {.reason=reason};
    if (!room(p,available)) return {.reason="insufficient host RAM for the second request"};
    // Minimum HTTP framing for a user turn and an assistant opening,
    // followed by at least two output slots. Plain token replay is separate.
    constexpr unsigned framing=10;
    const auto first=detail::checkpoint_bytes(p.context,framing+2,layers,true);
    auto fits=[&](unsigned tokens,unsigned prompt) {
        return first+detail::checkpoint_bytes(p.context,tokens,layers,true)<=p.flash_checkpoint_bytes &&
               detail::Accelerator::can_pair(p,tokens,prompt);
    };
    auto maximum=[](unsigned hi,const auto& accepts) {
        unsigned lo=0;
        while (lo<hi) {
            const auto mid=(lo+hi+1)/2;
            if (accepts(mid)) lo=mid;
            else hi=mid-1;
        }
        return lo;
    };
    const auto tokens=maximum(p.context,[&](unsigned n) { return fits(n,framing); });
    if (tokens<framing+2) return {.reason="insufficient checkpoint or GPU scratch space"};
    const auto prompt=maximum(tokens-2,[&](unsigned n) {
        return fits(n+2,std::min(n,cold_window(p,n,2)));
    });
    if (prompt<framing) return {.reason="insufficient scratch space for the second prompt"};
    return {duet_host(p),tokens,prompt};
}

std::array<qwen::Completion,2> Runtime::run_duet(const std::array<qwen::Request,2>& requests,
                                                const std::array<qwen::Callbacks,2>& callbacks,DuetUsage* usage) {
    return pair({&requests[0],&requests[1]},{&callbacks[0],&callbacks[1]},usage,nullptr);
}

std::array<qwen::Completion,2> Runtime::pair(std::array<const qwen::Request*,2> requests,
                                           std::array<const qwen::Callbacks*,2> callbacks,
                                           DuetUsage* usage,Lead* lead) {
    qwen::detail::require_default_boost_options(*requests[0]);
    qwen::detail::require_default_boost_options(*requests[1]);
    if (requests[0]->cpu_int8 || requests[1]->cpu_int8)
        throw std::invalid_argument("CPU INT8 cannot run in a Flash duet");
    auto& state=*impl_;
    const auto& layout=state.layout;
    auto& source=lead ? lead->backbone : state.backbone;
    if (!state.fixed || !source || !ineligible(layout,state.limits.cores).empty() || state.suspended.bytes ||
        !state.history.empty() || (!lead && (state.buffer || !state.marks.empty())))
        throw std::invalid_argument("Flash duet requires an available resident two-GPU RT graph");
    if (lead && !room(layout,std::min(state.host.free_ram,state.limits.ram))) return {};
    const auto stride=detail::checkpoint_bytes(layout.context,3,layers,true,true);
    const auto& tokenizer=*state.tokenizer_;
    auto start=Clock::now();
    struct Lane {
        qwen::JsonFilter filter;
        Sampler sampler;
        detail::DuetStep step;
        std::vector<int> ids;
        int proposal=-1;
        float score=0;
        Clock::time_point first;
        Lane(const qwen::Tokenizer& t,const qwen::Request& r):filter(t,r),sampler(r.sampling,filter.active()) {}
    };
    std::optional<Lane> lanes[2];
    std::array<qwen::Completion,2> output;
    auto setup=[&](unsigned i) {
        const auto& r=*requests[i];
        const auto& cb=*callbacks[i];
        auto& l=lanes[i].emplace(tokenizer,r);
        auto& tx=l.step;
        tx.lane=i;
        tx.guest=i!=0;
        tx.stats=&output[i];
        tx.sampler=&l.sampler;
        if (!i && lead) return;
        l.ids=state.encode(r);
        qwen::check_context(l.ids.size(),r.max_tokens,layout.context);
        l.ids.reserve(l.ids.size()+r.max_tokens);
        output[i].generated.reserve(r.max_tokens);
        if (cb.on_plan) cb.on_plan(layout);
        if (cb.on_input) cb.on_input(l.ids);
        tx.stats->prompt_tokens=unsigned(l.ids.size());
        tx.stats->prefill_relay.window=cold_window(layout,tx.stats->prompt_tokens,r.max_tokens);
        const auto k=r.sampling.top_k;
        const bool device=!cb.on_sample && !state.cpu_sampling && !r.cpu_sampling && !l.filter.active() &&
                          !r.sampling.host_selection();
        const bool greedy=device && (!r.sampling.temperature || k==1);
        if (device && !greedy && k && k<=rank_limit) tx.targets.keep=k+1;
        if (!greedy && !tx.targets.keep) {
            // The standalone duet audit traces every logit. HTTP callers
            // and stochastic samplers keep the ordinary pair-sized buffer.
            const bool trace_three=!lead && cb.on_sample && layout.mtp==2 &&
                                   (!r.sampling.temperature || k==1) && !l.filter.active();
            tx.targets.full.resize((trace_three ? 3 : 2)*detail::vocabulary);
        }
    };
    setup(0);
    const bool early=lead && lead->depth;
    const auto primary=lead ? state.snapshot_bytes(lead->stats.prompt_tokens+requests[0]->max_tokens) : 0;
    auto admit=[&](detail::Backbone& core,std::span<const int> live,std::span<const detail::PrefixMark> cuts) {
        const auto& r=*requests[1];
        setup(1);
        const auto ids=std::span<const int>(lanes[1]->ids);
        const auto n=output[1].prompt_tokens;
        const auto tile=std::min(n,output[1].prefill_relay.window);
        if (lead) {
            // Preserve both warm continuations and branches from the owner's marks.
            if (state.matches_parked(r.principal,ids)) return false;
            const auto cut=cuts.empty() ? live.size() : cuts.front().position;
            if (!r.principal.empty() && requests[0]->principal==r.principal && cut<ids.size() &&
                !std::memcmp(live.data(),ids.data(),cut*sizeof(int))) return false;
            const auto occupied=std::max(primary,cuts.size()*stride);
            if (occupied+state.snapshot_bytes(n+r.max_tokens)+state.parked.bytes>layout.flash_checkpoint_bytes)
                return false;
            // The last peer can still own the bound work view after a save.
            // Unbind it before changing the scratch offsets for its successor.
            if (lead->claimed) core.bind_peer(false);
        }
        unsigned owner_rows=0;
        if (early && !lead->claimed) {
            // Swap first-word order only for a substantially shorter,
            // single-window guest. Keep the owner's original tile grid.
            if (n>tile || n>lead->stats.prompt_tokens/2) return false;
            owner_rows=std::min(lead->stats.prompt_tokens,lead->stats.prefill_relay.window);
        }
        auto space=core.reserve_peer(n+r.max_tokens,tile,owner_rows);
        space.host_reserve=duet_host(layout);
        if (usage) *usage=space;
        if (lead) return lead->dispatch.claim();
        // Standalone verification borrows unused checkpoint room.
        if (layout.flash_checkpoint_bytes<space.host_reserve)
            throw std::invalid_argument("Flash duet needs unused checkpoint room");
        return true;
    };
    if (!admit(*source,lead ? std::span<const int>(lead->ids) : std::span<const int>{},state.marks)) return {};
    if (lead) {
        lead->claimed=true;
        auto& l=*lanes[0];
        l.first=lead->first;
        l.sampler=std::move(lead->sampler);
        l.ids=std::move(lead->ids);
        l.ids.reserve(lead->stats.prompt_tokens+requests[0]->max_tokens);
        l.step.targets.keep=lead->targets.keep;
        l.step.targets.full=std::move(lead->targets.full);
        output[0]=std::move(lead->stats);
        output[0].generated.reserve(requests[0]->max_tokens);
    }
    auto backbone=std::move(source);
    bool promoted=false;
    // The lead keeps its live KV. Protect every prefill cut from the
    // peer's host save, which normally invalidates the current marks.
    auto marks=std::move(state.marks);
    const auto offset=state.parked.offset ? 0 : state.parked.bytes;
    if (lead && marks.empty() && layout.flash_turn_cache && layout.prefix_cache &&
        stride<=layout.flash_checkpoint_bytes-state.parked.bytes) {
        if (!state.buffer)
            state.buffer=std::make_unique_for_overwrite<std::byte[]>(layout.flash_checkpoint_bytes);
        auto* data=state.buffer.get()+offset;
        // A late join can already include generated text.
        marks.push_back({unsigned(lanes[0]->ids.size()),data,data});
        // An interrupted owner captures this cut when the last stage
        // actually reaches it. Reserve its space before either lane retires.
        if (!early) {
            auto& prompt=marks.back();
            prompt.next=backbone->checkpoint(data,prompt.position,detail::CheckpointOp::save,layers,{0,0,true});
            ++output[0].flash_checkpoint.cuts;
            output[0].flash_checkpoint.cut_bytes+=prompt.next-data;
        }
    }
    Impl::Snapshot keep{offset,marks.size()*stride};
    const auto splits=layout.flash_duet_splits;
    const bool allow_preview=lead && survivor_preview(layout);
    bool preview=false;
    auto stop_preview=[&] {
        if (preview) backbone->set_preview(false);
        preview=false;
    };
    auto retire=[&](unsigned i) {
        if (!lanes[i] || lanes[i]->step.rows) return;
        stop_preview();
        if (!lead) { lanes[i].reset(); return; }
        auto& step=lanes[i]->step;
        auto ids=std::move(lanes[i]->ids);
        if (callbacks[i]->cancelled && callbacks[i]->cancelled()) output[i].reason="cancelled";
        const auto& user=requests[i]->principal;
        const bool cache=layout.prefix_cache && !user.empty() && output[i].reason!="cancelled";
        Impl::Snapshot saved;
        if (cache && !i) {
            backbone->set_split(step,unsigned(ids.size()),0);
            backbone->save_primary(unsigned(ids.size()));
        }
        if (cache && i && !promoted && !state.parked.bytes &&
            state.snapshot_bytes(unsigned(ids.size()))<=layout.flash_checkpoint_bytes-keep.bytes) {
            // Never evict a parked conversation for the guest. A cancel may
            // arrive during this copy, so wait for the writer before publishing.
            backbone->set_split(step,unsigned(ids.size()),0);
            backbone->bind_peer();
            saved=state.save(*backbone,ids,layers,keep);
        }
        lanes[i].reset();
        if (i) lead->guest.messages.clear();
        if (!lead->dispatch.finish(i,std::move(output[i])) || !cache) return;
        if (!i || promoted) {
            state.history=std::move(ids);
            state.principal=user;
        } else if (saved.bytes) {
            state.parked=saved;
            state.parked_owner=user;
        }
    };
    auto done=[&](unsigned i,const char* reason) {
        auto& stats=output[i];
        stats.reason=reason;
        lanes[i]->step.rows=0;
        if (stats.generated.size()>1) stats.decode_ms=elapsed(lanes[i]->first);
    };
    auto cancelled=[&](unsigned i) {
        const auto& cb=*callbacks[i];
        if (!cb.cancelled || !cb.cancelled()) return false;
        done(i,"cancelled");
        return true;
    };
    auto emit=[&](unsigned i,int token,std::span<const float> scores) {
        const auto& cb=*callbacks[i];
        auto& stats=output[i];
        if (cb.on_sample) cb.on_sample(scores,token);
        if (stats.generated.empty()) {
            stats.first_ms=elapsed(start);
            lanes[i]->first=Clock::now();
        }
        stats.generated.push_back(token);
        if (tokenizer.is_stop(token)) done(i,"stop");
        else {
            if (cb.emit) cb.emit(tokenizer.decode(token));
            if (stats.generated.size()==requests[i]->max_tokens) done(i,"length");
        }
        return stats.reason.empty() && !cancelled(i);
    };
    auto prepare=[&](unsigned i,int token) {
        auto& l=*lanes[i];
        auto& stats=output[i];
        // The survivor still issues both true RT picks. A forecast saves
        // front work only after the complete input matches those picks.
        const auto pick=backbone->draft(token,preview);
        l.proposal=pick.token;
        l.score=0;
        ++stats.drafted;
        ++stats.proposed;
        const bool verify=stats.generated.size()+1<requests[i]->max_tokens && !tokenizer.is_stop(l.proposal);
        l.ids.push_back(token);
        if (verify) l.ids.push_back(l.proposal);
        l.step.rows=1+unsigned(verify);
        const auto& targets=l.step.targets;
        const bool greedy=(targets.full.empty() && !targets.keep) ||
                          targets.full.size()==3*detail::vocabulary;
        if (verify && greedy && layout.mtp==2 &&
            stats.generated.size()+2<requests[i]->max_tokens) {
            float bound=0;
            const int next=backbone->draft_follow(l.proposal,preview ? &bound : nullptr);
            ++stats.drafted;
            if (!tokenizer.is_stop(next)) {
                l.ids.push_back(next);
                ++l.step.rows;
                ++stats.proposed;
                if (preview && pick.upper>=0 && bound>=0 && stats.generated.size()+5<requests[i]->max_tokens)
                    l.score=pick.upper*bound;
            }
        }
        l.step.ids=l.ids;
    };
    // Yield only after both stage workers have retired and before the next
    // draft. The peer's pending front, undo record and KV stay independent.
    bool joining=false;
    std::size_t checked[2]{};
    auto advance=[&](detail::DuetStep* front,detail::DuetStep* tail) {
        unsigned rows=0;
        int delayed=-1;
        auto consume=[&](int first,int bonus) {
            const auto i=tail->lane;
            if (cancelled(i)) return;
            auto& l=*lanes[i];
            auto& stats=output[i];
            const int third=tail->targets.third;
            stats.accepted+=unsigned(first==l.proposal)+unsigned(third>=0);
            if (tail->rows>1) {
                stats.note_verification(tail->rows);
                if (tail->rows==3) stats.flash_triple.add(bonus,third);
                const unsigned rejected=tail->rows-1-unsigned(bonus>=0)-unsigned(third>=0);
                if (rejected) {
                    l.ids.resize(l.ids.size()-rejected);
                    if (!preview) ++stats.repaired; // verify() already charged the survivor.
                }
            }
            if (front) ++stats.pipelined_tokens;
            auto row=[&](unsigned n) {
                return callbacks[i]->on_sample ? tail->targets.logits(n) : std::span<const float>{};
            };
            if (!emit(i,first,row(0))) return;
            if (bonus>=0) {
                if (front) ++stats.pipelined_tokens;
                if (!emit(i,bonus,row(1))) return;
            }
            if (third>=0) {
                if (front) ++stats.pipelined_tokens;
                if (!emit(i,third,row(2))) return;
            }
            const int token=third>=0 ? third : bonus>=0 ? bonus : first;
            // During guest prefill the borrowed input still carries live
            // residuals. A third request may only enter after both retire.
            if (lead && !joining && (!i || !lanes[0]) && stats.generated.size()>=checked[i]+8 &&
                lead->dispatch.short_rows) {
                checked[i]=stats.generated.size();
                rows=lead->dispatch.short_rows(i);
            }
            if (rows) delayed=token;
            else prepare(i,token);
        };
        if (preview) {
            const auto score=lanes[tail->lane]->score;
            const auto result=backbone->verify(tail->ids,*tail->stats,{},tail->targets,*tail->sampler,nullptr,score);
            consume(result.first,result.second);
        } else backbone->duet_wave(front,tail,consume);
        if (delayed<0) return;
        const auto i=tail->lane;
        auto& l=*lanes[i];
        auto& stats=output[i];
        if (rows<=layout.window && backbone->fits_visitor(rows) &&
            state.snapshot_bytes(unsigned(l.ids.size()))<=layout.flash_checkpoint_bytes-state.parked.bytes) {
            stop_preview();
            marks.clear();
            keep={};
            backbone->set_split(l.step,unsigned(l.ids.size()),0);
            backbone->bind_peer(false);
            if (l.step.guest) {
                state.protect(*backbone,layout.context);
                backbone->bind_peer();
            }
            qwen::Callbacks loan;
            loan.cancelled=callbacks[i]->cancelled;
            loan.yield=[&] {
                // A lone guest's compact snapshot can restore directly into
                // the primary layout. No temporary pointer escapes the loan.
                if (l.step.guest) {
                    state.backbone->select_peer(false,unsigned(state.history.size()));
                    promoted=true;
                    l.step.guest=false;
                }
                lead->dispatch.lend(i);
            };
            state.handoff(backbone,l.ids,layers,loan,stats,{},rows);
            if (!stats.reason.empty()) {
                // A cancelled lender leaves the visitor's committed state on
                // the primary lane. Keep its last row while the peer decodes.
                if (!promoted && !state.history.empty()) backbone->save_primary(unsigned(state.history.size()));
                l.step.rows=0;
                return;
            }
            // The visitor borrowed canonical state. Resume the paired
            // cut before the owner's next proposal if the peer survived.
            if (!i && front) backbone->set_split(l.step,unsigned(l.ids.size()),splits[0]);
        }
        prepare(i,delayed);
    };
    if (lead && !early) prepare(0,lead->token);
    // Four RT batches give the guest up to twelve more opening tokens.
    // Keep lending two batches per turn through the first short answer.
    auto turn=[&](unsigned i,bool opening=false) {
        auto* step=&lanes[i]->step;
        const bool brief=i && output[i].generated.size()<64;
        const unsigned batches=opening ? 4 : brief ? 2 : 1;
        for (unsigned j=0;j<batches && step->rows && !cancelled(i);++j) {
            advance(step,nullptr);
            if (!cancelled(i)) advance(nullptr,step);
        }
        retire(i);
    };
    auto prefill=[&](unsigned i) {
        joining=true;
        auto& l=*lanes[i];
        auto& stats=output[i];
        auto& targets=l.step.targets;
        if (i) backbone->select_peer(true);
        else if (!early) backbone->reset();
        const auto n=stats.prompt_tokens;
        const auto window=stats.prefill_relay.window;
        const auto tail=layout.prefix_cache && !requests[i]->principal.empty() ?
                        turn_tail(layout,n,window) : 0u;
        const auto cut=tail ? n-n%window+tail : 0u;
        const auto begin=!i && early ? lead->first : Clock::now();
        if (lead) start=begin;
        // The first writer to emit lends decode steps to the other
        // writer's prefill. Rebind the tile before restoring its residual.
        const unsigned other=1-i;
        detail::Turn between;
        if (lead && n>=256 && lanes[other] && lanes[other]->step.rows) between=[&] {
            if (!lanes[other]) return false;
            turn(other);
            backbone->bind_peer(i!=0);
            return lanes[other].has_value();
        };
        const auto cuts=!i && early ? std::span(marks) : std::span<detail::PrefixMark>{};
        const auto scores=backbone->prefill(l.ids,window,stats,*callbacks[i],nullptr,{},targets.prefix(0),cuts,
                                            between ? &between : nullptr,cut);
        if (stats.reason.empty()) for (const auto& mark:cuts) {
            ++stats.flash_checkpoint.cuts;
            stats.flash_checkpoint.cut_bytes+=mark.next-mark.data;
        }
        stats.prompt_ms=elapsed(begin)-stats.scheduler_ms;
        stats.expert_prefill=stats.expert_bytes;
        if (stats.reason.empty() && !cancelled(i)) {
            const int token=targets.keep ? targets.sample(0,l.sampler) : l.sampler.sample(scores);
            if (emit(i,token,scores)) prepare(i,token);
        }
        if (l.step.rows && lanes[other] && lanes[other]->step.rows && splits[1]) {
            for (unsigned j=0;j<2;++j) {
                auto& step=lanes[j]->step;
                backbone->set_split(step,step.position(),splits[j]);
            }
        }
        retire(i);
        joining=false;
    };
    if (early) {
        const auto loan=Clock::now();
        backbone->resume_front(lead->depth,output[1].prompt_tokens,[&] {
            prefill(1);
            if (lanes[1]) turn(1,true);
        });
        output[0].scheduler_ms+=elapsed(loan);
        prefill(0);
    } else {
        if (!lead) prefill(0);
        prefill(1);
    }

    // A short peer may finish long before its owner. Only reuse the slot
    // after both stages retire. The owner's next proposal stays in its lane.
    std::size_t probe=0;
    auto refill=[&] {
        probe=output[0].generated.size()+8;
        auto next=lead->dispatch.partner();
        // A declined offer stays in FIFO order, where the ordinary
        // runtime entry reports its invalid precision. Do not disturb
        // the live owner or claim a guest with another model's controls.
        if (!next || qwen::detail::default_boost_options_error(*next)) return;
        stop_preview();
        lead->guest=std::move(*next);
        output[1]={};
        checked[1]=0;
        const auto& step=lanes[0]->step;
        bool ready=false;
        try {
            ready=admit(*backbone,step.ids.first(step.position()),marks);
        } catch (const std::invalid_argument&) {
            // Context or scratch overflow keeps this request in FIFO order.
        }
        if (ready) {
            prefill(1);
        } else {
            lanes[1].reset();
            lead->guest={};
            output[1]={};
        }
    };
    // At most one submitted step per request. A lone survivor alternates
    // front and tail without waiting for another arrival.
    detail::DuetStep* tail=nullptr;
    for (;;) {
        for (unsigned i=0;i<2;++i) if (lanes[i] && lanes[i]->step.rows) cancelled(i);
        if (tail && !tail->rows) tail=nullptr;
        for (unsigned i=0;i<2;++i) retire(i);
        // A submitted front keeps its cut until the matching tail
        // retires. Restore the survivor before serial decode or refill.
        if (!tail && (!lanes[0] || !lanes[1]))
            for (auto& l:lanes) if (l) backbone->set_split(l->step,l->step.position(),0);
        if (lead && !tail && lanes[0] && !lanes[1] && output[0].generated.size()>=probe) refill();
        detail::DuetStep* front=nullptr;
        for (auto& l:lanes)
            if (l && &l->step!=tail) { front=&l->step; break; }
        if (!front && !tail) break;
        // At a drained boundary the idle front may forecast the next
        // batch. A refill, visitor or cancellation first restores this lane.
        if (allow_preview && !tail && front->rows==3 && !lanes[1-front->lane] &&
            front->targets.full.empty() && !front->targets.keep) {
            if (!preview) preview=backbone->preview_survivor(*front,layout.context);
            if (preview) {
                advance(nullptr,front);
                continue;
            }
        }
        stop_preview();
        advance(front,tail);
        tail=front;
    }
    if (!promoted) backbone->select_peer(false,unsigned(state.history.size()));
    if (!state.history.empty()) state.marks=std::move(marks);
    state.backbone=std::move(backbone);
    return output;
}
} // namespace ae::flash
