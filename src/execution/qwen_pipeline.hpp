#pragma once
#include "execution/qwen_stage.hpp"
#include "core/double_buffer.hpp"
#include "core/load_progress.hpp"
#include <future>

namespace ae::qwen::detail {

// A stage owns both its immutable weights and its session state. No cross-
// context pointer is dereferenced on the consumer device. Two pinned rows of
// windows allow A(i+1) to run while B(i) is still using the previous slot.
class Pipeline {
    using Clock=std::chrono::steady_clock;
    static double latency(Clock::time_point start) {
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }

    PleTable table_;
    Pinned bridge_;
    std::unique_ptr<std::byte[]> documents_;
    uint64_t document_stride_=0;
    std::unique_ptr<PleTable> helper_table_;
    std::vector<std::unique_ptr<Stage>> helpers_;
    double sent_ms_=0,received_ms_=0;
    std::vector<std::unique_ptr<Stage>> stages_;
    uint64_t stride_;
    codec::TransferMode handoff_;
    unsigned checkpoint_stride_=512,helper_slack_=0;
    int turn_=0;
    std::array<unsigned,2> sweep_rows_{};
    int interleave_slice_=0;
    bool stream_chain_=false,dual_issuer_=false,rolling_=false,full_only_=false;
    bool mapped_sweep_=false;
    std::array<JointRate,5> duplex_rates_;

    // A request and a coalesced group use the same two pinned slots.
    // The final stage owns the logits, draft state and sampling output.
    decltype(auto) dispatch(auto run) {
        if (stages_.size()==1) return run(*stages_[0],nullptr,nullptr);
        auto* link=bridge_.data()+stride_*turn_;
        turn_^=1;
        run(*stages_.front(),nullptr,link);
        for (size_t i=1;i+1<stages_.size();++i) {
            run(*stages_[i],link,link+2*stride_);
            stages_[i]->wait();
            link+=2*stride_;
        }
        stages_.back()->wait();
        return run(*stages_.back(),link,nullptr);
    }

    // Walk a diagonal from the last ready stage towards the first. Stage i
    // owns tile wave-i. Drain the producer before reading each host slot,
    // and retire the last consumer before the ring wraps.
    Predictions waves(std::span<const int> history,int n,int tile,int outputs,std::span<const Draw> draws,
                      const auto& cancelled,PromptCursor* cursor) {
        auto link=[&](int k,int i) { return bridge_.data()+stride_*(2*i+(k&1)); };
        const int depth=int(stages_.size()), tiles=(n+tile-1)/tile;
        const int offset=int(history.size())-n;
        Predictions result;
        stages_.back()->wait();
        for (int wave=0;wave<tiles+depth-1;++wave) {
            if (wave && cancelled()) {
                for (auto& stage:stages_) stage->wait();
                return {};
            }
            for (int i=std::min(wave,depth-1);i>=std::max(0,wave-tiles+1);--i) {
                const int k=wave-i, rows=std::min(tile,n-k*tile);
                const auto chunk=history.first(offset+k*tile+rows);
                const bool tail=i+1==depth;
                if (i) stages_[i-1]->wait();
                if (tail && k) stages_[i]->wait();
                auto p=stages_[i]->step(chunk,rows,tail && k+1==tiles?outputs:0,draws,
                    i?link(k,i-1):nullptr,tail?nullptr:link(k,i),i?nullptr:cursor,true);
                if (tail) {
                    stages_[i]->accept(chunk,rows,false);
                    result=p;
                }
            }
        }
        stages_.back()->wait();
        return result;
    }

    // A driver call on one device can block the host even for an async
    // launch. Give each stage its own issuer. Only the two residual slots
    // cross device boundaries during the long read.
    Predictions overlap(std::span<const int> history,int n,int tile,int outputs,std::span<const Draw> draws,
                        const auto& cancelled,PromptCursor* cursor) {
        const int offset=int(history.size())-n, tiles=(n+tile-1)/tile;
        auto& head=*stages_.front();
        auto& tail=*stages_.back();
        tail.wait();
        Predictions result;
        double sent=0,received=0;
        auto produce=[&](int i,int slot) {
            auto t=Clock::now();
            const auto count=std::min(tile,n-i*tile);
            auto chunk=history.first(offset+i*tile+count);
            head.step(chunk,count,0,{},nullptr,bridge_.data()+stride_*slot,cursor);
            sent+=latency(t);
        };
        auto consume=[&](int i,int slot) {
            if (cancelled()) return false;
            auto t=Clock::now();
            const auto count=std::min(tile,n-i*tile);
            auto chunk=history.first(offset+i*tile+count);
            result=tail.step(chunk,count,i+1==tiles?outputs:0,draws,bridge_.data()+stride_*slot,
                             nullptr,nullptr,true);
            tail.accept(chunk,count,false);
            tail.wait();
            received+=latency(t);
            return true;
        };
        if (!transport::double_buffer(tiles,produce,consume)) return {};
        sent_ms_+=sent;
        received_ms_+=received;
        return result;
    }

    struct PromptTile {
        std::span<const int> history;
        int rows,outputs;
        std::span<const Draw> draws;
        PromptCursor* cursor;
        RequestRow* owner;
    };

    // The primary can start at layer zero or resume a helper's residual.
    // Its lane owns that residual across every scheduler handoff.
    Predictions sections(std::span<const int> history,int rows,int outputs,std::span<const Draw> draws,
                         const auto& cancelled,const auto& yield,PromptCursor* cursor,int first=0,bool paced=false,
                         bool panel=false) {
        auto& stage=*stages_.front();
        const int nominal=std::max(1,blocks*interleave_slice_/rows);
        int stride=paced ? std::clamp(nominal,2,4) : nominal;
        double layer_ms=0;
        Predictions result;
        for (int i=first;i<blocks;) {
            if (i!=first) {
                if (cancelled()) return {};
                yield(i,true);
            }
            const int stop=std::min(blocks,i+stride);
            const auto start=paced?Clock::now():Clock::time_point{};
            result=stage.section(history,rows,i,stop,outputs,draws,cursor,panel);
            stage.wait();
            // Budget half the 45 ms writer interval per band. Exclude the
            // initial PLE upload and time spent on other lanes.
            if (paced && i && stop<blocks) {
                const double cost=latency(start)/(stop-i);
                layer_ms=layer_ms ? .5*(layer_ms+cost) : cost;
                stride=std::clamp(int(band_ms/layer_ms+.5),1,std::max(2,nominal));
            }
            i=stop;
        }
        return result;
    }

    // One diagonal advances tiles from either a long prompt or independent
    // requests. Device-local parked rows survive a yield. The shared bridge
    // is only live within a slice, and its producer runs before it is reused.
    Predictions parked(int tiles,int stride,const auto& tile,const auto& before,PrefixFlights::Window* flight=nullptr) {
        const int depth=int(stages_.size());
        int interval=tile(0).cursor ? std::max(stride,8) : stride;
        Predictions result;
        unsigned pass=0;
        for (int wave=0;wave<tiles+depth-1;++wave) {
            const int first=std::max(0,wave-tiles+1), last=std::min(wave,depth-1);
            int steps=1;
            for (int i=first;i<=last;++i) {
                const auto seg=stages_[i]->segment();
                steps=std::max(steps,(seg.end-seg.begin+interval-1)/interval);
            }
            for (int j=0;j<steps;++j) {
                if (pass && !before(pass,interval)) return {};
                ++pass;
                for (int i=last;i>=first;--i) {
                    const auto t=tile(wave-i);
                    auto& stage=*stages_[i];
                    if (t.owner) stage.attach(t.owner->slot,{});
                    if (i && !j) {
                        auto& prev=*stages_[i-1];
                        if (t.owner) prev.attach(t.owner->slot,{});
                        auto* link=bridge_.data()+(2*(i-1)+turn_)*stride_;
                        if (i==depth-1) stage.wait();
                        prev.transfer(t.rows,nullptr,link);
                        stage.transfer(t.rows,link,nullptr);
                    }
                    // Align the final layer with the last slice, so a yield
                    // never exposes borrowed logits to another request.
                    const auto seg=stage.segment();
                    auto edge=[&](int slice) { return seg.begin+(seg.end-seg.begin)*slice/steps; };
                    const int begin=edge(j),end=edge(j+1);
                    if (begin==end) continue;
                    const auto prior=stage.table.stats;
                    auto p=stage.section(t.history,t.rows,begin,end,t.outputs,t.draws,i?nullptr:t.cursor);
                    if (i==depth-1) result=p;
                    if (!i && t.owner) {
                        t.owner->stats.row_reads+=stage.table.stats.rows-prior.rows;
                        t.owner->stats.row_hits+=stage.table.stats.hits-prior.hits;
                        t.owner->stats.prefill_relay.ple_read_ms+=stage.table.stats.read_ms-prior.read_ms;
                    }
                }
                for (int i=first;i<=last;++i) stages_[i]->wait();
            }
            if (flight) for (int i=first;i<=last;++i) {
                flight->publish(tile(wave-i).history.size(),i==0,i+1==depth,
                    [&](auto src,auto dst,unsigned from,unsigned to) { stages_[i]->fork(src,dst,from,to); });
            }
            if (last==depth-1) {
                if (auto* r=tile(wave-last).owner) {
                    if (!result.ids.empty()) r->id=checked_id(result.ids.front());
                    else r->logits.assign(result.logits.begin(),result.logits.end());
                    r->stats.wave_prefill_tokens+=r->count;
                }
            }
        }
        return result;
    }
public:
    Pipeline(const Model& m,const ExecutionPlan& plan,const Request& req,unsigned cores,
             const std::function<bool()>& cancelled)
        : table_(m,plan.summary.ple_cache_bytes/PleTable::row_bytes,plan.summary.ple_mapping_bytes,
                 req.parallel==1 && plan.stages.size()==1 && plan.helpers.empty() ? cores : 1),
          bridge_(plan.bridge),stride_(req.window*row_bytes),
          handoff_(req.handoff) {
        if (plan.summary.document_slots) {
            documents_=std::make_unique_for_overwrite<std::byte[]>(plan.summary.document_bytes);
            document_stride_=plan.summary.document_bytes/plan.summary.document_slots;
        }
        if (load_progress::enabled) {
            auto announce=[](const Assignment& a) {
                load_progress::layers(a.device,a.memory.segment.begin,a.memory.segment.end);
            };
            for (const auto& a:plan.stages) announce(a);
            for (const auto& a:plan.helpers) announce(a);
        }
        stream_chain_=plan.stages.size()>2 && req.parallel==1;
        dual_issuer_=plan.stages.size()==2 && req.parallel==1 && cores>=2 && plan.summary.resident==blocks;
        const int reference=plan.stages.size()>1 ? plan.reduction_device : -1;
        if (plan.summary.prefill_buffer_bytes) interleave_slice_=req.prefill_slice;
        auto load=[&](const Assignment& a,const Request& options,int ref,const std::function<bool()>& stop) {
            check(cudaSetDevice(a.device));
            // Only the prefill replicas can replay cross-architecture reductions.
            return std::make_unique<Stage>(m,a,options,plan.draft,cores,a.sm>=80?ref:-1,table_,stop);
        };
        auto load_helper=[&](const std::function<bool()>& stop) {
            auto options=helper_request(req);
            helper_table_=std::make_unique<PleTable>(m,table_);
            for (const auto& a:plan.helpers) {
                check(cudaSetDevice(a.device));
                full_only_|=a.sm==70;
                // On SM70 the planner admits only FP32 prefix layers. Keep the
                // reference device for both their projections and their experts.
                options.matmul=a.sm==70 ? MatmulMode::strict : req.matmul;
                helpers_.push_back(std::make_unique<Stage>(m,a,options,plan.draft,cores,plan.reduction_device,*helper_table_,stop));
            }
        };
        if (plan.summary.parallel_load) {
            // Poll on the caller even after the primary finishes. On cancellation
            // or primary failure, jthread requests stop before joining the helper.
            std::packaged_task<void(std::stop_token)> helper([&](std::stop_token token) {
                load_helper([&]{return token.stop_requested();});
            });
            auto result=helper.get_future();
            std::jthread worker(std::move(helper));
            stages_.push_back(load(plan.stages.front(),req,reference,cancelled));
            if (cancelled) {
                while (result.wait_for(std::chrono::milliseconds(50))==std::future_status::timeout)
                    if (cancelled()) throw LoadCancelled{};
            }
            result.get();
        } else {
            for (auto& a:plan.stages) stages_.push_back(load(a,req,reference,cancelled));
            if (!plan.helpers.empty()) {
                load_helper(cancelled);
                stages_.front()->activate();
            }
        }
        if (plan.summary.duplex) for (auto& stage:stages_) stage->enable_duplex();
        mapped_sweep_=plan.summary.mapped_weights && req.parallel==1;
        if (req.history_repair) checkpoint_stride_=std::clamp(req.history_repair,64u,512u);
        rolling_=req.prefix_cache && interleaves() && !plan.summary.duplex &&
                 std::ranges::all_of(stages_,[&](auto& s){ return s->checkpoint_bytes()<=stride_; });
        if (rolling_ && !helpers_.empty()) {
            size_t largest=0;
            for (auto& s:helpers_) largest=std::max(largest,s->checkpoint_bytes());
            helper_slack_=unsigned((stride_-largest)/row_bytes);
        }
        if (plan.sweep) for (size_t i=0;i<stages_.size();++i) {
            if (!plan.stages[i].memory.slots) continue;
            sweep_rows_[i]=stages_[i]->plan_sweep(req.window);
            if (!sweep_rows_[i]) {
                sweep_rows_={};
                break;
            }
        }
    }

    // Failed execution still owns its turn. Retire all submitted work
    // without replacing the original error or reusing cache identities.
    bool drain_failed() noexcept {
        bool ok=true;
        for (auto& stage:stages_) if (!stage->drain()) ok=false;
        for (auto& stage:helpers_) if (!stage->drain()) ok=false;
        return ok;
    }

    // Bind a lease's page map on its first GPU visit, including packed
    // prompts and decodes from an exact cached prompt.
    void attach(RequestRow& row,std::span<const ImageView> images={}) {
        for (auto& s:stages_) {
            s->attach(row.slot,images);
            if (!row.pages.empty()) s->bind(row.pages);
            if (!row.rewind.empty()) s->checkpoint(row.rewind_from,stride_,row.rewind);
        }
        if (row.rewind_from==Boundary::document)
            row.stats.document_prefix.restored_tokens=unsigned(row.rewind.size());
        row.pages={};
        row.rewind={};
        row.rewind_from=Boundary::generation;
    }
    void reserve_residual(RequestRow& row,size_t rows) const {
        if (!row.checkpoint && !row.document) return;
        for (auto& s:stages_) {
            if (rows*row_bytes>s->residual_room(row.slot,Boundary::generation)) row.checkpoint=0;
            if (rows*row_bytes>s->residual_room(row.slot,Boundary::document)) row.document=0;
        }
    }
    // Called with the lane attached and its previous tiles committed.
    // Keep an earlier document boundary across short follow-ups. Large
    // suffixes get the entire slab; the next tile can start a new anchor.
    void document(RequestRow& row,unsigned position) {
        if (!rolling_ || row.staged) return;
        const auto remaining=row.stats.prompt_tokens-position;
        reserve_residual(row,remaining);
        if (row.document || position<1024 || remaining*row_bytes>stride_) return;
        const bool wide=std::ranges::any_of(stages_,[&](auto& s) {
            return s->checkpoint_bytes()+remaining*row_bytes>stride_;
        });
        if (wide && stages_.back()->has_backlog()) return;
        for (auto& s:stages_) {
            if (wide) s->prefix(false);
            else s->checkpoint(Boundary::document,stride_);
        }
        row.staged=wide;
        row.document=position;
    }
    void finish_prompt(RequestRow& row) {
        for (auto& s:stages_) {
            if (row.staged) s->seal_document(stride_);
            s->prefix(false);
        }
        row.staged=false;
    }
    // Only at the start of a decode turn, after all verification repairs
    // and before the next pending token or any guesses enter the model.
    void checkpoint(RequestRow& row,unsigned position) {
        if (!rolling_ || position<std::max(row.stats.prompt_tokens,row.checkpoint)+checkpoint_stride_) return;
        attach(row);
        // Only the last stage can grow, as committed MTP pairs accumulate.
        if (stages_.back()->checkpoint_bytes()>stride_) return;
        // Put the rolling checkpoint immediately before the document mark.
        // If the pair will not fit on every device, favor the active reply.
        if (row.document) for (auto& s:stages_)
            if (s->checkpoint_bytes()>s->residual_room(row.slot,Boundary::document)) row.document=0;
        for (auto& s:stages_) {
            const auto end=row.document ? s->residual_room(row.slot,Boundary::document) : stride_;
            s->checkpoint(Boundary::generation,end);
        }
        row.checkpoint=position;
    }
    void account(Completion& out,unsigned owned,unsigned tile,bool outputs) const {
        for (auto& s:stages_) s->account(out,owned,tile,outputs);
    }
    uint64_t qsa_interval_rows(unsigned slot) const {
        uint64_t total=0;
        for (auto& s:stages_) total+=s->qsa_interval_rows(slot);
        return total;
    }
    uint64_t helper_interval_rows() const {
        uint64_t total=0;
        for (auto& s:helpers_) total+=s->qsa_interval_rows(0);
        return total;
    }
    // A fresh lane lends its entire preallocated window to the packed
    // residual. A resumed document may still own the far end of its slab.
    bool prompt_wave(Rows group,int slice,const auto& yield) {
        if (stages_.size()==1) {
            for (auto* r:group) if (!r->start()) {
                stages_.front()->prompt(group,nullptr,nullptr,slice,r->slot,yield);
                return group.size()>1;
            }
        }
        int largest=0;
        for (auto* r:group) largest=std::max(largest,int(r->count));
        parked(int(group.size()),std::max(1,blocks*slice/largest),[&](int k) {
            auto* r=group[k];
            return PromptTile{r->history,int(r->count),1,r->draw,nullptr,r};
        },[&](unsigned pass,int&) { yield(pass); return true; });
        return false;
    }
    void prompt(Rows group) {
        dispatch([&](Stage& stage,const void* in,void* out){ stage.prompt(group,in,out); });
    }
    static void order(Rows group) {
        std::sort(group.begin(),group.end(),[](auto* a,auto* b){return a->slot<b->slot;});
    }
    void decode(Rows group,RequestRow* reader=nullptr) {
        order(group);
        dispatch([&](Stage& stage,const void* in,void* out){ stage.decode(group,in,out,0,reader); });
    }
    // The two groups alternate between the two devices. A turn owns the
    // front stage until transfer, and the tail stage afterwards. Schedule
    // the next draft at the tail so it can overlap the other group's front.
    void striped_decode(Rows group,auto& turn,const Tokenizer& tokenizer) {
        using Clock=std::chrono::steady_clock;
        const auto begin=Clock::now();
        order(group);
        auto& a=*stages_.front();
        auto& b=*stages_.back();
        const int stripe=turn_;
        turn_^=1;
        auto* link=bridge_.data()+stride_*stripe;
        const bool ready=std::all_of(group.begin(),group.end(),[](auto* r){
            return r->draw.size()>1 && (r->trial.copied || r->trial.prepared);
        });
        if (ready) a.verify(group,2,tokenizer,nullptr,link,stripe);
        else a.decode(group,nullptr,link,stripe);
        const auto front=Clock::now()-begin;
        turn.transfer();
        const auto tail=Clock::now();
        if (ready) {
            b.verify(group,2,tokenizer,link,nullptr,stripe);
            a.commit(group,2,stripe,true);
            b.commit(group,2,stripe,true);
        } else b.decode(group,link,nullptr,stripe);

        unsigned committed=0;
        for (auto* r:group) {
            const unsigned n=std::max(1,r->trial.kept);
            r->stats.pipelined_tokens+=n;
            committed+=n;
        }
        // Throughput is bounded by the slower stage. Only the current
        // tail owner observes these rates or decides to issue a forecast.
        if (std::all_of(group.begin(),group.end(),[](auto* r){return r->trial.copied;})) return;
        for (auto* r:group)
            if (r->draw.empty() || (group.size()>=3 && !r->draw.front().greedy())) return;
        auto& rate=duplex_rates_[group.size()];
        if (rate.enabled()) b.draft_group(group,1,true);
        auto elapsed=std::max(front,Clock::now()-tail);
        rate.observe(std::chrono::duration<double,std::milli>(elapsed).count(),committed);
    }
    void verify(Rows group,int steps,const Tokenizer& tokenizer,RequestRow* reader=nullptr) {
        order(group);
        std::array<RequestRow*,8> native;
        auto end=std::copy_if(group.begin(),group.end(),native.begin(),[](auto* row){return !row->trial.copied;});
        if (end!=native.begin()) stages_.back()->draft_group({native.begin(),end},steps-1);
        dispatch([&](Stage& stage,const void* in,void* out){ stage.verify(group,steps,tokenizer,in,out,0,reader); });
        for (auto& stage:stages_) stage->commit(group,steps);
    }
    // With a spare output row, verify already read back the reader's head.
    // Otherwise reuse the output slab after writer repair.
    void mixed(Rows writers,int steps,const Tokenizer& tokenizer,RequestRow& reader) {
        if (steps>1) verify(writers,steps,tokenizer,&reader);
        else decode(writers,&reader);
        ++reader.stats.mixed_turns;
        for (auto* r:writers) r->stats.mixed_decode_rows+=steps;
        auto* row=&reader;
        if (!reader.layer && reader.logits.empty()) stages_.front()->finish_prompts({&row,1});
        else stages_.front()->wait();
        if (reader.layer) return;
        account(reader.stats,reader.count,reader.offset+reader.count,true);
        reader.stats.mixed_prefill_tokens+=reader.count;
    }
    void resume(RequestRow& r,const auto& cancelled,const auto& yield) {
        auto p=sections(r.chunk(),r.count,r.complete(),r.draw,cancelled,yield,nullptr,r.layer);
        r.layer=0;
        if (cancelled()) return;
        if (!p.ids.empty()) r.id=checked_id(p.ids.front());
        else if (!p.logits.empty()) r.logits.assign(p.logits.begin(),p.logits.end());
        account(r.stats,r.count,r.count,true);
    }
    unsigned publish(PrefixFlights::Window& window,size_t end,unsigned panel=0) {
        return window.publish(end,true,true,[&](auto src,auto dst,unsigned first,unsigned last) {
            for (auto& s:stages_) s->fork(src,dst,first,last);
        },panel);
    }
    void reset() { for (auto& s:stages_) s->reset(); }
    void document_mark(unsigned index,bool restore) {
        stages_.front()->document_mark(documents_.get()+index*document_stride_,restore);
    }
    bool capturing_taps() const {
        auto* taps=stages_.front()->taps();
        return taps && !taps->device();
    }
    std::span<const float> device_taps() const {
        auto* taps=stages_.front()->taps();
        return taps && taps->device() ? taps->device_inputs() : std::span<const float>{};
    }
    cudaStream_t tap_stream() const { return stages_.front()->tap_stream(); }
    std::span<const float> tap_inputs() const { return stages_.front()->taps()->inputs(); }
    void dump_taps(int anchor) { stages_.front()->dump_taps(anchor); }
    void prefix(bool restore) { for (auto& s:stages_) s->prefix(restore); }
    void settle(int start,int n,int kept) { for (auto& s:stages_) s->settle(start,n,kept); }
    void rollback(bool restore,int rows) { for (auto& s:stages_) s->rollback(restore,rows); }
    bool progressive_draft() const { return stages_.back()->progressive_draft(); }
    auto draft(std::span<int> guesses,int pending,std::span<const int> history,draft::DraftCost* cost) {
        return stages_.back()->draft(guesses,pending,history,cost);
    }
    void accept(std::span<const int> history,int n,bool drafted=false,bool copied=false) {
        stages_.back()->accept(history,n,drafted,0,copied);
    }

    static constexpr double band_ms=22.5;
    bool interleaves() const { return interleave_slice_!=0; }
    void enable_small_pairs() { stages_.front()->enable_small_pairs(); }

    // Hold a compute turn only for the primary. All replicas share a
    // read-only PLE mapping, but the producer owns its I/O cursor and cache.
    void cooperate(RequestRow& row,std::span<const int> pages,unsigned tile,unsigned step,
                   const auto& cancelled,const auto& turn,const auto& complete) {
        const auto count=unsigned(helpers_.size());
        auto& tail=*stages_.front();
        const int cut=helpers_.back()->segment().end;
        auto& cost=row.stats.prefill_relay;
        cost.helper_ms.resize(count);
        auto slot=[&](unsigned link,unsigned i) { return bridge_.data()+(2*link+(i&1))*stride_; };
        // A cross-architecture replica only replays complete reduction
        // panels. The caller resumes the final fragment on the primary.
        const unsigned length=unsigned(row.history.size());
        const unsigned total=full_only_?length/tile*tile:length;
        cost.window=step;
        const unsigned body=total/tile*tile;
        const unsigned pieces=body/step+(total>body);
        auto end_of=[&](unsigned n) { return n*step<=body ? n*step : total; };
        const unsigned suffix=total-end_of(pieces-1);
        const bool retain=total==length && total>tile && suffix<=helper_slack_;
        auto spare=[&](unsigned s,unsigned i) { return slot(s,i)+suffix*row_bytes; };
        PromptCursor cursor{row.history,tile+1};
        const auto prior=helper_table_->stats;
        auto send=[&](unsigned s,unsigned i) {
            auto& stage=*helpers_[s];
            const auto t=Clock::now();
            if (!i) stage.reset();
            const unsigned end=end_of(i+1), rows=end-end_of(i);
            if (retain && end==total) stage.export_boundary(spare(s,i));
            stage.step(row.history.first(end),rows,0,{},s?slot(s-1,i):nullptr,slot(s,i),s?nullptr:&cursor);
            if (s) stage.wait();
            cost.helper_ms[s]+=latency(t);
            return !s && end<total && row.flight && row.flight->checkpoint(end);
        };
        unsigned copied=0;
        turn(false,[&](unsigned,const auto&) { tail.reset(); tail.wait(); });
        auto receive=[&](unsigned i,bool checkpoint) {
            if (cancelled()) return false;
            const unsigned end=end_of(i+1), rows=end-end_of(i);
            const bool last=end==total;
            const bool project=end==length;
            // Producers are fenced and the alternate bridge slot is idle.
            // Finish the private upload before borrowing the main workspace.
            if (last || checkpoint) {
                const auto t=Clock::now();
                for (auto& stage:helpers_) {
                    const auto part=stage->handoff(tail,row.slot,{{},pages,copied,end},
                                                   {slot(count-1,i+1),stride_},handoff_);
                    cost.bytes+=part.bytes;
                    cost.wire+=part.wire;
                }
                cost.copy_ms+=latency(t);
                copied=end;
            }
            turn(false,[&](unsigned,const auto& yield) {
                const auto chunk=row.history.first(end);
                auto* input=slot(count-1,i);
                auto t=Clock::now();
                Predictions result;
                if (retain && last) {
                    document(row,end-rows);
                    if (row.document) for (unsigned s=0;s<count;++s)
                        row.stats.document_prefix.relay_bytes+=tail.import_boundary(*helpers_[s],spare(s,i),row.staged);
                }
                if (interleaves() && rows>unsigned(interleave_slice_) && rows>9) {
                    tail.transfer(rows,input,nullptr);
                    result=sections(chunk,rows,project,row.draw,cancelled,[&](unsigned layer,bool bulk) {
                        cost.receive_ms+=latency(t);
                        yield(layer,bulk);
                        t=Clock::now();
                    },nullptr,cut);
                } else {
                    result=tail.step(chunk,rows,project,row.draw,input,nullptr,nullptr,true,cut);
                    tail.accept(chunk,rows,false);
                    tail.wait();
                }
                cost.receive_ms+=latency(t);
                if (cancelled()) return;
                if (checkpoint) publish(*row.flight,end);
                // Credit each completed tile once, on the receiving thread.
                // The primary owns a full replica but only runs the suffix.
                for (const auto& stage:helpers_) stage->account(row.stats,rows,rows,false);
                tail.account(row.stats,rows,rows,project,cut);
                cost.relay_tokens+=rows;
                complete(rows,result);
            });
            return !cancelled();
        };
        const auto start=Clock::now();
        transport::tile_chain(count,pieces,send,receive);
        cost.relay_ms=latency(start);
        cost.send_ms+=*std::max_element(cost.helper_ms.begin(),cost.helper_ms.end());
        row.stats.row_reads+=helper_table_->stats.rows-prior.rows;
        row.stats.row_hits+=helper_table_->stats.hits-prior.hits;
        cost.ple_read_ms+=helper_table_->stats.read_ms-prior.read_ms;
    }

    unsigned prefill_limit(unsigned tile,unsigned remaining,unsigned start) const {
        if ((dual_issuer_ || stream_chain_) && tile>=64) return remaining;
        // Stream full tiles. Leave the final turn intact for prompt finishing
        // priority, packed tails and prefix checkpointing.
        if (interleaves() && stages_.size()>1 && tile>9 && remaining>tile) return (remaining-1)/tile*tile;
        // A one-token tile uses the shared position scalar at every layer.
        if ((!sweep_rows_[0] && !sweep_rows_[1]) || tile==1) return tile;
        unsigned limit=remaining;
        for (unsigned i=0;i<sweep_rows_.size();++i) if (sweep_rows_[i]) {
            const unsigned rows=std::max(sweep_rows_[i]/tile,1u)*tile;
            limit=std::min(limit,stages_[i]->sweep_limit(start,remaining,tile,rows));
        }
        return limit;
    }

    // The head's residuals are valid until the tail drains them. With
    // two streamed stages the bridge only holds a single arithmetic tile.
    Predictions sweep(std::span<const int> history,int n,int tile,int outputs,std::span<const Draw> draws,
                      const std::function<bool()>& cancelled,const auto& yield) {
        auto& head=*stages_.front();
        auto& tail=*stages_.back();
        auto* bridge=bridge_.data();
        if (stages_.size()>1) tail.wait();
        ExpertCache::Sweep* source=nullptr;
        PromptCursor next{history,64};
        auto receive=[&](auto chunk,int count,int index) {
            if (source) {
                source->select(index);
                head.send_window(bridge,count);
            } else head.step(chunk,count,0,{},nullptr,bridge,&next);
            return bridge;
        };
        auto deliver=[&](auto chunk,int count,int wanted) -> Predictions {
            if (sweep_rows_[1]) return {}; // The tail will pull from the head's live windows.
            head.send_window(bridge,count);
            auto result=tail.step(chunk,count,wanted,draws,bridge,nullptr);
            tail.accept(chunk,count,false);
            tail.wait();
            return result;
        };
        auto run=[&](Stage& stage,ExpertCache::Sweep& windows) {
            return stage.sweep(history,n,tile,outputs,draws,cancelled,yield,windows,receive,deliver);
        };
        auto drain=[&]() {
            auto windows=tail.borrow_windows(n,tile,unsigned(history.size()));
            return run(tail,windows);
        };
        if (!sweep_rows_[0]) return drain();
        auto windows=head.borrow_windows(n,tile,unsigned(history.size()));
        auto result=run(head,windows);
        if (!sweep_rows_[1] || cancelled()) return result;
        source=&windows;
        return drain();
    }
    Predictions prefill(std::span<const int> history,int n,int tile,int outputs,std::span<const Draw> draws,
                        const std::function<bool()>& cancelled,const auto& yield,PromptCursor* cursor,
                        PrefixFlights::Window* flight=nullptr,bool paced=false,bool panel=false) {
        if (dual_issuer_ && n>tile)
            return overlap(history,n,tile,outputs,draws,cancelled,cursor);
        if (stream_chain_ && n>tile)
            return waves(history,n,tile,outputs,draws,cancelled,cursor);
        if ((sweep_rows_[0] || sweep_rows_[1]) &&
            n>(stages_.size()==1 ? 1 : mapped_sweep_ ? codec::PullMap::max_rows : tile))
            return sweep(history,n,tile,outputs,draws,cancelled,yield);
        if (interleave_slice_ && n>interleave_slice_ && n>9) {
            if (stages_.size()==1) return sections(history,n,outputs,draws,cancelled,yield,cursor,0,paced,panel);
            const int rows=std::min(tile,n),tiles=n/rows;
            const int stride=std::max(1,blocks*interleave_slice_/rows);
            return parked(tiles,stride,[&](int k) {
                auto chunk=history.first(history.size()-n+(k+1)*rows);
                return PromptTile{chunk,rows,k+1==tiles?outputs:0,draws,cursor,nullptr};
            },[&](unsigned pass,int& interval) {
                if (cancelled()) return false;
                if (yield(pass,true)) interval=stride;
                return true;
            },flight);
        }
        auto prediction=dispatch([&](Stage& stage,const void* in,void* out) {
            return stage.step(history,n,outputs,draws,in,out,in?nullptr:cursor);
        });
        accept(history,n);
        return prediction;
    }

    Predictions step(std::span<const int> history,int n,int outputs,Readout read={},
                     PromptCursor* cursor=nullptr,unsigned pool_end=0) {
        return dispatch([&](Stage& stage,const void* in,void* out) {
            return stage.step(history,n,outputs,read,in,out,in?nullptr:cursor,false,0,pool_end);
        });
    }

    std::span<const float> projected_row(int i) { return stages_.back()->projected_row(i); }

    struct Counters {
        uint64_t rows=0,hits=0,bytes=0,cpu=0,layers=0,misses=0,prefetch=0,shadow=0;
        uint64_t gate_batches=0,gate_late=0,down_hits=0;
        Completion::PanelTraffic panels;
        Completion::HostTraffic host;
        double sent_ms=0,received_ms=0,ple_read_ms=0;
        void credit(Completion& c,const Counters& before,bool prefill) const {
            c.prefill_relay.send_ms+=sent_ms-before.sent_ms;
            c.prefill_relay.receive_ms+=received_ms-before.received_ms;
            if (prefill) c.prefill_relay.ple_read_ms+=ple_read_ms-before.ple_read_ms;
            else c.decode_ple_ms+=ple_read_ms-before.ple_read_ms;
            c.row_reads+=rows-before.rows;
            c.row_hits+=hits-before.hits;
            c.expert_bytes+=bytes-before.bytes;
            c.expert_prefetch+=prefetch-before.prefetch;
            c.panels.bytes+=panels.bytes-before.panels.bytes;
            c.panels.reuse+=panels.reuse-before.panels.reuse;
            c.panels.promoted+=panels.promoted-before.panels.promoted;
            c.expert_shadow+=shadow-before.shadow;
            c.expert_down_hits+=down_hits-before.down_hits;
            c.cpu_picks+=cpu-before.cpu;
            c.cpu_gate_batches+=gate_batches-before.gate_batches;
            c.cpu_gate_late+=gate_late-before.gate_late;
            c.host_experts.accumulate(host,before.host);
            c.expert_layers+=layers-before.layers;
            c.expert_misses+=misses-before.misses;
        }
    };
    Counters counters() const {
        Counters c;
        c.sent_ms=sent_ms_;
        c.received_ms=received_ms_;
        c.rows=table_.stats.rows;
        c.hits=table_.stats.hits;
        c.ple_read_ms=table_.stats.read_ms;
        for (auto& s:stages_) {
            c.bytes+=s->payload();
            c.prefetch+=s->prefetched();
            auto p=s->panels();
            c.panels.bytes+=p.bytes;
            c.panels.reuse+=p.reuse;
            c.panels.promoted+=p.promoted;
            c.shadow+=s->shadow();
            c.down_hits+=s->down_hits();
            c.cpu+=s->cpu_picks();
            c.host.accumulate(s->host_traffic());
            c.gate_batches+=s->cpu_gate_batches();
            c.gate_late+=s->cpu_gate_late();
            c.layers+=s->streamed();
            c.misses+=s->misses();
        }
        return c;
    }
};
}
