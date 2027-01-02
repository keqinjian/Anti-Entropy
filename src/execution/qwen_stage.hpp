#pragma once
#include "execution/qwen.hpp"
#include "execution/draft_policy.hpp"
#include "codec/transfer.hpp"
#include "execution/prefix_flights.hpp"
#include "execution/expert_cache.hpp"
#include "execution/qwen_lane.hpp"
#include "execution/qwen_stage_policy.hpp"
#include "execution/qwen_verify.hpp"
#include "execution/qwen_taps.hpp"
#ifdef AE_DFLASH_CUDA
#include "execution/dflash_cuda.hpp"
#endif
#include "execution/layer_timing.hpp"
#include "execution/operator_probe.hpp"
#include "backends/gdn.cuh"
#include "backends/greedy.cuh"
#include "backends/qsa.cuh"
#include "backends/qwen_ops.cuh"
#include "codec/gated.cuh"
#include "codec/distinct_rows.hpp"
#include "codec/ple.cuh"
#include "codec/ple.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace ae::qwen::detail {
using namespace cuda;

// An empty request keeps full scores for CPU sampling or replay.
using RankedRow = std::array<RankedToken,rank_limit+1>;
struct Readout {
    std::span<const Draw> draws;
    std::span<RankedRow> ranked;
    bool selection_only;
#ifdef AE_DFLASH_CUDA
    draft::DFlashCuda* ahead=nullptr;
#endif
    Readout(std::span<const Draw> draws={},std::span<RankedRow> ranked={},bool ids=false)
        : draws(draws),ranked(ranked),selection_only(ids) {}
};

// Host views expire on the next invocation. Greedy runs transfer only IDs.
struct Predictions {
    std::span<const int> ids;
    std::span<const float> logits;
    bool screened=false;
    int sample(int i,Sampler& sampler,const Callbacks& cb) const {
        if (!ids.empty()) {
            sampler.commit_draw();
            return checked_id(ids[i]);
        }
        auto row=logits.subspan(size_t(i)*vocab,vocab);
        int id=sampler.sample(row);
        if (cb.on_sample) cb.on_sample(row,id);
        return id;
    }
};

// Only mapped PLE rows are eligible. Any intervening request can reuse
// the shared staging buffer, invalidating this request's lookahead.
struct PromptCursor {
    std::span<const int> input;
    size_t min_future,staged_end=0;
    uint64_t revision=0;
};

// During prefill, input is the unseen suffix of history and count rows
// from that suffix are ready to execute. During decode, history ends in
// exactly one uncommitted token. Output always belongs to this lane.
struct RequestRow {
    unsigned slot;
    Completion& stats;
    std::span<const Draw> draw;
    std::span<const int> history;
    int id=-1;
    bool restore=false,staged=false;
    std::vector<float> logits;
    std::chrono::steady_clock::time_point queued;
    std::span<const int> input,pages,rewind;
    Boundary rewind_from=Boundary::generation;
    unsigned count=0,checkpoint=0,document=0;
    int offset=0,layer=0,stride=blocks;
    struct Prepared { uint64_t revision=0; int start=0,count=0; } prepared;
    Trial trial;
    PromptCursor* lookahead=nullptr;
    PrefixFlights::Window* flight=nullptr;
    uint64_t gdn_turn=0;
    int start() const { return int(history.size()-input.size()); }
    bool complete() const { return count==input.size(); }
    std::span<const int> chunk() const { return history.first(start()+count); }
    int position() const { return int(history.size())-1; }
};
using Rows=std::span<RequestRow*>;
using Slots=std::span<const unsigned>;

class Stage {
    int device_,position_=0;
    const Layout plan_;
    Stream stream_;
    // Capture one side branch per stage. Its graph instances die first.
    struct SharedFork {
        Stream side;
        Event ready, done;

        void enqueue(const Layer& l, Workspace view, int n, cudaStream_t main, bool joined) {
            ready.record(main);
            ready.after(side);
            // Attention is complete. Temporary K/V rows (512 floats each)
            // are separate from persistent KV pages and the repair tape.
            view.hidden=view.k;
            view.up=view.v;
            shared_expert(l,view,side,n,joined);
            done.record(side);
        }
    };
    std::unique_ptr<SharedFork> shared_fork_;
    LayerTiming clock_;
    Event rows_free_;
    uint64_t rows_revision_=0;
    Dense dense_;
    const StagePolicy policy_;
    Weights model_;
    const bool compact_;
    PleIndex index_;
    Pinned rows_,upload_;
    const unsigned window_,outputs_;
    const int sm_;
    Buffer bundle_,scratch_,kv_;
    Buffer attention_scratch_;
    Workspace wide_,narrow_,w_;
    struct ResidualBinding {
        Workspace& w;
        float* prior;
        ~ResidualBinding() { w.residual=prior; }
    };
    Context state_;
    using Lane=StageLane;
    std::vector<std::unique_ptr<Lane>> lanes_;
    Lane *lane_=nullptr, *guide_owner_=nullptr;
    std::array<const float*,8> previous_{};
    Graph full_batch_,front_[3];
    // Keep the frequent partial cohort without capturing every combination
    // of up to eight lanes. Slots are sorted; a mask identifies all pointers.
    struct Replay {
        std::unique_ptr<Graph> graph;
        unsigned captured=0,previous=0,streak=0;
    } partial_[2],joint_[2];
    const int verify_count_,draft_count_;
    const bool adaptive_,joint_auto_,solo_;
    bool small_pairs_=false;
    const unsigned queue_limit_,draft_pairs_;
    bool observed_=false;
    std::unique_ptr<DraftTaps> taps_;
    std::unique_ptr<ExpertCache> cache_;
    Buffer rollback_;
    JointTape journal_;
    JointTape active_=journal_;
    std::unique_ptr<Stream> retire_,handoff_stream_;
    RecoveryTape tape_;
    std::span<const ImageView> images_;
    std::vector<float> logits_;
    BatchControl local_;
    BatchControl* control_=&local_;
    std::unique_ptr<Pinned> pinned_control_;

    // Only a single resident stage can defer accepted pairs. All reads,
    // writes and journal reuse stay ordered on stream_. Retain no request
    // pointers: a cancelled request can release its slot between batches.
    struct PendingPairs {
        GdnPrefix prefix{};
        uint64_t turn=0;
        int lanes=0;
    } pending_;

    bool pair_batch(int lanes,int steps) const {
        return policy_.carry_pairs && steps==2 && (lanes==4 || lanes==8 || (small_pairs_ && (lanes==2 || lanes==3)));
    }
    // Guidance changes only which draft rows are scored. Fixed depth
    // still issues both proposals and the target sees every vocabulary row.
    bool third_draft() const { return adaptive_ && draft_count_==3; }
    bool guide_draft() const { return draft_count_==2 || third_draft(); }
    void select_device() const { check(cudaSetDevice(device_)); }
    void materialize_pairs() {
        if (!pending_.lanes) return;
        gdn_drain(pending_.prefix,journal_.updates,journal_.deltas,pending_.lanes,stream_);
        pending_.lanes=0;
    }
    int pair_mask(Rows group,int steps) {
        if (!pending_.lanes) return 0;
        bool same=steps==2 && int(group.size())==pending_.lanes;
        int mask=0;
        for (int j=0;same && j<pending_.lanes;++j) {
            const auto& r=*group[j];
            same=r.gdn_turn==pending_.turn && pending_.prefix.history[j]==lanes_[r.slot]->layout.gdn->history;
            mask|=pending_.prefix.accepted[j]<<j;
        }
        if (same) return mask;
        materialize_pairs();
        return 0;
    }

    void forget_guidance() {
        guide_owner_=nullptr;
        previous_.fill(nullptr);
    }

    Predictions project(int n,int rows,Readout read,float* confidence=nullptr) {
        auto draws=read.draws;
        auto ranked=read.ranked;
        const bool selection_only=read.selection_only;
        forget_guidance();
        mixer(model_.head,w_,stream_,rows,n-rows);
        const bool greedy_only=!draws.empty() && std::all_of(draws.begin(),draws.end(),[](auto d){return d.greedy();});
        // Selection-only batches all belong to one request. Only their
        // random variates differ. Grammar and ranking may need other scores.
        const unsigned k=draws.empty()?0:greedy_only?1:draws.front().top_k;
        const bool screened=selection_only && model_.output.split() && k && k<=bounded::max_k && n==rows &&
                            (rows==2 || rows==3) && ranked.empty() && !confidence;
        if (screened) {
            // All possible top-k scores are exact. Other scores may
            // guide the next draft, which is always verified by the target.
            bounded::winners(model_.output.data,w_.x,vocab,rows,w_.tokens,
                             w_.logits,w_.scores,w_.routed,stream_,k);
        } else model_.output(w_.x,w_.logits,stream_,rows);
        clock_.head(stream_);
        if (!ranked.empty()) {
            // The final MoE slab is dead. Leave the prefixes in independent
            // rows so all positions cross PCIe in one submission.
            static_assert(rank_bytes*max_verify_rows<=draw_bytes);
            auto* scratch=reinterpret_cast<std::byte*>(w_.routed);
            RankedToken* first=nullptr;
            for (int j=0;j<rows;++j) {
                auto* p=rank_logits(w_.logits+j*vocab,vocab,rank_limit+1,scratch+j*rank_bytes,stream_);
                if (!j) first=p;
            }
            check(cudaMemcpy2DAsync(ranked.data(),sizeof(RankedRow),first,rank_bytes,
                                    sizeof(RankedRow),rows,cudaMemcpyDeviceToHost,stream_));
            return {};
        }
        if (!draws.empty()) {
            if (greedy_only)
                greedy(w_.logits,w_.tokens,vocab,rows,stream_,w_.scores,confidence?w_.shared:nullptr);
            else for (int j=0;j<rows;++j)
                sample_logits(w_.logits+j*vocab,w_.tokens+j,vocab,draws[j],w_.routed,stream_);
            check(cudaMemcpyAsync(control_->replies.data(),w_.tokens,rows*sizeof(int),cudaMemcpyDeviceToHost,stream_));
            if (confidence) check(cudaMemcpyAsync(confidence,w_.shared,rows*sizeof(float),cudaMemcpyDeviceToHost,stream_));
            return {std::span(control_->replies).first(rows),{},screened};
        }
        logits_.resize(size_t(rows)*vocab);
        check(cudaMemcpyAsync(logits_.data(),w_.logits,logits_.size()*sizeof(float),cudaMemcpyDeviceToHost,stream_));
        return {{},logits_};
    }

    void read_rows(std::span<const int> history,int n,int offset=0,Tile* scan=nullptr) {
        using Clock=std::chrono::steady_clock;
        const auto start=Clock::now();
        if (!scan) ++rows_revision_;
        if (compact_) {
            table.gather(index_,history,{scan?scan:rows_.data<Tile>()+offset,size_t(n)});
        } else for (int i=0;i<n;++i) {
            Tile raw;
            table.read(index_.ple_rows(history.first(history.size()-n+i+1)),raw);
            expand(raw,rows_.data<Expanded>()[offset+i]);
        }
        table.stats.read_ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }

    void read_prompt(RequestRow& r,int offset,int skip=0) {
        r.offset=offset;
        const int begin=r.start()+skip;
        const int count=std::min(int(r.count),int(r.input.size())-skip);
        const auto before=table.stats;
        read_rows(r.history.first(begin+count),count,offset);
        if (skip) r.prepared={rows_revision_,begin,count};
        r.stats.row_reads+=table.stats.rows-before.rows;
        r.stats.row_hits+=table.stats.hits-before.hits;
        r.stats.prefill_relay.ple_read_ms+=table.stats.read_ms-before.read_ms;
    }

    void consume_rows(std::span<const int> history,int n,PromptCursor* cursor) {
        if (!cursor || cursor->revision!=rows_revision_ || cursor->staged_end!=history.size())
            read_rows(history,n);
        if (cursor) {
            cursor->staged_end=history.size();
            cursor->revision=rows_revision_;
        }
    }
    void prepare_rows(PromptCursor& cursor,size_t start,size_t stop) {
        if (cursor.revision!=rows_revision_ || stop<=cursor.staged_end) return;
        read_rows(cursor.input.first(stop),int(stop-cursor.staged_end),int(cursor.staged_end-start));
        cursor.staged_end=stop;
        cursor.revision=rows_revision_;
    }

    void embedding(const Ple& p,int start,int n,Slots group,Rows prompts={},const JointTape* trial=nullptr) {
        auto& w=w_;
        if (compact_) {
            check(cudaMemcpyAsync(w.tiles,rows_.data(),n*sizeof(Tile),cudaMemcpyHostToDevice,stream_));
            expand_ple(w.tiles,w.ple,stream_,n);
        } else {
            check(cudaMemcpyAsync(w.ple,rows_.data(),n*sizeof(Expanded),cudaMemcpyHostToDevice,stream_));
        }
        p.k(w.ple,w.q,stream_,n);
        p.v(w.ple,w.y,stream_,n);
        for (auto* span:prompts) {
            auto& ctx=lanes_[span->slot]->layout;
            const int j=span->offset;
            apply_ple_batch(w.residual+j*8192,w.q+j*8192,w.y+j*2048,p.nk,p.nq,p.nc,p.conv,
                            ctx.ple,span->start(),span->count,stream_,nullptr,nullptr,w.scores);
        }
        if (!group.empty()) {
            const int steps=(prompts.empty()?n:prompts.front()->offset)/int(group.size());
            for (size_t j=0;j<group.size();++j) {
                auto& ctx=lanes_[group[j]]->layout;
                const auto t=j*steps;
                apply_ple_batch(w.residual+t*8192,w.q+t*8192,w.y+t*2048,p.nk,p.nq,p.nc,p.conv,
                                ctx.ple,0,steps,stream_,w.position+j,steps>1?active_.ple+t*8192:nullptr);
            }
        } else if (!prompts.empty()) return;
        else if (n==1)
            apply_ple(w.residual,w.q,w.y,p.nk,p.nq,p.nc,p.conv,state_.ple,w.position,stream_);
        else
            apply_ple_batch(w.residual,w.q,w.y,p.nk,p.nq,p.nc,p.conv,state_.ple,start,n,stream_,
                            start<0?w.position:nullptr,trial?trial->ple:nullptr,w.scores);
    }

    // Before the first recurrence, equal text IDs have identical residuals.
    // Keep whole mixer panels to retain the original FP32 reductions.
    int first_rows(const int* tokens,int n) {
        constexpr int panel=Workspace::mixer_rows;
        if (!tokens || n<2*panel || n%panel || OperatorProbe::active) return 0;
        const auto* dense=model_.layers[0].recurrent.qkvz.dense;
        if (!dense || !dense->independent_panels(panel)) return 0;
        codec::DistinctRows<4*panel> index;
        const int rows=index.build(n,n/2,panel,[&](int i){ return tokens[i]; });
        if (rows) check(cudaMemcpyAsync(w_.order,index.order.data(),(n+rows)*sizeof(int),
                                        cudaMemcpyHostToDevice,stream_));
        return rows;
    }

    void attention(const Layer& l,int i,int start,int n,Slots group,Rows prompts={},const JointTape* trial=nullptr,
                   const float* update=nullptr,int distinct=0) {
        auto& w=w_;
        auto s=stream_.handle;
        if (distinct) {
            auto view=w;
            view.residual=w.attn;
            view.low=w.v;
            view.x=w.y;
            copy_rows(w.residual,view.residual,w.order+n,8192,distinct,s);
            mixer(l.attn,view,s,distinct);
            copy_rows(view.low,w.low,w.order,l.attn.down.rows,n,s);
            copy_rows(view.x,w.x,w.order,width,n,s);
        } else mixer(l.attn,w,s,n,0,update,OperatorProbe::active!=nullptr);
#ifdef AE_QWEN_OBSERVE
        if (auto* trace=QwenDiagnosticProbe::active) trace->mixed(i,n,false,w,s);
#endif
        if (taps_) taps_->capture(i,w.x,n,s);
        if (OperatorProbe::active && group.empty() && prompts.empty())
            OperatorProbe::active->project(i,start,n,l,w,state_,s);
        const auto& projection=l.projection;
        const void* half_weights=nullptr;
        // Decode rows occupy the prefix in lane-major order. Only that
        // prefix owns journal entries, even when the projection is wider.
        const int targets=prompts.empty()?n:prompts.front()->offset;
        const int group_steps=group.empty()?0:targets/int(group.size());
        const bool eligible=prompts.empty() && !OperatorProbe::active && !distinct &&
            policy_.input.allows(i%4==3,n,!group.empty());
        const bool verify=eligible && (!group.empty() || (start<0 && n<=4));
        const bool wide=eligible && group.empty() && start<0 && n==8 && sm_>=80 && plan_.mixed;
        clock_.mark(s);
        if (i%4==3) {
            auto& a=l.attention;
            const int layer=i/4-plan_.segment.begin/4;
            auto* keys=tape_.records(n) && state_.pages?tape_.keys(layer):nullptr;
            if (trial && state_.pages) keys=trial->keys+layer*trial->pitch*qsa_pool_width;
            // Keep rejected keys in the trial journal. A packed decode has
            // its own pitch and one row range per lane.
            auto* ik=group.empty() && keys ? keys : state_.index_k;
            if (group_steps>1 && state_.pages)
                ik=active_.keys+layer*active_.pitch*qsa_pool_width;
            bool joined=false;
            if ((verify || wide) && state_.pages && a.k.format==Encoding::Q8_0 && a.v.format==Encoding::Q8_0 &&
                a.iq.format==Encoding::BF16 && a.ik.format==Encoding::BF16) {
                const verify_input::Weights weights{a.q.data,a.k.data,a.v.data,a.iq.data,a.ik.data};
                const verify_input::Outputs out{w.q,w.k,w.v,state_.index_q,ik};
                if (verify && a.q.format==Encoding::Q8x4)
                    joined=verify_input::project(weights,w.x,out,n,s,policy_.input);
                else if (a.q.format==Encoding::Q6_K && sm_>=80 && (n<=4 || wide))
                    joined=verify_input::project_q6(weights,w.x,out,n,s);
            }
            if (!joined) {
                a.q(w.x,w.q,s,n);
                clock_.projection(a.q,n);
                a.k(w.x,w.k,s,n);
                a.v(w.x,w.v,s,n);
            }
            clock_.mark(s);
            if (!prompts.empty()) {
                for (size_t j=0;j<prompts.size();++j) {
                    auto* p=prompts[j];
                    const int offset=p->offset;
                    auto view=w;
                    view.q+=offset*8192;
                    view.k+=offset*512;
                    view.v+=offset*512;
                    view.x+=offset*width;
                    view.attn+=offset*4096;
                    const int lanes=int(group.size());
                    view.position+=lanes+(lanes && pair_batch(lanes,targets/lanes))+j;
                    auto& lane=*lanes_[p->slot];
                    lane.qsa_interval_rows+=lane.layout.attend(a,i,view,p->start(),p->count,s,
                        nullptr,false,i>=policy_.first_sparse_mma,policy_.fast_attention);
                }
            } else if (group.empty()) {
                lane_->qsa_interval_rows+=state_.attend(a,i,w,start,n,s,keys,joined,
                    i>=policy_.first_sparse_mma,policy_.fast_attention);
            }
            if (!group.empty()) {
                // One shared projection, separate KV and index history.
                const int lanes=int(group.size()), steps=group_steps;
                if (state_.pages && !joined) {
                    a.iq(w.x,state_.index_q,s,targets);
                    a.ik(w.x,ik,s,targets);
                }
                // Keep every lane's speculative rows in the same launch.
                const int chunk=qsa_lane_rows/steps;
                for (int first=0;first<lanes;first+=chunk) {
                    const int count=std::min(chunk,lanes-first), offset=first*steps;
                    QsaLanes views{};
                    views.steps=steps;
                    for (int j=0;j<count;++j) {
                        auto& ctx=lanes_[group[first+j]]->layout;
                        auto& lane=views.rows[j];
                        lane=ctx.attention_lane(a,i,w.position+first+j,j*steps,ik?ik+(offset+j*steps)*128:nullptr);
                        if (ik) lane.index.q+=offset*512;
                    }
                    qsa_lanes(w.q+offset*8192,w.k+offset*512,w.v+offset*512,a.nq,a.nk,
                              w.attn+offset*4096,views,count,s);
                }
            }
        } else {
            auto& a=l.recurrent;
            int j=Context::delta_count(i)-Context::delta_count(plan_.segment.begin);
            auto& r=state_.gdn[j];
            float* q=tape_.records(n)?tape_.projected(j):w.q;
            float* k=tape_.records(n)?tape_.scales(j):w.k;
            if (distinct) {
                // The attention and recurrence scratch preceding y provides
                // 6144 floats per input, enough for a half-size QKVZ batch.
                a.qkvz(w.y,w.attn,s,distinct);
                copy_rows(w.attn,q,w.order,a.qkvz.rows,n,s);
            }
            const auto& p=a.qkvz;
            bool joined=verify && p.format==Encoding::Q8x4 && a.ba.format==Encoding::Q8_0 &&
                verify_input::project({p.data,a.ba.data},w.x,{q,k},n,s,policy_.input);
            if (!distinct && !OperatorProbe::active && p.format==Encoding::Q5_K && a.ba.format==Encoding::Q8_0 &&
                ((n>=2 && n<=4 && (p.verify_mask & a.ba.verify_mask & (1u<<n))) ||
                 (wide && p.verify && p.verify_mask))) {
                verify_q5(p.verify,w.x,q,p.rows,n,s,a.ba.data,k);
                joined=true;
            } else if (!joined && !distinct) {
                // PLE has finished. GDN scratch follows both QKVZ and attention
                // in the arena and the recurrence reuses it on this stream.
                if (policy_.q5_dp4a && n<=3 && p.format==Encoding::Q5_K &&
                    p.cols==2048 && p.rows==12288) {
                    const bool cached=p.verify && (plan_.q5_mask&(1u<<n));
                    volta_q5_qkvz(cached ? p.verify : p.data,w.x,q,n,w.gdn,s,cached);
                } else p(w.x,q,s,n);
            }
            clock_.projection(a.qkvz,distinct ? distinct : n);
            if (!joined) a.ba(w.x,k,s,n);
            clock_.mark(s);
            // After both projections, 2048 FP32 inputs can hold the 4096
            // FP16 gate outputs. Keep the original GEMM tile boundaries.
            if (n>=32 && !trial && group.empty()) half_weights=projection.half_view(n);
            if (!prompts.empty()) {
                for (auto* span:prompts) {
                    const int t=span->offset;
                    auto& cell=lanes_[span->slot]->layout.gdn[j];
                    gdn_prefill(q+t*12288,k+t*64,a.conv,a.decay,a.bias,a.norm,cell.history,
                                cell.state,w.attn+t*4096,span->count,s,w.gdn,w.gdn_rows,
                                half_weights ? w.x+t*width : nullptr,policy_.tiled_attention);
                }
            }
            if (trial || !group.empty()) {
                GdnLanes states{};
                const int lanes=trial?1:int(group.size());
                for (int row=0;row<lanes;++row) {
                    auto& cell=trial?r:lanes_[group[row]]->layout.gdn[j];
                    states.history[row]=cell.history;
                    states.state[row]=cell.state;
                }
                if (lanes==targets) gdn_lanes(q,k,a.conv,a.decay,a.bias,a.norm,states,w.attn,targets,s);
                else if (!trial && pair_batch(lanes,targets/lanes))
                    gdn_resume(q,k,a.conv,a.decay,a.bias,a.norm,states,w.attn,lanes,
                               active_.updates+j*lanes,w.position+lanes,s);
                else gdn_verify(q,k,a.conv,a.decay,a.bias,a.norm,states,w.attn,lanes,targets/lanes,
                                (trial?trial->updates:active_.updates)+j*(targets-lanes),s);
            } else if (prompts.empty() && n==1)
                gdn(w.q,w.k,a.conv,a.decay,a.bias,a.norm,r.history,r.state,w.attn,s);
            else if (prompts.empty())
                gdn_prefill(q,k,a.conv,a.decay,a.bias,a.norm,r.history,r.state,w.attn,n,s,w.gdn,w.gdn_rows,
                            half_weights ? w.x : nullptr,policy_.tiled_attention);
        }
        clock_.mark(s);
#ifdef AE_QWEN_OBSERVE
        if (auto* trace=QwenDiagnosticProbe::active) trace->attended(i,start,n,w,state_,s);
#endif
        if (OperatorProbe::active && !half_weights && group.empty() && prompts.empty())
            OperatorProbe::active->attended(i,start,n,l,w,s);
        if (half_weights) {
            constexpr int rows=cuda::TensorTile::max_tokens;
            for (int t=0;t<n;t+=rows)
                projection.dense->multiply_half(half_weights,w.x+t*width,w.y+t*width,
                                                 projection.cols,projection.rows,std::min(rows,n-t));
        } else projection(w.attn,w.y,s,n);
        clock_.output(projection,half_weights);
        if (!w.deferred_projection(l.ffn,n)) inject(w.residual,w.y,w.low,s,n);
        clock_.mark(s);
    }

    void gather(const Layer& l) {
        int ids[8];
        check(cudaMemcpyAsync(ids,w_.top->ids,sizeof(ids),cudaMemcpyDeviceToHost,stream_));
        stream_.wait();
        for (int p=0;p<3;++p) for (int j=0;j<8;++j) {
            if (unsigned(ids[j])>=256) throw std::runtime_error("invalid expert id");
            std::memcpy(upload_.data()+(p*8+j)*expert_bytes,
                        l.experts[p].data+ids[j]*expert_bytes,expert_bytes);
        }
        check(cudaMemcpyAsync(bundle_.data(),upload_.data(),bundle_bytes,cudaMemcpyHostToDevice,stream_));
        transferred+=bundle_bytes;
    }

    ExpertPath expert_path(int layer,const std::array<Matrix,3>& bank,int n) const {
        auto math=policy_.schedule.at(layer).routed;
        if (!policy_.slot_mma && bank[0].format==Encoding::Q6_K && (math==RoutedMath::i8x2 || math==RoutedMath::i8x3))
            math=RoutedMath::fp32;
        auto path=dense_.experts(bank[0].format,n,math);
        path.math=effective_expert_math(path.math,plan_.mixed,bank[0].format,bank[1].format,bank[2].format);
        return path;
    }

    void experts(const Layer& l,int layer,int n,SharedFork* fork=nullptr,bool tail=false,bool defer=false) {
        auto& w=w_;
        auto s=stream_.handle;
        mixer(l.ffn,w,s,n,0,w.deferred_projection(l.ffn,n));
#ifdef AE_QWEN_OBSERVE
        if (auto* trace=QwenDiagnosticProbe::active) trace->mixed(layer,n,true,w,s);
#endif
        const bool joined=fork && join_router_scores(l,n);
        if (fork) fork->enqueue(l,w,n,s,joined);
        if (joined) joint_router(l.router.data,l.shared_router.data,w.x,w.scores,w.shared_score,n,s);
        else l.router(w.x,w.scores,s,n);
        route(w.scores,w.top,s,n);
#ifdef AE_QWEN_OBSERVE
        if (auto* trace=QwenDiagnosticProbe::active) trace->routes(layer,n,w,s);
#endif

        // None of the normalization or routing above reads expert weights.
        // Let the copy engine finish the panel while those kernels run.
        auto* panel=cache_?cache_->panel(layer,s):nullptr;
        const auto& bank=panel?*panel:l.experts;
        const bool streamed=!panel && layer>=plan_.resident;
        auto* cache=streamed ? cache_.get() : nullptr;
        if (panel && tail) cache_->sample(w.top,n,s);
        const bool pull=cache && cache->pullable(n);
        if (pull) cache->fetch(layer,w,n,s,state_);
        else if (cache) cache->start(w,n,s);
        else if (streamed) gather(l);
        auto path=expert_path(layer,bank,n);
        const bool iq_panel=plan_.mixed && mixed_iq_panel(bank[0].format,bank[1].format,bank[2].format);
        clock_.experts(path.math);
        auto* probe=n>1 && !cache_ && !streamed?OperatorProbe::active:nullptr;
        if (probe) probe->router(layer,n,w,path,s);
        const bool packed=bank[0].format==Encoding::Q6x4;
        const bool slots_mma=!packed && (path.math==RoutedMath::i8x2 || path.math==RoutedMath::i8x3);
        const bool direct=packed && n<=4 && !probe && path.math==RoutedMath::fp32;
        const bool volta=policy_.volta_decode && direct && n<=3;
        const bool slot_route=policy_.direct_slots && cache && n>=2 && n<=3 &&
                              bank[0].format==Encoding::Q6_K && path.math==RoutedMath::fp32;
        const bool tiled_iq=policy_.iq_quartets && !streamed && !panel && n<=16 && path.math==RoutedMath::fp32;
        const bool direct_iq_rows=iq_panel && (n<=4 || tiled_iq) && !probe;
        const bool paired_iq=iq_panel && slots_mma && !streamed;
        const bool short_q6=n>=2 && n<=16 && bank[0].format==Encoding::Q6_K && bank[1].format==Encoding::Q6_K;
        if (auto* observer=OperatorProbe::observer) {
            const char* storage=panel?"panel":pull?"pull":cache?"slots":streamed?"stream":"resident";
            const char* impl=direct_iq_rows?(policy_.iq_quartets?"direct-iq-quartet":"direct-iq"):
                paired_iq?"paired-iq":volta?"volta-q6x4":
                packed?(direct?"direct-q6x4":"grouped-q6x4"):slot_route?"direct-slots":
                short_q6?"gated-q6":n==1?"matvec":slots_mma?"slot-mma":"grouped";
            observer->dispatch(layer,n,bank[0].format,bank[2].format,path.math,storage,impl);
        }
        int* offsets=(direct && n>1) || slot_route || direct_iq_rows ? nullptr : w.offsets;
        if (n>1 && offsets) group_routes(w.top,n,offsets,w.order,w.scores,s);
        clock_.mark(s);
        if (!fork) shared_expert(l,w,s,n);
        clock_.mark(s);
        if (cache && !pull) cache->resolve(layer,w,n,rows_.data(),s);
        auto project=[&](int p,const float* in,float* out) {
            if (cache && !pull) cache->stage(layer,p,s);
            const auto& weight=bank[p];
            if (n==1) {
                const auto* src=cache?cache->projection(p):streamed?bundle_.data()+p*8*expert_bytes:weight.data;
                matvec(weight.format,src,in,out,weight.cols,weight.rows,s,8,
                       cache?w.slots:streamed?nullptr:w.top->ids,p==2?512:0,0,cache?cache->slot_bytes():0);
            } else {
                const auto* src=cache?cache->projection(p):weight.data;
                const int* slots=cache?w.slots:nullptr;
                if (slot_route) down_slots_q6(src,in,out,n,w.top,slots,s);
                else if (slots_mma && plan_.mixed)
                    path.iq_projection(weight.format,p,src,in,out,n,w.offsets,w.order,slots,cache?cache->slot_bytes():0,s);
                else if (slots_mma && !plan_.mixed) path.slot_projection(p,src,in,out,n,w.top,w.offsets,w.order,slots,s);
                else if (weight.format!=Encoding::Q6_K)
                    grouped_iq(weight.format,src,in,out,weight.cols,weight.rows,n*8,w.offsets,w.order,
                               slots,p==2?1:8,s,cache?cache->slot_bytes():0,policy_.iq_reuse);
                else path.grouped_raw(src,in,out,weight.cols,weight.rows,n*8,w.offsets,w.order,slots,p==2?1:8,s);
            }
        };
        if (probe) probe->experts(layer,n,l,w,s);
        if (direct_iq_rows) {
            if (cache && !pull) {
                cache->stage(layer,0,s);
                cache->stage(layer,1,s);
            }
            direct_iq(bank[0].format,cache?cache->projection(0):bank[0].data,
                      cache?cache->projection(1):bank[1].data,w.x,w.hidden,n,w.top,
                      cache?w.slots:nullptr,s,cache?cache->slot_bytes():0,policy_.iq_quartets);
        } else if (paired_iq) {
            const bool use_mma=n>=2048 && !panel && l.gate_panel[0];
            path.iq_gate_up(bank[0].format,bank[0].data,bank[1].data,w.x,w.hidden,n,w.offsets,w.order,s,
                            use_mma?l.gate_panel[0]:nullptr,use_mma?l.gate_panel[1]:nullptr);
        } else if (volta) {
            volta_q6x4(bank[0].data,bank[1].data,w.x,w.hidden,n,w.top,s);
        } else if (packed) {
            path.gate(bank[0].data,bank[1].data,w.x,w.hidden,w.up,n,w.top,offsets,w.order,s);
        } else if (short_q6) {
            if (cache && !pull) {
                cache->stage(layer,0,s);
                cache->stage(layer,1,s);
            }
            gated_q6(cache?cache->projection(0):bank[0].data,
                     cache?cache->projection(1):bank[1].data,w.x,w.hidden,n,
                     offsets,w.order,cache?w.slots:nullptr,s,slot_route?w.top:nullptr);
        } else {
            project(0,w.x,w.hidden);
            project(1,w.x,slots_mma?w.hidden:w.up);
            if (pull && n==1) cache->finish_gates(w,s);
            else if (cache && !pull) cache->finish_prefill(layer);
            if (!slots_mma) swiglu(w.hidden,w.up,n*4096,s);
        }
        clock_.mark(s);
        if ((packed || (paired_iq && policy_.iq_down_strip)) && defer && !cache && !fork &&
            path.down_update(bank[2].format,bank[2].data,w.hidden,w.routed,n,w.top,offsets,w.order,
                             w.x,w.shared,w.shared_score,s)) {
            clock_.mark(s,1);
            return;
        }
        if (direct_iq_rows) {
            if (cache && !pull) cache->stage(layer,2,s);
            const unsigned pairs=bank[2].format==Encoding::Q4_K ? plan_.q4_pairs :
                                 bank[2].format==Encoding::IQ4_XS ? plan_.iq4_pairs : ~0u;
            direct_iq(bank[2].format,cache?cache->projection(2):bank[2].data,nullptr,w.hidden,w.routed,
                      n,w.top,cache?w.slots:nullptr,s,cache?cache->slot_bytes():0,policy_.iq_quartets && (pairs&(1u<<n)));
        } else if (volta) volta_q6x4(bank[2].data,nullptr,w.hidden,w.routed,n,w.top,s);
        else if (packed) path.down(bank[2].data,w.hidden,w.routed,n,w.top,offsets,w.order,s);
        else project(2,w.hidden,w.routed);
        clock_.mark(s);
        if (cache && !pull) cache->join(w,s);
        if (fork) fork->done.after(s);
        if (defer) merge_update(w.x,w.shared,w.shared_score,w.routed,w.top,s,n);
        else merge(w.residual,w.low,w.shared,w.shared_score,w.routed,w.top,s,n);
        clock_.mark(s);
    }

    // Only K/V and index keys survive the last layer in a non-output
    // prompt tile. In progressive and guarded modes the drafter can pair its next IDs
    // with the residual entering that layer. Target KV and verification
    // still use all 40 layers. Never approximate an output or a trial.
    bool keys_only(int n,int outputs) const {
        if (outputs || n<32 || plan_.segment.end!=blocks || OperatorProbe::active) return false;
        return !draft_count_ || (policy_.draft_from_input && n>=1024 && images_.empty());
    }
    void append_last(int start,int n) {
        const auto& l=model_.layers[blocks-1];
        const auto& a=l.attention;
        auto& w=w_;
        const auto s=stream_.handle;
        clock_.mark(s,1);
        mixer(l.attn,w,s,n);
        clock_.mark(s);
        auto lane=state_.attention_lane(a,blocks-1,nullptr);
        a.k(w.x,w.k,s,n);
        a.v(w.x,w.v,s,n);
        if (state_.pages) a.ik(w.x,state_.index_k,s,n);
        clock_.mark(s);
        qsa_append(w.k,w.v,a.nk,lane.keys,lane.values,lane.index,start,n,s,lane.storage);
        clock_.mark(s,6);
    }
    void layer(int i,int start,int n,Slots group={},Rows prompts={},SharedFork* fork=nullptr,
               const JointTape* trial=nullptr,const float* update=nullptr,bool defer=false,const int* tokens=nullptr) {
        clock_.mark(stream_);
        if (i==1) embedding(model_.ple,start,n,group,prompts,trial);
#ifdef AE_QWEN_OBSERVE
        if (auto* trace=QwenDiagnosticProbe::active) {
            if (start<0 || !group.empty() || !prompts.empty() || trial || fork || update || defer || n>16)
                throw std::logic_error("Qwen layer observation requires eager single-lane tiles <=16");
            trace->layer_enter(i,start,n,w_,stream_);
        }
#endif
        clock_.mark(stream_);
        attention(model_.layers[i],i,start,n,group,prompts,trial,update,i==0 ? first_rows(tokens,n) : 0);
        if (cache_ && cache_->sweeping()) cache_->enter(i);
        experts(model_.layers[i],i,n,fork,false,defer);
#ifdef AE_QWEN_OBSERVE
        if (auto* trace=QwenDiagnosticProbe::active) trace->layer_end(i,n,w_,stream_);
#endif
        if (cache_ && cache_->sweeping()) cache_->leave(i);
    }
    // Only a materialized residual may survive a yield or a device handoff.
    void layer_range(int begin,int end,int start,int n,Slots group={},Rows prompts={},SharedFork* fork=nullptr,
                     const JointTape* trial=nullptr,bool ahead=false,const int* tokens=nullptr) {
        // Carry one 2048-wide FFN update to the next mixer. It consumes
        // x and the four injection coefficients before overwriting them.
        // PLE and stage boundaries require a fully materialized residual.
        const float* update=nullptr;
        for (int i=begin;i<end;++i) {
            const bool defer=n>=1024 && i!=0 && i+1<end;
            layer(i,start,n,group,prompts,fork,trial,update,defer,tokens);
            update=defer ? w_.x : nullptr;
            if (ahead && i==1) rows_free_.record(stream_);
        }
    }
    void backbone(int start,int n,Slots group={},Rows prompts={},SharedFork* fork=nullptr,bool ahead=false,
                  int skip=0,int outputs=1,const int* tokens=nullptr,int trace_start=-1) {
        const auto* trial=solo_ && outputs==n && n>1 && group.empty() && prompts.empty()?&journal_:nullptr;
        const int begin=plan_.segment.begin+skip;
        const int end=plan_.segment.end-keys_only(n,outputs);
        clock_.begin(n,trace_start>=0);
        layer_range(begin,end,start,n,group,prompts,fork,trial,ahead,tokens);
        if (end<plan_.segment.end) append_last(start,n);
        clock_.finish(device_,begin,plan_.segment.end,trace_start>=0 ? trace_start : start,n);
    }
    void record_backbone(Graph& graph,int start,int n,Slots group={}) {
        // Matrix::operator() enters the stream-bound SGEMM workspace at
        // 32 rows. SharedFork uses only the expired K/V rows below that.
        auto* fork=n<=16 ? shared_fork_.get() : nullptr;
        graph.record(stream_,[&] { backbone(start,n,group,{},fork,false,0,n); });
    }
    // These graph paths have at least eight pinned PLE rows. Verification
    // uses the first four at most, leaving room for a position and four IDs.
    int* front_input() const { return rows_.data<int>()+plan_.row_slab/sizeof(int)-5; }

    void record_verify(Graph& graph,int n,bool split) {
        if (!split || !solo_ || plan_.input_tile || n>4 || clock_.trace_short(n))
            return record_backbone(graph,-1,n);
        // Layer zero needs only the device embedding. Layer one consumes
        // PLE, and both graphs write the same verification journal in order.
        auto* fork=shared_fork_.get();
        front_[n-2].record(stream_,[&] {
            check(cudaMemcpyAsync(w_.position,front_input(),(n+1)*sizeof(int),cudaMemcpyHostToDevice,stream_));
            const auto& input=model_.input;
            decode_rows(input.format,input.data,w_.residual,width,w_.position+1,n,8192,stream_);
            layer(0,-1,n,{},{},fork,&journal_);
        });
        graph.record(stream_,[&] { backbone(-1,n,{},{},fork,false,1,n); });
    }

    void replay(Replay& path,int start,int n,Slots slots,unsigned warmup) {
        if (!full_batch_) return backbone(start,n,slots);
        unsigned key=unsigned(n)<<8;
        for (auto slot:slots) key|=1u<<slot;
        path.streak=key==path.previous?path.streak+1:1;
        path.previous=key;
        if (key!=path.captured && path.streak==warmup) {
            auto graph=std::make_unique<Graph>();
            record_backbone(*graph,start,n,slots);
            path.graph=std::move(graph);
            path.captured=key;
        }
        if (key==path.captured) path.graph->launch(stream_);
        else backbone(start,n,slots);
    }

public:
    PleTable& table;
    const DraftTaps* taps() const { return taps_.get(); }
    cudaStream_t tap_stream() const { return stream_; }
    void dump_taps(int anchor) {
        taps_->dump(anchor);
        taps_.reset();
    }
    uint64_t transferred=0;
    uint64_t payload() const {
        if (!cache_) return transferred;
        const auto c=cache_->meter();
        return cache_->bytes+(plan_.mixed ? c.packed_bytes : (3*c.loads-2*c.host_gates-c.down_hits)*expert_bytes);
    }
    uint64_t shadow() const {
        if (!cache_) return 0;
        const auto c=cache_->meter();
        return plan_.mixed ? c.packed_reuse : c.swaps*3*expert_bytes;
    }
    uint64_t down_hits() const { return cache_?cache_->meter().down_hits:0; }
    uint64_t cpu_picks() const { return cache_?cache_->cpu_picks+cache_->meter().host_gates:0; }
    uint64_t cpu_gate_batches() const { return cache_?cache_->meter().gate_batches:0; }
    uint64_t cpu_gate_late() const { return cache_?cache_->meter().late_gates:0; }
    Completion::PanelTraffic panels() const { return cache_?cache_->traffic():Completion::PanelTraffic{}; }
    Completion::HostTraffic host_traffic() const { return cache_?cache_->host_traffic():Completion::HostTraffic{}; }
    uint64_t prefetched() const { return cache_?cache_->prefetch_bytes:0; }
    uint64_t misses() const { return cache_?cache_->missing_layers+cache_->meter().misses:transferred/bundle_bytes; }
    uint64_t streamed() const { return cache_?cache_->layers+cache_->meter().layers:transferred/bundle_bytes; }
    Stage(const Model& model,const Assignment& a,const Request& req,const DraftFiles& draft,
          unsigned cores,int reference,PleTable& ple,
          const std::function<bool()>& cancelled)
        : device_(a.device),plan_(a.memory),dense_(stream_,req.sgemm,reference,prefill_schedule(req).at(blocks)),
          policy_(a,req),
          model_(model,plan_,a.device,cancelled,req.sgemm?&dense_:nullptr,req,policy_.volta_decode),
          compact_(req.compact),
          index_(model.parts.front()),rows_(plan_.row_slab),upload_(plan_.transfer),
          window_(req.window),outputs_(output_rows(req)),sm_(a.sm),
          bundle_(plan_.transfer),
          scratch_(Workspace(window_,nullptr,outputs_,false,sm_).bytes),
          kv_(Context::shared_bytes(req,plan_.segment)),
          attention_scratch_(Context(req,plan_.segment).scratch_bytes),
          wide_(window_,scratch_.data(),outputs_,false,sm_),
          narrow_(plan_.borrows_workspace() ? Workspace::decode_view(window_,scratch_.data(),outputs_,sm_) : wide_),
          w_(narrow_),state_(req,plan_.segment,a.packing),
          verify_count_(verify_rows(req)),draft_count_(planned_mtp(req,a,draft)),
          adaptive_(req.adaptive_mtp),
          joint_auto_(req.batch_verify && adaptive_),solo_(journal_solo(req)),
          queue_limit_(plan_.segment.drafts(req)?draft_queue(req):0),
          draft_pairs_(draft_pairs(req)),
          rollback_(rollback_bytes(req,state_)),
          journal_(state_,verify_count_,req.batch_verify,req.batch_verify || solo_ ? rollback_.data() : nullptr),
          tape_(state_,replay_rows(req)),table(ple) {
        if (policy_.tiles==StagePolicy::Tiles::volta) dense_.enable_volta_tail();
        if (policy_.tiles==StagePolicy::Tiles::resident) model_.enable_resident_tiles(dense_,policy_.schedule.half_start);
        if (planner::striped_verify(a.sm) && plan_.mixed) {
            for (auto& layer:model_.layers) {
                if (req.matmul==MatmulMode::guarded) {
                    for (auto* mixer:{&layer.attn,&layer.ffn}) if (mixer->verify_panel) {
                        mixer->hc_candidate=cuda::hc_candidate::striped;
                        mixer->verify_mask|=1u<<8;
                    }
                }
                for (auto* m:{&layer.recurrent.ba,&layer.attention.iq,&layer.attention.ik,&layer.shared[2]})
                    if (m->format==cuda::Encoding::Q8_0 &&
                        ((m->cols==2048 && m->rows<=512) || (m->cols==512 && m->rows==2048)))
                        m->verify_mask=(1u<<2)|(1u<<3)|(1u<<4);
            }
        }
        if (req.prefill_helper) handoff_stream_=std::make_unique<Stream>();
        if (a.shared_branch) shared_fork_=std::make_unique<SharedFork>();
        if (plan_.slots) {
            auto* spare=scratch_.data()+narrow_.bytes;
            // A declined gate-only request must not silently run a full
            // expert (including its activation function) on the CPU.
            const auto cpu=req.codec_policy==CodecPolicy::mapped ? plan_.host_slots : req.cpu_experts;
            cache_=std::make_unique<ExpertCache>(plan_,model_,req,cpu,std::max(1u,cores-1),spare);
        }
        const unsigned tap_rows=std::max<unsigned>(req.window,max_verify_rows);
        // Device taps own stable addresses for the lifetime of every graph.
        if (draft.device()) taps_=std::make_unique<DraftTaps>(draft.taps,tap_rows,true);
        for (unsigned i=0;i<req.parallel;++i) {
            lanes_.push_back(std::make_unique<Lane>(req,state_,kv_.data<float>(),attention_scratch_.data(),a.interleave));
            attach(i,{});
            if (plan_.segment.drafts(req)) {
                const auto view=req.kv_pool_tokens?state_.kv(blocks/4-plan_.segment.begin/4):KvView{};
                lane_->mtp=i?std::make_unique<Mtp>(*lanes_.front()->mtp,Mtp::Share{},view):
                             std::make_unique<Mtp>(model,model_.input,model_.output,req.context,view);
            }
            state_.initialize(stream_);
            stream_.wait();
            if (a.graph) {
                record_backbone(lane_->graph,0,1);
                if (plan_.gate_slots) {
                    cache_->capture_gates(false);
                    record_backbone(lane_->device_only,0,1);
                    cache_->capture_gates(true);
                }
                // Capture the steady widths. Ambiguous source matches fall back
                // to seven guesses even when a longer run was requested.
                const bool split=third_draft() || (draft.device() && plan_.mixed &&
                    plan_.resident==blocks && stream_boost(req.matmul));
                auto capture=[&](unsigned guesses) {
                    if (guesses && !lane_->verify[guesses])
                        record_verify(lane_->verify[guesses],1+guesses,split);
                };
                for (int guesses=draft_count_;guesses>0;--guesses) {
                    if (lane_->mtp) {
                        for (unsigned k=0;k<=draft_pairs_;++k)
                            lane_->drafts[draft_count_-guesses][k].record(stream_,[&] {
                                propose(guesses,guide_draft(),k);
                            });
                    }
                    capture(guesses);
                    if (!adaptive_) break;
                }
                if (req.lookup>7) capture(7);
                if (draft.device() || (extend_pair(req) && plan_.resident==blocks && !plan_.segment.begin)) capture(3);
                capture(req.lookup);
            }
        }
        // Capture after recording CUDA graphs so the diagnostic can detach
        // without leaving a pinned pointer in a reusable graph.
        if (draft.host()) taps_=std::make_unique<DraftTaps>(draft.taps,tap_rows,false);
        if (a.graph && req.batch_decode && req.parallel>1) {
            std::array<unsigned,8> order{0,1,2,3,4,5,6,7};
            record_backbone(full_batch_,0,req.parallel,std::span(order).first(req.parallel));
        }
    }

    bool drain() noexcept {
        bool ok=cudaSetDevice(device_)==cudaSuccess;
        auto wait=[&](cudaStream_t stream) {
            if (cudaStreamSynchronize(stream)!=cudaSuccess) ok=false;
        };
        wait(stream_);
        if (shared_fork_) wait(shared_fork_->side);
        if (retire_) wait(*retire_);
        if (handoff_stream_) wait(*handoff_stream_);
        if (cache_ && !cache_->drain()) ok=false;
        return ok;
    }

    ~Stage() { (void)drain(); }
    Segment segment() const { return plan_.segment; }
    // Select once before any lazy joint graph is captured. The same mask
    // and journal ownership checks apply when a wide group shrinks.
    void enable_small_pairs() { small_pairs_=true; }
    uint64_t qsa_interval_rows(unsigned slot) const { return lanes_[slot]->qsa_interval_rows; }
    void account(Completion& out,unsigned owned,unsigned tile,bool outputs,int skip=0) const {
        const auto end=plan_.segment.end-keys_only(tile,outputs);
        // Select kernels for the physical tile, but charge only this request's
        // rows and the layers this stage ran after any prefix handoff.
        for (auto i=plan_.segment.begin+skip;i<end;++i) {
            const auto& layer=model_.layers[i];
            const auto& p=layer.projection;
            const auto path=tile>=32 && p.dense
                ? p.dense->path(p.format,p.cols,p.rows,tile,p.expanded!=nullptr)
                : cuda::MatrixPath{cuda::Layout::original,false};
            auto& dense=out.prefill_dense;
            switch (path.layout) {
                case cuda::Layout::half: dense.f16+=owned; break;
                case cuda::Layout::pair: dense.f16x2+=owned; break;
                case cuda::Layout::q8_digits:
                    (path.q8==cuda::Q8Kernel::block32 ? dense.q8_block32 : dense.q8_digits)+=owned;
                    break;
                default: dense.fp32+=owned; break;
            }
            auto& rows=out.prefill_experts;
            switch (expert_path(i,layer.experts,tile).math) {
                case RoutedMath::fp32: rows.fp32+=owned; break;
                case RoutedMath::f16:  rows.f16+=owned; break;
                case RoutedMath::i8:   rows.i8+=owned; break;
                case RoutedMath::i8x2: rows.i8x2+=owned; break;
                case RoutedMath::i8x3: rows.i8x3+=owned; break;
                case RoutedMath::i8x4: rows.i8x4+=owned; break;
            }
        }
    }
    // Every ordinary state consumer sees committed matrices. Only a
    // compatible batch and the independent MTP head may bypass this drain.
    void activate() { select_device(); materialize_pairs(); }
    // Only read after step() and before releasing the execution turn.
    std::span<const float> projected_row(int i) {
        activate();
        logits_.resize(vocab);
        check(cudaMemcpyAsync(logits_.data(),w_.logits+size_t(i)*vocab,vocab*sizeof(float),cudaMemcpyDeviceToHost,stream_));
        stream_.wait();
        return logits_;
    }

    void wait() { activate(); clock_.wait(stream_); }

    // Pageable token and position copies can serialize otherwise
    // independent CUDA contexts on Windows. No extra page lock in solo mode.
    void enable_duplex() {
        activate();
        pinned_control_=std::make_unique<Pinned>(sizeof(BatchControl));
        control_=std::construct_at(pinned_control_->data<BatchControl>());
        if (plan_.segment.end<blocks) retire_=std::make_unique<Stream>();
    }

    void attach(unsigned slot,std::span<const ImageView> images) {
        if (pending_.lanes) activate();
        lane_=lanes_[slot].get();
        state_=lane_->layout;
        images_=images;
        auto& grid=state_.grid;
        for (const auto& im:images) grid.images[grid.count++]={im.start,im.nx,im.ny};
    }
    void bind(std::span<const int> pages) {
        if (!state_.pages) return;
        activate();
        check(cudaMemcpyAsync(state_.pages,pages.data(),pages.size_bytes(),cudaMemcpyHostToDevice,stream_));
        stream_.wait();
    }
    void fork(PrefixFlights::Lane source,PrefixFlights::Lane dest,unsigned first,unsigned last) {
        activate();
        auto& src=*lanes_[source.slot];
        auto& dst=*lanes_[dest.slot];
        dst.inherit(src,{source.pages,dest.pages,first,last},stream_);
        previous_[dest.slot]=nullptr;
        if (guide_owner_==&dst) guide_owner_=nullptr;
    }

    void reset() {
        activate();
        forget_guidance();
        lane_->pending=0;
        if (taps_) taps_->clear();
        state_.reset(stream_);
    }
    void settle(int start,int n,int kept) {
        activate();
        if (!solo_) {
            if (kept<n) tape_.repair(state_,lane_->state,rollback_,model_,w_.attn,start,n,kept,stream_);
            return;
        }
        // Step zero is irrevocable. Subsequent state changes are exact
        // rank-one updates and only the accepted prefix is materialized.
        if (kept<n) journal_.repair(state_,0,start,n,kept,stream_);
        if (kept>1 && journal_.deltas) {
            GdnPrefix prefix{};
            prefix.history[0]=state_.gdn->history;
            prefix.accepted[0]=kept-1;
            gdn_commit(prefix,journal_.updates,journal_.deltas,1,n,stream_);
        }
    }
    void rollback(bool restore,int rows) {
        activate();
        if (solo_) journal_.save_tail(state_,0,rows,stream_);
        else lane_->copy_state(rollback_,restore,stream_);
    }
    void prefix(bool restore) {
        activate();
        if (restore) {
            if (taps_) taps_->clear();
            forget_guidance();
        }
        lane_->exact_prefix(restore,stream_);
    }

    size_t checkpoint_bytes() const { return lane_->checkpoint_bytes(); }
    size_t residual_room(unsigned slot,Boundary kind) const { return lanes_[slot]->mark(kind).offset; }
    bool has_backlog() const { return lane_->pending!=0; }

    // A completed input tile has consumed every shifted pair. Its KV and
    // completed index pools remain in place, only their partial tails roll back.
    void document_mark(std::byte* slot,bool restore) {
        activate();
        if (restore) {
            forget_guidance();
            lane_->pending=0;
        }
        auto copy=[&](std::byte* live,size_t bytes) {
            check(cudaMemcpyAsync(restore?live:slot,restore?slot:live,bytes,
                                  restore?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost,stream_));
            slot+=bytes;
        };
        copy(lane_->state.data(),state_.recurrent_bytes);
        if (lane_->mtp) {
            copy(lane_->prior.data(),row_bytes);
            lane_->mtp->copy_tail(slot,restore,stream_);
        }
    }

    void seal_document(size_t capacity) {
        activate();
        lane_->seal_document(capacity,stream_);
    }
    void checkpoint(Boundary kind,size_t capacity,std::span<const int> rewind={}) {
        activate();
        lane_->checkpoint(kind,capacity,!rewind.empty(),stream_);
        if (!rewind.empty()) {
            forget_guidance();
            lane_->flush(rewind,w_.tokens,stream_);
        }
    }

    // Each draft consumes the preceding ID directly. Only the first
    // shifted pair is certain, so restore the index tail after that pair.
    // Token controls keep their address when the mapped cache borrows
    // the wide workspace. Capture and read back the same ID/score pair.
    struct DraftPick { int id; float upper; };
    DraftPick* draft_pick() const { return reinterpret_cast<DraftPick*>(w_.tokens); }
    bool progressive_draft() const { return policy_.progressive; }

    void propose(int n,bool guided,int queued) {
        auto& mtp=*lane_->mtp;
        const int first=policy_.progressive ? n-1 : 0;
        // Only the first prediction shares rows with queued committed pairs.
        const float* prior=first ? mtp.hidden()+(first==1 ? queued*8192 : 0) : lane_->prior.data<float>();
        auto* pick=policy_.progressive?draft_pick():nullptr;
        auto token=[&](int i) { return pick?&pick->id:w_.tokens+i; };
        for (int i=first;i<n;++i) {
            if (i==1) mtp.checkpoint(stream_);
            const auto* ids=i?token(i-1):w_.position+(policy_.progressive?draft_count_:n)+queued;
            const auto* positions=w_.position+(i ? queued+i : 0);
            prior=mtp.propose(prior,ids,positions,stream_,guided?w_.logits:nullptr,i?0:queued);
            greedy(mtp.logits(),token(i),vocab,1,stream_,w_.scores,pick?&pick->upper:nullptr);
            if (policy_.calibrate && !i) mtp.adjust_forecast(queued,stream_);
        }
        // Keep the index tail live between the second and third predictions.
        if (n>1 && !(third_draft() && n==2)) mtp.restore(stream_);
    }

    struct DraftLength {
        unsigned issued=0, retained=0;
        draft::PrefixConfidence confidence{};
    };
    DraftLength draft(std::span<int> guesses,int pending,std::span<const int> history,draft::DraftCost* cost) {
        activate();
        // A batch may shrink to a single active lane. Its committed pairs
        // can travel with the first proposal just like a one-slot server.
        if (lane_->pending>draft_pairs_) lane_->flush(history,w_.tokens,stream_);
        const int queued=int(lane_->pending);
        lane_->pending=0;
        // All split graphs use identical control offsets even at the token cap.
        const int n=policy_.progressive?draft_count_:int(guesses.size());
        std::array<int,draft_controls+1> args{};
        std::iota(args.begin(),args.begin()+n+queued,int(history.size())-1-queued);
        std::copy(history.end()-queued,history.end(),args.begin()+n+queued);
        args[n+2*queued]=pending;
        check(cudaMemcpyAsync(w_.position,args.data(),(n+2*queued+1)*sizeof(int),cudaMemcpyHostToDevice,stream_));
        const bool guided=guide_draft() && guide_owner_==lane_;
        if (policy_.calibrate && (!guided || !observed_)) lane_->mtp->clear_bias(stream_);
        auto run=[&](int end) {
            auto& graph=lane_->drafts[adaptive_ ? draft_count_-end : 0][queued];
            if (graph && guided==guide_draft() && (end==draft_count_ || adaptive_)) graph.launch(stream_);
            else propose(end,guided,queued);
        };
        if (!policy_.progressive) {
            run(n);
            check(cudaMemcpyAsync(guesses.data(),w_.tokens,guesses.size_bytes(),cudaMemcpyDeviceToHost,stream_));
            stream_.wait();
            for (int id:guesses) checked_id(id);
            return {unsigned(n),unsigned(n)};
        }
        DraftLength result{};
        for (int& id:guesses) {
            run(++result.issued);
            DraftPick pick;
            check(cudaMemcpyAsync(&pick,draft_pick(),sizeof(pick),cudaMemcpyDeviceToHost,stream_));
            stream_.wait();
            id=checked_id(pick.id);
            // A mapped verification row can require another PCIe transfer.
            // Joint confidence never increases, so skip unreachable continuations.
            const auto step=result.confidence.append(pick.upper,result.issued==1 ? .20f : policy_.continuation_floor,
                                                      std::max(.60f,policy_.continuation_floor));
            result.retained+=step.keep;
            if (!step.extend || result.issued==guesses.size()) break;
            // Price the second guess even when a third is available.
            if (third_draft() && result.issued==2) {
                if (!cost || !cost->third(result.confidence.score)) break;
            } else if (cost && !cost->extend(result.issued,result.confidence)) break;
        }
        // The third graph normally restores the checkpoint. A pair ending
        // here (including at the output limit) must restore it instead.
        if (third_draft() && result.issued==2) lane_->mtp->restore(stream_);
        return result;
    }

    // Pair H[i] with token[i+1], including the edge between two windows.
    void accept(std::span<const int> history,int n,bool drafted,int offset=0,bool copied=false) {
        if (taps_) taps_->accept(int(history.size()),n,stream_);
        if (!lane_->mtp || !images_.empty()) return;
        // Row zero is the known input, even if both guesses were rejected.
        // Never pair the first forecast with a speculative or bonus row.
        if (policy_.calibrate) {
            observed_=drafted;
            if (drafted) lane_->mtp->observe_target(w_.residual+offset*8192,stream_);
        }
        // Keep the distribution that actually produced the last committed
        // token. A rejected suffix, another lane or a restored snapshot must
        // never supply draft rankings. The next projection invalidates them.
        if (guide_draft() && (drafted || copied)) {
            if (offset+n>1) check(cudaMemcpyAsync(w_.logits,w_.logits+(offset+n-1)*vocab,vocab*sizeof(float),
                                                 cudaMemcpyDeviceToDevice,stream_));
            guide_owner_=lane_;
        }
        int start=int(history.size())-n;
        lane_->flush(history.first(start),w_.tokens,stream_);
        // The first pair is already committed by proposal. Keep the accepted
        // suffix in order, ready for either a joint projection or a rewind.
        if (drafted && n>1 && unsigned(n-1)<=draft_pairs_) {
            lane_->retain(w_.residual+offset*8192,n,stream_);
            return;
        }
        if (n>1 || (start && !drafted)) {
            check(cudaMemcpyAsync(w_.tokens,history.last(n).data(),n*sizeof(int),cudaMemcpyHostToDevice,stream_));
            if (start && !drafted) lane_->mtp->consume(lane_->prior.data<float>(),w_.tokens,start-1,1,stream_);
            if (n>1) lane_->mtp->consume(w_.residual+offset*8192,w_.tokens+1,start,n-1,stream_,&w_);
        }
        check(cudaMemcpyAsync(lane_->prior.data(),w_.residual+(offset+n-1)*8192,row_bytes,cudaMemcpyDeviceToDevice,stream_));
    }

    // A target-only step and a lookup hit both defer the shifted MTP
    // pairs. Flush only when another append would exceed the lane budget.
    void enqueue(Lane& lane,std::span<const int> history,const float* residual,unsigned n) {
        if (lane.pending+n>queue_limit_) lane.flush(history.first(history.size()-n),w_.tokens,stream_);
        auto* dst=lane.prior.data()+row_bytes*(lane.pending+1);
        check(cudaMemcpyAsync(dst,residual,n*row_bytes,cudaMemcpyDeviceToDevice,stream_));
        lane.pending+=n;
    }

    // The writer crosses the whole model. Only the reader's current band
    // shares its projection. Keep the full-width residual in the lane's
    // preallocated slab between grants, including a change of writer.
    void advance(RequestRow& r,int n,Slots order) {
        r.offset=n;
        auto* parked=lanes_[r.slot]->parked.data<float>();
        auto* tail=w_.residual+n*8192;
        const int stop=std::min(blocks,r.layer+r.stride);
        if (r.layer) check(cudaMemcpyAsync(tail,parked,r.count*row_bytes,cudaMemcpyDeviceToDevice,stream_));
        clock_.begin(n+r.count);
        for (int i=0;i<r.layer;++i) layer(i,-1,n,order);
        auto* reader=&r;
        for (int i=r.layer;i<stop;++i) layer(i,-1,n+r.count,order,{&reader,1});
        for (int i=stop;i<blocks;++i) layer(i,-1,n,order);
        clock_.finish(device_,0,blocks,-1,n+r.count);
        r.layer=stop==blocks?0:stop;
        if (r.layer) check(cudaMemcpyAsync(parked,tail,r.count*row_bytes,cudaMemcpyDeviceToDevice,stream_));
        // Only writer PLE rows are still in flight during this final band.
        else if (!r.complete()) read_prompt(r,n,r.count);
    }

    // One physical layout for target-only steps and simultaneous trials.
    // The first stage supplies PLE. A later stage sees identical row order.
    void batch(Rows group,int steps,const void* incoming,void* outgoing,int stripe,RequestRow* reader) {
        select_device();
        const int mask=pair_mask(group,steps);
        if (steps>1) active_=journal_.slice(stripe);
        const int lanes=int(group.size()), n=lanes*steps;
        const bool staged=reader && reader->prepared.revision && reader->prepared.revision==rows_revision_ &&
            reader->prepared.start==reader->start() && reader->prepared.count==int(reader->count) && reader->offset==n;
        auto& tokens=control_->tokens;
        auto& positions=control_->positions;
        std::array<unsigned,8> slots;
        for (int j=0;j<lanes;++j) {
            auto& r=*group[j];
            positions[j]=r.position();
            slots[j]=r.slot;
            active_.save_tail(lanes_[r.slot]->layout,j,steps,stream_);
            if (incoming) continue;
            auto history=r.history;
            if (steps>1) history=r.trial.sequence.first(r.position()+steps);
            else {
                ++r.stats.coalesced_tokens;
                r.stats.coalesced_rows+=lanes;
            }
            std::copy_n(history.end()-steps,steps,tokens.begin()+j*steps);
            const auto before=table.stats;
            read_rows(history,steps,j*steps);
            r.stats.row_reads+=table.stats.rows-before.rows;
            r.stats.row_hits+=table.stats.hits-before.hits;
        }
        if (incoming) check(cudaMemcpyAsync(w_.residual,incoming,n*row_bytes,cudaMemcpyHostToDevice,stream_));
        else {
            const auto& input=model_.input;
            check(cudaMemcpyAsync(w_.tokens,tokens.data(),n*sizeof(int),cudaMemcpyHostToDevice,stream_));
            const bool entry=reader && !reader->layer;
            if (entry) {
                if (!staged) read_prompt(*reader,n);
                reader->prepared={};
                check(cudaMemcpyAsync(w_.tokens+n,reader->input.data(),reader->count*sizeof(int),
                                      cudaMemcpyHostToDevice,stream_));
            }
            decode_rows(input.format,input.data,w_.residual,width,w_.tokens,n+(entry?reader->count:0),8192,stream_);
        }
        // Positions are per lane, then the mask, including zero after a drain.
        int count=lanes;
        if (pair_batch(lanes,steps)) positions[count++]=mask;
        if (reader) positions[count++]=reader->start();
        check(cudaMemcpyAsync(w_.position,positions.data(),count*sizeof(int),cudaMemcpyHostToDevice,stream_));
        const auto order=std::span(slots).first(lanes);
        if (reader && reader->stride<blocks) advance(*reader,n,order);
        else if (reader) backbone(-1,n+reader->count,order,{&reader,1});
        else if (steps>1) replay(joint_[stripe],-1,n,order,3);
        else if (full_batch_ && group.size()==lanes_.size()) full_batch_.launch(stream_);
        else replay(partial_[stripe],0,n,order,joint_auto_ || stripe?3:8);
        if (mask) pending_.lanes=0;
        if (outgoing) {
            check(cudaMemcpyAsync(outgoing,w_.residual,n*row_bytes,cudaMemcpyDeviceToHost,stream_));
            stream_.wait();
        }
    }

    void decode(Rows group,const void* incoming,void* outgoing,int stripe=0,RequestRow* reader=nullptr) {
        batch(group,1,incoming,outgoing,stripe,reader);
        if (outgoing) return;
        if (queue_limit_) for (size_t j=0;j<group.size();++j)
            enqueue(*lanes_[group[j]->slot],group[j]->history,w_.residual+j*8192,1);
        finish(group);
    }

    // One next-token head over all lanes. Each cell consumes only its own
    // previous residual and the guaranteed pending ID, even on rejection.
    void draft_group(Rows group,int depth,bool forecast=false) {
        select_device();
        const int n=int(group.size());
        std::array<Mtp*,8> heads;
        DraftGuides guides{};
        std::array<Mtp::Pending,max_joint_rows> pending;
        auto& ids=control_->tokens;
        auto& positions=control_->positions;
        // A two-guess hit owes two shifted appends. Pack them before the new
        // query when each lane has room for all three rows, as in a forecast.
        const bool pairs=3*group.size()<=std::min(queue_limit_,max_joint_rows);
        int older=0,queued=0;
        if (pairs) for (auto* r:group) queued+=lanes_[r->slot]->pending==2;
        for (int j=0;j<n;++j) {
            auto& r=*group[j];
            auto& lane=*lanes_[r.slot];
            heads[j]=lane.mtp.get();
            // A joint projection shares the full bank across rows. Keep it
            // for fixed-depth batches, where missed guesses cost whole steps.
            if (n<=DraftGuides::capacity && adaptive_) guides.previous[j]=previous_[r.slot];
            const int kept=r.trial.kept;
            auto history=r.history.first(r.position());
            ids[j]=r.history.back();
            if (forecast) {
                history=r.trial.sequence.first(r.position()+std::max(kept,1));
                ids[j]=kept?r.trial.result[kept-1]:r.id;
            }
            for (int i=0;i<depth;++i) positions[i*n+j]=int(history.size())-1+i;
            if (lane.pending>(pairs?2u:1u)) lane.flush(history,w_.tokens,stream_);
            auto* h=lane.prior.data<float>();
            for (int k=int(lane.pending);k>0;--k) {
                const int index=k==2?older++:queued++;
                pending[index]={heads[j],positions[j]-k};
                ids[n+index]=history[history.size()-k];
                check(cudaMemcpyAsync(w_.residual+(n+index)*8192,h,row_bytes,cudaMemcpyDeviceToDevice,stream_));
                h+=8192;
            }
            if (forecast && lane.pending)
                check(cudaMemcpyAsync(lane.prior.data(),h,row_bytes,cudaMemcpyDeviceToDevice,stream_));
            lane.pending=0;
            check(cudaMemcpyAsync(w_.residual+j*8192,h,row_bytes,cudaMemcpyDeviceToDevice,stream_));
        }
        check(cudaMemcpyAsync(w_.position,positions.data(),depth*n*sizeof(int),cudaMemcpyHostToDevice,stream_));
        check(cudaMemcpyAsync(w_.tokens,ids.data(),(n+queued)*sizeof(int),cudaMemcpyHostToDevice,stream_));
        auto heads_view=std::span(heads).first(n);
        Mtp::Backlog backlog{std::span(pending).first(older),std::span(pending).subspan(older,queued-older),forecast};
        for (int i=0;i<depth;++i) {
            if (i==1) for (auto* head:heads_view) head->checkpoint(stream_);
            auto* prev=i?heads.front()->hidden():w_.residual;
            auto* in=i?w_.tokens+(i-1)*n:w_.tokens;
            auto* logits=Mtp::propose_lanes(heads_view,prev,in,w_.position+i*n,
                                           i?Mtp::Backlog{}:backlog,w_.logits,stream_,guides);
            greedy(logits,w_.tokens+i*n,vocab,n,stream_,w_.scores);
        }
        // A forecast belongs to a request that may end, leave the
        // pipeline, or choose lookup. Retain only its committed KV pairs.
        if (forecast || depth>1) for (auto* head:heads_view) head->restore(stream_);
        check(cudaMemcpyAsync(ids.data(),w_.tokens,depth*n*sizeof(int),cudaMemcpyDeviceToHost,stream_));
        stream_.wait();
        for (int j=0;j<n;++j) {
            auto& r=*group[j];
            r.stats.drafted+=depth;
            if (forecast) r.trial.forecast=checked_id(ids[j]);
            else for (int i=0;i<depth;++i) r.trial.sequence[r.history.size()+i]=checked_id(ids[i*n+j]);
        }
    }

    // The final stage samples every full target distribution. Each lane
    // decides independently how many input rows become part of its history.
    void verify(Rows group,int steps,const Tokenizer& tokenizer,const void* in,void* out,int stripe=0,
                RequestRow* reader=nullptr) {
        batch(group,steps,in,out,stripe,reader);
        if (out) return;
        const int lanes=int(group.size()), n=lanes*steps;
        std::array<Draw,max_joint_rows> draws;
        for (int j=0;j<lanes;++j) std::copy_n(group[j]->draw.begin(),steps,draws.begin()+j*steps);
        // Consume every reader pair before compacting its last residual.
        // Keep the full distribution for the prefix cache. Only writers
        // participate in verification and advance their sampling streams.
        const bool joint=reader && !reader->layer && reader->complete() && reader->draw.empty() &&
                         n<std::min(verify_count_,int(max_joint_rows));
        if (joint) {
            attach(reader->slot,{});
            accept(reader->chunk(),reader->count,false,reader->offset);
            if (reader->count>1) check(cudaMemcpyAsync(w_.residual+n*8192,
                w_.residual+(n+reader->count-1)*8192,row_bytes,cudaMemcpyDeviceToDevice,stream_));
            draws[n]={};
        }
        auto target=project(n+joint,n+joint,std::span<const Draw>(draws).first(n+joint));
        if (joint) {
            reader->logits.resize(vocab);
            check(cudaMemcpyAsync(reader->logits.data(),w_.logits+n*vocab,
                                  vocab*sizeof(float),cudaMemcpyDeviceToHost,stream_));
        }
        check(cudaGetLastError());
        stream_.wait();
        for (int j=0;j<lanes;++j) {
            auto& r=*group[j];
            auto& t=r.trial;
            t.commit(target.ids.subspan(j*steps,steps),t.sequence.subspan(r.position(),steps),n,r.stats,tokenizer);
            previous_[r.slot]=w_.logits+(j*steps+t.kept-1)*vocab;
        }
    }

    void commit(Rows group,int steps,int stripe=0,bool forecast=false) {
        activate();
        // Another group can already own the front stream. This group
        // retires disjoint slot states using its own half of the journal.
        auto& s=forecast && retire_?*retire_:stream_;
        auto tape=journal_.slice(stripe);
        const int lanes=int(group.size());
        GdnPrefix prefix{};
        bool any=false;
        for (int j=0;j<lanes;++j) {
            auto& r=*group[j];
            auto& ctx=lanes_[r.slot]->layout;
            const int kept=r.trial.kept;
            if (ctx.gdn) prefix.history[j]=ctx.gdn->history;
            prefix.accepted[j]=kept-1;
            any|=kept>1;
            if (kept<steps) tape.repair(ctx,j,r.position(),steps,kept,s);
        }
        if (any && tape.deltas) {
            if (!forecast && !stripe && pair_batch(lanes,steps)) {
                gdn_defer(prefix,tape.updates,tape.deltas,lanes,s);
                pending_.prefix=prefix;
                pending_.lanes=lanes;
                ++pending_.turn;
                for (auto* r:group) r->gdn_turn=pending_.turn;
            } else gdn_commit(prefix,tape.updates,tape.deltas,lanes,steps,s);
        }
        if (forecast && retire_) s.wait();
        if (!queue_limit_) return;
        for (int j=0;j<lanes;++j) {
            auto& r=*group[j];
            auto& t=r.trial;
            auto& lane=*lanes_[r.slot];
            if (forecast || t.copied) {
                enqueue(lane,t.sequence.first(r.position()+t.kept),w_.residual+j*steps*8192,t.kept);
            } else {
                lane.retain(w_.residual+j*steps*8192,t.kept,stream_);
            }
        }
    }

    // Only the last row of each completed prompt needs the vocabulary
    // projection. The residuals have already been consumed by MTP here.
    void prompt(Rows group,const void* incoming,void* outgoing,int slice=0,unsigned slot=0,
                const std::function<void(unsigned,int*)>& yield={}) {
        activate();
        ResidualBinding bind{w_,w_.residual};
        if (yield) w_.residual=lanes_[slot]->parked.data<float>();
        int n=0;
        std::array<int,max_window> tokens;
        std::array<int,8> positions;
        for (size_t j=0;j<group.size();++j) {
            auto& r=*group[j];
            r.offset=n;
            positions[j]=r.start();
            n+=r.count;
            if (incoming) continue;
            read_prompt(r,r.offset);
            std::copy_n(r.input.begin(),r.count,tokens.begin()+r.offset);
        }
        if (incoming) check(cudaMemcpyAsync(w_.residual,incoming,n*row_bytes,cudaMemcpyHostToDevice,stream_));
        else {
            const auto& input=model_.input;
            check(cudaMemcpyAsync(w_.tokens,tokens.data(),n*sizeof(int),cudaMemcpyHostToDevice,stream_));
            decode_rows(input.format,input.data,w_.residual,width,w_.tokens,n,8192,stream_);
        }
        check(cudaMemcpyAsync(w_.position,positions.data(),group.size()*sizeof(int),cudaMemcpyHostToDevice,stream_));
        if (!yield) {
            // Keep recent experts at every depth for the first decode.
            // A complete packed window stays in the live residual slab.
            std::optional<ExpertCache::Sweep> sweep;
            if (cache_ && !cache_->sweeping())
                sweep.emplace(*cache_,w_,n,n,state_.keys,0,stream_,false);
            backbone(0,n,{},group);
        } else {
            // Keep layers 0 and 1 together. Layer 1 consumes the shared PLE
            // upload. Only the packed residual survives a scheduler handoff.
            int stride=std::max(2,blocks*slice/n);
            auto* parked=w_.residual;
            for (int begin=0;begin<blocks;begin+=stride) {
                if (begin) {
                    clock_.wait(stream_);
                    w_.residual=bind.prior;
                    yield(begin,&stride);
                    activate();
                    attach(slot,{});
                    w_.residual=parked;
                    check(cudaMemcpyAsync(w_.position,positions.data(),group.size()*sizeof(int),
                                          cudaMemcpyHostToDevice,stream_));
                }
                const int end=std::min(blocks,begin+stride);
                clock_.begin(n);
                layer_range(begin,end,0,n,{},group);
                clock_.finish(device_,begin,end,0,n);
            }
        }
        if (outgoing) {
            check(cudaMemcpyAsync(outgoing,w_.residual,n*row_bytes,cudaMemcpyDeviceToHost,stream_));
            stream_.wait();
            return;
        }
        finish_prompts(group);
    }

    void finish_prompts(Rows group) {
        std::array<RequestRow*,8> complete;
        int count=0;
        for (auto* r:group) {
            attach(r->slot,{});
            accept(r->chunk(),r->count,false,r->offset);
            if (!r->complete()) continue;
            const int src=r->offset+r->count-1;
            if (src!=count) check(cudaMemcpyAsync(w_.residual+count*8192,w_.residual+src*8192,
                                                  row_bytes,cudaMemcpyDeviceToDevice,stream_));
            complete[count++]=r;
        }
        if (count) finish(std::span(complete).first(count));
        else clock_.wait(stream_);
    }

    void finish(Rows group) {
        const int n=int(group.size());
        std::array<Draw,8> draws;
        const bool device=std::all_of(group.begin(),group.end(),[](auto* r){ return !r->draw.empty(); });
        if (device) for (int j=0;j<n;++j) draws[j]=group[j]->draw.front();
        std::array<float,8> confidence;
        const bool measure=joint_auto_ && plan_.segment.begin && n>=6 && device &&
            std::all_of(draws.begin(),draws.begin()+n,[](auto d){ return d.greedy(); });
        auto prediction=project(n,n,std::span<const Draw>(draws).first(device?n:0),measure?confidence.data():nullptr);
        check(cudaGetLastError());
        clock_.wait(stream_);
        for (int j=0;j<n;++j) {
            if (measure) {
                auto& trend=group[j]->trial.confidence;
                trend+=.2f*(confidence[j]-trend);
            }
            if (device) group[j]->id=checked_id(prediction.ids[j]);
            else {
                auto logits=prediction.logits.subspan(size_t(j)*vocab,vocab);
                group[j]->logits.assign(logits.begin(),logits.end());
            }
        }
    }

    void inputs(std::span<const int> history,int n,const void* incoming) {
        const auto& input=model_.input;
        int pos=int(history.size())-n;
        auto& w=w_;
        if (incoming) {
            check(cudaMemcpyAsync(w.residual,incoming,n*row_bytes,cudaMemcpyHostToDevice,stream_));
            position_=pos;
            if (n==1) check(cudaMemcpyAsync(w.position,&position_,sizeof(int),cudaMemcpyHostToDevice,stream_));
        } else if (plan_.input_tile) {
            model_.read_input(history.last(n),w.residual,w.tokens,stream_);
            if (n==1) broadcast(w.residual,w.position,pos,stream_);
        } else if (n==1) {
            decode_row(input.format,input.data,w.residual,width,history.back(),stream_);
            broadcast(w.residual,w.position,pos,stream_);
        } else {
            auto ids=history.last(n);
            check(cudaMemcpyAsync(w.tokens,ids.data(),ids.size_bytes(),cudaMemcpyHostToDevice,stream_));
            decode_rows(input.format,input.data,w.residual,width,w.tokens,n,8192,stream_);
        }
        if (!incoming) for (const auto& image:images_) {
            int from=std::max(pos,image.start);
            int to=std::min(pos+n,image.start+image.nx*image.ny);
            if (from<to) {
                auto* src=image.rows.data()+(from-image.start)*width;
                auto* dst=w.residual+(from-pos)*8192;
                check(cudaMemcpy2DAsync(dst,row_bytes,src,width*sizeof(float),width*sizeof(float),
                                        to-from,cudaMemcpyHostToDevice,stream_));
                for (int j=1;j<4;++j)
                    check(cudaMemcpy2DAsync(dst+j*width,row_bytes,dst,row_bytes,width*sizeof(float),
                                            to-from,cudaMemcpyDeviceToDevice,stream_));
            }
        }
    }

    // For a streamed model, visiting all layers per tile evicts nearly every
    // expert before its next use. Keep the arithmetic tile unchanged but
    // traverse consecutive tiles of each layer in causal order.
    unsigned plan_sweep(unsigned window) {
        return cache_?cache_->plan_sweep(window,int(lanes_.size()),state_):0;
    }

    unsigned sweep_limit(unsigned start,unsigned remaining,unsigned tile,unsigned fallback) const {
        return cache_->sweep_limit(start,remaining,tile,fallback);
    }

    ExpertCache::Sweep borrow_windows(int n,int tile,unsigned end) {
        activate();
        cache_->phase(false,stream_);
        if (plan_.borrows_workspace()) w_=wide_;
        unsigned retained=0;
        if (plan_.mixed_loans && plan_.work_slots && plan_.map_bytes && lanes_.size()==1 &&
            n<=tile && unsigned(n)<window_) {
            // Match graph controls and logits. Only the transient rows shrink.
            // Even a partial write invalidates the whole three-projection slot.
            const auto rows=std::max(n,codec::PullMap::max_rows);
            w_=Workspace(rows,scratch_.data(),outputs_,false,sm_,window_);
            retained=cache_->retained_slots(w_.bytes-narrow_.bytes);
        }
        return {*cache_,w_,n,tile,state_.keys,end,stream_,true,retained};
    }

    void send_window(void* host,int rows) {
        activate();
        check(cudaMemcpyAsync(host,w_.residual,rows*row_bytes,cudaMemcpyDeviceToHost,stream_));
        stream_.wait();
    }

    Predictions sweep(std::span<const int> history,int n,int tile,int outputs,std::span<const Draw> draws,
                      const std::function<bool()>& cancelled,const auto& yield,
                      ExpertCache::Sweep& windows,const auto& receive,const auto& deliver) {
        const int start=int(history.size())-n;
        const auto [first,stop]=plan_.segment;
        Predictions result;
        for (int i=first;i<stop;++i) {
            cache_->begin_layer(i,plan_.resident,w_,stream_);
            const int batch=i==1 && compact_ ? std::min(n,int(table.scan_rows(tile))) : 0;
            auto scan=batch>tile ? std::make_unique_for_overwrite<Tile[]>(batch) : nullptr;
            for (int j=0;j<n;j+=tile) {
                if (cancelled()) {
                    cache_->cancel_layer(i,stream_);
                    stream_.wait();
                    return {};
                }
                windows.select(j/tile,i==first);
                const int count=std::min(tile,n-j);
                auto chunk=history.first(start+j+count);
                if (i==0) inputs(chunk,count,nullptr);
                else if (i==first) {
                    stream_.wait(); // Retire the previous H2D before reusing its bridge.
                    auto* bridge=receive(chunk,count,j/tile);
                    activate();
                    inputs(chunk,count,bridge);
                }
                if (i==1) {
                    // A resident prefix has no route readback to fence the
                    // previous tile's asynchronous use of the pinned PLE slab.
                    if (j && cache_->local(i,plan_.resident)) rows_free_.wait();
                    if (scan) {
                        // Read each file extent once for a run of tiles. The
                        // host slab contains packed rows, never expanded floats.
                        if (j%batch==0) {
                            const int rows=std::min(batch,n-j);
                            read_rows(history.first(start+j+rows),rows,0,scan.get());
                        }
                        ++rows_revision_;
                        std::memcpy(rows_.data(),scan.get()+j%batch,count*sizeof(Tile));
                    } else read_rows(chunk,count);
                    embedding(model_.ple,start+j,count,{});
                    if (j+count<n && cache_->local(i,plan_.resident)) rows_free_.record(stream_);
                }
                if (i==blocks-1 && keys_only(count,j+count==n && outputs)) {
                    append_last(start+j,count);
                    continue;
                }
                attention(model_.layers[i],i,start+j,count,{});
                experts(model_.layers[i],i,count,nullptr,j+count==n);
                cache_->advance(i,j+count,n);
                if (i==blocks-1) accept(chunk,count,false);
                else if (i+1==stop) {
                    result=deliver(chunk,count,j+count==n?outputs:0);
                    activate();
                } else windows.save(j/tile);
            }
            cache_->end_layer(i,w_,(n-1)%tile+1,stream_);
            // Layer 1 uploads from the shared pinned PLE slab. Its last tile
            // retires at the first streamed route readback after a fixed prefix.
            const bool ple_pending=plan_.map_bytes && i>=1 && i<plan_.resident;
            if (lanes_.size()>1 && i+1<blocks && !ple_pending) {
                windows.park();
                // Peers advance independent histories on the same stream.
                // A single tail row uses the shared position scalar.
                if (yield(i+1,n>tile) && n%tile==1) {
                    position_=int(history.size())-1;
                    check(cudaMemcpyAsync(w_.position,&position_,sizeof(int),cudaMemcpyHostToDevice,stream_));
                }
            }
        }
        if (outputs && stop==blocks) result=project((n-1)%tile+1,outputs,draws);
        check(cudaGetLastError());
        stream_.wait();
        return result;
    }

    // Only the residual is private between turns. Queue a complete layer
    // range before waiting, so the other GPU can compute a different tile.
    Predictions section(std::span<const int> history,int n,int first,int stop,int outputs,std::span<const Draw> draws,
                        PromptCursor* cursor=nullptr,bool panel=false) {
        activate();
        // Restore both precision views before yielding the stage to a peer.
        std::optional<Dense::PanelScope> arithmetic;
        if (panel) arithmetic.emplace(dense_);
        ResidualBinding bind{w_,w_.residual};
        w_.residual=lane_->parked.data<float>();
        if (!first) inputs(history,n,nullptr);
        // The upload rows are shared across turns. Fill them only in the
        // section that consumes them, including a yield after layer zero.
        if (first<=1 && stop>1) consume_rows(history,n,cursor);
        const int start=int(history.size())-n;
        const bool append=stop==blocks && keys_only(n,outputs);
        clock_.begin(n);
        layer_range(first,stop-append,start,n);
        if (append) append_last(start,n);
        clock_.finish(device_,first,stop,start,n);
        // Previous section's fence released the slab. Spread the next
        // gather over this window so a waiting writer can still preempt.
        if (cursor && first>=2) {
            const auto next=std::min<size_t>(n,cursor->input.size()-history.size());
            if (next>=cursor->min_future)
                prepare_rows(*cursor,history.size(),history.size()+next*(stop-2)/(plan_.segment.end-2));
        }
        Predictions result;
        if (stop==blocks) {
            accept(history,n,false);
            if (outputs) result=project(n,outputs,draws);
        }
        check(cudaGetLastError());
        return result;
    }

    // The short final residual leaves room in its existing pinned slot.
    // Deliver the helper's *preceding* recurrence there without fencing
    // the pipeline. The usual handoff still installs its final state.
    void export_boundary(std::byte* spare) {
        activate();
        check(cudaMemcpyAsync(spare,lane_->state.data(),state_.recurrent_bytes,
                              cudaMemcpyDeviceToHost,stream_));
    }
    size_t import_boundary(const Stage& from,const std::byte* spare,bool staged) {
        auto* mark=staged?lane_->prefix.data():lane_->parked.data()+lane_->document.offset;
        size_t bytes=0;
        from.state_.copy_recurrence(state_,[&](auto* dst,const auto* src,size_t n) {
            const auto read=reinterpret_cast<const std::byte*>(src)-from.lane_->state.data();
            const auto write=reinterpret_cast<std::byte*>(dst)-lane_->state.data();
            check(cudaMemcpyAsync(mark+write,spare+read,n*sizeof(*src),cudaMemcpyHostToDevice,stream_));
            bytes+=n*sizeof(*src);
        });
        return bytes;
    }

    // The lease owns its state and KV pages until the request ends.
    // The primary may be attached to another lane throughout the copy.
    codec::Transfer handoff(Stage& dest,unsigned slot,PrefixCopy range,std::span<std::byte> bridge,
                            codec::TransferMode mode) {
        codec::Handoff copy{{dest.device_,*dest.handoff_stream_},{device_,stream_},
                            bridge.data(),bridge.size(),mode};
        state_.copy_prefix(dest.lanes_[slot]->layout,range,copy);
        return copy.totals;
    }

    void transfer(int n,const void* incoming,void* outgoing) {
        activate();
        auto* residual=lane_->parked.data();
        if (incoming) check(cudaMemcpyAsync(residual,incoming,n*row_bytes,cudaMemcpyHostToDevice,stream_));
        else {
            check(cudaMemcpyAsync(outgoing,residual,n*row_bytes,cudaMemcpyDeviceToHost,stream_));
            clock_.wait(stream_);
        }
    }

    Predictions step(std::span<const int> history,int n,int outputs,Readout read,
                     const void* incoming,void* outgoing,PromptCursor* cursor=nullptr,bool queued=false,int skip=0,
                     unsigned pool_end=0) {
        activate();
        int pos=int(history.size())-n;
        auto& w=w_;
        if (cache_ && (plan_.elastic || plan_.map_bytes || plan_.mixed_loans)) {
            // A parked prefill owns the host directory and the wide workspace.
            const bool short_step=n<=codec::PullMap::max_rows && !cache_->sweeping();
            cache_->step(short_step,stream_,unsigned(history.size()),state_,pool_end);
            if (plan_.borrows_workspace()) w_=short_step?narrow_:wide_;
        }
        const bool replayable=(!taps_ || taps_->device()) && !skip && images_.empty() && (!cache_ || !cache_->sweeping());
        const bool split=replayable && outputs==n && n>=2 && n<=4 && front_[n-2];
        if (!split) {
            inputs(history,n,incoming);
            if (!incoming) consume_rows(history,n,cursor);
        }
        const int next=cursor && n>=64 ? int(std::min<size_t>(n,cursor->input.size()-history.size())) : 0;
        if (split) {
            auto* input=front_input();
            input[0]=pos;
            std::copy_n(history.end()-n,n,input+1);
            clock_.launch(stream_,pos,n,[&] {
                front_[n-2].launch(stream_);
                consume_rows(history,n,cursor);
                lane_->verify[n-1].launch(stream_);
            });
        } else if (replayable && n==1 && lane_->graph) {
            auto& graph=lane_->device_only && cache_->device_only() ? lane_->device_only : lane_->graph;
            graph.launch(stream_);
        } else if (replayable && n<=verify_count_ && lane_->verify[n-1] && (!solo_ || outputs==n)) {
            position_=pos;
            check(cudaMemcpyAsync(w.position,&position_,sizeof(int),cudaMemcpyHostToDevice,stream_));
            const bool local=!incoming && !outgoing && outputs==n;
            // Use the graph's position pointer, projection policy and shared
            // branch when collecting per-layer events outside capture.
            if (local && clock_.trace_short(n))
                backbone(-1,n,{},{},shared_fork_.get(),false,0,n,nullptr,pos);
            else clock_.launch(stream_,pos,local ? n : 0,[&] { lane_->verify[n-1].launch(stream_); });
        } else backbone(pos,n,{},{},nullptr,next>0,skip,outputs,
                        !incoming && images_.empty() ? history.last(n).data() : nullptr);
        if (next) {
            // A single owner can refill the same pinned slab while layers
            // 2..39 execute. No extra thread, transfer or pinned allocation.
            rows_free_.wait();
            prepare_rows(*cursor,history.size(),history.size()+next);
        }
#ifdef AE_DFLASH_CUDA
        // All trial taps are ready here. Stage them on the producer stream
        // before issuing the target head, then commit only the verified prefix.
        if (read.ahead) read.ahead->prefetch(taps_->device_trial(),n,pos,stream_);
#endif
        Predictions result;
        if (outgoing)
            check(cudaMemcpyAsync(outgoing,w.residual,n*row_bytes,cudaMemcpyDeviceToHost,stream_));
        else if (outputs) result=project(n,outputs,read);
        check(cudaGetLastError());
        if ((!incoming && !queued) || outputs) clock_.wait(stream_);
        return result;
    }
};
} // namespace ae::qwen::detail
