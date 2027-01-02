#include "execution/dflash_window.hpp"
#include "execution/verified_prefix.hpp"
#include "execution/json_filter.hpp"
#include "execution/qwen_io.hpp"
#include "execution/target_draws.hpp"
#include "execution/lanes.hpp"
#include "execution/stream_health.hpp"
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <utility>

namespace ae::qwen {

DraftFiles draft_files() {
    auto path=[](const std::filesystem::path& name) {
#ifdef _WIN32
        const auto* value=_wgetenv(name.c_str());
#else
        const auto* value=std::getenv(name.c_str());
#endif
        return value ? std::filesystem::path(value) : std::filesystem::path{};
    };
    DraftFiles files{path("AE_DFLASH_CUDA"),path("AE_DFLASH_PROBE"),path("AE_DFLASH_TAPS")};
    if (auto v=std::getenv("AE_DFLASH_HOST_TABLES")) files.host_tables=*v=='1';
#ifndef AE_DFLASH_CUDA
    if (files.device()) throw std::invalid_argument("rebuild with -DAE_DFLASH_CUDA=ON for DFlash2 CUDA");
#endif
#ifndef AE_DFLASH_PROBE
    if (!files.probe.empty()) throw std::invalid_argument("rebuild with -DAE_DFLASH_PROBE=ON for DFlash2");
#endif
    if (files.device() && files.host()) throw std::invalid_argument("use DFlash2 CUDA or host diagnostics separately");
    return files;
}

namespace {
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

using draft::DraftDepth;

Request prepare_runtime(Request r) {
    if (r.cpu_int8) throw std::invalid_argument("CPU INT8 requires Flash Next");
    // SDK callers can supply a cached Host. Pipeline allocates pinned memory
    // before it selects the first stage's device.
    require_cuda_host();
    r.window=r.residency==Residency::prefix?1:std::min(r.window,r.context);
    return r;
}

}

struct Runtime::Impl {
    Request config;
    ExecutionPlan plan;
    Tokenizer tokenizer;
    detail::Pipeline session;
    detail::DFlashWindow drafter{plan};
    detail::StreamHealth health;
    detail::Lanes lanes;
    detail::PrefixFlights flights;
    std::mutex helper;
    detail::Cohorts<detail::RequestRow> cohorts;
    detail::Cohorts<detail::RequestRow,true> prompts;
    std::array<detail::JointRate,9> rates, sampled_rates;
    std::atomic<unsigned> callers{0};
    unsigned mixed_limit=0,wide_limit=0,prefix_panel=0;
    bool park_full=false,short_first=false,adaptive=false,live_share=false;

    Impl(const Model& m,const Host& h,const Limits& limits,Request r,const Callbacks& cb,
         Tokenizer tok,ExecutionPlan* trial=nullptr)
        : config(std::move(r)),plan(trial?std::move(*trial):resolve(m,h,limits,config)),tokenizer(std::move(tok)),
          session(m,plan,config,limits.cores,cb.cancelled),health(plan.summary.slots!=0),
          lanes(config.parallel,config.kv_pool_tokens),
          cohorts(config.batch_decode),
          prompts(config.window,config.prefill_slice,plan.stages.size()>1 ?
                  std::bit_floor(config.prefill_slice*unsigned(blocks/2)) : 0) {
        if (tokenizer.size()!=vocab) throw std::runtime_error("unexpected Qwen4 vocabulary size");
        // Short guarded and strict tiles both retain FP32 dense and routed
        // math. Reserve the whole verification width inside the same window.
        const auto* mixed=std::getenv("AE_MIXED_TURN");
        // Replica scheduling already yields large refills between layer bands.
        // Re-cutting those reads here delays the next short arrival.
        if (mixed && std::string_view(mixed)=="1" && !config.park_refills &&
            config.batch_decode && config.parallel>=2 &&
            plan.stages.size()==1 && plan.helpers.empty() && plan.summary.resident==blocks &&
            (config.matmul==MatmulMode::strict || config.matmul==MatmulMode::guarded)) {
            const unsigned targets=std::min(output_rows(config),max_joint_rows);
            mixed_limit=std::min(config.prefill_slice,std::min(128u,config.window)-targets);
            // Bound each parked window by the room for actual writers
            // and four ordinary slices. Only strict tiles stay FP32 here.
            if (mixed_limit && session.interleaves() && config.matmul==MatmulMode::strict) {
                const auto reserved=std::min(targets,(config.parallel-1)*verify_rows(config));
                const auto rows=std::min(config.window,4*config.prefill_slice);
                if (rows>reserved) wide_limit=rows-reserved;
            }
        }
        // This policy trades the first long reply's latency for later short
        // arrivals. Do not stack it with mixed row or replica scheduling.
        park_full=session.interleaves() && plan.stages.size()==1 && plan.summary.resident==blocks &&
                  config.goal==Goal::balanced && config.sgemm;
        // Both parts must use the parked, full-panel projection path. A
        // helper or streamed stage owns its own arithmetic boundaries.
        if (plan.summary.share_prefix && session.interleaves() && plan.stages.size()==1 && plan.helpers.empty() &&
            plan.summary.resident==blocks && !plan.summary.slots && config.sgemm &&
            (config.matmul==MatmulMode::strict || config.matmul==MatmulMode::guarded) &&
            config.window>mixer_panel_rows && config.window%mixer_panel_rows==0 &&
            config.prefill_slice<mixer_panel_rows)
            prefix_panel=mixer_panel_rows;
        const auto* priority=std::getenv("AE_QWEN_SHORT_FIRST");
        if (priority && park_full && !mixed_limit && !config.park_refills && config.batch_decode &&
            config.matmul==MatmulMode::strict && plan.helpers.empty()) {
            adaptive=std::string_view(priority)=="auto";
            short_first=adaptive || std::string_view(priority)=="1";
            if (adaptive) session.enable_small_pairs();
        }
        // Live sharing needs fixed window boundaries and a writer fence
        // at least once per full layer's worth of rows, even after a split.
        live_share=prefix_panel && park_full && config.batch_verify && !mixed_limit &&
                   !config.park_refills && !short_first && blocks*config.prefill_slice<=config.window;
        if (cb.on_plan) cb.on_plan(plan.summary);
        config.prompt.clear();
        config.ids.clear();
        config.messages.clear();
        config.tools.clear();
    }

    void single(detail::RequestRow& r,std::span<const int> history,unsigned n,bool output,detail::PromptCursor* cursor=nullptr) {
        // Preserve solo CUDA graphs and the asynchronous second stage between tiles.
        auto before=session.counters();
        auto p=session.step(history,n,output,output?r.draw:std::span<const cuda::Draw>{},cursor);
        session.accept(history,n);
        session.counters().credit(r.stats,before,r.stats.generated.empty());
        if (!output) return;
        if (!p.ids.empty()) r.id=detail::checked_id(p.ids.front());
        else r.logits.assign(p.logits.begin(),p.logits.end());
    }

    void prepare_prompt(detail::RequestRow& r) {
        r.stats.scheduler_ms+=ms(r.queued);
        session.attach(r);
        if (!r.start()) session.reset();
        else if (r.restore) session.prefix(true);
        session.document(r,r.start());
        r.restore=false;
    }

    void run_group(detail::Rows rows,bool prompt) {
        auto run=[&] { if (prompt) session.prompt(rows); else session.decode(rows); };
        if (!plan.summary.slots) return run();
        const auto before=session.counters();
        run();
        const auto after=session.counters();
        // PLE was already billed per lane. Apportion a shared upload by
        // effective rows, with integer remainders kept in the same batch.
        unsigned total=0,first=0;
        for (auto* r:rows) total+=prompt?r->count:1;
        for (auto* r:rows) {
            auto& c=r->stats;
            const unsigned end=first+(prompt?r->count:1);
            auto share=[&](uint64_t n) { return n*end/total-n*first/total; };
            c.expert_bytes+=share(after.bytes-before.bytes);
            c.expert_layers+=after.layers-before.layers;
            c.expert_misses+=after.misses-before.misses;
            c.cpu_picks+=share(after.cpu-before.cpu);
            c.host_experts.rows+=share(after.host.rows-before.host.rows);
            c.host_experts.experts+=share(after.host.experts-before.host.experts);
            c.host_experts.wire+=share(after.host.wire-before.host.wire);
            auto& demand=c.host_experts.demand.bytes;
            for (size_t i=0;i<demand.size();++i)
                demand[i]+=share(after.host.demand.bytes[i]-before.host.demand.bytes[i]);
            first=end;
        }
    }

    template<class Work>
    decltype(auto) execute(Work&& work) {
        return health.execute(std::forward<Work>(work),[this]() noexcept { return session.drain_failed(); });
    }

    void prefill(detail::Rows rows,detail::Lanes::Turn* wave=nullptr) {
        execute([&] { prefill_active(rows,wave); });
    }

    void prefill_active(detail::Rows rows,detail::Lanes::Turn* wave) {
        for (auto* r:rows) prepare_prompt(*r);
        bool packed=rows.size()>1;
        if (wave) {
            detail::PrefillPace pace{session.band_ms};
            auto issued=adaptive ? Clock::now() : Clock::time_point{};
            packed=session.prompt_wave(rows,config.prefill_slice,[&](unsigned pass,int* stride=nullptr) {
                // Only a packed stage reports a layer. A pipeline pass can
                // span several independent tiles and keeps its own stride.
                const bool timed=adaptive && stride;
                const auto busy=timed ? ms(issued) : 0.;
                double wait=0;
                if (wave->waiting(true)) {
                    auto parked=Clock::now();
                    if (timed) wave->staged=true;
                    wave->requeue(pass,timed);
                    health.require();
                    wait=ms(parked);
                    for (auto* r:rows) r->stats.scheduler_ms+=wait;
                }
                if (timed) {
                    *stride=pace.next(pass,blocks,busy,wait);
                    issued=Clock::now();
                }
            });
        } else if (rows.size()==1) {
            auto& r=*rows.front();
            single(r,r.chunk(),r.count,r.complete(),r.lookahead);
            if (r.flight) session.publish(*r.flight,r.chunk().size());
        } else run_group(rows,true);
        unsigned tile=0;
        for (auto* r:rows) tile+=r->count;
        for (auto* r:rows) {
            if (packed) r->stats.packed_prefill_tokens+=r->count;
            session.account(r->stats,r->count,packed?tile:r->count,wave || packed || r->complete());
        }
        if (config.prefix_cache) for (auto* r:rows) {
            if (!r->complete()) continue;
            session.attach(*r);
            session.finish_prompt(*r);
        }
    }

    void decode(detail::Rows rows,unsigned active,detail::RequestRow* reader=nullptr) {
        execute([&] { decode_active(rows,active,reader); });
    }

    void decode_active(detail::Rows rows,unsigned active,detail::RequestRow* reader) {
        if (reader && reader->layer) reader->stats.scheduler_ms+=ms(reader->queued);
        else if (reader) prepare_prompt(*reader);
        for (auto* r:rows) {
            r->stats.scheduler_ms+=ms(r->queued);
            if (r->restore) {
                session.attach(*r);
                session.prefix(true);
                r->restore=false;
            }
            session.checkpoint(*r,r->position());
        }
        auto execute=[&](unsigned steps=1) {
            if (reader) {
                session.mixed(rows,steps,tokenizer,*reader);
                if (!reader->layer && reader->complete() && config.prefix_cache) session.finish_prompt(*reader);
                return;
            }
            if (steps>1) return session.verify(rows,steps,tokenizer);
            return run_group(rows,false);
        };
        if (rows.size()>1 || reader) {
            if (config.batch_verify) {
                unsigned steps=std::min(output_rows(config),max_joint_rows)/unsigned(rows.size());
                steps=std::min(steps,unsigned(rows.front()->trial.result.size()));
                bool copied=true;
                for (auto* r:rows) {
                    steps=std::min(steps,unsigned(r->draw.size()));
                    copied&=r->trial.copied;
                }
                if (!copied) steps=std::min(steps,1+config.mtp);
                if (steps>1) {
                    if (copied || !config.adaptive_mtp || rows.size()==1) return execute(steps);
                    // Recheck wide batches against ordinary decode as context
                    // grows. Leave time for a waiting prompt or a slow client.
                    const bool periodic=rows.size()>=6 && plan.stages.size()==1;
                    const bool sampled=periodic && std::any_of(rows.begin(),rows.end(),
                        [](auto* r){ return !r->draw.front().greedy(); });
                    auto& rate=(sampled?sampled_rates:rates)[rows.size()];
                    if (periodic) {
                        if (active!=rows.size()) return execute();
                        if (std::any_of(rows.begin(),rows.end(),[](auto* r){ return r->stats.generated.size()==1; }))
                            rate={};
                    } else if (rows.size()>=6 && rate.enabled()) {
                        float confidence=0;
                        for (auto* r:rows) {
                            if (!r->draw.front().greedy()) return execute();
                            confidence+=r->trial.confidence;
                        }
                        if (confidence<.86f*rows.size()) return execute();
                    }
                    if (reader) return execute(rate.enabled()?steps:1);
                    const auto start=Clock::now();
                    execute(rate.enabled()?steps:1);
                    unsigned committed=0;
                    for (auto* r:rows) committed+=std::max(1,r->trial.kept);
                    rate.observe(ms(start),committed,periodic);
                    return;
                }
            }
            return execute();
        }
        auto& r=*rows.front();
        session.attach(r);
        single(r,r.history,1,true);
    }

    // A legal BPE segmentation can change when a client sends the reply
    // back as text. Recompute only changed history that fits one extra
    // prefill turn, with the usual layer yields and no anticipated input.
    void prepare_history(detail::RequestRow& row,std::vector<int>& history,
                         const auto& cancelled,const auto& turn) {
        auto& out=row.stats;
        const auto prompt=out.prompt_tokens;
        const auto checkpoint=std::max(prompt,row.checkpoint);
        const auto suffix=std::span<const int>(history).subspan(prompt);
        if (suffix.empty() || history.size()-checkpoint>std::min(config.history_repair,config.window)) return;
        auto canonical=tokenizer.assistant_text(suffix);
        const size_t frozen=checkpoint-prompt;
        if (canonical.size()<=frozen || canonical.size()>suffix.size()) return;
        const size_t common=std::ranges::mismatch(canonical,suffix).in1-canonical.begin();
        if (common<frozen || common==suffix.size() || cancelled()) return;
        const auto rows=unsigned(canonical.size()-frozen);
        turn(false,[&](unsigned active,const auto& yield) {
            if (active>1 && !session.interleaves() && rows>config.prefill_slice) return;
            if (checkpoint==prompt) session.prefix(true);
            else {
                row.rewind=std::span(history).first(checkpoint);
                session.attach(row);
            }
            session.reserve_residual(row,rows);
            history.resize(checkpoint);
            history.insert(history.end(),canonical.begin()+frozen,canonical.end());
            session.prefill(history,rows,config.window,0,{},cancelled,yield,nullptr);
            out.history_recomputed=rows;
        });
    }

    struct Sequence;
    Completion run(const Request&,const Callbacks&,std::vector<int> history={});
};

// One admitted request. The lease, sampling state and output belong to run();
// the pipeline and cohort queues are shared across concurrent sequences.
struct Runtime::Impl::Sequence {
    Impl& engine;
    const Request& r;
    const Callbacks& cb;
    detail::Lanes::Lease& lease;
    std::vector<int>& history;
    std::span<const ImageView> images;
    JsonFilter& grammar;
    Sampler& sampler;
    Completion& out;
    Clock::time_point start;

    const Request& config=engine.config;
    const ExecutionPlan& plan=engine.plan;
    detail::Pipeline& session=engine.session;
    detail::History& saved=lease.history();
    detail::RequestRow row{lease.slot,out};
    const bool visual=!images.empty(), cache=config.prefix_cache && !visual;
    const bool constrained=grammar.active()!=nullptr;
    const bool paced=engine.short_first && !visual;
    TargetDraws draws{r.sampling,sampler,constrained,!config.cpu_sampling && !r.cpu_sampling && !cb.on_sample};
    OutputCursor output{engine.tokenizer,out,cb};
    Clock::time_point first=start;
    size_t end=out.cached_tokens;
    unsigned pool_end=0;

    // Yield the device between layer groups while retaining the request's slot.
    void with_turn(bool decode,auto&& run) {
        const auto start_row=end;
        const auto prior=out.scheduler_ms;
        auto queued=Clock::now();
        detail::Lanes::Turn access(engine.lanes,lease.slot,decode);
        engine.execute([&] {
            if (decode && config.kv_pool_tokens && plan.summary.mapped_weights)
                pool_end=access.borrow_tail(config.kv_pool_tokens);
            out.scheduler_ms+=ms(queued);
            session.attach(row,images);
            auto before=session.counters();
            const bool prefill=!decode && out.generated.empty();
            const double admitted=out.scheduler_ms;
            auto yield=[&](unsigned layer,bool bulk) {
                const bool finishing=session.interleaves() && end==history.size() && !lease.decoding_on_arrival;
                const bool front=paced && !lease.decoding_on_arrival && (engine.adaptive || finishing) && end>start_row;
                if (front) {
                    const auto active=engine.callers.load(std::memory_order_relaxed);
                    if (active==1) return false;
                    const auto [rows,oldest]=engine.prompts.short_batch();
                    // Gather arrivals while advancing this read. Charge all
                    // previous handoffs, including the short answers' decode.
                    const auto busy=ms(queued)-(out.scheduler_ms-prior);
                    const auto band=session.band_ms;
                    const auto age=rows ? ms(oldest) : 0.;
                    if (engine.adaptive) {
                        const auto per_row=busy*blocks/(layer*double(end-start_row));
                        const auto total=per_row*(history.size()-out.cached_tokens);
                        const auto left=per_row*(history.size()-start_row)-busy;
                        // On a multi-window read, other large readers still
                        // get ordinary turns. Never delay queued decodes.
                        access.decode_only=rows ? !detail::PrefillPace{band}.admit(total,left,out.scheduler_ms,
                            per_row*rows,age,active>=config.parallel) : finishing;
                    } else {
                        // The explicit short-first policy also dispatches at
                        // five bands or full occupancy, regardless of cost.
                        const auto paid=out.scheduler_ms-admitted;
                        const auto cost=band+busy*blocks*rows/(layer*(end-start_row));
                        const bool due=age>=5*band || (age>=std::max(2*band,paid+band) && busy>=paid+cost);
                        access.decode_only=!rows || (!due && active<config.parallel);
                    }
                }
                if (!access.waiting(finishing && !front)) return false;
                session.counters().credit(out,before,prefill);
                auto parked=Clock::now();
                access.staged=engine.park_full && bulk;
                access.requeue(layer,bulk && !finishing);
                engine.health.require();
                out.scheduler_ms+=ms(parked);
                session.attach(row,images);
                before=session.counters();
                return true;
            };
            const bool measure=decode && engine.mixed_limit && !visual;
            const auto issued=measure?Clock::now():Clock::time_point{};
            run(access.active,yield);
            if (measure) engine.cohorts.note_solo(Clock::now()-issued);
            session.counters().credit(out,before,prefill);
        });
    }

    void read_prompt(const auto& cancelled,const auto& turn) {
        const auto before_screening=session.qsa_interval_rows(lease.slot);
        row.pages=saved.pages;
        if (cache && saved.document<=lease.matched) row.document=unsigned(saved.document);
        if (cache && lease.document) row.rewind_from=detail::Boundary::document;
        if (cache && lease.rewind) row.rewind=std::span(history).first(lease.matched);
        // This lease owns both the private KV and its host snapshots. Failure
        // invalidates the entire set through HistoryCommit.
        saved.marks.retain(end);
        const auto slots=cache?plan.summary.document_slots:0;
        const auto targets=saved.marks.updates(unsigned(end),out.prompt_tokens,config.window,slots,saved.prompt.size());
        auto mark=[&](size_t pos) {
            for (unsigned i=0;i<slots;++i) if (targets.positions[i]==pos) {
                session.document_mark(i,false);
                saved.marks.positions[i]=unsigned(pos);
            }
        };
        detail::PromptCursor cursor{history,config.prefill_slice+1};
        const bool ahead=plan.summary.ple_mapping_bytes && !plan.summary.expert_h2d &&
                         (config.parallel==1 || session.interleaves());
        auto progress=[&] {
            if (cb.on_prefill) cb.on_prefill(history.size(),out.cached_tokens,end);
        };
        progress();
        const bool pooled_pair=config.parallel==2 && config.kv_pool_tokens && plan.summary.mapped_weights;
        auto start_answer=[&](detail::Predictions head) {
            out.prompt_ms=ms(start);
            out.generated.push_back(head.sample(0,sampler,cb));
            first=Clock::now();
            out.first_ms=ms(start);
            // Unbatched lanes also need the writer flag for a later arrival.
            if (pooled_pair) lease.has_decode_peer();
        };
        // An exact prompt owns a host copy of its logits. It can answer
        // immediately. Restore the snapshot only if a GPU step follows.
        if (end==history.size() && !cancelled()) {
            row.restore=true;
            start_answer({{},saved.logits});
        }
        // A writer may not have queued its first decode yet. Keep a
        // second pipeline reader interruptible across that transition.
        const bool contested=plan.stages.size()==2 && session.interleaves() &&
            history.size()-end>config.prefill_slice && history.size()-end<=config.window &&
            engine.callers.load(std::memory_order_relaxed)>1;
        const bool pack=config.batch_decode && config.parallel>1 && !visual && !contested;
        out.prefill_relay.decoding_on_arrival=lease.decoding_on_arrival;
        const auto helper_minimum=plan.summary.helper_minimum(lease.decoding_on_arrival);
        const bool fits=history.size()-end<=config.window;
        // A lone long prompt has no peers to pack with. Keep its full
        // projection width but allow later arrivals between layer groups.
        const bool park_alone=engine.park_full && ((config.park_refills && end) || paced) &&
                              history.size()-end>config.prefill_slice && engine.callers.load(std::memory_order_relaxed)==1;
        const bool burst=fits && !lease.decoding_on_arrival && !park_alone;
        // A second burst may arrive while the first answer is streaming.
        // Queue its complete, fresh prompts at the next decode boundary.
        const bool join=fits && !end && !park_alone && plan.stages.size()==1 && session.interleaves();
        const auto* arrivals=(burst || join) && config.goal!=Goal::ttft && config.goal!=Goal::decode ? &engine.callers : nullptr;
        bool share=plan.summary.share_prefix && !visual && !lease.matched;
        unsigned panel_tail=0;
        auto note=[&](unsigned rows) {
            // Transplant state only across identical arithmetic boundaries.
            if (rows!=config.window) share=false;
            out.note_prefill(rows);
        };
        auto save=[&] {
            saved.prompt=history;
            saved.principal=r.principal;
        };
        auto finish=[&](detail::Predictions head) {
            if (cancelled()) return; // The last progress callback may have cancelled.
            if (cache) {
                session.finish_prompt(row);
                mark(end);
                save();
                saved.logits.assign(head.logits.begin(),head.logits.end());
            }
            start_answer(head);
        };
        bool initial=true;
        while (out.generated.empty() && out.reason!="cancelled" && !cancelled()) {
            // Only the first cold window can borrow the replica. An unrelated
            // arrival never waits on it, and a cache hit always stays local.
            const bool eligible=!plan.helpers.empty() && !end && !visual && history.size()>=helper_minimum;
            std::unique_lock borrow(engine.helper,std::defer_lock);
            // When independent readers meet on an identical full window, run
            // it once and only copy the resulting state. No artificial delay.
            detail::PrefixFlights::Window flight;
            row.flight=nullptr;
            const bool candidate=share && history.size()-end>config.window && (plan.stages.size()<=2 || !end);
            const bool writing=candidate && plan.helpers.empty() && lease.writing();
            if (candidate && (!writing || engine.live_share)) {
                const auto remaining=unsigned(history.size()-end);
                const auto n=plan.stages.size()==2 ? config.window : session.prefill_limit(config.window,remaining,unsigned(end));
                const auto queued=Clock::now();
                const auto copied=flight.join(engine.flights,{lease.slot,saved.pages},r.principal,
                                              std::span(history).first(history.size()-1),
                                              unsigned(end),n,config.window,cancelled,eligible?&borrow:nullptr,writing);
                if (copied) {
                    out.scheduler_ms+=ms(queued);
                    // A producer can leave without publishing. Elect again
                    // with a fresh window, unless this reader also cancelled.
                    if (!*copied) continue;
                    out.shared_prefix_tokens+=*copied;
                    out.cached_tokens+=*copied;
                    end+=*copied;
                    if (const auto part=unsigned(end%config.window)) {
                        panel_tail=config.window-part;
                        share=false;
                    }
                    initial=false;
                    progress();
                    continue;
                }
                row.flight=&flight;
            } else if (eligible) borrow=std::unique_lock(engine.helper,std::try_to_lock);
            if (borrow) {
                row.history=history;
                row.draw=draws(!cache);
                const auto prior=session.helper_interval_rows();
                const auto step=plan.summary.helper_step(unsigned(history.size()));
                session.cooperate(row,saved.pages,config.window,step,cancelled,turn,[&](unsigned n,detail::Predictions p) {
                    note(n);
                    end+=n;
                    progress();
                    if (end==history.size()) finish(p);
                });
                initial=false;
                out.qsa_interval_rows+=session.helper_interval_rows()-prior;
                continue;
            }
            // Keep adjacent cold prompts on the asynchronous path until
            // there is a decoder to yield to.
            const auto remaining=unsigned(history.size()-end);
            const bool queued=pack && !panel_tail && (!plan.summary.slots || (initial && burst && arrivals)) &&
                ((initial && ((join && arrivals) || (burst && !lease.writing()))) ||
                 !session.interleaves() || remaining<=config.prefill_slice ||
                 (plan.stages.size()==2 && !lease.writing()));
            // A single ordinary slice is cheaper to run directly on
            // interactive cache hits. Keep the tail of a parked read with
            // its writers, even if it no longer fills an entire grant.
            const bool mix=pack && !panel_tail && (engine.wide_limit || remaining<=engine.mixed_limit) &&
                           (!initial || remaining>config.prefill_slice) && lease.writing();
            if (queued || mix) {
                row.history=history;
                row.input=row.history.subspan(end);
                // For a solitary prompt on the shared path, gather the next
                // PLE tile after this upload. Stage invalidates stale cursors.
                row.lookahead=plan.summary.ple_mapping_bytes && !plan.summary.expert_h2d ? &cursor : nullptr;
                row.restore=initial && end && end==saved.prompt.size();
                row.draw=draws(!cache);
                row.queued=Clock::now();
            }
            bool issued=false;
            if (mix) {
                row.count=remaining<=engine.mixed_limit ? remaining : std::min(remaining,engine.wide_limit);
                // Leave a fifth of a grant to writer-only layers. A cold
                // PLE gather consumes another quarter of the first band.
                // Keep at least layers 0 and 1 together for the PLE upload.
                const auto grant=std::max(1u,4*config.prefill_slice/5);
                int passes=row.count>config.prefill_slice ?
                    std::clamp(int((row.count+grant-1)/grant),2,blocks/2) : 1;
                row.stride=(blocks+passes-1)/passes;
                const bool ready=row.prepared.revision && row.prepared.start==row.start() &&
                                 row.prepared.count==int(row.count);
                if (!ready && passes>=4) row.stride=std::max(2,3*row.stride/4);
                issued=engine.cohorts.offer(row);
                if (!issued && !queued) out.scheduler_ms+=ms(row.queued);
                // A partial window belongs to this lane. A departing writer
                // leaves the next unread layer ready for ordinary dispatch.
                while (issued && row.layer && !cancelled()) {
                    --passes;
                    row.stride=(blocks-row.layer+passes-1)/passes;
                    row.queued=Clock::now();
                    if (engine.cohorts.offer(row)) continue;
                    out.scheduler_ms+=ms(row.queued);
                    turn(false,[&](unsigned,const auto& yield) {
                        session.resume(row,cancelled,yield);
                        if (!cancelled() && cache && row.complete()) session.finish_prompt(row);
                    });
                }
                if (cancelled()) break;
            }
            if (issued || queued) {
                if (!issued &&
                    !engine.prompts.submit(engine.lanes,row,[&](detail::Rows rows){ engine.prefill(rows); },burst,session.interleaves(),
                                     [&](detail::Rows rows,auto& wave){ engine.prefill(rows,&wave); },arrivals,plan.summary.slots!=0,
                                     engine.adaptive && burst && !end && remaining<=config.prefill_slice)) {
                    arrivals=nullptr; // Yield to a shorter arrival at most once.
                    out.scheduler_ms+=ms(row.queued);
                    continue;
                }
                initial=false;
                note(row.count);
                end+=row.count;
                progress();
                if (!row.complete()) continue;
                if (cancelled()) break;
                if (cache) {
                    save();
                    saved.logits.swap(row.logits);
                    row.logits.clear();
                    start_answer({{},saved.logits});
                } else if (!row.logits.empty()) {
                    start_answer({{},row.logits});
                    row.logits.clear();
                } else start_answer({std::span(&row.id,1),{}});
                continue;
            }
            turn(false,[&](unsigned active,const auto& yield) {
                if (initial) {
                    initial=false;
                    if (!end) session.reset();
                    else if (end==saved.prompt.size()) session.prefix(true);
                    else if (plan.summary.document_slots) {
                        const auto& marks=saved.marks.positions;
                        const auto it=std::find(marks.begin(),marks.end(),end);
                        if (it!=marks.end()) {
                            session.document_mark(unsigned(it-marks.begin()),true);
                            out.document_prefix.restored_tokens=unsigned(end);
                        }
                    }
                }
                // Complete a split at its original boundary. No intermediate
                // document checkpoint or extra cut when a writer arrives.
                const auto tail=std::exchange(panel_tail,0u);
                if (cache && !tail) session.document(row,unsigned(end));
                // A layer turn should fit two complete layers and its share of
                // draft-history updates. Keep the wide tile for uncontended work.
                unsigned tile=config.window;
                const bool writer=active>1 && (pooled_pair || session.interleaves()) && lease.writing();
                if (active>1 && !session.interleaves() && (!pooled_pair || writer))
                    tile=std::min(tile,config.prefill_slice);
                else if (writer && !engine.park_full && !tail) {
                    // A parked pipeline yields between layers. A single layer
                    // may spend one slice, so keep the last tile together.
                    const auto layers=contested?blocks:blocks/2;
                    tile=std::min(tile,std::bit_floor(config.prefill_slice*unsigned(layers)));
                }
                const unsigned remaining=unsigned(history.size()-end);
                unsigned limit=session.prefill_limit(tile,remaining,unsigned(end));
                // A layer sweep may span multiple tiles. Stop at the nearest
                // requested boundary so every layer has the same cursor.
                if (end) mark(end);
                for (unsigned i=0;i<slots;++i) {
                    const auto at=targets.positions[i];
                    if (at>end) limit=std::min(limit,at-unsigned(end));
                }
                // Yield per layer. With an active writer cap a reader turn
                // at two ordinary full-depth slices of arithmetic.
                if (pooled_pair && writer) limit=std::min(limit,2u*blocks*tile);
                auto advance=[&](unsigned n,bool panel) {
                    for (unsigned j=0;j<n;j+=tile) note(std::min(tile,n-j));
                    end+=n;
                    auto chunk=std::span(history).first(end);
                    auto head=session.prefill(chunk,n,tile,end==history.size(),draws(!cache && end==history.size()),
                                              cancelled,yield,ahead && active==1?&cursor:nullptr,
                                              tile==config.window && plan.stages.size()>2?row.flight:nullptr,paced,panel);
                    if (out.reason=="cancelled" || (paced && engine.adaptive && cancelled())) return false;
                    for (unsigned j=0;j<n;j+=tile) {
                        const auto rows=std::min(tile,n-j);
                        session.account(out,rows,panel?config.window:rows,end==history.size() && j+rows==n);
                    }
                    progress();
                    if (end==history.size()) finish(head);
                    return end<history.size();
                };
                if (!advance(tail?tail:std::min(limit,remaining),tail!=0)) return;
                if (!row.flight || plan.stages.size()>2) return;
                const auto panel=engine.prefix_panel && share && (engine.live_share || !lease.writing()) ? engine.prefix_panel : 0u;
                const auto extra=session.publish(flight,end,panel);
                if (extra && !cancelled()) {
                    // sections() only checks between layer groups. Do not
                    // run the last and first groups back to back over a writer.
                    if (engine.live_share && lease.writing()) {
                        yield(blocks,true);
                        if (cancelled()) return;
                    }
                    panel_tail=config.window-extra;
                    if (advance(extra,true)) session.publish(flight,end);
                }
            });
        }
        out.expert_prefill=out.expert_bytes;
        out.qsa_interval_rows+=session.qsa_interval_rows(lease.slot)-before_screening;
        row.lookahead=nullptr;
        row.flight=nullptr;
    }

    void generate_answer(const auto& cancelled,const auto& turn) {
        auto* project=cb.project_draft;
        const bool device=draws.device, guarded=draws.guarded;
        std::vector<detail::RankedRow> candidates;
        if (draws.ranked) candidates.resize(verify_rows(config));
        DraftDepth depth;
        const bool progressive=session.progressive_draft();
        const bool third=plan.summary.mtp>config.mtp && device && !constrained && !visual && !project &&
                         (r.sampling.temperature==0 || r.sampling.top_k==1);
        const bool priced=config.mtp_cost && progressive && config.parallel==1 && !constrained &&
                          !visual && !project && !engine.drafter.enabled();
        const bool use_history=config.adaptive_mtp && !progressive;
        const bool extend=detail::extend_pair(config) && plan.stages.size()==1 && plan.stages.front().graph &&
            plan.summary.resident==blocks && !config.replay && (progressive || !config.adaptive_mtp) &&
            device && !constrained && !visual && !project && (r.sampling.temperature==0 || r.sampling.top_k==1);
        const bool parallel_draft=config.lookup>=7 && !visual && !constrained && !project &&
            (r.sampling.temperature==0 || r.sampling.top_k==1);
        const bool record_draft=parallel_draft && config.mtp && config.parallel==1 && plan.summary.resident==blocks;
        const auto digits=record_draft ? engine.tokenizer.encode("0123456789") : std::vector<int>{};
        draft::Proposals proposals_for_request(out.prompt_tokens,digits,project,extend);
        auto& lookup=proposals_for_request.source;
        draft::BlockSchedule schedule;
        draft::DraftYield yield;
        draft::VerifyWidth prices;
        // Sample the native path before charging a parallel block.
        if (engine.drafter.enabled()) schedule.start(history.size(),config.mtp!=0);
        while (out.reason!="cancelled") {
            // Even the final write can fail. Observe it before publishing the prefix.
            if (!out.decode_warmup.steps && out.generated.size()>=33 && out.expert_bytes>out.expert_prefill)
                out.decode_warmup={unsigned(out.generated.size()-1),ms(first),out.expert_bytes-out.expert_prefill};
            if (!output.flush(r.max_tokens)) break;
            const int forecast=std::exchange(row.trial.forecast,-1);
            size_t pos=history.size(),left=r.max_tokens-out.generated.size();
            history.push_back(out.generated.back());
            const bool price=parallel_draft && engine.drafter.enabled();
            const auto block_start=price ? Clock::now() : Clock::time_point{};
            std::span<const int> prepared;
            if (session.capturing_taps())
                prepared=engine.drafter.propose(session,schedule,history,left,parallel_draft);
            const auto brief=out.prompt_tokens<=config.prefill_slice ? unsigned(out.generated.size()) : 0u;
            if (config.batch_decode && !visual && (lease.has_decode_peer(brief) ||
                                                   (engine.mixed_limit && engine.cohorts.has_reader()))) {
                // Proposal storage is private to this request. Other members
                // of the cohort may consume a shorter prefix or no draft.
                auto& t=row.trial;
                t.kept=0;
                t.copied=false;
                t.prepared=false;
                if (config.batch_verify && left>1 && device && !constrained) {
                    // One lane may use a wider solo journal. A shared turn
                    // always fits its existing sixteen-row scratch region.
                    auto limit=std::min(config.lookup,max_joint_rows-1);
                    auto guess=lookup.propose(history,std::min<size_t>(limit,left-1),out.prompt_tokens,config.mtp!=0);
                    if (!guess.empty()) {
                        t.copied=true;
                        for (int id:guess) history.push_back(id);
                    } else if (config.mtp) {
                        const unsigned depth=config.adaptive_mtp ? 1 : config.mtp;
                        history.resize(pos+1+std::min<size_t>(depth,left-1));
                        if (forecast>=0) {
                            t.prepared=true;
                            history[pos+1]=forecast;
                        }
                    }
                }
                t.sequence=history;
                row.history=t.sequence.first(pos+1);
                row.draw=draws(unsigned(history.size()-pos));
                row.queued=Clock::now();
                if (plan.summary.duplex) {
                    engine.cohorts.submit<duplex_min>(engine.lanes,row,[&](detail::Rows batch,detail::Lanes::Turn& turn,bool stripe) {
                        if (!stripe || std::any_of(batch.begin(),batch.end(),[](auto* r){return r->restore;})) {
                            turn.join();
                            return engine.decode(batch,turn.active);
                        }
                        for (auto* r:batch) r->stats.scheduler_ms+=ms(r->queued);
                        session.striped_decode(batch,turn,engine.tokenizer);
                    });
                } else {
                    const auto mixed=out.mixed_decode_rows;
                    engine.cohorts.submit(engine.lanes,row,[&](detail::Rows batch,auto& turn,detail::RequestRow* reader) {
                        engine.decode(batch,turn.active,reader);
                    });
                    if (out.mixed_decode_rows!=mixed && cancelled()) break;
                }
                history.resize(pos+std::max(1,t.kept));
                // A cohort may fall back to ordinary decoding. Advance the
                // edit cursor only with rows the target actually confirmed.
                if (t.copied && t.kept) lookup.observe(history,std::span(t.result).first(t.kept));
                else lookup.pause();
                if (t.kept) {
                    for (int i=0;i<t.kept;++i) {
                        sampler.commit_draw();
                        out.generated.push_back(t.result[i]);
                    }
                    continue;
                }
                if (!row.logits.empty()) {
                    row.id=detail::Predictions{{},row.logits}.sample(0,sampler,cb);
                    row.logits.clear();
                } else sampler.commit_draw();
                out.generated.push_back(row.id);
                continue;
            }
            const auto limit=use_history ? depth.next() : third ? plan.summary.mtp : config.mtp;
            size_t proposals=visual?0:std::min<size_t>(limit,left-1);
            bool copied=false;
            if (!visual && config.lookup) {
                const auto width=std::min<size_t>(config.lookup,left-1);
                auto guess=proposals_for_request.propose(history,width,config.mtp!=0,progressive,prepared);
                // Accepted local predictions cost no extra model pass.
                if (price && guess.empty() && schedule.promising()) {
                    prepared=engine.drafter.propose(session,schedule,history,left,true);
                    if (!prepared.empty()) {
                        // The cold proposal has no steady-state price yet. Only
                        // repeat eight rows if its first four rows survived.
                        const int rows=prices.wide_ms ? yield.choose(engine.drafter.margins(),prices)
                                                     : (prices.base && !prices.full ? 4 : 8);
                        guess=prepared.first(rows-1);
                    }
                }
                if (!guess.empty()) {
                    copied=true;
                    if (prepared.empty() && out.draft_cost.yield.probes && guess.size()>2) guess=guess.first(2);
                    proposals=guess.size();
                    for (int id:guess) history.push_back(id);
                }
            }
            const bool drafted=!copied && proposals;
            turn(true,[&](unsigned,const auto&) {
                if (row.restore) {
                    session.prefix(true);
                    row.restore=false;
                }
                if (cache) session.checkpoint(row,unsigned(pos));
                draft::PrefixConfidence confidence;
                unsigned issued=0,native=0;
                const bool timed=(drafted && config.adaptive_mtp) || (copied && priced);
                const auto started=timed ? Clock::now() : Clock::time_point{};
                if (drafted) {
                    auto* cost=config.mtp_cost || third ? &out.draft_cost : nullptr;
                    if (cost && !progressive && proposals==2 && !cost->extend(1,confidence)) proposals=1;
                    history.resize(pos+1+proposals);
                    auto length=session.draft(std::span(history).last(proposals),history[pos],std::span(history).first(pos),cost);
                    issued=length.issued;
                    out.drafted+=issued;
                    confidence=length.confidence;
                    proposals=native=length.retained;
                    history.resize(pos+1+proposals);
                    if (extend && native==2 && !out.draft_cost.comparing) {
                        auto width=std::min<size_t>(config.lookup,left-1);
                        auto suffix=draft::DraftContinuation::propose(lookup,history,out.prompt_tokens,width,confidence.score);
                        for (int id:suffix) history.push_back(id);
                        proposals+=suffix.size();
                    }
                }
                int rows=int(proposals+1);
                if (proposals) {
                    session.rollback(false,rows);
                    out.proposed+=unsigned(proposals);
                    out.note_verification(rows);
                    out.lookup_proposed+=unsigned(proposals)-native;
                    out.lookup_batches+=copied; // Mixed batches still issued a native draft.
                }
                const bool ids_only=device && !constrained && !visual && config.parallel==1;
                detail::Readout read{draws(rows,guarded),candidates,ids_only};
                if (!prepared.empty()) engine.drafter.arm(read);
                auto predicted=session.step(history,rows,rows,read,nullptr,pool_end);
                if (predicted.screened) out.screened_rows+=rows;
                auto choose=[&](int i) {
                    if (!candidates.empty()) {
                        if (auto id=sampler.try_ranked(candidates[i])) return *id;
                        return sampler.sample(session.projected_row(i));
                    }
                    if (!guarded) return predicted.sample(i,sampler,cb);
                    // A legal unconditional argmax is the masked argmax as well.
                    // Never run a rejected proposal past the grammar cursor.
                    int id=detail::checked_id(predicted.ids[i]);
                    if (!grammar.allows(id)) return sampler.sample(session.projected_row(i));
                    grammar.commit(id);
                    return id;
                };
                const auto [kept,matches]=draft::verify_prefix(std::span(history).subspan(pos,rows),[&](int i) {
                    int id=choose(i);
                    out.generated.push_back(id);
                    return id;
                },[&](int id) { return engine.tokenizer.is_stop(id); });
                if (!prepared.empty()) engine.drafter.accept(kept);
                const auto hits=std::min(native,unsigned(matches));
                out.accepted+=matches;
                out.lookup_accepted+=matches-hits;
                out.confidence.record(confidence,native,hits);
                if (kept!=rows) {
                    history.resize(pos+kept);
                    if (config.replay) {
                        session.rollback(true,rows);
                        session.step(history,kept,0);
                        out.replayed+=kept;
                    } else {
                        out.repaired+=kept;
                    }
                }
                if (proposals && !config.replay) session.settle(int(pos),rows,kept);
                // Even when all guesses were trimmed, MTP has consumed the
                // first shifted pair. Do not append it again in accept().
                session.accept(history,kept,drafted,progressive && copied);
                if (price && !prepared.empty()) {
                    const auto elapsed=ms(block_start);
                    yield.observe(engine.drafter.margins(),matches,rows);
                    prices.observe(rows,kept,schedule.batches ? elapsed : 0);
                    schedule.observe(pos,matches,kept,elapsed,rows);
                } else if (price && !copied) {
                    schedule.fallback(ms(block_start),kept);
                    schedule.sample(hits,issued);
                }
                if (timed) {
                    const double elapsed=ms(started);
                    if (drafted) out.draft_cost.record(issued,native,hits,elapsed,confidence);
                    if (priced || (third && drafted)) out.draft_cost.yield.observe(copied,rows,kept,elapsed);
                }
                if (copied) proposals_for_request.observe(history,std::span(out.generated).last(kept));
                else if (use_history && !visual) depth.observe(unsigned(proposals),kept);
            });
        }
        if (schedule.batches)
            std::fprintf(stderr,"DFlash2 batches=%u proposed=%u accepted=%u committed=%u discarded=%u"
                         " parallel_ms=%.3f native_tokens=%u native_ms=%.3f pauses=%u estimated_saved_ms=%.3f"
                         " windows4=%u windows8=%u\n",
                         schedule.batches,schedule.proposed,schedule.accepted,schedule.committed,
                         schedule.proposed+schedule.batches-schedule.committed,schedule.parallel_ms,
                         schedule.native_tokens,schedule.native_ms,schedule.pauses,schedule.saved_ms,
                         prices.counts[4],prices.counts[8]);
    }

    bool finish(const auto& cancelled,const auto& turn) {
        auto* project=cb.project_draft;
        if (cache && config.history_repair && out.reason=="stop" && !r.messages.empty() &&
            r.effort==Effort::off && !row.restore) {
            const auto begin=Clock::now();
            engine.prepare_history(row,history,cancelled,turn);
            out.history_repair_ms=ms(begin);
        }
        if (project && out.reason=="stop") {
            auto text=std::span<const int>(out.generated).first(out.generated.size()-1);
            if (std::ranges::all_of(text,[&](int id) { return !engine.tokenizer.text_bytes(id).empty(); }))
                project->stage(text);
        }
        if (!out.generated.empty()) out.decode_ms=ms(first);
        if (cache && out.reason!="cancelled") {
            if (!row.restore) {
                saved.live=std::move(history);
                saved.checkpoint=row.checkpoint;
                saved.document=row.document;
            }
            out.document_prefix.retained_tokens=std::max(unsigned(saved.document),saved.marks.latest());
            return true;
        }
        return false;
    }

    bool execute() {
        auto cancelled=[this] { return output.cancelled(); };
        auto turn=[this](bool decode,auto&& work) { with_turn(decode,work); };
        read_prompt(cancelled,turn);
        generate_answer(cancelled,turn);
        return finish(cancelled,turn);
    }
};

Completion Runtime::Impl::run(const Request& r,const Callbacks& cb,std::vector<int> history) {
    health.require();
    // Include peers still tokenizing. The queue owns all synchronization;
    // this count only bounds the initial wait for a prompt that can fit.
    struct Intake {
        std::atomic<unsigned>& count;
        explicit Intake(std::atomic<unsigned>& n):count(n) { count.fetch_add(1,std::memory_order_relaxed); }
        ~Intake() { count.fetch_sub(1,std::memory_order_relaxed); }
    } intake(callers);
    JsonFilter grammar(tokenizer,r);
    const bool constrained=grammar.active()!=nullptr;
    Sampler sampler(r.sampling,grammar.active());
    if (history.empty()) history=encode(tokenizer,r);
    check_context(history.size(),r.max_tokens,config.context);
    history.reserve(history.size()+r.max_tokens);
    if (cb.on_input) cb.on_input(history);
    auto images=find_images(r.messages,history);
    const bool visual=!images.empty();
    if (constrained && visual) throw std::invalid_argument("JSON output requires text input");
    const bool cache=config.prefix_cache && !visual;
    auto* project=cb.project_draft;
    if (project && (cache || visual || config.parallel!=1 || !config.lookup || !config.mtp ||
                    r.effort!=Effort::off || r.messages.empty() || !r.tools.empty() ||
                    (r.sampling.temperature && r.sampling.top_k!=1)))
        throw std::invalid_argument("Project draft unavailable for this request.");
    static_assert(detail::KvPool::page==cuda::qsa_page_tokens);
    Completion out;
    out.prompt_tokens=unsigned(history.size());
    auto start=Clock::now();
    const unsigned need=config.kv_pool_tokens?detail::KvPool::pages(history.size()+r.max_tokens):0;
    bool waiting=false;
    auto waiting_cancelled=[&] {
        if (!waiting && cb.on_kv_wait) cb.on_kv_wait(true);
        waiting=true;
        return cb.cancelled && cb.cancelled();
    };
    detail::Lanes::Lease lease(lanes,history,r.principal,need,waiting_cancelled,
                               cache?&out.history_common_tokens:nullptr);
    if (waiting && cb.on_kv_wait) cb.on_kv_wait(false);
    if (need) {
        out.kv_wait_ms=ms(start);
        if (!lease) { out.reason="cancelled"; return out; }
        out.kv_reserved_tokens=need*detail::KvPool::page;
        out.kv_evicted_tokens=lease.evicted*detail::KvPool::page;
    }
    // An admission may have waited for a pooled page lease. Reject a
    // retired runtime even if this request could use cached host logits.
    health.require();
    auto& saved=lease.history();
    // Unless the step loop completes, leave no usable cursor. Image pads
    // alone are not a cache identity, even if the text is unchanged.
    detail::HistoryCommit commit{saved};
    out.reason="length";
    out.cached_tokens=cache?unsigned(lease.matched):0;
    Sequence sequence{*this,r,cb,lease,history,images,grammar,sampler,out,start};
    commit.keep=sequence.execute();
    return out;
}

Runtime::Runtime(const Model& m,const Host& h,const Limits& l,const Request& r,const Callbacks& cb)
    : impl_(std::make_unique<Impl>(m,h,l,prepare_runtime(r),cb,Tokenizer(m.parts.front()))) {}
Runtime::Runtime(ExecutionPlan&& trial,const Model& m,const Host& h,const Limits& l,const Request& r)
    : impl_(std::make_unique<Impl>(m,h,l,prepare_runtime(r),Callbacks{},Tokenizer(m.parts.front()),&trial)) {}
Runtime::~Runtime()=default;

size_t Runtime::input_tokens(const Request& r) const {
    return encode(impl_->tokenizer,r).size();
}

size_t count_input_tokens(const Model& m,const Request& r) {
    if (!r.ids.empty()) {
        validate_input(r);
        check_ids(r.ids,vocab);
        return r.ids.size();
    }
    return encode(Tokenizer(m.parts.front()),r).size();
}

Completion Runtime::run(const Request& r,const Callbacks& cb) {
    if (r.cpu_int8) throw std::invalid_argument("CPU INT8 requires Flash Next");
    return impl_->run(r,cb);
}

Completion generate(const Model& m,const Host& h,const Limits& l,const Request& r,const Callbacks& cb) try {
    auto start=Clock::now();
    // A single invocation knows the exact number of full and tail windows.
    // Plan with that input, then hand the same IDs to the executor. A server
    // plans before admission and never sizes its cache from its first client.
    auto config=prepare_runtime(r);
    std::optional<Tokenizer> tok;
    if (r.plan_only && !r.ids.empty()) {
        check_context(count_input_tokens(m,r),r.max_tokens,config.context);
    } else if (!r.plan_only || (r.projection_cache && (!r.prompt.empty() || !r.messages.empty()))) {
        config.ids=encode(tok.emplace(m.parts.front()),r);
        check_context(config.ids.size(),r.max_tokens,config.context);
    } else if (!r.prompt.empty() || !r.messages.empty()) {
        validate_input(r);
    }
    auto plan=resolve(m,h,l,config);
    if (r.plan_only) {
        if (cb.on_plan) cb.on_plan(plan.summary);
        return {};
    }
    auto history=std::move(config.ids);
    auto runtime=std::make_unique<Runtime::Impl>(m,h,l,std::move(config),cb,std::move(*tok),&plan);
    auto load=ms(start);
    auto result=runtime->run(r,cb,std::move(history));
    result.load_ms=load;
    return result;
} catch (const Weights::Cancelled&) {
    Completion result;
    result.reason="cancelled";
    return result;
}
}
