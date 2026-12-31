#pragma once
#include "server/protocol.hpp"
#include "execution/qwen_weights.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <limits>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace ae::server {

struct ReplicaSpec { unsigned devices,slots,window; };

// The HTTP queue admits at most the sum of the lane counts and drains
// all readers before unload. Only the catalog and the common API are shared.
class Replicas {
    using Clock=std::chrono::steady_clock;
    using Millis=std::chrono::duration<double,std::milli>;
    struct Hint { std::string principal; size_t digest,rows; };
    struct Work {
        Clock::time_point since;
        size_t rows=0;
        double reply=0;
        bool solo=false;
    };
    struct Group {
        std::unique_ptr<Engine> engine;
        unsigned slots=0,busy=0;
        unsigned window=0,slice=0,readers=0;
        std::deque<Hint> recent;
        std::vector<Work*> active; // Borrowed until release, accessed under the dispatch lock.
        // Resident Qwen4 priors, in ms per uncached row and per solo output.
        double read_ms=0.25,write_ms=4;

        double finish_ms(const Work& job,size_t saved) const {
            const double read=read_ms*(job.rows-std::min(job.rows,saved));
            double cost=read+write_ms*job.reply;
            for (auto* peer:active) {
                const double age=Millis(job.since-peer->since).count();
                const double wait=read_ms*peer->rows-age;
                cost+=std::max(0.,wait);
                // Only overlapping decode steps widen this batch. Count a
                // quarter of a solo step per peer for shared projections.
                const double left=peer->reply+(std::min(wait,0.)-read)/write_ms;
                cost+=0.25*write_ms*std::clamp(left,0.,job.reply);
            }
            return cost;
        }

        bool yields_to_short_reads() const {
            return std::any_of(active.begin(),active.end(),[](const Work* p){ return !p->rows; });
        }

        void observe(const Completion& result) {
            const auto rows=result.prompt_tokens-result.cached_tokens;
            if (rows>slice && result.prompt_ms>0)
                read_ms+=0.25*(result.prompt_ms/rows-read_ms);
            if (result.generated.size()>slice && result.decode_ms>0)
                write_ms+=0.25*(result.decode_ms/(result.generated.size()-1)-write_ms);
        }
    };
    std::vector<Group> groups;
    std::mutex mutex,standby;
    std::condition_variable available;
    bool cache,prefill_aware,eta;

    // Hints affect dispatch only. The engine verifies the principal and
    // actual token history before it reuses anything from a private lane.
    std::vector<size_t> prefixes(const Request& r,Work& job) const {
        std::vector<size_t> keys;
        size_t bytes=0;
        size_t key=2*size_t(r.effort)+r.preserve_thinking;
        auto mix=[&](std::string_view s) {
            bytes+=s.size();
            if (cache) key^=std::hash<std::string_view>{}(s)+0x9e3779b9+(key<<6)+(key>>2);
        };
        for (auto& tool:r.tools) mix(tool);
        for (auto& m:r.messages) {
            mix(m.role); mix(m.content); mix(m.reasoning); mix(m.tool_call_id);
            for (auto& call:m.tool_calls) {
                mix(call.id); mix(call.name);
                for (auto& [k,v]:call.arguments) { mix(k); mix(v); }
            }
            if (cache) keys.push_back(key);
        }
        if (eta) {
            // A rough UTF-8 count and half the output budget reserve work
            // before tokenization. The first cursor supplies the real rows.
            job.rows=bytes/3+16*r.messages.size();
            job.reply=0.5*r.max_tokens;
        }
        return keys;
    }

    // A free lane behind a parked writer can already yield to short work.
    // Only defer if every free lane is behind a long initial read and a
    // saturated group of short replies is likely to drain a lane sooner.
    double gap_ms(const Work& job) const {
        double blocked=std::numeric_limits<double>::max(),next=blocked;
        for (const Group& g:groups) {
            const auto brief=[&](const Work* p){ return p->rows<=g.slice && p->reply<=g.slice; };
            if (!brief(&job)) return 0;
            if (g.busy==g.slots) {
                if (std::all_of(g.active.begin(),g.active.end(),brief))
                    for (auto* p:g.active) next=std::min(next,g.read_ms*p->rows+g.write_ms*p->reply);
                continue;
            }
            if (!g.readers || g.yields_to_short_reads()) return 0;
            double wait=0;
            for (auto* p:g.active) {
                const double read=g.read_ms*std::min<size_t>(p->rows,g.window);
                wait=std::max(wait,read-Millis(job.since-p->since).count());
            }
            blocked=std::min(blocked,wait);
        }
        return next<blocked ? blocked : 0;
    }

    int acquire(const Request& input,const std::vector<size_t>& keys,Work& job,const Callbacks& cb) {
        std::unique_lock lock(mutex);
        if (eta) {
            job.since=Clock::now();
            if (const auto gap=gap_ms(job); gap>0) {
                // Keep one outstanding bid for the next vacancy. It holds no
                // lane and never extends its original predicted read deadline.
                std::unique_lock bid(standby,std::try_to_lock);
                const auto end=job.since+std::chrono::duration_cast<Clock::duration>(Millis(gap));
                auto ready=[&] { return std::any_of(groups.begin(),groups.end(),[](const Group& g) {
                    return g.busy<g.slots && !g.readers;
                }); };
                while (bid && Clock::now()<end && !ready()) {
                    available.wait_until(lock,std::min(end,Clock::now()+std::chrono::milliseconds(10)));
                    lock.unlock();
                    const bool stop=cb.cancelled && cb.cancelled();
                    lock.lock();
                    if (stop) return -1;
                }
                job.since=Clock::now();
            }
        }
        // Fresh prompts have no previous answer to place and can share a
        // read window. Price the trade between replay and affinity only
        // for a substantial continuation, after the first assistant turn.
        const bool price=eta && std::all_of(groups.begin(),groups.end(),
            [&](const Group& g) { return job.rows>2*g.slice; }) &&
            std::any_of(input.messages.begin(),input.messages.end(),
                        [](const auto& m){ return m.role=="assistant"; });
        int best=-1;
        size_t longest=0,best_saved=0;
        double best_ms=0;
        for (int i=0;i<int(groups.size());++i) {
            const auto& g=groups[i];
            if (g.busy==g.slots) continue;
            size_t match=0,saved=0;
            for (const auto& hint:g.recent) if (hint.principal==input.principal)
                for (auto n=keys.size();n>match;--n)
                    if (hint.digest==keys[n-1]) { match=n; saved=hint.rows; break; }
            // Small prompts should reach an idle lane immediately. They
            // often finish before a running read can yield, and the output
            // limit overestimates the actual work of a brief reply.
            const double ms=price ? g.finish_ms(job,saved) : 0;
            auto preferred=[&] {
                // With ETA, saved rows have already reduced the read cost.
                // Hard affinity can strand two lengthy continuations on an
                // occupied group while a second group could cheaply replay.
                if (ms!=best_ms) return ms<best_ms;
                if (match!=longest) return match>longest;
                const auto& h=groups[best];
                // Keep prefix affinity. Otherwise avoid waiting behind a
                // long read when another replica can serve the whole reply.
                if (prefill_aware) {
                    if (bool(g.readers)!=bool(h.readers)) return !g.readers;
                    // An active writer interrupts a long read between layers.
                    // A reader alone can hold the GPU for an entire window.
                    if (eta && !price && g.readers && job.rows<=g.slice &&
                        g.yields_to_short_reads()!=h.yields_to_short_reads())
                        return g.yields_to_short_reads();
                    if (!g.busy && !h.busy) return g.window>h.window;
                }
                // At equal occupancy, fill the smaller live batch first.
                return std::pair{g.busy*h.slots,g.busy}<std::pair{h.busy*g.slots,h.busy};
            };
            if (best<0 || preferred()) {
                best=i;
                longest=match;
                best_saved=saved;
                best_ms=ms;
            }
        }
        if (best<0) throw std::logic_error("replica dispatch exceeded HTTP admission");
        auto& group=groups[best];
        if (eta) {
            job.rows-=std::min(job.rows,best_saved);
            job.solo=group.active.empty();
            if (group.active.size()==1) group.active.front()->solo=false;
            group.active.push_back(&job);
        }
        ++group.busy;
        return best;
    }

public:
    detail::Json plan;

    Replicas(const Model& model,const Host& host,const Limits& limits,const ae::Request& base,
             const std::vector<ReplicaSpec>& specs,bool auto_slice,const Callbacks& cb,auto describe)
        : groups(specs.size()),cache(base.prefix_cache) {
        const auto* flag=std::getenv("AE_QWEN_REPLICA_PREFILL");
        prefill_aware=base.goal==Goal::balanced && (!flag || std::string_view(flag)!="0");
        const auto* timing=std::getenv("AE_QWEN_REPLICA_ETA");
        eta=prefill_aware && timing && std::string_view(timing)=="1" &&
            std::any_of(specs.begin(),specs.end(),[&](const auto& s){ return s.slots!=specs.front().slots; });
        uint64_t devices=0,lanes=0;
        for (auto [count,slots,window]:specs) {
            if (!count || !slots || window<std::max(4u,slots) || window>base.context)
                throw std::invalid_argument("each replica needs GPUs, lanes and a valid window");
            devices+=count;
            lanes+=slots;
        }
        if (specs.size()<2 || limits.cores<specs.size() || devices!=limits.gpus.size() ||
            host.devices.size()!=devices || limits.caps.size()!=devices || lanes!=base.parallel)
            throw std::invalid_argument("replicas must partition --gpu and --parallel, with a core per group");
        if (features(model).id!="qwen4-35b-a3b" || base.matmul!=MatmulMode::strict ||
            !base.batch_verify || !base.batch_decode || base.kv_pool_tokens || base.cpu_experts ||
            base.prefill_helper || !base.prefill_cuts.empty() || base.split || !base.stage_cuts.empty())
            throw std::invalid_argument("replicas need strict Qwen4, --batch-verify and private KV");

        using detail::Json;
        plan={{"model_id",features(model).id},{"parallel",base.parallel},{"context_per_lane",base.context},
              {"matmul","strict"},{"batch_decode",true},{"batch_verify",true},{"prefix_cache",cache},
              {"replica_count",groups.size()},{"kv_pool_tokens",0},{"sgemm",base.sgemm},
              {"replica_prefill_aware",prefill_aware},{"replica_eta",eta},
              {"resident_expert_layers",qwen::blocks},{"max_expert_h2d_per_step",0},
              {"mtp_max",base.mtp},{"lookup_max",base.lookup},{"adaptive_mtp",base.adaptive_mtp},
              {"replicas",Json::array()},{"stages",Json::array()}};
        // Resolve all groups against one snapshot before any allocates.
        struct Setup { Host host; Limits budget; ae::Request request; };
        std::vector<Setup> jobs(groups.size(),Setup{host,limits,base});
        uint64_t pinned=0,peak=0,vram=0;
        size_t offset=0;
        for (unsigned i=0;i<groups.size();++i) {
            const auto [count,slots,window]=specs[i];
            auto share=[i,k=unsigned(groups.size())](auto n) { return n/k+(i<n%k); };
            auto& [local,budget,r]=jobs[i];
            budget.cores=share(limits.cores);
            budget.ram=share(std::min(host.free_ram,limits.ram));
            budget.pinned=share(limits.pinned);
            budget.disk=0;
            budget.gpus.assign(limits.gpus.begin()+offset,limits.gpus.begin()+offset+count);
            budget.caps.assign(limits.caps.begin()+offset,limits.caps.begin()+offset+count);
            offset+=count;
            // probe() enumerates by ordinal. CLI order belongs to Limits.
            std::erase_if(local.devices,[&](const Device& d) {
                return std::find(budget.gpus.begin(),budget.gpus.end(),d.ordinal)==budget.gpus.end();
            });
            r.parallel=groups[i].slots=slots;
            if (eta) groups[i].active.reserve(slots);
            if (slots==1) r.batch_decode=r.batch_verify=false;
            r.window=groups[i].window=window;
            r.park_refills=prefill_aware;
            // Avoid a second trip through a pipeline for medium-sized arrivals.
            if (auto_slice && count>1 && window>=2048 && slots>2)
                r.prefill_slice=128;
            groups[i].slice=r.prefill_slice;
            Callbacks preview;
            preview.on_plan=[&](const qwen::Plan& p) {
                if (p.resident!=qwen::blocks || p.expert_h2d || p.disk_weights || p.mapped_embedding ||
                    p.pinned_peak>budget.pinned || p.pinned_peak+p.ple_mapping_bytes+qwen::host_reserve>budget.ram)
                    throw std::runtime_error("replica "+std::to_string(i)+" exceeds resident memory limits");
                auto entry=Json::parse(describe(p,r));
                entry["replica"]=i;
                entry["cores"]=budget.cores;
                entry["ram_limit_bytes"]=budget.ram;
                entry["pinned_limit_bytes"]=budget.pinned;
                for (auto& stage:entry["stages"]) {
                    stage["replica"]=i;
                    plan["stages"].push_back(stage);
                }
                plan["replicas"].push_back(std::move(entry));
                peak+=p.pinned_peak;
                pinned+=p.pinned;
                vram+=p.device_bytes;
            };
            r.plan_only=true;
            infer_once(model,local,budget,r,preview);
            r.plan_only=false;
        }
        plan["vram_bytes"]=vram;
        plan["pinned_bytes"]=pinned;
        plan["peak_pinned_bytes"]=peak;
        plan["parallel_load"]=true;
        if (base.plan_only) return;

        int previous;
        cuda::check(cudaGetDevice(&previous));
        std::stop_source stop;
        std::exception_ptr failure;
        auto load=[&](unsigned i) {
            try {
                const auto& [local,budget,r]=jobs[i];
                // The pinned bridge is allocated before Stage selects a device.
                cuda::check(cudaSetDevice(budget.gpus.front()));
                Callbacks loading;
                loading.cancelled=[&] {
                    return stop.stop_requested() || (i==0 && cb.cancelled && cb.cancelled());
                };
                groups[i].engine=std::make_unique<Engine>(model,local,budget,r,loading);
            } catch (...) {
                // Only the original failure wins. The other loader may see cancellation.
                if (stop.request_stop()) failure=std::current_exception();
            }
        };
        {
            std::vector<std::jthread> loaders;
            for (unsigned i=1;i<groups.size();++i) loaders.emplace_back(load,i);
            load(0);
        }
        if (!failure && cb.cancelled && cb.cancelled())
            failure=std::make_exception_ptr(qwen::Weights::Cancelled{});
        if (failure) for (auto& g:groups) g.engine.reset();
        const auto restored=cudaSetDevice(previous);
        if (failure) std::rethrow_exception(failure);
        cuda::check(restored);
    }

    size_t input_tokens(const Request& r) const { return groups.front().engine->input_tokens(r.native()); }

    Completion run(const Request& input,const Callbacks& cb,int& replica) {
        Work job;
        const auto keys=cache || eta ? prefixes(input,job) : std::vector<size_t>{};
        replica=acquire(input,keys,job,cb);
        if (replica<0) {
            Completion cancelled;
            cancelled.reason="cancelled";
            return cancelled;
        }
        auto& g=groups[replica];
        struct Release {
            Replicas& owner;
            Group& group;
            Work* job;
            bool reading=false;
            void progress(size_t remaining) {
                const bool wide=remaining>group.slice;
                if (!job && wide==reading) return;
                std::lock_guard lock(owner.mutex);
                if (job) {
                    job->rows=remaining;
                    job->since=Clock::now();
                }
                if (wide==reading) return;
                if (wide) ++group.readers;
                else --group.readers;
                reading=wide;
                if (job && !wide) owner.available.notify_one();
            }
            ~Release() {
                std::lock_guard lock(owner.mutex);
                if (job) std::erase(group.active,job);
                if (reading) --group.readers; // Cancelled before the final prefill callback.
                --group.busy;
                if (job) owner.available.notify_one();
            }
        } lease{*this,g,eta ? &job : nullptr};
        Callbacks tracked;
        if (prefill_aware || eta) {
            tracked=cb;
            tracked.on_prefill=[&](size_t total,size_t reused,size_t done) {
                lease.progress(total-done);
                if (cb.on_prefill) cb.on_prefill(total,reused,done);
            };
        }
        auto result=g.engine->run(input.native(),prefill_aware || eta ? tracked : cb);
        if ((!keys.empty() || eta) && (result.reason=="stop" || result.reason=="length") &&
            (!cb.cancelled || !cb.cancelled())) {
            std::lock_guard lock(mutex);
            if (job.solo) g.observe(result);
            if (!keys.empty()) {
                g.recent.push_back({input.principal,keys.back(),result.prompt_tokens});
                if (g.recent.size()>g.slots) g.recent.pop_front();
            }
        }
        return result;
    }
};
} // namespace ae::server
