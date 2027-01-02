#include "execution/engine.hpp"
#include "execution/engine_model.hpp"
#ifdef AE_CUDA
#include "execution/qwen_io.hpp"
#include "execution/window_choice.hpp"
#endif
#include <cstdlib>
#include <string_view>
#include "planner/vram.hpp"
#include "planner/device_caps.hpp"
#include "bonsai/runtime.hpp"
#include "flash/runtime.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

namespace ae {
namespace {
using detail::Family;
using detail::identify;

Family identify_request(const Model& m,const Limits& l,const Request& r) {
#ifndef AE_CUDA
    if (!l.gpus.empty())
        throw std::invalid_argument("GPU inference needs the AE_CUDA build");
#endif
    const auto family=identify(m);
    if (l.gpus.empty() && family!=Family::flash_next)
        throw std::invalid_argument("CPU inference requires Flash Next Q8G");
    if (r.cpu_int8 && family!=Family::flash_next)
        throw std::invalid_argument("CPU INT8 requires Flash Next");
    if (r.stream_owner && family!=Family::qwen4)
        throw std::invalid_argument("stream placement requires Qwen4");
    if (!r.stage_cuts.empty() && family!=Family::qwen4)
        throw std::invalid_argument("--stage-cut requires Qwen4");
    if (r.history_repair && (family!=Family::qwen4 || !r.prefix_cache))
        throw std::invalid_argument("history repair requires Qwen4 with prefix caching");
    if ((r.prefill_helper || !r.prefill_cuts.empty()) && family!=Family::qwen4)
        throw std::invalid_argument("prefill helper requires Qwen4");
    if (r.kv_format!=qwen::KvFormat::f32 && family!=Family::flash_next && family!=Family::qwen4)
        throw std::invalid_argument("Compressed KV requires Qwen4 or Flash Next");
    if (r.flash_turn_cache && family!=Family::flash_next)
        throw std::invalid_argument("turn cache requires Flash Next");
    if (r.flash_ahead && family!=Family::flash_next)
        throw std::invalid_argument("ahead verification requires Flash Next");
    if (!r.flash_draft.empty() && family!=Family::flash_next)
        throw std::invalid_argument("external RT drafts require Flash Next");
    if ((r.codec_policy==CodecPolicy::elastic || mapped_policy(r.codec_policy)) && family!=Family::qwen4)
        throw std::invalid_argument("elastic, mapped and adaptive expert slots require Qwen4");
    if (r.codec_policy==CodecPolicy::phase_fused && family!=Family::flash_next)
        throw std::invalid_argument("phase-fused requires Flash Next");
    if (r.matmul==MatmulMode::flash_iq) {
        if (family!=Family::flash_next) throw std::invalid_argument("flash-iq requires Flash Next");
    } else if (r.matmul!=MatmulMode::strict && family!=Family::qwen4)
        throw std::invalid_argument("manual matrix recipes require Qwen4");
    if (family==Family::bonsai && r.codec_policy!=CodecPolicy::baseline &&
        !(bonsai::is_27b(m) && r.codec_policy==CodecPolicy::representation))
        throw std::invalid_argument("Bonsai 27B supports representation, 2B requires baseline");
    return family;
}
}

std::optional<MatmulMode> boost_matmul(const Model& model,const Host& host,const Limits& limits,const Request& r) {
#ifdef AE_CUBLAS
    const auto family=identify(model);
    if (family==Family::flash_next && !r.cpu_experts && flash::iq_devices(host,limits))
        return MatmulMode::flash_iq;
    if (family!=Family::qwen4) return {};
    if (r.prefill_helper) {
        if (r.cpu_experts || mapped_policy(r.codec_policy)) return {};
    } else {
        if ((limits.gpus.size()>1 || mapped_policy(r.codec_policy) || r.codec_policy==CodecPolicy::elastic) &&
            r.parallel!=1) return {};
        if (r.cpu_experts && r.codec_policy!=CodecPolicy::mapped) return {};
    }
    return planner::qwen_boost(host,limits.gpus,r.prefill_helper);
#endif
    return {};
}

Completion infer_once(const Model& m,const Host& h,const Limits& l,const Request& r,const Callbacks& cb) {
    [[maybe_unused]] const auto family=identify_request(m,l,r);
#ifdef AE_CUDA
    if (family==Family::qwen4) return qwen::generate(m,h,l,r,cb);
    if (family==Family::bonsai) return bonsai::generate(m,h,l,r,cb);
#endif
    return flash::generate(m,h,l,r,cb);
}

// Strategy search remains a GPU feature; the CPU planner accepts explicit
// settings and prices them through the same Flash runtime as generation.
#ifdef AE_CUDA
static Request search(const Model& model, const Host& host, const Limits& limits, Request r,
                      Goal goal, Tuning tune) {
    const auto family=identify(model);
    r.goal=goal;
    const bool q4=family==Family::qwen4;
    const bool flash_next=family==Family::flash_next;
    const bool streaming=r.residency==qwen::Residency::prefix;
    const bool bonsai27=family==Family::bonsai && bonsai::is_27b(model);
    const bool draft=!streaming && tune.mtp && (r.batch_verify || goal==Goal::balanced || goal==Goal::decode)
                     && has_native_draft(model,r);
    const bool batch=tune.batch && r.parallel>1 && !streaming && !r.batch_decode;
    if (r.parallel>1 && tune.slice) {
        if (goal==Goal::prefill) r.prefill_slice=512;
        if (goal==Goal::throughput) r.prefill_slice=256;
        if (goal==Goal::ttft) r.prefill_slice=32;
    }
    // Larger prompt batches help the small dense model too. The planner
    // halves the window when the extra scratch would exceed the budget.
    unsigned preferred=(bonsai27 || goal==Goal::prefill) ? 512 : 128;
    // A second stage needs enough waves to overlap the prompt.
    if (q4) {
        const bool long_read=goal==Goal::prefill ||
            (goal==Goal::balanced && guarded_prefill(r.matmul) && r.projection_cache);
        preferred=goal==Goal::decode ? 512 : long_read && limits.gpus.size()==1 ? 4096 : 1024;
    }
    // A checkpointed chat service knows its workload before the first
    // prompt. Let balanced mode retain separate prefill and decode cuts.
    constexpr unsigned wide=8192;
    const bool long_turns=flash_next && goal==Goal::balanced && r.flash_turn_cache &&
        r.prefix_cache && r.flash_checkpoint_bytes && r.mtp && limits.gpus.size()==2 &&
        r.context>=4*wide && r.context<=flash::rt_context_limit;
    if (flash_next) {
        preferred=goal==Goal::decode ? 256 : goal==Goal::balanced ? 1024 : 2048;
        if (r.matmul==MatmulMode::flash_iq) preferred=std::max(preferred,flash::iq_min_rows);
        // Four tiles leave room to overlap stages. An RT service plans
        // before it has a prompt, so use its explicit long-read budget.
        if (long_turns) preferred=wide;
        else if (tune.window && r.context>=4*wide && (goal==Goal::prefill || goal==Goal::throughput)) {
            auto tokens=r.ids.size();
            if (!tokens && r.prompt.size()>=4*wide)
                tokens=flash::Runtime(model,host,limits).input_tokens(r);
            const bool checkpointed=!tokens && r.prefix_cache && r.flash_checkpoint_bytes &&
                    r.mtp && r.context<=flash::rt_context_limit && goal==Goal::prefill;
            if (tokens>=4*wide || checkpointed) preferred=wide;
        }
    }
    const unsigned first=streaming ? 1 : tune.window ? std::min(preferred,r.context) : r.window;
    if (!first) throw std::invalid_argument("context and window must be positive");

    // Keep looking for a fully resident plan before selecting a streamed one.
    const bool plan_only=r.plan_only;
    std::optional<Request> streamed, without_draft;
    bool mapped_pair=false;
    // Price alternatives with the allocator. None of these calls load weights.
    auto price=[&](const Request& request,qwen::Plan& out) {
        Callbacks callbacks;
        callbacks.on_plan=[&](const auto& plan) { out=plan; };
        infer_once(model,host,limits,request,callbacks);
    };
    const auto* fit=std::getenv("AE_QWEN_PROMPT_WINDOW");
    const bool short_input=fit && std::string_view(fit)=="1" && q4 &&
                           qwen::prompt_window_eligible(r,tune.window,limits.gpus.size());
    std::optional<qwen::Plan> streamed_plan;
    std::optional<size_t> input_rows;
    std::string reason;
    for (unsigned window=first; window; window=tune.window ? window/2 : 0) {
        if (batch && window<r.parallel) break;
        // Smaller tiles cannot fit an explicit verification window. Preserve
        // the placement error from the last viable width for the caller.
        if (q4 && window<first && window<=std::max(r.mtp,r.lookup)) break;
        if (flash_next && r.mtp && tune.window && window<=(r.adaptive_mtp?1:r.mtp)) break;
        for (int attempt=int(draft && window>=3);attempt>=0;--attempt) {
            Request candidate=r;
            candidate.window=window;
            candidate.plan_only=true;
#ifdef AE_CUBLAS
            if (q4 && tune.sgemm && (window>=64 || candidate.projection_cache)) candidate.sgemm=true;
            if (flash_next && !limits.gpus.empty() && tune.sgemm && (goal==Goal::prefill || long_turns) && window>=64)
                candidate.sgemm=true;
#endif
            if (attempt) {
                candidate.mtp=2;
                candidate.adaptive_mtp=true;
                // A mapped directory accepts at most two speculative rows.
                // Do not silently disable it by adding a seven-token lookup.
                if (tune.lookup && window>=8)
                    candidate.lookup=q4 && mapped_policy(r.codec_policy) ? 0 : 7;
            }
            if (batch) candidate.batch_decode=true;

            qwen::Plan p{};
            try {
                price(candidate,p);
            } catch (const std::runtime_error& e) {
                reason=e.what();
                continue;
            }
            // A compressed history can unlock a wider tile and spend *more*
            // than the entire saving on transient scratch. Compare a second
            // physical placement before giving up resident projection panels.
            if (tune.window && long_turns && p.graph && p.window==wide &&
                p.kv_storage()!=KvStorage::f32 && p.projection_cache_bytes) {
                const auto history=planner::kv_cost(p);
                qwen::Plan compact{};
                candidate.window=wide/2;
                try {
                    price(candidate,compact);
                    if (compact.window==wide/2 && compact.slots>=p.slots &&
                        compact.projection_cache_bytes>p.projection_cache_bytes &&
                        (compact.kv_storage()==KvStorage::f32 ||
                         (r.kv_format==qwen::KvFormat::adaptive && planner::kv_cost(compact).risk<history.risk) ||
                         compact.projection_cache_bytes-p.projection_cache_bytes>history.saved()))
                        p=std::move(compact);
                } catch (const std::runtime_error&) {
                    // Keep the already feasible wide placement.
                }
            }
            // Flash can process more distinct experts than fit in its bank.
            // Reclaiming the tile after prefill restores the decode capacity.
            if (flash_next) {
                candidate.plan_only=plan_only;
                candidate.window=p.window;
                return candidate;
            }
            if (!p.expert_h2d) {
                candidate.plan_only=plan_only;
                // A wider balanced window can displace the draft head.
                // Keep the graph-backed pair ahead of a resident single step.
                if (!attempt && mapped_pair) return std::move(*streamed);
                if (attempt || !draft || !tune.window || goal!=Goal::balanced || first<2048) return candidate;
                if (!without_draft) without_draft=std::move(candidate);
                if (window/2<1024) return std::move(*without_draft);
                continue;
            }
            // A streamed IQ verifier amortizes the route readback across a
            // native draft pair. Wider lookup would also evict its KV loans.
            // Keep the pair as the fallback, subject to the same RAM grants.
            if (p.mixed && !streamed && (window<=1024 || !tune.window)) {
                if (attempt && tune.lookup) candidate.lookup=0;
                if (candidate.auto_codec && candidate.codec_policy==CodecPolicy::baseline &&
                    candidate.lookup<=2 && limits.pinned>=p.pinned && candidate.dispatch!=qwen::Dispatch::eager) {
                    candidate.codec_policy=CodecPolicy::mapped;
                    qwen::Plan pull{};
                    try {
                        price(candidate,pull);
                        if (pull.graph && pull.mapped_weights && pull.ple_mapping_bytes>=p.ple_mapping_bytes)
                            p=std::move(pull);
                    } catch (const std::runtime_error&) {
                        // The pageable plan already fits. Never raise the pin limit.
                    }
                    candidate.codec_policy=p.codec_policy;
                }
                mapped_pair=attempt && p.graph && p.mapped_weights;
                if (p.graph && p.mapped_weights && tune.window && first>window &&
                    (goal==Goal::prefill || (goal==Goal::balanced && r.context>=8*first)) &&
                    (r.ids.empty() || r.ids.size()>=first)) {
                    // A partial enlargement can still fit the original pin grant.
                    for (unsigned width=first;width>window;width/=2) {
                        candidate.window=width;
                        qwen::Plan wide_iq{};
                        try { price(candidate,wide_iq); }
                        catch (const std::runtime_error&) { continue; }
                        if (!qwen::prefer_pull_window(p,wide_iq)) continue;
                        p=std::move(wide_iq);
                        break;
                    }
                    candidate.window=p.window;
                }
                candidate.plan_only=plan_only;
                streamed=std::move(candidate);
            } else if (!attempt && (window<=1024 || !tune.window)) {
                candidate.plan_only=plan_only;
                if (!streamed) {
                    streamed=std::move(candidate);
                    if (short_input && qwen::pageable_prompt_window_plan(p)) streamed_plan=std::move(p);
                } else if (streamed_plan && p.window>=128 && p.window<streamed_plan->window) {
                    if (!input_rows) input_rows=qwen::count_input_tokens(model,r);
                    if (qwen::prefer_prompt_window(*streamed_plan,p,*input_rows)) {
                        streamed=std::move(candidate);
                        streamed_plan=std::move(p);
                    }
                }
            }
        }
    }
    if (without_draft && !mapped_pair) return std::move(*without_draft);
    if (streamed) return std::move(*streamed);
    // Full residency may be impossible on this adapter. Preserve the user's
    // lane count and serialize its GPU steps if batching was only suggested.
    if (batch) {
        tune.batch=false;
        return search(model,host,limits,std::move(r),goal,tune);
    }
    throw std::runtime_error("no feasible strategy: "+reason);
}

#endif
Request recommend(const Model& model,const Host& host,const Limits& limits,Request r,Goal goal,Tuning tune) {
#ifdef AE_CUDA
    // Every projection-cache candidate prices the same sequence. Encode it
    // once, including chat framing and tools, across window and batch retries.
    if (!r.projection_cache || (r.prompt.empty() && r.messages.empty()) || identify(model)!=Family::qwen4)
        return search(model,host,limits,std::move(r),goal,tune);
    auto ids=qwen::encode(qwen::Tokenizer(model.parts.front()),r);
    qwen::check_context(ids.size(),r.max_tokens,r.context);
    auto prompt=std::exchange(r.prompt,{});
    auto messages=std::exchange(r.messages,{});
    auto tools=std::exchange(r.tools,{});
    const auto effort=std::exchange(r.effort,qwen::Effort::off);
    r.ids=std::move(ids);
    auto chosen=search(model,host,limits,std::move(r),goal,tune);
    chosen.ids=std::vector<int>{};
    chosen.prompt=std::move(prompt);
    chosen.messages=std::move(messages);
    chosen.tools=std::move(tools);
    chosen.effort=effort;
    return chosen;
#else
    throw std::invalid_argument("strategy selection needs the AE_CUDA build; use explicit CPU settings");
#endif
}

struct Engine::Impl {
    using Runtime=std::variant<
#ifdef AE_CUDA
        qwen::Runtime,bonsai::Runtime,
#endif
        flash::Runtime>;
    Runtime runtime;
    template<class T,class... A>
    Impl(std::in_place_type_t<T> type,const A&... args):runtime(type,args...) {}
};

Engine::Engine(const Model& m,const Host& h,const Limits& l,const Request& r,const Callbacks& cb,
               const StageProfile* prior) {
    auto make=[&](auto type,auto... extra) { return std::make_unique<Impl>(type,m,h,l,r,cb,extra...); };
    const auto family=identify_request(m,l,r);
    if (prior && family!=Family::flash_next)
        throw std::invalid_argument("stage calibration requires Flash Next");
#ifdef AE_CUDA
    switch (family) {
        case Family::qwen4: impl_=make(std::in_place_type<qwen::Runtime>); break;
        case Family::bonsai: impl_=make(std::in_place_type<bonsai::Runtime>); break;
        case Family::flash_next: impl_=make(std::in_place_type<flash::Runtime>,prior); break;
    }
#else
    impl_=make(std::in_place_type<flash::Runtime>,prior);
#endif
}
Engine::~Engine()=default;
size_t Engine::input_tokens(const Request& r) const {
    return std::visit([&](const auto& engine){return engine.input_tokens(r);},impl_->runtime);
}
Completion Engine::run(const Request& r,const Callbacks& cb) {
    if (r.cpu_int8 && !std::holds_alternative<flash::Runtime>(impl_->runtime))
        throw std::invalid_argument("CPU INT8 requires Flash Next");
    return std::visit([&](auto& engine){return engine.run(r,cb);},impl_->runtime);
}
#ifdef AE_CUDA
Completion Engine::run_duet(Request request,const Callbacks& cb,const Duet& duet) {
    auto* rt=std::get_if<flash::Runtime>(&impl_->runtime);
    if (!rt) return run(request,cb);
    auto session=duet;
    session.finish=[&](unsigned i,Completion result) {
        if (!i) request.messages.clear();
        return duet.finish(i,std::move(result));
    };
    return rt->run(request,cb,nullptr,false,&session);
}
#endif
}
