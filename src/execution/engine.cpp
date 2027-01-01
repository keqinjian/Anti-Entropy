#include "execution/engine.hpp"
#include "execution/window_choice.hpp"
#include <cstdlib>
#include <string_view>
#include "planner/vram.hpp"
#include "bonsai/runtime.hpp"
#include "flash/runtime.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <variant>

namespace ae {
namespace {
enum class Family { qwen4, bonsai, flash_next };
Family identify(const Model& model) {
    if (flash::matches(model)) return Family::flash_next;
    if (bonsai::supports(model)) return Family::bonsai;
    if (!model.parts.empty()) {
        const auto& meta=model.parts.front().meta;
        auto arch=meta.find("general.architecture");
        if (arch!=meta.end() && arch->second=="qwen4exp") {
            if (auto layers=meta.find("qwen4exp.block_count"); layers!=meta.end() && layers->second=="41")
                return Family::qwen4;
            throw std::invalid_argument("unsupported qwen4exp architecture or layer count");
        }
    }
    throw std::invalid_argument("unsupported model: expected Qwen4 35B A3B, Flash Next Q8G or Ternary Bonsai 2B / 27B");
}

Family identify_request(const Model& m,const Request& r) {
    const auto family=identify(m);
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

ModelFeatures features(const Model& model) {
    const auto family=identify(model);
    if (family==Family::flash_next) return {"qwen3.8-flash-next-q8g",true,true,false,true,true};
    if (family==Family::bonsai)
        return {bonsai::is_27b(model) ? "ternary-bonsai-2.5-27b" : "ternary-bonsai-2-2b",false,false,false};
    return {"qwen4-35b-a3b",true,true,true};
}

std::optional<MatmulMode> boost_matmul(const Model& model,const Host& host,const Limits& limits,const Request& r) {
#ifdef AE_CUBLAS
    const auto family=identify(model);
    if (family==Family::flash_next && !r.cpu_experts && flash::iq_devices(host,limits))
        return MatmulMode::flash_iq;
    if (family!=Family::qwen4 || limits.gpus.empty()) return {};
    auto capability=[&](int id) {
        const auto d=std::ranges::find(host.devices,id,&Device::ordinal);
        return d==host.devices.end() ? 0 : d->sm;
    };
    if (std::ranges::any_of(limits.gpus,[&](int id) {
        return !supports_matmul_mode(capability(id),MatmulMode::staged);
    })) return {};
    if (r.prefill_helper) {
        // The helper planner also admits a Volta device for the FP32 prefix.
        if (!r.cpu_experts && !mapped_policy(r.codec_policy) && capability(limits.gpus.front())>=80)
            return MatmulMode::staged;
        return {};
    }
    if (limits.gpus.size()>2) return {};
    if ((limits.gpus.size()>1 || mapped_policy(r.codec_policy) || r.codec_policy==CodecPolicy::elastic) &&
        r.parallel!=1) return {};
    if (r.cpu_experts && r.codec_policy!=CodecPolicy::mapped) return {};
    // Each stage resolves the guarded schedule against its own kernels:
    // Volta uses paired FP16, Ampere and newer use integer digits.
    auto mode=MatmulMode::staged;
    for (int id:limits.gpus) {
        const auto sm=capability(id);
        if (sm<70) return {};
        if (sm==70 || sm>=80) mode=MatmulMode::guarded;
    }
    return mode;
#endif
    return {};
}

Completion infer_once(const Model& m,const Host& h,const Limits& l,const Request& r,const Callbacks& cb) {
    const auto family=identify_request(m,r);
    const auto generate=family==Family::flash_next ? flash::generate :
                        family==Family::bonsai ? bonsai::generate : qwen::generate;
    return generate(m,h,l,r,cb);
}

bool has_native_draft(const Model& model,const Request& r) {
    const auto family=identify(model);
    if (family==Family::bonsai) return r.parallel==1 && !r.batch_decode && bonsai::has_nextn(model);
    return family==Family::qwen4 && std::ranges::any_of(model.parts,[](const auto& part) {
        return std::ranges::any_of(part.tensors,[](const auto& t) { return t.name=="blk.40.nextn.hnorm.weight"; });
    });
}

Request recommend(const Model& model, const Host& host, const Limits& limits, Request r,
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

    // Plan with the real allocator, before touching weights. A provisional
    // plan with drafts must not evict experts just to enable speculation.
    const bool plan_only=r.plan_only;
    std::optional<Request> streamed, without_draft;
    const auto* fit=std::getenv("AE_QWEN_PROMPT_WINDOW");
    const bool short_input=fit && std::string_view(fit)=="1" && q4 &&
                           qwen::prompt_window_eligible(r,tune.window,limits.gpus.size());
    std::optional<qwen::Plan> streamed_plan;
    std::optional<size_t> input_rows;
    std::string reason;
    for (unsigned window=first; window; window=tune.window ? window/2 : 0) {
        if (batch && window<r.parallel) break;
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
            Callbacks callbacks;
            callbacks.on_plan=[&](const auto& plan) { p=plan; };
            try {
                infer_once(model,host,limits,candidate,callbacks);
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
                callbacks.on_plan=[&](const auto& plan) { compact=plan; };
                try {
                    infer_once(model,host,limits,candidate,callbacks);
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
            candidate.plan_only=plan_only;
            // Flash can process more distinct experts than fit in its bank.
            // Reclaiming the tile after prefill restores the decode capacity.
            if (flash_next) {
                candidate.window=p.window;
                return candidate;
            }
            if (!p.expert_h2d) {
                // A wider balanced window can displace the draft head.
                // Try smaller full panels before giving up automatic MTP.
                if (attempt || !draft || !tune.window || goal!=Goal::balanced || first<2048) return candidate;
                if (!without_draft) without_draft=std::move(candidate);
                if (window/2<1024) return std::move(*without_draft);
                continue;
            }
            if (!attempt && (window<=1024 || !tune.window)) {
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
    if (without_draft) return std::move(*without_draft);
    if (streamed) return std::move(*streamed);
    // Full residency may be impossible on this adapter. Preserve the user's
    // lane count and serialize its GPU steps if batching was only suggested.
    if (batch) {
        tune.batch=false;
        return recommend(model,host,limits,std::move(r),goal,tune);
    }
    throw std::runtime_error("no feasible strategy: "+reason);
}

struct Engine::Impl {
    using Runtime=std::variant<qwen::Runtime,bonsai::Runtime,flash::Runtime>;
    Runtime runtime;
    template<class T,class... A>
    Impl(std::in_place_type_t<T> type,const A&... args):runtime(type,args...) {}
};

Engine::Engine(const Model& m,const Host& h,const Limits& l,const Request& r,const Callbacks& cb,
               const StageProfile* prior) {
    auto make=[&](auto type,auto... extra) { return std::make_unique<Impl>(type,m,h,l,r,cb,extra...); };
    const auto family=identify_request(m,r);
    if (prior && family!=Family::flash_next)
        throw std::invalid_argument("stage calibration requires Flash Next");
    switch (family) {
        case Family::qwen4: impl_=make(std::in_place_type<qwen::Runtime>); break;
        case Family::bonsai: impl_=make(std::in_place_type<bonsai::Runtime>); break;
        case Family::flash_next: impl_=make(std::in_place_type<flash::Runtime>,prior); break;
    }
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
