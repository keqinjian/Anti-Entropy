#pragma once
#include "bonsai/runtime.hpp"
#include "execution/engine.hpp"
#include "flash/runtime.hpp"
#include "model/qwen4_profile.hpp"
#include "server/protocol.hpp"

namespace ae::bunny {
using Json=server::detail::Json;

// Axes describe independent choices. Only the native allocator can approve
// a combination under the current GPU, RAM and pinned-memory limits.
inline Json capabilities(const Model& model,const Host& host,const Limits& limits,const Request& r) {
    Json axes=Json::object();
    const bool flash_next=flash::matches(model), ternary=bonsai::supports(model);
    const bool rt=!r.flash_draft.empty(), single=host.devices.size()==1;
    const unsigned max_window=ternary ? 512 : flash_next ? 8192 : 4096;
    const bool host_flash=flash_next && single && !rt && limits.cores>=4 && r.parallel==1;
    if (r.kv_format!=qwen::KvFormat::f32) {
        using enum qwen::KvFormat;
        if (r.kv_format!=fit && r.kv_format!=fit_i8 && r.kv_format!=prefix8 && r.kv_format!=adaptive)
            throw std::invalid_argument("Bunny KV requires f32, fit, fit-i8, prefix8 or adaptive");
        if (ternary || r.parallel!=1 || r.kv_pool_tokens || r.batch_decode || r.prefill_helper)
            throw std::invalid_argument("Bunny compact KV requires one private Qwen4 or Flash lane");
        if (!flash_next && (!single || r.context<=kv_prefix))
            throw std::invalid_argument("Bunny compact Qwen4 KV requires one GPU and context >2048");
        if (r.kv_format==prefix8 && r.context<=kv_prefix)
            throw std::invalid_argument("Bunny prefix8 requires context >2048");
        axes["kv"]={"f32",qwen::kv_format_name(r.kv_format)};
    }
    for (unsigned rows=rt ? 512 : 128;rows<=std::min(max_window,r.context);rows*=2) {
        axes["window"].push_back(rows);
        // A three-tile panel can save one upload sweep where four tiles
        // would evict too many experts. The native plan checks the budget.
        if (host_flash && rows>=2048 && rows<max_window && rows+rows/2<=r.context)
            axes["window"].push_back(rows+rows/2);
    }
    if (r.parallel>1 && !flash_next) axes["slice"]={32,64,128,256,512};
    if (host.devices.size()==2 && !ternary) {
        // The first GPU owns the prefix when a cut is fixed. Omitting the
        // cut still allows Qwen reversal or Flash's cold/hot replica cuts.
        const int layers=flash_next ? 48 : 40;
        for (int cut=flash_next && !rt ? 1 : 2;cut<layers;++cut) axes["split"].push_back(cut);
    }
    if (flash_next) {
        const bool iq=r.matmul==MatmulMode::flash_iq;
        const bool dual_ada=host.devices.size()==2 && std::ranges::all_of(host.devices,[](auto& d){return d.sm==89;});
        if (r.flash_ahead && (!rt || !dual_ada || r.parallel!=1))
            throw std::invalid_argument("Bunny ahead requires one Flash RT stream on two SM89 GPUs");
        const auto selected=[&](unsigned i,int sm) {
            return i<limits.gpus.size() && std::ranges::any_of(host.devices,[&](const Device& d) {
                return d.ordinal==limits.gpus[i] && d.sm==sm;
            });
        };
        const bool mixed_rt=selected(0,89) && selected(1,70);
        if (iq && (!rt || !(dual_ada || mixed_rt)))
            throw std::invalid_argument("Bunny Flash boost needs a Q4_0 RT draft and SM89 followed by SM89 or SM70");
#ifdef AE_CUBLAS
        if (iq) axes["sgemm"]={"on"};
        else axes["sgemm"]={"off","on"};
#endif
        if (iq || r.flash_ahead) axes["codec"]={"phase"};
        else axes["codec"]={"baseline","residency","representation","joint","phase"};
        if (host_flash) {
            axes["cpu_experts"]={1,2,3,4};
            if (limits.cores>=8) axes["cpu_experts"].push_back(8);
        }
        if (rt) {
            axes["mtp"]={"1"};
            if (r.flash_ahead) axes["mtp"]={"auto"};
            else if (dual_ada) axes["mtp"]={"1","2","auto","cost"};
            else if (mixed_rt) axes["mtp"]={"1","2"};
        }
        return axes;
    }
    if (has_native_draft(model,r)) axes["mtp"]={"0","1","2","auto"};
    if (r.parallel==1 && axes.contains("mtp")) axes["mtp"].push_back("cost");
    if (ternary) {
        if (bonsai::is_27b(model)) {
            if (model.parts.front().at("token_embd.weight").type=="PTQ1_0")
                axes["codec"]={"baseline","representation"};
            if (r.parallel==1) axes["lookup"]={0,7,15,31};
        }
        return axes;
    }
#ifdef AE_CUBLAS
    axes["cache"]={"off","auto"};
#endif
    if (r.parallel>1) axes["batch"]={"off","decode","verify"};
    axes["lookup"]={0,7};
    if (qwen::lookup_limit>=15) axes["lookup"].push_back(15);
    // IQ has a private bank. Its resident panels still use the cache axis.
    if (qwen::inspect_weight_profile(model).profile==qwen::WeightProfile::mixed_iq) {
        axes["codec"]={"baseline","mapped"};
        return axes;
    }
    // The operator selects the math contract. Storage and verification can
    // then compete within that contract, including GPU-only controls.
    const bool strict=r.matmul==MatmulMode::strict;
    const bool boost=!r.prefill_helper && (r.matmul==MatmulMode::guarded || r.matmul==MatmulMode::staged);
    if (r.parallel==1 && (strict || boost)) {
        axes["codec"]={"baseline","phase","mapped","adaptive"};
        if (host.devices.size()==2) axes["stream_owner"]={1,2};
        if (limits.cores>=4 && limits.pinned && host.devices.size()<=2)
            axes["cpu_experts"]={1,2,3,4};
        if (single) {
            axes["codec"].push_back("elastic");
            if (strict && host.devices.front().sm==89)
                for (auto mode:{"residency","representation","joint"}) axes["codec"].push_back(mode);
        }
    }
    return axes;
}

// The compact wire name survives the existing CLI and activation protocol.
// Values always come from the typed menu, never from arbitrary CLI flags.
inline Json parse_recipe(std::string_view name,const Json& axes) {
    Json result=Json::object();
    if (name=="v2") return result;
    if (!name.starts_with("v2:")) throw std::invalid_argument("expected Bunny v2 recipe");
    name.remove_prefix(3);
    std::string_view previous;
    for (;;) {
        auto end=name.find(',');
        auto item=name.substr(0,end);
        auto eq=item.find('=');
        auto key=item.substr(0,eq);
        if (eq==item.npos || key<=previous)
            throw std::invalid_argument("Bunny recipe needs unique sorted key=value pairs");
        auto axis=axes.find(key);
        if (axis==axes.end()) throw std::invalid_argument("unsupported Bunny action: "+std::string(key));
        auto value=item.substr(eq+1);
        auto match=std::find_if(axis->begin(),axis->end(),[&](const Json& v) {
            return v.is_string() ? value==v.get_ref<const std::string&>() : value==v.dump();
        });
        if (match==axis->end()) throw std::invalid_argument("unsupported Bunny setting: "+std::string(item));
        result[key]=*match;
        if (end==name.npos) return result;
        previous=key;
        name.remove_prefix(end+1);
    }
}

// The mapped host path lends its CPU pool to prefill only. Draft
// verification stays on the GPU. Auto can back off within its two-step budget.
inline bool mapped_prefill_draft(const Json& recipe) {
    const auto depth=recipe.value("mtp","");
    return recipe.value("codec","")=="mapped" && recipe.value("lookup",-1)==0 &&
           (depth=="1" || depth=="2" || depth=="auto");
}

inline void apply_recipe(const Json& recipe,Request& r,Tuning& tune) {
    // The menu allows exactly one alternative to FP32. An omitted action
    // keeps the original control even when the operator allowed compression.
    const auto kv=recipe.value("kv","f32");
    if (kv=="f32") r.kv_format=qwen::KvFormat::f32;
    else if (kv!=qwen::kv_format_name(r.kv_format))
        throw std::invalid_argument("Bunny KV policy differs from the operator grant");
    if (!r.flash_draft.empty()) {
        if (!r.flash_checkpoint_bytes)
            throw std::invalid_argument("Bunny Flash RT requires --flash-checkpoint-mib");
        r.dispatch=qwen::Dispatch::graph;
        r.flash_turn_cache=true;
        // Respect operator choices even for the empty v2 rollback recipe.
        r.mtp=r.flash_ahead ? 2 : 1;
        if (r.flash_ahead) {
            r.adaptive_mtp=true;
            tune.mtp=false;
        }
        if (r.flash_ahead || r.matmul==MatmulMode::flash_iq) r.codec_policy=CodecPolicy::phase;
        if (r.matmul==MatmulMode::flash_iq) {
            r.sgemm=true;
            tune.sgemm=false;
        }
    }
    if (recipe.contains("split")) r.split=recipe.at("split").get<unsigned>();
    if (recipe.contains("stream_owner")) r.stream_owner=recipe.at("stream_owner").get<unsigned>();
    if (recipe.contains("window")) {
        r.window=recipe.at("window").get<unsigned>();
        tune.window=false;
    }
    if (recipe.contains("slice")) {
        r.prefill_slice=recipe.at("slice").get<unsigned>();
        tune.slice=false;
    }
    if (recipe.contains("lookup")) {
        r.lookup=recipe.at("lookup").get<unsigned>();
        tune.lookup=false;
    }
    if (recipe.contains("mtp")) {
        auto& depth=recipe.at("mtp");
        r.mtp_cost=depth=="cost";
        r.adaptive_mtp=r.mtp_cost || depth=="auto";
        r.mtp=depth=="0" ? 0 : depth=="1" ? 1 : 2;
        tune.mtp=false;
    }
    if (recipe.contains("batch")) {
        r.batch_decode=recipe.at("batch")!="off";
        r.batch_verify=recipe.at("batch")=="verify";
        tune.batch=false;
    }
    if (recipe.contains("sgemm")) {
        r.sgemm=recipe.at("sgemm")=="on";
        tune.sgemm=false;
    }
    if (recipe.contains("cache")) r.projection_cache=recipe.at("cache")=="auto" ? UINT64_MAX : 0;
    if (recipe.contains("codec")) {
        r.auto_codec=false;
        r.codec_policy=parse_codec_policy(recipe.at("codec").get_ref<const std::string&>());
    }
    if (recipe.contains("cpu_experts")) {
        const bool phase=r.codec_policy==CodecPolicy::phase &&
            (r.matmul==MatmulMode::strict || r.matmul==MatmulMode::flash_iq);
        if ((!phase && r.codec_policy!=CodecPolicy::mapped) || r.lookup ||
            (r.mtp && (r.parallel!=1 || !mapped_prefill_draft(recipe))))
            throw std::invalid_argument("CPU assistance with drafts requires one mapped Qwen4 lane, lookup 0 and MTP 1, 2 or auto");
        r.cpu_experts=recipe.at("cpu_experts").get<unsigned>();
    }
}

// Some planners can fall back to a smaller tile or to the original storage.
// Don't count that run as evidence for the requested action.
inline void check_recipe(const Json& recipe,const Json& plan,int primary) {
    auto require=[&](const char* key,const Json& resolved) {
        if (auto it=recipe.find(key);it!=recipe.end() && *it!=resolved)
            throw std::invalid_argument("Bunny action not applied: "+std::string(key)+" resolved to "+resolved.dump());
    };
    const auto kv=recipe.value("kv","f32");
    const auto& storage=plan.at("kv_format");
    if ((kv=="f32" && (storage!="f32" || plan.at("kv_fp16_layers")!=0 || plan.at("kv_i8_layers")!=0)) ||
        (kv=="fit" && (plan.at("kv_i8_layers")!=0 || (storage!="f32" && storage!="f16" && storage!="mixed"))) ||
        (kv=="prefix8" && storage!="prefix8"))
        throw std::invalid_argument("Bunny KV storage differs from the selected policy");
    if (recipe.contains("split")) {
        auto& stages=plan.at("stages");
        if (stages.size()!=2 || stages.front().at("gpu")!=primary)
            throw std::invalid_argument("Bunny split needs the first GPU to own the prefix");
        require("split",stages.front().at("end"));
    }
    require("window",plan.at("prefill_window"));
    if (recipe.contains("stream_owner")) {
        const auto& stages=plan.at("stages");
        const auto& owner=stages.front().at("slots")!=0 ? stages.front() : stages.back();
        if (stages.size()!=2 || owner.at("slots")==0)
            throw std::invalid_argument("Bunny needs a streamed GPU stage");
        require("stream_owner",owner.at("gpu")==primary ? 1 : 2);
    }
    require("slice",plan.at("prefill_slice"));
    require("lookup",plan.at("lookup_max"));
    require("mtp",plan.value("mtp_cost",false) ? "cost" :
                  plan.at("adaptive_mtp") ? "auto" : plan.at("mtp_max").dump());
    if (plan.value("mtp_cost",false) && (!plan.at("adaptive_mtp").get<bool>() || plan.at("mtp_max")<2))
        throw std::invalid_argument("Bunny cost gating requires at least two draft steps");
    require("batch",plan.at("batch_verify") ? "verify" : plan.at("batch_decode") ? "decode" : "off");
    require("sgemm",plan.at("sgemm") ? "on" : "off");
    const bool cached=plan.at("projection_cache_bytes")!=0 || plan.value("iq_lift_bytes",0ull)!=0;
    require("cache",cached ? "auto" : "off");
    require("codec",plan.at("codec_policy"));
    if (recipe.contains("cpu_experts")) {
        require("cpu_experts",plan.at("cpu_gate_slots"));
        if (recipe.value("mtp","")=="auto" && plan.at("mtp_max")!=2)
            throw std::invalid_argument("Adaptive CPU-assisted prefill requires a two-step draft budget");
        const auto& math=plan.at("matmul");
        if (plan.at("mtp_max")!=0 && (!mapped_prefill_draft(recipe) ||
            plan.at("model_id")!="qwen4-35b-a3b" || (math!="strict" && math!="guarded" && math!="staged") ||
            plan.at("parallel")!=1 || plan.at("cpu_gate_workers")==0))
            throw std::invalid_argument("CPU prefill with MTP needs one Qwen4 lane and active host workers");
    }
    if (!recipe.contains("codec") || recipe.at("codec")=="baseline") return;
    auto& mode=recipe.at("codec");
    auto& decision=plan.at("codec_decision").get_ref<const std::string&>();
    // Mapping just the input can eliminate the streamed bank altogether.
    const bool resident_input=plan.value("mapped_embedding_bytes",0ull)>0 &&
        plan.at("model_id")=="qwen4-35b-a3b" && (plan.at("matmul")=="guarded" || plan.at("matmul")=="staged") &&
        plan.at("stages").size()==1 && plan.at("resident_expert_layers")==plan.at("stages").front().at("end") &&
        plan.at("max_expert_h2d_per_step")==0 && plan.at("mapped_expert_bytes")==0 && plan.at("cpu_gate_slots")==0;
    if (decision.starts_with("unchanged:") ||
        (((mode=="mapped" && !resident_input) || mode=="adaptive") && plan.at("mapped_expert_bytes")==0) ||
        (mode=="adaptive" && plan.at("adaptive_layers")==0) ||
        (mode=="representation" && plan.at("projection_cache_bytes")==0 &&
         plan.at("model_id")!="ternary-bonsai-2.5-27b") ||
        (mode=="elastic" && !resident_input && plan.at("elastic_slots")==0))
        throw std::invalid_argument("Bunny codec not applied: "+decision);
}
} // namespace ae::bunny
