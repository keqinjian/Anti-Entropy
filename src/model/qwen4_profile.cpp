#include "model/qwen4_profile.hpp"
#include "planner/inspect.hpp"
#include "codec/ple.hpp"
#include "codec/k_lowbit.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ae::qwen {
namespace {

constexpr std::string_view ple_name="per_layer_token_embd.weight";
constexpr std::array<std::string_view,3> projections={
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};

// Restrict layer parsing to a complete non-negative decimal field. Do not
// interpret arbitrary user metadata as a layer index or multiply dimensions.
int layer_of(std::string_view name) {
    if (!name.starts_with("blk.")) return -1;
    name.remove_prefix(4);
    const auto sep=name.find('.');
    if (sep==std::string_view::npos || !sep) return -1;
    int layer=-1;
    const auto [end,err]=std::from_chars(name.data(),name.data()+sep,layer);
    return err==std::errc{} && end==name.data()+sep && layer>=0 ? layer : -1;
}

WeightRole role_of(std::string_view name,int layer) {
    if (name==ple_name) return WeightRole::ple;
    if (name=="token_embd.weight") return WeightRole::embedding;
    if (name=="output.weight") return WeightRole::head;
    if (name=="output_hc_norm.weight" || name=="output_hc_down.weight" ||
        name=="output_hc_up.weight" || name=="output_norm.weight") return WeightRole::backbone;
    if (layer==blocks) return WeightRole::mtp;
    if (layer>=0 && layer<blocks)
        return name.ends_with("_exps.weight") ? WeightRole::routed : WeightRole::backbone;
    return WeightRole::other;
}

std::string expert_name(int layer,size_t projection) {
    return "blk."+std::to_string(layer)+"."+std::string(projections[projection]);
}

bool iq_expert(std::string_view type) {
    return type=="IQ3_S" || type=="IQ3_XXS" || type=="IQ4_XS" || type=="Q4_K";
}

bool expert_shape(const Tensor& t,size_t projection) {
    // This is the shape required by the binder, not just the element count.
    // Checking it here also avoids multiplying untrusted dimension fields.
    return t.dims.size()==3 && t.dims[0]==(projection==2 ? 512u : unsigned(width)) &&
           t.dims[1]==(projection==2 ? unsigned(width) : 512u) && t.dims[2]==256;
}

} // namespace

Qwen4WeightProfile inspect_weight_profile(const Model& model) {
    Qwen4WeightProfile result;
    result.facts.reserve(model.count);
    for (const auto& part:model.parts) for (const auto& tensor:part.tensors) {
        result.facts.push_back({&tensor});
    }

    auto issue=[&](WeightCompatibility status,std::string code,
                   std::string_view tensor,std::string detail) {
        // Invalid data takes precedence over a valid but unsupported layout.
        const auto previous=result.compatibility;
        if (status==WeightCompatibility::invalid || previous==WeightCompatibility::compatible)
            result.compatibility=status;
        ++result.issue_count;
        // A malformed descriptor set can contain arbitrarily many long names.
        // Keep a small, useful diagnostic sample instead of duplicating them
        // all, and preserve the first invalid issue if unsupported filled it.
        constexpr size_t max_text=4096;
        const auto retain=[&] {
            auto shorten=[](std::string_view value) {
                if (value.size()<=max_text) return std::string(value);
                return std::string(value.substr(0,max_text-3))+"...";
            };
            if (detail.size()>max_text) detail=shorten(detail);
            return WeightIssue{std::move(code),shorten(tensor),std::move(detail),status};
        };
        if (result.issues.size()<Qwen4WeightProfile::max_issues) result.issues.push_back(retain());
        else if (result.compatibility!=previous) result.issues.back()=retain();
    };
    using enum WeightCompatibility;
    if (model.parts.empty()) {
        issue(invalid,"missing_model",{},"model has no parts");
        return result;
    }
    const auto& first=model.parts.front();
    const auto& meta=first.meta;
    const auto arch=meta.find("general.architecture");
    result.qwen4_architecture=arch!=meta.end() && arch->second=="qwen4exp";
    if (!result.qwen4_architecture) {
        issue(unsupported,"unsupported_architecture",{},"expected Qwen4 35B A3B architecture qwen4exp");
        return result;
    }
    // GGUF splits may omit the primary metadata on later shards. A repeated
    // architecture, however, must not explicitly contradict the primary one.
    for (const auto& part:model.parts) {
        const auto declared=part.meta.find("general.architecture");
        if (declared!=part.meta.end() && declared->second!=arch->second) {
            issue(invalid,"conflicting_shard_architecture","general.architecture",
                  "a model shard declares a different architecture from the primary shard");
            return result;
        }
    }
    result.compatibility=compatible;
    result.geometry_valid=true;
    auto geometry_issue=[&](WeightCompatibility status,std::string code,
                            std::string_view tensor,std::string detail) {
        result.geometry_valid=false;
        issue(status,std::move(code),tensor,std::move(detail));
    };
    auto scalar=[&](const char* key,std::string_view expected) {
        auto it=meta.find(key);
        if (it==meta.end()) {
            geometry_issue(invalid,"missing_metadata",key,"required Qwen4 metadata is missing");
        } else if (it->second!=expected) {
            uint64_t value=0;
            const auto& raw=it->second;
            const auto [end,err]=std::from_chars(raw.data(),raw.data()+raw.size(),value);
            if (err!=std::errc{} || end!=raw.data()+raw.size())
                geometry_issue(invalid,"invalid_metadata",key,"expected unsigned integer metadata");
            else geometry_issue(unsupported,"unsupported_qwen4_geometry",key,
                                "expected value "+std::string(expected));
        }
    };
    auto floating=[&](const char* key,float expected) {
        auto it=meta.find(key);
        if (it==meta.end()) {
            geometry_issue(invalid,"missing_metadata",key,"required Qwen4 metadata is missing");
            return;
        }
        try {
            size_t end=0;
            const auto value=std::stof(it->second,&end);
            if (end!=it->second.size() || !std::isfinite(value)) throw std::invalid_argument("invalid value");
            if (value!=expected)
                geometry_issue(unsupported,"unsupported_qwen4_geometry",key,"unsupported floating-point geometry value");
        } catch (const std::logic_error&) {
            geometry_issue(invalid,"invalid_metadata",key,"invalid floating-point metadata");
        }
    };
    // The qwen4exp architecture also describes other model geometries
    // (e.g. Flash Next). Their valid headers must not be reported as malformed
    // merely because Qwen4's 40-layer weight names are absent.
    scalar("qwen4exp.block_count","41");
    if (result.compatibility!=compatible) return result;
    result.qwen4_role_scope=true;
    for (auto& fact:result.facts) {
        fact.layer=layer_of(fact.tensor->name);
        fact.role=role_of(fact.tensor->name,fact.layer);
        if (fact.role==WeightRole::ple) result.ple_type=fact.tensor->type;
    }
    scalar("qwen4exp.expert_used_count","8");
    scalar("qwen4exp.full_attention_interval","4");
    scalar("qwen4exp.attention.indexer.top_k","2048");
    scalar("qwen4exp.ple.ngram_size","3");
    scalar("qwen4exp.rope.dimension_count","64");
    floating("qwen4exp.rope.freq_base",1e7f);
    floating("qwen4exp.attention.layer_norm_rms_epsilon",1e-6f);
    if (result.compatibility==unsupported) return result;

    auto array=[&](const char* key,size_t count) {
        auto it=first.arrays.find(key);
        if (it==first.arrays.end()) {
            geometry_issue(invalid,"missing_metadata",key,"required Qwen4 metadata array is missing");
            return std::vector<std::string>{};
        }
        if (it->second.count!=count) {
            geometry_issue(unsupported,"unsupported_qwen4_geometry",key,"unexpected metadata array length");
            return std::vector<std::string>{};
        }
        try { return strings(first,key); }
        catch (const std::runtime_error&) {
            geometry_issue(invalid,"invalid_metadata",key,"cannot read required Qwen4 metadata array");
            return std::vector<std::string>{};
        }
    };
    const auto recurrent=array("qwen4exp.attention.recurrent_layers",blocks+1);
    if (!recurrent.empty()) for (int layer=0;layer<blocks;++layer)
        if (recurrent[layer]!=(layer%4==3 ? "0" : "1")) {
            geometry_issue(unsupported,"unsupported_qwen4_geometry","qwen4exp.attention.recurrent_layers",
                           "unexpected recurrent layer sequence at layer "+std::to_string(layer));
            break;
        }
    const auto ple_layers=array("qwen4exp.ple.layers",1);
    if (!ple_layers.empty() && ple_layers.front()!="1")
        geometry_issue(unsupported,"unsupported_qwen4_geometry","qwen4exp.ple.layers","expected PLE layer 1");

    if (result.compatibility==unsupported) return result;

    using Projections=std::array<const Tensor*,projections.size()>;
    std::array<Projections,blocks> routed{};
    const Tensor* embedding=nullptr;
    const Tensor* head=nullptr;
    const Tensor* ple=nullptr;
    for (const auto& fact:result.facts) {
        const auto& tensor=*fact.tensor;
        if (tensor.name.starts_with("blk.") && fact.layer<0) {
            geometry_issue(invalid,"invalid_layer_name",tensor.name,"invalid Qwen4 tensor layer index");
            continue;
        }
        if (fact.role==WeightRole::embedding) embedding=&tensor;
        else if (fact.role==WeightRole::head) head=&tensor;
        else if (fact.role==WeightRole::ple) ple=&tensor;
        else if (fact.role==WeightRole::routed) {
            const auto name=std::string_view(tensor.name);
            const auto suffix=name.substr(name.find('.',4)+1);
            auto pos=std::find(projections.begin(),projections.end(),suffix);
            if (pos==projections.end() || tensor.name!=expert_name(fact.layer,size_t(pos-projections.begin()))) {
                geometry_issue(invalid,"unexpected_expert_tensor",tensor.name,"unexpected Qwen4 routed expert projection name");
                continue;
            }
            const auto i=size_t(pos-projections.begin());
            auto& slot=routed[fact.layer][i];
            if (slot) geometry_issue(invalid,"duplicate_expert",tensor.name,"duplicate Qwen4 routed expert projection");
            else slot=&tensor;
        }
    }
    if (!head) geometry_issue(invalid,"missing_head","output.weight","missing Qwen4 vocabulary projection");
    else if (head->dims.size()!=2 || head->dims[0]!=width || head->dims[1]!=vocab)
        geometry_issue(invalid,"invalid_head_shape",head->name,"unexpected Qwen4 vocabulary shape");
    if (!ple) geometry_issue(invalid,"missing_ple",ple_name,"missing Qwen4 PLE table");
    else if (ple->dims.size()!=2 || ple->dims[0]!=128)
        geometry_issue(invalid,"invalid_ple_shape",ple_name,"expected PLE rows of width 128");
    else if (!PleTable::source_stride(*ple))
        issue(unsupported,"unsupported_ple_encoding",ple_name,"expected Q8_0 or IQ4_NL PLE rows: "+ple->type);

    // UD-IQ3_XXS changes its gate/up and down encoding in groups of eight.
    // A different mix may run on the same kernels without sharing this name.
    constexpr std::array<std::string_view,5> down={"IQ3_S","IQ4_XS","Q4_K","IQ4_XS","IQ3_S"};
    bool all_q6=true,all_iq=true,complete=true,iq3_schedule=true;
    for (int layer=0;layer<blocks;++layer) for (size_t i=0;i<projections.size();++i) {
        const auto* tensor=routed[layer][i];
        if (!tensor) {
            geometry_issue(invalid,"missing_expert",expert_name(layer,i),"missing Qwen4 routed expert projection");
            complete=false;
            continue;
        }
        if (!expert_shape(*tensor,i))
            geometry_issue(invalid,"invalid_expert_shape",tensor->name,"unexpected Qwen4 expert projection shape");
        const bool q6=tensor->type=="Q6_K",iq=iq_expert(tensor->type);
        all_q6&=q6;
        all_iq&=iq;
        iq3_schedule&=tensor->type==(i==2 ? down[layer/8] : layer<8 ? "IQ3_XXS" : "IQ3_S");
        if (!q6 && !iq) {
            // CPU reference decoding does not admit an execution layout.
            auto detail="unsupported Qwen4 routed expert encoding: "+tensor->type;
            if (kquant::lowbit_format(tensor->type))
                detail+=" (CPU reference decoder available; runtime execution not admitted)";
            issue(unsupported,"unsupported_expert_encoding",tensor->name,std::move(detail));
        }
    }
    // Detect the expert execution layout from all routed descriptors, never
    // from the n-gram table or nominal quantization name. Keep the old pairings
    // as a separate admission rule until other combinations are validated.
    if (complete && all_q6) result.profile=WeightProfile::uniform_q6;
    else if (complete && all_iq) result.profile=WeightProfile::mixed_iq;
    else if (complete && result.compatibility==compatible)
        issue(unsupported,"unsupported_expert_mix",{},"no legacy execution layout accepts this mix of routed expert encodings");

    if (ple && ((result.profile==WeightProfile::uniform_q6 && ple->type!="Q8_0") ||
                (result.profile==WeightProfile::mixed_iq && ple->type!="IQ4_NL")))
        issue(unsupported,"unsupported_profile_combination",ple_name,
              "expert execution layout and PLE encoding are not an admitted legacy combination");
    if (result.supported() && embedding) {
        if (all_q6 && embedding->type=="Q8_0" && head->type=="Q8_0")
            result.variant="q6_k_xl";
        if (iq3_schedule && embedding->type=="Q5_K" && head->type=="Q6_K")
            result.variant="iq3_xxs";
    }
    return result;
}

} // namespace ae::qwen
