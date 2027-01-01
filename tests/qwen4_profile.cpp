#include "model/qwen4_profile.hpp"
#include "planner/inspect.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ae;
using namespace ae::qwen;
using enum WeightCompatibility;
using WeightProfile::uniform_q6;
using WeightProfile::mixed_iq;

void check(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

// Only the metadata arrays are materialized here. Tensor descriptors are
// ordinary host-side fixtures; no giant/sparse weight payload is required.
struct MetadataFile {
    std::filesystem::path path=std::filesystem::temp_directory_path()/
        ("ae-qwen4-profile-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    MetadataFile() {
        std::ofstream out(path,std::ios::binary);
        for (int i=0;i<blocks+1;++i) out.put(char(i%4!=3));
        out.put(1); // PLE layer 1
        check(out.good(),"could not write metadata fixture");
    }
    ~MetadataFile() { std::error_code ec; std::filesystem::remove(path,ec); }
};

Model model(const MetadataFile& file,std::string ple_type="Q8_0",std::string expert_type="Q6_K") {
    Model m;
    auto& part=m.parts.emplace_back();
    part.path=file.path;
    part.format="gguf";
    part.meta={{"general.architecture","qwen4exp"},
        {"qwen4exp.block_count","41"}, {"qwen4exp.expert_used_count","8"},
        {"qwen4exp.full_attention_interval","4"}, {"qwen4exp.attention.indexer.top_k","2048"},
        {"qwen4exp.ple.ngram_size","3"}, {"qwen4exp.rope.dimension_count","64"},
        {"qwen4exp.rope.freq_base","10000000"}, {"qwen4exp.attention.layer_norm_rms_epsilon","1e-6"}};
    part.arrays={{"qwen4exp.attention.recurrent_layers",{0,41,41,7}},
                 {"qwen4exp.ple.layers",{41,1,1,7}}};
    auto add=[&](std::string name,std::vector<uint64_t> dims,std::string type) {
        part.tensors.push_back({std::move(name),std::move(dims),std::move(type),0,128});
        ++m.count; m.bytes+=128;
    };
    add("token_embd.weight",{width,vocab},"Q8_0");
    add("output.weight",{width,vocab},"Q8_0");
    add("output_hc_norm.weight",{8192},"F32");
    add("output_hc_down.weight",{8192,256},"Q8_0");
    add("output_hc_up.weight",{256,8192},"Q8_0");
    add("per_layer_token_embd.weight",{128,16},std::move(ple_type));
    for (int i=0;i<blocks;++i) {
        const auto p="blk."+std::to_string(i)+".";
        add(p+"ffn_gate_exps.weight",{width,512,256},expert_type);
        add(p+"ffn_up_exps.weight",{width,512,256},expert_type);
        add(p+"ffn_down_exps.weight",{512,width,256},expert_type);
    }
    // These roles intentionally do not affect backbone expert layout admission.
    add("blk.3.indexer.q_proj.weight",{2048,512},"BF16");
    add("blk.40.ffn_gate_exps.weight",{2048,512,256},"Q8_0");
    add("optional.weight",{1},"F32");
    return m;
}

Tensor& tensor(Model& m,std::string_view name) {
    auto& tensors=m.parts.front().tensors;
    const auto it=std::find_if(tensors.begin(),tensors.end(),[&](const auto& t){return t.name==name;});
    if (it==tensors.end()) throw std::runtime_error("missing test tensor");
    return *it;
}

bool contains(const Qwen4WeightProfile& p,std::string_view code,std::string_view name={}) {
    return std::any_of(p.issues.begin(),p.issues.end(),[&](const auto& issue) {
        return issue.code==code && (name.empty() || issue.tensor==name);
    });
}

const WeightIssue& severity(const Qwen4WeightProfile& p) {
    const auto it=std::find_if(p.issues.begin(),p.issues.end(),[&](const auto& s){return s.compatibility==p.compatibility;});
    check(it!=p.issues.end(),"status does not match a diagnostic");
    return *it;
}

void legacy_pairings(const MetadataFile& file) {
    const auto q6=model(file);
    auto p=inspect_weight_profile(q6);
    check(p.supported() && p.qwen4_architecture && p.geometry_valid && p.profile==uniform_q6 &&
          p.qwen4_role_scope && p.ple_type=="Q8_0" && p.issues.empty(),"valid legacy Q6 pair rejected");
    check(p.facts.size()==q6.count,"model facts omitted tensors");
    for (size_t i=0;i<p.facts.size();++i)
        check(p.facts[i].tensor==&q6.parts.front().tensors[i],"facts do not reference original model");
    const auto role=[&](WeightRole role) {
        return std::count_if(p.facts.begin(),p.facts.end(),[&](auto& f){return f.role==role;});
    };
    check(role(WeightRole::routed)==120 && role(WeightRole::mtp)==1 && role(WeightRole::other)==1 &&
          role(WeightRole::backbone)==4 && role(WeightRole::ple)==1 && role(WeightRole::head)==1 &&
          role(WeightRole::embedding)==1,"incorrect role inventory");

    // Legacy IQ allow-list accepts any of these four encodings in each
    // backbone projection, including mixtures and homogeneous Q4_K.
    for (const auto* type:{"IQ3_S","IQ3_XXS","IQ4_XS","Q4_K"}) {
        auto iq=model(file,"IQ4_NL",type);
        p=inspect_weight_profile(iq);
        check(p.supported() && p.profile==mixed_iq,"legacy IQ family rejected");
        check(p.variant=="custom","generic IQ layout mislabeled as UD-IQ3_XXS");
        tensor(iq,"blk.0.ffn_gate_exps.weight").type="IQ3_XXS";
        tensor(iq,"blk.2.ffn_down_exps.weight").type="Q4_K";
        check(inspect_weight_profile(iq).supported(),"legacy mixed IQ projection contract changed");
    }

    auto crossed=model(file,"IQ4_NL");
    p=inspect_weight_profile(crossed);
    check(p.profile==uniform_q6 && p.geometry_valid && p.compatibility==unsupported &&
          contains(p,"unsupported_profile_combination"),"Q6 profile still coupled to PLE type or widened");
    crossed=model(file,"Q8_0","IQ3_S");
    p=inspect_weight_profile(crossed);
    check(p.profile==mixed_iq && p.geometry_valid && p.compatibility==unsupported &&
          contains(p,"unsupported_profile_combination"),"IQ profile still coupled to PLE type or widened");
    crossed=model(file,"BF16");
    p=inspect_weight_profile(crossed);
    check(p.profile==uniform_q6 && p.compatibility==unsupported && contains(p,"unsupported_ple_encoding"),
          "unsupported PLE incorrectly admitted");
}

void invalid_and_unsupported(const MetadataFile& file) {
    auto m=model(file);
    m.parts.front().meta["general.architecture"]="llama";
    auto p=inspect_weight_profile(m);
    check(!p.qwen4_architecture && p.compatibility==unsupported && p.facts.size()==m.count,
          "non-Qwen4 facts or unsupported status lost");
    check(!p.qwen4_role_scope && std::all_of(p.facts.begin(),p.facts.end(),[](const auto& f) {
        return f.role==WeightRole::other && f.layer==-1;
    }),"non-target tensor roles misleadingly classified");
    m=model(file);
    m.parts.front().meta["qwen4exp.block_count"]="49";
    m.parts.front().tensors.resize(1); // validly different architecture geometry
    p=inspect_weight_profile(m);
    check(p.qwen4_architecture && !p.qwen4_role_scope && p.compatibility==unsupported && !contains(p,"missing_expert"),
          "valid but different Qwen geometry reported malformed");
    m=model(file);
    m.parts.front().meta["qwen4exp.block_count"]="abc";
    p=inspect_weight_profile(m);
    check(p.compatibility==invalid && contains(p,"invalid_metadata"),"malformed metadata accepted");
    m=model(file);
    m.parts.front().meta.erase("qwen4exp.ple.ngram_size");
    p=inspect_weight_profile(m);
    check(p.compatibility==invalid && contains(p,"missing_metadata"),"missing geometry accepted");
    m=model(file);
    m.parts.front().arrays.at("qwen4exp.attention.recurrent_layers").bytes=1;
    p=inspect_weight_profile(m);
    check(p.compatibility==invalid && contains(p,"invalid_metadata"),"truncated metadata array accepted");
    m=model(file);
    tensor(m,"blk.17.ffn_gate_exps.weight").type="IQ3_S";
    p=inspect_weight_profile(m);
    check(p.profile==WeightProfile::unsupported && p.compatibility==unsupported && contains(p,"unsupported_expert_mix"),
          "cross-family expert mix silently admitted");
    m=model(file);
    tensor(m,"blk.0.ffn_down_exps.weight").type="IQ2_S";
    p=inspect_weight_profile(m);
    check(p.compatibility==unsupported && contains(p,"unsupported_expert_encoding","blk.0.ffn_down_exps.weight"),
          "unsupported expert encoding not diagnosed");
    tensor(m,"output.weight").dims={vocab,width};
    p=inspect_weight_profile(m);
    check(p.compatibility==invalid && severity(p).compatibility==invalid && contains(p,"invalid_head_shape"),
          "invalid status does not take precedence over unsupported encoding");
    m=model(file,"IQ4_NL","IQ3_S");
    tensor(m,"blk.0.ffn_gate_exps.weight").type="Q2_K";
    tensor(m,"blk.39.ffn_down_exps.weight").type="Q3_K";
    p=inspect_weight_profile(m);
    check(!p.supported() && p.geometry_valid && p.profile==WeightProfile::unsupported &&
          p.compatibility==unsupported && p.issue_count==2,
          "reference-only mixed expert layout silently admitted");
    for (const auto& issue:p.issues) {
        check(issue.code=="unsupported_expert_encoding" && issue.compatibility==unsupported &&
              issue.detail.find("CPU reference decoder available")!=std::string::npos &&
              issue.detail.find("runtime execution not admitted")!=std::string::npos,
              "reference-only expert diagnostic lost its execution limitation");
    }
    m=model(file);
    tensor(m,"blk.1.ffn_down_exps.weight").dims={width,512,256}; // identical product, wrong orientation
    p=inspect_weight_profile(m);
    check(p.compatibility==invalid && contains(p,"invalid_expert_shape"),"wrong orientation accepted");
    m=model(file);
    tensor(m,"blk.2.ffn_up_exps.weight").name="blk.2.unknown_exps.weight";
    p=inspect_weight_profile(m);
    check(p.compatibility==invalid && contains(p,"unexpected_expert_tensor") && contains(p,"missing_expert"),
          "missing required expert disguised by another descriptor");
    m=model(file);
    tensor(m,"optional.weight").name="blk.0x.ffn_gate_exps.weight";
    p=inspect_weight_profile(m);
    check(p.compatibility==invalid && contains(p,"invalid_layer_name"),"malformed layer name broadened legacy admission");
    m=model(file);
    for (size_t i=0;i<Qwen4WeightProfile::max_issues+10;++i) {
        auto long_name="blk.0."+std::string(5000,'x')+std::to_string(i)+"_exps.weight";
        m.parts.front().tensors.push_back({std::move(long_name),{256},"F32",0,1024});
        ++m.count;
    }
    p=inspect_weight_profile(m);
    check(p.compatibility==invalid && p.issue_count==Qwen4WeightProfile::max_issues+10 &&
          p.issues.size()==Qwen4WeightProfile::max_issues && p.issues.front().tensor.size()==4096 && p.issues.front().tensor.ends_with("..."),
          "retained diagnostics are not bounded or total count was lost");
    m=model(file);
    tensor(m,"per_layer_token_embd.weight").dims={64,32};
    p=inspect_weight_profile(m);
    check(p.compatibility==invalid && contains(p,"invalid_ple_shape"),"invalid PLE shape not diagnosed");
}

} // namespace

int main() try {
    MetadataFile file;
    legacy_pairings(file);
    invalid_and_unsupported(file);
    std::cout << "Qwen4 profile tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
