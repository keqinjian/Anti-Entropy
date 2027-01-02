// Metadata-only fixture; no model downloads, giant sparse files or tensor
// payload allocation. The expected totals are computed independently from
// tools/gguf_qwen4.py::LAYOUTS and BLOCKS for both published profiles.
#include "model/qwen4_cpu_weights.hpp"
#include "execution/qwen_cpu_runtime.hpp"
#include "planner/inspect.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace {
using namespace ae;
using namespace ae::qwen;
using u64=std::uint64_t;
void check(bool ok,const char* label) {
    if (!ok) throw std::runtime_error(label);
}

struct MetadataFile {
    std::filesystem::path path=std::filesystem::temp_directory_path()/
        ("ae-qwen4-cpu-weight-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::unordered_map<std::string,Container::Array> arrays;
    explicit MetadataFile(bool bad_ranges=false) {
        std::ofstream out(path,std::ios::binary);
        auto write=[&]<class T,std::size_t N>(const char* key,const std::array<T,N>& data,std::uint32_t kind) {
            const auto pos=static_cast<u64>(out.tellp());
            constexpr u64 size=sizeof(T)*N;
            out.write(reinterpret_cast<const char*>(data.data()),size);
            arrays.emplace(key,Container::Array{pos,size,N,kind});
        };
        std::array<std::uint8_t,41> recurrent;
        for (unsigned i=0;i<40;++i) recurrent[i]=i%4!=3;
        recurrent[40]=0;
        write("qwen4exp.attention.recurrent_layers",recurrent,7);
        write("qwen4exp.ple.layers",std::array<std::uint8_t,1>{1},7);
        write("qwen4exp.ple.layer_multipliers",std::array<u64,3>{1,2,3},10);
        std::array<std::uint32_t,16> offsets{},sizes;
        for (unsigned i=0;i<16;++i) offsets[i]=i*10000000;
        sizes.fill(10000000);
        if (bad_ranges) sizes.back()=20000000;
        write("qwen4exp.ple.head_offsets",offsets,4);
        write("qwen4exp.ple.head_vocab_sizes",sizes,4);
        // Numeric-looking string entries are not native integer metadata.
        // Keep the fixture tiny and verify that binding rejects the encoding,
        // not merely its decoded values.
        const auto pos=static_cast<u64>(out.tellp());
        for (char value:{'1','2','3'}) {
            const u64 length=1;
            out.write(reinterpret_cast<const char*>(&length),sizeof(length));
            out.put(value);
        }
        arrays.emplace("fixture.text_multipliers",Container::Array{pos,27,3,8});
        check(out.good(),"failed writing small metadata arrays");
    }
    ~MetadataFile() { std::error_code ec; std::filesystem::remove(path,ec); }
};

u64 extent(std::string_view type,const std::vector<u64>& dims) {
    u64 elements=1;
    for (auto d:dims) elements*=d;
    // Independent fixture storage arithmetic matching the Python directory
    // oracle. Keep a real Byte extent while not materializing payload bytes.
    if (type=="F32") return elements*4;
    if (type=="F16" || type=="BF16") return elements*2;
    if (type=="Q8_0") return elements/32*34;
    if (type=="IQ4_NL") return elements/32*18;
    if (type=="Q4_K") return elements/256*144;
    if (type=="Q5_K") return elements/256*176;
    if (type=="Q6_K") return elements/256*210;
    if (type=="IQ3_XXS") return elements/256*98;
    if (type=="IQ3_S") return elements/256*110;
    if (type=="IQ4_XS") return elements/256*136;
    throw std::runtime_error("unknown fixture encoding");
}

void refresh(Model& m) {
    m.count=0;
    m.bytes=0;
    for (const auto& f:m.parts) for (const auto& t:f.tensors) { ++m.count; m.bytes+=t.bytes; }
    for (auto& f:m.parts) f.meta["split.tensors.count"]=std::to_string(m.count);
}

Model model(const MetadataFile& file,bool iq) {
    Model m;
    m.parts.resize(2);
    auto& primary=m.parts[0];
    primary.path=file.path;
    primary.format="gguf";
    primary.meta={{"general.architecture","qwen4exp"},{"general.file_type",iq?"23":"18"},
        {"qwen4exp.block_count","41"},{"qwen4exp.embedding_length","2048"},{"qwen4exp.expert_count","256"},
        {"qwen4exp.expert_used_count","8"},{"qwen4exp.expert_feed_forward_length","512"},
        {"qwen4exp.expert_shared_feed_forward_length","512"},{"qwen4exp.attention.head_count","16"},
        {"qwen4exp.attention.head_count_kv","2"},{"qwen4exp.attention.key_length","256"},
        {"qwen4exp.attention.value_length","256"},{"qwen4exp.hyper_connection.count","4"},
        {"qwen4exp.hyper_connection.low_rank","256"},{"qwen4exp.nextn_predict_layers","1"},
        {"qwen4exp.full_attention_interval","4"},{"qwen4exp.attention.indexer.top_k","2048"},
        {"qwen4exp.rope.dimension_count","64"},{"qwen4exp.rope.freq_base","10000000"},
        {"qwen4exp.attention.layer_norm_rms_epsilon","1e-6"},
        {"qwen4exp.ple.ngram_size","3"},{"qwen4exp.ple.eos_token_id","248044"}};
    primary.arrays=file.arrays;
    // Plan-only tokenizer descriptors: not actual tokenizer data. No array
    // is loaded when pricing a CPU plan.
    primary.meta["tokenizer.ggml.pre"]="qwen4";
    primary.arrays.emplace("tokenizer.ggml.tokens",Container::Array{1*MiB,4*MiB,vocab,8});
    primary.arrays.emplace("tokenizer.ggml.token_type",Container::Array{5*MiB,4ull*vocab,vocab,5});
    primary.arrays.emplace("tokenizer.ggml.merges",Container::Array{8*MiB,5*MiB,247587,8});
    auto& secondary=m.parts[1];
    secondary.path=file.path.string()+".fixture-shard";
    secondary.format="gguf";
    for (unsigned i=0;i<2;++i) {
        m.parts[i].meta["split.count"]="2";
        m.parts[i].meta["split.no"]=std::to_string(i);
    }
    u64 offsets[]{32,64};
    auto add=[&](std::string name,std::string type,std::vector<u64> dims,unsigned part=0) {
        const auto bytes=extent(type,dims);
        m.parts[part].tensors.push_back({std::move(name),std::move(dims),std::move(type),offsets[part],bytes});
        offsets[part]+=bytes;
    };
    add("token_embd.weight",iq?"Q5_K":"Q8_0",{2048,248320});
    add("output.weight",iq?"Q6_K":"Q8_0",{2048,248320});
    add("per_layer_token_embd.weight",iq?"IQ4_NL":"Q8_0",{128,160003584},1);
    add("blk.1.ple_conv1d.weight","F16",{4,8192});
    add("blk.1.ple_key.weight","BF16",{2048,8192});
    add("blk.1.ple_value.weight","BF16",{2048,2048});
    for (const auto* name:{"conv","key","query"})
        add(std::string("blk.1.ple_norm_")+name+".weight","F32",{8192});
    // The fixture includes the whole published directory, including the
    // unused NextN tensors, so required/unused accounting is verifiable.
    add("blk.40.nextn.eh_proj.weight",iq?"Q4_K":"Q8_0",{4096,2048});
    add("blk.40.nextn.hnorm.weight","F32",{8192});
    add("blk.40.nextn.enorm.weight","F32",{2048});
    for (const auto* name:{"output_hc_","blk.40.nextn.hc_head_"}) {
        const std::string p=name,type=iq && p.starts_with("blk.40")?"Q4_K":"Q8_0";
        add(p+"norm.weight","F32",{8192});
        add(p+"down.weight",type,{8192,256});
        add(p+"up.weight",type,{256,8192});
    }
    constexpr const char* down[]{"IQ3_S","IQ4_XS","Q4_K","IQ4_XS","IQ3_S"};
    for (unsigned i=0;i<41;++i) {
        const auto p="blk."+std::to_string(i)+".";
        const auto part=i%2;
        const auto dense=iq && i==40?"Q4_K":"Q8_0";
        for (const auto* conn:{"hc_attn_","hc_ffn_"}) {
            add(p+conn+"norm.weight","F32",{8192},part);
            add(p+conn+"down_inject.weight",dense,{8192,260},part);
            add(p+conn+"up.weight",dense,{256,8192},part);
        }
        add(p+"ffn_gate_inp.weight","F32",{2048,256},part);
        add(p+"ffn_gate_inp_shexp.weight","F32",{2048},part);
        for (const auto* op:{"gate","up","down"}) {
            const bool d=std::string_view(op)=="down";
            const unsigned cols=d?512:2048,rows=d?2048:512;
            const auto kind=i==40?dense:!iq?"Q6_K":d?down[i/8]:i<8?"IQ3_XXS":"IQ3_S";
            add(p+"ffn_"+op+"_exps.weight",kind,{cols,rows,256},part);
            add(p+"ffn_"+op+"_shexp.weight",dense,{cols,rows},part);
        }
        if (i%4==3 || i==40) {
            const auto attention=iq && i!=40?"Q6_K":dense;
            add(p+"attn_q.weight",attention,{2048,8192},part);
            add(p+"attn_output.weight",attention,{4096,2048},part);
            add(p+"attn_k.weight",dense,{2048,512},part);
            add(p+"attn_v.weight",dense,{2048,512},part);
            for (const auto* k:{"q","k"}) {
                add(p+"attn_"+k+"_norm.weight","F32",{256},part);
                add(p+"indexer."+k+"_norm.weight","F32",{128},part);
                add(p+"indexer."+k+"_proj.weight","BF16",{2048,k[0]=='q'?512u:128u},part);
            }
        } else {
            add(p+"attn_qkv_gate.weight",iq?"Q5_K":"Q8_0",{2048,12288},part);
            add(p+"ssm_beta_alpha.weight",dense,{2048,64},part);
            add(p+"ssm_conv1d.weight","F32",{4,8192},part);
            add(p+"ssm_a","F32",{32},part);
            add(p+"ssm_dt.bias","F32",{32},part);
            add(p+"ssm_norm.weight","F32",{128},part);
            add(p+"ssm_out.weight",dense,{4096,2048},part);
        }
    }
    refresh(m);
    check(m.count==912 && m.bytes==(iq?28811116032ull:52200480256ull),"fixture differs from Python layout oracle");
    return m;
}

Tensor& tensor(Model& m,std::string_view name) {
    for (auto& part:m.parts) for (auto& t:part.tensors) if (t.name==name) return t;
    throw std::runtime_error("missing test tensor");
}
void erase(Model& m,std::string_view name) {
    for (auto& part:m.parts) std::erase_if(part.tensors,[&](const auto& t){return t.name==name;});
    refresh(m);
}
template<class F> void rejects(F&& f,const char* reason) {
    bool failed=false;
    try { f(); } catch (const std::exception&) { failed=true; }
    check(failed,reason);
}

void exact_binding(const MetadataFile& file,bool iq) {
    const auto m=model(file,iq);
    for (unsigned context:{1u,2048u,2049u,262144u}) {
        const auto w=bind_cpu_weights(m,context);
        check(w.variant==(iq?"iq3_xxs":"q6_k_xl") && w.context==context,"wrong profile or context");
        const auto& s=w.storage;
        const bool indexed=context>2048;
        // Python gguf_qwen4.LAYOUTS independently summed by storage role.
        check(s.core==(iq?(indexed?2093134336ull:2066909696ull):(indexed?2560365056ull:2534140416ull))
            && s.input_table==(iq?349634560ull:540344320ull)
            && s.ple_table==(iq?11520258048ull:21760487424ull)
            && s.routed==(iq?14361296896ull:26424115200ull)
            && s.max_expert_bytes==(iq?1490944ull:2580480ull)
            && s.required==s.core+s.input_table+s.ple_table+s.routed
            && s.unused==m.bytes-s.required,"binding byte inventory differs from official layout");
        check(w.input.tensor==&m.find("token_embd.weight") &&
              w.ple.table.owner==&m.parts[1] &&
              w.ple.table.tensor==&m.find("per_layer_token_embd.weight") &&
              w.ple.table.row_bytes==(iq?72u:136u),"wrong original tensor/PLE shard binding");
        check(w.ple.index.has_value() && w.ple.index->ple_rows(std::array<int,1>{1}).size()==16,
              "PLE original index binding missing");
        u64 offset=0;
        std::unordered_set<const Tensor*> seen;
        for (const auto& t:w.core_tensors) {
            check(t.core_offset==offset && t.routed_offset==CpuTensor::not_core &&
                  t.tensor->dims.size()<=2 && seen.insert(t.tensor).second &&
                  t.owner==&m.owner(t.tensor->name),"packed core offset, owner or uniqueness wrong");
            offset+=t.tensor->bytes;
        }
        check(offset==s.core && w.core_tensors.size()==(indexed?760u:720u) &&
              s.max_row_bytes==32768 && w.input.core_offset==CpuTensor::not_core &&
              w.ple.table.core_offset==CpuTensor::not_core,"wrong packed core or staging row extent");
        check(w.output.core_offset==0 && w.head.norm.core_offset==w.output.tensor->bytes,
              "core offsets not copied to bound root views");
        offset=0;
        for (const auto& t:w.routed_tensors) {
            check(t.routed_offset==offset && t.core_offset==CpuTensor::not_core &&
                  t.tensor->dims.size()==3 && seen.insert(t.tensor).second &&
                  t.owner==&m.owner(t.tensor->name),"packed routed offset, owner or uniqueness wrong");
            offset+=t.tensor->bytes;
        }
        check(offset==s.routed && w.routed_tensors.size()==120 && w.input.routed_offset==CpuTensor::not_core &&
              w.ple.table.routed_offset==CpuTensor::not_core && w.output.routed_offset==CpuTensor::not_core,
              "wrong packed routed arena layout");
        for (unsigned i=0;i<40;++i) {
            const auto& l=w.layers[i];
            const auto prefix="blk."+std::to_string(i)+".";
            check(l.sparse==(i%4==3) && bool(l.attention.q)==l.sparse && bool(l.recurrent.qkv_gate)!=l.sparse,
                  "wrong recurrent/sparse choice");
            check(bool(l.attention.iq)==(indexed&&l.sparse) && bool(l.attention.ik)==bool(l.attention.iq),
                  "wrong context-specific indexer binding");
            for (std::size_t j=0;j<l.experts.size();++j) {
                const auto& t=w.routed_tensors[i*3+j];
                check(t.tensor==l.experts[j].tensor && t.routed_offset==l.experts[j].routed_offset &&
                      t.matrix_bytes==l.experts[j].matrix_bytes &&
                      l.shared[j].routed_offset==CpuTensor::not_core,"routed offset not copied into bound layer");
            }
            check(l.attn.down.tensor==&m.find(prefix+"hc_attn_down_inject.weight")
                  && l.ffn.down.tensor==&m.find(prefix+"hc_ffn_down_inject.weight")
                  && l.experts[2].tensor==&m.find(prefix+"ffn_down_exps.weight")
                  && l.shared[0].tensor==&m.find(prefix+"ffn_gate_shexp.weight")
                  && l.experts[0].matrix_bytes*256==l.experts[0].tensor->bytes
                  && l.experts[2].row_bytes*2048==l.experts[2].matrix_bytes
                  && l.experts[0].owner==&m.parts[i%2] && l.experts[0].core_offset==CpuTensor::not_core &&
                  l.projection.core_offset!=CpuTensor::not_core &&
                  std::any_of(w.core_tensors.begin(),w.core_tensors.end(),[&](auto ref) {
                      return ref.tensor==l.projection.tensor && ref.core_offset==l.projection.core_offset;
                  }),"wrong matrix/expert original pitch");
        }
    }
    // No draft tensors or vision extras are required for this text-only binding.
    auto bare=m;
    for (auto& p:bare.parts) std::erase_if(p.tensors,[](const auto& t){return t.name.starts_with("blk.40.");});
    refresh(bare);
    check(bind_cpu_weights(bare,2049).storage.unused==0,"unused draft tensors unexpectedly required");
    erase(bare,"blk.3.indexer.q_proj.weight");
    (void)bind_cpu_weights(bare,2048);
    rejects([&]{bind_cpu_weights(bare,2049);},"long context accepted missing indexer");
}

void runtime_plan(const MetadataFile& file) {
    // The second shard does not exist and the first contains only small
    // metadata arrays. This is sufficient for plan_cpu_text, never load.
    const auto m=model(file,false);
    Host h{8,8192*MiB,8192*MiB,{}};
    Limits l; l.cores=4; l.ram=8192*MiB;
    Request r; r.context=2048; r.window=64; r.plan_only=true;
    CpuTextOptions opt; opt.core=CpuCoreResidency::stream;
    const auto stream=plan_cpu_text(m,h,l,r,opt);
    check(!stream.ram.weights.resident && stream.summary.host_weights==0 &&
          stream.summary.workspace==stream.ram.total &&
          stream.summary.disk_weights==stream.weights.storage.required &&
          stream.summary.peak_host_bytes==stream.ram.total &&
          stream.summary.stages.empty() && stream.summary.kv_capacity==r.context,
          "streamed CPU report disagrees with plan");
    const auto minimum=stream.ram.total;
    // Original request remains immutable across probes. A smaller final
    // host availability must still leave the one MiB diagnostic reserve.
    auto observed=opt;
    observed.diagnostic_reserve_bytes=MiB;
    auto final_host=h; final_host.free_ram=minimum+MiB;
    const auto live=plan_cpu_text(m,final_host,l,r,observed);
    check(live.ram.available==minimum && live.ram.total==minimum &&
          live.options.diagnostic_reserve_bytes==MiB &&
          live.summary.effective_ram==minimum && l.ram==8192*MiB,
          "diagnostic reserve lost after lower final host probe");
    --final_host.free_ram;
    rejects([&]{plan_cpu_text(m,final_host,l,r,observed);},
            "one byte below final host+diagnostic grant accepted");
    auto request_cap=l;request_cap.ram=minimum+MiB;
    check(plan_cpu_text(m,h,request_cap,r,observed).ram.available==minimum,
          "diagnostic reserve double-debited or lost at explicit grant boundary");
    --request_cap.ram;
    rejects([&]{plan_cpu_text(m,h,request_cap,r,observed);},
            "one byte below explicit diagnostic-inclusive grant accepted");
    check(cpu_trial_available_ram(64ull*1024*MiB,32ull*1024*MiB,MiB)==32767*MiB &&
          cpu_trial_available_ram(64ull*1024*MiB,30ull*1024*MiB,MiB)==30719*MiB,
          "trial reserve not applied to each fresh snapshot");

    l.ram=minimum;
    opt.core=CpuCoreResidency::fit;
    check(plan_cpu_text(m,h,l,r,opt).ram.weights.resident==0,"CPU auto resident exceeded current RAM grant");
    l.ram=minimum-1;
    rejects([&]{plan_cpu_text(m,h,l,r,opt);},"CPU plan accepted one byte below required RAM");
    l.ram=minimum+stream.weights.storage.core;
    const auto resident=plan_cpu_text(m,h,l,r,opt);
    check(resident.ram.weights.resident==stream.weights.storage.core &&
          resident.ram.total==l.ram && resident.summary.workspace==minimum &&
          resident.summary.disk_weights+resident.summary.host_weights==resident.weights.storage.required,
          "CPU resident accounting does not exactly consume grant");
    for (auto mode:{cpu::GqaHostMode::shared4,cpu::GqaHostMode::shared8}) {
        auto candidate=opt; candidate.gqa=mode;
        if (!cpu::gqa_host_available(cpu::qwen_qsa_shape,mode)) {
            rejects([&]{plan_cpu_text(m,h,l,r,candidate);},"unavailable GQA mode accepted");
            continue;
        }
        auto shared=plan_cpu_text(m,h,l,r,candidate);
        const auto delta=4*(16*(2048+256)-2048);
        check(!shared.resident_core_bytes && shared.ram.total==minimum+delta &&
              shared.options.gqa==mode && shared.ram.workspace_bytes==stream.ram.workspace_bytes+delta,
              "shared GQA scratch not charged before optional residency");
        auto exact=l;exact.ram=shared.ram.total;
        check(plan_cpu_text(m,h,exact,r,candidate).ram.total==exact.ram,"exact GQA RAM grant refused");
        --exact.ram;
        rejects([&]{plan_cpu_text(m,h,exact,r,candidate);},"short GQA RAM grant accepted");
        candidate.diagnostic_reserve_bytes=MiB;
        auto final=h;final.free_ram=shared.ram.total+MiB;
        check(plan_cpu_text(m,final,l,r,candidate).ram.total==shared.ram.total,
              "GQA scratch and replay reserve not priced independently");
        --final.free_ram;
        rejects([&]{plan_cpu_text(m,final,l,r,candidate);},"short combined GQA+diagnostic RAM accepted");
    }
    --l.ram;
    check(!plan_cpu_text(m,h,l,r,opt).ram.weights.resident,"CPU fit policy exceeded boundary");
    opt.core=CpuCoreResidency::resident;
    rejects([&]{plan_cpu_text(m,h,l,r,opt);},"forced core resident silently downgraded");
    l.ram=8192*MiB;opt.core=CpuCoreResidency::stream;
    opt.staging_bytes=stream.weights.storage.max_row_bytes-1;
    rejects([&]{plan_cpu_text(m,h,l,r,opt);},"CPU plan accepted staging shorter than one encoded row");
    opt.staging_bytes=8*MiB;
    auto draft=r;draft.mtp=1;
    rejects([&]{plan_cpu_text(m,h,l,draft,opt);},"CPU plan accepted unvalidated MTP");
    l.gpus={0};
    rejects([&]{plan_cpu_text(m,h,l,r,opt);},"CPU plan accepted GPU grant");
    l.gpus.clear();
    auto raw=r;raw.prompt="123456789";
    opt.input_bytes=8;
    rejects([&]{plan_cpu_text(m,h,l,raw,opt);},"CPU plan accepted text beyond reserved byte allowance");
    // With sufficient grant the whole original expert bank can also be
    // resident. Explicit requirements are priced before optional fit.
    opt.input_bytes=MiB; opt.core=CpuCoreResidency::stream;opt.experts=CpuCoreResidency::resident;
    h.total_ram=h.free_ram=65536*MiB;l.ram=h.free_ram;
    const auto resident_experts=plan_cpu_text(m,h,l,r,opt);
    check(resident_experts.resident_core_bytes==0 &&
          resident_experts.resident_expert_bytes==resident_experts.weights.storage.routed &&
          resident_experts.summary.host_weights==resident_experts.resident_expert_bytes,
          "CPU resident experts accounting");
    l.ram=resident_experts.ram.total;
    opt.core=CpuCoreResidency::fit;
    check(plan_cpu_text(m,h,l,r,opt).resident_core_bytes==0,"optional core stole forced expert grant");
    --l.ram;
    rejects([&]{plan_cpu_text(m,h,l,r,opt);},"forced expert residency silently exceeded RAM");
    l.ram=h.free_ram;opt.experts=CpuCoreResidency::fit;
    const auto both=plan_cpu_text(m,h,l,r,opt);
    check(both.resident_core_bytes==both.weights.storage.core &&
          both.resident_expert_bytes==both.weights.storage.routed &&
          both.ram.weights.resident==both.resident_core_bytes+both.resident_expert_bytes &&
          both.summary.host_weights+both.summary.disk_weights==both.weights.storage.required,
          "CPU both resident accounting");
    auto bad_tokenizer=m;
    bad_tokenizer.parts.front().arrays.at("tokenizer.ggml.tokens").bytes=64*MiB;
    rejects([&]{plan_cpu_text(bad_tokenizer,h,l,r,opt);},"CPU plan accepted unbudgeted tokenizer array");
    bad_tokenizer=m;
    bad_tokenizer.parts.front().arrays.at("tokenizer.ggml.merges").count=1;
    rejects([&]{plan_cpu_text(bad_tokenizer,h,l,r,opt);},"CPU plan accepted inconsistent tokenizer array");
    check(!std::filesystem::exists(m.parts[1].path),"plan touched absent tensor shard");
}

void invalid_binding(const MetadataFile& file) {
    auto bad=[&](auto change,const char* reason) {
        auto m=model(file,false);
        change(m);
        rejects([&]{bind_cpu_weights(m,2049);},reason);
    };
    bad([](auto& m){erase(m,"blk.0.ssm_norm.weight");},"missing recurrent norm accepted");
    bad([](auto& m){erase(m,"output_hc_up.weight");},"missing output HC accepted");
    bad([](auto& m){std::swap(tensor(m,"blk.4.attn_qkv_gate.weight").dims[0],tensor(m,"blk.4.attn_qkv_gate.weight").dims[1]);},
        "transposed equal-size projection accepted");
    bad([](auto& m){auto& t=tensor(m,"blk.3.attn_v.weight"); t.type="Q6_K";t.bytes=extent(t.type,t.dims);refresh(m);},
        "wrong but readable encoding accepted");
    bad([](auto& m){--tensor(m,"blk.0.ssm_norm.weight").bytes;refresh(m);},"wrong stored byte extent accepted");
    bad([](auto& m){tensor(m,"blk.0.ssm_norm.weight").offset=std::numeric_limits<u64>::max();},"offset overflow accepted");
    bad([](auto& m){auto& t=tensor(m,"per_layer_token_embd.weight");--t.dims[1];t.bytes=extent(t.type,t.dims);refresh(m);},
        "wrong PLE row count accepted");
    bad([](auto& m){auto duplicate=tensor(m,"blk.0.ssm_norm.weight");m.parts[1].tensors.push_back(duplicate);refresh(m);},
        "duplicate cross-shard tensor accepted");
    bad([](auto& m){m.parts.pop_back();refresh(m);},"incomplete split accepted");
    bad([](auto& m){m.parts[0].meta["split.no"]="1";},"wrong shard cursor accepted");
    bad([](auto& m){m.parts[0].meta["general.file_type"]="23";},"conflicting declared release accepted");
    bad([](auto& m){m.parts[0].meta["qwen4exp.attention.head_count"]="32";},"wrong head metadata accepted");
    bad([](auto& m){m.parts[0].arrays.at("qwen4exp.ple.head_offsets").count=15;},"short PLE metadata accepted");
    bad([](auto& m){auto& a=m.parts[0].arrays; a.at("qwen4exp.ple.layer_multipliers")=a.at("fixture.text_multipliers");},
        "text-encoded PLE integers accepted");
    bad([](auto& m){++m.bytes;},"wrong model accounting accepted");

    MetadataFile invalid(true);
    rejects([&]{bind_cpu_weights(model(invalid,false),2048);},"out-of-range PLE head accepted");
    const auto m=model(file,false);
    rejects([&]{bind_cpu_weights(m,0);},"zero context accepted");
    rejects([&]{bind_cpu_weights(m,262145);},"oversize context accepted");
    auto wrong=model(file,true);
    auto& e=tensor(wrong,"blk.8.ffn_gate_exps.weight");
    e.type="IQ3_XXS";e.bytes=extent(e.type,e.dims);refresh(wrong);
    rejects([&]{bind_cpu_weights(wrong,2048);},"unrecognized IQ mix accepted");
}
} // namespace

int main() try {
    const MetadataFile metadata;
    exact_binding(metadata,false);
    exact_binding(metadata,true);
    invalid_binding(metadata);
    runtime_plan(metadata);
    std::cout<<"Qwen4 CPU metadata binding: published Q6/IQ3 byte accounting, owner/row/expert pitch, context and malformed descriptors passed\n";
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
