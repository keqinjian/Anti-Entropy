#include "model/qwen4_cpu_weights.hpp"
#include "planner/inspect.hpp"

#include <algorithm>
#include <charconv>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ae::qwen {
namespace {
using u64=std::uint64_t;
constexpr int ple_rows=160003584,ple_boundary=248044;
constexpr unsigned max_context=262144;

// The narrow set of original encodings used by the two published layouts.
// Block geometry follows model/container.cpp; the tensor schedules below
// mirror tools/gguf_qwen4.py::LAYOUTS and the native qwen_weights.cpp binder.
enum class Kind { f32,f16,bf16,q8,q6,q5,q4,iq3s,iq3xxs,iq4xs,iq4nl };
struct Encoding { std::string_view name; u64 width,bytes; };
constexpr Encoding encodings[]={
    {"F32",1,4},{"F16",1,2},{"BF16",1,2},{"Q8_0",32,34},
    {"Q6_K",256,210},{"Q5_K",256,176},{"Q4_K",256,144},
    {"IQ3_S",256,110},{"IQ3_XXS",256,98},{"IQ4_XS",256,136},{"IQ4_NL",32,18}
};
static_assert(sizeof(encodings)/sizeof(*encodings)==static_cast<unsigned>(Kind::iq4nl)+1);
constexpr const Encoding& layout(Kind k) { return encodings[static_cast<unsigned>(k)]; }

u64 add(u64 a,u64 b) {
    if (b>std::numeric_limits<u64>::max()-a) throw std::runtime_error("Qwen4 CPU weight extent overflow");
    return a+b;
}
u64 mul(u64 a,u64 b) {
    if (b && a>std::numeric_limits<u64>::max()/b) throw std::runtime_error("Qwen4 CPU weight extent overflow");
    return a*b;
}
void scalar(const Container& part,const char* key,std::string_view expected) {
    const auto it=part.meta.find(key);
    if (it==part.meta.end() || it->second!=expected)
        throw std::runtime_error(std::string("unexpected Qwen4 CPU metadata: ")+key);
}

// Bound the five fixed metadata arrays before the common profile reader
// materializes their strings. Accept native integer widths (and bool for
// layer flags), rather than depending on how another scalar type formats.
void fixed_array(const Container& part,const char* key,u64 count,bool allow_bool=false) {
    const auto found=part.arrays.find(key);
    u64 width=0;
    if (found!=part.arrays.end()) {
        const auto& a=found->second;
        switch (a.type) {
            case 0: case 1: width=1; break;
            case 2: case 3: width=2; break;
            case 4: case 5: width=4; break;
            case 7: if (allow_bool) width=1; break;
            case 10: case 11: width=8; break;
            default: break;
        }
        if (width && a.count==count && a.bytes==count*width &&
            a.offset<=std::numeric_limits<u64>::max()-a.bytes) return;
    }
    throw std::runtime_error(std::string("unexpected Qwen4 CPU array encoding/extent: ")+key);
}

template<class T,std::size_t N>
std::array<T,N> numbers(const Container& part,std::string_view key) {
    const auto found=part.arrays.find(std::string(key));
    if (found==part.arrays.end() || found->second.count!=N)
        throw std::runtime_error("unexpected Qwen4 PLE metadata: "+std::string(key));
    const auto values=strings(part,key);
    if (values.size()!=N) throw std::runtime_error("unexpected Qwen4 PLE metadata: "+std::string(key));
    std::array<T,N> output{};
    for (std::size_t i=0;i<N;++i) {
        u64 value;
        const auto& raw=values[i];
        const auto [end,ec]=std::from_chars(raw.data(),raw.data()+raw.size(),value);
        if (ec!=std::errc{} || end!=raw.data()+raw.size() || value>u64(std::numeric_limits<T>::max()))
            throw std::runtime_error("invalid Qwen4 PLE metadata: "+std::string(key));
        output[i]=static_cast<T>(value);
    }
    return output;
}

PleIndex ple_index(const Container& part) {
    scalar(part,"qwen4exp.ple.eos_token_id","248044");
    const auto factors=numbers<u64,3>(part,"qwen4exp.ple.layer_multipliers");
    const auto bases=numbers<int,16>(part,"qwen4exp.ple.head_offsets");
    const auto sizes=numbers<int,16>(part,"qwen4exp.ple.head_vocab_sizes");
    // Match the preview's per-head ranges, then reuse PleIndex's bounds
    // validator against the actual table length, rather than INT_MAX.
    if (bases.front()!=0) throw std::runtime_error("invalid Qwen4 PLE first range");
    for (std::size_t i=0;i<bases.size();++i) {
        const auto limit=i+1==bases.size()?ple_rows:bases[i+1];
        if (!sizes[i] || bases[i]>limit || sizes[i]>limit-bases[i])
            throw std::runtime_error("overlapping or out-of-range Qwen4 PLE head");
    }
    return PleIndex(ple_boundary,factors,bases,sizes,ple_rows);
}

struct Location { const Container* owner; const Tensor* tensor; };
enum class Place { core,input_table,ple_table,routed };
class Bind {
    std::unordered_map<std::string_view,Location> tensors_;
    CpuWeightBytes& storage_;
    std::vector<CpuTensor>& core_;
    std::vector<CpuTensor>& routed_;
public:
    Bind(const Model& m,CpuWeights& weights)
        :storage_(weights.storage),core_(weights.core_tensors),routed_(weights.routed_tensors) {
        tensors_.reserve(m.count);
        core_.reserve(m.count);
        routed_.reserve(blocks*3);
        for (const auto& part:m.parts) for (const auto& t:part.tensors)
            tensors_.emplace(t.name,Location{&part,&t}); // unique by validate_shards
    }
    CpuTensor get(const std::string& name,std::initializer_list<u64> dims,Kind type,Place place=Place::core) {
        const auto found=tensors_.find(name);
        if (found==tensors_.end()) throw std::runtime_error("missing Qwen4 CPU weight: "+name);
        const auto [owner,tensor]=found->second;
        const auto& l=layout(type);
        if (!std::equal(dims.begin(),dims.end(),tensor->dims.begin(),tensor->dims.end()) || tensor->type!=l.name)
            throw std::runtime_error("unexpected Qwen4 CPU type or shape: "+name);
        const auto& shape=tensor->dims;
        // GGML dimensions are fastest first; each physical row has complete
        // native quant blocks. Rank-three matrices retain per-expert pitch.
        if (shape[0]%l.width) throw std::runtime_error("partial Qwen4 CPU row: "+name);
        const auto row=mul(shape[0]/l.width,l.bytes);
        const auto matrix=mul(row,shape.size()>1?shape[1]:1);
        const auto bytes=mul(matrix,shape.size()>2?shape[2]:1);
        if (bytes!=tensor->bytes || !bytes ||
            tensor->offset>std::numeric_limits<u64>::max()-bytes)
            throw std::runtime_error("invalid Qwen4 CPU weight extent: "+name);
        CpuTensor view{owner,tensor,row,matrix};
        switch (place) {
        case Place::core:
            if (shape.size()>2) throw std::logic_error("Qwen4 routed matrix counted as core");
            view.core_offset=storage_.core;
            storage_.core=add(storage_.core,bytes);
            core_.push_back(view);
            break;
        case Place::input_table: storage_.input_table=add(storage_.input_table,bytes); break;
        case Place::ple_table: storage_.ple_table=add(storage_.ple_table,bytes); break;
        case Place::routed:
            if (shape.size()!=3) throw std::logic_error("Qwen4 non-expert matrix counted as routed");
            view.routed_offset=storage_.routed;
            storage_.routed=add(storage_.routed,bytes);
            routed_.push_back(view);
            break;
        }
        storage_.required=add(storage_.required,bytes);
        storage_.max_row_bytes=std::max(storage_.max_row_bytes,row);
        return view;
    }
    CpuTensor matrix(const std::string& name,u64 in,u64 out,Kind type=Kind::q8,Place place=Place::core) {
        return get(name+".weight",{in,out},type,place);
    }
    CpuTensor vec(const std::string& name,u64 n) { return get(name,{n},Kind::f32); }
    CpuMixer mixer(const std::string& prefix,bool last=false) {
        return {vec(prefix+"norm.weight",8192),
                matrix(prefix+(last?"down":"down_inject"),8192,last?256:260),
                matrix(prefix+"up",256,8192)};
    }
};
} // namespace

CpuWeights bind_cpu_weights(const Model& m,unsigned context) {
    if (!context || context>max_context) throw std::invalid_argument("Qwen4 CPU context must be 1..262144");
    validate_shards(m.parts);
    const auto& first=m.parts.front();
    if (first.format!="gguf") throw std::runtime_error("Qwen4 CPU requires GGUF model shards");
    if (m.parts.size()>1) scalar(first,"split.no","0"); // read_model normalizes shard order
    u64 bytes=0;
    std::size_t count=0;
    for (const auto& part:m.parts) for (const auto& tensor:part.tensors) {
        bytes=add(bytes,tensor.bytes);
        ++count;
    }
    if (count!=m.count || bytes!=m.bytes) throw std::runtime_error("inconsistent Qwen4 CPU model inventory");
    fixed_array(first,"qwen4exp.attention.recurrent_layers",blocks+1,true);
    fixed_array(first,"qwen4exp.ple.layers",1,true);
    fixed_array(first,"qwen4exp.ple.layer_multipliers",3);
    fixed_array(first,"qwen4exp.ple.head_offsets",16);
    fixed_array(first,"qwen4exp.ple.head_vocab_sizes",16);
    const auto profile=inspect_weight_profile(m);
    if (!profile.supported()) {
        const auto issue=std::find_if(profile.issues.begin(),profile.issues.end(),[&](const auto& x) {
            return x.compatibility==profile.compatibility;
        });
        throw std::runtime_error("unsupported Qwen4 CPU weight profile"+
            (issue==profile.issues.end()?std::string{}:": "+issue->code+" "+issue->tensor));
    }
    const bool iq=profile.variant=="iq3_xxs";
    if (!iq && profile.variant!="q6_k_xl") throw std::runtime_error("Qwen4 CPU requires a published Q6 or IQ3 layout");
    scalar(first,"general.file_type",iq?"23":"18");
    // Geometry checked by inspect_weight_profile covers recurrent/index/PLE
    // sequencing and epsilon/RoPE. Check the remaining fixed dimensions
    // consumed by the 40-layer text binder.
    constexpr std::pair<const char*,const char*> geometry[]={
        {"qwen4exp.embedding_length","2048"},
        {"qwen4exp.expert_count","256"},{"qwen4exp.expert_feed_forward_length","512"},
        {"qwen4exp.expert_shared_feed_forward_length","512"},
        {"qwen4exp.attention.head_count","16"},{"qwen4exp.attention.head_count_kv","2"},
        {"qwen4exp.attention.key_length","256"},{"qwen4exp.attention.value_length","256"},
        {"qwen4exp.hyper_connection.count","4"},{"qwen4exp.hyper_connection.low_rank","256"}};
    for (const auto& [key,value]:geometry) scalar(first,key,value);

    CpuWeights result{};
    result.context=context;
    result.variant=profile.variant;
    Bind b(m,result);
    using enum Kind;
    result.input=b.matrix("token_embd",width,vocab,iq?q5:q8,Place::input_table);
    result.output=b.matrix("output",width,vocab,iq?q6:q8);
    result.head=b.mixer("output_hc_",true);
    result.ple={b.get("per_layer_token_embd.weight",{128,ple_rows},iq?iq4nl:q8,Place::ple_table),
        b.matrix("blk.1.ple_key",2048,8192,bf16),b.matrix("blk.1.ple_value",2048,2048,bf16),
        b.vec("blk.1.ple_norm_key.weight",8192),b.vec("blk.1.ple_norm_query.weight",8192),
        b.vec("blk.1.ple_norm_conv.weight",8192),b.get("blk.1.ple_conv1d.weight",{4,8192},f16),
        ple_index(first)};
    constexpr Kind iq_down[]{iq3s,iq4xs,q4,iq4xs,iq3s};
    for (int i=0;i<blocks;++i) {
        auto& l=result.layers[i];
        const auto p="blk."+std::to_string(i)+".";
        l.attn=b.mixer(p+"hc_attn_");
        l.ffn=b.mixer(p+"hc_ffn_");
        l.sparse=i%4==3;
        if (l.sparse) {
            l.attention={b.matrix(p+"attn_q",2048,8192,iq?q6:q8),b.matrix(p+"attn_k",2048,512),
                b.matrix(p+"attn_v",2048,512),b.vec(p+"attn_q_norm.weight",256),
                b.vec(p+"attn_k_norm.weight",256),{},{},{},{}};
            if (context>2048) {
                l.attention.iq=b.matrix(p+"indexer.q_proj",2048,512,bf16);
                l.attention.ik=b.matrix(p+"indexer.k_proj",2048,128,bf16);
                l.attention.inq=b.vec(p+"indexer.q_norm.weight",128);
                l.attention.ink=b.vec(p+"indexer.k_norm.weight",128);
            }
            l.projection=b.matrix(p+"attn_output",4096,2048,iq?q6:q8);
        } else {
            l.recurrent={b.matrix(p+"attn_qkv_gate",2048,12288,iq?q5:q8),
                b.matrix(p+"ssm_beta_alpha",2048,64),b.get(p+"ssm_conv1d.weight",{4,8192},f32),
                b.vec(p+"ssm_a",32),b.vec(p+"ssm_dt.bias",32),b.vec(p+"ssm_norm.weight",128)};
            l.projection=b.matrix(p+"ssm_out",4096,2048);
        }
        l.router=b.matrix(p+"ffn_gate_inp",2048,256,f32);
        l.shared_router=b.vec(p+"ffn_gate_inp_shexp.weight",2048);
        const auto gate=iq?(i<8?iq3xxs:iq3s):q6,down=iq?iq_down[i/8]:q6;
        l.experts={b.get(p+"ffn_gate_exps.weight",{2048,512,256},gate,Place::routed),
            b.get(p+"ffn_up_exps.weight",{2048,512,256},gate,Place::routed),
            b.get(p+"ffn_down_exps.weight",{512,2048,256},down,Place::routed)};
        l.shared={b.matrix(p+"ffn_gate_shexp",2048,512),b.matrix(p+"ffn_up_shexp",2048,512),
            b.matrix(p+"ffn_down_shexp",512,2048)};
        u64 triplet=0;
        for (const auto& e:l.experts) triplet=add(triplet,e.matrix_bytes);
        result.storage.max_expert_bytes=std::max(result.storage.max_expert_bytes,triplet);
    }
    if (result.storage.required>bytes) throw std::runtime_error("inconsistent Qwen4 CPU weight accounting");
    result.storage.unused=bytes-result.storage.required;
    return result;
}
} // namespace ae::qwen
