#include "draft_pack.hpp"
#include "layers.hpp"
#include "core/binary_file.hpp"

#include <algorithm>
#include <bitset>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ae::flash::detail {
namespace {
using Path=std::filesystem::path;
using Size=std::uint64_t;

struct Encoding {
    std::string_view tag;
    const char* type;
    unsigned block,bytes;
};
constexpr Encoding q8{"q8_0","Q8_0",32,34}, bf{"bf16","BF16",1,2}, f32{"f32","F32",1,4};
struct Spec {
    std::string_view name;
    Encoding encoding;
    unsigned cols,rows;
};

// Flash Next has four residual streams and one dense attention draft layer.
constexpr unsigned stack=4*width;
constexpr Spec layout[]{
    {"fc_embedding.weight",q8,width,width},
    {"fc_hidden.weight",q8,width,width},
    {"pre_fc_norm_embedding.weight",f32,width,1},
    {"pre_fc_norm_hidden.weight",f32,stack,1},
    {"hyper_connection_mixer.hc_norm.weight",f32,stack,1},
    {"hyper_connection_mixer.input_mix_weight_down.weight",bf,stack,320},
    {"hyper_connection_mixer.input_mix_weight_up.weight",bf,320,stack},
    {"attn_hyper_connection.block_inject_weight.weight",bf,stack,4},
    {"attn_hyper_connection.hc_norm.weight",f32,stack,1},
    {"attn_hyper_connection.input_mix_weight_down.weight",bf,stack,320},
    {"attn_hyper_connection.input_mix_weight_up.weight",bf,320,stack},
    {"mlp_hyper_connection.block_inject_weight.weight",bf,stack,4},
    {"mlp_hyper_connection.hc_norm.weight",f32,stack,1},
    {"mlp_hyper_connection.input_mix_weight_down.weight",bf,stack,320},
    {"mlp_hyper_connection.input_mix_weight_up.weight",bf,320,stack},
    {"mlp.gate.weight",bf,width,flash::experts},
    {"mlp.shared_expert.down_proj.weight",q8,hidden,width},
    {"mlp.shared_expert.gate_proj.weight",q8,width,hidden},
    {"mlp.shared_expert.up_proj.weight",q8,width,hidden},
    {"mlp.shared_expert_gate.weight",bf,width,1},
    {"self_attn.indexer.index_qk_proj.weight",q8,width,640},
    {"self_attn.indexer.k_layernorm.weight",f32,128,1},
    {"self_attn.indexer.q_layernorm.weight",f32,128,1},
    {"self_attn.k_norm.weight",f32,256,1},
    {"self_attn.k_proj.weight",q8,width,512},
    {"self_attn.o_proj.weight",q8,6144,width},
    {"self_attn.q_norm.weight",f32,256,1},
    {"self_attn.q_proj.weight",q8,width,12288},
    {"self_attn.v_proj.weight",q8,width,512},
};

Container read_dense(const Path& dir) {
    std::ifstream input(dir/"dense.txt");
    if (!input) throw std::runtime_error("Flash draft: cannot open dense.txt");
    Container file;
    file.path=dir/"dense.bin";
    file.format="flash-rt";
    std::bitset<std::size(layout)> seen;
    Size end=0;
    for (std::string line;std::getline(input,line);) {
        std::istringstream row(line);
        std::string name,tag,extra;
        Size rows,cols,offset,bytes;
        if (!(row>>name>>tag>>rows>>cols>>offset>>bytes) || row>>extra)
            throw std::invalid_argument("Flash draft: malformed dense.txt entry");
        const auto* spec=std::ranges::find(layout,name,&Spec::name);
        if (spec==std::end(layout) || seen.test(spec-layout))
            throw std::invalid_argument("Flash draft: unknown or duplicate tensor "+name);
        seen.set(spec-layout);
        const auto& code=spec->encoding;
        if (tag!=code.tag || cols!=spec->cols || rows!=spec->rows ||
            offset!=(end+255)/256*256 || bytes!=rows*(cols/code.block)*code.bytes)
            throw std::invalid_argument("Flash draft: bad shape, encoding or range for "+name);
        file.tensors.push_back({name,{cols,rows},code.type,offset,bytes});
        end=offset+bytes;
    }
    if (!seen.all() || std::filesystem::file_size(file.path)!=end)
        throw std::invalid_argument("Flash draft: incomplete dense index or incorrect dense.bin size");
    return file;
}

DraftExperts read_experts(const Path& dir) {
    std::ifstream input(dir/"experts.txt");
    std::string tag;
    if (!(input>>tag)) throw std::invalid_argument("Flash draft: expected native Q4_0 or Q8_0 experts.txt");
    // Earlier packs store just the type name. Newer native packs carry GGML
    // type IDs and dimensions, which must also describe the Flash geometry.
    auto field=[&](std::string_view key) {
        std::string name;
        Size value;
        if (!(input>>name>>value) || name!=key)
            throw std::invalid_argument("Flash draft: invalid experts.txt field "+std::string(key));
        return value;
    };
    const bool native=tag=="format";
    if (native) {
        if (!(input>>tag) || tag!="native") throw std::invalid_argument("Flash draft: expected native format");
        const auto type=field("gu_type");
        if (field("d_type")!=type || field("n_expert")!=flash::experts ||
            field("n_embd")!=width || field("n_ff")!=hidden)
            throw std::invalid_argument("Flash draft: incompatible expert geometry or mixed encoding");
        tag=type==2 ? "q4_0" : type==8 ? "q8_0" : "";
    }
    if (tag!="q4_0" && tag!="q8_0")
        throw std::invalid_argument("Flash draft: only native Q4_0 and Q8_0 experts are supported");
    const Size bytes=3ull*width*hidden/32*(tag=="q4_0" ? 18 : 34);
    DraftExperts bank{dir/"experts.bin",tag=="q4_0" ? "Q4_0" : "Q8_0",bytes};
    if ((native && field("blob_bytes")!=bytes) || input>>tag ||
        std::filesystem::file_size(bank.path)!=bank.count*bytes)
        throw std::invalid_argument("Flash draft: inconsistent expert index or experts.bin size");
    return bank;
}
} // namespace

std::array<Tensor,3> DraftExperts::operator[](unsigned id) const {
    if (id>=count) throw std::out_of_range("Flash draft: expert out of range");
    const Size start=id*stride, bytes=stride/3;
    return {{
        {"gate",{width,hidden},type,start,bytes},
        {"up",{width,hidden},type,start+bytes,bytes},
        {"down",{hidden,width},type,start+2*bytes,bytes},
    }};
}

DraftPack::DraftPack(const Path& dir):dense(read_dense(dir)),experts(read_experts(dir)) {
    static_assert(sizeof(int)==4);
    const auto path=dir/"draft_vocab.bin";
    if (!std::filesystem::exists(path)) return;
    const auto size=std::filesystem::file_size(path);
    if (!size || size%sizeof(int) || size>vocabulary*sizeof(int))
        throw std::invalid_argument("Flash draft: invalid draft_vocab.bin size");
    vocab.resize(size/sizeof(int));
    BinaryFile(path).read(0,vocab.data(),size);
    std::bitset<vocabulary> seen;
    for (int id:vocab) {
        if (unsigned(id)>=vocabulary || seen.test(id))
            throw std::invalid_argument("Flash draft: invalid or repeated token in draft_vocab.bin");
        seen.set(id);
    }
}
} // namespace ae::flash::detail
