#include "planner/inspect.hpp"
#include "planner/device_caps.hpp"
#include "codec/ple.hpp"
#include "model/qwen4_profile.hpp"
#ifdef AE_CUDA
#include "codec/matrix_path.cuh"
#include "flash/kernels.cuh"
#endif
#include <algorithm>
#include <charconv>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>

namespace ae {
namespace fs = std::filesystem;
using std::cout;

std::string quote(std::string_view s) {
    std::string result = "\"";
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        if (c < 32) {
            result += "\\u00";
            result += hex[c>>4];
            result += hex[c&15];
        } else {
            if (c=='"' || c=='\\') result += '\\';
            result += char(c);
        }
    }
    return result+'"';
}

const Container& Model::owner(std::string_view name) const {
    for (const auto& part : parts)
        for (const auto& t : part.tensors)
            if (t.name == name) return part;
    throw std::runtime_error("no tensor: " + std::string(name));
}

const Tensor& Model::find(std::string_view name) const { return owner(name).at(name); }

namespace {
std::string extension(const fs::path& path) {
    const auto raw=path.extension().u8string();
    std::string result(raw.begin(),raw.end());
    for (auto& c:result) if (c>='A' && c<='Z') c+='a'-'A';
    return result;
}

// Only a numbered file selected on its own implies siblings. A directory or an
// explicit list must still describe exactly one model.
void gguf_group(std::vector<Container>& parts,bool expand) {
    std::string group;
    for (size_t i=0;i<parts.size();++i) {
        const auto& part=parts[i];
        if (part.format!="gguf" || extension(part.path)!=".gguf") continue;
        const auto utf8=part.path.stem().u8string();
        const std::string stem(utf8.begin(),utf8.end());
        constexpr std::string_view suffix="-00001-of-00002";
        if (stem.size()<=suffix.size()) continue;
        const auto pos=stem.size()-suffix.size();
        if (stem[pos]!='-' || stem.compare(pos+6,4,"-of-")!=0) continue;
        auto digits=[&](size_t offset,unsigned& value) {
            const char* begin=stem.data()+pos+offset;
            auto [end,ec]=std::from_chars(begin,begin+5,value);
            return ec==std::errc{} && end==begin+5;
        };
        unsigned slot,count;
        if (!digits(1,slot) || !digits(10,count) || count==1) continue;
        const auto prefix=stem.substr(0,pos+1);
        if (!group.empty() && prefix!=group)
            throw std::runtime_error("mixed GGUF shard groups; select one numbered file from the intended model");
        group=prefix;
        auto matches=[&](const char* key,unsigned value) {
            auto it=part.meta.find(key);
            return it!=part.meta.end() && it->second==std::to_string(value);
        };
        if (!slot || slot>count || !matches("split.no",slot-1) || !matches("split.count",count))
            throw std::runtime_error(stem+": GGUF shard number or count disagrees with the filename");
        if (!expand || i) continue;
        const auto path=part.path;
        for (unsigned n=1;n<=count;++n) {
            if (n==slot) continue;
            const auto id=std::to_string(n);
            const auto name=prefix+std::string(5-id.size(),'0')+id+stem.substr(pos+6);
            auto sibling=path.parent_path()/fs::u8path(name);
            sibling+=path.extension();
            if (!fs::is_regular_file(sibling))
                throw std::runtime_error("missing GGUF shard "+name+".gguf; place all shards in the same directory");
            parts.push_back(inspect(sibling));
        }
    }
}
} // namespace

Model read_model(std::span<const fs::path> inputs) {
    constexpr auto manifest="model.safetensors.index.json";
    std::vector<fs::path> paths;
    fs::path index;
    bool single_file=false;
    for (const auto& in : inputs) {
        const bool dir=fs::is_directory(in);
        if (dir ? fs::is_regular_file(in/manifest) : in.filename()==manifest) {
            auto path=dir ? in/manifest : in;
            if (!index.empty() && !fs::equivalent(path,index))
                throw std::runtime_error("supply a single Safetensors index");
            index=path;
        } else if (dir) {
            for (const auto& entry : fs::directory_iterator(in)) {
                auto p = entry.path();
                const auto ext=extension(p);
                if ((ext==".gguf" || ext==".safetensors") && entry.is_regular_file())
                    paths.push_back(fs::absolute(p));
            }
        } else {
            single_file=inputs.size()==1;
            paths.push_back(fs::absolute(in).lexically_normal());
        }
    }
    Model m;
    if (!index.empty()) {
        if (!paths.empty()) throw std::runtime_error("supply the index or individual shards, not both");
        m.parts=inspect_index(index);
        m.scope="safetensors_index";
    } else {
        if (paths.empty()) throw std::runtime_error("supply model files or a directory of shards");
        std::sort(paths.begin(),paths.end());
        for (const auto& p : paths) m.parts.push_back(inspect(p));
        if (m.parts.front().format=="gguf") gguf_group(m.parts,single_file);
        // A single Safetensors shard remains inspectable without loading its siblings.
        const auto dir=paths.front().parent_path();
        if (paths.size()>1 && m.parts.front().format=="safetensors" && fs::is_regular_file(dir/manifest) &&
            std::all_of(paths.begin(),paths.end(),[&](const auto& p){return p.parent_path()==dir;})) {
            validate_index(dir/manifest,m.parts);
            m.scope="safetensors_index";
        } else validate_shards(m.parts);
        if (m.parts.front().format=="gguf") {
            m.scope="gguf_model";
            if (m.parts.size()>1)
                std::sort(m.parts.begin(),m.parts.end(),[](const Container& a,const Container& b) {
                    return std::stoul(a.meta.at("split.no")) < std::stoul(b.meta.at("split.no"));
                });
        }
    }
    for (const auto& part : m.parts) {
        for (const auto& t : part.tensors) {
            if (t.bytes > std::numeric_limits<uint64_t>::max()-m.bytes)
                throw std::runtime_error("model size overflow");
            m.bytes += t.bytes;
        }
        if (part.tensors.size() > std::numeric_limits<size_t>::max()-m.count)
            throw std::runtime_error("model tensor count overflow");
        m.count += part.tensors.size();
    }
    return m;
}

uint64_t gpu_budget(const Device& d, uint64_t cap, uint64_t reserve) {
    return std::min(cap, d.free > reserve ? d.free-reserve : 0);
}

static void print_capabilities(int sm) {
#ifdef AE_CUBLAS
    const auto caps=planner::matrix_caps(sm);
#else
    const planner::MatrixCaps caps{};
#endif
    cout << ",\"capabilities\":{\"qwen_boost\":"
         << (caps.qwen_boost ? quote(matmul_name(*caps.qwen_boost)) : "null")
         << ",\"flash_boost\":";
    switch (caps.flash_boost) {
        case planner::FlashRole::primary: cout << "\"primary\""; break;
        case planner::FlashRole::peer: cout << "\"peer\""; break;
        case planner::FlashRole::none: cout << "null"; break;
    }
    cout << ",\"prefill_helpers\":[";
    if (caps.helpers[0]) cout << caps.helpers[0];
    if (caps.helpers[1]) cout << ',' << caps.helpers[1];
    cout << "],\"flash_rt_peers\":{";
#ifdef AE_CUDA
    auto peers=planner::flash_rt_peers(sm,flash::gpu::has_iq_pairs());
    if (peers.automatic) cout << "\"auto\":" << peers.automatic;
    if (peers.fixed_phase) cout << ",\"phase\":" << peers.fixed_phase;
#endif
    cout << "}}";
}

void print_host(const Host& h, HostView view, std::span<const std::string_view> features) {
    cout << "{\"physical_cores\":" << h.cores << ",\"ram_bytes\":" << h.total_ram
         << ",\"available_bytes\":" << h.free_ram << ",\"cuda\":" << quote(h.gpu_status);
#ifdef AE_CUDA_TARGETS
    cout << ",\"cuda_targets\":" << quote(AE_CUDA_TARGETS);
#endif
    if (!features.empty()) {
        cout << ",\"features\":[";
        bool first=true;
        for (auto name : features) {
            if (!first) cout << ',';
            first=false;
            cout << quote(name);
        }
        cout << ']';
    }
    cout << ",\"devices\":[";
    bool first=true;
    for (const auto& d : h.devices) {
        if (!first) cout << ',';
        first=false;
        cout << "{\"gpu\":" << d.ordinal << ",\"name\":" << quote(d.name)
             << ",\"pci\":" << quote(d.pci) << ",\"sm\":" << d.sm;
        if (view!=HostView::plan) {
            // Keep stable local identity out of exported inspection reports.
            if (!d.uuid.empty()) cout << ",\"uuid\":" << quote(d.uuid);
            if (d.sms) cout << ",\"sms\":" << d.sms;
            print_capabilities(d.sm);
        }
#ifdef AE_CUDA
        if (d.sm==75) cout << ",\"turing_tensor_device\":" << (cuda::turing_tensor_device(d.name)?"true":"false");
#endif
        cout << ",\"vram_bytes\":" << d.total << ",\"free_bytes\":"
             << (view==HostView::inventory ? "null" : std::to_string(d.free)) << '}';
    }
    cout << "]}";
}

void print_plan(const Host& host, const Limits& b, const Model& m, std::string_view name, unsigned rows) {
    std::map<std::string,size_t> types;
    const Tensor* fallback=nullptr;
    for (const auto& p : m.parts) for (const auto& t : p.tensors) {
        ++types[t.type];
        if (!fallback || t.name=="per_layer_token_embd.weight") fallback=&t;
    }
    if (!fallback) throw std::runtime_error("model has no tensors");
    if (name.empty()) name=fallback->name;
    const auto& part=m.owner(name);
    const auto& t=part.at(name);
    auto file=part.path.filename().u8string();
    cout << "{\"host\":";
    print_host(host,HostView::plan);
    cout << ",\"limits\":{\"cores\":" << b.cores << ",\"ram_bytes\":" << b.ram
         << ",\"pinned_bytes\":" << b.pinned << ",\"scratch_disk_bytes\":" << b.disk
         << ",\"reserve_per_gpu\":" << b.reserve << "},\"format\":" << quote(m.parts.front().format)
         << ",\"scope\":" << quote(m.scope) << ",\"parts\":" << m.parts.size()
         << ",\"tensors\":" << m.count << ",\"tensor_bytes\":" << m.bytes;
    cout << ",\"types\":{";
    bool first=true;
    for (const auto& [k,n] : types) {
        if (!first) cout << ',';
        first=false;
        cout << quote(k) << ':' << n;
    }
    cout << "},\"tensor\":{\"name\":" << quote(name) << ",\"file\":"
         << quote(std::string(file.begin(),file.end())) << ",\"offset\":" << t.offset
         << ",\"bytes\":" << t.bytes << ",\"type\":" << quote(t.type) << ",\"dims_fastest_first\":[";
    for (size_t i=0;i<t.dims.size();++i) cout << (i?",":"") << t.dims[i];
    const auto stride=PleTable::source_stride(t);
    if (!stride || t.dims[1]<rows) {
        cout << "]},\"path_support\":\"metadata_only\"}\n";
        return;
    }
    const auto support=t.type=="IQ4_NL" ? "iq4_nl_rows_f32_exact" : "q8_0_rows_f32_exact";
    cout << "]},\"path_support\":" << quote(support);
    const uint64_t packed=rows*sizeof(Packed), expanded=rows*512ull;
    // The file reader widens a single IQ4_NL row at a time. GPU uploads
    // use the same Q8_0 tiles and scratch space for both source formats.
    const auto host_rows=packed+(stride==sizeof(Packed) ? 0 : stride);
    auto gap=[](uint64_t need,uint64_t have){ return need>have ? need-have : 0; };
    cout << ",\"rows\":" << rows << ",\"payload_bytes\":" << rows*stride << ",\"packed_bytes\":" << packed
         << ",\"ordered\":true,\"work\":\"one_row_batch\",\"candidates\":[";
    first=true;
    auto candidate=[&](std::string_view path,int id,uint64_t capacity,uint64_t host_bytes,
                       uint64_t pinned,uint64_t gpu,uint64_t upload, bool available) {
        auto ram_gap=gap(host_bytes,std::min(host.free_ram,b.ram));
        auto pin_gap=gap(pinned,b.pinned);
        auto vram_gap=gap(gpu,capacity);
        const char* reason=!available?"device_unavailable":b.cores>host.cores?"cores":
                           ram_gap?"ram":pin_gap?"pinned":vram_gap?"vram":"feasible";
        if (!first) cout << ',';
        first=false;
        cout << "{\"path\":" << quote(path) << ",\"gpu\":" << id
             << ",\"ram\":" << host_bytes << ",\"pinned\":" << pinned
             << ",\"vram_budget\":" << capacity << ",\"vram\":" << gpu
             << ",\"h2d\":" << upload << ",\"ram_short\":" << ram_gap
             << ",\"pinned_short\":" << pin_gap << ",\"vram_short\":" << vram_gap
             << ",\"status\":" << quote(reason) << ",\"elapsed_ms\":null}";
    };
    candidate("cpu_reference",-1,0,host_rows+expanded,0,0,0,true);
    for (size_t i=0;i<b.gpus.size();++i) {
        int id=b.gpus[i];
        auto d=std::find_if(host.devices.begin(),host.devices.end(),[&](auto& dev){return dev.ordinal==id;});
        bool ok=d!=host.devices.end();
        auto cap=ok ? gpu_budget(*d,b.caps[i],b.reserve) : 0;
        candidate("cpu_expand_upload",id,cap,host_rows+expanded,expanded,expanded,expanded,ok);
        candidate("compact_upload",id,cap,host_rows,packed,packed+expanded,packed,ok);
    }
    cout << "],\"rule\":\"filter gaps, minimize transfer for the same destination; latency unmeasured\"}\n";
}

namespace {
struct StorageCount {
    size_t tensors=0;
    uint64_t bytes=0;

    void include(const Tensor& t) {
        if (t.bytes>UINT64_MAX-bytes) throw std::runtime_error("tensor byte count overflow");
        ++tensors;
        bytes+=t.bytes;
    }
};
struct StorageGroup {
    StorageCount total;
    std::map<std::string,StorageCount> types;
};

std::string_view role_name(qwen::WeightRole role) {
    using enum qwen::WeightRole;
    switch (role) {
    case routed: return "routed";
    case ple: return "ple";
    case mtp: return "mtp";
    case embedding: return "embedding";
    case head: return "head";
    case backbone: return "backbone";
    case other: return "other";
    }
    throw std::logic_error("unknown weight role");
}

std::string_view profile_name(qwen::WeightProfile profile) {
    using enum qwen::WeightProfile;
    switch (profile) {
    case uniform_q6: return "uniform_q6";
    case mixed_iq: return "mixed_iq";
    case unsupported: return "unsupported";
    }
    throw std::logic_error("unknown weight profile");
}

std::string_view compatibility_name(qwen::WeightCompatibility compatibility) {
    using enum qwen::WeightCompatibility;
    switch (compatibility) {
    case compatible: return "legacy_compatible";
    case unsupported: return "unsupported";
    case invalid: return "invalid";
    }
    throw std::logic_error("unknown weight compatibility");
}

// GGUF labels are read as bytes. Keep the compatibility report valid UTF-8
// even when the metadata contains a malformed label (legacy inspect unchanged).
std::string compat_quote(std::string_view text) {
    constexpr size_t max_label_bytes=4096;
    const bool truncated=text.size()>max_label_bytes;
    text=text.substr(0,max_label_bytes);
    std::string valid;
    valid.reserve(text.size());
    for (size_t i=0;i<text.size();) {
        const auto lead=static_cast<unsigned char>(text[i]);
        const size_t n=lead<0x80 ? 1 : lead>=0xc2 && lead<=0xdf ? 2 :
                       lead>=0xe0 && lead<=0xef ? 3 : lead>=0xf0 && lead<=0xf4 ? 4 : 0;
        bool ok=n && n<=text.size()-i;
        for (size_t j=1;ok && j<n;++j) {
            const auto c=static_cast<unsigned char>(text[i+j]);
            ok=c>=0x80 && c<=0xbf;
            if (j==1) ok=ok && !(lead==0xe0 && c<0xa0) && !(lead==0xed && c>=0xa0) &&
                                  !(lead==0xf0 && c<0x90) && !(lead==0xf4 && c>=0x90);
        }
        if (!ok) { valid+="\xef\xbf\xbd"; ++i; }
        else { valid.append(text.substr(i,n)); i+=n; }
    }
    if (truncated) valid+="...";
    return quote(valid);
}

const char* boolean(bool value) { return value ? "true" : "false"; }

void print_storage(const StorageCount& count) {
    cout << "\"tensors\":" << count.tensors << ",\"bytes\":" << count.bytes;
}
} // namespace

void print_compat(const Model& m) {
    // The same capability check used by the runtime; the report never has
    // its own allowlist or opens a tensor payload to inspect a weight value.
    const auto profile=qwen::inspect_weight_profile(m);
    std::map<std::string_view,StorageGroup> groups;
    for (const char* group:{"routed","ple","mtp","embedding","head","backbone","other"})
        groups.try_emplace(group);
    StorageCount total;
    std::vector<const qwen::WeightFact*> routed;
    for (const auto& fact:profile.facts) {
        const auto& t=*fact.tensor;
        auto& group=groups.at(role_name(fact.role));
        group.total.include(t);
        group.types[t.type].include(t);
        total.include(t);
        if (fact.role==qwen::WeightRole::routed) routed.push_back(&fact);
    }
    if (total.tensors!=m.count || total.bytes!=m.bytes)
        throw std::logic_error("weight role accounting does not match model inventory");
    constexpr size_t detail_limit=256;
    const auto shown_routed=std::min(routed.size(),detail_limit);
    const auto shown_issues=profile.issues.size();
    std::partial_sort(routed.begin(),routed.begin()+shown_routed,routed.end(),[](const auto* a,const auto* b) {
        if (a->layer!=b->layer) return a->layer<b->layer;
        return a->tensor->name<b->tensor->name;
    });
    uint64_t file_bytes=0;
    for (const auto& part:m.parts) {
        const auto size=fs::file_size(part.path);
        if (size>UINT64_MAX-file_bytes) throw std::runtime_error("model file size overflow");
        file_bytes+=size;
    }
    const auto& meta=m.parts.front().meta;
    auto arch=meta.find("general.architecture");
    cout << "{\"schema\":1,\"kind\":\"qwen4_weight_compat\",\"scope\":" << compat_quote(m.scope)
         << ",\"format\":" << compat_quote(m.parts.front().format)
         << ",\"architecture\":" << (arch==meta.end()?"null":compat_quote(arch->second))
         << ",\"parts\":" << m.parts.size() << ",\"tensors\":" << total.tensors
         << ",\"payload_bytes\":" << total.bytes << ",\"file_bytes\":" << file_bytes
         << ",\"status\":" << compat_quote(compatibility_name(profile.compatibility))
         << ",\"profile\":" << compat_quote(profile_name(profile.profile))
         << ",\"variant\":" << (profile.supported()?compat_quote(profile.variant):"null")
         << ",\"role_scope\":" << compat_quote(profile.qwen4_role_scope ? "qwen4_41_layer_names" : "unclassified")
         << ",\"legacy_geometry_valid\":" << boolean(profile.geometry_valid)
         << ",\"ple_type\":" << compat_quote(profile.ple_type)
         << ",\"cuda_build\":"
#ifdef AE_CUDA
         << "true"
#else
         << "false"
#endif
         << ",\"metadata_only\":true,\"runtime_verified\":false"
         << ",\"note\":\"Header, shard and tensor-range checks only. Legacy layout compatibility is not "
            "a complete loader, operator, numerical or device verification. Malformed UTF-8 labels are replaced; "
            "labels longer than 4096 bytes are shortened. File bytes are selected shard lengths, not allocated disk bytes. "
            "Shard provenance is not authenticated. Use ae run --plan for deployment.\""
         << ",\"issue_count\":" << profile.issue_count
         << ",\"issues_truncated\":" << boolean(shown_issues!=profile.issue_count)
         << ",\"issues\":[";
    bool first=true;
    for (size_t i=0;i<shown_issues;++i) {
        const auto& issue=profile.issues[i];
        if (!first) cout << ',';
        first=false;
        cout << "{\"code\":" << compat_quote(issue.code) << ",\"status\":"
             << compat_quote(compatibility_name(issue.compatibility)) << ",\"tensor\":" << compat_quote(issue.tensor)
             << ",\"detail\":" << compat_quote(issue.detail) << '}';
    }
    cout << "],\"groups\":{";
    first=true;
    for (const auto& [name,group]:groups) {
        if (!first) cout << ',';
        first=false;
        cout << compat_quote(name) << ":{";
        print_storage(group.total);
        cout << ",\"types\":{";
        bool first_type=true;
        for (const auto& [name,count]:group.types) {
            if (!first_type) cout << ',';
            first_type=false;
            cout << compat_quote(name) << ":{";
            print_storage(count);
            cout << '}';
        }
        cout << "}}";
    }
    cout << "},\"routed_projection_count\":" << routed.size()
         << ",\"routed_projections_truncated\":" << boolean(shown_routed!=routed.size())
         << ",\"routed_projections\":[";
    first=true;
    for (size_t i=0;i<shown_routed;++i) {
        const auto* fact=routed[i];
        if (!first) cout << ',';
        first=false;
        const auto& t=*fact->tensor;
        cout << "{\"layer\":" << fact->layer << ",\"tensor\":" << compat_quote(t.name)
             << ",\"type\":" << compat_quote(t.type) << ",\"bytes\":" << t.bytes
             << ",\"dims_fastest_first\":[";
        for (size_t i=0;i<t.dims.size();++i) cout << (i?",":"") << t.dims[i];
        cout << "]}";
    }
    cout << "],\"weight_only_scope\":\"Raw descriptor bytes, assuming all selected non-expert tensors resident, including "
            "unclassified tensors conservatively. Only present descriptors count, not missing required "
            "weights. PLE excluded; MTP listed separately. No alignment, runtime expansion, device "
            "reserves, allocator, workspace, KV or other state costs; not a GPU fit decision. "
            "Nonexpert fields exclude PLE and MTP and include other. Routed room is calculated without MTP "
            "and capped at routed payload.\""
         << ",\"weight_only_budgets\":[";
    if (profile.geometry_valid) {
        auto bytes=[&](std::string_view group){ return groups.at(group).total.bytes; };
        const auto core=bytes("backbone")+bytes("embedding")+bytes("head")+bytes("other");
        const auto non_draft=core+bytes("routed");
        const auto with_mtp=non_draft+bytes("mtp");
        first=true;
        for (unsigned gib:{8,10,12,16,20,24,32,48}) {
            if (!first) cout << ',';
            first=false;
            const auto budget=uint64_t(gib)*1024*MiB;
            const auto room=std::min(bytes("routed"),budget>core?budget-core:0);
            cout << "{\"budget_bytes\":" << budget
                 << ",\"raw_nonexpert_bytes\":" << core
                 << ",\"raw_nonexpert_fits\":" << boolean(core<=budget)
                 << ",\"raw_non_ple_non_mtp_bytes\":" << non_draft
                 << ",\"raw_non_ple_bytes\":" << with_mtp
                 << ",\"raw_non_ple_non_mtp_fits\":" << boolean(non_draft<=budget)
                 << ",\"raw_non_ple_fits\":" << boolean(with_mtp<=budget)
                 << ",\"raw_routed_room_bytes\":" << room << '}';
        }
    }
    cout << "]}\n";
}

}
