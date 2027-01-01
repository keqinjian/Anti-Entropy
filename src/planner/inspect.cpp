#include "planner/inspect.hpp"
#include "codec/ple.hpp"
#ifdef AE_CUDA
#include "codec/matrix_path.cuh"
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

void print_host(const Host& h, bool inventory) {
    cout << "{\"physical_cores\":" << h.cores << ",\"ram_bytes\":" << h.total_ram
         << ",\"available_bytes\":" << h.free_ram << ",\"cuda\":" << quote(h.gpu_status)
         << ",\"devices\":[";
    bool first=true;
    for (const auto& d : h.devices) {
        if (!first) cout << ',';
        first=false;
        cout << "{\"gpu\":" << d.ordinal << ",\"name\":" << quote(d.name)
             << ",\"pci\":" << quote(d.pci) << ",\"sm\":" << d.sm;
#ifdef AE_CUDA
        if (d.sm==75) cout << ",\"turing_tensor_device\":" << (cuda::turing_tensor_device(d.name)?"true":"false");
#endif
        cout << ",\"vram_bytes\":" << d.total << ",\"free_bytes\":"
             << (inventory ? "null" : std::to_string(d.free)) << '}';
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
    print_host(host,false);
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
}
