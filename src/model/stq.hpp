#pragma once

#include "core/binary_file.hpp"
#include <algorithm>
#include <bit>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace ae::stq {

struct Section {
    uint64_t offset, bytes;
};

// Single-file BASALTMF v2. Only the directory is read on open. Consumers
// can map a section or read individual records without copying the pack.
class Container {
    std::filesystem::path path_;
    std::map<std::string,Section,std::less<>> entries_;
    uint64_t bytes_;

public:
    explicit Container(const std::filesystem::path& path)
        : path_(path), bytes_(std::filesystem::file_size(path)) {
        struct Header { char magic[8]; uint32_t version,count; uint64_t bytes; char reserved[40]; };
        struct Entry { char name[64]; Section section; char digest[32],reserved[16]; };
        static_assert(sizeof(Header)==64 && sizeof(Entry)==128 && std::endian::native==std::endian::little);
        BinaryFile file(path);
        Header h;
        file.read(0,&h,sizeof(h));
        if (std::string_view(h.magic,8)!="BASALTMF" || h.version!=2)
            throw std::runtime_error("expected a single-file BASALTMF v2 pack");
        if (h.bytes!=bytes_ || !h.count || h.count>511)
            throw std::runtime_error("invalid Basalt length or section count");
        std::vector<Entry> directory(h.count);
        file.read(sizeof(h),directory.data(),directory.size()*sizeof(Entry));
        std::sort(directory.begin(),directory.end(),[](const Entry& a,const Entry& b) {
            return a.section.offset<b.section.offset;
        });
        uint64_t end=65536;
        for (const auto& e:directory) {
            const auto [offset,size]=e.section;
            std::string name(e.name,std::find(e.name,e.name+64,'\0'));
            if (name.empty() || !entries_.emplace(name,e.section).second)
                throw std::runtime_error("empty or duplicate Basalt section name");
            if (offset<end || offset%(2u<<20) || offset>bytes_ || size>bytes_-offset)
                throw std::runtime_error("invalid Basalt section range: "+name);
            end=offset+size;
        }
    }

    const std::filesystem::path& path() const { return path_; }
    uint64_t bytes() const { return bytes_; }
    const auto& sections() const { return entries_; }
    bool contains(std::string_view name) const { return entries_.contains(name); }
    Section at(std::string_view name) const {
        const auto it=entries_.find(name);
        if (it==entries_.end()) throw std::runtime_error("missing Basalt section: "+std::string(name));
        return it->second;
    }
    std::string read(std::string_view name) const {
        const auto [offset,size]=at(name);
        std::string data(size,'\0');
        BinaryFile(path_).read(offset,data.data(),data.size());
        return data;
    }
};

// Format v8 permits per-expert rates. A fixed stride is only valid after
// checking each record, not just the first entry of each layer.
inline Section qwen4_w18(const Container& file) {
    constexpr uint64_t layers=40, count=256, stride=1588224;
    const auto data=file.at("experts");
    if (data.bytes!=layers*count*stride || file.at("experts.layout").bytes>(1u<<20))
        throw std::runtime_error("expected Qwen4 35B STQ 4.0 expert geometry");
    std::istringstream layout(file.read("experts.layout"));
    std::string header;
    if (!std::getline(layout,header) || !header.starts_with("# experts v8:"))
        throw std::runtime_error("expected Basalt expert layout v8");
    for (unsigned i=0;i<layers;++i) {
        unsigned layer,gate,down,up;
        uint64_t offset,size;
        if (!(layout>>layer>>gate>>down>>offset>>size>>up) || layer!=i || offset!=i*count*stride ||
            size!=stride || gate!=227 || down!=227 || up!=227)
            throw std::runtime_error("invalid W18 layer: "+std::to_string(i));
        for (unsigned j=0;j<count;++j) {
            char tag;
            unsigned id;
            if (!(layout>>tag>>layer>>id>>gate>>down>>up>>size) || tag!='e' || layer!=i || id!=j ||
                gate!=227 || down!=227 || up!=227 || size!=stride)
                throw std::runtime_error("invalid W18 expert: "+std::to_string(i)+"/"+std::to_string(j));
        }
    }
    if (!(layout>>std::ws).eof()) throw std::runtime_error("unexpected trailing W18 layout records");
    return data;
}

} // namespace ae::stq
