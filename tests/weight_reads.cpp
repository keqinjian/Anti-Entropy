#include "codec/ple.hpp"
#include "core/binary_file.hpp"
#include "core/read_view.hpp"
#include "deepseek/vector_cache.hpp"
#include "model/qwen_text.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("weight read check failed");
}

static void rejects(auto operation, std::string_view reason) {
    try { operation(); }
    catch (const std::exception& e) {
        if (std::string_view(e.what()).find(reason) == std::string_view::npos) throw;
        return;
    }
    throw std::runtime_error("expected weight read to fail");
}

static void cursor(const fs::path& path) {
    { std::ofstream out(path, std::ios::binary); out << "0123456789"; check(out.good()); }
    ae::BinaryFile file(path);
    std::array<char,4> bytes{};
    auto read = [&](uint64_t offset, std::string_view expected) {
        file.read(offset, bytes.data(), expected.size());
        check(std::string_view(bytes.data(), expected.size()) == expected);
    };
    read(0,"01");
    // Short read after a seek. The cached previous position (2) is
    // different from the actual cursor (10), and the EOF flag is set.
    rejects([&]{ file.read(8,bytes.data(),4); }, "short weight read");
    read(2,"23");
    read(4,"45");
    read(8,"89");
    rejects([&]{ file.read(10,bytes.data(),1); }, "short weight read");
    read(0,"01");
    read(2,"2345");
}

template<class T>
static void vector_cache(std::string type, const std::array<T,4>& source) {
    ae::Tensor t{"test", {source.size()}, std::move(type), 0, sizeof(source)};
    std::vector<float> cached;
    unsigned reads = 0;
    auto read = [&](void* dst, size_t bytes) {
        check(bytes == sizeof(source));
        if (++reads == 1) {
            std::memcpy(dst,source.data(),bytes/2);
            throw std::runtime_error("short weight read");
        }
        std::memcpy(dst,source.data(),bytes);
    };
    rejects([&]{ ae::ds::cached_values(cached,t,4,read); }, "short weight read");
    check(cached.empty());
    auto values = ae::ds::cached_values(cached,t,4,read);
    check(values.size() == 4 && values[0] == 1 && values[1] == 2 && values[2] == 3 && values[3] == 4);
    auto reused = ae::ds::cached_values(cached,t,4,read);
    check(reused.data() == values.data() && reads == 2);
    rejects([&]{ ae::ds::cached_values(cached,t,3,read); }, "test");
    check(reads == 2);
    std::vector<float> invalid;
    rejects([&]{ ae::ds::cached_values(invalid,t,3,read); }, "invalid vector");
    check(invalid.empty() && reads == 2);
}

namespace {
constexpr int ple_rows=16384;
enum class PleFormat { iq4, q8 };

constexpr const char* name(PleFormat format) {
    return format==PleFormat::iq4 ? "IQ4_NL" : "Q8_0";
}

constexpr size_t block_bytes(PleFormat format) {
    return format==PleFormat::iq4 ? 18 : 34;
}

// Known binary16 encodings paired with independently specified exact values.
// A signed code times a finite half scale is exactly representable in FP32.
struct Scale { unsigned bits; float value; };
constexpr std::array scales{
    Scale{0x3c00,1.f}, Scale{0x0001,0x1p-24f}, Scale{0x0400,0x1p-14f},
    Scale{0xb555,-1365.f/4096}, Scale{0x7bff,65504.f}, Scale{0x2800,0x1p-5f},
    Scale{0x0000,0.f}, Scale{0x8000,-0.f}
};

Scale scale_for(int row,int block) {
    // Nonzero first scale preserves the row ID in its first four codes.
    return block==0 ? scales.front() : scales[(row+3*block)%scales.size()];
}

int logical_code(PleFormat format,int row,int block,int column) {
    // Four base-16 digits distinguish every row even when the other
    // columns' patterns repeat. Both IQ4 nibble planes and all Q8 codes
    // are exercised, including the negative extrema.
    if (block==0 && column<4)
        return (row>>(4*column))&15;
    // Vary the two planes independently across rows. A fixed phase
    // would leave swaps such as IQ4 columns 14 and 17 undetectable.
    const int plane=column/16;
    const int code=row*(29+2*plane)+block*17+column*7+11*plane;
    return format==PleFormat::iq4 ? code%16 : code%256-128;
}

int signed_code(PleFormat format,int code) {
    // IQ4_NL alphabet, pinned to the ggml revision credited in flash/grids.hpp.
    constexpr int iq4[]{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    return format==PleFormat::iq4 ? iq4[code] : code;
}

void put_block(std::ofstream& out,PleFormat format,int row,int block) {
    const auto scale=scale_for(row,block);
    std::array<unsigned char,34> encoded{};
    encoded[0]=static_cast<unsigned char>(scale.bits);
    encoded[1]=static_cast<unsigned char>(scale.bits>>8);
    for (int column=0;column<32;++column) {
        const int code=logical_code(format,row,block,column);
        if (format==PleFormat::iq4)
            encoded[2+column%16]|=static_cast<unsigned char>(code<<(column/16*4));
        else
            encoded[2+column]=static_cast<unsigned char>(code);
    }
    out.write(reinterpret_cast<const char*>(encoded.data()),block_bytes(format));
}

void poison(ae::Tile& tile) {
    // A second gather must write every requested row, not accidentally
    // leave the correct bytes from the previous pass in its destination.
    for (auto& row:tile) row.fill(0xa5);
}

void compare_ple(PleFormat format,const ae::RowIds& ids,const ae::Tile& tile,
                 std::string_view mode,size_t position) {
    ae::Expanded expanded;
    ae::expand(tile,expanded);
    for (size_t head=0;head<ids.size();++head) {
        const int row=ids[head];
        for (int block=0;block<4;++block) {
            const auto scale=scale_for(row,block);
            const auto* packed=tile[head].data()+34*block;
            auto fail=[&](std::string_view part,int column,uint32_t actual,uint32_t expected) {
                throw std::runtime_error(std::string(name(format))+" PLE "+std::string(mode)+
                    " "+std::string(part)+" mismatch at tile "+std::to_string(position)+
                    ", head "+std::to_string(head)+", row "+std::to_string(row)+
                    ", block "+std::to_string(block)+", column "+std::to_string(column)+
                    ": got "+std::to_string(actual)+", expected "+std::to_string(expected));
            };
            const unsigned actual_scale=unsigned(packed[0])+(unsigned(packed[1])<<8);
            if (actual_scale!=scale.bits)
                fail("half scale bits",0,actual_scale,scale.bits);
            for (int column=0;column<32;++column) {
                const int code=signed_code(format,logical_code(format,row,block,column));
                const float expected=scale.value*float(code);
                const float actual=expanded[head*128+block*32+column];
                const auto expected_code=static_cast<unsigned char>(code);
                if (packed[2+column]!=expected_code)
                    fail("packed code",column,packed[2+column],expected_code);
                const auto actual_bits=std::bit_cast<uint32_t>(actual),expected_bits=std::bit_cast<uint32_t>(expected);
                if (actual_bits!=expected_bits)
                    fail("expanded FP32 bits",column,actual_bits,expected_bits);
            }
        }
    }
}

void ple_reads(const fs::path& path,PleFormat format) {
    // The first row straddles both a 4 KiB page and the host's view
    // allocation boundary, with a nonzero tensor offset.
    const size_t offset=ae::ReadView::alignment()-32;
    const size_t stride=4*block_bytes(format),bytes=ple_rows*stride;
    {
        std::ofstream out(path,std::ios::binary|std::ios::trunc);
        out << std::string(offset,'\x5a');
        for (int row=0;row<ple_rows;++row)
            for (int block=0;block<4;++block) put_block(out,format,row,block);
        check(out.good());
    }
    check(fs::file_size(path)==offset+bytes);
    ae::Model model;
    auto& part=model.parts.emplace_back();
    part.path=path;
    part.tensors.push_back({"per_layer_token_embd.weight",{128,ple_rows},name(format),offset,bytes});
    check(ae::PleTable::source_stride(part.tensors.front())==stride);

    // Deliberately out of order, with adjacent and nonadjacent duplicates,
    // first and last row, and colliding cache slots (0/64 and 1/65).
    const ae::RowIds ids{ple_rows-1,0,73,73,64,4095,8193,0,1,ple_rows-2,65,4095,3,2,0,ple_rows-1};
    constexpr size_t slots=64;
    // Two disjoint eight-row runs, read backwards. The replacements at
    // 8192 and 127 collide with the first and last row left by ids.
    const ae::RowIds replacement{8199,8198,8197,8196,8195,8194,8193,8192,127,126,125,124,123,122,121,120};
    ae::RowIds endpoints;
    for (size_t h=0;h<endpoints.size();++h) endpoints[h]=h%2 ? ple_rows-1 : 0;
    const std::array requests{ids,ids,replacement,endpoints};
    for (size_t mapping:std::array<size_t,2>{0,bytes}) {
        ae::PleTable table(model,slots,mapping);
        const auto mode=mapping ? "mapped read" : "file read";
        for (size_t pass=0;pass<requests.size();++pass) {
            ae::Tile tile;
            poison(tile);
            const auto hits=table.stats.hits;
            table.read(requests[pass],tile);
            compare_ple(format,requests[pass],tile,mode,pass);
            // Both endpoints must miss after the separate replacement
            // call, then hit on the remaining repeated reads.
            if (pass+1==requests.size())
                check(table.stats.hits-hits==endpoints.size()-2);
        }
        check(table.stats.rows==requests.size()*ids.size() && table.stats.hits>0);
        check(table.stats.page_spans>0);
    }

    // A deliberately simple synthetic route: only the current token's
    // multiplier is nonzero. The expected head IDs are therefore plain
    // modular arithmetic, independent of PleIndex's implementation.
    constexpr ae::RowIds bases{0,7000,300,0,16000,3,900,64,128,0,300,33,14,7000,8000,0};
    constexpr ae::RowIds sizes{ple_rows,251,128,ple_rows,384,97,91,997,1001,ple_rows,128,101,29,251,211,ple_rows};
    const ae::qwen::PleIndex index(0,{1,0,0},bases,sizes,ple_rows);
    std::vector<int> history{7,88,17}; // retained prefix, not gathered
    constexpr size_t count=129; // >64 tokens and >1024 initially uncached rows
    for (size_t i=0;i<count;++i)
        history.push_back(i%9==0 ? 0 : i%9==1 ? ple_rows-1 : int(i*2053%ple_rows));
    const auto expected_ids=[&](int token) {
        ae::RowIds result;
        for (size_t h=0;h<result.size();++h) result[h]=bases[h]+token%sizes[h];
        return result;
    };
    // Window budget deliberately smaller than either tensor. Multiple
    // disjoint view ranges are required; two readers fit even on Windows'
    // 64 KiB allocation granularity. Full-map hinting is timing-dependent.
    constexpr size_t window=512*1024;
    check(window<bytes && window/4>=2*ae::ReadView::alignment());
    for (size_t mapping:std::array<size_t,3>{0,bytes,window}) {
        ae::PleTable table(model,slots,mapping,2);
        const auto mode=mapping==0 ? "file gather" : mapping==bytes ? "mapped gather" : "window gather";
        std::vector<ae::Tile> tiles(count);
        for (size_t pass=0;pass<2;++pass) {
            for (auto& tile:tiles) poison(tile);
            table.gather(index,history,tiles);
            for (size_t i=0;i<tiles.size();++i)
                compare_ple(format,expected_ids(history[history.size()-count+i]),tiles[i],mode,i);
        }
        check(table.stats.rows==2*count*ids.size() && table.stats.hits>0 && table.stats.page_spans>0);
    }
}
}

int main() try {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = fs::temp_directory_path() / ("ae-weight-reads-" + std::to_string(stamp));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove(path,ec); }
    } cleanup{path};
    cursor(path);
    vector_cache("F32",std::array<float,4>{1,2,3,4});
    vector_cache("BF16",std::array<std::uint16_t,4>{0x3f80,0x4000,0x4040,0x4080});
    ple_reads(path,PleFormat::iq4);
    ple_reads(path,PleFormat::q8);
    std::cout << "weight read tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
