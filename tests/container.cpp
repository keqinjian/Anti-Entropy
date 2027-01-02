#include "planner/inspect.hpp"
#include "codec/ple.hpp"
#include "flash/quant.hpp"
#include "model/qwen_text.hpp"

#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("container check failed");
}

static void rejects(auto operation, std::string_view reason = {}) {
    try { operation(); }
    catch (const std::exception& e) {
        if (std::string_view(e.what()).find(reason) == std::string_view::npos) throw;
        return;
    }
    throw std::runtime_error("expected malformed input to fail");
}

// One scalar per shard, with the same zero-based split numbering as Qwen4.
static void write_shard(const fs::path& path, unsigned slot, std::uint64_t dim = 1) {
    std::ofstream out(path, std::ios::binary);
    auto put = [&](auto value){ out.write(reinterpret_cast<const char*>(&value), sizeof value); };
    auto text = [&](std::string_view value){ put(std::uint64_t(value.size())); out << value; };
    out << "GGUF";
    put(std::uint32_t{3});
    put(std::uint64_t{1});
    put(std::uint64_t{3});
    auto meta = [&](std::string_view key, std::uint32_t value) {
        text(key);
        put(std::uint32_t{4});
        put(value);
    };
    meta("split.count", 2);
    meta("split.no", slot);
    meta("split.tensors.count", 2);
    text("tensor." + std::to_string(slot));
    put(std::uint32_t{1});
    put(dim);
    put(std::uint32_t{0});
    put(std::uint64_t{0});
    out << std::string((32 - std::uint64_t(out.tellp()) % 32) % 32, '\0');
    put(1.0f);
    check(out.good());
}

static void gguf_files(const fs::path& dir) {
    fs::create_directory(dir);
    const auto a = dir / u8"模型 A-00001-of-00002.GGUF", b = dir / u8"模型 A-00002-of-00002.GGUF";
    const auto other = dir / "B-00002-of-00002.gguf";
    auto read = [](const fs::path& file){ return ae::read_model(std::array{file}); };
    write_shard(a, 0);
    rejects([&]{ read(a); }, "missing GGUF shard");
    write_shard(b, 1);
    for (const auto& selected : {a, b, dir}) {
        const auto m = read(selected);
        check(m.scope == "gguf_model" && m.count == 2 && m.bytes == 8 && m.parts.size() == 2);
        check(m.parts[0].path == a && m.parts[1].path == b);
    }
    write_shard(other, 1);
    check(read(b).parts.front().path == a);
    rejects([&]{ read(dir); }, "mixed GGUF shard groups");
    rejects([&]{ ae::read_model(std::array{a, other}); }, "mixed GGUF shard groups");
    write_shard(b, 0);
    rejects([&]{ read(a); }, "disagrees with the filename");
    write_shard(b, 1, 0);
    rejects([&]{ read(a); }, "empty GGUF tensor dimension");
    write_shard(b, 1);
    fs::resize_file(b, fs::file_size(b)-1);
    rejects([&]{ read(a); }, "00002-of-00002.GGUF: truncated tensor data");
    for (const auto& p : {a, b, other, dir}) fs::remove(p);
}

// Small ordinary records pin the header validation contract independently
// of real weights. The invalid case is just a missing declared descriptor.
static void gguf_metadata(const fs::path& path) {
    auto write = [&](std::uint64_t tensors,std::uint32_t version=3) {
        std::ofstream out(path, std::ios::binary);
        auto put = [&](auto value){ out.write(reinterpret_cast<const char*>(&value),sizeof value); };
        auto text = [&](std::string_view value){ put(std::uint64_t(value.size())); out << value; };
        out << "GGUF";
        put(version);
        put(tensors);
        put(std::uint64_t{5});
        text("general.alignment");
        put(std::uint32_t{4});
        put(std::uint32_t{16});
        text("labels");
        put(std::uint32_t{9}); // array
        put(std::uint32_t{8}); // string elements
        put(std::uint64_t{2});
        text("");
        text("example");
        text("indices");
        put(std::uint32_t{9});
        put(std::uint32_t{5}); // signed 32-bit integer elements
        put(std::uint64_t{3});
        for (std::int32_t i : {-17, 0, 42}) put(i);
        text("scores");
        put(std::uint32_t{9});
        put(std::uint32_t{6}); // float elements
        put(std::uint64_t{2});
        put(1.25f);
        put(-.5f);
        text("empty");
        put(std::uint32_t{9});
        put(std::uint32_t{12}); // double elements, no data follows
        put(std::uint64_t{0});
        text("scalar");
        put(std::uint32_t{1});
        put(std::uint64_t{1});
        put(std::uint32_t{0});
        put(std::uint64_t{0});
        out << std::string((16-std::uint64_t(out.tellp())%16)%16,'\0');
        put(1.0f);
        check(out.good());
    };
    write(1);
    auto file=ae::inspect(path);
    check(file.tensors.size()==1 && file.tensors.front().offset%16==0);
    auto check_arrays = [](const ae::Container& file) {
        check(ae::strings(file,"labels")==std::vector<std::string>{"","example"});
        check(ae::strings(file,"indices")==std::vector<std::string>{"-17","0","42"});
        check(ae::strings(file,"scores")==std::vector<std::string>{"1.25","-0.5"});
        check(ae::strings(file,"empty").empty());
    };
    check_arrays(file);
    check(file.arrays.at("indices").bytes==3*sizeof(std::int32_t));
    auto& indices=file.arrays.at("indices");
    --indices.count; // The fixed-width extent must match exactly, not just fit.
    rejects([&]{ ae::strings(file,"indices"); },"invalid GGUF array extent");
    auto& labels=file.arrays.at("labels");
    labels.count=3;
    rejects([&]{ ae::strings(file,"labels"); },"invalid GGUF array extent");
    write(1,2);
    check_arrays(ae::inspect(path));
    write(16);
    rejects([&]{ ae::inspect(path); },"GGUF header counts exceed metadata extent");
    fs::remove(path);
}

// Fixed-width metadata crosses both 4 KiB read boundaries and a short
// tail. Verify the exact independent decimal values and row order for all
// GGUF numeric scalar encodings, not just the usual token-type int32 table.
static void gguf_numeric_arrays(const fs::path& path) {
    std::vector<std::pair<std::string,std::vector<std::string>>> expected;
    {
        std::ofstream out(path,std::ios::binary);
        auto put=[&](auto value){ out.write(reinterpret_cast<const char*>(&value),sizeof value); };
        auto text=[&](std::string_view value){ put(std::uint64_t(value.size())); out << value; };
        out << "GGUF";
        put(std::uint32_t{3}); put(std::uint64_t{0}); put(std::uint64_t{13});
        auto write=[&]<class T>(std::uint32_t kind,std::array<T,3> pattern,
                               std::array<std::string,3> decimal,
                               size_t n=2*4096/sizeof(T)+3,std::string_view suffix={}) {
            const auto key="numeric."+std::to_string(kind)+std::string(suffix);
            text(key);
            put(std::uint32_t{9}); put(kind); put(std::uint64_t(n));
            auto& values=expected.emplace_back(key,std::vector<std::string>{}).second;
            values.reserve(n);
            for (size_t i=0;i<n;++i) {
                put(pattern[i%pattern.size()]);
                values.push_back(decimal[i%decimal.size()]);
            }
        };
        write(0,std::array<std::uint8_t,3>{0,255,13},{"0","255","13"});
        write(1,std::array<std::int8_t,3>{-128,127,-1},{"-128","127","-1"});
        write(2,std::array<std::uint16_t,3>{0,65535,257},{"0","65535","257"});
        write(3,std::array<std::int16_t,3>{-32768,32767,-257},{"-32768","32767","-257"});
        write(4,std::array<std::uint32_t,3>{0,0xffffffffu,65537},{"0","4294967295","65537"});
        write(5,std::array<std::int32_t,3>{-2147483647-1,2147483647,-65537},
              {"-2147483648","2147483647","-65537"});
        write(5,std::array<std::int32_t,3>{17,-1,0},{"17","-1","0"},1024,".exact_block");
        write(5,std::array<std::int32_t,3>{-1,0,1},{"-1","0","1"},1,".one");
        write(6,std::array<float,3>{-1.25f,0.5f,-0.f},{"-1.25","0.5","-0"});
        write(7,std::array<std::uint8_t,3>{1,0,1},{"1","0","1"});
        write(10,std::array<std::uint64_t,3>{0,0xffffffffffffffffULL,4294967297ULL},
              {"0","18446744073709551615","4294967297"});
        write(11,std::array<std::int64_t,3>{-9223372036854775807LL-1,9223372036854775807LL,-4294967297LL},
              {"-9223372036854775808","9223372036854775807","-4294967297"});
        write(12,std::array<double,3>{0.125,-12345.75,1.0},{"0.125","-12345.75","1"});
        // GGUF ends its header at the next alignment boundary, with no tensors.
        out << std::string((32-std::uint64_t(out.tellp())%32)%32,'\0');
        check(out.good());
    }
    auto file=ae::inspect(path);
    for (const auto& [key,values]:expected) {
        check(ae::strings(file,key)==values);
        auto bad=file;
        --bad.arrays.at(key).bytes;
        rejects([&]{ ae::strings(bad,key); },"invalid GGUF array extent");
    }
    // Actual file truncation after inspection must fail before materializing.
    const auto& last=file.arrays.at("numeric.12");
    fs::resize_file(path,last.offset+last.bytes-1);
    rejects([&]{ ae::strings(file,"numeric.12"); },"truncated GGUF array");
    fs::remove(path);
}

static void iq4_rows(const fs::path& path) {
    // One row per head. The first straddles a page and the other fifteen
    // exercise both nibble lanes with distinct scales and row offsets.
    constexpr size_t offset=4064, rows=16384, bytes=rows*72;
    ae::Model model;
    auto& file=model.parts.emplace_back();
    file.path=path;
    file.tensors.push_back({"per_layer_token_embd.weight", {128,rows}, "IQ4_NL", offset,bytes});
    file.meta={{"general.architecture","qwen4exp"},{"qwen4exp.ple.eos_token_id","0"}};
    file.arrays={{"qwen4exp.ple.layer_multipliers",{0,3,3,0}},
                 {"qwen4exp.ple.head_offsets",{3,16,16,0}},
                 {"qwen4exp.ple.head_vocab_sizes",{19,16,16,0}}};
    ae::Expanded expected;
    {
        std::ofstream out(path,std::ios::binary);
        out << std::string(3,'\0');
        for (int i=0;i<16;++i) out.put(char(i));
        out << std::string(16,'\1');
        out.seekp(offset);
        for (int b=0;b<64;++b) {
            std::array<unsigned char,18> block{static_cast<unsigned char>(b),0x3c};
            for (int i=0;i<16;++i) block[i+2]=static_cast<unsigned char>((i+b)*17+0x50);
            out.write(reinterpret_cast<const char*>(block.data()),block.size());
            ae::flash::quant::iq4_nl(block.data(),expected.data()+32*b);
        }
    }
    fs::resize_file(path,offset+bytes);
    ae::qwen::PleIndex index(file);
    std::array<int,64> tokens{};
    for (size_t mapping:std::array<size_t,3>{0,bytes,512*1024}) {
        ae::PleTable table(model,16,mapping);
        std::vector<ae::Tile> tiles(tokens.size());
        table.gather(index,tokens,tiles);
        auto hits=table.stats.hits;
        check(hits==16*(tokens.size()-1) && table.stats.page_spans==17);
        ae::Tile cached;
        table.read(index.ple_rows(tokens),cached);
        check(table.stats.hits==hits+16);
        for (const auto& tile:tiles) check(tile==cached);
        ae::Expanded actual;
        ae::expand(cached,actual);
        check(actual==expected);
    }
    fs::remove(path);
}

static void fixtures() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = fs::temp_directory_path() / ("ae-header-" + std::to_string(stamp));
    auto write = [](const fs::path& file, std::string json) {
        std::ofstream f(file, std::ios::binary);
        std::uint64_t size = json.size();
        f.write(reinterpret_cast<const char*>(&size), sizeof size);
        f << json << "abcd";
    };
    write(path, R"({"a":{"dtype":"I8","shape":[1,4],"data_offsets":[0,4]}})");
    auto single = ae::inspect(path);
    const auto& t = single.at("a");
    check(t.dims == std::vector<std::uint64_t>{4, 1} && t.bytes == 4);
    check(t.offset + t.bytes == fs::file_size(path));
    ae::validate_shards(std::span(&single, 1));

    write(path, R"({"scalar":{"dtype":"F32","shape":[],"data_offsets":[0,4]},)"
                R"("empty":{"dtype":"I8","shape":[0],"data_offsets":[4,4]}})");
    const auto edge=ae::inspect(path);
    check(edge.at("scalar").dims.empty() && edge.at("scalar").bytes==4);
    check(edge.at("empty").dims==std::vector<std::uint64_t>{0} && edge.at("empty").bytes==0);
    write(path, R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})");
    rejects([&]{ ae::inspect(path); });
    write(path, R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
          R"("b":{"dtype":"I8","shape":[2],"data_offsets":[2,4]}})");
    rejects([&]{ ae::inspect(path); });
    fs::remove(path);

    fs::create_directory(path);
    rejects([&]{ ae::inspect(path); },"expected a regular model file");
    const auto index = path / "model.safetensors.index.json";
    const auto a = path / "a.safetensors", b = path / "b.safetensors";
    write(a, R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})");
    write(b, R"({"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})");
    write(path / "other.safetensors", "not a tensor file");
    std::ofstream(index) << R"({"weight_map":{"a":"a.safetensors","b":"b.safetensors"}})";
    const auto model = ae::read_model(std::array{path});
    check(model.scope == "safetensors_index" && model.bytes == 8 && model.parts.size() == 2);
    check(ae::read_model(std::array{index}).count == 2);
    check(ae::read_model(std::array{a}).scope == "selected_files");
    std::ofstream(index) << R"({"metadata":{"total_size":8},"weight_map":{"a":"a.safetensors","b":"b.safetensors"}})";
    check(ae::read_model(std::array{index}).bytes==8);
    std::ofstream(index) << R"({"metadata":{"total_size":8,"total_size":8},"weight_map":{"a":"a.safetensors","b":"b.safetensors"}})";
    rejects([&]{ ae::read_model(std::array{index}); },"duplicate Safetensors index metadata key");
    std::ofstream(index) << R"({"metadata":{},"metadata":{},"weight_map":{"a":"a.safetensors","b":"b.safetensors"}})";
    rejects([&]{ ae::read_model(std::array{index}); },"unexpected Safetensors index key");
    std::ostringstream output;
    auto* previous = std::cout.rdbuf(output.rdbuf());
    bool missing = false;
    try { ae::print_plan({}, {}, model, "missing", 16); }
    catch (const std::runtime_error&) { missing = true; }
    std::cout.rdbuf(previous);
    check(missing && output.str().empty());
    std::ofstream(index) << R"({"weight_map":{"a":"a.safetensors","b":"b.safetensors","c":"c.safetensors"}})";
    rejects([&]{ ae::read_model(std::array{a,b}); });
    std::ofstream(index) << R"({"weight_map":{"a":"../a.safetensors"}})";
    rejects([&]{ ae::validate_index(index, std::span(&single, 1)); });
    for (const auto& p : {index, a, b, path / "other.safetensors", path}) fs::remove(p);
    gguf_files(path);
    gguf_metadata(path);
    gguf_numeric_arrays(path);
    iq4_rows(path);

    std::array<ae::Container, 2> split;
    for (size_t i = 0; i < split.size(); ++i) {
        split[i].format = "gguf";
        split[i].meta = {{"split.count","2"}, {"split.no", std::to_string(1 - i)},
                         {"split.tensors.count","2"}};
        split[i].tensors.emplace_back().name = std::to_string(i);
    }
    ae::validate_shards(split);
    rejects([&]{ ae::validate_shards(std::span(split).first(1)); });
    split[0].meta["split.no"] = "0";
    rejects([&]{ ae::validate_shards(split); });
    split[0].meta.erase("split.no");
    rejects([&]{ ae::validate_shards(split); }, "missing GGUF split.count or split.no");
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
try {
    fixtures();
    if (argc != 1) {
        check(argc == 4 || argc == 5);
        const auto model = ae::read_model(std::array{fs::path(argv[2]),fs::path(argv[1])});
        const auto& gguf = model.parts;
        check(model.scope == "gguf_model" && gguf.front().meta.at("split.no") == "0");
        auto table = gguf[1].at("per_layer_token_embd.weight");
        check(table.offset==192 && ((table.type=="Q8_0" && table.bytes==21'760'487'424) ||
                                   (table.type=="IQ4_NL" && table.bytes==11'520'258'048)));
        check(ae::strings(gguf[0], "qwen4exp.ple.head_offsets").size() == 16);
        check(ae::strings(gguf[0], "tokenizer.ggml.tokens").size() == 248320);
        const auto ds = ae::inspect(argv[3]);
        check(ds.format == "safetensors" && !ds.tensors.empty());
        std::cout << "Qwen4 shards " << gguf[0].tensors.size() << "+" << gguf[1].tensors.size()
                  << " tensors, DS shard " << ds.tensors.size() << " tensors\n";
        if (argc == 5) {
            auto files = ae::inspect_index(argv[4]);
            std::cout << "Validated " << files.size() << " Safetensors shards against index\n";
        }
    }
    std::cout << "container tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
