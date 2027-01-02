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

// GPT-2's byte alphabet in byte order, built independently from its three
// printable ranges and the remaining byte values.
static void tokenizer_bytes() {
    std::array<unsigned,256> symbols{};
    for (unsigned i=0;i<symbols.size();++i) symbols[i]=i;
    unsigned cp=256;
    for (auto [first,last] : {std::pair{0u,32u}, {127u,160u}, {173u,173u}})
        for (unsigned i=first;i<=last;++i) symbols[i]=cp++;
    auto encode=[&](std::string_view raw){
        std::string text;
        for (unsigned char byte:raw) {
            auto c=symbols[byte];
            if (c<128) text+=char(c);
            else {
                text+=char(0xc0|(c>>6));
                text+=char(0x80|(c&63));
            }
        }
        return text;
    };
    // Fixed Qwen image IDs are required even for a synthetic text vocabulary.
    std::vector<std::string> pieces(248057), types(pieces.size(),"3");
    std::string all;
    for (unsigned i=0;i<256;++i) {
        all+=char(i);
        pieces[i]=encode(std::string_view(all).substr(i,1));
        types[i]="1";
    }
    const std::vector<std::string> extra{
        "ab", "abc", "ASCII_only_0123456789", all,
        std::string("prefix")+char(0)+"suffix",
        std::string("prefix")+std::string(256,char(255))+"suffix",
        "\xE4\xBD\xA0\xE5\xA5\xBD", "\xE4\xBD\xA0\xE5\xA5\xBD" "a", "", "\xC3\xA9"
    };
    for (std::size_t i=0;i<extra.size();++i) {
        pieces[256+i]=encode(extra[i]); types[256+i]="1";
    }
    const std::array specials{"<|endoftext|>","<|im_start|>","<|im_end|>",
                              "<think>","</think>","<tool_call>","</tool_call>"};
    for (unsigned i=0;i<specials.size();++i) pieces[248044+i]=specials[i];
    pieces[248053]="<|vision_start|>"; pieces[248054]="<|vision_end|>";
    pieces[248056]="<|image_pad|>";
    const std::vector<std::string> merges{"a b","ab c", encode("\xE4\xBD\xA0\xE5\xA5\xBD")+" a",
                                          encode("\xC3")+" "+encode("\xA9")};
    for (auto pre:{"qwen4","qwen35"}) {
        const ae::qwen::Tokenizer tok(pre,pieces,types,merges);
        for (unsigned i=0;i<256;++i)
            check(tok.text_bytes(i)==std::string_view(all).substr(i,1));
        for (std::size_t i=0;i<extra.size();++i) check(tok.text_bytes(256+i)==extra[i]);
        check(tok.decode(248044)==specials[0] && tok.text_bytes(248044).empty());
        check(tok.encode("abcz")==std::vector<int>{257,'z'});
        check(tok.encode("\xE4\xBD\xA0\xE5\xA5\xBD" "a")==std::vector<int>{263});
        check(tok.encode("\xC3\xA9" "z")==std::vector<int>{265,'z'});
    }
    // Invalid alphabet entries still fail, regardless of printable prefix.
    for (const auto& invalid:std::array<std::string,4>{"prefix ","prefix\xC3",
                                                       "prefix\xC2\xAD","prefix\xE4\xBD\xA0"}) {
        pieces[256]=invalid;
        rejects([&]{ae::qwen::Tokenizer tok("qwen4",pieces,types,{});},
                "invalid byte alphabet");
    }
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
    tokenizer_bytes();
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
