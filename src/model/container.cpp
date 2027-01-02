#include "container.hpp"
#include "codec/k_lowbit.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace ae {
namespace {

using namespace std;
using u64 = uint64_t;
using u32 = uint32_t;
using Path = filesystem::path;

static_assert(endian::native == endian::little);

string filename(const Path& path) {
    const auto name = path.filename().u8string();
    return {name.begin(), name.end()};
}

void require(bool ok, const char* reason) {
    if (!ok) throw runtime_error(reason);
}

u64 times(u64 a, u64 b) {
    require(!b || a <= numeric_limits<u64>::max() / b, "tensor size overflow");
    return a * b;
}

u64 sum(u64 a, u64 b) {
    require(b <= numeric_limits<u64>::max() - a, "model size overflow");
    return a + b;
}

u64 number(string_view x) {
    u64 value;
    auto [end, ec] = from_chars(x.data(), x.data() + x.size(), value);
    require(ec == errc{} && end == x.data() + x.size(), "invalid unsigned integer");
    return value;
}

// Limit metadata, not model weight bytes. The limits leave room for large
// vocabularies while bounding memory and time spent on untrusted headers.
constexpr u64 max_metadata_text = 100'000'000;
constexpr u64 max_gguf_header = 256ull << 20;
constexpr u64 max_array_materialization = 256ull << 20;
constexpr u64 max_descriptors = 1'000'000;

void count_descriptor(u64& count, const char* reason) {
    require(count < max_descriptors, reason);
    ++count;
}

const Path& regular_file(const Path& path) {
    require(filesystem::is_regular_file(path), "expected a regular model file");
    return path;
}

// Sequential scans avoid a system seek per token in a large GGUF vocabulary.
struct Reader {
    ifstream in;
    u64 pos, limit;
    bool bounded_header = false;

    explicit Reader(const Path& path, u64 offset = 0)
        : in(regular_file(path), ios::binary), pos(offset), limit(0) {
        require(bool(in), "cannot open model file");
        in.exceptions(ios::badbit | ios::failbit);
        // Measure the opened stream, not a second lookup of the pathname.
        in.seekg(0, ios::end);
        const auto end = static_cast<streamoff>(in.tellg());
        require(end >= 0, "cannot determine model file size");
        limit = static_cast<u64>(end);
        require(offset <= limit, "invalid model file offset");
        in.seekg(static_cast<streamoff>(offset), ios::beg);
    }

    void check_extent(u64 n, const char* reason) const {
        require(n <= limit - pos, bounded_header ?
                "GGUF metadata exceeds 256 MiB header limit" : reason);
    }

    void consume(u64 n) {
        check_extent(n, "truncated metadata");
        pos += n;
    }

    template<class T>
    T read() {
        T value;
        consume(sizeof(T));
        in.read(reinterpret_cast<char*>(&value), sizeof(T));
        return value;
    }

    string text(u64 n) {
        require(n <= max_metadata_text, "metadata string too large");
        consume(n);
        string out(n, '\0');
        in.read(out.data(), n);
        return out;
    }

    string str() { return text(read<u64>()); }

    void skip(u64 n) {
        consume(n);
        if (n > 4096) in.seekg(static_cast<streamoff>(pos), ios::beg);
        else {
            in.ignore(static_cast<streamsize>(n));
            require(static_cast<u64>(in.gcount()) == n, "truncated metadata");
        }
    }
};

template<class T>
string decimal(T x) {
    char buf[48];
    auto [end, ec] = to_chars(buf, buf + sizeof buf, x);
    require(ec == errc{}, "metadata number conversion failed");
    return {buf, end};
}

// Scalar metadata and block reads use the same value type and conversion.
template<class F>
decltype(auto) numeric_type(u32 kind, F f) {
    switch (kind) {
    case 0: case 7: return f.template operator()<uint8_t>();
    case 1: return f.template operator()<int8_t>();
    case 2: return f.template operator()<uint16_t>();
    case 3: return f.template operator()<int16_t>();
    case 4: return f.template operator()<u32>();
    case 5: return f.template operator()<int32_t>();
    case 6: return f.template operator()<float>();
    case 10: return f.template operator()<u64>();
    case 11: return f.template operator()<int64_t>();
    case 12: return f.template operator()<double>();
    default: throw runtime_error("unsupported GGUF metadata type");
    }
}

string scalar(Reader& r, u32 kind) {
    if (kind==8) return r.str();
    return numeric_type(kind, [&]<class T> { return decimal(r.read<T>()); });
}

template<class T>
void numeric_array(Reader& r, u64 count, vector<string>& values) {
    // Avoid a stream read and extent check per element of a large fixed
    // width array (e.g. the vocabulary token-type table). The output and
    // its materialization limit are unchanged; scratch is one 4 KiB block.
    array<T,4096/sizeof(T)> chunk;
    while (count) {
        const auto n=min<u64>(count,chunk.size());
        const auto bytes=n*sizeof(T);
        r.consume(bytes);
        r.in.read(reinterpret_cast<char*>(chunk.data()),bytes);
        for (size_t i=0;i<n;++i) values.push_back(decimal(chunk[i]));
        count-=n;
    }
}

u64 array_width(u32 type) {
    constexpr unsigned width[] = {1,1,2,2,4,4,4,1,8,0,8,8,8};
    require(type < size(width) && width[type], "unsupported GGUF array type");
    return width[type];
}

Container::Array array_info(Reader& r) {
    const auto type = r.read<u32>();
    const auto count = r.read<u64>(), start = r.pos;
    const auto lower_bound = times(count, array_width(type));
    r.check_extent(lower_bound, "truncated GGUF array");
    if (type == 8) {
        for (u64 i = 0; i < count; ++i) r.skip(r.read<u64>());
    } else {
        r.skip(lower_bound);
    }
    return {start, r.pos - start, count, type};
}

struct Layout {
    const char* name;
    unsigned block, bytes;
};

// Encoded block geometry only. A readable tensor need not have an executable kernel.
Layout layout(u32 id) {
    switch (id) {
    case 0:  return {"F32", 1, 4};
    case 1:  return {"F16", 1, 2};
    case 2:  return {"Q4_0", 32, 18};
    case 3:  return {"Q4_1", 32, 20};
    case 6:  return {"Q5_0", 32, 22};
    case 7:  return {"Q5_1", 32, 24};
    case 8:  return {"Q8_0", 32, 34};
    case 9:  return {"Q8_1", 32, 36};
    case 10: return {"Q2_K", kquant::block_width, kquant::block_bytes(kquant::LowBit::Q2_K)};
    case 11: return {"Q3_K", kquant::block_width, kquant::block_bytes(kquant::LowBit::Q3_K)};
    case 12: return {"Q4_K", 256, 144};
    case 13: return {"Q5_K", 256, 176};
    case 14: return {"Q6_K", 256, 210};
    case 15: return {"Q8_K", 256, 292};
    case 16: return {"IQ2_XXS", 256, 66};
    case 17: return {"IQ2_XS", 256, 74};
    case 18: return {"IQ3_XXS", 256, 98};
    case 19: return {"IQ1_S", 256, 50};
    case 20: return {"IQ4_NL", 32, 18};
    case 21: return {"IQ3_S", 256, 110};
    case 22: return {"IQ2_S", 256, 82};
    case 23: return {"IQ4_XS", 256, 136};
    case 24: return {"I8", 1, 1};
    case 25: return {"I16", 1, 2};
    case 26: return {"I32", 1, 4};
    case 27: return {"I64", 1, 8};
    case 28: return {"F64", 1, 8};
    case 29: return {"IQ1_M", 256, 56};
    case 30: return {"BF16", 1, 2};
    case 42: return {"Q2_0", 64, 18};
    case 143: return {"PTQ1_0", 128, 28};
    default: throw runtime_error("unsupported GGUF tensor type " + to_string(id));
    }
}

void gguf(Reader& r, Container& c) {
    c.format = "gguf";
    const auto version = r.read<u32>();
    require(version == 2 || version == 3, "unsupported GGUF version");
    const auto nt = r.read<u64>(), nm = r.read<u64>();
    const auto file_size = r.limit;
    // Bound how far a claimed header may drive a scan.
    // Each tensor descriptor needs at least 32 bytes and
    // every metadata entry at least 13 (including even an empty key).
    r.limit = min(r.limit, max_gguf_header);
    r.bounded_header = r.limit < file_size;
    const auto remaining = r.limit - r.pos;
    require(nt <= remaining / 32 && nm <= (remaining - nt * 32) / 13,
            r.bounded_header ? "GGUF header counts exceed 256 MiB header limit" :
                               "GGUF header counts exceed metadata extent");
    require(nt <= max_descriptors && nm <= max_descriptors - nt,
            "GGUF header exceeds descriptor count limit");
    for (u64 i = 0; i < nm; ++i) {
        auto key = r.str();
        require(!c.meta.contains(key) && !c.arrays.contains(key), "duplicate GGUF metadata");
        const auto kind = r.read<u32>();
        if (kind == 9) c.arrays.emplace(std::move(key), array_info(r));
        else c.meta.emplace(std::move(key), scalar(r, kind));
    }

    const auto align = c.meta.find("general.alignment");
    const u64 alignment = align == c.meta.end() ? 32 : number(align->second);
    require(has_single_bit(alignment), "invalid GGUF alignment");
    for (u64 i = 0; i < nt; ++i) {
        auto& t = c.tensors.emplace_back();
        t.name = r.str();
        const auto rank = r.read<u32>();
        require(rank >= 1 && rank <= 4, "invalid GGUF rank");
        t.dims.resize(rank);
        for (auto& d : t.dims) {
            d = r.read<u64>();
            require(d != 0, "empty GGUF tensor dimension");
        }
        const auto [name, block, bytes] = layout(r.read<u32>());
        t.type = name;
        require(t.dims[0] % block == 0, "incomplete GGUF row block");
        t.bytes = times(t.dims[0] / block, bytes);
        for (unsigned j = 1; j < rank; ++j) t.bytes = times(t.bytes, t.dims[j]);
        t.offset = r.read<u64>();
        require(t.offset % alignment == 0, "misaligned GGUF tensor");
    }
    r.limit = file_size;
    r.bounded_header = false;
    const auto padding = (alignment - r.pos % alignment) % alignment;
    require(padding <= r.limit - r.pos, "truncated GGUF header");
    const auto base = r.pos + padding;
    for (auto& t : c.tensors) {
        require(t.offset <= r.limit - base, "GGUF offset out of range");
        t.offset += base;
    }
}

// Safetensors headers and shard manifests have a small, fixed JSON grammar.
// Decode fields directly; avoid a second object tree for large expert models.
struct Json {
    string_view rest;

    void space() {
        const auto n = rest.find_first_not_of(" \t\r\n");
        rest.remove_prefix(min(n, rest.size()));
    }

    bool take(char c) {
        space();
        if (!rest.starts_with(c)) return false;
        rest.remove_prefix(1);
        return true;
    }

    void expect(char c) { require(take(c), "invalid Safetensors JSON"); }

    u32 hex() {
        require(rest.size() >= 4, "truncated unicode escape");
        u32 v;
        auto [end, ec] = from_chars(rest.data(), rest.data() + 4, v, 16);
        require(ec == errc{} && end == rest.data() + 4, "invalid unicode escape");
        rest.remove_prefix(4);
        return v;
    }

    string str() {
        expect('"');
        string out;
        for (;;) {
            const auto i = rest.find_first_of("\"\\");
            require(i != string_view::npos, "unterminated JSON string");
            auto part = rest.substr(0, i);
            require(none_of(part.begin(), part.end(), [](unsigned char c){ return c < 32; }),
                    "invalid JSON control character");
            out += part;
            const char delimiter = rest[i];
            rest.remove_prefix(i + 1);
            if (delimiter == '"') return out;
            require(!rest.empty(), "truncated JSON escape");
            const auto c = rest.front();
            rest.remove_prefix(1);
            if (c == 'u') {
                auto v = hex();
                if (v >= 0xd800 && v < 0xdc00) {
                    require(rest.starts_with("\\u"), "missing low surrogate");
                    rest.remove_prefix(2);
                    auto low = hex();
                    require(low >= 0xdc00 && low < 0xe000, "invalid low surrogate");
                    v = 0x10000 + ((v - 0xd800) << 10) + (low - 0xdc00);
                }
                require(v < 0xd800 || v >= 0xe000, "unpaired surrogate");
                const int n = v < 128 ? 0 : v < 2048 ? 1 : v < 65536 ? 2 : 3;
                out += char((n ? 0xff << (7 - n) : 0) | (v >> (6 * n)));
                for (int shift = n * 6; shift; shift -= 6)
                    out += char(0x80 | ((v >> (shift - 6)) & 63));
            } else {
                constexpr string_view escapes = "\"\\/bfnrt";
                const auto j = escapes.find(c);
                require(j != string_view::npos, "invalid JSON escape");
                out += "\"\\/\b\f\n\r\t"[j];
            }
        }
    }

    u64 integer() {
        space();
        auto n = min(rest.size(), rest.find_first_not_of("0123456789"));
        require(n && (n == 1 || rest.front() != '0'), "invalid JSON integer");
        auto value = number(rest.substr(0, n));
        rest.remove_prefix(n);
        return value;
    }

    vector<u64> shape() {
        vector<u64> values;
        expect('[');
        if (!take(']')) {
            do values.push_back(integer()); while (take(','));
            expect(']');
        }
        return values;
    }

    void object(auto field) {
        expect('{');
        if (!take('}')) {
            do {
                auto key = str();
                expect(':');
                field(key);
            } while (take(','));
            expect('}');
        }
    }

    void finish() {
        space();
        require(rest.empty(), "trailing data in Safetensors header");
    }
};

u64 element_size(string_view type) {
    if (type == "I8" || type == "U8" || type == "BOOL" || type == "F8_E4M3" ||
        type == "F8_E5M2" || type == "F8_E8M0") return 1;
    if (type == "I16" || type == "U16" || type == "BF16" || type == "F16") return 2;
    if (type == "I32" || type == "U32" || type == "F32") return 4;
    if (type == "I64" || type == "U64" || type == "F64") return 8;
    throw runtime_error("unsupported Safetensors dtype " + string(type));
}

void safetensors(Reader& r, Container& c) {
    c.format = "safetensors";
    const auto header = r.text(r.read<u64>());
    Json j{header};
    bool metadata = false;
    u64 descriptors = 0;
    auto count = [&]{ count_descriptor(descriptors, "Safetensors header exceeds descriptor count limit"); };
    j.object([&](const string& name) {
        if (name == "__metadata__") {
            require(!metadata, "duplicate Safetensors metadata");
            metadata = true;
            j.object([&](const string& k) {
                count();
                require(c.meta.emplace(k, j.str()).second, "duplicate metadata key");
            });
            return;
        }
        count();
        auto& t = c.tensors.emplace_back();
        t.name = name;
        bool shape = false, dtype = false, range = false;
        j.object([&](const string& key) {
            if (key == "shape" && !shape) {
                shape = true;
                t.dims = j.shape();
                reverse(t.dims.begin(), t.dims.end());
            } else if (key == "dtype" && !dtype) {
                dtype = true;
                t.type = j.str();
            } else if (key == "data_offsets" && !range) {
                range = true;
                j.expect('[');
                auto a = j.integer();
                j.expect(',');
                auto b = j.integer();
                j.expect(']');
                require(a <= b && b <= r.limit - r.pos, "Safetensors range outside file");
                t.offset = r.pos + a;
                t.bytes = b - a;
            } else throw runtime_error("unexpected Safetensors field " + key);
        });
        require(shape && dtype && range, "incomplete Safetensors descriptor");
        auto n = element_size(t.type);
        for (auto d : t.dims) n = times(n, d);
        require(t.bytes == n, "Safetensors shape disagrees with byte count");
    });
    j.finish();
}

void check_ranges(Container& c, u64 header, u64 size) {
    const bool packed = c.format == "safetensors";
    sort(c.tensors.begin(), c.tensors.end(), [](const Tensor& a, const Tensor& b){
        return a.offset != b.offset ? a.offset < b.offset : a.bytes < b.bytes;
    });
    unordered_set<string_view> names;
    u64 end = header;
    for (const auto& t : c.tensors) {
        require(names.insert(t.name).second, "duplicate tensor");
        require(end <= t.offset, "overlapping tensor range");
        require(t.offset <= size && t.bytes <= size - t.offset, "truncated tensor data");
        if (packed) require(end == t.offset, "gap in Safetensors data");
        end = t.offset + t.bytes;
    }
    if (packed) require(end == size, "unclaimed Safetensors data");
}
} // namespace

const Tensor& Container::at(std::string_view name) const {
    for (const auto& t : tensors)
        if (t.name == name) return t;
    throw std::out_of_range("tensor not found: " + std::string(name));
}

Container inspect(const std::filesystem::path& path) try {
    Container file;
    file.path = path;
    Reader r(path);
    if (r.read<u32>() == 0x46554747) {
        gguf(r, file);
    } else {
        r.in.seekg(0);
        r.pos = 0;
        safetensors(r, file);
    }
    check_ranges(file, r.pos, r.limit);
    return file;
} catch (const std::filesystem::filesystem_error& e) {
    throw std::runtime_error(filename(path) + ": cannot read model file (" + e.code().message() + ")");
} catch (const std::runtime_error& e) {
    throw std::runtime_error(filename(path) + ": " + e.what());
}

std::vector<std::string> strings(const Container& file, std::string_view key) {
    auto a = file.arrays.at(std::string(key));
    Reader r(file.path, a.offset);
    require(a.bytes <= r.limit - r.pos, "truncated GGUF array");
    r.limit = r.pos + a.bytes;
    const auto minimum = times(a.count, array_width(a.type));
    require(minimum <= a.bytes && (a.type == 8 || minimum == a.bytes), "invalid GGUF array extent");
    // Numeric values can expand into decimal strings. Bound logical vector
    // entries and decoded text, even for a valid file range (not process RSS).
    const auto entry = sizeof(std::string) + (a.type == 8 ? 0 : 48);
    require(a.count <= max_array_materialization / entry &&
            (a.type != 8 || a.bytes <= max_array_materialization - a.count * entry),
            "GGUF array exceeds 256 MiB materialization limit");
    std::vector<std::string> values;
    values.reserve(static_cast<size_t>(a.count));
    if (a.type==8) {
        for (u64 i=0;i<a.count;++i) values.push_back(r.str());
    } else numeric_type(a.type,[&]<class T> { numeric_array<T>(r,a.count,values); });
    require(r.pos == r.limit, "GGUF array extent changed");
    return values;
}

void validate_shards(std::span<const Container> files) {
    require(!files.empty(), "no model shards");
    std::unordered_set<std::string_view> names;
    std::unordered_set<u64> ids;
    for (const auto& f : files) {
        require(f.format == files.front().format, "mixed model formats");
        if (f.format == "gguf" && (files.size() > 1 || f.meta.contains("split.count") ||
            f.meta.contains("split.no") || f.meta.contains("split.tensors.count"))) {
            const auto count = f.meta.find("split.count"), slot = f.meta.find("split.no");
            if (count == f.meta.end() || slot == f.meta.end())
                throw std::runtime_error(filename(f.path) + ": missing GGUF split.count or split.no; "
                                         "select a single model or one complete set of shards");
            const auto n = number(count->second), id = number(slot->second);
            if (n != files.size())
                throw std::runtime_error(filename(f.path) + ": expected " + std::to_string(n) +
                    " GGUF shards, found " + std::to_string(files.size()) +
                    "; select all shards of one model or a single numbered shard");
            require(id < n && ids.insert(id).second, "invalid or duplicate GGUF shard");
        }
        for (const auto& t : f.tensors)
            require(names.insert(t.name).second, "duplicate tensor across shards");
    }
    for (const auto& f : files)
        if (f.format == "gguf" && f.meta.contains("split.tensors.count"))
            require(number(f.meta.at("split.tensors.count")) == names.size(), "wrong GGUF tensor count");
}

namespace {
struct WeightMap {
    unordered_map<string, string> entries;
    optional<u64> total;

    void validate(span<const Container> files) const {
        validate_shards(files);
        u64 bytes = 0, tensors = 0;
        for (const auto& file : files) {
            require(file.format == "safetensors", "expected Safetensors for weight map");
            auto utf8 = file.path.filename().u8string();
            const string shard(utf8.begin(), utf8.end());
            for (const auto& t : file.tensors) {
                auto it = entries.find(t.name);
                require(it != entries.end() && it->second == shard, "Safetensors index mismatch");
                bytes = sum(bytes, t.bytes);
                ++tensors;
            }
        }
        require(tensors == entries.size(), "missing Safetensors index entries");
        require(!total || *total == bytes, "invalid Safetensors index total");
    }
};

WeightMap read_index(const Path& index) {
    Reader r(index);
    auto data = r.text(r.limit);
    Json j{data};
    WeightMap map;
    bool metadata = false;
    u64 descriptors = 0;
    auto count = [&]{ count_descriptor(descriptors, "Safetensors index exceeds descriptor count limit"); };
    j.object([&](const string& key) {
        if (key == "metadata" && !metadata) {
            metadata = true;
            unordered_set<string> keys;
            j.object([&](const string& k){
                count();
                require(keys.insert(k).second, "duplicate Safetensors index metadata key");
                const auto value = j.integer();
                if (k == "total_size") map.total = value;
            });
        } else if (key == "weight_map" && map.entries.empty()) {
            j.object([&](const string& name){
                count();
                auto shard = j.str();
                require(shard.ends_with(".safetensors") && shard.find_first_of("/\\:") == string::npos &&
                        shard.find('\0') == string::npos, "expected a sibling Safetensors filename");
                require(map.entries.emplace(name, std::move(shard)).second, "duplicate weight map entry");
            });
            require(!map.entries.empty(), "empty Safetensors weight map");
        } else throw runtime_error("unexpected Safetensors index key " + key);
    });
    j.finish();
    require(!map.entries.empty(), "missing Safetensors weight map");
    return map;
}
} // namespace

std::vector<Container> inspect_index(const std::filesystem::path& index) {
    const auto map = read_index(index);
    const auto dir = std::filesystem::canonical(std::filesystem::absolute(index).parent_path());
    std::set<std::string> shards;
    for (const auto& item : map.entries) shards.insert(item.second);
    std::vector<Container> parts;
    for (const auto& file : shards) {
        const auto path = dir / std::u8string(file.begin(),file.end());
        require(std::filesystem::canonical(path).parent_path() == dir, "shard outside index directory");
        parts.push_back(inspect(path));
    }
    map.validate(parts);
    return parts;
}

void validate_index(const std::filesystem::path& index, std::span<const Container> files) {
    read_index(index).validate(files);
}

} // namespace ae
