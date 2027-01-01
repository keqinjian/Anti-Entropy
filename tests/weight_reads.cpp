#include "core/binary_file.hpp"
#include "deepseek/vector_cache.hpp"

#include <array>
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
    std::cout << "weight read tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
