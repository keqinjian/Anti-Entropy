#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ae {

struct Tensor {
    std::string name;
    std::vector<std::uint64_t> dims; // Fastest varying dimension first, including Safetensors.
    std::string type;
    std::uint64_t offset = 0, bytes = 0; // Absolute file range [offset, offset + bytes).
};

struct Container {
    std::filesystem::path path;
    std::string format; // "gguf" or "safetensors"
    std::vector<Tensor> tensors;
    std::unordered_map<std::string, std::string> meta; // Scalar metadata, including split.*.
    const Tensor& at(std::string_view name) const;

    struct Array {
        std::uint64_t offset, bytes, count;
        std::uint32_t type;
    };
    std::unordered_map<std::string, Array> arrays; // GGUF metadata. Read on demand.
};

Container inspect(const std::filesystem::path& path);
std::vector<std::string> strings(const Container& file, std::string_view key);
void validate_shards(std::span<const Container> files);
// Open only the sibling files named by the Safetensors weight map.
std::vector<Container> inspect_index(const std::filesystem::path& index);
void validate_index(const std::filesystem::path& index, std::span<const Container> files);

} // namespace ae
