#pragma once
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ae::ds {

// The bytes of a single token can end in the middle of a UTF-8 character.
std::string decode_bytes(std::string_view piece);

class Text {
    struct Impl;
    std::shared_ptr<const Impl> impl;
public:
    explicit Text(const std::filesystem::path& model_dir);
    const std::vector<std::string>& vocab() const;
    std::vector<int> encode(std::string_view literal) const;
    std::string decode(int token) const;
};

} // namespace ae::ds
