#pragma once
#include "qwen_text.hpp"
#include <functional>

namespace ae::qwen {

// One CPU reader per request, one ordered output per image. Empty on cancellation.
using Projections = std::vector<std::shared_ptr<const Image>>;
Projections encode_images(const std::filesystem::path& reader, const std::filesystem::path& mmproj,
                          std::span<const std::string_view> urls, unsigned max_tokens,
                          const std::function<bool()>& cancelled);

} // namespace ae::qwen
