#pragma once

#include "execution/qwen.hpp"

namespace ae::qwen::detail {
// These controls belong to Qwen4 guarded Boost, not another model's recipe.
inline const char* default_boost_options_error(const Request& r) {
    if (r.fast_attention) return "--boost-attention requires Qwen4 guarded Boost";
    if (r.boost_prefix!=default_boost_prefix) return "--boost-prefix requires Qwen4 guarded Boost";
    return nullptr;
}
inline void require_default_boost_options(const Request& r) {
    if (const auto* error=default_boost_options_error(r)) throw std::invalid_argument(error);
}
}
