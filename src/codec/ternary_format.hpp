#pragma once

namespace ae::ternary {

enum class Packing { PTQ1_0, Q2_0 };
inline constexpr int width = 128;
constexpr int bytes(Packing p) { return p == Packing::PTQ1_0 ? 28 : 36; }

} // namespace ae::ternary
