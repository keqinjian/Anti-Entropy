#pragma once
#include "routing.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ae {
struct Model;

namespace flash {
inline constexpr unsigned width=2560, hidden=640, layers=48;
inline constexpr unsigned max_rows=16;

struct Result {
    std::vector<Pick> picks; // [row, rank]
    std::vector<float> output; // [row, width] routed + gated shared expert, before HC
    unsigned unique_experts=0;
    std::uint64_t routed_bytes=0, shared_bytes=0, router_bytes=0;
    double read_ms=0, router_ms=0, routed_ms=0, shared_ms=0;
};

// x contains the actual inputs to the FFN (after the hyper-connection).
Result ffn(const Model&, unsigned layer, std::span<const float> x);
std::string bench(const Model&, unsigned layer, unsigned rows);
} // namespace flash
} // namespace ae
