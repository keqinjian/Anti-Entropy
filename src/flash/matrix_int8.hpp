#pragma once

#include "matrix.hpp"
#include <array>
#include <optional>

namespace ae::flash::detail {

// One symmetric scale per 32 consecutive activations. Packed inputs are
// request-local and read-only after construction; projections may share them.
struct alignas(32) Int8Block {
    std::array<std::int8_t,32> values{};
    float scale=0;
};
static_assert(sizeof(Int8Block)==64);

struct PackedInput {
    unsigned cols, rows;
    std::vector<Int8Block> blocks;
};

bool int8_supported();
bool int8_codec(const Codec&);
std::optional<PackedInput> pack_int8(const float*,unsigned cols,unsigned rows);
// Writes only [lo,hi) in each row, at the same stride as Projection::rows.
void rows_int8(const Projection&,unsigned lo,unsigned hi,const PackedInput&,float*);
}
