#pragma once
#include <algorithm>
#include <array>
#include <cstddef>

namespace ae::qwen {

// DFlash2 consumes the mixed attention inputs *after* the target layers.
// Both weight backends use the same interleaved row and mirrored ring.
struct TapLayout {
    static constexpr int width=2048,window=2048;
    static constexpr std::array<int,5> layers{19,23,27,31,35};
    static constexpr std::size_t stride=layers.size()*width;
    static constexpr int split=layers.back()+2; // first block free of taps

    static constexpr std::size_t device_bytes(int rows) {
        return (2*window+std::min(rows,window))*stride*sizeof(float);
    }
    static constexpr int slot(int block) {
        auto it=std::find(layers.begin(),layers.end(),block-1);
        return it==layers.end() ? -1 : int(it-layers.begin());
    }
};

} // namespace ae::qwen
