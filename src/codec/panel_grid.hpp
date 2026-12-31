#pragma once
#include <algorithm>
#include <cstddef>

namespace ae::codec {
// A contraction has one physical output partition for both the expanded
// cache and the on-demand decoder. The final tile keeps its original pitch.
struct PanelGrid {
    int rows, height;

    static constexpr PanelGrid fit(int cols,int rows,std::size_t elements,int limit) {
        const auto capacity=std::min<int>(int(elements/cols),limit);
        return {rows,rows<=capacity ? rows : capacity/128*128};
    }

    constexpr int count(int first) const { return std::min(height,rows-first); }
    constexpr explicit operator bool() const { return height!=0; }
};

// Custom quantizers may produce a row-major view directly in a borrowed
// slab. A retained view bypasses the emitter but never changes the GEMM.
template<class Emit,class Consume>
bool project(PanelGrid grid,int cols,const float* retained,float* scratch,Emit emit,Consume consume) {
    if (!grid) return false;
    for (int first=0;first<grid.rows;first+=grid.height) {
        const int count=grid.count(first);
        const auto* panel=retained ? retained+std::size_t(first)*cols : scratch;
        if (!retained && !emit(first,count,scratch)) return false;
        if (!consume(first,count,panel)) return false;
    }
    return true;
}
} // namespace ae::codec
