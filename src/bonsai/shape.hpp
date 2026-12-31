#pragma once
#include <cstdint>

namespace ae::bonsai {

inline constexpr int interval = 4, head_dim = 256, delta_dim = 128, groups = 16;
inline constexpr int vocab = 248320, max_context = 262144;
inline constexpr unsigned max_lookup = 31;
inline constexpr bool recurrent(int layer) { return (layer + 1) % interval != 0; }

// Both families use the same width for GDN values and attention queries.
// Only on 2B is this also the width of the residual stream.
struct Shape {
    int layers, hidden, intermediate, heads, kv_heads, delta_heads, rotation;
    constexpr int full() const { return layers / interval; }
    constexpr int delta() const { return layers - full(); }
    constexpr int width() const { return heads * head_dim; }
    constexpr int kv_width() const { return kv_heads * head_dim; }
    constexpr int channels() const { return 2 * groups * delta_dim + width(); }
    constexpr int conv_history() const { return 3 * channels(); }
    constexpr int state_stride() const { return conv_history() + width() * delta_dim; }
    constexpr int state_floats() const { return delta() * state_stride(); }
    constexpr bool tied() const { return hidden == width(); }
    constexpr int signs() const { return hidden + intermediate + (tied() ? 0 : width()); }
};

inline constexpr Shape compact{24, 2048, 6144, 8, 2, 16, 512};
inline constexpr Shape large{64, 5120, 17408, 24, 4, 48, 1024};
static_assert(compact.width() == compact.delta_heads * delta_dim);
static_assert(large.width() == large.delta_heads * delta_dim);

} // namespace ae::bonsai
