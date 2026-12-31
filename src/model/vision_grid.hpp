#pragma once

namespace ae::qwen {

inline constexpr int max_images = 4;

// KV uses physical cells. IMRoPE compresses each lattice to max(nx,ny)
// positions, including its shift in the coordinates of all later images.
struct RotaryGrid {
    struct Region { int first, nx, ny; };
    Region images[max_images]{};
    int count = 0;

#ifdef __CUDACC__
    __host__ __device__
#endif
    int position(int physical, int channel) const {
        int shift = 0;
        for (int i = 0; i < count; ++i) {
            const auto [first, nx, ny] = images[i];
            int cell = physical - first;
            if (cell < 0) break;
            // Interleaved temporal, height and width sections [11,11,10,0].
            if (cell < nx * ny)
                return first + shift + (channel % 3 == 1 ? cell / nx : channel % 3 == 2 ? cell % nx : 0);
            shift += (nx > ny ? nx : ny) - nx * ny;
        }
        return physical + shift;
    }
};

} // namespace ae::qwen
