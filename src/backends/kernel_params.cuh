#pragma once

// CUDA 12.8 rejects the grid-wide parameter annotation on Pascal.
// Keep the kernel ABI and ordinary const-by-value arguments there.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define AE_GRID_CONSTANT
#else
#define AE_GRID_CONSTANT __grid_constant__
#endif
