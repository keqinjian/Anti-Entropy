#pragma once
#include <cuda_runtime_api.h>
#include <cublas_v2.h>

namespace ae::stq::projection {
enum class Format { F32, I8, E4M3 };
struct Matrix {
    int rows, cols;
    Format format;
    const void* data;
    const void* scales{};
    const void* original{};
    const void* panel{};
};

constexpr int tile_elements=16<<20;
bool pair(const Matrix& a,const Matrix& b,const float* x,float* y,float* z,
          int n,int pitch,cudaStream_t stream);
void prepare_panel(const Matrix& w,void* dst);
void project_half(const Matrix& w,const void* x,float* y,int n,void* scratch,
                  cublasHandle_t handle,cudaStream_t stream);
void project(const Matrix& w, const float* x, float* y, int n, int pitch, void* scratch,
             cublasHandle_t handle, cudaStream_t stream);
} // namespace ae::stq::projection
