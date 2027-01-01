cmake_minimum_required(VERSION 3.24)
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/CudaArchitectures.cmake")

macro(check_architectures expected)
  if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "${expected}")
    message(FATAL_ERROR "Expected CUDA architectures ${expected}, got ${CMAKE_CUDA_ARCHITECTURES}")
  endif()
endmacro()

unset(CMAKE_CUDA_ARCHITECTURES)
unset(CMAKE_CUDA_ARCHITECTURES CACHE)
set(ENV{CUDAARCHS} "")
ae_select_cuda_architectures()
check_architectures("75;80;86;89")
set(CUDAToolkit_VERSION "12.8")
ae_finalize_cuda_architectures()
check_architectures("70;75;80;86;89")

unset(CMAKE_CUDA_ARCHITECTURES)
ae_select_cuda_architectures()
set(CUDAToolkit_VERSION "13.0")
ae_finalize_cuda_architectures()
check_architectures("75;80;86;89")

# Environment initializes only an absent list; explicit variables or an
# existing cache retain precedence even when the toolkit version differs.
unset(CMAKE_CUDA_ARCHITECTURES)
set(ENV{CUDAARCHS} "75-real;86")
ae_select_cuda_architectures()
set(CUDAToolkit_VERSION "12.8")
ae_finalize_cuda_architectures()
check_architectures("75-real;86")

set(ENV{CUDAARCHS} "89")
ae_select_cuda_architectures()
set(CUDAToolkit_VERSION "13.0")
ae_finalize_cuda_architectures()
check_architectures("75-real;86")

set(CMAKE_CUDA_ARCHITECTURES "80-real;89-virtual")
ae_select_cuda_architectures()
ae_finalize_cuda_architectures()
check_architectures("80-real;89-virtual")
