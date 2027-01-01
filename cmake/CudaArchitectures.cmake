# The compiler must first be enabled with a target supported by both CUDA 12
# and 13. Once the toolkit version is known, add Volta when available.
# A caller's explicit architecture list (including an existing cache) wins.
macro(ae_select_cuda_architectures)
  set(ae_default_architectures FALSE)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(NOT "$ENV{CUDAARCHS}" STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}" CACHE STRING "CUDA architectures")
    else()
      set(ae_default_architectures TRUE)
      set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
    endif()
  endif()
endmacro()

macro(ae_finalize_cuda_architectures)
  if(CUDAToolkit_VERSION AND CUDAToolkit_VERSION VERSION_LESS "12.0")
    message(FATAL_ERROR
      "Anti-Entropy requires CUDA Toolkit 12.0 or newer (found ${CUDAToolkit_VERSION}). "
      "Use CUDA 12.8 or 12.9 for Volta (SM70) compatibility.")
  endif()
  if(ae_default_architectures AND CUDAToolkit_VERSION VERSION_LESS "13.0")
    set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89)
  endif()
endmacro()
