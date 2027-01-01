# Check the compiler version before enable_language(CUDA) so legacy toolkits
# fail clearly instead of dying inside compiler initialization.
# Minimum supported floor is CUDA 12.0 (12.0-12.7 not individually tested);
# verified with CUDA 12.8 (SM70-SM89) and Linux T4 CUDA 13.0 (see docs/turing.md).
macro(ae_check_cuda_compiler)
  # Always unset first: CMake's find_program is a no-op if the variable is
  # already defined (including empty string or a bare command name).
  unset(_ae_cuda_probe)
  if(CMAKE_CUDA_COMPILER)
    if(EXISTS "${CMAKE_CUDA_COMPILER}" AND NOT IS_DIRECTORY "${CMAKE_CUDA_COMPILER}")
      set(_ae_cuda_probe "${CMAKE_CUDA_COMPILER}")
    else()
      find_program(_ae_cuda_probe NAMES "${CMAKE_CUDA_COMPILER}" NO_CACHE)
    endif()
  elseif(NOT "$ENV{CUDACXX}" STREQUAL "")
    if(EXISTS "$ENV{CUDACXX}" AND NOT IS_DIRECTORY "$ENV{CUDACXX}")
      set(_ae_cuda_probe "$ENV{CUDACXX}")
    else()
      find_program(_ae_cuda_probe NAMES "$ENV{CUDACXX}" NO_CACHE)
    endif()
  else()
    set(_ae_cuda_hints "")
    foreach(_ae_var IN ITEMS CUDA_PATH CUDA_PATH_V12_9 CUDA_PATH_V12_8)
      if(NOT "$ENV{${_ae_var}}" STREQUAL "")
        list(APPEND _ae_cuda_hints "$ENV{${_ae_var}}/bin")
      endif()
    endforeach()
    if(_ae_cuda_hints)
      find_program(_ae_cuda_probe NAMES nvcc HINTS ${_ae_cuda_hints} NO_CACHE)
    else()
      find_program(_ae_cuda_probe NAMES nvcc NO_CACHE)
    endif()
    unset(_ae_cuda_hints)
  endif()
  if(_ae_cuda_probe AND EXISTS "${_ae_cuda_probe}" AND NOT IS_DIRECTORY "${_ae_cuda_probe}")
    execute_process(COMMAND "${_ae_cuda_probe}" --version
      OUTPUT_VARIABLE _ae_nvcc_out ERROR_QUIET RESULT_VARIABLE _ae_nvcc_rc)
    if(_ae_nvcc_rc EQUAL 0 AND _ae_nvcc_out MATCHES "release ([0-9]+\\.[0-9]+)")
      if(CMAKE_MATCH_1 VERSION_LESS "12.0")
        message(FATAL_ERROR
          "Anti-Entropy requires CUDA Toolkit 12.0 or newer (found ${CMAKE_MATCH_1}; "
          "12.0-12.7 untested, verified with CUDA 12.8). "
          "Use CUDA 12.8 or 12.9 for Volta (SM70) compatibility.")
      endif()
    endif()
  endif()
  unset(_ae_cuda_probe)
  unset(_ae_nvcc_out)
  unset(_ae_nvcc_rc)
endmacro()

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
      "Anti-Entropy requires CUDA Toolkit 12.0 or newer (found ${CUDAToolkit_VERSION}; "
      "12.0-12.7 untested, verified with CUDA 12.8). "
      "Use CUDA 12.8 or 12.9 for Volta (SM70) compatibility.")
  endif()
  if(ae_default_architectures AND CUDAToolkit_VERSION VERSION_LESS "13.0")
    set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89)
  endif()
endmacro()
