# Pre-check only an explicitly specified compiler (CMAKE_CUDA_COMPILER or
# ENV{CUDACXX}) before enable_language(CUDA), avoiding any approximate
# discovery that could disagree with CMake itself. Automatic discovery is
# enforced after find_package(CUDAToolkit) in ae_finalize_cuda_architectures().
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
      if(CMAKE_MATCH_1 VERSION_GREATER_EQUAL "13.0" AND CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)(60|61)(-real|-virtual)?(;|$)")
        message(FATAL_ERROR "Pascal (SM60/61) requires CUDA Toolkit 12.x; CUDA 13 removed these offline targets. Use CUDA 12.8 or 12.9.")
      endif()
    endif()
  endif()
  unset(_ae_cuda_probe)
  unset(_ae_nvcc_out)
  unset(_ae_nvcc_rc)
endmacro()

# The compiler must first be enabled with a target supported by both CUDA 12
# and 13. Once the compiler is known, add Volta, Hopper and Blackwell targets
# only on toolchains that provide those offline targets.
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
  if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)(60|61)(-real|-virtual)?(;|$)" AND
     (CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0" OR
      (CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")))
    message(FATAL_ERROR "Pascal (SM60/61) requires a matching CUDA 12.x compiler and toolkit; CUDA 13 removed these offline targets. Use CUDA 12.8 or 12.9.")
  endif()
  if(ae_default_architectures)
    # Use the compiler that will actually emit the device code; the toolkit
    # found for linkage need not be from exactly the same minor release.
    set(_ae_cuda_arch_version "${CUDAToolkit_VERSION}")
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION)
      set(_ae_cuda_arch_version "${CMAKE_CUDA_COMPILER_VERSION}")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
    if(_ae_cuda_arch_version VERSION_LESS "13.0" AND CUDAToolkit_VERSION VERSION_LESS "13.0")
      list(PREPEND CMAKE_CUDA_ARCHITECTURES 70)
    endif()
    # Other CUDA compilers may not implement nvcc's target timeline.
    # Preserve their earlier defaults unless the caller sets explicit targets.
    if(CMAKE_CUDA_COMPILER_ID AND NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
      set(_ae_cuda_arch_version "0")
    else()
      # Generic SM90 is available throughout the supported CUDA 12+ floor.
      list(APPEND CMAKE_CUDA_ARCHITECTURES 90)
    endif()
    # CUDA 12.8 introduced B200 (SM100) and RTX 50/PRO (SM120).
    # CUDA 12.9 added B300 (SM103) and GB10 (SM121).
    # Keep generic (not architecture-specific *a/*f) code and PTX.
    # Do not implicitly advertise newer targets with older runtime libraries.
    if(_ae_cuda_arch_version VERSION_GREATER_EQUAL "12.8" AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
      list(APPEND CMAKE_CUDA_ARCHITECTURES 100 120)
    endif()
    if(_ae_cuda_arch_version VERSION_GREATER_EQUAL "12.9" AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.9")
      list(APPEND CMAKE_CUDA_ARCHITECTURES 103 121)
      list(SORT CMAKE_CUDA_ARCHITECTURES COMPARE NATURAL)
    endif()
    unset(_ae_cuda_arch_version)
  endif()
endmacro()
