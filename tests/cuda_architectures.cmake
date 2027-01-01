cmake_minimum_required(VERSION 3.24)
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/CudaArchitectures.cmake")

macro(check_architectures expected)
  if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "${expected}")
    message(FATAL_ERROR "Expected CUDA architectures ${expected}, got ${CMAKE_CUDA_ARCHITECTURES}")
  endif()
endmacro()

# The initial targets must work for every supported toolkit; the final
# list uses the selected compiler version. Older toolkits still work.
function(check_default version expected)
  unset(CMAKE_CUDA_ARCHITECTURES)
  unset(CMAKE_CUDA_ARCHITECTURES CACHE)
  set(ENV{CUDAARCHS} "")
  ae_select_cuda_architectures()
  check_architectures("75;80;86;89")
  set(CUDAToolkit_VERSION "${version}")
  ae_finalize_cuda_architectures()
  check_architectures("${expected}")
endfunction()
check_default("12.0" "70;75;80;86;89;90")
check_default("12.7" "70;75;80;86;89;90")
check_default("12.8" "70;75;80;86;89;90;100;120")
check_default("12.9" "70;75;80;86;89;90;100;103;120;121")
check_default("13.0" "75;80;86;89;90;100;103;120;121")
check_default("13.3" "75;80;86;89;90;100;103;120;121")

# Mixed toolkits must not make the default compiler target unsupported SMs.
unset(CMAKE_CUDA_ARCHITECTURES)
ae_select_cuda_architectures()
set(CMAKE_CUDA_COMPILER_ID "NVIDIA")
set(CMAKE_CUDA_COMPILER_VERSION "12.7")
set(CUDAToolkit_VERSION "12.9")
ae_finalize_cuda_architectures()
check_architectures("70;75;80;86;89;90")
set(CUDAToolkit_VERSION "13.0")
ae_finalize_cuda_architectures()
check_architectures("75;80;86;89;90")
set(CMAKE_CUDA_COMPILER_VERSION "12.9")
set(CUDAToolkit_VERSION "12.7")
ae_finalize_cuda_architectures()
check_architectures("70;75;80;86;89;90")
set(CUDAToolkit_VERSION "12.8")
ae_finalize_cuda_architectures()
check_architectures("70;75;80;86;89;90;100;120")
set(CMAKE_CUDA_COMPILER_ID "Clang")
set(CMAKE_CUDA_COMPILER_VERSION "19.1")
set(CUDAToolkit_VERSION "12.9")
ae_finalize_cuda_architectures()
check_architectures("70;75;80;86;89")
unset(CMAKE_CUDA_COMPILER_ID)
unset(CMAKE_CUDA_COMPILER_VERSION)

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

# Hopper explicit native-only and PTX-only selectors remain distinct.
foreach(target IN ITEMS "90-real" "90-virtual")
  set(CMAKE_CUDA_ARCHITECTURES "${target}")
  ae_select_cuda_architectures()
  ae_finalize_cuda_architectures()
  check_architectures("${target}")
endforeach()

set(CMAKE_CUDA_ARCHITECTURES "120-real;121-virtual")
ae_select_cuda_architectures()
ae_finalize_cuda_architectures()
check_architectures("120-real;121-virtual")
set(CMAKE_CUDA_ARCHITECTURES "native")
ae_select_cuda_architectures()
ae_finalize_cuda_architectures()
check_architectures("native")

set(CMAKE_CUDA_ARCHITECTURES "60-real;61-real;89-real")
set(CUDAToolkit_VERSION "12.9")
ae_select_cuda_architectures()
ae_finalize_cuda_architectures()
check_architectures("60-real;61-real;89-real")

# Regression coverage for CUDA < 12 rejection without a GPU or real toolkit.
set(ae_probe_dir "${CMAKE_CURRENT_BINARY_DIR}/ae_cuda_probe_test")
file(REMOVE_RECURSE "${ae_probe_dir}")
file(MAKE_DIRECTORY "${ae_probe_dir}/cuda11/bin" "${ae_probe_dir}/cuda12/bin")

set(ae_finalize_script "${ae_probe_dir}/finalize.cmake")
file(WRITE "${ae_finalize_script}"
  "include(\"${CMAKE_CURRENT_LIST_DIR}/../cmake/CudaArchitectures.cmake\")\n"
  "ae_select_cuda_architectures()\n"
  "set(CUDAToolkit_VERSION \"11.6\")\n"
  "ae_finalize_cuda_architectures()\n")
execute_process(COMMAND "${CMAKE_COMMAND}" -P "${ae_finalize_script}"
  RESULT_VARIABLE ae_fin_rc ERROR_VARIABLE ae_fin_err)
if(ae_fin_rc EQUAL 0 OR NOT ae_fin_err MATCHES "11\\.6")
  message(FATAL_ERROR "finalize 11.6: expected rejection, got rc=${ae_fin_rc} err=${ae_fin_err}")
endif()

set(ae_pascal_script "${ae_probe_dir}/pascal.cmake")
file(WRITE "${ae_pascal_script}"
  "include(\"${CMAKE_CURRENT_LIST_DIR}/../cmake/CudaArchitectures.cmake\")\n"
  "ae_select_cuda_architectures()\n"
  "ae_finalize_cuda_architectures()")
foreach(target IN ITEMS "60" "61-real" "60-virtual")
  execute_process(COMMAND "${CMAKE_COMMAND}" "-DCMAKE_CUDA_ARCHITECTURES=${target}"
    "-DCUDAToolkit_VERSION=13.0" -P "${ae_pascal_script}"
    RESULT_VARIABLE ae_rc ERROR_VARIABLE ae_err)
  if(ae_rc EQUAL 0 OR NOT ae_err MATCHES "Pascal")
    message(FATAL_ERROR "Expected clear Pascal error: ${ae_rc} ${ae_err}")
  endif()
endforeach()

if(NOT WIN32)
  set(ae_nvcc11 "${ae_probe_dir}/cuda11/bin/nvcc")
  set(ae_nvcc12 "${ae_probe_dir}/cuda12/bin/nvcc")
  set(ae_nvcc13 "${ae_probe_dir}/cuda13/bin/nvcc")
  file(MAKE_DIRECTORY "${ae_probe_dir}/cuda13/bin")
  file(WRITE "${ae_nvcc11}" "#!/bin/sh\necho 'Cuda compilation tools, release 11.6, V11.6.55'\n")
  file(WRITE "${ae_nvcc12}" "#!/bin/sh\necho 'Cuda compilation tools, release 12.8, V12.8.61'\n")
  file(WRITE "${ae_nvcc13}" "#!/bin/sh\necho 'Cuda compilation tools, release 13.0, V13.0.88'\n")
  file(CHMOD "${ae_nvcc11}" "${ae_nvcc12}" "${ae_nvcc13}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)

  set(ae_check_script "${ae_probe_dir}/check.cmake")
  file(WRITE "${ae_check_script}"
    "include(\"${CMAKE_CURRENT_LIST_DIR}/../cmake/CudaArchitectures.cmake\")\n"
    "ae_check_cuda_compiler()\n")

  execute_process(COMMAND "${CMAKE_COMMAND}" "-DCMAKE_CUDA_COMPILER=${ae_nvcc13}"
    "-DCMAKE_CUDA_ARCHITECTURES=60-real;61-real" -P "${ae_check_script}"
    RESULT_VARIABLE ae_rc ERROR_VARIABLE ae_err)
  if(ae_rc EQUAL 0 OR NOT ae_err MATCHES "Pascal")
    message(FATAL_ERROR "Expected early CUDA13/Pascal rejection: ${ae_rc} ${ae_err}")
  endif()

  set(ae_saved_path "$ENV{PATH}")
  set(ae_saved_cudacxx "$ENV{CUDACXX}")
  set(ae_saved_cuda_path "$ENV{CUDA_PATH}")
  set(ae_saved_v12_9 "$ENV{CUDA_PATH_V12_9}")
  set(ae_saved_v12_8 "$ENV{CUDA_PATH_V12_8}")

  macro(reset_cuda_env)
    set(ENV{PATH} "/usr/bin:/bin")
    set(ENV{CUDACXX} "")
    set(ENV{CUDA_PATH} "")
    set(ENV{CUDA_PATH_V12_9} "")
    set(ENV{CUDA_PATH_V12_8} "")
  endmacro()

  macro(check_cuda_probe_case label expect_fail)
    execute_process(COMMAND "${CMAKE_COMMAND}" ${ARGN} -P "${ae_check_script}"
      RESULT_VARIABLE ae_rc OUTPUT_VARIABLE ae_out ERROR_VARIABLE ae_err)
    if(${expect_fail})
      if(ae_rc EQUAL 0 OR NOT ae_err MATCHES "11\\.6")
        message(FATAL_ERROR "${label}: expected CUDA 11.6 rejection, got rc=${ae_rc} err=${ae_err}")
      endif()
    else()
      if(NOT ae_rc EQUAL 0)
        message(FATAL_ERROR "${label}: expected success, got rc=${ae_rc} err=${ae_err}")
      endif()
    endif()
  endmacro()

  # 1. Explicit absolute CMAKE_CUDA_COMPILER rejects 11.6
  reset_cuda_env()
  check_cuda_probe_case("explicit-abs-11.6" TRUE "-DCMAKE_CUDA_COMPILER=${ae_nvcc11}")

  # 2. Explicit bare CMAKE_CUDA_COMPILER resolved from PATH rejects 11.6
  reset_cuda_env()
  set(ENV{PATH} "${ae_probe_dir}/cuda11/bin:/usr/bin:/bin")
  check_cuda_probe_case("explicit-bare-11.6" TRUE "-DCMAKE_CUDA_COMPILER=nvcc")

  # 3. Explicit absolute CUDACXX rejects 11.6
  reset_cuda_env()
  set(ENV{CUDACXX} "${ae_nvcc11}")
  check_cuda_probe_case("cudacxx-abs-11.6" TRUE)

  # 4. Bare CUDACXX resolved from PATH rejects 11.6
  reset_cuda_env()
  set(ENV{PATH} "${ae_probe_dir}/cuda11/bin:/usr/bin:/bin")
  set(ENV{CUDACXX} "nvcc")
  check_cuda_probe_case("cudacxx-bare-11.6" TRUE)

  # 5. Explicit CMAKE_CUDA_COMPILER overrides ENV{CUDACXX} and ignores CUDA_PATH
  reset_cuda_env()
  set(ENV{CUDACXX} "${ae_nvcc11}")
  set(ENV{CUDA_PATH} "${ae_probe_dir}/cuda11")
  check_cuda_probe_case("explicit-overrides-env-12.8" FALSE "-DCMAKE_CUDA_COMPILER=${ae_nvcc12}")

  # 6. Explicit CUDACXX=12.8 ignores CUDA_PATH=11.6
  reset_cuda_env()
  set(ENV{CUDACXX} "${ae_nvcc12}")
  set(ENV{CUDA_PATH} "${ae_probe_dir}/cuda11")
  check_cuda_probe_case("cudacxx-12.8-ignores-cuda-path-11.6" FALSE)

  # 7. Auto-discovery defers to CMake + ae_finalize_cuda_architectures()
  #    regardless of PATH vs CUDA_PATH mismatch.
  reset_cuda_env()
  set(ENV{PATH} "${ae_probe_dir}/cuda12/bin:/usr/bin:/bin")
  set(ENV{CUDA_PATH} "${ae_probe_dir}/cuda11")
  check_cuda_probe_case("auto-path12-cudapath11-defers" FALSE)

  reset_cuda_env()
  set(ENV{PATH} "${ae_probe_dir}/cuda11/bin:/usr/bin:/bin")
  set(ENV{CUDA_PATH} "${ae_probe_dir}/cuda12")
  check_cuda_probe_case("auto-path11-cudapath12-defers" FALSE)

  set(ENV{PATH} "${ae_saved_path}")
  set(ENV{CUDACXX} "${ae_saved_cudacxx}")
  set(ENV{CUDA_PATH} "${ae_saved_cuda_path}")
  set(ENV{CUDA_PATH_V12_9} "${ae_saved_v12_9}")
  set(ENV{CUDA_PATH_V12_8} "${ae_saved_v12_8}")
endif()

file(REMOVE_RECURSE "${ae_probe_dir}")
