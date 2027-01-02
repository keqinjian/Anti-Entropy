# A local tuning table is only valid for the operator implementation it priced.
# Conservatively bind the source trees used by the native Qwen/Flash
# operators, resource/planning code and their measurement harness. Do not try
# to duplicate the compiler's include/preprocessor resolution in CMake.
function(ae_bunny_operator_sources root output)
  set(watch)
  if(NOT CMAKE_SCRIPT_MODE_FILE)
    set(watch CONFIGURE_DEPENDS)
  endif()

  set(files CMakeLists.txt cmake/CudaArchitectures.cmake cmake/BunnyOperatorKey.cmake)
  foreach(folder IN ITEMS src/backends src/codec src/core src/execution src/flash
                          src/model src/planner src/server include tools/bunny_local)
    set(patterns)
    foreach(ext IN ITEMS h hh hpp hxx cuh inl inc c cc cpp cxx cu cmake)
      list(APPEND patterns "${root}/${folder}/*.${ext}")
    endforeach()
    file(GLOB_RECURSE group LIST_DIRECTORIES FALSE RELATIVE "${root}" ${watch} ${patterns})
    list(APPEND files ${group})
  endforeach()
  file(GLOB probes LIST_DIRECTORIES FALSE RELATIVE "${root}" ${watch}
    "${root}/tools/opbench*.cpp" "${root}/tools/opbench*.hpp")
  list(APPEND files ${probes})
  list(REMOVE_DUPLICATES files)
  list(SORT files)
  set(${output} "${files}" PARENT_SCOPE)
endfunction()

function(ae_bunny_operator_source_key root output)
  ae_bunny_operator_sources("${root}" files)
  set(manifest "")
  foreach(relative IN LISTS files)
    set(path "${root}/${relative}")
    if(NOT CMAKE_SCRIPT_MODE_FILE)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    endif()
    file(SHA256 "${path}" digest)
    # Paths are relative and sorted: directory relocation is not a key change,
    # but file addition, removal, rename and content changes are.
    string(APPEND manifest "${relative}:${digest}\n")
  endforeach()
  string(SHA256 key "${manifest}")
  set(${output} "${key}" PARENT_SCOPE)
endfunction()

function(ae_bunny_operator_base_key source_key output)
  set(manifest "ae-bunny-operator-build/2\nsource=${source_key}\n")
  foreach(name IN ITEMS PROJECT_VERSION CMAKE_SYSTEM_NAME CMAKE_SYSTEM_PROCESSOR
      CMAKE_CUDA_COMPILER_ID CMAKE_CUDA_COMPILER_VERSION CMAKE_CUDA_COMPILER_TARGET
      CMAKE_CUDA_HOST_COMPILER_ID CMAKE_CUDA_HOST_COMPILER_VERSION
      CMAKE_CUDA_COMPILER_FRONTEND_VARIANT CUDAToolkit_VERSION CMAKE_CUDA_ARCHITECTURES
      CMAKE_CUDA_RUNTIME_LIBRARY CMAKE_CUDA_FLAGS
      CMAKE_CXX_COMPILER_ID CMAKE_CXX_COMPILER_VERSION CMAKE_CXX_COMPILER_TARGET
      CMAKE_CXX_COMPILER_FRONTEND_VARIANT CMAKE_CXX_FLAGS CMAKE_CXX_STANDARD CMAKE_CXX_EXTENSIONS
      CMAKE_VS_PLATFORM_NAME CMAKE_VS_PLATFORM_TOOLSET CMAKE_VS_PLATFORM_TOOLSET_VERSION
      CMAKE_MSVC_RUNTIME_LIBRARY CMAKE_INTERPROCEDURAL_OPTIMIZATION CMAKE_EXE_LINKER_FLAGS
      AE_CUDA AE_LAYER_TIMING AE_QSA_INTERVAL AE_GDN_TILING AE_FLASH_IQ_PAIRS AE_SOLO_JOURNAL
      AE_CUBLAS AE_DS41 AE_SERVER AE_DFLASH_PROBE AE_DFLASH_CUDA)
    string(SHA256 digest "${${name}}")
    string(APPEND manifest "${name}=${digest}\n")
  endforeach()
  if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
    string(SHA256 digest "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    string(APPEND manifest "native=${digest}\n")
  endif()
  # Compiler identity does not depend on installation location. Hash the
  # configured driver bytes where available, in addition to version/ID.
  foreach(name IN ITEMS CMAKE_CXX_COMPILER CMAKE_CUDA_COMPILER CMAKE_CUDA_HOST_COMPILER)
    if(EXISTS "${${name}}" AND NOT IS_DIRECTORY "${${name}}")
      if(NOT CMAKE_SCRIPT_MODE_FILE)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${${name}}")
      endif()
      file(SHA256 "${${name}}" digest)
      string(APPEND manifest "${name}=${digest}\n")
    endif()
  endforeach()
  foreach(name IN ITEMS NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS)
    string(SHA256 digest "$ENV{${name}}")
    string(APPEND manifest "${name}=${digest}\n")
  endforeach()
  string(SHA256 key "${manifest}")
  set(${output} "${key}" PARENT_SCOPE)
endfunction()

function(ae_bunny_operator_config_key base_key config output)
  string(TOUPPER "${config}" suffix)
  set(manifest "base=${base_key}\nconfig=${config}\n")
  foreach(name IN ITEMS CMAKE_CXX_FLAGS CMAKE_CUDA_FLAGS CMAKE_EXE_LINKER_FLAGS
                       CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    string(SHA256 digest "${${name}_${suffix}}")
    string(APPEND manifest "${name}=${digest}\n")
  endforeach()
  string(SHA256 key "${manifest}")
  set(${output} "${key}" PARENT_SCOPE)
endfunction()

function(ae_bind_bunny_operator_key root)
  ae_bunny_operator_source_key("${root}" source_key)
  ae_bunny_operator_base_key("${source_key}" base_key)
  set(source "${root}/src/codec/bunny_ops.cpp")
  if(CMAKE_CONFIGURATION_TYPES)
    # VS and Ninja Multi-Config select the actual configuration at build
    # time. A Debug table must not be accepted by a Release executable.
    foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
      ae_bunny_operator_config_key("${base_key}" "${config}" key)
      set_property(SOURCE "${source}" APPEND PROPERTY COMPILE_DEFINITIONS
        "$<$<CONFIG:${config}>:AE_BUNNY_BUILD=\"${key}\">")
    endforeach()
  else()
    ae_bunny_operator_config_key("${base_key}" "${CMAKE_BUILD_TYPE}" key)
    set_property(SOURCE "${source}" APPEND PROPERTY COMPILE_DEFINITIONS AE_BUNNY_BUILD="${key}")
  endif()
endfunction()
