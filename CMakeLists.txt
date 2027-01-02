cmake_minimum_required(VERSION 3.24)
project(AntiEntropy VERSION 0.1.0 LANGUAGES CXX)

option(AE_CUDA "Build native CUDA execution" OFF)
option(AE_QWEN_OBSERVE "Compile private Qwen CPU/GPU observation hooks (diagnostic only)" OFF)
option(AE_LAYER_TIMING "Trace CUDA stages to stderr (diagnostic only)" OFF)
option(AE_QSA_INTERVAL "Screen long-context QSA candidates with bounded integer scores" ON)
option(AE_GDN_TILING "Keep Qwen4 prefill recurrence scratch within a bounded working set" ON)
option(AE_FLASH_IQ_PAIRS "Share packed IQ2/IQ3 weights across Flash verification rows" ON)
option(AE_SOLO_JOURNAL "Commit Qwen4 verified prefixes from rank-one updates" ON)
option(AE_CUBLAS "Enable optional FP32 dense prefill using cuBLAS" OFF)
option(AE_DS41 "Build experimental DeepSeek V4.1 Flash text runner" OFF)
if(AE_DS41 AND NOT AE_CUDA)
  message(FATAL_ERROR "AE_DS41 requires AE_CUDA")
endif()
option(AE_SERVER "Build the local HTTP API with preinstalled C++ headers" OFF)
option(AE_HTTP_TESTS "Build offline HTTP and schema tests without requiring CUDA" OFF)
include(CTest)
set(AE_DEPS "${CMAKE_CURRENT_SOURCE_DIR}/.local/deps" CACHE PATH "Headers for cpp-httplib and nlohmann/json")
if(AE_SERVER AND NOT AE_CUDA)
  message(FATAL_ERROR "The local generation server requires -DAE_CUDA=ON")
endif()
option(AE_DFLASH_PROBE "Enable the experimental Qwen4 DFlash2 verification probe" OFF)
option(AE_DFLASH_CUDA "Build the experimental Qwen4 DFlash2 CUDA drafter" OFF)
if(AE_DFLASH_CUDA AND NOT (AE_CUDA AND AE_CUBLAS))
  message(FATAL_ERROR "AE_DFLASH_CUDA requires AE_CUDA and AE_CUBLAS")
endif()
if(AE_DFLASH_PROBE AND NOT AE_CUDA)
  message(FATAL_ERROR "AE_DFLASH_PROBE requires AE_CUDA")
endif()
if(AE_HTTP_TESTS AND NOT BUILD_TESTING)
  message(FATAL_ERROR "AE_HTTP_TESTS requires -DBUILD_TESTING=ON")
endif()
if(AE_SERVER OR AE_DS41 OR AE_DFLASH_PROBE OR AE_DFLASH_CUDA OR AE_HTTP_TESTS)
  include(cmake/ServerHeaders.cmake)
endif()
include(GNUInstallDirs)
option(AE_DESKTOP "Build the Windows x64 Studio application (WebView2)" OFF)
if(AE_DESKTOP)
  include(cmake/Desktop.cmake)
endif()
include(CMakePackageConfigHelpers)
set(CMAKE_CXX_EXTENSIONS OFF)
if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
endif()

add_library(ae_core STATIC
  src/core/resources.cpp
  src/backends/cpu_attention_host.cpp
  src/backends/cpu_attention_avx2.cpp
  src/backends/cpu_experts.cpp
  src/backends/cpu_experts_avx2.cpp
  src/backends/gdn_host.cpp
  src/backends/gdn_host_avx2.cpp
  src/backends/cpu_qsa_index.cpp
  src/backends/cpu_qsa_index_avx2.cpp
  src/backends/cpu_ple.cpp
  src/backends/cpu_projection.cpp
  src/backends/cpu_projection_avx2.cpp
  src/backends/cpu_qwen_qsa.cpp
  src/codec/ple.cpp
  src/codec/k_lowbit.cpp
  src/flash/experts.cpp
  src/flash/draft_pack.cpp
  src/flash/matrix_avx2.cpp
  src/flash/matrix_int8.cpp
  src/flash/matrix_int8_avx2.cpp
  src/flash/layers.cpp
  src/flash/runtime.cpp
  src/model/container.cpp
  src/model/qwen4_profile.cpp
  src/model/qwen4_cpu_weights.cpp
  src/model/qwen_text.cpp
  src/execution/sampling.cpp
  src/execution/qwen_cpu_reader.cpp
  src/execution/qwen_cpu_runtime.cpp
  src/execution/engine_model.cpp
  src/execution/engine.cpp
  src/planner/inspect.cpp)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(ae_core PRIVATE src/core/cgroup_memory.cpp)
endif()
# Host references freeze their scalar arithmetic; GDN's SIMD candidate
# keeps explicit FMAs and separate operations, not implicit contraction.
set(_ae_host_reference_sources
    src/backends/cpu_attention_host.cpp src/backends/cpu_attention_avx2.cpp tests/cpu_attention_host.cpp tools/gqa_host_bench.cpp
    src/backends/gdn_host.cpp src/backends/gdn_host_avx2.cpp
    src/backends/cpu_qsa_index.cpp src/backends/cpu_qsa_index_avx2.cpp
    src/backends/cpu_ple.cpp tests/gdn_host.cpp tests/cpu_ple.cpp
    tests/cpu_attention.cpp tests/cpu_qsa_index.cpp tests/hc_host.cpp
    src/backends/cpu_projection.cpp src/backends/cpu_projection_avx2.cpp src/backends/cpu_qwen_qsa.cpp
    src/execution/qwen_cpu_reader.cpp src/execution/qwen_cpu_runtime.cpp tests/qwen4_cpu_weights.cpp tests/cpu_projection.cpp tests/cpu_qwen_qsa.cpp
    tests/qwen_cpu_forward.cpp tests/qwen_cpu_state.cpp tests/qwen_cpu_reader.cpp tests/qwen_cpu_request.cpp tests/qwen_history_edit.cpp)
if(MSVC)
  set_source_files_properties(${_ae_host_reference_sources} PROPERTIES COMPILE_OPTIONS "/fp:strict")
else()
  set_source_files_properties(${_ae_host_reference_sources} PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
unset(_ae_host_reference_sources)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|amd64|x86_64|i.86")
  if(MSVC)
    set_property(SOURCE src/backends/cpu_attention_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/backends/cpu_experts_avx2.cpp src/flash/matrix_avx2.cpp src/flash/matrix_int8_avx2.cpp
                                PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_property(SOURCE src/backends/gdn_host_avx2.cpp src/backends/cpu_projection_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_property(SOURCE src/backends/cpu_attention_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS "-mavx2;-mfma")
    set_source_files_properties(src/backends/cpu_experts_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    set_property(SOURCE src/backends/gdn_host_avx2.cpp src/backends/cpu_projection_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS "-mavx2;-mfma")
    set_source_files_properties(src/flash/matrix_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-ffp-contract=off")
    set_source_files_properties(src/flash/matrix_int8_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()
find_package(Threads REQUIRED)
# This opt-in index kernel is independently reviewable; keep its source flags local.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|amd64|x86_64|i.86")
  if(MSVC)
    set_property(SOURCE src/backends/cpu_qsa_index_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_property(SOURCE src/backends/cpu_qsa_index_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()
target_link_libraries(ae_core PRIVATE Threads::Threads)
add_library(AntiEntropy::core ALIAS ae_core)
set_target_properties(ae_core PROPERTIES EXPORT_NAME core)
target_include_directories(ae_core PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>"
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/anti_entropy>")
target_compile_features(ae_core PUBLIC cxx_std_20)
if(AE_QWEN_OBSERVE)
  target_compile_definitions(ae_core PUBLIC AE_QWEN_OBSERVE)
endif()
if(AE_DFLASH_CUDA)
  target_sources(ae_core PRIVATE src/execution/dflash_cuda.cpp src/execution/dflash_cuda.cu)
  set_property(SOURCE src/execution/qwen.cpp src/execution/dflash_cuda.cpp src/execution/dflash_cuda.cu APPEND PROPERTY COMPILE_DEFINITIONS AE_DFLASH_CUDA)
  set_property(SOURCE src/execution/dflash_cuda.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${AE_JSON_INCLUDE}")
endif()
if(AE_DFLASH_PROBE)
  set_property(SOURCE src/execution/qwen.cpp APPEND PROPERTY COMPILE_DEFINITIONS AE_DFLASH_PROBE)
  set_property(SOURCE src/execution/qwen.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${AE_JSON_INCLUDE}")
  add_executable(ae_dflash_probe EXCLUDE_FROM_ALL tools/dflash_probe.cpp)
  target_include_directories(ae_dflash_probe PRIVATE "${AE_JSON_INCLUDE}")
  target_link_libraries(ae_dflash_probe PRIVATE ae_core)
endif()
if(WIN32)
  target_link_libraries(ae_core PRIVATE icu)
else()
  find_package(ICU REQUIRED COMPONENTS uc)
  target_link_libraries(ae_core PRIVATE ICU::uc)
endif()
if(AE_CUDA)
  include(cmake/CudaArchitectures.cmake)
  ae_select_cuda_architectures()
  ae_check_cuda_compiler()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  ae_finalize_cuda_architectures()
  # Report the configured targets, not a runtime claim that kernels have
  # been loaded on every detected GPU. Keep the definition local to inventory.
  string(REPLACE ";" "," ae_cuda_targets "${CMAKE_CUDA_ARCHITECTURES}")
  set_property(SOURCE src/planner/inspect.cpp APPEND PROPERTY
               COMPILE_DEFINITIONS "AE_CUDA_TARGETS=\"${ae_cuda_targets}\"")
  unset(ae_cuda_targets)
  set_target_properties(ae_core PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Static)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  # The operator probe and inference executable share a local tuning identity.
  include(cmake/BunnyOperatorKey.cmake)
  ae_bind_bunny_operator_key("${CMAKE_CURRENT_SOURCE_DIR}")
  target_sources(ae_core PRIVATE
    src/codec/bunny_ops.cpp
    src/flash/device.cpp
    src/flash/device_plan.cpp
    src/flash/duet.cpp
    src/flash/draft_ops.cu
    src/flash/kernels.cu
    src/codec/dense.cu
    src/codec/transfer.cu
    src/codec/expert_pull.cu
    src/codec/routed_tensor.cu
    src/codec/routed_half.cu
    src/codec/gated.cu
    src/codec/ternary.cu
    src/codec/ds_expert.cu
    src/codec/matvec.cu
    src/codec/batch.cu
    src/codec/winner.cu
    src/codec/verify_input.cu
    src/codec/ple.cu
    src/backends/greedy.cu
    src/backends/distribution.cu
    src/backends/gdn.cu
    src/backends/qsa.cu
    src/backends/qwen_ops.cu
    src/execution/qwen_mtp.cpp
    src/execution/qwen_weights.cpp
    src/execution/qwen.cpp)
  add_subdirectory(src/bonsai)
  if(AE_DS41)
    add_subdirectory(src/deepseek)
  endif()
  target_compile_definitions(ae_core PUBLIC AE_CUDA)
  if(AE_LAYER_TIMING)
    target_compile_definitions(ae_core PRIVATE AE_LAYER_TIMING)
  endif()
  if(AE_GDN_TILING)
    target_compile_definitions(ae_core PUBLIC AE_GDN_TILING)
  endif()
  if(AE_FLASH_IQ_PAIRS)
    set_property(SOURCE src/flash/kernels.cu APPEND PROPERTY COMPILE_DEFINITIONS AE_FLASH_IQ_PAIRS)
  endif()
  if(AE_SOLO_JOURNAL)
    target_compile_definitions(ae_core PUBLIC AE_SOLO_JOURNAL)
  endif()
  if(AE_QSA_INTERVAL)
    set_property(SOURCE src/backends/qsa.cu APPEND PROPERTY COMPILE_DEFINITIONS AE_QSA_INTERVAL)
  endif()
  target_link_libraries(ae_core PUBLIC CUDA::cudart_static)
  add_executable(ae_calibrate tools/calibrate.cu tools/calibrate_host.cpp)
  target_link_libraries(ae_calibrate PRIVATE ae_core)
  set_target_properties(ae_calibrate PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  install(TARGETS ae_calibrate RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" OPTIONAL)
  if(AE_CUBLAS)
    if(NOT TARGET CUDA::cublas OR NOT TARGET CUDA::cublasLt)
      message(FATAL_ERROR "AE_CUBLAS needs the cuBLAS and cuBLASLt development libraries. "
        "Check CUDA ${CUDAToolkit_VERSION} in ${CUDAToolkit_LIBRARY_DIR} or set -DAE_CUBLAS=OFF.")
    endif()
    target_link_libraries(ae_core PRIVATE CUDA::cublas CUDA::cublasLt)
    target_compile_definitions(ae_core PUBLIC AE_CUBLAS)
  endif()
endif()

if(AE_DFLASH_CUDA)
  add_executable(ae_stq EXCLUDE_FROM_ALL apps/stq.cpp src/execution/stq_session.cpp
    src/execution/stq_body.cpp src/execution/stq_input.cpp src/execution/stq_attention.cpp
    src/execution/stq_weights.cpp src/execution/stq_weights.cu src/execution/stq_fusion.cu
    src/execution/stq_experts.cpp src/codec/stq_w18.cu)
  target_include_directories(ae_stq PRIVATE "${AE_JSON_INCLUDE}")
  target_link_libraries(ae_stq PRIVATE ae_core CUDA::cublas CUDA::cublasLt)
  set_target_properties(ae_stq PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Static)
endif()

# Explicit research-only CPU Qwen4 runner; not installed or built by default.
add_executable(ae_cpu_qwen_trial EXCLUDE_FROM_ALL tools/cpu_qwen_trial.cpp)
target_link_libraries(ae_cpu_qwen_trial PRIVATE ae_core Threads::Threads)
if(AE_CUDA AND AE_QWEN_OBSERVE)
  add_executable(ae_qwen_observe_gpu EXCLUDE_FROM_ALL tools/qwen_observe_gpu.cpp)
  target_link_libraries(ae_qwen_observe_gpu PRIVATE ae_core)
  target_compile_definitions(ae_qwen_observe_gpu PRIVATE
    AE_QWEN_OBSERVE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
endif()

add_executable(ae apps/ae.cpp)
target_link_libraries(ae PRIVATE ae_core)
target_compile_definitions(ae PRIVATE AE_VERSION="${PROJECT_VERSION}")

# Independent host calibration, without model weights or GPU enumeration.
add_executable(ae_calibrate_cpu tools/calibrate_cpu.cpp)
target_link_libraries(ae_calibrate_cpu PRIVATE ae_core Threads::Threads)
if(NOT BUILD_TESTING)
  set_target_properties(ae_calibrate_cpu PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()

if(WIN32 AND AE_CUDA)
  configure_file(cmake/ae-local.ps1.in ae-local.ps1 @ONLY)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/ae-local.ps1" DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()
if(AE_SERVER)
  if(WIN32)
    configure_file(cmake/ae-studio.ps1.in ae-studio.ps1 @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/ae-studio.ps1" DESTINATION "${CMAKE_INSTALL_BINDIR}")
  endif()
endif()
if(AE_SERVER OR AE_HTTP_TESTS)
  add_library(ae_server STATIC src/server/server.cpp src/server/control.cpp src/server/input.cpp
    src/server/protocol.cpp src/server/tools.cpp src/model/qwen_vision.cpp)
  target_link_libraries(ae_server PUBLIC ae_core)
  target_include_directories(ae_server SYSTEM PUBLIC "${AE_HTTP_INCLUDE}" "${AE_JSON_INCLUDE}")
  if(WIN32)
    target_link_libraries(ae_server PRIVATE ws2_32 crypt32 windowscodecs ole32)
  endif()
  if(AE_SERVER)
    target_compile_definitions(ae PRIVATE AE_SERVER)
    target_link_libraries(ae PRIVATE ae_server)
    if(TARGET ae_stq)
      target_compile_definitions(ae_stq PRIVATE AE_SERVER)
      target_link_libraries(ae_stq PRIVATE ae_server)
    endif()
  endif()
  if(BUILD_TESTING)
    target_compile_definitions(ae_server PRIVATE AE_HTTP_QUEUE_TEST)
    add_executable(ae_server_test tests/server.cpp)
    target_compile_definitions(ae_server_test PRIVATE AE_HTTP_QUEUE_TEST)
    target_link_libraries(ae_server_test PRIVATE ae_server)
    add_test(NAME server COMMAND ae_server_test)
    set_tests_properties(server PROPERTIES TIMEOUT 120)
    add_executable(ae_json_schema_test tests/json_schema.cpp)
    target_link_libraries(ae_json_schema_test PRIVATE ae_server)
    add_test(NAME json_schema COMMAND ae_json_schema_test)
    set_tests_properties(json_schema PROPERTIES TIMEOUT 60)
  endif()
endif()
if(BUILD_TESTING)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(ae_resources_test tests/resources.cpp)
    target_link_libraries(ae_resources_test PRIVATE ae_core Threads::Threads)
    add_test(NAME resources COMMAND ae_resources_test)
    add_executable(ae_cgroup_memory_test tests/cgroup_memory.cpp)
    target_link_libraries(ae_cgroup_memory_test PRIVATE ae_core)
    add_test(NAME cgroup_memory COMMAND ae_cgroup_memory_test)
  endif()
  add_executable(ae_json_constraint_test tests/json_constraint.cpp)
  target_link_libraries(ae_json_constraint_test PRIVATE ae_core)
  add_test(NAME json_constraint COMMAND ae_json_constraint_test)
  add_executable(ae_sampling_test tests/sampling.cpp)
  target_link_libraries(ae_sampling_test PRIVATE ae_core)
  add_test(NAME sampling COMMAND ae_sampling_test)
  add_executable(ae_stream_health_test tests/stream_health.cpp)
  target_link_libraries(ae_stream_health_test PRIVATE ae_core Threads::Threads)
  add_test(NAME stream_health COMMAND ae_stream_health_test)
  set_tests_properties(stream_health PROPERTIES TIMEOUT 10)
  add_executable(ae_workers_test tests/workers.cpp)
  target_link_libraries(ae_workers_test PRIVATE ae_core Threads::Threads)
  add_test(NAME workers COMMAND ae_workers_test)
  set_tests_properties(workers PROPERTIES TIMEOUT 30)
  add_executable(ae_window_choice_test tests/window_choice.cpp)
  target_link_libraries(ae_window_choice_test PRIVATE ae_core)
  add_test(NAME window_choice COMMAND ae_window_choice_test)
  add_executable(ae_verified_prefix_test tests/verified_prefix.cpp)
  target_link_libraries(ae_verified_prefix_test PRIVATE ae_core)
  add_test(NAME verified_prefix COMMAND ae_verified_prefix_test)
  add_executable(ae_qwen4_profile_test tests/qwen4_profile.cpp)
  target_link_libraries(ae_qwen4_profile_test PRIVATE ae_core)
  add_test(NAME qwen4_profile COMMAND ae_qwen4_profile_test)
  add_executable(ae_k_lowbit_test tests/k_lowbit.cpp)
  target_link_libraries(ae_k_lowbit_test PRIVATE ae_core)
  add_test(NAME k_lowbit_reference COMMAND ae_k_lowbit_test)
  find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME qwen4_compat_cli COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/compat_cli.py" --ae $<TARGET_FILE:ae>)
    set_tests_properties(qwen4_compat_cli PROPERTIES TIMEOUT 90)
    add_test(NAME cpu_calibration COMMAND "${CMAKE_COMMAND}" -E env
      "AE_CPU_CALIBRATE=$<TARGET_FILE:ae_calibrate_cpu>" "${Python3_EXECUTABLE}"
      -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p test_calibrate_cpu.py)
    set_tests_properties(cpu_calibration PROPERTIES TIMEOUT 120)
  endif()
  add_executable(ae_expert_policy_test tests/expert_policy.cpp)
  target_link_libraries(ae_expert_policy_test PRIVATE ae_core)
  add_test(NAME expert_policy COMMAND ae_expert_policy_test)
  add_test(NAME cuda_architectures COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_architectures.cmake")
  add_test(NAME bunny_operator_key COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/bunny_operator_key.cmake")
  add_executable(ae_transport_test tests/transport.cpp)
  target_link_libraries(ae_transport_test PRIVATE ae_core)
  add_test(NAME transport COMMAND ae_transport_test)
  set_tests_properties(transport PROPERTIES TIMEOUT 10)
  add_executable(ae_gdn_host_test tests/gdn_host.cpp)
  target_link_libraries(ae_gdn_host_test PRIVATE ae_core Threads::Threads)
  add_test(NAME gdn_host COMMAND ae_gdn_host_test)
  set_tests_properties(gdn_host PROPERTIES TIMEOUT 60)
  add_executable(ae_cpu_ple_test tests/cpu_ple.cpp)
  target_link_libraries(ae_cpu_ple_test PRIVATE ae_core)
  add_test(NAME cpu_ple COMMAND ae_cpu_ple_test)
  add_executable(ae_cpu_attention_test tests/cpu_attention.cpp)
  target_link_libraries(ae_cpu_attention_test PRIVATE ae_core)
  add_test(NAME cpu_attention COMMAND ae_cpu_attention_test)
  add_executable(ae_cpu_attention_host_test tests/cpu_attention_host.cpp)
  target_link_libraries(ae_cpu_attention_host_test PRIVATE ae_core Threads::Threads)
  add_test(NAME cpu_attention_host COMMAND ae_cpu_attention_host_test)
  set_tests_properties(cpu_attention_host PROPERTIES TIMEOUT 120)
  add_executable(ae_gqa_host_bench EXCLUDE_FROM_ALL tools/gqa_host_bench.cpp)
  target_link_libraries(ae_gqa_host_bench PRIVATE ae_core Threads::Threads)
  add_executable(ae_cpu_qsa_index_test tests/cpu_qsa_index.cpp)
  target_link_libraries(ae_cpu_qsa_index_test PRIVATE ae_core Threads::Threads)
  add_test(NAME cpu_qsa_index COMMAND ae_cpu_qsa_index_test)
  add_executable(ae_hc_host_test tests/hc_host.cpp)
  target_link_libraries(ae_hc_host_test PRIVATE ae_core)
  add_test(NAME hc_host COMMAND ae_hc_host_test)
  add_executable(ae_qwen4_cpu_weights_test tests/qwen4_cpu_weights.cpp)
  target_link_libraries(ae_qwen4_cpu_weights_test PRIVATE ae_core)
  add_test(NAME qwen4_cpu_weights COMMAND ae_qwen4_cpu_weights_test)
  add_executable(ae_qwen_cpu_state_test tests/qwen_cpu_state.cpp)
  target_link_libraries(ae_qwen_cpu_state_test PRIVATE ae_core)
  add_test(NAME qwen_cpu_state COMMAND ae_qwen_cpu_state_test)
  add_executable(ae_cpu_projection_test tests/cpu_projection.cpp)
  target_link_libraries(ae_cpu_projection_test PRIVATE ae_core Threads::Threads)
  add_test(NAME cpu_projection COMMAND ae_cpu_projection_test)
  add_executable(ae_cpu_qwen_qsa_test tests/cpu_qwen_qsa.cpp)
  target_link_libraries(ae_cpu_qwen_qsa_test PRIVATE ae_core)
  add_test(NAME cpu_qwen_qsa COMMAND ae_cpu_qwen_qsa_test)
  add_executable(ae_qwen_cpu_forward_test tests/qwen_cpu_forward.cpp)
  target_link_libraries(ae_qwen_cpu_forward_test PRIVATE ae_core Threads::Threads)
  add_test(NAME qwen_cpu_forward COMMAND ae_qwen_cpu_forward_test)
  if(AE_QWEN_OBSERVE)
    add_executable(ae_qwen_observe_test tests/qwen_observe.cpp)
    target_link_libraries(ae_qwen_observe_test PRIVATE ae_core Threads::Threads)
    add_test(NAME qwen_observe COMMAND ae_qwen_observe_test)
  endif()
  add_executable(ae_qwen_cpu_reader_test tests/qwen_cpu_reader.cpp)
  target_link_libraries(ae_qwen_cpu_reader_test PRIVATE ae_core Threads::Threads)
  add_test(NAME qwen_cpu_reader COMMAND ae_qwen_cpu_reader_test "${CMAKE_CURRENT_BINARY_DIR}/qwen_cpu_reader_fixture.bin")
  add_executable(ae_qwen_cpu_request_test tests/qwen_cpu_request.cpp)
  target_link_libraries(ae_qwen_cpu_request_test PRIVATE ae_core Threads::Threads)
  add_test(NAME qwen_cpu_request COMMAND ae_qwen_cpu_request_test)
  add_executable(ae_qwen_history_edit_test tests/qwen_history_edit.cpp)
  target_link_libraries(ae_qwen_history_edit_test PRIVATE ae_core Threads::Threads)
  add_test(NAME qwen_history_edit COMMAND ae_qwen_history_edit_test)
  set_tests_properties(qwen_history_edit PROPERTIES TIMEOUT 120)
  set_tests_properties(qwen4_cpu_weights qwen_cpu_state cpu_projection cpu_qwen_qsa
    qwen_cpu_forward qwen_cpu_reader qwen_cpu_request PROPERTIES TIMEOUT 120)
  add_executable(ae_flash_test tests/flash.cpp)
  target_link_libraries(ae_flash_test PRIVATE ae_core)
  add_test(NAME flash_formats COMMAND ae_flash_test)
  add_executable(ae_flash_int8_test tests/flash_int8.cpp)
  target_link_libraries(ae_flash_int8_test PRIVATE ae_core)
  add_test(NAME flash_int8 COMMAND ae_flash_int8_test)
  add_executable(ae_flash_runtime_test tests/flash_runtime.cpp)
  target_link_libraries(ae_flash_runtime_test PRIVATE ae_core)
  add_test(NAME flash_runtime COMMAND ae_flash_runtime_test)
  add_executable(ae_engine_cpu_test tests/engine_cpu.cpp)
  target_link_libraries(ae_engine_cpu_test PRIVATE ae_core)
  add_test(NAME engine_cpu COMMAND ae_engine_cpu_test "${CMAKE_CURRENT_BINARY_DIR}/engine_cpu_metadata.bin")
  add_executable(ae_flash_eval EXCLUDE_FROM_ALL tests/flash_eval.cpp)
  target_link_libraries(ae_flash_eval PRIVATE ae_core)
  if(AE_CUDA)
    add_executable(ae_distribution_test tests/distribution.cpp)
    target_link_libraries(ae_distribution_test PRIVATE ae_core)
    add_test(NAME distribution COMMAND ae_distribution_test)
    add_executable(ae_expert_slots_test tests/expert_slots.cpp)
    target_link_libraries(ae_expert_slots_test PRIVATE ae_core)
    add_test(NAME expert_slots COMMAND ae_expert_slots_test)
    add_executable(ae_iq3xxs_test tests/iq3xxs.cpp)
    target_link_libraries(ae_iq3xxs_test PRIVATE ae_core)
    add_test(NAME iq3xxs COMMAND ae_iq3xxs_test)
    add_executable(ae_ds_expert_test tests/ds_expert.cpp)
    target_link_libraries(ae_ds_expert_test PRIVATE ae_core)
    foreach(name IN ITEMS attention qwen_ops greedy)
      add_executable(ae_${name}_test tests/${name}.cu)
      set_target_properties(ae_${name}_test PROPERTIES CUDA_STANDARD 17)
      target_link_libraries(ae_${name}_test PRIVATE ae_core)
      add_test(NAME ${name} COMMAND ae_${name}_test)
    endforeach()
  endif()
  set(AE_BONSAI_DIR "" CACHE PATH "Optional pair of original PTQ1_0 and Q2_0 Ternary Bonsai 2B files")
  if(AE_BONSAI_DIR)
    set(bonsai "${AE_BONSAI_DIR}/Ternary-Bonsai-2-2B")
    add_executable(ae_ternary_test tests/ternary.cpp)
    target_link_libraries(ae_ternary_test PRIVATE ae_core)
    add_test(NAME ternary COMMAND ae_ternary_test "${bonsai}-PTQ1_0.gguf" "${bonsai}-Q2_0.gguf")
    if(AE_CUDA)
      add_executable(ae_ternary_cuda_test tests/ternary_cuda.cpp)
      target_link_libraries(ae_ternary_cuda_test PRIVATE ae_core)
      add_test(NAME ternary_cuda COMMAND ae_ternary_cuda_test "${bonsai}-PTQ1_0.gguf" "${bonsai}-Q2_0.gguf")
      add_executable(ae_bonsai_test tests/bonsai.cpp)
      target_link_libraries(ae_bonsai_test PRIVATE ae_core)
      add_test(NAME bonsai COMMAND ae_bonsai_test "${bonsai}-PTQ1_0.gguf" "${bonsai}-Q2_0.gguf")
      set_tests_properties(bonsai PROPERTIES RUN_SERIAL ON)
    endif()
  endif()
  set(AE_BONSAI_27B_GGUF "" CACHE FILEPATH "Optional Ternary Bonsai 2.5 27B PTQ1_0 GGUF with NextN")
  if(AE_CUDA AND AE_BONSAI_27B_GGUF)
    add_executable(ae_bonsai27_test tests/bonsai27.cpp)
    target_link_libraries(ae_bonsai27_test PRIVATE ae_core)
    add_test(NAME bonsai27 COMMAND ae_bonsai27_test "${AE_BONSAI_27B_GGUF}")
    set_tests_properties(bonsai27 PROPERTIES RUN_SERIAL ON)
  endif()
  set(AE_REPLAY_DIR "" CACHE PATH "Opt in to a full-model GPU 0 replay with all Qwen4 shards")
  if(AE_CUDA AND AE_CUBLAS)
    add_executable(ae_dense_test tests/dense.cpp)
    target_link_libraries(ae_dense_test PRIVATE ae_core)
    add_test(NAME dense COMMAND ae_dense_test)
    add_executable(ae_w18_check EXCLUDE_FROM_ALL tools/w18_check.cpp src/codec/stq_w18.cu)
    target_link_libraries(ae_w18_check PRIVATE ae_core)
    set_target_properties(ae_w18_check PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Static)
    add_executable(ae_pagebench EXCLUDE_FROM_ALL tools/pagebench.cu)
    target_link_libraries(ae_pagebench PRIVATE ae_core)
    set_target_properties(ae_pagebench PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_executable(ae_opbench EXCLUDE_FROM_ALL tools/opbench.cpp)
    target_link_libraries(ae_opbench PRIVATE ae_core)
    add_executable(ae_flash_attention EXCLUDE_FROM_ALL tools/flash_attention.cpp)
    target_link_libraries(ae_flash_attention PRIVATE ae_core)
    install(TARGETS ae_opbench RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" OPTIONAL)
    if(AE_SERVER)
      target_link_libraries(ae_opbench PRIVATE ae_server)
      target_compile_definitions(ae_opbench PRIVATE AE_SERVER)
    endif()
    include(tools/bunny_local/build.cmake)
    add_executable(ae_route_audit EXCLUDE_FROM_ALL tools/route_audit.cpp)
    target_link_libraries(ae_route_audit PRIVATE ae_core)
    add_executable(ae_prefill_eval EXCLUDE_FROM_ALL tests/prefill_eval.cpp)
    target_link_libraries(ae_prefill_eval PRIVATE ae_core)
    add_executable(ae_qwen_holdout EXCLUDE_FROM_ALL tests/qwen_holdout.cpp)
    target_link_libraries(ae_qwen_holdout PRIVATE ae_core)
    add_executable(ae_bunny_split EXCLUDE_FROM_ALL tools/bunny_split.cpp)
    target_link_libraries(ae_bunny_split PRIVATE ae_core)
    set(ae_qwen_benchmarks ae_opbench ae_route_audit ae_prefill_eval ae_bunny_split)
    add_custom_target(ae_benchmarks DEPENDS ${ae_qwen_benchmarks} ae_flash_eval ae_flash_attention ae_qwen_holdout)
    install(TARGETS ${ae_qwen_benchmarks}
      RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT Benchmarks EXCLUDE_FROM_ALL)
    # Keep benchmark installs compatible with partial builds.
    install(TARGETS ae_flash_eval ae_flash_attention ae_qwen_holdout
      RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT Benchmarks OPTIONAL EXCLUDE_FROM_ALL)
  endif()
  if(AE_CUDA AND AE_REPLAY_DIR)
    add_executable(ae_replay_test tests/replay.cpp)
    target_link_libraries(ae_replay_test PRIVATE ae_core)
    add_test(NAME qwen4_replay COMMAND ae_replay_test "${AE_REPLAY_DIR}")
    set_tests_properties(qwen4_replay PROPERTIES RUN_SERIAL ON)
  endif()
  set(AE_QWEN4_GGUF "" CACHE FILEPATH "Optional local first shard for real weight tests")
  add_executable(ae_container_test tests/container.cpp)
  target_link_libraries(ae_container_test PRIVATE ae_core)
  add_test(NAME container COMMAND ae_container_test)
  add_executable(ae_weight_reads_test tests/weight_reads.cpp)
  target_link_libraries(ae_weight_reads_test PRIVATE ae_core)
  add_test(NAME weight_reads COMMAND ae_weight_reads_test)
  if(AE_QWEN4_GGUF)
    add_executable(ae_cpu_experts_test tests/cpu_experts.cpp)
    target_link_libraries(ae_cpu_experts_test PRIVATE ae_core)
    add_test(NAME cpu_experts COMMAND ae_cpu_experts_test "${AE_QWEN4_GGUF}")
    add_executable(ae_tokenizer_test tests/qwen_text.cpp)
    target_link_libraries(ae_tokenizer_test PRIVATE ae_core)
    add_test(NAME tokenizer COMMAND ae_tokenizer_test "${AE_QWEN4_GGUF}")
    if(AE_CUDA)
      add_executable(ae_mtp_test tests/mtp.cpp)
      target_link_libraries(ae_mtp_test PRIVATE ae_core)
      add_test(NAME mtp COMMAND ae_mtp_test "${AE_QWEN4_GGUF}")
      foreach(name IN ITEMS matvec batch)
        add_executable(ae_${name}_test tests/${name}.cu)
        set_target_properties(ae_${name}_test PROPERTIES CUDA_STANDARD 20)
        target_link_libraries(ae_${name}_test PRIVATE ae_core)
        add_test(NAME ${name} COMMAND ae_${name}_test "${AE_QWEN4_GGUF}")
      endforeach()
    endif()
  endif()
endif()

# Only the public, host-side surface goes into the SDK.
set(ae_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/AntiEntropy")
configure_package_config_file(cmake/AntiEntropyConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/AntiEntropyConfig.cmake" INSTALL_DESTINATION "${ae_config_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/AntiEntropyConfigVersion.cmake"
  COMPATIBILITY ExactVersion)
install(TARGETS ae RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(TARGETS ae_core EXPORT AntiEntropyTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(EXPORT AntiEntropyTargets NAMESPACE AntiEntropy:: DESTINATION "${ae_config_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/AntiEntropyConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/AntiEntropyConfigVersion.cmake" DESTINATION "${ae_config_dir}")
install(FILES include/anti_entropy/engine.hpp DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/anti_entropy")
foreach(header IN ITEMS
    core/resources
    codec/policy codec/kv codec/expert_demand codec/transfer_mode
    model/container model/qwen_text model/vision_grid
    planner/inspect planner/stage_profile
    execution/ranked execution/sampling execution/draft_confidence execution/qwen execution/engine
    flash/runtime flash/profile)
  get_filename_component(category "${header}" DIRECTORY)
  install(FILES "src/${header}.hpp" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/anti_entropy/${category}")
endforeach()
install(FILES src/flash/grids.hpp DESTINATION "${CMAKE_INSTALL_DOCDIR}/third_party")
install(FILES tests/flash_document.txt DESTINATION "${CMAKE_INSTALL_DOCDIR}/tests")
install(FILES LICENSE README.md THIRD_PARTY_NOTICES.md DESTINATION "${CMAKE_INSTALL_DOCDIR}")
install(FILES CONTRIBUTING.md DEVELOPMENT.md AGENTS.md DESTINATION "${CMAKE_INSTALL_DOCDIR}" OPTIONAL)
install(DIRECTORY docs DESTINATION "${CMAKE_INSTALL_DOCDIR}" FILES_MATCHING
  PATTERN "*.md" PATTERN "*.html" PATTERN "internal" EXCLUDE)
install(DIRECTORY studio DESTINATION "${CMAKE_INSTALL_DOCDIR}" FILES_MATCHING PATTERN "*.html" PATTERN "*.css" PATTERN "*.js")
install(DIRECTORY examples protocol DESTINATION "${CMAKE_INSTALL_DOCDIR}"
  FILES_MATCHING PATTERN "*.json" PATTERN "*.md" PATTERN "*.cpp" PATTERN "CMakeLists.txt")
install(DIRECTORY tools DESTINATION "${CMAKE_INSTALL_DOCDIR}"
  FILES_MATCHING PATTERN "*.py" PATTERN "*.md" PATTERN "*.ps1"
  PATTERN "__pycache__" EXCLUDE PATTERN "install.ps1" EXCLUDE PATTERN "start-studio.ps1" EXCLUDE)
install(FILES tools/fixtures/preview-v1.json DESTINATION "${CMAKE_INSTALL_DOCDIR}/tools/fixtures")
