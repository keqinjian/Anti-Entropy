cmake_minimum_required(VERSION 3.24)
project(BunnyPersonalSearch LANGUAGES CXX)

find_path(AE_JSON_INCLUDE nlohmann/json.hpp HINTS "${AE_DEPS}" REQUIRED)
add_executable(propose propose.cpp)
target_compile_features(propose PRIVATE cxx_std_20)
target_include_directories(propose SYSTEM PRIVATE "${AE_JSON_INCLUDE}")

set(BUNNY_NEW_TOKENS 0 CACHE STRING "Typical uncached tokens per turn (0 uses the scenario default)")
string(LENGTH "${BUNNY_NEW_TOKENS}" digits)
if(NOT BUNNY_NEW_TOKENS MATCHES "^(0|[1-9][0-9]*)$" OR digits GREATER 9)
  message(FATAL_ERROR "Expected 0 or a positive token count of up to 9 digits")
endif()
target_compile_definitions(propose PRIVATE BUNNY_NEW_TOKENS=${BUNNY_NEW_TOKENS})
