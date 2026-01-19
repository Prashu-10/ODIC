cmake_minimum_required(VERSION 3.16)
project(alexnet_int8_lowmem LANGUAGES C CXX)

# ─────────────────────────────────────────────────────────────────────────────
# Build config
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ALN_BUILD_APPS  "Build apps/* executables" ON)
option(ALN_BUILD_TESTS "Build tests/* executables" ON)
option(ALN_USE_NEON    "Enable NEON kernels when available" OFF)

if (MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Library sources
# NOTE: For a prototype, GLOB_RECURSE keeps CMakeLists short.
# If you prefer, we can replace this with explicit file lists later.
file(GLOB_RECURSE ALN_SRC
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc"
)

# If you placed reference kernel .cc under include/kernels/reference/
# (as per your tree), include them too:
file(GLOB_RECURSE ALN_KERNELS_IN_INCLUDE
  "${CMAKE_CURRENT_SOURCE_DIR}/include/kernels/reference/*.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/kernels/neon/*.cc"
)
list(APPEND ALN_SRC ${ALN_KERNELS_IN_INCLUDE})

add_library(aln STATIC ${ALN_SRC})

target_include_directories(aln PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}"   # so apps can include "apps/..../args.h"
)

if (ALN_USE_NEON)
  target_compile_definitions(aln PUBLIC ALN_USE_NEON=1)
else()
  target_compile_definitions(aln PUBLIC ALN_USE_NEON=0)
endif()

# Some platforms need math for expf etc.
if (UNIX AND NOT APPLE)
  target_link_libraries(aln PUBLIC m)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Apps
if (ALN_BUILD_APPS)
  add_executable(alexnet_run
    apps/alexnet_run/main.cc
  )
  target_link_libraries(alexnet_run PRIVATE aln)

  add_executable(alexnet_trace
    apps/alexnet_trace/main.cc
  )
  target_link_libraries(alexnet_trace PRIVATE aln)

  add_executable(alexnet_bench
    apps/alexnet_bench/main.cc
    apps/alexnet_bench/bench_utils.cc
  )
  target_link_libraries(alexnet_bench PRIVATE aln)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Tests (no gtest; simple ASSERT macro tests)
if (ALN_BUILD_TESTS)
  enable_testing()

  add_executable(test_planner tests/test_planner.cc)
  target_link_libraries(test_planner PRIVATE aln)
  add_test(NAME test_planner COMMAND test_planner)

  add_executable(test_conv_int8 tests/test_conv_int8.cc)
  target_link_libraries(test_conv_int8 PRIVATE aln)
  add_test(NAME test_conv_int8 COMMAND test_conv_int8)

  add_executable(test_alexnet_top1 tests/test_alexnet_top1.cc)
  target_link_libraries(test_alexnet_top1 PRIVATE aln)
  add_test(NAME test_alexnet_top1 COMMAND test_alexnet_top1)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Helpful output paths (optional)
set_target_properties(aln PROPERTIES
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
if (ALN_BUILD_APPS)
  set_target_properties(alexnet_run alexnet_trace alexnet_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
if (ALN_BUILD_TESTS)
  set_target_properties(test_planner test_conv_int8 test_alexnet_top1 PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()

