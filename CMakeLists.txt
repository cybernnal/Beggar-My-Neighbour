cmake_minimum_required(VERSION 3.25)
cmake_policy(SET CMP0141 NEW)
set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded")
project(bmn_record_hunter LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_ARCHITECTURES 89)

find_package(CUDAToolkit REQUIRED)

include(FetchContent)
include(cmake/compiler_flags.cmake)

# Fetch facebook/zstd (static library only; uses local cached tarball if present)
set(ZSTD_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_STATIC ON CACHE BOOL "" FORCE)
set(ZSTD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ZSTD_LEGACY_SUPPORT OFF CACHE BOOL "" FORCE)
set(BMN_ZSTD_LOCAL_TAR "${CMAKE_CURRENT_SOURCE_DIR}/build/_deps/zstd-1.5.7.tar.gz")
if(EXISTS "${BMN_ZSTD_LOCAL_TAR}")
    set(BMN_ZSTD_URL "${BMN_ZSTD_LOCAL_TAR}")
else()
    set(BMN_ZSTD_URL "https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz")
endif()
FetchContent_Declare(
    zstd
    URL "${BMN_ZSTD_URL}"
    URL_HASH SHA256=eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3
    SOURCE_SUBDIR build/cmake
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(zstd)

# Core watchdog library (Path B laptop safety guardrails)
add_library(bmn_watchdog STATIC
    src/core/watchdog.cpp
)
target_include_directories(bmn_watchdog PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_watchdog PUBLIC
    CUDA::cudart_static
    CUDA::nvml
)
bmn_apply_host_flags(bmn_watchdog)

# Atomic write+rename + zstd (levels 3-6) I/O library for Step 2/3 catalogs & checkpoints
add_library(bmn_zstd_io STATIC
    src/core/zstd_io.cpp
)
target_include_directories(bmn_zstd_io PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_zstd_io PUBLIC
    bmn_watchdog
    libzstd_static
)
bmn_apply_host_flags(bmn_zstd_io)

# Step 0 preflight CUDA executable (SM 8.9 smoke kernel + full guardrail check)
add_executable(bmn_preflight
    src/step0/preflight_main.cu
)
target_include_directories(bmn_preflight PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_preflight PRIVATE
    bmn_watchdog
    CUDA::cudart_static
)
bmn_apply_cuda64_flags(bmn_preflight)

# Step 0 watchdog unit tests
add_executable(test_watchdog
    tests/test_watchdog.cpp
)
target_include_directories(test_watchdog PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(test_watchdog PRIVATE
    bmn_watchdog
    bmn_zstd_io
)
bmn_apply_host_flags(test_watchdog)

# Optional modular target files for Steps 1-4 (owned by respective engineers)
foreach(step_cmake
    cmake/step1_targets.cmake
    cmake/step2_targets.cmake
    cmake/step3_targets.cmake
    cmake/step4_targets.cmake
    cmake/bench_targets.cmake
)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${step_cmake}")
        include("${CMAKE_CURRENT_SOURCE_DIR}/${step_cmake}")
    endif()
endforeach()
