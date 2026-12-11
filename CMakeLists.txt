cmake_minimum_required(VERSION 3.25)
cmake_policy(SET CMP0141 NEW)
set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded")
project(bmn_record_hunter LANGUAGES CXX CUDA)

option(BMN_BUILD_RESEARCH "Build legacy exploratory BMN research targets" OFF)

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

include(cmake/core_targets.cmake)
include(cmake/fleet_targets.cmake)

if(BMN_BUILD_RESEARCH)
    include(cmake/research_targets.cmake)
endif()
