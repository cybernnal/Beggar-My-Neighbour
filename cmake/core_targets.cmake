# Active Core Engines, Verifiers & Unit Tests

add_library(bmn_watchdog STATIC src/core/watchdog.cpp)
target_include_directories(bmn_watchdog PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_watchdog PUBLIC CUDA::cudart_static CUDA::nvml)
if(MSVC)
    target_link_libraries(bmn_watchdog PUBLIC delayimp.lib)
    target_link_options(bmn_watchdog INTERFACE /DELAYLOAD:nvml.dll)
endif()
bmn_apply_host_flags(bmn_watchdog)

add_library(bmn_zstd_io STATIC src/core/zstd_io.cpp)
target_include_directories(bmn_zstd_io PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_zstd_io PUBLIC bmn_watchdog libzstd_static)
bmn_apply_host_flags(bmn_zstd_io)

add_library(bmn_ref_sim STATIC src/core/ref_sim.cpp)
target_include_directories(bmn_ref_sim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
bmn_apply_host_flags(bmn_ref_sim)

add_library(bmn_cuda_verify STATIC src/core/cuda_verify.cu)
target_include_directories(bmn_cuda_verify PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_cuda_verify PUBLIC bmn_watchdog CUDA::cudart_static)
bmn_apply_cuda64_flags(bmn_cuda_verify)

add_library(bmn_prev_core STATIC src/core/prev_operator.cpp)
target_include_directories(bmn_prev_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_prev_core PUBLIC bmn_ref_sim)
bmn_apply_host_flags(bmn_prev_core)

add_library(bmn_spine_harvester STATIC src/core/spine_harvester.cpp)
target_include_directories(bmn_spine_harvester PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_spine_harvester PUBLIC bmn_prev_core bmn_ref_sim)
bmn_apply_host_flags(bmn_spine_harvester)

add_library(bmn_final_verify_lib STATIC src/core/final_verify.cpp)
target_include_directories(bmn_final_verify_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_final_verify_lib PUBLIC bmn_watchdog bmn_ref_sim bmn_prev_core)
bmn_apply_host_flags(bmn_final_verify_lib)

add_executable(bmn_final_verify src/core/final_verify_main.cpp)
target_include_directories(bmn_final_verify PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_final_verify PRIVATE bmn_final_verify_lib)
bmn_apply_host_flags(bmn_final_verify)
bmn_apply_win_metadata(bmn_final_verify "Beggar-My-Neighbour (BMN) Independent Deal Verifier" "bmn_final_verify.exe")

# Active Unit Tests
add_executable(test_watchdog tests/test_watchdog.cpp)
target_include_directories(test_watchdog PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test_watchdog PRIVATE bmn_watchdog bmn_zstd_io)
bmn_apply_host_flags(test_watchdog)

add_executable(test_engine_cpu tests/test_engine_cpu.cpp)
target_include_directories(test_engine_cpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(test_engine_cpu PRIVATE bmn_ref_sim)
bmn_apply_host_flags(test_engine_cpu)

add_executable(test_engine_cuda tests/test_engine_cuda.cu)
target_include_directories(test_engine_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(test_engine_cuda PRIVATE bmn_cuda_verify bmn_ref_sim bmn_watchdog CUDA::cudart_static)
bmn_apply_cuda64_flags(test_engine_cuda)

add_executable(test_spine_harvester tests/test_spine_harvester.cpp)
target_include_directories(test_spine_harvester PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
    ${CMAKE_CURRENT_SOURCE_DIR}/src/research/legacy
)
target_link_libraries(test_spine_harvester PRIVATE
    bmn_spine_harvester
    bmn_final_verify_lib
    bmn_watchdog
)
bmn_apply_host_flags(test_spine_harvester)

add_executable(test_hunter_cycle
    tests/test_hunter_cycle.cpp
    src/core/ref_sim.cpp
)
target_include_directories(test_hunter_cycle PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/bench
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hunter
)
target_compile_definitions(test_hunter_cycle PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
)
set_target_properties(test_hunter_cycle PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
)
if(MSVC)
    target_compile_options(test_hunter_cycle PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /W4 /EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:/Od /Z7 /W4 /EHsc>
    )
endif()
