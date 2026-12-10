# Step 1 Core CPU Engine & Reference Simulator targets

add_library(bmn_ref_sim STATIC
    src/core/ref_sim.cpp
)
target_include_directories(bmn_ref_sim PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
bmn_apply_host_flags(bmn_ref_sim)

add_executable(test_engine_cpu
    tests/test_engine_cpu.cpp
)
target_include_directories(test_engine_cpu PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(test_engine_cpu PRIVATE
    bmn_ref_sim
)
bmn_apply_host_flags(test_engine_cpu)

# Hook for Step 1 CUDA targets owned by @cuda-kernels
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/step1_cuda_targets.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/step1_cuda_targets.cmake")
endif()
