# Step 1 CUDA verification targets (owned by cuda-kernels)

add_library(bmn_cuda_verify STATIC
    src/step1/cuda_verify.cu
)
target_include_directories(bmn_cuda_verify PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_cuda_verify PUBLIC
    bmn_watchdog
    CUDA::cudart_static
)
bmn_apply_cuda64_flags(bmn_cuda_verify)

add_executable(test_engine_cuda
    tests/test_engine_cuda.cu
)
target_include_directories(test_engine_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(test_engine_cuda PRIVATE
    bmn_cuda_verify
    bmn_ref_sim
    bmn_watchdog
    CUDA::cudart_static
)
bmn_apply_cuda64_flags(test_engine_cuda)
