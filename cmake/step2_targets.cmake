# Step 2 GPU Piece Scanner targets (owned by cuda-kernels)

add_library(bmn_step2_kernel STATIC
    src/step2/step2_kernel.cu
)
target_include_directories(bmn_step2_kernel PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(bmn_step2_kernel PRIVATE
    BMN_STEP2_MAXRREG=${BMN_STEP2_MAXRREG}
)
target_link_libraries(bmn_step2_kernel PUBLIC
    CUDA::cudart_static
)
bmn_apply_cuda32_step2_flags(bmn_step2_kernel)

add_executable(step2_scanner
    src/step2/scanner_host.cpp
)
target_include_directories(step2_scanner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(step2_scanner PRIVATE
    bmn_step2_kernel
    bmn_watchdog
    bmn_zstd_io
    CUDA::cudart_static
)
bmn_apply_host_flags(step2_scanner)

# Step 3c GPU 52-Card Verifier static library (linked by Step 3 solver & tests)
add_library(bmn_step3_verify STATIC
    src/step3/step3_verify.cu
)
target_include_directories(bmn_step3_verify PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_step3_verify PUBLIC
    bmn_watchdog
    CUDA::cudart_static
)
bmn_apply_cuda64_flags(bmn_step3_verify)

add_executable(test_step2_cuda
    tests/test_step2_cuda.cu
)
target_include_directories(test_step2_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/step2
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(test_step2_cuda PRIVATE
    bmn_step2_kernel
    bmn_step3_verify
    bmn_ref_sim
    bmn_watchdog
    bmn_zstd_io
    CUDA::cudart_static
)
bmn_apply_cuda64_flags(test_step2_cuda)

# Wave 5 Track 5A: 64-bit L=30..40 m=2 GPU piece walker
add_executable(step2_walk64
    src/step2/step2_walk64.cu
)
target_include_directories(step2_walk64 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(step2_walk64 PRIVATE
    bmn_watchdog
    bmn_zstd_io
    CUDA::cudart_static
)
bmn_apply_cuda64_flags(step2_walk64)

# Wave 5 Track 5B: In-kernel RTX 4060 Parallel Simulated Annealing (26/26)
add_library(bmn_sa_kernel STATIC
    src/step3/sa_hunter_kernel.cu
)
target_include_directories(bmn_sa_kernel PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_sa_kernel PUBLIC
    CUDA::cudart_static
)
bmn_apply_cuda64_flags(bmn_sa_kernel)

add_executable(bmn_sa_hunter
    src/step3/sa_hunter_main.cpp
)
target_include_directories(bmn_sa_hunter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_sa_hunter PRIVATE
    bmn_sa_kernel
    bmn_ref_sim
    bmn_watchdog
    bmn_zstd_io
    CUDA::cudart_static
)
bmn_apply_host_flags(bmn_sa_hunter)

# Wave 9: GPU Exact Distance-2 & Distance-3 Multi-Swap Elite Neighborhood Scanner
add_library(bmn_nbhd_kernel STATIC
    src/step3/nbhd_scanner.cu
)
target_include_directories(bmn_nbhd_kernel PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_nbhd_kernel PUBLIC
    CUDA::cudart_static
)
bmn_apply_cuda64_flags(bmn_nbhd_kernel)

add_executable(bmn_nbhd_scanner
    src/step3/nbhd_scanner_main.cpp
)
target_include_directories(bmn_nbhd_scanner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_nbhd_scanner PRIVATE
    bmn_nbhd_kernel
    bmn_ref_sim
    bmn_watchdog
    bmn_zstd_io
    CUDA::cudart_static
)
bmn_apply_host_flags(bmn_nbhd_scanner)

# Wave 12 Rank #1: Q=8 GPU Streamer + 6-P-Core S_8 Collision-Free Prev Spine Hunter
set(BMN_SPINE_MAXRREG "40" CACHE STRING "NVCC maxrregcount for Wave 12 spine kernel (40 primary, 48 fallback)")
add_library(bmn_spine_kernel STATIC
    src/step3/spine_kernel.cu
)
target_include_directories(bmn_spine_kernel PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/step3
)
target_compile_definitions(bmn_spine_kernel PUBLIC
    BMN_SPINE_MAXRREG=${BMN_SPINE_MAXRREG}
)
target_link_libraries(bmn_spine_kernel PUBLIC
    CUDA::cudart_static
)
bmn_apply_cuda_flags(bmn_spine_kernel ${BMN_SPINE_MAXRREG})

add_executable(bmn_spine_hunter
    src/step3/spine_hunter_main.cpp
)
target_include_directories(bmn_spine_hunter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/step3
)
target_link_libraries(bmn_spine_hunter PRIVATE
    bmn_spine_kernel
    bmn_spine_harvester
    bmn_final_verify_lib
    bmn_ref_sim
    bmn_watchdog
    bmn_zstd_io
    CUDA::cudart_static
)
bmn_apply_host_flags(bmn_spine_hunter)
