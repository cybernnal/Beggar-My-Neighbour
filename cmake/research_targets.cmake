# Legacy Exploratory BMN Research Targets (gated by -DBMN_BUILD_RESEARCH=ON)

add_executable(bmn_preflight src/research/preflight_main.cu)
target_include_directories(bmn_preflight PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_preflight PRIVATE bmn_watchdog CUDA::cudart_static)
bmn_apply_cuda64_flags(bmn_preflight)

# Modular J- Flywheel & Fuse Piece Scanners (src/research/fuse_scan/)
add_library(bmn_step2_kernel STATIC src/research/fuse_scan/step2_kernel.cu)
target_include_directories(bmn_step2_kernel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(bmn_step2_kernel PRIVATE BMN_STEP2_MAXRREG=${BMN_STEP2_MAXRREG})
target_link_libraries(bmn_step2_kernel PUBLIC CUDA::cudart_static)
bmn_apply_cuda32_step2_flags(bmn_step2_kernel)

add_executable(step2_scanner src/research/fuse_scan/scanner_host.cpp)
target_include_directories(step2_scanner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(step2_scanner PRIVATE bmn_step2_kernel bmn_watchdog bmn_zstd_io CUDA::cudart_static)
bmn_apply_host_flags(step2_scanner)

add_executable(step2_walk64 src/research/fuse_scan/step2_walk64.cu)
target_include_directories(step2_walk64 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(step2_walk64 PRIVATE bmn_watchdog bmn_zstd_io CUDA::cudart_static)
bmn_apply_cuda64_flags(step2_walk64)

# Legacy Batch Verifier, Stitchers, SA, Neighborhood & Early Spine Prototypes
add_library(bmn_step3_verify STATIC src/research/legacy/step3_verify.cu)
target_include_directories(bmn_step3_verify PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_step3_verify PUBLIC bmn_watchdog CUDA::cudart_static)
bmn_apply_cuda64_flags(bmn_step3_verify)

add_executable(test_step2_cuda tests/test_step2_cuda.cu)
target_include_directories(test_step2_cuda PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/research/fuse_scan
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(test_step2_cuda PRIVATE
    bmn_step2_kernel bmn_step3_verify bmn_ref_sim bmn_watchdog bmn_zstd_io CUDA::cudart_static
)
bmn_apply_cuda64_flags(test_step2_cuda)

add_library(bmn_solver_core STATIC
    src/research/fuse_scan/reverse_piece.cpp
    src/research/legacy/stitcher.cpp
    src/research/legacy/stitcher_m3.cpp
    src/research/legacy/beam_solver.cpp
)
target_include_directories(bmn_solver_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_solver_core PUBLIC bmn_prev_core bmn_watchdog bmn_ref_sim)
bmn_apply_host_flags(bmn_solver_core)

add_executable(test_prev_stitch tests/test_prev_stitch.cpp)
target_include_directories(test_prev_stitch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(test_prev_stitch PRIVATE bmn_solver_core bmn_final_verify_lib bmn_zstd_io)
bmn_apply_host_flags(test_prev_stitch)

add_executable(bmn_record_hunter src/research/legacy/record_hunter_main.cpp)
target_include_directories(bmn_record_hunter PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_record_hunter PRIVATE bmn_solver_core bmn_final_verify_lib bmn_zstd_io)
bmn_apply_host_flags(bmn_record_hunter)

add_executable(bmn_gpu_hunt src/research/legacy/gpu_hunt_main.cpp)
target_include_directories(bmn_gpu_hunt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_gpu_hunt PRIVATE
    bmn_solver_core bmn_final_verify_lib bmn_step3_verify bmn_zstd_io CUDA::cudart_static
)
bmn_apply_host_flags(bmn_gpu_hunt)

add_executable(bmn_peak_booster src/research/legacy/peak_booster_main.cpp)
target_include_directories(bmn_peak_booster PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_peak_booster PRIVATE
    bmn_solver_core bmn_final_verify_lib bmn_ref_sim bmn_watchdog bmn_zstd_io
)
bmn_apply_host_flags(bmn_peak_booster)

add_executable(bmn_prev_builder src/research/legacy/prev_builder_main.cpp)
target_include_directories(bmn_prev_builder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_prev_builder PRIVATE
    bmn_solver_core bmn_final_verify_lib bmn_ref_sim bmn_watchdog bmn_zstd_io
)
bmn_apply_host_flags(bmn_prev_builder)

add_library(bmn_sa_kernel STATIC src/research/legacy/sa_hunter_kernel.cu)
target_include_directories(bmn_sa_kernel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_sa_kernel PUBLIC CUDA::cudart_static)
bmn_apply_cuda64_flags(bmn_sa_kernel)

add_executable(bmn_sa_hunter src/research/legacy/sa_hunter_main.cpp)
target_include_directories(bmn_sa_hunter PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_sa_hunter PRIVATE bmn_sa_kernel bmn_ref_sim bmn_watchdog bmn_zstd_io CUDA::cudart_static)
bmn_apply_host_flags(bmn_sa_hunter)

add_library(bmn_nbhd_kernel STATIC src/research/legacy/nbhd_scanner.cu)
target_include_directories(bmn_nbhd_kernel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_nbhd_kernel PUBLIC CUDA::cudart_static)
bmn_apply_cuda64_flags(bmn_nbhd_kernel)

add_executable(bmn_nbhd_scanner src/research/legacy/nbhd_scanner_main.cpp)
target_include_directories(bmn_nbhd_scanner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bmn_nbhd_scanner PRIVATE bmn_nbhd_kernel bmn_ref_sim bmn_watchdog bmn_zstd_io CUDA::cudart_static)
bmn_apply_host_flags(bmn_nbhd_scanner)

set(BMN_SPINE_MAXRREG "40" CACHE STRING "NVCC maxrregcount for legacy spine kernel (40 primary, 48 fallback)")
add_library(bmn_spine_kernel STATIC src/research/legacy/spine_kernel.cu)
target_include_directories(bmn_spine_kernel PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/research/legacy
)
target_compile_definitions(bmn_spine_kernel PUBLIC BMN_SPINE_MAXRREG=${BMN_SPINE_MAXRREG})
target_link_libraries(bmn_spine_kernel PUBLIC CUDA::cudart_static)
bmn_apply_cuda_flags(bmn_spine_kernel ${BMN_SPINE_MAXRREG})

add_executable(bmn_spine_hunter src/research/legacy/spine_hunter_main.cpp)
target_include_directories(bmn_spine_hunter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/research/legacy
)
target_link_libraries(bmn_spine_hunter PRIVATE
    bmn_spine_kernel bmn_spine_harvester bmn_final_verify_lib bmn_ref_sim bmn_watchdog bmn_zstd_io CUDA::cudart_static
)
bmn_apply_host_flags(bmn_spine_hunter)
