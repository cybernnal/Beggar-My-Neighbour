# Step 2b (f^{-1}) & Step 3 Host P-Core Stitcher / Prev Beam Solver targets

add_library(bmn_solver_core STATIC
    src/step3/prev_operator.cpp
    src/step2/reverse_piece.cpp
    src/step3/stitcher.cpp
    src/step3/stitcher_m3.cpp
    src/step3/beam_solver.cpp
)
target_include_directories(bmn_solver_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_solver_core PUBLIC
    bmn_watchdog
    bmn_ref_sim
)
bmn_apply_host_flags(bmn_solver_core)

add_executable(test_prev_stitch
    tests/test_prev_stitch.cpp
)
target_include_directories(test_prev_stitch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(test_prev_stitch PRIVATE
    bmn_solver_core
    bmn_final_verify_lib
    bmn_zstd_io
)
bmn_apply_host_flags(test_prev_stitch)

add_executable(bmn_record_hunter
    src/step3/record_hunter_main.cpp
)
target_include_directories(bmn_record_hunter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_record_hunter PRIVATE
    bmn_solver_core
    bmn_final_verify_lib
    bmn_zstd_io
)
bmn_apply_host_flags(bmn_record_hunter)

if(TARGET bmn_step3_verify)
    add_executable(bmn_gpu_hunt
        src/step3/gpu_hunt_main.cpp
    )
    target_include_directories(bmn_gpu_hunt PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(bmn_gpu_hunt PRIVATE
        bmn_solver_core
        bmn_final_verify_lib
        bmn_step3_verify
        bmn_zstd_io
        CUDA::cudart_static
    )
    bmn_apply_host_flags(bmn_gpu_hunt)
endif()

add_executable(bmn_peak_booster
    src/step3/peak_booster_main.cpp
)
target_include_directories(bmn_peak_booster PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_peak_booster PRIVATE
    bmn_solver_core
    bmn_final_verify_lib
    bmn_ref_sim
    bmn_watchdog
    bmn_zstd_io
)
bmn_apply_host_flags(bmn_peak_booster)

add_executable(bmn_prev_builder
    src/step3/prev_builder_main.cpp
)
target_include_directories(bmn_prev_builder PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_prev_builder PRIVATE
    bmn_solver_core
    bmn_final_verify_lib
    bmn_ref_sim
    bmn_watchdog
    bmn_zstd_io
)
bmn_apply_host_flags(bmn_prev_builder)

add_library(bmn_spine_harvester STATIC
    src/step3/spine_harvester.cpp
)
target_include_directories(bmn_spine_harvester PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_spine_harvester PUBLIC
    bmn_solver_core
)
bmn_apply_host_flags(bmn_spine_harvester)

add_executable(test_spine_harvester
    tests/test_spine_harvester.cpp
)
target_include_directories(test_spine_harvester PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
    ${CMAKE_CURRENT_SOURCE_DIR}/src/step3
)
target_link_libraries(test_spine_harvester PRIVATE
    bmn_spine_harvester
    bmn_solver_core
    bmn_final_verify_lib
    bmn_watchdog
)
bmn_apply_host_flags(test_spine_harvester)
