# Step 4 Independent CPU + ref_sim Final Verification targets

add_library(bmn_final_verify_lib STATIC
    src/step4/final_verify.cpp
)
target_include_directories(bmn_final_verify_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_final_verify_lib PUBLIC
    bmn_watchdog
    bmn_ref_sim
    bmn_solver_core
)
bmn_apply_host_flags(bmn_final_verify_lib)

add_executable(bmn_final_verify
    src/step4/final_verify_main.cpp
)
target_include_directories(bmn_final_verify PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(bmn_final_verify PRIVATE
    bmn_final_verify_lib
)
bmn_apply_host_flags(bmn_final_verify)
