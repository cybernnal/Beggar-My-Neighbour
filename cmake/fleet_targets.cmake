# Portable Zero-Install Multi-Arch Fleet Targets (bmn_bench & bmn_hunter)
# Isolated /MT + CUDA_RUNTIME_LIBRARY Static:
#   - ZERO vcruntime/msvcp/cudart/nvml DLL dependencies (OS KERNEL32.dll only)
#   - NO /arch:AVX2 (safe startup CPUID ISA guard on pre-AVX2 CPUs)
#   - Multi-arch fatbin: sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120 + compute_120 PTX
#   - ZERO --use_fast_math / /fp:fast; ZERO -lineinfo in Release; ZERO lmem spills

add_library(bmn_bench_kernel STATIC
    src/bench/bench_kernel.cu
)
target_include_directories(bmn_bench_kernel PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/bench
)
target_compile_definitions(bmn_bench_kernel PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
)
set_target_properties(bmn_bench_kernel PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_EXTENSIONS OFF
    CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90-real;100-real;120"
    CUDA_RUNTIME_LIBRARY "Static"
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
)
target_compile_options(bmn_bench_kernel PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3;-Xptxas;-v,-dlcm=ca;-Xcompiler=/O2,/W4,/EHsc>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-lineinfo;-Xptxas;-O3,-v,-dlcm=ca;-Xcompiler=/Od,/Z7,/W4,/EHsc>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:-O3;-lineinfo;-Xptxas;-v,-dlcm=ca;-Xcompiler=/O2,/Z7,/W4,/EHsc>
)

add_executable(bmn_bench
    src/bench/bench_main.cpp
    src/core/spine_harvester.cpp
    src/core/prev_operator.cpp
    src/core/ref_sim.cpp
)
target_include_directories(bmn_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/bench
)
target_compile_definitions(bmn_bench PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
)
set_target_properties(bmn_bench PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY "Static"
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
)
if(MSVC)
    target_compile_options(bmn_bench PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /GL /W4 /EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:/Od /Z7 /W4 /EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:RelWithDebInfo>>:/O2 /Z7 /W4 /EHsc>
    )
    target_link_options(bmn_bench PRIVATE
        $<$<CONFIG:Release>:/LTCG>
    )
endif()
target_link_libraries(bmn_bench PRIVATE
    bmn_bench_kernel
    CUDA::cudart_static
)
bmn_apply_win_metadata(bmn_bench "Beggar-My-Neighbour (BMN) GPU/CPU Benchmark" "bmn_bench.exe")

add_executable(bmn_hunter
    src/hunter/hunter_main.cpp
    src/core/spine_harvester.cpp
    src/core/prev_operator.cpp
    src/core/ref_sim.cpp
)
target_include_directories(bmn_hunter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/bench
    ${CMAKE_CURRENT_SOURCE_DIR}/src/hunter
)
target_compile_definitions(bmn_hunter PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
)
set_target_properties(bmn_hunter PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY "Static"
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
)
if(MSVC)
    target_compile_options(bmn_hunter PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /GL /W4 /EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:/Od /Z7 /W4 /EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:RelWithDebInfo>>:/O2 /Z7 /W4 /EHsc>
    )
    target_link_options(bmn_hunter PRIVATE
        $<$<CONFIG:Release>:/LTCG>
    )
endif()
target_link_libraries(bmn_hunter PRIVATE
    bmn_bench_kernel
    CUDA::cudart_static
)
bmn_apply_win_metadata(bmn_hunter "Beggar-My-Neighbour (BMN) World-Record Hunter" "bmn_hunter.exe")
