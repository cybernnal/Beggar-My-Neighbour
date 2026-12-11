# Wave 13: Standalone Zero-Install Multi-Arch Friend Benchmark Kit (bmn_bench)
# Isolated /MT + CUDA_RUNTIME_LIBRARY Static targets:
#   - ZERO vcruntime/msvcp/cudart/nvml DLL dependencies (OS KERNEL32.dll only)
#   - NO /arch:AVX2 (safe startup CPUID ISA check on pre-AVX2 CPUs)
#   - Multi-arch fatbin: sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120 + compute_120 PTX
#   - ZERO --use_fast_math / /fp:fast; ZERO lmem spills at -maxrregcount=40

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bench/bench_kernel.cu")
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
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3;-Xptxas;-v,-dlcm=ca;-maxrregcount=40;-Xcompiler=/O2,/W4,/EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-lineinfo;-Xptxas;-O3,-v,-dlcm=ca;-maxrregcount=40;-Xcompiler=/Od,/Z7,/W4,/EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:-O3;-lineinfo;-Xptxas;-v,-dlcm=ca;-maxrregcount=40;-Xcompiler=/O2,/Z7,/W4,/EHsc>
    )
endif()

if(TARGET bmn_bench_kernel AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bench/bench_main.cpp")
    add_executable(bmn_bench
        src/bench/bench_main.cpp
        src/step3/spine_harvester.cpp
        src/step3/prev_operator.cpp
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
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /W4 /EHsc>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:/Od /Z7 /W4 /EHsc>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:RelWithDebInfo>>:/O2 /Z7 /W4 /EHsc>
        )
    endif()
    target_link_libraries(bmn_bench PRIVATE
        bmn_bench_kernel
        CUDA::cudart_static
    )
endif()

if(TARGET bmn_bench_kernel AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/hunter/hunter_main.cpp")
    add_executable(bmn_hunter
        src/hunter/hunter_main.cpp
        src/step3/spine_harvester.cpp
        src/step3/prev_operator.cpp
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
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /W4 /EHsc>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:/Od /Z7 /W4 /EHsc>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:RelWithDebInfo>>:/O2 /Z7 /W4 /EHsc>
        )
    endif()
    target_link_libraries(bmn_hunter PRIVATE
        bmn_bench_kernel
        CUDA::cudart_static
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hunter_cycle.cpp")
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
endif()
