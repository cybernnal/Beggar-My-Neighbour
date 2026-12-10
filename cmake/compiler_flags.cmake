# BMN Compiler & Linker Flags (Path B: Windows MSVC + CUDA 13.5 SM 8.9)
# Strict policy: NEVER use --use_fast_math or /fp:fast.

set(BMN_STEP2_MAXRREG "40" CACHE STRING "NVCC maxrregcount for Step 2 32-bit kernels (40 primary, 48 fallback)")
set_property(CACHE BMN_STEP2_MAXRREG PROPERTY STRINGS "40" "48")

function(bmn_apply_host_flags target)
    target_compile_features(${target} PUBLIC cxx_std_17)
    target_compile_definitions(${target} PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
    if(MSVC)
        target_compile_options(${target} PRIVATE
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2 /arch:AVX2 /GL /W4 /EHsc>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:/Od /Z7 /W4 /EHsc>
            $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:RelWithDebInfo>>:/O2 /Z7 /arch:AVX2 /W4 /EHsc>
        )
        target_link_options(${target} PRIVATE
            $<$<CONFIG:Release>:/LTCG>
        )
    endif()
endfunction()

function(bmn_apply_cuda_flags target maxrreg)
    bmn_apply_host_flags(${target})
    set_target_properties(${target} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
        CUDA_ARCHITECTURES 89
    )
    target_compile_options(${target} PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3;-lineinfo;-Xptxas;-v,-dlcm=ca;-maxrregcount=${maxrreg};-Xcompiler=/O2,/arch:AVX2,/W4,/EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-lineinfo;-Xptxas;-O3,-v,-dlcm=ca;-maxrregcount=${maxrreg};-Xcompiler=/Od,/Z7,/W4,/EHsc>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:-O3;-lineinfo;-Xptxas;-v,-dlcm=ca;-maxrregcount=${maxrreg};-Xcompiler=/O2,/Z7,/arch:AVX2,/W4,/EHsc>
    )
endfunction()

function(bmn_apply_cuda64_flags target)
    bmn_apply_cuda_flags(${target} 64)
endfunction()

function(bmn_apply_cuda32_step2_flags target)
    bmn_apply_cuda_flags(${target} ${BMN_STEP2_MAXRREG})
endfunction()
