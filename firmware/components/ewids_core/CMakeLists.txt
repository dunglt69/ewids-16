set(ewids_srcs
    "src/ewids_dsp.c"
    "src/ewids_engine.c"
)

if(CMAKE_PROJECT_NAME STREQUAL "ewids_qemu_bench")
    list(APPEND ewids_srcs "src/ewids_simd.c")
endif()

idf_component_register(
    SRCS
        ${ewids_srcs}
    INCLUDE_DIRS
        "include"
    REQUIRES
        esp_hw_support
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3)

if(CMAKE_PROJECT_NAME STREQUAL "ewids_qemu_bench")
    target_compile_definitions(${COMPONENT_LIB} PUBLIC EWIDS_REFERENCE_KERNELS)
endif()
