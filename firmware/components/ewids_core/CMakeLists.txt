idf_component_register(
    SRCS "src/ewids_frame.c" "src/ewids_features.c" "src/ewids_dsp.c" "src/ewids_simd.c" "src/ewids_model.c"
         "src/ewids_train.c"
    INCLUDE_DIRS "include"
)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -Wall -Wextra)
