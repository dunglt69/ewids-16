idf_component_register(
    SRCS "qemu_bench_main.c"
    INCLUDE_DIRS "." "../.."
    REQUIRES ewids_core esp_timer esp_system
)
