idf_component_register(
    SRCS "qemu_bench_main.c" "../../../main/nvs_store.c"
    INCLUDE_DIRS "." "../../../main" "../.."
    REQUIRES nvs_flash ewids_core esp_timer esp_system
)
