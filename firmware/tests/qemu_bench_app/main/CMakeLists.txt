idf_component_register(
    SRCS "qemu_bench_main.c" "../../../main/nvs_store.c" "../../../main/alert_log.c" "../../../main/alert_partition.c"
    INCLUDE_DIRS "." "../../../main" "../.."
    REQUIRES esp_partition nvs_flash ewids_core esp_timer esp_system
)
