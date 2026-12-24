set(sources
    "app_main.c"
    "monitor.c"
    "device_info.c"
    "wifi_sniffer.c"
    "site_store.c"
    "alert_io.c"
    "alert_log.c"
    "alert_partition.c"
    "alert_store.c"
    "oled_ui.c"
)
if(CONFIG_EWIDS_REPLAY)
    list(APPEND sources "replay.c")
endif()
if(CONFIG_EWIDS_CAPTURE)
    list(APPEND sources "capture.c")
endif()

idf_component_register(
    SRCS ${sources}
    INCLUDE_DIRS "."
    REQUIRES
        ewids_core
        esp_driver_gpio
        esp_driver_i2c
        esp_driver_ledc
        esp_driver_rmt
        esp_driver_tsens
        esp_driver_uart
        esp_app_format
        esp_rom
        spi_flash
        esp_event
        esp_hw_support
        esp_netif
        esp_partition
        esp_timer
        esp_wifi
        nvs_flash
)
target_compile_options(${COMPONENT_LIB} PRIVATE -Wall -Wextra)
