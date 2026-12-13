idf_component_register(
    SRCS
        "app_main.c"
        "wifi_sniffer.c"
        "oled_ui.c"
        "alert_io.c"
        "nvs_store.c"
        "serial_cli.c"
    INCLUDE_DIRS
        "."
    REQUIRES
        ewids_core
        esp_wifi
        esp_event
        esp_netif
        nvs_flash
        esp_timer
        esp_driver_gpio
        esp_driver_i2c
        esp_driver_ledc
        esp_driver_rmt
        esp_driver_tsens
        esp_driver_uart
        esp_system
)
idf_build_get_property(ewids_version PROJECT_VER)
target_compile_definitions(${COMPONENT_LIB} PRIVATE EWIDS_FW_VERSION="${ewids_version}")
