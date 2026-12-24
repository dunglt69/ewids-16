/* Start-up and the serial console. */
#include "alert_io.h"
#include "alert_store.h"
#include "capture.h"
#include "device_info.h"
#include "driver/uart.h"
#include "driver/uart_vfs.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "monitor.h"
#include "nvs_flash.h"
#include "oled_ui.h"
#include "replay.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#define MOST_MINUTES 1440 /* of learning, one day, as in Kconfig.projbuild */

/* A whole number and nothing else. */
static bool read_number(const char *text, uint64_t *value) {
    char *end;
    errno = 0;
    *value = strtoull(text, &end, 10);
    return text[0] >= '0' && text[0] <= '9' && !*end && !errno;
}

/* Hand a learning request to the monitor, unless it is still busy with the one before. */
static void learn(const char *network, unsigned minutes) {
    if (!ewids_requests.learn_minutes) {
        strcpy(ewids_requests.network, network);
        ewids_requests.learn_minutes = minutes;
    }
}

/* Commands of the console, see docs/GUIDE.md. Anything else is ignored. */
static void run_command(char *line) {
    uint64_t n;
    if (!strcmp(line, "STATUS")) {
        ewids_requests.status = true;
    } else if (!strcmp(line, "DEVICE")) {
        ewids_requests.device = true;
    } else if (!strncmp(line, "TIME:", 5)) { /* the board has no clock of its own */
        if (read_number(line + 5, &n) && n <= UINT32_MAX) {
            settimeofday(&(struct timeval){.tv_sec = (time_t)n}, NULL);
        }
    } else if (!strcmp(line, "WAKE")) {
        ewids_requests.wake = true;
    } else if (!strcmp(line, "SCAN")) {
        ewids_requests.scan = true;
    } else if (!strcmp(line, "MUTE:1") || !strcmp(line, "MUTE:0")) {
        ewids_requests.mute = line[5] == '1';
    } else if (!strcmp(line, "LEARN")) {
        learn("", CONFIG_EWIDS_LEARN_MINUTES);
    } else if (!strncmp(line, "LEARN:", 6)) {
        if (read_number(line + 6, &n) && n >= 1 && n <= MOST_MINUTES) {
            learn("", (unsigned)n);
        }
    } else if (!strncmp(line, "PROTECT:", 8)) { /* PROTECT:minutes:name. The name may hold anything */
        char *name = strchr(line + 8, ':');
        if (name) {
            *name++ = 0;
            if (read_number(line + 8, &n) && n >= 1 && n <= MOST_MINUTES && name[0] &&
                strlen(name) < sizeof(ewids_requests.network)) {
                learn(name, (unsigned)n);
            }
        }
    } else if (!strcmp(line, "TASKS")) {
        ewids_print_tasks();
    } else if (!strcmp(line, "TELEM:1") || !strcmp(line, "TELEM:0")) {
        ewids_requests.telemetry = line[6] == '1';
    } else if (!strcmp(line, "LOG:STATUS")) {
        ewids_alert_store_query(0, true);
    } else if (!strncmp(line, "LOG:READ:", 9)) {
        if (read_number(line + 9, &n) && n <= UINT32_MAX) {
            ewids_alert_store_query((uint32_t)n, false);
        }
    }
}

/* Read the serial port line by line. Lines longer than any command are discarded whole. */
static void console_task(void *unused) {
    (void)unused;
    char line[64];
    size_t n = 0;
    for (;;) {
        const int c = getchar(); /* waits for input */
        if (c == EOF) {
            clearerr(stdin);
            vTaskDelay(pdMS_TO_TICKS(20));
        } else if (c != '\r' && c != '\n') {
            if (n < sizeof(line)) {
                line[n++] = (char)c;
            }
        } else {
            if (n < sizeof(line)) {
                line[n] = 0;
                run_command(line);
            }
            n = 0;
        }
    }
}

void app_main(void) {
    /* The driver empties the receive FIFO in its interrupt. Without it a long line overruns the FIFO and
     * the console never answers again. */
    ESP_ERROR_CHECK(uart_driver_install(CONFIG_ESP_CONSOLE_UART_NUM, 512, 0, 0, NULL, 0));
    uart_vfs_dev_use_driver(CONFIG_ESP_CONSOLE_UART_NUM);
    esp_err_t nvs = nvs_flash_init();
    if (nvs == ESP_ERR_NVS_NO_FREE_PAGES || nvs == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase(); /* full, or written by another version of ESP-IDF */
        nvs = nvs_flash_init();
    }
    if (nvs != ESP_OK) {
        puts("[EWIDS] NVS unavailable. The learned model will be lost at restart.");
    }
    ewids_io_init();
    ewids_oled_connect();
    ewids_oled_show("EWIDS-16", "WI-FI MONITOR", -1, "STARTING", "");
    while (ewids_oled_poll()) {
    }
#ifdef CONFIG_EWIDS_REPLAY
    ewids_replay();
#endif
#ifdef CONFIG_EWIDS_CAPTURE
    ewids_capture();
#endif
    ewids_alert_store_start();
    if (xTaskCreate(console_task, "console", 4096, NULL, 2, NULL) != pdPASS ||
        xTaskCreatePinnedToCore(ewids_monitor_task, "monitor", 8192, NULL, 5, NULL, 1) != pdPASS) {
        abort();
    }
}
