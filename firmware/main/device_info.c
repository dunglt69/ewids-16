#include "device_info.h"
#include "esp_app_desc.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "esp_heap_caps.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define RAM (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)

/* A core is busy whenever its idle task is not running. */
static double core_load(int core) {
    static struct {
        uint64_t idle;
        int64_t time;
    } last[configNUMBER_OF_CORES];
    TaskStatus_t idle;
    vTaskGetInfo(xTaskGetIdleTaskHandleForCore(core), &idle, pdFALSE, eReady);
    const int64_t now = esp_timer_get_time();
    const double rested = (double)(idle.ulRunTimeCounter - last[core].idle);
    const double load = 100.0 * (1.0 - rested / (double)(now - last[core].time));
    last[core].idle = idle.ulRunTimeCounter;
    last[core].time = now;
    return fmin(100.0, fmax(0.0, load));
}

void ewids_print_device(float temperature) {
    esp_chip_info_t chip;
    uint32_t flash = 0;
    esp_chip_info(&chip);
    esp_flash_get_physical_size(NULL, &flash);
    const esp_app_desc_t *app = esp_app_get_description();
    char build[9]; /* the first characters of the checksum differ between any two builds */
    esp_app_get_elf_sha256(build, sizeof(build));
    char degrees[16] = "null";
    if (isfinite(temperature)) {
        snprintf(degrees, sizeof(degrees), "%.1f", (double)temperature);
    }
    printf("@DEVICE:{\"chip\":\"ESP32-S3\",\"revision\":%u,\"cores\":%u,\"mhz\":%u,\"flash_kb\":%u,"
           "\"ram_total\":%u,\"ram_free\":%u,\"ram_min\":%u,\"uptime_ms\":%lld,\"temperature\":%s,"
           "\"cpu\":[%.1f,%.1f],\"idf\":\"%s\",\"version\":\"%s\",\"build\":\"%s\"}\n",
           chip.revision, chip.cores, (unsigned)esp_rom_get_cpu_ticks_per_us(), (unsigned)(flash / 1024),
           (unsigned)heap_caps_get_total_size(RAM), (unsigned)heap_caps_get_free_size(RAM),
           (unsigned)heap_caps_get_minimum_free_size(RAM), esp_timer_get_time() / 1000, degrees,
           core_load(0), core_load(1), app->idf_ver, app->version, build);
}

void ewids_print_tasks(void) {
    const UBaseType_t room = uxTaskGetNumberOfTasks() + 4;
    TaskStatus_t *tasks = malloc(room * sizeof(*tasks));
    if (!tasks) {
        return;
    }
    configRUN_TIME_COUNTER_TYPE total;
    const UBaseType_t n = uxTaskGetSystemState(tasks, room, &total);
    for (UBaseType_t i = 0; i < n; ++i) {
        printf("@TASK,%s,%d,%u,%.3f,%u\n", tasks[i].pcTaskName, (int)xTaskGetCoreID(tasks[i].xHandle),
               (unsigned)tasks[i].uxCurrentPriority,
               100.0 * (double)tasks[i].ulRunTimeCounter / (double)total,
               (unsigned)tasks[i].usStackHighWaterMark);
    }
    free(tasks);
}
