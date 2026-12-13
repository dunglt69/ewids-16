#ifndef EWIDS_ATTR_H
#define EWIDS_ATTR_H

/* Placement attributes for the per-window inference hot path.
 *
 * On ESP32-S3, code and constant data normally execute from external flash through a shared
 * cache. Core 1 wakes up every 250 ms, by which time Wi-Fi and the rest of the firmware have
 * usually evicted the inference code and weights from that cache. CONFIG_EWIDS_HOT_PATH_IN_RAM
 * keeps the EWIDS-16 FP32 kernel in IRAM and the FP32 weight tables in DRAM so each window starts
 * without flash cache refills. Host builds expand both macros to nothing. */

#if defined(ESP_PLATFORM)
#include "sdkconfig.h"
#endif

#if defined(ESP_PLATFORM) && defined(CONFIG_EWIDS_HOT_PATH_IN_RAM)
#include "esp_attr.h"
#define EWIDS_HOT_FN   IRAM_ATTR
#define EWIDS_HOT_DATA DRAM_ATTR
#else
#define EWIDS_HOT_FN
#define EWIDS_HOT_DATA
#endif

#endif /* EWIDS_ATTR_H */
