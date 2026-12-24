/* Where the alarm journal lives: a flash partition of its own, or sixteen entries in NVS on a board without
 * it. */
#include "alert_store.h"
#include "esp_partition.h"
#include "nvs.h"
#include <string.h>
#include <stdio.h>

#define NVS_SLOTS 16U
static nvs_handle_t handle;
static const size_t slot_size = sizeof(ewids_log_record_t);

static bool read_slots(void *ctx, uint32_t pos, void *out, uint32_t size) {
    (void)ctx;
    if (pos % slot_size || size % slot_size) {
        return false;
    }
    for (uint32_t i = 0; i < size; i += slot_size) {
        char key[16];
        snprintf(key, sizeof(key), "r%u", (unsigned)((pos + i) / slot_size));
        size_t len = slot_size;
        uint8_t *dst = (uint8_t *)out + i;
        esp_err_t err = nvs_get_blob(handle, key, dst, &len);
        if (err == ESP_ERR_NVS_NOT_FOUND) {
            memset(dst, 0xff, slot_size);
        } else if (err != ESP_OK || len != slot_size) {
            return false;
        }
    }
    return true;
}

static bool replace_slot(void *ctx, uint32_t pos, const void *data, uint32_t size) {
    ewids_log_record_t row;
    const size_t part = pos % slot_size;
    if (size != slot_size / 2 || (part && part != size)) {
        return false;
    }
    if (part) {
        if (!read_slots(ctx, pos - part, &row, slot_size)) {
            return false;
        }
    } else {
        memset(&row, 0xff, slot_size);
    }
    memcpy((uint8_t *)&row + part, data, size);
    char key[16];
    snprintf(key, sizeof(key), "r%u", (unsigned)(pos / slot_size));
    return nvs_set_blob(handle, key, &row, slot_size) == ESP_OK && nvs_commit(handle) == ESP_OK;
}

static bool use_nvs(ewids_alert_log_t *log, uint32_t boot) {
    if (nvs_open("ewids_log", NVS_READWRITE, &handle) != ESP_OK) {
        return false;
    }
    ewids_log_io_t io = {
        .bytes = NVS_SLOTS * sizeof(ewids_log_record_t), .read = read_slots, .write = replace_slot};
    if (!ewids_log_init(log, io, boot)) {
        nvs_close(handle);
        return false;
    }
    puts("[EWIDS] Journal in NVS (16 slots)");
    return true;
}

static bool read_partition(void *ctx, uint32_t pos, void *out, uint32_t size) {
    return esp_partition_read(ctx, pos, out, size) == ESP_OK;
}

static bool write_partition(void *ctx, uint32_t pos, const void *data, uint32_t size) {
    return esp_partition_write(ctx, pos, data, size) == ESP_OK;
}

static bool erase_sector(void *ctx, uint32_t pos) {
    return esp_partition_erase_range(ctx, pos, EWIDS_LOG_ERASE_BYTES) == ESP_OK;
}

bool ewids_alert_partition_init(ewids_alert_log_t *log, uint32_t boot) {
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "alert_log");
    /* Never infer a free address from chip size or overwrite another partition. */
    if (!p) {
        return use_nvs(log, boot);
    }
    if (p->readonly || p->encrypted || p->erase_size != EWIDS_LOG_ERASE_BYTES) {
        return false;
    }
    ewids_log_io_t io = {.context = (void *)p,
                         .bytes = p->size,
                         .read = read_partition,
                         .write = write_partition,
                         .erase = erase_sector};
    return ewids_log_init(log, io, boot);
}
