#include "alert_store.h"
#include "esp_partition.h"

static bool read_partition(void* ctx, uint32_t pos, void* out, uint32_t size) {
    return esp_partition_read(ctx, pos, out, size) == ESP_OK;
}

static bool write_partition(void* ctx, uint32_t pos, const void* data, uint32_t size) {
    return esp_partition_write(ctx, pos, data, size) == ESP_OK;
}

static bool erase_sector(void* ctx, uint32_t pos) {
    return esp_partition_erase_range(ctx, pos, EWIDS_LOG_ERASE_BYTES) == ESP_OK;
}

bool ewids_alert_partition_init(ewids_alert_log_t* log, uint32_t boot) {
    const esp_partition_t* p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "alert_log");
    /* Never infer a free address from chip size or overwrite another partition. */
    if (!p || p->readonly || p->encrypted || p->erase_size != EWIDS_LOG_ERASE_BYTES) return false;
    ewids_log_io_t io = {
        .context = (void*)p, .bytes = p->size, .read = read_partition,
        .write = write_partition, .erase = erase_sector
    };
    return ewids_log_init(log, io, boot);
}
